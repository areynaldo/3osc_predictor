"""Parameter space, Sobol sampling and a batched renderer for training data.

One example = a single note (MIDI 36..72), held 1.5 s, 2 s total, mono.
Every parameter lives in [0, 1]; `to_patch` maps it to synth units.
"""
import numpy as np
from scipy.stats import qmc

from synth import ADSR, Env, Osc, Patch, oscillator

SR = 22050
N = 2 * SR
GATE = int(1.5 * SR)
WAVES = ("saw", "square", "tri", "sine")
NOTES = (36, 72)

OSC_CONT = ("level", "pw", "cents")
GLOBAL = ("cutoff", "res", "env_amt",
          "amp_a", "amp_d", "amp_s", "amp_r",
          "filt_a", "filt_d", "filt_s", "filt_r")


def lin(u, lo, hi):
    return lo + u * (hi - lo)


def log(u, lo, hi):          # log scale: equal steps sound equally different
    return lo * (hi / lo) ** u


RANGES = {
    "level": (lin, 0.1, 1.0), "pw": (lin, 0.1, 0.5), "cents": (lin, -20.0, 20.0),
    "cutoff": (log, 80.0, 8000.0), "res": (lin, 0.0, 0.9), "env_amt": (lin, 0.0, 4.0),
    **{f"{e}_{k}": v for e in ("amp", "filt") for k, v in
       (("a", (log, 0.002, 0.8)), ("d", (log, 0.02, 1.5)),
        ("s", (lin, 0.0, 1.0)), ("r", (log, 0.02, 0.5)))},
}


def value(name, u):
    f, lo, hi = RANGES[name]
    return f(u, lo, hi)


def sample(n, seed):
    """Scrambled Sobol points -> dict of parameter arrays.

    pw above 0.5 is left out: pw and 1-pw have the same magnitude spectrum.
    """
    dims = 3 * 5 + len(GLOBAL) + 1
    u = qmc.Sobol(dims, scramble=True, seed=seed).random(n)
    osc = u[:, :15].reshape(n, 3, 5)
    p = {
        "wave": (osc[..., 0] * len(WAVES)).astype(np.int64),
        "octave": (osc[..., 1] * 3).astype(np.int64),     # class 0..2 = -1..+1
        "osc": osc[..., 2:].astype(np.float32),           # level, pw, cents
        "glob": u[:, 15:-1].astype(np.float32),
        "note": (NOTES[0] + u[:, -1] * (NOTES[1] - NOTES[0] + 1)).astype(np.int64),
    }
    # only relative level is audible (output is peak-normalised): loudest = 1
    level = value("level", p["osc"][..., 0])
    level = np.maximum(level / level.max(1, keepdims=True), 0.1)
    p["osc"][..., 0] = (level - 0.1) / 0.9
    return p


def to_patch(p, i):
    """Example i as a synth.Patch (for listening and for checking the renderer)."""
    oscs = [Osc(WAVES[p["wave"][i, j]], octave=int(p["octave"][i, j]) - 1,
                **{k: float(value(k, p["osc"][i, j, c])) for c, k in enumerate(OSC_CONT)})
            for j in range(3)]
    g = {k: float(value(k, p["glob"][i, c])) for c, k in enumerate(GLOBAL)}
    env = lambda e: Env(*(g[f"{e}_{k}"] for k in "adsr"))
    return Patch(oscs=oscs, cutoff=g["cutoff"], res=g["res"], env_amt=g["env_amt"],
                 amp_env=env("amp"), filt_env=env("filt"),
                 voicing="mono", unison=1, gain=0.25)


def envelope(env):
    a = ADSR(env, SR)
    a.on()
    held = a.process(GATE)
    a.off()
    return np.concatenate([held, a.process(N - GATE)])


def render(p, phase0=None, seed=0):
    """Vectorised over the batch -> float32 (batch, N), peak-normalised."""
    n = len(p["note"])
    if phase0 is None:
        phase0 = np.random.default_rng(seed).random((n, 3))
    patches = [to_patch(p, i) for i in range(n)]
    t = np.arange(1, N + 1)

    mix = np.zeros((n, N))
    for j in range(3):
        oscs = [q.oscs[j] for q in patches]
        semis = p["note"] + [12 * o.octave + o.cents / 100 for o in oscs]
        dt = 440.0 * 2.0 ** ((semis - 69) / 12) / SR
        phase = (phase0[:, j, None] + dt[:, None] * t) % 1.0
        dts = np.broadcast_to(dt[:, None], phase.shape)
        pw = np.array([o.pw for o in oscs])[:, None]
        for wave in WAVES:
            m = np.array([o.wave == wave for o in oscs])
            if m.any():
                level = np.array([o.level for o in oscs])[m, None]
                mix[m] += level * oscillator(wave, phase[m], dts[m], pw[m])
    mix *= np.cos(np.pi / 4)        # centre pan, as in Voice

    # filter coefficients, per sample, shape (N, batch)
    fenv = np.stack([envelope(q.filt_env) for q in patches], 1)
    cutoff = np.array([q.cutoff for q in patches])
    env_amt = np.array([q.env_amt for q in patches])
    keytrack = patches[0].keytrack * (p["note"] - 60) / 12
    fc = np.clip(cutoff * 2.0 ** (env_amt * fenv + keytrack), 20.0, 0.45 * SR)
    g = np.tan(np.pi * fc / SR)
    k = 2.0 - 1.95 * np.array([q.res for q in patches])
    a1 = 1.0 / (1.0 + g * (g + k))
    a2 = g * a1
    a3 = g * a2

    x = mix.T.copy()
    out = np.empty_like(x)
    ic1, ic2 = np.zeros(n), np.zeros(n)
    for i in range(N):              # same SVF as synth.SVF, lowpass tap
        v3 = x[i] - ic2
        v1 = a1[i] * ic1 + a2[i] * v3
        v2 = ic2 + a2[i] * ic1 + a3[i] * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        out[i] = v2

    amp = np.stack([envelope(q.amp_env) for q in patches], 1)
    out = np.tanh(out * amp * patches[0].gain).T
    out /= np.abs(out).max(1, keepdims=True) + 1e-9
    return out.astype(np.float32)


def render_int16(args):
    """Worker entry point for multiprocessing."""
    p, seed = args
    return (render(p, seed=seed) * 32767).astype(np.int16)
