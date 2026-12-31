"""Minimal 3-oscillator subtractive synth (headless).

Signal path, per voice:
    3 x osc (x unison) -> stereo mix -> resonant SVF -> amp ADSR
Voicing: poly (with voice stealing), mono, legato, glide, unison.

Audio is produced in blocks by Synth.process(), so the same engine can
later be driven by a real-time audio callback. Synth itself is not
thread-safe: feed note events from the thread that calls process(), or
pass them through a queue.
"""
from dataclasses import dataclass, field
from math import ceil, exp, log

import numpy as np

SR = 44100
BLOCK = 64
SILENCE = 1e-4


# ---------------------------------------------------------------- patch

@dataclass
class Osc:
    wave: str = "saw"       # saw | square | tri | sine
    octave: int = 0
    semi: int = 0
    cents: float = 0.0
    level: float = 1.0
    pw: float = 0.5         # pulse width (square only)


@dataclass
class Env:
    a: float = 0.005        # seconds
    d: float = 0.2
    s: float = 0.7          # level 0..1
    r: float = 0.2


@dataclass
class Patch:
    oscs: list = field(default_factory=lambda: [
        Osc("saw"), Osc("saw", cents=7), Osc("square", octave=-1, level=0.5)])

    mode: str = "lp"        # lp | bp | hp
    cutoff: float = 2000.0  # Hz
    res: float = 0.2        # 0..1
    env_amt: float = 2.0    # filter envelope depth, octaves
    keytrack: float = 0.3   # 0..1, relative to middle C
    amp_env: Env = field(default_factory=Env)
    filt_env: Env = field(default_factory=lambda: Env(0.005, 0.3, 0.2, 0.3))

    voicing: str = "poly"   # poly | mono | legato
    voices: int = 8         # polyphony (poly mode)
    glide: float = 0.0      # seconds; in legato mode only between held notes
    unison: int = 1
    detune: float = 12.0    # unison total spread, cents
    spread: float = 0.8     # unison stereo width 0..1
    gain: float = 0.25


# ---------------------------------------------------------------- DSP

def polyblep(t, dt):
    """Correction for a unit step at phase 0; removes most aliasing."""
    out = np.zeros_like(t)
    m = t < dt
    x = t[m] / dt[m]
    out[m] = x + x - x * x - 1.0
    m = t > 1.0 - dt
    x = (t[m] - 1.0) / dt[m]
    out[m] = x * x + x + x + 1.0
    return out


def oscillator(wave, phase, dt, pw):
    if wave == "sine":
        return np.sin(2 * np.pi * phase)
    if wave == "saw":
        return 2.0 * phase - 1.0 - polyblep(phase, dt)
    if wave == "square":
        y = np.where(phase < pw, 1.0, -1.0)
        y += polyblep(phase, dt) - polyblep((phase - pw) % 1.0, dt)
        return y - (2.0 * pw - 1.0)      # remove DC
    if wave == "tri":                    # naive: harmonics fall off fast
        return 1.0 - 4.0 * np.abs(phase - 0.5)
    raise ValueError(f"unknown wave {wave!r}")


class ADSR:
    """Exponential ADSR, computed a segment at a time."""

    def __init__(self, env, sr):
        self.env, self.sr = env, sr
        self.level = 0.0
        self.stage = "idle"

    def on(self):
        self.stage = "attack"        # starts from current level: no click

    def off(self):
        if self.stage != "idle":
            self.stage = "release"

    def _coef(self, seconds, ratio):
        """Per-sample multiplier that shrinks the distance by `ratio`."""
        return exp(log(ratio) / max(seconds * self.sr, 1.0))

    def process(self, n):
        out = np.empty(n)
        i = 0
        while i < n:
            left = n - i
            if self.stage == "idle":
                out[i:] = 0.0
                break
            if self.stage == "attack":
                # aim above 1.0 so the curve reaches 1.0 in exactly `a`
                target, coef = 1.2, self._coef(self.env.a, 0.2 / 1.2)
                k = ceil(log(0.2 / (target - self.level)) / log(coef))
                m = min(max(k, 1), left)
            elif self.stage == "decay":
                target, coef, m = self.env.s, self._coef(self.env.d, 0.01), left
            else:  # release
                target, coef, m = 0.0, self._coef(self.env.r, 0.001), left
            seg = target + (self.level - target) * coef ** np.arange(1, m + 1)
            if self.stage == "attack":
                np.minimum(seg, 1.0, out=seg)
            out[i:i + m] = seg
            self.level = float(seg[-1])
            i += m
            if self.stage == "attack" and self.level >= 1.0:
                self.stage = "decay"
            elif self.stage == "release" and self.level < SILENCE:
                self.stage, self.level = "idle", 0.0
        return out


class SVF:
    """Zero-delay-feedback state variable filter (12 dB/oct).

    Stable under fast cutoff modulation at any resonance setting here.
    """

    def __init__(self):
        self.ic1 = self.ic2 = 0.0

    def process(self, x, g, res, mode):
        k = 2.0 - 1.95 * min(max(res, 0.0), 1.0)    # damping
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        ic1, ic2 = self.ic1, self.ic2
        out = [0.0] * len(x)
        pick = ("lp", "bp", "hp").index(mode)
        for i, (v0, c1, c2, c3) in enumerate(
                zip(x.tolist(), a1.tolist(), a2.tolist(), a3.tolist())):
            v3 = v0 - ic2
            v1 = c1 * ic1 + c2 * v3
            v2 = ic2 + c2 * ic1 + c3 * v3
            ic1 = 2.0 * v1 - ic1
            ic2 = 2.0 * v2 - ic2
            if pick == 0:
                out[i] = v2
            elif pick == 1:
                out[i] = v1
            else:
                out[i] = v0 - k * v1 - v2
        self.ic1, self.ic2 = ic1, ic2
        return np.array(out)


# ---------------------------------------------------------------- voice

class Voice:
    def __init__(self, patch, sr, rng):
        self.p, self.sr = patch, sr
        u = patch.unison
        self.phase = rng.random((u, len(patch.oscs)))   # free-running
        pos = np.linspace(-1, 1, u) if u > 1 else np.zeros(1)
        self.detune = pos * patch.detune / 2 / 100      # semitones
        angle = (pos * patch.spread + 1) * np.pi / 4    # equal-power pan
        self.pan = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        self.pan /= np.sqrt(u)
        self.amp = ADSR(patch.amp_env, sr)
        self.fenv = ADSR(patch.filt_env, sr)
        self.filt = [SVF(), SVF()]
        self.note = None        # MIDI note this voice is playing
        self.pitch = None       # current pitch, glides towards self.note
        self.vel = 1.0
        self.held = False
        self.age = 0

    @property
    def active(self):
        return self.amp.stage != "idle"

    def start(self, note, vel, age, glide_from=None, retrigger=True):
        if not self.active:
            self.filt = [SVF(), SVF()]
        self.note, self.age, self.held = note, age, True
        if glide_from is not None:
            self.pitch = glide_from
        elif self.pitch is None or not self.p.glide:
            self.pitch = float(note)
        if retrigger:
            self.vel = vel
            self.amp.on()
            self.fenv.on()

    def release(self):
        self.held = False
        self.amp.off()
        self.fenv.off()

    def process(self, n):
        p = self.p
        # pitch with glide (reaches ~99% of the interval in `glide` seconds)
        if p.glide > 0:
            coef = exp(log(0.01) / (p.glide * self.sr))
            pitch = self.note + (self.pitch - self.note) * coef ** np.arange(1, n + 1)
        else:
            pitch = np.full(n, float(self.note))
        self.pitch = float(pitch[-1])

        mix = np.zeros((n, 2))
        for u, det in enumerate(self.detune):
            mono = np.zeros(n)
            for j, o in enumerate(p.oscs):
                semis = pitch + det + 12 * o.octave + o.semi + o.cents / 100
                dt = 440.0 * 2.0 ** ((semis - 69) / 12) / self.sr
                dt = np.minimum(dt, 0.49)
                phase = (self.phase[u, j] + np.cumsum(dt)) % 1.0
                self.phase[u, j] = phase[-1]
                if o.level:
                    mono += o.level * oscillator(o.wave, phase, dt, o.pw)
            mix += mono[:, None] * self.pan[u]

        # filter cutoff, per sample
        octaves = (p.env_amt * self.fenv.process(n)
                   + p.keytrack * (pitch - 60) / 12)
        fc = np.clip(p.cutoff * 2.0 ** octaves, 20.0, 0.45 * self.sr)
        g = np.tan(np.pi * fc / self.sr)

        amp = self.amp.process(n) * self.vel
        for ch in range(2):
            mix[:, ch] = self.filt[ch].process(mix[:, ch], g, p.res, p.mode) * amp
        return mix


# ---------------------------------------------------------------- synth

class Synth:
    def __init__(self, patch=None, sr=SR, seed=0):
        self.p = patch or Patch()
        self.sr = sr
        rng = np.random.default_rng(seed)
        count = self.p.voices if self.p.voicing == "poly" else 1
        self.voices = [Voice(self.p, sr, rng) for _ in range(count)]
        self.stack = []             # held notes (note, vel), for mono modes
        self.last_pitch = None
        self.clock = 0

    def note_on(self, note, vel=1.0):
        self.clock += 1
        if self.p.voicing == "poly":
            v = self._allocate(note)
            v.start(note, vel, self.clock,
                    glide_from=self.last_pitch if self.p.glide else None)
        else:
            v = self.voices[0]
            legato = self.p.voicing == "legato"
            overlap = bool(self.stack)
            self.stack = [s for s in self.stack if s[0] != note] + [(note, vel)]
            jump = float(note) if legato and not overlap else None
            v.start(note, vel, self.clock, glide_from=jump,
                    retrigger=not (legato and overlap))
        self.last_pitch = float(note)

    def note_off(self, note):
        if self.p.voicing == "poly":
            for v in self.voices:
                if v.held and v.note == note:
                    v.release()
            return
        v = self.voices[0]
        self.stack = [s for s in self.stack if s[0] != note]
        if not self.stack:
            v.release()
        elif v.note == note:        # fall back to the previous held note
            prev, vel = self.stack[-1]
            self.clock += 1
            v.start(prev, vel, self.clock, retrigger=self.p.voicing == "mono")

    def _allocate(self, note):
        """Same note > free voice > oldest released > oldest held."""
        for v in self.voices:
            if v.active and v.note == note:
                return v
        for v in self.voices:
            if not v.active:
                return v
        return min(self.voices, key=lambda v: (v.held, v.age))

    def process(self, n):
        """Return n stereo frames, shape (n, 2)."""
        out = np.zeros((n, 2))
        for v in self.voices:
            if v.active:
                out += v.process(n)
        return np.tanh(out * self.p.gain)     # soft clip


# ---------------------------------------------------------------- offline

def render(patch, notes, tail=1.0, sr=SR):
    """Render [(start_s, length_s, midi_note, velocity), ...] to (n, 2)."""
    events = []
    for start, length, note, vel in notes:
        events.append((round(start * sr), 1, note, vel))
        events.append((round((start + length) * sr), 0, note, 0.0))
    events.sort(key=lambda e: (e[0], e[1]))   # offs before ons at same time

    synth = Synth(patch, sr)
    total = events[-1][0] + round(tail * sr) if events else round(tail * sr)
    out = np.zeros((total, 2))
    pos = i = 0
    while pos < total:
        while i < len(events) and events[i][0] <= pos:
            _, is_on, note, vel = events[i]
            synth.note_on(note, vel) if is_on else synth.note_off(note)
            i += 1
        end = min(pos + BLOCK, total)
        if i < len(events):
            end = min(end, events[i][0])      # sample-accurate events
        out[pos:end] = synth.process(end - pos)
        pos = end
    return out


def write_wav(path, audio, sr=SR):
    from scipy.io import wavfile
    wavfile.write(path, sr, (np.clip(audio, -1, 1) * 32767).astype(np.int16))
