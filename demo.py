"""Render a few patches to out/*.wav.   Usage: python demo.py [name ...]"""
import sys
import time
from pathlib import Path

import numpy as np

from synth import SR, Env, Osc, Patch, render, write_wav

PAD = Patch(
    oscs=[Osc("saw"), Osc("saw", cents=9), Osc("square", octave=-1, level=0.4, pw=0.35)],
    cutoff=700, res=0.15, env_amt=1.8,
    amp_env=Env(0.4, 0.5, 0.8, 0.9), filt_env=Env(0.9, 1.2, 0.4, 0.9),
    voices=8, unison=2, detune=14, gain=0.12)

BASS = Patch(
    oscs=[Osc("saw"), Osc("square", octave=-1, level=0.8), Osc("sine", octave=-1)],
    cutoff=180, res=0.55, env_amt=3.0,
    amp_env=Env(0.003, 0.2, 0.8, 0.08), filt_env=Env(0.003, 0.18, 0.1, 0.1),
    voicing="legato", glide=0.08, gain=0.3)

LEAD = Patch(
    oscs=[Osc("square", pw=0.3), Osc("saw", cents=-6), Osc("tri", octave=1, level=0.5)],
    cutoff=1500, res=0.35, env_amt=2.0, keytrack=0.6,
    amp_env=Env(0.01, 0.3, 0.7, 0.25), filt_env=Env(0.01, 0.4, 0.3, 0.3),
    voicing="mono", glide=0.06, unison=3, detune=18, gain=0.22)


def pad_notes():
    chords = [(57, 60, 64, 67), (53, 57, 60, 64), (48, 55, 60, 64), (55, 59, 62, 67)]
    return [(i * 2.0, 1.9, n, 0.8) for i, c in enumerate(chords) for n in c]


def bass_notes():
    line = [33, 33, 45, 33, 36, 38, 45, 43] * 2
    # every other pair overlaps, which makes legato mode slide
    return [(i * 0.25, 0.3 if i % 4 >= 2 else 0.18, n, 1.0) for i, n in enumerate(line)]


def lead_notes():
    line = [69, 72, 76, 74, 72, 69, 67, 69]
    return [(i * 0.4, 0.38, n, 0.9) for i, n in enumerate(line)]


DEMOS = {"pad": (PAD, pad_notes), "bass": (BASS, bass_notes), "lead": (LEAD, lead_notes)}


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    for name in sys.argv[1:] or DEMOS:
        patch, notes = DEMOS[name]
        t0 = time.perf_counter()
        audio = render(patch, notes())
        took = time.perf_counter() - t0
        write_wav(out / f"{name}.wav", audio)
        print(f"{name}: {len(audio) / SR:.1f}s audio in {took:.1f}s, "
              f"peak {np.abs(audio).max():.2f} -> {out / f'{name}.wav'}")
