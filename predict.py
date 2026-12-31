"""Guess synth parameters for a WAV holding one note, and render the guess.

    python predict.py target.wav NOTE [--model hybrid]

NOTE is the MIDI note (36..72). The model was trained on a note held 1.5 s
in a 2 s clip, made by this synth; other sounds give rough approximations.
"""
import argparse
from math import gcd

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

import data
import model as M
from train import CKPT, DEV


def load_audio(path):
    sr, a = wavfile.read(path)
    scale = np.iinfo(a.dtype).max if a.dtype.kind == "i" else 1.0
    a = a.astype(np.float32) / scale
    if a.ndim == 2:
        a = a.mean(1)
    if sr != data.SR:
        d = gcd(sr, data.SR)
        a = resample_poly(a, data.SR // d, sr // d)
    a = np.pad(a, (0, max(data.N - len(a), 0)))[:data.N]
    return (a / (np.abs(a).max() + 1e-9)).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("note", type=int, choices=range(data.NOTES[0], data.NOTES[1] + 1), metavar="NOTE")
    ap.add_argument("--model", default="hybrid", choices=list(M.MODELS))
    args = ap.parse_args()

    net = M.MODELS[args.model]().to(DEV).eval()
    fresh = CKPT / f"{args.model}_fresh.pt"
    net.load_state_dict(torch.load(fresh if fresh.exists() else CKPT / f"{args.model}.pt"))
    audio = torch.from_numpy(load_audio(args.wav))[None].to(DEV)
    note = torch.tensor([args.note], device=DEV)
    with torch.no_grad():
        out = net(M.prepare(M.logmel(audio, M.mel_bank().to(DEV))), note)
    p = M.decode(out, note)
    print(data.to_patch(p, 0))
    y = data.render(p)[0]
    out_path = args.wav.rsplit(".", 1)[0] + "_predicted.wav"
    wavfile.write(out_path, data.SR, (y * 0.8 * 32767).astype(np.int16))
    print("->", out_path)
