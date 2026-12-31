"""ctypes wrapper for render.c: same output as data.render, several times faster.

ctypes releases the GIL, so plain threads render in parallel.
"""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

import data

ROOT = Path(__file__).parent
LIB = ROOT / "render.dll"
_lib = None


def lib():
    global _lib
    if _lib is None:
        if not LIB.exists() or LIB.stat().st_mtime < (ROOT / "render.c").stat().st_mtime:
            subprocess.run(["zig", "cc", "-O3", "-ffast-math", "-mcpu=native", "-shared", "-o", str(LIB), str(ROOT / "render.c")], check=True)
        _lib = ctypes.CDLL(str(LIB))
        _lib.render.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_double, ctypes.c_void_p]
        _lib.render.restype = None
    return _lib


def pack(p, phase0):
    """Parameter dict -> (batch, 27) array in the layout render.c expects."""
    n = len(p["note"])
    rows = np.empty((n, 27))
    level, pw, cents = (data.value(k, p["osc"][..., c].astype(np.float64))
                        for c, k in enumerate(data.OSC_CONT))
    semis = p["note"][:, None] + 12 * (p["octave"] - 1) + cents / 100
    osc = rows[:, :15].reshape(n, 3, 5)
    osc[..., 0] = 440.0 * 2.0 ** ((semis - 69) / 12) / data.SR
    osc[..., 1] = p["wave"]
    osc[..., 2] = level
    osc[..., 3] = pw
    osc[..., 4] = phase0
    g = {k: data.value(k, p["glob"][:, c].astype(np.float64)) for c, k in enumerate(data.GLOBAL)}
    keytrack = data.Patch().keytrack * (p["note"] - 60) / 12
    order = [g["cutoff"], g["res"], g["env_amt"], keytrack] + [
        g[f"{e}_{k}"] for e in ("amp", "filt") for k in "adsr"]
    rows[:, 15:] = np.stack(order, 1)
    return rows


def render(p, phase0=None, seed=0):
    if phase0 is None:
        phase0 = np.random.default_rng(seed).random((len(p["note"]), 3))
    rows = np.ascontiguousarray(pack(p, phase0))
    out = np.empty((len(rows), data.N), np.float32)
    lib().render(rows.ctypes.data, len(rows), data.N, data.GATE, data.SR, out.ctypes.data)
    return out
