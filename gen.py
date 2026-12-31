"""Render the datasets into data_cache/ (log-mel spectrograms + parameters).

    python gen.py [--workers 6]

torch is imported inside main(): on Windows every worker re-imports this file,
and they only need numpy.
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import data

CACHE = Path(__file__).parent / "data_cache"
SPLITS = {"train": (2 ** 16, 0), "val": (2 ** 12, 1), "test": (2 ** 10, 2)}
KEYS = ("wave", "octave", "osc", "glob", "note")
CHUNK = 64


def chunks(p, seed):
    for i in range(0, len(p["note"]), CHUNK):
        yield {k: v[i:i + CHUNK] for k, v in p.items()}, (seed, i)


def main(workers):
    import torch

    import model as M

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    CACHE.mkdir(exist_ok=True)
    bank = M.mel_bank().to(dev)
    with Pool(workers) as pool:
        for name, (n, seed) in SPLITS.items():
            path = CACHE / f"{name}.pt"
            if path.exists():
                continue
            p, t0 = data.sample(n, seed), time.time()
            mel = torch.empty((n, M.N_MELS, M.FRAMES), dtype=torch.uint8)
            for c, audio in enumerate(pool.imap(data.render_int16, chunks(p, seed))):
                a = torch.from_numpy(audio).to(dev).float() / 32767
                mel[c * CHUNK:c * CHUNK + len(a)] = M.logmel(a, bank).cpu()
                if c % 64 == 0:
                    print(f"{name}: {c * CHUNK}/{n}  {time.time() - t0:.0f}s", flush=True)
            torch.save({"mel": mel, **{k: torch.from_numpy(p[k]) for k in KEYS}}, path)
            print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    main(ap.parse_args().workers)
