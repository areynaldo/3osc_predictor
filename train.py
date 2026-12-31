"""Train and evaluate on the data made by gen.py.

    python train.py train cnn
    python train.py train hybrid --fresh 64

--fresh N: the training set becomes a rolling buffer on the GPU, and N newly
rendered examples replace the oldest ones at every step.
"""
import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

import data
import fast
import model as M
from gen import CACHE, CHUNK, KEYS, chunks

ROOT = Path(__file__).parent
CKPT = ROOT / "checkpoints"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def load(name):
    return torch.load(CACHE / f"{name}.pt")


def batch(d, idx):
    x = M.prepare(d["mel"][idx].to(DEV))
    return (x, d["note"][idx].to(DEV),
            [d[k][idx].to(DEV) for k in ("wave", "octave", "osc", "glob")])


@torch.no_grad()
def predict(net, d):
    net.eval()
    outs = []
    for i in range(0, len(d["note"]), 256):
        x, note, _ = batch(d, slice(i, i + 256))
        outs.append(net(x, note))
    return torch.cat(outs)


def fresh_audio(size, workers=10):
    """Endless stream of (parameters, audio), rendered ahead in threads.

    Results come out in submission order, so runs see identical data.
    """
    def job(seed):
        p = data.sample(size, seed)
        return p, fast.render(p, seed=seed)

    fast.lib()
    with ThreadPoolExecutor(workers) as ex:
        seed = 1000                       # away from the val/test seeds
        pending = deque()
        while True:
            while len(pending) < 4 * workers:
                pending.append(ex.submit(job, seed))
                seed += 1
            yield pending.popleft().result()


def train(kind, epochs, bs, lr, fresh=0):
    torch.manual_seed(0)
    tr, va = load("train"), load("val")
    name = kind + ("_fresh" if fresh else "")
    net = M.MODELS[kind]().to(DEV)
    print(f"{kind}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
    steps = len(tr["note"]) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps * epochs, pct_start=0.08)
    scaler = torch.amp.GradScaler(DEV)
    CKPT.mkdir(exist_ok=True)
    best, t0 = float("inf"), time.time()
    if fresh:
        tr = {k: v.to(DEV) for k, v in tr.items()}
        bank = M.mel_bank().to(DEV)
        stream, slot = fresh_audio(fresh), 0
    for ep in range(epochs):
        net.train()
        total = 0.0
        for idx in torch.randperm(len(tr["note"])).split(bs)[:steps]:
            if fresh:
                p, audio = next(stream)
                at = (torch.arange(fresh, device=DEV) + slot) % len(tr["note"])
                slot = (slot + fresh) % len(tr["note"])
                tr["mel"][at] = M.logmel(torch.from_numpy(audio).to(DEV), bank)
                for k in KEYS:
                    tr[k][at] = torch.from_numpy(p[k]).to(DEV)
                idx = idx.to(DEV)
            x, note, y = batch(tr, idx)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                out = net(x, note)
            loss, _ = M.loss_fn(out.float(), *y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        out = predict(net, va)
        _, _, y = batch(va, slice(None))
        val = M.loss_fn(out.float(), *y)[0].item()
        print(f"epoch {ep + 1:3d}  train {total / steps:.4f}  val {val:.4f}  {time.time() - t0:.0f}s", flush=True)
        if val < best:
            best = val
            torch.save(net.state_dict(), CKPT / f"{name}.pt")
    evaluate(name)


def spectral_distance(params, target_mel, bank, seed):
    """Mean |log10 mel| difference between re-rendered params and the target."""
    d = []
    for c, job in enumerate(chunks(params, seed)):
        a = torch.from_numpy(data.render(job[0], seed=c)).to(DEV)
        t = target_mel[c * CHUNK:c * CHUNK + len(a)].to(DEV).float()
        d.append((M.logmel(a, bank).float() - t).abs().mean((1, 2)))
    return torch.cat(d).mean().item() / 255 * (M.LOG_HI - M.LOG_LO)


def evaluate(name, n_audio=256):
    kind = name.split("_")[0]
    te = load("test")
    net = M.MODELS[kind]().to(DEV)
    net.load_state_dict(torch.load(CKPT / f"{name}.pt"))
    out = predict(net, te)
    _, note, y = batch(te, slice(None))
    _, perm = M.loss_fn(out.float(), *y)     # perm[b, j] = slot matched to true osc j
    wl, ol, cont, g = M.split(out.float())
    pick = lambda t: torch.gather(t, 1, perm[..., None].expand(-1, -1, t.shape[-1]))
    wave, octave, osc, glob = y
    print(f"\n== {name}: test set ({len(note)} examples)")
    print(f"wave accuracy   {(pick(wl).argmax(-1) == wave).float().mean():.1%}  (chance 25%)")
    print(f"octave accuracy {(pick(ol).argmax(-1) == octave).float().mean():.1%}  (chance 33%)")
    err = (pick(cont) - osc).abs()
    square = wave == data.WAVES.index("square")
    print("mean abs error, fraction of each range (guessing the middle = 0.25)")
    print(f"  {'level':8s}{err[..., 0].mean():.3f}   (loudest osc is fixed at 1, so guessing does better)")
    print(f"  {'pw':8s}{err[..., 1][square].mean():.3f}")
    print(f"  {'cents':8s}{err[..., 2].mean():.3f}")
    for i, param in enumerate(data.GLOBAL):
        print(f"  {param:8s}{(g[:, i] - glob[:, i]).abs().mean():.3f}")

    # the metric that matters: does it sound like the target?
    bank = M.mel_bank().to(DEV)
    k = slice(0, n_audio)
    pred = M.decode(out[k], note[k])
    rand = data.sample(n_audio, 99)
    rand["note"] = pred["note"]
    print(f"log-mel distance after re-rendering ({n_audio} examples, lower is better)")
    print(f"  model   {spectral_distance(pred, te['mel'][k], bank, 3):.3f}")
    print(f"  random  {spectral_distance(rand, te['mel'][k], bank, 3):.3f}")
    true = {key: te[key][k].numpy() for key in KEYS}
    print(f"  true    {spectral_distance(true, te['mel'][k], bank, 3):.3f}   (only oscillator phase differs)")

    ex = ROOT / "out" / name
    ex.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        for tag, src in (("target", true), ("predicted", pred)):
            a = data.render({key: src[key][i:i + 1] for key in KEYS}, seed=i)[0]
            wavfile.write(ex / f"{i}_{tag}.wav", data.SR, (a * 0.8 * 32767).astype(np.int16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("model", nargs="?", default="cnn", choices=list(M.MODELS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--fresh", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.model, a.epochs, a.bs, a.lr, a.fresh)
    else:
        evaluate(a.model + ("_fresh" if a.fresh else ""))
