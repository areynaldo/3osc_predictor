"""Log-mel frontend, three small models and the oscillator-order-free loss."""
from itertools import permutations

import torch
import torch.nn.functional as F
from torch import nn

from data import GLOBAL, NOTES, SR, WAVES

N_FFT, HOP, N_MELS = 2048, 256, 128
FRAMES = 1 + 2 * SR // HOP
OSC_OUT = len(WAVES) + 3 + 3        # wave logits, octave logits, level/pw/cents
N_OUT = 3 * OSC_OUT + len(GLOBAL)
LOG_LO, LOG_HI = -5.0, 3.0


def mel_bank():
    mel = lambda f: 2595 * torch.log10(1 + f / 700)
    pts = torch.linspace(float(mel(torch.tensor(30.0))), float(mel(torch.tensor(SR / 2.0))), N_MELS + 2)
    hz = 700 * (10 ** (pts / 2595) - 1)
    f = torch.linspace(0, SR / 2, N_FFT // 2 + 1)[:, None]
    up = (f - hz[:-2]) / (hz[1:-1] - hz[:-2])
    down = (hz[2:] - f) / (hz[2:] - hz[1:-1])
    return torch.minimum(up, down).clamp(min=0)           # (bins, mels)


def logmel(audio, bank):
    """(B, samples) float -> (B, N_MELS, FRAMES) uint8, compact enough for RAM."""
    # Truncate to 16 bits here, for every caller: this noise sets the level of
    # the quiet cells, so it must match the cached data (int16) everywhere.
    # The 1e-6 keeps already-int16 audio from dropping a step.
    audio = (audio * 32767 * (1 + 1e-6)).trunc() / 32767
    win = torch.hann_window(N_FFT, device=audio.device)
    s = torch.stft(audio, N_FFT, HOP, window=win, return_complex=True).abs()
    m = torch.log10(s.transpose(1, 2) @ bank + 1e-5).transpose(1, 2)
    return ((m - LOG_LO) / (LOG_HI - LOG_LO)).clamp(0, 1).mul(255).round().byte()


class Head(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.note = nn.Embedding(NOTES[1] - NOTES[0] + 1, 64)
        self.net = nn.Sequential(nn.Linear(dim + 64, 512), nn.GELU(), nn.Dropout(0.05),
                                 nn.Linear(512, 512), nn.GELU(), nn.Linear(512, N_OUT))

    def forward(self, h, note):
        return self.net(torch.cat([h, self.note(note - NOTES[0])], 1))


class CNN(nn.Module):
    """2D convs over the spectrogram.

    The second input channel holds each bin's frequency: convolutions are
    shift-invariant, but cutoff and pitch are about *where* energy is.
    """

    def __init__(self, ch=(32, 64, 128, 192)):
        super().__init__()
        layers, c_in = [], 2
        for c in ch:
            layers += [nn.Conv2d(c_in, c, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(c), nn.GELU(),
                       nn.Conv2d(c, c, 3, padding=1, bias=False),
                       nn.BatchNorm2d(c), nn.GELU()]
            c_in = c
        self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((8, 11)),
                                  nn.Conv2d(c_in, 24, 1), nn.GELU(), nn.Flatten())
        self.head = Head(24 * 8 * 11)

    def forward(self, x, note):
        freq = torch.linspace(-1, 1, x.shape[1], device=x.device)
        freq = freq[None, :, None].expand_as(x)
        return self.head(self.body(torch.stack([x, freq], 1)), note)


class Transformer(nn.Module):
    """Each token is a short slice of time holding the whole spectrum.

    Attention then relates onset, sustain and release for the envelopes.
    """

    def __init__(self, dim=192, depth=4, heads=6):
        super().__init__()
        self.embed = nn.Conv1d(N_MELS, dim, 5, stride=2, padding=2)
        self.pos = nn.Parameter(torch.randn(1, (FRAMES + 1) // 2 + 1, dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.0, "gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, nn.LayerNorm(dim),
                                         enable_nested_tensor=False)
        self.head = Head(dim)

    def forward(self, x, note):
        t = self.embed(x).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(x), -1, -1), t], 1) + self.pos
        return self.head(self.enc(t)[:, 0], note)


class Hybrid(nn.Module):
    """CNN stem for local shapes, then attention across time.

    The stem shrinks frequency 16x but time only 2x, so envelopes keep their
    resolution. Each token is one time step with all its frequency features.
    """

    def __init__(self, dim=192, depth=4, heads=6):
        super().__init__()
        layers, c_in = [], 2
        for c, stride in ((32, (2, 2)), (64, (2, 1)), (96, (2, 1)), (128, (2, 1))):
            layers += [nn.Conv2d(c_in, c, 3, stride=stride, padding=1, bias=False),
                       nn.BatchNorm2d(c), nn.GELU()]
            c_in = c
        self.stem = nn.Sequential(*layers)
        self.embed = nn.Linear(c_in * N_MELS // 16, dim)
        self.pos = nn.Parameter(torch.randn(1, (FRAMES + 1) // 2 + 1, dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.0, "gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth, nn.LayerNorm(dim),
                                         enable_nested_tensor=False)
        self.head = Head(dim)

    def forward(self, x, note):
        freq = torch.linspace(-1, 1, x.shape[1], device=x.device)
        freq = freq[None, :, None].expand_as(x)
        h = self.stem(torch.stack([x, freq], 1))          # (B, C, mels/16, T/2)
        t = self.embed(h.flatten(1, 2).transpose(1, 2))
        t = torch.cat([self.cls.expand(len(x), -1, -1), t], 1) + self.pos
        return self.head(self.enc(t)[:, 0], note)


MODELS = {"cnn": CNN, "transformer": Transformer, "hybrid": Hybrid}


def prepare(mel_u8):
    return mel_u8.float() / 127.5 - 1.0


def split(out):
    osc = out[:, :3 * OSC_OUT].reshape(-1, 3, OSC_OUT)
    w, o = len(WAVES), len(WAVES) + 3
    return (osc[..., :w], osc[..., w:o], osc[..., o:].sigmoid(),
            out[:, 3 * OSC_OUT:].sigmoid())


def loss_fn(out, wave, octave, osc, glob):
    """The 3 oscillators are interchangeable, so score every assignment of
    predicted slots to true oscillators and keep the cheapest.

    Returns (loss, best permutation per example).
    """
    wl, ol, cont, g = split(out)
    ce = lambda logits, y: -logits.log_softmax(-1).gather(
        -1, y[:, None, :].expand(-1, 3, -1))          # (B, pred, true)
    diff = (cont[:, :, None] - osc[:, None]).abs()    # (B, pred, true, 3)
    square = (wave == WAVES.index("square"))[:, None]  # pw only matters here
    cost = (0.5 * ce(wl, wave) + 0.5 * ce(ol, octave)
            + 2.0 * diff[..., 0] + diff[..., 1] * square + 0.5 * diff[..., 2])
    perms = torch.tensor(list(permutations(range(3))), device=out.device)
    total = cost[:, perms, torch.arange(3, device=out.device)].sum(-1)   # (B, 6)
    best, idx = total.min(1)
    return (best / 3).mean() + 4.0 * (g - glob).abs().mean(), perms[idx]


def decode(out, note):
    """Network output -> the parameter dict used by data.render."""
    wl, ol, cont, g = split(out.float())
    n = lambda t: t.cpu().numpy()
    return {"wave": n(wl.argmax(-1)), "octave": n(ol.argmax(-1)),
            "osc": n(cont), "glob": n(g), "note": n(note)}
