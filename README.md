# 3osc guesser

A tiny 3-oscillator synth, and a small neural net that hears a note and guesses the knobs.

**[Try it in your browser](https://areynaldo.com/3osc/)**

## Run it

Python with numpy, scipy and PyTorch. [Zig](https://ziglang.org) builds the fast renderer.

```sh
python demo.py                          # hear the synth (out/*.wav)
python gen.py                           # make the datasets
python train.py train hybrid --fresh 64 # train on fresh sounds
python predict.py sound.wav 48          # guess the knobs (48 = MIDI note)
```

## What's inside

| file | |
|---|---|
| `synth.py` | the synth, readable version |
| `render.c` | the same, fast, for training data |
| `data.py` | knob ranges and sampling |
| `model.py` | spectrogram, models, loss |
| `web/` | browser demo (WASM + ONNX) |

## Results

1024 unseen sounds. Distance compares spectrograms of the target and the re-rendered guess (lower is better, about 0.09 is the floor).

| model | waveform | distance |
|---|---|---|
| CNN, 65k fixed sounds | 83% | 0.216 |
| CNN, fresh sounds | 90% | 0.199 |
| Transformer, fresh | 77% | 0.201 |
| **CNN + attention, fresh** | **89%** | **0.162** |

One run each.

## Limits

Only this synth, one note held 1.5 s, clean audio. Noise or a late start breaks it.
