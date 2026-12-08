---
id: training
title: Train and export animation
description: Train a synthetic model, animate a WAV recording or supply captured targets.
section: Manual
parent: overview
order: 30
revision: 1
---

## Train your first model {#quickstart}

Build `cynafr-train`, then run it from its executable directory or supply its full path:

```sh
cynafr-train --backend cpu --preset tiny --sequences 200 --steps 6000 --out face.cynafr
```

The result is a `.cynafr` model containing its network, audio normalization and post-processing
defaults. For a demo clip and matching curves, also pass `--export-wav demo.wav --export-csv demo.csv`.
The output WAV is 16-bit PCM. The training data is generated locally by the formant synthesizer.

## Command-line options {#options}

| Option | Default / meaning |
| --- | --- |
| `--backend auto\|gpu\|cpu` | auto; use a GPU when available in a Vulkan build |
| `--preset tiny\|balanced` | tiny; 2 × 32 or 3 × 64 hidden units |
| `--sequences N`, `--validation N` | 200 training / 24 validation utterances |
| `--steps N` | 6000 optimizer steps |
| `--batch W` | 32 CPU / 64 GPU windows per step |
| `--window T` | 8 consecutive frames per window; at least 2 |
| `--lr X` | Adam learning rate 0.004 |
| `--lookahead L` | 2 future frames; range 0–2 |
| `--seed S` | 1; dataset and initialization seed |
| `--device NAME` | Vulkan device-name filter |
| `--out FILE` | `cynafr_model.cynafr` |
| `--emotion NAME` | neutral; also happy, angry, sad, surprised |
| `--log-every N` | 500 steps |

Use `--backend auto` or `--backend gpu` with the Vulkan executable for GPU training. The first
driver pipeline compilation may take substantially longer than later cached runs.

## Animate a recording {#export}

```sh
cynafr-train --model face.cynafr --wav line.wav --export-csv line.csv --emotion happy
```

`--model` skips training. WAV input supports integer PCM 8/16/24/32-bit and float 32/64-bit;
multiple channels are averaged to mono. It does not decode MP3 or compressed WAV.
CSV contains `frame,time_s,voice_activity,rms_db,gate` followed by all 52 canonical channel names.
Import curves by name into your DCC or engine; CyNAFR does not ship a DCC importer.

For C++ offline evaluation, call `evaluateClip(model, pcm, config)`, then `writeFramesCsv`.
It flushes lookahead with silence and returns frames whose center lies inside the clip.

## Synthetic targets and loss {#loss}

The synthesizer combines a Rosenberg glottal source, Klatt formant cascade, fricative noise,
plosive phases and nasal murmur. Five emotions vary pitch, loudness and expressions. It supplies
aligned targets with anticipation and co-articulation. The loss is
`L1 + 4 × ((p_t − p_(t−1)) − (g_t − g_(t−1)))²` over consecutive frames. Sigmoid targets use
the margin [0.01, 0.99] and inference decodes them back to [0, 1].

CPU training uses forward inference, host loss and `trainStepFromOutputGrad`. GPU training uses
`recordTrainForward`, `velocity_loss_grad` and `recordTrainBackward`. `VkAfrTrainer` initializes
a `CpuNetwork` with the chosen seed and uploads it using `VkNetwork::uploadFromCpu`; a separately
GPU-initialized network converged more slowly in the original measurements.

## Supply recorded targets {#recorded}

The CLI trains on synthetic speech. To train on captured recordings, use the C++ dataset API:
resample audio to 16 kHz, then call `appendSequence` with one 53-value target vector per analysis
frame (52 ARKit plus voice activity). Supply at least `analysisFrameCount(pcm16k.size())` frames.
Align capture timestamps to audio analysis centers and keep training/validation sequences separate.

Use `makeTrainingSet` to build normalized windows. Reuse training normalization for validation,
then create `CpuAfrTrainer` or `VkAfrTrainer` and export a model. See [API contracts](doc:api#training).
