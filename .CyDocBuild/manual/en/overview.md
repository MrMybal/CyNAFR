---
id: overview
title: CyNAFR
description: Turn audio into 60 Hz facial animation with CyNAFR 0.1.0.
section: Manual
order: 0
revision: 1
---

## Audio to facial animation {#getting-started}

CyNAFR is a C++20 library for game engines and animation tools. It converts mono PCM into
52 ARKit blendshape weights at 60 Hz using CyNNL 0.4.0. CPU streaming is independent of
Vulkan; GPU morphing and training are optional. A model file is required for useful inference:
creating an untrained model only initializes random weights.

1. [Build the library and command-line tool](doc:build#cpu).
2. [Train a model and export a demo](doc:training#quickstart).
3. [Stream audio into your engine](doc:streaming#session), or [animate a WAV file](doc:training#export).
4. [Apply GPU morph targets](doc:morphing#gpu) when your host uses Vulkan.

## Processing pipeline {#pipeline}

```text
PCM 8–192 kHz → resample 16 kHz → 25 ms Hann window, 60 frames/s
             → 512-point FFT → 26 log-Mel bands → 13 MFCC + RMS dBFS + ZCR
             → five past frames, current frame, 0–2 future frames + emotion
             → 64 inputs → Tiny/Balanced MLP → 52 ARKit + voice activity
             → One-Euro → silence gate → optional procedural blinks → AfrFrame
```

The 52 weights occupy 208 bytes. `AfrFrame` also contains timestamps, voice activity,
gate gain and derived jaw/eye rotations; the whole structure is larger than 208 bytes.
The analysis hop alternates between 267, 267 and 266 samples to produce exactly 60 frames/s.

## Choose a model {#models}

| Preset | Hidden layers | Output |
| --- | --- | --- |
| Tiny | 2 × 32, ReLU | 53 sigmoid values |
| Balanced | 3 × 64, ReLU | 53 sigmoid values |

The five emotion controls are neutral, happy, angry, sad and surprised. The network predicts
52 weights and voice activity, then post-processing stabilizes the result.

## Scope and limitations {#limits}

Training and reported quality measurements use synthetic speech only. Real recorded voice
quality has not been measured. The synthesizer models twelve phoneme classes:
A E I O U M B P F V S SH. Fine tongue and lip motion is limited by the targets they provide.

CyNAFR supplies neither an audio-capture device nor a complete character renderer. Your host
provides audio, a compatible rig, scheduling and GPU resources when needed. See
[performance measurements](doc:performance), [API contracts](doc:api) and [licenses](doc:licenses).
