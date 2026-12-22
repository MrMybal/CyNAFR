---
id: format
title: The .cynafr model format
description: Version 1 binary layout, feature normalization and validation rules.
section: Reference
parent: api
order: 60
revision: 2
---

A `.cynafr` file holds everything a `CpuAfrSession` needs to animate a face from audio: the CyNNL
network, the normalisation of its audio inputs, the default post-processing, and metadata that
pins the audio front end the network was trained with. Reader and writer: `cynafr::AfrModel`
(`include/cynafr/core/model.hpp`, `src/core/model.cpp`).

All integers and floats are **little-endian**; floats are IEEE-754 binary32. Every CRC is the
CRC-32 (ISO-HDLC, polynomial 0xEDB88320, init and final XOR 0xFFFFFFFF), i.e. `cynnl::crc32`.

## Layout {#layout}

```
offset 0     CynafrFileHeader              64 bytes
offset 64    CynafrSectionEntry[5]          5 x 32 bytes
             (zero padding to a multiple of 64)
             section payloads, each starting on a 64-byte boundary, zero padded
             totalFileSize = end of the last padded payload
```

### Header (64 bytes) {#header}

| offset | type | field | value |
|---|---|---|---|
| 0 | char[8] | magic | `"CYNAFR\0\n"` |
| 8 | u32 | formatVersion | 1 (readers require equality) |
| 12 | u32 | flags | 0 |
| 16 | u32 | headerSize | 64 |
| 20 | u32 | sectionCount | 5 |
| 24 | u64 | totalFileSize | size of the file in bytes (at most 256 MiB) |
| 32 | u32 | payloadCrc32 | CRC-32 of bytes `[64, totalFileSize)` (section table + payloads + padding) |
| 36 | u32 | headerCrc32 | CRC-32 of bytes `[0, 36)` |
| 40 | u8[24] | reserved | 0 |

### Section entry (32 bytes) {#entry}

| offset | type | field |
|---|---|---|
| 0 | char[4] | tag: `META`, `NORM`, `POST`, `CHAN`, `NNET` |
| 4 | u32 | flags (0) |
| 8 | u64 | offset (multiple of 64, inside the file, after the table) |
| 16 | u64 | byteSize |
| 24 | u32 | crc32 of the payload |
| 28 | u32 | reserved (0) |

Each tag appears exactly once. Sections may not overlap.

## Sections {#sections}

### `META` (64 bytes) {#meta}

| offset | type | field | version 1 value |
|---|---|---|---|
| 0 | u32 | preset | 0 = Tiny (2 x 32), 1 = Balanced (3 x 64) |
| 4 | u32 | lookahead | future frames seen by the network, 0..2 |
| 8 | u32 | sampleRate | 16000 |
| 12 | u32 | frameRate | 60 |
| 16 | u32 | inputDim | 64 |
| 20 | u32 | outputDim | 53 (52 ARKit + voice activity) |
| 24 | u32 | channelCount | 52 |
| 28 | u32 | emotionCount | 5 |
| 32 | u32 | baseFeatureDim | 15 |
| 36 | u32 | melBands | 26 |
| 40 | u32 | mfccCount | 13 |
| 44 | u32 | fftSize | 512 |
| 48 | u32 | windowSamples | 400 |
| 52 | u32 | trainedSteps | informative |
| 56 | f32 | trainLoss | informative |
| 60 | f32 | validationMae | informative |

A reader rejects (`Unsupported`) a file whose front-end constants differ from its own: the
network would see features it was not trained on.

### `NORM` (432 bytes) {#norm}

`mean[54]` then `invStd[54]` (f32): the network input `i < 54` is `(x_i - mean_i) * invStd_i`.
Every value is finite and every `invStd` is positive. Inputs 54..63 (emotion, padding) are not
normalised.

Network input layout (64 floats, `include/cynafr/core/types.hpp`):

| range | content |
|---|---|
| 0..14 | current frame: MFCC c0..c12, RMS dBFS, ZCR |
| 15..29 | least-squares slope of the 15 features over frames t-2 .. t+lookahead |
| 30..37 | mean of the key features (c0..c5, RMS, ZCR) of past frames t-5 .. t-3 |
| 38..45 | mean of the key features of past frames t-2 .. t-1 |
| 46..53 | mean of the key features of frames t+1 .. t+lookahead (frame t when lookahead = 0) |
| 54..58 | emotion vector (neutral, happy, angry, sad, surprised), each in [0, 1] |
| 59..63 | 0 |

### `POST` (64 bytes) {#post}

| offset | type | field |
|---|---|---|
| 0 | u32 | flags: bit 0 One-Euro filter, bit 1 silence gate, bit 2 auto-blink (other bits 0) |
| 4 | f32 | One-Euro minCutoffHz |
| 8 | f32 | One-Euro beta |
| 12 | f32 | One-Euro derivativeCutoffHz |
| 16 | f32 | gate threshold dBFS |
| 20 | f32 | gate voice-activity threshold |
| 24 | u32 | gate hold frames |
| 28 | u32 | gate attack frames |
| 32 | u32 | gate release frames |
| 36 | f32 | blink min interval (s) |
| 40 | f32 | blink max interval (s) |
| 44 | f32 | blink close time (s) |
| 48 | f32 | blink hold time (s) |
| 52 | f32 | blink open time (s) |
| 56 | u64 | blink random seed |

All floats are finite, both cut-offs are > 0, beta is >= 0 and the three gate frame counts are at
most 600 (`cynafr::validatePostProcessConfig`).

### `CHAN` {#chan}

The 52 ARKit channel names in output order, each followed by `'\n'` (`eyeBlinkLeft\n...tongueOut\n`).
Version 1 requires the canonical order of `cynafr::ArkitChannel`; the table lets tools map outputs
to a rig by name without linking CyNAFR.

### `NNET` {#nnet}

A CyNNL 0.4 `.cynnl` network image (`cynnl::serializeNetwork`, master and EMA weights), with
`LossType::External`, Identity(64) encoding, ReLU hidden layers and a Sigmoid output of 53 values.
The network outputs `y` are decoded with the output margin `m = 0.01`:
`w = clamp((y - m) / (1 - 2m), 0, 1)`.

## Validation order (reader) {#validation}

1. size >= 64 and <= 256 MiB; magic; `formatVersion == 1`; `headerSize == 64`; `sectionCount == 5`;
   `totalFileSize == file size`; header CRC; payload CRC;
2. section table: known tags, each once, aligned offsets inside the file, no overlap, per-section CRC;
3. `META`, `NORM`, `POST` sizes; front-end constants; `CHAN` table; finite `NORM`; `POST` ranges;
4. `NNET` through `cynnl::deserializeNetwork` (its own CRC and validation), dimensions 64 -> 53.

Any failure returns `InvalidFormat` (or `Unsupported` for a foreign front end); nothing is
partially loaded. `AfrModel::save` writes to `<path>.tmp` and renames it, so a crash never leaves a
truncated model behind.
