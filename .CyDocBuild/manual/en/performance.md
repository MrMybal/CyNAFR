---
id: performance
title: Performance measurements
description: Original synthetic quality, CPU streaming and GPU morphing measurements.
section: Reference
parent: overview
order: 70
revision: 1
---

## Measurement context {#context}

These are the original project measurements, retained for context rather than remeasured for this documentation update. Results depend on hardware, drivers and workload. They do not establish quality on real recorded voices.

Measured on a Ryzen 9 7900X, an RTX 3090 and the 7900X's integrated Radeon (2 CUs), Windows,
MSVC 19.40 Release (`cynafr-bench`, `cynafr-tests-*`).

## Model quality {#quality}

(validation set of 24 unseen synthetic utterances, raw network, 6000 steps):

| trainer | MAE (52 ARKit) | voice activity MAE | worst channel MAE | time |
|---|---|---|---|---|
| CPU (Ryzen 9 7900X), Tiny, W = 32, 160 sequences | 0.0044 | 0.016 | 0.028 | 11.3 s (incl. data) |
| RTX 3090, Tiny, W = 64, 200 sequences | 0.0042 | 0.014 | 0.029 | 2.9 s |
| Radeon iGPU, Tiny, W = 64, 200 sequences | 0.0067 | 0.016 | 0.034 | 4.1 s |

CPU/GPU parity: same loss at step 0 (relative difference 1e-5), loss gradient
equal to 6e-11 (max 5.6e-4), loss curves within 0.2 % over the first 50 steps; after 400 steps the
two models differ by 0.001 (RTX 3090) / 0.012 (Radeon) mean absolute weight.

## CPU streaming {#streaming}

(`CpuAfrSession`, 48 kHz input in 10 ms blocks, one thread):

| preset | speakers | µs / frame | µs / 10 ms block, all speakers (p50 / p99) | one-core load |
|---|---|---|---|---|
| Tiny | 1 | 15.1 | 10.5 / 15.9 | 0.09 % |
| Tiny | 4 | 15.4 | 43 / 63 | 0.37 % |
| Tiny | 16 | 15.4 | 176 / 267 | 1.47 % |
| Balanced | 1 | 19.0 | 14.8 / 17.2 | 0.11 % |
| Balanced | 4 | 19.0 | 60 / 65 | 0.46 % |
| Balanced | 16 | 19.1 | 243 / 264 | 1.83 % |

## GPU morphing {#morphing}

(52 targets, ~20 active channels, GPU timestamps, p50 / p99 ms):

| vertices | normals | RTX 3090 | Radeon iGPU | CPU reference, 1 thread |
|---|---|---|---|---|
| 20 164 | blended deltas | 0.019 / 0.019 | 0.23 / 0.44 | 1.1 |
| 20 164 | recomputed | 0.020 / 0.022 | 0.19 / 0.23 | 0.7 |
| 50 176 | blended deltas | 0.035 / 0.040 | 0.54 / 1.07 | 5.4 |
| 50 176 | recomputed | 0.031 / 0.033 | 0.47 / 1.02 | 3.6 |

## Training throughput {#throughput}

(W = 64 windows × 8 frames per step): Tiny 1550 steps/s (RTX 3090),
1500 (Radeon), 276 on the CPU; Balanced 1615 / 1056 / 81.

Note: the first run on a machine compiles the CyNNL training pipelines in the driver (about 45 s
on the RTX 3090); the driver caches them, later runs create the trainer instantly.
