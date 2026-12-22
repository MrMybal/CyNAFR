---
id: troubleshooting
title: Troubleshooting and limits
description: Resolve missing dependencies, silent output, dropped frames and GPU setup problems.
section: Manual
parent: overview
order: 80
revision: 2
---

## CyNNL or compiler not found {#build}

Set `CYNNL_DIR` to a source tree containing `CMakeLists.txt`, version ≥ 0.4.0 and the compatible
0.4 API. For an installed package, enable `CYNAFR_USE_INSTALLED_CYNNL` and set `CMAKE_PREFIX_PATH`.
Use a C++20 compiler environment. Configure with `CYNAFR_ENABLE_VULKAN=OFF` to isolate the CPU build.

## Mouth stays closed {#silence}

Check that PCM is mono floating point, the declared sample rate matches the input, and signal
levels are sensible. Inspect `rmsDb`, `voiceActivity`, `gateGain` and `lastRawOutput()` to distinguish
a low signal from gate closure. Use a trained model. Adjust gate thresholds in a session's
`PostProcessConfig` if your capture level is consistently low. Once the gate opens during speech,
the articulation weights should move; verify channel-name mapping if the rig remains still.

## The face freezes with the mouth open {#frozen}

The audio stopped and nothing followed it. Keep pushing silence while the voice may come back, or
call `flush` at the end of the line. See [end of speech](doc:streaming#end).

## Frames disappear or arrive late {#frames}

Compare `framesProduced` with `framesWritten`. Increase output capacity or reduce input block
size if frames are dropped. Preserve a session across callbacks. Align rendering to
`timeSeconds`, accounting for `latencySeconds()` and your own queues. Use `evaluateClip` when
you need an entire file, including its lookahead-flushed ending.

## Model loading fails {#model}

Inspect the returned status. Truncation, CRC mismatches or malformed sections produce
`InvalidFormat`; foreign front-end constants produce `Unsupported`. Keep the original file,
copy it again or retrain/export with a compatible version. Renaming another model format does
not convert it. See [format version 1](doc:format#validation).

## Vulkan or shader failure {#gpu}

Verify `slangc`, the device's required Vulkan features and your context/queue setup. For an
external-SPIR-V build, distribute the actual compiled files and supply the shader source.
Do not overwrite a weight slot before its previous GPU use finishes. The first training
pipeline creation can take much longer because of driver compilation. Vulkan tests may return
77 to indicate a device-dependent skip; that is not proof of working GPU execution.

## Real voice quality differs from the demo {#quality}

The reference training data is synthetic, and real voice quality has not been measured. Capture
aligned audio/ARKit examples and use the dataset/trainer API for fine-tuning. Keep held-out
speakers and recordings for validation. See [recorded targets](doc:training#recorded).
