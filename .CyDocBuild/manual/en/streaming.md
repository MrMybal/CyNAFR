---
id: streaming
title: Stream audio to a facial rig
description: Create a speaker session, supply PCM blocks and consume timestamped ARKit poses.
section: Manual
parent: overview
order: 20
revision: 2
---

## Create one session per speaker {#session}

Link `cynafr::core`. Supply a trained `.cynafr` file and mono floating-point PCM at the rate
specified in `AfrSessionConfig` (8–192 kHz). Downmix multichannel input in your host.

```cpp
#include <cynafr/core/session.hpp>
#include <utility>

int animate(std::span<const float> pcm) {
    auto loaded = cynafr::AfrModel::load("face.cynafr");
    if (!loaded) return 1;
    auto model = std::make_shared<const cynafr::AfrModel>(std::move(loaded).value());
    auto created = cynafr::CpuAfrSession::create(model, {.inputSampleRate = 48000});
    if (!created) return 2;
    auto session = std::move(created).value();
    std::array<cynafr::AfrFrame, 8> frames;
    auto result = session.pushAudioAndEval(pcm, frames);
    for (uint32_t i = 0; i < result.framesWritten; ++i) {
        // Send frames[i].weights to your rig, in arkitChannelNames() order.
    }
    return 0;
}
```

This example evaluates one block. For continuous audio, keep the same session and output buffer
between callbacks. Load/create outside the real-time callback. Handle failed `Result` values
before using `value()` and log their status outside the audio thread.

## Buffers and scheduling {#buffers}

`pushAudioAndEval` allocates no heap memory after creation. It evaluates every complete analysis
frame even if your output span is too small. `framesProduced` counts evaluated frames;
`framesWritten` counts copied frames. If capacity is insufficient, only the most recent frames
are copied. Size the output span for the largest input block, including possible buffered output.

A NaN or infinite sample is heard as 0 and finite ones are limited to ±1e6, so a corrupted block
never gives a non-finite level or weight.

A session holds mutable history and post-processing state: use separate sessions per speaker
and synchronize host access to each session. A shared `const AfrModel` may be reused across
independent sessions and threads. Transfer produced poses to the rendering thread using your
host's synchronization; the library does not own that queue.

## Pauses and end of speech {#end}

Poses follow the audio by `latencySeconds()`, and the silence gate needs silence to close. If the
blocks simply stop, the last frames never come out and the face **keeps its last pose, mouth open**.

- **While the voice may come back** (open microphone, pause, voice detection, lost packets), keep
  pushing blocks of zeros at the usual pace. Automatic blinks need them too: they come from the stream.
- **At the end of a line**, call `flush`. It adds the silence itself and stops when the last sounds
  are out and the mouth is closed.

```cpp
std::vector<cynafr::AfrFrame> tail(session.maxFlushFrames()); // allocate it with the session
auto end = session.flush(tail);
// Play tail[0 .. end.framesWritten) by timeSeconds, then, before the next line:
session.reset();
```

`flush` allocates nothing and returns all its frames at once: 15 to 20 of them, a third of a second,
with the default gate. Play them by `timeSeconds`; applying only the last one shuts the mouth abruptly.
A second `flush` does nothing until new audio comes. Without `reset`, the stream goes on after the
added silence and `timeSeconds` includes it. With the gate disabled, `flush` stops when the network
hears only silence: the mouth then has the pose that the model gives to silence.

## Timing and emotion {#timing}

`AfrFrame::timeSeconds` is the analysis-window center in the input timeline, and `index` is its
analysis-frame index. Algorithmic latency is half the analysis window, lookahead and resampling:
about 46 ms at 48 kHz with lookahead 2. Call `latencySeconds()` for the session's value; your
audio blocks, queues and renderer add their own latency.

```cpp
session.setEmotion(cynafr::emotionOneHot(cynafr::Emotion::Happy, 0.7f));
```

Use `reset()` when starting a new unrelated stream. Keep model parameters unchanged while
sessions use the model. The output also provides `jawPitch`, `jawYaw`, `eyeLeft` and `eyeRight`
in radians, derived from the weights; map axes and signs to your rig convention.

## Stabilization {#postprocess}

Defaults enable One-Euro filtering and silence gating; automatic blinking is **disabled by default**.
The filter uses 1.2 Hz minimum cutoff, beta 6 and 1 Hz derivative cutoff. The gate uses −48 dBFS,
voice threshold 0.3, hold 10 frames, attack 1 and release 4. It closes articulation channels to
exact zero after hold/release, while expression and optional blinks can remain active.

Override `AfrSessionConfig::post` to customize `PostProcessConfig`, including `enableAutoBlink`.
`create` returns `InvalidArgument` for settings outside the ranges of `validatePostProcessConfig`:
finite numbers, cut-offs > 0, beta ≥ 0, at most 600 frames for hold, attack and release.
`lastRawOutput()` exposes the latest decoded network output before stabilization. See
[troubleshooting](doc:troubleshooting#silence) if the mouth remains closed during speech.
