---
id: api
title: Public API contracts
description: Public includes, key signatures, inputs, outputs and ownership rules.
section: Reference
parent: overview
kind: api
order: 50
revision: 2
---

## Models {#model}

Include `<cynafr/core/model.hpp>` and link `cynafr::core`.

```cpp
static Result<AfrModel> AfrModel::load(const std::filesystem::path& path);
static Result<AfrModel> AfrModel::deserialize(std::span<const uint8_t> bytes);
Status AfrModel::save(const std::filesystem::path& path) const;
Result<std::vector<uint8_t>> AfrModel::serialize() const;
Status AfrModel::inferRaw(std::span<const float> inputs,
                         std::span<float> outputs, uint32_t count) const;
```

`load` and `deserialize` return a model only after complete validation. `save` writes a temporary
file then renames it. `inferRaw` consumes `count × 64` normalized inputs and produces `count × 53`
decoded outputs before post-processing. It allocates scratch memory per call; use a session on
the audio thread. `create(info, seed)` creates an untrained model. `fromNetwork` and `serialize`
apply the checks of a file to the normalization and settings: no saved model is refused by `load`. See [file format](doc:format).

## Streaming and offline output {#session}

Include `<cynafr/core/session.hpp>` or `<cynafr/core/offline.hpp>`.

```cpp
static Result<CpuAfrSession> CpuAfrSession::create(
    std::shared_ptr<const AfrModel> model, const AfrSessionConfig& cfg = {});
AfrPushResult CpuAfrSession::pushAudioAndEval(
    std::span<const float> pcm, std::span<AfrFrame> out) noexcept;
AfrPushResult CpuAfrSession::flush(std::span<AfrFrame> out) noexcept;
uint32_t CpuAfrSession::maxFlushFrames() const noexcept;
Result<std::vector<AfrFrame>> evaluateClip(
    std::shared_ptr<const AfrModel> model, std::span<const float> pcm,
    const AfrSessionConfig& cfg = {});
Status writeFramesCsv(const std::filesystem::path& path, std::span<const AfrFrame> frames);
```

The session owns preallocated mutable DSP state and shares a constant model. `out` contains
the latest available frames when too small; check both counters in `AfrPushResult`.
`flush` ends a line: it streams silence until the mouth is closed, at most `maxFlushFrames()` frames.
`evaluateClip` returns an allocated vector and flushes lookahead. Both use `cfg.inputSampleRate`.
`AfrFrame` provides 52 weights, time/index, voice activity, RMS, gate and derived rotations.
See [streaming](doc:streaming#buffers) and [end of speech](doc:streaming#end).

## Datasets and training {#training}

Include `<cynafr/train/dataset.hpp>` and `<cynafr/train/trainer.hpp>`, link `cynafr::train`.

```cpp
Status appendSequence(AfrDataset& dataset, std::span<const float> pcm16k,
                      std::span<const float> targets, const EmotionVector& emotion);
Result<AfrTrainingSet> makeTrainingSet(const AfrDataset& dataset,
    uint32_t lookahead, uint32_t windowLength, const FeatureNormalization* norm = nullptr);
static Result<CpuAfrTrainer> CpuAfrTrainer::create(
    const AfrTrainConfig& cfg, std::shared_ptr<const AfrTrainingSet> set);
Result<float> CpuAfrTrainer::step();
Result<AfrModel> CpuAfrTrainer::exportModel(
    const PostProcessConfig& post = {}, float validationMae = 0.0f) const;
```

`appendSequence` takes mono 16 kHz audio and at least `analysisFrameCount(pcm16k.size()) × 53`
target floats; missing target frames are an error. `makeTrainingSet` computes normalization
when `norm` is null, otherwise reuses it. Windows stay within a sequence. `step` returns loss
before the update. `exportModel` snapshots the trained network with normalization and metadata.

## Vulkan interfaces {#vulkan}

Include `<cynafr/vk/facial_morph.hpp>` or `<cynafr/vk/gpu_trainer.hpp>` and link `cynafr::vk`.
`VkFacialMorph::create` returns a move-only owner of mesh/output buffers; `setWeights` and
both `recordApply` overloads return `Status`. Output slices remain owned by the object.
`VkAfrTrainer` provides GPU batch training using the host context and CyNNL split passes.
Neither interface transfers device ownership. See [morphing](doc:morphing#gpu).

## Shared vocabulary {#types}

`Result<T>`, `Status` and `StatusCode` are CyNNL aliases. Check results before accessing their values.
`ArkitWeights` contains 52 floats; `EmotionVector` contains 5. `emotionOneHot` constructs a
control vector, and `arkitChannelNames()` gives the output ordering. Public Slang module `cynafr`
defines GPU morph helpers. This reference presents contracts rather than implementation listings.
