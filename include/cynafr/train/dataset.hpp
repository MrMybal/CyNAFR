// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Training data: sequences of 60 Hz frames (15 base audio features + 53 targets) and the
// assembled, normalised network inputs used by the CPU and GPU trainers.

#pragma once

#include "cynafr/core/frontend.hpp"
#include "cynafr/core/synth.hpp"
#include "cynafr/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynafr {

struct AfrSequence {
    uint32_t firstFrame = 0;
    uint32_t frameCount = 0;
    EmotionVector emotion{};
};

struct AfrDataset {
    uint32_t frameCount = 0;
    std::vector<float> baseFeatures; // frameCount * kBaseFeatureDim
    std::vector<float> targets;      // frameCount * kNetworkOutputDim
    std::vector<AfrSequence> sequences;
};

struct SynthDatasetConfig {
    uint32_t sequenceCount = 200;
    float minDurationS = 2.0f;
    float maxDurationS = 4.0f;
    bool multiEmotion = true;       // otherwise every sequence is Neutral
    float minEmotionIntensity = 0.6f;
    uint32_t renderSampleRate = kInternalSampleRate; // rendered at this rate, resampled to 16 kHz
    uint64_t seed = 1;
};

// Synthesises (in parallel through cynnl::parallelFor, i.e. the host IParallelExecutor if any)
// and analyses `sequenceCount` random utterances.
Result<AfrDataset> buildSyntheticDataset(const SynthDatasetConfig& cfg);
Result<AfrDataset> datasetFromUtterances(std::span<const SynthUtterance> utterances,
                                         uint32_t renderSampleRate = kInternalSampleRate);

// Appends one recorded sequence: 16 kHz mono audio and per-frame targets (frames * 53, frames =
// analysisFrameCount(pcm16k.size()); extra targets are ignored, missing ones are an error).
Status appendSequence(AfrDataset& dataset, std::span<const float> pcm16k, std::span<const float> targets,
                      const EmotionVector& emotion);

// Converts audio of any rate to 16 kHz (windowed sinc, flushed so the length is exact).
Result<std::vector<float>> resampleTo16k(std::span<const float> pcm, uint32_t sampleRate);

struct AfrTrainingSet {
    uint32_t lookahead = 2;
    uint32_t windowLength = 8;       // consecutive frames per training window (velocity loss)
    uint32_t frameCount = 0;
    std::vector<float> inputs;       // frameCount * kNetworkInputDim (normalised)
    std::vector<float> targets;      // frameCount * kNetworkOutputDim
    std::vector<uint32_t> windowStarts; // valid first frames of a window (inside one sequence)
    FeatureNormalization normalization = FeatureNormalization::identity();
};

// Mean / inverse standard deviation of the audio inputs over the dataset.
FeatureNormalization computeNormalization(const AfrDataset& dataset, uint32_t lookahead);
// Builds inputs with `norm` (nullptr: computeNormalization()).
Result<AfrTrainingSet> makeTrainingSet(const AfrDataset& dataset, uint32_t lookahead, uint32_t windowLength,
                                       const FeatureNormalization* norm = nullptr);

} // namespace cynafr
