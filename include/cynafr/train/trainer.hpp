// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// CPU trainer (cynnl::core, split forward / backward):
//   1. forward  : CpuNetwork::infer (master weights) on W windows of T consecutive frames
//   2. host loss: l1VelocityLoss -> dL/dOutput
//   3. backward : CpuNetwork::trainStepFromOutputGrad(dL/dOutput, gradScale = 1) + Adam + EMA
// The GPU trainer (cynafr::vk::VkAfrTrainer) runs the same three steps in one command buffer.

#pragma once

#include "cynafr/core/model.hpp"
#include "cynafr/train/dataset.hpp"
#include "cynafr/train/loss.hpp"

#include "cynnl/core/network.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cynafr {

struct AfrTrainConfig {
    AfrPreset preset = AfrPreset::Tiny;
    uint32_t windowsPerBatch = 32;   // W
    float learningRate = 3e-3f;
    VelocityLossConfig loss{};
    uint64_t seed = 7;               // network initialisation and batch sampling
};

struct AfrEvalReport {
    uint32_t frames = 0;
    float maeArkit = 0.0f;           // mean |pred - gt| over the 52 ARKit weights
    float maeVoice = 0.0f;           // voice activity output
    float maxChannelMae = 0.0f;
    std::array<float, kArkitChannelCount> channelMae{};
    float velocityRmse = 0.0f;       // RMS of (dpred - dgt) between consecutive frames
};

// Raw network (no post-processing) against the targets of a training set.
AfrEvalReport evaluateNetwork(const cynnl::CpuNetwork& network, const AfrTrainingSet& set, bool useEmaWeights = true);

class CpuAfrTrainer {
public:
    CpuAfrTrainer() = default;
    static Result<CpuAfrTrainer> create(const AfrTrainConfig& cfg, std::shared_ptr<const AfrTrainingSet> set);

    // One optimizer step on W random windows; returns the loss (before the update).
    Result<float> step();
    // One step on given windows (first frames, from set.windowStarts): CPU/GPU parity tests.
    Result<float> stepOnWindows(std::span<const uint32_t> windowStarts);
    // Draws W window starts with the trainer's RNG (what step() uses).
    void sampleWindows(std::span<uint32_t> out) noexcept;

    [[nodiscard]] uint32_t stepCount() const noexcept { return steps_; }
    [[nodiscard]] float lastLoss() const noexcept { return lastLoss_; }
    [[nodiscard]] const AfrTrainConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const AfrTrainingSet& trainingSet() const noexcept { return *set_; }
    [[nodiscard]] cynnl::CpuNetwork& network() noexcept { return net_; }
    [[nodiscard]] const cynnl::CpuNetwork& network() const noexcept { return net_; }

    // Snapshot as a deployable model (copy of the network through the .cynnl image).
    Result<AfrModel> exportModel(const PostProcessConfig& post = {}, float validationMae = 0.0f) const;

private:
    AfrTrainConfig cfg_{};
    std::shared_ptr<const AfrTrainingSet> set_;
    cynnl::CpuNetwork net_;
    cynnl::CpuInferWorkspace ws_;
    cynnl::Rng rng_{7};
    std::vector<float> batchIn_, batchTgt_, pred_, dPred_;
    std::vector<uint32_t> windows_;
    uint32_t steps_ = 0;
    float lastLoss_ = 0.0f;
};

// Gathers W windows of T frames (inputs [W*T][64], targets [W*T][53] encoded with encodeTarget)
// from a training set.
void gatherWindows(const AfrTrainingSet& set, std::span<const uint32_t> windowStarts, std::span<float> inputs,
                   std::span<float> targets) noexcept;

// Copy of a network (serialize + deserialize, EMA and master weights included).
Result<cynnl::CpuNetwork> cloneNetwork(const cynnl::CpuNetwork& network);

} // namespace cynafr
