// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// VkAfrTrainer: GPU batch training of the CyNAFR network with CyNNL 0.4.0's split train API.
// The whole training set (inputs [frames][64], targets [frames][53]) is resident on the GPU; every
// optimizer step is four passes recorded back to back, many steps per submission:
//
//   gather_windows      W windows of T frames -> batch inputs / encoded targets     (CyNAFR kernel)
//   recordTrainForward  network outputs [W*T][53]                                   (CyNNL)
//   velocity_loss_grad  dL/dOutput of L1 + velocity, loss reduced to one float      (CyNAFR kernel)
//   recordTrainBackward backward + Adam + EMA                                       (CyNNL)
//
// Same loss, same target encoding, same window sampler (seeded like CpuAfrTrainer) as the CPU
// trainer: a model trained on the GPU is exported to the same .cynafr file.

#pragma once

#include "cynafr/train/trainer.hpp"
#include "cynafr/vk/shader_source.hpp"

#include "cynnl/core/types.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cynafr::vk {

struct VkAfrTrainerCreateInfo {
    AfrTrainConfig train{};
    uint32_t maxStepsPerSubmit = 32;   // optimizer steps recorded in one command buffer
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;
    bool deterministicReductions = false;
    const IShaderBinarySource* shaderSource = nullptr; // nullptr: embedded SPIR-V
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
};

// Copy of the last step's batch (parity tests).
struct VkAfrBatchSnapshot {
    std::vector<float> inputs;    // [W*T][64]
    std::vector<float> targets;   // [W*T][53] encoded
    std::vector<float> outputs;   // [W*T][53] network outputs of the forward pass
    std::vector<float> dLdOutput; // [W*T][53]
};

class VkAfrTrainer {
public:
    VkAfrTrainer();
    ~VkAfrTrainer();
    VkAfrTrainer(VkAfrTrainer&&) noexcept;
    VkAfrTrainer& operator=(VkAfrTrainer&&) noexcept;
    VkAfrTrainer(const VkAfrTrainer&) = delete;
    VkAfrTrainer& operator=(const VkAfrTrainer&) = delete;

    // `queue` / `pool` (compute-capable, on ctx's device) are used for the synchronous submissions.
    static Result<VkAfrTrainer> create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                       std::shared_ptr<const AfrTrainingSet> set, const VkAfrTrainerCreateInfo& info = {});

    // `steps` optimizer steps on windows drawn by sampleWindows(); returns the loss of the last step.
    Result<float> train(uint32_t steps);
    // `steps` optimizer steps on given windows (steps * W window starts, from set.windowStarts).
    // `losses` (optional, `steps` values) receives the loss of every step (before its update).
    Status trainOnWindows(std::span<const uint32_t> windowStarts, uint32_t steps, std::span<float> losses = {});
    // Same sampler as CpuAfrTrainer::sampleWindows (same seed -> same windows).
    void sampleWindows(std::span<uint32_t> out) noexcept;

    // Weights (master, EMA, Adam state) from / to a CpuNetwork of the same configuration.
    Status uploadNetwork(const cynnl::CpuNetwork& network);
    Status downloadNetwork(cynnl::CpuNetwork& network) const;
    [[nodiscard]] Result<cynnl::CpuNetwork> downloadNetworkCopy() const;
    // Snapshot as a deployable model (same as CpuAfrTrainer::exportModel).
    [[nodiscard]] Result<AfrModel> exportModel(const PostProcessConfig& post = {}, float validationMae = 0.0f) const;
    Status readLastBatch(VkAfrBatchSnapshot& out) const;

    [[nodiscard]] uint32_t stepCount() const noexcept;
    [[nodiscard]] float lastLoss() const noexcept;
    [[nodiscard]] const AfrTrainConfig& config() const noexcept;
    [[nodiscard]] const AfrTrainingSet& trainingSet() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeTrainBackend() const noexcept;
    [[nodiscard]] uint64_t datasetDeviceBytes() const noexcept;
    [[nodiscard]] bool valid() const noexcept { return impl_ != nullptr; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynafr::vk
