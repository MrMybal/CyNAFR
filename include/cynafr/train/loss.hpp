// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Combined L1 + temporal velocity loss on windows of consecutive frames:
//
//   N = W * T samples (W windows of T frames), D outputs, P = W * (T - 1) frame pairs
//   L = a / (N D) * sum |p - g|  +  b / (P D) * sum_{t >= 1} ((p_t - p_{t-1}) - (g_t - g_{t-1}))^2
//
// dL/dp (written to dPred) is exact (sign(0) = 0); it is fed to CyNNL's split backward
// (CpuNetwork::trainStepFromOutputGrad / VkNetwork::recordTrainBackward) with gradScale = 1.

#pragma once

#include <cstdint>
#include <span>

namespace cynafr {

struct VelocityLossConfig {
    float l1Weight = 1.0f;
    float velocityWeight = 4.0f;
};

// pred / target / dPred: [W * T][D] row-major, window w = rows [w * T, (w + 1) * T).
// dPred may be empty. Returns L (NaN on a size mismatch).
float l1VelocityLoss(std::span<const float> pred, std::span<const float> target, std::span<float> dPred,
                     uint32_t windowCount, uint32_t windowLength, uint32_t dim,
                     const VelocityLossConfig& cfg = {}) noexcept;

} // namespace cynafr
