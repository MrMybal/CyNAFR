// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/train/loss.hpp"

#include <cmath>
#include <limits>

namespace cynafr {

float l1VelocityLoss(std::span<const float> pred, std::span<const float> target, std::span<float> dPred,
                     uint32_t windowCount, uint32_t windowLength, uint32_t dim, const VelocityLossConfig& cfg) noexcept {
    const uint64_t n = static_cast<uint64_t>(windowCount) * windowLength;
    const uint64_t total = n * dim;
    if (windowCount == 0u || windowLength == 0u || dim == 0u || pred.size() < total || target.size() < total ||
        (!dPred.empty() && dPred.size() < total)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const uint64_t pairs = static_cast<uint64_t>(windowCount) * (windowLength - 1u);
    const double l1Scale = static_cast<double>(cfg.l1Weight) / static_cast<double>(total);
    const double velScale = pairs > 0u ? static_cast<double>(cfg.velocityWeight) / (static_cast<double>(pairs) * dim) : 0.0;
    const bool grad = !dPred.empty();
    double l1 = 0.0, vel = 0.0;
    for (uint64_t i = 0; i < total; ++i) {
        const double d = static_cast<double>(pred[i]) - target[i];
        l1 += std::abs(d);
        if (grad) {
            dPred[i] = static_cast<float>(l1Scale * (d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0)));
        }
    }
    for (uint32_t w = 0; w < windowCount; ++w) {
        for (uint32_t t = 1; t < windowLength; ++t) {
            const uint64_t cur = (static_cast<uint64_t>(w) * windowLength + t) * dim;
            const uint64_t prev = cur - dim;
            for (uint32_t c = 0; c < dim; ++c) {
                const double r = (static_cast<double>(pred[cur + c]) - pred[prev + c]) -
                                 (static_cast<double>(target[cur + c]) - target[prev + c]);
                vel += r * r;
                if (grad) {
                    const double g = 2.0 * velScale * r;
                    dPred[cur + c] = static_cast<float>(dPred[cur + c] + g);
                    dPred[prev + c] = static_cast<float>(dPred[prev + c] - g);
                }
            }
        }
    }
    return static_cast<float>(l1Scale * l1 + velScale * vel);
}

} // namespace cynafr
