// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// One-Euro filter written from the published equations:
//   alpha(fc) = 1 / (1 + tau / Te),  tau = 1 / (2 pi fc),  Te = 1 / rate
//   dx_hat = lowpass(rate * (x - x_prev), alpha(dcutoff))
//   fc     = minCutoff + beta * |dx_hat|
//   x_hat  = lowpass(x, alpha(fc))

#include "cynafr/core/postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace cynafr {

float OneEuroFilter::alpha(float cutoffHz, float rateHz) noexcept {
    const float tau = 1.0f / (2.0f * std::numbers::pi_v<float> * std::max(cutoffHz, 1e-4f));
    const float te = 1.0f / rateHz;
    return 1.0f / (1.0f + tau / te);
}

void OneEuroFilter::configure(float rateHz, const OneEuroParams& params) noexcept {
    rate_ = rateHz > 0.0f ? rateHz : 60.0f;
    p_ = params;
    initialized_ = false;
}

float OneEuroFilter::filter(float x) noexcept {
    if (!initialized_) {
        x_ = x;
        dx_ = 0.0f;
        initialized_ = true;
        return x_;
    }
    const float dx = (x - x_) * rate_;
    const float ad = alpha(p_.derivativeCutoffHz, rate_);
    dx_ = dx_ + ad * (dx - dx_);
    const float cutoff = p_.minCutoffHz + p_.beta * std::abs(dx_);
    const float a = alpha(cutoff, rate_);
    x_ = x_ + a * (x - x_);
    return x_;
}

} // namespace cynafr
