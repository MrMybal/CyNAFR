// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Windowed-sinc streaming resampler (clean-room, MIT). Output sample j is the band-limited input
// signal evaluated at input position j * inRate / outRate: there is no time shift between input
// and output indices, only a production delay of halfWidthIn input samples.

#include "cynafr/core/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace cynafr {

namespace {

double sinc(double x) noexcept {
    if (std::abs(x) < 1e-12) {
        return 1.0;
    }
    const double px = std::numbers::pi * x;
    return std::sin(px) / px;
}

// Blackman window on [-1, 1].
double blackman(double u) noexcept {
    if (u <= -1.0 || u >= 1.0) {
        return 0.0;
    }
    const double t = std::numbers::pi * (u + 1.0); // 0 .. 2 pi
    return 0.42 - 0.5 * std::cos(t) + 0.08 * std::cos(2.0 * t);
}

constexpr uint32_t kPhases = 512u;

} // namespace

Result<StreamingResampler> StreamingResampler::create(uint32_t inRate, uint32_t outRate, uint32_t halfTaps) {
    if (inRate < 4000u || inRate > 384000u || outRate < 4000u || outRate > 384000u || halfTaps < 2u || halfTaps > 64u) {
        return Status::error(StatusCode::InvalidArgument, "StreamingResampler: rates must be in [4000, 384000], halfTaps in [2, 64]");
    }
    StreamingResampler r;
    r.inRate_ = inRate;
    r.outRate_ = outRate;
    r.step_ = static_cast<double>(inRate) / static_cast<double>(outRate);
    if (inRate == outRate) {
        return r;
    }
    const double ratio = std::max(1.0, r.step_);
    r.halfWidthIn_ = static_cast<uint32_t>(std::ceil(static_cast<double>(halfTaps) * ratio));
    r.taps_ = 2u * r.halfWidthIn_;
    r.phases_ = kPhases;
    // Cut-off in cycles per input sample: 94 % of the lower Nyquist frequency.
    const double fc = 0.5 * std::min(1.0, 1.0 / r.step_) * 0.94;
    r.table_.assign(static_cast<size_t>(r.phases_ + 1u) * r.taps_, 0.0f);
    for (uint32_t p = 0; p <= r.phases_; ++p) {
        const double frac = static_cast<double>(p) / static_cast<double>(r.phases_);
        double sum = 0.0;
        float* row = r.table_.data() + static_cast<size_t>(p) * r.taps_;
        for (uint32_t j = 0; j < r.taps_; ++j) {
            const double x = (static_cast<double>(j) - static_cast<double>(r.halfWidthIn_) + 1.0) - frac;
            const double h = 2.0 * fc * sinc(2.0 * fc * x) * blackman(x / static_cast<double>(r.halfWidthIn_));
            row[j] = static_cast<float>(h);
            sum += h;
        }
        for (uint32_t j = 0; j < r.taps_; ++j) {
            row[j] = static_cast<float>(row[j] / sum); // unity DC gain for every phase
        }
    }
    uint32_t ring = 64u;
    while (ring < r.taps_ + 64u) {
        ring <<= 1u;
    }
    r.ring_.assign(ring, 0.0f);
    r.ringMask_ = ring - 1u;
    return r;
}

uint32_t StreamingResampler::maxOutput(uint32_t inputCount) const noexcept {
    if (passthrough()) {
        return inputCount;
    }
    return static_cast<uint32_t>(std::ceil(static_cast<double>(inputCount) / step_)) + 2u;
}

double StreamingResampler::latencyOutputSamples() const noexcept {
    return passthrough() ? 0.0 : static_cast<double>(halfWidthIn_) / step_;
}

void StreamingResampler::reset() noexcept {
    std::fill(ring_.begin(), ring_.end(), 0.0f);
    written_ = 0;
    nextOut_ = 0.0;
}

uint32_t StreamingResampler::process(std::span<const float> in, std::span<float> out) noexcept {
    if (passthrough()) {
        const size_t n = std::min(in.size(), out.size());
        std::copy_n(in.begin(), n, out.begin());
        return static_cast<uint32_t>(n);
    }
    uint32_t produced = 0;
    const uint32_t cap = static_cast<uint32_t>(out.size());
    const int64_t hw = static_cast<int64_t>(halfWidthIn_);
    for (float s : in) {
        ring_[static_cast<uint32_t>(written_) & ringMask_] = s;
        ++written_;
        const int64_t last = static_cast<int64_t>(written_) - 1;
        while (produced < cap) {
            const double pos = nextOut_;
            const int64_t base = static_cast<int64_t>(std::floor(pos));
            if (base + hw > last) {
                break;
            }
            const double frac = pos - static_cast<double>(base);
            const uint32_t phase = static_cast<uint32_t>(frac * static_cast<double>(phases_) + 0.5);
            const float* row = table_.data() + static_cast<size_t>(phase) * taps_;
            const int64_t first = base - hw + 1;
            float acc = 0.0f;
            for (uint32_t j = 0; j < taps_; ++j) {
                const int64_t idx = first + static_cast<int64_t>(j);
                if (idx >= 0) {
                    acc += row[j] * ring_[static_cast<uint32_t>(idx) & ringMask_];
                }
            }
            out[produced++] = acc;
            nextOut_ += step_;
        }
    }
    return produced;
}

} // namespace cynafr
