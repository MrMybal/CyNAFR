// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/frontend.hpp"

#include <algorithm>

namespace cynafr {

namespace {

// Key summary of a frame: c0..c5, RMS, ZCR.
inline float keyFeature(const float* f, uint32_t k) noexcept {
    return k < 6u ? f[k] : f[kMfccCount + (k - 6u)];
}

} // namespace

FeatureNormalization FeatureNormalization::identity() noexcept {
    FeatureNormalization n;
    n.mean.fill(0.0f);
    n.invStd.fill(1.0f);
    return n;
}

void assembleNetworkInput(std::span<const float* const> frames, uint32_t lookahead, const EmotionVector& emotion,
                          const FeatureNormalization* norm, std::span<float> out) noexcept {
    if (frames.size() < kWindowFrames || out.size() < kNetworkInputDim) {
        return;
    }
    const uint32_t L = std::min(lookahead, kMaxLookahead);
    const float* cur = frames[kPastFrames];

    // [0, 15) current frame.
    for (uint32_t i = 0; i < kBaseFeatureDim; ++i) {
        out[kInputCurrent + i] = cur[i];
    }
    // [15, 30) least-squares slope over offsets -2 .. L.
    {
        const int lo = -2;
        const int hi = static_cast<int>(L);
        const int count = hi - lo + 1;
        float meanTau = 0.0f;
        for (int t = lo; t <= hi; ++t) {
            meanTau += static_cast<float>(t);
        }
        meanTau /= static_cast<float>(count);
        float denom = 0.0f;
        for (int t = lo; t <= hi; ++t) {
            denom += (static_cast<float>(t) - meanTau) * (static_cast<float>(t) - meanTau);
        }
        for (uint32_t i = 0; i < kBaseFeatureDim; ++i) {
            float acc = 0.0f;
            for (int t = lo; t <= hi; ++t) {
                acc += (static_cast<float>(t) - meanTau) * frames[static_cast<uint32_t>(static_cast<int>(kPastFrames) + t)][i];
            }
            out[kInputSlope + i] = acc / denom;
        }
    }
    // [30, 38) far past t-5 .. t-3, [38, 46) near past t-2 .. t-1.
    for (uint32_t k = 0; k < kKeyFeatureDim; ++k) {
        out[kInputPastFar + k] = (keyFeature(frames[0], k) + keyFeature(frames[1], k) + keyFeature(frames[2], k)) / 3.0f;
        out[kInputPastNear + k] = 0.5f * (keyFeature(frames[3], k) + keyFeature(frames[4], k));
    }
    // [46, 54) lookahead mean t+1 .. t+L (current frame when L == 0).
    for (uint32_t k = 0; k < kKeyFeatureDim; ++k) {
        if (L == 0u) {
            out[kInputFuture + k] = keyFeature(cur, k);
        } else {
            float acc = 0.0f;
            for (uint32_t j = 1; j <= L; ++j) {
                acc += keyFeature(frames[kPastFrames + j], k);
            }
            out[kInputFuture + k] = acc / static_cast<float>(L);
        }
    }
    if (norm != nullptr) {
        for (uint32_t i = 0; i < kNormalizedInputDim; ++i) {
            out[i] = (out[i] - norm->mean[i]) * norm->invStd[i];
        }
    }
    for (uint32_t e = 0; e < kEmotionCount; ++e) {
        out[kInputEmotion + e] = emotion[e];
    }
    for (uint32_t i = kInputEmotion + kEmotionCount; i < kNetworkInputDim; ++i) {
        out[i] = 0.0f;
    }
}

void FeatureHistory::reset(const std::array<float, kBaseFeatureDim>& silence) noexcept {
    silence_ = silence;
    for (auto& f : ring_) {
        f = silence;
    }
    count_ = 0;
}

void FeatureHistory::push(const std::array<float, kBaseFeatureDim>& base) noexcept {
    ring_[count_ % kWindowFrames] = base;
    ++count_;
}

void FeatureHistory::window(uint32_t lookahead, std::array<const float*, kWindowFrames>& frames) const noexcept {
    const int64_t t = static_cast<int64_t>(count_) - 1 - static_cast<int64_t>(lookahead);
    for (uint32_t o = 0; o < kWindowFrames; ++o) {
        const int64_t f = t - static_cast<int64_t>(kPastFrames) + static_cast<int64_t>(o);
        if (f < 0 || f >= static_cast<int64_t>(count_)) {
            frames[o] = silence_.data();
        } else {
            frames[o] = ring_[static_cast<uint64_t>(f) % kWindowFrames].data();
        }
    }
}

} // namespace cynafr
