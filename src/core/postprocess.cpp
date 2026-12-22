// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/postprocess.hpp"

#include <algorithm>
#include <cmath>

namespace cynafr {

Status validatePostProcessConfig(const PostProcessConfig& c) {
    for (float f : {c.oneEuro.minCutoffHz, c.oneEuro.beta, c.oneEuro.derivativeCutoffHz, c.gateThresholdDb,
                    c.gateVoiceThreshold, c.blinkMinIntervalS, c.blinkMaxIntervalS, c.blinkCloseS, c.blinkHoldS,
                    c.blinkOpenS}) {
        if (!std::isfinite(f)) {
            return Status::error(StatusCode::InvalidArgument, "PostProcessConfig: non-finite parameter");
        }
    }
    if (c.oneEuro.minCutoffHz <= 0.0f || c.oneEuro.derivativeCutoffHz <= 0.0f || c.oneEuro.beta < 0.0f ||
        c.gateHoldFrames > 600u || c.gateAttackFrames > 600u || c.gateReleaseFrames > 600u) {
        return Status::error(StatusCode::InvalidArgument,
                             "PostProcessConfig: cut-offs must be > 0, beta >= 0 and gate frame counts <= 600");
    }
    return Status::success();
}

// ---------------------------------------------------------------------------------------------
// SilenceGate
// ---------------------------------------------------------------------------------------------
void SilenceGate::configure(const PostProcessConfig& cfg) noexcept {
    cfg_ = cfg;
    cfg_.gateAttackFrames = std::max(1u, cfg_.gateAttackFrames);
    cfg_.gateReleaseFrames = std::max(1u, cfg_.gateReleaseFrames);
    reset();
}

void SilenceGate::reset() noexcept {
    // Start closed: a session begins with a neutral, closed mouth.
    silentFrames_ = cfg_.gateHoldFrames + 1u;
    gain_ = 0.0f;
}

float SilenceGate::update(float rmsDb, float voiceActivity) noexcept {
    const bool silent = rmsDb < cfg_.gateThresholdDb || voiceActivity < cfg_.gateVoiceThreshold;
    silentFrames_ = silent ? std::min(silentFrames_ + 1u, 1u << 30) : 0u;
    const bool open = silentFrames_ <= cfg_.gateHoldFrames;
    if (open) {
        gain_ = std::min(1.0f, gain_ + 1.0f / static_cast<float>(cfg_.gateAttackFrames));
    } else {
        gain_ = gain_ - 1.0f / static_cast<float>(cfg_.gateReleaseFrames);
        if (gain_ < 1e-6f) {
            gain_ = 0.0f; // exactly closed
        }
    }
    return gain_;
}

// ---------------------------------------------------------------------------------------------
// AutoBlink
// ---------------------------------------------------------------------------------------------
void AutoBlink::configure(const PostProcessConfig& cfg, float rateHz) noexcept {
    cfg_ = cfg;
    dt_ = 1.0f / (rateHz > 0.0f ? rateHz : 60.0f);
    reset();
}

void AutoBlink::reset() noexcept {
    rng_ = cynnl::Rng(cfg_.blinkSeed);
    time_ = 0.0;
    blinkStart_ = 0.0;
    scheduleNext();
}

void AutoBlink::scheduleNext() noexcept {
    const float lo = std::max(0.1f, cfg_.blinkMinIntervalS);
    const float hi = std::max(lo, cfg_.blinkMaxIntervalS);
    blinkStart_ = time_ + static_cast<double>(rng_.nextUniform(lo, hi));
}

float AutoBlink::next() noexcept {
    time_ += static_cast<double>(dt_);
    const double t = time_ - blinkStart_;
    if (t < 0.0) {
        return 0.0f;
    }
    const double close = std::max(1e-3f, cfg_.blinkCloseS);
    const double hold = std::max(0.0f, cfg_.blinkHoldS);
    const double open = std::max(1e-3f, cfg_.blinkOpenS);
    float v = 0.0f;
    if (t < close) {
        v = static_cast<float>(t / close);
    } else if (t < close + hold) {
        v = 1.0f;
    } else if (t < close + hold + open) {
        v = static_cast<float>(1.0 - (t - close - hold) / open);
    } else {
        scheduleNext();
        v = 0.0f;
    }
    return std::clamp(v, 0.0f, 1.0f);
}

// ---------------------------------------------------------------------------------------------
// PostProcessor
// ---------------------------------------------------------------------------------------------
void PostProcessor::configure(const PostProcessConfig& cfg, float rateHz) noexcept {
    cfg_ = cfg;
    for (auto& f : filters_) {
        f.configure(rateHz, cfg.oneEuro);
    }
    for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
        articulation_[c] = isArticulationChannel(static_cast<ArkitChannel>(c));
    }
    gate_.configure(cfg);
    blink_.configure(cfg, rateHz);
}

void PostProcessor::reset() noexcept {
    for (auto& f : filters_) {
        f.reset();
    }
    gate_.reset();
    blink_.reset();
}

void PostProcessor::process(std::span<const float> raw, float rmsDb, ArkitWeights& weights,
                            float& voiceActivity) noexcept {
    if (raw.size() < kNetworkOutputDim) {
        return;
    }
    float smoothed[kNetworkOutputDim];
    for (uint32_t i = 0; i < kNetworkOutputDim; ++i) {
        smoothed[i] = cfg_.enableOneEuro ? filters_[i].filter(raw[i]) : raw[i];
    }
    voiceActivity = std::clamp(smoothed[kVoiceActivityOutput], 0.0f, 1.0f);
    // The gate decides on the unsmoothed voice activity so that it reacts within one frame.
    const float gain = cfg_.enableGate ? gate_.update(rmsDb, raw[kVoiceActivityOutput]) : 1.0f;
    for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
        float w = std::clamp(smoothed[c], 0.0f, 1.0f);
        if (articulation_[c]) {
            w *= gain;
        }
        weights[c] = w;
    }
    if (cfg_.enableAutoBlink) {
        const float b = blink_.next();
        float& l = weights[idx(ArkitChannel::EyeBlinkLeft)];
        float& r = weights[idx(ArkitChannel::EyeBlinkRight)];
        l = std::max(l, b);
        r = std::max(r, b);
    }
}

} // namespace cynafr
