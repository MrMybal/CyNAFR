// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Real-time facial stability layer (zero allocation):
//   OneEuroFilter  : adaptive low-pass (Casiez et al. 2012, re-implemented from the paper's
//                    equations): strong smoothing when a channel is still, near-zero lag when it
//                    moves fast (plosive P/B/M openings).
//   SilenceGate    : RMS + voice-activity noise gate with hold; drives every articulation channel
//                    (jaw, mouth shapes, cheekPuff, tongue) to exactly 0.0 in silence.
//   AutoBlink      : deterministic procedural blinks (2 - 6 s apart, ~250 ms each).

#pragma once

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/types.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace cynafr {

struct OneEuroParams {
    float minCutoffHz = 1.2f;        // cut-off when the signal is still
    float beta = 6.0f;               // cut-off increase per unit/s of speed
    float derivativeCutoffHz = 1.0f; // low-pass of the speed estimate
};

class OneEuroFilter {
public:
    void configure(float rateHz, const OneEuroParams& params) noexcept;
    void reset() noexcept { initialized_ = false; }
    float filter(float x) noexcept;
    [[nodiscard]] float value() const noexcept { return x_; }

    static float alpha(float cutoffHz, float rateHz) noexcept;

private:
    OneEuroParams p_{};
    float rate_ = 60.0f;
    float x_ = 0.0f;
    float dx_ = 0.0f;
    bool initialized_ = false;
};

// Ranges: see validatePostProcessConfig().
struct PostProcessConfig {
    bool enableOneEuro = true;
    OneEuroParams oneEuro{};

    bool enableGate = true;
    float gateThresholdDb = -48.0f;       // frame RMS (dBFS) below this counts as silent...
    float gateVoiceThreshold = 0.3f;      // ...as does a voice-activity output below this
    uint32_t gateHoldFrames = 10;         // silent frames before closing (keeps P/B/T closures)
    uint32_t gateAttackFrames = 1;        // frames to fully open
    uint32_t gateReleaseFrames = 4;       // frames to fully close

    bool enableAutoBlink = false;
    float blinkMinIntervalS = 2.0f;
    float blinkMaxIntervalS = 6.0f;
    float blinkCloseS = 0.07f;
    float blinkHoldS = 0.04f;
    float blinkOpenS = 0.14f;
    uint64_t blinkSeed = 0x5eedb11c;
};

// Every float finite, cut-offs > 0, beta >= 0, gate frame counts <= 600 (10 s). Checked wherever
// settings enter: AfrModel::fromNetwork, serialize and deserialize, CpuAfrSession::create.
[[nodiscard]] Status validatePostProcessConfig(const PostProcessConfig& cfg);

class SilenceGate {
public:
    void configure(const PostProcessConfig& cfg) noexcept;
    void reset() noexcept;
    // Returns the gain (0 .. 1) for this frame.
    float update(float rmsDb, float voiceActivity) noexcept;
    [[nodiscard]] float gain() const noexcept { return gain_; }

private:
    PostProcessConfig cfg_{};
    uint32_t silentFrames_ = 0;
    float gain_ = 0.0f;
};

class AutoBlink {
public:
    void configure(const PostProcessConfig& cfg, float rateHz) noexcept;
    void reset() noexcept;
    // Blink amount (0 .. 1) of the next frame.
    float next() noexcept;

private:
    void scheduleNext() noexcept;

    PostProcessConfig cfg_{};
    float dt_ = 1.0f / 60.0f;
    double time_ = 0.0;
    double blinkStart_ = 0.0;
    cynnl::Rng rng_{1};
};

// One-Euro on every output, then the gate on articulation channels, then the blink.
class PostProcessor {
public:
    void configure(const PostProcessConfig& cfg, float rateHz = static_cast<float>(kFrameRate)) noexcept;
    void reset() noexcept;
    // raw: kNetworkOutputDim network outputs (52 ARKit weights + voice activity).
    void process(std::span<const float> raw, float rmsDb, ArkitWeights& weights, float& voiceActivity) noexcept;
    [[nodiscard]] float gateGain() const noexcept { return gate_.gain(); }
    [[nodiscard]] const PostProcessConfig& config() const noexcept { return cfg_; }

private:
    PostProcessConfig cfg_{};
    std::array<OneEuroFilter, kNetworkOutputDim> filters_{};
    std::array<bool, kArkitChannelCount> articulation_{};
    SilenceGate gate_{};
    AutoBlink blink_{};
};

} // namespace cynafr
