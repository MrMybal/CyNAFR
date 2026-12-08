// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Shared constants and vocabulary of CyNAFR (Cy Neural Audio to Facial Rig).
//
// Data flow (per speaker, 60 Hz):
//   PCM mono (any rate) -> resample to 16 kHz -> 25 ms Hann window every 16.67 ms
//   -> FFT 512 -> 26 log-Mel -> 13 MFCC + RMS (dB) + ZCR            (15 "base" features)
//   -> temporal window (5 past frames, current, 0..2 lookahead frames) + emotion (5)
//   -> 64-float network input -> CyNNL MLP (Sigmoid) -> 52 ARKit weights + voice activity
//   -> One-Euro filter -> silence noise-gate -> optional auto-blink.

#pragma once

#include "cynnl/core/types.hpp"

#include <array>
#include <cstdint>

namespace cynafr {

using cynnl::Status;
using cynnl::StatusCode;
template <typename T>
using Result = cynnl::Result<T>;

// ---- Audio front end -------------------------------------------------------------------------
inline constexpr uint32_t kInternalSampleRate = 16000u; // every model works at 16 kHz
inline constexpr uint32_t kFrameRate = 60u;             // one face pose every 16.67 ms
inline constexpr uint32_t kWindowSamples = 400u;        // 25 ms analysis window
inline constexpr uint32_t kFftSize = 512u;              // radix-2, zero padded window
inline constexpr uint32_t kSpectrumBins = kFftSize / 2u + 1u;
inline constexpr uint32_t kMelBands = 26u;
inline constexpr uint32_t kMfccCount = 13u;
inline constexpr float kMelLowHz = 20.0f;
inline constexpr float kMelHighHz = 8000.0f;
inline constexpr float kPreEmphasis = 0.97f;

// Start sample (16 kHz) of analysis frame k: floor(k * 16000 / 60) = floor(k * 800 / 3).
// The hop alternates 267 / 267 / 266 samples (exactly 60 frames per second, no drift).
[[nodiscard]] constexpr uint64_t frameStartSample(uint64_t frameIndex) noexcept {
    return (frameIndex * 800ull) / 3ull;
}
// Centre of analysis frame k, in seconds.
[[nodiscard]] constexpr double frameCenterSeconds(uint64_t frameIndex) noexcept {
    return (static_cast<double>(frameStartSample(frameIndex)) + 0.5 * kWindowSamples) /
           static_cast<double>(kInternalSampleRate);
}

// ---- Base features (one per analysis frame) --------------------------------------------------
// [0, 13) MFCC c0..c12 (orthonormal DCT-II of ln Mel energies), [13] RMS in dBFS, [14] ZCR.
inline constexpr uint32_t kBaseFeatureDim = kMfccCount + 2u;
inline constexpr uint32_t kRmsFeature = kMfccCount;
inline constexpr uint32_t kZcrFeature = kMfccCount + 1u;
// "Key" summary of a frame used for the context slots: c0..c5, RMS, ZCR.
inline constexpr uint32_t kKeyFeatureDim = 8u;

// ---- Temporal window & network ---------------------------------------------------------------
inline constexpr uint32_t kPastFrames = 5u;
inline constexpr uint32_t kMaxLookahead = 2u;           // 2 frames = 33 ms of extra latency
inline constexpr uint32_t kWindowFrames = kPastFrames + 1u + kMaxLookahead; // 8

inline constexpr uint32_t kEmotionCount = 5u;
enum class Emotion : uint8_t { Neutral = 0, Happy = 1, Angry = 2, Sad = 3, Surprised = 4 };
using EmotionVector = std::array<float, kEmotionCount>;
[[nodiscard]] constexpr EmotionVector emotionOneHot(Emotion e, float intensity = 1.0f) noexcept {
    EmotionVector v{};
    v[static_cast<uint32_t>(e)] = intensity;
    if (e != Emotion::Neutral) {
        v[0] = 1.0f - intensity;
    }
    return v;
}
[[nodiscard]] const char* emotionName(Emotion e) noexcept;

// Network input layout (64 floats, the CyNNL kMaxEncodingInputDim):
//   [ 0, 15) base features of the output frame t
//   [15, 30) temporal slope (least squares over frames t-2 .. t+min(L,2))
//   [30, 38) mean key features of t-5 .. t-3     (far past)
//   [38, 46) mean key features of t-2 .. t-1     (near past)
//   [46, 54) mean key features of t+1 .. t+L     (lookahead; L == 0: key features of t)
//   [54, 59) emotion / style vector (not normalised)
//   [59, 64) zero padding
inline constexpr uint32_t kInputCurrent = 0u;
inline constexpr uint32_t kInputSlope = 15u;
inline constexpr uint32_t kInputPastFar = 30u;
inline constexpr uint32_t kInputPastNear = 38u;
inline constexpr uint32_t kInputFuture = 46u;
inline constexpr uint32_t kInputEmotion = 54u;
inline constexpr uint32_t kNormalizedInputDim = 54u; // audio part, normalised with mean / std
inline constexpr uint32_t kNetworkInputDim = 64u;

inline constexpr uint32_t kArkitChannelCount = 52u;
inline constexpr uint32_t kVoiceActivityOutput = kArkitChannelCount; // 53rd output
inline constexpr uint32_t kNetworkOutputDim = kArkitChannelCount + 1u;

using ArkitWeights = std::array<float, kArkitChannelCount>;

// Output margin: the network is trained on targets mapped to [m, 1 - m] and its Sigmoid outputs
// are mapped back (and clamped) to [0, 1]. A Sigmoid never reaches 0 exactly, so under an L1 loss
// a pure 0 target pushes the logit to -infinity forever and rare channels (mouthClose, smile)
// die; with the margin every target is reachable and the L1 optimum stays finite.
inline constexpr float kOutputMargin = 0.01f;
[[nodiscard]] constexpr float encodeTarget(float w) noexcept {
    return kOutputMargin + (1.0f - 2.0f * kOutputMargin) * w;
}
[[nodiscard]] constexpr float decodeOutput(float y) noexcept {
    const float w = (y - kOutputMargin) / (1.0f - 2.0f * kOutputMargin);
    return w < 0.0f ? 0.0f : (w > 1.0f ? 1.0f : w);
}

// Network size presets (CyNNL tiny MLPs, Sigmoid outputs).
enum class AfrPreset : uint8_t { Tiny = 0, Balanced = 1 };
struct PresetShape {
    uint32_t hiddenWidth;
    uint32_t hiddenLayers;
};
[[nodiscard]] constexpr PresetShape presetShape(AfrPreset p) noexcept {
    return p == AfrPreset::Balanced ? PresetShape{64u, 3u} : PresetShape{32u, 2u};
}
[[nodiscard]] const char* presetName(AfrPreset p) noexcept;

} // namespace cynafr
