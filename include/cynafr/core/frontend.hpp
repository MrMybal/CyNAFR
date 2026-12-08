// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Real-time audio front end at 16 kHz / 60 Hz: 25 ms Hann window, pre-emphasis 0.97, FFT 512,
// 26 log-Mel bands, 13 MFCC, RMS energy (dBFS, before pre-emphasis) and zero-crossing rate
// (fricatives S/F/SH have a high ZCR, voiced vowels a low one).
//
// Streaming: pushSamples() stores 16 kHz samples in a fixed ring, popFrame() returns every
// complete analysis frame. Zero allocation after create().

#pragma once

#include "cynafr/core/dsp.hpp"
#include "cynafr/core/types.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace cynafr {

struct FrameFeatures {
    uint64_t index = 0;                              // analysis frame k (start = frameStartSample(k))
    std::array<float, kBaseFeatureDim> base{};       // 13 MFCC, RMS dBFS, ZCR
    std::array<float, kMelBands> logMel{};
};

class AudioFrontend {
public:
    AudioFrontend() = default;
    static Result<AudioFrontend> create();

    // Appends 16 kHz samples; returns how many were accepted (the ring holds 2048 samples: drain
    // the frames with popFrame() and push the rest).
    uint32_t pushSamples(std::span<const float> pcm16k) noexcept;
    // Next complete frame, if any.
    bool popFrame(FrameFeatures& out) noexcept;
    void reset() noexcept;

    [[nodiscard]] uint64_t framesProduced() const noexcept { return nextFrame_; }
    [[nodiscard]] uint64_t samplesReceived() const noexcept { return written_; }

    // Analyses one 25 ms window (kWindowSamples samples; `previous` is the sample before it, for
    // pre-emphasis). Used by the streaming path and by offline analysis.
    void analyzeWindow(std::span<const float> window, float previous, FrameFeatures& out) noexcept;

    // Features of digital silence (what the context window is padded with before the first frame).
    [[nodiscard]] const std::array<float, kBaseFeatureDim>& silenceFeatures() const noexcept { return silence_; }

    static constexpr uint32_t kRingCapacity = 2048u;
    static constexpr float kRmsFloorDb = -100.0f;

private:
    Fft fft_;
    MelFilterbank mel_;
    cynnl::Vector<float> hann_;
    cynnl::Vector<float> frame_;   // kFftSize, zero padded
    cynnl::Vector<float> power_;   // kSpectrumBins
    cynnl::Vector<float> ring_;    // kRingCapacity
    uint64_t written_ = 0;
    uint64_t nextFrame_ = 0;
    std::array<float, kBaseFeatureDim> silence_{};
};

// Offline analysis of a whole 16 kHz signal: every frame k with frameStartSample(k) + 400 <= size.
[[nodiscard]] uint32_t analysisFrameCount(uint64_t samples16k) noexcept;
Result<std::vector<FrameFeatures>> analyzeSignal(std::span<const float> pcm16k);

// ---------------------------------------------------------------------------------------------
// Temporal window -> network input
// ---------------------------------------------------------------------------------------------
// Per-feature normalisation of the audio part of the input ([0, kNormalizedInputDim)).
struct FeatureNormalization {
    std::array<float, kNormalizedInputDim> mean{};
    std::array<float, kNormalizedInputDim> invStd{};
    static FeatureNormalization identity() noexcept;
};

// frames[o] = base features of frame t - kPastFrames + o (o = 0 .. kWindowFrames - 1); entries past
// t + lookahead are not read (may be null). Writes the 64-float network input (see types.hpp).
void assembleNetworkInput(std::span<const float* const> frames, uint32_t lookahead, const EmotionVector& emotion,
                          const FeatureNormalization* norm, std::span<float> out) noexcept;

// Fixed ring of the last kWindowFrames base feature vectors, padded with silence before the first
// frame. Zero allocation.
class FeatureHistory {
public:
    void reset(const std::array<float, kBaseFeatureDim>& silence) noexcept;
    void push(const std::array<float, kBaseFeatureDim>& base) noexcept;
    // Number of frames pushed since reset().
    [[nodiscard]] uint64_t count() const noexcept { return count_; }
    // Window whose output frame is t = count() - 1 - lookahead (requires count() > lookahead).
    void window(uint32_t lookahead, std::array<const float*, kWindowFrames>& frames) const noexcept;

private:
    std::array<std::array<float, kBaseFeatureDim>, kWindowFrames> ring_{};
    std::array<float, kBaseFeatureDim> silence_{};
    uint64_t count_ = 0;
};

} // namespace cynafr
