// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/frontend.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace cynafr {

Result<AudioFrontend> AudioFrontend::create() {
    AudioFrontend fe;
    auto fft = Fft::create(kFftSize);
    if (!fft) {
        return fft.status();
    }
    fe.fft_ = std::move(fft).value();
    auto mel = MelFilterbank::create();
    if (!mel) {
        return mel.status();
    }
    fe.mel_ = std::move(mel).value();
    fe.hann_.resize(kWindowSamples);
    for (uint32_t n = 0; n < kWindowSamples; ++n) {
        fe.hann_[n] = static_cast<float>(
            0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * static_cast<double>(n) / static_cast<double>(kWindowSamples)));
    }
    fe.frame_.assign(kFftSize, 0.0f);
    fe.power_.assign(kSpectrumBins, 0.0f);
    fe.ring_.assign(kRingCapacity, 0.0f);

    std::array<float, kWindowSamples> zeros{};
    FrameFeatures silent;
    fe.analyzeWindow(zeros, 0.0f, silent);
    fe.silence_ = silent.base;
    return fe;
}

void AudioFrontend::reset() noexcept {
    std::fill(ring_.begin(), ring_.end(), 0.0f);
    written_ = 0;
    nextFrame_ = 0;
}

uint32_t AudioFrontend::pushSamples(std::span<const float> pcm16k) noexcept {
    const uint64_t start = frameStartSample(nextFrame_);
    const uint64_t oldestNeeded = start > 0u ? start - 1u : 0u;
    const uint64_t limit = oldestNeeded + kRingCapacity;
    const uint64_t room = limit > written_ ? limit - written_ : 0u;
    const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(room, pcm16k.size()));
    for (uint32_t i = 0; i < n; ++i) {
        ring_[static_cast<uint32_t>(written_ + i) & (kRingCapacity - 1u)] = pcm16k[i];
    }
    written_ += n;
    return n;
}

bool AudioFrontend::popFrame(FrameFeatures& out) noexcept {
    const uint64_t start = frameStartSample(nextFrame_);
    if (start + kWindowSamples > written_) {
        return false;
    }
    std::array<float, kWindowSamples> window;
    for (uint32_t n = 0; n < kWindowSamples; ++n) {
        window[n] = ring_[static_cast<uint32_t>(start + n) & (kRingCapacity - 1u)];
    }
    const float previous = start > 0u ? ring_[static_cast<uint32_t>(start - 1u) & (kRingCapacity - 1u)] : 0.0f;
    analyzeWindow(window, previous, out);
    out.index = nextFrame_;
    ++nextFrame_;
    return true;
}

void AudioFrontend::analyzeWindow(std::span<const float> x, float previous, FrameFeatures& out) noexcept {
    if (x.size() < kWindowSamples) {
        return;
    }
    // Energy and zero crossings on the raw signal.
    double sumSq = 0.0;
    uint32_t crossings = 0;
    for (uint32_t n = 0; n < kWindowSamples; ++n) {
        sumSq += static_cast<double>(x[n]) * x[n];
        if (n > 0u && ((x[n - 1u] < 0.0f && x[n] >= 0.0f) || (x[n - 1u] >= 0.0f && x[n] < 0.0f))) {
            ++crossings;
        }
    }
    const double meanSq = sumSq / static_cast<double>(kWindowSamples);
    const float rmsDb = std::max(kRmsFloorDb, static_cast<float>(10.0 * std::log10(meanSq + 1e-10)));
    // Pure digital silence has no zero crossings: report 0 instead of a sign-of-zero artefact.
    const float zcr = (meanSq > 1e-12) ? static_cast<float>(crossings) / static_cast<float>(kWindowSamples - 1u) : 0.0f;

    // Pre-emphasis + Hann + zero padding.
    float prev = previous;
    for (uint32_t n = 0; n < kWindowSamples; ++n) {
        const float y = x[n] - kPreEmphasis * prev;
        prev = x[n];
        frame_[n] = y * hann_[n];
    }
    std::fill(frame_.begin() + kWindowSamples, frame_.end(), 0.0f);
    fft_.powerSpectrum(frame_, power_);
    mel_.logMel(power_, out.logMel);
    mel_.mfcc(out.logMel, std::span<float>(out.base.data(), kMfccCount));
    out.base[kRmsFeature] = rmsDb;
    out.base[kZcrFeature] = zcr;
}

uint32_t analysisFrameCount(uint64_t samples16k) noexcept {
    if (samples16k < kWindowSamples) {
        return 0u;
    }
    // Largest k with floor(k * 800 / 3) + 400 <= N  <=>  k <= floor(3 (N - 400) / 800).
    return static_cast<uint32_t>((3ull * (samples16k - kWindowSamples)) / 800ull) + 1u;
}

Result<std::vector<FrameFeatures>> analyzeSignal(std::span<const float> pcm16k) {
    auto fe = AudioFrontend::create();
    if (!fe) {
        return fe.status();
    }
    AudioFrontend& f = fe.value();
    const uint32_t frames = analysisFrameCount(pcm16k.size());
    std::vector<FrameFeatures> out(frames);
    for (uint32_t k = 0; k < frames; ++k) {
        const uint64_t s = frameStartSample(k);
        const float previous = s > 0u ? pcm16k[s - 1u] : 0.0f;
        f.analyzeWindow(pcm16k.subspan(s, kWindowSamples), previous, out[k]);
        out[k].index = k;
    }
    return out;
}

} // namespace cynafr
