// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Clean-room MIT DSP building blocks (no third-party code):
//   Fft                : iterative radix-2 Cooley-Tukey (complex) + packed real FFT
//   MelFilterbank      : HTK-mel triangular filters on a power spectrum + DCT-II (MFCC)
//   StreamingResampler : windowed-sinc polyphase resampler, any rate -> 16 kHz
// Every object allocates in create() only; the processing calls never allocate.

#pragma once

#include "cynafr/core/types.hpp"
#include "cynnl/core/host_allocator.hpp"

#include <cstdint>
#include <span>

namespace cynafr {

// ---------------------------------------------------------------------------------------------
// Radix-2 FFT
// ---------------------------------------------------------------------------------------------
class Fft {
public:
    Fft() = default;
    // n: power of two in [4, 65536].
    static Result<Fft> create(uint32_t n);

    [[nodiscard]] uint32_t size() const noexcept { return n_; }

    // In-place complex DFT of `m` points (m a power of two, 2 <= m <= size()):
    //   X[k] = sum_j x[j] exp(-2 pi i j k / m)      (inverse: +i and a 1/m scale)
    void complexTransform(std::span<float> re, std::span<float> im, uint32_t m, bool inverse = false) const noexcept;

    // Real input of size() samples -> size()/2 + 1 complex bins (packed half-size complex FFT).
    void realForward(std::span<const float> in, std::span<float> outRe, std::span<float> outIm) noexcept;
    // |X[k]|^2 for k = 0 .. size()/2.
    void powerSpectrum(std::span<const float> in, std::span<float> power) noexcept;

private:
    uint32_t n_ = 0;
    cynnl::Vector<float> cos_;     // cos(2 pi k / n), k < n/2
    cynnl::Vector<float> sin_;     // sin(2 pi k / n)
    cynnl::Vector<float> scratchRe_;
    cynnl::Vector<float> scratchIm_;
};

// ---------------------------------------------------------------------------------------------
// Mel filterbank + MFCC
// ---------------------------------------------------------------------------------------------
[[nodiscard]] float hzToMel(float hz) noexcept;   // HTK: 2595 log10(1 + f / 700)
[[nodiscard]] float melToHz(float mel) noexcept;

class MelFilterbank {
public:
    MelFilterbank() = default;
    static Result<MelFilterbank> create(uint32_t sampleRate = kInternalSampleRate, uint32_t fftSize = kFftSize,
                                        uint32_t bands = kMelBands, float lowHz = kMelLowHz,
                                        float highHz = kMelHighHz, uint32_t mfccCount = kMfccCount);

    [[nodiscard]] uint32_t bandCount() const noexcept { return bands_; }
    [[nodiscard]] uint32_t binCount() const noexcept { return bins_; }
    [[nodiscard]] uint32_t mfccCount() const noexcept { return mfcc_; }

    // power: binCount() values -> logMel: bandCount() values ln(max(E, floor)).
    void logMel(std::span<const float> power, std::span<float> logMel) const noexcept;
    // logMel: bandCount() -> mfcc: mfccCount() (orthonormal DCT-II).
    void mfcc(std::span<const float> logMel, std::span<float> mfcc) const noexcept;
    // Weight of FFT bin `bin` in band `band` (tests).
    [[nodiscard]] float weight(uint32_t band, uint32_t bin) const noexcept;

    static constexpr float kEnergyFloor = 1e-6f;

private:
    uint32_t bands_ = 0;
    uint32_t bins_ = 0;
    uint32_t mfcc_ = 0;
    cynnl::Vector<uint32_t> firstBin_; // per band
    cynnl::Vector<uint32_t> binCount_; // per band
    cynnl::Vector<uint32_t> offset_;   // per band, into weights_
    cynnl::Vector<float> weights_;
    cynnl::Vector<float> dct_;         // [mfcc][bands]
};

// ---------------------------------------------------------------------------------------------
// Streaming resampler (windowed sinc, Blackman window, normalised polyphase table)
// ---------------------------------------------------------------------------------------------
class StreamingResampler {
public:
    StreamingResampler() = default;
    // inRate in [4000, 384000]; outRate defaults to the 16 kHz model rate. halfTaps: zero crossings
    // of the kernel on each side, at the lower of the two rates.
    static Result<StreamingResampler> create(uint32_t inRate, uint32_t outRate = kInternalSampleRate,
                                             uint32_t halfTaps = 8);

    [[nodiscard]] uint32_t inputRate() const noexcept { return inRate_; }
    [[nodiscard]] uint32_t outputRate() const noexcept { return outRate_; }
    [[nodiscard]] bool passthrough() const noexcept { return inRate_ == outRate_; }
    // Upper bound of the samples produced by process() for `inputCount` input samples.
    [[nodiscard]] uint32_t maxOutput(uint32_t inputCount) const noexcept;
    // Group delay, in output samples.
    [[nodiscard]] double latencyOutputSamples() const noexcept;

    // Consumes every input sample, writes the produced samples to `out` (which must hold
    // maxOutput(in.size())) and returns their count.
    uint32_t process(std::span<const float> in, std::span<float> out) noexcept;
    void reset() noexcept;

private:
    uint32_t inRate_ = 0;
    uint32_t outRate_ = 0;
    uint32_t halfWidthIn_ = 0;       // kernel half width in input samples
    uint32_t taps_ = 0;              // 2 * halfWidthIn_
    uint32_t phases_ = 0;
    double step_ = 1.0;              // input samples per output sample
    cynnl::Vector<float> table_;     // [phases_ + 1][taps_]
    cynnl::Vector<float> ring_;      // input history (power of two)
    uint32_t ringMask_ = 0;
    uint64_t written_ = 0;           // input samples received
    double nextOut_ = 0.0;           // input position of the next output sample
};

} // namespace cynafr
