// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/dsp.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace cynafr {

float hzToMel(float hz) noexcept { return 2595.0f * std::log10(1.0f + hz / 700.0f); }
float melToHz(float mel) noexcept { return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f); }

Result<MelFilterbank> MelFilterbank::create(uint32_t sampleRate, uint32_t fftSize, uint32_t bands, float lowHz,
                                            float highHz, uint32_t mfccCount) {
    if (sampleRate == 0u || fftSize < 16u || (fftSize & (fftSize - 1u)) != 0u || bands < 2u || bands > 128u ||
        mfccCount == 0u || mfccCount > bands || !(lowHz >= 0.0f) || !(highHz > lowHz) ||
        highHz > 0.5f * static_cast<float>(sampleRate) + 1e-3f) {
        return Status::error(StatusCode::InvalidArgument, "MelFilterbank: invalid parameters");
    }
    MelFilterbank fb;
    fb.bands_ = bands;
    fb.bins_ = fftSize / 2u + 1u;
    fb.mfcc_ = mfccCount;

    const float melLo = hzToMel(lowHz);
    const float melHi = hzToMel(highHz);
    cynnl::Vector<float> edges(bands + 2u);
    for (uint32_t j = 0; j < bands + 2u; ++j) {
        edges[j] = melToHz(melLo + (melHi - melLo) * static_cast<float>(j) / static_cast<float>(bands + 1u));
    }
    const float binHz = static_cast<float>(sampleRate) / static_cast<float>(fftSize);
    fb.firstBin_.resize(bands);
    fb.binCount_.resize(bands);
    fb.offset_.resize(bands);
    for (uint32_t b = 0; b < bands; ++b) {
        const float lo = edges[b], mid = edges[b + 1u], hi = edges[b + 2u];
        fb.offset_[b] = static_cast<uint32_t>(fb.weights_.size());
        uint32_t first = fb.bins_;
        uint32_t count = 0;
        for (uint32_t k = 0; k < fb.bins_; ++k) {
            const float f = static_cast<float>(k) * binHz;
            float w = 0.0f;
            if (f > lo && f <= mid) {
                w = (f - lo) / (mid - lo);
            } else if (f > mid && f < hi) {
                w = (hi - f) / (hi - mid);
            }
            if (w > 0.0f) {
                if (first == fb.bins_) {
                    first = k;
                }
                // Bins of a triangle are contiguous: store the run [first, k].
                while (first + count < k) {
                    fb.weights_.push_back(0.0f);
                    ++count;
                }
                fb.weights_.push_back(w);
                ++count;
            }
        }
        if (count == 0u) {
            // Narrow band between two bins: use the nearest bin with weight 1.
            first = std::min<uint32_t>(fb.bins_ - 1u, static_cast<uint32_t>(std::lround(mid / binHz)));
            fb.weights_.push_back(1.0f);
            count = 1u;
        }
        fb.firstBin_[b] = first;
        fb.binCount_[b] = count;
    }

    fb.dct_.resize(static_cast<size_t>(mfccCount) * bands);
    const double n = static_cast<double>(bands);
    for (uint32_t k = 0; k < mfccCount; ++k) {
        const double s = (k == 0u) ? std::sqrt(1.0 / n) : std::sqrt(2.0 / n);
        for (uint32_t j = 0; j < bands; ++j) {
            fb.dct_[static_cast<size_t>(k) * bands + j] =
                static_cast<float>(s * std::cos(std::numbers::pi * static_cast<double>(k) * (j + 0.5) / n));
        }
    }
    return fb;
}

void MelFilterbank::logMel(std::span<const float> power, std::span<float> out) const noexcept {
    if (power.size() < bins_ || out.size() < bands_) {
        return;
    }
    for (uint32_t b = 0; b < bands_; ++b) {
        const float* w = weights_.data() + offset_[b];
        const float* p = power.data() + firstBin_[b];
        float e = 0.0f;
        for (uint32_t k = 0; k < binCount_[b]; ++k) {
            e += w[k] * p[k];
        }
        out[b] = std::log(std::max(e, kEnergyFloor));
    }
}

void MelFilterbank::mfcc(std::span<const float> logMel, std::span<float> out) const noexcept {
    if (logMel.size() < bands_ || out.size() < mfcc_) {
        return;
    }
    for (uint32_t k = 0; k < mfcc_; ++k) {
        const float* row = dct_.data() + static_cast<size_t>(k) * bands_;
        float acc = 0.0f;
        for (uint32_t j = 0; j < bands_; ++j) {
            acc += row[j] * logMel[j];
        }
        out[k] = acc;
    }
}

float MelFilterbank::weight(uint32_t band, uint32_t bin) const noexcept {
    if (band >= bands_ || bin < firstBin_[band] || bin >= firstBin_[band] + binCount_[band]) {
        return 0.0f;
    }
    return weights_[offset_[band] + (bin - firstBin_[band])];
}

} // namespace cynafr
