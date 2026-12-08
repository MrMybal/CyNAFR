// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Iterative radix-2 Cooley-Tukey FFT, written from the textbook definition (clean-room, MIT).

#include "cynafr/core/dsp.hpp"

#include <cmath>
#include <numbers>
#include <utility>

namespace cynafr {

namespace {

bool isPow2(uint32_t v) noexcept { return v != 0u && (v & (v - 1u)) == 0u; }

void bitReverse(float* re, float* im, uint32_t m) noexcept {
    for (uint32_t i = 1u, j = 0u; i < m; ++i) {
        uint32_t bit = m >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
}

} // namespace

Result<Fft> Fft::create(uint32_t n) {
    if (!isPow2(n) || n < 4u || n > 65536u) {
        return Status::error(StatusCode::InvalidArgument, "Fft: size must be a power of two in [4, 65536]");
    }
    Fft f;
    f.n_ = n;
    f.cos_.resize(n / 2u);
    f.sin_.resize(n / 2u);
    for (uint32_t k = 0; k < n / 2u; ++k) {
        const double a = 2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(n);
        f.cos_[k] = static_cast<float>(std::cos(a));
        f.sin_[k] = static_cast<float>(std::sin(a));
    }
    f.scratchRe_.assign(n / 2u, 0.0f);
    f.scratchIm_.assign(n / 2u, 0.0f);
    return f;
}

void Fft::complexTransform(std::span<float> re, std::span<float> im, uint32_t m, bool inverse) const noexcept {
    if (!isPow2(m) || m < 2u || m > n_ || re.size() < m || im.size() < m) {
        return;
    }
    float* r = re.data();
    float* i = im.data();
    bitReverse(r, i, m);
    const float sign = inverse ? 1.0f : -1.0f;
    for (uint32_t len = 2u; len <= m; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const uint32_t stride = n_ / len;
        for (uint32_t base = 0; base < m; base += len) {
            for (uint32_t k = 0; k < half; ++k) {
                const float wr = cos_[k * stride];
                const float wi = sign * sin_[k * stride];
                const uint32_t a = base + k;
                const uint32_t b = a + half;
                const float tr = r[b] * wr - i[b] * wi;
                const float ti = r[b] * wi + i[b] * wr;
                r[b] = r[a] - tr;
                i[b] = i[a] - ti;
                r[a] += tr;
                i[a] += ti;
            }
        }
    }
    if (inverse) {
        const float s = 1.0f / static_cast<float>(m);
        for (uint32_t k = 0; k < m; ++k) {
            r[k] *= s;
            i[k] *= s;
        }
    }
}

void Fft::realForward(std::span<const float> in, std::span<float> outRe, std::span<float> outIm) noexcept {
    const uint32_t m = n_ / 2u;
    if (in.size() < n_ || outRe.size() < m + 1u || outIm.size() < m + 1u) {
        return;
    }
    float* zr = scratchRe_.data();
    float* zi = scratchIm_.data();
    for (uint32_t j = 0; j < m; ++j) {
        zr[j] = in[2u * j];
        zi[j] = in[2u * j + 1u];
    }
    complexTransform(scratchRe_, scratchIm_, m, false);
    // Split the even / odd spectra: X[k] = E[k] + W^k O[k], W = exp(-2 pi i / n).
    for (uint32_t k = 0; k <= m; ++k) {
        const uint32_t ka = (k == m) ? 0u : k;
        const uint32_t kb = (k == 0u) ? 0u : m - k;
        const float ar = zr[ka], ai = zi[ka];
        const float br = zr[kb], bi = -zi[kb]; // conj(Z[m - k])
        const float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
        const float dr = ar - br, di = ai - bi;
        const float or_ = 0.5f * di, oi = -0.5f * dr; // (Zk - Zc) / (2i)
        const float wr = (k == m) ? -1.0f : cos_[k];
        const float wi = (k == m) ? 0.0f : -sin_[k];
        outRe[k] = er + (or_ * wr - oi * wi);
        outIm[k] = ei + (or_ * wi + oi * wr);
    }
}

void Fft::powerSpectrum(std::span<const float> in, std::span<float> power) noexcept {
    const uint32_t bins = n_ / 2u + 1u;
    if (power.size() < bins || in.size() < n_) {
        return;
    }
    // Same split as realForward(), fused with |X|^2 (the half-size spectrum stays read-only).
    const uint32_t m = n_ / 2u;
    float* zr = scratchRe_.data();
    float* zi = scratchIm_.data();
    for (uint32_t j = 0; j < m; ++j) {
        zr[j] = in[2u * j];
        zi[j] = in[2u * j + 1u];
    }
    complexTransform(scratchRe_, scratchIm_, m, false);
    for (uint32_t k = 0; k <= m; ++k) {
        const uint32_t ka = (k == m) ? 0u : k;
        const uint32_t kb = (k == 0u) ? 0u : m - k;
        const float ar = zr[ka], ai = zi[ka];
        const float br = zr[kb], bi = -zi[kb];
        const float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
        const float dr = ar - br, di = ai - bi;
        const float or_ = 0.5f * di, oi = -0.5f * dr;
        const float wr = (k == m) ? -1.0f : cos_[k];
        const float wi = (k == m) ? 0.0f : -sin_[k];
        const float xr = er + (or_ * wr - oi * wi);
        const float xi = ei + (or_ * wi + oi * wr);
        power[k] = xr * xr + xi * xi;
    }
}

} // namespace cynafr
