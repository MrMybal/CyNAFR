// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynafr/core/dsp.hpp"
#include "cynafr/core/frontend.hpp"
#include "cynafr/core/synth.hpp"

#include <cmath>
#include <numbers>
#include <vector>

using namespace cynafr;

namespace {

std::vector<float> sine(float hz, float amp, uint32_t rate, uint32_t n, float phase = 0.0f) {
    std::vector<float> v(n);
    for (uint32_t i = 0; i < n; ++i) {
        v[i] = amp * std::sin(2.0f * std::numbers::pi_v<float> * hz * static_cast<float>(i) / static_cast<float>(rate) + phase);
    }
    return v;
}

} // namespace

TEST_CASE("FFT: complex transform matches the naive DFT and inverts") {
    auto fft = Fft::create(64).value();
    cynnl::Rng rng(3);
    std::vector<float> re(64), im(64), re0, im0;
    for (uint32_t i = 0; i < 64; ++i) {
        re[i] = rng.nextUniform(-1.0f, 1.0f);
        im[i] = rng.nextUniform(-1.0f, 1.0f);
    }
    re0 = re;
    im0 = im;
    fft.complexTransform(re, im, 64);
    double maxErr = 0.0;
    for (uint32_t k = 0; k < 64; ++k) {
        double sr = 0.0, si = 0.0;
        for (uint32_t j = 0; j < 64; ++j) {
            const double a = -2.0 * std::numbers::pi * j * k / 64.0;
            sr += re0[j] * std::cos(a) - im0[j] * std::sin(a);
            si += re0[j] * std::sin(a) + im0[j] * std::cos(a);
        }
        maxErr = std::max({maxErr, std::abs(sr - re[k]), std::abs(si - im[k])});
    }
    CHECK(maxErr < 1e-4);
    fft.complexTransform(re, im, 64, true);
    for (uint32_t i = 0; i < 64; ++i) {
        CHECK(re[i] == doctest::Approx(re0[i]).epsilon(1e-5));
        CHECK(im[i] == doctest::Approx(im0[i]).epsilon(1e-5));
    }
}

TEST_CASE("FFT: Parseval identity on the 512-point real FFT") {
    auto fft = Fft::create(kFftSize).value();
    cynnl::Rng rng(11);
    std::vector<float> x(kFftSize), power(kSpectrumBins), re(kSpectrumBins), im(kSpectrumBins);
    for (float& v : x) {
        v = rng.nextUniform(-1.0f, 1.0f);
    }
    fft.powerSpectrum(x, power);
    fft.realForward(x, re, im);
    double timeEnergy = 0.0;
    for (float v : x) {
        timeEnergy += static_cast<double>(v) * v;
    }
    double freqEnergy = power[0] + power[kFftSize / 2];
    for (uint32_t k = 1; k < kFftSize / 2; ++k) {
        freqEnergy += 2.0 * power[k];
        CHECK(power[k] == doctest::Approx(re[k] * re[k] + im[k] * im[k]).epsilon(1e-4));
    }
    freqEnergy /= kFftSize;
    CHECK(freqEnergy == doctest::Approx(timeEnergy).epsilon(1e-4));
    CHECK(std::abs(im[0]) < 1e-4f);
    CHECK(std::abs(im[kFftSize / 2]) < 1e-4f);
}

TEST_CASE("FFT: sinusoid peaks land on the expected bins") {
    auto fft = Fft::create(kFftSize).value();
    std::vector<float> power(kSpectrumBins);
    for (float hz : {1250.0f, 1000.0f, 3125.0f, 6000.0f}) {
        auto x = sine(hz, 0.8f, kInternalSampleRate, kFftSize);
        fft.powerSpectrum(x, power);
        uint32_t best = 0;
        for (uint32_t k = 1; k < kSpectrumBins; ++k) {
            if (power[k] > power[best]) {
                best = k;
            }
        }
        const float binHz = static_cast<float>(kInternalSampleRate) / kFftSize;
        CHECK(std::abs(static_cast<float>(best) * binHz - hz) <= 0.5f * binHz + 1e-3f);
    }
    // Exactly on bin 40: amplitude A gives |X| = A N / 2.
    auto x = sine(1250.0f, 0.5f, kInternalSampleRate, kFftSize);
    fft.powerSpectrum(x, power);
    CHECK(std::sqrt(power[40]) == doctest::Approx(0.5f * kFftSize / 2.0f).epsilon(1e-3));
}

TEST_CASE("Mel filterbank: triangles cover the band, tone hits the right band") {
    auto mel = MelFilterbank::create().value();
    for (uint32_t b = 0; b < kMelBands; ++b) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < kSpectrumBins; ++k) {
            CHECK(mel.weight(b, k) >= 0.0f);
            CHECK(mel.weight(b, k) <= 1.0f);
            sum += mel.weight(b, k);
        }
        CHECK(sum > 0.0f);
    }
    CHECK(hzToMel(melToHz(1234.5f)) == doctest::Approx(1234.5f).epsilon(1e-4));
    auto fe = AudioFrontend::create().value();
    for (float hz : {300.0f, 1000.0f, 4000.0f}) {
        auto x = sine(hz, 0.5f, kInternalSampleRate, kWindowSamples);
        FrameFeatures f;
        fe.analyzeWindow(x, 0.0f, f);
        uint32_t best = 0;
        for (uint32_t b = 1; b < kMelBands; ++b) {
            if (f.logMel[b] > f.logMel[best]) {
                best = b;
            }
        }
        // The band whose triangle peaks closest to the tone wins.
        const float melLo = hzToMel(kMelLowHz), melHi = hzToMel(kMelHighHz);
        const float centre = melToHz(melLo + (melHi - melLo) * static_cast<float>(best + 1) / (kMelBands + 1));
        const float step = (melHi - melLo) / (kMelBands + 1);
        CHECK(std::abs(hzToMel(centre) - hzToMel(hz)) <= step);
    }
}

TEST_CASE("Front end: RMS dB and zero-crossing rate") {
    auto fe = AudioFrontend::create().value();
    FrameFeatures f;
    auto x = sine(200.0f, 0.5f, kInternalSampleRate, kWindowSamples, 0.3f);
    fe.analyzeWindow(x, 0.0f, f);
    CHECK(f.base[kRmsFeature] == doctest::Approx(20.0f * std::log10(0.5f / std::sqrt(2.0f))).epsilon(0.02));
    CHECK(f.base[kZcrFeature] == doctest::Approx(2.0f * 200.0f / kInternalSampleRate).epsilon(0.15));
    x = sine(4000.0f, 0.5f, kInternalSampleRate, kWindowSamples, 0.3f);
    fe.analyzeWindow(x, 0.0f, f);
    CHECK(f.base[kZcrFeature] == doctest::Approx(0.5f).epsilon(0.05));
    std::vector<float> zeros(kWindowSamples, 0.0f);
    fe.analyzeWindow(zeros, 0.0f, f);
    CHECK(f.base[kRmsFeature] == AudioFrontend::kRmsFloorDb);
    CHECK(f.base[kZcrFeature] == 0.0f);

    // Fricative S vs vowel A from the synthesiser: ZCR separates them immediately.
    auto zcrOf = [&](Phoneme p) {
        SynthUtterance u;
        u.segments = {{Phoneme::Silence, 0.1f}, {p, 0.4f}, {Phoneme::Silence, 0.1f}};
        auto s = synthesize(u).value();
        auto frames = analyzeSignal(s.audio).value();
        double z = 0.0;
        uint32_t n = 0;
        for (const auto& fr : frames) {
            const double t = frameCenterSeconds(fr.index);
            if (t > 0.2 && t < 0.4) {
                z += fr.base[kZcrFeature];
                ++n;
            }
        }
        return z / n;
    };
    const double zS = zcrOf(Phoneme::S), zSH = zcrOf(Phoneme::SH), zA = zcrOf(Phoneme::A), zU = zcrOf(Phoneme::U);
    MESSAGE("ZCR S=" << zS << " SH=" << zSH << " A=" << zA << " U=" << zU);
    CHECK(zS > 3.0 * zA);
    CHECK(zSH > 2.0 * zA);
    CHECK(zS > 3.0 * zU);
}

TEST_CASE("Frame grid: exactly 60 frames per second, hops of 266/267 samples") {
    CHECK(frameStartSample(60) == kInternalSampleRate);
    CHECK(frameStartSample(6000) == 100ull * kInternalSampleRate);
    for (uint64_t k = 0; k < 600; ++k) {
        const uint64_t hop = frameStartSample(k + 1) - frameStartSample(k);
        CHECK((hop == 266u || hop == 267u));
    }
    CHECK(analysisFrameCount(kInternalSampleRate) == 59u);
    CHECK(analysisFrameCount(kWindowSamples) == 1u);
    CHECK(analysisFrameCount(kWindowSamples - 1) == 0u);
}

TEST_CASE("Streaming front end equals offline analysis, whatever the chunking") {
    cynnl::Rng rng(5);
    std::vector<float> pcm(16000u * 2u);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.3f * std::sin(0.01f * static_cast<float>(i)) + 0.05f * rng.nextUniform(-1.0f, 1.0f);
    }
    auto offline = analyzeSignal(pcm).value();
    auto fe = AudioFrontend::create().value();
    size_t pos = 0, got = 0;
    FrameFeatures f;
    while (pos < pcm.size()) {
        const size_t n = std::min<size_t>(1 + rng.nextU32() % 700u, pcm.size() - pos);
        size_t fed = 0;
        while (fed < n) {
            fed += fe.pushSamples(std::span<const float>(pcm.data() + pos + fed, n - fed));
            while (fe.popFrame(f)) {
                REQUIRE(got < offline.size());
                CHECK(f.index == got);
                for (uint32_t i = 0; i < kBaseFeatureDim; ++i) {
                    CHECK(f.base[i] == offline[got].base[i]);
                }
                ++got;
            }
        }
        pos += n;
    }
    CHECK(got == offline.size());
}

TEST_CASE("Resampler: 48 kHz and 44.1 kHz -> 16 kHz keeps tones and removes aliases") {
    for (uint32_t rate : {48000u, 44100u, 22050u, 8000u}) {
        auto rs = StreamingResampler::create(rate).value();
        const float hz = 1000.0f;
        auto in = sine(hz, 0.5f, rate, rate);
        std::vector<float> out(rs.maxOutput(static_cast<uint32_t>(in.size())));
        uint32_t produced = 0;
        for (size_t pos = 0; pos < in.size(); pos += 480) {
            const size_t n = std::min<size_t>(480, in.size() - pos);
            produced += rs.process(std::span<const float>(in.data() + pos, n),
                                   std::span<float>(out.data() + produced, out.size() - produced));
        }
        CHECK(produced > 15800u);
        double maxErr = 0.0;
        for (uint32_t j = 200; j < produced; ++j) {
            const double ideal = 0.5 * std::sin(2.0 * std::numbers::pi * hz * j / kInternalSampleRate);
            maxErr = std::max(maxErr, std::abs(ideal - out[j]));
        }
        MESSAGE("resampler " << rate << " Hz: max error " << maxErr);
        CHECK(maxErr < (rate == 8000u ? 2e-2 : 5e-3));
    }
    // A 12 kHz tone at 48 kHz is above the 8 kHz Nyquist of the output: strongly attenuated.
    auto rs = StreamingResampler::create(48000u).value();
    auto in = sine(12000.0f, 0.5f, 48000u, 48000u);
    std::vector<float> out(rs.maxOutput(48000u));
    const uint32_t produced = rs.process(in, out);
    double peak = 0.0;
    for (uint32_t j = 200; j < produced; ++j) {
        peak = std::max(peak, static_cast<double>(std::abs(out[j])));
    }
    CHECK(peak < 0.01);
    auto pass = StreamingResampler::create(16000u).value();
    CHECK(pass.passthrough());
    CHECK(pass.latencyOutputSamples() == 0.0);
}
