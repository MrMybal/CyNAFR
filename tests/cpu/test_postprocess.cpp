// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/postprocess.hpp"

#include <cmath>
#include <vector>

using namespace cynafr;

TEST_CASE("One-Euro: smooths still noise, follows a plosive opening within 3 frames") {
    OneEuroFilter f;
    f.configure(60.0f, OneEuroParams{});
    cynnl::Rng rng(2);
    double rawVar = 0.0, outVar = 0.0;
    for (int i = 0; i < 600; ++i) {
        const float noise = rng.nextUniform(-0.02f, 0.02f);
        const float y = f.filter(0.1f + noise);
        if (i > 60) {
            rawVar += static_cast<double>(noise) * noise;
            outVar += (static_cast<double>(y) - 0.1) * (static_cast<double>(y) - 0.1);
        }
    }
    MESSAGE("One-Euro noise variance reduction: " << rawVar / outVar << "x");
    CHECK(outVar * 5.0 < rawVar);

    OneEuroFilter g;
    g.configure(60.0f, OneEuroParams{});
    for (int i = 0; i < 30; ++i) {
        g.filter(0.0f);
    }
    float y = 0.0f;
    for (int i = 0; i < 3; ++i) {
        y = g.filter(0.7f);
    }
    CHECK(y > 0.9f * 0.7f);
    CHECK(OneEuroFilter::alpha(1.0f, 60.0f) == doctest::Approx(1.0f / (1.0f + 60.0f / (2.0f * 3.14159265f))).epsilon(1e-4));
}

TEST_CASE("Silence gate: exact zero in silence, holds short closures, opens in one frame") {
    PostProcessConfig cfg;
    SilenceGate gate;
    gate.configure(cfg);
    CHECK(gate.gain() == 0.0f); // starts closed
    CHECK(gate.update(-20.0f, 0.9f) == 1.0f); // opens immediately
    for (uint32_t i = 0; i < cfg.gateHoldFrames; ++i) {
        CHECK(gate.update(-90.0f, 0.0f) == 1.0f); // P/B closure: still open
    }
    float g = 1.0f;
    for (uint32_t i = 0; i < cfg.gateReleaseFrames; ++i) {
        g = gate.update(-90.0f, 0.0f);
    }
    CHECK(g == 0.0f);
    CHECK(gate.update(-90.0f, 0.0f) == 0.0f);
    // Loud but voice activity says silence (e.g. background noise): also closes after the hold.
    gate.reset();
    gate.update(-20.0f, 0.9f);
    for (int i = 0; i < 40; ++i) {
        g = gate.update(-30.0f, 0.05f);
    }
    CHECK(g == 0.0f);
}

TEST_CASE("PostProcessor: articulation channels gated, expression channels kept, blink overlay") {
    PostProcessConfig cfg;
    cfg.enableAutoBlink = false;
    PostProcessor pp;
    pp.configure(cfg);
    std::vector<float> raw(kNetworkOutputDim, 0.0f);
    raw[idx(ArkitChannel::JawOpen)] = 0.3f;
    raw[idx(ArkitChannel::MouthSmileLeft)] = 0.4f;
    raw[kVoiceActivityOutput] = 0.0f;
    ArkitWeights w{};
    float vad = 0.0f;
    for (int i = 0; i < 30; ++i) {
        pp.process(raw, -95.0f, w, vad);
    }
    CHECK(w[idx(ArkitChannel::JawOpen)] == 0.0f);
    CHECK(w[idx(ArkitChannel::MouthSmileLeft)] == doctest::Approx(0.4f).epsilon(1e-3));
    raw[kVoiceActivityOutput] = 1.0f;
    pp.process(raw, -20.0f, w, vad);
    CHECK(w[idx(ArkitChannel::JawOpen)] == doctest::Approx(0.3f).epsilon(1e-3));

    cfg.enableAutoBlink = true;
    pp.configure(cfg);
    uint32_t blinks = 0;
    bool closed = false;
    float maxBlink = 0.0f;
    for (int i = 0; i < 60 * 30; ++i) {
        pp.process(raw, -20.0f, w, vad);
        const float b = w[idx(ArkitChannel::EyeBlinkLeft)];
        CHECK(b == w[idx(ArkitChannel::EyeBlinkRight)]);
        maxBlink = std::max(maxBlink, b);
        if (b > 0.9f && !closed) {
            ++blinks;
        }
        closed = b > 0.9f;
    }
    MESSAGE("blinks in 30 s: " << blinks);
    CHECK(maxBlink == doctest::Approx(1.0f));
    CHECK(blinks >= 5u);
    CHECK(blinks <= 15u);
}
