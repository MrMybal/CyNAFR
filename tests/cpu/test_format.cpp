// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/model.hpp"
#include "cynafr/core/session.hpp"
#include "cynafr/core/wav.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <vector>

using namespace cynafr;

namespace {

std::vector<float> randomInputs(uint32_t n, uint64_t seed) {
    cynnl::Rng rng(seed);
    std::vector<float> v(static_cast<size_t>(n) * kNetworkInputDim);
    for (float& x : v) {
        x = rng.nextUniform(-2.0f, 2.0f);
    }
    return v;
}

AfrModel makeModel(AfrPreset preset, uint32_t lookahead) {
    AfrModelInfo info;
    info.preset = preset;
    info.lookahead = lookahead;
    info.trainedSteps = 1234;
    info.trainLoss = 0.25f;
    info.validationMae = 0.031f;
    auto m = AfrModel::create(info, 99).value();
    for (uint32_t i = 0; i < kNormalizedInputDim; ++i) {
        m.normalization().mean[i] = 0.1f * static_cast<float>(i);
        m.normalization().invStd[i] = 1.0f + 0.01f * static_cast<float>(i);
    }
    m.postProcessDefaults().gateHoldFrames = 7;
    m.postProcessDefaults().enableAutoBlink = true;
    return m;
}

} // namespace

TEST_CASE("ARKit: 52 canonical channels, mirror and articulation mask") {
    CHECK(arkitChannelNames().size() == 52u);
    CHECK(arkitChannelName(ArkitChannel::JawOpen) == "jawOpen");
    CHECK(arkitChannelName(ArkitChannel::TongueOut) == "tongueOut");
    CHECK(findArkitChannel("mouthSmileLeft") == ArkitChannel::MouthSmileLeft);
    CHECK_FALSE(findArkitChannel("notAChannel").has_value());
    CHECK(arkitMirror(ArkitChannel::MouthSmileLeft) == ArkitChannel::MouthSmileRight);
    CHECK(arkitMirror(ArkitChannel::EyeBlinkRight) == ArkitChannel::EyeBlinkLeft);
    CHECK(arkitMirror(ArkitChannel::JawOpen) == ArkitChannel::JawOpen);
    CHECK(isArticulationChannel(ArkitChannel::JawOpen));
    CHECK(isArticulationChannel(ArkitChannel::MouthClose));
    CHECK(isArticulationChannel(ArkitChannel::MouthPucker));
    CHECK(isArticulationChannel(ArkitChannel::CheekPuff));
    CHECK_FALSE(isArticulationChannel(ArkitChannel::MouthSmileLeft));
    CHECK_FALSE(isArticulationChannel(ArkitChannel::BrowInnerUp));
    CHECK_FALSE(isArticulationChannel(ArkitChannel::EyeBlinkLeft));
}

TEST_CASE(".cynafr: round trip preserves network, normalisation, metadata and post-processing") {
    for (AfrPreset preset : {AfrPreset::Tiny, AfrPreset::Balanced}) {
        AfrModel m = makeModel(preset, 1);
        auto bytes = m.serialize().value();
        CHECK(bytes.size() % kCynafrSectionAlignment == 0u);
        auto back = AfrModel::deserialize(bytes);
        REQUIRE(back.ok());
        const AfrModel& b = back.value();
        CHECK(b.info().preset == preset);
        CHECK(b.info().lookahead == 1u);
        CHECK(b.info().trainedSteps == 1234u);
        CHECK(b.info().validationMae == doctest::Approx(0.031f));
        CHECK(b.normalization().mean[17] == m.normalization().mean[17]);
        CHECK(b.normalization().invStd[53] == m.normalization().invStd[53]);
        CHECK(b.postProcessDefaults().gateHoldFrames == 7u);
        CHECK(b.postProcessDefaults().enableAutoBlink);
        auto in = randomInputs(16, 4);
        std::vector<float> o1(16u * kNetworkOutputDim), o2(o1.size());
        REQUIRE(m.inferRaw(in, o1, 16).ok());
        REQUIRE(b.inferRaw(in, o2, 16).ok());
        CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0);
        for (float v : o1) {
            CHECK(v >= 0.0f);
            CHECK(v <= 1.0f);
        }
    }
}

TEST_CASE(".cynafr: file save / load is atomic and exact") {
    AfrModel m = makeModel(AfrPreset::Tiny, 2);
    const auto path = std::filesystem::temp_directory_path() / "cynafr_test_model.cynafr";
    REQUIRE(m.save(path).ok());
    CHECK_FALSE(std::filesystem::exists(std::filesystem::path(path.string() + ".tmp")));
    auto l = AfrModel::load(path);
    REQUIRE(l.ok());
    CHECK(l.value().info().lookahead == 2u);
    std::filesystem::remove(path);
    CHECK_FALSE(AfrModel::load(path).ok());
}

TEST_CASE(".cynafr: CRC32 and structural validation reject corrupted files") {
    AfrModel m = makeModel(AfrPreset::Tiny, 2);
    const auto good = m.serialize().value();
    CynafrFileHeader h;
    std::memcpy(&h, good.data(), sizeof(h));
    CHECK(std::memcmp(h.magic, "CYNAFR\0\n", 8) == 0);
    CHECK(h.sectionCount == 5u);

    // Flipping any byte of the payload is detected (payload or section CRC).
    cynnl::Rng rng(8);
    for (int trial = 0; trial < 64; ++trial) {
        auto bad = good;
        const size_t pos = 64u + rng.nextU32() % (bad.size() - 64u);
        bad[pos] ^= 0x5Au;
        auto r = AfrModel::deserialize(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == StatusCode::ChecksumMismatch);
    }
    // Header corruption.
    {
        auto bad = good;
        bad[12] ^= 1u; // flags
        CHECK(AfrModel::deserialize(bad).status().code == StatusCode::ChecksumMismatch);
    }
    {
        auto bad = good;
        bad[0] = 'X';
        CHECK(AfrModel::deserialize(bad).status().code == StatusCode::InvalidFormat);
    }
    {
        auto bad = good;
        uint32_t v = 2;
        std::memcpy(bad.data() + 8, &v, 4);
        CHECK(AfrModel::deserialize(bad).status().code == StatusCode::Unsupported);
    }
    // Truncation.
    CHECK_FALSE(AfrModel::deserialize(std::span<const uint8_t>(good.data(), good.size() - 64u)).ok());
    CHECK_FALSE(AfrModel::deserialize(std::span<const uint8_t>(good.data(), 10u)).ok());
    // Re-signed file with an unknown section tag: CRCs are fine, the structure is not.
    {
        auto bad = good;
        std::memcpy(bad.data() + 64u, "XXXX", 4);
        CynafrFileHeader hh;
        std::memcpy(&hh, bad.data(), sizeof(hh));
        hh.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(bad.data() + 64u, bad.size() - 64u));
        std::memcpy(bad.data(), &hh, sizeof(hh));
        hh.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(bad.data(), 36u));
        std::memcpy(bad.data(), &hh, sizeof(hh));
        auto r = AfrModel::deserialize(bad);
        CHECK(r.status().code == StatusCode::InvalidFormat);
    }
}

TEST_CASE("Model and session settings: refused outside the ranges that a .cynafr file accepts") {
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const AfrModelInfo info;
    auto network = [&] { return cynnl::CpuNetwork::create(makeNetworkConfig(info.preset, 5)).value(); };
    const auto identity = FeatureNormalization::identity();

    using Change = void (*)(PostProcessConfig&);
    const Change bad[] = {
        [](PostProcessConfig& c) { c.gateHoldFrames = 601u; },
        [](PostProcessConfig& c) { c.gateHoldFrames = 0xFFFFFFFFu; },
        [](PostProcessConfig& c) { c.gateAttackFrames = 601u; },
        [](PostProcessConfig& c) { c.gateReleaseFrames = 601u; },
        [](PostProcessConfig& c) { c.oneEuro.minCutoffHz = 0.0f; },
        [](PostProcessConfig& c) { c.oneEuro.derivativeCutoffHz = -1.0f; },
        [](PostProcessConfig& c) { c.oneEuro.beta = -0.5f; },
        [](PostProcessConfig& c) { c.oneEuro.beta = kNan; },
        [](PostProcessConfig& c) { c.gateThresholdDb = kNan; },
        [](PostProcessConfig& c) { c.gateVoiceThreshold = kInf; },
        [](PostProcessConfig& c) { c.blinkMaxIntervalS = kInf; },
    };
    auto good = std::make_shared<const AfrModel>(AfrModel::create(info, 5).value());
    for (size_t i = 0; i < std::size(bad); ++i) {
        CAPTURE(i);
        PostProcessConfig post;
        bad[i](post);
        CHECK(AfrModel::fromNetwork(network(), info, identity, post).status().code == StatusCode::InvalidArgument);
        // The override of a session.
        AfrSessionConfig cfg;
        cfg.post = post;
        CHECK(CpuAfrSession::create(good, cfg).status().code == StatusCode::InvalidArgument);
        // A model changed after its creation: no session, and no file that load() would refuse.
        auto changed = AfrModel::create(info, 5).value();
        bad[i](changed.postProcessDefaults());
        CHECK_FALSE(changed.serialize().ok());
        CHECK_FALSE(CpuAfrSession::create(std::make_shared<const AfrModel>(std::move(changed))).ok());
    }
    for (float v : {kNan, kInf, 0.0f, -1.0f}) {
        CAPTURE(v);
        auto norm = identity;
        norm.invStd[3] = v;
        CHECK_FALSE(AfrModel::fromNetwork(network(), info, norm).ok());
        auto changed = AfrModel::create(info, 5).value();
        changed.normalization() = norm;
        CHECK_FALSE(changed.serialize().ok());
    }
    // The limits themselves are valid, everywhere.
    PostProcessConfig edge;
    edge.gateHoldFrames = edge.gateAttackFrames = edge.gateReleaseFrames = 600u;
    edge.oneEuro.beta = 0.0f;
    auto m = AfrModel::fromNetwork(network(), info, identity, edge);
    REQUIRE(m.ok());
    auto file = m.value().serialize().value();
    CHECK(AfrModel::deserialize(file).ok());
    // The same file with a hold of 601 frames, signed again: refused as a malformed file.
    CynafrSectionEntry e;
    std::memcpy(&e, file.data() + sizeof(CynafrFileHeader) + 2u * sizeof(e), sizeof(e));
    REQUIRE(std::memcmp(e.tag, "POST", 4) == 0);
    const uint32_t hold = 601u;
    std::memcpy(file.data() + e.offset + 24u, &hold, 4);
    e.crc32 = cynnl::crc32(std::span<const uint8_t>(file.data() + e.offset, static_cast<size_t>(e.byteSize)));
    std::memcpy(file.data() + sizeof(CynafrFileHeader) + 2u * sizeof(e), &e, sizeof(e));
    CynafrFileHeader h;
    std::memcpy(&h, file.data(), sizeof(h));
    h.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(file.data() + sizeof(h), file.size() - sizeof(h)));
    std::memcpy(file.data(), &h, sizeof(h));
    h.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(file.data(), 36u));
    std::memcpy(file.data(), &h, sizeof(h));
    CHECK(AfrModel::deserialize(file).status().code == StatusCode::InvalidFormat);
    AfrSessionConfig cfg;
    cfg.post = edge;
    CHECK(CpuAfrSession::create(good, cfg).ok());
}

TEST_CASE("WAV: 16-bit and float round trips, stereo downmix") {
    std::vector<float> s(1000);
    for (size_t i = 0; i < s.size(); ++i) {
        s[i] = 0.8f * std::sin(0.05f * static_cast<float>(i));
    }
    auto pcm = parseWav(encodeWav(s, 48000u, WavSampleFormat::Pcm16).value()).value();
    CHECK(pcm.sampleRate == 48000u);
    CHECK(pcm.samples.size() == s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        CHECK(std::abs(pcm.samples[i] - s[i]) < 1.0f / 16384.0f);
    }
    auto flt = parseWav(encodeWav(s, 16000u, WavSampleFormat::Float32).value()).value();
    CHECK(flt.isFloat);
    for (size_t i = 0; i < s.size(); ++i) {
        CHECK(flt.samples[i] == s[i]);
    }
    // Hand-made stereo 16-bit file: L = 0.5, R = -0.25 -> mono 0.125.
    auto bytes = encodeWav(std::vector<float>(4, 0.0f), 8000u).value();
    bytes[22] = 2;           // channels
    bytes[32] = 4;           // block align
    const int16_t l = 16384, r = -8192;
    std::memcpy(bytes.data() + 44, &l, 2);
    std::memcpy(bytes.data() + 46, &r, 2);
    auto st = parseWav(bytes).value();
    CHECK(st.channels == 2u);
    CHECK(st.samples.size() == 2u);
    CHECK(st.samples[0] == doctest::Approx(0.125f).epsilon(1e-3));
    CHECK_FALSE(parseWav(std::vector<uint8_t>{'R', 'I', 'F', 'F'}).ok());
}
