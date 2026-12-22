// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/session.hpp"
#include "cynafr/core/synth.hpp"
#include "cynafr/train/dataset.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

using namespace cynafr;

// ---------------------------------------------------------------------------------------------
// Allocation counter: replaces the global operator new / delete of the test executable and counts
// every allocation made by the thread that armed the counter.
// ---------------------------------------------------------------------------------------------
namespace {
thread_local bool tArmed = false;
std::atomic<uint64_t> gAllocations{0};

void* countedAlloc(std::size_t n, std::size_t align) {
    if (tArmed) {
        gAllocations.fetch_add(1, std::memory_order_relaxed);
    }
    if (n == 0) {
        n = 1;
    }
    void* p = nullptr;
    if (align <= alignof(std::max_align_t)) {
        p = std::malloc(n);
    } else {
#if defined(_MSC_VER)
        p = _aligned_malloc(n, align);
#else
        p = std::aligned_alloc(align, (n + align - 1) / align * align);
#endif
    }
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
void countedFree(void* p, std::size_t align) noexcept {
    if (!p) {
        return;
    }
    if (align <= alignof(std::max_align_t)) {
        std::free(p);
    } else {
#if defined(_MSC_VER)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
}

struct AllocationScope {
    uint64_t start;
    AllocationScope() : start(gAllocations.load()) { tArmed = true; }
    ~AllocationScope() { tArmed = false; }
    uint64_t count() const { return gAllocations.load() - start; }
};
} // namespace

void* operator new(std::size_t n) { return countedAlloc(n, alignof(std::max_align_t)); }
void* operator new[](std::size_t n) { return countedAlloc(n, alignof(std::max_align_t)); }
void* operator new(std::size_t n, std::align_val_t a) { return countedAlloc(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return countedAlloc(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { countedFree(p, alignof(std::max_align_t)); }
void operator delete[](void* p) noexcept { countedFree(p, alignof(std::max_align_t)); }
void operator delete(void* p, std::size_t) noexcept { countedFree(p, alignof(std::max_align_t)); }
void operator delete[](void* p, std::size_t) noexcept { countedFree(p, alignof(std::max_align_t)); }
void operator delete(void* p, std::align_val_t a) noexcept { countedFree(p, static_cast<std::size_t>(a)); }
void operator delete[](void* p, std::align_val_t a) noexcept { countedFree(p, static_cast<std::size_t>(a)); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { countedFree(p, static_cast<std::size_t>(a)); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { countedFree(p, static_cast<std::size_t>(a)); }

namespace {

std::shared_ptr<const AfrModel> randomModel(uint32_t lookahead) {
    AfrModelInfo info;
    info.lookahead = lookahead;
    return std::make_shared<const AfrModel>(AfrModel::create(info, 1234).value());
}

std::vector<float> speechAudio(uint32_t rate, uint64_t seed, float seconds = 2.0f) {
    cynnl::Rng rng(seed);
    auto u = randomUtterance(rng, seconds, emotionOneHot(Emotion::Neutral));
    return synthesize(u, rate).value().audio;
}

bool allFinite(const AfrFrame& f, std::span<const float> raw) {
    bool ok = std::isfinite(f.voiceActivity) && std::isfinite(f.rmsDb) && std::isfinite(f.gateGain) &&
              std::isfinite(f.jawPitch) && std::isfinite(f.jawYaw);
    for (float v : f.eyeLeft) ok = ok && std::isfinite(v);
    for (float v : f.eyeRight) ok = ok && std::isfinite(v);
    for (float v : f.weights) ok = ok && std::isfinite(v);
    for (float v : raw) ok = ok && std::isfinite(v);
    return ok;
}

bool sameFrame(const AfrFrame& a, const AfrFrame& b) {
    return a.index == b.index && a.timeSeconds == b.timeSeconds && a.weights == b.weights &&
           a.voiceActivity == b.voiceActivity && a.rmsDb == b.rmsDb && a.gateGain == b.gateGain &&
           a.jawPitch == b.jawPitch && a.jawYaw == b.jawYaw && a.eyeLeft == b.eyeLeft && a.eyeRight == b.eyeRight;
}

} // namespace

TEST_CASE("CpuAfrSession::pushAudioAndEval performs zero heap allocation while streaming") {
    {
        // The counter itself works.
        // (direct operator new calls: unlike new-expressions, the compiler may not elide them)
        AllocationScope probe;
        void* a = ::operator new(16);
        void* b = ::operator new(32, std::align_val_t{64});
        ::operator delete(b, std::align_val_t{64});
        ::operator delete(a);
        CHECK(probe.count() == 2u);
    }
    for (uint32_t rate : {16000u, 48000u, 44100u}) {
        auto session = CpuAfrSession::create(randomModel(2), {.inputSampleRate = rate}).value();
        const auto audio = speechAudio(rate, 3, 3.0f);
        std::vector<AfrFrame> frames(16);
        // Warm-up (first call may touch lazily initialised state of the C++ runtime).
        session.pushAudioAndEval(std::span<const float>(audio.data(), rate / 10u), frames);
        uint64_t produced = 0;
        uint64_t allocations = 0;
        {
            AllocationScope scope;
            size_t pos = rate / 10u;
            const size_t block = rate / 100u; // 10 ms blocks, like an audio callback
            while (pos + block <= audio.size()) {
                const auto r = session.pushAudioAndEval(std::span<const float>(audio.data() + pos, block), frames);
                produced += r.framesProduced;
                pos += block;
            }
            allocations = scope.count();
        }
        MESSAGE(rate << " Hz: " << produced << " frames streamed, " << allocations << " heap allocations");
        CHECK(produced > 150u);
        CHECK(allocations == 0u);
    }
}

TEST_CASE("CpuAfrSession: streaming output == offline assembled inputs (raw network)") {
    auto model = randomModel(2);
    AfrSessionConfig cfg;
    PostProcessConfig off;
    off.enableOneEuro = false;
    off.enableGate = false;
    cfg.post = off;
    cfg.emotion = emotionOneHot(Emotion::Happy, 0.8f);
    auto session = CpuAfrSession::create(model, cfg).value();
    const auto audio = speechAudio(16000u, 9);

    // Offline: analyse everything, then build the training-set inputs with the model's
    // normalisation (exactly what the trainer feeds the network).
    AfrDataset ds;
    const auto frameCount = analysisFrameCount(audio.size());
    std::vector<float> dummyTargets(static_cast<size_t>(frameCount) * kNetworkOutputDim, 0.0f);
    REQUIRE(appendSequence(ds, audio, dummyTargets, cfg.emotion).ok());
    auto set = makeTrainingSet(ds, 2, 2, &model->normalization()).value();
    std::vector<float> offline(static_cast<size_t>(set.frameCount) * kNetworkOutputDim);
    REQUIRE(model->inferRaw(set.inputs, offline, set.frameCount).ok());

    std::vector<AfrFrame> frames(1);
    uint64_t checked = 0;
    for (size_t pos = 0; pos < audio.size(); pos += 160) {
        const auto r = session.pushAudioAndEval(std::span<const float>(audio.data() + pos, std::min<size_t>(160, audio.size() - pos)), frames);
        REQUIRE(r.framesProduced <= 1u);
        if (r.framesProduced == 1u) {
            const uint64_t t = session.lastFrame().index;
            const auto raw = session.lastRawOutput();
            for (uint32_t c = 0; c < kNetworkOutputDim; ++c) {
                CHECK(raw[c] == doctest::Approx(offline[t * kNetworkOutputDim + c]).epsilon(1e-6));
            }
            ++checked;
        }
    }
    // The stream cannot evaluate the last `lookahead` frames (their future is not known yet).
    CHECK(checked == set.frameCount - 2u);
}

TEST_CASE("CpuAfrSession: timing, latency and frame ordering at 48 kHz") {
    auto session = CpuAfrSession::create(randomModel(2), {.inputSampleRate = 48000u}).value();
    std::vector<float> audio(48000u * 2u, 0.0f);
    std::vector<AfrFrame> frames(256);
    const auto r = session.pushAudioAndEval(audio, frames);
    CHECK(r.framesProduced >= 115u);
    CHECK(r.framesProduced <= 118u);
    CHECK(r.framesWritten == r.framesProduced);
    for (uint32_t i = 1; i < r.framesWritten; ++i) {
        CHECK(frames[i].index == frames[i - 1].index + 1u);
        CHECK(frames[i].timeSeconds > frames[i - 1].timeSeconds);
    }
    CHECK(frames[0].index == 0u);
    CHECK(frames[0].timeSeconds == doctest::Approx(0.0125));
    MESSAGE("algorithmic latency at 48 kHz, lookahead 2: " << session.latencySeconds() * 1000.0 << " ms");
    CHECK(session.latencySeconds() < 0.05);
    // Too small output span: keeps the newest frames in order.
    std::vector<AfrFrame> two(2);
    const auto r2 = session.pushAudioAndEval(std::span<const float>(audio.data(), 48000u / 10u), two);
    CHECK(r2.framesWritten == 2u);
    CHECK(two[1].index == session.lastFrame().index);
    CHECK(two[0].index + 1u == two[1].index);
}

TEST_CASE("CpuAfrSession: digital silence keeps the mouth closed even with random weights") {
    auto session = CpuAfrSession::create(randomModel(0)).value();
    std::vector<float> silence(16000u * 2u, 0.0f);
    std::vector<AfrFrame> frames(200);
    const auto r = session.pushAudioAndEval(silence, frames);
    REQUIRE(r.framesWritten > 100u);
    for (uint32_t i = 0; i < r.framesWritten; ++i) {
        for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
            if (isArticulationChannel(static_cast<ArkitChannel>(c))) {
                CHECK(frames[i].weights[c] == 0.0f);
            }
        }
        CHECK(frames[i].gateGain == 0.0f);
    }
}

TEST_CASE("CpuAfrSession: a non-finite sample is heard as silence, every output stays finite") {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    constexpr float kMax = std::numeric_limits<float>::max();
    auto model = randomModel(1);
    for (uint32_t rate : {16000u, 48000u}) {
        const auto audio = speechAudio(rate, 21, 1.0f);
        const size_t block = rate / 100u;
        // Non-finite: exactly the stream whose bad samples are 0. Huge but finite: only stays finite.
        for (float bad : {kNan, kInf, -kInf, 1e30f, kMax, -kMax}) {
            const std::string label = std::to_string(rate) + " Hz, sample " + std::to_string(bad);
            CAPTURE(label);
            auto dirty = audio, zeroed = audio;
            const size_t at = 30u * block;
            for (size_t i = 0; i < 40u; ++i) { // a burst longer than the resampler kernel
                dirty[at + i] = bad;
                zeroed[at + i] = 0.0f;
            }
            AfrSessionConfig cfg;
            cfg.inputSampleRate = rate;
            auto a = CpuAfrSession::create(model, cfg).value();
            auto b = CpuAfrSession::create(model, cfg).value();
            std::array<AfrFrame, 1> fa, fb;
            uint32_t frames = 0, nonFinite = 0, different = 0;
            for (size_t pos = 0; pos + block <= audio.size(); pos += block) {
                const auto ra = a.pushAudioAndEval(std::span<const float>(dirty.data() + pos, block), fa);
                const auto rb = b.pushAudioAndEval(std::span<const float>(zeroed.data() + pos, block), fb);
                REQUIRE(ra.framesWritten == rb.framesWritten);
                if (ra.framesWritten == 1u) {
                    ++frames;
                    nonFinite += allFinite(fa[0], a.lastRawOutput()) ? 0u : 1u;
                    different += sameFrame(fa[0], fb[0]) ? 0u : 1u;
                }
            }
            CHECK(frames > 50u);
            CHECK(nonFinite == 0u);
            if (!std::isfinite(bad)) {
                CHECK(different == 0u);
            }
        }
    }
}

TEST_CASE("CpuAfrSession::flush: the last frames come out and the mouth closes") {
    auto articulation = [](const AfrFrame& f) {
        float m = 0.0f;
        for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
            if (isArticulationChannel(static_cast<ArkitChannel>(c))) {
                m = std::max(m, f.weights[c]);
            }
        }
        return m;
    };
    for (uint32_t rate : {8000u, 16000u, 44100u, 192000u}) {
        for (uint32_t lookahead : {0u, 2u}) {
            CAPTURE(rate);
            CAPTURE(lookahead);
            AfrSessionConfig cfg;
            cfg.inputSampleRate = rate;
            cfg.post = PostProcessConfig{};
            cfg.post->gateVoiceThreshold = 0.0f; // untrained model: the level alone opens the gate
            auto model = randomModel(lookahead);
            auto session = CpuAfrSession::create(model, cfg).value();
            // A sound cut while it is loud, then the same one followed by silence in the stream.
            std::vector<float> audio(rate / 2u + 7u);
            for (size_t i = 0; i < audio.size(); ++i) {
                audio[i] = 0.3f * std::sin(6.2831853f * 220.0f * static_cast<float>(i) / static_cast<float>(rate));
            }
            auto padded = audio;
            padded.resize(audio.size() + rate, 0.0f);
            std::vector<AfrFrame> all(256);
            const auto rAll = CpuAfrSession::create(model, cfg).value().pushAudioAndEval(padded, all);
            REQUIRE(rAll.framesWritten == rAll.framesProduced);

            std::vector<AfrFrame> frames(256);
            const auto pushed = session.pushAudioAndEval(audio, frames);
            // Without flush the face stays like this: mouth open, last frames missing.
            REQUIRE(articulation(session.lastFrame()) > 0.05f);
            REQUIRE(session.lastFrame().timeSeconds < 0.5);

            std::vector<AfrFrame> tail(session.maxFlushFrames());
            AfrPushResult r;
            uint64_t allocations = 0;
            {
                AllocationScope scope;
                r = session.flush(tail);
                allocations = scope.count();
            }
            CHECK(allocations == 0u);
            REQUIRE(r.framesProduced > lookahead);
            CHECK(r.framesProduced <= session.maxFlushFrames());
            CHECK(r.framesWritten == r.framesProduced);
            for (uint32_t i = 0; i < r.framesWritten; ++i) {
                CHECK(sameFrame(tail[i], all[pushed.framesProduced + i]));
            }
            const AfrFrame& last = tail[r.framesWritten - 1u];
            CHECK(last.timeSeconds > 0.5);
            CHECK(last.gateGain == 0.0f);
            CHECK(articulation(last) == 0.0f);

            // Nothing left to say, until audio comes back.
            CHECK(session.flush(tail).framesProduced == 0u);
            const auto again = session.pushAudioAndEval(audio, frames);
            REQUIRE(again.framesWritten > 0u);
            CHECK(frames[0].index == last.index + 1u);
            CHECK(session.flush({}).framesProduced > 0u);
            CHECK(articulation(session.lastFrame()) == 0.0f);
            session.reset();
            CHECK(session.flush(tail).framesProduced == 0u);
        }
    }
}

TEST_CASE("CpuAfrSession::flush: ends without the gate, or with a gate that never closes") {
    auto model = randomModel(2);
    const auto audio = speechAudio(16000u, 5, 0.5f);
    auto silent = CpuAfrSession::create(model).value();
    silent.pushAudioAndEval(std::vector<float>(16000u, 0.0f), {});
    for (bool gate : {false, true}) {
        AfrSessionConfig cfg;
        cfg.post = PostProcessConfig{};
        cfg.post->enableGate = gate;
        cfg.post->gateThresholdDb = -200.0f; // below the level of digital silence
        cfg.post->gateVoiceThreshold = 0.0f;
        auto session = CpuAfrSession::create(model, cfg).value();
        session.pushAudioAndEval(audio, {});
        std::vector<AfrFrame> tail(session.maxFlushFrames());
        const auto r = session.flush(tail);
        CHECK(r.framesProduced > 0u);
        CHECK(r.framesProduced <= session.maxFlushFrames());
        // The network hears nothing but silence at the end.
        for (uint32_t c = 0; c < kNetworkOutputDim; ++c) {
            CHECK(session.lastRawOutput()[c] == silent.lastRawOutput()[c]);
        }
    }
}
