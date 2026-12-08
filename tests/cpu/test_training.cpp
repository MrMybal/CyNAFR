// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// CPU convergence on the formant synthesiser, then behavioural tests through CpuAfrSession:
// silence -> closed mouth, A -> jawOpen, O/U -> pucker/funnel, M/P -> mouthClose, Happy -> smile.

#include <doctest/doctest.h>

#include "fixture.hpp"

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/session.hpp"
#include "cynafr/core/synth.hpp"

#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace cynafr;

// The behavioural tests train a model first (~20 s optimised). Unoptimised Debug builds skip them;
// CI runs them in Release.
#ifdef NDEBUG
#define CYNAFR_TRAINING_TEST(name) TEST_CASE(name)
#else
#define CYNAFR_TRAINING_TEST(name) TEST_CASE(name * doctest::skip(true))
#endif

namespace cynafr::test {

const TrainedFixture& trainedFixture() {
    static const TrainedFixture fx = [] {
        TrainedFixture f;
        const auto t0 = std::chrono::steady_clock::now();
        SynthDatasetConfig dc;
        dc.sequenceCount = 160;
        dc.seed = 11;
        auto train = buildSyntheticDataset(dc).value();
        dc.sequenceCount = 24;
        dc.seed = 12345;
        auto valid = buildSyntheticDataset(dc).value();
        auto trainSet = std::make_shared<AfrTrainingSet>(makeTrainingSet(train, 2, 8).value());
        auto validSet = std::make_shared<AfrTrainingSet>(makeTrainingSet(valid, 2, 8, &trainSet->normalization).value());
        AfrTrainConfig tc;
        tc.preset = AfrPreset::Tiny;
        tc.windowsPerBatch = 32;
        tc.learningRate = 4e-3f;
        auto trainer = CpuAfrTrainer::create(tc, trainSet).value();
        const uint32_t kSteps = std::getenv("CYNAFR_TEST_STEPS") ? static_cast<uint32_t>(std::atoi(std::getenv("CYNAFR_TEST_STEPS"))) : 6000u;
        float avgFirst = 0.0f, avgLast = 0.0f;
        for (uint32_t s = 0; s < kSteps; ++s) {
            const float loss = trainer.step().value();
            if (s < 50) {
                avgFirst += loss / 50.0f;
            }
            if (s >= kSteps - 50) {
                avgLast += loss / 50.0f;
            }
        }
        f.firstLoss = avgFirst;
        f.lastLoss = avgLast;
        f.validationReport = evaluateNetwork(trainer.network(), *validSet);
        f.model = std::make_shared<const AfrModel>(trainer.exportModel({}, f.validationReport.maeArkit).value());
        f.train = trainSet;
        f.validation = validSet;
        f.trainSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return f;
    }();
    return fx;
}

} // namespace cynafr::test

namespace {

struct Probe {
    ArkitWeights mean{};
    ArkitWeights max{};
    uint32_t frames = 0;
};

// Streams `u` through a session and averages the weights of frames whose centre lies in [t0, t1].
Probe probe(const SynthUtterance& u, double t0, double t1, uint32_t rate = 16000u) {
    const auto& fx = cynafr::test::trainedFixture();
    AfrSessionConfig cfg;
    cfg.inputSampleRate = rate;
    cfg.emotion = u.emotion;
    auto session = CpuAfrSession::create(fx.model, cfg).value();
    auto audio = synthesize(u, rate).value().audio;
    audio.resize(audio.size() + rate / 5u, 0.0f); // flush the lookahead
    std::vector<AfrFrame> frames(audio.size() / 200u + 16u);
    const auto r = session.pushAudioAndEval(audio, frames);
    Probe p;
    for (uint32_t i = 0; i < r.framesWritten; ++i) {
        if (frames[i].timeSeconds < t0 || frames[i].timeSeconds > t1) {
            continue;
        }
        for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
            p.mean[c] += frames[i].weights[c];
            p.max[c] = std::max(p.max[c], frames[i].weights[c]);
        }
        ++p.frames;
    }
    for (float& v : p.mean) {
        v /= static_cast<float>(std::max(1u, p.frames));
    }
    return p;
}

SynthUtterance sustained(Phoneme ph, float dur = 0.45f, Emotion e = Emotion::Neutral, float pitch = 130.0f) {
    SynthUtterance u;
    u.segments = {{Phoneme::Silence, 0.3f}, {ph, dur}, {Phoneme::Silence, 0.3f}};
    u.emotion = emotionOneHot(e);
    u.voice.pitchHz = pitch;
    u.seed = 4242;
    return u;
}

float w(const Probe& p, ArkitChannel c) { return p.mean[idx(c)]; }

} // namespace

CYNAFR_TRAINING_TEST("CPU training converges on the formant synthesiser (Tiny 2x32, L1 + velocity)") {
    const auto& fx = cynafr::test::trainedFixture();
    const auto& rep = fx.validationReport;
    MESSAGE("trained in " << fx.trainSeconds << " s on " << fx.train->frameCount << " frames: loss " << fx.firstLoss
                          << " -> " << fx.lastLoss << ", validation MAE(52) " << rep.maeArkit << ", VAD MAE "
                          << rep.maeVoice << ", worst channel " << rep.maxChannelMae << ", velocity RMSE "
                          << rep.velocityRmse);
    CHECK(fx.lastLoss < 0.5f * fx.firstLoss);
    CHECK(rep.maeArkit < 0.04f);
    CHECK(rep.maeVoice < 0.15f);
    CHECK(rep.maxChannelMae < 0.2f);

    // Bilabial closures (M / B / P) are recovered on unseen utterances.
    const auto& v = *fx.validation;
    std::vector<float> pred(static_cast<size_t>(v.frameCount) * kNetworkOutputDim);
    REQUIRE(fx.model->inferRaw(v.inputs, pred, v.frameCount).ok());
    double sumPred = 0.0, sumGt = 0.0;
    uint32_t n = 0;
    for (uint32_t f = 0; f < v.frameCount; ++f) {
        const float g = v.targets[static_cast<size_t>(f) * kNetworkOutputDim + idx(ArkitChannel::MouthClose)];
        if (g > 0.35f) {
            sumGt += g;
            sumPred += pred[static_cast<size_t>(f) * kNetworkOutputDim + idx(ArkitChannel::MouthClose)];
            ++n;
        }
    }
    MESSAGE("mouthClose on " << n << " closure frames: mean truth " << sumGt / n << ", mean prediction " << sumPred / n);
    CHECK(n > 100u);
    CHECK(sumPred / n > 0.6 * (sumGt / n));
}

CYNAFR_TRAINING_TEST("Silence: the trained model keeps the mouth closed (< 0.02)") {
    SynthUtterance u = sustained(Phoneme::A);
    u.segments = {{Phoneme::Silence, 0.6f}, {Phoneme::A, 0.3f}, {Phoneme::Silence, 1.0f}};
    const Probe lead = probe(u, 0.05, 0.55);
    const Probe tail = probe(u, 1.35, 1.85);
    float worst = 0.0f;
    for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
        if (isArticulationChannel(static_cast<ArkitChannel>(c))) {
            worst = std::max({worst, lead.max[c], tail.max[c]});
        }
    }
    MESSAGE("max articulation weight in silence: " << worst);
    CHECK(lead.frames > 20u);
    CHECK(tail.frames > 20u);
    CHECK(worst < 0.02f);
}

CYNAFR_TRAINING_TEST("Phoneme separation: A, O/U, M/P and Happy drive the expected ARKit channels") {
    const Probe a = probe(sustained(Phoneme::A), 0.42, 0.65);
    const Probe o = probe(sustained(Phoneme::O), 0.42, 0.65);
    const Probe uu = probe(sustained(Phoneme::U), 0.42, 0.65);
    const Probe i = probe(sustained(Phoneme::I), 0.42, 0.65);
    const Probe m = probe(sustained(Phoneme::M, 0.3f), 0.40, 0.55);
    MESSAGE("A: jawOpen " << w(a, ArkitChannel::JawOpen) << " funnel " << w(a, ArkitChannel::MouthFunnel) << " pucker "
                          << w(a, ArkitChannel::MouthPucker) << " close " << w(a, ArkitChannel::MouthClose));
    MESSAGE("O: jawOpen " << w(o, ArkitChannel::JawOpen) << " funnel " << w(o, ArkitChannel::MouthFunnel) << " pucker "
                          << w(o, ArkitChannel::MouthPucker));
    MESSAGE("U: jawOpen " << w(uu, ArkitChannel::JawOpen) << " funnel " << w(uu, ArkitChannel::MouthFunnel) << " pucker "
                          << w(uu, ArkitChannel::MouthPucker));
    MESSAGE("I: jawOpen " << w(i, ArkitChannel::JawOpen) << " stretch " << w(i, ArkitChannel::MouthStretchLeft));
    MESSAGE("M: close " << w(m, ArkitChannel::MouthClose) << " jawOpen " << w(m, ArkitChannel::JawOpen));

    // A -> strong jawOpen, more than any closed / rounded vowel.
    CHECK(w(a, ArkitChannel::JawOpen) > 0.45f);
    CHECK(w(a, ArkitChannel::JawOpen) > w(uu, ArkitChannel::JawOpen) + 0.3f);
    CHECK(w(a, ArkitChannel::JawOpen) > w(i, ArkitChannel::JawOpen) + 0.3f);
    // O / U -> rounded lips.
    CHECK(w(o, ArkitChannel::MouthFunnel) > 0.4f);
    CHECK(w(uu, ArkitChannel::MouthPucker) > 0.5f);
    CHECK(w(uu, ArkitChannel::MouthPucker) > w(a, ArkitChannel::MouthPucker) + 0.4f);
    CHECK(w(o, ArkitChannel::MouthFunnel) > w(a, ArkitChannel::MouthFunnel) + 0.3f);
    // I -> spread lips.
    CHECK(w(i, ArkitChannel::MouthStretchLeft) > 0.35f);
    // M -> closed lips.
    CHECK(w(m, ArkitChannel::MouthClose) > 0.4f);
    CHECK(w(a, ArkitChannel::MouthClose) < 0.15f);

    // P between vowels: the lips close during the plosive.
    SynthUtterance apa;
    apa.segments = {{Phoneme::Silence, 0.3f}, {Phoneme::A, 0.25f}, {Phoneme::P, 0.10f}, {Phoneme::A, 0.25f},
                    {Phoneme::Silence, 0.3f}};
    apa.seed = 99;
    const Probe p = probe(apa, 0.53, 0.68);
    MESSAGE("P (A_P_A): max mouthClose " << p.max[idx(ArkitChannel::MouthClose)] << ", min-region jawOpen "
                                         << w(p, ArkitChannel::JawOpen));
    CHECK(p.max[idx(ArkitChannel::MouthClose)] > 0.3f);

    // Happy -> smile (expression channel, also present in silence).
    SynthUtterance hu = sustained(Phoneme::A, 0.45f, Emotion::Happy, 150.0f);
    const Probe happy = probe(hu, 0.42, 0.65);
    MESSAGE("Happy: smile " << w(happy, ArkitChannel::MouthSmileLeft) << " / neutral " << w(a, ArkitChannel::MouthSmileLeft));
    CHECK(w(happy, ArkitChannel::MouthSmileLeft) > 0.35f);
    CHECK(w(happy, ArkitChannel::MouthSmileRight) > 0.35f);
    CHECK(w(happy, ArkitChannel::MouthSmileLeft) > w(a, ArkitChannel::MouthSmileLeft) + 0.3f);
    // Sad -> inner brows up; Angry -> brows down.
    const Probe sad = probe(sustained(Phoneme::A, 0.45f, Emotion::Sad, 110.0f), 0.42, 0.65);
    const Probe angry = probe(sustained(Phoneme::A, 0.45f, Emotion::Angry, 140.0f), 0.42, 0.65);
    CHECK(w(sad, ArkitChannel::BrowInnerUp) > 0.4f);
    CHECK(w(angry, ArkitChannel::BrowDownLeft) > 0.4f);
}

CYNAFR_TRAINING_TEST("Exported model survives .cynafr and runs at 48 kHz") {
    const auto& fx = cynafr::test::trainedFixture();
    auto bytes = fx.model->serialize().value();
    auto back = std::make_shared<const AfrModel>(AfrModel::deserialize(bytes).value());
    CHECK(back->info().trainedSteps == fx.model->info().trainedSteps);
    std::vector<float> o1(16u * kNetworkOutputDim), o2(o1.size());
    REQUIRE(fx.model->inferRaw(std::span<const float>(fx.validation->inputs.data(), 16u * kNetworkInputDim), o1, 16).ok());
    REQUIRE(back->inferRaw(std::span<const float>(fx.validation->inputs.data(), 16u * kNetworkInputDim), o2, 16).ok());
    CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0);
    const Probe a48 = probe(sustained(Phoneme::A), 0.42, 0.65, 48000u);
    MESSAGE("A at 48 kHz: jawOpen " << w(a48, ArkitChannel::JawOpen));
    CHECK(w(a48, ArkitChannel::JawOpen) > 0.45f);
}
