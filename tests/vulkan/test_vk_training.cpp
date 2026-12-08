// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "vk_host.hpp"

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/session.hpp"
#include "cynafr/core/synth.hpp"
#include "cynafr/train/trainer.hpp"
#include "cynafr/vk/gpu_trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cynafr;
using cynafr::test::vkHost;

#ifdef NDEBUG
#define CYNAFR_TRAINING_TEST(name) TEST_CASE(name)
#else
#define CYNAFR_TRAINING_TEST(name) TEST_CASE(name * doctest::skip(true))
#endif

namespace {

struct SmallSets {
    std::shared_ptr<const AfrTrainingSet> train, validation;
};

const SmallSets& smallSets() {
    static const SmallSets s = [] {
        SmallSets r;
        SynthDatasetConfig dc;
        dc.sequenceCount = 32;
        dc.seed = 77;
        auto train = buildSyntheticDataset(dc).value();
        dc.sequenceCount = 12;
        dc.seed = 78;
        auto valid = buildSyntheticDataset(dc).value();
        auto ts = std::make_shared<AfrTrainingSet>(makeTrainingSet(train, 2, 8).value());
        r.validation = std::make_shared<AfrTrainingSet>(makeTrainingSet(valid, 2, 8, &ts->normalization).value());
        r.train = ts;
        return r;
    }();
    return s;
}

AfrTrainConfig parityConfig() {
    AfrTrainConfig tc;
    tc.preset = AfrPreset::Tiny;
    tc.windowsPerBatch = 32;
    tc.learningRate = 4e-3f;
    tc.seed = 99;
    return tc;
}

vk::VkAfrTrainer makeGpuTrainer(const AfrTrainConfig& tc, std::shared_ptr<const AfrTrainingSet> set, uint32_t stepsPerSubmit = 32) {
    auto& host = vkHost();
    vk::VkAfrTrainerCreateInfo ci;
    ci.train = tc;
    ci.maxStepsPerSubmit = stepsPerSubmit;
    ci.shaderSource = cynafr::test::testShaderSource();
    auto t = vk::VkAfrTrainer::create(host.ctx(), host.queue(), host.commandPool(), std::move(set), ci);
    REQUIRE_MESSAGE(t.ok(), t.status().message);
    return std::move(t).value();
}

} // namespace

TEST_CASE("GPU batch: gather_windows + forward + velocity_loss_grad == CPU (gatherWindows, infer, l1VelocityLoss)") {
    const auto& sets = smallSets();
    const auto tc = parityConfig();
    auto cpu = CpuAfrTrainer::create(tc, sets.train).value();
    auto gpu = makeGpuTrainer(tc, sets.train);
    REQUIRE(gpu.uploadNetwork(cpu.network()).ok());
    MESSAGE("GPU train backend: " << std::string(cynnl::executionBackendName(gpu.activeTrainBackend())));

    std::vector<uint32_t> windows(tc.windowsPerBatch);
    cpu.sampleWindows(windows);
    float gpuLoss = 0.0f;
    REQUIRE(gpu.trainOnWindows(windows, 1, std::span<float>(&gpuLoss, 1)).ok());
    vk::VkAfrBatchSnapshot snap;
    REQUIRE(gpu.readLastBatch(snap).ok());

    // 1. gather: identical inputs, targets encoded identically (up to one rounding).
    const uint32_t n = tc.windowsPerBatch * sets.train->windowLength;
    std::vector<float> in(static_cast<size_t>(n) * kNetworkInputDim), tgt(static_cast<size_t>(n) * kNetworkOutputDim);
    gatherWindows(*sets.train, windows, in, tgt);
    CHECK(std::equal(in.begin(), in.end(), snap.inputs.begin()));
    float tgtErr = 0.0f;
    for (size_t i = 0; i < tgt.size(); ++i) {
        tgtErr = std::max(tgtErr, std::abs(tgt[i] - snap.targets[i]));
    }
    CHECK(tgtErr < 1e-7f);

    // 2. forward: GPU (FP16 kernels) vs CPU reference with the same master weights.
    std::vector<float> cpuOut(tgt.size());
    REQUIRE(cpu.network().tryInfer(in, cpuOut, n, /*useEmaWeights=*/false).ok());
    float fwdErr = 0.0f;
    for (size_t i = 0; i < cpuOut.size(); ++i) {
        fwdErr = std::max(fwdErr, std::abs(cpuOut[i] - snap.outputs[i]));
    }
    MESSAGE("forward max |cpu - gpu| = " << fwdErr);
    CHECK(fwdErr < 1e-2f);

    // 3. loss kernel: exact gradient of the same loss on the GPU outputs.
    std::vector<float> grad(tgt.size());
    const float cpuLoss = l1VelocityLoss(snap.outputs, snap.targets, grad, tc.windowsPerBatch, sets.train->windowLength,
                                         kNetworkOutputDim, tc.loss);
    float gradErr = 0.0f, gradMax = 0.0f;
    for (size_t i = 0; i < grad.size(); ++i) {
        gradErr = std::max(gradErr, std::abs(grad[i] - snap.dLdOutput[i]));
        gradMax = std::max(gradMax, std::abs(grad[i]));
    }
    MESSAGE("loss cpu " << cpuLoss << " gpu " << gpuLoss << ", max |dgrad| " << gradErr << " (max |grad| " << gradMax << ")");
    CHECK(gpuLoss == doctest::Approx(cpuLoss).epsilon(1e-4));
    CHECK(gradErr < 1e-5f * gradMax);
}

TEST_CASE("CPU/GPU training parity: same init, same windows, same loss trajectory and model") {
    const auto& sets = smallSets();
    const auto tc = parityConfig();
    auto cpu = CpuAfrTrainer::create(tc, sets.train).value();
    auto gpu = makeGpuTrainer(tc, sets.train, 25);
    REQUIRE(gpu.uploadNetwork(cpu.network()).ok());

    constexpr uint32_t kSteps = 400;
    std::vector<uint32_t> windows(static_cast<size_t>(kSteps) * tc.windowsPerBatch);
    cpu.sampleWindows(windows);
    std::vector<float> cpuLoss(kSteps), gpuLoss(kSteps);
    for (uint32_t s = 0; s < kSteps; ++s) {
        cpuLoss[s] = cpu.stepOnWindows(std::span<const uint32_t>(windows.data() + static_cast<size_t>(s) * tc.windowsPerBatch,
                                                                 tc.windowsPerBatch))
                         .value();
    }
    REQUIRE(gpu.trainOnWindows(windows, kSteps, gpuLoss).ok());
    CHECK(gpu.stepCount() == kSteps);

    auto avg = [](const std::vector<float>& v, uint32_t b, uint32_t e) {
        double s = 0.0;
        for (uint32_t i = b; i < e; ++i) {
            s += v[i];
        }
        return s / (e - b);
    };
    const double cpuFirst = avg(cpuLoss, 0, 20), gpuFirst = avg(gpuLoss, 0, 20);
    const double cpuLast = avg(cpuLoss, kSteps - 50, kSteps), gpuLast = avg(gpuLoss, kSteps - 50, kSteps);
    MESSAGE("loss first 20: cpu " << cpuFirst << " gpu " << gpuFirst << " | last 50: cpu " << cpuLast << " gpu " << gpuLast);
    CHECK(gpuLoss[0] == doctest::Approx(cpuLoss[0]).epsilon(2e-2));
    // Step by step, the FP16 GPU kernels follow the FP32 CPU reference closely at first; later the
    // two trajectories drift apart (chaotic optimisation) but converge to models of the same quality.
    float earlyDrift = 0.0f;
    for (uint32_t s = 0; s < 50u; ++s) {
        earlyDrift = std::max(earlyDrift, std::abs(gpuLoss[s] - cpuLoss[s]) / cpuLoss[s]);
    }
    MESSAGE("max relative loss difference over the first 50 steps: " << earlyDrift);
    CHECK(earlyDrift < 0.05f);
    CHECK(gpuLast < 0.3 * gpuFirst);
    CHECK(std::abs(gpuLast - cpuLast) < 0.35 * cpuLast);

    auto gpuNet = gpu.downloadNetworkCopy();
    REQUIRE(gpuNet.ok());
    const auto repCpu = evaluateNetwork(cpu.network(), *sets.validation);
    const auto repGpu = evaluateNetwork(gpuNet.value(), *sets.validation);
    MESSAGE("validation MAE(52) after " << kSteps << " steps: cpu " << repCpu.maeArkit << " gpu " << repGpu.maeArkit);
    CHECK(std::abs(repCpu.maeArkit - repGpu.maeArkit) < 0.01f);

    // The two trained networks predict the same poses.
    const auto& v = *sets.validation;
    std::vector<float> a(static_cast<size_t>(v.frameCount) * kNetworkOutputDim), b(a.size());
    REQUIRE(cpu.network().tryInfer(v.inputs, a, v.frameCount).ok());
    REQUIRE(gpuNet.value().tryInfer(v.inputs, b, v.frameCount).ok());
    double meanDiff = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        meanDiff += std::abs(decodeOutput(a[i]) - decodeOutput(b[i]));
    }
    meanDiff /= static_cast<double>(a.size());
    MESSAGE("mean |cpu model - gpu model| on validation = " << meanDiff);
    CHECK(meanDiff < 0.02);
}

CYNAFR_TRAINING_TEST("GPU training on 200 multi-emotion sequences reaches validation MAE < 0.04") {
    const auto t0 = std::chrono::steady_clock::now();
    SynthDatasetConfig dc;
    dc.sequenceCount = 200;
    dc.multiEmotion = true;
    dc.seed = 2026;
    auto train = buildSyntheticDataset(dc).value();
    dc.sequenceCount = 24;
    dc.seed = 12345;
    auto valid = buildSyntheticDataset(dc).value();
    auto trainSet = std::make_shared<AfrTrainingSet>(makeTrainingSet(train, 2, 8).value());
    auto validSet = makeTrainingSet(valid, 2, 8, &trainSet->normalization).value();
    const double dataSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    AfrTrainConfig tc;
    tc.preset = AfrPreset::Tiny;
    auto envU = [](const char* name, uint32_t def) {
        const char* v = std::getenv(name);
        return v ? static_cast<uint32_t>(std::atoi(v)) : def;
    };
    tc.windowsPerBatch = envU("CYNAFR_TEST_GPU_W", 64u);
    tc.learningRate = 4e-3f;
    tc.seed = 5;
    auto gpu = makeGpuTrainer(tc, trainSet, envU("CYNAFR_TEST_GPU_SPS", 64u));
    const uint32_t kSteps = envU("CYNAFR_TEST_GPU_STEPS", 6000u);
    const auto t1 = std::chrono::steady_clock::now();
    auto first = gpu.train(64);
    REQUIRE(first.ok());
    auto last = gpu.train(kSteps - 64u);
    REQUIRE(last.ok());
    const double trainSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    auto model = gpu.exportModel();
    REQUIRE(model.ok());
    const auto rep = evaluateNetwork(model.value().network(), validSet);
    MESSAGE("GPU (" << vkHost().ctx().capabilities().deviceName << ", " << std::string(cynnl::executionBackendName(gpu.activeTrainBackend()))
                    << "): " << trainSet->frameCount << " frames from 200 sequences (synthesised + analysed in " << dataSeconds << " s), "
                    << kSteps << " steps x " << tc.windowsPerBatch * trainSet->windowLength << " frames in " << trainSeconds
                    << " s (" << kSteps / trainSeconds << " steps/s); loss " << first.value() << " -> " << last.value()
                    << ", validation MAE(52) " << rep.maeArkit << ", VAD MAE " << rep.maeVoice << ", worst channel "
                    << rep.maxChannelMae);
    CHECK(last.value() < 0.5f * first.value());
    CHECK(rep.maeArkit < 0.04f);
    CHECK(rep.maeVoice < 0.15f);

    // The GPU-trained model runs in the CPU streaming session: an open vowel opens the jaw, silence keeps it shut.
    auto shared = std::make_shared<const AfrModel>(std::move(model).value());
    auto session = CpuAfrSession::create(shared).value();
    SynthUtterance u;
    u.segments = {{Phoneme::Silence, 0.5f}, {Phoneme::A, 0.5f}, {Phoneme::Silence, 0.6f}};
    u.seed = 31;
    auto audio = synthesize(u, 16000u).value().audio;
    std::vector<AfrFrame> frames(audio.size() / 200u + 16u);
    const auto r = session.pushAudioAndEval(audio, frames);
    float jawVowel = 0.0f, jawSilence = 0.0f;
    uint32_t nv = 0, ns = 0;
    for (uint32_t i = 0; i < r.framesWritten; ++i) {
        const float j = frames[i].weights[idx(ArkitChannel::JawOpen)];
        if (frames[i].timeSeconds > 0.62 && frames[i].timeSeconds < 0.92) {
            jawVowel += j;
            ++nv;
        } else if (frames[i].timeSeconds < 0.4) {
            jawSilence = std::max(jawSilence, j);
            ++ns;
        }
    }
    jawVowel /= static_cast<float>(std::max(1u, nv));
    MESSAGE("GPU-trained model in CpuAfrSession: jawOpen on /a/ " << jawVowel << ", max in silence " << jawSilence);
    CHECK(jawVowel > 0.3f);
    CHECK(jawSilence < 0.02f);
}
