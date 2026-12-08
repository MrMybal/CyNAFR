// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// cynafr-bench: CPU streaming cost per 60 Hz frame for 1 / 4 / 16 speakers (Tiny and Balanced),
// VkFacialMorph GPU time for 20k / 50k vertex faces, GPU training throughput, and an optional demo
// export (.wav + .csv). Prints Markdown tables.
//
//   cynafr-bench                               all benchmarks on the default Vulkan device
//   cynafr-bench --device NVIDIA --device AMD  GPU benchmarks on several devices
//   cynafr-bench --cpu-only --seconds 20
//   cynafr-bench --export-wav demo.wav --export-csv demo.csv [--model face.cynafr]

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/morph.hpp"
#include "cynafr/core/offline.hpp"
#include "cynafr/core/synth.hpp"
#include "cynafr/core/wav.hpp"
#include "cynafr/train/trainer.hpp"
#include "cynafr/version.hpp"

#include "cynnl/core/executor.hpp"

#if CYNAFR_HAS_VULKAN
#include "cynafr/vk/facial_morph.hpp"
#include "cynafr/vk/gpu_trainer.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace cynafr;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    float seconds = 10.0f;
    bool cpuOnly = false;
    bool gpuOnly = false;
    std::vector<std::string> devices;
    std::string model;
    std::string exportWav, exportCsv;
};

double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

double percentile(std::vector<double> v, double p) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1u, static_cast<size_t>(p * static_cast<double>(v.size() - 1u) + 0.5))];
}

// ---------------------------------------------------------------------------------------------
// CPU: N sessions fed in 10 ms blocks of 48 kHz audio by one thread (an engine's audio/animation
// thread). Reports the cost per produced frame and per 10 ms block.
// ---------------------------------------------------------------------------------------------
void benchCpu(const Options& o) {
    std::printf("\n## CPU streaming (CpuAfrSession::pushAudioAndEval, 48 kHz input, 10 ms blocks, one thread)\n\n");
    std::printf("| preset | speakers | frames | us / frame | us / 10 ms block (all speakers) p50 | p99 | real-time load |\n");
    std::printf("|---|---|---|---|---|---|---|\n");
    constexpr uint32_t kRate = 48000u;
    const uint32_t block = kRate / 100u;
    std::vector<std::vector<float>> audio(16);
    for (uint32_t s = 0; s < audio.size(); ++s) {
        cynnl::Rng rng(100u + s);
        auto u = randomUtterance(rng, o.seconds, emotionOneHot(static_cast<Emotion>(s % kEmotionCount), 0.8f));
        audio[s] = synthesize(u, kRate).value().audio;
    }
    for (AfrPreset preset : {AfrPreset::Tiny, AfrPreset::Balanced}) {
        AfrModelInfo info;
        info.preset = preset;
        auto model = std::make_shared<const AfrModel>(AfrModel::create(info, 3).value());
        for (uint32_t speakers : {1u, 4u, 16u}) {
            std::vector<CpuAfrSession> sessions;
            for (uint32_t s = 0; s < speakers; ++s) {
                sessions.push_back(CpuAfrSession::create(model, {.inputSampleRate = kRate}).value());
            }
            std::vector<AfrFrame> frames(8);
            const size_t blocks = audio[0].size() / block;
            for (size_t b = 0; b < std::min<size_t>(blocks, 100u); ++b) { // warm-up (caches, branch predictors)
                for (uint32_t s = 0; s < speakers; ++s) {
                    (void)sessions[s].pushAudioAndEval(std::span<const float>(audio[s % audio.size()].data() + b * block, block), frames);
                }
            }
            for (auto& s : sessions) {
                s.reset();
            }
            std::vector<double> perBlock;
            perBlock.reserve(blocks);
            uint64_t produced = 0;
            const auto t0 = Clock::now();
            for (size_t b = 0; b < blocks; ++b) {
                const auto tb = Clock::now();
                for (uint32_t s = 0; s < speakers; ++s) {
                    const auto& a = audio[s % audio.size()];
                    const size_t off = std::min(b * block, a.size() - block);
                    produced += sessions[s].pushAudioAndEval(std::span<const float>(a.data() + off, block), frames).framesProduced;
                }
                perBlock.push_back(since(tb) * 1e6);
            }
            const double total = since(t0);
            const double audioSeconds = static_cast<double>(blocks) * 0.01;
            std::printf("| %s | %u | %llu | %.2f | %.1f | %.1f | %.3f %% |\n", presetName(preset), speakers,
                        static_cast<unsigned long long>(produced), total * 1e6 / static_cast<double>(produced),
                        percentile(perBlock, 0.5), percentile(perBlock, 0.99), 100.0 * total / audioSeconds);
        }
    }
    std::printf("\nreal-time load = CPU time / audio duration for all speakers on one core.\n");
}

// ---------------------------------------------------------------------------------------------
// GPU
// ---------------------------------------------------------------------------------------------
#if CYNAFR_HAS_VULKAN
void benchMorph(cynnl::vk::HeadlessHost& host) {
    std::printf("\n### VkFacialMorph (52 ARKit targets, ~20 active channels per frame)\n\n");
    std::printf("| vertices | normals | GPU ms p50 | GPU ms p99 | CPU reference ms (1 thread) | device memory |\n");
    std::printf("|---|---|---|---|---|---|\n");
    const auto& ctx = host.ctx();
    auto prof = cynnl::vk::VkTimestampProfiler::create(ctx, 256).value();
    ArkitWeights w{};
    cynnl::Rng rng(7);
    for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
        w[c] = rng.nextUniform01() < 0.4f ? rng.nextUniform(0.05f, 1.0f) : 0.0f;
    }
    for (uint32_t verts : {20000u, 50000u}) {
        const auto mesh = makeProceduralFaceMesh(verts, 1);
        const auto adj = buildVertexTriangleAdjacency(mesh.indices, mesh.vertexCount);
        for (MorphNormalMode mode : {MorphNormalMode::BlendDeltas, MorphNormalMode::Recompute}) {
            vk::VkFacialMorphCreateInfo ci;
            ci.normalMode = mode;
            auto morph = vk::VkFacialMorph::create(ctx, host.queue(), host.commandPool(), mesh, ci).value();
            (void)morph.setWeights(0, w);
            std::vector<double> ms;
            constexpr uint32_t kReps = 100u;
            for (uint32_t round = 0; round < 3u; ++round) { // round 0: warm-up
                (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                    prof.reset(cmd, 2u * kReps);
                    for (uint32_t r = 0; r < kReps; ++r) {
                        prof.writeTimestamp(cmd, 2u * r, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
                        (void)morph.recordApply(cmd, 0);
                        prof.writeTimestamp(cmd, 2u * r + 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
                    }
                });
                if (round == 0u) {
                    continue;
                }
                auto ticks = prof.readResults(2u * kReps).value();
                for (uint32_t r = 0; r < kReps; ++r) {
                    ms.push_back(prof.ticksToMs(ticks[2u * r], ticks[2u * r + 1u]));
                }
            }
            std::vector<float> p(static_cast<size_t>(mesh.vertexCount) * 3u), n(p.size());
            const auto tc = Clock::now();
            for (int r = 0; r < 10; ++r) {
                (void)applyMorphCpu(mesh, w, p, n, mode, &adj);
            }
            const double cpuMs = since(tc) * 100.0;
            std::printf("| %u | %s | %.4f | %.4f | %.2f | %.1f MiB |\n", mesh.vertexCount,
                        mode == MorphNormalMode::BlendDeltas ? "blended deltas" : "recomputed", percentile(ms, 0.5),
                        percentile(ms, 0.99), cpuMs, morph.deviceBytes() / (1024.0 * 1024.0));
        }
    }
}

void benchGpuTraining(cynnl::vk::HeadlessHost& host) {
    std::printf("\n### GPU training (VkAfrTrainer, W = 64 windows x 8 frames per step, 64 steps per submit)\n\n");
    std::printf("| preset | backend | steps / s | frames / s | CPU trainer steps / s |\n|---|---|---|---|---|\n");
    SynthDatasetConfig dc;
    dc.sequenceCount = 48;
    dc.seed = 3;
    auto ds = buildSyntheticDataset(dc).value();
    auto set = std::make_shared<const AfrTrainingSet>(makeTrainingSet(ds, 2, 8).value());
    for (AfrPreset preset : {AfrPreset::Tiny, AfrPreset::Balanced}) {
        AfrTrainConfig tc;
        tc.preset = preset;
        tc.windowsPerBatch = 64;
        vk::VkAfrTrainerCreateInfo ci;
        ci.train = tc;
        ci.maxStepsPerSubmit = 64;
        auto gpu = vk::VkAfrTrainer::create(host.ctx(), host.queue(), host.commandPool(), set, ci).value();
        (void)gpu.train(64); // warm-up
        const auto t0 = Clock::now();
        constexpr uint32_t kSteps = 1024u;
        (void)gpu.train(kSteps);
        const double g = kSteps / since(t0);
        auto cpu = CpuAfrTrainer::create(tc, set).value();
        const auto t1 = Clock::now();
        for (int s = 0; s < 100; ++s) {
            (void)cpu.step();
        }
        const double c = 100.0 / since(t1);
        std::printf("| %s | %s | %.0f | %.0f | %.0f |\n", presetName(preset),
                    cynnl::executionBackendName(gpu.activeTrainBackend()), g, g * 512.0, c);
    }
}

void benchGpu(const Options& o) {
    std::vector<std::string> filters = o.devices;
    if (filters.empty()) {
        filters.push_back(std::string());
    }
    for (const auto& f : filters) {
        cynnl::vk::HeadlessHostOptions ho;
        ho.deviceNameFilter = f;
        auto host = cynnl::vk::HeadlessHost::create(ho);
        if (!host) {
            std::printf("\n(no Vulkan device for filter '%s': %s)\n", f.c_str(), host.status().message.c_str());
            continue;
        }
        std::printf("\n## GPU: %s\n", host.value()->ctx().capabilities().deviceName.c_str());
        benchMorph(*host.value());
        benchGpuTraining(*host.value());
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// Demo export
// ---------------------------------------------------------------------------------------------
int exportDemo(const Options& o) {
    std::shared_ptr<const AfrModel> model;
    if (!o.model.empty()) {
        auto m = AfrModel::load(o.model);
        if (!m) {
            std::fprintf(stderr, "cannot load %s: %s\n", o.model.c_str(), m.status().message.c_str());
            return 1;
        }
        model = std::make_shared<const AfrModel>(std::move(m).value());
    } else {
        std::printf("\n(no --model: training a quick Tiny model on the CPU for the export)\n");
        SynthDatasetConfig dc;
        dc.sequenceCount = 96;
        dc.seed = 11;
        auto ds = buildSyntheticDataset(dc).value();
        auto set = std::make_shared<const AfrTrainingSet>(makeTrainingSet(ds, 2, 8).value());
        AfrTrainConfig tc;
        tc.learningRate = 4e-3f;
        auto t = CpuAfrTrainer::create(tc, set).value();
        for (int s = 0; s < 3000; ++s) {
            (void)t.step();
        }
        model = std::make_shared<const AfrModel>(t.exportModel().value());
    }
    constexpr uint32_t kRate = 48000u;
    SynthUtterance u;
    u.segments = {{Phoneme::Silence, 0.4f}, {Phoneme::M, 0.08f}, {Phoneme::A, 0.22f}, {Phoneme::P, 0.08f},
                  {Phoneme::A, 0.2f},       {Phoneme::Silence, 0.25f}, {Phoneme::O, 0.25f}, {Phoneme::U, 0.2f},
                  {Phoneme::Silence, 0.2f}, {Phoneme::F, 0.1f}, {Phoneme::I, 0.25f}, {Phoneme::S, 0.15f},
                  {Phoneme::E, 0.2f},       {Phoneme::Silence, 0.5f}};
    u.emotion = emotionOneHot(Emotion::Happy, 0.7f);
    u.seed = 9;
    auto audio = synthesize(u, kRate).value().audio;
    AfrSessionConfig sc;
    sc.inputSampleRate = kRate;
    sc.emotion = u.emotion;
    auto frames = evaluateClip(model, audio, sc).value();
    if (!o.exportWav.empty()) {
        if (auto st = writeWav(o.exportWav, audio, kRate); !st) {
            std::fprintf(stderr, "%s\n", st.message.c_str());
            return 1;
        }
        std::printf("wrote %s\n", o.exportWav.c_str());
    }
    if (!o.exportCsv.empty()) {
        if (auto st = writeFramesCsv(o.exportCsv, frames); !st) {
            std::fprintf(stderr, "%s\n", st.message.c_str());
            return 1;
        }
        std::printf("wrote %s (%zu frames)\n", o.exportCsv.c_str(), frames.size());
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--seconds") {
            o.seconds = static_cast<float>(std::atof(next()));
        } else if (a == "--cpu-only") {
            o.cpuOnly = true;
        } else if (a == "--gpu-only") {
            o.gpuOnly = true;
        } else if (a == "--device") {
            o.devices.emplace_back(next());
        } else if (a == "--model") {
            o.model = next();
        } else if (a == "--export-wav") {
            o.exportWav = next();
        } else if (a == "--export-csv") {
            o.exportCsv = next();
        } else {
            std::printf("usage: cynafr-bench [--seconds S] [--cpu-only|--gpu-only] [--device NAME]... "
                        "[--model FILE] [--export-wav FILE] [--export-csv FILE]\n");
            return a == "--help" ? 0 : 2;
        }
    }
    std::printf("# cynafr-bench %s (%u hardware threads)\n", CYNAFR_VERSION_STRING, std::thread::hardware_concurrency());
    if (!o.gpuOnly) {
        benchCpu(o);
    }
#if CYNAFR_HAS_VULKAN
    if (!o.cpuOnly) {
        benchGpu(o);
    }
#else
    if (!o.cpuOnly) {
        std::printf("\n(built without Vulkan: GPU benchmarks skipped)\n");
    }
#endif
    int rc = 0;
    if (!o.exportWav.empty() || !o.exportCsv.empty()) {
        rc = exportDemo(o);
    }
    cynnl::shutdownThreadPool();
    return rc;
}
