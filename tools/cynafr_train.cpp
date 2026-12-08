// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// cynafr-train: trains a CyNAFR model on the built-in formant synthesiser (exact ARKit ground truth)
// on the GPU (Vulkan, CyNNL 0.4.0 split training) or the CPU, writes a .cynafr file and optionally
// exports a demo clip (.wav) with its 60 Hz ARKit animation (.csv).
//
//   cynafr-train --backend auto --preset tiny --sequences 200 --steps 6000 --out face.cynafr
//   cynafr-train --model face.cynafr --wav speech.wav --export-csv speech.csv   (inference only)

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/offline.hpp"
#include "cynafr/core/synth.hpp"
#include "cynafr/core/wav.hpp"
#include "cynafr/train/trainer.hpp"
#include "cynafr/version.hpp"

#include "cynnl/core/executor.hpp"

#if CYNAFR_HAS_VULKAN
#include "cynafr/vk/gpu_trainer.hpp"
#include "cynnl/vk/headless_host.hpp"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace cynafr;

namespace {

struct Options {
    std::string backend = "auto";
    AfrPreset preset = AfrPreset::Tiny;
    uint32_t sequences = 200;
    uint32_t validation = 24;
    uint32_t steps = 6000;
    uint32_t batch = 0; // 0: 32 (CPU) / 64 (GPU)
    float learningRate = 4e-3f;
    uint32_t lookahead = 2;
    uint32_t window = 8;
    uint64_t seed = 1;
    std::string device;
    std::string out = "cynafr_model.cynafr";
    std::string model;      // inference only
    std::string wavIn;      // clip for the export (default: synthesised demo)
    std::string exportWav;
    std::string exportCsv;
    Emotion emotion = Emotion::Neutral;
    uint32_t logEvery = 500;
};

void usage() {
    std::printf(
        "cynafr-train %s - CyNAFR model training on the formant synthesiser\n\n"
        "  --backend auto|gpu|cpu    training backend (auto: GPU when a Vulkan device is available)\n"
        "  --preset tiny|balanced    network size (2x32 / 3x64)\n"
        "  --sequences N             training utterances (default 200, multi-emotion)\n"
        "  --validation N            validation utterances (default 24)\n"
        "  --steps N                 optimizer steps (default 6000)\n"
        "  --batch W                 windows per step (default 32 CPU, 64 GPU), T = --window frames each\n"
        "  --lr X                    Adam learning rate (default 0.004)\n"
        "  --lookahead L             future frames seen by the network, 0..2 (default 2)\n"
        "  --window T                frames per training window (velocity loss, default 8)\n"
        "  --seed S                  dataset / initialisation seed\n"
        "  --device NAME             Vulkan device name filter (e.g. NVIDIA, AMD)\n"
        "  --out FILE                trained model (default cynafr_model.cynafr)\n"
        "  --model FILE              skip training: load this model for the export\n"
        "  --wav FILE                clip to animate for the export (default: a synthesised demo)\n"
        "  --emotion NAME            neutral|happy|angry|sad|surprised (demo clip and session)\n"
        "  --export-wav FILE         write the clip (16-bit PCM)\n"
        "  --export-csv FILE         write its 60 Hz ARKit animation\n",
        CYNAFR_VERSION_STRING);
}

std::optional<Options> parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value after %s\n", argv[i]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            usage();
            std::exit(0);
        } else if (a == "--backend") {
            o.backend = next();
        } else if (a == "--preset") {
            const std::string_view p = next();
            if (p == "tiny") {
                o.preset = AfrPreset::Tiny;
            } else if (p == "balanced") {
                o.preset = AfrPreset::Balanced;
            } else {
                std::fprintf(stderr, "unknown preset %.*s\n", static_cast<int>(p.size()), p.data());
                return std::nullopt;
            }
        } else if (a == "--sequences") {
            o.sequences = static_cast<uint32_t>(std::atoi(next()));
        } else if (a == "--validation") {
            o.validation = static_cast<uint32_t>(std::atoi(next()));
        } else if (a == "--steps") {
            o.steps = static_cast<uint32_t>(std::atoi(next()));
        } else if (a == "--batch") {
            o.batch = static_cast<uint32_t>(std::atoi(next()));
        } else if (a == "--lr") {
            o.learningRate = static_cast<float>(std::atof(next()));
        } else if (a == "--lookahead") {
            o.lookahead = static_cast<uint32_t>(std::atoi(next()));
        } else if (a == "--window") {
            o.window = static_cast<uint32_t>(std::atoi(next()));
        } else if (a == "--seed") {
            o.seed = static_cast<uint64_t>(std::strtoull(next(), nullptr, 10));
        } else if (a == "--device") {
            o.device = next();
        } else if (a == "--out") {
            o.out = next();
        } else if (a == "--model") {
            o.model = next();
        } else if (a == "--wav") {
            o.wavIn = next();
        } else if (a == "--export-wav") {
            o.exportWav = next();
        } else if (a == "--export-csv") {
            o.exportCsv = next();
        } else if (a == "--emotion") {
            const std::string_view e = next();
            bool found = false;
            for (uint32_t k = 0; k < kEmotionCount; ++k) {
                if (e == emotionName(static_cast<Emotion>(k))) {
                    o.emotion = static_cast<Emotion>(k);
                    found = true;
                }
            }
            if (!found) {
                std::fprintf(stderr, "unknown emotion %.*s\n", static_cast<int>(e.size()), e.data());
                return std::nullopt;
            }
        } else if (a == "--log-every") {
            o.logEvery = static_cast<uint32_t>(std::atoi(next()));
        } else {
            std::fprintf(stderr, "unknown argument %.*s (see --help)\n", static_cast<int>(a.size()), a.data());
            return std::nullopt;
        }
    }
    if (o.backend != "auto" && o.backend != "gpu" && o.backend != "cpu") {
        std::fprintf(stderr, "--backend must be auto, gpu or cpu\n");
        return std::nullopt;
    }
    if (o.lookahead > kMaxLookahead || o.window < 2u || o.steps == 0u || o.sequences == 0u) {
        std::fprintf(stderr, "invalid lookahead / window / steps / sequences\n");
        return std::nullopt;
    }
    return o;
}

double seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int fail(const Status& st, const char* what) {
    std::fprintf(stderr, "error: %s: %s\n", what, st.message.c_str());
    return 1;
}

int run(const Options& o) {
    std::shared_ptr<const AfrModel> model;
    if (!o.model.empty()) {
        auto m = AfrModel::load(o.model);
        if (!m) {
            return fail(m.status(), "loading the model");
        }
        model = std::make_shared<const AfrModel>(std::move(m).value());
        std::printf("loaded %s (%s, lookahead %u, %u steps, validation MAE %.4f)\n", o.model.c_str(),
                    presetName(model->info().preset), model->info().lookahead, model->info().trainedSteps,
                    model->info().validationMae);
    } else {
        // ---- data -------------------------------------------------------------------------------
        const auto t0 = std::chrono::steady_clock::now();
        SynthDatasetConfig dc;
        dc.sequenceCount = o.sequences;
        dc.multiEmotion = true;
        dc.seed = o.seed;
        auto train = buildSyntheticDataset(dc);
        if (!train) {
            return fail(train.status(), "building the training set");
        }
        dc.sequenceCount = o.validation;
        dc.seed = o.seed * 7919u + 12345u;
        auto valid = buildSyntheticDataset(dc);
        if (!valid) {
            return fail(valid.status(), "building the validation set");
        }
        auto trainSet = makeTrainingSet(train.value(), o.lookahead, o.window);
        if (!trainSet) {
            return fail(trainSet.status(), "preparing the training set");
        }
        auto shared = std::make_shared<const AfrTrainingSet>(std::move(trainSet).value());
        auto validSet = makeTrainingSet(valid.value(), o.lookahead, o.window, &shared->normalization);
        if (!validSet) {
            return fail(validSet.status(), "preparing the validation set");
        }
        std::printf("data: %u + %u utterances -> %u training frames (%.1f s of speech) in %.2f s\n", o.sequences,
                    o.validation, shared->frameCount, shared->frameCount / static_cast<double>(kFrameRate), seconds(t0));

        AfrTrainConfig tc;
        tc.preset = o.preset;
        tc.learningRate = o.learningRate;
        tc.seed = o.seed;
        const auto t1 = std::chrono::steady_clock::now();
        std::optional<AfrModel> trained;
        bool useGpu = o.backend == "gpu";
#if CYNAFR_HAS_VULKAN
        std::unique_ptr<cynnl::vk::HeadlessHost> host;
        if (o.backend != "cpu") {
            cynnl::vk::HeadlessHostOptions ho;
            ho.deviceNameFilter = o.device;
            auto h = cynnl::vk::HeadlessHost::create(ho);
            if (h) {
                host = std::move(h).value();
                useGpu = true;
            } else if (o.backend == "gpu") {
                return fail(h.status(), "creating the Vulkan device");
            } else {
                std::printf("no Vulkan device (%s): training on the CPU\n", h.status().message.c_str());
            }
        }
        if (useGpu) {
            tc.windowsPerBatch = o.batch ? o.batch : 64u;
            vk::VkAfrTrainerCreateInfo ci;
            ci.train = tc;
            ci.maxStepsPerSubmit = 64;
            const auto tc0 = std::chrono::steady_clock::now();
            auto gpu = vk::VkAfrTrainer::create(host->ctx(), host->queue(), host->commandPool(), shared, ci);
            if (!gpu) {
                return fail(gpu.status(), "creating the GPU trainer");
            }
            std::printf("GPU trainer ready in %.1f s (pipelines, %.1f MiB of training set on the device)\n", seconds(tc0),
                        gpu.value().datasetDeviceBytes() / (1024.0 * 1024.0));
            std::printf("training %s on %s (%s), %u steps x %u windows x %u frames\n", presetName(o.preset),
                        host->ctx().capabilities().deviceName.c_str(),
                        cynnl::executionBackendName(gpu.value().activeTrainBackend()), o.steps, tc.windowsPerBatch, o.window);
            for (uint32_t done = 0; done < o.steps;) {
                const uint32_t chunk = std::min(o.logEvery, o.steps - done);
                auto loss = gpu.value().train(chunk);
                if (!loss) {
                    return fail(loss.status(), "GPU training");
                }
                done += chunk;
                auto net = gpu.value().downloadNetworkCopy();
                if (!net) {
                    return fail(net.status(), "downloading the network");
                }
                const auto rep = evaluateNetwork(net.value(), validSet.value());
                std::printf("  step %6u  loss %.5f  validation MAE %.4f  (%.1f s)\n", done, loss.value(), rep.maeArkit,
                            seconds(t1));
            }
            auto net = gpu.value().downloadNetworkCopy();
            if (!net) {
                return fail(net.status(), "downloading the network");
            }
            const auto rep = evaluateNetwork(net.value(), validSet.value());
            auto m = gpu.value().exportModel({}, rep.maeArkit);
            if (!m) {
                return fail(m.status(), "exporting the model");
            }
            trained = std::move(m).value();
        }
#else
        if (useGpu) {
            std::fprintf(stderr, "error: this cynafr-train was built without Vulkan (CYNAFR_ENABLE_VULKAN=OFF)\n");
            return 1;
        }
#endif
        if (!trained) {
            tc.windowsPerBatch = o.batch ? o.batch : 32u;
            auto cpu = CpuAfrTrainer::create(tc, shared);
            if (!cpu) {
                return fail(cpu.status(), "creating the CPU trainer");
            }
            std::printf("training %s on the CPU, %u steps x %u windows x %u frames\n", presetName(o.preset), o.steps,
                        tc.windowsPerBatch, o.window);
            for (uint32_t s = 1; s <= o.steps; ++s) {
                auto loss = cpu.value().step();
                if (!loss) {
                    return fail(loss.status(), "CPU training");
                }
                if (s % o.logEvery == 0u || s == o.steps) {
                    const auto rep = evaluateNetwork(cpu.value().network(), validSet.value());
                    std::printf("  step %6u  loss %.5f  validation MAE %.4f  (%.1f s)\n", s, loss.value(), rep.maeArkit,
                                seconds(t1));
                }
            }
            const auto rep = evaluateNetwork(cpu.value().network(), validSet.value());
            auto m = cpu.value().exportModel({}, rep.maeArkit);
            if (!m) {
                return fail(m.status(), "exporting the model");
            }
            trained = std::move(m).value();
        }
        std::printf("trained in %.1f s: validation MAE(52) %.4f\n", seconds(t1), trained->info().validationMae);
        if (auto st = trained->save(o.out); !st) {
            return fail(st, "saving the model");
        }
        std::printf("wrote %s\n", o.out.c_str());
        model = std::make_shared<const AfrModel>(std::move(*trained));
    }

    // ---- export ------------------------------------------------------------------------------------
    if (o.exportWav.empty() && o.exportCsv.empty()) {
        return 0;
    }
    std::vector<float> pcm;
    uint32_t rate = 48000u;
    if (!o.wavIn.empty()) {
        auto w = readWav(o.wavIn);
        if (!w) {
            return fail(w.status(), "reading the clip");
        }
        rate = w.value().sampleRate;
        pcm = std::move(w.value().samples);
    } else {
        cynnl::Rng rng(o.seed ^ 0xDE30ull);
        auto u = randomUtterance(rng, 4.0f, emotionOneHot(o.emotion, 0.8f));
        auto s = synthesize(u, rate);
        if (!s) {
            return fail(s.status(), "synthesising the demo clip");
        }
        pcm = std::move(s.value().audio);
    }
    AfrSessionConfig sc;
    sc.inputSampleRate = rate;
    sc.emotion = emotionOneHot(o.emotion, 0.8f);
    auto frames = evaluateClip(model, pcm, sc);
    if (!frames) {
        return fail(frames.status(), "animating the clip");
    }
    if (!o.exportWav.empty()) {
        if (auto st = writeWav(o.exportWav, pcm, rate); !st) {
            return fail(st, "writing the wav");
        }
        std::printf("wrote %s (%.2f s at %u Hz)\n", o.exportWav.c_str(), pcm.size() / static_cast<double>(rate), rate);
    }
    if (!o.exportCsv.empty()) {
        if (auto st = writeFramesCsv(o.exportCsv, frames.value()); !st) {
            return fail(st, "writing the csv");
        }
        std::printf("wrote %s (%zu frames at %u Hz)\n", o.exportCsv.c_str(), frames.value().size(), kFrameRate);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const auto opts = parse(argc, argv);
    if (!opts) {
        return 2;
    }
    const int rc = run(*opts);
    cynnl::shutdownThreadPool();
    return rc;
}
