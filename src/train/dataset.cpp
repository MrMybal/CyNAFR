// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/train/dataset.hpp"

#include "cynafr/core/dsp.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cynafr {

namespace {

struct SequenceData {
    std::vector<float> base;
    std::vector<float> targets;
    uint32_t frames = 0;
    EmotionVector emotion{};
    Status status;
};

void appendData(AfrDataset& ds, const SequenceData& s) {
    AfrSequence seq;
    seq.firstFrame = ds.frameCount;
    seq.frameCount = s.frames;
    seq.emotion = s.emotion;
    ds.sequences.push_back(seq);
    ds.baseFeatures.insert(ds.baseFeatures.end(), s.base.begin(), s.base.begin() + static_cast<size_t>(s.frames) * kBaseFeatureDim);
    ds.targets.insert(ds.targets.end(), s.targets.begin(), s.targets.begin() + static_cast<size_t>(s.frames) * kNetworkOutputDim);
    ds.frameCount += s.frames;
}

Status analyzeInto(std::span<const float> pcm16k, std::span<const float> targets, const EmotionVector& emotion,
                   SequenceData& out) {
    auto frames = analyzeSignal(pcm16k);
    if (!frames) {
        return frames.status();
    }
    const uint32_t n = static_cast<uint32_t>(frames.value().size());
    if (targets.size() < static_cast<size_t>(n) * kNetworkOutputDim) {
        return Status::error(StatusCode::InvalidArgument, "dataset: fewer targets than analysis frames");
    }
    out.frames = n;
    out.emotion = emotion;
    out.base.resize(static_cast<size_t>(n) * kBaseFeatureDim);
    for (uint32_t k = 0; k < n; ++k) {
        std::copy(frames.value()[k].base.begin(), frames.value()[k].base.end(), out.base.begin() + static_cast<size_t>(k) * kBaseFeatureDim);
    }
    out.targets.assign(targets.begin(), targets.begin() + static_cast<size_t>(n) * kNetworkOutputDim);
    return Status::success();
}

// Window of frame t of a sequence (silence outside the sequence).
void sequenceWindow(const AfrDataset& ds, const AfrSequence& seq, uint32_t t, const float* silence,
                    std::array<const float*, kWindowFrames>& frames) {
    for (uint32_t o = 0; o < kWindowFrames; ++o) {
        const int64_t f = static_cast<int64_t>(t) - static_cast<int64_t>(kPastFrames) + static_cast<int64_t>(o);
        if (f < 0 || f >= static_cast<int64_t>(seq.frameCount)) {
            frames[o] = silence;
        } else {
            frames[o] = ds.baseFeatures.data() + (static_cast<size_t>(seq.firstFrame) + static_cast<size_t>(f)) * kBaseFeatureDim;
        }
    }
}

} // namespace

Result<std::vector<float>> resampleTo16k(std::span<const float> pcm, uint32_t sampleRate) {
    if (sampleRate == kInternalSampleRate) {
        return std::vector<float>(pcm.begin(), pcm.end());
    }
    auto rs = StreamingResampler::create(sampleRate, kInternalSampleRate);
    if (!rs) {
        return rs.status();
    }
    const size_t expected = static_cast<size_t>(
        std::llround(static_cast<double>(pcm.size()) * kInternalSampleRate / static_cast<double>(sampleRate)));
    std::vector<float> out(rs.value().maxOutput(static_cast<uint32_t>(pcm.size() + 4096u)));
    uint32_t produced = rs.value().process(pcm, out);
    const std::vector<float> zeros(4096u, 0.0f);
    while (produced < expected) {
        const uint32_t p = rs.value().process(zeros, std::span<float>(out.data() + produced, out.size() - produced));
        if (p == 0u) {
            break;
        }
        produced += p;
    }
    out.resize(std::min<size_t>(expected, produced));
    return out;
}

Result<AfrDataset> datasetFromUtterances(std::span<const SynthUtterance> utterances, uint32_t renderSampleRate) {
    std::vector<SequenceData> seqs(utterances.size());
    cynnl::parallelFor(static_cast<uint32_t>(utterances.size()), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            auto synth = synthesize(utterances[i], renderSampleRate);
            if (!synth) {
                seqs[i].status = synth.status();
                continue;
            }
            auto pcm16 = resampleTo16k(synth.value().audio, renderSampleRate);
            if (!pcm16) {
                seqs[i].status = pcm16.status();
                continue;
            }
            seqs[i].status = analyzeInto(pcm16.value(), synth.value().targets, utterances[i].emotion, seqs[i]);
        }
    }, 1u);
    AfrDataset ds;
    for (const auto& s : seqs) {
        if (!s.status) {
            return s.status;
        }
        appendData(ds, s);
    }
    return ds;
}

Result<AfrDataset> buildSyntheticDataset(const SynthDatasetConfig& cfg) {
    if (cfg.sequenceCount == 0u || !(cfg.minDurationS > 0.5f) || cfg.maxDurationS < cfg.minDurationS) {
        return Status::error(StatusCode::InvalidArgument, "buildSyntheticDataset: invalid configuration");
    }
    cynnl::Rng rng(cfg.seed);
    std::vector<SynthUtterance> utts;
    utts.reserve(cfg.sequenceCount);
    for (uint32_t i = 0; i < cfg.sequenceCount; ++i) {
        EmotionVector emo = emotionOneHot(Emotion::Neutral);
        if (cfg.multiEmotion) {
            const auto e = static_cast<Emotion>(rng.nextU32() % kEmotionCount);
            emo = emotionOneHot(e, rng.nextUniform(cfg.minEmotionIntensity, 1.0f));
        }
        const float dur = rng.nextUniform(cfg.minDurationS, cfg.maxDurationS);
        utts.push_back(randomUtterance(rng, dur, emo));
    }
    return datasetFromUtterances(utts, cfg.renderSampleRate);
}

Status appendSequence(AfrDataset& dataset, std::span<const float> pcm16k, std::span<const float> targets,
                      const EmotionVector& emotion) {
    SequenceData s;
    if (auto st = analyzeInto(pcm16k, targets, emotion, s); !st) {
        return st;
    }
    appendData(dataset, s);
    return Status::success();
}

FeatureNormalization computeNormalization(const AfrDataset& dataset, uint32_t lookahead) {
    FeatureNormalization norm = FeatureNormalization::identity();
    auto fe = AudioFrontend::create();
    if (!fe || dataset.frameCount == 0u) {
        return norm;
    }
    const float* silence = fe.value().silenceFeatures().data();
    std::array<double, kNormalizedInputDim> sum{}, sumSq{};
    std::array<float, kNetworkInputDim> in{};
    std::array<const float*, kWindowFrames> win{};
    uint64_t count = 0;
    for (const auto& seq : dataset.sequences) {
        for (uint32_t t = 0; t < seq.frameCount; ++t) {
            sequenceWindow(dataset, seq, t, silence, win);
            assembleNetworkInput(win, lookahead, seq.emotion, nullptr, in);
            for (uint32_t i = 0; i < kNormalizedInputDim; ++i) {
                sum[i] += in[i];
                sumSq[i] += static_cast<double>(in[i]) * in[i];
            }
            ++count;
        }
    }
    for (uint32_t i = 0; i < kNormalizedInputDim; ++i) {
        const double mean = sum[i] / static_cast<double>(count);
        const double var = std::max(0.0, sumSq[i] / static_cast<double>(count) - mean * mean);
        norm.mean[i] = static_cast<float>(mean);
        norm.invStd[i] = static_cast<float>(1.0 / std::max(std::sqrt(var), 1e-3));
    }
    return norm;
}

Result<AfrTrainingSet> makeTrainingSet(const AfrDataset& dataset, uint32_t lookahead, uint32_t windowLength,
                                       const FeatureNormalization* norm) {
    if (lookahead > kMaxLookahead || windowLength < 2u || windowLength > 256u) {
        return Status::error(StatusCode::InvalidArgument, "makeTrainingSet: lookahead <= 2 and windowLength in [2, 256]");
    }
    if (dataset.frameCount == 0u) {
        return Status::error(StatusCode::InvalidArgument, "makeTrainingSet: empty dataset");
    }
    auto fe = AudioFrontend::create();
    if (!fe) {
        return fe.status();
    }
    AfrTrainingSet ts;
    ts.lookahead = lookahead;
    ts.windowLength = windowLength;
    ts.frameCount = dataset.frameCount;
    ts.normalization = norm ? *norm : computeNormalization(dataset, lookahead);
    ts.inputs.assign(static_cast<size_t>(dataset.frameCount) * kNetworkInputDim, 0.0f);
    ts.targets = dataset.targets;
    const float* silence = fe.value().silenceFeatures().data();
    std::array<const float*, kWindowFrames> win{};
    for (const auto& seq : dataset.sequences) {
        for (uint32_t t = 0; t < seq.frameCount; ++t) {
            sequenceWindow(dataset, seq, t, silence, win);
            assembleNetworkInput(win, lookahead, seq.emotion, &ts.normalization,
                                 std::span<float>(ts.inputs.data() + (static_cast<size_t>(seq.firstFrame) + t) * kNetworkInputDim,
                                                  kNetworkInputDim));
        }
        if (seq.frameCount >= windowLength) {
            for (uint32_t t = 0; t + windowLength <= seq.frameCount; ++t) {
                ts.windowStarts.push_back(seq.firstFrame + t);
            }
        }
    }
    if (ts.windowStarts.empty()) {
        return Status::error(StatusCode::InvalidArgument, "makeTrainingSet: no sequence is as long as a window");
    }
    return ts;
}

} // namespace cynafr
