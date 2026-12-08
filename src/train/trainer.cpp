// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/train/trainer.hpp"

#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cynafr {

void gatherWindows(const AfrTrainingSet& set, std::span<const uint32_t> windowStarts, std::span<float> inputs,
                   std::span<float> targets) noexcept {
    const uint32_t T = set.windowLength;
    size_t row = 0;
    for (uint32_t start : windowStarts) {
        for (uint32_t t = 0; t < T; ++t, ++row) {
            const size_t f = static_cast<size_t>(start) + t;
            std::memcpy(inputs.data() + row * kNetworkInputDim, set.inputs.data() + f * kNetworkInputDim,
                        kNetworkInputDim * sizeof(float));
            const float* src = set.targets.data() + f * kNetworkOutputDim;
            float* dst = targets.data() + row * kNetworkOutputDim;
            for (uint32_t c = 0; c < kNetworkOutputDim; ++c) {
                dst[c] = encodeTarget(src[c]); // margin encoding (types.hpp)
            }
        }
    }
}

Result<cynnl::CpuNetwork> cloneNetwork(const cynnl::CpuNetwork& network) {
    auto bytes = cynnl::serializeNetwork(network, cynnl::SaveFlags::Default);
    if (!bytes) {
        return bytes.status();
    }
    return cynnl::deserializeNetwork(bytes.value());
}

AfrEvalReport evaluateNetwork(const cynnl::CpuNetwork& network, const AfrTrainingSet& set, bool useEmaWeights) {
    AfrEvalReport rep;
    const uint32_t n = set.frameCount;
    if (n == 0u) {
        return rep;
    }
    std::vector<float> pred(static_cast<size_t>(n) * kNetworkOutputDim);
    network.infer(set.inputs, pred, n, useEmaWeights);
    for (float& v : pred) {
        v = decodeOutput(v);
    }
    std::array<double, kArkitChannelCount> chan{};
    double voice = 0.0, velSq = 0.0;
    uint64_t velCount = 0;
    for (uint32_t f = 0; f < n; ++f) {
        const float* p = pred.data() + static_cast<size_t>(f) * kNetworkOutputDim;
        const float* g = set.targets.data() + static_cast<size_t>(f) * kNetworkOutputDim;
        for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
            chan[c] += std::abs(static_cast<double>(p[c]) - g[c]);
        }
        voice += std::abs(static_cast<double>(p[kVoiceActivityOutput]) - g[kVoiceActivityOutput]);
    }
    // Velocity error inside windows only (window starts mark valid consecutive frames).
    for (uint32_t start : set.windowStarts) {
        const size_t f = start;
        const float* p0 = pred.data() + f * kNetworkOutputDim;
        const float* p1 = p0 + kNetworkOutputDim;
        const float* g0 = set.targets.data() + f * kNetworkOutputDim;
        const float* g1 = g0 + kNetworkOutputDim;
        for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
            const double r = (static_cast<double>(p1[c]) - p0[c]) - (static_cast<double>(g1[c]) - g0[c]);
            velSq += r * r;
            ++velCount;
        }
    }
    double total = 0.0;
    for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
        rep.channelMae[c] = static_cast<float>(chan[c] / n);
        rep.maxChannelMae = std::max(rep.maxChannelMae, rep.channelMae[c]);
        total += chan[c];
    }
    rep.frames = n;
    rep.maeArkit = static_cast<float>(total / (static_cast<double>(n) * kArkitChannelCount));
    rep.maeVoice = static_cast<float>(voice / n);
    rep.velocityRmse = velCount > 0 ? static_cast<float>(std::sqrt(velSq / static_cast<double>(velCount))) : 0.0f;
    return rep;
}

Result<CpuAfrTrainer> CpuAfrTrainer::create(const AfrTrainConfig& cfg, std::shared_ptr<const AfrTrainingSet> set) {
    if (!set || set->windowStarts.empty()) {
        return Status::error(StatusCode::InvalidArgument, "CpuAfrTrainer: empty training set");
    }
    if (cfg.windowsPerBatch == 0u || cfg.windowsPerBatch > 4096u || !(cfg.learningRate > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument, "CpuAfrTrainer: invalid batch size or learning rate");
    }
    CpuAfrTrainer t;
    t.cfg_ = cfg;
    t.set_ = std::move(set);
    auto net = cynnl::CpuNetwork::create(makeNetworkConfig(cfg.preset, cfg.seed, cfg.learningRate));
    if (!net) {
        return net.status();
    }
    t.net_ = std::move(net).value();
    const uint32_t n = cfg.windowsPerBatch * t.set_->windowLength;
    auto ws = cynnl::CpuInferWorkspace::create(t.net_, n);
    if (!ws) {
        return ws.status();
    }
    t.ws_ = std::move(ws).value();
    t.rng_ = cynnl::Rng(cfg.seed ^ 0xB47C4ull);
    t.batchIn_.resize(static_cast<size_t>(n) * kNetworkInputDim);
    t.batchTgt_.resize(static_cast<size_t>(n) * kNetworkOutputDim);
    t.pred_.resize(t.batchTgt_.size());
    t.dPred_.resize(t.batchTgt_.size());
    t.windows_.resize(cfg.windowsPerBatch);
    return t;
}

void CpuAfrTrainer::sampleWindows(std::span<uint32_t> out) noexcept {
    const auto& starts = set_->windowStarts;
    for (uint32_t& w : out) {
        w = starts[rng_.nextU32() % starts.size()];
    }
}

Result<float> CpuAfrTrainer::step() {
    sampleWindows(windows_);
    return stepOnWindows(windows_);
}

Result<float> CpuAfrTrainer::stepOnWindows(std::span<const uint32_t> windowStarts) {
    const uint32_t W = static_cast<uint32_t>(windowStarts.size());
    const uint32_t T = set_->windowLength;
    if (W == 0u || W > cfg_.windowsPerBatch) {
        return Status::error(StatusCode::InvalidArgument, "CpuAfrTrainer: window count must be in [1, windowsPerBatch]");
    }
    for (uint32_t s : windowStarts) {
        if (static_cast<uint64_t>(s) + T > set_->frameCount) {
            return Status::error(StatusCode::OutOfRange, "CpuAfrTrainer: window outside the training set");
        }
    }
    const uint32_t n = W * T;
    gatherWindows(*set_, windowStarts, batchIn_, batchTgt_);
    // 1. forward with the master weights (the weights the optimizer updates)
    if (auto st = net_.infer(std::span<const float>(batchIn_.data(), static_cast<size_t>(n) * kNetworkInputDim),
                             std::span<float>(pred_.data(), static_cast<size_t>(n) * kNetworkOutputDim), n, ws_,
                             /*useEmaWeights=*/false);
        !st) {
        return st;
    }
    // 2. L1 + velocity loss and its exact gradient
    const float loss = l1VelocityLoss(std::span<const float>(pred_.data(), static_cast<size_t>(n) * kNetworkOutputDim),
                                      std::span<const float>(batchTgt_.data(), static_cast<size_t>(n) * kNetworkOutputDim),
                                      std::span<float>(dPred_.data(), static_cast<size_t>(n) * kNetworkOutputDim), W, T,
                                      kNetworkOutputDim, cfg_.loss);
    // 3. backward + Adam + EMA
    auto r = net_.trainStepFromOutputGrad(std::span<const float>(batchIn_.data(), static_cast<size_t>(n) * kNetworkInputDim),
                                          std::span<const float>(dPred_.data(), static_cast<size_t>(n) * kNetworkOutputDim), n,
                                          0u, 1.0f, loss);
    if (!r) {
        return r.status();
    }
    ++steps_;
    lastLoss_ = loss;
    return loss;
}

Result<AfrModel> CpuAfrTrainer::exportModel(const PostProcessConfig& post, float validationMae) const {
    auto copy = cloneNetwork(net_);
    if (!copy) {
        return copy.status();
    }
    AfrModelInfo info;
    info.preset = cfg_.preset;
    info.lookahead = set_->lookahead;
    info.trainedSteps = steps_;
    info.trainLoss = lastLoss_;
    info.validationMae = validationMae;
    return AfrModel::fromNetwork(std::move(copy).value(), info, set_->normalization, post);
}

} // namespace cynafr
