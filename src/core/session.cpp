// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/session.hpp"

#include "cynafr/core/arkit.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cynafr {

namespace {

// 120 dB above full scale: no real signal comes near it, and the resampler and the energies of a
// frame stay far from the float range.
constexpr float kMaxInputLevel = 1e6f;

inline float cleanSample(float x) noexcept {
    return std::isfinite(x) ? std::clamp(x, -kMaxInputLevel, kMaxInputLevel) : 0.0f;
}

} // namespace

Result<CpuAfrSession> CpuAfrSession::create(std::shared_ptr<const AfrModel> model, const AfrSessionConfig& cfg) {
    if (!model) {
        return Status::error(StatusCode::InvalidArgument, "CpuAfrSession: null model");
    }
    if (cfg.inputSampleRate < 8000u || cfg.inputSampleRate > 192000u) {
        return Status::error(StatusCode::InvalidArgument, "CpuAfrSession: inputSampleRate must be in [8000, 192000]");
    }
    if (model->network().inputDim() != kNetworkInputDim || model->network().outputDim() != kNetworkOutputDim) {
        return Status::error(StatusCode::InvalidArgument, "CpuAfrSession: model network has the wrong shape");
    }
    CpuAfrSession s;
    s.model_ = std::move(model);
    s.cfg_ = cfg;
    s.lookahead_ = std::min(s.model_->info().lookahead, kMaxLookahead);
    auto rs = StreamingResampler::create(cfg.inputSampleRate, kInternalSampleRate);
    if (!rs) {
        return rs.status();
    }
    s.resampler_ = std::move(rs).value();
    auto fe = AudioFrontend::create();
    if (!fe) {
        return fe.status();
    }
    s.frontend_ = std::move(fe).value();
    // One sample per call: the workspace starts CyNNL's pool now, inference never allocates.
    auto ws = cynnl::CpuInferWorkspace::create(s.model_->network(), 1u);
    if (!ws) {
        return ws.status();
    }
    s.workspace_ = std::move(ws).value();
    s.chunk_.assign(kInputChunk, 0.0f);
    s.resampled_.assign(s.resampler_.maxOutput(kInputChunk), 0.0f);
    s.post_.configure(cfg.post ? *cfg.post : s.model_->postProcessDefaults(), static_cast<float>(kFrameRate));
    s.emotion_ = cfg.emotion;
    s.reset();
    return s;
}

void CpuAfrSession::reset() noexcept {
    resampler_.reset();
    frontend_.reset();
    history_.reset(frontend_.silenceFeatures());
    post_.reset();
    rmsRing_.fill(AudioFrontend::kRmsFloorDb);
    raw_.fill(0.0f);
    last_ = AfrFrame{};
    evaluated_ = 0;
}

double CpuAfrSession::latencySeconds() const noexcept {
    const double frontend = (0.5 * kWindowSamples) / kInternalSampleRate +
                            static_cast<double>(lookahead_) / static_cast<double>(kFrameRate);
    return frontend + resampler_.latencyOutputSamples() / kInternalSampleRate;
}

void CpuAfrSession::evaluateFrame(AfrFrame& frame) noexcept {
    std::array<const float*, kWindowFrames> window{};
    history_.window(lookahead_, window);
    assembleNetworkInput(window, lookahead_, emotion_, &model_->normalization(), input_);
    const uint64_t t = history_.count() - 1u - lookahead_;
    const Status st = model_->network().infer(input_, raw_, 1u, workspace_, true);
    if (!st) {
        raw_.fill(0.0f);
    }
    for (float& v : raw_) {
        v = decodeOutput(v);
    }
    frame.index = t;
    frame.timeSeconds = frameCenterSeconds(t);
    frame.rmsDb = rmsRing_[t % kWindowFrames];
    post_.process(raw_, frame.rmsDb, frame.weights, frame.voiceActivity);
    frame.gateGain = post_.gateGain();

    const auto& w = frame.weights;
    frame.jawPitch = w[idx(ArkitChannel::JawOpen)] * cfg_.jawMaxRadians;
    frame.jawYaw = (w[idx(ArkitChannel::JawLeft)] - w[idx(ArkitChannel::JawRight)]) * 0.25f * cfg_.jawMaxRadians;
    frame.eyeLeft[0] = (w[idx(ArkitChannel::EyeLookOutLeft)] - w[idx(ArkitChannel::EyeLookInLeft)]) * cfg_.eyeMaxYawRadians;
    frame.eyeLeft[1] = (w[idx(ArkitChannel::EyeLookUpLeft)] - w[idx(ArkitChannel::EyeLookDownLeft)]) * cfg_.eyeMaxPitchRadians;
    frame.eyeRight[0] = (w[idx(ArkitChannel::EyeLookInRight)] - w[idx(ArkitChannel::EyeLookOutRight)]) * cfg_.eyeMaxYawRadians;
    frame.eyeRight[1] = (w[idx(ArkitChannel::EyeLookUpRight)] - w[idx(ArkitChannel::EyeLookDownRight)]) * cfg_.eyeMaxPitchRadians;
    ++evaluated_;
}

AfrPushResult CpuAfrSession::pushAudioAndEval(std::span<const float> pcm, std::span<AfrFrame> out) noexcept {
    AfrPushResult r;
    if (!model_) {
        return r;
    }
    size_t offset = 0;
    while (offset < pcm.size()) {
        const size_t n = std::min<size_t>(kInputChunk, pcm.size() - offset);
        std::transform(pcm.begin() + offset, pcm.begin() + offset + n, chunk_.begin(), cleanSample);
        const uint32_t produced = resampler_.process(std::span<const float>(chunk_.data(), n), resampled_);
        offset += n;
        uint32_t fed = 0;
        while (fed < produced) {
            fed += frontend_.pushSamples(std::span<const float>(resampled_.data() + fed, produced - fed));
            FrameFeatures f;
            while (frontend_.popFrame(f)) {
                history_.push(f.base);
                rmsRing_[f.index % kWindowFrames] = f.base[kRmsFeature];
                if (history_.count() <= lookahead_) {
                    continue;
                }
                evaluateFrame(last_);
                ++r.framesProduced;
                if (out.empty()) {
                    continue;
                }
                if (r.framesWritten < out.size()) {
                    out[r.framesWritten++] = last_;
                } else {
                    // Keep the newest frames: drop the oldest one.
                    std::memmove(out.data(), out.data() + 1, (out.size() - 1u) * sizeof(AfrFrame));
                    out[out.size() - 1u] = last_;
                }
            }
        }
    }
    return r;
}

} // namespace cynafr
