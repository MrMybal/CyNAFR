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
    const PostProcessConfig post = cfg.post ? *cfg.post : model->postProcessDefaults();
    if (auto st = validatePostProcessConfig(post); !st) {
        return st;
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
    s.post_.configure(post, static_cast<float>(kFrameRate));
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
    received_ = 0;
    audioEnd_ = 0;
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

void CpuAfrSession::streamChunk(size_t count, std::span<AfrFrame> out, AfrPushResult& r) noexcept {
    const uint32_t produced = resampler_.process(std::span<const float>(chunk_.data(), count), resampled_);
    received_ += count;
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

AfrPushResult CpuAfrSession::pushAudioAndEval(std::span<const float> pcm, std::span<AfrFrame> out) noexcept {
    AfrPushResult r;
    if (!model_ || pcm.empty()) {
        return r;
    }
    for (size_t offset = 0; offset < pcm.size();) {
        const auto part = pcm.subspan(offset, std::min<size_t>(kInputChunk, pcm.size() - offset));
        std::transform(part.begin(), part.end(), chunk_.begin(), cleanSample);
        streamChunk(part.size(), out, r);
        offset += part.size();
    }
    audioEnd_ = received_;
    return r;
}

bool CpuAfrSession::settled() const noexcept {
    if (audioEnd_ == 0u) {
        return true;
    }
    if (evaluated_ <= kPastFrames) {
        return false;
    }
    // The oldest frame that the last pose looks at starts after the last sound, spread by the resampler.
    const double soundEnd = static_cast<double>(audioEnd_) * kInternalSampleRate / cfg_.inputSampleRate +
                            resampler_.latencyOutputSamples();
    const bool hearsSilence = static_cast<double>(frameStartSample(evaluated_ - 1u - kPastFrames)) > soundEnd;
    return hearsSilence && (!post_.config().enableGate || post_.gateGain() == 0.0f);
}

uint32_t CpuAfrSession::maxFlushFrames() const noexcept {
    // Frames that still hear the audio: the lookahead, and those of one window (25 ms and the resampler).
    const uint32_t pending = lookahead_ + 3u;
    // Then silence fills the past context while the gate holds, then closes (one more for its rounding).
    const auto& post = post_.config();
    const uint32_t gate = post.enableGate ? post.gateHoldFrames + std::max(1u, post.gateReleaseFrames) + 1u : 0u;
    return pending + std::max(kPastFrames + 1u, gate);
}

AfrPushResult CpuAfrSession::flush(std::span<AfrFrame> out) noexcept {
    AfrPushResult r;
    if (!model_) {
        return r;
    }
    // Half a frame at a time, at most one pose each: stops at the first pose at rest. The bound is for
    // gate thresholds that digital silence does not close.
    const size_t step = std::min<size_t>(kInputChunk, cfg_.inputSampleRate / (2u * kFrameRate));
    std::fill_n(chunk_.begin(), step, 0.0f);
    const uint32_t most = maxFlushFrames();
    while (!settled() && r.framesProduced < most) {
        streamChunk(step, out, r);
    }
    audioEnd_ = 0u; // nothing left for another flush()
    return r;
}

} // namespace cynafr
