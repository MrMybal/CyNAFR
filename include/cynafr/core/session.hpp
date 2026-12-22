// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// CpuAfrSession: one speaker, streaming PCM in, 60 Hz face poses out, on the CPU (cynnl::core).
//
//   auto model = std::make_shared<const cynafr::AfrModel>(std::move(loaded).value());
//   auto session = cynafr::CpuAfrSession::create(model, {.inputSampleRate = 48000}).value();
//   std::array<cynafr::AfrFrame, 8> frames;
//   auto r = session.pushAudioAndEval(micBlock, frames);   // zero heap allocation
//   for (uint32_t i = 0; i < r.framesWritten; ++i) upload(frames[i].weights);  // 208 bytes
//
// The poses follow the audio by latencySeconds(): when it stops coming, the last ones stay inside and
// the face keeps its pose, mouth open. While a voice may come back, keep pushing silence (zeros). At
// the end of a line, call flush().
//
// Every buffer is allocated by create(); pushAudioAndEval() and flush() never allocate (checked by
// cynafr-tests-cpu). Several sessions may share one const AfrModel from different threads.

#pragma once

#include "cynafr/core/dsp.hpp"
#include "cynafr/core/frontend.hpp"
#include "cynafr/core/model.hpp"
#include "cynafr/core/postprocess.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace cynafr {

struct AfrSessionConfig {
    uint32_t inputSampleRate = kInternalSampleRate; // 8 kHz .. 192 kHz (resampled to 16 kHz)
    std::optional<PostProcessConfig> post;          // empty: the model's defaults (ranges are checked)
    EmotionVector emotion = emotionOneHot(Emotion::Neutral);
    float jawMaxRadians = 0.40f;                    // jaw pitch at jawOpen = 1
    float eyeMaxYawRadians = 0.55f;                 // eye yaw at eyeLookIn/Out = 1
    float eyeMaxPitchRadians = 0.40f;               // eye pitch at eyeLookUp/Down = 1
};

struct AfrFrame {
    uint64_t index = 0;          // output frame t (analysis frame of the 16 kHz stream)
    double timeSeconds = 0.0;    // centre of frame t in the input stream
    ArkitWeights weights{};      // 52 ARKit weights in [0, 1] (post-processed)
    float voiceActivity = 0.0f;  // 0 silence .. 1 speech (network estimate, smoothed)
    float rmsDb = -100.0f;       // input level of frame t
    float gateGain = 0.0f;       // silence gate gain applied to articulation channels
    // Optional skeletal controls derived from the weights (radians).
    float jawPitch = 0.0f;       // opening (positive = open)
    float jawYaw = 0.0f;         // jawLeft / jawRight
    std::array<float, 2> eyeLeft{};  // yaw (positive = towards the left of the face), pitch (up)
    std::array<float, 2> eyeRight{};
};

struct AfrPushResult {
    uint32_t framesProduced = 0; // frames evaluated by this call
    uint32_t framesWritten = 0;  // frames copied to `out` (the last ones when `out` is too small)
};

class CpuAfrSession {
public:
    CpuAfrSession() = default;
    static Result<CpuAfrSession> create(std::shared_ptr<const AfrModel> model, const AfrSessionConfig& cfg = {});

    // Streams mono PCM at cfg.inputSampleRate. Every complete 60 Hz frame is evaluated (DSP + MLP
    // + post-processing); frames are written to `out` in order. Zero heap allocation.
    // A NaN or infinite sample is heard as 0, so every field of a frame is finite.
    AfrPushResult pushAudioAndEval(std::span<const float> pcm, std::span<AfrFrame> out) noexcept;
    // End of the audio: streams silence until the last sounds are out and the mouth is closed (the
    // silence gate at 0; without the gate, a network that hears only silence). Returns the frames like
    // pushAudioAndEval(), about a third of a second with the default gate, all at once: play them by
    // timeSeconds. Does nothing when no audio came since the last flush() or reset().
    // The silence is part of the stream: call reset() before an unrelated line to restart at time 0.
    AfrPushResult flush(std::span<AfrFrame> out) noexcept;
    // Most frames a flush() can produce: the size of `out` that loses none.
    [[nodiscard]] uint32_t maxFlushFrames() const noexcept;

    void setEmotion(const EmotionVector& emotion) noexcept { emotion_ = emotion; }
    [[nodiscard]] const EmotionVector& emotion() const noexcept { return emotion_; }
    void reset() noexcept;

    [[nodiscard]] const AfrFrame& lastFrame() const noexcept { return last_; }
    [[nodiscard]] uint64_t framesEvaluated() const noexcept { return evaluated_; }
    // Network output (52 + voice activity, decoded to [0, 1]) of the last frame, before post-processing.
    [[nodiscard]] std::span<const float> lastRawOutput() const noexcept { return raw_; }
    // Algorithmic latency: half window + lookahead frames + resampler (seconds).
    [[nodiscard]] double latencySeconds() const noexcept;
    [[nodiscard]] const AfrModel& model() const noexcept { return *model_; }

    static constexpr uint32_t kInputChunk = 1024u; // input samples resampled per internal step

private:
    // Streams the first `count` samples of chunk_.
    void streamChunk(size_t count, std::span<AfrFrame> out, AfrPushResult& r) noexcept;
    void evaluateFrame(AfrFrame& frame) noexcept;
    // Every sound is out and the mouth is closed.
    [[nodiscard]] bool settled() const noexcept;

    std::shared_ptr<const AfrModel> model_;
    AfrSessionConfig cfg_{};
    StreamingResampler resampler_;
    AudioFrontend frontend_;
    FeatureHistory history_;
    PostProcessor post_;
    cynnl::CpuInferWorkspace workspace_;
    cynnl::Vector<float> chunk_;     // kInputChunk cleaned input samples
    cynnl::Vector<float> resampled_;
    std::array<float, kNetworkInputDim> input_{};
    std::array<float, kNetworkOutputDim> raw_{};
    std::array<float, kWindowFrames> rmsRing_{};
    EmotionVector emotion_{};
    AfrFrame last_{};
    uint64_t evaluated_ = 0;
    uint64_t received_ = 0;          // input samples streamed, silence of flush() included
    uint64_t audioEnd_ = 0;          // received_ after the last pushAudioAndEval()
    uint32_t lookahead_ = 0;
};

} // namespace cynafr
