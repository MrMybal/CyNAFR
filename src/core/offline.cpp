// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/offline.hpp"

#include "cynafr/core/arkit.hpp"

#include <cstdio>
#include <fstream>

namespace cynafr {

Result<std::vector<AfrFrame>> evaluateClip(std::shared_ptr<const AfrModel> model, std::span<const float> pcm,
                                           const AfrSessionConfig& cfg) {
    auto session = CpuAfrSession::create(std::move(model), cfg);
    if (!session) {
        return session.status();
    }
    const uint32_t rate = cfg.inputSampleRate;
    const double clipSeconds = static_cast<double>(pcm.size()) / rate;
    std::vector<AfrFrame> frames;
    frames.reserve(static_cast<size_t>(clipSeconds * kFrameRate) + 16u);
    std::vector<AfrFrame> block(64);
    auto push = [&](std::span<const float> samples) {
        const auto r = session.value().pushAudioAndEval(samples, block);
        for (uint32_t i = 0; i < r.framesWritten; ++i) {
            if (block[i].timeSeconds <= clipSeconds) {
                frames.push_back(block[i]);
            }
        }
    };
    const size_t chunk = rate / 100u; // 10 ms: never more than `block` frames per call
    for (size_t pos = 0; pos < pcm.size(); pos += chunk) {
        push(pcm.subspan(pos, std::min(chunk, pcm.size() - pos)));
    }
    const std::vector<float> tail(chunk, 0.0f);
    const double flushSeconds = session.value().latencySeconds() + 2.0 / kFrameRate;
    for (double t = 0.0; t < flushSeconds; t += 0.01) {
        push(tail);
    }
    return frames;
}

std::string framesToCsv(std::span<const AfrFrame> frames) {
    std::string out = "frame,time_s,voice_activity,rms_db,gate";
    for (const auto name : arkitChannelNames()) {
        out += ',';
        out += name;
    }
    out += '\n';
    char buf[64];
    for (const AfrFrame& f : frames) {
        std::snprintf(buf, sizeof(buf), "%llu,%.6f,%.4f,%.2f,%.4f", static_cast<unsigned long long>(f.index), f.timeSeconds,
                      f.voiceActivity, f.rmsDb, f.gateGain);
        out += buf;
        for (float w : f.weights) {
            std::snprintf(buf, sizeof(buf), ",%.5f", w);
            out += buf;
        }
        out += '\n';
    }
    return out;
}

Status writeFramesCsv(const std::filesystem::path& path, std::span<const AfrFrame> frames) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return Status::error(StatusCode::IoError, "cannot write " + path.string());
    }
    const std::string csv = framesToCsv(frames);
    f.write(csv.data(), static_cast<std::streamsize>(csv.size()));
    return f ? Status::success() : Status::error(StatusCode::IoError, "write failed: " + path.string());
}

} // namespace cynafr
