// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Offline helpers: a whole clip through a CpuAfrSession, and the frames as CSV (one row per 60 Hz
// frame: frame, time_s, voice_activity, rms_db, gate, then the 52 ARKit weights by name), the
// format DCC import scripts read.

#pragma once

#include "cynafr/core/session.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace cynafr {

// Streams `pcm` (cfg.inputSampleRate) through a fresh session, then flushes the lookahead with
// silence. Returns every frame whose centre lies inside the clip.
Result<std::vector<AfrFrame>> evaluateClip(std::shared_ptr<const AfrModel> model, std::span<const float> pcm,
                                           const AfrSessionConfig& cfg = {});

[[nodiscard]] std::string framesToCsv(std::span<const AfrFrame> frames);
Status writeFramesCsv(const std::filesystem::path& path, std::span<const AfrFrame> frames);

} // namespace cynafr
