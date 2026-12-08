// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Minimal RIFF/WAVE reader & writer (clean-room, MIT): PCM 8/16/24/32-bit and IEEE float 32/64,
// WAVE_FORMAT_EXTENSIBLE, any channel count (downmixed to mono on read).

#pragma once

#include "cynafr/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynafr {

struct WavData {
    uint32_t sampleRate = 0;
    uint16_t channels = 0;       // of the file (samples are always mono after reading)
    uint16_t bitsPerSample = 0;
    bool isFloat = false;
    std::vector<float> samples;  // mono, [-1, 1]
};

enum class WavSampleFormat : uint8_t { Pcm16 = 0, Float32 = 1 };

Result<WavData> parseWav(std::span<const uint8_t> bytes);
Result<WavData> readWav(const std::filesystem::path& path);

Result<std::vector<uint8_t>> encodeWav(std::span<const float> mono, uint32_t sampleRate,
                                       WavSampleFormat format = WavSampleFormat::Pcm16);
Status writeWav(const std::filesystem::path& path, std::span<const float> mono, uint32_t sampleRate,
                WavSampleFormat format = WavSampleFormat::Pcm16);

} // namespace cynafr
