// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace cynafr {

namespace {

uint16_t rd16(const uint8_t* p) noexcept { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
void wr16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>(x >> 8));
}
void wr32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) {
        v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xFFu));
    }
}
void wrTag(std::vector<uint8_t>& v, const char* t) { v.insert(v.end(), t, t + 4); }

Status bad(const char* msg) { return Status::error(StatusCode::InvalidFormat, msg); }

constexpr uint16_t kFormatPcm = 1u;
constexpr uint16_t kFormatFloat = 3u;
constexpr uint16_t kFormatExtensible = 0xFFFEu;

} // namespace

Result<WavData> parseWav(std::span<const uint8_t> bytes) {
    if (bytes.size() < 12u || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        return bad("WAV: missing RIFF/WAVE header");
    }
    size_t pos = 12u;
    bool haveFmt = false;
    uint16_t format = 0, channels = 0, bits = 0, blockAlign = 0;
    uint32_t rate = 0;
    const uint8_t* data = nullptr;
    size_t dataBytes = 0;
    while (pos + 8u <= bytes.size()) {
        const uint8_t* ck = bytes.data() + pos;
        const uint32_t size = rd32(ck + 4);
        const size_t body = pos + 8u;
        if (size > bytes.size() - body) {
            // Tolerate a truncated final data chunk (streamed recordings), reject anything else.
            if (std::memcmp(ck, "data", 4) != 0) {
                return bad("WAV: chunk exceeds file size");
            }
        }
        const size_t avail = std::min<size_t>(size, bytes.size() - body);
        if (std::memcmp(ck, "fmt ", 4) == 0) {
            if (avail < 16u) {
                return bad("WAV: fmt chunk too small");
            }
            format = rd16(ck + 8);
            channels = rd16(ck + 10);
            rate = rd32(ck + 12);
            blockAlign = rd16(ck + 20);
            bits = rd16(ck + 22);
            if (format == kFormatExtensible) {
                if (avail < 40u) {
                    return bad("WAV: WAVE_FORMAT_EXTENSIBLE fmt chunk too small");
                }
                format = rd16(ck + 8 + 24); // first two bytes of the SubFormat GUID
            }
            haveFmt = true;
        } else if (std::memcmp(ck, "data", 4) == 0) {
            data = ck + 8;
            dataBytes = avail;
        }
        pos = body + avail + (avail & 1u);
    }
    if (!haveFmt || data == nullptr) {
        return bad("WAV: missing fmt or data chunk");
    }
    if (channels == 0u || rate == 0u || blockAlign == 0u) {
        return bad("WAV: invalid channel count / sample rate / block align");
    }
    const bool isFloat = format == kFormatFloat;
    if (!(format == kFormatPcm && (bits == 8u || bits == 16u || bits == 24u || bits == 32u)) &&
        !(isFloat && (bits == 32u || bits == 64u))) {
        return Status::error(StatusCode::Unsupported, "WAV: unsupported sample format");
    }
    const uint32_t bytesPerSample = bits / 8u;
    if (blockAlign < bytesPerSample * channels) {
        return bad("WAV: block align smaller than a frame");
    }
    WavData w;
    w.sampleRate = rate;
    w.channels = channels;
    w.bitsPerSample = bits;
    w.isFloat = isFloat;
    const size_t frames = dataBytes / blockAlign;
    w.samples.resize(frames);
    for (size_t f = 0; f < frames; ++f) {
        const uint8_t* fr = data + f * blockAlign;
        double acc = 0.0;
        for (uint32_t c = 0; c < channels; ++c) {
            const uint8_t* s = fr + c * bytesPerSample;
            double v = 0.0;
            if (isFloat) {
                if (bits == 32u) {
                    float x;
                    std::memcpy(&x, s, 4);
                    v = x;
                } else {
                    double x;
                    std::memcpy(&x, s, 8);
                    v = x;
                }
            } else if (bits == 8u) {
                v = (static_cast<double>(s[0]) - 128.0) / 128.0;
            } else if (bits == 16u) {
                v = static_cast<int16_t>(rd16(s)) / 32768.0;
            } else if (bits == 24u) {
                int32_t x = static_cast<int32_t>(s[0] | (s[1] << 8) | (s[2] << 16));
                if ((x & 0x800000) != 0) {
                    x |= ~0xFFFFFF;
                }
                v = x / 8388608.0;
            } else {
                v = static_cast<int32_t>(rd32(s)) / 2147483648.0;
            }
            acc += v;
        }
        w.samples[f] = static_cast<float>(acc / channels);
    }
    return w;
}

Result<WavData> readWav(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return Status::error(StatusCode::IoError, "WAV: cannot open " + path.string());
    }
    const auto size = in.tellg();
    if (size < 0 || static_cast<uint64_t>(size) > (1ull << 32)) {
        return Status::error(StatusCode::IoError, "WAV: invalid file size");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
        return Status::error(StatusCode::IoError, "WAV: read failed");
    }
    return parseWav(bytes);
}

Result<std::vector<uint8_t>> encodeWav(std::span<const float> mono, uint32_t sampleRate, WavSampleFormat format) {
    if (sampleRate == 0u) {
        return Status::error(StatusCode::InvalidArgument, "WAV: sample rate must be > 0");
    }
    const uint16_t bits = format == WavSampleFormat::Float32 ? 32u : 16u;
    const uint64_t dataBytes = static_cast<uint64_t>(mono.size()) * (bits / 8u);
    if (dataBytes > 0xFFFFFFFFull - 64u) {
        return Status::error(StatusCode::OutOfRange, "WAV: data larger than 4 GiB");
    }
    std::vector<uint8_t> v;
    v.reserve(static_cast<size_t>(44u + dataBytes));
    wrTag(v, "RIFF");
    wr32(v, static_cast<uint32_t>(36u + dataBytes));
    wrTag(v, "WAVE");
    wrTag(v, "fmt ");
    wr32(v, 16u);
    wr16(v, format == WavSampleFormat::Float32 ? kFormatFloat : kFormatPcm);
    wr16(v, 1u);
    wr32(v, sampleRate);
    wr32(v, sampleRate * (bits / 8u));
    wr16(v, static_cast<uint16_t>(bits / 8u));
    wr16(v, bits);
    wrTag(v, "data");
    wr32(v, static_cast<uint32_t>(dataBytes));
    for (float s : mono) {
        if (format == WavSampleFormat::Float32) {
            uint32_t u;
            std::memcpy(&u, &s, 4);
            wr32(v, u);
        } else {
            const float c = std::clamp(s, -1.0f, 1.0f);
            const auto q = static_cast<int16_t>(std::lrint(c * 32767.0f));
            wr16(v, static_cast<uint16_t>(q));
        }
    }
    return v;
}

Status writeWav(const std::filesystem::path& path, std::span<const float> mono, uint32_t sampleRate,
                WavSampleFormat format) {
    auto bytes = encodeWav(mono, sampleRate, format);
    if (!bytes) {
        return bytes.status();
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return Status::error(StatusCode::IoError, "WAV: cannot create " + path.string());
    }
    out.write(reinterpret_cast<const char*>(bytes.value().data()), static_cast<std::streamsize>(bytes.value().size()));
    out.close();
    if (!out) {
        return Status::error(StatusCode::IoError, "WAV: write failed for " + path.string());
    }
    return Status::success();
}

} // namespace cynafr
