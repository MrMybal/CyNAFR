// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// AfrModel: a trained CyNAFR model = CyNNL network + feature normalisation + metadata +
// default post-processing, persisted as a versioned, CRC32-protected `.cynafr` file
// (spec: docs/cynafr-format.md). No Vulkan here.

#pragma once

#include "cynafr/core/frontend.hpp"
#include "cynafr/core/postprocess.hpp"
#include "cynafr/core/types.hpp"

#include "cynnl/core/network.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynafr {

// ---- .cynafr binary layout (little-endian) ----------------------------------------------------
inline constexpr uint32_t kCynafrFormatVersion = 1u;
inline constexpr uint64_t kCynafrSectionAlignment = 64u;
inline constexpr uint64_t kCynafrMaxFileSize = 256ull << 20;

struct CynafrFileHeader {
    char magic[8];           // "CYNAFR\0\n"
    uint32_t formatVersion;  // kCynafrFormatVersion (strict equality)
    uint32_t flags;          // 0 (reserved)
    uint32_t headerSize;     // 64
    uint32_t sectionCount;
    uint64_t totalFileSize;
    uint32_t payloadCrc32;   // CRC32 of bytes [headerSize, totalFileSize)
    uint32_t headerCrc32;    // CRC32 of bytes [0, 36)
    uint8_t reserved[24];    // zero
};
static_assert(sizeof(CynafrFileHeader) == 64, "CynafrFileHeader must be 64 bytes");

struct CynafrSectionEntry {
    char tag[4];             // META, NORM, POST, CHAN, NNET
    uint32_t flags;          // 0
    uint64_t offset;         // 64-byte aligned
    uint64_t byteSize;
    uint32_t crc32;          // CRC32 of the payload
    uint32_t reserved;       // 0
};
static_assert(sizeof(CynafrSectionEntry) == 32, "CynafrSectionEntry must be 32 bytes");

// META payload (64 bytes).
struct CynafrMeta {
    uint32_t preset;          // AfrPreset
    uint32_t lookahead;       // frames, 0..kMaxLookahead
    uint32_t sampleRate;      // 16000
    uint32_t frameRate;       // 60
    uint32_t inputDim;        // 64
    uint32_t outputDim;       // 53
    uint32_t channelCount;    // 52
    uint32_t emotionCount;    // 5
    uint32_t baseFeatureDim;  // 15
    uint32_t melBands;        // 26
    uint32_t mfccCount;       // 13
    uint32_t fftSize;         // 512
    uint32_t windowSamples;   // 400
    uint32_t trainedSteps;
    float trainLoss;
    float validationMae;
};
static_assert(sizeof(CynafrMeta) == 64, "CynafrMeta must be 64 bytes");

struct AfrModelInfo {
    AfrPreset preset = AfrPreset::Tiny;
    uint32_t lookahead = 2;
    uint32_t trainedSteps = 0;
    float trainLoss = 0.0f;
    float validationMae = 0.0f;
};

// CyNNL configuration of a preset: Identity(64) -> MLP (ReLU hidden, Sigmoid output, 53 outputs).
[[nodiscard]] cynnl::NetworkConfig makeNetworkConfig(AfrPreset preset, uint64_t seed = 42, float learningRate = 3e-3f);

class AfrModel {
public:
    AfrModel() = default;

    // Untrained model (random weights) of a preset.
    static Result<AfrModel> create(const AfrModelInfo& info, uint64_t seed = 42);
    // Takes ownership of a trained network (input 64, output 53). Same requirements as a file: finite
    // normalisation with invStd > 0, settings inside the ranges of validatePostProcessConfig().
    static Result<AfrModel> fromNetwork(cynnl::CpuNetwork network, const AfrModelInfo& info,
                                        const FeatureNormalization& norm, const PostProcessConfig& post = {});

    // Fails (as save() does) on a model that deserialize() would refuse.
    Result<std::vector<uint8_t>> serialize() const;
    static Result<AfrModel> deserialize(std::span<const uint8_t> bytes);
    // Atomic save (<path>.tmp then rename).
    Status save(const std::filesystem::path& path) const;
    static Result<AfrModel> load(const std::filesystem::path& path);

    [[nodiscard]] const AfrModelInfo& info() const noexcept { return info_; }
    [[nodiscard]] AfrModelInfo& info() noexcept { return info_; }
    [[nodiscard]] const cynnl::CpuNetwork& network() const noexcept { return net_; }
    [[nodiscard]] cynnl::CpuNetwork& network() noexcept { return net_; }
    [[nodiscard]] const FeatureNormalization& normalization() const noexcept { return norm_; }
    [[nodiscard]] FeatureNormalization& normalization() noexcept { return norm_; }
    [[nodiscard]] const PostProcessConfig& postProcessDefaults() const noexcept { return post_; }
    [[nodiscard]] PostProcessConfig& postProcessDefaults() noexcept { return post_; }

    // Network evaluation (EMA weights) of `count` assembled inputs -> count * 53 outputs, decoded
    // to [0, 1] (decodeOutput), before any post-processing.
    // Allocates its scratch per call (use CpuAfrSession for the zero-allocation streaming path).
    Status inferRaw(std::span<const float> inputs, std::span<float> outputs, uint32_t count) const;

private:
    cynnl::CpuNetwork net_;
    AfrModelInfo info_{};
    FeatureNormalization norm_ = FeatureNormalization::identity();
    PostProcessConfig post_{};
};

} // namespace cynafr
