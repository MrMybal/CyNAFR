// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/model.hpp"

#include "cynafr/core/arkit.hpp"
#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace cynafr {

static_assert(std::endian::native == std::endian::little, ".cynafr I/O requires a little-endian host");

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'A', 'F', 'R', '\0', '\n'};
constexpr char kTags[5][4] = {{'M', 'E', 'T', 'A'}, {'N', 'O', 'R', 'M'}, {'P', 'O', 'S', 'T'},
                              {'C', 'H', 'A', 'N'}, {'N', 'N', 'E', 'T'}};
enum SectionId : uint32_t { kMeta = 0, kNorm = 1, kPost = 2, kChan = 3, kNnet = 4, kSectionKinds = 5 };

struct CynafrPost {
    uint32_t flags;           // bit0 one-euro, bit1 gate, bit2 auto-blink
    float minCutoffHz;
    float beta;
    float derivativeCutoffHz;
    float gateThresholdDb;
    float gateVoiceThreshold;
    uint32_t gateHoldFrames;
    uint32_t gateAttackFrames;
    uint32_t gateReleaseFrames;
    float blinkMinIntervalS;
    float blinkMaxIntervalS;
    float blinkCloseS;
    float blinkHoldS;
    float blinkOpenS;
    uint64_t blinkSeed;
};
static_assert(sizeof(CynafrPost) == 64, "CynafrPost must be 64 bytes");

Status invalid(std::string msg) { return Status::error(StatusCode::InvalidFormat, ".cynafr: " + std::move(msg)); }

std::string channelTable() {
    std::string s;
    for (auto n : arkitChannelNames()) {
        s.append(n);
        s.push_back('\n');
    }
    return s;
}

uint32_t crcOf(const uint8_t* p, uint64_t n) {
    return cynnl::crc32(std::span<const uint8_t>(p, static_cast<size_t>(n)));
}

CynafrPost encodePost(const PostProcessConfig& c) {
    CynafrPost p{};
    p.flags = (c.enableOneEuro ? 1u : 0u) | (c.enableGate ? 2u : 0u) | (c.enableAutoBlink ? 4u : 0u);
    p.minCutoffHz = c.oneEuro.minCutoffHz;
    p.beta = c.oneEuro.beta;
    p.derivativeCutoffHz = c.oneEuro.derivativeCutoffHz;
    p.gateThresholdDb = c.gateThresholdDb;
    p.gateVoiceThreshold = c.gateVoiceThreshold;
    p.gateHoldFrames = c.gateHoldFrames;
    p.gateAttackFrames = c.gateAttackFrames;
    p.gateReleaseFrames = c.gateReleaseFrames;
    p.blinkMinIntervalS = c.blinkMinIntervalS;
    p.blinkMaxIntervalS = c.blinkMaxIntervalS;
    p.blinkCloseS = c.blinkCloseS;
    p.blinkHoldS = c.blinkHoldS;
    p.blinkOpenS = c.blinkOpenS;
    p.blinkSeed = c.blinkSeed;
    return p;
}

Result<PostProcessConfig> decodePost(const CynafrPost& p) {
    if ((p.flags & ~7u) != 0u) {
        return invalid("POST: unknown flag bits");
    }
    PostProcessConfig c;
    c.enableOneEuro = (p.flags & 1u) != 0u;
    c.enableGate = (p.flags & 2u) != 0u;
    c.enableAutoBlink = (p.flags & 4u) != 0u;
    c.oneEuro = {p.minCutoffHz, p.beta, p.derivativeCutoffHz};
    c.gateThresholdDb = p.gateThresholdDb;
    c.gateVoiceThreshold = p.gateVoiceThreshold;
    c.gateHoldFrames = p.gateHoldFrames;
    c.gateAttackFrames = p.gateAttackFrames;
    c.gateReleaseFrames = p.gateReleaseFrames;
    c.blinkMinIntervalS = p.blinkMinIntervalS;
    c.blinkMaxIntervalS = p.blinkMaxIntervalS;
    c.blinkCloseS = p.blinkCloseS;
    c.blinkHoldS = p.blinkHoldS;
    c.blinkOpenS = p.blinkOpenS;
    c.blinkSeed = p.blinkSeed;
    if (auto st = validatePostProcessConfig(c); !st) {
        return invalid("POST: " + st.message);
    }
    return c;
}

bool validNormalization(const FeatureNormalization& norm) noexcept {
    for (uint32_t i = 0; i < kNormalizedInputDim; ++i) {
        if (!std::isfinite(norm.mean[i]) || !std::isfinite(norm.invStd[i]) || norm.invStd[i] <= 0.0f) {
            return false;
        }
    }
    return true;
}

Status checkNetwork(const cynnl::CpuNetwork& net, AfrPreset preset) {
    if (net.inputDim() != kNetworkInputDim || net.outputDim() != kNetworkOutputDim || net.networkCount() != 1u) {
        return Status::error(StatusCode::InvalidArgument,
                             "AfrModel: network must map 64 inputs to 53 outputs (one network)");
    }
    const PresetShape shape = presetShape(preset);
    const auto& m = net.config().mlp;
    if (m.hiddenWidth != shape.hiddenWidth || m.hiddenLayers != shape.hiddenLayers ||
        m.outputActivation != cynnl::Activation::Sigmoid) {
        return Status::error(StatusCode::InvalidArgument, "AfrModel: network topology does not match the preset");
    }
    return Status::success();
}

// What deserialize() requires of a file, for the models that do not come from one.
Status checkModel(const cynnl::CpuNetwork& net, const AfrModelInfo& info, const FeatureNormalization& norm,
                  const PostProcessConfig& post) {
    if (info.lookahead > kMaxLookahead) {
        return Status::error(StatusCode::InvalidArgument, "AfrModel: lookahead must be <= 2");
    }
    if (auto st = checkNetwork(net, info.preset); !st) {
        return st;
    }
    if (!validNormalization(norm)) {
        return Status::error(StatusCode::InvalidArgument, "AfrModel: normalisation must be finite, with invStd > 0");
    }
    return validatePostProcessConfig(post);
}

} // namespace

cynnl::NetworkConfig makeNetworkConfig(AfrPreset preset, uint64_t seed, float learningRate) {
    cynnl::NetworkConfig cfg;
    cfg.encoding = cynnl::EncodingConfig::makeIdentity(kNetworkInputDim);
    const PresetShape shape = presetShape(preset);
    cfg.mlp.hiddenWidth = shape.hiddenWidth;
    cfg.mlp.hiddenLayers = shape.hiddenLayers;
    cfg.mlp.outputDim = kNetworkOutputDim;
    cfg.mlp.hiddenActivation = cynnl::Activation::ReLU;
    cfg.mlp.outputActivation = cynnl::Activation::Sigmoid;
    cfg.loss = cynnl::LossType::External; // L1 + velocity, computed by cynafr::train
    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = learningRate;
    cfg.optimizer.encodingLearningRate = learningRate;
    cfg.optimizer.beta1 = 0.9f;
    cfg.optimizer.beta2 = 0.99f;
    cfg.optimizer.epsilon = 1e-15f; // tiny: rare channels behind a saturated Sigmoid must still move
    cfg.optimizer.weightDecay = 1e-6f;
    cfg.ema.enabled = true;
    cfg.ema.decay = 0.995f;
    cfg.seed = seed;
    return cfg;
}

Result<AfrModel> AfrModel::create(const AfrModelInfo& info, uint64_t seed) {
    if (info.lookahead > kMaxLookahead) {
        return Status::error(StatusCode::InvalidArgument, "AfrModel: lookahead must be <= 2");
    }
    auto net = cynnl::CpuNetwork::create(makeNetworkConfig(info.preset, seed));
    if (!net) {
        return net.status();
    }
    return fromNetwork(std::move(net).value(), info, FeatureNormalization::identity());
}

Result<AfrModel> AfrModel::fromNetwork(cynnl::CpuNetwork network, const AfrModelInfo& info,
                                       const FeatureNormalization& norm, const PostProcessConfig& post) {
    if (auto st = checkModel(network, info, norm, post); !st) {
        return st;
    }
    AfrModel m;
    m.net_ = std::move(network);
    m.info_ = info;
    m.norm_ = norm;
    m.post_ = post;
    return m;
}

Result<std::vector<uint8_t>> AfrModel::serialize() const {
    // The accessors let a host change the model after its creation.
    if (auto st = checkModel(net_, info_, norm_, post_); !st) {
        return st;
    }
    auto nnet = cynnl::serializeNetwork(net_, cynnl::SaveFlags::Default);
    if (!nnet) {
        return nnet.status();
    }
    CynafrMeta meta{};
    meta.preset = static_cast<uint32_t>(info_.preset);
    meta.lookahead = info_.lookahead;
    meta.sampleRate = kInternalSampleRate;
    meta.frameRate = kFrameRate;
    meta.inputDim = kNetworkInputDim;
    meta.outputDim = kNetworkOutputDim;
    meta.channelCount = kArkitChannelCount;
    meta.emotionCount = kEmotionCount;
    meta.baseFeatureDim = kBaseFeatureDim;
    meta.melBands = kMelBands;
    meta.mfccCount = kMfccCount;
    meta.fftSize = kFftSize;
    meta.windowSamples = kWindowSamples;
    meta.trainedSteps = info_.trainedSteps;
    meta.trainLoss = info_.trainLoss;
    meta.validationMae = info_.validationMae;
    const CynafrPost post = encodePost(post_);
    const std::string chan = channelTable();

    std::vector<uint8_t> payloads[kSectionKinds];
    auto put = [&](SectionId id, const void* p, size_t n) {
        payloads[id].resize(n);
        std::memcpy(payloads[id].data(), p, n);
    };
    put(kMeta, &meta, sizeof(meta));
    float norm[2 * kNormalizedInputDim];
    std::copy(norm_.mean.begin(), norm_.mean.end(), norm);
    std::copy(norm_.invStd.begin(), norm_.invStd.end(), norm + kNormalizedInputDim);
    put(kNorm, norm, sizeof(norm));
    put(kPost, &post, sizeof(post));
    put(kChan, chan.data(), chan.size());
    payloads[kNnet] = std::move(nnet).value();

    const uint64_t tableEnd = sizeof(CynafrFileHeader) + kSectionKinds * sizeof(CynafrSectionEntry);
    CynafrSectionEntry entries[kSectionKinds]{};
    uint64_t cursor = cynnl::alignUp64(tableEnd, kCynafrSectionAlignment);
    for (uint32_t i = 0; i < kSectionKinds; ++i) {
        std::memcpy(entries[i].tag, kTags[i], 4);
        entries[i].offset = cursor;
        entries[i].byteSize = payloads[i].size();
        entries[i].crc32 = crcOf(payloads[i].data(), payloads[i].size());
        cursor = cynnl::alignUp64(cursor + payloads[i].size(), kCynafrSectionAlignment);
    }
    const uint64_t total = cursor;
    std::vector<uint8_t> out(static_cast<size_t>(total), 0u);
    std::memcpy(out.data() + sizeof(CynafrFileHeader), entries, sizeof(entries));
    for (uint32_t i = 0; i < kSectionKinds; ++i) {
        if (!payloads[i].empty()) {
            std::memcpy(out.data() + entries[i].offset, payloads[i].data(), payloads[i].size());
        }
    }
    CynafrFileHeader h{};
    std::memcpy(h.magic, kMagic, 8);
    h.formatVersion = kCynafrFormatVersion;
    h.flags = 0u;
    h.headerSize = sizeof(CynafrFileHeader);
    h.sectionCount = kSectionKinds;
    h.totalFileSize = total;
    h.payloadCrc32 = crcOf(out.data() + sizeof(CynafrFileHeader), total - sizeof(CynafrFileHeader));
    std::memcpy(out.data(), &h, sizeof(h));
    h.headerCrc32 = crcOf(out.data(), 36u);
    std::memcpy(out.data(), &h, sizeof(h));
    return out;
}

Result<AfrModel> AfrModel::deserialize(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CynafrFileHeader)) {
        return invalid("file smaller than the header");
    }
    if (bytes.size() > kCynafrMaxFileSize) {
        return invalid("file larger than the limit");
    }
    CynafrFileHeader h;
    std::memcpy(&h, bytes.data(), sizeof(h));
    if (std::memcmp(h.magic, kMagic, 8) != 0) {
        return invalid("bad magic");
    }
    if (h.formatVersion != kCynafrFormatVersion) {
        return Status::error(StatusCode::Unsupported, ".cynafr: unsupported format version " + std::to_string(h.formatVersion));
    }
    if (crcOf(bytes.data(), 36u) != h.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynafr: header CRC32 mismatch");
    }
    if (h.headerSize != sizeof(CynafrFileHeader) || h.flags != 0u || h.totalFileSize != bytes.size()) {
        return invalid("inconsistent header (size / flags / total size)");
    }
    for (uint8_t r : h.reserved) {
        if (r != 0u) {
            return invalid("non-zero reserved header bytes");
        }
    }
    if (crcOf(bytes.data() + sizeof(h), bytes.size() - sizeof(h)) != h.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynafr: payload CRC32 mismatch");
    }
    if (h.sectionCount == 0u || h.sectionCount > 16u) {
        return invalid("section count out of range");
    }
    const uint64_t tableEnd = sizeof(h) + static_cast<uint64_t>(h.sectionCount) * sizeof(CynafrSectionEntry);
    if (tableEnd > bytes.size()) {
        return invalid("section table out of bounds");
    }
    std::span<const uint8_t> sec[kSectionKinds];
    bool seen[kSectionKinds] = {};
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (uint32_t i = 0; i < h.sectionCount; ++i) {
        CynafrSectionEntry e;
        std::memcpy(&e, bytes.data() + sizeof(h) + i * sizeof(e), sizeof(e));
        int id = -1;
        for (uint32_t k = 0; k < kSectionKinds; ++k) {
            if (std::memcmp(e.tag, kTags[k], 4) == 0) {
                id = static_cast<int>(k);
            }
        }
        if (id < 0) {
            return invalid("unknown section tag");
        }
        if (seen[id]) {
            return invalid("duplicate section");
        }
        if (e.flags != 0u || e.reserved != 0u) {
            return invalid("non-zero section flags / reserved");
        }
        if (e.offset % kCynafrSectionAlignment != 0u || e.offset < tableEnd || e.byteSize > bytes.size() ||
            e.offset > bytes.size() - e.byteSize) {
            return invalid("section out of bounds or misaligned");
        }
        if (crcOf(bytes.data() + e.offset, e.byteSize) != e.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, ".cynafr: section CRC32 mismatch");
        }
        seen[id] = true;
        sec[id] = bytes.subspan(static_cast<size_t>(e.offset), static_cast<size_t>(e.byteSize));
        ranges.emplace_back(e.offset, e.offset + e.byteSize);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            return invalid("overlapping sections");
        }
    }
    for (uint32_t k = 0; k < kSectionKinds; ++k) {
        if (!seen[k]) {
            return invalid(std::string("missing section ") + std::string(kTags[k], 4));
        }
    }
    if (sec[kMeta].size() != sizeof(CynafrMeta) || sec[kNorm].size() != 2u * kNormalizedInputDim * sizeof(float) ||
        sec[kPost].size() != sizeof(CynafrPost)) {
        return invalid("META / NORM / POST size mismatch");
    }
    CynafrMeta meta;
    std::memcpy(&meta, sec[kMeta].data(), sizeof(meta));
    if (meta.preset > static_cast<uint32_t>(AfrPreset::Balanced) || meta.lookahead > kMaxLookahead ||
        meta.sampleRate != kInternalSampleRate || meta.frameRate != kFrameRate || meta.inputDim != kNetworkInputDim ||
        meta.outputDim != kNetworkOutputDim || meta.channelCount != kArkitChannelCount ||
        meta.emotionCount != kEmotionCount || meta.baseFeatureDim != kBaseFeatureDim || meta.melBands != kMelBands ||
        meta.mfccCount != kMfccCount || meta.fftSize != kFftSize || meta.windowSamples != kWindowSamples) {
        return Status::error(StatusCode::Unsupported, ".cynafr: META describes an incompatible front end / network");
    }
    const std::string chan = channelTable();
    if (sec[kChan].size() != chan.size() || std::memcmp(sec[kChan].data(), chan.data(), chan.size()) != 0) {
        return invalid("CHAN table does not list the 52 ARKit channels in canonical order");
    }
    FeatureNormalization norm;
    std::memcpy(norm.mean.data(), sec[kNorm].data(), kNormalizedInputDim * sizeof(float));
    std::memcpy(norm.invStd.data(), sec[kNorm].data() + kNormalizedInputDim * sizeof(float),
                kNormalizedInputDim * sizeof(float));
    if (!validNormalization(norm)) {
        return invalid("NORM contains non-finite or non-positive values");
    }
    CynafrPost postRaw;
    std::memcpy(&postRaw, sec[kPost].data(), sizeof(postRaw));
    auto post = decodePost(postRaw);
    if (!post) {
        return post.status();
    }
    auto net = cynnl::deserializeNetwork(sec[kNnet]);
    if (!net) {
        return Status::error(net.status().code, ".cynafr: NNET: " + net.status().message);
    }
    AfrModelInfo info;
    info.preset = static_cast<AfrPreset>(meta.preset);
    info.lookahead = meta.lookahead;
    info.trainedSteps = meta.trainedSteps;
    info.trainLoss = meta.trainLoss;
    info.validationMae = meta.validationMae;
    return fromNetwork(std::move(net).value(), info, norm, post.value());
}

Status AfrModel::save(const std::filesystem::path& path) const {
    auto bytes = serialize();
    if (!bytes) {
        return bytes.status();
    }
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            return Status::error(StatusCode::IoError, "AfrModel::save: cannot create " + tmp.string());
        }
        out.write(reinterpret_cast<const char*>(bytes.value().data()), static_cast<std::streamsize>(bytes.value().size()));
        out.close();
        if (!out) {
            return Status::error(StatusCode::IoError, "AfrModel::save: write failed");
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return Status::error(StatusCode::IoError, "AfrModel::save: rename failed for " + path.string());
    }
    return Status::success();
}

Result<AfrModel> AfrModel::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return Status::error(StatusCode::IoError, "AfrModel::load: cannot open " + path.string());
    }
    const auto size = in.tellg();
    if (size < 0 || static_cast<uint64_t>(size) > kCynafrMaxFileSize) {
        return Status::error(StatusCode::IoError, "AfrModel::load: invalid file size");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
        return Status::error(StatusCode::IoError, "AfrModel::load: read failed");
    }
    return deserialize(bytes);
}

Status AfrModel::inferRaw(std::span<const float> inputs, std::span<float> outputs, uint32_t count) const {
    if (auto st = net_.tryInfer(inputs, outputs, count, true); !st) {
        return st;
    }
    for (size_t i = 0; i < static_cast<size_t>(count) * kNetworkOutputDim; ++i) {
        outputs[i] = decodeOutput(outputs[i]);
    }
    return Status::success();
}

} // namespace cynafr
