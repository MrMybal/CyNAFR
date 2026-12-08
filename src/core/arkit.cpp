// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/arkit.hpp"

#include <array>

namespace cynafr {

namespace {

constexpr std::array<std::string_view, kArkitChannelCount> kNames = {
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut",
};

constexpr bool endsWith(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

} // namespace

const char* emotionName(Emotion e) noexcept {
    switch (e) {
    case Emotion::Neutral:   return "neutral";
    case Emotion::Happy:     return "happy";
    case Emotion::Angry:     return "angry";
    case Emotion::Sad:       return "sad";
    case Emotion::Surprised: return "surprised";
    }
    return "unknown";
}

const char* presetName(AfrPreset p) noexcept {
    return p == AfrPreset::Balanced ? "balanced" : "tiny";
}

std::string_view arkitChannelName(ArkitChannel c) noexcept {
    const uint32_t i = idx(c);
    return i < kArkitChannelCount ? kNames[i] : std::string_view{};
}

std::span<const std::string_view> arkitChannelNames() noexcept { return kNames; }

std::optional<ArkitChannel> findArkitChannel(std::string_view name) noexcept {
    for (uint32_t i = 0; i < kArkitChannelCount; ++i) {
        if (kNames[i] == name) {
            return static_cast<ArkitChannel>(i);
        }
    }
    return std::nullopt;
}

ArkitChannel arkitMirror(ArkitChannel c) noexcept {
    const std::string_view n = arkitChannelName(c);
    // Swap the "Left" / "Right" suffix; eye look In/Out keep their meaning (towards the nose).
    char buf[32] = {};
    std::string_view other;
    if (endsWith(n, "Left")) {
        const size_t stem = n.size() - 4u;
        n.copy(buf, stem);
        std::string_view("Right").copy(buf + stem, 5u);
        other = std::string_view(buf, stem + 5u);
    } else if (endsWith(n, "Right")) {
        const size_t stem = n.size() - 5u;
        n.copy(buf, stem);
        std::string_view("Left").copy(buf + stem, 4u);
        other = std::string_view(buf, stem + 4u);
    } else {
        return c;
    }
    if (auto m = findArkitChannel(other)) {
        return *m;
    }
    return c;
}

ArkitRegion arkitRegion(ArkitChannel c) noexcept {
    const uint32_t i = idx(c);
    if (i <= idx(ArkitChannel::EyeWideRight)) return ArkitRegion::Eyes;
    if (i <= idx(ArkitChannel::JawOpen)) return ArkitRegion::Jaw;
    if (i <= idx(ArkitChannel::MouthUpperUpRight)) return ArkitRegion::Mouth;
    if (i <= idx(ArkitChannel::BrowOuterUpRight)) return ArkitRegion::Brows;
    if (i <= idx(ArkitChannel::CheekSquintRight)) return ArkitRegion::Cheeks;
    if (i <= idx(ArkitChannel::NoseSneerRight)) return ArkitRegion::Nose;
    return ArkitRegion::Tongue;
}

bool isArticulationChannel(ArkitChannel c) noexcept {
    switch (c) {
    case ArkitChannel::MouthSmileLeft:
    case ArkitChannel::MouthSmileRight:
    case ArkitChannel::MouthFrownLeft:
    case ArkitChannel::MouthFrownRight:
    case ArkitChannel::MouthDimpleLeft:
    case ArkitChannel::MouthDimpleRight:
        return false;
    case ArkitChannel::CheekPuff:
    case ArkitChannel::TongueOut:
        return true;
    default:
        break;
    }
    const ArkitRegion r = arkitRegion(c);
    return r == ArkitRegion::Jaw || r == ArkitRegion::Mouth;
}

} // namespace cynafr
