// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// The 52 ARKit-compatible blendshape channels, in the canonical ARFaceAnchor order used by
// most DCC exporters (eyes L/R, jaw, mouth, brows, cheeks, nose, tongue). Names are the exact
// ARKit identifiers, so a host can map them to its own morph target names.

#pragma once

#include "cynafr/core/types.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace cynafr {

enum class ArkitChannel : uint8_t {
    EyeBlinkLeft = 0, EyeLookDownLeft, EyeLookInLeft, EyeLookOutLeft, EyeLookUpLeft, EyeSquintLeft, EyeWideLeft,
    EyeBlinkRight, EyeLookDownRight, EyeLookInRight, EyeLookOutRight, EyeLookUpRight, EyeSquintRight, EyeWideRight,
    JawForward, JawLeft, JawRight, JawOpen,
    MouthClose, MouthFunnel, MouthPucker, MouthLeft, MouthRight,
    MouthSmileLeft, MouthSmileRight, MouthFrownLeft, MouthFrownRight,
    MouthDimpleLeft, MouthDimpleRight, MouthStretchLeft, MouthStretchRight,
    MouthRollLower, MouthRollUpper, MouthShrugLower, MouthShrugUpper,
    MouthPressLeft, MouthPressRight, MouthLowerDownLeft, MouthLowerDownRight,
    MouthUpperUpLeft, MouthUpperUpRight,
    BrowDownLeft, BrowDownRight, BrowInnerUp, BrowOuterUpLeft, BrowOuterUpRight,
    CheekPuff, CheekSquintLeft, CheekSquintRight,
    NoseSneerLeft, NoseSneerRight,
    TongueOut,
    Count
};
static_assert(static_cast<uint32_t>(ArkitChannel::Count) == kArkitChannelCount, "52 ARKit channels");

[[nodiscard]] constexpr uint32_t idx(ArkitChannel c) noexcept { return static_cast<uint32_t>(c); }

// Exact ARKit identifier ("jawOpen", "mouthSmileLeft", ...).
[[nodiscard]] std::string_view arkitChannelName(ArkitChannel c) noexcept;
[[nodiscard]] std::span<const std::string_view> arkitChannelNames() noexcept;
[[nodiscard]] std::optional<ArkitChannel> findArkitChannel(std::string_view name) noexcept;

// Left/right counterpart (itself for centred channels).
[[nodiscard]] ArkitChannel arkitMirror(ArkitChannel c) noexcept;

// Speech articulation channels (jaw, mouth shape, cheekPuff, tongueOut): the channels the silence
// noise-gate forces to exactly 0. Expression channels (smile, frown, dimple, brows, eyes, cheek
// squint, nose sneer) are left to the emotion layer and stay active in silence.
[[nodiscard]] bool isArticulationChannel(ArkitChannel c) noexcept;

// Group of a channel, for tests and tools.
enum class ArkitRegion : uint8_t { Eyes, Jaw, Mouth, Brows, Cheeks, Nose, Tongue };
[[nodiscard]] ArkitRegion arkitRegion(ArkitChannel c) noexcept;

} // namespace cynafr
