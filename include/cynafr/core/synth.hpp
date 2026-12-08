// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Built-in formant speech synthesiser (clean-room, MIT) with exact ARKit ground truth: no
// external dataset is needed to train or validate CyNAFR.
//
//   Source : Rosenberg glottal pulse (derivative = lip radiation), jitter, vibrato, declination,
//            breathiness, emotion-dependent pitch contour and loudness.
//   Filter : cascade of three Klatt-style resonators (F1/F2/F3 + bandwidths) for vowels / nasals,
//            band-pass noise for fricatives (S, SH, F, V) and plosive bursts (P, B).
//   Truth  : per-phoneme viseme targets blended with anticipatory co-articulation (the mouth starts
//            moving ~30 ms before the acoustic boundary) + an emotion expression layer, sampled at
//            the centre of every 60 Hz analysis frame. Output 53 = voice activity.

#pragma once

#include "cynafr/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynafr {

enum class Phoneme : uint8_t { Silence = 0, A, E, I, O, U, M, B, P, F, V, S, SH, Count };
inline constexpr uint32_t kPhonemeCount = static_cast<uint32_t>(Phoneme::Count);

[[nodiscard]] const char* phonemeName(Phoneme p) noexcept;
[[nodiscard]] bool isVowel(Phoneme p) noexcept;

struct PhonemeSegment {
    Phoneme phoneme = Phoneme::Silence;
    float durationS = 0.1f;
};

struct SynthVoice {
    float pitchHz = 120.0f;       // mean F0
    float formantScale = 1.0f;    // vocal-tract length factor (>1: shorter tract, higher formants)
    float jitter = 0.008f;        // relative random F0 perturbation
    float vibratoHz = 5.0f;
    float vibratoDepth = 0.01f;
    float breathiness = 0.03f;
    float loudnessDb = -20.0f;    // RMS of the voiced segments (dBFS)
    float noiseFloorDb = -75.0f;  // white background noise (dBFS RMS)
};

struct SynthUtterance {
    std::vector<PhonemeSegment> segments;
    EmotionVector emotion = emotionOneHot(Emotion::Neutral);
    SynthVoice voice{};
    uint64_t seed = 1;
};

struct SynthOutput {
    uint32_t sampleRate = kInternalSampleRate;
    std::vector<float> audio;     // mono
    uint32_t frameCount = 0;      // 60 Hz analysis frames of the 16 kHz version of the audio
    std::vector<float> targets;   // frameCount * kNetworkOutputDim (52 ARKit + voice activity)
};

// Viseme (articulation) target of a phoneme, and the expression layer of an emotion vector.
[[nodiscard]] ArkitWeights phonemeViseme(Phoneme p) noexcept;
[[nodiscard]] ArkitWeights emotionExpression(const EmotionVector& e) noexcept;

[[nodiscard]] double utteranceDuration(const SynthUtterance& u) noexcept;
// Ground truth at time t (seconds): out = kNetworkOutputDim floats.
void groundTruthAt(const SynthUtterance& u, double t, std::span<float> out) noexcept;

// Renders the utterance at `sampleRate` (8 kHz .. 96 kHz). Targets are computed for the frames of
// the 16 kHz analysis grid (frameCenterSeconds), whatever the render rate.
Result<SynthOutput> synthesize(const SynthUtterance& u, uint32_t sampleRate = kInternalSampleRate);

// Random speaker and random phoneme sequence ([C]V syllables, words separated by pauses, leading
// and trailing silence) of about durationS seconds.
[[nodiscard]] SynthVoice randomVoice(cynnl::Rng& rng) noexcept;
[[nodiscard]] SynthUtterance randomUtterance(cynnl::Rng& rng, float durationS, const EmotionVector& emotion);

} // namespace cynafr
