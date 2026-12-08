// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/synth.hpp"

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/frontend.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace cynafr {

namespace {

using C = ArkitChannel;

constexpr double kVisemeAnticipationS = 0.030; // mouth leads the sound
constexpr double kVisemeHalfFadeS = 0.040;
constexpr double kAcousticHalfFadeS = 0.015;
constexpr double kVoiceHalfFadeS = 0.015;

double smoothstep01(double x) noexcept {
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

// Smooth plateau of a segment [s, e) with cross-fades of half width h around both edges.
double bump(double t, double s, double e, double h) noexcept {
    return smoothstep01((t - s + h) / (2.0 * h)) * (1.0 - smoothstep01((t - e + h) / (2.0 * h)));
}

struct Timeline {
    std::vector<double> start;
    std::vector<double> end;
};

Timeline makeTimeline(const SynthUtterance& u) {
    Timeline tl;
    double t = 0.0;
    tl.start.reserve(u.segments.size());
    tl.end.reserve(u.segments.size());
    for (const auto& s : u.segments) {
        tl.start.push_back(t);
        t += std::max(0.0f, s.durationS);
        tl.end.push_back(t);
    }
    return tl;
}

// Index of the segment containing t (clamped).
size_t findSegment(const Timeline& tl, double t) noexcept {
    if (tl.start.empty()) {
        return 0;
    }
    auto it = std::upper_bound(tl.start.begin(), tl.start.end(), t);
    if (it == tl.start.begin()) {
        return 0;
    }
    return static_cast<size_t>(std::distance(tl.start.begin(), it) - 1);
}

float emotionWeighted(const EmotionVector& e, const std::array<float, kEmotionCount>& values) noexcept {
    float sum = 0.0f, acc = 0.0f;
    for (uint32_t k = 0; k < kEmotionCount; ++k) {
        const float w = std::max(0.0f, e[k]);
        sum += w;
        acc += w * values[k];
    }
    return sum > 1e-6f ? acc / sum : values[0];
}

// ---- acoustic description -------------------------------------------------------------------
struct Acoustic {
    float f1 = 500.0f, f2 = 1500.0f, f3 = 2500.0f;
    float b1 = 80.0f, b2 = 110.0f, b3 = 150.0f;
    float voice = 0.0f;      // glottal source gain
    float noise = 0.0f;      // frication / burst gain
    float noiseHz = 3000.0f; // band-pass centre
    float noiseBw = 3000.0f;
    float nasal = 0.0f;      // 0 oral .. 1 nasal murmur (closed lips, sound through the nose)
};

Acoustic vowel(float f1, float f2, float f3) noexcept {
    Acoustic a;
    a.f1 = f1;
    a.f2 = f2;
    a.f3 = f3;
    a.b1 = 70.0f;
    a.b2 = 100.0f;
    a.b3 = 140.0f;
    a.voice = 1.0f;
    return a;
}

Acoustic acousticAt(Phoneme p, double frac) noexcept {
    Acoustic a;
    switch (p) {
    case Phoneme::Silence: break;
    case Phoneme::A: a = vowel(730.0f, 1090.0f, 2440.0f); break;
    case Phoneme::E: a = vowel(530.0f, 1840.0f, 2480.0f); break;
    case Phoneme::I: a = vowel(280.0f, 2250.0f, 2950.0f); break;
    case Phoneme::O: a = vowel(570.0f, 840.0f, 2410.0f); break;
    case Phoneme::U: a = vowel(310.0f, 870.0f, 2240.0f); break;
    case Phoneme::M: // nasal murmur: strong low resonance, damped and low-passed upper spectrum
        a = vowel(250.0f, 1100.0f, 2300.0f);
        a.b1 = 60.0f;
        a.b2 = 500.0f;
        a.b3 = 700.0f;
        a.voice = 0.45f;
        a.nasal = 1.0f;
        break;
    case Phoneme::B:
        if (frac < 0.70) {        // voiced closure (voice bar)
            a = vowel(200.0f, 1000.0f, 2200.0f);
            a.b2 = 400.0f;
            a.b3 = 500.0f;
            a.voice = 0.10f;
            a.nasal = 1.0f;
        } else if (frac < 0.85) { // weak voiced burst
            a = vowel(350.0f, 1200.0f, 2400.0f);
            a.voice = 0.30f;
            a.noise = 0.45f;
            a.noiseHz = 1500.0f;
            a.noiseBw = 3000.0f;
        } else {
            a = vowel(450.0f, 1300.0f, 2450.0f);
            a.voice = 0.55f;
        }
        break;
    case Phoneme::P:
        if (frac < 0.65) {        // silent closure
        } else if (frac < 0.80) { // burst
            a.noise = 1.0f;
            a.noiseHz = 1800.0f;
            a.noiseBw = 3500.0f;
        } else {                  // aspiration
            a.noise = 0.35f;
            a.noiseHz = 2500.0f;
            a.noiseBw = 3000.0f;
        }
        break;
    case Phoneme::F:
        a.noise = 0.35f;
        a.noiseHz = 4500.0f;
        a.noiseBw = 5000.0f;
        break;
    case Phoneme::V:
        a = vowel(250.0f, 1200.0f, 2300.0f);
        a.voice = 0.40f;
        a.noise = 0.25f;
        a.noiseHz = 4500.0f;
        a.noiseBw = 5000.0f;
        break;
    case Phoneme::S:
        a.noise = 1.2f;
        a.noiseHz = 6000.0f;
        a.noiseBw = 2500.0f;
        break;
    case Phoneme::SH:
        a.noise = 1.1f;
        a.noiseHz = 2800.0f;
        a.noiseBw = 1600.0f;
        break;
    case Phoneme::Count: break;
    }
    return a;
}

void accumulate(Acoustic& dst, const Acoustic& a, float w) noexcept {
    dst.f1 += w * a.f1;
    dst.f2 += w * a.f2;
    dst.f3 += w * a.f3;
    dst.b1 += w * a.b1;
    dst.b2 += w * a.b2;
    dst.b3 += w * a.b3;
    dst.voice += w * a.voice;
    dst.noise += w * a.noise;
    dst.noiseHz += w * a.noiseHz;
    dst.noiseBw += w * a.noiseBw;
    dst.nasal += w * a.nasal;
}

// ---- filters --------------------------------------------------------------------------------
struct Resonator { // Klatt resonator, unity DC gain
    float a = 1.0f, b = 0.0f, c = 0.0f, y1 = 0.0f, y2 = 0.0f;
    void set(float f, float bw, float fs) noexcept {
        const double cc = -std::exp(-2.0 * std::numbers::pi * bw / fs);
        const double bb = 2.0 * std::exp(-std::numbers::pi * bw / fs) * std::cos(2.0 * std::numbers::pi * f / fs);
        c = static_cast<float>(cc);
        b = static_cast<float>(bb);
        a = static_cast<float>(1.0 - bb - cc);
    }
    float run(float x) noexcept {
        const float y = a * x + b * y1 + c * y2;
        y2 = y1;
        y1 = y;
        return y;
    }
};

struct BandPass { // constant 0 dB peak gain biquad
    float b0 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float x1 = 0.0f, x2 = 0.0f, y1 = 0.0f, y2 = 0.0f;
    void set(float f0, float bw, float fs) noexcept {
        const double w0 = 2.0 * std::numbers::pi * f0 / fs;
        const double q = std::max(0.3, static_cast<double>(f0) / std::max(1.0f, bw));
        const double alpha = std::sin(w0) / (2.0 * q);
        const double a0 = 1.0 + alpha;
        b0 = static_cast<float>(alpha / a0);
        b2 = static_cast<float>(-alpha / a0);
        a1 = static_cast<float>(-2.0 * std::cos(w0) / a0);
        a2 = static_cast<float>((1.0 - alpha) / a0);
    }
    float run(float x) noexcept {
        const float y = b0 * x + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = y;
        return y;
    }
};

float rosenberg(double phase) noexcept {
    constexpr double tp = 0.40, tn = 0.16;
    if (phase < tp) {
        return static_cast<float>(0.5 * (1.0 - std::cos(std::numbers::pi * phase / tp)));
    }
    if (phase < tp + tn) {
        return static_cast<float>(std::cos(std::numbers::pi * (phase - tp) / (2.0 * tn)));
    }
    return 0.0f;
}

void addViseme(ArkitWeights& w, C c, float v) noexcept { w[idx(c)] += v; }
void addPair(ArkitWeights& w, C l, C r, float v) noexcept {
    w[idx(l)] += v;
    w[idx(r)] += v;
}

} // namespace

const char* phonemeName(Phoneme p) noexcept {
    switch (p) {
    case Phoneme::Silence: return "SIL";
    case Phoneme::A: return "A";
    case Phoneme::E: return "E";
    case Phoneme::I: return "I";
    case Phoneme::O: return "O";
    case Phoneme::U: return "U";
    case Phoneme::M: return "M";
    case Phoneme::B: return "B";
    case Phoneme::P: return "P";
    case Phoneme::F: return "F";
    case Phoneme::V: return "V";
    case Phoneme::S: return "S";
    case Phoneme::SH: return "SH";
    case Phoneme::Count: break;
    }
    return "?";
}

bool isVowel(Phoneme p) noexcept {
    return p == Phoneme::A || p == Phoneme::E || p == Phoneme::I || p == Phoneme::O || p == Phoneme::U;
}

ArkitWeights phonemeViseme(Phoneme p) noexcept {
    ArkitWeights w{};
    switch (p) {
    case Phoneme::Silence: break;
    case Phoneme::A:
        addViseme(w, C::JawOpen, 0.70f);
        addPair(w, C::MouthLowerDownLeft, C::MouthLowerDownRight, 0.35f);
        addPair(w, C::MouthUpperUpLeft, C::MouthUpperUpRight, 0.15f);
        addPair(w, C::MouthStretchLeft, C::MouthStretchRight, 0.10f);
        break;
    case Phoneme::E:
        addViseme(w, C::JawOpen, 0.40f);
        addPair(w, C::MouthStretchLeft, C::MouthStretchRight, 0.45f);
        addPair(w, C::MouthLowerDownLeft, C::MouthLowerDownRight, 0.25f);
        addPair(w, C::MouthUpperUpLeft, C::MouthUpperUpRight, 0.20f);
        break;
    case Phoneme::I:
        addViseme(w, C::JawOpen, 0.15f);
        addPair(w, C::MouthStretchLeft, C::MouthStretchRight, 0.65f);
        addPair(w, C::MouthUpperUpLeft, C::MouthUpperUpRight, 0.15f);
        break;
    case Phoneme::O:
        addViseme(w, C::JawOpen, 0.45f);
        addViseme(w, C::MouthFunnel, 0.65f);
        addViseme(w, C::MouthPucker, 0.35f);
        break;
    case Phoneme::U:
        addViseme(w, C::JawOpen, 0.12f);
        addViseme(w, C::MouthPucker, 0.80f);
        addViseme(w, C::MouthFunnel, 0.40f);
        break;
    case Phoneme::M:
        addViseme(w, C::MouthClose, 0.75f);
        addViseme(w, C::JawOpen, 0.10f);
        addPair(w, C::MouthPressLeft, C::MouthPressRight, 0.35f);
        addViseme(w, C::MouthRollLower, 0.15f);
        break;
    case Phoneme::B:
        addViseme(w, C::MouthClose, 0.70f);
        addViseme(w, C::JawOpen, 0.12f);
        addPair(w, C::MouthPressLeft, C::MouthPressRight, 0.25f);
        break;
    case Phoneme::P:
        addViseme(w, C::MouthClose, 0.70f);
        addViseme(w, C::JawOpen, 0.12f);
        addPair(w, C::MouthPressLeft, C::MouthPressRight, 0.45f);
        addViseme(w, C::CheekPuff, 0.10f);
        break;
    case Phoneme::F:
        addViseme(w, C::MouthRollLower, 0.55f);
        addPair(w, C::MouthUpperUpLeft, C::MouthUpperUpRight, 0.30f);
        addViseme(w, C::JawOpen, 0.10f);
        break;
    case Phoneme::V:
        addViseme(w, C::MouthRollLower, 0.50f);
        addPair(w, C::MouthUpperUpLeft, C::MouthUpperUpRight, 0.25f);
        addViseme(w, C::JawOpen, 0.12f);
        break;
    case Phoneme::S:
        addViseme(w, C::JawOpen, 0.08f);
        addPair(w, C::MouthStretchLeft, C::MouthStretchRight, 0.40f);
        addPair(w, C::MouthUpperUpLeft, C::MouthUpperUpRight, 0.10f);
        addPair(w, C::MouthLowerDownLeft, C::MouthLowerDownRight, 0.10f);
        break;
    case Phoneme::SH:
        addViseme(w, C::JawOpen, 0.12f);
        addViseme(w, C::MouthFunnel, 0.50f);
        addViseme(w, C::MouthPucker, 0.25f);
        addPair(w, C::MouthUpperUpLeft, C::MouthUpperUpRight, 0.15f);
        break;
    case Phoneme::Count: break;
    }
    return w;
}

ArkitWeights emotionExpression(const EmotionVector& e) noexcept {
    ArkitWeights w{};
    const float happy = std::max(0.0f, e[1]), angry = std::max(0.0f, e[2]);
    const float sad = std::max(0.0f, e[3]), surprised = std::max(0.0f, e[4]);
    addPair(w, C::MouthSmileLeft, C::MouthSmileRight, 0.60f * happy);
    addPair(w, C::CheekSquintLeft, C::CheekSquintRight, 0.35f * happy);
    addPair(w, C::EyeSquintLeft, C::EyeSquintRight, 0.20f * happy + 0.30f * angry);
    addPair(w, C::MouthDimpleLeft, C::MouthDimpleRight, 0.15f * happy);
    addPair(w, C::BrowDownLeft, C::BrowDownRight, 0.70f * angry);
    addPair(w, C::NoseSneerLeft, C::NoseSneerRight, 0.35f * angry);
    addPair(w, C::MouthFrownLeft, C::MouthFrownRight, 0.20f * angry + 0.50f * sad);
    addViseme(w, C::BrowInnerUp, 0.65f * sad + 0.55f * surprised);
    addPair(w, C::EyeLookDownLeft, C::EyeLookDownRight, 0.20f * sad);
    addPair(w, C::BrowOuterUpLeft, C::BrowOuterUpRight, 0.60f * surprised);
    addPair(w, C::EyeWideLeft, C::EyeWideRight, 0.55f * surprised);
    for (float& v : w) {
        v = std::clamp(v, 0.0f, 1.0f);
    }
    return w;
}

double utteranceDuration(const SynthUtterance& u) noexcept {
    double t = 0.0;
    for (const auto& s : u.segments) {
        t += std::max(0.0f, s.durationS);
    }
    return t;
}

namespace {

void groundTruthImpl(const SynthUtterance& u, const Timeline& tl, const ArkitWeights& expr, float jawScale,
                     double t, std::span<float> out) noexcept {
    std::fill(out.begin(), out.begin() + kNetworkOutputDim, 0.0f);
    if (u.segments.empty()) {
        return;
    }
    const double tv = t + kVisemeAnticipationS;
    const size_t iv = findSegment(tl, tv);
    const size_t lo = iv >= 2 ? iv - 2 : 0;
    const size_t hi = std::min(u.segments.size() - 1, iv + 2);
    ArkitWeights art{};
    for (size_t j = lo; j <= hi; ++j) {
        const double w = bump(tv, tl.start[j], tl.end[j], kVisemeHalfFadeS);
        if (w <= 0.0) {
            continue;
        }
        const ArkitWeights v = phonemeViseme(u.segments[j].phoneme);
        for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
            art[c] += static_cast<float>(w) * v[c];
        }
    }
    art[idx(C::JawOpen)] *= jawScale;
    for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
        out[c] = std::clamp(art[c] + expr[c], 0.0f, 1.0f);
    }
    // Voice activity follows the sound (no anticipation).
    const size_t ia = findSegment(tl, t);
    const size_t alo = ia >= 1 ? ia - 1 : 0;
    const size_t ahi = std::min(u.segments.size() - 1, ia + 1);
    double vad = 0.0;
    for (size_t j = alo; j <= ahi; ++j) {
        if (u.segments[j].phoneme != Phoneme::Silence) {
            vad += bump(t, tl.start[j], tl.end[j], kVoiceHalfFadeS);
        }
    }
    out[kVoiceActivityOutput] = static_cast<float>(std::clamp(vad, 0.0, 1.0));
}

float jawScaleOf(const EmotionVector& e) noexcept {
    return emotionWeighted(e, {1.0f, 1.0f, 1.1f, 0.8f, 1.15f});
}

} // namespace

void groundTruthAt(const SynthUtterance& u, double t, std::span<float> out) noexcept {
    if (out.size() < kNetworkOutputDim) {
        return;
    }
    const Timeline tl = makeTimeline(u);
    groundTruthImpl(u, tl, emotionExpression(u.emotion), jawScaleOf(u.emotion), t, out);
}

Result<SynthOutput> synthesize(const SynthUtterance& u, uint32_t sampleRate) {
    if (sampleRate < 8000u || sampleRate > 96000u) {
        return Status::error(StatusCode::InvalidArgument, "synthesize: sampleRate must be in [8000, 96000]");
    }
    if (u.segments.empty()) {
        return Status::error(StatusCode::InvalidArgument, "synthesize: empty utterance");
    }
    const Timeline tl = makeTimeline(u);
    const double duration = tl.end.back();
    const float fs = static_cast<float>(sampleRate);
    const size_t n = static_cast<size_t>(std::llround(duration * sampleRate));

    SynthOutput outp;
    outp.sampleRate = sampleRate;
    outp.audio.assign(n, 0.0f);

    const EmotionVector& e = u.emotion;
    const float pitchMul = emotionWeighted(e, {1.0f, 1.12f, 1.06f, 0.90f, 1.18f});
    const float gainDb = emotionWeighted(e, {0.0f, 1.5f, 5.0f, -5.0f, 2.0f});
    const float breathMul = emotionWeighted(e, {1.0f, 1.0f, 0.6f, 1.8f, 1.2f});
    const float riseAmount = emotionWeighted(e, {-0.08f, 0.0f, -0.04f, -0.15f, 0.25f});
    const float waveAmount = emotionWeighted(e, {0.03f, 0.09f, 0.05f, 0.02f, 0.05f});

    cynnl::Rng rng(u.seed * 0x9E3779B97F4A7C15ull + 17u);
    const SynthVoice& v = u.voice;
    const float nyq = 0.45f * fs;
    Resonator r1, r2, r3;
    BandPass fric, asp;
    asp.set(std::min(2500.0f, nyq), 3000.0f, fs);
    double phase = 0.0;
    float gPrev = 0.0f;
    float jitterState = 0.0f;
    float nasalLp1 = 0.0f, nasalLp2 = 0.0f;
    const float nasalA = 1.0f - std::exp(-2.0f * std::numbers::pi_v<float> * 400.0f / fs);
    Acoustic cur;
    double speechSq = 0.0;
    size_t speechCount = 0;

    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / sampleRate;
        if ((i & 15u) == 0u) {
            // Blend the acoustic targets of the neighbouring segments.
            const size_t si = findSegment(tl, t);
            const size_t lo = si >= 1 ? si - 1 : 0;
            const size_t hi = std::min(u.segments.size() - 1, si + 1);
            Acoustic acc;
            acc.f1 = acc.f2 = acc.f3 = acc.b1 = acc.b2 = acc.b3 = acc.noiseHz = acc.noiseBw = acc.nasal = 0.0f;
            float wsum = 0.0f;
            for (size_t j = lo; j <= hi; ++j) {
                const float w = static_cast<float>(bump(t, tl.start[j], tl.end[j], kAcousticHalfFadeS));
                if (w <= 0.0f) {
                    continue;
                }
                const double len = std::max(1e-6, tl.end[j] - tl.start[j]);
                const double frac = std::clamp((t - tl.start[j]) / len, 0.0, 1.0);
                accumulate(acc, acousticAt(u.segments[j].phoneme, frac), w);
                wsum += w;
            }
            if (wsum > 1e-6f) {
                const float inv = 1.0f / wsum;
                acc.f1 *= inv;
                acc.f2 *= inv;
                acc.f3 *= inv;
                acc.b1 *= inv;
                acc.b2 *= inv;
                acc.b3 *= inv;
                acc.noiseHz *= inv;
                acc.noiseBw *= inv;
                acc.nasal *= inv;
                acc.voice *= std::min(1.0f, wsum);
                acc.noise *= std::min(1.0f, wsum);
            } else {
                acc = Acoustic{};
            }
            cur = acc;
            const float fsc = v.formantScale;
            r1.set(std::min(cur.f1 * fsc, nyq), cur.b1, fs);
            r2.set(std::min(cur.f2 * fsc, nyq), cur.b2, fs);
            r3.set(std::min(cur.f3 * fsc, nyq), cur.b3, fs);
            fric.set(std::min(cur.noiseHz * (0.5f + 0.5f * fsc), nyq), cur.noiseBw, fs);
            jitterState = 0.9f * jitterState + 0.1f * rng.nextUniform(-1.0f, 1.0f);
        }
        // Pitch contour: declination / emotion rise, slow waves, vibrato, jitter.
        const double rel = duration > 0.0 ? t / duration : 0.0;
        double f0 = v.pitchHz * pitchMul * (1.0 + riseAmount * rel) *
                    (1.0 + waveAmount * std::sin(2.0 * std::numbers::pi * 1.1 * t + 0.7 * static_cast<double>(u.seed % 7u))) *
                    (1.0 + v.vibratoDepth * std::sin(2.0 * std::numbers::pi * v.vibratoHz * t)) *
                    (1.0 + v.jitter * 3.0 * jitterState);
        f0 = std::clamp(f0, 50.0, 600.0);
        phase += f0 / sampleRate;
        phase -= std::floor(phase);
        const float g = rosenberg(phase);
        const float src = (g - gPrev) * static_cast<float>(sampleRate / (10.0 * f0));
        gPrev = g;

        const float white = rng.nextUniform(-1.0f, 1.0f);
        const float breath = asp.run(white) * v.breathiness * breathMul * 4.0f * cur.voice;
        float voiced = r3.run(r2.run(r1.run(src * cur.voice)));
        // Nasal murmur: two one-pole low-passes at 400 Hz (-12 dB/oct above), level compensated.
        nasalLp1 += nasalA * (voiced - nasalLp1);
        nasalLp2 += nasalA * (nasalLp1 - nasalLp2);
        voiced = (1.0f - cur.nasal) * voiced + cur.nasal * 1.6f * nasalLp2;
        voiced += breath * (1.0f - 0.7f * cur.nasal);
        const float noise = fric.run(rng.nextUniform(-1.0f, 1.0f)) * cur.noise;
        const float s = voiced + noise;
        outp.audio[i] = s;
        const size_t si = findSegment(tl, t);
        if (u.segments[si].phoneme != Phoneme::Silence) {
            speechSq += static_cast<double>(s) * s;
            ++speechCount;
        }
    }

    // Loudness: RMS of the speech segments -> voice.loudnessDb (+ emotion), then the noise floor.
    const double rms = speechCount > 0 ? std::sqrt(speechSq / static_cast<double>(speechCount)) : 0.0;
    const double target = std::pow(10.0, (v.loudnessDb + gainDb) / 20.0);
    const float scale = rms > 1e-9 ? static_cast<float>(target / rms) : 0.0f;
    const float floorAmp = static_cast<float>(std::pow(10.0, v.noiseFloorDb / 20.0) * std::sqrt(3.0));
    for (float& s : outp.audio) {
        s = std::clamp(s * scale + floorAmp * rng.nextUniform(-1.0f, 1.0f), -1.0f, 1.0f);
    }

    // Ground truth on the 16 kHz analysis grid.
    const uint64_t n16 = static_cast<uint64_t>(std::llround(duration * kInternalSampleRate));
    outp.frameCount = analysisFrameCount(n16);
    outp.targets.assign(static_cast<size_t>(outp.frameCount) * kNetworkOutputDim, 0.0f);
    const ArkitWeights expr = emotionExpression(u.emotion);
    const float jaw = jawScaleOf(u.emotion);
    for (uint32_t k = 0; k < outp.frameCount; ++k) {
        groundTruthImpl(u, tl, expr, jaw, frameCenterSeconds(k),
                        std::span<float>(outp.targets.data() + static_cast<size_t>(k) * kNetworkOutputDim, kNetworkOutputDim));
    }
    return outp;
}

SynthVoice randomVoice(cynnl::Rng& rng) noexcept {
    SynthVoice v;
    const float kind = rng.nextUniform01();
    if (kind < 0.45f) {        // low voice
        v.pitchHz = rng.nextUniform(85.0f, 140.0f);
        v.formantScale = rng.nextUniform(0.92f, 1.04f);
    } else if (kind < 0.90f) { // high voice
        v.pitchHz = rng.nextUniform(165.0f, 250.0f);
        v.formantScale = rng.nextUniform(1.06f, 1.18f);
    } else {                   // child-like
        v.pitchHz = rng.nextUniform(250.0f, 320.0f);
        v.formantScale = rng.nextUniform(1.15f, 1.25f);
    }
    v.jitter = rng.nextUniform(0.003f, 0.015f);
    v.vibratoHz = rng.nextUniform(4.0f, 6.5f);
    v.vibratoDepth = rng.nextUniform(0.0f, 0.02f);
    v.breathiness = rng.nextUniform(0.01f, 0.08f);
    v.loudnessDb = rng.nextUniform(-28.0f, -14.0f);
    v.noiseFloorDb = rng.nextUniform(-85.0f, -65.0f);
    return v;
}

SynthUtterance randomUtterance(cynnl::Rng& rng, float durationS, const EmotionVector& emotion) {
    static constexpr Phoneme kVowels[] = {Phoneme::A, Phoneme::E, Phoneme::I, Phoneme::O, Phoneme::U};
    static constexpr Phoneme kOnsets[] = {Phoneme::M, Phoneme::B, Phoneme::P, Phoneme::F,
                                          Phoneme::V, Phoneme::S, Phoneme::SH};
    static constexpr Phoneme kCodas[] = {Phoneme::M, Phoneme::S, Phoneme::F, Phoneme::P};
    auto consonantDuration = [&](Phoneme p) {
        switch (p) {
        case Phoneme::M: return rng.nextUniform(0.07f, 0.12f);
        case Phoneme::B: return rng.nextUniform(0.06f, 0.10f);
        case Phoneme::P: return rng.nextUniform(0.07f, 0.11f);
        case Phoneme::S:
        case Phoneme::SH: return rng.nextUniform(0.09f, 0.15f);
        default: return rng.nextUniform(0.08f, 0.13f);
        }
    };
    SynthUtterance u;
    u.emotion = emotion;
    u.voice = randomVoice(rng);
    u.seed = rng.nextU64();
    float t = rng.nextUniform(0.15f, 0.35f);
    u.segments.push_back({Phoneme::Silence, t});
    const float end = std::max(0.6f, durationS - 0.3f);
    while (t < end) {
        const uint32_t syllables = 1u + rng.nextU32() % 3u;
        for (uint32_t s = 0; s < syllables; ++s) {
            if (rng.nextUniform01() < 0.75f) {
                const Phoneme c = kOnsets[rng.nextU32() % std::size(kOnsets)];
                const float d = consonantDuration(c);
                u.segments.push_back({c, d});
                t += d;
            }
            const Phoneme vw = kVowels[rng.nextU32() % std::size(kVowels)];
            const float d = rng.nextUniform01() < 0.15f ? rng.nextUniform(0.25f, 0.35f) : rng.nextUniform(0.10f, 0.24f);
            u.segments.push_back({vw, d});
            t += d;
        }
        if (rng.nextUniform01() < 0.25f) {
            const Phoneme c = kCodas[rng.nextU32() % std::size(kCodas)];
            const float d = consonantDuration(c);
            u.segments.push_back({c, d});
            t += d;
        }
        if (rng.nextUniform01() < 0.6f) {
            const float d = rng.nextUniform(0.12f, 0.40f);
            u.segments.push_back({Phoneme::Silence, d});
            t += d;
        }
    }
    u.segments.push_back({Phoneme::Silence, rng.nextUniform(0.25f, 0.40f)});
    return u;
}

} // namespace cynafr
