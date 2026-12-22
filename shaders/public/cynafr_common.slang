// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Constants and helpers shared by the CyNAFR compute kernels and host shaders. Mirrors
// include/cynafr/core/types.hpp (dimensions, output margin encoding).

module cynafr_common;

public static const uint CYNAFR_ARKIT_CHANNELS  = 52u;
public static const uint CYNAFR_NET_INPUT_DIM   = 64u;
public static const uint CYNAFR_NET_OUTPUT_DIM  = 53u; // 52 ARKit + voice activity
public static const float CYNAFR_OUTPUT_MARGIN  = 0.01;

// Sigmoid outputs are trained on targets encoded to [m, 1 - m] (types.hpp encodeTarget/decodeOutput).
public float cynafrEncodeTarget(float w) {
    return CYNAFR_OUTPUT_MARGIN + (1.0 - 2.0 * CYNAFR_OUTPUT_MARGIN) * w;
}
public float cynafrDecodeOutput(float y) {
    return clamp((y - CYNAFR_OUTPUT_MARGIN) / (1.0 - 2.0 * CYNAFR_OUTPUT_MARGIN), 0.0, 1.0);
}

// A NaN or infinite weight counts as 0 (it would destroy every vertex). Tests the exponent bits:
// a driver may assume that floats are finite and remove isnan / isinf.
public float cynafrCleanWeight(float w) {
    return ((asuint(w) & 0x7F800000u) == 0x7F800000u) ? 0.0 : w;
}

public float3 cynafrLoad3(StructuredBuffer<float> b, uint i) {
    return float3(b[i], b[i + 1u], b[i + 2u]);
}
public float3 cynafrLoad3(RWStructuredBuffer<float> b, uint i) {
    return float3(b[i], b[i + 1u], b[i + 2u]);
}
public void cynafrStore3(RWStructuredBuffer<float> b, uint i, float3 v) {
    b[i] = v.x;
    b[i + 1u] = v.y;
    b[i + 2u] = v.z;
}
public float3 cynafrNormalizeOr(float3 v, float3 fallback) {
    float len2 = dot(v, v);
    return (len2 > 1e-30) ? v * (1.0 / sqrt(len2)) : fallback;
}
