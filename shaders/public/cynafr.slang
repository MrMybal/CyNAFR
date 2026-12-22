// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// CyNAFR public Slang module, for host vertex / compute shaders that evaluate the 52 ARKit
// blendshapes themselves (instead of VkFacialMorph's compute pass), with the same layout:
//   positions [V][3], deltas [52][V][3] (channel-major), weights 52 floats (AfrFrame::weights).
//
//   import cynafr;
//   float3 p = cynafrMorphPosition(basePos, posDeltas, weights, 0u, vertexCount, vertexId);

module cynafr;

__exported import cynafr_common;

public float3 cynafrMorphPosition(StructuredBuffer<float> basePositions, StructuredBuffer<float> positionDeltas,
                                  StructuredBuffer<float> weights, uint weightOffset, uint vertexCount, uint v) {
    float3 p = cynafrLoad3(basePositions, v * 3u);
    for (uint c = 0u; c < CYNAFR_ARKIT_CHANNELS; ++c) {
        float w = cynafrCleanWeight(weights[weightOffset + c]);
        if (w != 0.0) {
            p += w * cynafrLoad3(positionDeltas, (c * vertexCount + v) * 3u);
        }
    }
    return p;
}

public float3 cynafrMorphNormal(StructuredBuffer<float> baseNormals, StructuredBuffer<float> normalDeltas,
                                StructuredBuffer<float> weights, uint weightOffset, uint vertexCount, uint v) {
    float3 bn = cynafrLoad3(baseNormals, v * 3u);
    float3 n = bn;
    for (uint c = 0u; c < CYNAFR_ARKIT_CHANNELS; ++c) {
        float w = cynafrCleanWeight(weights[weightOffset + c]);
        if (w != 0.0) {
            n += w * cynafrLoad3(normalDeltas, (c * vertexCount + v) * 3u);
        }
    }
    return cynafrNormalizeOr(n, bn);
}
