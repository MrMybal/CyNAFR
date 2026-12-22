// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// VkFacialMorph pass 1: one thread per vertex blends the 52 ARKit position (and normal) deltas.
// Channels with weight 0 are skipped (uniform branch: the weights are the same for the whole
// dispatch), so a typical speech frame reads only the 15..25 active channels. Same arithmetic and
// channel order as cynafr::applyMorphCpu.

import cynnl_common;
import cynafr_common;

[[vk::binding(0, 0)]] StructuredBuffer<float> gBasePositions;   // [V][3]
[[vk::binding(1, 0)]] StructuredBuffer<float> gBaseNormals;     // [V][3]
[[vk::binding(2, 0)]] StructuredBuffer<float> gPositionDeltas;  // [52][V][3]
[[vk::binding(3, 0)]] StructuredBuffer<float> gNormalDeltas;    // [52][V][3] (dummy when blendNormals == 0)
[[vk::binding(4, 0)]] StructuredBuffer<float> gWeights;         // [slots][52]
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gOutPositions;  // [V][3]
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gOutNormals;    // [V][3]

struct PushConstants {
    uint vertexCount;
    uint weightOffset;
    uint blendNormals;
    uint reserved;
};
[[vk::push_constant]] PushConstants pc;

groupshared float sWeights[CYNAFR_ARKIT_CHANNELS];

[shader("compute")]
[numthreads(256, 1, 1)]
void morphApplyMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    if (localId.x < CYNAFR_ARKIT_CHANNELS) {
        sWeights[localId.x] = cynafrCleanWeight(gWeights[pc.weightOffset + localId.x]);
    }
    GroupMemoryBarrierWithGroupSync();

    uint v = cynnlLinearThreadIndex(groupId, localId, 256u);
    if (v >= pc.vertexCount) {
        return;
    }
    float3 p = cynafrLoad3(gBasePositions, v * 3u);
    float3 bn = cynafrLoad3(gBaseNormals, v * 3u);
    float3 n = bn;
    for (uint c = 0u; c < CYNAFR_ARKIT_CHANNELS; ++c) {
        float w = sWeights[c];
        if (w == 0.0) {
            continue;
        }
        uint o = (c * pc.vertexCount + v) * 3u;
        p.x += w * gPositionDeltas[o];
        p.y += w * gPositionDeltas[o + 1u];
        p.z += w * gPositionDeltas[o + 2u];
        if (pc.blendNormals != 0u) {
            n.x += w * gNormalDeltas[o];
            n.y += w * gNormalDeltas[o + 1u];
            n.z += w * gNormalDeltas[o + 2u];
        }
    }
    cynafrStore3(gOutPositions, v * 3u, p);
    cynafrStore3(gOutNormals, v * 3u, cynafrNormalizeOr(n, bn));
}
