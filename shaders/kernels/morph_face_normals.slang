// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// VkFacialMorph pass 2 (MorphNormalMode::Recompute): area-weighted normal of every deformed triangle.

import cynnl_common;
import cynafr_common;

[[vk::binding(0, 0)]] StructuredBuffer<float> gPositions;      // [V][3] (pass 1 output)
[[vk::binding(1, 0)]] StructuredBuffer<uint> gIndices;         // [F][3]
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gFaceNormals;  // [F][3]

struct PushConstants {
    uint triangleCount;
    uint reserved0;
    uint reserved1;
    uint reserved2;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void morphFaceNormalsMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint t = cynnlLinearThreadIndex(groupId, localId, 256u);
    if (t >= pc.triangleCount) {
        return;
    }
    float3 a = cynafrLoad3(gPositions, gIndices[t * 3u] * 3u);
    float3 b = cynafrLoad3(gPositions, gIndices[t * 3u + 1u] * 3u);
    float3 c = cynafrLoad3(gPositions, gIndices[t * 3u + 2u] * 3u);
    cynafrStore3(gFaceNormals, t * 3u, cross(b - a, c - a));
}
