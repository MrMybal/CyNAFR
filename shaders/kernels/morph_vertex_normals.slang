// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// VkFacialMorph pass 3 (MorphNormalMode::Recompute): every vertex gathers the face normals of its
// triangles (compressed vertex -> triangle rows, ascending triangle order) and normalises the sum.
// Gather instead of scatter: no float atomics, deterministic, identical to applyMorphCpu.

import cynnl_common;
import cynafr_common;

[[vk::binding(0, 0)]] StructuredBuffer<float> gFaceNormals;    // [F][3]
[[vk::binding(1, 0)]] StructuredBuffer<uint> gOffsets;         // [V + 1]
[[vk::binding(2, 0)]] StructuredBuffer<uint> gTriangles;       // [3F]
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gOutNormals;   // [V][3] in: fallback, out: smooth normal

struct PushConstants {
    uint vertexCount;
    uint reserved0;
    uint reserved1;
    uint reserved2;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void morphVertexNormalsMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint v = cynnlLinearThreadIndex(groupId, localId, 256u);
    if (v >= pc.vertexCount) {
        return;
    }
    float3 s = float3(0.0, 0.0, 0.0);
    uint end = gOffsets[v + 1u];
    for (uint k = gOffsets[v]; k < end; ++k) {
        s += cynafrLoad3(gFaceNormals, gTriangles[k] * 3u);
    }
    cynafrStore3(gOutNormals, v * 3u, cynafrNormalizeOr(s, cynafrLoad3(gOutNormals, v * 3u)));
}
