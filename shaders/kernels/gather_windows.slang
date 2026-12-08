// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// GPU training, step 0: gathers W windows of T consecutive frames from the GPU-resident training
// set into the batch (inputs [W*T][64], targets [W*T][53] encoded with the output margin). Same
// result as cynafr::gatherWindows on the CPU.

import cynnl_common;
import cynafr_common;

[[vk::binding(0, 0)]] StructuredBuffer<float> gSetInputs;     // [frames][64]
[[vk::binding(1, 0)]] StructuredBuffer<float> gSetTargets;    // [frames][53] (raw [0, 1])
[[vk::binding(2, 0)]] StructuredBuffer<uint> gWindowStarts;   // [steps][W]
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gBatchInputs; // [W*T][64]
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gBatchTargets;// [W*T][53]

struct PushConstants {
    uint windowCount;
    uint windowLength;
    uint windowOffset; // first entry of gWindowStarts for this step
    uint reserved;
};
[[vk::push_constant]] PushConstants pc;

static const uint kRowFloats = CYNAFR_NET_INPUT_DIM + CYNAFR_NET_OUTPUT_DIM;

[shader("compute")]
[numthreads(256, 1, 1)]
void gatherWindowsMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 256u);
    uint rows = pc.windowCount * pc.windowLength;
    if (idx >= rows * kRowFloats) {
        return;
    }
    uint row = idx / kRowFloats;
    uint k = idx - row * kRowFloats;
    uint w = row / pc.windowLength;
    uint t = row - w * pc.windowLength;
    uint frame = gWindowStarts[pc.windowOffset + w] + t;
    if (k < CYNAFR_NET_INPUT_DIM) {
        gBatchInputs[row * CYNAFR_NET_INPUT_DIM + k] = gSetInputs[frame * CYNAFR_NET_INPUT_DIM + k];
    } else {
        uint c = k - CYNAFR_NET_INPUT_DIM;
        gBatchTargets[row * CYNAFR_NET_OUTPUT_DIM + c] = cynafrEncodeTarget(gSetTargets[frame * CYNAFR_NET_OUTPUT_DIM + c]);
    }
}
