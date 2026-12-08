// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// GPU training, step 2 (between CyNNL 0.4.0 recordTrainForward and recordTrainBackward):
// exact gradient of the L1 + velocity loss of cynafr::l1VelocityLoss, one thread per output value.
//
//   L = l1Scale * sum |p - g| + velScale * sum_{t >= 1} r_t^2,  r_t = (p_t - p_{t-1}) - (g_t - g_{t-1})
//   dL/dp_t = l1Scale * sign(p_t - g_t) + 2 velScale (r_t - r_{t+1})      (r_0 = r_T = 0)
//
// l1Scale = l1Weight / (W T D), velScale = velocityWeight / (W (T - 1) D). The loss itself is
// reduced per workgroup and added to gLossBits[lossSlot] (float bits, cleared by the host).

import cynnl_common;
import cynafr_common;

[[vk::binding(0, 0)]] StructuredBuffer<float> gOutputs;       // [W*T][D] network outputs (sigmoid)
[[vk::binding(1, 0)]] StructuredBuffer<float> gTargets;       // [W*T][D] encoded targets
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gDLdOutput;   // [W*T][D]
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gLossBits;     // [steps]

struct PushConstants {
    uint windowCount;
    uint windowLength;
    uint dim;
    uint lossSlot;
    float l1Scale;
    float velScale;
    uint reserved0;
    uint reserved1;
};
[[vk::push_constant]] PushConstants pc;

groupshared float sLoss[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void velocityLossGradMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(groupId, localId, 256u);
    uint total = pc.windowCount * pc.windowLength * pc.dim;
    float loss = 0.0;
    if (i < total) {
        uint row = i / pc.dim;
        uint t = row % pc.windowLength;
        float p = gOutputs[i];
        float g = gTargets[i];
        float d = p - g;
        float grad = pc.l1Scale * sign(d);
        loss = pc.l1Scale * abs(d);
        if (t > 0u) {
            float r = (p - gOutputs[i - pc.dim]) - (g - gTargets[i - pc.dim]);
            grad += 2.0 * pc.velScale * r;
            loss += pc.velScale * r * r;
        }
        if (t + 1u < pc.windowLength) {
            float rn = (gOutputs[i + pc.dim] - p) - (gTargets[i + pc.dim] - g);
            grad -= 2.0 * pc.velScale * rn;
        }
        gDLdOutput[i] = grad;
    }

    sLoss[localId.x] = loss;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (localId.x < stride) {
            sLoss[localId.x] += sLoss[localId.x + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (localId.x == 0u) {
        cynnlAtomicAddFloat(gLossBits, pc.lossSlot, sLoss[0]);
    }
}
