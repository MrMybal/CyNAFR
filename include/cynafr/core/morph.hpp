// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// Blendshape (morph target) evaluation on the CPU: the reference of cynafr::vk::VkFacialMorph and a
// fallback for engines without a GPU path.
//
//   position(v) = basePosition(v) + sum_c w[c] * positionDelta[c](v)          (52 ARKit channels)
//   normal(v)   = normalize(baseNormal(v) + sum_c w[c] * normalDelta[c](v))     (BlendDeltas)
//               = normalize(sum of the area-weighted normals of the triangles of v)  (Recompute)
//
// Layout (structure of arrays, the GPU layout): positions [V][3]; deltas [52][V][3] (channel-major,
// so a channel with weight 0 is skipped without touching its memory); triangles [F][3].

#pragma once

#include "cynafr/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynafr {

enum class MorphNormalMode : uint32_t {
    BlendDeltas = 0, // blend the normal deltas of the rig, then normalise (cheap, DCC-exact)
    Recompute = 1,   // recompute smooth normals from the deformed triangles (no normal deltas needed)
};

struct MorphMesh {
    uint32_t vertexCount = 0;
    std::vector<float> basePositions;  // [V][3]
    std::vector<float> baseNormals;    // [V][3]
    std::vector<float> positionDeltas; // [52][V][3]
    std::vector<float> normalDeltas;   // [52][V][3], empty: BlendDeltas falls back to base normals
    std::vector<uint32_t> indices;     // [F][3] triangles, required by MorphNormalMode::Recompute
};

[[nodiscard]] Status validateMorphMesh(const MorphMesh& mesh);

// Vertex -> triangles adjacency in compressed rows (offsets [V + 1], triangles [3F]), in ascending
// triangle order: the order in which the Recompute mode sums face normals (CPU and GPU).
struct VertexTriangleAdjacency {
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> triangles;
};
[[nodiscard]] VertexTriangleAdjacency buildVertexTriangleAdjacency(std::span<const uint32_t> indices, uint32_t vertexCount);

// Evaluates the mesh for `weights` (52 values; 0 skips the channel, a NaN or infinite weight counts
// as 0). outPositions / outNormals are [V][3]. `adjacency` is required by Recompute (built once per mesh).
Status applyMorphCpu(const MorphMesh& mesh, std::span<const float> weights, std::span<float> outPositions,
                     std::span<float> outNormals, MorphNormalMode mode = MorphNormalMode::BlendDeltas,
                     const VertexTriangleAdjacency* adjacency = nullptr);

// Procedural face-like test rig (ellipsoidal patch, about `targetVertexCount` vertices) with 52
// smooth, region-plausible channels (mouth channels around the mouth, brows above the eyes, mirrored
// left/right pairs) and DCC-style normal deltas. For tests, benchmarks and demos.
[[nodiscard]] MorphMesh makeProceduralFaceMesh(uint32_t targetVertexCount, uint64_t seed = 1);

} // namespace cynafr
