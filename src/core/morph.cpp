// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/core/morph.hpp"

#include "cynafr/core/arkit.hpp"

#include "cynnl/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace cynafr {

namespace {

struct V3 {
    float x, y, z;
};
inline V3 load3(const float* p) noexcept { return {p[0], p[1], p[2]}; }
inline void store3(float* p, V3 v) noexcept {
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
}
inline V3 sub(V3 a, V3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 cross(V3 a, V3 b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 normalizeOr(V3 v, V3 fallback) noexcept {
    const float len2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (!(len2 > 1e-30f)) {
        return fallback;
    }
    const float inv = 1.0f / std::sqrt(len2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

} // namespace

Status validateMorphMesh(const MorphMesh& mesh) {
    const size_t v3 = static_cast<size_t>(mesh.vertexCount) * 3u;
    if (mesh.vertexCount == 0u) {
        return Status::error(StatusCode::InvalidArgument, "MorphMesh: no vertices");
    }
    if (mesh.basePositions.size() != v3 || mesh.baseNormals.size() != v3) {
        return Status::error(StatusCode::InvalidArgument, "MorphMesh: base positions / normals must be [V][3]");
    }
    if (mesh.positionDeltas.size() != v3 * kArkitChannelCount) {
        return Status::error(StatusCode::InvalidArgument, "MorphMesh: position deltas must be [52][V][3]");
    }
    if (!mesh.normalDeltas.empty() && mesh.normalDeltas.size() != v3 * kArkitChannelCount) {
        return Status::error(StatusCode::InvalidArgument, "MorphMesh: normal deltas must be empty or [52][V][3]");
    }
    if (mesh.indices.size() % 3u != 0u) {
        return Status::error(StatusCode::InvalidArgument, "MorphMesh: indices must be triangles");
    }
    for (uint32_t i : mesh.indices) {
        if (i >= mesh.vertexCount) {
            return Status::error(StatusCode::OutOfRange, "MorphMesh: triangle index " + std::to_string(i) + " out of range");
        }
    }
    return Status::success();
}

VertexTriangleAdjacency buildVertexTriangleAdjacency(std::span<const uint32_t> indices, uint32_t vertexCount) {
    VertexTriangleAdjacency adj;
    adj.offsets.assign(static_cast<size_t>(vertexCount) + 1u, 0u);
    const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3u);
    for (uint32_t t = 0; t < triCount; ++t) {
        for (uint32_t k = 0; k < 3u; ++k) {
            ++adj.offsets[indices[t * 3u + k] + 1u];
        }
    }
    for (uint32_t v = 0; v < vertexCount; ++v) {
        adj.offsets[v + 1u] += adj.offsets[v];
    }
    adj.triangles.resize(adj.offsets[vertexCount]);
    std::vector<uint32_t> cursor(adj.offsets.begin(), adj.offsets.end() - 1);
    for (uint32_t t = 0; t < triCount; ++t) {
        for (uint32_t k = 0; k < 3u; ++k) {
            adj.triangles[cursor[indices[t * 3u + k]]++] = t;
        }
    }
    return adj;
}

Status applyMorphCpu(const MorphMesh& mesh, std::span<const float> weights, std::span<float> outPositions,
                     std::span<float> outNormals, MorphNormalMode mode, const VertexTriangleAdjacency* adjacency) {
    const uint32_t V = mesh.vertexCount;
    const size_t v3 = static_cast<size_t>(V) * 3u;
    if (weights.size() < kArkitChannelCount || outPositions.size() < v3 || outNormals.size() < v3) {
        return Status::error(StatusCode::InvalidArgument, "applyMorphCpu: weights must hold 52 values, outputs [V][3]");
    }
    if (mode == MorphNormalMode::Recompute &&
        (adjacency == nullptr || adjacency->offsets.size() != static_cast<size_t>(V) + 1u || mesh.indices.empty())) {
        return Status::error(StatusCode::InvalidArgument, "applyMorphCpu: Recompute needs triangles and their adjacency");
    }
    const bool blendNormals = mode == MorphNormalMode::BlendDeltas && !mesh.normalDeltas.empty();
    // Same arithmetic as morph_apply.slang: base + w0*d0 + w1*d1 ... in channel order.
    for (uint32_t v = 0; v < V; ++v) {
        V3 p = load3(mesh.basePositions.data() + v * 3u);
        V3 n = load3(mesh.baseNormals.data() + v * 3u);
        for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
            const float w = weights[c];
            if (w == 0.0f || !std::isfinite(w)) {
                continue;
            }
            const size_t o = (static_cast<size_t>(c) * V + v) * 3u;
            p.x += w * mesh.positionDeltas[o + 0];
            p.y += w * mesh.positionDeltas[o + 1];
            p.z += w * mesh.positionDeltas[o + 2];
            if (blendNormals) {
                n.x += w * mesh.normalDeltas[o + 0];
                n.y += w * mesh.normalDeltas[o + 1];
                n.z += w * mesh.normalDeltas[o + 2];
            }
        }
        store3(outPositions.data() + v * 3u, p);
        store3(outNormals.data() + v * 3u, normalizeOr(n, load3(mesh.baseNormals.data() + v * 3u)));
    }
    if (mode == MorphNormalMode::Recompute) {
        const uint32_t triCount = static_cast<uint32_t>(mesh.indices.size() / 3u);
        std::vector<float> face(static_cast<size_t>(triCount) * 3u);
        for (uint32_t t = 0; t < triCount; ++t) {
            const V3 a = load3(outPositions.data() + mesh.indices[t * 3u + 0] * 3u);
            const V3 b = load3(outPositions.data() + mesh.indices[t * 3u + 1] * 3u);
            const V3 c = load3(outPositions.data() + mesh.indices[t * 3u + 2] * 3u);
            store3(face.data() + t * 3u, cross(sub(b, a), sub(c, a))); // area-weighted
        }
        for (uint32_t v = 0; v < V; ++v) {
            V3 s{0.0f, 0.0f, 0.0f};
            for (uint32_t k = adjacency->offsets[v]; k < adjacency->offsets[v + 1u]; ++k) {
                const V3 f = load3(face.data() + adjacency->triangles[k] * 3u);
                s.x += f.x;
                s.y += f.y;
                s.z += f.z;
            }
            store3(outNormals.data() + v * 3u, normalizeOr(s, load3(outNormals.data() + v * 3u)));
        }
    }
    return Status::success();
}

MorphMesh makeProceduralFaceMesh(uint32_t targetVertexCount, uint64_t seed) {
    const uint32_t side = std::max<uint32_t>(4u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(targetVertexCount)))));
    const uint32_t W = side, H = side;
    MorphMesh m;
    m.vertexCount = W * H;
    const uint32_t V = m.vertexCount;
    m.basePositions.resize(static_cast<size_t>(V) * 3u);
    m.baseNormals.resize(static_cast<size_t>(V) * 3u);
    m.positionDeltas.assign(static_cast<size_t>(V) * 3u * kArkitChannelCount, 0.0f);

    constexpr float kPi = 3.14159265358979f;
    // Face: ellipsoid patch, x right, y up, z towards the viewer (metres).
    const float rx = 0.075f, ry = 0.105f, rz = 0.09f;
    std::vector<float> us(V), vs(V);
    for (uint32_t j = 0; j < H; ++j) {
        for (uint32_t i = 0; i < W; ++i) {
            const uint32_t v = j * W + i;
            const float u = static_cast<float>(i) / static_cast<float>(W - 1u); // 0 = face left .. 1 = right
            const float t = static_cast<float>(j) / static_cast<float>(H - 1u); // 0 = chin .. 1 = forehead
            us[v] = u;
            vs[v] = t;
            const float th = (u - 0.5f) * kPi * 0.85f;
            const float ph = (t - 0.5f) * kPi * 0.85f;
            const V3 p{rx * std::sin(th) * std::cos(ph), ry * std::sin(ph), rz * std::cos(th) * std::cos(ph)};
            store3(m.basePositions.data() + v * 3u, p);
            store3(m.baseNormals.data() + v * 3u,
                   normalizeOr(V3{p.x / (rx * rx), p.y / (ry * ry), p.z / (rz * rz)}, V3{0.0f, 0.0f, 1.0f}));
        }
    }
    m.indices.reserve(static_cast<size_t>(W - 1u) * (H - 1u) * 6u);
    for (uint32_t j = 0; j + 1u < H; ++j) {
        for (uint32_t i = 0; i + 1u < W; ++i) {
            const uint32_t a = j * W + i, b = a + 1u, c = a + W, d = c + 1u;
            m.indices.insert(m.indices.end(), {a, b, d, a, d, c}); // counter-clockwise seen from +z
        }
    }

    // Base normals = smooth normals of the base triangles (what a DCC exporter writes).
    {
        const auto baseAdj = buildVertexTriangleAdjacency(m.indices, V);
        std::vector<float> pos(static_cast<size_t>(V) * 3u), nrm(static_cast<size_t>(V) * 3u);
        std::array<float, kArkitChannelCount> zero{};
        (void)applyMorphCpu(m, zero, pos, nrm, MorphNormalMode::Recompute, &baseAdj);
        m.baseNormals = std::move(nrm);
    }

    // Channels: Gaussian bumps at region-plausible places, displacement along a direction that
    // mixes the surface normal with a region-specific tangent motion.
    cynnl::Rng rng(seed ^ 0xFACEull);
    for (uint32_t ch = 0; ch < kArkitChannelCount; ++ch) {
        const auto c = static_cast<ArkitChannel>(ch);
        const std::string_view name = arkitChannelName(c);
        const bool right = name.find("Right") != std::string_view::npos;
        const bool sided = arkitMirror(c) != c;
        float cu = 0.5f, cv = 0.3f, sigma = 0.08f, amp = 0.008f;
        V3 dir{0.0f, 0.0f, 0.0f};
        switch (arkitRegion(c)) {
        case ArkitRegion::Eyes: cu = 0.32f; cv = 0.62f; sigma = 0.05f; amp = 0.004f; dir = {0.0f, -1.0f, 0.2f}; break;
        case ArkitRegion::Jaw: cu = 0.5f; cv = 0.12f; sigma = 0.2f; amp = 0.018f; dir = {0.0f, -1.0f, 0.15f}; break;
        case ArkitRegion::Mouth: cu = 0.42f; cv = 0.28f; sigma = 0.07f; amp = 0.007f; dir = {-0.6f, 0.3f, 0.4f}; break;
        case ArkitRegion::Brows: cu = 0.33f; cv = 0.74f; sigma = 0.07f; amp = 0.005f; dir = {0.0f, 1.0f, 0.1f}; break;
        case ArkitRegion::Cheeks: cu = 0.3f; cv = 0.42f; sigma = 0.09f; amp = 0.006f; dir = {-0.2f, 0.4f, 0.8f}; break;
        case ArkitRegion::Nose: cu = 0.45f; cv = 0.48f; sigma = 0.04f; amp = 0.003f; dir = {0.0f, 0.7f, 0.3f}; break;
        case ArkitRegion::Tongue: cu = 0.5f; cv = 0.26f; sigma = 0.04f; amp = 0.006f; dir = {0.0f, 0.0f, 1.0f}; break;
        }
        // Per-channel variation (deterministic), centred channels on the axis, mirrored pairs.
        cu += (rng.nextUniform01() - 0.5f) * 0.06f;
        cv += (rng.nextUniform01() - 0.5f) * 0.06f;
        amp *= 0.8f + 0.4f * rng.nextUniform01();
        if (!sided) {
            cu = 0.5f;
            dir.x = 0.0f;
        } else if (right) {
            cu = 1.0f - cu;
            dir.x = -dir.x;
        }
        const float inv2s2 = 1.0f / (2.0f * sigma * sigma);
        float* d = m.positionDeltas.data() + static_cast<size_t>(ch) * V * 3u;
        for (uint32_t v = 0; v < V; ++v) {
            const float du = us[v] - cu, dv = vs[v] - cv;
            const float g = std::exp(-(du * du + dv * dv) * inv2s2);
            if (g < 1e-4f) {
                continue; // exact zeros away from the region, like a sculpted target
            }
            const V3 n = load3(m.baseNormals.data() + v * 3u);
            const float s = amp * g;
            store3(d + v * 3u, V3{s * (dir.x + 0.3f * n.x), s * (dir.y + 0.3f * n.y), s * (dir.z + 0.3f * n.z)});
        }
    }

    // DCC-style normal deltas: normals of the fully applied target minus the base normals.
    const auto adj = buildVertexTriangleAdjacency(m.indices, V);
    m.normalDeltas.assign(m.positionDeltas.size(), 0.0f);
    std::vector<float> pos(static_cast<size_t>(V) * 3u), nrm(static_cast<size_t>(V) * 3u);
    std::array<float, kArkitChannelCount> w{};
    for (uint32_t ch = 0; ch < kArkitChannelCount; ++ch) {
        w.fill(0.0f);
        w[ch] = 1.0f;
        (void)applyMorphCpu(m, w, pos, nrm, MorphNormalMode::Recompute, &adj);
        float* nd = m.normalDeltas.data() + static_cast<size_t>(ch) * V * 3u;
        const float* pd = m.positionDeltas.data() + static_cast<size_t>(ch) * V * 3u;
        for (size_t k = 0; k < static_cast<size_t>(V) * 3u; k += 3u) {
            // Keep the delta sparse: only where the target (or a neighbour) moves.
            if (pd[k] == 0.0f && pd[k + 1] == 0.0f && pd[k + 2] == 0.0f) {
                continue;
            }
            for (uint32_t a = 0; a < 3u; ++a) {
                nd[k + a] = nrm[k + a] - m.baseNormals[k + a];
            }
        }
    }
    return m;
}

} // namespace cynafr
