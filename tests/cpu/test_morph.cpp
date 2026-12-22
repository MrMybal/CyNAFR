// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/morph.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

using namespace cynafr;

namespace {

// The definition of the morph, one vertex at a time.
void referenceMorph(const MorphMesh& mesh, std::span<const float> w, std::vector<float>& p, std::vector<float>& n) {
    const size_t v3 = static_cast<size_t>(mesh.vertexCount) * 3u;
    p.resize(v3);
    n.resize(v3);
    for (size_t k = 0; k < v3; k += 3u) {
        float a[3], b[3];
        for (size_t i = 0; i < 3u; ++i) {
            a[i] = mesh.basePositions[k + i];
            b[i] = mesh.baseNormals[k + i];
            for (size_t c = 0; c < kArkitChannelCount; ++c) {
                if (w[c] != 0.0f) {
                    a[i] += w[c] * mesh.positionDeltas[c * v3 + k + i];
                    if (!mesh.normalDeltas.empty()) {
                        b[i] += w[c] * mesh.normalDeltas[c * v3 + k + i];
                    }
                }
            }
        }
        const float len2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
        const float inv = 1.0f / std::sqrt(len2);
        for (size_t i = 0; i < 3u; ++i) {
            p[k + i] = a[i];
            n[k + i] = len2 > 1e-30f ? b[i] * inv : mesh.baseNormals[k + i];
        }
    }
}

} // namespace

TEST_CASE("applyMorphCpu: neutral pose, linearity, unit normals, adjacency") {
    const auto mesh = makeProceduralFaceMesh(2000u, 9);
    REQUIRE(validateMorphMesh(mesh).ok());
    const size_t n = static_cast<size_t>(mesh.vertexCount) * 3u;
    std::vector<float> p(n), nr(n), p2(n), n2(n);
    const auto adj = buildVertexTriangleAdjacency(mesh.indices, mesh.vertexCount);
    CHECK(adj.offsets.back() == mesh.indices.size());

    std::array<float, kArkitChannelCount> w{};
    REQUIRE(applyMorphCpu(mesh, w, p, nr).ok());
    CHECK(p == mesh.basePositions);
    // Base normals are the smooth normals of the base triangles.
    REQUIRE(applyMorphCpu(mesh, w, p2, n2, MorphNormalMode::Recompute, &adj).ok());
    float baseErr = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        baseErr = std::max(baseErr, std::abs(n2[i] - mesh.baseNormals[i]));
    }
    CHECK(baseErr < 1e-6f);

    // Half a channel moves half as far; the jaw moves the chin down, not the forehead.
    const uint32_t jaw = idx(ArkitChannel::JawOpen);
    w[jaw] = 1.0f;
    REQUIRE(applyMorphCpu(mesh, w, p, nr).ok());
    w[jaw] = 0.5f;
    REQUIRE(applyMorphCpu(mesh, w, p2, n2).ok());
    double chin = 0.0, forehead = 0.0;
    float lin = 0.0f;
    const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(mesh.vertexCount)));
    for (uint32_t v = 0; v < mesh.vertexCount; ++v) {
        for (uint32_t a = 0; a < 3u; ++a) {
            const size_t k = v * 3u + a;
            lin = std::max(lin, std::abs((p[k] - mesh.basePositions[k]) - 2.0f * (p2[k] - mesh.basePositions[k])));
        }
        const double dy = p[v * 3u + 1] - mesh.basePositions[v * 3u + 1];
        const uint32_t row = v / side; // 0 = chin .. side - 1 = forehead
        if (row < side / 5u) {
            chin += dy;
        } else if (row > 4u * side / 5u) {
            forehead += std::abs(dy);
        }
        const float len = std::sqrt(nr[v * 3] * nr[v * 3] + nr[v * 3 + 1] * nr[v * 3 + 1] + nr[v * 3 + 2] * nr[v * 3 + 2]);
        CHECK(len == doctest::Approx(1.0f).epsilon(1e-5));
    }
    CHECK(lin < 1e-6f);
    CHECK(chin < -1e-3);
    CHECK(forehead < 0.01 * std::abs(chin));

    // Mirrored channels move mirrored sides.
    w.fill(0.0f);
    w[idx(ArkitChannel::MouthSmileLeft)] = 1.0f;
    REQUIRE(applyMorphCpu(mesh, w, p, nr).ok());
    w.fill(0.0f);
    w[idx(ArkitChannel::MouthSmileRight)] = 1.0f;
    REQUIRE(applyMorphCpu(mesh, w, p2, n2).ok());
    double xl = 0.0, xr = 0.0;
    for (uint32_t v = 0; v < mesh.vertexCount; ++v) {
        const double dl = std::abs(p[v * 3] - mesh.basePositions[v * 3]) + std::abs(p[v * 3 + 1] - mesh.basePositions[v * 3 + 1]);
        const double dr = std::abs(p2[v * 3] - mesh.basePositions[v * 3]) + std::abs(p2[v * 3 + 1] - mesh.basePositions[v * 3 + 1]);
        xl += dl * mesh.basePositions[v * 3];
        xr += dr * mesh.basePositions[v * 3];
    }
    CHECK(xl * xr < 0.0);

    CHECK_FALSE(applyMorphCpu(mesh, w, p, nr, MorphNormalMode::Recompute, nullptr).ok());
    MorphMesh bad = mesh;
    bad.indices.push_back(mesh.vertexCount);
    bad.indices.push_back(0);
    bad.indices.push_back(1);
    CHECK_FALSE(validateMorphMesh(bad).ok());
}

TEST_CASE("applyMorphCpu: a non-finite weight counts as 0") {
    const auto mesh = makeProceduralFaceMesh(500u, 9);
    const auto adj = buildVertexTriangleAdjacency(mesh.indices, mesh.vertexCount);
    const size_t n = static_cast<size_t>(mesh.vertexCount) * 3u;
    std::vector<float> p(n), nr(n), p0(n), n0(n);
    constexpr float kInf = std::numeric_limits<float>::infinity();
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), kInf, -kInf}) {
        std::array<float, kArkitChannelCount> w{};
        w[idx(ArkitChannel::JawOpen)] = 0.6f;
        w[idx(ArkitChannel::MouthSmileLeft)] = 0.3f;
        auto dirty = w;
        dirty[idx(ArkitChannel::BrowInnerUp)] = bad;
        for (MorphNormalMode mode : {MorphNormalMode::BlendDeltas, MorphNormalMode::Recompute}) {
            REQUIRE(applyMorphCpu(mesh, w, p0, n0, mode, &adj).ok());
            REQUIRE(applyMorphCpu(mesh, dirty, p, nr, mode, &adj).ok());
            CHECK(p == p0);
            CHECK(nr == n0);
        }
    }
}

TEST_CASE("applyMorphCpu: exactly the per-vertex definition, whatever the active channels") {
    auto mesh = makeProceduralFaceMesh(1500u, 4);
    const size_t n = static_cast<size_t>(mesh.vertexCount) * 3u;
    std::vector<float> p(n), nr(n), pRef, nRef;
    // A vertex whose blended normal vanishes keeps its base normal.
    for (size_t i = 0; i < 3u; ++i) {
        mesh.normalDeltas[i] = -mesh.baseNormals[i];
    }
    cynnl::Rng rng(11);
    for (bool normalDeltas : {true, false}) {
        if (!normalDeltas) {
            mesh.normalDeltas.clear();
        }
        for (uint32_t active : {0u, 1u, 12u, 52u}) {
            CAPTURE(active);
            std::array<float, kArkitChannelCount> w{};
            for (uint32_t c = 0; c < active; ++c) {
                w[c] = active == 1u ? 1.0f : rng.nextUniform(0.01f, 1.0f);
            }
            referenceMorph(mesh, w, pRef, nRef);
            REQUIRE(applyMorphCpu(mesh, w, p, nr).ok());
            CHECK(p == pRef);
            CHECK(nr == nRef);
        }
    }
}
