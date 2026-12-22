// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "vk_host.hpp"

#include "cynafr/core/arkit.hpp"
#include "cynafr/core/morph.hpp"
#include "cynafr/vk/facial_morph.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using namespace cynafr;
using cynafr::test::vkHost;

namespace {

// A speech-like pose: ~20 active channels, the rest exactly 0 (skipped by the kernel).
ArkitWeights speechPose(uint64_t seed) {
    cynnl::Rng rng(seed);
    ArkitWeights w{};
    for (uint32_t c = 0; c < kArkitChannelCount; ++c) {
        if (rng.nextUniform01() < 0.4f) {
            w[c] = rng.nextUniform(0.05f, 1.0f);
        }
    }
    w[idx(ArkitChannel::JawOpen)] = 0.6f;
    return w;
}

struct Diff {
    float pos = 0.0f;
    float nrm = 0.0f;
};

Diff maxDiff(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& na,
             const std::vector<float>& nb) {
    Diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        d.pos = std::max(d.pos, std::abs(a[i] - b[i]));
        d.nrm = std::max(d.nrm, std::abs(na[i] - nb[i]));
    }
    return d;
}

Diff runParity(const MorphMesh& mesh, MorphNormalMode mode, const ArkitWeights& w) {
    auto& host = vkHost();
    vk::VkFacialMorphCreateInfo ci;
    ci.normalMode = mode;
    ci.shaderSource = cynafr::test::testShaderSource();
    auto morph = vk::VkFacialMorph::create(host.ctx(), host.queue(), host.commandPool(), mesh, ci);
    REQUIRE_MESSAGE(morph.ok(), morph.status().message);
    REQUIRE(morph.value().setWeights(1, w).ok());
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) { CHECK(morph.value().recordApply(cmd, 1).ok()); }).ok());
    const size_t n = static_cast<size_t>(mesh.vertexCount) * 3u;
    std::vector<float> gp(n), gn(n), cp(n), cn(n);
    REQUIRE(morph.value().downloadOutputs(host.queue(), host.commandPool(), gp, gn).ok());
    const auto adj = buildVertexTriangleAdjacency(mesh.indices, mesh.vertexCount);
    REQUIRE(applyMorphCpu(mesh, w, cp, cn, mode, &adj).ok());
    return maxDiff(gp, cp, gn, cn);
}

} // namespace

TEST_CASE("VkFacialMorph == applyMorphCpu on a 20k-vertex face (blended normal deltas)") {
    const auto mesh = makeProceduralFaceMesh(20000u, 3);
    REQUIRE(mesh.vertexCount >= 20000u);
    const auto d = runParity(mesh, MorphNormalMode::BlendDeltas, speechPose(5));
    MESSAGE(mesh.vertexCount << " vertices: max |dpos| " << d.pos << " m, max |dnormal| " << d.nrm);
    CHECK(d.pos < 1e-6f);
    CHECK(d.nrm < 1e-5f);
}

TEST_CASE("VkFacialMorph == applyMorphCpu on a 20k-vertex face (recomputed normals)") {
    const auto mesh = makeProceduralFaceMesh(20000u, 4);
    const auto d = runParity(mesh, MorphNormalMode::Recompute, speechPose(6));
    MESSAGE(mesh.vertexCount << " vertices, " << mesh.indices.size() / 3u << " triangles: max |dpos| " << d.pos
                             << " m, max |dnormal| " << d.nrm);
    CHECK(d.pos < 1e-6f);
    CHECK(d.nrm < 1e-4f);
}

TEST_CASE("VkFacialMorph: neutral pose is the base mesh, slots are independent, GPU-written weights") {
    auto& host = vkHost();
    const auto mesh = makeProceduralFaceMesh(5000u, 7);
    auto morph = vk::VkFacialMorph::create(host.ctx(), host.queue(), host.commandPool(), mesh,
                                           {.weightSlots = 3, .shaderSource = cynafr::test::testShaderSource()})
                     .value();
    const size_t n = static_cast<size_t>(mesh.vertexCount) * 3u;
    std::vector<float> gp(n), gn(n), cp(n), cn(n);

    // Slot 0 untouched (zeros): exactly the base positions.
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) { CHECK(morph.recordApply(cmd, 0).ok()); }).ok());
    REQUIRE(morph.downloadOutputs(host.queue(), host.commandPool(), gp, gn).ok());
    CHECK(std::equal(gp.begin(), gp.end(), mesh.basePositions.begin()));

    // Two slots with different poses, applied in one command buffer: the last one wins.
    const auto a = speechPose(1), b = speechPose(2);
    REQUIRE(morph.setWeights(1, a).ok());
    REQUIRE(morph.setWeights(2, b).ok());
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        CHECK(morph.recordApply(cmd, 1).ok());
        CHECK(morph.recordApply(cmd, 2).ok());
    }).ok());
    REQUIRE(morph.downloadOutputs(host.queue(), host.commandPool(), gp, gn).ok());
    REQUIRE(applyMorphCpu(mesh, b, cp, cn).ok());
    CHECK(maxDiff(gp, cp, gn, cn).pos < 1e-6f);

    // Weights in a buffer written on the GPU side (e.g. by a GPU inference pass).
    auto wbuf = cynnl::vk::GpuBuffer::create(host.ctx(), 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                    .value();
    REQUIRE(wbuf.uploadHost(a.data(), sizeof(float) * kArkitChannelCount).ok());
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) { CHECK(morph.recordApply(cmd, wbuf.slice()).ok()); }).ok());
    REQUIRE(morph.downloadOutputs(host.queue(), host.commandPool(), gp, gn).ok());
    REQUIRE(applyMorphCpu(mesh, a, cp, cn).ok());
    CHECK(maxDiff(gp, cp, gn, cn).pos < 1e-6f);

    CHECK_FALSE(morph.setWeights(3, a).ok());
    MESSAGE("device memory for " << mesh.vertexCount << " vertices: " << morph.deviceBytes() / 1024 << " KiB");
}

TEST_CASE("VkFacialMorph: a non-finite weight counts as 0, from the host or from a GPU buffer") {
    auto& host = vkHost();
    const auto mesh = makeProceduralFaceMesh(2000u, 7);
    const size_t n = static_cast<size_t>(mesh.vertexCount) * 3u;
    std::vector<float> gp(n), gn(n), p0(n), n0(n);
    constexpr float kInf = std::numeric_limits<float>::infinity();
    for (MorphNormalMode mode : {MorphNormalMode::BlendDeltas, MorphNormalMode::Recompute}) {
        auto morph = vk::VkFacialMorph::create(host.ctx(), host.queue(), host.commandPool(), mesh,
                                               {.normalMode = mode, .shaderSource = cynafr::test::testShaderSource()})
                         .value();
        const auto w = speechPose(3);
        auto clean = w;
        clean[idx(ArkitChannel::JawOpen)] = 0.0f;
        REQUIRE(morph.setWeights(0, clean).ok());
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) { CHECK(morph.recordApply(cmd, 0).ok()); }).ok());
        REQUIRE(morph.downloadOutputs(host.queue(), host.commandPool(), p0, n0).ok());
        for (float bad : {std::numeric_limits<float>::quiet_NaN(), kInf, -kInf}) {
            auto dirty = w;
            dirty[idx(ArkitChannel::JawOpen)] = bad;
            REQUIRE(morph.setWeights(1, dirty).ok());
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) { CHECK(morph.recordApply(cmd, 1).ok()); }).ok());
            REQUIRE(morph.downloadOutputs(host.queue(), host.commandPool(), gp, gn).ok());
            CHECK(gp == p0);
            CHECK(gn == n0);

            auto wbuf = cynnl::vk::GpuBuffer::create(host.ctx(), 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                            .value();
            REQUIRE(wbuf.uploadHost(dirty.data(), sizeof(float) * kArkitChannelCount).ok());
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) { CHECK(morph.recordApply(cmd, wbuf.slice()).ok()); }).ok());
            REQUIRE(morph.downloadOutputs(host.queue(), host.commandPool(), gp, gn).ok());
            CHECK(gp == p0);
            CHECK(gn == n0);
        }
    }
}
