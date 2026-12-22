// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// VkFacialMorph: GPU evaluation of the 52 ARKit blendshapes of one face mesh (Slang compute), on a
// VkContext the host created from its own device (cynnl::vk::ExternalVkContext). CyNAFR never
// creates a Vulkan instance or device.
//
//   auto morph = cynafr::vk::VkFacialMorph::create(ctx, queue, pool, mesh, {.weightSlots = 3}).value();
//   // per frame (slot = frame % 3, after the frame that last used the slot completed):
//   morph.setWeights(slot, frame.weights);           // 208 bytes, host-visible
//   morph.recordApply(cmd, slot);                     // 1 dispatch (3 with MorphNormalMode::Recompute)
//   // bind morph.outputPositions() / outputNormals() as vertex buffers (or read them in a shader)
//
// Passes: morph_apply (one thread per vertex, zero-weight channels skipped), and for
// MorphNormalMode::Recompute morph_face_normals + morph_vertex_normals (gather over a compressed
// vertex -> triangle adjacency: deterministic, no atomics). Results match cynafr::applyMorphCpu,
// which also counts a NaN or infinite weight as 0.
//
// Synchronisation: recordApply starts with a barrier from every prior command (so the previous
// frame's reads of the outputs are finished before they are overwritten) and ends with a barrier
// from its compute writes to every later read (vertex input, shaders, transfers).

#pragma once

#include "cynafr/core/morph.hpp"
#include "cynafr/vk/shader_source.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace cynafr::vk {

struct VkFacialMorphCreateInfo {
    MorphNormalMode normalMode = MorphNormalMode::BlendDeltas;
    uint32_t weightSlots = 3;   // host-visible weight slots (frames in flight)
    // Extra usage of the two output buffers (always STORAGE | TRANSFER_SRC).
    VkBufferUsageFlags outputUsage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    const IShaderBinarySource* shaderSource = nullptr; // nullptr: embedded SPIR-V
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
};

class VkFacialMorph {
public:
    VkFacialMorph();
    ~VkFacialMorph();
    VkFacialMorph(VkFacialMorph&&) noexcept;
    VkFacialMorph& operator=(VkFacialMorph&&) noexcept;
    VkFacialMorph(const VkFacialMorph&) = delete;
    VkFacialMorph& operator=(const VkFacialMorph&) = delete;

    // Uploads the mesh to device-local memory (synchronous, through `queue` / `pool`).
    static Result<VkFacialMorph> create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                        const MorphMesh& mesh, const VkFacialMorphCreateInfo& info = {});

    // Writes the 52 weights of a slot (host-visible memory; the GPU must not be reading that slot).
    Status setWeights(uint32_t slot, std::span<const float> weights);
    // Records the evaluation with the weights of `slot`.
    Status recordApply(VkCommandBuffer cmd, uint32_t slot);
    // Records the evaluation with 52 weights written by an earlier GPU pass (e.g. a GPU inference).
    Status recordApply(VkCommandBuffer cmd, cynnl::vk::BufferSlice weights);

    [[nodiscard]] cynnl::vk::BufferSlice outputPositions() const noexcept; // [V][3] float
    [[nodiscard]] cynnl::vk::BufferSlice outputNormals() const noexcept;   // [V][3] float
    // Synchronous readback of the outputs (tests, tools).
    Status downloadOutputs(VkQueue queue, VkCommandPool pool, std::span<float> positions, std::span<float> normals) const;

    [[nodiscard]] uint32_t vertexCount() const noexcept;
    [[nodiscard]] uint32_t triangleCount() const noexcept;
    [[nodiscard]] MorphNormalMode normalMode() const noexcept;
    [[nodiscard]] uint32_t weightSlotCount() const noexcept;
    [[nodiscard]] uint64_t deviceBytes() const noexcept;   // device-local memory owned by the morph
    [[nodiscard]] bool valid() const noexcept { return impl_ != nullptr; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Synchronous upload of `bytes` into a new device-local buffer (staging + copy). Utility shared by
// VkFacialMorph and VkAfrTrainer, available to hosts.
Result<cynnl::vk::GpuBuffer> uploadDeviceLocal(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                               const void* data, VkDeviceSize bytes,
                                               VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
// Synchronous readback of a device buffer range (staging + copy).
Status downloadDevice(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, cynnl::vk::BufferSlice src,
                      void* dst, VkDeviceSize bytes);

} // namespace cynafr::vk
