// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/vk/facial_morph.hpp"

#include "cynnl/vk/compute_kernel.hpp"

#include <algorithm>
#include <array>
#include <string>

namespace cynafr::vk {

using cynnl::vk::BufferSlice;
using cynnl::vk::ComputeKernel;
using cynnl::vk::GpuBuffer;

namespace {

constexpr VkMemoryPropertyFlags kHostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr uint32_t kGroup = 256u;

struct MorphApplyPc {
    uint32_t vertexCount;
    uint32_t weightOffset;
    uint32_t blendNormals;
    uint32_t reserved;
};
struct CountPc {
    uint32_t count;
    uint32_t reserved[3];
};

Result<ComputeKernel> makeKernel(const cynnl::vk::VkContext& ctx, const IShaderBinarySource* source, const char* program,
                                 const char* entry, uint32_t buffers, uint32_t pcBytes, VkPipelineCache cache) {
    auto spv = resolveSpirv(source, program);
    if (!spv) {
        return spv.status();
    }
    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = spv.value();
    kd.entryPoint = entry;
    kd.storageBufferCount = buffers;
    kd.pushConstantBytes = pcBytes;
    kd.pipelineCache = cache;
    return ComputeKernel::create(ctx, kd);
}

} // namespace

Result<GpuBuffer> uploadDeviceLocal(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, const void* data,
                                    VkDeviceSize bytes, VkBufferUsageFlags usage) {
    const VkDeviceSize size = std::max<VkDeviceSize>((bytes + 3u) & ~VkDeviceSize{3}, 16u);
    auto dst = GpuBuffer::create(ctx, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dst) {
        return dst.status();
    }
    if (bytes == 0u || data == nullptr) {
        return dst;
    }
    auto staging = GpuBuffer::create(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostMem);
    if (!staging) {
        return staging.status();
    }
    if (auto st = staging.value().uploadHost(data, bytes); !st) {
        return st;
    }
    const VkBuffer src = staging.value().handle(), dstHandle = dst.value().handle();
    if (auto st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            const VkBufferCopy region{0, 0, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, src, dstHandle, 1, &region);
            ctx.barrierTransferToCompute(cmd);
        });
        !st) {
        return st;
    }
    return dst;
}

Status downloadDevice(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, BufferSlice src, void* dst,
                      VkDeviceSize bytes) {
    if (bytes == 0u) {
        return Status::success();
    }
    if (bytes > src.size) {
        return Status::error(StatusCode::OutOfRange, "downloadDevice: range larger than the buffer slice");
    }
    auto staging = GpuBuffer::create(ctx, std::max<VkDeviceSize>(bytes, 16u), VK_BUFFER_USAGE_TRANSFER_DST_BIT, kHostMem);
    if (!staging) {
        return staging.status();
    }
    const VkBuffer stagingHandle = staging.value().handle();
    if (auto st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            ctx.barrierAllComputeTransfer(cmd);
            const VkBufferCopy region{src.offset, 0, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, src.buffer, stagingHandle, 1, &region);
            ctx.barrierToHost(cmd);
        });
        !st) {
        return st;
    }
    return staging.value().downloadHost(dst, bytes);
}

struct VkFacialMorph::Impl {
    cynnl::vk::VkContext ctx;
    VkFacialMorphCreateInfo info{};
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;
    bool hasNormalDeltas = false;
    uint64_t deviceBytes = 0;

    GpuBuffer basePositions, baseNormals, positionDeltas, normalDeltas;
    GpuBuffer indices, adjOffsets, adjTriangles, faceNormals;
    GpuBuffer outPositions, outNormals;
    GpuBuffer weights; // host-visible [slots][52]

    ComputeKernel applyKernel, faceKernel, vertexKernel;
    cynnl::vk::DescriptorArena arena;

    Status record(VkCommandBuffer cmd, BufferSlice weightBuf, uint32_t weightOffset, cynnl::vk::BindingHint hint) {
        // Previous readers / writers of the outputs (any stage) before this frame's writes.
        ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        const bool blend = info.normalMode == MorphNormalMode::BlendDeltas && hasNormalDeltas;
        const std::array<BufferSlice, 7> applyBufs = {basePositions.slice(), baseNormals.slice(), positionDeltas.slice(),
                                                      normalDeltas.slice(), weightBuf, outPositions.slice(),
                                                      outNormals.slice()};
        const MorphApplyPc pc{vertexCount, weightOffset, blend ? 1u : 0u, 0u};
        if (auto st = applyKernel.bind(cmd, applyBufs, &pc, sizeof(pc), &arena, hint); !st) {
            return st;
        }
        applyKernel.dispatchLinear(cmd, (vertexCount + kGroup - 1u) / kGroup);

        if (info.normalMode == MorphNormalMode::Recompute) {
            ctx.barrierComputeToCompute(cmd);
            const std::array<BufferSlice, 3> faceBufs = {outPositions.slice(), indices.slice(), faceNormals.slice()};
            const CountPc fpc{triangleCount, {0u, 0u, 0u}};
            if (auto st = faceKernel.bind(cmd, faceBufs, &fpc, sizeof(fpc), &arena, cynnl::vk::BindingHint::Static); !st) {
                return st;
            }
            faceKernel.dispatchLinear(cmd, (triangleCount + kGroup - 1u) / kGroup);
            ctx.barrierComputeToCompute(cmd);
            const std::array<BufferSlice, 4> vertBufs = {faceNormals.slice(), adjOffsets.slice(), adjTriangles.slice(),
                                                         outNormals.slice()};
            const CountPc vpc{vertexCount, {0u, 0u, 0u}};
            if (auto st = vertexKernel.bind(cmd, vertBufs, &vpc, sizeof(vpc), &arena, cynnl::vk::BindingHint::Static); !st) {
                return st;
            }
            vertexKernel.dispatchLinear(cmd, (vertexCount + kGroup - 1u) / kGroup);
        }
        // Outputs visible to every later stage (vertex input, shaders, transfers).
        ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
        return Status::success();
    }
};

VkFacialMorph::VkFacialMorph() = default;
VkFacialMorph::~VkFacialMorph() = default;
VkFacialMorph::VkFacialMorph(VkFacialMorph&&) noexcept = default;
VkFacialMorph& VkFacialMorph::operator=(VkFacialMorph&&) noexcept = default;

Result<VkFacialMorph> VkFacialMorph::create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                            const MorphMesh& mesh, const VkFacialMorphCreateInfo& info) {
    if (!ctx.valid() || queue == VK_NULL_HANDLE || pool == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph: invalid context, queue or command pool");
    }
    if (auto st = validateMorphMesh(mesh); !st) {
        return st;
    }
    if (info.weightSlots == 0u || info.weightSlots > 64u) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph: weightSlots must be in [1, 64]");
    }
    if (info.normalMode == MorphNormalMode::Recompute && mesh.indices.empty()) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph: MorphNormalMode::Recompute needs triangles");
    }
    const uint64_t deltaBytes = static_cast<uint64_t>(mesh.positionDeltas.size()) * sizeof(float);
    if (deltaBytes > ctx.limits().maxStorageBufferRange) {
        return Status::error(StatusCode::OutOfRange, "VkFacialMorph: the 52 deltas (" + std::to_string(deltaBytes) +
                                                         " bytes) exceed maxStorageBufferRange of the device");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->info = info;
    impl->vertexCount = mesh.vertexCount;
    impl->triangleCount = static_cast<uint32_t>(mesh.indices.size() / 3u);
    impl->hasNormalDeltas = !mesh.normalDeltas.empty();

    auto upload = [&](GpuBuffer& dst, const void* data, size_t bytes) -> Status {
        auto r = uploadDeviceLocal(ctx, queue, pool, data, bytes);
        if (!r) {
            return r.status();
        }
        dst = std::move(r).value();
        impl->deviceBytes += dst.size();
        return Status::success();
    };
    const size_t v3Bytes = static_cast<size_t>(mesh.vertexCount) * 3u * sizeof(float);
    if (auto st = upload(impl->basePositions, mesh.basePositions.data(), v3Bytes); !st) return st;
    if (auto st = upload(impl->baseNormals, mesh.baseNormals.data(), v3Bytes); !st) return st;
    if (auto st = upload(impl->positionDeltas, mesh.positionDeltas.data(), deltaBytes); !st) return st;
    if (impl->hasNormalDeltas && info.normalMode == MorphNormalMode::BlendDeltas) {
        if (auto st = upload(impl->normalDeltas, mesh.normalDeltas.data(), deltaBytes); !st) return st;
    } else {
        if (auto st = upload(impl->normalDeltas, nullptr, 16u); !st) return st; // dummy binding
    }
    if (info.normalMode == MorphNormalMode::Recompute) {
        const auto adj = buildVertexTriangleAdjacency(mesh.indices, mesh.vertexCount);
        if (auto st = upload(impl->indices, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t)); !st) return st;
        if (auto st = upload(impl->adjOffsets, adj.offsets.data(), adj.offsets.size() * sizeof(uint32_t)); !st) return st;
        if (auto st = upload(impl->adjTriangles, adj.triangles.data(), adj.triangles.size() * sizeof(uint32_t)); !st) return st;
        if (auto st = upload(impl->faceNormals, nullptr, static_cast<size_t>(impl->triangleCount) * 3u * sizeof(float)); !st) return st;
    }
    for (GpuBuffer* out : {&impl->outPositions, &impl->outNormals}) {
        auto r = GpuBuffer::create(ctx, v3Bytes,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | info.outputUsage,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r) {
            return r.status();
        }
        *out = std::move(r).value();
        impl->deviceBytes += out->size();
    }
    {
        auto r = GpuBuffer::create(ctx, static_cast<VkDeviceSize>(info.weightSlots) * kArkitChannelCount * sizeof(float),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostMem);
        if (!r) {
            return r.status();
        }
        impl->weights = std::move(r).value();
        std::vector<float> zeros(static_cast<size_t>(info.weightSlots) * kArkitChannelCount, 0.0f);
        if (auto st = impl->weights.uploadHost(zeros.data(), zeros.size() * sizeof(float)); !st) {
            return st;
        }
    }

    cynnl::vk::DescriptorArenaDesc arenaDesc{};
    arenaDesc.frameSlots = info.weightSlots;
    arenaDesc.setsPerPool = 64u;
    arenaDesc.maxBuffersPerSet = 8u;
    arenaDesc.maxImagesPerSet = 0u;
    if (auto a = cynnl::vk::DescriptorArena::create(ctx, arenaDesc); a) {
        impl->arena = std::move(a).value();
    } else {
        return a.status();
    }
    if (auto k = makeKernel(ctx, info.shaderSource, "morph_apply", "morphApplyMain", 7u, sizeof(MorphApplyPc), info.pipelineCache); k) {
        impl->applyKernel = std::move(k).value();
    } else {
        return k.status();
    }
    if (info.normalMode == MorphNormalMode::Recompute) {
        if (auto k = makeKernel(ctx, info.shaderSource, "morph_face_normals", "morphFaceNormalsMain", 3u, sizeof(CountPc), info.pipelineCache); k) {
            impl->faceKernel = std::move(k).value();
        } else {
            return k.status();
        }
        if (auto k = makeKernel(ctx, info.shaderSource, "morph_vertex_normals", "morphVertexNormalsMain", 4u, sizeof(CountPc), info.pipelineCache); k) {
            impl->vertexKernel = std::move(k).value();
        } else {
            return k.status();
        }
    }
    VkFacialMorph m;
    m.impl_ = std::move(impl);
    return m;
}

Status VkFacialMorph::setWeights(uint32_t slot, std::span<const float> weights) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph: not created");
    }
    if (slot >= impl_->info.weightSlots || weights.size() < kArkitChannelCount) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph::setWeights: invalid slot or fewer than 52 weights");
    }
    return impl_->weights.uploadHost(weights.data(), kArkitChannelCount * sizeof(float),
                                     static_cast<VkDeviceSize>(slot) * kArkitChannelCount * sizeof(float));
}

Status VkFacialMorph::recordApply(VkCommandBuffer cmd, uint32_t slot) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph: not created");
    }
    if (slot >= impl_->info.weightSlots) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph::recordApply: invalid weight slot");
    }
    return impl_->record(cmd, impl_->weights.slice(), slot * kArkitChannelCount, cynnl::vk::BindingHint::Static);
}

Status VkFacialMorph::recordApply(VkCommandBuffer cmd, BufferSlice weights) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph: not created");
    }
    if (weights.buffer == VK_NULL_HANDLE || weights.size < kArkitChannelCount * sizeof(float)) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph::recordApply: the weight buffer must hold 52 floats");
    }
    return impl_->record(cmd, weights, 0u, cynnl::vk::BindingHint::Transient);
}

BufferSlice VkFacialMorph::outputPositions() const noexcept { return impl_ ? impl_->outPositions.slice() : BufferSlice{}; }
BufferSlice VkFacialMorph::outputNormals() const noexcept { return impl_ ? impl_->outNormals.slice() : BufferSlice{}; }

Status VkFacialMorph::downloadOutputs(VkQueue queue, VkCommandPool pool, std::span<float> positions, std::span<float> normals) const {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph: not created");
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(impl_->vertexCount) * 3u * sizeof(float);
    if (positions.size_bytes() < bytes || normals.size_bytes() < bytes) {
        return Status::error(StatusCode::InvalidArgument, "VkFacialMorph::downloadOutputs: outputs must be [V][3]");
    }
    if (auto st = downloadDevice(impl_->ctx, queue, pool, impl_->outPositions.slice(), positions.data(), bytes); !st) {
        return st;
    }
    return downloadDevice(impl_->ctx, queue, pool, impl_->outNormals.slice(), normals.data(), bytes);
}

uint32_t VkFacialMorph::vertexCount() const noexcept { return impl_ ? impl_->vertexCount : 0u; }
uint32_t VkFacialMorph::triangleCount() const noexcept { return impl_ ? impl_->triangleCount : 0u; }
MorphNormalMode VkFacialMorph::normalMode() const noexcept {
    return impl_ ? impl_->info.normalMode : MorphNormalMode::BlendDeltas;
}
uint32_t VkFacialMorph::weightSlotCount() const noexcept { return impl_ ? impl_->info.weightSlots : 0u; }
uint64_t VkFacialMorph::deviceBytes() const noexcept { return impl_ ? impl_->deviceBytes : 0u; }

} // namespace cynafr::vk
