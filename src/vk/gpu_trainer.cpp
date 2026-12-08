// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#include "cynafr/vk/gpu_trainer.hpp"

#include "cynafr/vk/facial_morph.hpp" // uploadDeviceLocal / downloadDevice

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/network.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>

namespace cynafr::vk {

using cynnl::vk::BufferSlice;
using cynnl::vk::ComputeKernel;
using cynnl::vk::GpuBuffer;

namespace {

constexpr VkMemoryPropertyFlags kHostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr uint32_t kGroup = 256u;

struct GatherPc {
    uint32_t windowCount;
    uint32_t windowLength;
    uint32_t windowOffset;
    uint32_t reserved;
};
struct LossPc {
    uint32_t windowCount;
    uint32_t windowLength;
    uint32_t dim;
    uint32_t lossSlot;
    float l1Scale;
    float velScale;
    uint32_t reserved0;
    uint32_t reserved1;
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

struct VkAfrTrainer::Impl {
    cynnl::vk::VkContext ctx;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkAfrTrainerCreateInfo info{};
    std::shared_ptr<const AfrTrainingSet> set;
    cynnl::vk::VkNetwork network;
    cynnl::Rng rng{7};

    GpuBuffer setInputs, setTargets;     // device-local, the whole training set
    GpuBuffer batchInputs, batchTargets; // device-local [n][64], [n][53]
    GpuBuffer dLdOutput;                 // device-local [n][53]
    GpuBuffer windowStarts;              // host-visible [maxSteps][W]
    GpuBuffer lossBits;                  // host-visible [maxSteps]
    ComputeKernel gatherKernel, lossKernel;
    cynnl::vk::DescriptorArena arena;

    uint32_t W = 0, T = 0, n = 0;
    float l1Scale = 0.0f, velScale = 0.0f;
    uint32_t steps = 0;
    float lastLoss = 0.0f;
    uint64_t datasetBytes = 0;
    std::vector<uint32_t> windowScratch;
    std::vector<float> lossScratch;

    Status recordStep(VkCommandBuffer cmd, uint32_t s, uint32_t windowCount) {
        // WAR / RAW on the batch buffers against the previous step's forward / backward.
        ctx.barrierComputeToCompute(cmd);
        const std::array<BufferSlice, 5> gatherBufs = {setInputs.slice(), setTargets.slice(), windowStarts.slice(),
                                                       batchInputs.slice(), batchTargets.slice()};
        const uint32_t rows = windowCount * T;
        const GatherPc gpc{windowCount, T, s * W, 0u};
        if (auto st = gatherKernel.bind(cmd, gatherBufs, &gpc, sizeof(gpc), &arena, cynnl::vk::BindingHint::Static); !st) {
            return st;
        }
        gatherKernel.dispatchLinear(cmd, (static_cast<uint64_t>(rows) * (kNetworkInputDim + kNetworkOutputDim) + kGroup - 1u) / kGroup);

        const BufferSlice inSlice = batchInputs.slice(0, static_cast<VkDeviceSize>(rows) * kNetworkInputDim * sizeof(float));
        if (auto st = network.recordTrainForward(cmd, inSlice, network.trainOutputsBuffer(), rows, 0u); !st) {
            return st;
        }
        ctx.barrierComputeToCompute(cmd);

        // Loss scales of this step (window count may be smaller than W on the last partial call).
        const uint64_t total = static_cast<uint64_t>(rows) * kNetworkOutputDim;
        const uint64_t pairs = static_cast<uint64_t>(windowCount) * (T - 1u);
        const auto& lc = info.train.loss;
        const LossPc lpc{windowCount,
                         T,
                         kNetworkOutputDim,
                         s,
                         static_cast<float>(static_cast<double>(lc.l1Weight) / static_cast<double>(total)),
                         pairs > 0u ? static_cast<float>(static_cast<double>(lc.velocityWeight) /
                                                         (static_cast<double>(pairs) * kNetworkOutputDim))
                                    : 0.0f,
                         0u,
                         0u};
        const std::array<BufferSlice, 4> lossBufs = {network.trainOutputsBuffer(), batchTargets.slice(), dLdOutput.slice(),
                                                     lossBits.slice()};
        if (auto st = lossKernel.bind(cmd, lossBufs, &lpc, sizeof(lpc), &arena, cynnl::vk::BindingHint::Static); !st) {
            return st;
        }
        lossKernel.dispatchLinear(cmd, (total + kGroup - 1u) / kGroup);

        const BufferSlice gradSlice = dLdOutput.slice(0, total * sizeof(float));
        return network.recordTrainBackward(cmd, inSlice, gradSlice, rows, 0u, 1.0f);
    }
};

VkAfrTrainer::VkAfrTrainer() = default;
VkAfrTrainer::~VkAfrTrainer() = default;
VkAfrTrainer::VkAfrTrainer(VkAfrTrainer&&) noexcept = default;
VkAfrTrainer& VkAfrTrainer::operator=(VkAfrTrainer&&) noexcept = default;

Result<VkAfrTrainer> VkAfrTrainer::create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                          std::shared_ptr<const AfrTrainingSet> set, const VkAfrTrainerCreateInfo& info) {
    if (!ctx.valid() || queue == VK_NULL_HANDLE || pool == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: invalid context, queue or command pool");
    }
    if (!set || set->windowStarts.empty() || set->windowLength == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: empty training set");
    }
    const auto& tc = info.train;
    if (tc.windowsPerBatch == 0u || tc.windowsPerBatch > 4096u || !(tc.learningRate > 0.0f) || info.maxStepsPerSubmit == 0u ||
        info.maxStepsPerSubmit > 1024u) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: invalid batch size, learning rate or steps per submit");
    }
    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->queue = queue;
    impl->pool = pool;
    impl->info = info;
    impl->set = std::move(set);
    impl->W = tc.windowsPerBatch;
    impl->T = impl->set->windowLength;
    impl->n = impl->W * impl->T;
    impl->rng = cynnl::Rng(tc.seed ^ 0xB47C4ull); // CpuAfrTrainer's sampler

    cynnl::vk::VkNetworkCreateInfo ni{};
    ni.config = makeNetworkConfig(tc.preset, tc.seed, tc.learningRate);
    ni.maxBatchSize = impl->n;
    ni.maxTrainBatchSize = impl->n;
    ni.maxInferBatchSize = impl->n;
    ni.inferBackend = cynnl::ExecutionBackend::Auto;
    ni.trainBackend = info.trainBackend;
    ni.enableTraining = true;
    ni.deterministicReductions = info.deterministicReductions;
    ni.pipelineCache = info.pipelineCache;
    if (auto net = cynnl::vk::VkNetwork::create(ctx, ni); net) {
        impl->network = std::move(net).value();
    } else {
        return net.status();
    }
    // Start from exactly the network CpuAfrTrainer starts from (CpuNetwork::create with the same
    // configuration and seed): same initial weights, EMA and optimizer state on both backends.
    {
        auto init = cynnl::CpuNetwork::create(ni.config);
        if (!init) {
            return init.status();
        }
        if (auto st = impl->network.uploadFromCpu(queue, pool, init.value()); !st) {
            return st;
        }
    }

    const AfrTrainingSet& s = *impl->set;
    const uint64_t inBytes = static_cast<uint64_t>(s.frameCount) * kNetworkInputDim * sizeof(float);
    const uint64_t tgtBytes = static_cast<uint64_t>(s.frameCount) * kNetworkOutputDim * sizeof(float);
    if (inBytes > ctx.limits().maxStorageBufferRange) {
        return Status::error(StatusCode::OutOfRange, "VkAfrTrainer: training set inputs (" + std::to_string(inBytes) +
                                                         " bytes) exceed maxStorageBufferRange");
    }
    for (auto [dst, data, bytes] : {std::tuple{&impl->setInputs, static_cast<const void*>(s.inputs.data()), inBytes},
                                    std::tuple{&impl->setTargets, static_cast<const void*>(s.targets.data()), tgtBytes}}) {
        auto r = uploadDeviceLocal(ctx, queue, pool, data, bytes);
        if (!r) {
            return r.status();
        }
        *dst = std::move(r).value();
        impl->datasetBytes += dst->size();
    }
    auto devBuf = [&](GpuBuffer& dst, uint64_t bytes) -> Status {
        auto r = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r) {
            return r.status();
        }
        dst = std::move(r).value();
        return Status::success();
    };
    if (auto st = devBuf(impl->batchInputs, static_cast<uint64_t>(impl->n) * kNetworkInputDim * sizeof(float)); !st) return st;
    if (auto st = devBuf(impl->batchTargets, static_cast<uint64_t>(impl->n) * kNetworkOutputDim * sizeof(float)); !st) return st;
    if (auto st = devBuf(impl->dLdOutput, static_cast<uint64_t>(impl->n) * kNetworkOutputDim * sizeof(float)); !st) return st;
    auto hostBuf = [&](GpuBuffer& dst, uint64_t bytes, VkBufferUsageFlags usage) -> Status {
        auto r = GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u), usage, kHostMem);
        if (!r) {
            return r.status();
        }
        dst = std::move(r).value();
        return Status::success();
    };
    if (auto st = hostBuf(impl->windowStarts, static_cast<uint64_t>(info.maxStepsPerSubmit) * impl->W * sizeof(uint32_t),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        !st) {
        return st;
    }
    if (auto st = hostBuf(impl->lossBits, static_cast<uint64_t>(info.maxStepsPerSubmit) * sizeof(uint32_t),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        !st) {
        return st;
    }

    cynnl::vk::DescriptorArenaDesc arenaDesc{};
    arenaDesc.frameSlots = 1u;
    arenaDesc.setsPerPool = 64u;
    arenaDesc.maxBuffersPerSet = 8u;
    arenaDesc.maxImagesPerSet = 0u;
    if (auto a = cynnl::vk::DescriptorArena::create(ctx, arenaDesc); a) {
        impl->arena = std::move(a).value();
    } else {
        return a.status();
    }
    if (auto k = makeKernel(ctx, info.shaderSource, "gather_windows", "gatherWindowsMain", 5u, sizeof(GatherPc), info.pipelineCache); k) {
        impl->gatherKernel = std::move(k).value();
    } else {
        return k.status();
    }
    if (auto k = makeKernel(ctx, info.shaderSource, "velocity_loss_grad", "velocityLossGradMain", 4u, sizeof(LossPc), info.pipelineCache); k) {
        impl->lossKernel = std::move(k).value();
    } else {
        return k.status();
    }
    impl->windowScratch.resize(static_cast<size_t>(info.maxStepsPerSubmit) * impl->W);
    impl->lossScratch.resize(info.maxStepsPerSubmit);

    VkAfrTrainer t;
    t.impl_ = std::move(impl);
    return t;
}

void VkAfrTrainer::sampleWindows(std::span<uint32_t> out) noexcept {
    const auto& starts = impl_->set->windowStarts;
    for (uint32_t& w : out) {
        w = starts[impl_->rng.nextU32() % starts.size()];
    }
}

Status VkAfrTrainer::trainOnWindows(std::span<const uint32_t> windowStarts, uint32_t steps, std::span<float> losses) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: not created");
    }
    Impl& m = *impl_;
    if (steps == 0u) {
        return Status::success();
    }
    if (windowStarts.size() != static_cast<size_t>(steps) * m.W) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer::trainOnWindows: expected steps * windowsPerBatch window starts");
    }
    if (!losses.empty() && losses.size() < steps) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer::trainOnWindows: losses must hold one value per step");
    }
    for (uint32_t s : windowStarts) {
        if (static_cast<uint64_t>(s) + m.T > m.set->frameCount) {
            return Status::error(StatusCode::OutOfRange, "VkAfrTrainer: window outside the training set");
        }
    }
    for (uint32_t done = 0; done < steps;) {
        const uint32_t chunk = std::min(steps - done, m.info.maxStepsPerSubmit);
        if (auto st = m.windowStarts.uploadHost(windowStarts.data() + static_cast<size_t>(done) * m.W,
                                                static_cast<VkDeviceSize>(chunk) * m.W * sizeof(uint32_t));
            !st) {
            return st;
        }
        m.arena.beginFrame(0u); // the previous submission completed (synchronous)
        Status recordStatus = Status::success();
        if (auto st = cynnl::vk::submitOneShot(m.ctx, m.queue, m.pool, [&](VkCommandBuffer cmd) {
                m.ctx.table().vkCmdFillBuffer(cmd, m.lossBits.handle(), 0u, static_cast<VkDeviceSize>(chunk) * sizeof(uint32_t), 0u);
                m.ctx.barrierTransferToCompute(cmd);
                for (uint32_t s = 0; s < chunk && recordStatus; ++s) {
                    recordStatus = m.recordStep(cmd, s, m.W);
                }
                m.ctx.barrierToHost(cmd);
            });
            !st) {
            return st;
        }
        if (!recordStatus) {
            return recordStatus;
        }
        if (auto st = m.lossBits.downloadHost(m.lossScratch.data(), static_cast<VkDeviceSize>(chunk) * sizeof(float)); !st) {
            return st;
        }
        if (!losses.empty()) {
            std::copy_n(m.lossScratch.begin(), chunk, losses.begin() + done);
        }
        m.lastLoss = m.lossScratch[chunk - 1u];
        m.steps += chunk;
        done += chunk;
    }
    return Status::success();
}

Result<float> VkAfrTrainer::train(uint32_t steps) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: not created");
    }
    Impl& m = *impl_;
    for (uint32_t done = 0; done < steps;) {
        const uint32_t chunk = std::min(steps - done, m.info.maxStepsPerSubmit);
        std::span<uint32_t> windows(m.windowScratch.data(), static_cast<size_t>(chunk) * m.W);
        sampleWindows(windows);
        if (auto st = trainOnWindows(windows, chunk); !st) {
            return st;
        }
        done += chunk;
    }
    return m.lastLoss;
}

Status VkAfrTrainer::uploadNetwork(const cynnl::CpuNetwork& network) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: not created");
    }
    return impl_->network.uploadFromCpu(impl_->queue, impl_->pool, network);
}

Status VkAfrTrainer::downloadNetwork(cynnl::CpuNetwork& network) const {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: not created");
    }
    return impl_->network.downloadToCpu(impl_->queue, impl_->pool, network);
}

Result<cynnl::CpuNetwork> VkAfrTrainer::downloadNetworkCopy() const {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: not created");
    }
    const auto& tc = impl_->info.train;
    auto net = cynnl::CpuNetwork::create(makeNetworkConfig(tc.preset, tc.seed, tc.learningRate));
    if (!net) {
        return net.status();
    }
    if (auto st = downloadNetwork(net.value()); !st) {
        return st;
    }
    return net;
}

Result<AfrModel> VkAfrTrainer::exportModel(const PostProcessConfig& post, float validationMae) const {
    auto net = downloadNetworkCopy();
    if (!net) {
        return net.status();
    }
    AfrModelInfo info;
    info.preset = impl_->info.train.preset;
    info.lookahead = impl_->set->lookahead;
    info.trainedSteps = impl_->steps;
    info.trainLoss = impl_->lastLoss;
    info.validationMae = validationMae;
    return AfrModel::fromNetwork(std::move(net).value(), info, impl_->set->normalization, post);
}

Status VkAfrTrainer::readLastBatch(VkAfrBatchSnapshot& out) const {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkAfrTrainer: not created");
    }
    const Impl& m = *impl_;
    out.inputs.resize(static_cast<size_t>(m.n) * kNetworkInputDim);
    out.targets.resize(static_cast<size_t>(m.n) * kNetworkOutputDim);
    out.outputs.resize(out.targets.size());
    out.dLdOutput.resize(out.targets.size());
    const VkDeviceSize tb = out.targets.size() * sizeof(float);
    if (auto st = downloadDevice(m.ctx, m.queue, m.pool, m.batchInputs.slice(), out.inputs.data(), out.inputs.size() * sizeof(float)); !st) return st;
    if (auto st = downloadDevice(m.ctx, m.queue, m.pool, m.batchTargets.slice(), out.targets.data(), tb); !st) return st;
    if (auto st = downloadDevice(m.ctx, m.queue, m.pool, m.network.trainOutputsBuffer(), out.outputs.data(), tb); !st) return st;
    return downloadDevice(m.ctx, m.queue, m.pool, m.dLdOutput.slice(), out.dLdOutput.data(), tb);
}

uint32_t VkAfrTrainer::stepCount() const noexcept { return impl_ ? impl_->steps : 0u; }
float VkAfrTrainer::lastLoss() const noexcept { return impl_ ? impl_->lastLoss : 0.0f; }
const AfrTrainConfig& VkAfrTrainer::config() const noexcept { return impl_->info.train; }
const AfrTrainingSet& VkAfrTrainer::trainingSet() const noexcept { return *impl_->set; }
cynnl::ExecutionBackend VkAfrTrainer::activeTrainBackend() const noexcept {
    return impl_ ? impl_->network.activeTrainBackend() : cynnl::ExecutionBackend::Auto;
}
uint64_t VkAfrTrainer::datasetDeviceBytes() const noexcept { return impl_ ? impl_->datasetBytes : 0u; }

} // namespace cynafr::vk
