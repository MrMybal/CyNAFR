---
id: morphing
title: Apply facial morph targets
description: Deform positions and normals on CPU or with the host's Vulkan device.
section: Manual
parent: overview
order: 40
revision: 2
---

## Prepare the rig {#rig}

Provide a `MorphMesh` with base positions/normals and 52 target deltas in the canonical ARKit
order. Use `arkitChannelNames()` to map your rig by name rather than assuming an exporter order.
Weights are 52 floats in [0, 1]; a NaN or infinite one counts as 0, on the CPU and the GPU.
`applyMorphCpu` is the CPU reference for deformation.

## Vulkan integration {#gpu}

Link `cynafr::vk`. The host supplies a `cynnl::vk::VkContext` built from its existing device,
a compatible queue/command pool and a mesh. Check every returned `Result` or `Status`.

```cpp
#include <cynafr/vk/facial_morph.hpp>

auto created = cynafr::vk::VkFacialMorph::create(ctx, queue, pool, mesh,
    {.normalMode = cynafr::MorphNormalMode::BlendDeltas, .weightSlots = 3});
// After checking created:
auto morph = std::move(created).value();
// Reuse a slot only after its previous GPU use has completed.
auto written = morph.setWeights(frameSlot, frame.weights);
auto recorded = morph.recordApply(cmd, frameSlot);
// Bind morph.outputPositions() / morph.outputNormals() in the host renderer.
```

`create` uploads mesh data synchronously. Each host-visible weight slot holds 208 bytes.
CyNAFR does not create a Vulkan instance or device. For weights written by a GPU pass, use
`recordApply(cmd, BufferSlice)` with a buffer containing 52 floats.

## Normal modes and synchronization {#normals}

`BlendDeltas` blends the supplied normal deltas in one compute pass. `Recompute` uses three
passes: morph positions, compute face normals and gather smooth vertex normals through
vertex-to-triangle adjacency. The gather is deterministic and uses no atomics.

Wait for a slot's previous GPU reads before overwriting it on the CPU. `recordApply` records
barriers before output overwrite and after compute writes for later reads. The host still owns
queue submissions, fences, command-buffer lifetime and synchronization between queues.
Output buffers belong to the morph object; do not destroy it while commands use them.

## Shader distribution {#shaders}

With `CYNAFR_EMBED_SPIRV=ON`, shader binaries are embedded. With it OFF, distribute compiled
`.spv` files and supply a `SpirvLibrary` / `IShaderBinarySource`. Public Slang shaders can
`import cynafr;` from `shaders/public` and call `cynafrMorphPosition` / `cynafrMorphNormal`.
See [build options](doc:build#options) and [performance](doc:performance#morphing).
