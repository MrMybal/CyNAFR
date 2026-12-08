---
id: build
title: Build and integrate
description: Configure CPU or Vulkan targets and link CyNAFR into a C++ host.
section: Manual
parent: overview
order: 10
revision: 1
---

## Requirements {#requirements}

Use CMake 3.23+, a C++20 compiler and CyNNL ≥ 0.4.0 compatible with its 0.4 API. The source
layout defaults to sibling `CyNAFR/` and `CyNNL/` directories. Tests use doctest 2.4.11,
preferring CyNNL's bundled header and otherwise downloading it through CMake FetchContent.
The CMake presets need CMake 3.25+ (preset schema 6) and Ninja.

## CPU build {#cpu}

```sh
cmake -S . -B build/cpu -DCYNAFR_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu --config Release
ctest --test-dir build/cpu -C Release --output-on-failure
```

For Ninja or Makefiles, set `-DCMAKE_BUILD_TYPE=Release` during configuration. With Visual Studio,
executables are under `build/cpu/Release/`; with a single-configuration generator they are
directly under `build/cpu/`. CPU-only operation requires no Vulkan SDK, GPU or Slang compiler.

## Vulkan build {#vulkan}

Install Vulkan 1.3/1.4 headers/loader support and Slang's `slangc`, then configure:

```sh
cmake -S . -B build/vk -DCYNAFR_ENABLE_VULKAN=ON -DCYNNL_DIR=../CyNNL
cmake --build build/vk --config Release
```

CyNNL finds `slangc`; set `CYNNL_SLANGC_PATH` when it is elsewhere. Shader compilation uses
`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`. A suitable Vulkan device
and driver are needed to run the GPU code. CyNAFR borrows the host's context rather than
creating a device for library integration.

## Options and targets {#options}

| Option | Default / purpose |
| --- | --- |
| `CYNAFR_ENABLE_VULKAN` | ON; build GPU morphing and training |
| `CYNAFR_EMBED_SPIRV` | ON; OFF requires distributing external `.spv` files |
| `CYNAFR_BUILD_TESTS` | ON for the top-level project |
| `CYNAFR_BUILD_BENCHMARKS` | ON for the top-level project |
| `CYNAFR_BUILD_TOOLS` | ON for the top-level project |
| `CYNAFR_WARNINGS_AS_ERRORS` | OFF; enable strict compiler diagnostics |
| `CYNAFR_USE_INSTALLED_CYNNL` | OFF; ON selects `find_package(CyNNL 0.4 CONFIG)` |

Presets: `cpu-release`, `cpu-debug`, `vk-release`, `vk-external-spirv`.
Use `cmake --preset cpu-release`, `cmake --build --preset cpu-release`, then
`ctest --preset cpu-release` in a compiler environment supporting Ninja.

| Target | Alias | Contents |
| --- | --- | --- |
| `cynafr_core` | `cynafr::core` | DSP, model, session, post-processing, WAV, CPU morphing, offline export |
| `cynafr_train` | `cynafr::train` | Dataset, loss and CPU training |
| `cynafr_vk` | `cynafr::vk` | Vulkan morphing/training and SPIR-V programs |
| `cynafr-train` | — | Training and export CLI |
| `cynafr-tests-cpu`, `cynafr-tests-vulkan`, `cynafr-bench` | — | Tests and benchmarks |

## Link a host {#host}

Set `CYNNL_DIR` before adding CyNAFR, or select an installed CyNNL package and its
`CMAKE_PREFIX_PATH`. CyNAFR consumes CyNNL without modifying it.

```cmake
set(CYNAFR_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNAFR)
target_link_libraries(my_host PRIVATE cynafr::core)
```

Use `<cynafr/core/session.hpp>` for streaming, `<cynafr/train/trainer.hpp>` for training,
and `<cynafr/vk/facial_morph.hpp>` for GPU deformation. Ship your model and the complete
`Documentation/` reader folder with an application; include external SPIR-V when embedding is disabled.
