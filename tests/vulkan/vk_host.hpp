// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT
//
// The headless Vulkan device shared by the cynafr-tests-vulkan cases (cynnl::vk_headless). Exit code
// 77 (ctest SKIP_RETURN_CODE) when no Vulkan 1.3 device is available. CYNNL_VK_DEVICE=<substring>
// picks the GPU, CYNNL_VK_VALIDATION=1 enables the Khronos validation layer.

#pragma once

#include "cynafr/vk/shader_source.hpp"

#include "cynnl/vk/headless_host.hpp"

namespace cynafr::test {
cynnl::vk::HeadlessHost& vkHost();
// nullptr with embedded SPIR-V; otherwise the programs loaded from CYNAFR_TEST_SPIRV_DIR.
const cynafr::vk::IShaderBinarySource* testShaderSource();
} // namespace cynafr::test
