// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "vk_host.hpp"

#include "cynnl/core/executor.hpp"

#include <cstdio>
#include <memory>

namespace {
std::unique_ptr<cynnl::vk::HeadlessHost> gHost;
cynafr::vk::SpirvLibrary gLibrary;
bool gUseLibrary = false;
}

namespace cynafr::test {
cynnl::vk::HeadlessHost& vkHost() { return *gHost; }
const cynafr::vk::IShaderBinarySource* testShaderSource() { return gUseLibrary ? &gLibrary : nullptr; }
} // namespace cynafr::test

int main(int argc, char** argv) {
    if (!cynafr::vk::hasEmbeddedSpirv()) {
        // CYNAFR_EMBED_SPIRV=OFF: the host provides the programs (here: the build's .spv files).
        auto n = gLibrary.loadDirectory(CYNAFR_TEST_SPIRV_DIR, /*requireAll=*/true);
        if (!n) {
            std::fprintf(stderr, "cynafr-tests-vulkan: %s\n", n.status().message.c_str());
            return 1;
        }
        gUseLibrary = true;
        std::printf("cynafr-tests-vulkan: %u SPIR-V programs loaded from %s\n", n.value(), CYNAFR_TEST_SPIRV_DIR);
    }
    cynnl::vk::HeadlessHostOptions opts;
    opts.printDeviceSummary = true;
    auto host = cynnl::vk::HeadlessHost::create(opts);
    if (!host) {
        std::fprintf(stderr, "cynafr-tests-vulkan: no usable Vulkan device (%s): skipped\n", host.status().message.c_str());
        return 77;
    }
    gHost = std::move(host).value();
    std::printf("cynafr-tests-vulkan on %s\n", gHost->ctx().capabilities().deviceName.c_str());

    doctest::Context context;
    context.applyCommandLine(argc, argv);
    int res = context.run();
    if (gHost->validationEnabled() && gHost->validationErrorCount() > 0u) {
        std::fprintf(stderr, "Vulkan validation errors: %u (last: %s)\n", gHost->validationErrorCount(),
                     gHost->lastValidationError().c_str());
        res = res == 0 ? 1 : res;
    }
    gHost.reset();
    cynnl::shutdownThreadPool();
    return res;
}
