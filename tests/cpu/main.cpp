// Copyright (c) 2026 CyNAFR Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "cynnl/core/executor.hpp"

int main(int argc, char** argv) {
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int res = context.run();
    cynnl::shutdownThreadPool();
    return res;
}
