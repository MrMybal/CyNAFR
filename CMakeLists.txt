cmake_minimum_required(VERSION 3.23)

project(CyNAFR
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Audio to Facial Rig - real-time neural lip-sync (PCM -> 52 ARKit blendshapes) on CyNNL 0.4.0 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNAFR_ENABLE_VULKAN       "Build the Vulkan 1.3/1.4 + Slang runtime (cynafr_vk)"       ON)
option(CYNAFR_EMBED_SPIRV         "Embed the compiled SPIR-V programs into cynafr_vk"          ON)
option(CYNAFR_BUILD_TESTS         "Build cynafr-tests-cpu (and cynafr-tests-vulkan)"           ${PROJECT_IS_TOP_LEVEL})
option(CYNAFR_BUILD_BENCHMARKS    "Build cynafr-bench"                                         ${PROJECT_IS_TOP_LEVEL})
option(CYNAFR_BUILD_TOOLS         "Build the cynafr-train command line tool"                   ${PROJECT_IS_TOP_LEVEL})
option(CYNAFR_WARNINGS_AS_ERRORS  "Treat compiler warnings as errors on CyNAFR targets"        OFF)

set(CYNAFR_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing the CyNAFR public Slang module (import cynafr;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# CyNNL 0.4.0 (add_subdirectory(${CYNNL_DIR}) or find_package(CyNNL 0.4 CONFIG)). CyNNL is never modified.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/FetchDeps.cmake")

file(GLOB CYNAFR_PUBLIC_SLANG_DEPS CONFIGURE_DEPENDS "${CYNAFR_PUBLIC_SLANG_DIR}/*.slang")
list(SORT CYNAFR_PUBLIC_SLANG_DEPS)

function(cynafr_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNAFR_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNAFR_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Generated <cynafr/version.hpp>
# ---------------------------------------------------------------------------
set(CYNAFR_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynafr/version.hpp.in "${CYNAFR_GENERATED_INCLUDE_DIR}/cynafr/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# cynafr_core (ALIAS cynafr::core): pure C++20, zero Vulkan, links cynnl::core
# ---------------------------------------------------------------------------
add_library(cynafr_core STATIC
    src/core/arkit.cpp
    src/core/fft.cpp
    src/core/mel.cpp
    src/core/resampler.cpp
    src/core/frontend.cpp
    src/core/features.cpp
    src/core/one_euro.cpp
    src/core/postprocess.cpp
    src/core/wav.cpp
    src/core/synth.cpp
    src/core/model.cpp
    src/core/session.cpp
    src/core/morph.cpp
    src/core/offline.cpp
)
add_library(cynafr::core ALIAS cynafr_core)
target_include_directories(cynafr_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CYNAFR_GENERATED_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>)
target_compile_features(cynafr_core PUBLIC cxx_std_20)
target_link_libraries(cynafr_core PUBLIC cynnl::core)
set_target_properties(cynafr_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)
cynafr_configure_target(cynafr_core)

# ---------------------------------------------------------------------------
# cynafr_train (ALIAS cynafr::train): synthetic dataset, L1 + velocity loss, CPU trainer
# ---------------------------------------------------------------------------
add_library(cynafr_train STATIC
    src/train/dataset.cpp
    src/train/loss.cpp
    src/train/trainer.cpp
)
add_library(cynafr::train ALIAS cynafr_train)
target_link_libraries(cynafr_train PUBLIC cynafr::core)
set_target_properties(cynafr_train PROPERTIES EXPORT_NAME train DEBUG_POSTFIX d)
cynafr_configure_target(cynafr_train)

# ---------------------------------------------------------------------------
# cynafr_vk (ALIAS cynafr::vk): VkFacialMorph + GPU batch training (Slang + Vulkan)
# ---------------------------------------------------------------------------
if(CYNAFR_ENABLE_VULKAN)
    add_subdirectory(src/vk)
endif()

set(CYNAFR_HAS_VK_HEADLESS FALSE)
if(CYNAFR_ENABLE_VULKAN AND TARGET cynafr::vk AND TARGET cynnl::vk_headless)
    set(CYNAFR_HAS_VK_HEADLESS TRUE)
endif()

# ---------------------------------------------------------------------------
# Tools / tests / benchmarks
# ---------------------------------------------------------------------------
if(CYNAFR_BUILD_TOOLS)
    add_executable(cynafr-train tools/cynafr_train.cpp)
    target_link_libraries(cynafr-train PRIVATE cynafr::train)
    if(CYNAFR_HAS_VK_HEADLESS)
        target_link_libraries(cynafr-train PRIVATE cynafr::vk cynnl::vk_headless)
        target_compile_definitions(cynafr-train PRIVATE CYNAFR_HAS_VULKAN=1)
    endif()
    cynafr_configure_target(cynafr-train)
endif()

if(CYNAFR_BUILD_TESTS)
    enable_testing()
    add_executable(cynafr-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_dsp.cpp
        tests/cpu/test_format.cpp
        tests/cpu/test_postprocess.cpp
        tests/cpu/test_loss.cpp
        tests/cpu/test_session.cpp
        tests/cpu/test_training.cpp
        tests/cpu/test_morph.cpp
    )
    target_link_libraries(cynafr-tests-cpu PRIVATE cynafr::train doctest::doctest)
    cynafr_configure_target(cynafr-tests-cpu)
    add_test(NAME cynafr-tests-cpu COMMAND cynafr-tests-cpu)

    if(CYNAFR_HAS_VK_HEADLESS)
        add_executable(cynafr-tests-vulkan
            tests/vulkan/main.cpp
            tests/vulkan/test_vk_morph.cpp
            tests/vulkan/test_vk_training.cpp
        )
        target_link_libraries(cynafr-tests-vulkan PRIVATE cynafr::vk cynafr::train cynnl::vk_headless doctest::doctest)
        target_compile_definitions(cynafr-tests-vulkan PRIVATE
            CYNAFR_TEST_SPIRV_DIR="$<TARGET_PROPERTY:cynafr_vk,CYNAFR_SPIRV_OUTPUT_DIR>")
        cynafr_configure_target(cynafr-tests-vulkan)
        add_test(NAME cynafr-tests-vulkan COMMAND cynafr-tests-vulkan)
        set_tests_properties(cynafr-tests-vulkan PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

if(CYNAFR_BUILD_BENCHMARKS)
    add_executable(cynafr-bench bench/main.cpp)
    target_link_libraries(cynafr-bench PRIVATE cynafr::train)
    if(CYNAFR_HAS_VK_HEADLESS)
        target_link_libraries(cynafr-bench PRIVATE cynafr::vk cynnl::vk_headless)
        target_compile_definitions(cynafr-bench PRIVATE CYNAFR_HAS_VULKAN=1)
    endif()
    cynafr_configure_target(cynafr-bench)
endif()
