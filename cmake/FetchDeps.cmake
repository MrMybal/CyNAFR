# Test dependency: doctest (MIT License).
# Prefers CyNNL's bundled third_party/doctest (zero network download) when available,
# otherwise falls back to FetchContent.
if(CYNAFR_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(_cynafr_bundled_doctest "")
    if(DEFINED CYNNL_DIR_ABS AND EXISTS "${CYNNL_DIR_ABS}/third_party/doctest/doctest.h")
        set(_cynafr_bundled_doctest "${CYNNL_DIR_ABS}/third_party/doctest")
    endif()

    if(_cynafr_bundled_doctest)
        add_library(cynafr_doctest INTERFACE)
        cmake_path(GET _cynafr_bundled_doctest PARENT_PATH _cynafr_doctest_inc)
        target_include_directories(cynafr_doctest SYSTEM INTERFACE "${_cynafr_doctest_inc}")
        add_library(doctest::doctest ALIAS cynafr_doctest)
        message(STATUS "CyNAFR: using bundled doctest from ${_cynafr_bundled_doctest}")
    else()
        include(FetchContent)
        FetchContent_Declare(
            doctest
            GIT_REPOSITORY https://github.com/doctest/doctest.git
            GIT_TAG        v2.4.11
            GIT_SHALLOW    TRUE
        )
        set(DOCTEST_WITH_TESTS OFF CACHE BOOL "" FORCE)
        set(DOCTEST_WITH_MAIN_IN_STATIC_LIB OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(doctest)
    endif()
endif()
