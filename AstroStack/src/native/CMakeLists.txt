cmake_minimum_required(VERSION 3.18)
project(astrostack_native LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA architecture for RTX 5060 (Ada Lovelace, SM 8.9)
set(CMAKE_CUDA_ARCHITECTURES 89)

# Find dependencies
find_package(Python REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${Python_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Source files
set(CORE_SOURCES
    src/statistics.c
    src/core/utils.cpp
    src/core/memory.cu
    src/cuda/statistics.cu
    src/cuda/quality_estimation.cu
    src/cuda/registration.cu
)

set(BINDINGS_SOURCES
    python_bindings/astrostack_native.cpp
)

# astrostack_core: Shared library with C and CUDA code
add_library(astrostack_core SHARED ${CORE_SOURCES})
target_include_directories(astrostack_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(astrostack_core PUBLIC
    CUDA::cudart
    CUDA::cufft
    CUDA::curand
)
target_compile_definitions(astrostack_core PUBLIC
    ASTROSTACK_CUDA_ENABLED
)
set_target_properties(astrostack_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    C_STANDARD 11
)

# astrostack_native: Python extension module
pybind11_add_module(astrostack_native ${BINDINGS_SOURCES})
target_link_libraries(astrostack_native PRIVATE
    astrostack_core
    Python::Python
)
set_target_properties(astrostack_native PROPERTIES
    OUTPUT_NAME "native"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/astrostack"
)

# Installation
install(TARGETS astrostack_core astrostack_native
    LIBRARY DESTINATION astrostack
    RUNTIME DESTINATION astrostack
)

# Enable verbose output for debugging
set(CMAKE_VERBOSE_MAKEFILE ON)

# CUDA compilation flags
target_compile_options(astrostack_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        --use_fast_math
        -Xcompiler=/W3
    >
)

# Windows-specific settings
if(WIN32)
    target_compile_definitions(astrostack_core PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
    # Ensure proper library export
    set_target_properties(astrostack_core PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
    )
endif()

# Test executable (optional)
add_executable(test_native_build test/test_build.cpp)
target_link_libraries(test_native_build astrostack_core)
