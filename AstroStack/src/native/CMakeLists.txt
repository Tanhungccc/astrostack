cmake_minimum_required(VERSION 3.18)
project(astrostack_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ASTROSTACK_ENABLE_CUDA "Build optional CUDA acceleration" ON)
include(CheckLanguage)
if(ASTROSTACK_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(ASTROSTACK_CUDA_ENABLED ON)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_ARCHITECTURES 89)
    else()
        message(STATUS "CUDA compiler not found; building CPU-only native extension")
        set(ASTROSTACK_CUDA_ENABLED OFF)
    endif()
else()
    set(ASTROSTACK_CUDA_ENABLED OFF)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
        "import numpy; print(numpy.get_include())"
    OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE NUMPY_RESULT
)
if(NOT NUMPY_RESULT EQUAL 0)
    message(FATAL_ERROR "NumPy is required to build the Python native extension")
endif()
if(ASTROSTACK_CUDA_ENABLED)
    find_package(CUDAToolkit REQUIRED)
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${Python_INCLUDE_DIRS}
    ${NUMPY_INCLUDE_DIR}
)
if(ASTROSTACK_CUDA_ENABLED)
    include_directories(${CUDAToolkit_INCLUDE_DIRS})
endif()

set(CORE_SOURCES
    src/statistics.c
    src/core/utils.cpp
)
if(ASTROSTACK_CUDA_ENABLED)
    list(APPEND CORE_SOURCES
        src/core/memory.cu
        src/cuda/statistics.cu
        src/cuda/quality_estimation.cu
        src/cuda/registration.cu
    )
endif()

add_library(astrostack_core SHARED ${CORE_SOURCES})
target_include_directories(astrostack_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(astrostack_core PRIVATE ASTROSTACK_CORE_EXPORTS)
set_target_properties(astrostack_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_STANDARD 11
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/astrostack"
)
if(ASTROSTACK_CUDA_ENABLED)
    target_link_libraries(astrostack_core PUBLIC
        CUDA::cudart
        CUDA::cufft
        CUDA::curand
    )
    target_compile_definitions(astrostack_core PUBLIC ASTROSTACK_CUDA_ENABLED)
    set_target_properties(astrostack_core PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    target_compile_options(astrostack_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            --expt-relaxed-constexpr
            --use_fast_math
            -Xcompiler=/W3
        >
    )
endif()

if(ASTROSTACK_CUDA_ENABLED)
    set(BINDINGS_SOURCE python_bindings/astrostack_native.cpp)
else()
    set(BINDINGS_SOURCE python_bindings/astrostack_native_cpu.cpp)
endif()
pybind11_add_module(astrostack_native ${BINDINGS_SOURCE})
target_link_libraries(astrostack_native PRIVATE
    astrostack_core
    Python::Python
)
set_target_properties(astrostack_native PROPERTIES
    OUTPUT_NAME "astrostack_native"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/astrostack"
)

install(TARGETS astrostack_core astrostack_native
    LIBRARY DESTINATION astrostack
    RUNTIME DESTINATION astrostack
)

set(CMAKE_VERBOSE_MAKEFILE ON)

if(WIN32)
    target_compile_definitions(astrostack_core PRIVATE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
    )
    set_target_properties(astrostack_core PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS ON
    )
endif()

if(ASTROSTACK_CUDA_ENABLED)
    add_executable(test_native_build test/test_build.cpp)
    target_link_libraries(test_native_build astrostack_core)
endif()
