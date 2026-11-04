#ifndef ASTROSTACK_COMMON_H
#define ASTROSTACK_COMMON_H

#ifdef __cplusplus
#include <cstdint>
#include <cstddef>
#else
#include <stdint.h>
#include <stddef.h>
#endif
#include <stdio.h>

// Platform detection
#ifdef _WIN32
    #define ASTROSTACK_WINDOWS
    #ifdef ASTROSTACK_CORE_EXPORTS
        #define ASTROSTACK_API __declspec(dllexport)
    #else
        #define ASTROSTACK_API __declspec(dllimport)
    #endif
#else
    #define ASTROSTACK_API __attribute__((visibility("default")))
#endif

// CUDA macros
#ifdef __CUDACC__
    #define ASTROSTACK_HOST_DEVICE __host__ __device__
    #define ASTROSTACK_DEVICE __device__
    #define ASTROSTACK_HOST __host__
    #define ASTROSTACK_KERNEL __global__
#else
    #define ASTROSTACK_HOST_DEVICE
    #define ASTROSTACK_DEVICE
    #define ASTROSTACK_HOST
    #define ASTROSTACK_KERNEL
#endif

#ifdef __cplusplus
// Common C++ type definitions
namespace astrostack {

// Floating-point types
using float32_t = float;
using float64_t = double;

// Integer types
using int32_t = std::int32_t;
using uint32_t = std::uint32_t;
using int64_t = std::int64_t;
using uint64_t = std::uint64_t;

// Error codes
enum class ErrorCode : int32_t {
    SUCCESS = 0,
    INVALID_ARGUMENT = 1,
    OUT_OF_MEMORY = 2,
    CUDA_ERROR = 3,
    INVALID_SHAPE = 4,
    INVALID_DTYPE = 5,
    FILE_IO_ERROR = 6,
    NOT_IMPLEMENTED = 7,
    RUNTIME_ERROR = 8
};

// Device types
enum class Device : int32_t {
    CPU = 0,
    CUDA = 1
};

// Data types
enum class DType : int32_t {
    FLOAT32 = 0,
    FLOAT64 = 1,
    INT32 = 2,
    UINT32 = 3,
    INT64 = 4,
    UINT64 = 5
};

// Tile region structure
struct TileRegion {
    int32_t y_start;
    int32_t y_end;
    int32_t x_start;
    int32_t x_end;
    int32_t image_height;
    int32_t image_width;
    
    ASTROSTACK_HOST_DEVICE int32_t height() const {
        return y_end - y_start;
    }
    
    ASTROSTACK_HOST_DEVICE int32_t width() const {
        return x_end - x_start;
    }
    
    ASTROSTACK_HOST_DEVICE size_t size() const {
        return static_cast<size_t>(height()) * static_cast<size_t>(width());
    }
};

// Array descriptor
struct ArrayDescriptor {
    void* data;
    TileRegion region;
    DType dtype;
    Device device;
    int32_t channels;
    
    size_t element_size() const;
    size_t total_bytes() const;
};

} // namespace astrostack
#endif

// Utility macros
#define ASTROSTACK_STRINGIFY(x) #x
#define ASTROSTACK_TOSTRING(x) ASTROSTACK_STRINGIFY(x)

// Version information
#define ASTROSTACK_VERSION_MAJOR 0
#define ASTROSTACK_VERSION_MINOR 1
#define ASTROSTACK_VERSION_PATCH 0
#define ASTROSTACK_VERSION_STRING \
    ASTROSTACK_TOSTRING(ASTROSTACK_VERSION_MAJOR) "." \
    ASTROSTACK_TOSTRING(ASTROSTACK_VERSION_MINOR) "." \
    ASTROSTACK_TOSTRING(ASTROSTACK_VERSION_PATCH)

// Debug macros
#ifdef NDEBUG
    #define ASTROSTACK_ASSERT(condition, message) ((void)0)
#else
    #include <cassert>
    #define ASTROSTACK_ASSERT(condition, message) \
        assert((condition) && (message))
#endif

// CUDA error checking
#ifdef __CUDACC__
    #define ASTROSTACK_CUDA_CHECK(call) \
        do { \
            cudaError_t error = (call); \
            if (error != cudaSuccess) { \
                throw std::runtime_error( \
                    std::string("CUDA error at ") + __FILE__ + ":" + \
                    std::to_string(__LINE__) + " - " + \
                    cudaGetErrorString(error)); \
            } \
        } while(0)
#else
    #define ASTROSTACK_CUDA_CHECK(call) ((void)0)
#endif

// Memory alignment
#define ASTROSTACK_ALIGN(x, a) (((x) + ((a) - 1)) & ~((a) - 1))
#define ASTROSTACK_CACHE_LINE_SIZE 64

#ifndef ASTRO_LOG_ERROR
#define ASTRO_LOG_ERROR(message) \
    do { fprintf(stderr, "AstroStack native error: %s\n", (message)); } while (0)
#endif

// Thread block sizes for CUDA
#define ASTROSTACK_CUDA_BLOCK_SIZE_1D 256
#define ASTROSTACK_CUDA_BLOCK_SIZE_2D_X 16
#define ASTROSTACK_CUDA_BLOCK_SIZE_2D_Y 16

#endif // ASTROSTACK_COMMON_H
