#include "astrostack/common.h"
#include <cuda_runtime.h>
#include <iostream>

namespace astrostack {

// Implementation of ArrayDescriptor methods
size_t ArrayDescriptor::element_size() const {
    switch (dtype) {
        case DType::FLOAT32: return sizeof(float32_t);
        case DType::FLOAT64: return sizeof(float64_t);
        case DType::INT32: return sizeof(int32_t);
        case DType::UINT32: return sizeof(uint32_t);
        case DType::INT64: return sizeof(int64_t);
        case DType::UINT64: return sizeof(uint64_t);
        default: return 0;
    }
}

size_t ArrayDescriptor::total_bytes() const {
    return region.size() * channels * element_size();
}

// Simple CUDA kernel for testing
__global__ void test_kernel(float* data, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] *= 2.0f;
    }
}

// Test function that uses CUDA
ASTROSTACK_API bool cuda_available() {
    int device_count = 0;
    cudaError_t error = cudaGetDeviceCount(&device_count);
    return (error == cudaSuccess && device_count > 0);
}

ASTROSTACK_API void test_cuda_multiply(float* host_data, size_t n) {
    if (!cuda_available()) {
        throw std::runtime_error("CUDA not available");
    }
    
    float* device_data = nullptr;
    size_t bytes = n * sizeof(float);
    
    ASTROSTACK_CUDA_CHECK(cudaMalloc(&device_data, bytes));
    ASTROSTACK_CUDA_CHECK(cudaMemcpy(device_data, host_data, bytes, cudaMemcpyHostToDevice));
    
    int block_size = ASTROSTACK_CUDA_BLOCK_SIZE_1D;
    int grid_size = (n + block_size - 1) / block_size;
    test_kernel<<<grid_size, block_size>>>(device_data, n);
    
    ASTROSTACK_CUDA_CHECK(cudaGetLastError());
    ASTROSTACK_CUDA_CHECK(cudaDeviceSynchronize());
    ASTROSTACK_CUDA_CHECK(cudaMemcpy(host_data, device_data, bytes, cudaMemcpyDeviceToHost));
    ASTROSTACK_CUDA_CHECK(cudaFree(device_data));
}

} // namespace astrostack
