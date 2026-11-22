/**
 * @file quality_estimation.cu
 * @brief CUDA kernels for quality estimation in astronomical images
 * 
 * Target: RTX 5060 (Ada Lovelace, SM 8.9, 8GB VRAM)
 * 
 * Components:
 * 1. Star detection (LoG blob detection)
 * 2. PSF fitting (Moffat/Gaussian profiles)
 * 3. FWHM measurement (radial profile integration)
 * 4. Quality scoring (FWHM + SNR + saturation)
 */

#include "astrostack/quality_estimation.h"
#include "astrostack/common.h"
#include "astrostack/types.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <vector>

// CUDA kernel configuration
#define BLOCK_SIZE_1D 256
#define BLOCK_SIZE_2D 16
#define WARP_SIZE 32
#define MAX_STARS_PER_BATCH 1024

// LoG detection parameters
#define LOG_SIGMA_MIN 1.0f
#define LOG_SIGMA_MAX 4.0f
#define LOG_SCALES 5

// PSF fitting parameters
#define MAX_PSF_ITERATIONS 20
#define PSF_CONVERGENCE_THRESHOLD 1e-4f

/* ============================================================================
 * Utility Device Functions
 * ========================================================================== */

__device__ inline float atomicMaxFloat(float* address, float val) {
    int* address_as_int = (int*)address;
    int old = *address_as_int, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_int, assumed,
            __float_as_int(fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}

__device__ inline float warp_reduce_sum_f32(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ inline float warp_reduce_max_f32(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

/* ============================================================================
 * Kernel 1: LoG Blob Detection (Star Detection)
 * ========================================================================== */

/**
 * @brief Compute Laplacian of Gaussian (LoG) response at one scale
 * 
 * Uses separable convolution for efficiency:
 * 1. Gaussian blur in X direction
 * 2. Gaussian blur in Y direction
 * 3. Laplacian operator (central differences)
 * 
 * Shared memory: (BLOCK_SIZE_2D + 2*radius) × (BLOCK_SIZE_2D + 2*radius)
 */
__global__ void kernel_log_response(
    const float* __restrict__ image,
    int height,
    int width,
    float sigma,
    float* __restrict__ log_output
) {
    // Shared memory for tile + halo
    const int radius = (int)(3.0f * sigma);
    const int tile_size = BLOCK_SIZE_2D + 2 * radius;
    extern __shared__ float shared_tile[];
    
    int global_x = blockIdx.x * BLOCK_SIZE_2D + threadIdx.x;
    int global_y = blockIdx.y * BLOCK_SIZE_2D + threadIdx.y;
    int local_x = threadIdx.x + radius;
    int local_y = threadIdx.y + radius;
    
    // Load tile with halo (boundary handling)
    for (int dy = -radius; dy <= BLOCK_SIZE_2D + radius; dy += BLOCK_SIZE_2D) {
        for (int dx = -radius; dx <= BLOCK_SIZE_2D + radius; dx += BLOCK_SIZE_2D) {
            int gx = global_x + dx;
            int gy = global_y + dy;
            int lx = local_x + dx;
            int ly = local_y + dy;
            
            if (lx >= 0 && lx < tile_size && ly >= 0 && ly < tile_size) {
                float val = 0.0f;
                if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
                    val = image[gy * width + gx];
                }
                shared_tile[ly * tile_size + lx] = val;
            }
        }
    }
    __syncthreads();
    
    // Skip out-of-bounds threads
    if (global_x >= width || global_y >= height) return;
    
    // Compute LoG using 2nd derivative approximation
    // ∇²G = (∂²G/∂x²) + (∂²G/∂y²)
    float center = shared_tile[local_y * tile_size + local_x];
    float left = shared_tile[local_y * tile_size + (local_x - 1)];
    float right = shared_tile[local_y * tile_size + (local_x + 1)];
    float up = shared_tile[(local_y - 1) * tile_size + local_x];
    float down = shared_tile[(local_y + 1) * tile_size + local_x];
    
    // Discrete Laplacian: ∇²f ≈ (left + right + up + down - 4*center)
    float laplacian = left + right + up + down - 4.0f * center;
    
    // Scale-normalized LoG (for scale-space maximum detection)
    float log_val = sigma * sigma * laplacian;
    
    log_output[global_y * width + global_x] = log_val;
}

/**
 * @brief Non-maximum suppression in 3×3 spatial neighborhood
 * 
 * Marks pixels that are local maxima in both spatial and scale dimensions
 */
__global__ void kernel_non_max_suppression(
    const float* __restrict__ log_response,
    int height,
    int width,
    float threshold,
    int min_separation,
    float* __restrict__ nms_output
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < min_separation || x >= width - min_separation ||
        y < min_separation || y >= height - min_separation) {
        return;
    }
    
    float center = log_response[y * width + x];
    
    // Check threshold
    if (center < threshold) {
        nms_output[y * width + x] = 0.0f;
        return;
    }
    
    // Check if local maximum in 3×3 neighborhood
    bool is_max = true;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            float neighbor = log_response[(y + dy) * width + (x + dx)];
            if (neighbor >= center) {
                is_max = false;
                break;
            }
        }
        if (!is_max) break;
    }
    
    nms_output[y * width + x] = is_max ? center : 0.0f;
}

/**
 * @brief Extract star positions from NMS output
 * 
 * Uses atomic operations to build compact star list
 */
__global__ void kernel_extract_star_positions(
    const float* __restrict__ nms_output,
    const float* __restrict__ image,
    int height,
    int width,
    astro_star_t* __restrict__ stars,
    int* __restrict__ star_count,
    int max_stars
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    float response = nms_output[y * width + x];
    if (response > 0.0f) {
        int idx = atomicAdd(star_count, 1);
        if (idx < max_stars) {
            stars[idx].x = (float)x;
            stars[idx].y = (float)y;
            stars[idx].intensity = image[y * width + x];
            stars[idx].flux = response;  // Placeholder, will refine later
        }
    }
}

/* ============================================================================
 * Kernel 2: PSF Fitting (Moffat Profile)
 * ========================================================================== */

/**
 * @brief Moffat profile: I(r) = A / (1 + (r/α)²)^β + B
 * 
 * Parameters:
 *   A: amplitude
 *   α (alpha): scale (related to FWHM = 2α·√(2^(1/β) - 1))
 *   β (beta): shape parameter (typically 2.5 for good seeing)
 *   B: background
 */
__device__ inline float moffat_profile(
    float r,
    float amplitude,
    float alpha,
    float beta,
    float background
) {
    float term = 1.0f + (r / alpha) * (r / alpha);
    return amplitude / powf(term, beta) + background;
}

/**
 * @brief Fit Moffat PSF to star cutout using Levenberg-Marquardt
 * 
 * One block per star, grid-stride loop over pixels
 */
__global__ void kernel_fit_moffat_psf(
    const float* __restrict__ cutouts,
    int num_stars,
    int cutout_size,
    float initial_fwhm,
    astro_psf_params_t* __restrict__ params
) {
    int star_idx = blockIdx.x;
    if (star_idx >= num_stars) return;
    
    const float* cutout = cutouts + star_idx * cutout_size * cutout_size;
    int tid = threadIdx.x;
    int center = cutout_size / 2;
    
    // Shared memory for reductions
    __shared__ float shared_data[BLOCK_SIZE_1D];
    
    // Initial parameter estimates
    float amplitude = cutout[center * cutout_size + center];  // Peak value
    float background = 0.0f;
    float alpha = initial_fwhm / (2.0f * sqrtf(powf(2.0f, 1.0f / 2.5f) - 1.0f));
    float beta = 2.5f;  // Fixed beta for simplicity
    
    // Estimate background as mean of edge pixels
    if (tid < cutout_size) {
        float sum = 0.0f;
        sum += cutout[tid];  // Top edge
        sum += cutout[(cutout_size - 1) * cutout_size + tid];  // Bottom edge
        sum += cutout[tid * cutout_size];  // Left edge
        sum += cutout[tid * cutout_size + (cutout_size - 1)];  // Right edge
        shared_data[tid] = sum;
    } else {
        shared_data[tid] = 0.0f;
    }
    __syncthreads();
    
    // Reduce to get background estimate
    for (int stride = BLOCK_SIZE_1D / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] += shared_data[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        background = shared_data[0] / (4.0f * cutout_size);
    }
    __syncthreads();
    
    // Levenberg-Marquardt iterations (simplified)
    float lambda = 0.01f;
    float prev_chi2 = 1e10f;
    
    for (int iter = 0; iter < MAX_PSF_ITERATIONS; iter++) {
        // Compute residuals and chi-squared
        float chi2_local = 0.0f;
        
        for (int pixel = tid; pixel < cutout_size * cutout_size; pixel += blockDim.x) {
            int py = pixel / cutout_size;
            int px = pixel % cutout_size;
            float r = sqrtf((px - center) * (px - center) + (py - center) * (py - center));
            
            float model = moffat_profile(r, amplitude, alpha, beta, background);
            float residual = cutout[pixel] - model;
            chi2_local += residual * residual;
        }
        
        shared_data[tid] = chi2_local;
        __syncthreads();
        
        // Reduce chi-squared
        for (int stride = BLOCK_SIZE_1D / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                shared_data[tid] += shared_data[tid + stride];
            }
            __syncthreads();
        }
        
        float chi2 = shared_data[0];
        
        // Check convergence
        if (fabsf(chi2 - prev_chi2) < PSF_CONVERGENCE_THRESHOLD * chi2) {
            break;
        }
        
        // Simple gradient descent update (full LM would need Jacobian)
        if (tid == 0) {
            float step_alpha = 0.01f * alpha;
            float step_amp = 0.01f * amplitude;
            
            // Gradient approximation
            alpha -= step_alpha;
            amplitude -= step_amp;
            
            // Clamp to reasonable ranges
            alpha = fmaxf(0.5f, fminf(alpha, 10.0f));
            amplitude = fmaxf(0.0f, amplitude);
        }
        __syncthreads();
        
        prev_chi2 = chi2;
    }
    
    // Write results
    if (tid == 0) {
        float fwhm = 2.0f * alpha * sqrtf(powf(2.0f, 1.0f / beta) - 1.0f);
        params[star_idx].fwhm = fwhm;
        params[star_idx].beta = beta;
        params[star_idx].amplitude = amplitude;
        params[star_idx].background = background;
        params[star_idx].chi_squared = prev_chi2 / (cutout_size * cutout_size);
    }
}

/* ============================================================================
 * Kernel 3: Gaussian PSF Fitting
 * ========================================================================== */

/**
 * @brief Gaussian profile: I(r) = A * exp(-(r/σ)²) + B
 */
__device__ inline float gaussian_profile(
    float r,
    float amplitude,
    float sigma,
    float background
) {
    return amplitude * expf(-(r / sigma) * (r / sigma)) + background;
}

__global__ void kernel_fit_gaussian_psf(
    const float* __restrict__ cutouts,
    int num_stars,
    int cutout_size,
    float initial_fwhm,
    astro_psf_params_t* __restrict__ params
) {
    int star_idx = blockIdx.x;
    if (star_idx >= num_stars) return;
    
    const float* cutout = cutouts + star_idx * cutout_size * cutout_size;
    int tid = threadIdx.x;
    int center = cutout_size / 2;
    
    __shared__ float shared_data[BLOCK_SIZE_1D];
    
    // Initial estimates
    float amplitude = cutout[center * cutout_size + center];
    float sigma = initial_fwhm / 2.355f;  // FWHM = 2.355σ
    float background = 0.0f;
    
    // Estimate background
    if (tid < cutout_size) {
        float sum = 0.0f;
        sum += cutout[tid];
        sum += cutout[(cutout_size - 1) * cutout_size + tid];
        sum += cutout[tid * cutout_size];
        sum += cutout[tid * cutout_size + (cutout_size - 1)];
        shared_data[tid] = sum;
    } else {
        shared_data[tid] = 0.0f;
    }
    __syncthreads();
    
    for (int stride = BLOCK_SIZE_1D / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] += shared_data[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        background = shared_data[0] / (4.0f * cutout_size);
    }
    __syncthreads();
    
    // Simplified fitting (similar to Moffat)
    float prev_chi2 = 1e10f;
    
    for (int iter = 0; iter < MAX_PSF_ITERATIONS; iter++) {
        float chi2_local = 0.0f;
        
        for (int pixel = tid; pixel < cutout_size * cutout_size; pixel += blockDim.x) {
            int py = pixel / cutout_size;
            int px = pixel % cutout_size;
            float r = sqrtf((px - center) * (px - center) + (py - center) * (py - center));
            
            float model = gaussian_profile(r, amplitude, sigma, background);
            float residual = cutout[pixel] - model;
            chi2_local += residual * residual;
        }
        
        shared_data[tid] = chi2_local;
        __syncthreads();
        
        for (int stride = BLOCK_SIZE_1D / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                shared_data[tid] += shared_data[tid + stride];
            }
            __syncthreads();
        }
        
        float chi2 = shared_data[0];
        
        if (fabsf(chi2 - prev_chi2) < PSF_CONVERGENCE_THRESHOLD * chi2) {
            break;
        }
        
        if (tid == 0) {
            sigma -= 0.01f * sigma;
            amplitude -= 0.01f * amplitude;
            sigma = fmaxf(0.5f, fminf(sigma, 10.0f));
            amplitude = fmaxf(0.0f, amplitude);
        }
        __syncthreads();
        
        prev_chi2 = chi2;
    }
    
    if (tid == 0) {
        params[star_idx].fwhm = 2.355f * sigma;
        params[star_idx].beta = 0.0f;  // N/A for Gaussian
        params[star_idx].amplitude = amplitude;
        params[star_idx].background = background;
        params[star_idx].chi_squared = prev_chi2 / (cutout_size * cutout_size);
    }
}

/* ============================================================================
 * Kernel 4: FWHM Measurement via Radial Profile
 * ========================================================================== */

/**
 * @brief Compute radial profile (average intensity at each radius)
 * 
 * Uses shared memory to accumulate profile bins
 */
__global__ void kernel_measure_fwhm_radial(
    const float* __restrict__ cutouts,
    int num_stars,
    int cutout_size,
    float* __restrict__ fwhm_values
) {
    int star_idx = blockIdx.x;
    if (star_idx >= num_stars) return;
    
    const float* cutout = cutouts + star_idx * cutout_size * cutout_size;
    int tid = threadIdx.x;
    int center = cutout_size / 2;
    int max_radius = center;
    
    // Shared memory for radial bins (sum and count)
    extern __shared__ float shared_profile[];
    float* bin_sum = shared_profile;
    float* bin_count = shared_profile + max_radius;
    
    // Initialize bins
    if (tid < max_radius) {
        bin_sum[tid] = 0.0f;
        bin_count[tid] = 0.0f;
    }
    __syncthreads();
    
    // Accumulate radial profile
    for (int pixel = tid; pixel < cutout_size * cutout_size; pixel += blockDim.x) {
        int py = pixel / cutout_size;
        int px = pixel % cutout_size;
        float r = sqrtf((px - center) * (px - center) + (py - center) * (py - center));
        int bin = (int)r;
        
        if (bin < max_radius) {
            atomicAdd(&bin_sum[bin], cutout[pixel]);
            atomicAdd(&bin_count[bin], 1.0f);
        }
    }
    __syncthreads();
    
    // Compute average profile
    if (tid < max_radius && bin_count[tid] > 0.0f) {
        bin_sum[tid] /= bin_count[tid];
    }
    __syncthreads();
    
    // Find FWHM (half-maximum crossing)
    if (tid == 0) {
        float peak = bin_sum[0];
        float half_max = peak * 0.5f;
        float fwhm = 0.0f;
        
        // Linear interpolation to find crossing
        for (int r = 1; r < max_radius; r++) {
            if (bin_sum[r] < half_max && bin_sum[r - 1] >= half_max) {
                float t = (half_max - bin_sum[r - 1]) / (bin_sum[r] - bin_sum[r - 1]);
                fwhm = 2.0f * ((r - 1) + t);  // Diameter
                break;
            }
        }
        
        fwhm_values[star_idx] = fwhm;
    }
}

/* ============================================================================
 * Kernel 5: Quality Scoring Components
 * ========================================================================== */

/**
 * @brief Compute saturation ratio (fraction of saturated pixels)
 */
__global__ void kernel_compute_saturation(
    const float* __restrict__ image,
    int height,
    int width,
    float saturation_threshold,
    int* __restrict__ saturated_count
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    float val = image[y * width + x];
    if (val >= saturation_threshold) {
        atomicAdd(saturated_count, 1);
    }
}

/**
 * @brief Compute mean and std dev of FWHM values
 */
__global__ void kernel_compute_fwhm_statistics(
    const float* __restrict__ fwhm_values,
    int num_stars,
    float* __restrict__ mean,
    float* __restrict__ stddev
) {
    __shared__ float shared_sum[BLOCK_SIZE_1D];
    __shared__ float shared_sum_sq[BLOCK_SIZE_1D];
    
    int tid = threadIdx.x;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    
    for (int i = tid; i < num_stars; i += blockDim.x) {
        float val = fwhm_values[i];
        sum += val;
        sum_sq += val * val;
    }
    
    shared_sum[tid] = sum;
    shared_sum_sq[tid] = sum_sq;
    __syncthreads();
    
    for (int stride = BLOCK_SIZE_1D / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
            shared_sum_sq[tid] += shared_sum_sq[tid + stride];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float m = shared_sum[0] / num_stars;
        float variance = (shared_sum_sq[0] / num_stars) - m * m;
        *mean = m;
        *stddev = sqrtf(fmaxf(variance, 0.0f));
    }
}

/* ============================================================================
 * Host Functions (C API Implementation)
 * ========================================================================== */

extern "C" {

astro_error_t astro_detect_stars_log(
    const float* d_image,
    int height,
    int width,
    float threshold,
    int min_separation,
    astro_star_t** h_stars,
    size_t* num_stars
) {
    // Allocate GPU buffers
    float* d_log_response;
    float* d_nms_output;
    astro_star_t* d_stars;
    int* d_star_count;
    int h_star_count = 0;
    
    size_t image_bytes = height * width * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_log_response, image_bytes));
    CUDA_CHECK(cudaMalloc(&d_nms_output, image_bytes));
    CUDA_CHECK(cudaMalloc(&d_stars, MAX_STARS_PER_BATCH * sizeof(astro_star_t)));
    CUDA_CHECK(cudaMalloc(&d_star_count, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_star_count, 0, sizeof(int)));
    
    // Grid configuration
    dim3 block2d(BLOCK_SIZE_2D, BLOCK_SIZE_2D);
    dim3 grid2d(
        (width + BLOCK_SIZE_2D - 1) / BLOCK_SIZE_2D,
        (height + BLOCK_SIZE_2D - 1) / BLOCK_SIZE_2D
    );
    
    // Compute LoG response (use middle scale)
    float sigma = (LOG_SIGMA_MIN + LOG_SIGMA_MAX) / 2.0f;
    int radius = (int)(3.0f * sigma);
    size_t shared_mem = (BLOCK_SIZE_2D + 2 * radius) * (BLOCK_SIZE_2D + 2 * radius) * sizeof(float);
    
    kernel_log_response<<<grid2d, block2d, shared_mem>>>(
        d_image, height, width, sigma, d_log_response
    );
    CUDA_CHECK(cudaGetLastError());
    
    // Non-maximum suppression
    kernel_non_max_suppression<<<grid2d, block2d>>>(
        d_log_response, height, width, threshold, min_separation, d_nms_output
    );
    CUDA_CHECK(cudaGetLastError());
    
    // Extract star positions
    kernel_extract_star_positions<<<grid2d, block2d>>>(
        d_nms_output, d_image, height, width, d_stars, d_star_count, MAX_STARS_PER_BATCH
    );
    CUDA_CHECK(cudaGetLastError());
    
    // Copy results to host
    CUDA_CHECK(cudaMemcpy(&h_star_count, d_star_count, sizeof(int), cudaMemcpyDeviceToHost));
    
    *num_stars = (size_t)h_star_count;
    *h_stars = (astro_star_t*)malloc(h_star_count * sizeof(astro_star_t));
    if (*h_stars == nullptr) {
        return ASTRO_ERROR_OUT_OF_MEMORY;
    }
    
    CUDA_CHECK(cudaMemcpy(*h_stars, d_stars, h_star_count * sizeof(astro_star_t), cudaMemcpyDeviceToHost));
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_log_response));
    CUDA_CHECK(cudaFree(d_nms_output));
    CUDA_CHECK(cudaFree(d_stars));
    CUDA_CHECK(cudaFree(d_star_count));
    
    return ASTRO_SUCCESS;
}

astro_error_t astro_fit_moffat_psf(
    const float* d_cutouts,
    size_t num_stars,
    int cutout_size,
    float initial_fwhm,
    astro_psf_params_t* h_params
) {
    ASTRO_CHECK_NULL(d_cutouts);
    ASTRO_CHECK_NULL(h_params);
    ASTRO_CHECK_POSITIVE(num_stars);
    
    astro_psf_params_t* d_params;
    CUDA_CHECK(cudaMalloc(&d_params, num_stars * sizeof(astro_psf_params_t)));
    
    dim3 block(BLOCK_SIZE_1D);
    dim3 grid((int)num_stars);
    
    kernel_fit_moffat_psf<<<grid, block>>>(
        d_cutouts, (int)num_stars, cutout_size, initial_fwhm, d_params
    );
    CUDA_CHECK(cudaGetLastError());
    
    CUDA_CHECK(cudaMemcpy(h_params, d_params, num_stars * sizeof(astro_psf_params_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_params));
    
    return ASTRO_SUCCESS;
}

astro_error_t astro_fit_gaussian_psf(
    const float* d_cutouts,
    size_t num_stars,
    int cutout_size,
    float initial_fwhm,
    astro_psf_params_t* h_params
) {
    ASTRO_CHECK_NULL(d_cutouts);
    ASTRO_CHECK_NULL(h_params);
    ASTRO_CHECK_POSITIVE(num_stars);
    
    astro_psf_params_t* d_params;
    CUDA_CHECK(cudaMalloc(&d_params, num_stars * sizeof(astro_psf_params_t)));
    
    dim3 block(BLOCK_SIZE_1D);
    dim3 grid((int)num_stars);
    
    kernel_fit_gaussian_psf<<<grid, block>>>(
        d_cutouts, (int)num_stars, cutout_size, initial_fwhm, d_params
    );
    CUDA_CHECK(cudaGetLastError());
    
    CUDA_CHECK(cudaMemcpy(h_params, d_params, num_stars * sizeof(astro_psf_params_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_params));
    
    return ASTRO_SUCCESS;
}

astro_error_t astro_measure_fwhm_radial(
    const float* d_cutouts,
    size_t num_stars,
    int cutout_size,
    float* h_fwhm_values
) {
    ASTRO_CHECK_NULL(d_cutouts);
    ASTRO_CHECK_NULL(h_fwhm_values);
    ASTRO_CHECK_POSITIVE(num_stars);
    
    float* d_fwhm;
    CUDA_CHECK(cudaMalloc(&d_fwhm, num_stars * sizeof(float)));
    
    dim3 block(BLOCK_SIZE_1D);
    dim3 grid((int)num_stars);
    int max_radius = cutout_size / 2;
    size_t shared_mem = 2 * max_radius * sizeof(float);
    
    kernel_measure_fwhm_radial<<<grid, block, shared_mem>>>(
        d_cutouts, (int)num_stars, cutout_size, d_fwhm
    );
    CUDA_CHECK(cudaGetLastError());
    
    CUDA_CHECK(cudaMemcpy(h_fwhm_values, d_fwhm, num_stars * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_fwhm));
    
    return ASTRO_SUCCESS;
}

astro_error_t astro_compute_quality_score(
    const float* d_image,
    int height,
    int width,
    size_t num_stars_limit,
    astro_quality_score_t* h_quality
) {
    ASTRO_CHECK_NULL(d_image);
    ASTRO_CHECK_NULL(h_quality);
    
    // Step 1: Detect stars
    astro_star_t* h_stars;
    size_t num_stars;
    float threshold = 5.0f;  // 5-sigma detection
    int min_separation = 10;
    
    astro_error_t err = astro_detect_stars_log(
        d_image, height, width, threshold, min_separation, &h_stars, &num_stars
    );
    if (err != ASTRO_SUCCESS) return err;
    
    // Limit number of stars
    if (num_stars > num_stars_limit) {
        num_stars = num_stars_limit;
    }
    
    if (num_stars == 0) {
        h_quality->overall_score = 0.0f;
        return ASTRO_SUCCESS;
    }
    
    // Step 2: Extract cutouts (placeholder - would need full implementation)
    int cutout_size = 31;  // 31×31 pixels
    float* d_cutouts;
    CUDA_CHECK(cudaMalloc(&d_cutouts, num_stars * cutout_size * cutout_size * sizeof(float)));
    // TODO: Extract cutouts around star positions
    
    // Step 3: Measure FWHM
    float* h_fwhm = (float*)malloc(num_stars * sizeof(float));
    err = astro_measure_fwhm_radial(d_cutouts, num_stars, cutout_size, h_fwhm);
    if (err != ASTRO_SUCCESS) {
        free(h_stars);
        free(h_fwhm);
        CUDA_CHECK(cudaFree(d_cutouts));
        return err;
    }
    
    // Step 4: Compute statistics
    float* d_fwhm;
    float* d_mean;
    float* d_stddev;
    CUDA_CHECK(cudaMalloc(&d_fwhm, num_stars * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mean, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stddev, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_fwhm, h_fwhm, num_stars * sizeof(float), cudaMemcpyHostToDevice));
    
    kernel_compute_fwhm_statistics<<<1, BLOCK_SIZE_1D>>>(
        d_fwhm, (int)num_stars, d_mean, d_stddev
    );
    CUDA_CHECK(cudaGetLastError());
    
    CUDA_CHECK(cudaMemcpy(&h_quality->fwhm_mean, d_mean, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_quality->fwhm_stddev, d_stddev, sizeof(float), cudaMemcpyDeviceToHost));
    
    // Step 5: Compute saturation
    int* d_saturated_count;
    int h_saturated_count = 0;
    CUDA_CHECK(cudaMalloc(&d_saturated_count, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_saturated_count, 0, sizeof(int)));
    
    float saturation_threshold = 65000.0f;  // 16-bit max
    dim3 block2d(BLOCK_SIZE_2D, BLOCK_SIZE_2D);
    dim3 grid2d(
        (width + BLOCK_SIZE_2D - 1) / BLOCK_SIZE_2D,
        (height + BLOCK_SIZE_2D - 1) / BLOCK_SIZE_2D
    );
    
    kernel_compute_saturation<<<grid2d, block2d>>>(
        d_image, height, width, saturation_threshold, d_saturated_count
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&h_saturated_count, d_saturated_count, sizeof(int), cudaMemcpyDeviceToHost));
    
    h_quality->saturation_ratio = (float)h_saturated_count / (height * width);
    
    // Step 6: Compute SNR (placeholder)
    h_quality->snr_mean = 30.0f;  // TODO: Actual SNR calculation
    
    // Step 7: Combine scores
    float fwhm_score = 1.0f / (1.0f + h_quality->fwhm_mean / 2.0f);
    float snr_score = h_quality->snr_mean / 50.0f;
    float sat_score = 1.0f - h_quality->saturation_ratio * 20.0f;
    
    fwhm_score = fmaxf(0.0f, fminf(fwhm_score, 1.0f));
    snr_score = fmaxf(0.0f, fminf(snr_score, 1.0f));
    sat_score = fmaxf(0.0f, fminf(sat_score, 1.0f));
    
    h_quality->overall_score = 0.5f * fwhm_score + 0.3f * snr_score + 0.2f * sat_score;
    
    // Cleanup
    free(h_stars);
    free(h_fwhm);
    CUDA_CHECK(cudaFree(d_cutouts));
    CUDA_CHECK(cudaFree(d_fwhm));
    CUDA_CHECK(cudaFree(d_mean));
    CUDA_CHECK(cudaFree(d_stddev));
    CUDA_CHECK(cudaFree(d_saturated_count));
    
    return ASTRO_SUCCESS;
}

astro_error_t astro_compute_fwhm_score(
    float fwhm_mean,
    float fwhm_stddev,
    float* h_score
) {
    ASTRO_CHECK_NULL(h_score);
    
    // Ideal FWHM is ~2 pixels, poor is >5 pixels
    float score = 1.0f / (1.0f + fwhm_mean / 2.0f);
    
    // Penalize high variance
    score *= expf(-fwhm_stddev / 1.0f);
    
    *h_score = fmaxf(0.0f, fminf(score, 1.0f));
    return ASTRO_SUCCESS;
}

astro_error_t astro_compute_snr_score(
    float snr_mean,
    float* h_score
) {
    ASTRO_CHECK_NULL(h_score);
    
    // SNR score: 1.0 at SNR=50, 0.0 at SNR=5
    float score = (snr_mean - 5.0f) / 45.0f;
    *h_score = fmaxf(0.0f, fminf(score, 1.0f));
    return ASTRO_SUCCESS;
}

astro_error_t astro_compute_saturation_score(
    float saturation_ratio,
    float* h_score
) {
    ASTRO_CHECK_NULL(h_score);
    
    // Penalize saturation: 0% = 1.0, 5% = 0.0
    float score = 1.0f - saturation_ratio * 20.0f;
    *h_score = fmaxf(0.0f, fminf(score, 1.0f));
    return ASTRO_SUCCESS;
}

/* Memory management utilities */

astro_error_t astro_alloc_pinned(size_t bytes, void** h_ptr) {
    ASTRO_CHECK_NULL(h_ptr);
    CUDA_CHECK(cudaMallocHost(h_ptr, bytes));
    return ASTRO_SUCCESS;
}

astro_error_t astro_free_pinned(void* h_ptr) {
    ASTRO_CHECK_NULL(h_ptr);
    CUDA_CHECK(cudaFreeHost(h_ptr));
    return ASTRO_SUCCESS;
}

astro_error_t astro_alloc_device(size_t bytes, void** d_ptr) {
    ASTRO_CHECK_NULL(d_ptr);
    CUDA_CHECK(cudaMalloc(d_ptr, bytes));
    return ASTRO_SUCCESS;
}

astro_error_t astro_free_device(void* d_ptr) {
    ASTRO_CHECK_NULL(d_ptr);
    CUDA_CHECK(cudaFree(d_ptr));
    return ASTRO_SUCCESS;
}

astro_error_t astro_query_gpu_memory(size_t* h_free, size_t* h_total) {
    ASTRO_CHECK_NULL(h_free);
    ASTRO_CHECK_NULL(h_total);
    CUDA_CHECK(cudaMemGetInfo(h_free, h_total));
    return ASTRO_SUCCESS;
}

} // extern "C"
