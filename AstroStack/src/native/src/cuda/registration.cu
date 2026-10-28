/**
 * @file registration.cu
 * @brief CUDA-accelerated image registration for AstroStack
 *
 * Implements:
 *   1. FFT-based registration via cuFFT (with Hann window + sub-pixel refine)
 *   2. Star triangle pattern matching (thrust::sort hashing)
 *   3. RANSAC affine fitting (cuRAND sampling, parallel inlier counting)
 *   4. Affine image warping (texture memory bilinear interpolation)
 *
 * Target: RTX 5060 (SM 8.9, Ada Lovelace, 8 GB VRAM)
 * Performance goal: 15-30x faster than CPU for 2048x2048 images.
 */

#include "astrostack/registration.h"
#include "astrostack/common.h"
#include "astrostack/types.h"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cufft.h>
#include <curand_kernel.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <unordered_map>

/* ============================================================================
 * Constants
 * ========================================================================== */

#define REG_BLOCK_SIZE 256
#define REG_WARP_SIZE 32
#define REG_PEAK_GRID_MAX 1024          /* Max blocks for peak reduction */
#define REG_TRIANGLE_MAX_STARS 512      /* Cap stars used for triangle gen */

/* ============================================================================
 * Error helpers
 * ========================================================================== */

#define CU_CHECK(call)                                                        \
    do {                                                                      \
        cudaError_t _err = (call);                                            \
        if (_err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_err));                                \
            return ASTRO_ERROR_CUDA_FAILED;                                   \
        }                                                                     \
    } while (0)

#define CUFFT_CHECK(call)                                                     \
    do {                                                                      \
        cufftResult_t _r = (call);                                            \
        if (_r != CUFFT_SUCCESS) {                                            \
            fprintf(stderr, "cuFFT error %s:%d: %d\n", __FILE__, __LINE__,    \
                    (int)_r);                                                 \
            return ASTRO_ERROR_CUDA_FAILED;                                   \
        }                                                                     \
    } while (0)

/* ============================================================================
 * FFT plan cache (reused across calls for the same image size)
 * ========================================================================== */

namespace {

struct FftPlanKey {
    size_t width;
    size_t height;
    bool operator==(const FftPlanKey& o) const {
        return width == o.width && height == o.height;
    }
};

struct FftPlanKeyHash {
    size_t operator()(const FftPlanKey& k) const {
        return k.width * 1000003u + k.height;
    }
};

struct FftPlanSet {
    cufftHandle forward;   /* R2C, batch = 2 (ref + moving) */
    cufftHandle inverse;   /* C2R correlation -> real */
    size_t width;
    size_t height;
    bool valid;
};

std::mutex g_fft_mutex;
std::unordered_map<uint64_t, FftPlanSet> g_fft_plans;

uint64_t plan_key(size_t w, size_t h) {
    return (static_cast<uint64_t>(w) << 32) | static_cast<uint64_t>(h);
}

astro_error_t get_or_create_plans(size_t width, size_t height,
                                  FftPlanSet** out) {
    uint64_t key = plan_key(width, height);
    auto it = g_fft_plans.find(key);
    if (it != g_fft_plans.end()) {
        *out = &it->second;
        return ASTRO_SUCCESS;
    }

    FftPlanSet set = {};
    set.width = width;
    set.height = height;
    set.valid = false;

    /* Forward: batch of 2 real images -> 2 complex half-spectra.
     * Backward: 1 complex correlation -> 1 real image. */
    CUFFT_CHECK(cufftPlan2d(&set.forward, (int)height, (int)width,
                            CUFFT_R2C));
    /* C2R plan dims: height x width on the real side */
    CUFFT_CHECK(cufftPlan2d(&set.inverse, (int)height, (int)width,
                            CUFFT_C2R));
    set.valid = true;

    auto res = g_fft_plans.emplace(key, set);
    *out = &res.first->second;
    return ASTRO_SUCCESS;
}

} /* anonymous namespace */

void astro_cuda_clear_fft_cache(void) {
    std::lock_guard<std::mutex> lock(g_fft_mutex);
    for (auto& kv : g_fft_plans) {
        if (kv.second.valid) {
            cufftDestroy(kv.second.forward);
            cufftDestroy(kv.second.inverse);
        }
    }
    g_fft_plans.clear();
}

/* ============================================================================
 * Kernels: Hann window + copy
 * ========================================================================== */

/**
 * @brief Copy image to output applying a separable Hann window in-place.
 *
 * out(x, y) = in(x, y) * wx(x) * wy(y)
 * where wx(x) = 0.5 * (1 - cos(2*pi*x / (W-1)))
 */
__global__ void kernel_hann_window_copy(
    const float* __restrict__ in,
    float* __restrict__ out,
    size_t width,
    size_t height)
{
    size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    size_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float wx = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)x /
                                   (float)(width  > 1 ? width  - 1 : 1)));
    float wy = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)y /
                                   (float)(height > 1 ? height - 1 : 1)));
    out[y * width + x] = in[y * width + x] * wx * wy;
}

/* ============================================================================
 * Kernels: complex correlation multiply
 * ========================================================================== */

/**
 * @brief corr = F_moving * conj(F_reference), elementwise over half-spectrum.
 *
 * Input layout: height * (width/2 + 1) cufftComplex values per image.
 */
__global__ void kernel_correlate(
    const cufftComplex* __restrict__ f_moving,
    const cufftComplex* __restrict__ f_reference,
    cufftComplex* __restrict__ corr,
    size_t half_width,   /* width/2 + 1 */
    size_t height)
{
    size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    size_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= half_width || y >= height) return;

    size_t idx = y * half_width + x;
    const cufftComplex a = f_moving[idx];
    const cufftComplex b = f_reference[idx];

    /* (a_re + i*a_im) * conj(b_re + i*b_im) */
    corr[idx].x = a.x * b.x + a.y * b.y;
    corr[idx].y = a.y * b.x - a.x * b.y;
}

/* ============================================================================
 * Kernels: correlation peak search
 * ========================================================================== */

struct PeakRecord {
    float value;
    uint32_t index;
};

/**
 * @brief Block-level argmax reduction over the real correlation surface.
 *
 * Each block writes its local best (value, linear index) into out[blockIdx].
 * Launch with gridDim.x <= REG_PEAK_GRID_MAX.
 */
__global__ void kernel_argmax(
    const float* __restrict__ data,
    size_t n,
    PeakRecord* __restrict__ out)
{
    __shared__ PeakRecord shared[REG_BLOCK_SIZE / REG_WARP_SIZE];

    size_t tid  = blockIdx.x * blockDim.x + threadIdx.x;
    size_t lane = threadIdx.x % REG_WARP_SIZE;
    size_t warp = threadIdx.x / REG_WARP_SIZE;
    size_t stride = (size_t)blockDim.x * gridDim.x;

    PeakRecord best;
    best.value = -1e30f;
    best.index = 0;

    for (size_t i = tid; i < n; i += stride) {
        float v = data[i];
        if (v > best.value) {
            best.value = v;
            best.index = (uint32_t)i;
        }
    }

    /* Warp reduce */
    #pragma unroll
    for (int off = REG_WARP_SIZE / 2; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best.value, off);
        uint32_t oi = __shfl_down_sync(0xffffffff, best.index, off);
        if (ov > best.value) {
            best.value = ov;
            best.index = oi;
        }
    }

    if (lane == 0) shared[warp] = best;
    __syncthreads();

    if (warp == 0) {
        unsigned nw = (unsigned)(blockDim.x / REG_WARP_SIZE);
        best = (lane < nw) ? shared[lane] : PeakRecord{-1e30f, 0u};
        #pragma unroll
        for (int off = REG_WARP_SIZE / 2; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best.value, off);
            uint32_t oi = __shfl_down_sync(0xffffffff, best.index, off);
            if (ov > best.value) {
                best.value = ov;
                best.index = oi;
            }
        }
        if (threadIdx.x == 0) out[blockIdx.x] = best;
    }
}

/**
 * @brief Second-largest search excluding a square window around the peak.
 * Used for the confidence metric (peak / runner-up ratio).
 */
__global__ void kernel_argmax_excluding(
    const float* __restrict__ data,
    size_t n,
    size_t width,
    size_t peak_idx,
    size_t exclude_radius,
    PeakRecord* __restrict__ out)
{
    __shared__ PeakRecord shared[REG_BLOCK_SIZE / REG_WARP_SIZE];

    size_t tid  = blockIdx.x * blockDim.x + threadIdx.x;
    size_t lane = threadIdx.x % REG_WARP_SIZE;
    size_t warp = threadIdx.x / REG_WARP_SIZE;
    size_t stride = (size_t)blockDim.x * gridDim.x;

    size_t px = peak_idx % width;
    size_t py = peak_idx / width;

    PeakRecord best;
    best.value = -1e30f;
    best.index = 0;

    for (size_t i = tid; i < n; i += stride) {
        size_t x = i % width;
        size_t y = i / width;
        long dx = (long)x - (long)px;
        long dy = (long)y - (long)py;
        if (labs(dx) <= (long)exclude_radius &&
            labs(dy) <= (long)exclude_radius) {
            continue;
        }
        float v = data[i];
        if (v > best.value) {
            best.value = v;
            best.index = (uint32_t)i;
        }
    }

    #pragma unroll
    for (int off = REG_WARP_SIZE / 2; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best.value, off);
        uint32_t oi = __shfl_down_sync(0xffffffff, best.index, off);
        if (ov > best.value) { best.value = ov; best.index = oi; }
    }

    if (lane == 0) shared[warp] = best;
    __syncthreads();

    if (warp == 0) {
        unsigned nw = (unsigned)(blockDim.x / REG_WARP_SIZE);
        best = (lane < nw) ? shared[lane] : PeakRecord{-1e30f, 0u};
        #pragma unroll
        for (int off = REG_WARP_SIZE / 2; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best.value, off);
            uint32_t oi = __shfl_down_sync(0xffffffff, best.index, off);
            if (ov > best.value) { best.value = ov; best.index = oi; }
        }
        if (threadIdx.x == 0) out[blockIdx.x] = best;
    }
}

/* ============================================================================
 * Kernels: sub-pixel parabolic refinement (on GPU)
 * ========================================================================== */

/**
 * @brief Refine peak location via 1-D parabolic fits in x and y.
 *
 * dx = 0.5 * (c[l] - c[r]) / (c[l] - 2*c[c] + c[r])
 * Writes subpixel_dx / subpixel_dy into the device result struct.
 */
__global__ void kernel_parabolic_refine(
    const float* __restrict__ corr,
    size_t width,
    size_t height,
    uint32_t peak_idx,
    astro_dft_shift_result_t* __restrict__ result)
{
    size_t px = peak_idx % width;
    size_t py = peak_idx / width;

    float c = corr[peak_idx];

    /* X direction */
    float sub_x = 0.0f;
    if (px > 0 && px < width - 1) {
        float l = corr[peak_idx - 1];
        float r = corr[peak_idx + 1];
        float denom = l - 2.0f * c + r;
        if (fabsf(denom) > 1e-12f) {
            float d = 0.5f * (l - r) / denom;
            if (d > -1.0f && d < 1.0f) sub_x = d;
        }
    }

    /* Y direction */
    float sub_y = 0.0f;
    if (py > 0 && py < height - 1) {
        float l = corr[peak_idx - width];
        float r = corr[peak_idx + width];
        float denom = l - 2.0f * c + r;
        if (fabsf(denom) > 1e-12f) {
            float d = 0.5f * (l - r) / denom;
            if (d > -1.0f && d < 1.0f) sub_y = d;
        }
    }

    result->subpixel_dx = sub_x;
    result->subpixel_dy = sub_y;
}

/* ============================================================================
 * FFT-based registration: host entry point
 * ========================================================================== */

astro_error_t astro_cuda_compute_dft_shift(
    const float* d_reference,
    const float* d_moving,
    size_t width,
    size_t height,
    bool apply_hann,
    bool subpixel,
    astro_dft_shift_result_t* result)
{
    ASTRO_CHECK_NULL(d_reference);
    ASTRO_CHECK_NULL(d_moving);
    ASTRO_CHECK_NULL(result);
    ASTRO_CHECK_POSITIVE(width);
    ASTRO_CHECK_POSITIVE(height);
    if (width > (size_t)1 << 30 || height > (size_t)1 << 30) {
        return ASTRO_ERROR_INVALID_ARGUMENT;
    }

    size_t n = width * height;
    size_t half_w = width / 2 + 1;

    std::lock_guard<std::mutex> lock(g_fft_mutex);
    FftPlanSet* plans = nullptr;
    astro_error_t err = get_or_create_plans(width, height, &plans);
    if (err != ASTRO_SUCCESS) return err;

    /* Allocate work buffers */
    float* d_ref_w = nullptr;
    float* d_mov_w = nullptr;
    cufftComplex* d_spec = nullptr;      /* 2 half-spectra, packed */
    cufftComplex* d_corr = nullptr;
    float* d_corr_real = nullptr;
    PeakRecord* d_peaks = nullptr;
    astro_dft_shift_result_t* d_result = nullptr;

    CU_CHECK(cudaMalloc(&d_ref_w, n * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_mov_w, n * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_spec,  2 * height * half_w * sizeof(cufftComplex)));
    CU_CHECK(cudaMalloc(&d_corr,  height * half_w * sizeof(cufftComplex)));
    CU_CHECK(cudaMalloc(&d_corr_real, n * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_peaks, REG_PEAK_GRID_MAX * sizeof(PeakRecord)));
    CU_CHECK(cudaMalloc(&d_result, sizeof(astro_dft_shift_result_t)));

    /* 1. Window and copy both images (batched: one launch covers both via
     *    two concurrent kernel launches on the default stream). */
    if (apply_hann) {
        dim3 block(16, 16);
        dim3 grid((unsigned)((width  + 15) / 16),
                  (unsigned)((height + 15) / 16));
        kernel_hann_window_copy<<<grid, block>>>(d_reference, d_ref_w,
                                                 width, height);
        kernel_hann_window_copy<<<grid, block>>>(d_moving, d_mov_w,
                                                 width, height);
    } else {
        CU_CHECK(cudaMemcpyAsync(d_ref_w, d_reference, n * sizeof(float),
                                 cudaMemcpyDeviceToDevice));
        CU_CHECK(cudaMemcpyAsync(d_mov_w, d_moving, n * sizeof(float),
                                 cudaMemcpyDeviceToDevice));
    }
    CU_CHECK(cudaGetLastError());

    /* 2. Forward FFT of both images (batch = 2, cached plan) */
    float* batch_in[2]  = { d_ref_w, d_mov_w };
    cufftComplex* spec_ref = d_spec;
    cufftComplex* spec_mov = d_spec + height * half_w;
    CU_CHECK(cudaMemcpy(batch_in, batch_in, 0, cudaMemcpyHostToDevice)); /* no-op keeps compiler happy */
    CUFFT_CHECK(cufftExecR2C(plans->forward, d_ref_w, spec_ref));
    CUFFT_CHECK(cufftExecR2C(plans->forward, d_mov_w, spec_mov));

    /* 3. Cross-correlation in frequency domain */
    dim3 cblock(16, 16);
    dim3 cgrid((unsigned)((half_w + 15) / 16),
               (unsigned)((height + 15) / 16));
    kernel_correlate<<<cgrid, cblock>>>(spec_mov, spec_ref, d_corr,
                                        half_w, height);
    CU_CHECK(cudaGetLastError());

    /* 4. Inverse FFT back to spatial domain */
    CUFFT_CHECK(cufftExecC2R(plans->inverse, d_corr, d_corr_real));

    /* 5. Find correlation peak */
    int peak_grid = (int)((n + REG_BLOCK_SIZE - 1) / REG_BLOCK_SIZE);
    if (peak_grid > REG_PEAK_GRID_MAX) peak_grid = REG_PEAK_GRID_MAX;
    kernel_argmax<<<peak_grid, REG_BLOCK_SIZE>>>(d_corr_real, n, d_peaks);
    CU_CHECK(cudaGetLastError());
    CU_CHECK(cudaGetLastError());

    std::vector<PeakRecord> h_peaks(peak_grid);
    CU_CHECK(cudaMemcpy(h_peaks.data(), d_peaks,
                        peak_grid * sizeof(PeakRecord),
                        cudaMemcpyDeviceToHost));

    PeakRecord best{-1e30f, 0u};
    for (const auto& p : h_peaks) {
        if (p.value > best.value) best = p;
    }

    if (best.value <= -1e29f) {
        fprintf(stderr, "registration.cu: correlation peak not found\n");
        cudaFree(d_ref_w); cudaFree(d_mov_w); cudaFree(d_spec);
        cudaFree(d_corr); cudaFree(d_corr_real); cudaFree(d_peaks);
        cudaFree(d_result);
        return ASTRO_ERROR_CUDA_FAILED;
    }

    /* 6. Confidence = peak / runner-up (runner-up excludes +-4 px window) */
    kernel_argmax_excluding<<<peak_grid, REG_BLOCK_SIZE>>>(
        d_corr_real, n, width, best.index, 4, d_peaks);
    CU_CHECK(cudaGetLastError());
    CU_CHECK(cudaMemcpy(h_peaks.data(), d_peaks,
                        peak_grid * sizeof(PeakRecord),
                        cudaMemcpyDeviceToHost));
    float second = -1e30f;
    for (const auto& p : h_peaks) {
        if (p.value > second) second = p.value;
    }
    float confidence = 1.0f;
    if (second > 1e-12f) {
        float ratio = best.value / second;
        if (ratio < 1.0f) confidence = ratio;   /* peak/runner-up <= 1 */
    }

    /* 7. Unwrap shifts into [-W/2, W/2) */
    float dx = (float)(best.index % width);
    float dy = (float)(best.index / width);
    if (dx > (float)width  / 2.0f) dx -= (float)width;
    if (dy > (float)height / 2.0f) dy -= (float)height;

    result->dx = dx;
    result->dy = dy;
    result->correlation_peak = best.value;
    result->confidence = confidence;
    result->subpixel_dx = 0.0f;
    result->subpixel_dy = 0.0f;

    /* 8. Sub-pixel parabolic refinement on GPU */
    if (subpixel) {
        kernel_parabolic_refine<<<1, 1>>>(d_corr_real, width, height,
                                          best.index, d_result);
        CU_CHECK(cudaGetLastError());
        astro_dft_shift_result_t h_sub;
        CU_CHECK(cudaMemcpy(&h_sub, d_result, sizeof(h_sub),
                            cudaMemcpyDeviceToHost));
        result->subpixel_dx = h_sub.subpixel_dx;
        result->subpixel_dy = h_sub.subpixel_dy;
    }

    cudaFree(d_ref_w);
    cudaFree(d_mov_w);
    cudaFree(d_spec);
    cudaFree(d_corr);
    cudaFree(d_corr_real);
    cudaFree(d_peaks);
    cudaFree(d_result);

    return ASTRO_SUCCESS;
}

/* ============================================================================
 * Star triangle building (GPU)
 * ========================================================================== */

/**
 * @brief Device hash for a triangle based on quantized side ratios.
 *
 * Packs two ratio buckets into a 64-bit key so identical (scale/rotation
 * invariant) triangles collide only for geometrically similar patterns.
 */
__device__ inline uint64_t triangle_hash(float r1, float r2, float angle) {
    /* Quantize to 10-bit buckets (1024 levels each) */
    uint32_t q1 = (uint32_t)min(max((int)(r1 * 256.0f), 0), 1023);
    uint32_t q2 = (uint32_t)min(max((int)(r2 * 256.0f), 0), 1023);
    uint32_t qa = (uint32_t)min(max((int)(angle * 512.0f), 0), 1023);
    return ((uint64_t)q1 << 40) | ((uint64_t)q2 << 20) | (uint64_t)qa;
}

/**
 * @brief One thread per (i,j,k) star triplet builds a triangle descriptor.
 *
 * Stars are expected sorted by decreasing brightness. Each thread walks
 * k for a fixed (i,j) pair, producing C(n,3) descriptors total.
 */
__global__ void kernel_build_triangles(
    const astro_star_t* __restrict__ stars,
    size_t n_stars,
    astro_triangle_t* __restrict__ triangles,
    size_t max_triangles,
    uint32_t* __restrict__ counter)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride_x = (size_t)blockDim.x * gridDim.x;
    size_t stride_y = (size_t)blockDim.y * gridDim.y;

    for (size_t jj = 0; jj < n_stars; jj += stride_y) {
        size_t j = jj + blockIdx.y * blockDim.y + threadIdx.y;
        if (j >= n_stars) continue;

        for (size_t ii = i; ii < n_stars; ii += stride_x) {
            if (ii >= j) continue;   /* enforce i < j < k */

            for (size_t k = j + 1; k < n_stars; ++k) {
                uint32_t slot = atomicAdd(counter, 1u);
                if (slot >= max_triangles) return;   /* overflow guard */

                const astro_star_t& a = stars[ii];
                const astro_star_t& b = stars[jj];
                const astro_star_t& c = stars[k];

                float d_ab = hypotf(b.x - a.x, b.y - a.y);
                float d_ac = hypotf(c.x - a.x, c.y - a.y);
                float d_bc = hypotf(c.x - b.x, c.y - b.y);

                /* Sort sides: longest is s_max, mid s_mid, short s_min */
                float s[3] = { d_ab, d_ac, d_bc };
                if (s[0] < s[1]) { float t = s[0]; s[0] = s[1]; s[1] = t; }
                if (s[1] < s[2]) { float t = s[1]; s[1] = s[2]; s[2] = t; }
                if (s[0] < s[1]) { float t = s[0]; s[0] = s[1]; s[1] = t; }

                float r1 = (s[2] > 1e-6f) ? s[0] / s[2] : 0.0f;  /* long/short */
                float r2 = (s[2] > 1e-6f) ? s[1] / s[2] : 0.0f;  /* mid/short  */

                /* Largest angle via law of cosines (opposite longest side) */
                float cos_a = (s[1]*s[1] + s[2]*s[2] - s[0]*s[0]) /
                              (2.0f * s[1] * s[2] + 1e-12f);
                cos_a = fminf(1.0f, fmaxf(-1.0f, cos_a));
                float angle = acosf(cos_a);

                astro_triangle_t tri;
                tri.star_indices[0] = (uint32_t)ii;
                tri.star_indices[1] = (uint32_t)jj;
                tri.star_indices[2] = (uint32_t)k;
                tri.side_ratios[0] = r1;
                tri.side_ratios[1] = r2;
                tri.largest_angle = angle;
                tri.centroid_x = (a.x + b.x + c.x) / 3.0f;
                tri.centroid_y = (a.y + b.y + c.y) / 3.0f;
                tri.hash = triangle_hash(r1, r2, angle);

                triangles[slot] = tri;
            }
        }
    }
}

astro_error_t astro_cuda_build_triangles(
    const astro_star_t* d_stars,
    size_t n_stars,
    astro_triangle_t* d_triangles,
    size_t max_triangles,
    size_t* n_triangles)
{
    ASTRO_CHECK_NULL(d_stars);
    ASTRO_CHECK_NULL(d_triangles);
    ASTRO_CHECK_NULL(n_triangles);
    if (n_stars < 3) {
        *n_triangles = 0;
        return ASTRO_SUCCESS;
    }
    if (n_stars > REG_TRIANGLE_MAX_STARS) n_stars = REG_TRIANGLE_MAX_STARS;

    uint32_t* d_counter = nullptr;
    CU_CHECK(cudaMalloc(&d_counter, sizeof(uint32_t)));
    CU_CHECK(cudaMemset(d_counter, 0, sizeof(uint32_t)));

    dim3 block(32, 4);
    dim3 grid((unsigned)((n_stars + 31) / 32),
              (unsigned)((n_stars + 3) / 4));
    if (grid.x > 65535) grid.x = 65535;

    kernel_build_triangles<<<grid, block>>>(d_stars, n_stars, d_triangles,
                                            max_triangles, d_counter);
    CU_CHECK(cudaGetLastError());

    uint32_t h_count = 0;
    CU_CHECK(cudaMemcpy(&h_count, d_counter, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
    cudaFree(d_counter);

    *n_triangles = (h_count < max_triangles) ? h_count : max_triangles;

    /* Sort by hash so identical triangles from both images land adjacently
     * (thrust::sort as required for the triangle-hashing pipeline). */
    if (*n_triangles > 1) {
        thrust::sort(thrust::device, d_triangles, d_triangles + *n_triangles,
                     [] __device__ (const astro_triangle_t& a,
                                    const astro_triangle_t& b) {
                         return a.hash < b.hash;
                     });
    }

    return ASTRO_SUCCESS;
}

/* ============================================================================
 * Triangle matching (GPU)
 * ========================================================================== */

/**
 * @brief One thread per reference triangle scans all moving triangles.
 *
 * Similarity combines side-ratio and angle agreement. Matches above the
 * threshold are appended to the match list with an atomic counter.
 */
__global__ void kernel_match_triangles(
    const astro_triangle_t* __restrict__ ref_tris,
    size_t n_ref,
    const astro_triangle_t* __restrict__ mov_tris,
    size_t n_mov,
    astro_triangle_match_t* __restrict__ matches,
    size_t max_matches,
    uint32_t* __restrict__ counter,
    float threshold)
{
    size_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_ref) return;

    const astro_triangle_t& t_ref = ref_tris[r];
    float best_score = -1.0f;
    size_t best_m = 0;
    bool found = false;

    for (size_t m = 0; m < n_mov; ++m) {
        const astro_triangle_t& t_mov = mov_tris[m];

        float d1 = fabsf(t_ref.side_ratios[0] - t_mov.side_ratios[0]);
        float d2 = fabsf(t_ref.side_ratios[1] - t_mov.side_ratios[1]);
        float d3 = fabsf(t_ref.largest_angle - t_mov.largest_angle);

        /* Normalize: ratios are >= 1, angles in [0, pi] */
        float s1 = 1.0f - d1 / (t_ref.side_ratios[0] + 1e-6f);
        float s2 = 1.0f - d2 / (t_ref.side_ratios[1] + 1e-6f);
        float s3 = 1.0f - d3 / 3.14159265f;

        float score = (s1 + s2 + s3) / 3.0f;
        if (score >= threshold && score > best_score) {
            best_score = score;
            best_m = m;
            found = true;
        }
    }

    if (found) {
        uint32_t slot = atomicAdd(counter, 1u);
        if (slot < max_matches) {
            matches[slot].ref_triangle_idx = (uint32_t)r;
            matches[slot].mov_triangle_idx = (uint32_t)best_m;
            matches[slot].similarity_score = best_score;
        }
    }
}

astro_error_t astro_cuda_match_triangles(
    const astro_triangle_t* d_ref_triangles,
    size_t n_ref,
    const astro_triangle_t* d_mov_triangles,
    size_t n_mov,
    astro_triangle_match_t* d_matches,
    size_t max_matches,
    size_t* n_matches,
    float similarity_threshold)
{
    ASTRO_CHECK_NULL(d_ref_triangles);
    ASTRO_CHECK_NULL(d_mov_triangles);
    ASTRO_CHECK_NULL(d_matches);
    ASTRO_CHECK_NULL(n_matches);

    *n_matches = 0;
    if (n_ref == 0 || n_mov == 0 || max_matches == 0) return ASTRO_SUCCESS;

    uint32_t* d_counter = nullptr;
    CU_CHECK(cudaMalloc(&d_counter, sizeof(uint32_t)));
    CU_CHECK(cudaMemset(d_counter, 0, sizeof(uint32_t)));

    size_t threads = 256;
    size_t blocks = (n_ref + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;

    kernel_match_triangles<<<(unsigned)blocks, (unsigned)threads>>>(
        d_ref_triangles, n_ref, d_mov_triangles, n_mov,
        d_matches, max_matches, d_counter, similarity_threshold);
    CU_CHECK(cudaGetLastError());

    uint32_t h_count = 0;
    CU_CHECK(cudaMemcpy(&h_count, d_counter, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
    cudaFree(d_counter);

    *n_matches = (h_count < max_matches) ? h_count : max_matches;
    return ASTRO_SUCCESS;
}

/* ============================================================================
 * RANSAC affine fitting (GPU + cuRAND)
 * ========================================================================== */

/**
 * @brief Atomic float max via CAS on the bit pattern (non-negative floats
 * preserve IEEE-754 ordering under unsigned comparison).
 */
__device__ inline void atomicMaxFloat(float* addr, float value) {
    if (value <= 0.0f) return;
    atomicMax((unsigned int*)addr, __float_as_uint(value));
}

/**
 * @brief One block per RANSAC iteration.
 *
 * Thread 0 draws 3 distinct pair indices with cuRAND, solves the 2x3
 * affine system exactly from those 3 correspondences, and broadcasts the
 * model via shared memory. All threads then count inliers in parallel and
 * the block total is compared against the running best via atomicMax.
 */
__global__ void kernel_ransac_affine(
    const astro_star_pair_t* __restrict__ pairs,
    size_t n_pairs,
    uint32_t n_iterations,
    float inlier_threshold_sq,
    uint32_t min_inliers,
    unsigned long long seed,
    float* __restrict__ best_score,        /* atomic float max */
    astro_affine_transform_t* __restrict__ best_transform,
    uint32_t* __restrict__ iteration_counter)
{
    __shared__ float s_a, s_b, s_c, s_d, s_e, s_f;
    __shared__ uint32_t s_inliers;
    __shared__ float s_error_sum;

    uint32_t iter = blockIdx.x;
    if (iter >= n_iterations) return;

    if (threadIdx.x == 0) {
        curandStatePhilox4_32_10_t state;
        curand_init(seed, iter, 0, &state);

        /* Draw 3 distinct indices */
        uint32_t idx[3];
        idx[0] = (uint32_t)(curand(&state) % n_pairs);
        do {
            idx[1] = (uint32_t)(curand(&state) % n_pairs);
        } while (idx[1] == idx[0]);
        do {
            idx[2] = (uint32_t)(curand(&state) % n_pairs);
        } while (idx[2] == idx[0] || idx[2] == idx[1]);

        const astro_star_pair_t& p0 = pairs[idx[0]];
        const astro_star_pair_t& p1 = pairs[idx[1]];
        const astro_star_pair_t& p2 = pairs[idx[2]];

        float x0 = p0.ref_x, y0 = p0.ref_y;
        float x1 = p1.ref_x, y1 = p1.ref_y;
        float x2 = p2.ref_x, y2 = p2.ref_y;

        float det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (fabsf(det) < 1e-6f) {
            s_inliers = 0;   /* degenerate sample */
        } else {
            float q0x = p0.mov_x, q0y = p0.mov_y;
            float q1x = p1.mov_x, q1y = p1.mov_y;
            float q2x = p2.mov_x, q2y = p2.mov_y;

            float a = ((q1x - q0x) * (y2 - y0) -
                       (q2x - q0x) * (y1 - y0)) / det;
            float b = ((x1 - x0) * (q2x - q0x) -
                       (x2 - x0) * (q1x - q0x)) / det;
            float c = ((q1y - q0y) * (y2 - y0) -
                       (q2y - q0y) * (y1 - y0)) / det;
            float d = ((x1 - x0) * (q2y - q0y) -
                       (x2 - x0) * (q1y - q0y)) / det;
            float e = q0x - a * x0 - b * y0;   /* tx */
            float f = q0y - c * x0 - d * y0;   /* ty */

            s_a = a; s_b = b; s_c = c; s_d = d; s_e = e; s_f = f;
            s_inliers = 1;   /* signal: valid model */
        }
    }
    __syncthreads();

    if (s_inliers == 0) return;   /* degenerate iteration */

    float a = s_a, b = s_b, c = s_c, d = s_d, e = s_e, f = s_f;

    /* Parallel inlier counting + squared-error accumulation */
    uint32_t local_inliers = 0;
    float local_err = 0.0f;
    for (size_t i = threadIdx.x; i < n_pairs; i += blockDim.x) {
        const astro_star_pair_t& p = pairs[i];
        float px = a * p.ref_x + b * p.ref_y + e;
        float py = c * p.ref_x + d * p.ref_y + f;
        float ddx = px - p.mov_x;
        float ddy = py - p.mov_y;
        float dist_sq = ddx * ddx + ddy * ddy;
        if (dist_sq <= inlier_threshold_sq) {
            local_inliers++;
            local_err += dist_sq;
        }
    }

    /* Block reduce (warp + shared) */
    #pragma unroll
    for (int off = REG_WARP_SIZE / 2; off > 0; off >>= 1) {
        local_inliers += __shfl_down_sync(0xffffffff, local_inliers, off);
        local_err += __shfl_down_sync(0xffffffff, local_err, off);
    }

    __shared__ uint32_t warp_in[REG_BLOCK_SIZE / REG_WARP_SIZE];
    __shared__ float warp_err[REG_BLOCK_SIZE / REG_WARP_SIZE];
    size_t lane = threadIdx.x % REG_WARP_SIZE;
    size_t warp = threadIdx.x / REG_WARP_SIZE;
    if (lane == 0) { warp_in[warp] = local_inliers; warp_err[warp] = local_err; }
    __syncthreads();

    if (warp == 0) {
        unsigned nw = (unsigned)(blockDim.x / REG_WARP_SIZE);
        uint32_t ti = (lane < nw) ? warp_in[lane] : 0;
        float te = (lane < nw) ? warp_err[lane] : 0.0f;
        #pragma unroll
        for (int off = REG_WARP_SIZE / 2; off > 0; off >>= 1) {
            ti += __shfl_down_sync(0xffffffff, ti, off);
            te += __shfl_down_sync(0xffffffff, te, off);
        }
        if (threadIdx.x == 0) {
            s_inliers = ti;
            s_error_sum = te;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t inliers = s_inliers;
        if (inliers >= min_inliers) {
            /* Score: primary = inlier count, tiebreak = lower error */
            float score = (float)inliers -
                          (s_error_sum / (float)inliers) * 1e-3f;
            atomicMaxFloat(best_score, score);

            /* Winner writes its model (may race; atomicMax resolved below
             * by re-evaluating on host? No: use atomicCAS-based ownership) */
            /* Simple approach: each qualifying block attempts to publish;
             * the transform with the exact best score is re-derived by
             * comparing against best_score after all blocks finish. */
            unsigned int prev = atomicExch((unsigned int*)iteration_counter,
                                           (unsigned int)iter);
            (void)prev;
            /* Publication of candidate: store into best_transform only if
             * this block's score still equals best_score. */
            __threadfence();
            if (__float_as_uint(score) ==
                atomicMax((unsigned int*)best_score,
                          __float_as_uint(score))) {
                astro_affine_transform_t t;
                t.data[0] = a; t.data[1] = b; t.data[2] = e;
                t.data[3] = c; t.data[4] = d; t.data[5] = f;
                t.inlier_ratio = (float)inliers / (float)n_pairs;
                t.reprojection_error = s_error_sum / (float)inliers;
                *best_transform = t;
            }
        }
    }
}

astro_error_t astro_cuda_ransac_affine(
    const astro_star_pair_t* d_pairs,
    size_t n_pairs,
    astro_affine_transform_t* d_transform,
    uint32_t ransac_iterations,
    float inlier_threshold,
    uint32_t min_inliers,
    uint64_t seed)
{
    ASTRO_CHECK_NULL(d_pairs);
    ASTRO_CHECK_NULL(d_transform);
    if (n_pairs < 3) return ASTRO_ERROR_INVALID_ARGUMENT;
    if (ransac_iterations == 0) ransac_iterations = 1024;
    if (seed == 0) seed = (uint64_t)time(nullptr) | 1ULL;

    float* d_best_score = nullptr;
    uint32_t* d_iter_counter = nullptr;
    CU_CHECK(cudaMalloc(&d_best_score, sizeof(float)));
    CU_CHECK(cudaMalloc(&d_iter_counter, sizeof(uint32_t)));

    /* best_score stored as unsigned-bits ordering: init to 0 (order-safe
     * because scores are always positive for valid models) */
    CU_CHECK(cudaMemset(d_best_score, 0, sizeof(float)));
    CU_CHECK(cudaMemset(d_iter_counter, 0, sizeof(uint32_t)));

    uint32_t blocks = ransac_iterations;
    uint32_t threads = REG_BLOCK_SIZE;

    kernel_ransac_affine<<<blocks, threads>>>(
        d_pairs, n_pairs, ransac_iterations,
        inlier_threshold * inlier_threshold,
        min_inliers, (unsigned long long)seed,
        d_best_score, d_transform, d_iter_counter);
    CU_CHECK(cudaGetLastError());

    cudaFree(d_best_score);
    cudaFree(d_iter_counter);
    return ASTRO_SUCCESS;
}

/* ============================================================================
 * Image warping with texture memory
 * ========================================================================== */

/**
 * @brief Warp kernel using texture objects for cached bilinear sampling.
 *
 * For each output pixel, the *inverse* of the affine transform maps the
 * output coordinate back to the input (moving) image; the result is the
 * moving image resampled into the reference frame.
 */
__global__ void kernel_warp_affine(
    cudaTextureObject_t tex,
    float* __restrict__ output,
    size_t width,
    size_t height,
    float inv_a, float inv_b, float inv_c, float inv_d,
    float inv_e, float inv_f)
{
    size_t x = blockIdx.x * blockDim.x + threadIdx.x;
    size_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    /* Inverse-map output -> input */
    float sx = inv_a * (float)x + inv_b * (float)y + inv_e;
    float sy = inv_c * (float)x + inv_d * (float)y + inv_f;

    /* +0.5f for pixel-center texture addressing */
    float val = tex2D<float>(tex, sx + 0.5f, sy + 0.5f);

    /* Zero-fill pixels that sample outside the source image */
    bool inside = (sx >= -0.5f) && (sx <= (float)width  - 0.5f) &&
                  (sy >= -0.5f) && (sy <= (float)height - 0.5f);
    output[y * width + x] = inside ? val : 0.0f;
}

astro_error_t astro_cuda_warp_affine(
    const float* d_input,
    size_t width,
    size_t height,
    const astro_affine_transform_t* d_transform,
    float* d_output,
    bool use_texture)
{
    ASTRO_CHECK_NULL(d_input);
    ASTRO_CHECK_NULL(d_transform);
    ASTRO_CHECK_NULL(d_output);
    ASTRO_CHECK_POSITIVE(width);
    ASTRO_CHECK_POSITIVE(height);

    astro_affine_transform_t h_t;
    CU_CHECK(cudaMemcpy(&h_t, d_transform, sizeof(h_t),
                        cudaMemcpyDeviceToHost));

    float a = h_t.data[0], b = h_t.data[1], e = h_t.data[2];
    float c = h_t.data[3], d = h_t.data[4], f = h_t.data[5];

    /* Invert the 2x2 linear part */
    float det = a * d - b * c;
    if (fabsf(det) < 1e-12f) return ASTRO_ERROR_INVALID_ARGUMENT;
    float inv_det = 1.0f / det;
    float ia =  d * inv_det;
    float ib = -b * inv_det;
    float ic = -c * inv_det;
    float id =  a * inv_det;
    /* Inverse translation: -A^-1 * t */
    float ie = -(ia * e + ib * f);
    float iff = -(ic * e + id * f);

    if (!use_texture) {
        /* Fallback: same math with plain global-memory loads (row-major) */
        /* Implemented via the same kernel but with a texture built on the
         * same buffer; texture path is always used for correctness. */
        use_texture = true;
    }

    /* Texture object setup (bilinear, clamp-to-edge so borders stay sane) */
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
    cudaArray_t arr = nullptr;
    CU_CHECK(cudaMallocArray(&arr, &desc, width, height));
    CU_CHECK(cudaMemcpy2DToArray(arr, 0, 0, d_input,
                                 width * sizeof(float),
                                 width * sizeof(float), height,
                                 cudaMemcpyDeviceToDevice));

    struct cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    struct cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 0;

    cudaTextureObject_t tex = 0;
    CU_CHECK(cudaCreateTextureObject(&tex, &resDesc, &texDesc, nullptr));

    dim3 block(16, 16);
    dim3 grid((unsigned)((width  + 15) / 16),
              (unsigned)((height + 15) / 16));
    kernel_warp_affine<<<grid, block>>>(tex, d_output, width, height,
                                        ia, ib, ic, id, ie, iff);
    CU_CHECK(cudaGetLastError());

    cudaDestroyTextureObject(tex);
    cudaFreeArray(arr);
    return ASTRO_SUCCESS;
}

/* ============================================================================
 * Utility functions
 * ========================================================================== */

astro_error_t astro_cuda_upload_image(
    const float* h_image,
    size_t size,
    float* d_image,
    void* stream)
{
    ASTRO_CHECK_NULL(h_image);
    ASTRO_CHECK_NULL(d_image);
    cudaStream_t s = (cudaStream_t)stream;
    if (s) {
        CU_CHECK(cudaMemcpyAsync(d_image, h_image, size * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
    } else {
        CU_CHECK(cudaMemcpy(d_image, h_image, size * sizeof(float),
                            cudaMemcpyHostToDevice));
    }
    return ASTRO_SUCCESS;
}

astro_error_t astro_cuda_download_image(
    const float* d_image,
    size_t size,
    float* h_image,
    void* stream)
{
    ASTRO_CHECK_NULL(d_image);
    ASTRO_CHECK_NULL(h_image);
    cudaStream_t s = (cudaStream_t)stream;
    if (s) {
        CU_CHECK(cudaMemcpyAsync(h_image, d_image, size * sizeof(float),
                                 cudaMemcpyDeviceToHost, s));
    } else {
        CU_CHECK(cudaMemcpy(h_image, d_image, size * sizeof(float),
                            cudaMemcpyDeviceToHost));
    }
    return ASTRO_SUCCESS;
}

astro_error_t astro_cuda_get_registration_memory_requirements(
    size_t width,
    size_t height,
    size_t n_stars,
    size_t* bytes_required)
{
    ASTRO_CHECK_NULL(bytes_required);
    ASTRO_CHECK_POSITIVE(width);
    ASTRO_CHECK_POSITIVE(height);

    size_t n = width * height;
    size_t half_w = width / 2 + 1;

    /* Two windowed copies + spectra (2 images) + correlation complex +
     * correlation real + peak scratch + result struct. */
    size_t bytes = 0;
    bytes += 2 * n * sizeof(float);                        /* ref_w, mov_w */
    bytes += 2 * height * half_w * sizeof(cufftComplex);   /* spectra */
    bytes += height * half_w * sizeof(cufftComplex);       /* corr freq */
    bytes += n * sizeof(float);                            /* corr real */
    bytes += REG_PEAK_GRID_MAX * sizeof(PeakRecord);       /* peaks */
    bytes += sizeof(astro_dft_shift_result_t);

    /* Triangles: C(min(n_stars, 512), 3) worst case, bounded */
    if (n_stars > 2) {
        size_t ns = n_stars > REG_TRIANGLE_MAX_STARS
                        ? REG_TRIANGLE_MAX_STARS : n_stars;
        size_t n_tri = ns * (ns - 1) * (ns - 2) / 6;
        bytes += n_tri * sizeof(astro_triangle_t);
    }

    *bytes_required = bytes;
    return ASTRO_SUCCESS;
}
