/**
 * @file quality_estimation.h
 * @brief Quality estimation API for astronomical images (C API)
 * 
 * Exposes GPU-accelerated functions for:
 * - Star detection via LoG blob detection
 * - PSF fitting (Moffat/Gaussian)
 * - FWHM measurement
 * - Quality scoring (FWHM + SNR + saturation)
 */

#ifndef ASTROSTACK_QUALITY_ESTIMATION_H
#define ASTROSTACK_QUALITY_ESTIMATION_H

#include "types.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Star Detection Result Structure
 * ========================================================================== */

typedef struct {
    float x;           /* Pixel X coordinate */
    float y;           /* Pixel Y coordinate */
    float intensity;   /* Peak intensity above background */
    float flux;        /* Total flux (integrated) */
} astro_star_t;

typedef struct {
    astro_star_t* stars;
    size_t count;
    float background_mean;
    float background_sigma;
} astro_star_list_t;

/* ============================================================================
 * PSF Parameters Structure
 * ========================================================================== */

typedef struct {
    float fwhm;        /* Full Width at Half Maximum (pixels) */
    float beta;        /* Moffat beta parameter (shape) */
    float amplitude;   /* Peak amplitude above background */
    float background;  /* Local background level */
    float chi_squared; /* Fit quality metric (reduced chi^2) */
} astro_psf_params_t;

/* ============================================================================
 * Quality Score Structure
 * ========================================================================== */

typedef struct {
    float fwhm_mean;         /* Mean FWHM across detected stars */
    float fwhm_stddev;       /* Std dev of FWHM distribution */
    float snr_mean;          /* Mean signal-to-noise ratio */
    float saturation_ratio;  /* Fraction of saturated pixels */
    float overall_score;     /* Combined quality score (0-1) */
} astro_quality_score_t;

/* ============================================================================
 * Star Detection (LoG blob detection on GPU)
 * ========================================================================== */

/**
 * @brief Detect stars using Laplacian of Gaussian (LoG) on GPU
 * 
 * @param[in]  d_image        Input image on GPU (float32, HxW)
 * @param[in]  height         Image height
 * @param[in]  width          Image width
 * @param[in]  threshold      Detection threshold (sigma above background)
 * @param[in]  min_separation Minimum pixel separation between stars
 * @param[out] h_stars        Output stars list (on host)
 * @param[out] num_stars      Number of stars detected
 * @return     Error code
 * 
 * Memory: Allocates temporary GPU buffers for:
 *   - LoG pyramid
 *   - Non-maximum suppression
 *   - Candidate list
 */
astro_error_t astro_detect_stars_log(
    const float* d_image,
    int height,
    int width,
    float threshold,
    int min_separation,
    astro_star_t** h_stars,
    size_t* num_stars
);

/* ============================================================================
 * PSF Fitting (Parallel Moffat/Gaussian on GPU)
 * ========================================================================== */

/**
 * @brief Fit Moffat PSF profile to star cutouts (GPU, batch processing)
 * 
 * @param[in]  d_cutouts      Input star cutouts on GPU (N*R*R elements, float32)
 * @param[in]  num_stars      Number of cutouts (N)
 * @param[in]  cutout_size    Cutout radius per star (R, odd number)
 * @param[in]  initial_fwhm   Initial FWHM guess (pixels)
 * @param[out] h_params       Output PSF parameters (on host, N elements)
 * @return     Error code
 * 
 * Algorithm:
 * - One block per star
 * - Grid-stride loop for pixels within cutout
 * - Levenberg-Marquardt minimization (GPU-resident)
 * - Async copy results to host
 */
astro_error_t astro_fit_moffat_psf(
    const float* d_cutouts,
    size_t num_stars,
    int cutout_size,
    float initial_fwhm,
    astro_psf_params_t* h_params
);

/**
 * @brief Fit Gaussian PSF profile to star cutouts (GPU, batch processing)
 * 
 * @param[in]  d_cutouts      Input star cutouts on GPU (N*R*R elements)
 * @param[in]  num_stars      Number of cutouts (N)
 * @param[in]  cutout_size    Cutout radius per star (R)
 * @param[in]  initial_fwhm   Initial FWHM guess (pixels)
 * @param[out] h_params       Output PSF parameters (on host, N elements)
 * @return     Error code
 */
astro_error_t astro_fit_gaussian_psf(
    const float* d_cutouts,
    size_t num_stars,
    int cutout_size,
    float initial_fwhm,
    astro_psf_params_t* h_params
);

/* ============================================================================
 * FWHM Measurement (Radial Profile Integration)
 * ========================================================================== */

/**
 * @brief Measure FWHM from star cutouts via radial profile (GPU)
 * 
 * @param[in]  d_cutouts      Input star cutouts on GPU (N*R*R elements)
 * @param[in]  num_stars      Number of cutouts (N)
 * @param[in]  cutout_size    Cutout radius per star (R)
 * @param[out] h_fwhm_values  Output FWHM per star (on host, N elements, pixels)
 * @return     Error code
 * 
 * Algorithm:
 * - Compute radial profile (average intensity at each radius)
 * - Interpolate to find FWHM (half-max crossing)
 * - Uses shared memory for profile accumulation
 */
astro_error_t astro_measure_fwhm_radial(
    const float* d_cutouts,
    size_t num_stars,
    int cutout_size,
    float* h_fwhm_values
);

/* ============================================================================
 * Quality Scoring (Combined metrics)
 * ========================================================================== */

/**
 * @brief Compute overall quality score from image (GPU end-to-end)
 * 
 * @param[in]  d_image        Input image on GPU (float32, HxW)
 * @param[in]  height         Image height
 * @param[in]  width          Image width
 * @param[in]  num_stars_limit Max stars to measure (for speed)
 * @param[out] h_quality      Quality score result (on host)
 * @return     Error code
 * 
 * Pipeline:
 * 1. Detect stars (LoG)
 * 2. Extract cutouts
 * 3. Fit PSF profiles
 * 4. Measure FWHM
 * 5. Calculate SNR
 * 6. Combine metrics
 */
astro_error_t astro_compute_quality_score(
    const float* d_image,
    int height,
    int width,
    size_t num_stars_limit,
    astro_quality_score_t* h_quality
);

/**
 * @brief Compute FWHM score component (GPU)
 * 
 * Rates FWHM metric: 1.0=excellent (FWHM ~1.5px), 0.0=poor (FWHM >5px)
 */
astro_error_t astro_compute_fwhm_score(
    float fwhm_mean,
    float fwhm_stddev,
    float* h_score
);

/**
 * @brief Compute SNR score component (GPU)
 * 
 * Rates signal-to-noise: 1.0=excellent (SNR >50), 0.0=poor (SNR <5)
 */
astro_error_t astro_compute_snr_score(
    float snr_mean,
    float* h_score
);

/**
 * @brief Compute saturation score component (GPU)
 * 
 * Rates saturation: 1.0=no saturation, 0.0=highly saturated (>5% pixels)
 */
astro_error_t astro_compute_saturation_score(
    float saturation_ratio,
    float* h_score
);

/* ============================================================================
 * Memory Management Utilities
 * ========================================================================== */

/**
 * @brief Allocate pinned host memory for faster transfers
 * 
 * Allocates page-locked memory that cannot be swapped to disk,
 * enabling faster DMA transfers between host and GPU.
 */
astro_error_t astro_alloc_pinned(
    size_t bytes,
    void** h_ptr
);

/**
 * @brief Free pinned host memory
 */
astro_error_t astro_free_pinned(void* h_ptr);

/**
 * @brief Allocate device memory (GPU)
 */
astro_error_t astro_alloc_device(
    size_t bytes,
    void** d_ptr
);

/**
 * @brief Free device memory (GPU)
 */
astro_error_t astro_free_device(void* d_ptr);

/**
 * @brief Query available GPU memory
 * 
 * @param[out] h_free   Free GPU memory in bytes
 * @param[out] h_total  Total GPU memory in bytes
 */
astro_error_t astro_query_gpu_memory(
    size_t* h_free,
    size_t* h_total
);

#ifdef __cplusplus
}
#endif

#endif /* ASTROSTACK_QUALITY_ESTIMATION_H */
