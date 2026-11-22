/**
 * @file registration.h
 * @brief GPU-accelerated image registration for AstroStack
 * 
 * Implements FFT-based registration, star triangle matching,
 * RANSAC affine fitting, and image warping for RTX 5060.
 * 
 * Target: 15-30x speedup over CPU for 2048×2048 images
 */

#ifndef ASTROSTACK_REGISTRATION_H
#define ASTROSTACK_REGISTRATION_H

#include "astrostack/types.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * FFT-based Registration Types
 * ========================================================================== */

/**
 * @brief Result of DFT correlation registration
 */
typedef struct {
    float dx;                  /* X shift (pixels) */
    float dy;                  /* Y shift (pixels) */
    float subpixel_dx;         /* Sub-pixel X refinement */
    float subpixel_dy;         /* Sub-pixel Y refinement */
    float confidence;          /* Correlation peak confidence [0,1] */
    float correlation_peak;    /* Raw correlation maximum */
} astro_dft_shift_result_t;

/**
 * @brief Compute DFT-based image shift using cuFFT
 * 
 * @param d_reference Reference image on device (width × height)
 * @param d_moving Moving image on device (width × height)
 * @param width Image width (must be power of 2 for optimal FFT)
 * @param height Image height (must be power of 2 for optimal FFT)
 * @param apply_hann Apply Hann window before FFT (reduces edge artifacts)
 * @param subpixel Enable sub-pixel refinement via parabolic interpolation
 * @param result Output shift result (allocated by caller)
 * @return ASTRO_SUCCESS or error code
 * 
 * @note Input images must already be on device memory
 * @note cuFFT plan is cached and reused for same image dimensions
 * @note Sub-pixel refinement accuracy: ±0.1 pixel typical
 */
astro_error_t astro_cuda_compute_dft_shift(
    const float* d_reference,
    const float* d_moving,
    size_t width,
    size_t height,
    bool apply_hann,
    bool subpixel,
    astro_dft_shift_result_t* result
);

/* ============================================================================
 * Star Detection and Triangle Matching
 * ========================================================================== */

/**
 * @brief Star candidate structure
 */
typedef struct {
    float x;                   /* X position (pixels) */
    float y;                   /* Y position (pixels) */
    float intensity;           /* Peak brightness */
    float fwhm;                /* Full-width half-maximum (optional) */
} astro_star_t;

/**
 * @brief Triangle pattern for star matching
 */
typedef struct {
    uint32_t star_indices[3];  /* Indices into star array */
    float side_ratios[2];      /* Normalized side ratios (r1/r3, r2/r3) */
    float largest_angle;       /* Largest angle (radians) */
    float centroid_x;          /* Triangle centroid X */
    float centroid_y;          /* Triangle centroid Y */
    uint64_t hash;             /* Triangle hash for fast lookup */
} astro_triangle_t;

/**
 * @brief Triangle match result
 */
typedef struct {
    uint32_t ref_triangle_idx; /* Index in reference triangles */
    uint32_t mov_triangle_idx; /* Index in moving triangles */
    float similarity_score;    /* Match quality [0,1] */
} astro_triangle_match_t;

/**
 * @brief Build triangle patterns from star list (GPU-accelerated)
 * 
 * @param d_stars Star array on device
 * @param n_stars Number of stars
 * @param d_triangles Output triangle array (allocated by caller, size ≥ C(n,3))
 * @param max_triangles Maximum triangles to generate
 * @param n_triangles Output: actual number of triangles
 * @return ASTRO_SUCCESS or error code
 * 
 * @note Stars should be sorted by brightness (brightest first)
 * @note Triangle hashing uses thrust::sort for O(N log N) matching
 */
astro_error_t astro_cuda_build_triangles(
    const astro_star_t* d_stars,
    size_t n_stars,
    astro_triangle_t* d_triangles,
    size_t max_triangles,
    size_t* n_triangles
);

/**
 * @brief Match triangle patterns between reference and moving images
 * 
 * @param d_ref_triangles Reference triangles on device
 * @param n_ref Number of reference triangles
 * @param d_mov_triangles Moving triangles on device
 * @param n_mov Number of moving triangles
 * @param d_matches Output match array (allocated by caller)
 * @param max_matches Maximum matches to find
 * @param n_matches Output: actual number of matches
 * @param similarity_threshold Minimum similarity score [0,1]
 * @return ASTRO_SUCCESS or error code
 * 
 * @note Uses parallel triangle comparison on GPU
 * @note Typical similarity threshold: 0.85-0.95
 */
astro_error_t astro_cuda_match_triangles(
    const astro_triangle_t* d_ref_triangles,
    size_t n_ref,
    const astro_triangle_t* d_mov_triangles,
    size_t n_mov,
    astro_triangle_match_t* d_matches,
    size_t max_matches,
    size_t* n_matches,
    float similarity_threshold
);

/* ============================================================================
 * RANSAC Affine Transform
 * ========================================================================== */

/**
 * @brief 2×3 affine transform matrix [a b tx; c d ty]
 */
typedef struct {
    float data[6];             /* [a, b, tx, c, d, ty] */
    float inlier_ratio;        /* Fraction of inliers [0,1] */
    float reprojection_error;  /* Mean squared error (pixels²) */
} astro_affine_transform_t;

/**
 * @brief Star pair correspondence
 */
typedef struct {
    float ref_x, ref_y;        /* Reference star position */
    float mov_x, mov_y;        /* Moving star position */
} astro_star_pair_t;

/**
 * @brief Compute affine transform using GPU-accelerated RANSAC
 * 
 * @param d_pairs Star pair correspondences on device
 * @param n_pairs Number of pairs
 * @param d_transform Output affine matrix (allocated by caller)
 * @param ransac_iterations Number of RANSAC iterations (typical: 1000-5000)
 * @param inlier_threshold Inlier distance threshold (pixels, typical: 1.0-3.0)
 * @param min_inliers Minimum inliers for valid solution
 * @param seed Random seed for reproducibility (use 0 for time-based)
 * @return ASTRO_SUCCESS or error code
 * 
 * @note Uses cuRAND for random sampling on GPU
 * @note Parallel inlier counting across blocks
 * @note Returns best transform from all iterations
 */
astro_error_t astro_cuda_ransac_affine(
    const astro_star_pair_t* d_pairs,
    size_t n_pairs,
    astro_affine_transform_t* d_transform,
    uint32_t ransac_iterations,
    float inlier_threshold,
    uint32_t min_inliers,
    uint64_t seed
);

/* ============================================================================
 * Image Warping
 * ========================================================================== */

/**
 * @brief Apply affine transform to image (GPU texture-based warping)
 * 
 * @param d_input Input image on device
 * @param width Input width
 * @param height Input height
 * @param d_transform Affine transform to apply
 * @param d_output Output warped image (allocated by caller, same size)
 * @param use_texture Use texture memory for interpolation (recommended)
 * @return ASTRO_SUCCESS or error code
 * 
 * @note Uses bilinear interpolation via texture memory
 * @note Out-of-bounds pixels are set to zero
 * @note Texture cache improves performance for non-contiguous access
 */
astro_error_t astro_cuda_warp_affine(
    const float* d_input,
    size_t width,
    size_t height,
    const astro_affine_transform_t* d_transform,
    float* d_output,
    bool use_texture
);

/* ============================================================================
 * Utility Functions
 * ========================================================================== */

/**
 * @brief Upload host image to device with optional async transfer
 * 
 * @param h_image Host image data
 * @param size Number of floats
 * @param d_image Device pointer (allocated by caller)
 * @param stream CUDA stream (NULL for default)
 * @return ASTRO_SUCCESS or error code
 */
astro_error_t astro_cuda_upload_image(
    const float* h_image,
    size_t size,
    float* d_image,
    void* stream
);

/**
 * @brief Download device image to host with optional async transfer
 * 
 * @param d_image Device image data
 * @param size Number of floats
 * @param h_image Host pointer (allocated by caller)
 * @param stream CUDA stream (NULL for default)
 * @return ASTRO_SUCCESS or error code
 */
astro_error_t astro_cuda_download_image(
    const float* d_image,
    size_t size,
    float* h_image,
    void* stream
);

/**
 * @brief Clear cuFFT plan cache (call when done with registration)
 */
void astro_cuda_clear_fft_cache(void);

/**
 * @brief Get registration memory requirements for given image dimensions
 * 
 * @param width Image width
 * @param height Image height
 * @param n_stars Estimated star count
 * @param bytes_required Output: required device memory (bytes)
 * @return ASTRO_SUCCESS or error code
 */
astro_error_t astro_cuda_get_registration_memory_requirements(
    size_t width,
    size_t height,
    size_t n_stars,
    size_t* bytes_required
);

#ifdef __cplusplus
}
#endif

#endif /* ASTROSTACK_REGISTRATION_H */
