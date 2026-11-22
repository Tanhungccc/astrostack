/**
 * @file types.h
 * @brief Common type definitions for AstroStack C/CUDA code
 */

#ifndef ASTROSTACK_TYPES_H
#define ASTROSTACK_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Error Codes
 * ========================================================================== */

typedef enum {
    ASTRO_SUCCESS = 0,
    ASTRO_ERROR_INVALID_ARGUMENT = 1,
    ASTRO_ERROR_OUT_OF_MEMORY = 2,
    ASTRO_ERROR_CUDA_FAILED = 3,
    ASTRO_ERROR_NOT_IMPLEMENTED = 4,
    ASTRO_ERROR_INSUFFICIENT_MEMORY = 5
} astro_error_t;

/* Error checking macros */
#define ASTRO_CHECK_NULL(ptr) \
    do { if (!(ptr)) return ASTRO_ERROR_INVALID_ARGUMENT; } while(0)

#define ASTRO_CHECK_POSITIVE(val) \
    do { if ((val) <= 0) return ASTRO_ERROR_INVALID_ARGUMENT; } while(0)

/* ============================================================================
 * Statistics Structure
 * ========================================================================== */

typedef struct {
    size_t count;          /* Number of valid elements */
    size_t n_valid;        /* Number of non-clipped elements */
    
    double sum;            /* Sum of all values */
    float mean;            /* Arithmetic mean */
    float median;          /* Median */
    float stddev;          /* Standard deviation */
    
    float mad;             /* Median Absolute Deviation (normalized) */
    float mad_sigma;       /* MAD * 1.4826 */
    float bwmv;            /* BiWeight Midvariance */
    
    float min;             /* Minimum value */
    float max;             /* Maximum value */
    float range;           /* Max - min */
    
    float skewness;        /* Skewness */
    float kurtosis;        /* Kurtosis */
} astro_stats_t;

/* ============================================================================
 * Constants
 * ========================================================================== */

#define MAD_NORM_CONSTANT 1.4826f         /* 1/Φ^-1(0.75) */
#define BWMV_TUNING_CONSTANT 9.0f         /* BiWeight tuning constant */
#define IKSS_SCALE_CORRECTION 0.991f
#define SIMD_THRESHOLD 24                  /* Min size for SIMD */

/* ============================================================================
 * CUDA Macros
 * ========================================================================== */

#ifdef __CUDACC__
    #define CUDA_CHECK(call) \
        do { \
            cudaError_t err = (call); \
            if (err != cudaSuccess) { \
                fprintf(stderr, "CUDA error at %s:%d - %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
                return ASTRO_ERROR_CUDA_FAILED; \
            } \
        } while(0)
#else
    #define CUDA_CHECK(call) ((void)0)
#endif

#ifdef __cplusplus
}
#endif

#endif /* ASTROSTACK_TYPES_H */
