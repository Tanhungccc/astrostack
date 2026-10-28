/**
 * @file statistics.c
 * @brief Robust statistical estimators ported from Siril
 * 
 * This module implements MAD, BiWeight Midvariance, IKSS normalization
 * and optimized standard deviation computation.
 * 
 * References:
 * - Siril: src/algos/statistics.c, statistics_float.c
 * - See docs/algorithms/statistics_formulas.md for mathematical details
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

#include "astrostack/statistics.h"
#include "astrostack/common.h"

/* Constants from Siril */
#define MAD_NORM 1.4826           /* MAD to StdDev conversion: 1/Φ^-1(0.75) */
#define BWMV_TUNING_CONSTANT 9.0  /* BiWeight tuning constant c */
#define IKSS_SCALE_CORRECTION 0.991
#define IKSS_SIGMA_CLIP 6.0       /* IKSSlite sigma threshold */
#define IKSS_FULL_SIGMA 4.0       /* Full IKSS sigma threshold */
#define IKSS_MAX_ITERATIONS 10

#define SIMD_THRESHOLD 24         /* Min size for SIMD SD computation */

/* ============================================================================
 * Helper Functions
 * ========================================================================== */

/**
 * @brief Comparator for qsort (float)
 */
static int compare_float(const void *a, const void *b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

/**
 * @brief Compute median from sorted array
 */
static float median_from_sorted(const float *sorted, size_t n) {
    if (n == 0) return NAN;
    if (n % 2 == 1) {
        return sorted[n / 2];
    } else {
        return (sorted[n/2 - 1] + sorted[n/2]) / 2.0f;
    }
}

/**
 * @brief Quick select median (modifies input!)
 */
static float quickselect_median(float *data, size_t n) {
    if (n == 0) return NAN;
    
    /* Use qsort for simplicity (can optimize later with nth_element) */
    qsort(data, n, sizeof(float), compare_float);
    return median_from_sorted(data, n);
}

/* ============================================================================
 * Standard Deviation (SIMD-optimized from Siril)
 * ========================================================================== */

/**
 * @brief Compute mean and standard deviation
 * 
 * Implementation from Siril statistics.h inline function.
 * Uses SIMD for large arrays (n >= 24).
 * 
 * @param data Input array
 * @param n Number of elements
 * @param mean Output mean (can be NULL)
 * @return Standard deviation
 */
float astro_stats_sd(const float data[], size_t n, float *mean) {
    if (n < 2) {
        if (mean) *mean = (n == 1) ? data[0] : NAN;
        return NAN;
    }
    
    double sum = 0.0, vsum = 0.0;
    float m;
    
    if (n < SIMD_THRESHOLD) {
        /* Scalar path for small arrays */
        for (size_t i = 0; i < n; i++) {
            sum += (double)data[i];
        }
        m = (float)(sum / n);
        
        for (size_t i = 0; i < n; i++) {
            float d = data[i] - m;
            vsum += (double)(d * d);
        }
    } else {
#ifdef _OPENMP
        /* SIMD path with OpenMP reduction */
        #pragma omp simd reduction(+:sum)
        for (size_t i = 0; i < n; i++) {
            sum += (double)data[i];
        }
        m = (float)(sum / n);
        
        #pragma omp simd reduction(+:vsum)
        for (size_t i = 0; i < n; i++) {
            float d = data[i] - m;
            vsum += (double)(d * d);
        }
#else
        /* Fallback without OpenMP */
        for (size_t i = 0; i < n; i++) {
            sum += (double)data[i];
        }
        m = (float)(sum / n);
        
        for (size_t i = 0; i < n; i++) {
            float d = data[i] - m;
            vsum += (double)(d * d);
        }
#endif
    }
    
    if (mean) *mean = m;
    return sqrtf((float)(vsum / (n - 1)));
}

/* ============================================================================
 * MAD (Median Absolute Deviation)
 * ========================================================================== */

/**
 * @brief Compute MAD (Median Absolute Deviation)
 * 
 * Formula: MAD = median(|Xi - median(X)|)
 * 
 * @param data Input array
 * @param n Number of elements
 * @param median Pre-computed median (or NAN to compute)
 * @param buffer Optional pre-allocated buffer (size n), or NULL
 * @return MAD value (not normalized to sigma scale)
 */
float astro_compute_mad(const float *data, size_t n, float median, float *buffer) {
    ASTRO_CHECK_NULL(data);
    ASTRO_CHECK_POSITIVE((int)n);
    
    /* Allocate temporary buffer if not provided */
    float *tmp = buffer ? buffer : malloc(n * sizeof(float));
    if (!tmp) {
        ASTRO_LOG_ERROR("Failed to allocate MAD buffer");
        return NAN;
    }
    
    /* Compute median if not provided */
    if (isnan(median)) {
        float *data_copy = malloc(n * sizeof(float));
        if (!data_copy) {
            if (!buffer) free(tmp);
            return NAN;
        }
        memcpy(data_copy, data, n * sizeof(float));
        median = quickselect_median(data_copy, n);
        free(data_copy);
    }
    
    /* Compute absolute deviations */
#ifdef _OPENMP
    #pragma omp parallel for if(n > 10000) schedule(static)
#endif
    for (size_t i = 0; i < n; i++) {
        tmp[i] = fabsf(data[i] - median);
    }
    
    /* Return median of deviations */
    float mad = quickselect_median(tmp, n);
    
    if (!buffer) free(tmp);
    return mad;
}

/**
 * @brief Compute MAD normalized to sigma scale
 */
float astro_compute_mad_sigma(const float *data, size_t n, float median, float *buffer) {
    float mad = astro_compute_mad(data, n, median, buffer);
    return mad * MAD_NORM;
}

/* ============================================================================
 * BiWeight Midvariance (BWMV)
 * ========================================================================== */

/**
 * @brief Compute BiWeight Midvariance
 * 
 * Robust scale estimator resistant to outliers.
 * Uses tuning constant c=9 from Siril.
 * 
 * Formula:
 *   u_i = (x_i - M) / (c * MAD)
 *   weight_i = (1 - u_i^2)^2  if |u_i| < 1, else 0
 *   BWMV = n * Σ[(x_i - M)^2 * weight_i^2] / [Σ weight_i * (1 - 5*u_i^2)]^2
 * 
 * @param data Input array
 * @param n Number of elements  
 * @param center Center value (median)
 * @param mad MAD value (or NAN to compute)
 * @return BiWeight midvariance
 */
float astro_compute_bwmv(const float *data, size_t n, float center, float mad) {
    ASTRO_CHECK_NULL(data);
    ASTRO_CHECK_POSITIVE((int)n);
    
    /* Compute MAD if not provided */
    if (isnan(mad)) {
        mad = astro_compute_mad(data, n, center, NULL);
    }
    
    if (mad < FLT_EPSILON) {
        /* All values identical */
        return 0.0f;
    }
    
    const float c = BWMV_TUNING_CONSTANT;
    const float scale = c * mad;
    
    double numerator = 0.0;
    double denominator = 0.0;
    
    for (size_t i = 0; i < n; i++) {
        float u = (data[i] - center) / scale;
        
        if (fabsf(u) < 1.0f) {
            float u2 = u * u;
            float weight = (1.0f - u2);
            float weight2 = weight * weight;
            
            numerator += (double)((data[i] - center) * (data[i] - center) * weight2 * weight2);
            denominator += (double)(weight * (1.0f - 5.0f * u2));
        }
    }
    
    if (fabs(denominator) < DBL_EPSILON) {
        return NAN;
    }
    
    float bwmv = (float)(n * numerator / (denominator * denominator));
    return sqrtf(bwmv);
}

/* ============================================================================
 * IKSS Normalization
 * ========================================================================== */

/**
 * @brief IKSSlite: Single-pass 6-sigma clipping + BWMV scale
 * 
 * @param data Input array
 * @param n Number of elements
 * @param location Output location (median of non-clipped)
 * @param scale Output scale (BWMV * 0.991)
 * @return Number of non-clipped elements, or <0 on error
 */
int astro_compute_ikss_lite(const float *data, size_t n, 
                             float *location, float *scale) {
    ASTRO_CHECK_NULL(data);
    ASTRO_CHECK_NULL(location);
    ASTRO_CHECK_NULL(scale);
    ASTRO_CHECK_POSITIVE((int)n);
    
    /* Initial median and MAD */
    float *data_copy = malloc(n * sizeof(float));
    if (!data_copy) {
        ASTRO_LOG_ERROR("Failed to allocate IKSS buffer");
        return ASTRO_ERROR_OUT_OF_MEMORY;
    }
    
    memcpy(data_copy, data, n * sizeof(float));
    float median = quickselect_median(data_copy, n);
    free(data_copy);
    
    float mad = astro_compute_mad(data, n, median, NULL);
    float threshold = mad * IKSS_SIGMA_CLIP;
    
    /* Clip outliers */
    float *clipped = malloc(n * sizeof(float));
    if (!clipped) {
        return ASTRO_ERROR_OUT_OF_MEMORY;
    }
    
    size_t n_clipped = 0;
    for (size_t i = 0; i < n; i++) {
        if (fabsf(data[i] - median) <= threshold) {
            clipped[n_clipped++] = data[i];
        }
    }
    
    if (n_clipped < 3) {
        free(clipped);
        *location = median;
        *scale = mad * MAD_NORM;
        return (int)n_clipped;
    }
    
    /* Compute median of clipped data */
    *location = quickselect_median(clipped, n_clipped);
    
    /* Compute BWMV scale */
    float bwmv = astro_compute_bwmv(clipped, n_clipped, *location, NAN);
    *scale = bwmv * IKSS_SCALE_CORRECTION;
    
    free(clipped);
    return (int)n_clipped;
}

/**
 * @brief Full IKSS: Iterative 4-sigma clipping until convergence
 * 
 * @param data Input array
 * @param n Number of elements
 * @param location Output location
 * @param scale Output scale
 * @return Number of iterations, or <0 on error
 */
int astro_compute_ikss_full(const float *data, size_t n,
                             float *location, float *scale) {
    ASTRO_CHECK_NULL(data);
    ASTRO_CHECK_NULL(location);
    ASTRO_CHECK_NULL(scale);
    ASTRO_CHECK_POSITIVE((int)n);
    
    float *working = malloc(n * sizeof(float));
    float *temp = malloc(n * sizeof(float));
    if (!working || !temp) {
        free(working);
        free(temp);
        return ASTRO_ERROR_OUT_OF_MEMORY;
    }
    
    memcpy(working, data, n * sizeof(float));
    size_t n_working = n;
    
    float prev_scale = FLT_MAX;
    int iterations = 0;
    
    for (; iterations < IKSS_MAX_ITERATIONS; iterations++) {
        /* Compute median and BWMV */
        float median = quickselect_median(working, n_working);
        float bwmv = astro_compute_bwmv(working, n_working, median, NAN);
        
        /* Check convergence */
        float scale_change = fabsf(bwmv - prev_scale) / (prev_scale + FLT_EPSILON);
        if (scale_change < 0.001f) {
            *location = median;
            *scale = bwmv * IKSS_SCALE_CORRECTION;
            break;
        }
        
        prev_scale = bwmv;
        float threshold = bwmv * IKSS_FULL_SIGMA;
        
        /* Clip outliers */
        size_t n_clipped = 0;
        for (size_t i = 0; i < n_working; i++) {
            if (fabsf(working[i] - median) <= threshold) {
                temp[n_clipped++] = working[i];
            }
        }
        
        if (n_clipped < 3 || n_clipped == n_working) {
            /* No change or too few points */
            *location = median;
            *scale = bwmv * IKSS_SCALE_CORRECTION;
            break;
        }
        
        memcpy(working, temp, n_clipped * sizeof(float));
        n_working = n_clipped;
    }
    
    free(working);
    free(temp);
    return iterations + 1;
}

/* ============================================================================
 * Statistics Structure API
 * ========================================================================== */

/**
 * @brief Compute all basic statistics
 */
int astro_compute_stats(const float *data, size_t n, astro_stats_t *stats) {
    ASTRO_CHECK_NULL(data);
    ASTRO_CHECK_NULL(stats);
    ASTRO_CHECK_POSITIVE((int)n);
    
    memset(stats, 0, sizeof(astro_stats_t));
    stats->n_valid = n;
    
    /* Mean and stddev */
    float mean;
    stats->stddev = astro_stats_sd(data, n, &mean);
    stats->mean = mean;
    
    /* Median */
    float *sorted = malloc(n * sizeof(float));
    if (!sorted) {
        return ASTRO_ERROR_OUT_OF_MEMORY;
    }
    memcpy(sorted, data, n * sizeof(float));
    stats->median = quickselect_median(sorted, n);
    free(sorted);
    
    /* MAD */
    stats->mad = astro_compute_mad(data, n, stats->median, NULL) * MAD_NORM;
    
    /* BWMV */
    stats->bwmv = astro_compute_bwmv(data, n, stats->median, stats->mad / MAD_NORM);
    
    /* Min/Max */
    stats->min = data[0];
    stats->max = data[0];
    for (size_t i = 1; i < n; i++) {
        if (data[i] < stats->min) stats->min = data[i];
        if (data[i] > stats->max) stats->max = data[i];
    }
    
    return ASTRO_SUCCESS;
}
