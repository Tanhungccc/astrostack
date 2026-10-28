/**
 * @file statistics.h
 * @brief Statistics module interface
 */

#ifndef ASTROSTACK_STATISTICS_H
#define ASTROSTACK_STATISTICS_H

#include <stddef.h>
#include "astrostack/common.h"
#include "astrostack/types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Function Declarations
 * ========================================================================== */

/**
 * @brief Compute standard deviation
 * @param data Input array
 * @param n Number of elements
 * @param mean Output mean (can be NULL)
 * @return Standard deviation
 */
ASTROSTACK_API
float astro_stats_sd(const float data[], size_t n, float *mean);

/**
 * @brief Compute MAD (Median Absolute Deviation)
 * @param data Input array
 * @param n Number of elements
 * @param median Pre-computed median or NAN
 * @param buffer Optional buffer (size n) or NULL
 * @return MAD value
 */
ASTROSTACK_API
float astro_compute_mad(const float *data, size_t n, float median, float *buffer);

/**
 * @brief Compute MAD normalized to sigma scale
 */
ASTROSTACK_API
float astro_compute_mad_sigma(const float *data, size_t n, float median, float *buffer);

/**
 * @brief Compute BiWeight Midvariance
 * @param data Input array
 * @param n Number of elements
 * @param center Center value (median)
 * @param mad MAD value or NAN
 * @return BWMV value
 */
ASTROSTACK_API
float astro_compute_bwmv(const float *data, size_t n, float center, float mad);

/**
 * @brief IKSSlite: Single-pass normalization
 * @param data Input array
 * @param n Number of elements
 * @param location Output median
 * @param scale Output scale
 * @return Number of non-clipped elements
 */
ASTROSTACK_API
int astro_compute_ikss_lite(const float *data, size_t n, 
                             float *location, float *scale);

/**
 * @brief Full IKSS: Iterative normalization
 * @param data Input array
 * @param n Number of elements
 * @param location Output median
 * @param scale Output scale
 * @return Number of iterations
 */
ASTROSTACK_API
int astro_compute_ikss_full(const float *data, size_t n,
                             float *location, float *scale);

/**
 * @brief Compute all statistics
 * @param data Input array
 * @param n Number of elements
 * @param stats Output statistics structure
 * @return Error code
 */
ASTROSTACK_API
int astro_compute_stats(const float *data, size_t n, astro_stats_t *stats);

#ifdef __cplusplus
}
#endif

#endif /* ASTROSTACK_STATISTICS_H */
