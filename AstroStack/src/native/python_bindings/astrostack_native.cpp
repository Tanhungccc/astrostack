/**
 * @file astrostack_native.cpp
 * @brief pybind11 bindings for astroStack native C/CUDA functions
 * 
 * Exposes statistics, MAD, BWMV, IKSS functions to Python
 * with NumPy array support via type conversions
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <numpy/arrayobject.h>

#include "astrostack/common.h"
#include "astrostack/statistics.h"
#include "astrostack/quality_estimation.h"
#include "astrostack/registration.h"

#ifdef ASTROSTACK_CUDA_ENABLED
#include <cuda_runtime.h>
#endif

namespace py = pybind11;
using py::literals::operator""_a;

// Forward declarations of C functions
extern "C" {
    astro_error_t astro_compute_mad(const float* data, size_t n, float* result);
    astro_error_t astro_compute_mad_sigma(const float* data, size_t n, float* result);
    astro_error_t astro_compute_bwmv(const float* data, size_t n, float median, float mad, float* result);
    astro_error_t astro_compute_ikss_lite(const float* data, size_t n, float sigma, float* result);
    astro_error_t astro_compute_ikss_full(const float* data, size_t n, float* result);
    astro_error_t astro_compute_stats(const float* data, size_t n, astro_stats_t* stats);
    astro_error_t astro_stats_sd(const float* data, size_t n, double* result);
}

// CUDA functions (if CUDA is available)
#ifdef ASTROSTACK_CUDA_ENABLED
extern "C" {
    astro_error_t astro_cuda_compute_mad(const float* d_data, size_t n, float* result, void* temp_buffer);
    astro_error_t astro_cuda_compute_bwmv(const float* d_data, size_t n, float median, float mad, float* result);
    astro_error_t astro_cuda_compute_stats(const float* d_data, size_t n, astro_stats_t* stats);
    
    // Quality estimation functions
    astro_error_t astro_detect_stars_log(const float* d_image, int height, int width, float threshold, int min_separation, astro_star_t** h_stars, size_t* num_stars);
    astro_error_t astro_fit_moffat_psf(const float* d_cutouts, size_t num_stars, int cutout_size, float initial_fwhm, astro_psf_params_t* h_params);
    astro_error_t astro_fit_gaussian_psf(const float* d_cutouts, size_t num_stars, int cutout_size, float initial_fwhm, astro_psf_params_t* h_params);
    astro_error_t astro_measure_fwhm_radial(const float* d_cutouts, size_t num_stars, int cutout_size, float* h_fwhm_values);
    astro_error_t astro_compute_quality_score(const float* d_image, int height, int width, size_t num_stars_limit, astro_quality_score_t* h_quality);
    astro_error_t astro_compute_fwhm_score(float fwhm_mean, float fwhm_stddev, float* h_score);
    astro_error_t astro_compute_snr_score(float snr_mean, float* h_score);
    astro_error_t astro_compute_saturation_score(float saturation_ratio, float* h_score);
    astro_error_t astro_alloc_pinned(size_t bytes, void** h_ptr);
    astro_error_t astro_free_pinned(void* h_ptr);
    astro_error_t astro_alloc_device(size_t bytes, void** d_ptr);
    astro_error_t astro_free_device(void* d_ptr);
    astro_error_t astro_query_gpu_memory(size_t* h_free, size_t* h_total);
}
#endif

/**
 * @brief Convert error code to string
 */
std::string error_to_string(astro_error_t err) {
    switch (err) {
        case ASTRO_SUCCESS: return "Success";
        case ASTRO_ERROR_INVALID_ARGUMENT: return "Invalid argument";
        case ASTRO_ERROR_NOT_IMPLEMENTED: return "Not implemented";
        case ASTRO_ERROR_CUDA_FAILED: return "CUDA operation failed";
        case ASTRO_ERROR_INSUFFICIENT_MEMORY: return "Insufficient memory";
        default: return "Unknown error";
    }
}

/**
 * @brief Throw Python exception for astro errors
 */
void check_error(astro_error_t err) {
    if (err != ASTRO_SUCCESS) {
        throw py::runtime_error(error_to_string(err));
    }
}

/**
 * @brief Convert NumPy array (float32 or float64) to float32 buffer
 */
std::vector<float> numpy_to_float_vec(py::array_t<float, py::array::c_style | py::array::forcecast>& arr) {
    auto buf = arr.request();
    if (buf.ndim != 1) {
        throw py::value_error("Input array must be 1-dimensional");
    }
    
    float* ptr = static_cast<float*>(buf.ptr);
    size_t size = buf.shape[0];
    return std::vector<float>(ptr, ptr + size);
}

/**
 * @brief Python binding: compute MAD (Median Absolute Deviation)
 */
float py_compute_mad(py::array_t<float, py::array::c_style | py::array::forcecast> data) {
    auto vec = numpy_to_float_vec(data);
    float result;
    check_error(astro_compute_mad(vec.data(), vec.size(), &result));
    return result;
}

/**
 * @brief Python binding: compute MAD normalized to sigma scale
 */
float py_compute_mad_sigma(py::array_t<float, py::array::c_style | py::array::forcecast> data) {
    auto vec = numpy_to_float_vec(data);
    float result;
    check_error(astro_compute_mad_sigma(vec.data(), vec.size(), &result));
    return result;
}

/**
 * @brief Python binding: compute BiWeight Midvariance (BWMV)
 */
float py_compute_bwmv(py::array_t<float, py::array::c_style | py::array::forcecast> data, float median, float mad) {
    auto vec = numpy_to_float_vec(data);
    float result;
    check_error(astro_compute_bwmv(vec.data(), vec.size(), median, mad, &result));
    return result;
}

/**
 * @brief Python binding: compute IKSS lite (single-pass 6-sigma clipping)
 */
float py_compute_ikss_lite(py::array_t<float, py::array::c_style | py::array::forcecast> data, float sigma) {
    auto vec = numpy_to_float_vec(data);
    float result;
    check_error(astro_compute_ikss_lite(vec.data(), vec.size(), sigma, &result));
    return result;
}

/**
 * @brief Python binding: compute IKSS full (iterative 4-sigma clipping)
 */
float py_compute_ikss_full(py::array_t<float, py::array::c_style | py::array::forcecast> data) {
    auto vec = numpy_to_float_vec(data);
    float result;
    check_error(astro_compute_ikss_full(vec.data(), vec.size(), &result));
    return result;
}

/**
 * @brief Python binding: compute standard deviation
 */
double py_compute_stddev(py::array_t<float, py::array::c_style | py::array::forcecast> data) {
    auto vec = numpy_to_float_vec(data);
    double result;
    check_error(astro_stats_sd(vec.data(), vec.size(), &result));
    return result;
}

/**
 * @brief Python binding: compute complete statistics package
 */
py::dict py_compute_stats(py::array_t<float, py::array::c_style | py::array::forcecast> data) {
    auto vec = numpy_to_float_vec(data);
    astro_stats_t stats = {};
    check_error(astro_compute_stats(vec.data(), vec.size(), &stats));
    
    py::dict result;
    result["count"] = stats.count;
    result["sum"] = stats.sum;
    result["mean"] = stats.mean;
    result["median"] = stats.median;
    result["stddev"] = stats.stddev;
    result["mad"] = stats.mad;
    result["mad_sigma"] = stats.mad_sigma;
    result["min"] = stats.min;
    result["max"] = stats.max;
    result["range"] = stats.range;
    result["skewness"] = stats.skewness;
    result["kurtosis"] = stats.kurtosis;
    
    return result;
}

#ifdef ASTROSTACK_CUDA_ENABLED

/**
 * @brief Python binding: CUDA-accelerated MAD computation
 * 
 * Transfers data to GPU, computes MAD, returns result to CPU
 */
float py_cuda_compute_mad(py::array_t<float, py::array::c_style | py::array::forcecast> data) {
    auto vec = numpy_to_float_vec(data);
    
    // Allocate GPU memory
    float* d_data = nullptr;
    cudaError_t cuda_err = cudaMalloc(&d_data, vec.size() * sizeof(float));
    if (cuda_err != cudaSuccess) {
        throw py::runtime_error("CUDA memory allocation failed");
    }
    
    // Transfer data to GPU
    cuda_err = cudaMemcpy(d_data, vec.data(), vec.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (cuda_err != cudaSuccess) {
        cudaFree(d_data);
        throw py::runtime_error("CUDA memory transfer failed");
    }
    
    // Compute MAD
    float result;
    astro_error_t err = astro_cuda_compute_mad(d_data, vec.size(), &result, nullptr);
    
    // Free GPU memory
    cudaFree(d_data);
    
    check_error(err);
    return result;
}

/**
 * @brief Python binding: CUDA-accelerated BWMV computation
 */
float py_cuda_compute_bwmv(py::array_t<float, py::array::c_style | py::array::forcecast> data, float median, float mad) {
    auto vec = numpy_to_float_vec(data);
    
    // Allocate GPU memory
    float* d_data = nullptr;
    cudaError_t cuda_err = cudaMalloc(&d_data, vec.size() * sizeof(float));
    if (cuda_err != cudaSuccess) {
        throw py::runtime_error("CUDA memory allocation failed");
    }
    
    // Transfer data to GPU
    cuda_err = cudaMemcpy(d_data, vec.data(), vec.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (cuda_err != cudaSuccess) {
        cudaFree(d_data);
        throw py::runtime_error("CUDA memory transfer failed");
    }
    
    // Compute BWMV
    float result;
    astro_error_t err = astro_cuda_compute_bwmv(d_data, vec.size(), median, mad, &result);
    
    // Free GPU memory
    cudaFree(d_data);
    
    check_error(err);
    return result;
}

/**
 * @brief Python binding: CUDA-accelerated complete statistics
 */
py::dict py_cuda_compute_stats(py::array_t<float, py::array::c_style | py::array::forcecast> data) {
    auto vec = numpy_to_float_vec(data);
    
    // Allocate GPU memory
    float* d_data = nullptr;
    cudaError_t cuda_err = cudaMalloc(&d_data, vec.size() * sizeof(float));
    if (cuda_err != cudaSuccess) {
        throw py::runtime_error("CUDA memory allocation failed");
    }
    
    // Transfer data to GPU
    cuda_err = cudaMemcpy(d_data, vec.data(), vec.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (cuda_err != cudaSuccess) {
        cudaFree(d_data);
        throw py::runtime_error("CUDA memory transfer failed");
    }
    
    // Compute statistics
    astro_stats_t stats = {};
    astro_error_t err = astro_cuda_compute_stats(d_data, vec.size(), &stats);
    
    // Free GPU memory
    cudaFree(d_data);
    
    check_error(err);
    
    py::dict result;
    result["count"] = stats.count;
    result["sum"] = stats.sum;
    result["mean"] = stats.mean;
    result["median"] = stats.median;
    result["stddev"] = stats.stddev;
    result["mad"] = stats.mad;
    result["mad_sigma"] = stats.mad_sigma;
    result["min"] = stats.min;
    result["max"] = stats.max;
    result["range"] = stats.range;
    result["skewness"] = stats.skewness;
    result["kurtosis"] = stats.kurtosis;
    
    return result;
}

#endif  // ASTROSTACK_CUDA_ENABLED

/**
 * @brief pybind11 module definition
 */
PYBIND11_MODULE(astrostack_native, m) {
    m.doc() = "AstroStack native C/CUDA bindings for high-performance astrophotography processing";
    
    // CPU-based functions
    m.def("compute_mad", &py_compute_mad,
        "Compute Median Absolute Deviation\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "Returns:\n"
        "  MAD value (float)",
        "data"_a);
    
    m.def("compute_mad_sigma", &py_compute_mad_sigma,
        "Compute MAD normalized to sigma scale (MAD * 1.4826)\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "Returns:\n"
        "  MAD-sigma value (float)",
        "data"_a);
    
    m.def("compute_bwmv", &py_compute_bwmv,
        "Compute BiWeight Midvariance\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "  median: Median value (float)\n"
        "  mad: Median Absolute Deviation (float)\n"
        "Returns:\n"
        "  BWMV value (float)",
        "data"_a, "median"_a, "mad"_a);
    
    m.def("compute_ikss_lite", &py_compute_ikss_lite,
        "Compute IKSS lite (single-pass 6-sigma clipping)\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "  sigma: Sigma scale factor (float)\n"
        "Returns:\n"
        "  Normalized sigma value (float)",
        "data"_a, "sigma"_a);
    
    m.def("compute_ikss_full", &py_compute_ikss_full,
        "Compute IKSS full (iterative 4-sigma clipping until convergence)\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "Returns:\n"
        "  Converged sigma value (float)",
        "data"_a);
    
    m.def("compute_stddev", &py_compute_stddev,
        "Compute standard deviation with SIMD optimization\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "Returns:\n"
        "  Standard deviation (double)",
        "data"_a);
    
    m.def("compute_stats", &py_compute_stats,
        "Compute complete statistics package\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "Returns:\n"
        "  Dictionary with keys:\n"
        "    count, sum, mean, median, stddev,\n"
        "    mad, mad_sigma, min, max, range,\n"
        "    skewness, kurtosis",
        "data"_a);
    
#ifdef ASTROSTACK_CUDA_ENABLED
    
    // CUDA-accelerated functions
    m.def("cuda_compute_mad", &py_cuda_compute_mad,
        "CUDA-accelerated Median Absolute Deviation\n\n"
        "Transfers data to GPU, computes MAD using parallel reduction,\n"
        "returns result to CPU.\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "Returns:\n"
        "  MAD value (float)",
        "data"_a);
    
    m.def("cuda_compute_bwmv", &py_cuda_compute_bwmv,
        "CUDA-accelerated BiWeight Midvariance\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "  median: Median value (float)\n"
        "  mad: Median Absolute Deviation (float)\n"
        "Returns:\n"
        "  BWMV value (float)",
        "data"_a, "median"_a, "mad"_a);
    
    m.def("cuda_compute_stats", &py_cuda_compute_stats,
        "CUDA-accelerated complete statistics package\n\n"
        "Parameters:\n"
        "  data: 1D NumPy array (float32)\n"
        "Returns:\n"
        "  Dictionary with statistics (see compute_stats)",
        "data"_a);
    
    // Utility: check if CUDA is available
    m.def("has_cuda", []() { return true; },
        "Check if CUDA support is compiled in\n"
        "Returns:\n"
        "  True if CUDA is available");
    
    // =========================================================================
    // Quality Estimation Functions
    // =========================================================================
    
    m.def("cuda_query_gpu_memory", []() {
        size_t free_mem, total_mem;
        check_error(astro_query_gpu_memory(&free_mem, &total_mem));
        return py::dict(
            "free_mb"_a=(free_mem / (1024.0 * 1024.0)),
            "total_mb"_a=(total_mem / (1024.0 * 1024.0)),
            "used_mb"_a=((total_mem - free_mem) / (1024.0 * 1024.0))
        );
    }, "Query available GPU memory\n\n"
       "Returns:\n"
       "  Dictionary with free_mb, total_mb, used_mb");
    
    m.def("cuda_compute_quality_score", [](py::array_t<float, py::array::c_style | py::array::forcecast> image, int num_stars_limit) {
        auto buf = image.request();
        if (buf.ndim != 2) {
            throw py::value_error("Image must be 2-dimensional");
        }
        
        int height = (int)buf.shape[0];
        int width = (int)buf.shape[1];
        float* h_image = static_cast<float*>(buf.ptr);
        
        // Copy to GPU
        float* d_image;
        size_t image_bytes = height * width * sizeof(float);
        cudaMalloc(&d_image, image_bytes);
        cudaMemcpy(d_image, h_image, image_bytes, cudaMemcpyHostToDevice);
        
        // Compute quality
        astro_quality_score_t quality;
        check_error(astro_compute_quality_score(d_image, height, width, num_stars_limit, &quality));
        
        cudaFree(d_image);
        
        return py::dict(
            "fwhm_mean"_a=quality.fwhm_mean,
            "fwhm_stddev"_a=quality.fwhm_stddev,
            "snr_mean"_a=quality.snr_mean,
            "saturation_ratio"_a=quality.saturation_ratio,
            "overall_score"_a=quality.overall_score
        );
    }, "CUDA-accelerated quality score computation\n\n"
       "Parameters:\n"
       "  image: 2D NumPy array (float32, HxW)\n"
       "  num_stars_limit: Maximum stars to analyze\n"
       "Returns:\n"
       "  Dictionary with quality metrics",
       "image"_a, "num_stars_limit"_a=50);
    
    m.def("cuda_detect_stars", [](py::array_t<float, py::array::c_style | py::array::forcecast> image, float threshold, int min_separation) {
        auto buf = image.request();
        if (buf.ndim != 2) {
            throw py::value_error("Image must be 2-dimensional");
        }
        
        int height = (int)buf.shape[0];
        int width = (int)buf.shape[1];
        float* h_image = static_cast<float*>(buf.ptr);
        
        // Copy to GPU
        float* d_image;
        size_t image_bytes = height * width * sizeof(float);
        cudaMalloc(&d_image, image_bytes);
        cudaMemcpy(d_image, h_image, image_bytes, cudaMemcpyHostToDevice);
        
        // Detect stars
        astro_star_t* h_stars;
        size_t num_stars;
        check_error(astro_detect_stars_log(d_image, height, width, threshold, min_separation, &h_stars, &num_stars));
        
        cudaFree(d_image);
        
        // Convert to Python list
        py::list result;
        for (size_t i = 0; i < num_stars; i++) {
            result.append(py::dict(
                "x"_a=h_stars[i].x,
                "y"_a=h_stars[i].y,
                "intensity"_a=h_stars[i].intensity,
                "flux"_a=h_stars[i].flux
            ));
        }
        
        free(h_stars);
        return result;
    }, "CUDA-accelerated star detection (LoG)\n\n"
       "Parameters:\n"
       "  image: 2D NumPy array (float32, HxW)\n"
       "  threshold: Detection threshold (sigma)\n"
       "  min_separation: Minimum pixel separation\n"
       "Returns:\n"
       "  List of detected stars",
       "image"_a, "threshold"_a=5.0f, "min_separation"_a=10);
    
    m.def("cuda_measure_fwhm", [](py::array_t<float, py::array::c_style | py::array::forcecast> cutouts, int cutout_size) {
        auto buf = cutouts.request();
        if (buf.ndim != 3) {
            throw py::value_error("Cutouts must be 3-dimensional (N×R×R)");
        }
        
        size_t num_stars = buf.shape[0];
        int cutout_height = (int)buf.shape[1];
        int cutout_width = (int)buf.shape[2];
        
        if (cutout_height != cutout_size || cutout_width != cutout_size) {
            throw py::value_error("Cutout dimensions must match cutout_size");
        }
        
        float* h_cutouts = static_cast<float*>(buf.ptr);
        
        // Copy to GPU
        float* d_cutouts;
        size_t cutouts_bytes = num_stars * cutout_size * cutout_size * sizeof(float);
        cudaMalloc(&d_cutouts, cutouts_bytes);
        cudaMemcpy(d_cutouts, h_cutouts, cutouts_bytes, cudaMemcpyHostToDevice);
        
        // Measure FWHM
        float* h_fwhm = (float*)malloc(num_stars * sizeof(float));
        check_error(astro_measure_fwhm_radial(d_cutouts, num_stars, cutout_size, h_fwhm));
        
        cudaFree(d_cutouts);
        
        // Convert to NumPy array
        py::array_t<float, py::array::c_style | py::array::forcecast> result(num_stars);
        float* result_ptr = static_cast<float*>(result.request().ptr);
        memcpy(result_ptr, h_fwhm, num_stars * sizeof(float));
        free(h_fwhm);
        
        return result;
    }, "CUDA-accelerated FWHM measurement\n\n"
       "Parameters:\n"
       "  cutouts: 3D NumPy array (N×R×R, float32)\n"
       "  cutout_size: Size of each cutout (R)\n"
       "Returns:\n"
       "  1D NumPy array of FWHM values",
       "cutouts"_a, "cutout_size"_a);
    
    m.def("cuda_fit_moffat_psf", [](py::array_t<float, py::array::c_style | py::array::forcecast> cutouts, int cutout_size, float initial_fwhm) {
        auto buf = cutouts.request();
        if (buf.ndim != 3) {
            throw py::value_error("Cutouts must be 3-dimensional (N×R×R)");
        }
        
        size_t num_stars = buf.shape[0];
        float* h_cutouts = static_cast<float*>(buf.ptr);
        
        // Copy to GPU
        float* d_cutouts;
        size_t cutouts_bytes = num_stars * cutout_size * cutout_size * sizeof(float);
        cudaMalloc(&d_cutouts, cutouts_bytes);
        cudaMemcpy(d_cutouts, h_cutouts, cutouts_bytes, cudaMemcpyHostToDevice);
        
        // Fit PSF
        astro_psf_params_t* h_params = (astro_psf_params_t*)malloc(num_stars * sizeof(astro_psf_params_t));
        check_error(astro_fit_moffat_psf(d_cutouts, num_stars, cutout_size, initial_fwhm, h_params));
        
        cudaFree(d_cutouts);
        
        // Convert to Python list
        py::list result;
        for (size_t i = 0; i < num_stars; i++) {
            result.append(py::dict(
                "fwhm"_a=h_params[i].fwhm,
                "beta"_a=h_params[i].beta,
                "amplitude"_a=h_params[i].amplitude,
                "background"_a=h_params[i].background,
                "chi_squared"_a=h_params[i].chi_squared
            ));
        }
        
        free(h_params);
        return result;
    }, "CUDA-accelerated Moffat PSF fitting\n\n"
       "Parameters:\n"
       "  cutouts: 3D NumPy array (N×R×R, float32)\n"
       "  cutout_size: Size of each cutout (R)\n"
       "  initial_fwhm: Initial FWHM guess\n"
       "Returns:\n"
       "  List of PSF parameters",
       "cutouts"_a, "cutout_size"_a, "initial_fwhm"_a=3.0f);
    
    m.def("cuda_fit_gaussian_psf", [](py::array_t<float, py::array::c_style | py::array::forcecast> cutouts, int cutout_size, float initial_fwhm) {
        auto buf = cutouts.request();
        if (buf.ndim != 3) {
            throw py::value_error("Cutouts must be 3-dimensional (N×R×R)");
        }
        
        size_t num_stars = buf.shape[0];
        float* h_cutouts = static_cast<float*>(buf.ptr);
        
        // Copy to GPU
        float* d_cutouts;
        size_t cutouts_bytes = num_stars * cutout_size * cutout_size * sizeof(float);
        cudaMalloc(&d_cutouts, cutouts_bytes);
        cudaMemcpy(d_cutouts, h_cutouts, cutouts_bytes, cudaMemcpyHostToDevice);
        
        // Fit PSF
        astro_psf_params_t* h_params = (astro_psf_params_t*)malloc(num_stars * sizeof(astro_psf_params_t));
        check_error(astro_fit_gaussian_psf(d_cutouts, num_stars, cutout_size, initial_fwhm, h_params));
        
        cudaFree(d_cutouts);
        
        // Convert to Python list
        py::list result;
        for (size_t i = 0; i < num_stars; i++) {
            result.append(py::dict(
                "fwhm"_a=h_params[i].fwhm,
                "amplitude"_a=h_params[i].amplitude,
                "background"_a=h_params[i].background,
                "chi_squared"_a=h_params[i].chi_squared
            ));
        }
        
        free(h_params);
        return result;
    }, "CUDA-accelerated Gaussian PSF fitting\n\n"
       "Parameters:\n"
       "  cutouts: 3D NumPy array (N×R×R, float32)\n"
       "  cutout_size: Size of each cutout (R)\n"
       "  initial_fwhm: Initial FWHM guess\n"
       "Returns:\n"
       "  List of PSF parameters",
       "cutouts"_a, "cutout_size"_a, "initial_fwhm"_a=3.0f);
    
    // =========================================================================
    // GPU Image Registration Functions
    // =========================================================================
    
    m.def("cuda_compute_dft_shift", [](py::array_t<float, py::array::c_style | py::array::forcecast> reference, 
                                       py::array_t<float, py::array::c_style | py::array::forcecast> moving,
                                       bool apply_hann,
                                       bool subpixel) {
        auto ref_buf = reference.request();
        auto mov_buf = moving.request();
        
        if (ref_buf.ndim != 2 || mov_buf.ndim != 2) {
            throw py::value_error("Images must be 2-dimensional");
        }
        if (ref_buf.shape[0] != mov_buf.shape[0] || ref_buf.shape[1] != mov_buf.shape[1]) {
            throw py::value_error("Image dimensions must match");
        }
        
        size_t height = ref_buf.shape[0];
        size_t width = ref_buf.shape[1];
        size_t n = height * width;
        
        float* h_ref = static_cast<float*>(ref_buf.ptr);
        float* h_mov = static_cast<float*>(mov_buf.ptr);
        
        // Upload to GPU
        float *d_ref, *d_mov;
        cudaMalloc(&d_ref, n * sizeof(float));
        cudaMalloc(&d_mov, n * sizeof(float));
        check_error(astro_cuda_upload_image(h_ref, n, d_ref, nullptr));
        check_error(astro_cuda_upload_image(h_mov, n, d_mov, nullptr));
        
        // Compute DFT shift
        astro_dft_shift_result_t result;
        check_error(astro_cuda_compute_dft_shift(d_ref, d_mov, width, height,
                                                  apply_hann, subpixel, &result));
        
        cudaFree(d_ref);
        cudaFree(d_mov);
        
        return py::dict(
            "dx"_a=result.dx,
            "dy"_a=result.dy,
            "subpixel_dx"_a=result.subpixel_dx,
            "subpixel_dy"_a=result.subpixel_dy,
            "confidence"_a=result.confidence,
            "correlation_peak"_a=result.correlation_peak
        );
    }, "CUDA-accelerated FFT-based image registration with sub-pixel refinement\n\n"
       "Parameters:\n"
       "  reference: 2D reference image (float32)\n"
       "  moving: 2D moving image (float32)\n"
       "  apply_hann: Apply Hann window to reduce edge artifacts\n"
       "  subpixel: Enable parabolic sub-pixel refinement\n"
       "Returns:\n"
       "  Dictionary with dx, dy, subpixel offsets, confidence, and peak",
       "reference"_a, "moving"_a, "apply_hann"_a=true, "subpixel"_a=true);
    
    m.def("cuda_build_triangles", [](py::array_t<float, py::array::c_style | py::array::forcecast> stars_x,
                                     py::array_t<float, py::array::c_style | py::array::forcecast> stars_y,
                                     py::array_t<float, py::array::c_style | py::array::forcecast> stars_intensity) {
        auto x_buf = stars_x.request();
        auto y_buf = stars_y.request();
        auto int_buf = stars_intensity.request();
        
        if (x_buf.ndim != 1 || y_buf.ndim != 1 || int_buf.ndim != 1) {
            throw py::value_error("Star coordinates must be 1-dimensional");
        }
        size_t n_stars = x_buf.shape[0];
        if (y_buf.shape[0] != (ssize_t)n_stars || int_buf.shape[0] != (ssize_t)n_stars) {
            throw py::value_error("Star coordinate arrays must have same length");
        }
        
        // Pack stars into structure
        std::vector<astro_star_t> h_stars(n_stars);
        float* x_ptr = static_cast<float*>(x_buf.ptr);
        float* y_ptr = static_cast<float*>(y_buf.ptr);
        float* i_ptr = static_cast<float*>(int_buf.ptr);
        
        for (size_t i = 0; i < n_stars; ++i) {
            h_stars[i].x = x_ptr[i];
            h_stars[i].y = y_ptr[i];
            h_stars[i].intensity = i_ptr[i];
            h_stars[i].fwhm = 0.0f;
        }
        
        // Upload to GPU
        astro_star_t* d_stars;
        cudaMalloc(&d_stars, n_stars * sizeof(astro_star_t));
        cudaMemcpy(d_stars, h_stars.data(), n_stars * sizeof(astro_star_t),
                   cudaMemcpyHostToDevice);
        
        // Build triangles
        size_t max_triangles = (n_stars * (n_stars - 1) * (n_stars - 2)) / 6;
        if (max_triangles > 100000) max_triangles = 100000;  // Cap at 100k
        
        astro_triangle_t* d_triangles;
        cudaMalloc(&d_triangles, max_triangles * sizeof(astro_triangle_t));
        
        size_t n_triangles = 0;
        check_error(astro_cuda_build_triangles(d_stars, n_stars, d_triangles,
                                               max_triangles, &n_triangles));
        
        // Download results
        std::vector<astro_triangle_t> h_triangles(n_triangles);
        cudaMemcpy(h_triangles.data(), d_triangles,
                   n_triangles * sizeof(astro_triangle_t),
                   cudaMemcpyDeviceToHost);
        
        cudaFree(d_stars);
        cudaFree(d_triangles);
        
        // Convert to Python list
        py::list result;
        for (const auto& tri : h_triangles) {
            result.append(py::dict(
                "star_indices"_a=py::make_tuple(tri.star_indices[0],
                                                tri.star_indices[1],
                                                tri.star_indices[2]),
                "side_ratios"_a=py::make_tuple(tri.side_ratios[0],
                                              tri.side_ratios[1]),
                "largest_angle"_a=tri.largest_angle,
                "centroid"_a=py::make_tuple(tri.centroid_x, tri.centroid_y),
                "hash"_a=tri.hash
            ));
        }
        
        return result;
    }, "CUDA-accelerated triangle pattern generation from star positions\n\n"
       "Parameters:\n"
       "  stars_x: X coordinates (float32)\n"
       "  stars_y: Y coordinates (float32)\n"
       "  stars_intensity: Intensities (float32, sorted brightest first)\n"
       "Returns:\n"
       "  List of triangle descriptors with side ratios and angles",
       "stars_x"_a, "stars_y"_a, "stars_intensity"_a);
    
    m.def("cuda_ransac_affine", [](py::array_t<float, py::array::c_style | py::array::forcecast> ref_x,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> ref_y,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> mov_x,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> mov_y,
                                   uint32_t iterations,
                                   float inlier_threshold,
                                   uint32_t min_inliers) {
        auto rx_buf = ref_x.request();
        auto ry_buf = ref_y.request();
        auto mx_buf = mov_x.request();
        auto my_buf = mov_y.request();
        
        if (rx_buf.ndim != 1 || ry_buf.ndim != 1 || mx_buf.ndim != 1 || my_buf.ndim != 1) {
            throw py::value_error("Coordinates must be 1-dimensional");
        }
        size_t n_pairs = rx_buf.shape[0];
        if (ry_buf.shape[0] != (ssize_t)n_pairs || 
            mx_buf.shape[0] != (ssize_t)n_pairs ||
            my_buf.shape[0] != (ssize_t)n_pairs) {
            throw py::value_error("Coordinate arrays must have same length");
        }
        
        // Pack into star_pair structures
        std::vector<astro_star_pair_t> h_pairs(n_pairs);
        float* rx_ptr = static_cast<float*>(rx_buf.ptr);
        float* ry_ptr = static_cast<float*>(ry_buf.ptr);
        float* mx_ptr = static_cast<float*>(mx_buf.ptr);
        float* my_ptr = static_cast<float*>(my_buf.ptr);
        
        for (size_t i = 0; i < n_pairs; ++i) {
            h_pairs[i].ref_x = rx_ptr[i];
            h_pairs[i].ref_y = ry_ptr[i];
            h_pairs[i].mov_x = mx_ptr[i];
            h_pairs[i].mov_y = my_ptr[i];
        }
        
        // Upload to GPU
        astro_star_pair_t* d_pairs;
        cudaMalloc(&d_pairs, n_pairs * sizeof(astro_star_pair_t));
        cudaMemcpy(d_pairs, h_pairs.data(), n_pairs * sizeof(astro_star_pair_t),
                   cudaMemcpyHostToDevice);
        
        astro_affine_transform_t* d_transform;
        cudaMalloc(&d_transform, sizeof(astro_affine_transform_t));
        
        // RANSAC
        check_error(astro_cuda_ransac_affine(d_pairs, n_pairs, d_transform,
                                            iterations, inlier_threshold,
                                            min_inliers, 0 /* time-based seed */));
        
        // Download result
        astro_affine_transform_t h_transform;
        cudaMemcpy(&h_transform, d_transform, sizeof(h_transform),
                   cudaMemcpyDeviceToHost);
        
        cudaFree(d_pairs);
        cudaFree(d_transform);
        
        return py::dict(
            "matrix"_a=py::make_tuple(
                py::make_tuple(h_transform.data[0], h_transform.data[1], h_transform.data[2]),
                py::make_tuple(h_transform.data[3], h_transform.data[4], h_transform.data[5])
            ),
            "inlier_ratio"_a=h_transform.inlier_ratio,
            "reprojection_error"_a=h_transform.reprojection_error
        );
    }, "CUDA-accelerated RANSAC affine transform fitting\n\n"
       "Parameters:\n"
       "  ref_x, ref_y: Reference star coordinates\n"
       "  mov_x, mov_y: Moving star coordinates\n"
       "  iterations: Number of RANSAC iterations (default 1024)\n"
       "  inlier_threshold: Inlier distance threshold in pixels\n"
       "  min_inliers: Minimum inliers for valid solution\n"
       "Returns:\n"
       "  Dictionary with 2×3 affine matrix, inlier_ratio, reprojection_error",
       "ref_x"_a, "ref_y"_a, "mov_x"_a, "mov_y"_a,
       "iterations"_a=1024, "inlier_threshold"_a=2.0f, "min_inliers"_a=10);
    
    m.def("cuda_warp_affine", [](py::array_t<float, py::array::c_style | py::array::forcecast> image,
                                  py::tuple affine_matrix,
                                  bool use_texture) {
        auto img_buf = image.request();
        if (img_buf.ndim != 2) {
            throw py::value_error("Image must be 2-dimensional");
        }
        
        size_t height = img_buf.shape[0];
        size_t width = img_buf.shape[1];
        size_t n = height * width;
        
        // Parse affine matrix
        if (affine_matrix.size() != 2) {
            throw py::value_error("Affine matrix must be 2×3 (two rows)");
        }
        auto row0 = affine_matrix[0].cast<py::tuple>();
        auto row1 = affine_matrix[1].cast<py::tuple>();
        if (row0.size() != 3 || row1.size() != 3) {
            throw py::value_error("Affine matrix rows must have 3 elements");
        }
        
        astro_affine_transform_t h_transform;
        h_transform.data[0] = row0[0].cast<float>();
        h_transform.data[1] = row0[1].cast<float>();
        h_transform.data[2] = row0[2].cast<float>();
        h_transform.data[3] = row1[0].cast<float>();
        h_transform.data[4] = row1[1].cast<float>();
        h_transform.data[5] = row1[2].cast<float>();
        
        // Upload image and transform
        float* h_img = static_cast<float*>(img_buf.ptr);
        float *d_img, *d_out;
        astro_affine_transform_t* d_transform;
        
        cudaMalloc(&d_img, n * sizeof(float));
        cudaMalloc(&d_out, n * sizeof(float));
        cudaMalloc(&d_transform, sizeof(astro_affine_transform_t));
        
        check_error(astro_cuda_upload_image(h_img, n, d_img, nullptr));
        cudaMemcpy(d_transform, &h_transform, sizeof(h_transform),
                   cudaMemcpyHostToDevice);
        
        // Warp
        check_error(astro_cuda_warp_affine(d_img, width, height, d_transform,
                                          d_out, use_texture));
        
        // Download result
        auto result = py::array_t<float, py::array::c_style | py::array::forcecast>({(ssize_t)height, (ssize_t)width});
        float* result_ptr = static_cast<float*>(result.request().ptr);
        check_error(astro_cuda_download_image(d_out, n, result_ptr, nullptr));
        
        cudaFree(d_img);
        cudaFree(d_out);
        cudaFree(d_transform);
        
        return result;
    }, "CUDA-accelerated affine image warping with texture interpolation\n\n"
       "Parameters:\n"
       "  image: 2D image to warp (float32)\n"
       "  affine_matrix: 2×3 transformation matrix ((a,b,tx), (c,d,ty))\n"
       "  use_texture: Use texture memory for interpolation (recommended)\n"
       "Returns:\n"
       "  Warped image as 2D NumPy array",
       "image"_a, "affine_matrix"_a, "use_texture"_a=true);
    
    m.def("cuda_clear_fft_cache", &astro_cuda_clear_fft_cache,
        "Clear cuFFT plan cache to release GPU resources\n\n"
        "Call when done with registration to free cached FFT plans");
    
#else
    
    m.def("has_cuda", []() { return false; },
        "Check if CUDA support is compiled in\n"
        "Returns:\n"
        "  False (CUDA not available)");
    
#endif  // ASTROSTACK_CUDA_ENABLED
}
