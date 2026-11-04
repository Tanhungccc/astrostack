#include <cmath>
#include <limits>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "astrostack/statistics.h"

namespace py = pybind11;
using py::literals::operator""_a;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

static FloatArray require_1d(FloatArray data) {
    if (data.ndim() != 1) {
        throw py::value_error("Input array must be 1-dimensional");
    }
    return data;
}

static py::tuple py_compute_ikss_lite(FloatArray data) {
    data = require_1d(data);
    auto buffer = data.request();
    float location = 0.0f;
    float scale = 0.0f;
    int kept = astro_compute_ikss_lite(
        static_cast<const float*>(buffer.ptr), buffer.shape[0], &location, &scale
    );
    if (kept < 0) {
        throw py::value_error("IKSS-lite failed");
    }
    return py::make_tuple(location, scale, kept);
}

static py::tuple py_compute_ikss_full(FloatArray data) {
    data = require_1d(data);
    auto buffer = data.request();
    float location = 0.0f;
    float scale = 0.0f;
    int iterations = astro_compute_ikss_full(
        static_cast<const float*>(buffer.ptr), buffer.shape[0], &location, &scale
    );
    if (iterations < 0) {
        throw py::value_error("IKSS-full failed");
    }
    return py::make_tuple(location, scale, iterations);
}

static float py_compute_mad(FloatArray data, float median) {
    data = require_1d(data);
    auto buffer = data.request();
    return astro_compute_mad(
        static_cast<const float*>(buffer.ptr), buffer.shape[0], median, nullptr
    ) * 1.4826f;
}

static float py_compute_mad_sigma(FloatArray data, float median) {
    data = require_1d(data);
    auto buffer = data.request();
    return astro_compute_mad_sigma(
        static_cast<const float*>(buffer.ptr), buffer.shape[0], median, nullptr
    );
}

static float py_compute_bwmv(FloatArray data, float center, float mad) {
    data = require_1d(data);
    auto buffer = data.request();
    return astro_compute_bwmv(
        static_cast<const float*>(buffer.ptr), buffer.shape[0], center, mad
    );
}

static double py_compute_stddev(FloatArray data) {
    data = require_1d(data);
    auto buffer = data.request();
    float mean = 0.0f;
    return static_cast<double>(astro_stats_sd(
        static_cast<const float*>(buffer.ptr), buffer.shape[0], &mean
    ));
}

static py::dict py_compute_stats(FloatArray data) {
    data = require_1d(data);
    auto buffer = data.request();
    astro_stats_t stats = {};
    if (astro_compute_stats(
            static_cast<const float*>(buffer.ptr), buffer.shape[0], &stats
        ) != ASTRO_SUCCESS) {
        throw py::value_error("Statistics computation failed");
    }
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

PYBIND11_MODULE(astrostack_native, module) {
    module.doc() = "AstroStack CPU native statistics backend";
    module.def("compute_mad", &py_compute_mad, "data"_a,
               "median"_a = std::numeric_limits<float>::quiet_NaN());
    module.def("compute_mad_sigma", &py_compute_mad_sigma, "data"_a,
               "median"_a = std::numeric_limits<float>::quiet_NaN());
    module.def("compute_bwmv", &py_compute_bwmv, "data"_a,
               "center"_a, "mad"_a = std::numeric_limits<float>::quiet_NaN());
    module.def("compute_ikss_lite", &py_compute_ikss_lite, "data"_a);
    module.def("compute_ikss_full", &py_compute_ikss_full, "data"_a);
    module.def("compute_stddev", &py_compute_stddev, "data"_a);
    module.def("compute_stats", &py_compute_stats, "data"_a);
    module.def("has_cuda", []() { return false; });
}
