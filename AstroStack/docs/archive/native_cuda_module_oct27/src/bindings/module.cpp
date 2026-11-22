#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "astrostack/common.h"

namespace py = pybind11;

// Forward declarations from core
namespace astrostack {
    bool cuda_available();
    void test_cuda_multiply(float* data, size_t n);
    std::string get_version();
    const char* error_code_to_string(ErrorCode code);
}

PYBIND11_MODULE(native, m) {
    m.doc() = "AstroStack native extensions with CUDA support";
    
    // Version info
    m.attr("__version__") = astrostack::get_version();
    
    // Functions
    m.def("cuda_available", &astrostack::cuda_available,
          "Check if CUDA is available");
    
    m.def("test_cuda_multiply", [](py::array_t<float> array) {
        auto buf = array.request();
        if (buf.ndim != 1) {
            throw std::runtime_error("Expected 1D array");
        }
        
        float* ptr = static_cast<float*>(buf.ptr);
        size_t n = buf.shape[0];
        
        astrostack::test_cuda_multiply(ptr, n);
        
        return array;
    }, "Multiply array by 2 using CUDA (in-place)",
       py::arg("array"));
    
    // Enums
    py::enum_<astrostack::ErrorCode>(m, "ErrorCode")
        .value("SUCCESS", astrostack::ErrorCode::SUCCESS)
        .value("INVALID_ARGUMENT", astrostack::ErrorCode::INVALID_ARGUMENT)
        .value("OUT_OF_MEMORY", astrostack::ErrorCode::OUT_OF_MEMORY)
        .value("CUDA_ERROR", astrostack::ErrorCode::CUDA_ERROR)
        .value("INVALID_SHAPE", astrostack::ErrorCode::INVALID_SHAPE)
        .value("INVALID_DTYPE", astrostack::ErrorCode::INVALID_DTYPE)
        .value("FILE_IO_ERROR", astrostack::ErrorCode::FILE_IO_ERROR)
        .value("NOT_IMPLEMENTED", astrostack::ErrorCode::NOT_IMPLEMENTED)
        .value("RUNTIME_ERROR", astrostack::ErrorCode::RUNTIME_ERROR)
        .export_values();
    
    py::enum_<astrostack::Device>(m, "Device")
        .value("CPU", astrostack::Device::CPU)
        .value("CUDA", astrostack::Device::CUDA)
        .export_values();
    
    py::enum_<astrostack::DType>(m, "DType")
        .value("FLOAT32", astrostack::DType::FLOAT32)
        .value("FLOAT64", astrostack::DType::FLOAT64)
        .value("INT32", astrostack::DType::INT32)
        .value("UINT32", astrostack::DType::UINT32)
        .value("INT64", astrostack::DType::INT64)
        .value("UINT64", astrostack::DType::UINT64)
        .export_values();
    
    // Classes
    py::class_<astrostack::TileRegion>(m, "TileRegion")
        .def(py::init<>())
        .def_readwrite("y_start", &astrostack::TileRegion::y_start)
        .def_readwrite("y_end", &astrostack::TileRegion::y_end)
        .def_readwrite("x_start", &astrostack::TileRegion::x_start)
        .def_readwrite("x_end", &astrostack::TileRegion::x_end)
        .def_readwrite("image_height", &astrostack::TileRegion::image_height)
        .def_readwrite("image_width", &astrostack::TileRegion::image_width)
        .def("height", &astrostack::TileRegion::height)
        .def("width", &astrostack::TileRegion::width)
        .def("size", &astrostack::TileRegion::size);
}
