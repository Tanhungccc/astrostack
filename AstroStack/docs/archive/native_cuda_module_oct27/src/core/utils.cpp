#include "astrostack/common.h"
#include <string>

namespace astrostack {

ASTROSTACK_API std::string get_version() {
    return ASTROSTACK_VERSION_STRING;
}

ASTROSTACK_API const char* error_code_to_string(ErrorCode code) {
    switch (code) {
        case ErrorCode::SUCCESS: return "Success";
        case ErrorCode::INVALID_ARGUMENT: return "Invalid argument";
        case ErrorCode::OUT_OF_MEMORY: return "Out of memory";
        case ErrorCode::CUDA_ERROR: return "CUDA error";
        case ErrorCode::INVALID_SHAPE: return "Invalid shape";
        case ErrorCode::INVALID_DTYPE: return "Invalid dtype";
        case ErrorCode::FILE_IO_ERROR: return "File I/O error";
        case ErrorCode::NOT_IMPLEMENTED: return "Not implemented";
        case ErrorCode::RUNTIME_ERROR: return "Runtime error";
        default: return "Unknown error";
    }
}

} // namespace astrostack
