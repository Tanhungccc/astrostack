#include "astrostack/common.h"
#include <iostream>
#include <vector>

int main() {
    std::cout << "AstroStack Native Build Test\n";
    std::cout << "============================\n\n";
    
    std::cout << "Version: " << astrostack::get_version() << "\n";
    
    // Test CUDA availability
    bool cuda_avail = astrostack::cuda_available();
    std::cout << "CUDA Available: " << (cuda_avail ? "YES" : "NO") << "\n";
    
    if (cuda_avail) {
        // Test CUDA kernel
        std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        std::cout << "\nTesting CUDA kernel...\n";
        std::cout << "Before: ";
        for (float v : data) std::cout << v << " ";
        std::cout << "\n";
        
        try {
            astrostack::test_cuda_multiply(data.data(), data.size());
            std::cout << "After:  ";
            for (float v : data) std::cout << v << " ";
            std::cout << "\n";
            std::cout << "CUDA kernel test PASSED\n";
        } catch (const std::exception& e) {
            std::cerr << "CUDA kernel test FAILED: " << e.what() << "\n";
            return 1;
        }
    }
    
    // Test error codes
    std::cout << "\nError code strings:\n";
    for (int i = 0; i <= 8; ++i) {
        auto code = static_cast<astrostack::ErrorCode>(i);
        std::cout << "  " << i << ": " << astrostack::error_code_to_string(code) << "\n";
    }
    
    // Test TileRegion
    astrostack::TileRegion region;
    region.image_height = 1024;
    region.image_width = 1024;
    region.y_start = 0;
    region.y_end = 512;
    region.x_start = 0;
    region.x_end = 512;
    
    std::cout << "\nTileRegion test:\n";
    std::cout << "  Height: " << region.height() << "\n";
    std::cout << "  Width: " << region.width() << "\n";
    std::cout << "  Size: " << region.size() << " pixels\n";
    
    std::cout << "\nAll tests PASSED!\n";
    return 0;
}
