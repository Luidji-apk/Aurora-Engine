#include "io_profiler.hpp"
#include <iostream>
#include <iomanip>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    
    auto stats = aurora::profile_storage(argv[1]);
    
    std::cout << ">>> Aurora Storage Revolution Profiler <<<" << std::endl;
    std::cout << "Target: " << argv[1] << std::endl;
    std::cout << "Throughput: " << std::fixed << std::setprecision(2) << stats.throughput_mb_s << " MB/s" << std::endl;
    std::cout << "Cold Read (I/O Bound): " << stats.cold_read_latency_ms << " ms" << std::endl;
    std::cout << "Warm Read (RAM/Cache Bound): " << stats.warm_read_latency_ms << " ms" << std::endl;
    
    if (stats.throughput_mb_s > 400) {
        std::cout << "Revolution: UFS 3.0+ Detected. High-Speed Paging Enabled." << std::endl;
    } else {
        std::cout << "Optimization: SD/Slow Storage. Layer Pre-fetching Recommended." << std::endl;
    }
    
    return 0;
}
