#ifndef AURORA_IO_PROFILER_HPP
#define AURORA_IO_PROFILER_HPP

#include <iostream>
#include <chrono>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

namespace aurora {
    struct IOStats {
        double cold_read_latency_ms;
        double warm_read_latency_ms;
        double throughput_mb_s;
    };

    IOStats profile_storage(const char* path) {
        IOStats stats;
        int fd = open(path, O_RDONLY);
        if (fd == -1) return {0, 0, 0};

        const size_t test_size = 1024 * 1024 * 64; // 64MB test
        std::vector<char> buffer(test_size);

        // Cold Read (Direct from storage)
        auto start = std::chrono::high_resolution_clock::now();
        read(fd, buffer.data(), test_size);
        auto end = std::chrono::high_resolution_clock::now();
        stats.cold_read_latency_ms = std::chrono::duration<double, std::milli>(end - start).count();
        stats.throughput_mb_s = (test_size / (1024.0 * 1024.0)) / (stats.cold_read_latency_ms / 1000.0);

        // Warm Read (Likely from Page Cache)
        lseek(fd, 0, SEEK_SET);
        start = std::chrono::high_resolution_clock::now();
        read(fd, buffer.data(), test_size);
        end = std::chrono::high_resolution_clock::now();
        stats.warm_read_latency_ms = std::chrono::duration<double, std::milli>(end - start).count();

        close(fd);
        return stats;
    }
}
#endif
