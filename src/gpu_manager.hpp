#ifndef AURORA_GPU_MANAGER_HPP
#define AURORA_GPU_MANAGER_HPP

#include <iostream>
#include <vector>
#include <string>
#include <dlfcn.h>

// Minimal OpenCL Types
typedef void* cl_context;
typedef void* cl_command_queue;
typedef void* cl_device_id;
typedef void* cl_platform_id;
typedef void* cl_program;
typedef void* cl_kernel;
typedef void* cl_mem;

namespace aurora {

    class GpuManager {
    public:
        void* handle = nullptr;
        bool available = false;

        // Function pointers
        int (*clGetPlatformIDs)(uint32_t, cl_platform_id*, uint32_t*) = nullptr;
        int (*clGetDeviceIDs)(cl_platform_id, uint64_t, uint32_t, cl_device_id*, uint32_t*) = nullptr;

        bool init() {
            std::cout << "[GPU] Searching for OpenCL driver..." << std::endl;
            const char* paths[] = {
                "/system/vendor/lib64/libOpenCL.so",
                "/system/lib64/libOpenCL.so",
                "/vendor/lib64/libOpenCL.so",
                "libOpenCL.so"
            };

            for(auto path : paths) {
                handle = dlopen(path, RTLD_LAZY);
                if (handle) {
                    std::cout << "[GPU] Loaded OpenCL from: " << path << std::endl;
                    break;
                }
            }

            if (!handle) {
                std::cout << "[GPU] OpenCL not found. GOD_MODE disabled." << std::endl;
                return false;
            }

            // Load symbols (simplified for brevity)
            *(void**)(&clGetPlatformIDs) = dlsym(handle, "clGetPlatformIDs");
            *(void**)(&clGetDeviceIDs) = dlsym(handle, "clGetDeviceIDs");

            if (clGetPlatformIDs) {
                cl_platform_id platform;
                uint32_t num_platforms;
                clGetPlatformIDs(1, &platform, &num_platforms);
                if (num_platforms > 0) {
                    std::cout << "[GPU] OpenCL Platform detected." << std::endl;
                    available = true;
                    return true;
                }
            }

            return false;
        }

        ~GpuManager() {
            if (handle) dlclose(handle);
        }
    };
}

#endif
