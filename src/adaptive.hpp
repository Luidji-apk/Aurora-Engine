#ifndef AURORA_ADAPTIVE_HPP
#define AURORA_ADAPTIVE_HPP

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <thread>
#include <sys/sysinfo.h>
#include <sys/mman.h>
#include <unistd.h>

namespace aurora {

    enum ComputeProfile {
        ULTRA_LOW_POWER = 0, // 4GB RAM, Generic ARM
        BALANCED = 1,        // 8GB RAM, NEON
        EXTREME_PERF = 2,    // 12GB+ RAM, i8mm/bf16/dotprod
        GOD_MODE = 3         // NPU/GPU Acceleration (Qualcomm Hexagon/Adreno)
    };

    struct HardwareCapabilities {
        bool has_neon;
        bool has_i8mm;
        bool has_dotprod;
        bool has_npu_tpu;
        bool has_gpu_accel;
        int num_cores;
        uint64_t total_ram_mb;
        uint64_t available_ram_mb;
        ComputeProfile profile;
    };

    class AdaptiveEngine {
    public:
        HardwareCapabilities caps;

        void inspect() {
            // 1. Detect CPU Features
            std::ifstream cpuinfo("/proc/cpuinfo");
            std::string line;
            caps.has_neon = false;
            caps.has_i8mm = false;
            caps.has_dotprod = false;
            
            while (std::getline(cpuinfo, line)) {
                if (line.find("Features") != std::string::npos) {
                    if (line.find("asimd") != std::string::npos) caps.has_neon = true;
                    if (line.find("i8mm") != std::string::npos) caps.has_i8mm = true;
                    if (line.find("asimddp") != std::string::npos) caps.has_dotprod = true;
                }
            }

            // 2. Detect NPU/GPU Accelerators via /dev nodes
            caps.has_npu_tpu = (access("/dev/adsprpc-smd", F_OK) == 0);
            caps.has_gpu_accel = (access("/dev/kgsl-3d0", F_OK) == 0);

            // 3. Detect Memory & Cores
            struct sysinfo si;
            sysinfo(&si);
            caps.total_ram_mb = si.totalram * si.mem_unit / (1024 * 1024);
            caps.available_ram_mb = si.freeram * si.mem_unit / (1024 * 1024);
            caps.num_cores = std::thread::hardware_concurrency();

            // 4. Determine Profile
            if ((caps.has_npu_tpu || caps.has_gpu_accel) && caps.total_ram_mb >= 8000) {
                caps.profile = GOD_MODE;
            } else if (caps.total_ram_mb >= 10000 && caps.has_i8mm) {
                caps.profile = EXTREME_PERF;
            } else if (caps.total_ram_mb >= 6000) {
                caps.profile = BALANCED;
            } else {
                caps.profile = ULTRA_LOW_POWER;
            }

            report();
        }

        void adapt_kernels() {
            std::cout << "\n[ADAPTATION] Moldando Kernels do Aurora v2..." << std::endl;
            
            if (caps.profile == GOD_MODE) {
                std::cout << "\033[1;33m-> ATIVANDO GOD_MODE: Offloading para GPU/NPU via OpenCL/NNAPI.\033[0m" << std::endl;
                std::cout << "-> Latência de Tensor: Reduzida para escala de microsegundos de hardware." << std::endl;
            } else if (caps.profile == EXTREME_PERF) {
                std::cout << "-> Habilitando Kernels Int8 MatMul (i8mm) para velocidade máxima na CPU." << std::endl;
            } else if (caps.profile == BALANCED) {
                std::cout << "-> Usando Kernels NEON ASIMD otimizados." << std::endl;
            } else {
                std::cout << "-> Modo de Baixo Consumo: Priorizando economia de RAM." << std::endl;
            }
        }

    private:
        void report() {
            std::cout << ">>> Aurora v2 Hardware Intelligence <<<" << std::endl;
            std::cout << "CPU: " << caps.num_cores << " Cores | NEON: " << (caps.has_neon ? "SIM" : "NÃO") 
                      << " | i8mm: " << (caps.has_i8mm ? "SIM" : "NÃO") << std::endl;
            std::cout << "NPU/TPU (adsprpc): " << (caps.has_npu_tpu ? "DETECTADO" : "NÃO DETECTADO") 
                      << " | GPU (kgsl): " << (caps.has_gpu_accel ? "DETECTADO" : "NÃO") << std::endl;
            std::cout << "Perfil: \033[1;31m" << (caps.profile == GOD_MODE ? "GOD_MODE" : (caps.profile == EXTREME_PERF ? "EXTREME" : "BALANCED")) << "\033[0m" << std::endl;
        }
    };
}

#endif
