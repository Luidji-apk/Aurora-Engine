#include "../src/tensor.hpp"
#include <iostream>
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <arm_neon.h>
#include <unistd.h>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <model_path>" << std::endl;
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd == -1) return 1;

    struct stat sb;
    fstat(fd, &sb);
    size_t file_size = sb.st_size;

    size_t test_size = 4096;
    size_t offset = 1024; // Skip potential header

    if (file_size < offset + test_size) {
        if (file_size < test_size) {
             std::cerr << "File too small for test." << std::endl;
             return 1;
        }
        offset = 0;
    }

    void* map = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) return 1;

    int8_t* real_weights = (int8_t*)map + offset;

    auto w_tensor = Tensor::wrap(real_weights, {1, (int)test_size}, INT8);
    auto x_tensor = Tensor::create({1, (int)test_size}, FP32);

    float* x_ptr = x_tensor->data_f32();
    for(int i=0; i<test_size; ++i) x_ptr[i] = 0.5f;

    std::cout << ">>> Aurora Hardware-Level Truth Test <<<" << std::endl;
    std::cout << "Processando 4096 elementos reais do GLM-4..." << std::endl;

    auto start = std::chrono::high_resolution_clock::now();
    
    float32x4_t sum_vec = vdupq_n_f32(0.0f);
    for (int i = 0; i < test_size; i += 8) {
        int8x8_t w_vec8 = vld1_s8(real_weights + i);
        int16x8_t w_vec16 = vmovl_s8(w_vec8);
        
        // Low 4
        int32x4_t w_low = vmovl_s16(vget_low_s16(w_vec16));
        float32x4_t w_f32_low = vcvtq_f32_s32(w_low);
        float32x4_t x_vec_low = vld1q_f32(x_ptr + i);
        sum_vec = vfmaq_f32(sum_vec, x_vec_low, w_f32_low);

        // High 4
        int32x4_t w_high = vmovl_s16(vget_high_s16(w_vec16));
        float32x4_t w_f32_high = vcvtq_f32_s32(w_high);
        float32x4_t x_vec_high = vld1q_f32(x_ptr + i + 4);
        sum_vec = vfmaq_f32(sum_vec, x_vec_high, w_f32_high);
    }
    float final_sum = vaddvq_f32(sum_vec);

    auto end = std::chrono::high_resolution_clock::now();
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    std::cout << "Resultado do Cálculo (Soma Real): " << final_sum << std::endl;
    std::cout << "Latência de Hardware: " << ns << " ns" << std::endl;
    std::cout << "Velocidade Efetiva: " << (test_size / ((double)ns/1e9)) / 1e6 << " Milhões de Op/s" << std::endl;

    munmap(map, offset + test_size);
    close(fd);
    return 0;
}
