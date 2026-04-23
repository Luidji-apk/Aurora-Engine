#ifndef AURORA_TENSOR_HPP
#define AURORA_TENSOR_HPP

#include <vector>
#include <string>
#include <iostream>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <arm_neon.h>

// Aurora: A next-gen inference engine for ARM mobile chips.
// Features: Block-wise quantization (Q4_K), NEON i8mm Kernels, and mmap.

enum DataType {
    FP32 = 0,
    INT8 = 1,
    Q4_K = 2, // Block-wise 4-bit quantization (32 elements per block)
    TERNARY = 3, // BitNet 1.58b (-1, 0, 1)
    INT8_I8MM = 4, // Reordered INT8 for i8mm (vsmmla)
    Q8_0 = 5, // Block-wise 8-bit quantization (32 elements per block)
    Q4_0 = 6, // Block-wise 4-bit quantization (standard GGUF)
    Q6_K = 7  // Block-wise 6-bit quantization (standard GGUF)
};

#define QK_BLOCK_SIZE 32

// Block for Q6_K quantization (6-bit)
struct BlockQ6_K {
    uint8_t ql[QK_BLOCK_SIZE / 2];      // 6-bit lower 4 bits
    uint8_t qh[QK_BLOCK_SIZE / 4];      // 6-bit upper 2 bits
    int8_t  scales[QK_BLOCK_SIZE / 16]; // scales
    float16_t delta;                    // delta
};

// Block for Q4_0 quantization
struct BlockQ4_0 {
    float16_t delta; // 16-bit float scale
    uint8_t weights[QK_BLOCK_SIZE / 2]; // 16 bytes for 32 weights
};

// Block for Q8_0 quantization
struct BlockQ8_0 {
    float16_t delta; // 16-bit float scale
    int8_t weights[QK_BLOCK_SIZE]; // 32 bytes for 32 weights
};

// Block for Q4_K quantization
struct BlockQ4_K {
    float16_t scale; // 16-bit float scale for the block
    uint8_t weights[QK_BLOCK_SIZE / 2]; // 16 bytes for 32 weights (4 bits each)
};

struct Tensor {
    std::string name;
    std::vector<int> shape;
    DataType dtype;
    void* data; // Raw data
    size_t size_bytes;
    bool is_owned;

    Tensor() : data(nullptr), size_bytes(0), is_owned(false) {}
    
    ~Tensor() {
        if (is_owned && data) free(data);
    }

    size_t numel() const {
        size_t n = 1;
        for (int s : shape) n *= s;
        return n;
    }

    static std::shared_ptr<Tensor> create(const std::vector<int>& shape, DataType dtype) {
        auto t = std::make_shared<Tensor>();
        t->shape = shape;
        t->dtype = dtype;
        t->is_owned = true;
        
        size_t n = t->numel();
        if (dtype == FP32) t->size_bytes = n * sizeof(float);
        else if (dtype == INT8) t->size_bytes = n * sizeof(int8_t);
        else if (dtype == Q4_K) {
            // Number of blocks
            size_t num_blocks = (n + QK_BLOCK_SIZE - 1) / QK_BLOCK_SIZE;
            t->size_bytes = num_blocks * sizeof(BlockQ4_K);
        } else if (dtype == TERNARY) {
            // 2 bits per weight (packed)
            t->size_bytes = (n * 2 + 7) / 8;
        }
        
        t->data = malloc(t->size_bytes);
        if (!t->data) {
            std::cerr << "Error: Failed to allocate " << t->size_bytes << " bytes for tensor." << std::endl;
            exit(1);
        }
        memset(t->data, 0, t->size_bytes);
        return t;
    }

    static std::shared_ptr<Tensor> wrap(void* ptr, const std::vector<int>& shape, DataType dtype) {
        auto t = std::make_shared<Tensor>();
        t->shape = shape;
        t->dtype = dtype;
        t->data = ptr;
        t->is_owned = false;
        
        size_t n = t->numel();
        if (dtype == FP32) t->size_bytes = n * 4;
        else if (dtype == INT8) t->size_bytes = n;
        else if (dtype == Q4_K) {
            size_t num_blocks = (n + QK_BLOCK_SIZE - 1) / QK_BLOCK_SIZE;
            t->size_bytes = num_blocks * sizeof(BlockQ4_K);
        } else if (dtype == TERNARY) {
            t->size_bytes = (n * 2 + 7) / 8;
        }
        return t;
    }

    float* data_f32() { return (float*)data; }
    int8_t* data_i8() { return (int8_t*)data; }
    BlockQ4_K* data_q4k() { return (BlockQ4_K*)data; }
};

#endif // AURORA_TENSOR_HPP
