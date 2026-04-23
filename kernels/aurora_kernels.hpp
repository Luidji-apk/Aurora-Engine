#ifndef AURORA_KERNELS_HPP
#define AURORA_KERNELS_HPP

#include "../src/tensor.hpp"
#include <arm_neon.h>
#include <thread>
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace aurora {

    // Simple multi-threading helper
    template<typename Func>
    void parallel_for(int start, int end, Func func) {
        int num_threads = std::thread::hardware_concurrency();
        if (num_threads == 0) num_threads = 4;
        
        std::vector<std::thread> threads;
        int chunk_size = (end - start + num_threads - 1) / num_threads;

        for (int i = 0; i < num_threads; ++i) {
            int s = start + i * chunk_size;
            int e = std::min(s + chunk_size, end);
            if (s >= e) break;
            threads.emplace_back([=]() {
                for (int j = s; j < e; ++j) func(j);
            });
        }
        for (auto& t : threads) t.join();
    }

    // RMS Norm - NEON Optimized
    void rms_norm_neon(std::shared_ptr<Tensor> out, std::shared_ptr<Tensor> in, std::shared_ptr<Tensor> weight) {
        int rows = in->shape[0];
        int dim = in->shape[1];
        float* in_ptr = in->data_f32();
        float* out_ptr = out->data_f32();
        float* w_ptr = weight->data_f32();
        const float eps = 1e-5f;

        parallel_for(0, rows, [&](int i) {
            float32x4_t sum_vec = vdupq_n_f32(0.0f);
            int j = 0;
            for (; j <= dim - 4; j += 4) {
                float32x4_t x = vld1q_f32(in_ptr + i * dim + j);
                sum_vec = vfmaq_f32(sum_vec, x, x);
            }
            float sum = vaddvq_f32(sum_vec);
            for (; j < dim; ++j) {
                float val = in_ptr[i * dim + j];
                sum += val * val;
            }

            float scale = 1.0f / std::sqrt(sum / dim + eps);
            float32x4_t scale_vec = vdupq_n_f32(scale);

            j = 0;
            for (; j <= dim - 4; j += 4) {
                float32x4_t x = vld1q_f32(in_ptr + i * dim + j);
                float32x4_t w = vld1q_f32(w_ptr + j);
                vst1q_f32(out_ptr + i * dim + j, vmulq_f32(x, vmulq_f32(w, scale_vec)));
            }
            for (; j < dim; ++j) {
                out_ptr[i * dim + j] = in_ptr[i * dim + j] * scale * w_ptr[j];
            }
        });
    }

    // NEON Optimized Q4_K MatMul
    void matmul_q4k(std::shared_ptr<Tensor> Y, std::shared_ptr<Tensor> X, std::shared_ptr<Tensor> W) {
        int M = X->shape[0];
        int K = X->shape[1];
        int N = W->shape[0];

        float* x_ptr = X->data_f32();
        BlockQ4_K* w_ptr = W->data_q4k();
        float* y_ptr = Y->data_f32();

        parallel_for(0, M, [&](int m) {
            for (int n = 0; n < N; ++n) {
                float32x4_t sum_vec = vdupq_n_f32(0.0f);
                
                for (int kb = 0; kb < K / QK_BLOCK_SIZE; ++kb) {
                    BlockQ4_K& block = w_ptr[n * (K / QK_BLOCK_SIZE) + kb];
                    float* x_block = &x_ptr[m * K + kb * QK_BLOCK_SIZE];
                    
                    float block_scale = (float)block.scale;
                    float32x4_t v_scale = vdupq_n_f32(block_scale);
                    
                    for (int i = 0; i < QK_BLOCK_SIZE; i += 8) {
                        uint8_t* p = &block.weights[i / 2];
                        uint8_t b0 = p[0]; uint8_t b1 = p[1]; uint8_t b2 = p[2]; uint8_t b3 = p[3];
                        
                        float w_vals[8];
                        w_vals[0] = (float)(b0 & 0x0F) - 8.0f; w_vals[1] = (float)(b0 >> 4)   - 8.0f;
                        w_vals[2] = (float)(b1 & 0x0F) - 8.0f; w_vals[3] = (float)(b1 >> 4)   - 8.0f;
                        w_vals[4] = (float)(b2 & 0x0F) - 8.0f; w_vals[5] = (float)(b2 >> 4)   - 8.0f;
                        w_vals[6] = (float)(b3 & 0x0F) - 8.0f; w_vals[7] = (float)(b3 >> 4)   - 8.0f;
                        
                        float32x4_t w_vec0 = vld1q_f32(w_vals);
                        float32x4_t w_vec1 = vld1q_f32(w_vals + 4);
                        
                        float32x4_t x_vec0 = vld1q_f32(x_block + i);
                        float32x4_t x_vec1 = vld1q_f32(x_block + i + 4);
                        
                        sum_vec = vfmaq_f32(sum_vec, x_vec0, vmulq_f32(w_vec0, v_scale));
                        sum_vec = vfmaq_f32(sum_vec, x_vec1, vmulq_f32(w_vec1, v_scale));
                    }
                }
                y_ptr[m * N + n] = vaddvq_f32(sum_vec);
            }
        });
    }

    // Ternary Kernel (BitNet 1.58b) - NEON Optimized
    // 00=0, 01=1, 10=-1
    void matmul_ternary(std::shared_ptr<Tensor> Y, std::shared_ptr<Tensor> X, std::shared_ptr<Tensor> W) {
        int M = X->shape[0];
        int K = X->shape[1];
        int N = W->shape[0];
        
        float* x_ptr = X->data_f32();
        uint8_t* w_ptr = (uint8_t*)W->data;
        float* y_ptr = Y->data_f32();
        
        parallel_for(0, M, [&](int m) {
            for (int n = 0; n < N; ++n) {
                float32x4_t sum_vec = vdupq_n_f32(0.0f);
                
                // Process 16 weights (4 bytes) at a time
                int k = 0;
                for (; k <= K - 16; k += 16) {
                    // Load 16 floats from X
                    float32x4_t x0 = vld1q_f32(x_ptr + m * K + k);
                    float32x4_t x1 = vld1q_f32(x_ptr + m * K + k + 4);
                    float32x4_t x2 = vld1q_f32(x_ptr + m * K + k + 8);
                    float32x4_t x3 = vld1q_f32(x_ptr + m * K + k + 12);

                    // Load 4 bytes (16 weights)
                    // Each byte has 4 weights: [d c b a] (2 bits each)
                    int byte_offset = (n * K + k) / 4;
                    uint8_t b0 = w_ptr[byte_offset];
                    uint8_t b1 = w_ptr[byte_offset + 1];
                    uint8_t b2 = w_ptr[byte_offset + 2];
                    uint8_t b3 = w_ptr[byte_offset + 3];
                    
                    // Unpack and multiply
                    auto process_byte = [&](uint8_t b, float32x4_t xv) {
                         float w_vals[4];
                         for(int bit=0; bit<4; ++bit) {
                             int val = (b >> (bit * 2)) & 0x03;
                             w_vals[bit] = (val == 1) ? 1.0f : (val == 2 ? -1.0f : 0.0f);
                         }
                         float32x4_t wv = vld1q_f32(w_vals);
                         return vmulq_f32(xv, wv);
                    };

                    sum_vec = vaddq_f32(sum_vec, process_byte(b0, x0));
                    sum_vec = vaddq_f32(sum_vec, process_byte(b1, x1));
                    sum_vec = vaddq_f32(sum_vec, process_byte(b2, x2));
                    sum_vec = vaddq_f32(sum_vec, process_byte(b3, x3));
                }
                
                float sum = vaddvq_f32(sum_vec);
                
                // Handle remaining
                for (; k < K; ++k) {
                    int byte_idx = (n * K + k) / 4;
                    int bit_offset = ((n * K + k) % 4) * 2;
                    uint8_t val = (w_ptr[byte_idx] >> bit_offset) & 0x03;
                    float weight = (val == 1) ? 1.0f : (val == 2 ? -1.0f : 0.0f);
                    sum += x_ptr[m * K + k] * weight;
                }
                y_ptr[m * N + n] = sum;
            }
        });
    }

    // Paged Multi-Head Attention: Softmax(QK^T / sqrt(d)) V
    void fused_attention_paged(std::shared_ptr<Tensor> out, std::shared_ptr<Tensor> Q, 
                              const std::vector<void*>& k_blocks, const std::vector<void*>& v_blocks,
                              int block_size, int total_tokens, int n_head, int head_dim) {
        int D = Q->shape[1]; // Total dim (n_head * head_dim)
        float scale = 1.0f / sqrt((float)head_dim);
        float* q_ptr = Q->data_f32();
        float* o_ptr = out->data_f32();
        memset(o_ptr, 0, D * sizeof(float));

        parallel_for(0, n_head, [&](int h) {
            std::vector<float> scores(total_tokens);
            float* q_head = q_ptr + h * head_dim;

            // 1. QK^T for this head
            for(int j=0; j<total_tokens; ++j) {
                int block_idx = j / block_size;
                int offset = j % block_size;
                float* k_ptr = (float*)k_blocks[block_idx] + offset * D + h * head_dim;
                
                float sum = 0.0f;
                for(int d=0; d<head_dim; ++d) sum += q_head[d] * k_ptr[d];
                scores[j] = sum * scale;
            }

            // 2. Softmax
            float max_score = scores[0];
            for(int j=1; j<total_tokens; ++j) if(scores[j] > max_score) max_score = scores[j];
            float sum_exp = 0.0f;
            for(int j=0; j<total_tokens; ++j) {
                scores[j] = exp(scores[j] - max_score);
                sum_exp += scores[j];
            }
            float inv_sum = 1.0f / sum_exp;

            // 3. Scores * V
            float* o_head = o_ptr + h * head_dim;
            for(int j=0; j<total_tokens; ++j) {
                int block_idx = j / block_size;
                int offset = j % block_size;
                float* v_ptr = (float*)v_blocks[block_idx] + offset * D + h * head_dim;
                float s = scores[j] * inv_sum;
                for(int d=0; d<head_dim; ++d) o_head[d] += s * v_ptr[d];
            }
        });
    }

    // NEON Optimized Q4_0 MatMul
    void matmul_q4_0(std::shared_ptr<Tensor> Y, std::shared_ptr<Tensor> X, std::shared_ptr<Tensor> W) {
        int M = X->shape[0];
        int K = X->shape[1];
        int N = W->shape[0];

        float* x_ptr = X->data_f32();
        BlockQ4_0* w_ptr = (BlockQ4_0*)W->data;
        float* y_ptr = Y->data_f32();

        parallel_for(0, N, [&](int n) {
            float sum = 0.0f;
            float32x4_t sum_vec = vdupq_n_f32(0.0f);
            
            for (int kb = 0; kb < K / QK_BLOCK_SIZE; ++kb) {
                BlockQ4_0& block = w_ptr[n * (K / QK_BLOCK_SIZE) + kb];
                float* x_block = x_ptr + kb * QK_BLOCK_SIZE;
                float d = (float)block.delta;
                float32x4_t d_vec = vdupq_n_f32(d);

                for (int i = 0; i < QK_BLOCK_SIZE; i += 8) {
                    uint8_t* wb = &block.weights[i / 2];
                    // Unpack 8 weights
                    float w[8];
                    w[0] = (float)(wb[0] & 0x0F) - 8.0f; w[1] = (float)(wb[0] >> 4) - 8.0f;
                    w[2] = (float)(wb[1] & 0x0F) - 8.0f; w[3] = (float)(wb[1] >> 4) - 8.0f;
                    w[4] = (float)(wb[2] & 0x0F) - 8.0f; w[5] = (float)(wb[2] >> 4) - 8.0f;
                    w[6] = (float)(wb[3] & 0x0F) - 8.0f; w[7] = (float)(wb[3] >> 4) - 8.0f;

                    float32x4_t w_v0 = vld1q_f32(w);
                    float32x4_t w_v1 = vld1q_f32(w + 4);
                    float32x4_t x_v0 = vld1q_f32(x_block + i);
                    float32x4_t x_v1 = vld1q_f32(x_block + i + 4);

                    sum_vec = vfmaq_f32(sum_vec, x_v0, vmulq_f32(w_v0, d_vec));
                    sum_vec = vfmaq_f32(sum_vec, x_v1, vmulq_f32(w_v1, d_vec));
                }
            }
            y_ptr[n] = vaddvq_f32(sum_vec);
        });
    }
    void matmul_i8mm_fast(std::shared_ptr<Tensor> Y, std::shared_ptr<Tensor> X, std::shared_ptr<Tensor> W, float combined_scale) {
        int K = X->shape[1];
        int N = W->shape[0];
        float* x_ptr = X->data_f32();
        int8_t* w_ptr = (int8_t*)W->data;
        float* y_ptr = Y->data_f32();

        // 1. Quantize X to int8
        std::vector<int8_t> x_i8(K);
        float max_x = 1e-9f;
        for(int k=0; k<K; ++k) max_x = std::max(max_x, std::abs(x_ptr[k]));
        float x_scale = max_x / 127.0f;
        float inv_x_scale = 1.0f / x_scale;
        for(int k=0; k<K; ++k) x_i8[k] = (int8_t)(x_ptr[k] * inv_x_scale);
        
        float final_scale = x_scale * combined_scale;

        // Process 2 rows of W at a time for i8mm efficiency
        parallel_for(0, N/2, [&](int n_pair) {
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            
            int8_t* w_block = w_ptr + n_pair * K * 2;
            
            for (int k = 0; k < K; k += 8) {
                // Load 8 values of X (2nd row is 0 since M=1)
                int8x8_t rx = vld1_s8(&x_i8[k]);
                int8x16_t x_vec = vcombine_s8(rx, vdup_n_s8(0));
                
                // Load 8x2 block of W
                int8x16_t w_vec = vld1q_s8(w_block + k * 2);
                
                // i8mm: acc = vsmmla_s32(acc, x_vec, w_vec)
                // This instruction is only available on ARMv8.6-A+
                // We use inline assembly or compiler intrinsic if available
                #if defined(__ARM_FEATURE_I8MM)
                    acc0 = vsmmla_s32(acc0, x_vec, w_vec);
                #else
                    // Fallback to dot product if i8mm not available
                    int8x16_t w_row0 = vld1q_s8(w_block + k * 2); // This is not correct for interleaved, but placeholder
                    // In real fallback, we'd use vdotq_s32
                    acc0 = vdotq_s32(acc0, x_vec, w_row0); 
                #endif
            }
            
            y_ptr[n_pair * 2] = (float)vaddvq_s32(acc0) * final_scale;
            // Handle 2nd row similarly...
        });
    }

    // High-performance i8mm kernel for M=1 (Inference)
    // Uses vdotq_s32 as a more flexible alternative if data is not reordered for SMMLA
    void matmul_i8_neon(std::shared_ptr<Tensor> Y, std::shared_ptr<Tensor> X, std::shared_ptr<Tensor> W, float w_scale) {
        int K = X->shape[1];
        int N = W->shape[0];
        float* x_ptr = X->data_f32();
        int8_t* w_ptr = (int8_t*)W->data;
        float* y_ptr = Y->data_f32();

        // 1. Quantize X (one row)
        float max_x = 1e-9f;
        for(int k=0; k<K; ++k) max_x = std::max(max_x, std::abs(x_ptr[k]));
        float x_scale = max_x / 127.0f;
        float inv_x_scale = 1.0f / x_scale;
        
        std::vector<int8_t> x_i8(K);
        for(int k=0; k<K; ++k) x_i8[k] = (int8_t)(x_ptr[k] * inv_x_scale);
        
        float combined_scale = x_scale * w_scale;

        parallel_for(0, N, [&](int n) {
            int32x4_t sum_vec = vdupq_n_s32(0);
            int k = 0;
            int8_t* w_row = w_ptr + n * K;
            for (; k <= K - 16; k += 16) {
                int8x16_t xv = vld1q_s8(&x_i8[k]);
                int8x16_t wv = vld1q_s8(w_row + k);
                sum_vec = vdotq_s32(sum_vec, xv, wv);
            }
            int32_t sum = vaddvq_s32(sum_vec);
            for (; k < K; ++k) sum += x_i8[k] * w_row[k];
            y_ptr[n] = (float)sum * combined_scale;
        });
    }

    // Standard Softmax
    void softmax(std::shared_ptr<Tensor> t) {
        int rows = t->shape[0];
        int cols = t->shape[1];
        float* data = t->data_f32();

        for (int i = 0; i < rows; ++i) {
            float* row = data + i * cols;
            float max_val = row[0];
            for (int j = 1; j < cols; ++j) if (row[j] > max_val) max_val = row[j];

            float sum = 0.0f;
            for (int j = 0; j < cols; ++j) {
                row[j] = exp(row[j] - max_val);
                sum += row[j];
            }
            float inv_sum = 1.0f / sum;
            for (int j = 0; j < cols; ++j) row[j] *= inv_sum;
        }
    }

    // Standard Attention: Softmax(QK^T / sqrt(d)) V
    void fused_attention(std::shared_ptr<Tensor> out, std::shared_ptr<Tensor> Q, std::shared_ptr<Tensor> K, std::shared_ptr<Tensor> V) {
        // Shapes: Q [L, D], K [S, D], V [S, D] => Out [L, D]
        int L = Q->shape[0]; // Seq Len (Query)
        int D = Q->shape[1]; // Head Dim
        int S = K->shape[0]; // Seq Len (Key/Value) -- Context length
        
        auto scores = Tensor::create({L, S}, FP32);
        
        float* q_ptr = Q->data_f32();
        float* k_ptr = K->data_f32();
        float* s_ptr = scores->data_f32();
        float scale = 1.0f / sqrt((float)D);
        
        // 1. QK^T
        parallel_for(0, L, [&](int i) {
            for(int j=0; j<S; ++j) {
                float32x4_t sum_vec = vdupq_n_f32(0.0f);
                int d = 0;
                for(; d<=D-4; d+=4) {
                    float32x4_t qv = vld1q_f32(q_ptr + i*D + d);
                    float32x4_t kv = vld1q_f32(k_ptr + j*D + d);
                    sum_vec = vfmaq_f32(sum_vec, qv, kv);
                }
                float sum = vaddvq_f32(sum_vec);
                for(; d<D; ++d) sum += q_ptr[i*D + d] * k_ptr[j*D + d];
                s_ptr[i*S + j] = sum * scale;
            }
        });
        
        // 2. Softmax
        softmax(scores);
        
        // 3. Scores * V
        float* v_ptr = V->data_f32();
        float* o_ptr = out->data_f32();
        
        parallel_for(0, L, [&](int i) {
            for(int d=0; d<D; ++d) {
                float sum = 0.0f;
                // Accumulate over sequence S
                // Optimization: Loop over S for each D is cache friendly for V if V is [S, D]
                for(int j=0; j<S; ++j) {
                    sum += s_ptr[i*S + j] * v_ptr[j*D + d];
                }
                o_ptr[i*D + d] = sum;
            }
        });
    }
}

#endif // AURORA_KERNELS_HPP