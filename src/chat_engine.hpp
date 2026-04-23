#ifndef AURORA_CHAT_ENGINE_HPP
#define AURORA_CHAT_ENGINE_HPP

#include "tokenizer.hpp"
#include "adaptive.hpp"
#include "gguf.hpp"
#include "../kernels/aurora_kernels.hpp"
#include <iostream>
#include <chrono>
#include <thread>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <cstring>

namespace aurora {

    struct KVBlock {
        std::shared_ptr<Tensor> k;
        std::shared_ptr<Tensor> v;
        int used_tokens = 0;
    };

    class KVBlockManager {
    public:
        int block_size = 16;
        int max_blocks = 0;
        std::vector<KVBlock> pool;
        std::vector<int> free_blocks;

        void init(int n_ctx, int n_layer, int n_embd, int b_size = 16) {
            block_size = b_size;
            max_blocks = (n_ctx * n_layer + block_size - 1) / block_size;
            
            std::cout << "[MEMORY] PagedAttention: Allocating " << max_blocks << " blocks of " << block_size << " tokens..." << std::endl;
            
            for(int i = 0; i < max_blocks; ++i) {
                KVBlock b;
                b.k = Tensor::create({block_size, n_embd}, FP32);
                b.v = Tensor::create({block_size, n_embd}, FP32);
                pool.push_back(b);
                free_blocks.push_back(i);
            }
        }

        int alloc_block() {
            if (free_blocks.empty()) return -1;
            int id = free_blocks.back();
            free_blocks.pop_back();
            pool[id].used_tokens = 0;
            return id;
        }

        void free_block(int id) {
            free_blocks.push_back(id);
        }
    };

    class ChatEngine {
    public:
        AdaptiveEngine hw;
        Tokenizer tokenizer;
        GGUFModel model;
        KVBlockManager block_manager;
        
        int n_layer = 0;
        int n_embd = 0;
        int n_head = 0;
        int head_dim = 0;
        int vocab_size = 0;
        
        // Block Table: [layer][block_index]
        std::vector<std::vector<int>> block_tables;
        int n_ctx = 2048;
        int n_tokens_processed = 0;

        void init(const std::string& model_path) {
            std::cout << "\033[1;34m>>> Starting Aurora Chat Engine <<<\033[0m" << std::endl;
            hw.inspect();
            hw.adapt_kernels();

            std::cout << "[DEBUG] Loading model file..." << std::endl;
            if (!model.load(model_path)) {
                std::cerr << "Fatal Error: Failed to load model." << std::endl;
                exit(1);
            }

            std::cout << "[DEBUG] Detecting architecture..." << std::endl;
            detect_arch();

            std::cout << "[DEBUG] Initializing tokenizer..." << std::endl;
            if (!tokenizer.load_from_model(model)) {
                std::cerr << "Warning: Could not load vocabulary from model. Using fallback." << std::endl;
            }

            std::cout << "[MEMORY] Initializing KV Block Manager..." << std::endl;
            block_manager.init(n_ctx, n_layer, n_embd);
            
            block_tables.resize(n_layer);
            for(int l=0; l<n_layer; ++l) {
                int first_block = block_manager.alloc_block();
                block_tables[l].push_back(first_block);
            }
            
            std::cout << "\033[1;32mStatus: Aurora Chat Online (PagedAttention Active).\033[0m" << std::endl;
            std::cout << "------------------------------------------" << std::endl;
        }

        void detect_arch() {
            auto find_meta = [&](const std::string& suffix) -> std::string {
                for(auto const& [key, val] : model.metadata) {
                    if (key.size() >= suffix.size() && key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0) return val;
                }
                return "";
            };

            std::string embd_str = find_meta("embedding_length");
            if (!embd_str.empty()) n_embd = std::stoi(embd_str);
            
            std::string layers_str = find_meta("block_count");
            if (!layers_str.empty()) n_layer = std::stoi(layers_str);
            
            std::string heads_str = find_meta("attention.head_count");
            if (!heads_str.empty()) n_head = std::stoi(heads_str);
            
            std::string ctx_str = find_meta("context_length");
            if (!ctx_str.empty()) n_ctx = std::min(2048, std::stoi(ctx_str));
            
            vocab_size = (int)model.vocab.size();

            if (n_embd == 0 && model.tensors.count("token_embd.weight")) n_embd = model.tensors["token_embd.weight"]->shape[0];
            if (n_layer == 0) n_layer = 32;
            if (n_head == 0) n_head = 32;
            head_dim = n_embd / n_head;
            
            std::cout << "[ARCH] Model Configured:" << std::endl;
            std::cout << "  - Layers: " << n_layer << " | Dim: " << n_embd << " | Heads: " << n_head << std::endl;
            std::cout << "  - Vocab: " << vocab_size << " | Context: " << n_ctx << std::endl;
        }

        void generate_response(const std::string& user_input, float temp = 0.8f, int top_k = 40) {
            std::vector<int> tokens = tokenizer.encode(user_input);
            if (tokens.empty()) return;

            for(size_t i=0; i<tokens.size() - 1; ++i) {
                forward(tokens[i], n_tokens_processed++, temp, top_k);
            }
            
            std::cout << "\033[1;35mAurora:\033[0m ";
            
            int last_token = tokens.back();
            int max_gen = 256;
            
            for(int i=0; i<max_gen; ++i) {
                int next_token = forward(last_token, n_tokens_processed++, temp, top_k);
                
                std::string s = tokenizer.decode(next_token);
                std::cout << s << std::flush;
                
                last_token = next_token;
                if (next_token == tokenizer.eos_token_id || next_token == 2) break;
            }
            std::cout << std::endl;
        }

        int forward(int token, int pos, float temp, int top_k) {
            auto x = Tensor::create({1, n_embd}, FP32);
            get_embedding(token, x);

            for(int l=0; l<n_layer; ++l) {
                auto residual = Tensor::create({1, n_embd}, FP32);
                copy_tensor(residual, x);

                auto x_norm = Tensor::create({1, n_embd}, FP32);
                aurora::rms_norm_neon(x_norm, x, get_tensor("blk." + std::to_string(l) + ".attn_norm.weight"));

                auto q = matmul(x_norm, "blk." + std::to_string(l) + ".attn_q.weight");
                auto k = matmul(x_norm, "blk." + std::to_string(l) + ".attn_k.weight");
                auto v = matmul(x_norm, "blk." + std::to_string(l) + ".attn_v.weight");

                apply_rope(q, k, pos);
                update_cache(k, v, l, pos);

                // Collect block pointers for PagedAttention
                std::vector<void*> k_ptrs, v_ptrs;
                for(int b_id : block_tables[l]) {
                    k_ptrs.push_back(block_manager.pool[b_id].k->data);
                    v_ptrs.push_back(block_manager.pool[b_id].v->data);
                }
                
                auto attn_out = Tensor::create({1, n_embd}, FP32);
                aurora::fused_attention_paged(attn_out, q, k_ptrs, v_ptrs, block_manager.block_size, pos + 1, n_head, head_dim);
                
                auto o = matmul(attn_out, "blk." + std::to_string(l) + ".attn_output.weight");
                add_inplace(o, residual);
                copy_tensor(x, o);
                copy_tensor(residual, x);

                aurora::rms_norm_neon(x_norm, x, get_tensor("blk." + std::to_string(l) + ".ffn_norm.weight"));
                auto gate = matmul(x_norm, "blk." + std::to_string(l) + ".ffn_gate.weight");
                auto up = matmul(x_norm, "blk." + std::to_string(l) + ".ffn_up.weight");
                
                silu_mul_inplace(gate, up);
                auto ffn_out = matmul_direct(gate, "blk." + std::to_string(l) + ".ffn_down.weight");
                
                add_inplace(ffn_out, residual);
                copy_tensor(x, ffn_out);
            }

            auto x_final = Tensor::create({1, n_embd}, FP32);
            aurora::rms_norm_neon(x_final, x, get_tensor("output_norm.weight"));
            auto logits = matmul(x_final, "output.weight");

            return sample(logits, temp, top_k);
        }

        std::shared_ptr<Tensor> get_tensor(const std::string& name) {
            if (model.tensors.count(name)) return model.tensors[name];
            return Tensor::create({1, 1}, FP32); 
        }

        void get_embedding(int token, std::shared_ptr<Tensor> out) {
            auto w = get_tensor("token_embd.weight");
            float* dest = out->data_f32();
            
            if (w->dtype == Q8_0) {
                BlockQ8_0* blocks = (BlockQ8_0*)w->data;
                int start_elem = token * n_embd;
                for (int i = 0; i < n_embd; i += QK_BLOCK_SIZE) {
                    BlockQ8_0& block = blocks[(start_elem + i) / QK_BLOCK_SIZE];
                    float delta = (float)block.delta;
                    for (int j = 0; j < QK_BLOCK_SIZE; ++j) {
                        dest[i + j] = block.weights[j] * delta;
                    }
                }
            } else {
                float* src = w->data_f32() + token * n_embd;
                memcpy(dest, src, n_embd * sizeof(float));
            }
        }

        std::shared_ptr<Tensor> matmul(std::shared_ptr<Tensor> x, const std::string& w_name) {
            auto w = get_tensor(w_name);
            int out_dim = w->shape.size() > 1 ? w->shape[1] : w->shape[0]; 
            auto out = Tensor::create({1, out_dim}, FP32);
            
            if (w->dtype == Q4_K) aurora::matmul_q4k(out, x, w);
            else if (w->dtype == Q4_0) aurora::matmul_q4_0(out, x, w);
            else if (w->dtype == TERNARY) aurora::matmul_ternary(out, x, w);
            else if (w->dtype == INT8_I8MM) aurora::matmul_i8mm_fast(out, x, w, 1.0f);
            else matmul_fp32(out, x, w);
            
            return out;
        }

        std::shared_ptr<Tensor> matmul_direct(std::shared_ptr<Tensor> x, const std::string& w_name) {
            return matmul(x, w_name);
        }

        void matmul_fp32(std::shared_ptr<Tensor> y, std::shared_ptr<Tensor> x, std::shared_ptr<Tensor> w) {
            int K = x->shape[1];
            int N = y->shape[1];
            float* x_ptr = x->data_f32();
            float* w_ptr = w->data_f32();
            float* y_ptr = y->data_f32();

            for(int n=0; n<N; ++n) {
                float sum = 0.0f;
                for(int k=0; k<K; ++k) sum += x_ptr[k] * w_ptr[n*K + k];
                y_ptr[n] = sum;
            }
        }

        void copy_tensor(std::shared_ptr<Tensor> dest, std::shared_ptr<Tensor> src) {
            memcpy(dest->data, src->data, dest->size_bytes);
        }

        void add_inplace(std::shared_ptr<Tensor> acc, std::shared_ptr<Tensor> add) {
            float* a = acc->data_f32();
            float* b = add->data_f32();
            int n = acc->numel();
            for(int i=0; i<n; ++i) a[i] += b[i];
        }

        void silu_mul_inplace(std::shared_ptr<Tensor> target, std::shared_ptr<Tensor> mul) {
            float* t = target->data_f32();
            float* m = mul->data_f32();
            int n = target->numel();
            for(int i=0; i<n; ++i) {
                float val = t[i];
                float silu = val / (1.0f + exp(-val));
                t[i] = silu * m[i];
            }
        }

        void apply_rope(std::shared_ptr<Tensor> q, std::shared_ptr<Tensor> k, int pos) {
            float* qp = q->data_f32();
            float* kp = k->data_f32();
            float theta_base = 10000.0f;
            for (int h = 0; h < n_head; ++h) {
                for (int i = 0; i < head_dim / 2; ++i) {
                    float theta = pos / pow(theta_base, (float)(2 * i) / head_dim);
                    float cos_t = cos(theta);
                    float sin_t = sin(theta);
                    int idx0 = h * head_dim + i;
                    int idx1 = h * head_dim + i + head_dim / 2;
                    float q0 = qp[idx0]; float q1 = qp[idx1];
                    qp[idx0] = q0 * cos_t - q1 * sin_t;
                    qp[idx1] = q0 * sin_t + q1 * cos_t;
                    float k0 = kp[idx0]; float k1 = kp[idx1];
                    kp[idx0] = k0 * cos_t - k1 * sin_t;
                    kp[idx1] = k0 * sin_t + k1 * cos_t;
                }
            }
        }

        void update_cache(std::shared_ptr<Tensor> k, std::shared_ptr<Tensor> v, int layer, int pos) {
            int block_idx = pos / block_manager.block_size;
            int offset = pos % block_manager.block_size;

            if (block_idx >= block_tables[layer].size()) {
                int new_block = block_manager.alloc_block();
                if (new_block == -1) {
                    std::cerr << "Fatal: Out of KV blocks!" << std::endl;
                    exit(1);
                }
                block_tables[layer].push_back(new_block);
            }

            int actual_block_id = block_tables[layer][block_idx];
            float* k_dest = block_manager.pool[actual_block_id].k->data_f32() + offset * n_embd;
            float* v_dest = block_manager.pool[actual_block_id].v->data_f32() + offset * n_embd;

            memcpy(k_dest, k->data_f32(), n_embd * sizeof(float));
            memcpy(v_dest, v->data_f32(), n_embd * sizeof(float));
            
            block_manager.pool[actual_block_id].used_tokens = std::max(block_manager.pool[actual_block_id].used_tokens, offset + 1);
        }

        int sample(std::shared_ptr<Tensor> logits, float temperature, int top_k) {
            float* p = logits->data_f32();
            int n = logits->shape[1];
            if (temperature > 0.0f) for (int i = 0; i < n; ++i) p[i] /= temperature;
            std::vector<std::pair<float, int>> probs;
            for (int i = 0; i < n; ++i) probs.push_back({p[i], i});
            int k = std::min(top_k, n);
            std::partial_sort(probs.begin(), probs.begin() + k, probs.end(), std::greater<std::pair<float, int>>());
            float max_val = probs[0].first;
            float sum = 0.0f;
            for (int i = 0; i < k; ++i) {
                probs[i].first = exp(probs[i].first - max_val);
                sum += probs[i].first;
            }
            float r = (float)rand() / RAND_MAX * sum;
            float acc = 0.0f;
            for (int i = 0; i < k; ++i) {
                acc += probs[i].first;
                if (r <= acc) return probs[i].second;
            }
            return probs[0].second;
        }
    };
}

#endif
