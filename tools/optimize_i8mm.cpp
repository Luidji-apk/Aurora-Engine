#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstring>
#include "../src/tensor.hpp"

// Tool to optimize Aurora models for i8mm (vsmmla)
// Reorders INT8 weights to 8x2 interleaved format.

struct AuroraHeader {
    char magic[7];
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_dim;
    uint32_t vocab_size;
    uint32_t num_tensors;
};

struct TensorMeta {
    std::string name;
    std::vector<int> shape;
    DataType dtype;
    uint64_t offset;
    uint64_t size;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage: ./optimize_i8mm <input.aurora> <output_i8mm.aurora>" << std::endl;
        return 1;
    }

    std::ifstream in(argv[1], std::ios::binary);
    if (!in) return 1;

    AuroraHeader header;
    in.read((char*)&header, sizeof(header));
    if (strncmp(header.magic, "AURORA", 6) != 0) {
        std::cerr << "Invalid Aurora model." << std::endl;
        return 1;
    }

    std::vector<TensorMeta> metas;
    for (uint32_t i = 0; i < header.num_tensors; ++i) {
        TensorMeta m;
        uint32_t name_len;
        in.read((char*)&name_len, 4);
        char* name = new char[name_len + 1];
        in.read(name, name_len);
        name[name_len] = '\0';
        m.name = name;
        delete[] name;

        uint32_t dims;
        in.read((char*)&dims, 4);
        for (uint32_t j = 0; j < dims; ++j) {
            uint32_t s;
            in.read((char*)&s, 4);
            m.shape.push_back(s);
        }

        uint32_t dt;
        in.read((char*)&dt, 4);
        m.dtype = (DataType)dt;
        in.read((char*)&m.offset, 8);
        in.read((char*)&m.size, 8);
        metas.push_back(m);
    }

    std::ofstream out(argv[2], std::ios::binary);
    out.write((char*)&header, sizeof(header));

    // Placeholder for new metadata
    uint64_t meta_pos = out.tellp();
    for (auto& m : metas) {
        uint32_t dummy = 0;
        out.write((char*)&dummy, 100); 
    }

    uint64_t current_offset = out.tellp();
    std::vector<TensorMeta> new_metas = metas;

    for (size_t i = 0; i < metas.size(); ++i) {
        auto& m = metas[i];
        std::vector<char> data(m.size);
        in.seekg(m.offset);
        in.read(data.data(), m.size);

        new_metas[i].offset = current_offset;

        if (m.dtype == INT8 && m.shape.size() == 2 && m.shape[0] % 2 == 0 && m.shape[1] % 8 == 0) {
            std::cout << "Optimizing tensor: " << m.name << " [" << m.shape[0] << "x" << m.shape[1] << "]" << std::endl;
            int N = m.shape[0];
            int K = m.shape[1];
            std::vector<int8_t> optimized(N * K);
            int8_t* src = (int8_t*)data.data();
            
            // Swizzle to 8x2 interleaved
            for (int n = 0; n < N; n += 2) {
                for (int k = 0; k < K; k += 8) {
                    for (int i = 0; i < 8; ++i) {
                        optimized[(n / 2) * K * 2 + k * 2 + i] = src[n * K + k + i];
                        optimized[(n / 2) * K * 2 + k * 2 + 8 + i] = src[(n + 1) * K + k + i];
                    }
                }
            }
            out.write((char*)optimized.data(), N * K);
            new_metas[i].dtype = INT8_I8MM;
            current_offset += N * K;
        } else {
            out.write(data.data(), m.size);
            current_offset += m.size;
        }
    }

    // Rewrite metadata
    out.seekp(meta_pos);
    for (auto& m : new_metas) {
        uint32_t name_len = m.name.length();
        out.write((char*)&name_len, 4);
        out.write(m.name.c_str(), name_len);
        uint32_t dims = m.shape.size();
        out.write((char*)&dims, 4);
        for (int s : m.shape) out.write((char*)&s, 4);
        uint32_t dt = (uint32_t)m.dtype;
        out.write((char*)&dt, 4);
        out.write((char*)&m.offset, 8);
        out.write((char*)&m.size, 8);
    }

    std::cout << ">>> Optimization Complete: " << argv[2] << " <<<" << std::endl;
    return 0;
}
