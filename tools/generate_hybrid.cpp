#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstring>
#include <cmath>

#include "../src/tensor.hpp"

struct AuroraHeader {
    char magic[7];
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_dim;
    uint32_t vocab_size;
    uint32_t num_tensors;
};

void write_meta(std::ofstream& out, std::string name, std::vector<int> shape, DataType dtype, uint64_t offset, uint64_t size) {
    uint32_t name_len = name.length();
    out.write((char*)&name_len, 4);
    out.write(name.c_str(), name_len);
    
    uint32_t dims = shape.size();
    out.write((char*)&dims, 4);
    for(int s : shape) out.write((char*)&s, 4);
    
    uint32_t dt = (uint32_t)dtype;
    out.write((char*)&dt, 4);
    out.write((char*)&offset, 8);
    out.write((char*)&size, 8);
}

int main() {
    std::string filename = "aurora_v2_hybrid.aurora";
    std::ofstream out(filename, std::ios::binary);
    
    int dim = 128;
    int vocab = 512;
    int layers = 4;
    
    AuroraHeader header;
    strncpy(header.magic, "AURORA", 6);
    header.version = 2;
    header.num_layers = layers;
    header.hidden_dim = dim;
    header.vocab_size = vocab;
    header.num_tensors = layers * 3 + 2; // Norms + Attn + MLP

    out.write((char*)&header, sizeof(header));
    
    // Reserve space for metadata
    uint64_t meta_start = out.tellp();
    for(int i=0; i<header.num_tensors; ++i) {
        // Dummy data for now to calculate offset
        uint32_t dummy = 0;
        out.write((char*)&dummy, 100); 
    }
    
    uint64_t data_offset = out.tellp();
    
    struct TM {
        std::string name;
        std::vector<int> shape;
        DataType dtype;
        std::vector<char> data;
        uint64_t offset;
    };
    std::vector<TM> tensors;

    auto add = [&](std::string name, std::vector<int> shape, DataType dtype) {
        TM t; t.name = name; t.shape = shape; t.dtype = dtype;
        size_t n = 1; for(int s : shape) n *= s;
        
        if (dtype == FP32) t.data.resize(n * 4);
        else if (dtype == Q4_K) t.data.resize(((n + 31)/32) * sizeof(BlockQ4_K));
        else if (dtype == TERNARY) t.data.resize((n * 2 + 7) / 8);
        
        t.offset = data_offset;
        data_offset += t.data.size();
        tensors.push_back(t);
    };

    for(int i=0; i<layers; ++i) {
        std::string p = "blk." + std::to_string(i);
        add(p + ".norm.weight", {dim}, FP32);
        add(p + ".attn_q.weight", {dim, dim}, Q4_K); // 4-bit for precision
        add(p + ".ffn_gate.weight", {dim, dim}, TERNARY); // Ternary for speed
    }
    add("output.norm.weight", {dim}, FP32);
    add("output.weight", {vocab, dim}, Q4_K);

    // Rewrite Metadata
    out.seekp(meta_start);
    for(auto& t : tensors) {
        write_meta(out, t.name, t.shape, t.dtype, t.offset, t.data.size());
    }
    
    // Write Data
    out.seekp(tensors[0].offset);
    for(auto& t : tensors) out.write(t.data.data(), t.data.size());

    out.close();
    std::cout << ">>> Aurora v2 Hybrid Model Generated: " << filename << " <<<" << std::endl;
    return 0;
}
