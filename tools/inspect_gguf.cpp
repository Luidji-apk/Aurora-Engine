#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdint>

// Simple GGUF Header Inspector
struct GGUFHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
};

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) return 1;

    GGUFHeader h;
    in.read((char*)&h, sizeof(h));

    if (h.magic != 0x46554747) { // "GGUF"
        std::cout << "Invalid GGUF magic" << std::endl;
        return 1;
    }

    std::cout << "GGUF v" << h.version << " | Tensors: " << h.tensor_count << " | KV pairs: " << h.kv_count << std::endl;
    return 0;
}
