#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdint>

// GGUF Metadata Reader
// Extracts key "general.name" or "general.architecture"

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) return 1;

    uint32_t magic;
    in.read((char*)&magic, 4);
    if (magic != 0x46554747) return 1;
    
    uint32_t version;
    in.read((char*)&version, 4);
    
    uint64_t tensor_count;
    in.read((char*)&tensor_count, 8);
    
    uint64_t kv_count;
    in.read((char*)&kv_count, 8);

    for (uint64_t i = 0; i < kv_count; ++i) {
        uint64_t key_len;
        in.read((char*)&key_len, 8);
        std::string key(key_len, ' ');
        in.read(&key[0], key_len);
        
        uint32_t type;
        in.read((char*)&type, 4);
        
        if (key == "general.name") {
            if (type == 12) { // String
                uint64_t val_len;
                in.read((char*)&val_len, 8);
                std::string val(val_len, ' ');
                in.read(&val[0], val_len);
                std::cout << "Model Name: " << val << std::endl;
            }
        } else if (key == "general.architecture") {
            if (type == 12) {
                uint64_t val_len;
                in.read((char*)&val_len, 8);
                std::string val(val_len, ' ');
                in.read(&val[0], val_len);
                std::cout << "Architecture: " << val << std::endl;
            }
        } else {
            // Skip other keys
            if (type == 12) { // String
                uint64_t len; in.read((char*)&len, 8); in.seekg(len, std::ios::cur);
            } else if (type == 13) { // Array
                uint32_t at; in.read((char*)&at, 4);
                uint64_t al; in.read((char*)&al, 8);
                // Hard to skip array without knowing element size
                // We'll just stop here as we probably found name/arch early.
                break;
            } else if (type < 12) {
                in.seekg(8, std::ios::cur); // Fixed size skip
            } else {
                break;
            }
        }
    }
    return 0;
}
