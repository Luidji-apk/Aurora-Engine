#ifndef AURORA_MODEL_HPP
#define AURORA_MODEL_HPP

#include <cstdint>
#include "tensor.hpp"
#include <map>
#include <string>
#include <vector>
#include <iostream>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cstring>

struct AuroraHeader {
    char magic[7]; // "AURORA\0"
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_dim;
    uint32_t vocab_size;
    uint32_t num_tensors;
};

class AuroraModel {
public:
    std::map<std::string, std::shared_ptr<Tensor>> tensors;
    void* mapped_data;
    size_t file_size;
    int fd;

    AuroraModel() : mapped_data(nullptr), fd(-1), file_size(0) {}

    ~AuroraModel() {
        if (mapped_data && mapped_data != MAP_FAILED) munmap(mapped_data, file_size);
        if (fd != -1) close(fd);
    }

    bool load(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd == -1) return false;

        struct stat sb;
        fstat(fd, &sb);
        file_size = sb.st_size;

        mapped_data = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped_data == MAP_FAILED) return false;

        if (file_size < sizeof(AuroraHeader)) {
            std::cerr << "File too small to be a valid model." << std::endl;
            return false;
        }

        char* ptr = (char*)mapped_data;
        AuroraHeader* header = (AuroraHeader*)ptr;
        ptr += sizeof(AuroraHeader);

        if (strncmp(header->magic, "AURORA", 6) != 0) {
            std::cerr << "Invalid Aurora format" << std::endl;
            return false;
        }

        std::cout << "--- Aurora Engine v" << header->version << " ---" << std::endl;
        std::cout << "Layers: " << header->num_layers << " | Dim: " << header->hidden_dim << std::endl;

        uintptr_t end_addr = (uintptr_t)mapped_data + file_size;

        for (uint32_t i = 0; i < header->num_tensors; ++i) {
            if ((uintptr_t)ptr + 4 > end_addr) return false;
            uint32_t name_len = *(uint32_t*)ptr; ptr += 4;
            
            if ((uintptr_t)ptr + name_len > end_addr) return false;
            std::string name(ptr, name_len); ptr += name_len;

            if ((uintptr_t)ptr + 4 > end_addr) return false;
            uint32_t dims = *(uint32_t*)ptr; ptr += 4;
            
            std::vector<int> shape;
            for(uint32_t j=0; j<dims; ++j) {
                if ((uintptr_t)ptr + 4 > end_addr) return false;
                shape.push_back(*(int*)ptr); ptr += 4;
            }

            if ((uintptr_t)ptr + 20 > end_addr) return false; // 4 (dtype) + 8 (offset) + 8 (size)
            DataType dtype = (DataType)*(uint32_t*)ptr; ptr += 4;
            uint64_t offset = *(uint64_t*)ptr; ptr += 8;
            uint64_t size = *(uint64_t*)ptr; ptr += 8;

            if (offset + size > file_size) {
                std::cerr << "Tensor " << name << " exceeds file bounds." << std::endl;
                return false;
            }

            tensors[name] = Tensor::wrap((char*)mapped_data + offset, shape, dtype);
            tensors[name]->name = name;
        }

        return true;
    }

    std::shared_ptr<Tensor> get(const std::string& name) { return tensors[name]; }
};

#endif // AURORA_MODEL_HPP
