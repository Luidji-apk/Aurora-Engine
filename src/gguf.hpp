#ifndef AURORA_GGUF_HPP
#define AURORA_GGUF_HPP

#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <algorithm>
#include <memory>
#include "tensor.hpp"

#define GGUF_MAGIC 0x46554747

enum GGUFValueType : uint32_t {
    GGUF_TYPE_UINT8   = 0, GGUF_TYPE_INT8    = 1, GGUF_TYPE_UINT16  = 2, GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4, GGUF_TYPE_INT32   = 5, GGUF_TYPE_FLOAT32 = 6, GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8, GGUF_TYPE_ARRAY   = 9, GGUF_TYPE_UINT64  = 10, GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

struct GGUFHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
};

class GGUFModel {
public:
    std::map<std::string, std::shared_ptr<Tensor>> tensors;
    std::vector<std::string> vocab;
    std::map<std::string, std::string> metadata;
    void* mapped_data = nullptr;
    size_t file_size = 0;
    int fd = -1;

    GGUFModel() {}
    ~GGUFModel() { if (mapped_data && mapped_data != MAP_FAILED) munmap(mapped_data, file_size); if (fd != -1) close(fd); }

    std::string read_string(uint8_t*& ptr) {
        if (ptr + 8 > (uint8_t*)mapped_data + file_size) return "";
        uint64_t len = *(uint64_t*)ptr; ptr += 8;
        if (ptr + len > (uint8_t*)mapped_data + file_size) return "";
        std::string str((char*)ptr, len); ptr += len;
        return str;
    }

    void skip_value(uint8_t*& ptr, uint32_t type) {
        if (ptr >= (uint8_t*)mapped_data + file_size) return;
        switch (type) {
            case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: ptr += 1; break;
            case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: ptr += 2; break;
            case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: ptr += 4; break;
            case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: ptr += 8; break;
            case GGUF_TYPE_STRING: { uint64_t len = *(uint64_t*)ptr; ptr += 8 + len; break; }
            case GGUF_TYPE_ARRAY: {
                uint32_t sub_type = *(uint32_t*)ptr; ptr += 4;
                uint64_t len = *(uint64_t*)ptr; ptr += 8;
                for (uint64_t i = 0; i < len; ++i) skip_value(ptr, sub_type);
                break;
            }
        }
    }

    bool load(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd == -1) return false;
        struct stat sb; fstat(fd, &sb); file_size = sb.st_size;
        mapped_data = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped_data == MAP_FAILED) return false;

        uint8_t* ptr = (uint8_t*)mapped_data;
        if (file_size < sizeof(GGUFHeader)) return false;
        GGUFHeader* header = (GGUFHeader*)ptr; ptr += sizeof(GGUFHeader);
        if (header->magic != GGUF_MAGIC) return false;

        std::cout << "[GGUF] " << header->tensor_count << " tensors | " << header->kv_count << " KV pairs." << std::endl;

        for (uint64_t i = 0; i < header->kv_count; ++i) {
            std::string key = read_string(ptr);
            uint32_t type = *(uint32_t*)ptr; ptr += 4;
            if (key.find("tokens") != std::string::npos && type == GGUF_TYPE_ARRAY) {
                uint32_t sub_type = *(uint32_t*)ptr; ptr += 4;
                uint64_t len = *(uint64_t*)ptr; ptr += 8;
                for (uint64_t j = 0; j < len; ++j) vocab.push_back(read_string(ptr));
            } else {
                if (type == GGUF_TYPE_STRING) metadata[key] = read_string(ptr);
                else if (type == GGUF_TYPE_UINT32 || type == GGUF_TYPE_INT32) { metadata[key] = std::to_string(*(uint32_t*)ptr); ptr += 4; }
                else if (type == GGUF_TYPE_UINT64 || type == GGUF_TYPE_INT64) { metadata[key] = std::to_string(*(uint64_t*)ptr); ptr += 8; }
                else skip_value(ptr, type);
            }
        }

        struct TInfo { std::string name; std::vector<int> dims; uint32_t type; uint64_t offset; };
        std::vector<TInfo> infos;
        for (uint64_t i = 0; i < header->tensor_count; ++i) {
            TInfo info; info.name = read_string(ptr);
            uint32_t n_dims = *(uint32_t*)ptr; ptr += 4;
            for(uint32_t d=0; d<n_dims; ++d) { info.dims.push_back((int)*(uint64_t*)ptr); ptr += 8; }
            info.type = *(uint32_t*)ptr; ptr += 4;
            info.offset = *(uint64_t*)ptr; ptr += 8;
            infos.push_back(info);
        }

        uintptr_t align = 32;
        if (metadata.count("general.alignment")) align = std::stoul(metadata["general.alignment"]);
        uintptr_t current_pos = ptr - (uint8_t*)mapped_data;
        uint8_t* data_start = (uint8_t*)mapped_data + ((current_pos + align - 1) & ~(align - 1));

        for (auto& info : infos) {
            auto t = std::make_shared<Tensor>();
            t->shape = info.dims; t->name = info.name;
            
            // Map GGUF Type to Aurora DataType
            if (info.type == 0) t->dtype = FP32;
            else if (info.type == 12) t->dtype = Q4_K;
            else if (info.type == 8) t->dtype = Q8_0;
            else if (info.type == 6) t->dtype = Q4_0;
            else if (info.type == 1) t->dtype = FP32; // F16 fallback
            else t->dtype = FP32;

            if (data_start + info.offset < (uint8_t*)mapped_data + file_size) {
                t->data = (void*)(data_start + info.offset);
            }
            tensors[info.name] = t;
            std::cout << "[DEBUG] Tensor: " << info.name << " | Type: " << info.type << std::endl;
        }

        std::cout << "[GGUF] Load complete." << std::endl;
        return true;
    }
};

#endif
