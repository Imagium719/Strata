#pragma once
#include "ops.hpp"
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Opt-in sidecar for the RP layout. Offsets are indexed by the packed router
// rows, independent of the current cache placement of the experts.
namespace mm2 {
constexpr size_t OffsetElements = size_t(Experts) * Hidden;
constexpr size_t OffsetBytes = OffsetElements * sizeof(half);

inline uint32_t offset_crc(const std::vector<uint16_t>& words) {
    std::array<uint32_t, 256> table;
    for (unsigned i = 0; i < 256; ++i) {
        uint32_t v = i;
        for (int j = 0; j < 8; ++j) v = (v >> 1) ^ (v & 1 ? 0xedb88320u : 0);
        table[i] = v;
    }
    uint32_t crc = ~0u;
    for (uint16_t u : words) {
        if ((u & 0x7c00u) == 0x7c00u) throw std::runtime_error("nonfinite expert offset");
        crc = (crc >> 8) ^ table[(crc ^ u) & 255];
        crc = (crc >> 8) ^ table[(crc ^ (u >> 8)) & 255];
    }
    return ~crc;
}

inline std::vector<uint16_t> load_offsets(const std::string& path, const std::string& recipe) {
    static_assert(sizeof(half) == sizeof(uint16_t));
    std::ifstream in(path, std::ios::binary);
    char magic[8], hash[64];
    uint32_t dims[4];
    if (!in.read(magic, 8) || std::string(magic, 8) != std::string("M2OFST1\0", 8) ||
        !in.read(hash, 64) || std::string(hash, 64) != recipe ||
        !in.read(reinterpret_cast<char*>(dims), sizeof(dims)) ||
        dims[0] != Layers || dims[1] != Experts || dims[2] != Hidden)
        throw std::runtime_error("wrong expert offset file, dimensions or model recipe");
    std::vector<uint16_t> words(Layers * OffsetElements);
    if (!in.read(reinterpret_cast<char*>(words.data()), Layers * OffsetBytes) || in.peek() != EOF ||
        offset_crc(words) != dims[3])
        throw std::runtime_error("damaged expert offsets");
    return words;
}

void offset_residual(float* x, const float* y, const int* ids, const float* weights,
                     const half* offsets, cudaStream_t stream, int rows);
} // namespace mm2
