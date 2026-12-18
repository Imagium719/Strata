#pragma once
#include "shape.hpp"
#include <cuda_runtime.h>
#include <array>
#include <bitset>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mm2 {

// A per-stage adapter between the physical role spans in one or more GGUF shards and
// Strata's FileExpertSource. Only the largest layer needs pinned staging.
class FileTier {
  public:
    using Triplet = std::array<uint64_t, 3>;
    using Shards = std::array<std::string, 3>;
    struct Reads { size_t blobs = 0, bytes = 0; };
    FileTier(int first, int end);
    ~FileTier();

    void add(int layer, int id, const Triplet& offsets, const Triplet& bytes, const Shards& shards = {});
    size_t staging_bytes() const;
    size_t total_bytes() const;
    void open(const std::string& path);
    uint8_t* staging(int layer, int id) const;
    void predict(int k, const std::vector<float*>& routers);
    void stage_input(const float* norm, int rows, cudaStream_t stream);
    // Single-token decode only. Remove low-mass file reads and rescale the
    // remaining router weights before calling load and combining outputs.
    bool turbo(int layer, const int* ids, float* weights, float threshold, std::bitset<Experts>& dropped) const;
    Reads load(int layer, const int* ids, int rows, const std::bitset<Experts>& dropped = {});
    size_t warmed() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace mm2
