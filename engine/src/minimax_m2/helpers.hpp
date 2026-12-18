#pragma once

#include "batch_moe.hpp"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace mm2 {

struct HelperConfig {
    static constexpr int Max = 3;
    // Indexed in CUDA_VISIBLE_DEVICES order. Zero is a layer GPU, -1 is auto.
    std::array<int, 6> slots{};
    int peer = -1, reserve_mib = 600, peer_slots = 0, prefill_rows = -1, adapt = -1;
    bool by_layer = false, reduce = false;
    int configure(int visible);
    int swaps() const { return adapt >= 0 ? adapt : int(peer >= 0 || reduce); }
};

class Helpers {
  public:
    Helpers(HelperConfig config, int stages, int visible, int capacity, size_t biggest, bool fast, int sm);
    ~Helpers();

    bool claim(int layer, int id, size_t bytes);
    std::span<const uint8_t> owners(int layer) const;
    size_t host_bytes() const;
    size_t gpu_bytes() const;
    void open();
    void upload(int layer, int id, size_t offset, const uint8_t* data, size_t bytes);

    // The host has joined the dense route, so x and weights are ready.
    // Return after launching all helpers. collect() joins their contributions
    // only after the local kernels have been enqueued.
    void begin(BatchMoe::Partition& part, int layer, int primary, std::span<const BatchMoe::Range> ranges,
               const float* x, const float* weights, const int* ids, int rows, bool prompt);
    bool swap(int layer, int old_id, int new_id, uint8_t* outgoing, const uint8_t* incoming, size_t bytes);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace mm2
