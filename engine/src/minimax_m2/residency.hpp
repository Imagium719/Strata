#pragma once

#include "ops.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/hy4flash_gguf/expert_heat.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <bitset>
#include <span>
#include <vector>

namespace mm2 {

// One owner per card. Layer indices are global. Expert IDs stay unchanged across swaps.
class Helpers;
class Residency {
  public:
    struct Plan {
        int resident;
        size_t bytes; // gate, up and down of one expert
        int count = Experts; // Physical expert rows, before padding the router.
        int offset = 0;      // First global router ID in this precision group.
        int total = 0;       // When set, ignore valid IDs belonging to the other group.
        std::vector<int> initial{}; // Optional local IDs to place in the device slots.
    };
    struct Mapping {
        std::array<const unsigned char*, Experts> device{}, host{};
    };

    ~Residency();
    void open(int first, const std::vector<Plan>& plans, bool adaptive, bool rp_cache = false);
    // The caller owns the pinned complements until the end of inference.
    void bind_host(int layer, unsigned char* base, std::span<unsigned char* const> staging = {},
                   std::span<const unsigned char> helpers = {});
    const Mapping& at(int layer) const { return layers_.at(layer - first_).map; }
    unsigned char* loading_device(int layer, int id) const { return const_cast<unsigned char*>(at(layer).device.at(id)); }
    unsigned char* loading_host(int layer, int id) const { return const_cast<unsigned char*>(at(layer).host.at(id)); }

    // Disabling adaptation freezes the current placement. For a static baseline, run it first.
    void set_adaptive(bool on) { adaptive_ = on; }

    // Call after the last consumer of this layer's slots, on the stream joining all readers.
    // ids is the token-major host array of count * Top routes. Returns the number of swaps.
    int observe(int layer, const int* ids, int count, cudaStream_t stream, Helpers* helpers = nullptr,
                int* peer_swaps = nullptr);

  private:
    struct State {
        Plan plan{};
        Mapping map;
        strata::hy4_flash::ExpertHeat heat;
        std::array<unsigned char, Experts> prior{};
        int pending = 0;
        bool bound = false;
        std::bitset<Experts> staged;
    };
    struct Scratch {
        unsigned char* allocation = nullptr;
        unsigned char* free = nullptr;
    };
    std::map<size_t, Scratch> scratch_;
    std::vector<State> layers_;
    strata::core::ExpertCache cache_;
    int first_ = 0, gpu_ = -1;
    bool adaptive_ = false;
    int period_ = 32, margin_ = 3;
};
} // namespace mm2
