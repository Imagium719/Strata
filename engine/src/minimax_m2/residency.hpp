#pragma once

#include "ops.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/hy4flash_gguf/expert_heat.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <bitset>
#include <span>
#include <vector>

namespace mm2 {

// A stage visits each layer once. Its exchanges can trail behind the
// readers, provided they rejoin before the next pass uses the layer.
class AdaptCopies {
  public:
    AdaptCopies() = default;
    ~AdaptCopies();
    AdaptCopies(const AdaptCopies&) = delete;
    AdaptCopies& operator=(const AdaptCopies&) = delete;
    cudaStream_t after(cudaStream_t reader);
    void join(cudaStream_t reader);
  private:
    int device_ = -1;
    cudaStream_t stream_{};
    cudaEvent_t ready_{};
    bool pending_ = false;
};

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
    // Opt in before open(). Keep the slot ids reserved while segmented
    // VRAM is unmapped. A parked slot has one pinned copy and no GPU pointer.
    void segment(size_t bytes) { cache_.set_segment_bytes(bytes); }
    bool segmented() const { return cache_.segmented(); }
    size_t mapped() const { return cache_.mapped_bytes(); }
    // The last VMM segment includes allocation-granularity padding.
    size_t full_bytes() const { return released_.empty() ? mapped() : released_.front().mapped; }
    int slots() const { return int(cache_.slots()); }
    int full_slots() const { return int(cache_.full_slots()); }
    bool full(int layer) const;
    size_t parked_bytes() const;
    size_t shrink_cost() const;
    size_t grow_cost() const;
    void release_segment();
    void restore_segment();

    // Use an entire tail of live, contiguous slots as temporary prefill
    // storage. Their experts remain callable from the pinned backup.
    size_t loan_cost(size_t bytes) const;
    unsigned char* lend(size_t bytes);
    void reclaim();

    // The caller owns the pinned complements until the end of inference.
    void bind_host(int layer, unsigned char* base, std::span<unsigned char* const> staging = {},
                   std::span<const unsigned char> helpers = {});
    const Mapping& at(int layer) const { return layers_.at(layer - first_).map; }
    unsigned char* loading_device(int layer, int id) const { return const_cast<unsigned char*>(at(layer).device.at(id)); }
    unsigned char* loading_host(int layer, int id) const { return const_cast<unsigned char*>(at(layer).host.at(id)); }

    // The window policy compares only rows sharing the same layout and
    // layer, then ranks gains across the whole model before applying its cap.
    struct Candidate {
        float gain;
        int layer, hot, cold;
        Residency* owner;
        size_t bytes;
    };
    void count_window(int layer, const int* ids, int rows);
    void rank_window(int layer, float decay, float min_gain, std::vector<Candidate>& options);
    void apply(const Candidate& swap, cudaStream_t stream, AdaptCopies* copies = nullptr);

    // Disabling adaptation freezes the current placement. For a static baseline, run it first.
    void set_adaptive(bool on) { adaptive_ = on; }

    // Call after the last consumer of this layer's slots, on the stream joining all readers.
    // ids is the token-major host array of count * Top routes. Returns the number of swaps.
    int observe(int layer, const int* ids, int count, cudaStream_t stream, Helpers* helpers = nullptr,
                int* peer_swaps = nullptr, AdaptCopies* copies = nullptr);

  private:
    struct State {
        Plan plan{};
        Mapping map;
        strata::hy4_flash::ExpertHeat heat;
        std::array<unsigned char, Experts> prior{};
        std::array<float, Experts> usage{};
        int pending = 0;
        bool bound = false;
        std::bitset<Experts> staged, parked;
    };
    int promote(int layer, int hot, int cold, cudaStream_t stream, Helpers* peer, int* peer_swaps, AdaptCopies* copies);
    struct FreePinned {
        void operator()(unsigned char* data) const { cudaFreeHost(data); }
    };
    struct Segment {
        size_t mapped, keep;
        int begin, end;
        std::unique_ptr<unsigned char, FreePinned> copy;
    };
    Segment loan_{};
    std::vector<Segment> released_;
    void update_segment(const Segment& segment, bool restore);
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
