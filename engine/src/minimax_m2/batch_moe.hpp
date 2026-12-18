#pragma once

#include "ops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <array>
#include <bitset>
#include <cstddef>
#include <span>
#include <functional>

namespace mm2 {
class CpuExperts;
struct BatchMoe {
    static constexpr int MaxGroups = 6;
    using Locations = std::array<const unsigned char*, Experts>;
    struct Stats {
        size_t misses = 0;  // token/expert pairs that use host weights
        size_t uploads = 0; // distinct host experts
        size_t bytes = 0;
        size_t peer = 0, skipped = 0;
        size_t cpu = 0; // token/expert misses evaluated in host memory
    };

    // Owner 0 is the layer GPU. Helpers write only their own unweighted
    // entries in the original token/rank order and skip the final reduction.
    struct Partition {
        const unsigned char* owners = nullptr;
        int here = 0;
        const float* partial = nullptr;
        const unsigned char* const* fetched = nullptr;
        std::function<void(float*, cudaStream_t)> collect;
        std::bitset<Experts> dropped;
        bool skip(int id) const { return owners && owners[id] != here; }
    };

    BatchMoe() = default;
    BatchMoe(const BatchMoe&) = delete;
    BatchMoe& operator=(const BatchMoe&) = delete;
    ~BatchMoe();

    // One instance per GPU. Reuses the existing Top * biggest byte decode staging area.
    void init(int max_rows, unsigned char* staging, size_t biggest, bool fast_experts = false);

    struct Workspace {
        unsigned char *quant = nullptr, *scratch = nullptr;
        float* parts = nullptr;
        size_t scratch_bytes = 0;
        int rows = 0;
    };
    // Only while all streams that reference this stage are idle.
    void swap_workspace(Workspace& alternate);

    // Temporary output for a single MoE call. Attention may borrow it between
    // calls on the same CUDA stream while the stage owns the card lock.
    std::span<float> workspace() const { return {parts_, size_t(capacity_) * Top * Hidden}; }

    // Enqueues work on stream. Each entry is an expert blob address or nullptr.
    // The host blobs must be pinned. Leave all blobs intact until stream completes.
    // host_ids may be released on return. Output is [rows, Hidden] without residual.
    Stats run(const strata::kernels::NativeExpertLayout& layout, const Locations& device, const Locations& host,
              const float* x, const int* host_ids, const float* weights, float* output, int rows, cudaStream_t stream);
    // Both projections write into the same token/rank slots. Normalize and
    // reduce exactly once, after all selected experts have produced a result.
    struct Range {
        const strata::kernels::NativeExpertLayout& layout;
        const Locations& device;
        const Locations& host;
        int count;
    };
    // Same zero-based rank convention as Strata's expert_pool_dispatch_multi.
    static std::bitset<Experts> tail_misses(std::span<const Range> ranges,
                                            const int* ids, int rows, int rank);
    Stats run_split(const Range& low, const Range& high, const float* x, const int* ids, const float* weights,
                    float* output, int rows, cudaStream_t stream);
    Stats run_groups(std::span<const Range> ranges, const float* x, const int* ids, const float* weights,
                     float* output, int rows, cudaStream_t stream, CpuExperts* cpu = nullptr,
                     const Partition* part = nullptr);

  private:
    struct Plan;
    Plan *cpu_ = nullptr, *gpu_ = nullptr;
    unsigned char *staging_ = nullptr, *quant_ = nullptr, *scratch_ = nullptr;
    float* parts_ = nullptr;
    size_t biggest_ = 0, scratch_bytes_ = 0;
    bool fast_experts_ = false;
    int capacity_ = 0, card_ = -1;
    cudaStream_t copies_ = nullptr;
    cudaEvent_t plan_copied_ = nullptr, ready_[2]{}, consumed_[2]{};
};
} // namespace mm2
