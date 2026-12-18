#pragma once
#include "sampler.hpp"
#include "shape.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace mm2 {
// Strata's greedy reduction breaks ties at the lowest ID. Check the entire
// projection for non-finite values, including the ten unsampleable rows.
struct GreedyHead {
    struct Result {
        int32_t token;
        uint32_t bad[strata::kernels::kNonfiniteBlocks];
    };
    void* scratch{};
    Result* result{};

    static size_t bytes() { return strata::kernels::argmax_rows_scratch_bytes(1); }
    void launch(const float* logits, cudaStream_t stream, int row = 0) const {
        namespace K = strata::kernels;
        K::logits_nonfinite_rows(logits, 1, Vocab, result[row].bad, stream);
        K::argmax_rows(logits, 1, Sampler::TokenCount, scratch, &result[row].token, stream);
    }
    static int checked(const Result& pick) {
        for (auto bad : pick.bad)
            if (bad) throw std::runtime_error("invalid chat logits or top-k");
        if (pick.token < 0 || pick.token >= Sampler::TokenCount)
            throw std::runtime_error("invalid sampled token");
        return pick.token;
    }
};
} // namespace mm2
