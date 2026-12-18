#pragma once
#include "decode_rows.hpp"
#include "greedy.hpp"
#include "strata/kernels/sampler.hpp"

namespace mm2 {
// Run the upstream sampler on M2's tokenizer vocabulary. A row in the head
// still has Vocab elements, so pass one row at a time and skip its padding.
// The rows share scratch, a single stream and one final readback.
struct SamplingHead : GreedyHead {
    float* bias = nullptr;
    int* recent = nullptr;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    void pick(const float* logits, std::span<Draw> draws, cudaStream_t stream) const {
        namespace K = strata::kernels;
        if (draws.empty() || draws.size() > DecodeRows::MaxSlots)
            throw std::invalid_argument("invalid sampler batch");
        for (size_t i = 0; i < draws.size(); ++i) {
            const auto& row = draws[i];
            const auto* x = logits + i * Vocab;
            const auto* s = row.params;
            if (!s || s->plain_greedy()) {
                launch(x, stream, int(i));
                continue;
            }
            K::logits_nonfinite_rows(x, 1, Vocab, result[i].bad, stream);
            K::SamplerParams params;
            params.temperature = float(s->temperature);
            params.top_p = float(s->top_p);
            params.top_k = s->top_k;
            params.min_p = float(s->min_p);
            params.seed = s->seed;
            params.counter = row.step;
            const bool penalties = s->repetition != 1. || s->frequency || s->presence;
            const int n = penalties ? std::min<int>(s->window, row.history.size()) : 0;
            if (n) {
                params.penalty_last_n = n;
                params.penalty_repeat = float(s->repetition);
                params.penalty_freq = float(s->frequency);
                params.penalty_present = float(s->presence);
                check(cudaMemcpyAsync(recent, row.history.last(n).data(), n * sizeof(int),
                                      cudaMemcpyHostToDevice, stream));
            }
            if (!s->bias.empty()) {
                if (s->bias.size() != Sampler::TokenCount) throw std::runtime_error("invalid MiniMax bias vector");
                check(cudaMemcpyAsync(bias, s->bias.data(), s->bias.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                params.logit_bias = bias;
            }
            K::sample_tokens(x, 1, Sampler::TokenCount, n ? recent : nullptr, n, params, &result[i].token, stream);
        }
        Result host[DecodeRows::MaxSlots];
        check(cudaMemcpyAsync(host, result, draws.size() * sizeof(Result), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < draws.size(); ++i) draws[i].token = checked(host[i]);
    }
};
} // namespace mm2
