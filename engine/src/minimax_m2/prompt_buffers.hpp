#pragma once
#include "batch_moe.hpp"
#include "strata/kernels/native_moe.hpp"
#include <algorithm>

namespace mm2 {
// These are the only card buffers that grow with the current prompt chunk.
// A decode graph always points at the permanent, small set. The KV allocation,
// attention split buffer, host routing tables and weight staging stay in place.
struct PromptBuffers {
    float *x{}, *norm{}, *q{}, *k{}, *v{}, *att{}, *tmp{}, *logits{}, *weights{}, *rotated_q{};
    int *positions{}, *ids{};
    unsigned char* quant{};
    std::span<float> prefill_work;

    template<class Alloc>
    void dense(int rows, int outputs, Alloc allocate) {
        auto floats = [&](int elements) { return reinterpret_cast<float*>(allocate(elements * sizeof(float))); };
        x = floats(rows * Hidden);
        norm = floats(rows * Hidden);
        q = floats(rows * Q);
        k = floats(rows * KV);
        v = floats(rows * KV);
        att = floats(rows * Q);
        tmp = floats(rows * Hidden);
        logits = floats(std::max(outputs * Vocab, rows * Experts));
        weights = floats(rows * Top);
        positions = reinterpret_cast<int*>(allocate(rows * ((Q + KV) / Head) * sizeof(int)));
        ids = reinterpret_cast<int*>(allocate(rows * Top * sizeof(int)));
        quant = allocate(size_t(rows) * Q / 32 * 36);
    }

    void share_attention(std::span<float> parts, int rows, Kv mode) {
        prefill_work = parts;
        if (mode == Kv::Q4) {
            auto storage = parts.last(size_t(rows) * Q);
            rotated_q = storage.data();
            prefill_work = parts.first(parts.size() - storage.size());
        }
    }
};

// Compute the layout and bind the same layout with one routine. A temporary
// prompt uses only the last row of the vocabulary projection, even with slots.
struct PromptArena {
    PromptBuffers dense;
    BatchMoe::Workspace moe;
    size_t bind(int rows, Kv mode, unsigned char* base = nullptr) {
        size_t at = 0;
        auto take = [&](size_t n) {
            auto* ptr = base ? base + at : nullptr;
            at += (n + 255) / 256 * 256;
            return ptr;
        };
        dense.dense(rows, 1, take);
        moe.rows = rows;
        moe.scratch_bytes = strata::kernels::native_expert_scratch_bytes(rows * Top, Ffn);
        moe.quant = take(size_t(rows) * Hidden / 32 * 36);
        moe.scratch = take(moe.scratch_bytes);
        const size_t elements = size_t(rows) * Top * Hidden;
        moe.parts = reinterpret_cast<float*>(take(elements * sizeof(float)));
        if (base) dense.share_attention({moe.parts, elements}, rows, mode);
        return at;
    }
    void exchange(PromptBuffers& current, BatchMoe& batch) {
        std::swap(dense, current);
        batch.swap_workspace(moe);
    }
};
} // namespace mm2
