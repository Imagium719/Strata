#pragma once

#include "ops.hpp"
#include <algorithm>

namespace mm2 {

// Full attention reads the entire causal history. Keep whole layers resident
// and give the remaining layers one shared device slot per stage. They use
// the card's stream in layer order, including inside a decode graph.
struct KvPlacement {
    int slots = 0;       // VRAM layers, including the staging slot
    int streamed = 0;    // host layers

    static KvPlacement plan(int layers, int stride, int resident) {
        if (!layers || !resident || resident >= stride) return {layers, 0};
        int slots = std::max(1, layers * resident / stride);
        return {slots, slots == layers ? 0 : layers - slots + 1};
    }
};

// Copy [start, start+rows) between compact caches with independent strides.
// Spans apply to all heads, including the transposed key and scale planes.
void copy_kv_rows(Kv mode, void* dst, int dst_stride, int dst_pos, const void* src, int src_stride,
                  int src_pos, int rows, cudaMemcpyKind kind, cudaStream_t stream);

struct KvStorage {
    half* device = nullptr;
    half* host = nullptr;
    int card = 0;
    cudaStream_t stream = nullptr;

    KvStorage slot(int id, int stride, Kv mode) const {
        KvStorage out = *this;
        const auto start = size_t(id) * kv_words(stride, mode);
        out.device += start;
        if (host) out.host += start;
        return out;
    }

    void fetch(Kv mode, int stride, int base, int history) const {
        if (host && history)
            copy_kv_rows(mode, device, stride, base, host, stride, base, history, cudaMemcpyHostToDevice, stream);
    }
    void commit(Kv mode, int stride, int pos, int rows) const {
        if (host)
            copy_kv_rows(mode, host, stride, pos, device, stride, pos, rows, cudaMemcpyDeviceToHost, stream);
    }
};
} // namespace mm2
