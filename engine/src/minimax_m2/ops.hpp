#pragma once
#include "shape.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <span>

namespace mm2 {
enum class Kv : unsigned { F16, Q8, Q4, K8V4 };
constexpr int KVGroup = 32;
static_assert(KV % KVGroup == 0);

// K is channel-major, V is token-major. The two scale planes have the
// same respective order. Each cell can be moved independently of its prefix.
constexpr int key_bytes(Kv mode) {
    return mode == Kv::F16 ? 2 * KV : mode == Kv::Q4 ? KV / 2 : KV;
}
constexpr int value_bytes(Kv mode) {
    return mode == Kv::F16 ? 2 * KV : mode == Kv::Q8 ? KV : KV / 2;
}
constexpr size_t kv_words(int stride, Kv mode) {
    const int scales = mode == Kv::F16 ? 0 : 2 * KV / KVGroup;
    return size_t(stride) * ((key_bytes(mode) + value_bytes(mode)) / 2 + scales);
}
constexpr const char* kv_name(Kv mode) {
    switch (mode) {
        case Kv::F16: return "FP16";
        case Kv::Q8: return "INT8";
        case Kv::Q4: return "Q4_0";
        case Kv::K8V4: return "K8/V4";
    }
    return "unknown";
}
void attention(const float* q, const float* k, const float* v, half* cache, int pos, float* y, cudaStream_t stream,
               int rows = 1, int base = 0, int stride = Context, float* scratch = nullptr,
               std::span<float> prefill = {}, Kv mode = Kv::F16, bool tensor = false, bool split_decode = false,
               float* rotated_q = nullptr);
constexpr int short_decode_limit(Kv mode, bool split_decode) {
    return split_decode ? (mode != Kv::F16 ? 256 : 512) : ShortContext;
}
// One graph per reduction path. The same device position drives RoPE, the
// cache write, the causal length and the number of nonempty attention tiles.
void decode_attention(const float* q, const float* k, const float* v, half* cache, const int* position,
                      float* y, cudaStream_t stream, int stride, float* scratch, Kv mode,
                      int short_limit, bool tiled, float* rotated_q = nullptr);
void residual(float* x, const float* y, cudaStream_t stream, int rows = 1);
void gate(const float* x, const float* matrix, float* logits, cudaStream_t stream);
// Transfer only the selected ranks. With partial sums a decode helper
// returns one vector and the layer GPU adds it after its own reduction.
void pack_peer(const float* parts, const int* indices, int count, float* packed, const float* weights,
               cudaStream_t stream);
void unpack_peer(const float* packed, const int* indices, int count, float* parts, float* partial,
                 int helpers, cudaStream_t stream);
} // namespace mm2
