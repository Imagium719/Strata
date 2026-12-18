#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <span>

namespace mm2 {
constexpr int Hidden = 3072, Head = 128, Q = 6144, KV = 1024, Ffn = 1536, Layers = 62;
constexpr int Experts = 256, Top = 8, Vocab = 200064, Context = 4096;
constexpr int MaxBatch = 1024;
constexpr int ShortContext = 8192, ChatLimit = 65536;
constexpr int AttentionParts = 64, AttentionScratch = AttentionParts * (Q / Head) * (Head + 2);
// Count half words, including one FP16 scale per 32 signed bytes in each of K and V.
constexpr int KVGroup = 32;
static_assert(KV % KVGroup == 0);
constexpr size_t kv_words(int stride, bool kv8) {
    return size_t(stride) * (kv8 ? KV + 2 * (KV / KVGroup) : 2 * KV);
}
void attention(const float* q, const float* k, const float* v, half* cache, int pos, float* y, cudaStream_t stream,
               int rows = 1, int base = 0, int stride = Context, float* scratch = nullptr,
               std::span<float> prefill = {}, bool kv8 = false, bool tensor = false, bool split_decode = false);
constexpr int short_decode_limit(bool kv8, bool split_decode) {
    return split_decode ? (kv8 ? 256 : 512) : ShortContext;
}
// One graph per reduction path. The same device position drives RoPE, the
// cache write, the causal length and the number of nonempty attention tiles.
void decode_attention(const float* q, const float* k, const float* v, half* cache, const int* position,
                      float* y, cudaStream_t stream, int stride, float* scratch, bool kv8,
                      int short_limit, bool tiled);
void residual(float* x, const float* y, cudaStream_t stream, int rows = 1);
void gate(const float* x, const float* matrix, float* logits, cudaStream_t stream);
} // namespace mm2
