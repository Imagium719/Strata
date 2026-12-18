#include "ops.hpp"
#include "strata/kernels/kv_q4_group.cuh"
#include <stdexcept>
#include <algorithm>
#include <math_constants.h>
#include <type_traits>

namespace mm2 {
namespace {
constexpr int Threads = 256;
__global__ void add(float* x, const float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] += y[i];
}

__global__ void router_dot(const float* x, const float* matrix, float* logits) {
    __shared__ float sums[Threads];
    int j = threadIdx.x;
    float dot = 0;
    for (int i = j; i < Hidden; i += Threads)
        dot += matrix[blockIdx.x * Hidden + i] * x[i];
    sums[j] = dot;
    __syncthreads();
    for (int d = Threads / 2; d; d /= 2) {
        if (j < d) sums[j] += sums[j + d];
        __syncthreads();
    }
    if (j == 0) logits[blockIdx.x] = sums[0];
}

// Keep the ordinary launch's scalar arguments and reduction order unchanged.
__device__ __forceinline__ int position_of(int pos) { return pos; }
__device__ __forceinline__ int position_of(const int* pos) { return *pos; }
__device__ __forceinline__ int length_of(int length) { return length; }
__device__ __forceinline__ int length_of(const int* pos) { return *pos + 1; }

template <class Position>
__global__ void append_kv(const float* k, const float* v, half* cache, Position position, int stride) {
    const int pos = position_of(position);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Keys are read across adjacent positions, values across adjacent channels.
    // Pack K as [channel, position] and V as [position, channel].
    cache[(i % KV) * stride + pos + i / KV] = __float2half(k[i]);
    cache[stride * KV + pos * KV + i] = __float2half(v[i]);
}

#include "kv_cache.cuh"

// One block per query head per row. Future KV rows must remain invisible.
template <Kv Mode, class Length>
__global__ void gqa(const float* q, KVView<Mode> cache, Length end, float* out, int base) {
    q += blockIdx.y * Q;
    out += blockIdx.y * Q;
    const int length = length_of(end) + blockIdx.y;
    extern __shared__ float scores[];
    __shared__ float reduction[Threads];
    int j = threadIdx.x, h = blockIdx.x;
    int offset = h / (Q / KV) * Head;
    float maximum = -CUDART_INF_F;
    for (int t = j; t < length; t += Threads) {
        float dot = 0;
        for (int c = 0; c < Head; ++c)
            dot += q[h * Head + c] * cache.key(offset + c, base + t);
        scores[t] = dot * rsqrtf(float(Head));
        maximum = fmaxf(maximum, scores[t]);
    }
    reduction[j] = maximum;
    __syncthreads();
    for (int d = Threads / 2; d; d /= 2) {
        if (j < d) reduction[j] = fmaxf(reduction[j], reduction[j + d]);
        __syncthreads();
    }
    maximum = reduction[0];
    __syncthreads();
    float sum = 0;
    for (int t = j; t < length; t += Threads) {
        scores[t] = expf(scores[t] - maximum);
        sum += scores[t];
    }
    reduction[j] = sum;
    __syncthreads();
    for (int d = Threads / 2; d; d /= 2) {
        if (j < d) reduction[j] += reduction[j + d];
        __syncthreads();
    }
    if (j < Head) {
        float value = 0;
        for (int t = 0; t < length; ++t)
            value += scores[t] * cache.value(offset + j, base + t);
        out[h * Head + j] = value / reduction[0];
    }
}
#include "long_attention.cuh"
#include "prefill_attention.cuh"
#include "fast_attention.cuh"

template <Kv Mode>
void attend(const float* q, KVView<Mode> cache, int pos, float* y, cudaStream_t s, int rows,
            int base, float* scratch, std::span<float> prefill, bool tensor, bool split_decode) {
    if (tensor && rows >= 16) {
        tensor_prefill<<<dim3(KV / Head, (rows + 15) / 16), 192, 0, s>>>(q, cache, pos, y, base, rows);
        return;
    }
    // The reference short-context path assigns a whole history to each query
    // head. On decode, reuse the long-context GQA split across nonempty tiles.
    // Use the existing reduction order if no scratch is available.
    const int length = pos + rows;
    const bool split = split_decode && rows == 1 && scratch && length > short_decode_limit(Mode, true);
    if (length <= ShortContext && !split) {
        // One extra float at the end of each aligned row stores its denominator.
        const int pitch = (pos + rows + 32) & ~31;
        const int chunk = int(prefill.size() / (pitch * NumHeads));
        if (rows >= 32 && chunk >= 8) {
            for (int b = 0; b < rows; b += chunk) {
                const dim3 grid(KV / Head, std::min(chunk, rows - b));
                prefill_scores<<<grid, Threads, 0, s>>>(q + b * Q, cache, pos + b + 1, base, pitch, prefill.data());
                prefill_values<<<grid, Head, 0, s>>>(prefill.data(), cache, pos + b + 1, y + b * Q, base, pitch);
            }
            return;
        }
        gqa<<<dim3(Q / Head, rows), Threads, (pos + rows) * sizeof(float), s>>>(q, cache, pos + 1, y, base);
    } else {
        // Bound the scratch space independently of the chat window. Every part has at least one tile.
        int parts = scratch && rows <= AttentionParts ? AttentionParts / rows : 1;
        if (split) parts = std::min(parts, (length + Head - 1) / Head);
        attend_tiles<<<dim3(KV / Head, rows, parts), Head, 0, s>>>(q, cache, pos + 1, y, base, scratch);
        if (parts > 1) merge_tiles<<<rows * NumHeads, Head, 0, s>>>(scratch, parts, y);
    }
}

template <Kv Mode>
void decode(const float* q, KVView<Mode> cache, const int* position, float* y, cudaStream_t stream,
            float* scratch, int short_limit, bool tiled) {
    if (!tiled) {
        gqa<<<Q / Head, Threads, short_limit * sizeof(float), stream>>>(q, cache, position, y, 0);
        return;
    }
    const dim3 grid(KV / Head, 1, AttentionParts);
    if (Mode != Kv::F16 && cache.stride <= AttentionParts * Head)
        attend_tiles<true><<<grid, Head, 0, stream>>>(q, cache, position, y, 0, scratch);
    else
        attend_tiles<<<grid, Head, 0, stream>>>(q, cache, position, y, 0, scratch);
    merge_tiles<<<NumHeads, Head, 0, stream>>>(scratch, position, y);
}
template <Kv Mode, class Position, class Run>
void with_cache(const float* q, const float* k, const float* v, half* cache, Position position,
                float* y, cudaStream_t stream, int stride, int rows, float* rotated_q, Run run) {
    if constexpr (Mode == Kv::F16)
        append_kv<<<rows * KV / Threads, Threads, 0, stream>>>(k, v, cache, position, stride);
    else if constexpr (Mode == Kv::Q8)
        append_kv8<<<rows * KV / Threads, Threads, 0, stream>>>(k, v, cache, position, stride);
    else {
        append_kv4<Mode><<<rows, dim3(32, KV/Head), 0, stream>>>(k, v, cache, position, stride);
        if constexpr (Mode == Kv::Q4) {
            rotate_heads<<<rows * (Q/Head/8), dim3(32, 8), 0, stream>>>(q, rotated_q);
            q = rotated_q;
        }
    }
    run(q, KVView<Mode>{cache, stride});
    if constexpr (Mode == Kv::Q4 || Mode == Kv::K8V4)
        rotate_heads<<<rows * (Q/Head/8), dim3(32, 8), 0, stream>>>(y, y);
}

template <class Position, class Run>
void dispatch(Kv mode, const float* q, const float* k, const float* v, half* cache, Position position,
              float* y, cudaStream_t stream, int stride, int rows, float* rotated_q, Run run) {
    if (mode == Kv::Q4 && !rotated_q) throw std::invalid_argument("Q4 KV requires query workspace");
    auto launch = [&]<Kv Mode>() {
        with_cache<Mode>(q, k, v, cache, position, y, stream, stride, rows, rotated_q, run);
    };
    switch (mode) {
        case Kv::F16: launch.template operator()<Kv::F16>(); break;
        case Kv::Q8: launch.template operator()<Kv::Q8>(); break;
        case Kv::Q4: launch.template operator()<Kv::Q4>(); break;
        case Kv::K8V4: launch.template operator()<Kv::K8V4>(); break;
    }
}
} // namespace

void decode_attention(const float* q, const float* k, const float* v, half* cache, const int* position,
                      float* y, cudaStream_t stream, int stride, float* scratch, Kv mode,
                      int short_limit, bool tiled, float* rotated_q) {
    dispatch(mode, q, k, v, cache, position, y, stream, stride, 1, rotated_q, [&](const float* x, auto view) {
        decode(x, view, position, y, stream, scratch, short_limit, tiled);
    });
}
void attention(const float* q, const float* k, const float* v, half* cache, int pos, float* y, cudaStream_t s, int rows,
               int base, int stride, float* scratch, std::span<float> prefill, Kv mode, bool tensor, bool split_decode,
               float* rotated_q) {
    dispatch(mode, q, k, v, cache, base + pos, y, s, stride, rows, rotated_q, [&](const float* x, auto view) {
        attend(x, view, pos, y, s, rows, base, scratch, prefill, tensor, split_decode);
    });
}

void residual(float* x, const float* y, cudaStream_t s, int rows) {
    add<<<rows * Hidden / Threads, Threads, 0, s>>>(x, y);
}
void gate(const float* x, const float* matrix, float* logits, cudaStream_t s) {
    router_dot<<<Experts, Threads, 0, s>>>(x, matrix, logits);
}

namespace {
__global__ void peer_gather(const float* parts, const int* idx, int count, float* dst, const float* weights) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (weights) {
        float sum = 0.f;
        for (int i = 0; i < count; ++i) sum += weights[idx[i]] * parts[idx[i]*Hidden + col];
        dst[col] = sum;
    } else {
        const int i = blockIdx.y;
        dst[i*Hidden + col] = parts[idx[i]*Hidden + col];
    }
}

__global__ void peer_scatter(const float* packed, const int* idx, float* parts, float* partial, int helpers) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    parts[idx[i]*Hidden + col] = partial ? 0.f : packed[i*Hidden + col];
    if (!i && partial) {
        float sum = packed[col];
        for (int j = 1; j < helpers; ++j) sum += packed[j*Hidden + col];
        partial[col] = sum;
    }
}
} // namespace

void pack_peer(const float* parts, const int* indices, int count, float* packed, const float* weights,
               cudaStream_t stream) {
    static_assert(Hidden % 256 == 0);
    peer_gather<<<dim3(Hidden/256, weights ? 1 : count), 256, 0, stream>>>(parts, indices, count, packed, weights);
    if (auto err = cudaGetLastError(); err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
void unpack_peer(const float* packed, const int* indices, int count, float* parts, float* partial,
                 int helpers, cudaStream_t stream) {
    peer_scatter<<<dim3(Hidden/256, count), 256, 0, stream>>>(packed, indices, parts, partial, helpers);
    if (auto err = cudaGetLastError(); err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

} // namespace mm2
