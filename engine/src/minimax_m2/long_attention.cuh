// Included inside the anonymous namespace of ops.cu. One 128-thread block
// reuses the keys and values for all six query heads in one GQA group.
// A tile contains 128 positions. Single-row decode splits the history across
// blocks to expose more parallelism. Both reductions use an online softmax.
constexpr int HeadsPerKV = Q / KV, NumHeads = Q / Head;
static_assert(Head == 128 && HeadsPerKV == 6 && KV % Head == 0);

template <bool Maximum>
__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
    for (int step = 16; step; step >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, step);
        v = Maximum ? fmaxf(v, other) : v + other;
    }
    return v;
}

__device__ __forceinline__ int decode_parts(const int* position) {
    return min(AttentionParts, (*position + Head) / Head);
}

// When a whole decode context fits in AttentionParts tiles, each nonempty
// block processes exactly one. Keep the per-head dot and softmax order.
template <bool Single = false, Kv Mode, class Length>
__global__ void attend_tiles(const float* __restrict__ q, KVView<Mode> cache, Length limit,
                             float* __restrict__ out, int base, float* __restrict__ partial) {
    constexpr int W = HeadsPerKV, Unroll = Single ? 8 : 4;
    const int j = threadIdx.x, row = blockIdx.y, group = blockIdx.x, start = group * Head;
    const int part = blockIdx.z, first = row * NumHeads + group * W;
    int parts = gridDim.z;
    if constexpr (std::is_pointer_v<Length>) {
        parts = decode_parts(limit);
        if (part >= parts) return;
    }
    const int length = length_of(limit) + row;
    const int tiles = (length + Head - 1) / Head;
    const int begin = Single ? part : tiles * part / parts;
    const int end = Single ? part + 1 : tiles * (part + 1) / parts;
    __shared__ float query[W][Head], scores[W][Head], reduce[W][Head/32];
    float maximum[W], total[W], values[W];
#pragma unroll
    for (int a = 0; a < W; ++a) {
        query[a][j] = q[(first + a) * Head + j];
        maximum[a] = -CUDART_INF_F;
        total[a] = 0.f;
        values[a] = 0.f;
    }
    for (int b = begin; b < end; ++b) {
        __syncthreads();
        const int lo = b * Head;
        const int n = min(Head, length - lo);
        float dot[W]{};
        if (j < n) {
#pragma unroll Unroll
            for (int c = 0; c < Head; ++c) {
                float key = cache.key(start + c, base + lo + j);
#pragma unroll
                for (int a = 0; a < W; ++a) dot[a] += key * query[a][c];
            }
        }
#pragma unroll
        for (int a = 0; a < W; ++a) {
            dot[a] = j < n ? dot[a] * rsqrtf(float(Head)) : -CUDART_INF_F;
            float v = warp_reduce<true>(dot[a]);
            if (!(j % 32)) reduce[a][j / 32] = v;
        }
        __syncthreads();
        float subtotal[W];
#pragma unroll
        for (int a = 0; a < W; ++a) {
            float m = maximum[a];
#pragma unroll
            for (int w = 0; w < Head/32; ++w) m = fmaxf(m, reduce[a][w]);
            if constexpr (!Single) {
                float factor = expf(maximum[a] - m);
                total[a] *= factor;
                values[a] *= factor;
            }
            maximum[a] = m;
            float weight = expf(dot[a] - m);
            scores[a][j] = weight;
            subtotal[a] = warp_reduce<false>(weight);
        }
        __syncthreads();
        if (!(j % 32)) {
#pragma unroll
            for (int a = 0; a < W; ++a) reduce[a][j/32] = subtotal[a];
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < W; ++a)
#pragma unroll
            for (int w = 0; w < Head/32; ++w) total[a] += reduce[a][w];
#pragma unroll Unroll
        for (int t = 0; t < n; ++t) {
            float value = cache.value(start + j, base + lo + t);
#pragma unroll
            for (int a = 0; a < W; ++a) values[a] += scores[a][t] * value;
        }
    }
#pragma unroll
    for (int a = 0; a < W; ++a) {
        if (!Single && parts == 1) {
            out[(first + a)*Head + j] = values[a] / total[a];
        } else {
            float* dst = partial + ((first + a)*parts + part)*(Head+2);
            dst[j] = values[a];
            if (!j) {
                dst[Head] = maximum[a];
                dst[Head+1] = total[a];
            }
        }
    }
}

template <class Limit>
__global__ void merge_tiles(const float* __restrict__ partial, Limit limit, float* __restrict__ out) {
    int parts;
    if constexpr (std::is_pointer_v<Limit>) parts = decode_parts(limit);
    else parts = limit;
    const int j = threadIdx.x, index = blockIdx.x;
    float maximum = -CUDART_INF_F, total = 0.f, value = 0.f;
    for (int b = 0; b < parts; ++b) {
        const float* x = partial + (index*parts+b)*(Head+2);
        float m = fmaxf(maximum, x[Head]);
        float old = expf(maximum - m), next = expf(x[Head] - m);
        maximum = m;
        total = total * old + x[Head+1] * next;
        value = value * old + x[j] * next;
    }
    out[index*Head+j] = value / total;
}
