// Used inside ops.cu, in the anonymous namespace. Separate QK and PV so
// all six query heads can share a KV head without keeping 6 x 8192 floats
// in shared memory. Preserve gqa's FP32 dot, softmax and accumulation order.
template <bool Packed>
__global__ void prefill_scores(const float* __restrict__ q, KVView<Packed> cache, int length,
                               int base, int pitch, float* __restrict__ scores) {
    constexpr int W = HeadsPerKV;
    static_assert(Threads == 2 * Head && W == 6);
    const int j = threadIdx.x, row = blockIdx.y;
    const int offset = blockIdx.x * Head, first = row * NumHeads + blockIdx.x * W;
    const int n = length + row;
    scores += first * pitch;
    __shared__ float query[W][Head], reduce[W][Threads];
    if (j < Head) {
#pragma unroll
        for (int a = 0; a < W; ++a) query[a][j] = q[(first + a) * Head + j];
    }
    __syncthreads();
    float mx[W];
#pragma unroll
    for (int a = 0; a < W; ++a) mx[a] = -CUDART_INF_F;
    for (int t = j; t < n; t += Threads) {
        float dot[W]{};
#pragma unroll 8
        for (int c = 0; c < Head; ++c) {
            float key = cache.key(offset + c, base + t);
#pragma unroll
            for (int a = 0; a < W; ++a) dot[a] += key * query[a][c];
        }
#pragma unroll
        for (int a = 0; a < W; ++a) {
            float d = __fmul_rn(dot[a], rsqrtf(float(Head)));
            scores[a * pitch + t] = d;
            mx[a] = fmaxf(mx[a], d);
        }
    }
#pragma unroll
    for (int a = 0; a < W; ++a) reduce[a][j] = mx[a];
    __syncthreads();
#pragma unroll
    for (int d = Threads / 2; d; d /= 2) {
        if (j < d) {
#pragma unroll
            for (int a = 0; a < W; ++a) reduce[a][j] = fmaxf(reduce[a][j], reduce[a][j + d]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < W; ++a) mx[a] = reduce[a][0];
    __syncthreads();
    float sum[W]{};
    for (int t = j; t < n; t += Threads) {
#pragma unroll
        for (int a = 0; a < W; ++a) {
            float w = expf(scores[a * pitch + t] - mx[a]);
            sum[a] += w;
            scores[a * pitch + t] = w;
        }
    }
#pragma unroll
    for (int a = 0; a < W; ++a) reduce[a][j] = sum[a];
    __syncthreads();
#pragma unroll
    for (int d = Threads / 2; d; d /= 2) {
        if (j < d) {
#pragma unroll
            for (int a = 0; a < W; ++a) reduce[a][j] += reduce[a][j + d];
        }
        __syncthreads();
    }
    if (!j) {
#pragma unroll
        for (int a = 0; a < W; ++a) scores[(a + 1) * pitch - 1] = reduce[a][0];
    }
}

template <bool Packed>
__global__ void prefill_values(const float* __restrict__ scores, KVView<Packed> cache, int length,
                               float* __restrict__ out, int base, int pitch) {
    constexpr int W = HeadsPerKV;
    const int j = threadIdx.x, row = blockIdx.y;
    const int offset = blockIdx.x * Head, first = row * NumHeads + blockIdx.x * W;
    const int n = length + row;
    __shared__ float tile[W][Head];
    float val[W]{};
    for (int b = 0; b < n; b += Head) {
        __syncthreads();
#pragma unroll
        for (int a = 0; a < W; ++a)
            tile[a][j] = b + j < n ? scores[(first + a) * pitch + b + j] : 0.f;
        __syncthreads();
        const int size = min(Head, n - b);
#pragma unroll 8
        for (int t = 0; t < size; ++t) {
            float v = cache.value(offset + j, base + b + t);
#pragma unroll
            for (int a = 0; a < W; ++a) val[a] += tile[a][t] * v;
        }
    }
#pragma unroll
    for (int a = 0; a < W; ++a) out[(first + a) * Head + j] = val[a] / scores[(first + a + 1) * pitch - 1];
}
