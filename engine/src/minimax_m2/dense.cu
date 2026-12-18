#include "dense.hpp"
#include "ops.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <algorithm>
#include <stdexcept>

namespace mm2 {
namespace {
constexpr int Threads = 256;

// Use the same full-row reduction as Strata native QSA. In particular,
// MiniMax normalizes all 6144 query channels before the per-head rotation.
__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
    for (int step = 16; step; step /= 2) v += __shfl_xor_sync(0xffffffffu, v, step);
    return v;
}

template<int N>
__device__ __forceinline__ float rms_scale(float sum) {
    static_assert(N % 1024 == 0);
    const int lane = threadIdx.x % 32;
    __shared__ float sums[32];
    sum = warp_reduce(sum);
    if (!lane) sums[threadIdx.x / 32] = sum;
    __syncthreads();
    return rsqrtf(warp_reduce(sums[lane]) / N + 1.e-6f);
}

template<bool Add>
__global__ __launch_bounds__(1024) void hidden_norm(float* x, const float* delta, const float* gamma, float* y) {
    static_assert(Hidden == 3 * 1024);
    const int base = blockIdx.x * Hidden;
    float values[3], sum = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = base + j * 1024 + threadIdx.x;
        float v = x[i];
        if constexpr (Add) {
            v += delta[i];
            x[i] = v;
        }
        values[j] = v;
        sum += v * v;
    }
    const float scale = rms_scale<Hidden>(sum);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = j * 1024 + threadIdx.x;
        y[base + i] = scale * values[j] * gamma[i];
    }
}

template<int N>
__device__ __forceinline__ void rotate_row(float* x, const float* gamma, int pos, float theta_scale) {
    const int i = threadIdx.x, lane = i % 32;
    float sum = 0.f;
#pragma unroll
    for (int col = i; col < N; col += 1024) sum += x[col] * x[col];
    const float scale = rms_scale<N>(sum);
    float c, s;
    strata::kernels::rope_scaled_angle(pos * powf(theta_scale, float(lane)), 1.f, 0.f, 0.f, 0.f, 1.f, lane, c, s);
    // After the barrier each lane owns a pair. The second half of each
    // 128-wide head receives the scale and weights, with no rotation.
#pragma unroll
    for (int j = (i / 32) * 64 + lane; j < N; j += 2048) {
        const float a = scale * x[j] * gamma[j];
        const float b = scale * x[j + 32] * gamma[j + 32];
        x[j] = j % Head < 64 ? a * c - b * s : a;
        x[j + 32] = j % Head < 64 ? a * s + b * c : b;
    }
}

__global__ __launch_bounds__(1024) void qk_norm(float* q, float* k, const float* qw, const float* kw,
                                                const int* positions, float theta_scale) {
    const int token = blockIdx.x / 2;
    const int pos = positions[token * (Q / Head)];
    if (blockIdx.x & 1)
        rotate_row<KV>(k + token * KV, kw, pos, theta_scale);
    else
        rotate_row<Q>(q + token * Q, qw, pos, theta_scale);
}


// Compute several router logits for each loaded weight and activation.
// Each warp then reduces whole dot products. Combine the eight partials
// at strides 128, 64 and 32 before the shuffle so the FP32 additions have
// the same order as a binary reduction over the original 256 threads.
template<int M, int N>
__global__ void gate_rows(const float* x, const float* matrix, float* logits, int rows) {
    static_assert(Experts % M == 0);
    constexpr int Warps = Threads / 32;
    __shared__ float sums[N * M][Threads];
    const int j = threadIdx.x, first = blockIdx.y * N, e0 = blockIdx.x * M;
    float dot[N][M] = {};
#pragma unroll
    for (int i = j; i < Hidden; i += Threads) {
        float w[M];
#pragma unroll
        for (int e = 0; e < M; ++e) w[e] = matrix[(e0 + e) * Hidden + i];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float v = first + t < rows ? x[(first + t) * Hidden + i] : 0;
#pragma unroll
            for (int e = 0; e < M; ++e) dot[t][e] += w[e] * v;
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
#pragma unroll
        for (int e = 0; e < M; ++e) sums[t * M + e][j] = dot[t][e];
    }
    __syncthreads();
    const int lane = j % 32;
#pragma unroll
    for (int item = j / 32; item < M * N; item += Warps) {
        float local[Warps];
#pragma unroll
        for (int i = 0; i < Warps; ++i) local[i] = sums[item][i * 32 + lane];
#pragma unroll
        for (int n = Warps / 2; n; n /= 2) {
#pragma unroll
            for (int i = 0; i < n; ++i) local[i] += local[i + n];
        }
        float v = local[0];
#pragma unroll
        for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffff, v, d);
        if (!lane && first + item / M < rows)
            logits[(first + item / M) * Experts + e0 + item % M] = v;
    }
}
} // namespace

void rms_hidden(float* x, const float* delta, const float* gamma, float* y, int rows, cudaStream_t stream) {
    if (delta) hidden_norm<true><<<rows, 1024, 0, stream>>>(x, delta, gamma, y);
    else hidden_norm<false><<<rows, 1024, 0, stream>>>(x, nullptr, gamma, y);
    if (auto status = cudaGetLastError(); status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void rms_rotate(float* q, float* k, const float* qw, const float* kw, const int* positions,
                int rows, cudaStream_t stream) {
    const float theta_scale = powf(5000000.f, -2.f / 64);
    qk_norm<<<rows * 2, 1024, 0, stream>>>(q, k, qw, kw, positions, theta_scale);
    if (auto status = cudaGetLastError(); status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void gate(const float* x, const float* matrix, float* logits, cudaStream_t s) {
    gate_rows<1, 1><<<Experts, Threads, 0, s>>>(x, matrix, logits, 1);
}

void dense_gate(const float* x, const float* matrix, float* logits, int rows, cudaStream_t s) {
    if (rows == 1) return gate(x, matrix, logits, s);
    if (rows <= 0) throw std::invalid_argument("empty router batch");
    if (rows <= 4)
        gate_rows<4, 4><<<Experts / 4, Threads, 0, s>>>(x, matrix, logits, rows);
    else
        gate_rows<4, 8><<<dim3(Experts / 4, (rows + 7) / 8), Threads, 0, s>>>(x, matrix, logits, rows);
    if (auto status = cudaGetLastError(); status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void dense_q8(const void* matrix, const void* x_q8_1, float* y, int n_in, int n_out, int rows, cudaStream_t s,
              bool fast) {
    namespace K = strata::kernels;
    constexpr int Q8_0 = 8;
    // The four-column K-quant kernel shares each decoded weight and keeps
    // the single-row reduction order. The optional INT8 path accepts up to 64.
    const int tile = fast ? 64 : 4;
    if (rows <= 0 || n_in <= 0 || n_in % 32 || n_out <= 0) throw std::invalid_argument("invalid Q8_0 projection");
    const auto* x = static_cast<const unsigned char*>(x_q8_1);
    const size_t stride = size_t(n_in / 32) * 36;
    for (int t = 0; t < rows; t += tile) {
        int count = std::min(rows - t, tile);
        if (!fast || count == 1)
            K::iq_mmvq(Q8_0, matrix, x + t * stride, y + size_t(t) * n_out, n_in, n_out, count, s);
        else if (!K::dense_i8_tc_mmvq(Q8_0, matrix, x + t * stride, y + size_t(t) * n_out, n_in, n_out, count, s))
            throw std::runtime_error("Q8_0 prefill requires Strata INT8 Tensor Core support");
    }
}

void dense_qkv(const void* matrix, const void* x, float* qkv, int rows, cudaStream_t s, bool fast) {
    // A single token has the same output layout for one large MMVQ as for
    // three small ones. Keep the separate row strides for batched attention.
    if (rows == 1) {
        dense_q8(matrix, x, qkv, Hidden, Q + 2 * KV, 1, s);
        return;
    }
    constexpr int stride = Hidden / 32 * 34;
    auto* k = static_cast<const unsigned char*>(matrix) + Q * stride;
    auto* v = k + KV * stride;
    dense_q8(matrix, x, qkv, Hidden, Q, rows, s, fast);
    dense_q8(k, x, qkv + rows * Q, Hidden, KV, rows, s, fast);
    dense_q8(v, x, qkv + rows * (Q + KV), Hidden, KV, rows, s, fast);
}
} // namespace mm2
