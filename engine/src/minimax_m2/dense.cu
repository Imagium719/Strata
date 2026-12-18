#include "dense.hpp"
#include "ops.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <algorithm>
#include <stdexcept>

namespace mm2 {
namespace {
constexpr int Threads = 256;
constexpr int GateRows = 4;

// Keep the single-token gate's FP32 reduction order. Four tokens share each
// router row, including the last partial group when the prompt has a tail.
__global__ void gate_rows(const float* x, const float* matrix, float* logits, int rows) {
    __shared__ float sums[GateRows][Threads];
    int j = threadIdx.x;
    int first = blockIdx.y * GateRows;
    float dot[GateRows] = {};
    for (int i = j; i < Hidden; i += Threads) {
        float w = matrix[blockIdx.x * Hidden + i];
#pragma unroll
        for (int t = 0; t < GateRows; ++t)
            if (first + t < rows) dot[t] += w * x[(first + t) * Hidden + i];
    }
#pragma unroll
    for (int t = 0; t < GateRows; ++t)
        sums[t][j] = dot[t];
    __syncthreads();
    for (int d = Threads / 2; d; d /= 2) {
        if (j < d) {
#pragma unroll
            for (int t = 0; t < GateRows; ++t)
                sums[t][j] += sums[t][j + d];
        }
        __syncthreads();
    }
    if (j < GateRows && first + j < rows) logits[(first + j) * Experts + blockIdx.x] = sums[j][0];
}
} // namespace

void dense_gate(const float* x, const float* matrix, float* logits, int rows, cudaStream_t s) {
    if (rows == 1) return gate(x, matrix, logits, s);
    if (rows <= 0) throw std::invalid_argument("empty router batch");
    gate_rows<<<dim3(Experts, (rows + GateRows - 1) / GateRows), Threads, 0, s>>>(x, matrix, logits, rows);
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
} // namespace mm2
