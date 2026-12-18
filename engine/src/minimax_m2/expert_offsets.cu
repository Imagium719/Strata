#include "expert_offsets.hpp"

namespace mm2 {
namespace {
__global__ void combine(float* x, const float* y, const int* ids, const float* weights, const half* offsets) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    float fix = 0;
#pragma unroll
    for (int i = 0; i < Top; ++i) {
        const int k = row * Top + i;
        fix = fmaf(weights[k], __half2float(offsets[ids[k] * Hidden + col]), fix);
    }
    const int index = row * Hidden + col;
    x[index] += y[index] + fix;
}
} // namespace

void offset_residual(float* x, const float* y, const int* ids, const float* weights,
                     const half* offsets, cudaStream_t stream, int rows) {
    constexpr int Threads = 128;
    static_assert(Hidden % Threads == 0);
    combine<<<dim3(Hidden / Threads, rows), Threads, 0, stream>>>(x, y, ids, weights, offsets);
}
} // namespace mm2
