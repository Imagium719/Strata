#pragma once
#include "shape.hpp"
#include "strata/kernels/native_rope.hpp"
#include <algorithm>
#include <cstddef>
#include <cuda_runtime.h>

namespace mm2 {
// Native RoPE takes one position per head and accepts up to 65535 rows.
// Even a 1366-token prompt exceeds this limit for the 48 query heads.
inline void rotate_heads(float* x, int heads, const strata::kernels::RopeScaling& rope,
                         const int* positions, cudaStream_t stream) {
    constexpr int limit = 65535;
    for (int offset = 0; offset < heads; offset += limit) {
        float* block = x + size_t(offset) * Head;
        strata::kernels::native_rope_apply(block, block, std::min(limit, heads - offset),
                                           Head, 64, rope, positions + offset, stream);
    }
}
} // namespace mm2
