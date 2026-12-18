#pragma once

#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>

namespace mm2 {
inline bool supports_expert_mma(int gu, int down) {
    return ((gu == 16 || gu == 18) && (down == 16 || down == 18)) ||
           (gu == 22 && down == 22) || (gu == 12 && (down == 13 || down == 14));
}

// Experimental SM75+ prefill. All groups have between one and columns entries.
// False leaves all buffers untouched so that the standard path can handle small or unsupported calls.
bool expert_mma(const strata::kernels::NativeExpertLayout& layout, const unsigned long long* pointers,
                const int* offsets, const int* destinations, const int* tokens, int groups, int entries,
                const void* q8, void* scratch, size_t capacity, float* parts, cudaStream_t stream, int columns = 8);
}  // namespace mm2
