#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace mm2 {

// One lookup per selected expert. These offsets refer to unmodified native
// GGUF blocks. A null weight pointer leaves the rank for a CPU or PCIe job.
struct alignas(16) DecodeExpert {
    const uint8_t* weights;
    uint16_t width, gu_row, down_row;
    uint8_t gu_type, down_type;
};
static_assert(sizeof(DecodeExpert) == 16);

#ifdef STRATA_MM2_IQ_PREFILL
void mixed_decode(const DecodeExpert* experts, int count, const int* ids, const void* input, void* scratch,
                  float* parts, cudaStream_t stream);
#endif
} // namespace mm2
