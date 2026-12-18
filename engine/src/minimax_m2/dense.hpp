#pragma once
#include <cuda_runtime.h>

namespace mm2 {
// Quantize a [rows,n_in] activation once with quantize_q8_1_rows before these
// calls. Q, K, and V share the same activation. All output rows are contiguous.
void dense_q8(const void* matrix, const void* x_q8_1, float* y, int n_in, int n_out, int rows, cudaStream_t stream,
              bool fast = false);
void dense_gate(const float* x, const float* matrix, float* logits, int rows, cudaStream_t stream);
} // namespace mm2
