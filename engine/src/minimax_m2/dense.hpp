#pragma once
#include <cuda_runtime.h>

namespace mm2 {
// A non-null delta is also added to x in place.
void rms_hidden(float* x, const float* delta, const float* gamma, float* y, int rows, cudaStream_t stream);
// Positions are repeated once per query head. All heads of a token share its position.
void rms_rotate(float* q, float* k, const float* qw, const float* kw, const int* positions,
                int rows, cudaStream_t stream);

// Quantize a [rows,n_in] activation once with quantize_q8_1_rows before these
// calls. Q, K, and V share the same activation. All output rows are contiguous.
void dense_q8(const void* matrix, const void* x_q8_1, float* y, int n_in, int n_out, int rows, cudaStream_t stream,
              bool fast = false);
// Weights and outputs have three consecutive sections, Q, then K, then V.
void dense_qkv(const void* matrix, const void* x_q8_1, float* qkv, int rows, cudaStream_t stream, bool fast);
void dense_gate(const float* x, const float* matrix, float* logits, int rows, cudaStream_t stream);
} // namespace mm2
