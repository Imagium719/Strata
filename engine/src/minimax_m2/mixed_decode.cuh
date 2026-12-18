// Included only by the SM75 MiniMax build of iq_kernels.cu. Use Strata's
// native dots and Q8_1 quantizer, with one token and a different layout per
// router rank. No expert repacking or zero padding is needed.
#include "mixed_decode.hpp"
#include "shape.hpp"

namespace strata::kernels {
namespace {
using mm2::DecodeExpert;

template <int Type>
__device__ __forceinline__ void decode_gate_pair(const DecodeExpert& expert, const block_q8_1* x,
                                                  int column, float (&value)[4]) {
    const uint8_t* gate = expert.weights + column * expert.gu_row;
    const uint8_t* up = gate + expert.width * expert.gu_row;
    const uint8_t* rows[] = {gate, gate + 16 * expert.gu_row, up, up + 16 * expert.gu_row};
    row_dotn<Type, 4>(rows, x, mm2::Hidden / 256, threadIdx.x & 31, value);
}

// Sixteen warps produce one Q8_1 block. Cycle through router ranks along
// grid.x in both launches. Short and missing experts then leave room for
// blocks from the wider projections in the same wave.
__global__ void __launch_bounds__(512) decode_gate(const DecodeExpert* experts, int count, const int* ids,
                                                    const block_q8_1* x, block_q8_1* h) {
    const int rank = blockIdx.x, id = ids[rank], first = blockIdx.y * 32;
    if (id < 0 || id >= count) return;
    const auto& e = experts[id];
    if (!e.weights || first >= e.width) return;
    const int warp = threadIdx.x >> 5;
    float value[4];
    switch (e.gu_type) {
        case 16: decode_gate_pair<16>(e, x, first + warp, value); break;
        case 18: decode_gate_pair<18>(e, x, first + warp, value); break;
        case 12: decode_gate_pair<12>(e, x, first + warp, value); break;
        default: return;
    }
    __shared__ float activated[32];
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float g = value[j];
            activated[warp + 16*j] = __fmul_rn(g / (1.f + __expf(-g)), value[2+j]);
        }
    }
    __syncthreads();
    if (threadIdx.x < 32)
        q8_1_store(activated[threadIdx.x], h, rank * mm2::Ffn + first + threadIdx.x);
}

template <int Type>
__device__ __forceinline__ void decode_down_rows(const DecodeExpert& expert, const block_q8_1* h, float* output) {
    const int row = int(blockIdx.y) * 32 + (threadIdx.x >> 5);
    const uint8_t* down = expert.weights + 2 * expert.gu_row * expert.width;
    const uint8_t* rows[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) rows[j] = down + (row + 8*j) * expert.down_row;
    float value[4];
    row_dotn<Type, 4>(rows, h, expert.width / 256, threadIdx.x & 31, value);
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) output[row + 8*j] = value[j];
    }
}

__global__ void __launch_bounds__(256) decode_down(const DecodeExpert* experts, int count, const int* ids,
                                                    const block_q8_1* h, float* parts) {
    const int rank = blockIdx.x, id = ids[rank];
    if (id < 0 || id >= count) return;
    const auto& e = experts[id];
    if (!e.weights) return;
    h += rank * (mm2::Ffn / 32);
    parts += rank * mm2::Hidden;
    switch (e.down_type) {
        case 16: decode_down_rows<16>(e, h, parts); break;
        case 18: decode_down_rows<18>(e, h, parts); break;
        case 13: decode_down_rows<13>(e, h, parts); break;
        case 14: decode_down_rows<14>(e, h, parts); break;
    }
}
} // namespace
} // namespace strata::kernels

namespace mm2 {
void mixed_decode(const DecodeExpert* experts, int count, const int* ids, const void* input, void* scratch,
                  float* parts, cudaStream_t stream) {
    static_assert(Hidden == 3072 && Ffn == 1536 && Top == 8);
    auto* h = static_cast<block_q8_1*>(scratch);
    strata::kernels::decode_gate<<<dim3(Top, Ffn / 32), 512, 0, stream>>>(
        experts, count, ids, static_cast<const block_q8_1*>(input), h);
    strata::kernels::decode_down<<<dim3(Top, Hidden / 32), 256, 0, stream>>>(experts, count, ids, h, parts);
}
} // namespace mm2
