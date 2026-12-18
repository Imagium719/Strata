// Tensor Core prefill for small groups of MiniMax expert calls. Retain the
// integer block products, q8_1 scales and router destinations of Strata's
// grouped CUDA path. FP32 sub-block accumulation order differs.
#include "expert_mma.hpp"
#include "ops.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace mm2 {
namespace {

namespace K = strata::kernels;
using U = uint32_t;

struct alignas(16) Tile {
    U low[32], high[32];  // one s8 MMA operand per lane and K-half
    float scale[8];
    int sum[8];
};
static_assert(sizeof(Tile) == 320);

// A warp packs 8 tokens by 32 channels once for all weight rows of an expert.
// The minimum term of a K-quant uses sums of quantized bytes, not stored q8_1 sums.
template<int N>
__global__ void gather(const block_q8_1* x, const int* tokens, const int* offsets, Tile* packed) {
    const int lane = threadIdx.x % 32;
    const int group = blockIdx.y/N;
    const int token = min(offsets[group]+int(blockIdx.y%N)*8+lane/4, offsets[group+1]-1);
    const int k = blockIdx.x*8 + threadIdx.x/32;
    const auto& input = x[tokens[token]*(Hidden/32)+k];
    const U* q = reinterpret_cast<const U*>(input.qs);
    U a = q[lane%4], b = q[4+lane%4];
    auto& out = packed[blockIdx.y*(Hidden/32)+k];
    out.low[lane] = a;
    out.high[lane] = b;
    int sum = __dp4a(0x01010101, int(a), __dp4a(0x01010101, int(b), 0));
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    if (lane%4 == 0) {
        out.scale[lane/4] = __low2float(input.ds);
        out.sum[lane/4] = sum;
    }
}

__device__ __forceinline__ void product(int& x, int& y, U a, U b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(x), "+r"(y) : "r"(a), "r"(b));
}

struct Operand {
    U a, b;
    int factor, shift;
    float d, m;
};

template<int Q> constexpr int bytes() {
    static_assert(Q == 16 || Q == 18 || Q == 22 || Q == 12 || Q == 13 || Q == 14);
    return Q == 16 ? 66 : Q == 18 ? 98 : Q == 22 ? 82 : Q == 12 ? 144 : Q == 13 ? 176 : 210;
}

template<int Q>
__device__ __forceinline__ Operand unpack(const unsigned char* raw, int j, int c, const U* table) {
    Operand result;
    if constexpr (Q == 16 || Q == 18) {
        // IQ2_XXS and IQ3_XXS have a 2-byte alignment. Four 7-bit fields
        // select the signs. The eighth bit of each sign mask is even parity.
        const unsigned char* q = raw+2;
        const auto* words = reinterpret_cast<const uint16_t*>(q+(Q == 16 ? 8*j+4 : 64+4*j));
        U aux = U(words[0]) | (U(words[1]) << 16);
        auto code = [&](int k) {
            const int half = k%2;
            const int v = (aux >> ((k/2)*7)) & 127;
            const U mask = table[512+v*2+half];
            const int id = Q == 16 ? 2*q[j*8+k/2]+half : q[j*8+k];
            return (table[id]^mask)+(mask&0x01010101u);
        };
        result.a = code(c);
        result.b = code(c+4);
        result.factor = Q == 16 ? int(aux >> 27)|1 : int(aux >> 28);
        result.d = __half2float(*reinterpret_cast<const __half*>(raw));
        result.m = 0.f;
        result.shift = 0;
    } else if constexpr (Q == 22) {
        // IQ2_S stores arbitrary signs, two high bits per grid index, and
        // a separate 4-bit multiplier for each half of a 32-element block.
        const unsigned char* q = raw+2;
        auto code = [&](int k) {
            int idx = j*4+k/2;
            int id = q[idx] | (((q[64+j] >> (k & ~1)) & 3) << 8);
            U nibble = (q[32+idx] >> ((k%2)*4)) & 15u;
            U mask = __vcmpne4((nibble*0x01010101u) & 0x08040201u, 0u);
            return (table[2*id+k%2]^mask)+(mask&0x01010101u);
        };
        result.a = code(c);
        result.b = code(c+4);
        result.factor = q[72+j] & 15;
        result.shift = q[72+j] >> 4;
        result.d = __half2float(*reinterpret_cast<const __half*>(raw));
        result.m = 0.f;
    } else if constexpr (Q == 14) {
        // Q6_K has a 210-byte stride. Read the high and low bits using
        // aligned halfwords, then subtract 32 from every unpacked byte.
        auto word = [&](int off) {
            const auto* p = reinterpret_cast<const uint16_t*>(raw+off);
            return U(p[0]) | (U(p[1]) << 16);
        };
        auto code = [&](int k) {
            U low = word((j/4)*64+(j%2)*32+k*4) >> ((j&2)*2);
            U high = word(128+(j/4)*32+k*4) >> ((j%4)*2);
            return __vsubss4((low&0x0f0f0f0fu) | ((high&0x03030303u) << 4), 0x20202020u);
        };
        result.a = code(c);
        result.b = code(c+4);
        const auto* scales = reinterpret_cast<const int8_t*>(raw+192);
        result.factor = scales[2*j];
        result.shift = scales[2*j+1];
        result.d = __half2float(*reinterpret_cast<const __half*>(raw+208));
        result.m = 0.f;
    } else {
        const unsigned char* scales = raw+4;
        const auto* q = reinterpret_cast<const U*>(raw+(Q == 12 ? 16 : 48));
        auto code = [&](int k) {
            U v = (q[(j/2)*8+k] >> ((j%2)*4)) & 0x0f0f0f0f;
            if constexpr (Q == 13) {
                const U hi = reinterpret_cast<const U*>(raw+16)[k];
                v |= ((hi >> j) & 0x01010101u) << 4;
            }
            return v;
        };
        result.a = code(c);
        result.b = code(c+4);
        result.factor = j < 4 ? scales[j]&63 : (scales[j+4]&15) | ((scales[j-4]>>6)<<4);
        result.shift = j < 4 ? scales[j+4]&63 : (scales[j+4]>>4) | ((scales[j]>>6)<<4);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(raw));
        result.d = dm.x;
        result.m = dm.y;
    }
    return result;
}

template<int Q>
__device__ __forceinline__ float term(const Operand& w, int dot, const Tile& x, int i) {
    if constexpr (Q == 16) return (w.d*x.scale[i])*((dot*w.factor)/8);
    if constexpr (Q == 18) return (w.d*x.scale[i])*((dot*w.factor+dot/2)/2);
    if constexpr (Q == 14 || Q == 22) return (w.d*x.scale[i])*dot;
    return x.scale[i]*(w.d*(w.factor*dot) - w.m*(w.shift*x.sum[i]));
}

__device__ __forceinline__ void quantize(float value, Tile& tile, int t, int lane) {
    float peak = fabsf(value);
#pragma unroll
    for (int k = 16; k; k /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, k));
    const float d = K::q8_1_finite(peak/127.f);
    int q = K::q8_1_quant(value, d, peak);
    // Every byte of the packed activation has one writer.
    auto* codes = reinterpret_cast<int8_t*>(lane < 16 ? tile.low : tile.high);
    codes[t*16 + lane%16] = int8_t(q);
#pragma unroll
    for (int k = 16; k; k /= 2)
        q += __shfl_xor_sync(0xffffffff, q, k);
    if (!lane) {
        tile.scale[t] = __half2float(__float2half_rn(d));
        tile.sum[t] = q;
    }
}

// One warp produces eight adjacent output rows at a time. The four warps
// exchange the hidden products so a complete 32-channel block is quantized
// by one warp, including at the end of a partially occupied token tile.
template<int Q, bool Gate, int N>
__global__ void __launch_bounds__(128, Gate ? 3 : 6)
project(const unsigned long long* pointers, const int* offsets, const int* destinations,
        const Tile* __restrict__ x, Tile* __restrict__ next, float* __restrict__ out, int width,
        size_t down_offset) {
    __shared__ U table[Q == 22 ? 2048 : 768];
    __shared__ float hidden[8*N][36];
    const int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const int c = lane%4, row = warp*8+lane/4, g = blockIdx.y;
    const int output = blockIdx.x*32+row;
    if constexpr (Q == 16 || Q == 18) {
        for (int j = tid; j < (Q == 16 ? 512 : 256); j += 128) {
            if constexpr (Q == 16)
                table[j] = reinterpret_cast<const U*>(iq2xxs_grid)[j];
            else
                table[j] = iq3xxs_grid[j];
        }
        const U signs = tid | ((__popc(tid) & 1u) << 7);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const U v = ((signs >> (4*j)) & 15u)*0x01010101u;
            table[512+tid*2+j] = __vcmpne4(v & 0x08040201u, 0u);
        }
        __syncthreads();
    }
    if constexpr (Q == 22) {
        for (int j = tid; j < 2048; j += 128) table[j] = reinterpret_cast<const U*>(iq2s_grid)[j];
        __syncthreads();
    }
    const int blocks = (Gate ? Hidden : width)/256;
    const int cols = Gate ? 2 : 1;
    auto* weights = reinterpret_cast<const unsigned char*>(pointers[g]);
    if constexpr (!Gate) weights += down_offset;
    // Let the compiler combine K-quant metadata loads within a whole
    // 256-element block. The double gate projection needs more registers,
    // so shorten its unrolled loop for a 64-token tile.
    constexpr int Unroll = Gate && N == 8 ? 4 : 8;
    float sum[cols][N][2]{};
#pragma unroll 1
    for (int k = 0; k < blocks; ++k) {
#pragma unroll Unroll
        for (int j = 0; j < 8; ++j) {
            // Reuse one weight unpacking across several eight-token fragments.
#pragma unroll
            for (int u = 0; u < cols; ++u) {
                auto data = weights+((output+u*width)*blocks+k)*bytes<Q>();
                const Operand w = unpack<Q>(data, j, c, table);
#pragma unroll
                for (int tile = 0; tile < N; ++tile) {
                    const Tile& act = x[((g*N+tile)*blocks+k)*8+j];
                    int v0 = 0, v1 = 0;
                    product(v0, v1, w.a, act.low[lane]);
                    if constexpr (Q == 14 || Q == 22) {
                        int u0 = 0, u1 = 0;
                        product(u0, u1, w.b, act.high[lane]);
                        auto combine = [&](int a, int b) {
                            int dot = w.factor*a+w.shift*b;
                            if constexpr (Q == 22) return (dot+(a+b)/2)/4;
                            return dot;
                        };
                        v0 = combine(v0, u0);
                        v1 = combine(v1, u1);
                    } else {
                        product(v0, v1, w.b, act.high[lane]);
                    }
                    sum[u][tile][0] += term<Q>(w, v0, act, c*2);
                    sum[u][tile][1] += term<Q>(w, v1, act, c*2+1);
                }
            }
        }
    }
    if constexpr (Gate) {
#pragma unroll
        for (int tile = 0; tile < N; ++tile) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                float gate = sum[0][tile][t];
                hidden[8*tile+c*2+t][row] = __fmul_rn(gate/(1.f+__expf(-gate)), sum[1][tile][t]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int tile = 0; tile < N; ++tile) {
            Tile& dst = next[(g*N+tile)*(width/32)+blockIdx.x];
            quantize(hidden[8*tile+warp][lane], dst, warp, lane);
            quantize(hidden[8*tile+warp+4][lane], dst, warp+4, lane);
        }
    } else {
#pragma unroll
        for (int tile = 0; tile < N; ++tile) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                int index = offsets[g]+8*tile+c*2+t;
                if (index < offsets[g+1]) out[destinations[index]*Hidden+output] = sum[0][tile][t];
            }
        }
    }
}

}  // namespace

bool expert_mma(const K::NativeExpertLayout& layout, const unsigned long long* pointers, const int* offsets,
                const int* destinations, const int* tokens, int groups, int entries, const void* q8, void* scratch,
                size_t capacity, float* parts, cudaStream_t stream, int columns) {
    const int g = layout.gu_type, d = layout.d_type, width = int(layout.n_ff);
    const size_t need = sizeof(Tile)*groups*(columns/8)*((Hidden+width)/32);
    if (groups < 1 || entries < groups || entries > groups*columns || layout.n_embd != Hidden ||
        width <= 0 || width > Ffn || width%256 || need > capacity || layout.tail_off || layout.gu_nib ||
        layout.had_block || !supports_expert_mma(g, d)) return false;
    auto* in = static_cast<Tile*>(scratch);
    auto run = [&]<int N>() {
        gather<N><<<dim3(Hidden/256, groups*N),256,0,stream>>>(static_cast<const block_q8_1*>(q8),
                                                               tokens, offsets, in);
        Tile* h = in+groups*N*(Hidden/32);
        auto gate = [&]<int G>() {
            project<G,true,N><<<dim3(width/32, groups),128,0,stream>>>(
                pointers, offsets, destinations, in, h, nullptr, width, 0);
        };
        auto down = [&]<int D>() {
            project<D,false,N><<<dim3(Hidden/32, groups),128,0,stream>>>(
                pointers, offsets, destinations, h, nullptr, parts, width, layout.down_off);
        };
        if (g == 16) gate.template operator()<16>();
        if (g == 18) gate.template operator()<18>();
        if (g == 22) gate.template operator()<22>();
        if (g == 12) gate.template operator()<12>();
        if (d == 16) down.template operator()<16>();
        if (d == 18) down.template operator()<18>();
        if (d == 22) down.template operator()<22>();
        if (d == 13) down.template operator()<13>();
        if (d == 14) down.template operator()<14>();
    };
    if (columns == 8) run.template operator()<1>();
    else if (columns == 16) run.template operator()<2>();
    else if (columns == 32) run.template operator()<4>();
    else if (columns == 64) run.template operator()<8>();
    else return false;
    if (auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    return true;
}
}  // namespace mm2
