// Optional prefill for SM75 and above. Each warp owns 16 successive queries
// at one head. All six query heads share the same 32-position KV tile.
// The half-precision matrix inputs make this path numerically different from
// the FP32 reference. Keep both paths available for controlled comparisons.
__device__ __forceinline__ unsigned mm2_pair(float a, float b) {
    return unsigned(__half_as_ushort(__float2half_rn(a))) |
           (unsigned(__half_as_ushort(__float2half_rn(b))) << 16);
}

__device__ __forceinline__ void mm2_mma(float* acc, unsigned lo, unsigned hi, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(lo), "r"(hi), "r"(b));
}

template <bool Packed>
__global__ void __launch_bounds__(192, 2) tensor_prefill(const float* __restrict__ q, KVView<Packed> cache,
                                                        int pos, float* __restrict__ y, int base, int rows) {
    static_assert(Head == 128 && HeadsPerKV == 6);
    constexpr int Tile = 32;
    constexpr int W = Tile / 8, D = Head / 8;
    constexpr float Scale = 1.4426950408889634f * 0.08838834764831845f; // log2(e) / sqrt(128)
    const int first = blockIdx.y * 16, offset = blockIdx.x * Head;
    const int id = threadIdx.x, head = blockIdx.x * HeadsPerKV + id / 32;
    const int line = (id % 32) / 4, col = id % 4;
    const int row = first + line;
    const int length = pos + min(first + 16, rows);
    __shared__ unsigned keys[Tile][Head/2 + 4], values[Head][Tile/2 + 4];
    unsigned query[D][2];
    float result[D][4]{}, denominator[2]{}, maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int idx = min(row + r * 8, rows - 1) * Q + head * Head;
#pragma unroll
        for (int k = 0; k < D; ++k) {
            const int i = idx + k * 8 + col * 2;
            query[k][r] = mm2_pair(q[i], q[i + 1]);
        }
    }
    for (int t = 0; t < length; t += Tile) {
        __syncthreads();
        // Consecutive lanes load consecutive positions for K and channels
        // for V. Transpose into the right-hand operand layout for MMA.
#pragma unroll
        for (int j = id; j < Head * Tile / 2; j += 192) {
            const int kc = offset + (j / Tile) * 2, kt = t + j % Tile;
            const int vc = offset + j % Head, vt = t + (j / Head) * 2;
            keys[j % Tile][j / Tile] = kt < length ?
                mm2_pair(cache.key(kc, base + kt), cache.key(kc + 1, base + kt)) : 0;
            float v0 = vt < length ? cache.value(vc, base + vt) : 0.f;
            float v1 = vt + 1 < length ? cache.value(vc, base + vt + 1) : 0.f;
            values[j % Head][j / Head] = mm2_pair(v0, v1);
        }
        __syncthreads();
        float dot[W][4]{};
#pragma unroll
        for (int k = 0; k < D; ++k) {
#pragma unroll
            for (int n = 0; n < W; ++n)
                mm2_mma(dot[n], query[k][0], query[k][1], keys[8 * n + line][k * 4 + col]);
        }
        unsigned prob[W][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int last = pos + min(row + 8 * r, rows - 1);
            float peak = maximum[r];
#pragma unroll
            for (int n = 0; n < W; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float& x = dot[n][r*2+j];
                    x = (t + n*8 + col*2 + j <= last) ? x * Scale : -CUDART_INF_F;
                    peak = fmaxf(peak, x);
                }
            }
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
            const float decay = exp2f(maximum[r] - peak);
            maximum[r] = peak;
            denominator[r] *= decay;
#pragma unroll
            for (int n = 0; n < W; ++n) {
                float a = exp2f(dot[n][r*2] - peak), b = exp2f(dot[n][r*2+1] - peak);
                denominator[r] += a + b;
                prob[n][r] = mm2_pair(a, b);
            }
#pragma unroll
            for (int d = 0; d < D; ++d) {
                result[d][2*r] *= decay;
                result[d][2*r+1] *= decay;
            }
        }
#pragma unroll
        for (int k = 0; k < W; ++k) {
#pragma unroll
            for (int d = 0; d < D; ++d)
                mm2_mma(result[d], prob[k][0], prob[k][1], values[8 * d + line][k * 4 + col]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float norm = denominator[r];
        norm += __shfl_xor_sync(0xffffffffu, norm, 2);
        norm += __shfl_xor_sync(0xffffffffu, norm, 1);
        const int dest = row + r * 8;
        if (dest < rows) {
            float* out = y + dest * Q + head * Head;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                out[d*8 + col*2] = result[d][2*r] / norm;
                out[d*8 + col*2 + 1] = result[d][2*r+1] / norm;
            }
        }
    }
}
