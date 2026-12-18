// Included inside ops.cu. The compact layout stores all key bytes, all value
// bytes, then the two scale arrays. No scale spans more than one position.
// Appending or overwriting a row cannot change its causal prefix.
template <bool Packed> struct KVView {
    const half* data;
    int stride;

    __device__ __forceinline__ float key(int channel, int row) const {
        const int idx = channel * stride + row;
        if constexpr (Packed) {
            const half* scales = data + KV * stride;
            const float scale = __half2float(scales[(channel / KVGroup) * stride + row]);
            return float(reinterpret_cast<const signed char*>(data)[idx]) * scale;
        }
        return __half2float(data[idx]);
    }

    __device__ __forceinline__ float value(int channel, int row) const {
        const int idx = (stride + row) * KV + channel;
        if constexpr (Packed) {
            const half* scales = data + KV * stride;
            const float scale = __half2float(scales[idx / KVGroup]);
            return float(reinterpret_cast<const signed char*>(data)[idx]) * scale;
        }
        return __half2float(data[idx]);
    }
};

__device__ __forceinline__ half kv_scale(float x) {
    static_assert(KVGroup == 32);
    float peak = fabsf(x);
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
    return __float2half_rn(fminf(65504.f, fmaxf(0x1p-24f, peak / 127.f)));
}

__device__ __forceinline__ signed char kv_code(float x, half scale) {
    return static_cast<signed char>(min(127, max(-127, __float2int_rn(x / __half2float(scale)))));
}

template <class Position>
__global__ void append_kv8(const float* k, const float* v, half* cache, Position position, int stride) {
    const int pos = position_of(position);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = i % KV, t = pos + i / KV;
    auto codes = reinterpret_cast<signed char*>(cache);
    auto scales = cache + KV * stride;
    const half ks = kv_scale(k[i]), vs = kv_scale(v[i]);
    if (!(c % KVGroup)) {
        scales[(c / KVGroup) * stride + t] = ks;
        scales[(stride + t) * (KV / KVGroup) + c / KVGroup] = vs;
    }
    codes[c * stride + t] = kv_code(k[i], ks);
    codes[(stride + t) * KV + c] = kv_code(v[i], vs);
}
