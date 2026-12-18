// Included inside ops.cu. Each scale covers 32 channels of the same
// position. The transposed planes let adjacent threads read adjacent keys.
template <Kv Mode> struct KVView {
    const half* data;
    int stride;
    static constexpr int KBytes = key_bytes(Mode), VBytes = value_bytes(Mode);

    __device__ __forceinline__ const half* scales() const {
        return data + stride * ((KBytes + VBytes)/2);
    }
    __device__ __forceinline__ static int nibble(unsigned char x, int channel) {
        return int((x >> ((channel & 16) / 4)) & 15) - 8;
    }
    __device__ __forceinline__ float key(int channel, int row) const {
        const int idx = channel * stride + row;
        if constexpr (Mode == Kv::F16) return __half2float(data[idx]);
        const float scale = __half2float(scales()[(channel / KVGroup) * stride + row]);
        if constexpr (Mode == Kv::Q4) {
            int packed = (channel / 32 * 16 + channel % 16) * stride + row;
            return nibble(reinterpret_cast<const unsigned char*>(data)[packed], channel) * scale;
        }
        return float(reinterpret_cast<const signed char*>(data)[idx]) * scale;
    }

    __device__ __forceinline__ float value(int channel, int row) const {
        if constexpr (Mode == Kv::F16) return __half2float(data[(stride + row) * KV + channel]);
        const float scale = __half2float(scales()[(stride + row) * (KV / KVGroup) + channel / KVGroup]);
        const auto* values = reinterpret_cast<const unsigned char*>(data) + KBytes * stride;
        if constexpr (Mode == Kv::Q8)
            return float(reinterpret_cast<const signed char*>(values)[row * KV + channel]) * scale;
        return nibble(values[row * VBytes + channel / 32 * 16 + channel % 16], channel) * scale;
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

// Same rotation as Strata Q4_0 KV, with one warp for a 128-channel M2 head.
// Four values per lane are the high two bits of the transform index.
static_assert(Head == 128);
__device__ __forceinline__ void fwht128(const float* src, float (&x)[4]) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = src[32*i + lane] * 0.08838834764831845f;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? other - v : v + other;
        }
        x[i] = v;
    }
#pragma unroll
    for (int d = 1; d <= 2; d *= 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i & d) continue;
            const float a = x[i], b = x[i+d];
            x[i] = a + b;
            x[i+d] = a - b;
        }
    }
}

__global__ void rotate_heads(const float* in, float* out) {
    const int offset = (blockIdx.x * blockDim.y + threadIdx.y) * Head;
    float x[4];
    fwht128(in + offset, x);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[offset + i*32 + threadIdx.x] = x[i];
}

template <Kv Mode, class Position>
__global__ void append_kv4(const float* k, const float* v, half* cache, Position position, int stride) {
    const int t = blockIdx.x + position_of(position);
    const int lane = threadIdx.x, head = threadIdx.y;
    const int offset = blockIdx.x * KV + head * Head;
    constexpr int KBytes = key_bytes(Mode), VBytes = value_bytes(Mode);
    auto* codes = reinterpret_cast<unsigned char*>(cache);
    auto* scales = cache + ((KBytes + VBytes)/2) * stride;
    float keys[4], vals[4];
    if constexpr (Mode == Kv::Q4) fwht128(k + offset, keys);
    fwht128(v + offset, vals);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int group = head * 4 + i;
        if constexpr (Mode == Kv::Q4) {
            unsigned char byte;
            auto d = strata::kernels::q4_group(keys[i], lane, byte);
            if (!lane) scales[group * stride + t] = __ushort_as_half(d);
            if (lane < 16) codes[(group * 16 + lane) * stride + t] = byte;
        } else {
            const float key = k[offset + i*32 + lane];
            half d = kv_scale(key);
            if (!lane) scales[group * stride + t] = d;
            codes[(group * 32 + lane) * stride + t] = static_cast<unsigned char>(kv_code(key, d));
        }
        unsigned char byte;
        auto d = strata::kernels::q4_group(vals[i], lane, byte);
        if (!lane) scales[(stride + t) * (KV/KVGroup) + group] = __ushort_as_half(d);
        if (lane < 16) codes[KBytes * stride + t * VBytes + group * 16 + lane] = byte;
    }
}
