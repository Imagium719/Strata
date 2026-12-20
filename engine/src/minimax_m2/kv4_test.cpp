#include <bit>
// Check Q4 and K8/V4 independently of the device view, including a nonzero
// base, appends across a tile and a shorter rewrite in the middle of the cache.
#include "ops.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace mm2;
constexpr int Base = 23, Steps = 521, Stride = Steps + Base + 7;
static_assert(kv_words(1, Kv::Q4) == 576 && kv_words(1, Kv::K8V4) == 832);

void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}

template <typename T> T* alloc(size_t count) {
    T* p;
    check(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

using HeadRow = std::array<float, Head>;
HeadRow rotate(const float* in) {
    HeadRow y;
    for (int i = 0; i < Head; ++i) y[i] = in[i] * (1.f / std::sqrt(128.f));
    for (int step = 1; step < Head; step *= 2)
        for (int i = 0; i < Head; i += 2 * step)
            for (int j = i; j < i + step; ++j) {
                float a = y[j], b = y[j+step];
                y[j] = a+b;
                y[j+step] = a-b;
            }
    return y;
}

struct Reference {
    Kv mode;
    int kbytes;
    std::vector<half> packed;
    std::vector<float> key, value;
    explicit Reference(Kv format) : mode(format), kbytes(mode == Kv::Q4 ? 512 : 1024),
        packed(kv_words(Stride, mode)), key(Steps*KV), value(Steps*KV) {
        std::memset(static_cast<void*>(packed.data()), 0x55, packed.size()*sizeof(half));
    }

    void append(int t, bool v, const float* input) {
        auto* bytes = reinterpret_cast<unsigned char*>(packed.data());
        auto* scale = packed.data() + (kbytes + 512) / 2 * Stride;
        const bool q4 = v || mode == Kv::Q4;
        for (int h = 0; h < KV; h += Head) {
            auto r = rotate(input+h);
            const float* x = q4 ? r.data() : input+h;
            for (int i = 0; i < Head; i += 32) {
                float peak = 0;
                for (int j = i; j < i+32; ++j)
                    if (std::fabs(x[j]) > std::fabs(peak) ||
                        (std::fabs(x[j]) == std::fabs(peak) && x[j] > peak)) peak = x[j];
                const float d = q4 ? peak / -8.f : std::max(0x1p-24f, std::fabs(peak) / 127.f);
                const half ds = __float2half_rn(d);
                const int group = (h+i)/32, pos = Base+t;
                scale[v ? (Stride+pos)*32+group : group*Stride+pos] = ds;
                const float inv = d == 0 ? 0.f : 1.f/d;
                for (int j = 0; j < 32; ++j) {
                    const int c = h+i+j;
                    int code;
                    if (q4) {
                        code = std::clamp(int(std::fma(x[i+j], inv, 8.5f)), 0, 15);
                        int cell = group*16 + j%16;
                        auto& pair = bytes[v ? kbytes*Stride+pos*512+cell : cell*Stride+pos];
                        if (j < 16) pair = code;
                        else pair |= code << 4;
                        code -= 8;
                    } else {
                        code = std::clamp(int(std::nearbyint(x[i+j] / __half2float(ds))), -127, 127);
                        bytes[c*Stride+pos] = static_cast<unsigned char>(code);
                    }
                    (v ? value : key)[t*KV+c] = code * __half2float(ds);
                }
            }
        }
    }

    double error(int t, int head, const float* query, const float* actual) const {
        const int base = head / 6 * Head;
        auto rotated = rotate(query);
        auto x = mode == Kv::Q4 ? rotated.data() : query;
        std::array<double, Head> a{};
        double total = 0;
        for (int j = 0; j <= t; ++j) {
            double dot = 0;
            for (int c = 0; c < Head; ++c) dot += double(x[c]) * key[j*KV+base+c];
            double w = std::exp(dot / std::sqrt(double(Head)));
            total += w;
            for (int c = 0; c < Head; ++c) a[c] += w * value[j*KV+base+c];
        }
        // Invert the value rotation with a direct Hadamard matrix product.
        double err = 0;
        for (int j = 0; j < Head; ++j) {
            double y = 0;
            for (int c = 0; c < Head; ++c) y += ((std::popcount(unsigned(j & c)) & 1) ? -1.0 : 1.0) * a[c];
            assert(std::isfinite(actual[j]));
            err = std::max(err, std::abs(y / (total * std::sqrt(double(Head))) - actual[j]));
        }
        return err;
    }
};

void test(Kv mode) {
    Reference ref(mode);
    auto cache = alloc<half>(ref.packed.size());
    check(cudaMemcpy(cache, ref.packed.data(), ref.packed.size()*2, cudaMemcpyHostToDevice));
    auto packed = ref.packed;
    std::mt19937 rng(76554);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    constexpr int N = 288;
    std::vector<float> inputs(N*(Q+2*KV)), outputs(N*Q);
    auto gpu = alloc<float>(inputs.size()), out = alloc<float>(outputs.size()), work = alloc<float>(outputs.size());
    auto scratch = alloc<float>(AttentionScratch);
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    for (auto [pos, n] : {std::pair{0, 1}, {1, 14}, {15, 238}, {253, 268}, {505, 1}, {16, 7}}) {
        for (float& a : inputs) a = dist(rng);
        auto* k = inputs.data()+N*Q;
        auto* v = k+N*KV;
        std::fill_n(k, Head, 0.f);
        std::fill_n(v, Head, 0.f);
        for (int j = 0; j < n; ++j) {
            ref.append(pos+j, false, k+j*KV);
            ref.append(pos+j, true, v+j*KV);
        }
        check(cudaMemcpy(gpu, inputs.data(), inputs.size()*4, cudaMemcpyHostToDevice));
        for (bool tensor : {false, true}) {
            attention(gpu, gpu+N*Q, gpu+N*(Q+KV), cache, pos, out, s, n, Base, Stride, scratch, {}, mode,
                      tensor, true, work);
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy(packed.data(), cache, packed.size()*2, cudaMemcpyDeviceToHost));
            if (std::memcmp(packed.data(), ref.packed.data(), packed.size()*2)) {
                const auto* a = reinterpret_cast<const unsigned char*>(packed.data());
                const auto* b = reinterpret_cast<const unsigned char*>(ref.packed.data());
                auto diff = std::mismatch(a, a+packed.size()*2, b);
                std::fprintf(stderr, "%s at %d: byte %td is %u, expected %u\n",
                             kv_name(mode), pos, diff.first-a, *diff.first, *diff.second);
                throw std::runtime_error("wrong packed KV");
            }
            check(cudaMemcpy(outputs.data(), out, n*Q*4, cudaMemcpyDeviceToHost));
            double error = 0;
            for (int t : {0, n/2, n-1})
                for (int h = 0; h < Q/Head; ++h)
                    error = std::max(error, ref.error(pos+t, h, inputs.data()+t*Q+h*Head, outputs.data()+t*Q+h*Head));
            std::printf("%s pos=%d rows=%d tensor=%d err=%g\n", kv_name(mode), pos, n, tensor, error);
            assert(error < (tensor ? .003 : .00002));
        }
    }
    check(cudaStreamDestroy(s));
    for (auto q : {gpu, out, work, scratch}) check(cudaFree(q));
    check(cudaFree(cache));
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (auto k : {Kv::Q4, Kv::K8V4}) test(k);
}
