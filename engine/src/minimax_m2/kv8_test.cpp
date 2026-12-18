// Independent layout and FP64 reference for the optional INT8 KV cache.
#include "ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {
using namespace mm2;
constexpr int Batch = 256, Offset = 359, Stride = Offset + ChatLimit;
static_assert(kv_words(Stride, Kv::Q8) * 32 == kv_words(Stride, Kv::F16) * 17);

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <class T> T* allocate(size_t n) {
    T* data;
    check(cudaMalloc(&data, n * sizeof(T)));
    return data;
}

struct Reference {
    std::vector<half> buffer = std::vector<half>(kv_words(Stride, Kv::Q8));
    signed char* codes = reinterpret_cast<signed char*>(buffer.data());
    half* scale = buffer.data() + Stride * KV;

    // Initialize the history directly in its compact form. Keep nonzero
    // guard contents before the sequence, including a partial 32-row tile.
    Reference() {
        std::mt19937 rng(129);
        for (int i = 0; i < 2 * KV * Stride; ++i) codes[i] = int(rng() % 255) - 127;
        for (int i = 0; i < 2 * (KV / 32) * Stride; ++i) scale[i] = __float2half((rng() % 8 + 1) / 512.f);
    }

    int index(bool value, int t, int c, int group) const {
        return value ? (Stride + Offset + t) * (KV / group) + c / group : (c / group) * Stride + Offset + t;
    }

    double read(bool value, int t, int c) const {
        return codes[index(value, t, c, 1)] * double(__half2float(scale[index(value, t, c, 32)]));
    }

    void set(bool value, int pos, const float* a) {
        for (int c = 0; c < KV; c += 32) {
            double peak = 0;
            for (int j = c; j < c + 32; ++j) peak = std::max(peak, std::abs(double(a[j])));
            const half s = __float2half(float(std::max(peak / 127., 0x1p-24)));
            scale[index(value, pos, c, 32)] = s;
            for (int j = c; j < c + 32; ++j)
                codes[index(value, pos, j, 1)] = std::clamp(int(std::nearbyint(a[j] / __half2float(s))), -127, 127);
        }
    }

    double error(const float* q, const float* y, int h, int last) const {
        const int channel = h / (Q / KV) * Head;
        double sum[Head]{}, norm = 0, largest = 0;
        for (int t = 0; t <= last; ++t) {
            double dot = 0;
            for (int j = 0; j < Head; ++j)
                dot += q[j] * read(false, t, channel + j);
            const double p = std::exp(dot / std::sqrt(double(Head)));
            for (int j = 0; j < Head; ++j) sum[j] += p * read(true, t, channel + j);
            norm += p;
        }
        for (int j = 0; j < Head; ++j) {
            if (!std::isfinite(y[j])) std::exit(1);
            largest = std::max(largest, std::abs(sum[j] / norm - y[j]));
        }
        return largest;
    }
};
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    using namespace mm2;
    Reference ref;
    constexpr size_t words = kv_words(Stride, Kv::Q8);
    constexpr int capacity = Batch * Top * Hidden;
    std::mt19937 rng(8123);
    std::uniform_real_distribution<float> unit(-1.1f, 1.1f);
    std::vector<half> packed(words);
    std::vector<float> query(Batch * Q), key(Batch * KV), val(Batch * KV), result(Batch * Q), grouped(Batch * Q);
    auto q = allocate<float>(Batch * Q), k = allocate<float>(Batch * KV), v = allocate<float>(Batch * KV);
    auto y = allocate<float>(Batch * Q), scratch = allocate<float>(AttentionScratch), prefill = allocate<float>(capacity);
    auto cache = allocate<half>(words);
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    check(cudaMemcpy(cache, ref.buffer.data(), 2 * words, cudaMemcpyHostToDevice));
    for (auto [pos, rows] : {std::pair{0, 1}, {1, 31}, {32, 32}, {64, Batch}, {17, 127}, {7936, Batch},
                             {255, 1}, {256, 1}, {513, 1}, {1922, 1}, {4096, 1}, {6059, 1}, {8191, 1},
                             {8191, 2}, {8192, 32}, {16383, 1}, {32761, 7}, {65280, Batch}, {65535, 1}}) {
        for (int i = 0; i < rows * Q; ++i) query[i] = unit(rng);
        for (int i = 0; i < rows * KV; ++i) {
            key[i] = (i % KV < 32) ? 0.f : unit(rng);
            val[i] = (i % KV >= KV - 32) ? unit(rng) * 1.e-6f : unit(rng);
        }
        for (int r = 0; r < rows; ++r) {
            ref.set(false, pos + r, key.data() + r * KV);
            ref.set(true, pos + r, val.data() + r * KV);
        }
        check(cudaMemcpyAsync(q, query.data(), 4 * rows * Q, cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(k, key.data(), 4 * rows * KV, cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(v, val.data(), 4 * rows * KV, cudaMemcpyHostToDevice, s));
        attention(q, k, v, cache, pos, y, s, rows, Offset, Stride, scratch, {}, Kv::Q8);
        check(cudaMemcpyAsync(result.data(), y, 4 * rows * Q, cudaMemcpyDeviceToHost, s));
        if (rows == 1) {
            check(cudaMemsetAsync(y, 0xff, Q * sizeof(float), s));
            attention(q, k, v, cache, pos, y, s, rows, Offset, Stride, scratch, {}, Kv::Q8, false, true);
            check(cudaMemcpyAsync(grouped.data(), y, Q * sizeof(float), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            if (pos < 256 || pos >= ShortContext) {
                if (std::memcmp(result.data(), grouped.data(), Q * sizeof(float))) return 1;
            }
            for (int j = 0; j < Q; ++j) {
                if (!(std::fabs(grouped[j] - result[j]) < 2.e-5f)) {
                    std::fprintf(stderr, "split mismatch at %d, channel %d\n", pos, j);
                    return 1;
                }
            }
        }
        if (rows >= 32 && pos + rows <= ShortContext) {
            check(cudaMemsetAsync(y, 0xff, 4 * rows * Q, s));
            attention(q, k, v, cache, pos, y, s, rows, Offset, Stride, scratch, {prefill, capacity}, Kv::Q8);
            check(cudaMemcpyAsync(grouped.data(), y, 4 * rows * Q, cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            if (std::memcmp(result.data(), grouped.data(), 4 * rows * Q)) {
                std::fprintf(stderr, "grouped mismatch at %d\n", pos);
                return 1;
            }
        }
        check(cudaMemcpyAsync(packed.data(), cache, 2 * words, cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        if (std::memcmp(packed.data(), ref.buffer.data(), 2 * words)) {
            auto raw = reinterpret_cast<signed char*>(packed.data());
            size_t i = 0;
            while (raw[i] == ref.codes[i]) ++i;
            std::fprintf(stderr, "cache mismatch at pos %d byte %zu, got %d expected %d\n",
                         pos, i, int(raw[i]), int(ref.codes[i]));
            return 1;
        }
        double error = 0;
        for (int r = 0; r < rows; ++r) {
            if (r && r != rows - 1 && r != rows / 2) continue;
            for (int h = 0; h < Q / Head; ++h) {
                if (pos > 1000 && h % 6 != r % 6) continue;
                int i = r * Q + h * Head;
                error = std::max(error, ref.error(query.data() + i, result.data() + i, h, pos + r));
            }
        }
        std::printf("position=%d rows=%d max_abs_error=%g\n", pos, rows, error);
        if (error > 1.e-5) return 1;
    }
}
