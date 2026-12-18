// Compare causal CUDA attention with a double-precision CPU reference.
// Run this separately from the full model. No checkpoint is needed.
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
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
template <class T> T* allocate(int size) {
    T* ptr;
    check(cudaMalloc(&ptr, size * sizeof(T)));
    return ptr;
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    using namespace mm2;
    constexpr int Batch = 256, TestContext = ChatLimit;
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    std::mt19937 rng(27);
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    std::vector<float> query(Batch * Q), key(Batch * KV), value(Batch * KV), result(Batch * Q);
    std::vector<half> kv(TestContext * 2 * KV);
    for (auto& a : kv)
        a = __float2half(unit(rng));
    auto q = allocate<float>(Batch * Q), k = allocate<float>(Batch * KV), v = allocate<float>(Batch * KV);
    auto y = allocate<float>(Batch * Q);
    auto scratch = allocate<float>(AttentionScratch);
    constexpr int prefill_capacity = Batch * Top * Hidden;
    auto prefill = allocate<float>(prefill_capacity);
    std::vector<float> grouped(Batch * Q);
    // First use the standard layout, then place the same sequence inside a larger pool.
    constexpr int Pool = TestContext + ShortContext;
    auto cache = allocate<half>(Pool * 2 * KV);
    for (int start : {0, 5709}) {
        int stride = start ? Pool : TestContext;
        std::vector<half> packed(stride * 2 * KV);
        for (int t = 0; t < TestContext; ++t)
            for (int i = 0; i < KV; ++i) {
                packed[i * stride + start + t] = kv[t * 2 * KV + i];
                packed[(stride + start + t) * KV + i] = kv[t * 2 * KV + KV + i];
            }
        check(cudaMemcpyAsync(cache, packed.data(), packed.size() * sizeof(half), cudaMemcpyHostToDevice, s));
        for (auto [pos, rows] : {std::pair{0, 1},
                                 {1, 1},
                                 {16, 1},
                                 {254, 1},
                                 {255, 1},
                                 {256, 1},
                                 {511, 1},
                                 {512, 1},
                                 {1024, 1},
                                 {6059, 1},
                                 {Context - 1, 1},
                                 {0, Batch},
                                 {251, 17},
                                 {997, 32},
                                 {1732, 233},
                                 {Context - Batch, Batch},
                                 {ShortContext - Batch, Batch},
                                 {Context - 3, 3},
                                 {ShortContext - 1, 1},
                                 {ShortContext - 3, 3},
                                 {ShortContext, 1},
                                 {ShortContext - 1, 3},
                                 {ShortContext + 7, Batch},
                                 {32768 - 3, 17},
                                 {TestContext - 1, 1},
                                 {TestContext - 3, 3}}) {
            for (int i = 0; i < Q * rows; i++)
                query[i] = unit(rng);
            for (int i = 0; i < KV * rows; ++i) {
                key[i] = unit(rng);
                value[i] = unit(rng);
                int dst = (pos + i / KV) * 2 * KV + i % KV;
                kv[dst] = __float2half(key[i]);
                kv[dst + KV] = __float2half(value[i]);
            }
            check(cudaMemcpyAsync(q, query.data(), rows * Q * sizeof(float), cudaMemcpyHostToDevice, s));
            check(cudaMemcpyAsync(k, key.data(), rows * KV * sizeof(float), cudaMemcpyHostToDevice, s));
            check(cudaMemcpyAsync(v, value.data(), rows * KV * sizeof(float), cudaMemcpyHostToDevice, s));
            attention(q, k, v, cache, pos, y, s, rows, start, stride, scratch);
            check(cudaMemcpyAsync(result.data(), y, rows * Q * sizeof(float), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            if (rows == 1) {
                check(cudaMemsetAsync(y, 0xff, Q * sizeof(float), s));
                attention(q, k, v, cache, pos, y, s, rows, start, stride, scratch, {}, Kv::F16, false, true);
                check(cudaMemcpyAsync(grouped.data(), y, Q * sizeof(float), cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                if (pos < 512 || pos >= ShortContext) {
                    if (std::memcmp(result.data(), grouped.data(), Q * sizeof(float))) return 1;
                }
                for (int j = 0; j < Q; ++j) {
                    if (!(std::fabs(grouped[j] - result[j]) < 2.e-5f)) {
                        std::fprintf(stderr, "split mismatch at %d, channel %d\n", pos, j);
                        return 1;
                    }
                }
            }
            if (rows >= 32) {
                check(cudaMemsetAsync(y, 0xff, rows * Q * sizeof(float), s));
                attention(q, k, v, cache, pos, y, s, rows, start, stride, scratch, {prefill, prefill_capacity});
                check(cudaMemcpyAsync(grouped.data(), y, rows * Q * sizeof(float), cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                if (std::memcmp(result.data(), grouped.data(), rows * Q * sizeof(float))) {
                    std::fprintf(stderr, "grouped attention mismatch at base=%d pos=%d rows=%d\n", start, pos, rows);
                    return 1;
                }
            }
            double maximum_error = 0;
            for (int r = 0; r < rows; ++r) {
                // Bound CPU work for long batches. Include both ends and an interior row.
                if (pos + rows > 1024 && rows > 3 && r != 0 && r != rows/2 && r != rows-1) continue;
                for (int h = 0; h < Q / Head; ++h) {
                    if (pos + rows > ShortContext && rows > 1 && h % 6 != r % 6) continue;
                    double total = 0, reference[Head] = {};
                    const int base = r * Q + h * Head;
                    for (int t = 0; t <= pos + r; ++t) {
                        const half* row = kv.data() + t * 2 * KV + (h / (Q / KV)) * Head;
                        double score = 0;
                        for (int i = 0; i < Head; ++i)
                            score += double(query[base + i]) * __half2float(row[i]);
                        double weight = std::exp(score / std::sqrt(double(Head)));
                        total += weight;
                        for (int i = 0; i < Head; ++i)
                            reference[i] += weight * __half2float(row[KV + i]);
                    }
                    for (int i = 0; i < Head; ++i) {
                        double error = std::abs(result[base + i] - reference[i] / total);
                        if (!std::isfinite(error)) return 1;
                        maximum_error = std::max(maximum_error, error);
                    }
                }
            }
            std::printf("base=%d position=%d rows=%d max_abs_error=%g\n", start, pos, rows, maximum_error);
            if (maximum_error > 1.e-5) return 1;
        }
    }
}
