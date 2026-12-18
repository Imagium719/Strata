// Compare the optional tensor-core prefill with the FP32 path on identical caches.
// Timings are per layer and chunk. They exclude allocation and host transfers.
#include "ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

namespace {
using namespace mm2;
constexpr int Batch = 256, Base = 37, Stride = ChatLimit + Base;
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T> T* allocate(size_t n) {
    T* out;
    check(cudaMalloc(&out, n * sizeof(T)));
    return out;
}

double run(bool kv8, int repeats) {
    std::mt19937 rng(1780);
    std::normal_distribution<float> normal;
    std::vector<float> q(Batch * Q), k(Batch * KV), v(Batch * KV), gold(Batch * Q), trial(Batch * Q);
    std::vector<half> hist(kv_words(Stride, kv8 ? Kv::Q8 : Kv::F16));
    if (kv8) {
        auto bytes = reinterpret_cast<signed char*>(hist.data());
        for (int i = 0; i < Stride * KV * 2; ++i) bytes[i] = short(std::clamp(normal(rng) * 34.f, -127.f, 127.f));
        std::fill(hist.begin() + Stride * KV, hist.end(), __float2half(1.f / 34.f));
    } else {
        for (auto& x : hist) x = __float2half(normal(rng));
    }
    auto cache = allocate<half>(hist.size());
    auto query = allocate<float>(q.size()), key = allocate<float>(k.size()), value = allocate<float>(v.size());
    auto result = allocate<float>(gold.size()), scratch = allocate<float>(AttentionScratch);
    constexpr int Capacity = Batch * Top * Hidden;
    auto workspace = allocate<float>(Capacity);
    check(cudaMemcpy(cache, hist.data(), sizeof(half) * hist.size(), cudaMemcpyHostToDevice));
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    double worst = 0;
    for (auto [pos, rows] : {std::pair{0, 16}, {1, 17}, {11, 31}, {16, 64}, {0, 256}, {768, 256}, {1792, 256},
                             {3840, 256}, {7936, 256}, {8119, 117}, {16128, 256}, {32512, 256}, {65473, 63}}) {
        for (auto& x : q) x = normal(rng) * (rows % 2 ? 2.5f : 1.f);
        for (auto& x : k) x = normal(rng);
        for (auto& x : v) x = normal(rng);
        check(cudaMemcpyAsync(query, q.data(), q.size() * 4, cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(key, k.data(), k.size() * 4, cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(value, v.data(), v.size() * 4, cudaMemcpyHostToDevice, s));
        auto measure = [&](bool tc, std::vector<float>& y) {
            auto dispatch = [&] {
                attention(query, key, value, cache, pos, result, s, rows, Base, Stride, scratch, {workspace, Capacity},
                          kv8 ? Kv::Q8 : Kv::F16, tc);
            };
            check(cudaMemsetAsync(result, 0xff, y.size() * sizeof(float), s));
            dispatch();
            check(cudaEventRecord(a, s));
            for (int n = 0; n < repeats; ++n) dispatch();
            check(cudaEventRecord(b, s));
            check(cudaMemcpyAsync(y.data(), result, y.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            float ms;
            check(cudaEventElapsedTime(&ms, a, b));
            return ms / repeats;
        };
        float ref = measure(false, gold), fast = measure(true, trial);
        double sq = 0, denom = 0, peak = 0;
        for (int j = 0; j < rows * Q; ++j) {
            double diff = double(gold[j]) - trial[j];
            if (!std::isfinite(diff)) std::exit(1);
            sq += diff * diff;
            denom += double(gold[j]) * gold[j];
            peak = std::max(peak, std::abs(diff));
        }
        const double rel = std::sqrt(sq / denom);
        worst = std::max(worst, rel);
        std::printf("%d,%d,%d,%g,%g,%g,%g,%g\n", kv8, pos, rows, ref, fast, ref / fast, rel, peak);
        std::fflush(stdout);
    }
    check(cudaStreamDestroy(s));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    for (auto p : {query, key, value, result, scratch, workspace}) check(cudaFree(p));
    check(cudaFree(cache));
    return worst;
}
} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    std::printf("kv8,pos,rows,reference_ms,tensor_ms,speedup,relative_rms,maximum\n");
    int n = argc == 2 ? std::max(1, std::atoi(argv[1])) : 1;
    auto normal = run(false, n), packed = run(true, n);
    return std::max(normal, packed) < 0.003 ? 0 : 1;
}
