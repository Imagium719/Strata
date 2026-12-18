#include "rope.hpp"
#include "dense.hpp"
#include "ops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include <cassert>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace mm2;

void check_fused(int rows, cudaStream_t stream) {
    namespace K = strata::kernels;
    std::mt19937 rng(27);
    std::uniform_real_distribution<float> dist(-2, 2);
    const int n = rows * (Q + KV);
    const size_t bytes = size_t(n) * sizeof(float);
    std::vector<float> data(n), out(n);
    std::vector<int> positions(n / Head);
    for (float& x : data) x = dist(rng);
    for (int i = 0; i < rows; ++i) {
        const int pos = rows == 1 ? 65535 : int(rng() % 65536);
        std::fill_n(positions.data() + i * Q / Head, Q / Head, pos);
        std::fill_n(positions.data() + (rows * Q + i * KV) / Head, KV / Head, pos);
    }
    int* pos;
    float *x, *ref, *w;
    assert(cudaMalloc(&pos, positions.size() * sizeof(int)) == cudaSuccess);
    assert(cudaMalloc(&x, bytes) == cudaSuccess);
    assert(cudaMalloc(&ref, bytes) == cudaSuccess);
    assert(cudaMalloc(&w, (Q+KV) * sizeof(float)) == cudaSuccess);
    assert(cudaMemcpyAsync(pos, positions.data(), positions.size()*sizeof(int),
                           cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(w, data.data(), (Q+KV)*sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(x, data.data(), bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(ref, x, bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
    auto compare = [&](int length) {
        size_t size = size_t(length)*sizeof(float);
        assert(cudaMemcpyAsync(data.data(), x, size, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        assert(cudaMemcpyAsync(out.data(), ref, size, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
        assert(std::memcmp(data.data(), out.data(), size) == 0);
    };
    K::RopeScaling rope;
    rope.freq_base = 5000000;
    float* k = ref + rows * Q;
    K::native_qsa_rms_norm_weighted(ref, w, ref, Q, rows, 1.e-6f, stream);
    K::native_qsa_rms_norm_weighted(k, w + Q, k, KV, rows, 1.e-6f, stream);
    rotate_heads(ref, rows * Q / Head, rope, pos, stream);
    rotate_heads(k, rows * KV / Head, rope, pos + rows * Q / Head, stream);
    rms_rotate(x, x + rows * Q, w, w + Q, pos, rows, stream);
    compare(n);
    const int offset = rows * Hidden;
    for (bool add : {false, true}) {
        if (add) residual(ref, ref + offset, stream, rows);
        K::native_qsa_rms_norm_weighted(ref, w, ref + offset, Hidden, rows, 1.e-6f, stream);
        rms_hidden(x, add ? x + offset : nullptr, w, x + offset, rows, stream);
        compare(2 * offset);
    }
    cudaFree(w);
    cudaFree(x);
    cudaFree(ref);
    cudaFree(pos);
}
} // namespace

int main() {
    using namespace mm2;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    cudaStream_t stream;
    assert(cudaStreamCreate(&stream) == cudaSuccess);
    constexpr int heads = 65536 * 2 + 16;
    std::vector<int> positions(heads);
    std::vector<float> data(heads * Head);
    for (int i = 0; i < heads; i++) positions[i] = i / (Q / Head) + 13;
    for (size_t i = 0; i < data.size(); i++) data[i] = (int(i % 569) - 240) / 91.f;
    int* pos;
    float *x, *ref;
    size_t bytes = data.size() * sizeof(float);
    assert(cudaMalloc(&pos, heads * sizeof(int)) == cudaSuccess);
    assert(cudaMalloc(&x, bytes) == cudaSuccess);
    assert(cudaMalloc(&ref, bytes) == cudaSuccess);
    assert(cudaMemcpyAsync(pos, positions.data(), heads * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(x, data.data(), bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    strata::kernels::RopeScaling rope;
    rope.freq_base = 5000000;
    for (int offset = 0; offset < heads; offset += 16384)
        strata::kernels::native_rope_apply(x + offset * Head, ref + offset * Head, std::min(16384, heads - offset),
                                           Head, 64, rope, pos + offset, stream);
    rotate_heads(x, heads, rope, pos, stream);
    std::vector<float> expected(data.size());
    assert(cudaMemcpyAsync(expected.data(), ref, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(data.data(), x, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);
    assert(data == expected);
    cudaFree(x);
    cudaFree(ref);
    cudaFree(pos);
    for (int n : {1, 3, 32, 1537, MaxBatch}) check_fused(n, stream);
    cudaStreamDestroy(stream);
}
