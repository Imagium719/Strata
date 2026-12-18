#include "rope.hpp"
#include <cassert>
#include <vector>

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
    cudaStreamDestroy(stream);
}
