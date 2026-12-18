// Compare the MiniMax single-group selector with Strata's reference ALF-LB
// implementation. Both must return the same ordered IDs and normalized weights.
#include "ling32_kernels.hpp"
#include "shape.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

int main() {
    using namespace mm2;
    namespace L = strata::ling32::gpu;
    int n;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    cudaStream_t stream;
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    float *logits, *bias, *weights;
    int* ids;
    assert(cudaMalloc(&logits, Experts * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&bias, Experts * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&weights, Top * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&ids, Top * sizeof(int)) == cudaSuccess);

    std::mt19937 rng(5722);
    std::array<float, Experts> x{}, b{};
    std::array<float, Top> w[2];
    std::array<int, Top> picks[2];
    for (int t = 0; t < 128; ++t) {
        if (t) for (int i = 0; i < Experts; ++i) {
            x[i] = float(int(rng()%51)-25) / 3;
            b[i] = float(int(rng()%17)-8) / 50;
            if (t % 5 == 0 && i >= Top) b[i] = -std::numeric_limits<float>::infinity();
        }
        if (t == 1) x[32] = std::numeric_limits<float>::quiet_NaN();
        assert(cudaMemcpyAsync(logits, x.data(), sizeof(x), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        assert(cudaMemcpyAsync(bias, b.data(), sizeof(b), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        for (int j = 0; j < 2; ++j) {
            L::g_alflb_ref = 1-j;
            L::alflb_route(logits, nullptr, bias, Experts, 1, 1, Top, 1.f, true, ids, weights, 1, stream);
            assert(cudaMemcpyAsync(picks[j].data(), ids, sizeof(picks[j]), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
            assert(cudaMemcpyAsync(w[j].data(), weights, sizeof(w[j]), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
            assert(cudaStreamSynchronize(stream) == cudaSuccess);
        }
        assert(picks[0] == picks[1]);
        assert(!std::memcmp(w[0].data(), w[1].data(), sizeof(w[0])));
        for (int i = 0; i < Top; ++i) {
            assert(std::isfinite(w[1][i]));
            if (!t) assert(picks[1][i] == i);
        }
    }
    assert(cudaStreamDestroy(stream) == cudaSuccess);
    assert(cudaFree(logits) == cudaSuccess);
    assert(cudaFree(bias) == cudaSuccess);
    assert(cudaFree(weights) == cudaSuccess);
    assert(cudaFree(ids) == cudaSuccess);
}
