#include "expert_offsets.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace mm2;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template <class T> T* copy(const std::vector<T>& data) {
    T* out;
    check(cudaMalloc(&out, data.size() * sizeof(T)));
    check(cudaMemcpy(out, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return out;
}

void run(int rows, bool zero) {
    std::mt19937 gen(rows);
    std::vector<float> x(rows * Hidden + 1, 81), y(rows * Hidden), g(rows * Top);
    std::vector<half> offsets(OffsetElements);
    std::vector<int> ids(rows * Top);
    auto draw = [&] { return (int(gen() % 2001) - 1000) * 0.001f; };
    for (auto& v : offsets) v = __float2half(zero ? 0.f : draw());
    for (auto& v : y) v = draw();
    for (auto& v : x) v = draw();
    for (int k = 0; k < rows * Top; ++k) {
        ids[k] = (k * 19 + 255) % Experts;
        g[k] = (k % Top + 1) / 36.f;
    }
    float* out = copy(x);
    auto dy = copy(y);
    auto dids = copy(ids);
    auto dg = copy(g);
    auto doffsets = copy(offsets);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    check(cudaStreamSynchronize(nullptr));
    offset_residual(out, dy, dids, dg, doffsets, s, rows);
    check(cudaStreamSynchronize(s));
    check(cudaStreamDestroy(s));
    std::vector<float> actual(x.size());
    check(cudaMemcpy(actual.data(), out, x.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (actual.back() != x.back()) throw std::runtime_error("changed guard");
    for (int i = 0; i < rows * Hidden; ++i) {
        double expected = 0;
        for (int j = 0; j < Top; ++j) {
            const int k = (i / Hidden) * Top + j;
            expected += double(g[k]) * __half2float(offsets[ids[k] * Hidden + i % Hidden]);
        }
        if (!(std::abs(expected + x[i] + y[i] - actual[i]) < 5.e-7) ||
            (zero && actual[i] != x[i] + y[i])) {
            std::fprintf(stderr, "rows=%d zero=%d index=%d correction=%.9g x=%.9g y=%.9g got=%.9g\n",
                         rows, int(zero), i, expected, x[i], y[i], actual[i]);
            throw std::runtime_error("weighted residual mismatch");
        }
    }
    check(cudaFree(doffsets));
    check(cudaFree(dg));
    check(cudaFree(dids));
    check(cudaFree(dy));
    check(cudaFree(out));
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 3) {
        auto data = mm2::load_offsets(argv[1], argv[2]);
        std::printf("verified %zu expert offsets\n", data.size());
        return 0;
    }
    for (int rows : {1, 3, 256, mm2::MaxBatch})
        for (bool zero : {false, true}) run(rows, zero);
    std::puts("expert offsets passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
