#include "kv_storage.hpp"
#include <cassert>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace mm2;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void exercise(Kv mode) {
    constexpr int Stride = 1073, Tokens = 293;
    const size_t size = kv_words(Stride, mode)*2;
    KvStorage a, b;
    check(cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking));
    check(cudaMalloc(&a.device, size));
    check(cudaMallocHost(&a.host, size));
    b.device = a.device;
    b.stream = a.stream;
    check(cudaMallocHost(&b.host, size));
    std::mt19937 rng(577);
    std::vector<unsigned char> bytes(size), zero(size), frozen(kv_words(Tokens, mode)*2), restored(frozen.size());
    for (auto& x : bytes) x = rng();
    std::memcpy(a.host, bytes.data(), size);
    std::memset(b.host, 0, size);
    a.fetch(mode, Stride, 21, Tokens);
    b.commit(mode, Stride, 21, Tokens);
    b.fetch(mode, Stride, 0, Stride);
    copy_kv_rows(mode, restored.data(), Tokens, 0, b.device, Stride, 21, Tokens, cudaMemcpyDeviceToHost, b.stream);
    check(cudaStreamSynchronize(b.stream));
    copy_kv_rows(mode, frozen.data(), Tokens, 0, bytes.data(), Stride, 21, Tokens, cudaMemcpyHostToHost, nullptr);
    assert(restored == frozen);
    copy_kv_rows(mode, zero.data(), Stride, 21, frozen.data(), Tokens, 0, Tokens, cudaMemcpyHostToHost, nullptr);
    assert(!std::memcmp(zero.data(), b.host, size));
    // Stitch complementary segments back to the original with no dropped
    // bytes and no overlap, including the scale arrays and sparse K writes.
    for (auto [start, n] : {std::pair{0,21}, {21+Tokens,Stride-21-Tokens}}) {
        copy_kv_rows(mode, zero.data(), Stride, start, a.host, Stride, start, n, cudaMemcpyHostToHost, nullptr);
    }
    assert(bytes == zero);
    bool rejected = false;
    try {
        copy_kv_rows(mode, b.host, Stride, 1, a.host, Stride, 0, Stride, cudaMemcpyHostToHost, nullptr);
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    check(cudaFreeHost(a.host));
    check(cudaFreeHost(b.host));
    check(cudaFree(a.device));
    check(cudaStreamDestroy(a.stream));
}
} // namespace

int main() {
    assert(KvPlacement::plan(31,8192,0).slots == 31);
    assert(KvPlacement::plan(31,8192,8192).streamed == 0);
    auto p = KvPlacement::plan(31,8192,4096);
    assert(p.slots == 15 && p.streamed == 17);
    assert(KvPlacement::plan(1,8192,1).streamed == 0);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    for (auto mode : {Kv::Q8, Kv::F16, Kv::Q4, Kv::K8V4}) exercise(mode);
}
