// Compare complete expert outputs, including partially filled tiles, duplicate
// input rows, a permutation of destinations and unused guard rows.
#include "expert_mma.hpp"
#include "ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace mm2;
namespace K = strata::kernels;
using Byte = unsigned char;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { check(cudaMalloc(&p, count*sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        check(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(p); }
};

void fixture(int gu, int down, int width, int n, int count, int repeat, int columns) {
    const auto layout = K::native_expert_layout(gu, down, Hidden, width);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::mt19937 rng(73+width+gu);
    std::vector<float> x(137*Hidden);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-.9f,.9f)(rng);
    std::fill_n(x.data(), Hidden, 0.f);
    Device<float> in(x);
    Device<Byte> q(x.size()/32*36);
    check(cudaStreamSynchronize(nullptr));
    K::quantize_q8_1_rows(in.p, x.size()/Hidden, Hidden, q.p, stream);

    std::vector<int> start{0}, tokens, dest;
    std::vector<Byte> bytes(layout.bytes);
    std::vector<unsigned long long> pointers;
    Device<Byte> stored(n*layout.bytes);
    for (Byte& b : bytes) b = Byte(rng());
    for (size_t off = 0; off < layout.bytes;) {
        int type = off < layout.down_off ? gu : down;
        if (type == 14) {
            bytes[off+209] = 0x02;
        } else {
            bytes[off+1] = type < 16 ? 0x14 : 0x09;
            if (type < 16) bytes[off+3] = 0x15;
        }
        off += type == 16 ? 66 : type == 18 ? 98 : type == 22 ? 82 :
               type == 12 ? 144 : type == 13 ? 176 : 210;
    }
    for (int g = 0; g < n; ++g) {
        auto* base = stored.p+g*layout.bytes;
        pointers.push_back(reinterpret_cast<unsigned long long>(base));
        // Differentiate addresses without introducing invalid scale words.
        bytes[0] = Byte(g);
        check(cudaMemcpy(base, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        start.push_back(start.back()+(count ? count : (g*3)%8+1+columns-8));
    }
    const int entries = start.back();
    for (int i = 0; i < entries; ++i) {
        tokens.push_back((i*389)%137);
        dest.push_back(i+1);
    }
    std::shuffle(dest.begin(), dest.end(), rng);
    Device<int> off(start), src(tokens), dst(dest), groups(std::vector<int>{n});
    Device<unsigned long long> ptr(pointers);
    const size_t capacity = K::native_expert_scratch_bytes(entries, Ffn);
    Device<Byte> scratch(capacity);
    const size_t cells = size_t(entries+2)*Hidden;
    Device<float> out(cells);
    std::vector<float> reference(cells), result(cells);
    check(cudaStreamSynchronize(nullptr));
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    auto run = [&](bool mma) {
        if (mma) {
            if (!expert_mma(layout, ptr.p, off.p, dst.p, src.p, n, entries, q.p, scratch.p, capacity,
                            out.p, stream, columns))
                throw std::runtime_error("expected a supported MMA case");
        } else {
            K::native_expert_grouped(layout, ptr.p, off.p, groups.p, dst.p, src.p, n, entries,
                                     q.p, scratch.p, out.p, stream);
        }
    };
    auto verify = [&](bool mma, std::vector<float>& data) {
        check(cudaMemsetAsync(out.p, 0, cells*sizeof(float), stream));
        run(mma);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(data.data(), out.p, cells*sizeof(float), cudaMemcpyDeviceToHost));
    };
    auto time = [&](bool mma) {
        check(cudaEventRecord(a, stream));
        for (int i = 0; i < repeat; ++i) run(mma);
        check(cudaEventRecord(b, stream));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms, a, b));
        return ms/repeat;
    };
    verify(false, reference);
    verify(true, result);
    double energy = 0, error = 0, peak = 0, worst = 0;
    for (size_t i = 0; i < cells; ++i) {
        double ref = reference[i], got = result[i], gap = std::abs(ref-got);
        if (!std::isfinite(ref) || !std::isfinite(got)) throw std::runtime_error("nonfinite MMA result");
        if ((i < Hidden || i >= cells-Hidden) && (ref != 0 || got != 0))
            throw std::runtime_error("destination guard overwritten");
        energy += ref*ref;
        error += gap*gap;
        peak = std::max(peak, std::abs(ref));
        worst = std::max(worst, gap);
    }
    const double rms = std::sqrt(error/energy);
    const float base = time(false), fast = time(true);
    std::printf("%d,%d,%d,%d,%d,%.9g,%.9g,%.5f,%.5f,%.5f\n",
                gu, down, width, n, entries, rms, worst/peak, base, fast, base/fast);
    std::fflush(stdout);
    if (!(energy > 0 && rms < .003 && worst/peak < .01))
        throw std::runtime_error("MMA output error");
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaStreamDestroy(stream));
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    const int n = argc >= 2 ? std::atoi(argv[1]) : 16;
    const int repeats = argc >= 3 ? std::atoi(argv[2]) : 3;
    const int columns = argc >= 4 ? std::atoi(argv[3]) : 8;
    if (n < 8 || n > 256 || n%8 || repeats < 1 ||
        (columns != 8 && columns != 16 && columns != 32 && columns != 64)) return 2;
    std::puts("gu,down,width,groups,entries,rms_relative,max_relative,reference_ms,mma_ms,speedup");
    for (int gu : {16, 18, 12, 22}) {
        for (int down : {16, 18, 13, 14, 22}) {
            if (!supports_expert_mma(gu, down)) continue;
            for (int width : {256, 768, 1024, 1536}) {
                if ((gu != down || gu == 22) && width != 1536) continue;
                for (int count : {0, columns}) fixture(gu, down, width, n, count, repeats, columns);
            }
        }
    }
}
