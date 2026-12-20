#include "environment.hpp"
#include "helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace mm2;
namespace K = strata::kernels;
namespace {
using Byte = uint8_t;
constexpr int Rows = 16, N = 8;
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void expect(bool result) {
    if (!result) throw std::runtime_error("helper test failed");
}
template<class T> T* alloc(size_t count) {
    T* p;
    check(cudaMalloc(&p, count*sizeof(T)));
    return p;
}
void test(bool fallback, bool reduce) {
    if (fallback) mm2::set_env("STRATA_PEER_NO_P2P", "1");
    std::mt19937 rng(520);
    const auto a = K::native_expert_layout(12, 14, Hidden, 512);
    const auto b = K::native_expert_layout(12, 13, Hidden, 1024);
    const size_t biggest = std::max(a.bytes, b.bytes);
    HelperConfig config;
    if (reduce) {
        config.slots[1] = -1;
        config.reduce = true;
    } else {
        config.peer = 1;
        if (fallback) config.prefill_rows = 3;
    }
    expect(config.configure(2) == 1);
    Helpers pool(config, 1, 2, Rows, biggest, false, MM2_BUILD_ARCH);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BatchMoe::Locations all[2]{}, local[2]{}, empty{};
    for (int id = 0; id < 2*N; ++id)
        if (id % 3) expect(pool.claim(0,id,id < N ? a.bytes : b.bytes));
    pool.open();
    Byte* resident = alloc<Byte>(2*N*biggest);
    std::vector<Byte> blob(biggest);
    for (int id = 0; id < 2*N; ++id) {
        const auto& layout = id < N ? a : b;
        for (auto& x : blob) x = Byte(rng());
        for (size_t i = 0; i < layout.bytes;) {
            const int size = i < layout.down_off ? 144 : id < N ? 210 : 176;
            if (size == 210) blob[i+209] = 0x04;
            else { blob[i+1] = 0x05; blob[i+3] = 0x11; }
            i += size;
        }
        auto* dst = resident+id*biggest;
        check(cudaMemcpy(dst, blob.data(), layout.bytes, cudaMemcpyHostToDevice));
        all[id/N][id%N] = dst;
        if (!pool.owners(0)[id]) local[id/N][id%N] = dst;
        else {
            pool.upload(0,id,0,blob.data(),layout.down_off);
            pool.upload(0,id,layout.down_off,blob.data()+layout.down_off,layout.bytes-layout.down_off);
        }
    }
    BatchMoe::Range baseline[] = {{a,all[0],empty,N}, {b,all[1],empty,N}};
    BatchMoe::Range split[] = {{a,local[0],empty,N}, {b,local[1],empty,N}};
    std::vector<float> values(Rows*Hidden), weights(Rows*Top), reference(Rows*Hidden), result(Rows*Hidden);
    std::uniform_real_distribution<float> unit(-1,1);
    for (auto& v : values) v = unit(rng);
    for (auto& v : weights) v = (1+unit(rng))/Top;
    float *x = alloc<float>(values.size()), *w = alloc<float>(weights.size()), *out = alloc<float>(values.size());
    check(cudaMemcpy(x, values.data(), values.size()*sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(w, weights.data(), weights.size()*sizeof(float), cudaMemcpyHostToDevice));
    auto* staging = alloc<Byte>(Top*biggest);
    BatchMoe moe;
    moe.init(Rows,staging,biggest);
    for (int rows : {1, 4, 16, 1}) {
        int ids[Top*Rows];
        for (int i = 0; i < Top*rows; ++i) ids[i] = (i*3 + i/Top + 1) % (2*N);
        moe.run_groups(baseline,x,ids,w,out,rows,stream);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(reference.data(),out,rows*Hidden*sizeof(float),cudaMemcpyDeviceToHost));
        BatchMoe::Partition part;
        pool.begin(part,0,0,split,x,w,ids,rows,rows>1);
        auto stats = moe.run_groups(split,x,ids,w,out,rows,stream,nullptr,&part);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(result.data(),out,rows*Hidden*sizeof(float),cudaMemcpyDeviceToHost));
        if (rows == 1) expect(stats.peer > 0);
        if (fallback && rows > 1) expect(stats.peer <= 3 && stats.uploads);
        double norm = 0, diff = 0;
        for (int i = 0; i < rows*Hidden; ++i) {
            const double delta = result[i]-reference[i];
            diff += delta*delta;
            norm += double(reference[i])*reference[i];
        }
        expect(norm > 0 && std::isfinite(norm) && (reduce && rows == 1 ? diff <= norm*1e-10 : diff == 0));
    }
    Byte *in, *prev;
    check(cudaMallocHost(&in,a.bytes));
    check(cudaMallocHost(&prev,a.bytes));
    check(cudaMemcpy(in,all[0][0],a.bytes,cudaMemcpyDeviceToHost));
    pool.swap(0,1,0,prev,in,a.bytes);
    check(cudaMemcpy(blob.data(),all[0][1],a.bytes,cudaMemcpyDeviceToHost));
    expect(!std::memcmp(prev,blob.data(),a.bytes) && pool.owners(0)[0] && !pool.owners(0)[1]);
    check(cudaFreeHost(prev));
    check(cudaFreeHost(in));
    check(cudaFree(staging));
    check(cudaFree(out));
    check(cudaFree(w));
    check(cudaFree(x));
    check(cudaFree(resident));
    check(cudaStreamDestroy(stream));
}
} // namespace

int main() {
    int visible = 0;
    if (cudaGetDeviceCount(&visible) != cudaSuccess || visible < 2) return 77;
    for (int d = 0; d < 2; ++d) {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,d));
        if (prop.major*10 + prop.minor != MM2_BUILD_ARCH) return 77;
    }
    test(false, false);
    test(false, true);
    test(true, false);
    std::cout << "Helper cache, compact rows, partial sums, RAM fallback and swaps passed\n";
}
