// No model files. Exercise repeated graph launches against the ordinary
// single-token paths, including cache replacement and changes in causal length.
#include "decode_graph.hpp"
#include "cpu_experts.hpp"
#include "strata/core/graph.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#ifdef _WIN32
#include "../kernels/cpu/pool_affinity_win.hpp"
#else
#include <sched.h>
#endif
#include <stdexcept>
#include <vector>

namespace {
using namespace mm2;
using Byte = unsigned char;
namespace K = strata::kernels;

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void test_host_placement(const CpuExperts* cpu) {
#ifdef _WIN32
    // Strata pins the calling thread with CPU Sets so it can restore the
    // original selection even when it spans multiple processor groups.
    namespace detail = strata::kernels::cpu::detail;
    std::vector<ULONG> before, during, after;
    assert(detail::get_thread_cpu_sets(before));
    {
        CpuExperts::DecodeHost host(cpu);
        assert(detail::get_thread_cpu_sets(during));
        if (cpu && cpu->host_core() >= 0) {
            ULONG id;
            assert(detail::cpu_set_for_core(cpu->host_core(), id));
            assert(during == std::vector<ULONG>{id});
        } else {
            assert(during == before);
        }
    }
    assert(detail::get_thread_cpu_sets(after));
    assert(after == before);
#else
    cpu_set_t before{}, during{}, after{};
    if (sched_getaffinity(0, sizeof(before), &before)) return;
    {
        CpuExperts::DecodeHost host(cpu);
        assert(!sched_getaffinity(0, sizeof(during), &during));
        if (cpu && cpu->host_core() >= 0) {
            assert(CPU_COUNT(&during) == 1 && CPU_ISSET(cpu->host_core(), &during));
        } else {
            assert(CPU_EQUAL(&before, &during));
        }
    }
    assert(!sched_getaffinity(0, sizeof(after), &after));
    assert(CPU_EQUAL(&after, &before));
#endif
}

template <class T> T* alloc(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

void test_attention(cudaStream_t stream, Kv mode, bool split, int stride = ChatLimit) {
    const int limit = short_decode_limit(mode, split);
    const auto words = kv_words(stride, mode);
    auto ref = alloc<half>(words), got = alloc<half>(words);
    check(cudaMemset(ref, 0x19, words * sizeof(half)));
    check(cudaMemset(got, 0x19, words * sizeof(half)));
    auto x = alloc<float>(Q+2*KV), a = alloc<float>(Q), b = alloc<float>(Q);
    auto scratch = alloc<float>(AttentionScratch), rotated = alloc<float>(Q);
    auto pos = alloc<int>(1);
    std::mt19937 rng(972);
    std::vector<float> input(Q+2*KV), left(Q), right(Q);
    strata::core::CapturedGraph graphs[2];
    std::string error;
    // Non-monotone positions also exercise a shorter conversation after a long one.
    for (int i : {0, 127, limit-1, limit, limit+1, 639, 640, 8191, 8192, stride-1, 1896, 11}) {
        if (i >= stride) continue;
        for (auto& value : input) value = std::uniform_real_distribution<float>(-1, 1)(rng);
        check(cudaMemcpy(x, input.data(), input.size()*sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(pos, &i, sizeof(i), cudaMemcpyHostToDevice));
        attention(x, x+Q, x+Q+KV, ref, i, a, stream, 1, 0, stride, scratch, {}, mode, false, split, rotated);
        auto& graph = graphs[i >= limit];
        if (!graph.valid()) {
            if (!graph.begin(stream, error)) throw std::runtime_error(error);
            decode_attention(x, x+Q, x+Q+KV, got, pos, b, stream, stride, scratch, mode, limit, i >= limit, rotated);
            if (!graph.end(stream, error)) throw std::runtime_error(error);
        }
        if (!graph.launch(stream, error)) throw std::runtime_error(error);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(left.data(), a, Q*sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(right.data(), b, Q*sizeof(float), cudaMemcpyDeviceToHost));
        assert(std::all_of(left.begin(), left.end(), [](float v){ return std::isfinite(v); }));
        assert(!std::memcmp(left.data(), right.data(), Q*sizeof(float)));
    }
    // Check the whole KV cache in small chunks, including the untouched guard rows.
    std::vector<half> u(1 << 19), v(u.size());
    for (size_t start = 0; start < words; start += u.size()) {
        size_t bytes = std::min(u.size(), words-start) * sizeof(half);
        check(cudaMemcpy(u.data(), ref+start, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(v.data(), got+start, bytes, cudaMemcpyDeviceToHost));
        assert(!std::memcmp(u.data(), v.data(), bytes));
    }
    for (void* p : std::vector<void*>{ref, got, x, a, b, scratch, pos, rotated}) check(cudaFree(p));
    std::printf("decode attention kv=%s split=%d passed\n", kv_name(mode), split);
}

void test_experts(cudaStream_t stream, int pct, int gate = 16, int down = 16, int width = 256) {
    constexpr int N = 16;
    const auto narrow = K::native_expert_layout(gate, down, Hidden, width);
    const auto wide = K::native_expert_layout(18, 18, Hidden, Ffn);
    const auto slot = std::max(narrow.bytes, wide.bytes);
    const size_t bytes = N * (narrow.bytes + wide.bytes);
    Byte* pinned;
    check(cudaMallocHost(&pinned, bytes));
    auto resident = alloc<Byte>(bytes);
    std::mt19937 rng(83);
    for (size_t i = 0; i < bytes; ++i) pinned[i] = Byte(rng());
    BatchMoe::Locations host[2]{}, device[2]{};
    const BatchMoe::Range ranges[] = {{narrow, device[0], host[0], N}, {wide, device[1], host[1], N}};
    std::unique_ptr<CpuExperts> cpu;
    if (pct) cpu = std::make_unique<CpuExperts>(3, wide.bytes, pct);
    test_host_placement(cpu.get());
    for (int g : {0, 1}) {
        const auto& l = ranges[g].layout;
        if (cpu) cpu->prepare(l);
        for (int i = 0; i < N; ++i) {
            auto p = pinned + (g ? N*narrow.bytes : 0) + i*l.bytes;
            for (size_t j = 0; j < l.bytes;) {
                // Set the high byte of each synthetic half scale to a finite value.
                switch (j < l.down_off ? l.gu_type : l.d_type) {
                    case 12: p[j+1] = p[j+3] = 0x05; j += 144; break;
                    case 13: p[j+1] = p[j+3] = 0x05; j += 176; break;
                    case 14: p[j+209] = 0x05; j += 210; break;
                    case 16: p[j+1] = 0x09; j += 66; break;
                    case 18: p[j+1] = 0x09; j += 98; break;
                    case 19: p[j+1] = 0x09; j += 50; break;
                    default: throw std::logic_error("missing test block size");
                }
            }
            host[g][i] = p;
        }
    }
    check(cudaMemcpy(resident, pinned, bytes, cudaMemcpyHostToDevice));
    auto x = alloc<float>(Hidden), weights = alloc<float>(Top);
    auto ids = alloc<int>(Top), routes = alloc<int>(Top);
    auto indices = alloc<int>(Top+1), tokens = alloc<int>(Top);
    auto parts = alloc<float>(Top*Hidden), out = alloc<float>(Hidden);
    auto staging = alloc<Byte>(Top*slot), quant = alloc<Byte>(Hidden/32*36);
    auto scratch = alloc<Byte>(K::native_expert_scratch_bytes(Top, Ffn));
    int order[Top+1];
    std::iota(order, order+Top+1, 0);
    check(cudaMemcpy(indices, order, sizeof(order), cudaMemcpyHostToDevice));
    check(cudaMemset(tokens, 0, Top*sizeof(int)));
    int captures = 0, fixed_captures = 0, finishes = 0;
    {
        DecodeGraph graph;
        std::array<float, Top> gates{};
        const bool mass = !cpu && gate == 16 && down == 16;
        graph.init({ids, indices, tokens, x, weights, parts, out, staging, quant, scratch, slot,
                    mass ? gates.data() : nullptr});
        BatchMoe ordinary;
        ordinary.init(1, staging, slot);
        std::array<float, Hidden> input, a, b;
        std::array<float, Top> w;
        std::array<int, Top> chosen, actual;
        for (int iteration = 0; iteration < 36; ++iteration) {
            const bool fixed = iteration >= 18;
            // First exercise changing placements, then pin every expert. A single
            // nonempty group, and changing mixes in shuffled router order.
            for (int g : {0, 1})
                for (int j = 0; j < N; ++j)
                    device[g][j] = (fixed || (j+iteration)%N < Top) ? resident+(host[g][j]-pinned) : nullptr;
            if (iteration == 0) {
                // The tail of one token can be the next token's first choice.
                int picks[2*Top] = {0,1,2,3,4,5,9,10, 9,2,3,4,5,6,7,N+9};
                auto tail = BatchMoe::tail_misses(ranges, picks, 2, 6);
                assert(tail.count() == 2 && tail[10] && tail[N+9]);
                assert(!BatchMoe::tail_misses(ranges, picks, 2, Top).any());
                bool refused = false;
                try {
                    graph.run_resident(3, false, ranges, stream, [] {}, [] {});
                } catch (const std::invalid_argument&) {
                    refused = true;
                }
                assert(refused);
            }
            for (int k = 0; k < Top; ++k) {
                int g = iteration % 3 == 0 ? iteration % 2 : k % 2;
                int id = (k + (k < iteration%9 ? Top : 0) + 2*N - iteration) % N;
                chosen[k] = g*N + id;
                w[k] = (1.f + (k+iteration)%Top) / 36.f;
            }
            std::shuffle(chosen.begin(), chosen.end(), rng);
            const bool duplicate = mass && iteration == 8;
            if (duplicate) {
                // Expert 0 is cold. Its first appearance has zero weight.
                chosen = {0,0,1,2,3,4,5,6};
                w[0] = 0;
            }
            for (auto& value : input) value = std::uniform_real_distribution<float>(-1, 1)(rng);
            check(cudaMemcpy(x, input.data(), sizeof(input), cudaMemcpyHostToDevice));
            check(cudaMemcpy(weights, w.data(), sizeof(w), cudaMemcpyHostToDevice));
            check(cudaMemcpy(routes, chosen.data(), sizeof(chosen), cudaMemcpyHostToDevice));
            if (cpu && !fixed) {
                cpu->stage_input(x, stream);
                check(cudaStreamSynchronize(stream));
            }
            BatchMoe::Partition partition;
            if (iteration%2 && !fixed) partition.dropped = BatchMoe::tail_misses(ranges, chosen.data(), 1, 5);
            auto* select = partition.dropped.any() ? &partition : nullptr;
            auto ref = ordinary.run_groups(ranges, x, chosen.data(), weights, out, 1, stream,
                                           fixed ? nullptr : cpu.get(), select);
            assert(ref.skipped == partition.dropped.count());
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(a.data(), out, sizeof(a), cudaMemcpyDeviceToHost));
            check(cudaMemset(parts, 0xff, Top*Hidden*sizeof(float)));
            BatchMoe::Stats got;
            auto project = [&] {
                if (fixed) ++fixed_captures;
                else ++captures;
                check(cudaMemcpyAsync(ids, routes, sizeof(chosen), cudaMemcpyDeviceToDevice, stream));
            };
            if (fixed) {
                graph.run_resident(3, iteration % 2, ranges, stream, project, [&] { ++finishes; });
            } else {
                got = graph.run(3, false, ranges, actual.data(), stream, cpu.get(), project, {}, select);
                if (mass) assert(gates == w);
                assert(got.skipped == ref.skipped + duplicate);
            }
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(b.data(), out, sizeof(b), cudaMemcpyDeviceToHost));
            if (!fixed) assert(chosen == actual);
            assert(ref.misses == got.misses && ref.bytes == got.bytes && ref.cpu == got.cpu && ref.uploads == got.uploads);
            assert(std::all_of(a.begin(), a.end(), [](float v){ return std::isfinite(v); }));
            assert(!std::memcmp(a.data(), b.data(), sizeof(a)));
            if (select && !cpu) {
                for (int k = 0; k < Top; ++k) if (partition.dropped[chosen[k]]) w[k] = 0;
                check(cudaMemcpy(weights, w.data(), sizeof(w), cudaMemcpyHostToDevice));
                ordinary.run_groups(ranges, x, chosen.data(), weights, out, 1, stream);
                check(cudaStreamSynchronize(stream));
                check(cudaMemcpy(b.data(), out, sizeof(b), cudaMemcpyDeviceToHost));
                assert(!std::memcmp(a.data(), b.data(), sizeof(a)));
            }
        }
    }
    assert(captures == 1 && fixed_captures == 2 && finishes == 2);
    for (void* p : std::vector<void*>{resident, x, weights, ids, routes, indices, tokens, parts, out,
                                      staging, quant, scratch}) check(cudaFree(p));
    check(cudaFreeHost(pinned));
    std::printf("decode experts types=%d/%d width=%d CPU cap=%d passed\n", gate, down, width, pct);
}
} // namespace

int main() {
    int n;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    test_experts(stream, 0);
    test_experts(stream, 0, 12, 13, Ffn);
#ifdef STRATA_Q6K_EXPERTS
    test_experts(stream, 0, 12, 14, Ffn);
#endif
    test_experts(stream, 0, 16, 18, Ffn);
    test_experts(stream, 0, 19, 16, 512); // general grouped path
#ifdef STRATA_NATIVE_EXPERTS
    test_experts(stream, 45);
    test_experts(stream, 100);
#endif
    for (Kv mode : {Kv::F16, Kv::Q8, Kv::Q4, Kv::K8V4})
        for (bool split : {false, true}) test_attention(stream, mode, split);
    for (Kv mode : {Kv::Q8, Kv::Q4, Kv::K8V4}) test_attention(stream, mode, true, ShortContext);
    check(cudaStreamDestroy(stream));
}
