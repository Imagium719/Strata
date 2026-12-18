// Standalone SM75 test. Distinct synthetic expert blobs, no model file.
// Compare every row and entry order with the original per-token CUDA path.
#include "batch_moe.hpp"
#include "cpu_experts.hpp"
#include "strata/kernels/native_moe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace mm2;
namespace K = strata::kernels;
using Byte = unsigned char;
constexpr int Rows = 1024, Cold = 40;
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
template <class T> T* alloc(size_t n) {
    T* ptr;
    check(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}
void test(int down) {
    auto l = K::native_expert_layout(12, down, Hidden, Ffn);
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    std::mt19937 rng(965);
    std::vector<float> input(Rows * Hidden), weights(Rows * Top);
    std::uniform_real_distribution<float> unit(-1, 1);
    for (auto& v : input)
        v = unit(rng);
    for (auto& w : weights)
        w = (unit(rng) + 1.f) / Top;
    auto x = alloc<float>(input.size()), w = alloc<float>(weights.size());
    check(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(w, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice));

    BatchMoe::Locations gpu{}, host{};
    Byte* pinned;
    check(cudaMallocHost(&pinned, l.bytes * Cold));
    auto resident = alloc<Byte>(l.bytes * (Experts - Cold));
    std::vector<Byte> blob(l.bytes);
    for (auto& a : blob)
        a = Byte(rng());
    // Each K block has one (Q6) or two (Q4/Q5) half scales.
    for (size_t i = 0; i < l.bytes;) {
        int len = i < l.down_off ? 144 : (down == 13 ? 176 : 210);
        if (len == 210)
            blob[i + 209] = 0x04;
        else {
            blob[i + 1] = 0x05;
            blob[i + 3] = 0x11;
        }
        i += len;
    }
    for (int id = 0; id < Experts; id++) {
        // Vary every expert, preserving finite scales.
        for (size_t i = 0; i < 512 * 144; i += 144)
            std::memset(blob.data() + i + 16, id, 128);
        if (id < Cold) {
            auto p = pinned + id * l.bytes;
            host[id] = p;
            std::memcpy(p, blob.data(), l.bytes);
        } else {
            auto p = resident + (id - Cold) * l.bytes;
            gpu[id] = p;
            check(cudaMemcpy(p, blob.data(), l.bytes, cudaMemcpyHostToDevice));
        }
    }
    auto staging = alloc<Byte>(l.bytes * Top);
    BatchMoe batched;
    batched.init(Rows, staging, l.bytes);
    auto ref = alloc<float>(Rows * Hidden), out = alloc<float>(Rows * Hidden);
    auto ptr = alloc<unsigned long long>(Top);
    auto idx = alloc<int>(Top + 1), tok = alloc<int>(Top);
    auto parts = alloc<float>(Top * Hidden), quant = alloc<float>(Hidden / 32 * 9);
    auto scratch = alloc<Byte>(K::native_expert_scratch_bytes(Top, Ffn));
    check(cudaMemset(tok, 0, Top * sizeof(int)));
    int order[Top + 1];
    std::iota(order, order + Top + 1, 0);
    check(cudaMemcpy(idx, order, sizeof order, cudaMemcpyHostToDevice));

    cudaEvent_t start, mid, finish;
    for (auto ev : {&start, &mid, &finish})
        check(cudaEventCreate(ev));
    for (auto [rows, first, available] :
         {std::array{1, 0, 8}, {5, Cold, 8}, {37, 0, 17}, {11, 34, 16}, {128, 0, Experts}, {256, 0, Experts},
          {511, 0, Experts}, {512, Cold, 8}, {Rows, 0, Experts}}) {
        std::vector<int> ids(rows * Top);
        int count[Experts]{};
        for (int t = 0; t < rows; ++t) {
            for (int j = 0; j < Top; ++j) {
                int id = first + (t * Top + j) % available;
                ids[t * Top + j] = id;
                count[id]++;
            }
            std::shuffle(ids.begin() + t * Top, ids.begin() + (t + 1) * Top, rng);
        }
        check(cudaEventRecord(start, s));
        for (int t = 0; t < rows; ++t) {
            unsigned long long row[Top];
            for (int j = 0; j < Top; j++) {
                int id = ids[t * Top + j];
                auto p = gpu[id];
                if (!p) {
                    auto tmp = staging + j * l.bytes;
                    check(cudaMemcpyAsync(tmp, host[id], l.bytes, cudaMemcpyHostToDevice, s));
                    p = tmp;
                }
                row[j] = reinterpret_cast<unsigned long long>(p);
            }
            check(cudaMemcpyAsync(ptr, row, sizeof row, cudaMemcpyHostToDevice, s));
            K::quantize_q8_1_rows(x + t * Hidden, 1, Hidden, quant, s);
            K::native_expert_grouped(l, ptr, idx, idx + Top, idx, tok, Top, Top, quant, scratch, parts, s);
            K::native_moe_combine(parts, w + t * Top, nullptr, ref + t * Hidden, Hidden, Top, s);
        }
        check(cudaEventRecord(mid, s));
        auto result = batched.run(l, gpu, host, x, ids.data(), w, out, rows, s);
        check(cudaEventRecord(finish, s));
        check(cudaEventSynchronize(finish));
        float single_ms, group_ms;
        check(cudaEventElapsedTime(&single_ms, start, mid));
        check(cudaEventElapsedTime(&group_ms, mid, finish));
        std::vector<float> a(rows * Hidden), b(rows * Hidden);
        check(cudaMemcpy(a.data(), ref, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), out, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (result.uploads != size_t(std::count_if(count, count + Cold, [](int c) { return c > 0; })) ||
            result.misses != size_t(std::accumulate(count, count + Cold, 0)) ||
            result.bytes != result.uploads * l.bytes)
            std::exit(2);
        // Split inside the host complement, forcing uploads by both groups.
        constexpr int cut = 17;
        BatchMoe::Locations upper_gpu{}, upper_host{};
        std::copy(gpu.begin()+cut, gpu.end(), upper_gpu.begin());
        std::copy(host.begin()+cut, host.end(), upper_host.begin());
        auto split = batched.run_split({l, gpu, host, cut}, {l, upper_gpu, upper_host, Experts-cut},
                                       x, ids.data(), w, out, rows, s);
        check(cudaStreamSynchronize(s));
        std::vector<float> split_out(rows * Hidden);
        check(cudaMemcpy(split_out.data(), out, split_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (split.uploads != result.uploads || split.bytes != result.bytes || split.misses != result.misses ||
            split_out != b)
            std::exit(5);
        float err = 0;
        for (size_t i = 0; i < a.size(); i++) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) std::exit(3);
            err = std::max(err, std::abs(a[i] - b[i]));
        }
        std::printf("down=%d rows=%d misses=%zu uploads=%zu max_abs=%g serial=%.3f ms batch=%.3f ms\n", down, rows,
                    result.misses, result.uploads, err, single_ms, group_ms);
        if (err > 1.e-5f) std::exit(4);
    }
    for (auto ev : {start, mid, finish})
        check(cudaEventDestroy(ev));
    for (void* p : std::vector<void*>{x, w, resident, staging, ref, out, ptr, idx, tok, parts, quant, scratch})
        check(cudaFree(p));
    check(cudaFreeHost(pinned));
    check(cudaStreamDestroy(s));
}

// The fourth slot of the first transfer uses the upper group's byte stride.
// Compare that boundary and subsequent staging-buffer reuse with all-GPU work.
void mixed(int gu, int down, int width, bool mma = false, int cap = Rows) {
    constexpr int N = 16;
    auto low = K::native_expert_layout(gu, down, Hidden, width);
    auto high = K::native_expert_layout(18, 18, Hidden, Ffn);
    std::mt19937 rng(7235);
    size_t bytes = N * (low.bytes + high.bytes);
    auto resident = alloc<Byte>(bytes);
    Byte* pinned;
    check(cudaMallocHost(&pinned, bytes));
    for (size_t j = 0; j < bytes; ++j) pinned[j] = Byte(rng());
    auto block = [](int q) {
        switch (q) {
        case 16: return 66;
        case 18: return 98;
        case 19: return 50;
        case 22: return 82;
        default: std::exit(10);
        }
    };
    BatchMoe::Locations device[2]{}, host[2]{};
    for (int g = 0; g < 2; ++g) {
        const auto& layout = g ? high : low;
        for (int e = 0; e < N; ++e) {
            size_t off = (g ? N * low.bytes : 0) + e * layout.bytes;
            device[g][e] = resident + off;
            host[g][e] = pinned + off;
            for (size_t j = 0; j < layout.bytes; j += block(g ? 18 : j < layout.down_off ? gu : down))
                pinned[off + j + 1] = 0x09;
        }
    }
    check(cudaMemcpy(resident, pinned, bytes, cudaMemcpyHostToDevice));
    auto staging = alloc<Byte>(Top * high.bytes);
    auto x = alloc<float>(cap * Hidden), w = alloc<float>(cap * Top), out = alloc<float>(cap * Hidden);
    std::vector<float> inputs(cap * Hidden), weights(cap * Top);
    std::uniform_real_distribution<float> unit(-1, 1);
    for (auto& value : inputs) value = unit(rng);
    for (auto& value : weights) value = (1.f + unit(rng)) / Top;
    check(cudaMemcpy(x, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(w, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BatchMoe batched;
    batched.init(cap, staging, high.bytes, mma);
    for (int rows : {1, 17, 128, 255, 256, cap}) {
        std::vector<int> ids(rows * Top);
        for (int t = 0; t < rows; ++t) {
            for (int j = 0; j < Top; ++j)
                ids[t * Top + j] = j < 3 ? (t + j) % N : N + (t + j - 3) % N;
            std::shuffle(ids.begin() + t * Top, ids.begin() + (t + 1) * Top, rng);
        }
        std::vector<float> ref(rows * Hidden), got(rows * Hidden);
        auto run = [&](int cold, std::vector<float>& result, int pieces = 2) {
            auto a = device[0], b = device[1];
            std::fill_n(a.begin(), cold, nullptr);
            std::fill_n(b.begin(), cold + (cold ? 2 : 0), nullptr);
            BatchMoe::Stats stats{};
            if (pieces == 2) {
                stats = batched.run_split({low, a, host[0], N}, {high, b, host[1], N},
                                          x, ids.data(), w, out, rows, stream);
            } else {
                // Repartition the exact same experts. A transfer wave can
                // straddle a boundary and the local ID restarts at zero.
                BatchMoe::Locations card[BatchMoe::MaxGroups]{}, ram[BatchMoe::MaxGroups]{};
                std::vector<BatchMoe::Range> ranges;
                for (int side : {0, 1}) {
                    int count = (pieces + 1 - side)/2;
                    for (int g = 0; g < count; ++g) {
                        int begin = g*N/count, size = (g+1)*N/count-begin;
                        size_t pos = ranges.size();
                        std::copy_n((side ? b : a).begin()+begin, size, card[pos].begin());
                        std::copy_n(host[side].begin()+begin, size, ram[pos].begin());
                        ranges.push_back({side ? high : low, card[pos], ram[pos], size});
                    }
                }
                stats = batched.run_groups(ranges, x, ids.data(), w, out, rows, stream);
            }
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(result.data(), out, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
            size_t lo = std::min(cold, rows == 1 ? 3 : N);
            size_t hi = std::min(cold + (cold ? 2 : 0), rows == 1 ? 5 : N);
            if (stats.bytes != lo * low.bytes + hi * high.bytes || stats.uploads != lo + hi)
                std::exit(6);
        };
        // Compare the experimental SM75 prefill path to the regular kernel
        // on the same inputs. The scheduler is single threaded in this test.
        K::native_expert_set_mode(0, 0);
        run(0, ref);
        K::native_expert_set_mode(-1, 0);
        if (!std::all_of(ref.begin(), ref.end(), [](float v) { return std::isfinite(v); })) std::exit(7);
#ifdef STRATA_NATIVE_EXPERTS
        if (rows == 17 && gu == 16 && down == 16 && width == 256 && !mma) {
            CpuExperts owner(3, high.bytes);
            owner.prepare(low);
            owner.prepare(high);
            CpuExperts prompt(owner, cap, Top);
            BatchMoe::Locations empty{};
            const BatchMoe::Range ranges[] = {{low, empty, host[0], N}, {high, empty, host[1], N}};
            for (int pct : {70, 100}) {
                prompt.set_percent(pct);
                prompt.stage_input(x, stream, rows);
                check(cudaStreamSynchronize(stream));
                auto stats = batched.run_groups(ranges, x, ids.data(), w, out, rows, stream, &prompt);
                check(cudaStreamSynchronize(stream));
                check(cudaMemcpy(got.data(), out, got.size()*sizeof(float), cudaMemcpyDeviceToHost));
                const auto rate = prompt.take_sample();
                if (!stats.cpu || !stats.uploads || stats.misses != size_t(rows) * Top ||
                    stats.uploads + rate.jobs != 2*N || stats.bytes + rate.bytes != N*(low.bytes+high.bytes) ||
                    rate.seconds <= 0 || prompt.take_sample().bytes) std::exit(13);
                double err = 0, base = 0;
                for (size_t k = 0; k < got.size(); ++k) {
                    err += std::pow(got[k] - ref[k], 2);
                    base += std::pow(ref[k], 2);
                }
                std::printf("CPU prefill %zu rows, %d distinct experts, RMS %.6f\n", stats.cpu, rate.jobs, std::sqrt(err/base));
                if (!(std::sqrt(err/base) < 0.05)) std::exit(14);
            }
        }
        // Mix hits, PCIe uploads, and CPU results in shuffled router slots.
        // Exercise the all-CPU case too, with no GPU expert entries.
        if (rows == 1 && gu == 16 && down == 16 && width == 256 && !mma) {
            for (auto [limit, pct] : {std::pair{low.bytes, 100}, std::pair{high.bytes, 100},
                                      std::pair{high.bytes, 45}}) {
                CpuPlacement policy;
                if (pct == 45) {
                    policy.set_affinity("auto");
                    policy.tasks = 19;
                    policy.host_works = false;
                    policy.aux = "off";
                    policy.host = "last";
                    policy.configure();
                }
                CpuExperts cpu(3, limit, pct, policy);
                if (pct == 45) {
                    cpu.place_helpers();
                    if (cpu.workers() != 3 || strata::aux_cpus::enabled()) std::exit(15);
                    {
                        AuxPlacement active(1);
                        if (strata::aux_cpus::enabled() != !strata::aux_cpus::plan().empty()) std::exit(16);
                    }
                    if (strata::aux_cpus::enabled()) std::exit(17);
                }
                cpu.prepare(low);
                cpu.prepare(high);
                for (int cold : {0, 2, 5}) {
                    auto a = device[0], b = device[1];
                    std::fill_n(a.begin(), cold, nullptr);
                    std::fill_n(b.begin(), cold, nullptr);
                    const BatchMoe::Range ranges[] = {{low, a, host[0], N}, {high, b, host[1], N}};
                    cpu.stage_input(x, stream);
                    check(cudaStreamSynchronize(stream));
                    auto stats = batched.run_groups(ranges, x, ids.data(), w, out, 1, stream, &cpu);
                    check(cudaStreamSynchronize(stream));
                    check(cudaMemcpy(got.data(), out, Hidden*sizeof(float), cudaMemcpyDeviceToHost));
                    // The narrow group comes first. Charge its CPU results
                    // before testing how many full-width experts still fit.
                    size_t budget = (std::min(cold, 3)*low.bytes + cold*high.bytes)*pct/100;
                    budget -= std::min(cold, 3)*low.bytes;
                    const size_t uploads = limit == low.bytes ? cold : cold-budget/high.bytes;
                    if (stats.misses != size_t(std::min(3, cold)+cold) || stats.uploads != uploads ||
                        stats.cpu + uploads != stats.misses || stats.bytes != uploads*high.bytes) std::exit(11);
                    double err = 0, base = 0;
                    for (int k = 0; k < Hidden; ++k) {
                        err += std::pow(got[k] - ref[k], 2);
                        base += std::pow(ref[k], 2);
                    }
                    const double rel = std::sqrt(err/base);
                    std::printf("CPU experts %zu uploads %zu relative RMS %.6f\n", stats.cpu, uploads, rel);
                    if (!(rel < 0.05) || (!cold && got != ref)) std::exit(12);
                }
            }
        }
#endif
        for (int n : {0, 3, 9, 13}) {
            run(n, got);
            if (ref != got) std::exit(8);
            if (width == 768) for (int pieces = 3; pieces <= BatchMoe::MaxGroups; ++pieces) {
                run(n, got, pieces);
                if (ref != got) std::exit(9);
            }
        }
    }
    std::printf("split gu=%d down=%d width=%d mma=%d exact across placements\n", gu, down, width, int(mma));
    for (void* p : std::vector<void*>{x, w, resident, staging, out}) check(cudaFree(p));
    check(cudaFreeHost(pinned));
    check(cudaStreamDestroy(stream));
}
} // namespace
void test_mma() {
    mixed(16, 16, 256, true);
    mixed(18, 18, 768, true);
    mixed(16, 18, 1536, true);
    mixed(18, 16, 1536, true);
    mixed(22, 22, 1536, true);
    mixed(19, 16, 1536, true);
}

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    if (argc == 2 && !std::strcmp(argv[1], "--largest")) {
        size_t room, total;
        check(cudaMemGetInfo(&room, &total));
        if (room < (4ull << 30)) return 77;
        mixed(16, 16, 256, true, MaxBatch);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--mma-only")) {
        test_mma();
        return 0;
    }
    test(13);
    test(14);
    for (int width : {256, 512, 768, 1024, 1280, 1536}) {
        mixed(16, 16, width);
        mixed(18, 18, width);
    }
    mixed(19, 16, 1536);
    mixed(19, 19, 256);
    mixed(19, 19, 512);
    mixed(19, 19, 1536);
    mixed(16, 18, 1536);
    mixed(18, 16, 1536);
    mixed(22, 22, 1536);
    test_mma();
}
