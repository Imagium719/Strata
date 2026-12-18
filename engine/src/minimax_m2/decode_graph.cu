#include "decode_graph.hpp"
#include "cpu_experts.hpp"
#include "mixed_decode.hpp"
#include "strata/core/graph.hpp"
#include "strata/kernels/native_moe.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace mm2 {
namespace {
namespace K = strata::kernels;
using Graph = strata::core::CapturedGraph;
using Pointer = unsigned long long;
using Range = BatchMoe::Range;
using Byte = unsigned char;

void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("decode graph: ") + cudaGetErrorString(status));
}

template <class F>
void record(Graph& graph, cudaStream_t stream, F body) {
    if (graph.valid()) return;
    std::string error;
    if (!graph.begin(stream, error)) throw std::runtime_error(error);
    try {
        body();
        checked(cudaGetLastError());
    } catch (...) {
        cudaGraph_t discarded = nullptr;
        cudaStreamEndCapture(stream, &discarded);
        if (discarded) cudaGraphDestroy(discarded);
        throw;
    }
    if (!graph.end(stream, error)) throw std::runtime_error(error);
}

struct Group {
    Pointer weights[Top];
    int rank[Top], count;
};
struct Boundaries {
    int end[BatchMoe::MaxGroups];
};
struct Host {
    DecodeExpert resident[Experts];
    int ids[Top];
};
struct Device {
    DecodeExpert resident[Experts];
    Group hits[BatchMoe::MaxGroups];
    Pointer slots[Top];
};

#ifdef STRATA_MM2_IQ_PREFILL
bool supports_mixed(const Range& range) {
    const auto& l = range.layout;
    return l.n_embd == Hidden && l.n_ff > 0 && l.n_ff <= Ffn && l.n_ff % 256 == 0 &&
           !l.had_block && !l.gu_nib && !l.tail_off && l.up_off == l.gu_row * l.n_ff &&
           l.down_off == 2 * l.up_off && l.gu_row <= UINT16_MAX && l.d_row <= UINT16_MAX &&
           (l.gu_type == 12 || l.gu_type == 16 || l.gu_type == 18) &&
           (l.d_type == 13 || l.d_type == 14 || l.d_type == 16 || l.d_type == 18);
}
#endif

// The host need not classify the hits before the GPU can start. One warp
// compacts the selected ranks by format, preserving the final router order.
__global__ void classify(Device* plan, const int* ids, Boundaries groups, int n) {
    const int lane = threadIdx.x;
    const int id = lane < Top ? ids[lane] : -1;
    const Byte* weight = id >= 0 && id < groups.end[n - 1] ? plan->resident[id].weights : nullptr;
    int first = 0;
    for (int g = 0; g < n; ++g) {
        const bool hit = weight && id >= first && id < groups.end[g];
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (!lane) plan->hits[g].count = __popc(mask);
        if (hit) {
            const int slot = __popc(mask & ((1u << lane) - 1));
            plan->hits[g].weights[slot] = reinterpret_cast<Pointer>(weight);
            plan->hits[g].rank[slot] = lane;
        }
        first = groups.end[g];
    }
}
} // namespace

struct DecodeGraph::Impl {
    struct Layer {
        Graph dense[2][2]; // scalar or tiled attention, with or without a CPU input transfer
        Graph resident;
    };
    std::unique_ptr<Layer[]> layers;
    Buffers b{};
    int card = -1;
    Host* host = nullptr;
    Device* device = nullptr;
    cudaStream_t copies = nullptr;
    cudaEvent_t ready[Top]{};

    ~Impl() {
        int previous;
        if (card < 0 || cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(card) != cudaSuccess) return;
        layers.reset();
        if (copies) cudaStreamDestroy(copies);
        for (auto event : ready) if (event) cudaEventDestroy(event);
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
        if (previous != card) cudaSetDevice(previous);
    }

    BatchMoe::Stats misses(std::span<const Range> ranges, const Boundaries& groups, cudaStream_t stream,
                           CpuExperts* cpu) {
        struct Miss {
            int rank, group;
            const Byte* source;
        };
        Miss cold[Top];
        int count = 0;
        size_t bytes = 0;
        for (int rank = 0; rank < Top; ++rank) {
            const int id = host->ids[rank];
            if (id < 0 || id >= groups.end[ranges.size()-1]) throw std::runtime_error("invalid decode expert");
            if (host->resident[id].weights) continue;
            int g = 0;
            while (id >= groups.end[g]) ++g;
            auto src = ranges[g].host[id - (g ? groups.end[g-1] : 0)];
            if (!src) throw std::runtime_error("missing decode expert");
            cold[count++] = {rank, g, src};
            bytes += ranges[g].layout.bytes;
        }
        BatchMoe::Stats stats;
        stats.misses = count;
        if (cpu) {
            // Match BatchMoe's budget and priority even if router ranks are shuffled.
            std::sort(cold, cold + count, [&](const Miss& a, const Miss& b) {
                return host->ids[a.rank] < host->ids[b.rank];
            });
        }
        size_t budget = cpu ? bytes * cpu->percent() / 100 : 0;
        for (int j = 0; j < count; ++j) {
            const auto m = cold[j];
            const auto& layout = ranges[m.group].layout;
            if (cpu && layout.bytes <= budget && cpu->accept(layout, m.source, m.rank)) {
                budget -= layout.bytes;
                ++stats.cpu;
                continue;
            }
            // The previous layer joined all its uploads before this route.
            // Each rank has its own staging slot, so the next upload can run
            // while a queued kernel computes the preceding cold expert.
            checked(cudaMemcpyAsync(b.staging + m.rank*b.slot_bytes, m.source, layout.bytes,
                                    cudaMemcpyHostToDevice, copies));
            checked(cudaEventRecord(ready[m.rank], copies));
            cold[stats.uploads++] = m;
            stats.bytes += layout.bytes;
        }
        for (size_t j = 0; j < stats.uploads; ++j) {
            const auto& m = cold[j];
            checked(cudaStreamWaitEvent(stream, ready[m.rank]));
            K::native_expert_grouped(ranges[m.group].layout, device->slots + m.rank, b.indices, b.indices + 1,
                                     b.indices + m.rank, b.tokens, 1, 1, b.quant, b.scratch, b.parts, stream);
        }
        if (stats.cpu) cpu->finish(b.parts, stream);
        K::native_moe_combine_multi(b.parts, b.weights, nullptr, b.output, Hidden, Top, 1, stream);
        return stats;
    }
};

DecodeGraph::DecodeGraph() = default;
DecodeGraph::~DecodeGraph() = default;

void DecodeGraph::init(const Buffers& buffers) {
    if (impl_ || !buffers.slot_bytes) throw std::invalid_argument("bad decode graph configuration");
    impl_ = std::make_unique<Impl>();
    auto& p = *impl_;
    checked(cudaGetDevice(&p.card));
    p.b = buffers;
    p.layers = std::make_unique<Impl::Layer[]>(Layers);
    checked(cudaMallocHost(&p.host, sizeof(Host)));
    checked(cudaMalloc(&p.device, sizeof(Device)));
    checked(cudaStreamCreateWithFlags(&p.copies, cudaStreamNonBlocking));
    Pointer slots[Top];
    for (int j = 0; j < Top; ++j) {
        slots[j] = reinterpret_cast<Pointer>(buffers.staging + j * buffers.slot_bytes);
        checked(cudaEventCreateWithFlags(&p.ready[j], cudaEventDisableTiming));
    }
    checked(cudaMemcpy(p.device->slots, slots, sizeof(slots), cudaMemcpyHostToDevice));
}

BatchMoe::Stats DecodeGraph::run(int layer, bool tiled, std::span<const Range> ranges, int* selected,
                                 cudaStream_t stream, CpuExperts* cpu, const std::function<void()>& project) {
    if (!impl_ || !selected || !stream || layer < 0 || layer >= Layers || ranges.empty() ||
        ranges.size() > BatchMoe::MaxGroups) throw std::invalid_argument("invalid decode graph arguments");
    auto& p = *impl_;
    const auto& b = p.b;
    auto& l = p.layers[layer];
    auto& dense = l.dense[tiled][cpu != nullptr];
    Boundaries groups{};
    int total = 0;
    for (size_t g = 0; g < ranges.size(); ++g) {
        const auto& r = ranges[g];
        if (r.count < 1 || r.count > Experts - total || !r.layout.bytes || r.layout.bytes > b.slot_bytes)
            throw std::invalid_argument("invalid decode expert range");
        // A cache swap may have replaced a pointer since the last token.
        const auto& f = r.layout;
        for (int j = 0; j < r.count; ++j)
            p.host->resident[total+j] = {r.device[j], uint16_t(f.n_ff), uint16_t(f.gu_row), uint16_t(f.d_row),
                                         uint8_t(f.gu_type), uint8_t(f.d_type)};
        total += r.count;
        groups.end[g] = total;
    }
    record(dense, stream, [&] {
        checked(cudaMemcpyAsync(p.device->resident, p.host->resident, total * sizeof(DecodeExpert),
                                cudaMemcpyHostToDevice, stream));
        project();
        if (cpu) cpu->stage_input(b.norm, stream);
        checked(cudaMemcpyAsync(p.host->ids, b.ids, Top * sizeof(int), cudaMemcpyDeviceToHost, stream));
    });
    record(l.resident, stream, [&] {
        K::quantize_q8_1_rows(b.norm, 1, Hidden, b.quant, stream);
#ifdef STRATA_MM2_IQ_PREFILL
        if (std::all_of(ranges.begin(), ranges.end(), supports_mixed)) {
            mixed_decode(p.device->resident, total, b.ids, b.quant, b.scratch, b.parts, stream);
            return;
        }
#endif
        classify<<<1, 32, 0, stream>>>(p.device, b.ids, groups, int(ranges.size()));
        for (size_t g = 0; g < ranges.size(); ++g) {
            const auto& r = ranges[g];
            // A replacement never changes the number of slots in a group.
            if (std::none_of(r.device.begin(), r.device.begin()+r.count, [](auto ptr){ return ptr != nullptr; }))
                continue;
            auto& hit = p.device->hits[g];
            K::native_expert_grouped(r.layout, hit.weights, b.indices, &hit.count, hit.rank, b.tokens,
                                     Top, Top, b.quant, b.scratch, b.parts, stream, 2);
        }
    });
    // Only wait for the route. The second graph is already queued on the
    // same stream and processes hits independently of CPU dispatch.
    std::string error;
    if (!dense.launch(stream, error) || !l.resident.launch(stream, error)) throw std::runtime_error(error);
    if (!dense.wait_ms(30000)) throw std::runtime_error("decode graph route timed out or failed");
    std::copy_n(p.host->ids, Top, selected);
    return p.misses(ranges, groups, stream, cpu);
}
} // namespace mm2
