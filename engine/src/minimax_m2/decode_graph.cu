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
    float weights[Top];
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
        Graph fixed[2];
    };
    std::unique_ptr<Layer[]> layers;
    Buffers b{};
    int card = -1;
    Host* host = nullptr;
    Device* device = nullptr;
    Device* tables = nullptr;
    cudaStream_t copies = nullptr;
    cudaEvent_t ready[Top]{};

    ~Impl() {
        int previous;
        if (card < 0 || cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(card) != cudaSuccess) return;
        layers.reset();
        if (copies) cudaStreamDestroy(copies);
        for (auto event : ready) if (event) cudaEventDestroy(event);
        if (tables) cudaFree(tables);
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
        if (previous != card) cudaSetDevice(previous);
    }

    int describe(std::span<const Range> ranges, Boundaries& groups) {
        int total = 0;
        for (size_t g = 0; g < ranges.size(); ++g) {
            const auto& r = ranges[g];
            if (r.count < 1 || r.count > Experts - total || !r.layout.bytes || r.layout.bytes > b.slot_bytes)
                throw std::invalid_argument("invalid decode expert range");
            const auto& f = r.layout;
            for (int j = 0; j < r.count; ++j)
                host->resident[total+j] = {r.device[j], uint16_t(f.n_ff), uint16_t(f.gu_row), uint16_t(f.d_row),
                                           uint8_t(f.gu_type), uint8_t(f.d_type)};
            total += r.count;
            groups.end[g] = total;
        }
        return total;
    }

    void hits(Device* plan, std::span<const Range> ranges, Boundaries groups, int total, cudaStream_t stream) {
        K::quantize_q8_1_rows(b.norm, 1, Hidden, b.quant, stream);
#ifdef STRATA_MM2_IQ_PREFILL
        if (std::all_of(ranges.begin(), ranges.end(), supports_mixed)) {
            mixed_decode(plan->resident, total, b.ids, b.quant, b.scratch, b.parts, stream);
            return;
        }
#endif
        classify<<<1, 32, 0, stream>>>(plan, b.ids, groups, int(ranges.size()));
        for (size_t g = 0; g < ranges.size(); ++g) {
            const auto& r = ranges[g];
            // Capture even empty groups. An elastic cache may restore their
            // slots later and the graph reads the dynamic count on each step.
            auto& hit = plan->hits[g];
            K::native_expert_grouped(r.layout, hit.weights, b.indices, &hit.count, hit.rank, b.tokens,
                                     Top, Top, b.quant, b.scratch, b.parts, stream, 2);
        }
    }

    BatchMoe::Stats misses(std::span<const Range> ranges, const Boundaries& groups, cudaStream_t stream,
                           CpuExperts* cpu, const BatchMoe::Partition* part) {
        struct Miss {
            int rank, group;
            const Byte* source;
        };
        BatchMoe::Stats stats;
        Miss cold[Top];
        int count = 0;
        size_t bytes = 0;
        for (int rank = 0; rank < Top; ++rank) {
            const int id = host->ids[rank];
            if (id < 0 || id >= groups.end[ranges.size()-1]) throw std::runtime_error("invalid decode expert");
            if (host->resident[id].weights) continue;
            if (part && part->dropped[id]) {
                checked(cudaMemsetAsync(b.parts + rank*Hidden, 0, Hidden*sizeof(float), stream));
                ++stats.skipped;
                continue;
            }
            if (part && part->skip(id)) { ++stats.peer; continue; }
            // The Ling router reuses the best ID for a pruned rank. Never
            // send its slab for a second time when that expert is cold.
            if (b.host_weights && !b.host_weights[rank]) {
                checked(cudaMemsetAsync(b.parts + rank*Hidden, 0, Hidden*sizeof(float), stream));
                ++stats.skipped;
                continue;
            }
            int g = 0;
            while (id >= groups.end[g]) ++g;
            auto src = ranges[g].host[id - (g ? groups.end[g-1] : 0)];
            if (!src) throw std::runtime_error("missing decode expert");
            cold[count++] = {rank, g, src};
            bytes += ranges[g].layout.bytes;
        }
        stats.misses = count + stats.skipped;
        if (cpu) {
            // Match BatchMoe's budget and priority even if router ranks are shuffled.
            std::sort(cold, cold + count, [&](const Miss& a, const Miss& b) {
                return host->ids[a.rank] < host->ids[b.rank];
            });
        }
        size_t budget = cpu ? bytes * cpu->percent() / 100 : 0;
        unsigned allowed = ~0u;
        if (cpu && minimum_upload()) {
            unsigned mask = 0;
            for (int j = 0; j < count; ++j) mask |= 1u << cold[j].rank;
            allowed = cpu_ranks(mask, cpu->percent());
            budget = bytes;
        }
        for (int j = 0; j < count; ++j) {
            const auto m = cold[j];
            const auto& layout = ranges[m.group].layout;
            if (cpu && (allowed & (1u << m.rank)) && layout.bytes <= budget && cpu->accept(layout, m.source, m.rank)) {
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
        if (part && part->collect) part->collect(b.parts, stream);
        K::native_moe_combine_multi(b.parts, b.weights, part ? part->partial : nullptr, b.output, Hidden, Top, 1, stream);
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
                                 cudaStream_t stream, CpuExperts* cpu, const std::function<void()>& project,
                                 const std::function<void()>& ready, const BatchMoe::Partition* part) {
    if (!impl_ || !selected || !stream || layer < 0 || layer >= Layers || ranges.empty() ||
        ranges.size() > BatchMoe::MaxGroups) throw std::invalid_argument("invalid decode graph arguments");
    auto& p = *impl_;
    const auto& b = p.b;
    auto& l = p.layers[layer];
    auto& dense = l.dense[tiled][cpu != nullptr];
    Boundaries groups{};
    const int total = p.describe(ranges, groups);
    record(dense, stream, [&] {
        checked(cudaMemcpyAsync(p.device->resident, p.host->resident, total * sizeof(DecodeExpert),
                                cudaMemcpyHostToDevice, stream));
        project();
        if (cpu) cpu->stage_input(b.norm, stream);
        if (b.host_weights)
            checked(cudaMemcpyAsync(p.host->weights, b.weights, Top * sizeof(float), cudaMemcpyDeviceToHost, stream));
        checked(cudaMemcpyAsync(p.host->ids, b.ids, Top * sizeof(int), cudaMemcpyDeviceToHost, stream));
    });
    record(l.resident, stream, [&] {
        p.hits(p.device, ranges, groups, total, stream);
    });
    // Only wait for the route. The second graph is already queued on the
    // same stream and processes hits independently of CPU dispatch.
    std::string error;
    if (!dense.launch(stream, error) || !l.resident.launch(stream, error)) throw std::runtime_error(error);
    if (!dense.wait_ms(30000)) throw std::runtime_error("decode graph route timed out or failed");
    std::copy_n(p.host->ids, Top, selected);
    if (b.host_weights) std::copy_n(p.host->weights, Top, b.host_weights);
    if (ready) ready();
    return p.misses(ranges, groups, stream, cpu, part);
}

void DecodeGraph::run_resident(int layer, bool tiled, std::span<const Range> ranges, cudaStream_t stream,
                               const std::function<void()>& project, const std::function<void()>& residual) {
    if (!impl_ || !stream || layer < 0 || layer >= Layers || ranges.empty() || ranges.size() > BatchMoe::MaxGroups)
        throw std::invalid_argument("invalid resident graph arguments");
    auto& p = *impl_;
    auto& g = p.layers[layer].fixed[tiled];
    if (!g.valid()) {
        Boundaries groups{};
        const int total = p.describe(ranges, groups);
        for (int i = 0; i < total; ++i)
            if (!p.host->resident[i].weights) throw std::invalid_argument("resident graph requires all experts");
        // The regular graph shares a table and refreshes it after swaps.
        // Each fixed graph reads its own immutable table on every replay.
        if (!p.tables) checked(cudaMalloc(&p.tables, Layers * sizeof(Device)));
        auto* plan = p.tables + layer;
        checked(cudaMemcpy(plan->resident, p.host->resident, total * sizeof(DecodeExpert), cudaMemcpyHostToDevice));
        record(g, stream, [&] {
            project();
            p.hits(plan, ranges, groups, total, stream);
            const auto& b = p.b;
            K::native_moe_combine_multi(b.parts, b.weights, nullptr, b.output, Hidden, Top, 1, stream);
            residual();
        });
    }
    std::string error;
    if (!g.launch(stream, error)) throw std::runtime_error(error);
}
} // namespace mm2
