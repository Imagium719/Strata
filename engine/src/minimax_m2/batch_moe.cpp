#include "batch_moe.hpp"
#include "cpu_experts.hpp"
#include "expert_mma.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/kernels/native_moe.hpp"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace mm2 {
namespace {
namespace K = strata::kernels;
constexpr int Slots = Top / 2;
constexpr int MaxWaves = 1 + (Experts + Slots - 1) / Slots;
constexpr int Paths = 4; // native, then 16, 32 and 64-token MMA tiles
constexpr int MaxTasks = BatchMoe::MaxGroups * MaxWaves * Paths;
constexpr int SmallestTile = 8;
constexpr int MaxTiles = Experts + Top * MaxBatch / SmallestTile;
static_assert(Top % 2 == 0);

int group_rows() {
    const char* opt = std::getenv("STRATA_MM2_GROUP_ROWS");
    if (!opt || !*opt || std::string(opt) == "0") return MaxBatch * Top;
    for (int n : {8, 16, 32, 64})
        if (std::to_string(n) == opt) return n;
    throw std::invalid_argument("STRATA_MM2_GROUP_ROWS expects 0, 8, 16, 32 or 64");
}

void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("batch MoE: ") + cudaGetErrorString(status));
}
} // namespace

// In one wave each nonempty format and tile size has boundaries starting at zero. Destination
// indices span the entire batch, so the final sum stays in router order.
struct BatchMoe::Plan {
    // Only occupied slots travel across PCIe. Pack the pointers at the end of
    // their array and the group boundaries and both index lists at the front.
    unsigned long long pointers[MaxTiles];
    int groups[MaxTasks];
    int data[MaxTiles + MaxTasks + 2 * Top * MaxBatch];
};

void BatchMoe::init(int max_rows, unsigned char* staging, size_t biggest, bool fast_experts) {
    if (card_ != -1 || max_rows < 1 || max_rows > MaxBatch || !staging || !biggest)
        throw std::invalid_argument("batch MoE: invalid configuration");
    checked(cudaGetDevice(&card_));
    capacity_ = max_rows;
    biggest_ = biggest;
    staging_ = staging;
    checked(cudaStreamCreateWithFlags(&copies_, cudaStreamNonBlocking));
    checked(cudaEventCreateWithFlags(&plan_copied_, cudaEventDisableTiming));
    for (int b = 0; b < 2; ++b) {
        checked(cudaEventCreateWithFlags(&ready_[b], cudaEventDisableTiming));
        checked(cudaEventCreateWithFlags(&consumed_[b], cudaEventDisableTiming));
    }
    checked(cudaMallocHost(&cpu_, sizeof(Plan)));
    *cpu_ = {};
    checked(cudaMalloc(&gpu_, sizeof(Plan)));
    checked(cudaMalloc(&quant_, max_rows * Hidden / 32 * 36));
    checked(cudaMalloc(&parts_, max_rows * Top * Hidden * sizeof(float)));
    fast_experts_ = fast_experts;
    scratch_bytes_ = K::native_expert_scratch_bytes(max_rows * Top, Ffn);
    checked(cudaMalloc(&scratch_, scratch_bytes_));
}

void BatchMoe::swap_workspace(Workspace& w) {
    std::swap(quant_, w.quant);
    std::swap(scratch_, w.scratch);
    std::swap(parts_, w.parts);
    std::swap(scratch_bytes_, w.scratch_bytes);
    std::swap(capacity_, w.rows);
}

BatchMoe::~BatchMoe() {
    if (card_ < 0) return;
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(card_) != cudaSuccess) return;
    cudaFree(gpu_);
    cudaFreeHost(cpu_);
    cudaFree(scratch_);
    cudaFree(parts_);
    cudaFree(quant_);
    if (copies_) cudaStreamDestroy(copies_);
    if (plan_copied_) cudaEventDestroy(plan_copied_);
    for (int b = 0; b < 2; ++b) {
        if (ready_[b]) cudaEventDestroy(ready_[b]);
        if (consumed_[b]) cudaEventDestroy(consumed_[b]);
    }
    if (previous != card_) cudaSetDevice(previous);
}

BatchMoe::Stats BatchMoe::run(const K::NativeExpertLayout& layout, const Locations& device, const Locations& host,
                              const float* x, const int* ids, const float* weights, float* output, int rows,
                              cudaStream_t stream) {
    const Range range{layout, device, host, Experts};
    return run_groups({&range, 1}, x, ids, weights, output, rows, stream);
}

BatchMoe::Stats BatchMoe::run_split(const Range& low, const Range& high, const float* x, const int* ids,
                                    const float* weights, float* output, int rows, cudaStream_t stream) {
    const Range ranges[] = {low, high};
    return run_groups(ranges, x, ids, weights, output, rows, stream);
}

std::bitset<Experts> BatchMoe::tail_misses(std::span<const Range> ranges,
                                           const int* ids, int rows, int rank) {
    std::bitset<Experts> omit;
    if (rank < 1 || rank >= Top) return omit;
    for (int t = 0; t < rows; ++t)
        for (int k = rank; k < Top; ++k) {
            const int id = ids[t*Top+k];
            int local = id;
            if (id < 0 || id >= Experts) throw std::out_of_range("invalid tail expert ID");
            for (const auto& r : ranges) {
                if (local < r.count) {
                    if (!r.device[local]) omit.set(id);
                    break;
                }
                local -= r.count;
            }
        }
    // When any earlier position needs this expert, pay for it once and
    // keep all its rows, including the tail of the verification window.
    for (int t = 0; t < rows; ++t)
        for (int k = 0; k < rank; ++k) omit.reset(ids[t*Top+k]);
    return omit;
}

BatchMoe::Stats BatchMoe::run_groups(std::span<const Range> ranges, const float* x, const int* ids,
                                     const float* weights, float* output, int rows, cudaStream_t stream, CpuExperts* cpu,
                                     const Partition* part) {
    if (cpu && rows != 1 && !cpu->prompt_limit()) throw std::invalid_argument("CPU prefill not enabled");
    if (((!weights || !output) && !(part && part->here)) || !x || !stream || !ids || rows < 1 || rows > capacity_)
        throw std::invalid_argument("batch MoE: invalid arguments");
    if (ranges.empty() || ranges.size() > MaxGroups) throw std::invalid_argument("batch MoE: bad group count");
    const int N = int(ranges.size());
    int offsets[MaxGroups], length = 0;
    for (int g = 0; g < N; ++g) {
        if (ranges[g].count < 1 || ranges[g].count > Experts-length)
            throw std::invalid_argument("batch MoE: bad precision split");
        offsets[g] = length;
        length += ranges[g].count;
    }
    int count[Experts]{}, cursor[Experts];
    Stats stats;
    for (int i = 0; i < rows * Top; ++i) {
        if (ids[i] < 0 || ids[i] >= length) throw std::out_of_range("batch MoE: invalid expert ID");
        if (part && part->dropped[ids[i]]) {
            checked(cudaMemsetAsync(parts_ + i*Hidden, 0, Hidden*sizeof(float), stream));
            cursor[ids[i]] = -1;
            ++stats.skipped;
            ++stats.misses;
        } else if (part && part->skip(ids[i])) {
            cursor[ids[i]] = -1;
            ++stats.peer;
        } else ++count[ids[i]];
    }

    // All precision groups share one upload queue. Spread resident work over
    // all waves so one group can run while the other reads weights from RAM.
    int hits[MaxGroups][Experts], resident[MaxGroups]{};
    int misses[Experts], cold = 0, boundary[MaxGroups+1]{};
    const unsigned char* sources[Experts];
    // Limit CPU bytes per layer. A single miss stays on the GPU when the
    // share is below 100%. Multiple misses can overlap compute and upload.
    size_t cpu_left = size_t(-1);
    const bool by_rank = cpu && rows == 1 && !cpu->prompt_limit() && minimum_upload();
    unsigned allowed = 0;
    // For prefill, charge each distinct weight once. A frequently used
    // expert stays on the GPU even if it fits the CPU byte allowance.
    int ranks[Experts][Top];
    if (cpu) {
        size_t total = 0;
        for (int g = 0; g < N; ++g)
            for (int id = 0; id < ranges[g].count; ++id)
                if (!ranges[g].device[id] && count[id+offsets[g]]) total += ranges[g].layout.bytes;
        cpu_left = total * cpu->percent() / 100;
        int seen[Experts]{};
        for (int i = 0; i < rows * Top; ++i)
            if (count[ids[i]] && count[ids[i]] <= Top) ranks[ids[i]][seen[ids[i]]++] = i;
        if (by_rank) {
            unsigned mask = 0;
            for (int g = 0; g < N; ++g)
                for (int id = 0; id < ranges[g].count; ++id)
                    if (!ranges[g].device[id] && count[id+offsets[g]]) mask |= 1u << ranks[id+offsets[g]][0];
            allowed = cpu_ranks(mask, cpu->percent());
            cpu_left = total;
        }
    }
    for (int g = 0; g < N; ++g) {
        const auto& [layout, device, host, size] = ranges[g];
        if (layout.n_embd != Hidden || layout.n_ff <= 0 || layout.n_ff > Ffn || layout.n_ff % 256 ||
            !layout.bytes || layout.bytes > biggest_)
            throw std::invalid_argument("batch MoE: invalid expert layout");
        for (int id = 0; id < size; ++id) {
            int global = id + offsets[g];
            if (!count[global]) continue;
            if (device[id]) {
                hits[g][resident[g]++] = id;
            } else {
                auto* source = host[id];
                if (!source && part && part->fetched) source = part->fetched[global];
                if (!source) throw std::runtime_error("batch MoE: missing expert blob");
                stats.misses += count[global];
                if (cpu && (!by_rank || (allowed & (1u << ranks[global][0]))) &&
                    layout.bytes <= cpu_left && count[global] <= std::max(1, cpu->prompt_limit()) &&
                    cpu->accept_group(layout, source, {ranks[global], size_t(count[global])})) {
                    cpu_left -= layout.bytes;
                    cursor[global] = -1;
                    stats.cpu += count[global];
                    continue;
                }
                stats.bytes += layout.bytes;
                sources[cold] = source;
                misses[cold++] = id;
            }
        }
        boundary[g+1] = cold;
    }
    stats.uploads = cold;
    struct Task { int group, entries, length; };
    Task tasks[MaxTasks];
    int transfers = (cold+Slots-1)/Slots;
    // Misses are in group order. A wave can carry several different byte strides.
    auto limits = [&](int w, int g) {
        int start = std::max(w*Slots, boundary[g]);
        int end = std::min((w+1)*Slots, boundary[g+1]);
        return std::pair{start, std::max(end-start, 0)};
    };
    auto buffer = [&](int w, int g) {
        auto* p = staging_ + (w%2)*Slots*biggest_;
        for (int j = 0; j < g; ++j) p += limits(w, j).second * ranges[j].layout.bytes;
        return p;
    };
    checked(cudaEventSynchronize(plan_copied_));
    // Split a long list of tokens for one expert over multiple blocks, reusing
    // the same GPU pointer. This does not change transfers, slots or router order.
    // Each active expert uses one tile plus at most count/tile additional tiles.
    // Keep the arithmetic path independent of cache hits and the current transfer wave.
    // Short lists use the normal kernel. The remaining lists reuse one decode
    // of the weight row across two, four or eight INT8 matrix fragments.
    const bool mma = fast_experts_ && rows >= 128;
    static const int default_tile = group_rows();
    const int jobs = mma ? N*Paths : N;
    const int capacity = std::min(rows*Top, length + rows*Top/(mma ? 8 : default_tile));
    const int first_ptr = MaxTiles - capacity;
    int groups = 0, entries = 0;
    for (int w = 0; w <= transfers; ++w) {
        for (int job = 0; job < jobs; ++job) {
            const int g = job%N, path = job/N, k = jobs*w+job;
            const auto& format = ranges[g].layout;
            const bool supported = supports_expert_mma(format.gu_type, format.d_type);
            const int tile = mma ? (8 << path) : default_tile;
            auto& task = tasks[k];
            task = {groups, entries, 0};
            auto add = [&](int id, const unsigned char* ptr) {
                int global = id + offsets[g];
                const int n = count[global];
                int route = 0;
                if (mma && supported && n >= 12) {
                    // IQ codebook lookups benefit most from wider tiles.
                    // For Q4_K avoid padding an odd last group to 64.
                    const bool wide = n > 32 && (format.gu_type != 12 || (n - 1) % 64 >= 32);
                    route = wide ? 3 : n > 16 ? 2 : 1;
                }
                if (route != path) return;
                cursor[global] = entries;
                for (int t = 0; t < count[global]; t += tile) {
                    if (groups >= capacity) throw std::logic_error("batch MoE: too many groups");
                    cpu_->pointers[first_ptr+groups] = reinterpret_cast<unsigned long long>(ptr);
                    cpu_->data[groups+k] = entries-task.entries;
                    entries += std::min(tile, count[global]-t);
                    ++groups;
                }
            };
            if (w) {
                auto [first, n] = limits(w-1, g);
                for (int j = 0; j < n; ++j)
                    add(misses[first+j], buffer(w-1, g) + j * ranges[g].layout.bytes);
            }
            int spread = std::max(1, transfers);
            if (w < spread) {
                for (int j = resident[g]*w/spread; j < resident[g]*(w+1)/spread; ++j) {
                    int id = hits[g][j];
                    add(id, ranges[g].device[id]);
                }
            }
            task.length = entries-task.entries;
            cpu_->groups[k] = groups-task.group;
            cpu_->data[groups+k] = task.length;
        }
    }
    if (entries + int(stats.cpu + stats.peer + stats.skipped) != rows * Top) throw std::logic_error("batch MoE: incomplete entry plan");
    const int indices = groups + jobs*(transfers+1);
    for (int i = 0; i < rows * Top; ++i) {
        if ((stats.cpu || stats.peer || stats.skipped) && cursor[ids[i]] < 0) continue;
        int p = cursor[ids[i]]++;
        cpu_->data[indices+p] = i;
        cpu_->data[indices+entries+p] = i / Top;
    }
    const size_t begin = offsetof(Plan, pointers) + first_ptr*sizeof(unsigned long long);
    const size_t end = offsetof(Plan, data) + (indices+2*entries)*sizeof(int);
    checked(cudaMemcpyAsync(reinterpret_cast<unsigned char*>(gpu_)+begin,
                            reinterpret_cast<unsigned char*>(cpu_)+begin, end-begin, cudaMemcpyHostToDevice, stream));
    checked(cudaEventRecord(plan_copied_, stream));
    if (cold) checked(cudaStreamWaitEvent(copies_, plan_copied_));
    K::quantize_q8_1_rows(x, rows, Hidden, quant_, stream);
    for (int w = 0; w <= transfers; ++w) {
        if (w < transfers) {
            int b = w%2;
            if (w >= 2) checked(cudaStreamWaitEvent(copies_, consumed_[b]));
            for (int g = 0; g < N; ++g) {
                auto [first, n] = limits(w, g);
                if (n) checked(strata::core::copy_expert_blobs(buffer(w, g), sources+first, n,
                              ranges[g].layout.bytes, copies_, strata::core::dma_batch_mode()));
            }
            checked(cudaEventRecord(ready_[b], copies_));
        }
        int b = (w+1)%2;
        if (w) checked(cudaStreamWaitEvent(stream, ready_[b]));
        for (int job = 0; job < jobs; ++job) {
            const int g = job%N, path = job/N, k = jobs*w+job;
            auto [base, e, size] = tasks[k];
            if (!size) continue;
            const auto& layout = ranges[g].layout;
            auto* ptr = gpu_->pointers+first_ptr+base;
            auto* offsets = gpu_->data+base+k;
            auto* dest = gpu_->data+indices+e;
            auto* tok = dest+entries;
            if (path && expert_mma(layout, ptr, offsets, dest, tok, cpu_->groups[k], size, quant_,
                                   scratch_, scratch_bytes_, parts_, stream, 8 << path)) continue;
            K::native_expert_grouped(layout, ptr, offsets, gpu_->groups+k, dest, tok, cpu_->groups[k], size,
                                     quant_, scratch_, parts_, stream);
        }
        if (w) checked(cudaEventRecord(consumed_[b], stream));
    }
    // The GPU work is already in flight. CPU results fill only the skipped
    // rank slots and the same GPU reduction still applies the router weights.
    if (part && part->here) return stats;
    if (cpu && stats.cpu) cpu->finish(parts_, stream);
    if (part && part->collect) part->collect(parts_, stream);
    K::native_moe_combine_multi(parts_, weights, part ? part->partial : nullptr, output, Hidden, Top, rows, stream);
    return stats;
}
} // namespace mm2
