#include "residency.hpp"
#include "helpers.hpp"

#include <stdexcept>
#include <algorithm>
#include <string>

namespace mm2 {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("M2 residency: ") + cudaGetErrorString(status));
}
} // namespace

AdaptCopies::~AdaptCopies() {
    if (!stream_) return;
    int old = -1;
    cudaGetDevice(&old);
    if (old != device_) cudaSetDevice(device_);
    cudaStreamSynchronize(stream_);
    if (ready_) cudaEventDestroy(ready_);
    cudaStreamDestroy(stream_);
    if (old >= 0 && old != device_) cudaSetDevice(old);
}

cudaStream_t AdaptCopies::after(cudaStream_t reader) {
    if (!stream_) {
        checked(cudaGetDevice(&device_));
        checked(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        checked(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    }
    // Re-recording is safe once the wait has been submitted. All banks in
    // a stage share this stream, including the rotations of pinned buffers.
    checked(cudaEventRecord(ready_, reader));
    checked(cudaStreamWaitEvent(stream_, ready_));
    pending_ = true;
    return stream_;
}

void AdaptCopies::join(cudaStream_t reader) {
    if (!pending_) return;
    checked(cudaEventRecord(ready_, stream_));
    checked(cudaStreamWaitEvent(reader, ready_));
    pending_ = false;
}

Residency::~Residency() {
    if (gpu_ < 0) return;
    int old = -1;
    cudaGetDevice(&old);
    if (old != gpu_) cudaSetDevice(gpu_);
    loan_ = {};
    released_.clear();
    cache_.close();
    for (auto& [bytes, scratch] : scratch_)
        if (scratch.allocation) cudaFreeHost(scratch.allocation);
    if (old >= 0 && old != gpu_) cudaSetDevice(old);
}

void Residency::open(int first, const std::vector<Plan>& plans, bool adaptive, bool rp_cache) {
    if (gpu_ >= 0 || first < 0 || first >= Layers || plans.empty() || plans.size() > size_t(Layers - first))
        throw std::invalid_argument("invalid M2 residency layer range");
    std::vector<int64_t> sizes;
    for (const auto& p : plans) {
        if (p.count < Top || p.count > Experts || p.resident < 0 || p.resident > p.count ||
            p.offset < 0 || p.total < 0 || p.total > Experts || p.offset > (p.total ? p.total : p.count)-p.count ||
            !p.bytes || p.bytes > size_t(Hidden) * Ffn * 3 * sizeof(float))
            throw std::invalid_argument("invalid M2 expert slot plan");
        if (rp_cache && p.initial.size() != size_t(p.resident))
            throw std::invalid_argument("RP cache requires an explicit calibrated placement");
        if (!p.initial.empty()) {
            if (int(p.initial.size()) != p.resident) throw std::invalid_argument("wrong warm placement length");
            std::array<bool, Experts> seen{};
            for (int id : p.initial) {
                if (id < 0 || id >= p.count || seen[id]) throw std::invalid_argument("invalid warm expert ID");
                seen[id] = true;
            }
        }
        sizes.insert(sizes.end(), p.resident, p.bytes);
    }
    checked(cudaGetDevice(&gpu_));
    first_ = first;
    adaptive_ = adaptive;
    if (rp_cache) {
        period_ = 8;
        margin_ = 6;
    }
    std::string err;
    if (!sizes.empty()) {
        if (!cache_.open_sized(sizes, Layers, Experts, err)) throw std::runtime_error(err);
        // ExpertCache zeroes its arena on the default stream. Loading uses a non-blocking stream.
        checked(cudaStreamSynchronize(nullptr));
    }
    layers_.resize(plans.size());
    int next = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
        auto& l = layers_[i];
        l.plan = plans[i];
        l.heat.reset(Experts);
        for (int j = 0; j < l.plan.resident; ++j) {
            int id = l.plan.initial.empty() ? j : l.plan.initial[j];
            int slot = cache_.admit(first + i, id);
            if (slot != next++ || cache_.slot_capacity(slot) < l.plan.bytes)
                throw std::runtime_error("M2 expert allocation does not match the placement plan");
            l.map.device[id] = cache_.device_slot(slot);
            // Preserve the calibration signal even after a previous request evicted this row.
            if (rp_cache) l.prior[id] = 2;
        }
    }
}

void Residency::bind_host(int layer, unsigned char* base, std::span<unsigned char* const> staging,
                          std::span<const unsigned char> helpers) {
    auto& l = layers_.at(layer - first_);
    if (l.bound || (!staging.empty() && staging.size() != size_t(l.plan.count)))
        throw std::invalid_argument("invalid M2 host complement");
    if (!helpers.empty() && helpers.size() != size_t(l.plan.count))
        throw std::invalid_argument("invalid M2 helper complement");
    size_t next = 0, remote = 0;
    for (int id = 0; id < l.plan.count; ++id) {
        if (!helpers.empty() && helpers[id]) {
            if (l.map.device[id] || (!staging.empty() && staging[id]))
                throw std::invalid_argument("duplicate helper expert placement");
            ++remote;
        } else if (!staging.empty() && staging[id]) {
            if (l.map.device[id]) throw std::invalid_argument("staged expert overlaps a GPU slot");
            l.map.host[id] = staging[id];
            l.staged.set(id);
        } else if (!l.map.device[id]) {
            if (!base) throw std::invalid_argument("missing M2 host complement");
            l.map.host[id] = base + next++ * l.plan.bytes;
        }
    }
    if (next + remote + l.staged.count() != size_t(l.plan.count - l.plan.resident))
        throw std::logic_error("invalid M2 complement");
    l.bound = true;
}

bool Residency::full(int layer) const {
    const auto& l = layers_.at(layer-first_);
    return l.plan.resident == l.plan.count && l.parked.none();
}

size_t Residency::parked_bytes() const {
    size_t total = loan_.mapped;
    for (const auto& part : released_) total += cache_.bytes_of(part.end)-cache_.bytes_of(part.begin);
    return total;
}

size_t Residency::shrink_cost() const {
    if (!segmented() || !mapped()) return 0;
    const auto keep = ((mapped()-1)/cache_.segment_bytes())*cache_.segment_bytes();
    // A slot crossing a segment boundary moves in full.
    return cache_.bytes_of(slots()) - cache_.bytes_of(cache_.slots_within(keep));
}

size_t Residency::grow_cost() const {
    if (released_.empty()) return 0;
    return released_.back().mapped - mapped();
}

void Residency::update_segment(const Segment& part, bool restore) {
    for (size_t j = 0; j < layers_.size(); ++j) {
        auto& l = layers_[j];
        for (int id = 0; id < l.plan.count; ++id) {
            const int slot = cache_.slot_of(first_+j, id);
            if (slot < part.begin || slot >= part.end) continue;
            l.parked.set(id, !restore);
            const size_t offset = cache_.bytes_of(slot) - cache_.bytes_of(part.begin);
            l.map.device[id] = restore ? cache_.device_slot(slot) : nullptr;
            l.map.host[id] = restore ? nullptr : part.copy.get()+offset;
        }
    }
}

// Keep a zero boundary between weights and writable scratch, including
// while a vectorized projection reads the preceding expert's last row.
constexpr size_t Guard = 512;

size_t Residency::loan_cost(size_t bytes) const {
    const auto live = size_t(cache_.bytes());
    if (loan_.copy || !bytes || bytes > live || live - bytes < Guard) return 0;
    return live - cache_.bytes_of(cache_.slots_within(live - bytes - Guard));
}

unsigned char* Residency::lend(size_t bytes) {
    const auto cost = loan_cost(bytes);
    if (!cost) throw std::logic_error("invalid prefill loan");
    const int begin = int(cache_.slots_within(cache_.bytes() - cost));
    unsigned char* copy = nullptr;
    const auto rc = cudaMallocHost(&copy, cost);
    if (rc == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return nullptr;
    }
    checked(rc);
    Segment part{cost, 0, begin, slots(), {}};
    part.copy.reset(copy);
    auto* device = cache_.device_slot(begin);
    checked(cudaMemcpy(copy, device, cost, cudaMemcpyDeviceToHost));
    checked(cudaMemset(device, 0, Guard));
    checked(cudaStreamSynchronize(nullptr));
    update_segment(part, false);
    loan_ = std::move(part);
    return device + Guard;
}

void Residency::reclaim() {
    if (!loan_.copy) throw std::logic_error("no prefill loan");
    checked(cudaMemcpy(cache_.device_slot(loan_.begin), loan_.copy.get(), loan_.mapped, cudaMemcpyHostToDevice));
    update_segment(loan_, true);
    loan_ = {};
}

void Residency::release_segment() {
    if (loan_.copy) throw std::logic_error("active prefill loan");
    if (!segmented() || !mapped()) throw std::logic_error("no mapped VRAM segment");
    const size_t keep = ((mapped()-1)/cache_.segment_bytes())*cache_.segment_bytes();
    const size_t bytes = shrink_cost();
    Segment part{mapped(), keep, int(cache_.slots_within(keep)), slots(), {}};
    if (bytes) {
        unsigned char* data = nullptr;
        checked(cudaMallocHost(&data, bytes));
        part.copy.reset(data);
        checked(cudaMemcpy(data, cache_.device_slot(part.begin), bytes, cudaMemcpyDeviceToHost));
    }
    // No allocation or CUDA operation is needed to fix up the maps after
    // unmapping. Even if handle release fails, an unmapped slot is a miss.
    released_.push_back(std::move(part));
    std::string err;
    bool ok = cache_.shrink(keep, err);
    if (mapped() == keep) update_segment(released_.back(), false);
    else released_.pop_back();
    if (!ok) throw std::runtime_error(err);
}

void Residency::restore_segment() {
    if (loan_.copy) throw std::logic_error("active prefill loan");
    if (released_.empty()) throw std::logic_error("no parked VRAM segment");
    const auto& part = released_.back();
    std::string err;
    if (!cache_.grow(part.mapped, err) || mapped() != part.mapped)
        throw std::runtime_error("cannot reclaim VRAM: " + err);
    const size_t bytes = cache_.bytes_of(part.end) - cache_.bytes_of(part.begin);
    if (bytes) {
        auto status = cudaMemcpy(cache_.device_slot(part.begin), part.copy.get(), bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            cache_.shrink(part.keep, err);
            checked(status);
        }
    }
    update_segment(part, true);
    released_.pop_back();
}

int Residency::observe(int layer, const int* ids, int count, cudaStream_t stream,
                       Helpers* helpers, int* peer_swaps, AdaptCopies* copies) {
    if (!adaptive_ || count == 0) return 0;
    auto& l = layers_.at(layer - first_);
    if (!l.bound || !ids || count < 0 || count > MaxBatch)
        throw std::invalid_argument("invalid M2 route batch");
    const bool can_swap_peer = helpers && peer_swaps && *peer_swaps > 0;
    if ((!l.plan.resident && !can_swap_peer) || l.plan.resident == l.plan.count) return 0;
    for (int t = 0; t < count; ++t) {
        l.heat.advance_tokens(1);
        for (int k = 0; k < Top; ++k) {
            int id = ids[t * Top + k];
            int total = l.plan.total ? l.plan.total : l.plan.count;
            if (id < 0 || id >= total) throw std::out_of_range("M2 expert ID");
            id -= l.plan.offset;
            if (id >= 0 && id < l.plan.count) l.heat.observe(id);
        }
    }
    // At most one replacement per group per batch. Counts persist across requests.
    l.pending += count;
    if (l.pending < period_) return 0;
    auto score = [&](int id) { return l.heat.score(id) + l.prior[id]; };
    l.pending = 0;
    int hot = -1, cold = -1, peer = -1;
    for (int id = 0; id < l.plan.count; ++id) {
        if (l.map.device[id]) {
            if (cold < 0 || score(id) < score(cold)) cold = id;
        } else if (!l.map.host[id]) {
            if (can_swap_peer && (peer < 0 || score(id) < score(peer))) peer = id;
        } else if (!l.staged[id] && !l.parked[id] && (hot < 0 || score(id) > score(hot))) {
            hot = id;
        }
    }
    // A file-tier pointer belongs to a staging buffer shared by all layers.
    // It cannot be swapped into the permanent host complement.
    const bool move_peer = peer >= 0 && (cold < 0 || score(peer) < score(cold));
    if (move_peer) cold = peer;
    if (hot < 0 || cold < 0 || score(hot) < score(cold) + margin_) return 0;

    return promote(layer, hot, cold, stream, move_peer ? helpers : nullptr, peer_swaps, copies);
}

void Residency::count_window(int layer, const int* ids, int rows) {
    auto& l = layers_.at(layer-first_);
    if (!adaptive_ || !l.plan.resident || l.plan.resident == l.plan.count) return;
    for (int j = 0; j < rows * Top; ++j) {
        const int id = ids[j] - l.plan.offset;
        if (id >= 0 && id < l.plan.count) l.usage[id] += 1.f;
    }
}

void Residency::rank_window(int layer, float decay, float min_gain, std::vector<Candidate>& options) {
    auto& l = layers_.at(layer-first_);
    if (!adaptive_ || !l.plan.resident || l.plan.resident == l.plan.count) return;
    // Same pairing as the blocking adaptive tier in generate.cpp. Two
    // observations qualify a miss. A helper or file slot has no permanent
    // host copy we can exchange here. Do not evict a parked row.
    using Score = std::pair<float, int>;
    std::array<Score, Experts> hot, cold;
    int h = 0, c = 0;
    for (int id = 0; id < l.plan.count; ++id) {
        const float value = l.usage[id];
        l.usage[id] *= decay;
        if (l.map.device[id]) cold[c++] = {value, id};
        else if (value >= 2 && l.map.host[id] && !l.staged[id] && !l.parked[id]) hot[h++] = {value, id};
    }
    const int pairs = std::min(h, c);
    if (!pairs) return;
    std::sort(hot.begin(), hot.begin()+h, [](auto a, auto b) { return a.first > b.first; });
    std::partial_sort(cold.begin(), cold.begin()+pairs, cold.begin()+c,
                      [](auto a, auto b) { return a.first < b.first; });
    for (int i = 0; i < pairs; ++i) {
        if (hot[i].first < cold[i].first + min_gain) break;
        options.push_back({hot[i].first-cold[i].first, layer, hot[i].second, cold[i].second, this, l.plan.bytes});
    }
}

void Residency::apply(const Candidate& swap, cudaStream_t stream, AdaptCopies* copies) {
    if (swap.owner != this) throw std::logic_error("invalid expert swap owner");
    promote(swap.layer, swap.hot, swap.cold, stream, nullptr, nullptr, copies);
}

int Residency::promote(int layer, int hot, int cold, cudaStream_t stream, Helpers* peer, int* peer_swaps, AdaptCopies* copies) {
    auto& l = layers_.at(layer-first_);
    if (hot < 0 || hot >= l.plan.count || cold < 0 || cold >= l.plan.count ||
        !l.map.host[hot] || l.parked[hot] || l.staged[hot] || (!peer && !l.map.device[cold]))
        throw std::logic_error("stale expert swap");
    // Keep one spare pinned slot per blob size. Save the outgoing expert first, then
    // recycle the promoted expert's former RAM slot as the next spare. No GGUF rereads.
    size_t bytes = l.plan.bytes;
    auto& scratch = scratch_[bytes];
    if (!scratch.allocation) {
        checked(cudaMallocHost(&scratch.allocation, bytes));
        scratch.free = scratch.allocation;
    }
    auto& map = l.map;
    if (peer) {
        // The helper uses another stream. Join the primary's last read
        // before the promoted RAM allocation can be recycled.
        if (copies) copies->join(stream);
        checked(cudaStreamSynchronize(stream));
        peer->swap(layer, cold+l.plan.offset, hot+l.plan.offset, scratch.free, map.host[hot], bytes);
        --*peer_swaps;
        map.host[cold] = scratch.free;
        scratch.free = const_cast<unsigned char*>(map.host[hot]);
        map.host[hot] = nullptr;
        return 1;
    }
    int slot = cache_.slot_of(layer, cold);
    if (slot < 0 || cache_.device_slot(slot) != map.device[cold] || cache_.slot_of(layer, hot) >= 0)
        throw std::runtime_error("M2 residency and slot table disagree");
    if (copies) stream = copies->after(stream);
    checked(cudaMemcpyAsync(scratch.free, map.device[cold], bytes, cudaMemcpyDeviceToHost, stream));
    std::string err;
    if (!cache_.fill_slot(slot, map.host[hot], stream, err, bytes)) throw std::runtime_error(err);
    if (!copies) checked(cudaStreamSynchronize(stream));
    cache_.replace(layer, cold, hot);
    map.host[cold] = scratch.free;
    scratch.free = const_cast<unsigned char*>(map.host[hot]);
    map.host[hot] = nullptr;
    map.device[hot] = map.device[cold];
    map.device[cold] = nullptr;
    return 1;
}
} // namespace mm2
