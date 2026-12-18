#include "residency.hpp"
#include "helpers.hpp"

#include <stdexcept>
#include <string>

namespace mm2 {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("M2 residency: ") + cudaGetErrorString(status));
}
} // namespace

Residency::~Residency() {
    if (gpu_ < 0) return;
    int old = -1;
    cudaGetDevice(&old);
    if (old != gpu_) cudaSetDevice(gpu_);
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

int Residency::observe(int layer, const int* ids, int count, cudaStream_t stream,
                       Helpers* helpers, int* peer_swaps) {
    if (!adaptive_ || count == 0) return 0;
    auto& l = layers_.at(layer - first_);
    if (!l.bound || !ids || count < 0 || count > Context)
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
        } else if (!l.staged[id] && (hot < 0 || score(id) > score(hot))) {
            hot = id;
        }
    }
    // A file-tier pointer belongs to a staging buffer shared by all layers.
    // It cannot be swapped into the permanent host complement.
    const bool move_peer = peer >= 0 && (cold < 0 || score(peer) < score(cold));
    if (move_peer) cold = peer;
    if (hot < 0 || cold < 0 || score(hot) < score(cold) + margin_) return 0;

    // Keep one spare pinned slot per blob size. Save the outgoing expert first, then
    // recycle the promoted expert's former RAM slot as the next spare. No GGUF rereads.
    size_t bytes = l.plan.bytes;
    auto& scratch = scratch_[bytes];
    if (!scratch.allocation) {
        checked(cudaMallocHost(&scratch.allocation, bytes));
        scratch.free = scratch.allocation;
    }
    auto& map = l.map;
    if (move_peer) {
        // The helper uses another stream. Join the primary's last read
        // before the promoted RAM allocation can be recycled.
        checked(cudaStreamSynchronize(stream));
        helpers->swap(layer, cold+l.plan.offset, hot+l.plan.offset, scratch.free, map.host[hot], bytes);
        --*peer_swaps;
        map.host[cold] = scratch.free;
        scratch.free = const_cast<unsigned char*>(map.host[hot]);
        map.host[hot] = nullptr;
        return 1;
    }
    int slot = cache_.slot_of(layer, cold);
    if (slot < 0 || cache_.device_slot(slot) != map.device[cold] || cache_.slot_of(layer, hot) >= 0)
        throw std::runtime_error("M2 residency and slot table disagree");
    checked(cudaMemcpyAsync(scratch.free, map.device[cold], bytes, cudaMemcpyDeviceToHost, stream));
    std::string err;
    if (!cache_.fill_slot(slot, map.host[hot], stream, err, bytes)) throw std::runtime_error(err);
    checked(cudaStreamSynchronize(stream));
    cache_.replace(layer, cold, hot);
    map.host[cold] = scratch.free;
    scratch.free = const_cast<unsigned char*>(map.host[hot]);
    map.host[hot] = nullptr;
    map.device[hot] = map.device[cold];
    map.device[cold] = nullptr;
    return 1;
}
} // namespace mm2
