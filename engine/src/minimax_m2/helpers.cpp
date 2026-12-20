#include "helpers.hpp"
#include "host_memory.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/core/peer_experts.hpp"
#include <algorithm>
#include <iostream>
#include <mutex>
#include <stdexcept>

namespace mm2 {
namespace {
constexpr size_t MiB = 1ull << 20;
constexpr size_t Row = Hidden * sizeof(float);
using Byte = uint8_t;

void checked(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct On {
    int prev;
    explicit On(int device) {
        checked(cudaGetDevice(&prev));
        if (prev != device) checked(cudaSetDevice(device));
    }
    ~On() { cudaSetDevice(prev); }
};

// Each card has one stream for transfers that must not serialize the
// layer's main compute stream. Host fallback storage is portable.
struct Storage {
    int device = -1;
    cudaStream_t stream = nullptr;
    std::vector<void*> gpu, host;
    void init(int d) {
        device = d;
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    template<class T> T* get(size_t count, bool pinned = false) {
        if (count == 0) return nullptr;
        T* ptr = nullptr;
        if (pinned) checked(cudaHostAlloc(&ptr, count*sizeof(T), cudaHostAllocPortable));
        else checked(cudaMalloc(&ptr, count*sizeof(T)));
        (pinned ? host : gpu).push_back(ptr);
        return ptr;
    }
    ~Storage() {
        int prev = -1;
        if (device < 0 || cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        if (stream) cudaStreamDestroy(stream);
        for (auto p : gpu) cudaFree(p);
        for (auto p : host) cudaFreeHost(p);
        cudaSetDevice(prev);
    }
};

struct Helper : Storage {
    strata::core::ExpertCache cache;
    BatchMoe moe;
    std::vector<std::pair<int,int>> chosen;
    std::vector<int64_t> sizes;
    size_t budget = 0;
    float *x = nullptr, *result = nullptr, *weights = nullptr;
    int* indices = nullptr;
    ~Helper() {
        int prev = -1;
        if (device < 0 || cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        cache.close();
        cudaSetDevice(prev);
    }
    Byte* ptr(int layer, int id) {
        const int slot = cache.slot_of(layer, id);
        if (slot < 0) throw std::logic_error("helper owner and expert cache disagree");
        return cache.device_slot(slot);
    }
};

struct Stage : Storage {
    std::array<bool, HelperConfig::Max> direct{};
    bool host_path = false;
    float *input = nullptr, *weights = nullptr, *bounce = nullptr, *result = nullptr, *partial = nullptr;
    int *indices = nullptr, *host_indices = nullptr;
    Byte* prefill = nullptr;
    std::array<Byte, Experts> local{};
    BatchMoe::Locations fetched{};
    struct Copy { int offset, size; };
    std::array<Copy, HelperConfig::Max> copies{};
};

} // namespace

int HelperConfig::configure(int visible) {
    if (visible < 1 || visible > int(slots.size())) throw std::invalid_argument("expected one to six visible GPUs");
    if (peer >= 0) {
        if (peer < 1 || peer != visible-1 || reduce || std::any_of(slots.begin(), slots.end(), [](int n) { return n; }))
            throw std::invalid_argument("--peer-device must be the last visible GPU, separate from helper caches");
        slots[peer] = peer_slots ? peer_slots : -1;
    } else if (peer_slots || prefill_rows >= 0 || adapt >= 0) {
        throw std::invalid_argument("peer limits need --peer-device");
    }
    int stages = visible;
    while (stages && slots[stages-1]) --stages;
    if (!stages || visible-stages > Max || (reduce && visible == stages))
        throw std::invalid_argument("choose at least one layer GPU and up to three helpers");
    for (int i = 0; i < int(slots.size()); ++i)
        if (slots[i] && (i < stages || i >= visible))
            throw std::invalid_argument("helper GPUs must be the final devices in the visible list");
    return stages;
}

struct Helpers::Impl {
    HelperConfig config;
    int count = 0, primary = 0, capacity = 0;
    Helper helpers[HelperConfig::Max];
    Stage stages[6];
    std::mutex mutex;
    std::array<std::array<Byte, Experts>, Layers> owner{};
    size_t next = 0, fallback = 0;
    std::array<size_t, Layers> stage_bytes{};
    size_t device_budget() const { return capacity * Top * (Row + sizeof(int)) + Row; }
    size_t host_budget() const {
        size_t total = 0;
        for (int i = 0; i < primary; ++i) {
            total += capacity * Top * sizeof(int) + fallback;
            if (stages[i].host_path) total += (Top+1)*capacity*Row + Top*sizeof(float);
        }
        return total;
    }
};

Helpers::Helpers(HelperConfig config, int stages, int visible, int capacity, size_t biggest, bool fast, int sm)
    : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    p.config = config;
    p.primary = stages;
    p.count = visible - stages;
    p.capacity = capacity;
    if (p.count < 1 || p.count > HelperConfig::Max || stages < 1 || visible > 6)
        throw std::invalid_argument("invalid expert helper count");
    for (int h = 0; h < p.count; ++h) {
        auto& gpu = p.helpers[h];
        const int device = stages+h;
        On on(device);
        cudaDeviceProp prop{};
        checked(cudaGetDeviceProperties(&prop, device));
        if (prop.major*10 + prop.minor != sm) throw std::runtime_error("wrong CUDA architecture on helper GPU");
        gpu.init(device);
        // Only resident experts run on this card. No weight staging is needed.
        gpu.moe.init(capacity, gpu.get<Byte>(1), biggest, fast);
        gpu.x = gpu.get<float>(capacity * Hidden);
        gpu.result = gpu.get<float>(capacity * Top * Hidden);
        gpu.weights = gpu.get<float>(Top);
        gpu.indices = gpu.get<int>(capacity * Top);
        for (int d = 0; d < stages; ++d) {
            auto& stage = p.stages[d];
            stage.direct[h] = strata::core::connect_peer(d, device);
            stage.host_path |= !stage.direct[h];
            std::cerr << "expert_link primary=" << d << " helper=" << device
                      << " direct=" << stage.direct[h] << "\n";
        }
        size_t free = 0, total = 0;
        checked(cudaMemGetInfo(&free, &total));
        free = DeviceBudget{}.limit(device, free);
        const size_t reserve = MiB * config.reserve_mib;
        gpu.budget = free > reserve ? free-reserve : 0;
    }
}
Helpers::~Helpers() = default;

bool Helpers::claim(int layer, int id, size_t bytes) {
    auto& p = *impl_;
    if (p.owner.at(layer).at(id)) throw std::logic_error("duplicate helper expert");
    const auto aligned = (bytes+255) & ~size_t(255);
    const int first = p.config.by_layer ? layer*p.count/Layers : int(p.next++ % p.count);
    for (int j = 0; j < p.count; ++j) {
        const int h = (first+j)%p.count;
        auto& gpu = p.helpers[h];
        const int limit = p.config.slots[gpu.device];
        if (aligned > gpu.budget || (limit > 0 && int(gpu.chosen.size()) >= limit)) continue;
        gpu.budget -= aligned;
        gpu.sizes.push_back(bytes);
        gpu.chosen.emplace_back(layer, id);
        p.owner[layer][id] = Byte(h+1);
        if (p.config.prefill_rows >= 0)
            p.fallback = std::max(p.fallback, p.stage_bytes[layer] += bytes);
        return true;
    }
    return false;
}

std::span<const Byte> Helpers::owners(int layer) const { return impl_->owner.at(layer); }
size_t Helpers::host_bytes() const { return impl_->host_budget(); }
size_t Helpers::gpu_bytes() const { return impl_->device_budget(); }

void Helpers::open() {
    auto& p = *impl_;
    for (int d = 0; d < p.primary; ++d) {
        On on(d);
        auto& stage = p.stages[d];
        stage.init(d);
        stage.result = stage.get<float>(p.capacity*Top*Hidden);
        stage.partial = stage.get<float>(Hidden);
        stage.indices = stage.get<int>(p.capacity*Top);
        stage.host_indices = stage.get<int>(p.capacity*Top, true);
        stage.prefill = stage.get<Byte>(p.fallback, true);
        if (stage.host_path) {
            stage.input = stage.get<float>(p.capacity*Hidden, true);
            stage.weights = stage.get<float>(Top, true);
            stage.bounce = stage.get<float>(p.capacity*Top*Hidden, true);
        }
    }
    for (int h = 0; h < p.count; ++h) {
        auto& gpu = p.helpers[h];
        if (gpu.chosen.empty()) continue;
        On on(gpu.device);
        std::string err;
        if (!gpu.cache.open_sized(gpu.sizes, Layers, Experts, err)) throw std::runtime_error(err);
        checked(cudaStreamSynchronize(nullptr));
        int slot = 0;
        for (auto [i, e] : gpu.chosen)
            if (gpu.cache.admit(i, e) != slot++) throw std::logic_error("helper slot order changed");
    }
}

void Helpers::upload(int layer, int id, size_t offset, const Byte* data, size_t bytes) {
    auto& p = *impl_;
    auto& gpu = p.helpers[p.owner.at(layer).at(id)-1];
    On on(gpu.device);
    const int slot = gpu.cache.slot_of(layer,id);
    if (slot < 0 || offset+bytes > gpu.cache.slot_capacity(slot)) throw std::logic_error("helper slot overflow");
    checked(cudaMemcpy(gpu.ptr(layer,id)+offset, data, bytes, cudaMemcpyHostToDevice));
}

void Helpers::begin(BatchMoe::Partition& part, int layer, int primary, std::span<const BatchMoe::Range> ranges,
                    const float* x, const float* weights, const int* ids, int rows, bool prompt) {
    auto& p = *impl_;
    if (rows < 1 || rows > p.capacity || primary < 0 || primary >= p.primary)
        throw std::invalid_argument("invalid helper batch");
    auto& stage = p.stages[primary];
    stage.local = p.owner.at(layer);
    part.owners = stage.local.data();
    int count[Experts]{};
    bool active = false;
    for (int t = 0; t < rows*Top; ++t) {
        const int id = ids[t];
        if (id < 0 || id >= Experts) throw std::out_of_range("invalid helper expert ID");
        if (stage.local[id]) {
            ++count[id];
            active = true;
        }
    }
    if (!active) return;
    // Pipelined stages share the helpers. Hold the workspaces until all
    // rows have reached this stage's private output buffers.
    auto lease = std::make_shared<std::unique_lock<std::mutex>>(p.mutex);
    if (prompt && p.config.prefill_rows >= 0) {
        int left = p.config.prefill_rows, offset = 0;
        auto* cursor = stage.prefill;
        stage.fetched.fill(nullptr);
        for (const auto& group : ranges) {
            for (int e = 0; e < group.count; ++e) {
                const int id = offset+e;
                if (!count[id]) continue;
                if (count[id] <= left) { left -= count[id]; continue; }
                // An expert stays whole. Above the peer work cap the
                // layer GPU runs it from a staged copy of the weights.
                auto& gpu = p.helpers[stage.local[id]-1];
                On on(gpu.device);
                checked(cudaMemcpy(cursor, gpu.ptr(layer,id), group.layout.bytes, cudaMemcpyDeviceToHost));
                stage.local[id] = 0;
                stage.fetched[id] = cursor;
                cursor += group.layout.bytes;
            }
            offset += group.count;
        }
        part.fetched = stage.fetched.data();
    }
    const bool reduce = !prompt && rows == 1 && p.config.reduce;
    int ranks = 0, returned = 0;
    bool copied = false;
    stage.copies.fill({});
    for (int h = 0; h < p.count; ++h) {
        const int first = ranks;
        for (int r = 0; r < rows*Top; ++r)
            if (stage.local[ids[r]] == h+1) stage.host_indices[ranks++] = r;
        const int n = ranks-first;
        if (!n) continue;
        auto& gpu = p.helpers[h];
        if (!stage.direct[h] && !copied) {
            checked(cudaMemcpyAsync(stage.input, x, rows*Row, cudaMemcpyDeviceToHost, stage.stream));
            if (reduce) checked(cudaMemcpyAsync(stage.weights, weights, Top*sizeof(float),
                                                cudaMemcpyDeviceToHost, stage.stream));
            checked(cudaStreamSynchronize(stage.stream));
            copied = true;
        }
        On on(gpu.device);
        if (stage.direct[h]) {
            checked(cudaMemcpyPeerAsync(gpu.x, gpu.device, x, primary, rows*Row, gpu.stream));
            if (reduce) checked(cudaMemcpyPeerAsync(gpu.weights, gpu.device, weights, primary,
                                                    Top*sizeof(float), gpu.stream));
        } else {
            checked(cudaMemcpyAsync(gpu.x, stage.input, rows*Row, cudaMemcpyHostToDevice, gpu.stream));
            if (reduce) checked(cudaMemcpyAsync(gpu.weights, stage.weights, Top*sizeof(float),
                                                cudaMemcpyHostToDevice, gpu.stream));
        }
        checked(cudaMemcpyAsync(gpu.indices, stage.host_indices+first, n*sizeof(int),
                                cudaMemcpyHostToDevice, gpu.stream));

        std::array<BatchMoe::Locations, BatchMoe::MaxGroups> locations{};
        BatchMoe::Locations empty{};
        std::vector<BatchMoe::Range> tasks;
        int offset = 0;
        for (const auto& group : ranges) {
            auto& dest = locations.at(tasks.size());
            for (int id = 0; id < group.count; ++id)
                if (count[offset+id] && stage.local[offset+id] == h+1)
                    dest[id] = gpu.ptr(layer,offset+id);
            tasks.push_back({group.layout, dest, empty, group.count});
            offset += group.count;
        }
        BatchMoe::Partition own;
        own.owners = stage.local.data();
        own.here = h+1;
        const auto stats = gpu.moe.run_groups(tasks, gpu.x, ids, nullptr, nullptr, rows, gpu.stream, nullptr, &own);
        if (int(stats.peer)+n != rows*Top || stats.uploads) throw std::logic_error("inconsistent helper routes");
        pack_peer(gpu.moe.workspace().data(), gpu.indices, n, gpu.result, reduce ? gpu.weights : nullptr, gpu.stream);
        const int result_rows = reduce ? 1 : n;
        stage.copies[h] = {returned, result_rows};
        if (stage.direct[h])
            checked(cudaMemcpyPeerAsync(stage.result + returned*Hidden, primary, gpu.result, gpu.device,
                                        result_rows*Row, gpu.stream));
        else
            checked(cudaMemcpyAsync(stage.bounce + returned*Hidden, gpu.result, result_rows*Row,
                                    cudaMemcpyDeviceToHost, gpu.stream));
        returned += result_rows;
    }
    if (!ranks) return;
    if (reduce) part.partial = stage.partial;
    part.collect = [lease, &p, &stage, ranks, returned, reduce](float* parts, cudaStream_t stream) {
        checked(cudaMemcpyAsync(stage.indices, stage.host_indices, ranks*sizeof(int), cudaMemcpyHostToDevice, stream));
        for (int h = 0; h < p.count; ++h) {
            auto [at, size] = stage.copies[h];
            if (!size) continue;
            auto& gpu = p.helpers[h];
            {
                On on(gpu.device);
                checked(cudaStreamSynchronize(gpu.stream));
            }
            if (!stage.direct[h])
                checked(cudaMemcpyAsync(stage.result+at*Hidden, stage.bounce+at*Hidden, size*Row,
                                        cudaMemcpyHostToDevice, stream));
        }
        lease->unlock();
        unpack_peer(stage.result, stage.indices, ranks, parts, reduce ? stage.partial : nullptr, returned, stream);
    };
}

bool Helpers::swap(int layer, int old_id, int new_id, Byte* outgoing, const Byte* incoming, size_t bytes) {
    auto& p = *impl_;
    std::lock_guard guard(p.mutex);
    auto& owners = p.owner.at(layer);
    if (!owners.at(old_id) || owners.at(new_id)) throw std::logic_error("invalid helper swap");
    auto& gpu = p.helpers[owners[old_id]-1];
    On on(gpu.device);
    const int slot = gpu.cache.slot_of(layer, old_id);
    if (slot < 0 || gpu.cache.slot_capacity(slot) < bytes) throw std::logic_error("helper swap exceeds slot size");
    checked(cudaMemcpyAsync(outgoing, gpu.cache.device_slot(slot), bytes, cudaMemcpyDeviceToHost, gpu.stream));
    std::string reason;
    if (!gpu.cache.fill_slot(slot, incoming, gpu.stream, reason, bytes)) throw std::runtime_error(reason);
    checked(cudaStreamSynchronize(gpu.stream));
    gpu.cache.replace(layer, old_id, new_id);
    std::swap(owners[old_id], owners[new_id]);
    return true;
}
} // namespace mm2
