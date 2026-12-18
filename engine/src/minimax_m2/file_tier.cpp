#include "file_tier.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/turbo_ssd.hpp"
#include <cmath>
#include <span>

#include <algorithm>
#include <bit>
#include <bitset>
#include <stdexcept>

namespace mm2 {
namespace {
void checked(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
} // namespace

struct FileTier::Impl final : strata::core::ExpertSource {
    struct Entry { int row = -1; size_t offset = 0, bytes = 0; };
    struct Layer { std::array<Entry, Experts> entries; size_t bytes = 0; };
    const int first;
    std::vector<Layer> layers;
    std::vector<strata::core::FileExpertSource::RoleRow> directory;
    std::vector<std::string> files;
    size_t total = 0, peak = 0;
    uint8_t* buffer = nullptr;
    float* input = nullptr;
    strata::core::FileExpertSource source;
    std::unique_ptr<strata::core::RouterLookahead> ahead;

    Impl(int start, int end) : first(start), layers(end - start) {}
    ~Impl() override {
        ahead.reset();
        if (input) cudaFreeHost(input);
        if (buffer) cudaFreeHost(buffer);
    }

    // RouterLookahead submits local layer numbers and global router IDs.
    // A prediction can only warm file pages, never choose a model route.
    bool warms() const override { return true; }
    const uint8_t* blob(int64_t layer, int64_t id) override {
        const auto& entry = layers.at(layer).entries.at(id);
        return entry.row < 0 ? nullptr : buffer + entry.offset;
    }
    void warm(int64_t layer, const int64_t* ids, int64_t n) override {
        const auto& l = layers.at(layer);
        const int64_t zero = 0;
        for (int64_t k = 0; k < n; ++k) {
            const int row = l.entries.at(ids[k]).row;
            if (row >= 0) source.warm(row, &zero, 1);
        }
    }
};

FileTier::FileTier(int first, int end) {
    if (first < 0 || first >= end || end > Layers) throw std::invalid_argument("invalid file tier range");
    impl_ = std::make_unique<Impl>(first, end);
}
FileTier::~FileTier() = default;

void FileTier::add(int layer, int id, const Triplet& offsets, const Triplet& bytes, const Shards& shards) {
    auto& p = *impl_;
    auto& l = p.layers.at(layer - p.first);
    auto& e = l.entries.at(id);
    if (p.buffer || e.row >= 0) throw std::invalid_argument("invalid duplicate or late file expert");
    strata::core::FileExpertSource::RoleRow row{};
    for (int r = 0; r < 3; ++r) {
        if (!bytes[r] || bytes[r] > size_t(-1) - p.total) throw std::invalid_argument("invalid file expert size");
        row[r] = {offsets[r], bytes[r]};
        p.total += bytes[r];
        e.bytes += bytes[r];
    }
    e.row = int(p.directory.size());
    e.offset = l.bytes;
    l.bytes += e.bytes;
    p.peak = std::max(p.peak, l.bytes);
    p.directory.push_back(row);
    p.files.insert(p.files.end(), shards.begin(), shards.end());
}
size_t FileTier::staging_bytes() const { return impl_->peak; }
size_t FileTier::total_bytes() const { return impl_->total; }
size_t FileTier::warmed() const { return impl_->source.warmed(); }

void FileTier::open(const std::string& path) {
    auto& p = *impl_;
    if (p.buffer) throw std::logic_error("file tier already open");
    std::string reason;
    if (!p.source.open_sparse_gguf(path, p.directory, reason, p.files)) throw std::runtime_error(reason);
    checked(cudaMallocHost(&p.buffer, p.peak));
}

uint8_t* FileTier::staging(int layer, int id) const {
    return const_cast<uint8_t*>(impl_->blob(layer - impl_->first, id));
}

void FileTier::predict(int k, const std::vector<float*>& routers) {
    auto& p = *impl_;
    if (k < 1 || k > Experts || !p.buffer || p.ahead || routers.size() != p.layers.size())
        throw std::invalid_argument("invalid lookahead configuration");
    std::vector<std::vector<uint16_t>> bf16(routers.size());
    std::vector<float> row(Experts * Hidden);
    for (size_t l = 0; l < routers.size(); ++l) {
        checked(cudaMemcpy(row.data(), routers[l], row.size()*sizeof(float), cudaMemcpyDeviceToHost));
        bf16[l].resize(row.size());
        for (size_t j = 0; j < row.size(); ++j)
            bf16[l][j] = uint16_t(std::bit_cast<uint32_t>(row[j]) >> 16);
    }
    checked(cudaMallocHost(&p.input, Top * Hidden * sizeof(float)));
    p.ahead = std::make_unique<strata::core::RouterLookahead>();
    std::string reason;
    if (!p.ahead->start(std::move(bf16), Hidden, Experts, k, &p, reason))
        throw std::runtime_error(reason);
}

void FileTier::stage_input(const float* norm, int rows, cudaStream_t stream) {
    if (impl_->input)
        checked(cudaMemcpyAsync(impl_->input, norm, std::min(rows, Top) * Hidden * sizeof(float),
                                cudaMemcpyDeviceToHost, stream));
}

bool FileTier::turbo(int layer, const int* ids, float* weights, float threshold, std::bitset<Experts>& dropped) const {
    const auto& l = impl_->layers.at(layer - impl_->first);
    if (!l.bytes) return false;
    // prune_experts may repeat an ID with zero weight. Charge its slab once.
    double mass[Experts]{}, total = 0, covered = 0;
    int cold[Top], count = 0;
    std::bitset<Experts> seen;
    for (int k = 0; k < Top; ++k) {
        const int id = ids[k];
        const auto& entry = l.entries.at(id);
        if (dropped[id]) continue;
        if (!std::isfinite(weights[k]) || weights[k] < 0) throw std::runtime_error("invalid routing weight");
        total += weights[k];
        if (entry.row < 0) covered += weights[k];
        else {
            if (!seen[id]) cold[count++] = id;
            seen.set(id);
            mass[id] += weights[k];
        }
    }
    if (!count || !(total > 0)) return false;
    // Match the tier store's ID ordering before sorting by mass.
    std::span<int> missing(cold, count);
    std::sort(missing.begin(), missing.end());
    size_t keep = strata::core::cover_missing(missing, mass, total, threshold, covered);
    if (keep == missing.size() || !(covered > 0)) return false;
    std::bitset<Experts> skip;
    for (int id : missing.subspan(keep)) skip.set(id);
    const double scale = total / covered;
    for (int k = 0; k < Top; ++k)
        if (!dropped[ids[k]]) weights[k] = skip[ids[k]] ? 0.f : float(weights[k] * scale);
    dropped |= skip;
    return true;
}

FileTier::Reads FileTier::load(int layer, const int* ids, int rows, const std::bitset<Experts>& dropped) {
    auto& p = *impl_;
    if (!p.buffer || rows <= 0 || rows > MaxBatch) throw std::logic_error("invalid file tier request");
    const int local = layer - p.first;
    const auto& l = p.layers.at(local);
    if (p.ahead) p.ahead->submit(local, p.input, std::min(rows, Top), nullptr);
    Reads stats;
    if (!l.bytes) return stats;

    // The route copy has joined the previous layer's reads on this stage.
    // Every requested expert gets a distinct slice until the next layer.
    std::bitset<Experts> selected;
    for (int i = 0; i < rows * Top; ++i) selected.set(ids[i]);
    int32_t physical[Experts], zero[Experts]{};
    uint8_t* dst[Experts];
    for (int id = 0; id < Experts; ++id) {
        const auto& e = l.entries[id];
        if (e.row < 0 || !selected[id] || dropped[id]) continue;
        physical[stats.blobs] = e.row;
        dst[stats.blobs++] = p.buffer + e.offset;
        stats.bytes += e.bytes;
    }
    if (stats.blobs && !p.source.copy_blobs(physical, zero, dst, stats.blobs))
        throw std::runtime_error("reading a cold expert from the model failed");
    return stats;
}
} // namespace mm2
