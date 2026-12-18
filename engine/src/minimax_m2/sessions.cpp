#include "sessions.hpp"
#include "sampler.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace mm2 {
namespace core = strata::core;
namespace {
constexpr size_t MiB = 1ull << 20;
constexpr int Tile = 2048;
constexpr size_t TailSize = sizeof(int) + Vocab*sizeof(float);
static_assert(sizeof(int) == 4);

void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

std::string message(std::string s) {
    for (char& c : s) if (c == '\r' || c == '\n') c = ' ';
    return s.empty() ? "session operation failed" : s;
}
} // namespace

Sessions::Sessions(SessionConfig config, int stride, Kv mode, Planes planes, std::function<size_t()> available,
                   const std::vector<core::SessionModelFile>& files, const std::string& arithmetic)
    : config_(config), stride_(stride), mode_(mode), planes_(planes), available_(std::move(available)),
      cache_(config.budget, config.slots, config.min_tokens),
      geometry_{Layers, Hidden, Head, Q, KV, KVGroup, Vocab, stride, int(mode), Tile},
      buffer_(kv_words(std::min(stride, Tile), mode)*2) {
    if (!config.files) return;
    core::SessionIdentityBuilder h(0);
    h.str("format", "MiniMax-M2-CUDA-v1");
    h.str("engine", STRATA_VERSION);
    h.bytes("geometry", geometry_.data(), sizeof(geometry_));
    h.str("arithmetic", arithmetic);
    identity_.config = h.digest();
    std::string why;
    if (files.empty() || !core::session_model_fingerprint(files, identity_.model, why))
        throw std::runtime_error("cannot identify model for session files: " + why);
}

size_t Sessions::estimate(size_t tokens) const {
    return kv_words(int(tokens), mode_)*2*Layers + tokens*sizeof(int) + TailSize + MiB;
}

bool Sessions::admit(size_t bytes) const {
    const auto room = available_();
    return room > config_.min_free && bytes <= room-config_.min_free;
}

// Each layer's compact cells go in one segmented ConversationBuffer. The
// final tile stores only valid tokens. Never save unused GPU allocation bytes.
void Sessions::transfer(Snapshot& image, bool save) {
    const int n = int(image.live.ids.size());
    for (int i = 0; i < Layers; ++i) {
        const auto& l = planes_[i];
        if (!l.host) checked(cudaSetDevice(l.card));
        auto& kv = image.kv[i];
        if (save) {
            kv.format = int(mode_);
            kv.cells = n;
            kv.heads = KV/Head;
            kv.head_dim = Head;
            kv.page_size = Tile;
            kv.k.resize_for_overwrite(kv_words(n, mode_)*2);
        }
        for (int start = 0; start < n; start += Tile) {
            const int rows = std::min(Tile, n-start);
            const size_t bytes = kv_words(rows, mode_)*2;
            const size_t off = kv_words(start, mode_)*2;
            auto move = [&] {
                if (save)
                    copy_kv_rows(mode_, buffer_.data(), rows, 0, l.host ? l.host : l.device, stride_, start,
                                 rows, l.host ? cudaMemcpyHostToHost : cudaMemcpyDeviceToHost, l.stream);
                else
                    copy_kv_rows(mode_, l.host ? l.host : l.device, stride_, start, buffer_.data(), rows, 0,
                                 rows, l.host ? cudaMemcpyHostToHost : cudaMemcpyHostToDevice, l.stream);
                if (!l.host) checked(cudaStreamSynchronize(l.stream));
            };
            if (save) move();
            if (!kv.k.visit(off, bytes, [&](uint8_t* p, size_t count, size_t at) {
                    auto* slice = buffer_.data() + (at-off);
                    if (save) std::memcpy(p, slice, count);
                    else std::memcpy(slice, p, count);
                    return true;
                })) throw std::logic_error("short MiniMax KV snapshot");
            if (!save) move();
        }
    }
}

Sessions::Snapshot Sessions::capture(const History& live) {
    Snapshot image;
    image.geometry = geometry_;
    image.layer_hi = Layers;
    image.cvec = false;
    image.live.ids = live.ids;
    // An exact retry needs the pre-penalty logits, even after the first
    // generation overwrote the answer suffix. No prompts are re-tokenized.
    if (live.prompt_length > 0 && live.prompt_length <= int(live.ids.size()) && live.prompt_scores.size() == Vocab) {
        image.live.tails.resize(TailSize);
        std::memcpy(image.live.tails.data(), &live.prompt_length, sizeof(int));
        std::memcpy(image.live.tails.data()+sizeof(int), live.prompt_scores.data(), Vocab*sizeof(float));
    }
    image.kv.resize(Layers);
    transfer(image, true);
    return image;
}

bool Sessions::validate(const Snapshot& image) const {
    const auto& state = image.live;
    const int n = int(state.ids.size());
    if (n < 1 || n > stride_ || image.geometry != geometry_ || image.layer_lo || image.layer_hi != Layers ||
        image.cvec || !state.imgs.empty() || !state.gdn.empty() || !state.ple.empty() || !state.dead.empty() ||
        !state.block_pos.empty() || !image.checkpoints.empty() || image.kv.size() != Layers) return false;
    for (auto id : state.ids) if (id < 0 || id >= Sampler::TokenCount) return false;
    if (!state.tails.empty()) {
        if (state.tails.size() != TailSize) return false;
        int prompt;
        std::memcpy(&prompt, state.tails.data(), sizeof(int));
        if (prompt < 1 || prompt > n) return false;
        for (int i = 0; i < Vocab; ++i) {
            float logit;
            std::memcpy(&logit, state.tails.data() + sizeof(int) + i*sizeof(float), sizeof(float));
            if (!std::isfinite(logit)) return false;
        }
    }
    for (const auto& k : image.kv)
        if (k.cells != n || k.format != int(mode_) || k.heads != KV/Head || k.head_dim != Head ||
            k.page_size != Tile || k.k.size() != kv_words(n, mode_)*2 || k.v.size() ||
            k.k_scale.size() || k.v_scale.size() || k.pooled.size() || k.pooled_rows || k.idx_dim) return false;
    return true;
}

void Sessions::activate(Snapshot& image, History& live) {
    History incoming;
    if (!image.live.tails.empty()) {
        incoming.prompt_scores.resize(Vocab);
        std::memcpy(&incoming.prompt_length, image.live.tails.data(), sizeof(int));
        std::memcpy(incoming.prompt_scores.data(), image.live.tails.data()+sizeof(int), Vocab*sizeof(float));
    }
    transfer(image, false);
    incoming.ids = std::move(image.live.ids);
    live = std::move(incoming);
}

void Sessions::park(const History& live) {
    const auto n = live.ids.size();
    if (!cache_.enabled() || !n || !cache_.wants(n) || cache_.holds(live.ids, {}, false)) return;
    const size_t bytes = estimate(n);
    if (!cache_.make_room(bytes) || !admit(bytes)) return;
    try {
        cache_.put(capture(live));
    } catch (const std::bad_alloc&) {
        std::cerr << "MiniMax: skipped parking due to RAM pressure\n";
    }
}

void Sessions::select(const std::vector<int>& prompt, History& live) {
    if (!cache_.enabled()) return;
    const int common = live.common(prompt);
    const auto best = cache_.best_attention_prefix(prompt);
    if (best.tokens > common) {
        auto incoming = cache_.take(best.index);
        park(live);
        activate(incoming, live);
    } else if (live.ids.size() > size_t(common + config_.rewind)) {
        park(live);
    }
}

bool Sessions::command(const std::string& line, History& live, std::ostream& out) {
    const bool save = line.starts_with("SAVE ");
    if (!save && !line.starts_with("RESTORE ")) return false;
    const std::string path = line.substr(save ? 5 : 8);
    const auto start = std::chrono::steady_clock::now();
    core::SessionStatus status;
    auto error = [&](core::SessionError code, const std::string& why) {
        out << "SERR " << core::session_error_name(code) << " " << int(status.published)
            << " " << message(why) << std::endl;
        return true;
    };
    auto progress = [&](uint64_t done, uint64_t total) {
        out << "SESSION " << done << ' ' << total << std::endl;
    };
    if (path.empty() || !config_.files) return error(core::SessionError::invalid, "session files disabled or empty path");
    std::string why;
    size_t bytes = 0;
    try {
        if (save) {
            if (live.ids.empty()) return error(core::SessionError::invalid, "no active conversation");
            if (!admit(estimate(live.ids.size())+16*MiB))
                return error(core::SessionError::memory, "not enough RAM to save");
            auto image = capture(live);
            core::SessionWriteOptions options;
            options.progress = progress;
            options.min_free_bytes = 64*MiB;
            if (!core::session_file_write(path, image, identity_, bytes, why, options, &status))
                return error(status.error, why);
        } else {
            Snapshot image;
            core::SessionReadLimits limits;
            limits.max_file_bytes = estimate(stride_);
            limits.max_tokens = stride_;
            limits.max_checkpoints = 0;
            limits.max_kv_layers = Layers;
            limits.geometry = geometry_;
            limits.layer_range = {0, Layers};
            limits.max_state_bytes = {0, 0, TailSize, 0, 0};
            limits.max_kv_bytes.resize(Layers, {kv_words(stride_, mode_)*2, 0, 0, 0, 0});
            limits.admit = [&](uint64_t need, std::string& reason) {
                if (admit(need)) return true;
                reason = "not enough RAM to restore";
                return false;
            };
            limits.progress = progress;
            if (!core::session_file_read(path, identity_, image, bytes, why, limits, &status))
                return error(status.error, why);
            if (!validate(image)) return error(core::SessionError::invalid, "invalid MiniMax session payload");
            park(live);
            activate(image, live);
        }
    } catch (const std::bad_alloc&) {
        return error(core::SessionError::memory, "out of memory processing session");
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
    out << (save ? "SAVED " : "RESTORED ") << live.ids.size() << " " << bytes << " " << ms << std::endl;
    return true;
}
} // namespace mm2
