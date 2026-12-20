// MiniMax M2.7 shape engine for UD-Q4_K_M and mixed-width RP expert packs.
#include "environment.hpp"
#include "host_memory.hpp"
#include "batch_moe.hpp"
#include "prompt_buffers.hpp"
#include "cpu_experts.hpp"
#include "decode_graph.hpp"
#include "decode_rows.hpp"
#include "strata/core/serve_input.hpp"
#include "strata/program/adapt_decay.hpp"
#include "strata/core/expert_source.hpp"
#include "dense.hpp"
#ifdef MM2_EXPERT_OFFSETS
#include "expert_offsets.hpp"
#endif
#include "layer_split.hpp"
#include "lookup.hpp"
#include "file_tier.hpp"
#include "helpers.hpp"
#include "gpu_sampler.hpp"
#include <bitset>
#include "kv_storage.hpp"
#include "ling32_kernels.hpp"
#include "ops.hpp"
#include "residency.hpp"
#include "profile.hpp"
#include "routes.hpp"
#include "sampler.hpp"
#include "sessions.hpp"
#include "trial_map.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "rope.hpp"
#include "usage.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace mm2 {
namespace K = strata::kernels;
using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
#ifndef MM2_BUILD_ARCH
#define MM2_BUILD_ARCH 75
#endif
constexpr size_t MiB = 1ull << 20, GiB = 1024 * MiB;
constexpr int MaxCards = 6;
constexpr size_t ReadSize = 64 * MiB, Readers = 3;
constexpr int Q6K = 14, Q80 = 8, F32 = 0;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
#define GPU(op) check((op), #op)
void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
std::string block(int i, std::string suffix) { return "blk." + std::to_string(i) + "." + suffix; }

struct Tensor {
    const strata::TensorInfo* info;
    size_t shard, bytes;
    Byte* gpu = nullptr;
    int layer = -1; // for expert matrices only
    size_t role_offset = 0;
    size_t pad = 0;
    int group = 0;
};

struct ExpertGroup {
    K::NativeExpertLayout layout{};
    int count = 0, resident = 0, first_id = 0, remote = 0;
    Byte* host = nullptr;
    std::vector<int> initial;
    FileTier::Triplet offsets{}, sizes{};
    FileTier::Shards shards{};
    std::bitset<Experts> file;
};

struct Layer {
    int card = 0;
    bool fully_resident = true;
    std::vector<ExpertGroup> groups;
    std::vector<BatchMoe::Range> ranges;
    KvStorage kv;
#ifdef MM2_EXPERT_OFFSETS
    half* offsets = nullptr;
#endif
    std::map<std::string, Byte*> weights;
    float* f32(const std::string& name) const { return reinterpret_cast<float*>(weights.at(name)); }
};

// Count physical reads separately from cache lookups (a prompt may reuse a blob).
struct Counters {
    size_t misses = 0, uploads = 0, bytes = 0, swaps = 0, exchange = 0, cpu = 0;
    size_t file_blobs = 0, file_bytes = 0, peer = 0, skipped = 0;
    void merge(const Counters& v) {
        peer += v.peer;
        skipped += v.skipped;
        file_blobs += v.file_blobs;
        file_bytes += v.file_bytes;
        misses += v.misses;
        uploads += v.uploads;
        bytes += v.bytes;
        swaps += v.swaps;
        exchange += v.exchange;
        cpu += v.cpu;
    }
};

struct Card : PromptBuffers {
    DeviceBudget budget;
    std::mutex lock;
    Residency banks[BatchMoe::MaxGroups];
    std::unique_ptr<AdaptCopies> copies;
    BatchMoe moe;
    DecodeGraph graph;
    StageSchedule schedule;
    KvPlacement placement;
    std::unique_ptr<CpuExperts> prompt_cpu;
    std::unique_ptr<FileTier> file;
    Counters stats;
    std::vector<int> selected;
    std::vector<float> gates;
    std::vector<int> pos_table;
    cudaStream_t stream{};
    size_t fixed = 0, gpu_bytes = 0, host_bytes = 0;
    int slots = 0;
    template <class T> T* allocate(size_t n) {
        T* p;
        GPU(cudaMalloc(&p, n * sizeof(T)));
        return p;
    }
    float *parts, *attention_scratch = nullptr;
    Byte *scratch, *staging;
    int *indices, *tokens, *groups;
    unsigned long long* pointers;
    unsigned long long host_pointers[Top];
    void init(int id, size_t biggest, int capacity, int max_rows, int stride, int output_rows, Kv mode, bool fast_experts) {
        GPU(cudaSetDevice(id));
        cudaDeviceProp prop{};
        GPU(cudaGetDeviceProperties(&prop, id));
        require(prop.major * 10 + prop.minor == MM2_BUILD_ARCH,
                "wrong GPU for this build, rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                    std::to_string(prop.major * 10 + prop.minor));
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        selected.resize(max_rows * Top);
        gates.resize(max_rows * Top);
        pos_table.resize(max_rows * ((Q + KV) / Head));
        dense(capacity, output_rows, [&](size_t n) { return allocate<Byte>(n); });
        if (stride > ShortContext) attention_scratch = allocate<float>(AttentionScratch);
        parts = allocate<float>(Top * Hidden);
        scratch = allocate<Byte>(K::native_expert_scratch_bytes(Top, Ffn));
        pointers = allocate<unsigned long long>(Top);
        indices = allocate<int>(Top + 1);
        tokens = allocate<int>(Top);
        groups = allocate<int>(1);
        int idx[Top + 1];
        std::iota(idx, idx + Top + 1, 0);
        GPU(cudaMemcpy(indices, idx, sizeof(idx), cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(groups, idx + Top, sizeof(int), cudaMemcpyHostToDevice));
        GPU(cudaMemset(tokens, 0, Top * sizeof(int)));
        staging = allocate<Byte>(Top * biggest);
        moe.init(capacity, staging, biggest, fast_experts);
        share_attention(moe.workspace(), capacity, mode);
        GPU(cudaStreamSynchronize(nullptr));
    }
};

// A study request owns a disjoint section of each layer's KV cache.
struct StudyRequest {
    int base = 0, score_start = -1;
    int capture_length = 0;
    bool capture_half = false;
    bool trace_targets = false;
    bool wants_routes() const { return score_start < 0 || trace_targets; }
    std::mutex capture_lock;
    std::ofstream inputs, distributions;
    std::vector<Byte> chosen;
    std::vector<float> gates;
    std::vector<int> targets;
    std::ofstream metrics;
    void measure(int row, const std::vector<float>& logits);
    void capture(int layer, int pos, int rows, const float* device, cudaStream_t stream);
};

struct Model {
    int stride = Context;
    int suffix = 0, lookup_t = Lookup::MaxRows;
    int parallel = 1, active_slot = 0;
    int outputs() const { return std::max(parallel, suffix ? lookup_t : 1); }
    size_t vram_cap = 0, host_cap = size_t(-1), ram_cap = size_t(-1);
    std::string tier;
    bool file_enabled = false;
    bool auto_tier() const {
        return tier == "auto" || tier == "C" || (tier.empty() && ram_cap != size_t(-1));
    }
    int file_prefetch = 0, tail_rank = 0;
    float skip_tau = 0.f, turbo_threshold = .90f;
    bool turbo_ssd = false;
    bool elastic = false;
    int segment_mib = 512, reserve_mib = 0;
    std::string vram(const std::string& line);
    HelperConfig helper_config;
    std::unique_ptr<Helpers> helpers;
    int cpu_workers = 0, cpu_percent = 0, cpu_prefill = 0;
    bool auto_workers = false, auto_cpu = false;
    double pcie_fraction = -1;
    PromptSchedule pipeline;
    RequestSchedule tuning;
    bool auto_pipe = false;
    size_t cpu_limit = 0;
    std::unique_ptr<CpuExperts> cpu_experts;
    bool decode_graph = false, resident_graph = false, device_greedy = false;
    bool gpu_sampler = false;
    SamplingHead head_pick;
    Kv mode = Kv::F16;
    int kv_resident = 0;
    SessionConfig session_config;
    std::unique_ptr<Sessions> sessions;
    bool balance_layers = false, fast_attention = false, fast_experts = false, split_decode = false;
    int count_experts = Experts;
#ifdef MM2_EXPERT_OFFSETS
    std::string expert_offsets;
#endif
    bool study = false;
    int study_lanes = 0;
    int capture_context = 0;
    bool capture_pipeline = false;
    std::array<Byte, Layers * Experts> mask{};
    std::vector<float> original_bias;
    int n_cards = 0, visible = 0;
    std::array<int, MaxCards + 1> cuts{};
    Card cards[MaxCards];
    Layer layers[Layers];
    Byte *embedding = nullptr, *head = nullptr;
    float* final_norm = nullptr;
    int eos = -1;
    int capacity = 1;
    bool auto_prefill = false;
    int permanent_rows() const { return auto_prefill ? std::min(capacity, 256) : capacity; }
    std::string tensor_map, cache_order;
    ExpertProfile profile;
    void save_profile(bool closing);
    bool adaptive = false, rp_cache = false, adapt_async = false;
    bool window_adapt = false;
    int adapt_every = 4, adapt_swaps = 96, adapt_step = 0;
    float adapt_decay = strata::program::kAdaptDecayDefault, adapt_min_gain = 1.5f;
    std::vector<Residency::Candidate> proposals;
    void adapt_window();
    std::string calibration_info() const;
    Routes* routes = nullptr;
    // Only the optional comparison needs token-level routes, in [layer, position, rank] order.
    std::vector<Byte> trace;
    bool fast_projections = false;
    void load(const std::string& path, bool plan);
    struct Output {
        std::vector<float>* scores = nullptr;
        std::span<Draw> draws;
        Output(std::vector<float>* storage) : scores(storage) {}
        explicit Output(std::span<Draw> picks) : draws(picks) {}
    };
    int draw_one(int token, int pos, Draw draw);
    int sample(Sampler& sampler, std::vector<float>& scores, const std::vector<int>& history, int made);
    void stage(int d, const int* ids, int pos, int rows, float* bridge, Output output, bool prompt,
               StudyRequest* req = nullptr, int first = -1, int last = -1, int window = 0,
               const DecodeRows* group = nullptr);
    void decode(const DecodeRows& group, std::vector<float>& scores, std::span<Draw> draws = {});
    void forward(const int* ids, int length, int start, int batch, std::vector<float>* scores, bool prompt,
                 StudyRequest* req = nullptr, const std::function<void(int)>& progress = {});
    void chunks(const int* ids, int length, int start, int batch, std::vector<float>* scores, bool prompt,
                StudyRequest* req, const std::function<void(int)>& progress);
    Counters take_stats() {
        Counters out;
        for (auto& c : cards) {
            out.merge(c.stats);
            c.stats = {};
        }
        return out;
    }
};

// Reuse the loader's pinned input and existing cold-expert staging slots.
// Four warm bursts per card, like generate.cpp's probe_pcie_h2d_gbps.
double probe_link(Card& c, const Byte* source, size_t bytes) {
    auto burst = [&] {
        for (int i = 0; i < 4; ++i)
            GPU(cudaMemcpyAsync(c.staging, source, bytes, cudaMemcpyHostToDevice, c.stream));
        GPU(cudaStreamSynchronize(c.stream));
    };
    burst();
    double best = 0;
    for (int i = 0; i < 4; ++i) {
        auto t = Clock::now();
        burst();
        const auto seconds = std::chrono::duration<double>(Clock::now() - t).count();
        if (seconds > 0) best = std::max(best, 4 * bytes / (seconds * 1e9));
    }
    return best;
}

void Model::load(const std::string& path, bool plan) {
    auto file = strata::GgufModel::open(path);
    auto& meta = file.meta();
    // The planner uses only the tensor directory. A trial still needs the
    // complete source map to read a single weight for inference.
    bool trial_header = bool(meta.get("rp.trial_template"));
    if (plan && trial_header) {
        std::cerr << "Planning from trial dimensions only. No weight data checked.\n";
    } else {
        require(trial_header == !tensor_map.empty(), "trial templates require --tensor-map");
    }
    auto arch = meta.get("general.architecture");
    bool mixed = arch && arch->s == "minimax-m2-rp";
    require(mixed || (arch && arch->s == "minimax-m2"), "expected minimax-m2 or minimax-m2-rp");
    auto expect = [&](std::string key, double expected) {
        auto v = meta.get("minimax-m2." + key);
        require(v && v->is_num() && v->num() == expected, "unsupported parameter " + key);
    };
    expect("block_count", Layers);
    expect("embedding_length", Hidden);
    auto count_field = meta.get("minimax-m2.expert_count");
    require(count_field && count_field->is_num() && count_field->num() >= Top && count_field->num() <= Experts &&
                int(count_field->num()) == count_field->num(), "invalid expert count");
    count_experts = int(count_field->num());
    const uint64_t ne = count_experts;
    std::vector<std::string> suffixes{"_exps.weight"};
    const bool place_cold = !study && tensor_map.empty() && (!mixed || !cache_order.empty());
    require((host_cap == size_t(-1) && !auto_tier()) || place_cold,
            "file tier needs a MiniMax GGUF or an RP pack with --cache-order");
    if (mixed) {
        for (int j = 1; j <= BatchMoe::MaxGroups - 2; ++j) {
            auto suffix = "_m" + std::to_string(j) + "_exps.weight";
            if (!file.find(block(0, "ffn_gate" + suffix))) break;
            suffixes.push_back(suffix);
        }
        suffixes.push_back("_hi_exps.weight");
    }
    const int group_count = int(suffixes.size());
    require(count_experts >= Top*group_count, "too few experts per group");
    expect("expert_used_count", Top);
    auto ff = meta.get("minimax-m2.expert_feed_forward_length");
    require(ff && ff->is_num() && ff->num() >= 256 && ff->num() <= Ffn && int(ff->num()) == ff->num() &&
                int(ff->num()) % 256 == 0,
            "invalid expert width");
    const uint64_t width = uint64_t(ff->num());
    expect("feed_forward_length", width);
    expect("expert_gating_func", 2);
    expect("attention.head_count", Q / Head);
    expect("attention.head_count_kv", KV / Head);
    expect("attention.key_length", Head);
    expect("attention.value_length", Head);
    expect("rope.dimension_count", 64);
    expect("rope.freq_base", 5000000);
    expect("attention.layer_norm_rms_epsilon", 1e-6f);
    if (auto v = meta.get("tokenizer.ggml.eos_token_id")) eos = int(v->u);
    std::map<std::string, Tensor> dir;
    std::map<std::string, int> owner;
    std::array<LayerBytes, Layers> footprint{};
    std::array<std::vector<int*>, Layers> layer_owners;
    int current_layer = -1;
    auto add = [&](int card, std::string name, int type, std::vector<uint64_t> shape, int layer = -1,
                   size_t off = 0, size_t pad = 0, int group = 0) {
        size_t shard = 0;
        auto t = file.find(name, &shard);
        require(t && t->type == unsigned(type) && t->shape == shape && file.in_bounds(*t, shard),
                "missing, incompatible or truncated tensor " + name);
        auto bytes = strata::tensor_payload_bytes(*t);
        dir.emplace(name, Tensor{t, shard, bytes, nullptr, layer, off, pad, group});
        owner[name] = card;
        if (balance_layers && current_layer >= 0) {
            layer_owners[current_layer].push_back(&owner.at(name));
            if (layer < 0) footprint[current_layer].mandatory += bytes + pad;
        } else if (layer < 0) cards[card].fixed += bytes + pad;
    };
    GPU(cudaGetDeviceCount(&visible));
    n_cards = helper_config.configure(visible);
    require(!elastic || n_cards == visible, "--vram-elastic needs layer splitting without helper cards");
    require(n_cards == visible || place_cold, "helpers need a MiniMax GGUF or an RP pack with --cache-order");
    // Start with even layer counts for any number of devices. The byte
    // planner below replaces them after measuring each card's free VRAM.
    for (int i = 0; i <= n_cards; ++i) cuts[i] = i * Layers / n_cards;
    add(0, "token_embd.weight", Q80, {Hidden, Vocab});
    add(n_cards - 1, "output_norm.weight", F32, {Hidden});
    add(n_cards - 1, "output.weight", Q6K, {Hidden, Vocab});
#ifdef MM2_EXPERT_OFFSETS
    std::vector<uint16_t> offsets;
    if (!expert_offsets.empty()) {
        const auto* recipe = meta.get("rp.recipe.sha256");
        require(mixed && count_experts == Experts && recipe, "expert offsets require a full RP layout");
        offsets = load_offsets(expert_offsets, recipe->s);
        std::cerr << "Expert offsets enabled, " << Layers * OffsetBytes / MiB << " MiB total\n";
    }
#endif
    size_t biggest = 0;
    for (int d = 0; d < n_cards; d++)
        for (int i = cuts[d]; i < cuts[d + 1]; i++) {
            current_layer = i;
            Layer& l = layers[i];
            l.card = d;
#ifdef MM2_EXPERT_OFFSETS
            if (!offsets.empty()) {
                if (balance_layers) footprint[i].mandatory += OffsetBytes;
                else cards[d].fixed += OffsetBytes;
            }
#endif
            auto expert_type = [&](const char* role) {
                auto t = file.find(block(i, role));
                require(t && ((t->type >= 10 && t->type <= 14) || (t->type >= 16 && t->type <= 19) || t->type == 29 ||
                              (t->type >= 21 && t->type <= 23)), "missing or unsupported expert tensor");
                return int(t->type);
            };
            add(d, block(i, "attn_norm.weight"), F32, {Hidden});
            add(d, block(i, "attn_q.weight"), Q80, {Hidden, Q});
            add(d, block(i, "attn_k.weight"), Q80, {Hidden, KV});
            add(d, block(i, "attn_v.weight"), Q80, {Hidden, KV});
            add(d, block(i, "attn_q_norm.weight"), F32, {Q});
            add(d, block(i, "attn_k_norm.weight"), F32, {KV});
            add(d, block(i, "attn_output.weight"), Q80, {Q, Hidden});
            add(d, block(i, "ffn_norm.weight"), F32, {Hidden});
            add(d, block(i, "ffn_gate_inp.weight"), F32, {Hidden, ne}, -1, 0, (Experts - ne) * Hidden * sizeof(float));
            add(d, block(i, "exp_probs_b.bias"), F32, {ne}, -1, 0, (Experts - ne) * sizeof(float));
            l.groups.resize(group_count);
            int offset = 0;
            for (int j = 0; j < group_count; ++j) {
                auto& group = l.groups[j];
                auto& layout = group.layout;
                const auto& suffix = suffixes[j];
                auto g = "ffn_gate" + suffix, u = "ffn_up" + suffix, w = "ffn_down" + suffix;
                int gu = expert_type(g.c_str()), down = expert_type(w.c_str());
                auto gate = file.find(block(i, g));
                require(gate && gate->shape.size() == 3 && gate->shape[2] >= Top &&
                            gate->shape[2] <= uint64_t(count_experts - offset), "invalid precision group");
                const uint64_t n = gate->shape[2], channels = gate->shape[1];
                group.count = int(n);
                group.first_id = offset;
                offset += group.count;
                require((j ? channels >= width : channels == width) && channels <= Ffn && channels % 256 == 0,
                        "invalid group width");
                require(K::native_expert_supported(gu, down, Hidden, channels), "missing expert kernels");
                layout = K::native_expert_layout(gu, down, Hidden, channels);
                footprint[i].experts += n * layout.bytes;
                biggest = std::max(biggest, layout.bytes);
                add(d, block(i, g), gu, {Hidden, channels, n}, i, 0, 0, j);
                add(d, block(i, u), gu, {Hidden, channels, n}, i, layout.up_off, 0, j);
                add(d, block(i, w), down, {channels, Hidden, n}, i, layout.down_off, 0, j);
                int role = 0;
                for (const auto& key : {g, u, w}) {
                    const auto& t = dir.at(block(i, key));
                    group.offsets[role] = file.shard(t.shard).data_start() + t.info->offset;
                    if (file.size() > 1)
                        group.shards[role] = std::filesystem::path(file.shard(t.shard).path()).filename().string();
                    group.sizes[role++] = t.bytes / n;
                }
                require(group.sizes[0] == group.sizes[1] && layout.down_off == layout.up_off * 2 &&
                            dir.at(block(i, g)).bytes == n * layout.up_off &&
                            dir.at(block(i, w)).bytes == n * (layout.bytes - layout.down_off),
                        "inconsistent GGUF and CUDA row geometry");
            }
            require(offset == count_experts, "router and expert counts differ");
        }
    std::vector<Tensor*> ordered;
    for (size_t i = 0; i < file.size(); i++)
        for (auto& t : file.shard(i).tensors()) {
            require(dir.count(t.name), "unexpected tensor " + t.name);
            ordered.push_back(&dir.at(t.name));
        }
    std::sort(ordered.begin(), ordered.end(),
              [](auto a, auto b) { return std::tie(a->shard, a->info->offset) < std::tie(b->shard, b->info->offset); });
    std::vector<std::pair<int, int>> priority;
    if (!cache_order.empty()) {
        std::ifstream order(cache_order);
        int k = 0;
        std::string magic, hash, extra;
        const auto* recipe = meta.get("rp.recipe.sha256");
        require(bool(order >> magic >> k >> hash) && magic == "M2ORDER1" && k == count_experts &&
                    recipe && recipe->s == hash, "cache order does not match this model recipe");
        std::vector<bool> seen(Layers*count_experts);
        for (int t = 0; t < Layers*count_experts; ++t) {
            int i, e;
            require(bool(order >> i >> e) && i >= 0 && i < Layers && e >= 0 && e < count_experts &&
                        !seen[i*count_experts + e], "invalid cache priority entry");
            priority.emplace_back(i, e);
            seen[i*count_experts + e] = true;
        }
        require(!(order >> extra) && order.eof(), "unexpected cache priority entries");
        std::cerr << "Using calibrated expert placement for " << hash << "\n";
    } else if (!mixed && (n_cards != visible || host_cap != size_t(-1) || auto_tier() || profile.enabled())) {
        // Standard GGUF has no RP calibration. Keep the original round-robin
        // placement and use the same order to assign its overflow to tiers.
        for (int e = 0; e < count_experts; ++e)
            for (int i = 0; i < Layers; ++i) priority.emplace_back(i, e);
    }
    std::vector<strata::core::SessionModelFile> files{{"model", file.shard(0).path()}};
    for (size_t i = 1; i < file.size(); ++i)
        files.push_back({"shard" + std::to_string(i), file.shard(i).path()});
    if (!cache_order.empty()) files.push_back({"priority", cache_order});
    if (profile.enabled()) {
        profile.open(count_experts, files, priority);
        // Counting every selected ID needs the ordinary route readback.
        if (profile.collecting()) resident_graph = false;
    }
    // Allow for the batched workspace already allocated in init.
    // A dedicated input-only worker allocates all its workspaces at startup.
    // Leave the larger interactive budget in place for other modes and clients.
    const size_t Reserve = capture_pipeline ? 192 * MiB :
            (448 + reserve_mib - std::min(capacity, 256) * 96 / 256) * MiB;
    size_t host = 0, host_kv = 0;
    if (n_cards < visible)
        helpers = std::make_unique<Helpers>(helper_config, n_cards, visible, capacity, biggest,
                                            fast_experts, MM2_BUILD_ARCH);
    std::vector<size_t> budgets(n_cards);
    for (int d = 0; d < n_cards; d++) {
        Card& c = cards[d];
        c.init(d, biggest, permanent_rows(), capacity, stride, d + 1 == n_cards ? outputs() : 0,
               mode, fast_experts);
        if (adapt_async) c.copies = std::make_unique<AdaptCopies>();
        if ((device_greedy || gpu_sampler) && d + 1 == n_cards) {
            head_pick.scratch = c.allocate<Byte>(GreedyHead::bytes());
            head_pick.result = c.allocate<GreedyHead::Result>(parallel);
            if (gpu_sampler) {
                head_pick.bias = c.allocate<float>(Sampler::TokenCount);
                head_pick.recent = c.allocate<int>(stride);
            }
            GPU(cudaMemsetAsync(head_pick.scratch, 0, GreedyHead::bytes(), c.stream));
        }
        if (decode_graph)
            c.graph.init({c.ids, c.indices, c.tokens, c.norm, c.weights, c.parts, c.tmp, c.staging, c.quant,
                          c.scratch, biggest, (skip_tau || turbo_ssd) ? c.gates.data() : nullptr});
        if (split_decode && !c.attention_scratch) {
            // The expert outputs are dead when attention starts. Both use the card stream.
            auto workspace = c.prefill_work;
            c.attention_scratch = workspace.size() >= AttentionScratch
                                  ? workspace.data() : c.allocate<float>(AttentionScratch);
        }
        size_t room, total;
        GPU(cudaMemGetInfo(&room, &total));
        // Cap the whole card's planning budget. Count existing allocations
        // (including other clients and our own workspaces) against it.
        size_t used = total - room;
        if (vram_cap && vram_cap < total) {
            require(vram_cap > used, "VRAM budget exhausted before placing weights");
            room = vram_cap - used;
            std::cerr << "GPU " << d << " planning cap " << vram_cap / MiB
                      << " MiB, already allocated " << used / MiB << " MiB\n";
        }
        room = c.budget.limit(d, room);
        // Leave additional room for a device with another active workload.
        if (study) {
            cudaDeviceProp prop{};
            GPU(cudaGetDeviceProperties(&prop, d));
            if (prop.totalGlobalMem > (total - used) + GiB) {
                require(room > 640 * MiB, "insufficient spare VRAM");
                room -= 640 * MiB;
            }
        }
        if (helpers) c.fixed += helpers->gpu_bytes();
        require(room > c.fixed + Reserve, "not enough GPU memory for dense tensors");
        budgets[d] = room - c.fixed - Reserve;
    }
    const size_t kv_bytes = parallel * kv_words(stride, mode) * sizeof(half);
    const size_t kv_estimate = parallel * kv_words(kv_resident ? std::min(stride, kv_resident) : stride, mode) * sizeof(half);
    if (balance_layers) {
        for (auto& l : footprint) l.mandatory += kv_estimate;
        auto split = split_by_bytes(footprint, budgets);
        std::copy(split.begin(), split.end(), cuts.begin());
        for (int d = 0; d < n_cards; ++d) {
            for (int i = cuts[d]; i < cuts[d+1]; ++i) {
                layers[i].card = d;
                for (int* which : layer_owners[i]) *which = d;
                cards[d].fixed += footprint[i].mandatory;
                budgets[d] -= footprint[i].mandatory;
            }
        }
    }
    for (int d = 0; d < n_cards; ++d) {
        Card& c = cards[d];
        int layers_here = cuts[d+1]-cuts[d];
        c.placement = KvPlacement::plan(layers_here, stride, kv_resident);
        // Undo the fractional estimate once the actual number of layers is
        // known. Count the shared streaming slot exactly once.
        const size_t planned = balance_layers ? layers_here*kv_estimate : 0;
        const size_t actual = c.placement.slots*kv_bytes;
        require(budgets[d]+planned >= actual, "not enough GPU memory for KV");
        budgets[d] = budgets[d]+planned-actual;
        c.fixed = c.fixed-planned+actual;
        host_kv += c.placement.streamed*kv_bytes;
        if (c.placement.streamed)
            std::cerr << "kv_stream gpu=" << d << " slots=" << c.placement.slots
                      << " host_layers=" << c.placement.streamed << " host_bytes=" << c.placement.streamed*kv_bytes << "\n";
        size_t room = budgets[d];
        auto admit = [&](ExpertGroup& group, int id) {
            auto bytes = group.layout.bytes;
            if (room >= bytes) {
                room -= bytes;
                ++group.resident;
                if (!priority.empty()) group.initial.push_back(id);
                ++c.slots;
                c.gpu_bytes += bytes;
            } else {
                c.host_bytes += bytes;
            }
        };
        if (!priority.empty()) {
            // One ranking for the session. Each card independently admits the rows it owns.
            for (auto [i, e] : priority) {
                auto& l = layers[i];
                if (l.card != d) continue;
                for (auto& group : l.groups) {
                    if (e < group.count) {
                        admit(group, e);
                        break;
                    }
                    e -= group.count;
                }
            }
        } else {
            // First admit the more sensitive group. Round-robin within each group.
            for (int j = group_count - 1; j >= 0; --j)
                for (int id = 0; id < count_experts; id++)
                    for (int i = cuts[d]; i < cuts[d + 1]; i++) {
                        auto& group = layers[i].groups[j];
                        if (id < group.count) admit(group, id);
                    }
        }
        host += c.host_bytes;
        if (resident_graph && !c.host_bytes && count_experts == Experts)
            std::cerr << "GPU " << d << " uses GPU-only expert routing for single-token decode\n";
        std::cerr << "GPU " << d << " layers [" << cuts[d] << "," << cuts[d + 1] << ") slots " << c.slots
                  << " GPU weights+KV " << double(c.gpu_bytes + c.fixed) / GiB << " GiB, outside cache "
                  << double(c.host_bytes) / GiB << " GiB\n";
        if (const char* report = std::getenv("STRATA_MM2_CACHE_REPORT"); report && std::string_view(report) == "1")
            std::cerr << "expert_plan gpu=" << d << " first=" << cuts[d] << " end=" << cuts[d + 1]
                      << " budget=" << budgets[d] << " bytes=" << c.gpu_bytes << " slots=" << c.slots << "\n";
    }
    size_t file_buffers = 0;
    if (helpers) {
        int remote = 0;
        const size_t before = host;
        for (auto [i, e] : priority) {
            auto& l = layers[i];
            for (auto& g : l.groups) {
                const int id = e-g.first_id;
                if (id >= g.count) continue;
                if (std::find(g.initial.begin(), g.initial.end(), id) == g.initial.end() &&
                    helpers->claim(i, e, g.layout.bytes)) {
                    host -= g.layout.bytes;
                    cards[l.card].host_bytes -= g.layout.bytes;
                    ++g.remote;
                    ++remote;
                }
                break;
            }
        }
        file_buffers += helpers->host_bytes();
        std::cerr << "helper experts=" << remote << " bytes=" << before-host
                  << " host_buffers=" << file_buffers << " partial_sums=" << helper_config.reduce << "\n";
    }
    if (tier == "A") require(!host, "tier A needs every expert in VRAM");
    const auto mapped_limit = shared_limit(visible);
    if (mapped_limit != UINT64_MAX)
        std::cerr << "WDDM shared memory for pinned buffers after reserve: " << double(mapped_limit)/GiB << " GiB\n";
    if (auto_tier() || ram_cap != size_t(-1)) {
        // Cap the engine's large host allocations together. Reserve space
        // for one cold layer per stage before assigning any rows to disk.
        const size_t budget = host_budget(host_memory(), ram_cap, mapped_limit);
        size_t overhead = host_kv + file_buffers + Readers*ReadSize;
        require(budget >= overhead, "RAM budget cannot hold loading buffers and streamed KV");
        if (host > std::min(host_cap, budget-overhead)) {
            require(auto_tier(), "tier B needs more RAM for the experts outside VRAM");
            for (int d = 0; d < n_cards; ++d) {
                if (!cards[d].host_bytes) continue;
                size_t peak = 0;
                for (int i = cuts[d]; i < cuts[d+1]; ++i) {
                    size_t cold = 0;
                    for (auto& g : layers[i].groups)
                        cold += (g.count-g.resident-g.remote)*g.layout.bytes;
                    peak = std::max(peak, cold);
                }
                overhead += peak;
                if (file_prefetch)
                    overhead += size_t(cuts[d+1]-cuts[d])*Experts*Hidden*sizeof(uint16_t) + Top*Hidden*sizeof(float);
            }
            require(budget >= overhead, "RAM budget cannot hold staging for the file tier");
        }
        host_cap = std::min(host_cap, budget-overhead);
    }
    if (host > host_cap) {
        require(tier != "B", "tier B does not read experts from disk");
        file_enabled = true;
        size_t used = 0;
        // One global order and one global RAM cap. Two stages need not own
        // equal amounts of hot data, especially with unequal expert widths.
        for (auto [i, e] : priority) {
            auto& l = layers[i];
            const int d = l.card;
            auto& c = cards[d];
            if (helpers && helpers->owners(i)[e]) continue;
            int id = e;
            for (auto& g : l.groups) {
                if (id >= g.count) { id -= g.count; continue; }
                if (std::find(g.initial.begin(), g.initial.end(), id) != g.initial.end()) break;
                if (g.layout.bytes <= host_cap - used) {
                    used += g.layout.bytes;
                    break;
                }
                if (!c.file) c.file = std::make_unique<FileTier>(cuts[d], cuts[d+1]);
                auto offsets = g.offsets;
                for (int j = 0; j < 3; ++j) offsets[j] += id * g.sizes[j];
                c.file->add(i, e, offsets, g.sizes, g.shards);
                g.file.set(id);
                break;
            }
        }
        for (int d = 0; d < n_cards; ++d) {
            auto& c = cards[d];
            if (!c.file) continue;
            const auto bytes = c.file->total_bytes();
            host -= bytes;
            c.host_bytes -= bytes;
            file_buffers += c.file->staging_bytes();
            if (file_prefetch)
                file_buffers += size_t(cuts[d+1]-cuts[d])*Experts*Hidden*sizeof(uint16_t) + Top*Hidden*sizeof(float);
            std::cerr << "file_tier gpu=" << d << " file_bytes=" << bytes << " pinned_experts=" << c.host_bytes
                      << " staging_bytes=" << c.file->staging_bytes() << " prefetch=" << file_prefetch << "\n";
        }
        require(host == used && host <= host_cap, "invalid RAM/file split");
    }
    if (skip_tau)
        std::cerr << "Skipping experts below routing share " << skip_tau << " in decode. Answers may change.\n";
    if (turbo_ssd) {
        if (!file_enabled) {
            turbo_ssd = false;
            std::cerr << "Ignoring --turbo-ssd outside tier C.\n";
        } else std::cerr << "Tier C decode keeps routing mass " << turbo_threshold << ". Answers may change.\n";
    }
    if (tail_rank) {
        int resident = 0, ceiling = 90;
        for (int d = 0; d < n_cards; ++d) resident += cards[d].slots;
        if (const char* v = std::getenv("STRATA_TAIL_SKIP_MAX_CACHED")) ceiling = std::clamp(std::atoi(v), 0, 100);
        if (helpers || parallel > 1 || tail_rank >= Top || resident*100 >= ceiling * Layers * count_experts) {
            tail_rank = 0;
            std::cerr << "Route tail skip inactive for this placement, batch or rank\n";
        } else {
            std::cerr << "STRATA_ROUTE_TAIL_SKIP=" << tail_rank
                      << " skips uncached decode experts at this rank or later. Answers may change.\n";
        }
    }
    std::cerr << "MiniMax tier " << (file_enabled ? "C" : host ? "B" : "A")
              << " host_experts=" << host << " host_kv=" << host_kv << " staging=" << file_buffers << "\n";
    const auto memory_now = host_memory();
    const auto free_host = std::min(memory_now.available, memory_now.commit);
    const size_t pinned = host + file_buffers + host_kv + Readers * ReadSize;
    const size_t minimum = pinned + 4 * GiB;
    if (memory_now.commit != UINT64_MAX)
        std::cerr << "Host RAM " << double(memory_now.available)/GiB << " GiB, commit capacity "
                  << double(memory_now.commit)/GiB << " GiB\n";
    require(pinned <= mapped_limit, "pinned buffers exceed WDDM shared memory budget; try --tier auto or a shorter context");
    std::cerr << "Need " << double(host) / GiB << " GiB for host experts, available " << double(free_host) / GiB
              << " GiB\n";
    if (plan) {
        std::cerr << "Including buffers and headroom, need more than " << double(minimum) / GiB
                  << " GiB of available RAM. "
                  << (free_host > minimum ? "Current RAM passes this check." :
                      "Not enough free RAM. Try a smaller model or shorter context.") << "\n";
        return;
    }
    require(free_host > minimum, "insufficient available RAM including headroom");
    if (helpers) helpers->open();
    for (int d = 0; d < n_cards; ++d) {
        GPU(cudaSetDevice(d));
        auto& c = cards[d];
        if (c.file) c.file->open(path);
        std::vector<Residency::Plan> plans[BatchMoe::MaxGroups];
        for (int i = cuts[d]; i < cuts[d + 1]; i++) {
            int offset = 0;
            for (int j = 0; j < group_count; ++j) {
                auto& g = layers[i].groups[j];
                plans[j].push_back({g.resident, g.layout.bytes, g.count, offset, count_experts, g.initial});
                offset += g.count;
            }
        }
        for (int j = 0; j < group_count; ++j) {
            auto& bank = c.banks[j];
            if (elastic) bank.segment(segment_mib*MiB);
            bank.open(cuts[d], plans[j], adaptive, rp_cache);
            require(!elastic || !bank.slots() || bank.segmented(), "--vram-elastic needs CUDA virtual memory support");
        }
        // All three projections have the same input width and Q8_0 format.
        // The ordinary shard reader can place them straight into one matrix.
        for (int i = cuts[d]; i < cuts[d + 1]; ++i) {
            auto& q = dir.at(block(i, "attn_q.weight"));
            auto& k = dir.at(block(i, "attn_k.weight"));
            auto& v = dir.at(block(i, "attn_v.weight"));
            q.gpu = c.allocate<Byte>(q.bytes + k.bytes + v.bytes);
            k.gpu = q.gpu + q.bytes;
            v.gpu = k.gpu + k.bytes;
        }
        for (auto& [name, t] : dir)
            if (owner.at(name) == d && t.layer < 0 && !t.gpu) t.gpu = c.allocate<Byte>(t.bytes + t.pad);
        // A capture-only long prefill can reuse the same allocation across layer groups.
        size_t layer_kv = parallel * kv_words(stride, mode);
        int count = cuts[d + 1] - cuts[d];
        require(!capture_context || size_t(count) * stride >= size_t(capture_context),
                "capture context exceeds the KV space on a card");
        half* shared = capture_context ? c.allocate<half>(layer_kv * count) : nullptr;
        half* stage = c.placement.streamed ? c.allocate<half>(layer_kv) : nullptr;
        for (int i = cuts[d]; i < cuts[d + 1]; ++i) {
            auto& l = layers[i];
            l.kv.card = d;
            l.kv.stream = c.stream;
            if (i >= cuts[d+1] - c.placement.streamed) {
                l.kv.device = stage;
                require(memory::pin_step_fits(available(), kv_bytes, 3 * GiB), "low RAM before pinning KV");
                GPU(cudaMallocHost(&l.kv.host, kv_bytes));
            } else {
                l.kv.device = shared ? shared + (i - cuts[d]) * layer_kv : c.allocate<half>(layer_kv);
            }
#ifdef MM2_EXPERT_OFFSETS
            if (!offsets.empty()) {
                l.offsets = c.allocate<half>(OffsetElements);
                GPU(cudaMemcpyAsync(l.offsets, offsets.data() + i * OffsetElements, OffsetBytes, cudaMemcpyHostToDevice,
                                    c.stream));
            }
#endif
            for (auto s : {"attn_norm.weight", "attn_q.weight", "attn_output.weight",
                           "attn_q_norm.weight", "attn_k_norm.weight", "ffn_norm.weight", "ffn_gate_inp.weight",
                           "exp_probs_b.bias"})
                l.weights[s] = dir.at(block(i, s)).gpu;
        }
#ifdef MM2_EXPERT_OFFSETS
        if (!offsets.empty()) GPU(cudaStreamSynchronize(c.stream));
#endif
    }
    embedding = dir.at("token_embd.weight").gpu;
    head = dir.at("output.weight").gpu;
    final_norm = reinterpret_cast<float*>(dir.at("output_norm.weight").gpu);
    Byte* buffers;
    GPU(cudaMallocHost(&buffers, Readers * ReadSize));
    for (int i = 0; i < Layers; i++) {
        auto& l = layers[i];
        GPU(cudaSetDevice(l.card));
        int first_id = 0;
        // Ranges refer to stable layouts and maps. A cache exchange updates
        // individual entries in the maps without moving the maps themselves.
        for (int j = 0; j < group_count; ++j) {
            auto& bank = cards[l.card].banks[j];
            auto& group = l.groups[j];
            l.fully_resident &= group.count == group.resident;
            const size_t bytes = (group.count - group.resident - group.remote - group.file.count()) * group.layout.bytes;
            require(memory::pin_step_fits(available(), bytes, 3 * GiB), "low RAM before pinning expert buffer");
            if (bytes) GPU(cudaMallocHost(&group.host, bytes));
            std::vector<Byte*> staging;
            if (group.file.any()) {
                staging.resize(group.count);
                for (int id = 0; id < group.count; ++id)
                    if (group.file[id]) staging[id] = cards[l.card].file->staging(i, first_id+id);
            }
            auto owners = helpers ? helpers->owners(i).subspan(first_id, group.count) : std::span<const Byte>{};
            bank.bind_host(i, group.host, staging, owners);
            first_id += group.count;
            const auto& map = bank.at(i);
            l.ranges.push_back({group.layout, map.device, map.host, group.count});
        }
    }
    std::cerr << "Pinned host experts. Available RAM " << double(available()) / GiB << " GiB\n";
    auto start = Clock::now();
    size_t copied = 0, next = 0;
    // Limit in-flight reads. Keep the staging ring small even for very large GGUF shards.
    struct Read {
        Tensor* t;
        size_t p, n, width;
        Byte* buffer;
        std::future<bool> done;
    };
    std::deque<Read> reads;
    auto consume = [&] {
        auto& [t, p, n, width, buffer, done] = reads.front();
        require(done.get(), "cannot read " + t->info->name);
        int d = owner.at(t->info->name);
        GPU(cudaSetDevice(d));
        auto& c = cards[d];
        if (t->layer < 0)
            GPU(cudaMemcpyAsync(t->gpu + p, buffer, n, cudaMemcpyHostToDevice, c.stream));
        else {
            auto& bank = c.banks[t->group];
            for (size_t b = 0; b < n; b += width) {
                int id = (p + b) / width;
                auto& group = layers[t->layer].groups[t->group];
                if (group.file[id]) continue;
                if (helpers && helpers->owners(t->layer)[id + group.first_id]) {
                    helpers->upload(t->layer, id + group.first_id, t->role_offset, buffer+b, width);
                    continue;
                }
                auto gpu = bank.loading_device(t->layer, id);
                if (gpu)
                    GPU(cudaMemcpyAsync(gpu + t->role_offset, buffer + b, width, cudaMemcpyHostToDevice, c.stream));
                else
                    std::memcpy(bank.loading_host(t->layer, id) + t->role_offset, buffer + b, width);
            }
        }
        GPU(cudaStreamSynchronize(c.stream));
        copied += n;
        reads.pop_front();
        if (copied >= next) {
            std::cerr << "Read " << double(copied) / GiB << " GiB in "
                      << std::chrono::duration<double>(Clock::now() - start).count() << " s\n";
            next += 8 * GiB;
        }
    };
    TrialMap trial;
    if (!tensor_map.empty()) trial.open(tensor_map, ordered.size());
    size_t turn = 0;
    for (auto t : ordered) {
        auto* mapped = trial.tensor(t->info->name, t->bytes);
        auto* file_part = &file.shard(t->shard);
        size_t width = t->layer < 0 ? 1 : t->bytes / t->info->shape.back();
        for (size_t p = 0; p < t->bytes;) {
            size_t n = std::min(t->bytes - p, ReadSize / width * width);
            if (t->layer >= 0) {
                const auto& skipped = layers[t->layer].groups[t->group].file;
                if (skipped.any()) {
                    // Skip contiguous file-tier runs. No cold weight is
                    // needed to bring up the engine.
                    if (skipped[p/width]) { p += width; continue; }
                    size_t end = p + width;
                    while (end < p+n && !skipped[end/width]) end += width;
                    n = end-p;
                }
            }
            if (reads.size() == Readers) consume();
            require(n > 0, "tensor chunk exceeds loader buffer");
            auto* buffer = buffers + (turn++ % Readers) * ReadSize;
            size_t offset = file_part->data_start() + t->info->offset + p;
            reads.push_back({t, p, n, width, buffer,
                             std::async(std::launch::async, [=] {
                                 return mapped ? mapped->read(p, buffer, n) : file_part->pread_at(offset, buffer, n);
                             })});
            p += n;
        }
    }
    while (!reads.empty())
        consume();
    for (int d = 0; d < n_cards; ++d) {
        auto& c = cards[d];
        if (c.file && file_prefetch) {
            GPU(cudaSetDevice(d));
            std::vector<float*> routers;
            for (int i = cuts[d]; i < cuts[d+1]; ++i) routers.push_back(layers[i].f32("ffn_gate_inp.weight"));
            c.file->predict(file_prefetch, routers);
        }
        if (c.host_bytes || c.file) {
            pipeline.streaming = true;
            auto& policy = c.schedule;
            if (auto_cpu || auto_pipe) {
                GPU(cudaSetDevice(d));
                policy.link_gbps = probe_link(c, buffers, std::min(ReadSize, Top * biggest));
            }
            if (auto_cpu) policy.start(policy.link_gbps, n_cards);
            else if (pcie_fraction >= 0) policy.cpu_percent = int(std::lround(100 * (1 - pcie_fraction)));
            else if (cpu_workers) policy.cpu_percent = cpu_percent ? cpu_percent : 100;
            if (auto_cpu || auto_pipe || cpu_workers)
                std::cerr << "schedule gpu=" << d << " link_gbps=" << policy.link_gbps
                          << " cpu_pct=" << policy.cpu_percent << " tuning=" << policy.tuning << "\n";
        }
        if (auto_pipe) pipeline.include(c.host_bytes + (c.file ? c.file->total_bytes() : 0), c.schedule.link_gbps, cuts[d+1]-cuts[d], Layers);
    }
    GPU(cudaFreeHost(buffers));
    // Dense router and top-k kernels still use 256 lanes. Padded rows have no
    // expert storage and can never be selected, including after a mask reset.
    if (count_experts < Experts) {
        std::vector<float> disabled(Experts - ne, -std::numeric_limits<float>::infinity());
        for (auto& l : layers) {
            GPU(cudaSetDevice(l.card));
            auto s = cards[l.card].stream;
            GPU(cudaMemsetAsync(l.f32("ffn_gate_inp.weight") + ne * Hidden, 0, disabled.size() * Hidden * sizeof(float), s));
            GPU(cudaMemcpyAsync(l.f32("exp_probs_b.bias") + ne, disabled.data(), disabled.size() * sizeof(float),
                                cudaMemcpyHostToDevice, s));
            GPU(cudaStreamSynchronize(s));
        }
    }
    if (session_config.enabled()) {
        Sessions::Planes planes;
        for (int i = 0; i < Layers; ++i) planes[i] = layers[i].kv;
        std::ostringstream settings;
        settings << MM2_BUILD_ARCH << ' ' << fast_attention << fast_projections << fast_experts << split_decode
                 << ' ' << cpu_workers << ' ' << cpu_limit << ' ' << cpu_percent << ' ' << cpu_prefill
                 << ' ' << auto_cpu << ' ' << pcie_fraction;
        if (skip_tau || tail_rank || turbo_ssd)
            settings << " skip " << std::hexfloat << skip_tau << ' ' << tail_rank << ' '
                     << (turbo_ssd ? turbo_threshold : 0.f);
        sessions = std::make_unique<Sessions>(session_config, stride, mode, planes, available, files, settings.str());
    }
    std::cerr << "Loaded " << double(copied) / GiB << " GiB in "
              << std::chrono::duration<double>(Clock::now() - start).count() << " s\n";
}

void Model::save_profile(bool closing) {
    if (!profile.due(closing)) return;
    std::vector<uint8_t> live(Layers * count_experts);
    for (int i = 0; i < Layers; ++i) {
        auto& l = layers[i];
        for (size_t j = 0; j < l.groups.size(); ++j) {
            auto& group = l.groups[j];
            const auto& map = cards[l.card].banks[j].at(i);
            for (int e = 0; e < group.count; ++e)
                live[i*count_experts + group.first_id + e] = map.device[e] != nullptr;
        }
    }
    try {
        profile.save(live);
    } catch (const std::exception& ex) {
        std::cerr << "Could not save expert profile: " << ex.what() << "\n";
    }
}

void Model::adapt_window() {
    if (++adapt_step < adapt_every) return;
    adapt_step = 0;
    proposals.clear();
    for (int i = 0; i < Layers; ++i) {
        auto& c = cards[layers[i].card];
        for (size_t j = 0; j < layers[i].groups.size(); ++j)
            c.banks[j].rank_window(i, adapt_decay, adapt_min_gain, proposals);
    }
    const size_t keep = std::min(proposals.size(), size_t(adapt_swaps));
    if (!keep) return;
    std::stable_sort(proposals.begin(), proposals.end(), [](const auto& a, const auto& b) { return a.gain > b.gain; });
    proposals.resize(keep);
    std::stable_sort(proposals.begin(), proposals.end(), [](const auto& a, const auto& b) { return a.layer < b.layer; });
    int device = n_cards - 1;
    for (const auto& move : proposals) {
        const int d = layers[move.layer].card;
        if (device != d) {
            // Proposals are ordered by layer. Join each finished device to
            // the last stage, where the output head synchronizes this pass.
            if (device != n_cards-1 && cards[device].copies)
                cards[device].copies->join(cards[n_cards-1].stream);
            GPU(cudaSetDevice(d));
        }
        device = d;
        auto& c = cards[d];
        move.owner->apply(move, c.stream, c.copies.get());
        ++c.stats.swaps;
        c.stats.exchange += move.bytes;
    }
    if (device != n_cards - 1) {
        if (cards[device].copies) cards[device].copies->join(cards[n_cards-1].stream);
        GPU(cudaSetDevice(n_cards-1));
    }
}

std::string Model::calibration_info() const {
    size_t total = 0, weighted = 0;
    for (int d = 0; d < n_cards; ++d) {
        auto& c = cards[d];
        const auto cold = c.host_bytes + (c.file ? c.file->total_bytes() : 0);
        total += cold;
        weighted += cold * c.schedule.cpu_percent;
    }
    std::ostringstream line;
    line << " prefill_stages=" << n_cards << " pool_workers=" << (cpu_experts ? cpu_workers : 0)
         << " pcie_frac=" << (total ? 1. - double(weighted) / total / 100 : 1.)
         << " cold_bytes=" << total << " adaptive=" << int(adaptive);
    return line.str();
}

void Model::stage(int d, const int* ids, int pos, int rows, float* bridge, Output output, bool prompt,
                  StudyRequest* req, int first, int last, int window, const DecodeRows* group) {
    if (first < 0) {
        first = cuts[d];
        last = cuts[d + 1];
    }
    GPU(cudaSetDevice(d));
    Card& c = cards[d];
    std::lock_guard guard(c.lock);
    auto s = c.stream;
    K::RopeScaling rope;
    rope.freq_base = 5000000;
    const bool fast_norm = fast_attention && K::native_norm_rope_usable(Head, 64);
    const size_t bytes = rows * Hidden * sizeof(float);
    // Each position is repeated once per head. Q and K have different head counts.
    const int key_base = rows * (Q / Head);
    for (int t = 0; t < rows; t++) {
        const int at = group ? group->position[t] : pos + t;
        std::fill_n(c.pos_table.data() + t * (Q / Head), Q / Head, at);
        std::fill_n(c.pos_table.data() + key_base + t * (KV / Head), KV / Head, at);
    }
    GPU(cudaMemcpyAsync(c.positions, c.pos_table.data(), rows * ((Q + KV) / Head) * sizeof(int), cudaMemcpyHostToDevice,
                        s));
    if (first == 0) {
        GPU(cudaMemcpyAsync(c.ids, ids, rows * sizeof(int), cudaMemcpyHostToDevice, s));
        K::iq_embed_rows(Q80, embedding, Hidden / 32 * 34, c.ids, rows, Hidden, c.x, s);
    } else
        GPU(cudaMemcpyAsync(c.x, bridge, bytes, cudaMemcpyHostToDevice, s));

    // The prompt TC reduction rounds differently from single-row MMVQ.
    // Keep the MMVQ order for speculative and concurrent decode as well.
    bool use_fast_projections = fast_projections && prompt;
    bool graph = decode_graph && !group && active_slot == 0 && !prompt && rows == 1 && !req && !window && !routes;
    const int short_limit = short_decode_limit(mode, split_decode);
    const bool tiled = pos >= short_limit;
    CpuExperts* cpu = nullptr;
    const int cpu_share = tuning.percent(c.schedule.cpu_percent);
    if (cpu_share && !req && !window) {
        if (prompt) cpu = c.prompt_cpu.get();
        else if (rows == 1) cpu = cpu_experts.get();
        if (cpu) cpu->set_percent(cpu_share);
    }
    for (int i = first; i < last; i++) {
        Layer& l = layers[i];
        // The graph captures the slot address, not the current sequence length.
        const int base = req ? req->base : 0;
        const auto plane = l.kv.slot(active_slot, stride, mode);
        if (!group) plane.fetch(mode, stride, base, pos);
        auto project = [&] {
            auto rms = [&](float* in, const char* name, float* out, int width) {
                K::native_qsa_rms_norm_weighted(in, l.f32(name), out, width, rows, 1e-6f, s);
            };
            if (fast_norm) rms_hidden(c.x, nullptr, l.f32("attn_norm.weight"), c.norm, rows, s);
            else rms(c.x, "attn_norm.weight", c.norm, Hidden);
            K::quantize_q8_1_rows(c.norm, rows, Hidden, c.quant, s);
            auto *q = c.qkv, *k = q + rows * Q, *v = k + rows * KV;
            dense_qkv(l.weights.at("attn_q.weight"), c.quant, q, rows, s, use_fast_projections);
            // M2 normalizes the entire projection first, then rotates 64 channels per head.
            if (fast_norm)
                rms_rotate(q, k, l.f32("attn_q_norm.weight"), l.f32("attn_k_norm.weight"), c.positions, rows, s);
            else {
                rms(q, "attn_q_norm.weight", q, Q);
                rms(k, "attn_k_norm.weight", k, KV);
                rotate_heads(q, rows * Q / Head, rope, c.positions, s);
                rotate_heads(k, rows * KV / Head, rope, c.positions + key_base, s);
            }
            static const bool grouped_gqa = [] {
                const char* value = std::getenv("STRATA_MM2_GQA");
                return value && !std::strcmp(value, "1");
            }();
            half* kv = window ? layers[cuts[d]].kv.device + size_t(i - first) * kv_words(window, mode) : plane.device;
            if (group) {
                for (int t = 0; t < rows; ++t) {
                    auto target = l.kv.slot(group->slot[t], stride, mode);
                    int cursor = group->position[t];
                    target.fetch(mode, stride, 0, cursor);
                    attention(q + t*Q, k + t*KV, v + t*KV, target.device, cursor, c.att + t*Q, s,
                              1, 0, stride, c.attention_scratch, {}, mode, false, split_decode, c.rotated_q);
                    target.commit(mode, stride, cursor, 1);
                }
            } else if (graph)
                decode_attention(q, k, v, kv, c.positions, c.att, s, stride, c.attention_scratch,
                                 mode, short_limit, tiled, c.rotated_q);
            else
                attention(q, k, v, kv, pos, c.att, s, rows, req ? req->base : 0, window ? window : stride,
                          c.attention_scratch, grouped_gqa ? c.prefill_work : std::span<float>{},
                          mode, fast_attention, split_decode && !prompt, c.rotated_q);
            K::quantize_q8_1_rows(c.att, rows, Q, c.quant, s);
            dense_q8(l.weights.at("attn_output.weight"), c.quant, c.tmp, Q, Hidden, rows, s, use_fast_projections);
            if (fast_norm) rms_hidden(c.x, c.tmp, l.f32("ffn_norm.weight"), c.norm, rows, s);
            else {
                residual(c.x, c.tmp, s, rows);
                rms(c.x, "ffn_norm.weight", c.norm, Hidden);
            }
            if (req && req->capture_length && req->score_start < 0)
                req->capture(i, pos, rows, c.norm, s);
            if (c.file) c.file->stage_input(c.norm, rows, s);
            dense_gate(c.norm, l.f32("ffn_gate_inp.weight"), c.logits, rows, s);
            strata::ling32::gpu::alflb_route(c.logits, nullptr, l.f32("exp_probs_b.bias"), Experts, 1, 1, Top, 1.f, true,
                                             c.ids, c.weights, rows, s);
            if (skip_tau && !prompt && !req)
                strata::ling32::gpu::prune_experts(c.ids, c.weights, rows, Top, skip_tau, s);
        };
        // A fully resident layer never swaps slots. Its decode graph can
        // consume the router output on device without the host scheduling misses.
        if (graph && resident_graph && l.fully_resident && count_experts == Experts && trace.empty() &&
            (!elastic || std::all_of(c.banks, c.banks + l.groups.size(), [i](auto& bank) { return bank.full(i); }))) {
            c.graph.run_resident(i, tiled, l.ranges, s, project, [&] { residual(c.x, c.tmp, s, 1); });
            if (!group) plane.commit(mode, stride, base + pos, rows);
            continue;
        }
        int* selected = c.selected.data();
        BatchMoe::Stats stats;
        BatchMoe::Partition partition;
        const bool skip_tail = tail_rank && !prompt && !req && !group;
        const bool turbo = turbo_ssd && c.file && rows == 1 && !prompt && !req;
        const bool partitioned = helpers || skip_tail || turbo;
        auto fetch_experts = [&] {
            if (skip_tail) partition.dropped = BatchMoe::tail_misses(l.ranges, selected, rows, tail_rank);
            if (turbo && c.file->turbo(i, selected, c.gates.data(), turbo_threshold, partition.dropped)) {
                GPU(cudaMemcpyAsync(c.weights, c.gates.data(), Top*sizeof(float), cudaMemcpyHostToDevice, s));
                // The helper can read the rescaled gates on a different stream.
                if (helpers) GPU(cudaStreamSynchronize(s));
            }
            if (helpers) helpers->begin(partition, i, d, l.ranges, c.norm, c.weights, selected, rows, prompt);
            if (c.file) {
                auto file = c.file->load(i, selected, rows, partition.dropped);
                c.stats.file_blobs += file.blobs;
                c.stats.file_bytes += file.bytes;
            }
        };
        if (graph) {
            if (c.file || partitioned)
                stats = c.graph.run(i, tiled, l.ranges, selected, s, cpu, project, fetch_experts, &partition);
            else stats = c.graph.run(i, tiled, l.ranges, selected, s, cpu, project);
        } else {
            project();
            if (cpu) cpu->stage_input(c.norm, s, rows);
            GPU(cudaMemcpyAsync(selected, c.ids, rows * Top * sizeof(int), cudaMemcpyDeviceToHost, s));
            if (turbo || routes || (req && req->wants_routes()))
                GPU(cudaMemcpyAsync(c.gates.data(), c.weights, rows * Top * sizeof(float), cudaMemcpyDeviceToHost, s));
            GPU(cudaStreamSynchronize(s));
            if (c.file || partitioned) fetch_experts();
        }
        if (!group) plane.commit(mode, stride, base + pos, rows);
        if (count_experts < Experts)
            for (int k = 0; k < rows * Top; ++k)
                require(selected[k] >= 0 && selected[k] < count_experts, "router selected padded row");
        if (!trace.empty()) std::copy_n(selected, rows * Top, trace.data() + (size_t(i) * Context + pos) * Top);
        if (profile.collecting()) profile.observe(i, selected, rows);
        if (routes) routes->observe(prompt, i, rows, selected, c.gates.data());
        if (req) {
            for (int t = 0; t < rows; t++) {
                const size_t dst = (size_t(pos + t) * Layers + i) * Top;
                float total = 0;
                for (int j = 0; j < Top; j++) {
                    int id = selected[t * Top + j];
                    if (id < 0 || id >= Experts || mask[i * Experts + id])
                        throw std::runtime_error("invalid or masked expert");
                    if (!req->wants_routes()) continue;
                    float g = c.gates[t * Top + j];
                    req->chosen.at(dst + j) = id;
                    req->gates.at(dst + j) = g;
                    total += g;
                }
                if (req->wants_routes() && !(std::abs(total - 1.f) < 1.e-4f))
                    throw std::runtime_error("invalid router sum");
            }
        }
        const auto& layout = l.groups[0].layout;
        if (graph || rows > 1 || l.groups.size() > 1 || cpu || partitioned || skip_tau) {
            if (!graph) stats = c.moe.run_groups(l.ranges, c.norm, selected, c.weights, c.tmp, rows, s, cpu,
                                                 partitioned ? &partition : nullptr);
            c.stats.skipped += stats.skipped;
            c.stats.peer += stats.peer;
            c.stats.cpu += stats.cpu;
            c.stats.misses += stats.misses;
            c.stats.uploads += stats.uploads;
            c.stats.bytes += stats.bytes;
        } else {
            const auto& locations = c.banks[0].at(i);
            const size_t stride = layout.bytes;
            for (int j = 0; j < Top; j++) {
                int id = selected[j];
                require(id >= 0 && id < Experts, "invalid expert index");
                const Byte* slot = locations.device[id];
                if (!slot) {
                    auto dst = c.staging + j * stride;
                    GPU(cudaMemcpyAsync(dst, locations.host[id], stride, cudaMemcpyHostToDevice, s));
                    slot = dst;
                    ++c.stats.misses;
                    ++c.stats.uploads;
                    c.stats.bytes += stride;
                }
                c.host_pointers[j] = reinterpret_cast<unsigned long long>(slot);
            }
            GPU(cudaMemcpyAsync(c.pointers, c.host_pointers, sizeof c.host_pointers, cudaMemcpyHostToDevice, s));
            K::quantize_q8_1_rows(c.norm, 1, Hidden, c.quant, s);
            K::native_expert_grouped(layout, c.pointers, c.indices, c.groups, c.indices, c.tokens, Top, Top, c.quant,
                                     c.scratch, c.parts, s);
            K::native_moe_combine(c.parts, c.weights, nullptr, c.tmp, Hidden, Top, s);
        }
        int peer_swaps = helper_config.swaps();
        for (size_t j = 0; j < l.groups.size(); ++j) {
            if (window_adapt && !prompt && !req) {
                c.banks[j].count_window(i, selected, rows);
                continue;
            }
            int swaps = c.banks[j].observe(i, selected, rows, s, helpers.get(), &peer_swaps, c.copies.get());
            c.stats.swaps += swaps;
            c.stats.exchange += swaps * l.groups[j].layout.bytes;
        }
#ifdef MM2_EXPERT_OFFSETS
        if (l.offsets) {
            offset_residual(c.x, c.tmp, c.ids, c.weights, l.offsets, s, rows);
            continue;
        }
#endif
        residual(c.x, c.tmp, s, rows);
    }
    if (cpu) {
        auto reading = cpu->take_sample();
        if (!prompt && tuning.pcie < 0 && c.schedule.refine(reading))
            std::cerr << "schedule gpu=" << d << " link_gbps=" << c.schedule.link_gbps
                      << " pool_gbps=" << c.schedule.pool_gbps << " cpu_pct=" << c.schedule.cpu_percent
                      << " update=" << c.schedule.updates << "\n";
    }
    if (window_adapt && adaptive && !prompt && !req && last == Layers) adapt_window();
    if (c.copies) c.copies->join(s);
    if (last != Layers)
        GPU(cudaMemcpyAsync(bridge, c.x, bytes, cudaMemcpyDeviceToHost, s));
    else if (req && req->score_start >= 0) {
        std::vector<float> logits(Vocab);
        for (int t = 0; t < rows; t++) {
            int row = pos + t - req->score_start;
            if (row < 0) continue;
            K::native_qsa_rms_norm_weighted(c.x + t * Hidden, final_norm, c.norm, Hidden, 1, 1e-6f, s);
            K::native_q6_k_f32(head, c.norm, c.quant, c.logits, Hidden, Vocab, 1, s);
            GPU(cudaMemcpyAsync(logits.data(), c.logits, Vocab * sizeof(float), cudaMemcpyDeviceToHost, s));
            GPU(cudaStreamSynchronize(s));
            req->measure(row, logits);
        }
    } else if (output.scores || !output.draws.empty()) {
        // A prompt needs just its last row. A verify window needs all rows.
        auto* scores = output.scores;
        const int count = scores ? int(scores->size() / Vocab) : int(output.draws.size());
        require(count >= 1 && count <= rows && count <= outputs() &&
                (!scores || scores->size() == size_t(count) * Vocab), "invalid output head batch");
        K::native_qsa_rms_norm_weighted(c.x + (rows - count) * Hidden, final_norm, c.norm, Hidden, count, 1e-6f, s);
        K::native_q6_k_f32(head, c.norm, c.quant, c.logits, Hidden, Vocab, count, s);
        if (!output.draws.empty()) {
            head_pick.pick(c.logits, output.draws, s);
            return;
        }
        GPU(cudaMemcpyAsync(scores->data(), c.logits, scores->size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    GPU(cudaStreamSynchronize(s));
}

int Model::draw_one(int token, int pos, Draw draw) {
    float bridge[Hidden];
    for (int d = 0; d < n_cards; ++d)
        stage(d, &token, pos, 1, bridge, Output(std::span{&draw, 1}), false);
    return draw.token;
}

// Prefill retries, logprobs and suffix verification also use the same draw
// counter as ordinary decode, even when the raw logits are on the host.
int Model::sample(Sampler& sampler, std::vector<float>& scores, const std::vector<int>& history, int made) {
    if (!gpu_sampler) return sampler.next(scores, history);
    require(scores.size() == Vocab, "invalid sampler vocabulary");
    auto& c = cards[n_cards-1];
    GPU(cudaSetDevice(n_cards-1));
    GPU(cudaMemcpyAsync(c.logits, scores.data(), Vocab * sizeof(float), cudaMemcpyHostToDevice, c.stream));
    Draw draw{&sampler, history, made};
    head_pick.pick(c.logits, {&draw, 1}, c.stream);
    return draw.token;
}

void Model::decode(const DecodeRows& group, std::vector<float>& scores, std::span<Draw> draws) {
    const int n = group.size;
    require(n > 0 && n <= parallel && n <= capacity, "invalid decode group");
    for (int t = 0; t < n; ++t)
        require(group.slot[t] >= 0 && group.slot[t] < parallel &&
                group.position[t] >= 0 && group.position[t] < stride, "decode slot or cursor out of range");
    require(draws.empty() || (gpu_sampler && int(draws.size()) == n), "invalid slot draws");
    if (draws.empty()) scores.resize(size_t(n)*Vocab);
    if (n == 1) {
        active_slot = group.slot[0];
        if (draws.empty()) forward(group.token.data(), 1, group.position[0], 1, &scores, false);
        else draws[0].token = draw_one(group.token[0], group.position[0], draws[0]);
        return;
    }
    const auto output = draws.empty() ? Output(&scores) : Output(draws);
    std::vector<float> bridge(size_t(n)*Hidden);
    for (int d = 0; d < n_cards; ++d)
        stage(d, group.token.data(), 0, n, bridge.data(), output, false, nullptr, -1, -1, 0, &group);
}

#include "prefill_loan.inc"

// Each stage owns its card and KV slice. A later chunk can use the stage once
// the preceding chunk has left it. Only the final row needs vocabulary logits.
void Model::forward(const int* ids, int length, int start, int batch, std::vector<float>* scores, bool prompt,
                    StudyRequest* req, const std::function<void(int)>& progress) {
    const auto schedule = tuning.prompt(pipeline);
    if (schedule.cost && prompt && !req && n_cards > 1) {
        batch = schedule.batch(length, batch, n_cards);
        std::cerr << "pipeline prompt=" << length << " chunk=" << batch << " ratio=" << schedule.cost << "\n";
    }
    if (auto_prefill && prompt && !req && std::min(batch, length) > permanent_rows()) {
        PrefillLoan loan{*this};
        try {
            batch = loan.fit(std::min(length, batch));
            chunks(ids, length, start, batch, scores, prompt, req, progress);
        } catch (...) {
            loan.release();
            throw;
        }
        loan.release();
        return;
    }
    chunks(ids, length, start, batch, scores, prompt, req, progress);
}

void Model::chunks(const int* ids, int length, int start, int batch, std::vector<float>* scores, bool prompt,
                   StudyRequest* req, const std::function<void(int)>& progress) {
    std::vector<float> bridge(size_t(length) * Hidden);
    if (length > stride) {
        // Only an isolated, complete prefill may discard finished layers' KV. The
        // FP32 residual bridge carries all tokens between groups, with position
        // and causal mask unchanged. Never apply this to a reusable chat prefix.
        require(req && req->capture_length == length && req->base == 0 && start == 0 &&
                length <= capture_context && !scores && prompt && req->score_start < 0,
                "oversized prefill outside isolated capture");
        int window = (length + 127) / 128 * 128;
        for (int d = 0; d < n_cards; ++d) {
            int width = (cuts[d + 1] - cuts[d]) * stride / window;
            require(width > 0, "capture KV window too large");
            for (int first = cuts[d]; first < cuts[d + 1]; first += width) {
                int last = std::min(first + width, cuts[d + 1]);
                for (int off = 0; off < length; off += batch)
                    stage(d, ids + off, off, std::min(batch, length - off), bridge.data() + size_t(off) * Hidden,
                          nullptr, true, req, first, last, window);
            }
        }
        return;
    }
    auto run = [&](int d, int off) {
        int n = std::min(batch, length - off);
        stage(d, ids + off, start + off, n, bridge.data() + size_t(off) * Hidden, off + n == length ? scores : nullptr,
              prompt, req);
        // Only the last pipeline stage commits a reusable prefix. A cancellation
        // here wakes all workers through the same path as an interrupted stage.
        if (progress && d+1 == n_cards) progress(off+n);
    };
    if (n_cards == 1 || batch == 1 || length <= batch) {
        for (int off = 0; off < length; off += batch)
            for (int d = 0; d < n_cards; d++)
                run(d, off);
        return;
    }
    std::mutex mutex;
    std::condition_variable signal;
    std::exception_ptr failure;
    int complete[MaxCards]{};
    std::vector<std::jthread> workers;
    for (int d = 0; d < n_cards; d++)
        workers.emplace_back([&, d] {
            strata::aux_cpus::pin_current_thread();
            try {
                for (int off = 0; off < length; off += batch) {
                    {
                        std::unique_lock lock(mutex);
                        signal.wait(lock, [&] { return failure || !d || complete[d - 1] > off; });
                        if (failure) return;
                    }
                    run(d, off);
                    {
                        std::lock_guard lock(mutex);
                        complete[d] = off + batch;
                    }
                    signal.notify_all();
                }
            } catch (...) {
                {
                    std::lock_guard lock(mutex);
                    if (!failure) failure = std::current_exception();
                }
                signal.notify_all();
            }
        });
    workers.clear();
    if (failure) std::rethrow_exception(failure);
}

std::vector<int> parse_ids(const std::string& text, size_t max_length = Context) {
    require(!text.empty() && text.back() != ',', "invalid input token list");
    std::vector<int> ids;
    std::istringstream parts(text);
    std::string part;
    while (std::getline(parts, part, ',')) {
        size_t end = 0;
        int token = std::stoi(part, &end);
        require(end == part.size() && token >= 0 && token < Vocab, "invalid input token");
        ids.push_back(token);
    }
    require(!ids.empty() && ids.size() <= max_length, "invalid prompt length");
    return ids;
}

void report(const char* phase, int n, double seconds, const Counters& stats) {
    std::cerr << phase << " tokens=" << n << " seconds=" << seconds << " tok/s=" << (n / seconds)
              << " RAM_hits=" << stats.misses << "/" << size_t(n) * Top * Layers << " uploads=" << stats.uploads
              << " expert_H2D_MiB=" << double(stats.bytes) / MiB << " swaps=" << stats.swaps
              << " swap_MiB_each_direction=" << double(stats.exchange) / MiB << "\n";
}

void compare_logits(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0, n = 0, peak = 0;
    for (int i = 0; i < Vocab; i++) {
        double diff = double(b[i]) - a[i];
        e += diff * diff;
        n += double(a[i]) * a[i];
        peak = std::max(peak, std::abs(diff));
    }
    require(std::isfinite(e) && n > 0, "invalid comparison");
    std::cerr << "reference_top1=" << (std::max_element(a.begin(), a.end()) - a.begin())
              << " batch_top1=" << (std::max_element(b.begin(), b.end()) - b.begin())
              << " relative_L2=" << std::sqrt(e / n) << " max_abs=" << peak << "\n";
}

void generate(Model& model, const std::vector<int>& ids, int limit, bool compare, Routes* routes) {
    int length = ids.size();
    std::vector<float> scores(Vocab), baseline;
    auto prefill = [&](int batch, const char* label, std::vector<float>* logits) {
        const auto t = Clock::now();
        model.forward(ids.data(), length, 0, batch, logits, true);
        double seconds = std::chrono::duration<double>(Clock::now() - t).count();
        std::cerr << "batch=" << batch << " ";
        report(label, length, seconds, model.take_stats());
    };
    std::vector<Byte> reference_ids;
    auto compare_output = [&] {
        compare_logits(baseline, scores);
        size_t common = 0;
        for (int layer = 0; layer < Layers; layer++)
            for (int pos = 0; pos < length; ++pos) {
                size_t base = (layer * Context + pos) * Top;
                auto start = reference_ids.data() + base;
                for (int k = 0; k < Top; k++)
                    common += std::find(start, start + Top, model.trace[base + k]) != start + Top;
            }
        std::cerr << "route_overlap=" << common << "/" << size_t(Layers) * length * Top
                  << " identical_ranked_routes=" << (reference_ids == model.trace) << "\n";
        if (!model.fast_projections)
            require(baseline == scores && reference_ids == model.trace, "batched output differs from reference");
    };
    if (compare) {
        model.routes = nullptr;
        for (auto& c : model.cards) {
            for (auto& bank : c.banks) bank.set_adaptive(false);
        }
        // Exercise the CUDA kernels before timing the first serial request.
        model.forward(ids.data(), 1, 0, 1, &scores, true);
        model.take_stats();
        baseline.resize(Vocab);
        model.trace.resize(Layers * Context * Top);
        prefill(1, "reference", &baseline);
        reference_ids = model.trace;
        for (int b : {32, 64, 128, 256, 512, 1024})
            if (b <= model.capacity && (b < model.capacity || model.adaptive)) {
                prefill(b, "static", &scores);
                compare_output();
            }
        if (model.capacity > 1) {
            model.fast_projections = !model.fast_projections;
            prefill(model.capacity, model.fast_projections ? "fast_projections" : "reference_projections", &scores);
            compare_output();
            model.fast_projections = !model.fast_projections;
        }
        for (auto& c : model.cards) {
            for (auto& bank : c.banks) bank.set_adaptive(model.adaptive);
        }
    }
    model.routes = routes;
    if (routes) routes->next_sample();
    prefill(model.capacity, "prefill", limit || compare ? &scores : nullptr);
    if (compare) {
        compare_output();
        model.trace.clear();
    }
    if (!limit) return;
    int next = length;
    auto decoding = Clock::now();
    for (int j = 0; j < limit; j++) {
        require(std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x); }),
                "non-finite logits");
        int token = std::max_element(scores.begin(), scores.end()) - scores.begin();
        std::cout << (j ? "," : "") << token << std::flush;
        if (token == model.eos || j + 1 == limit) break;
        model.forward(&token, 1, next++, 1, &scores, false);
    }
    std::cout << std::endl;
    if (next > length)
        report("decode", next - length, std::chrono::duration<double>(Clock::now() - decoding).count(),
               model.take_stats());
}

int number(const std::string& text, int low, int high) {
    size_t end = 0;
    int n = std::stoi(text, &end);
    require(end == text.size() && n >= low && n <= high, "invalid value " + text);
    return n;
}
#include "study.inc"
#include "vram.inc"
#include "chat.inc"
#ifdef MM2_CALIBRATION
#include "slot_check.inc"
#include "replay.inc"
#endif
} // namespace mm2

int main(int argc, char** argv) try {
    using namespace mm2;
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
#ifdef MM2_CALIBRATION
        std::cout << "strata-minimax-m2-probe " << STRATA_VERSION << '\n';
#else
        std::cout << "strata-minimax-m2 " << STRATA_VERSION << '\n';
#endif
        return 0;
    }
    require(mm2::set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID") == 0, "cannot set PCI order");
    // This affects only this standalone process. Honor an external override.
    require(mm2::set_env("STRATA_KQ_SPLIT", "1", false) == 0, "cannot select K-quant kernels");
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << Usage;
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]).starts_with("--")) {
        // Strata's probe invokes an individual flag with no value.
        const std::string key = "  " + std::string(argv[1]);
        if (Usage.find(key + " ") == Usage.npos && Usage.find(key + "\n") == Usage.npos)
            throw std::invalid_argument("unknown argument: " + std::string(argv[1]));
    }
    if (argc < 3) throw std::invalid_argument(std::string(Usage));
    bool plan = std::string(argv[2]) == "--plan", compare = false;
    bool serve = std::string(argv[1]) == "--serve";
    require(!serve || (argc >= 4 && std::string(argv[2]) == "--model"), "expected --serve --model MODEL");
    int check_steps = 0;
    bool replay_mode = false;
#ifdef MM2_CALIBRATION
    replay_mode = !serve && std::string_view(argv[2]) == "--replay";
    if (!serve && std::string(argv[2]) == "--check-slots") {
        require(argc > 3, "--check-slots expects a step count");
        check_steps = number(argv[3], 1, ChatLimit-1);
    }
#endif
    bool chat = check_steps || replay_mode || serve || std::string(argv[2]) == "--chat";
    Model model;
    CpuPlacement placement;
    model.study = std::string(argv[2]) == "--study";
    int limit = (plan || model.study || chat) ? 0 : number(argv[2], 0, Context);
    std::string csv, inputs;
    std::vector<std::vector<int>> prompts;
    auto parse = [&](const std::string& line) {
        auto ids = parse_ids(line);
        require(ids.size() + std::max(limit - 1, 0) <= Context, "context exceeds 4096");
        return ids;
    };
    for (int i = serve || check_steps ? 4 : 3; i < argc; i++) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string {
            require(i + 1 < argc, "missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--parallel") {
            model.parallel = number(value(), 1, DecodeRows::MaxSlots);
        } else if (arg == "--suffix-draft") {
            model.suffix = number(value(), 3, 32);
        } else if (arg == "--lookup-max-t") {
            model.lookup_t = number(value(), 2, Lookup::MaxRows);
        } else if (arg == "--adapt-async") {
            model.adapt_async = number(value(), 0, 1);
        } else if (arg == "--adapt-every" || arg == "--adapt-swaps") {
            model.window_adapt = true;
            if (arg == "--adapt-every") model.adapt_every = number(value(), 0, 1048576);
            else model.adapt_swaps = number(value(), 0, Layers*Experts);
        } else if (arg == "--adapt-decay" || arg == "--adapt-min-gain") {
            model.window_adapt = true;
            const auto text = value();
            size_t end = 0;
            const double x = std::stod(text, &end);
            require(end == text.size() && std::isfinite(x) && x >= 0 &&
                    x <= (arg == "--adapt-decay" ? 1. : 1048576.), "invalid adaptive tier setting");
            if (arg == "--adapt-decay") model.adapt_decay = strata::program::adapt_decay_checked(x);
            else model.adapt_min_gain = float(x);
        } else if (arg == "--cpu-experts" || arg == "--pool-workers") {
            const std::string workers = value();
            model.auto_workers = workers == "auto";
            if (!model.auto_workers) model.cpu_workers = number(workers, 1, 256);
        } else if (arg == "--pool-affinity") placement.set_affinity(value());
        else if (arg == "--pool-cores") placement.cores = value();
        else if (arg == "--host-core") placement.host = value();
        else if (arg == "--aux-cpus") placement.aux = value();
        else if (arg == "--pool-tasks") placement.tasks = number(value(), 0, 4096);
        else if (arg == "--no-host-worker") placement.host_works = false;
        else if (arg == "--pcie-frac") {
            const std::string share = value();
            model.auto_cpu = share == "auto";
            if (!model.auto_cpu) {
                size_t end = 0;
                model.pcie_fraction = std::stod(share, &end);
                require(end == share.size() && model.pcie_fraction >= 0 && model.pcie_fraction <= 1,
                        "--pcie-frac expects auto or a number in 0..1");
            }
        } else if (arg == "--skip-tau" || arg == "--turbo-ssd-threshold") {
            const std::string text = value();
            size_t end;
            const float v = std::stof(text, &end);
            require(end == text.size() && v >= 0 && v <= 1, "expert threshold must be in 0..1");
            if (arg == "--skip-tau") model.skip_tau = v;
            else {
                require(v > 0, "--turbo-ssd-threshold must be positive");
                model.turbo_threshold = v;
            }
        } else if (arg == "--turbo-ssd") {
            model.turbo_ssd = true;
        } else if (arg == "--cpu-prefill") {
            model.cpu_prefill = number(value(), 1, Top);
        } else if (arg == "--prefill-pipe") {
            auto ratio = std::string(value());
            model.auto_pipe = ratio == "auto";
            if (!model.auto_pipe) model.pipeline.cost = number(ratio, 0, 1048576);
        } else if (arg == "--cpu-expert-pct") {
            model.cpu_percent = number(value(), 1, 100);
        } else if (arg == "--cpu-expert-kib") {
            model.cpu_limit = size_t(number(value(), 1, 65536))*1024;
        } else if (arg == "--vram-elastic") {
            model.elastic = true;
        } else if (arg == "--vram-segment-mib") {
            model.segment_mib = number(value(), 64, 1048576);
        } else if (arg == "--vram-reserve-mib") {
            model.reserve_mib = number(value(), 0, 1048576);
        } else if (arg == "--expert-profile") {
            model.profile.input = value();
        } else if (arg == "--expert-profile-save") {
            model.profile.output = value();
        } else if (arg == "--expert-profile-save-every") {
            auto text = value();
            size_t end = 0;
            model.profile.minutes = std::stod(text, &end);
            require(end == text.size() && std::isfinite(model.profile.minutes) && model.profile.minutes >= 0,
                    "expected a nonnegative interval in minutes");
        } else if (arg == "--cache-order") {
            model.cache_order = value();
        } else if (arg == "--balance-layers") {
            model.balance_layers = true;
        } else if (arg == "--conversation-cache-mib") {
            model.session_config.budget = MiB*number(value(), 0, 1048576);
        } else if (arg == "--conversation-cache-slots") {
            model.session_config.slots = number(value(), 0, 4096);
        } else if (arg == "--conversation-cache-min-tokens") {
            model.session_config.min_tokens = number(value(), 0, ChatLimit);
        } else if (arg == "--conversation-cache-min-free-mib") {
            model.session_config.min_free = MiB*number(value(), 0, 1048576);
        } else if (arg == "--conversation-cache-rewind-keep") {
            model.session_config.rewind = number(value(), 0, ChatLimit);
        } else if (arg == "--session-files") {
            model.session_config.files = true;
        } else if (arg == "--kv-resident") {
            model.kv_resident = number(value(), 1, ChatLimit);
        } else if (arg == "--kv8") {
            model.mode = Kv::Q8;
        } else if (arg == "--kv") {
            const std::string format = value();
            if (format == "f16" || format == "fp16") model.mode = Kv::F16;
            else if (format == "q8_0" || format == "int8") model.mode = Kv::Q8;
            else if (format == "q4_0") model.mode = Kv::Q4;
            else if (format == "k8v4") model.mode = Kv::K8V4;
            else throw std::invalid_argument("unknown KV format " + format);
        } else if (arg == "--gpu-sampler") {
            model.gpu_sampler = true;
        } else if (arg == "--decode-graph") {
            model.decode_graph = true;
        } else if (arg == "--split-decode") {
            model.split_decode = true;
        } else if (arg == "--fast-experts") {
            model.fast_experts = true;
        } else if (arg == "--fast-attention") {
            model.fast_attention = true;
        } else if (arg.starts_with("--expert-cache-device")) {
            const int id = number(arg.substr(std::string("--expert-cache-device").size()), 1, MaxCards-1);
            const auto limit = value();
            model.helper_config.slots[id] = limit == "auto" ? -1 : number(limit, 1, Layers*Experts);
        } else if (arg == "--expert-cache-remote-placement") {
            const auto placement = value();
            require(placement == "stripe" || placement == "layer", "invalid helper placement");
            model.helper_config.by_layer = placement == "layer";
        } else if (arg == "--remote-expert-opt") {
            model.helper_config.reduce = true;
        } else if (arg == "--peer-device") {
            model.helper_config.peer = number(value(), 1, MaxCards-1);
        } else if (arg == "--peer-reserve-mib") {
            model.helper_config.reserve_mib = number(value(), 0, 1048576);
        } else if (arg == "--peer-slots") {
            model.helper_config.peer_slots = number(value(), 0, Layers*Experts);
        } else if (arg == "--peer-prefill-rows") {
            model.helper_config.prefill_rows = number(value(), -1, Top*MaxBatch);
        } else if (arg == "--peer-adapt-swaps") {
            model.helper_config.adapt = number(value(), -1, Experts);
        } else if (arg == "--tier") {
            model.tier = value();
            require(model.tier == "auto" || model.tier == "A" || model.tier == "B" || model.tier == "C",
                    "--tier expects auto, A, B, or C");
        } else if (arg == "--ram-budget-mib") {
            model.ram_cap = MiB * number(value(), 1, 1048576);
        } else if (arg == "--host-expert-mib") {
            model.host_cap = MiB * number(value(), 0, 1048576);
        } else if (arg == "--file-prefetch") {
            model.file_prefetch = number(value(), 0, Experts);
        } else if (arg == "--vram-mib") {
            model.vram_cap = MiB * number(value(), 1024, 1048576);
        } else if (arg == "--context") {
            require(chat || (plan && !model.study), "--context requires --serve, --chat or --plan");
            model.stride = number(value(), 256, ChatLimit);
        } else if (arg == "--tensor-map") {
            require(model.study, "--tensor-map is only for --study");
            model.tensor_map = value();
        } else if (arg == "--study-lanes") {
            require(model.study && !plan, "--study-lanes is only for --study");
            model.study_lanes = number(value(), 1, 8);
        } else if (arg == "--capture-pipeline") {
            require(plan || model.study, "--capture-pipeline requires --study or --plan");
            model.capture_pipeline = true;
        } else if (arg == "--capture-context") {
            require(plan || model.study, "--capture-context requires --study or --plan");
            model.capture_context = number(value(), Context, ChatLimit);
            model.study = true;
        } else if (arg == "--kv-pool") {
            require(plan || model.study, "--kv-pool requires --study or --plan");
            model.stride = number(value(), Context, ChatLimit);
            model.study = true;
        } else if (arg == "--batch" || arg == "--prefill-batch" || arg == "--prefill") {
            const std::string size = value();
            model.auto_prefill = size == "auto" || size.starts_with("auto:");
            model.capacity = size == "auto" ? MaxBatch : number(model.auto_prefill ? size.substr(5) : size, 1, MaxBatch);
        } else if (arg == "--fast-projections")
            model.fast_projections = true;
        else if (arg == "--adaptive")
            model.adaptive = true;
        else if (arg == "--rp-cache")
            model.rp_cache = model.adaptive = true;
#ifdef MM2_EXPERT_OFFSETS
        else if (arg == "--expert-offsets") {
            require(model.expert_offsets.empty(), "duplicate expert offsets");
            model.expert_offsets = value();
            require(!model.expert_offsets.empty(), "missing expert offsets");
        }
#endif
        else if (arg == "--route-stats")
            csv = value();
        else if (arg == "--compare")
            compare = true;
        else if (arg == "--input")
            inputs = value();
        else
            prompts.push_back(parse(arg));
    }
    std::ifstream file;
#if !defined(MM2_EXPERT_OFFSETS) && !defined(MM2_CALIBRATION)
    const char* fixed = std::getenv("STRATA_MM2_RESIDENT_GRAPH");
    model.resident_graph = model.decode_graph && (!fixed || std::string_view(fixed) != "0");
#endif
#ifdef MM2_CALIBRATION
    if (check_steps || replay_mode) model.resident_graph = model.decode_graph;
#endif
    const char* greedy = std::getenv("STRATA_MM2_GPU_GREEDY");
    model.device_greedy = model.decode_graph && (!greedy || std::string_view(greedy) != "0");
    if (model.adapt_async)
        require(model.adaptive && (chat || plan), "--adapt-async requires --adaptive with chat, serve or plan");
    if (model.window_adapt) {
        require(model.adaptive && (chat || plan), "adaptive settings require --adaptive and chat, serve or plan");
        if (!model.adapt_every || !model.adapt_swaps) model.adaptive = false;
    }
    if (model.auto_prefill) {
        require((chat || plan || check_steps) && !model.study, "--prefill auto requires chat, serve or plan");
        model.capacity = std::min(model.capacity, model.stride);
    }
    require(!check_steps || check_steps < model.stride, "slot check exceeds the context");
    require(model.parallel == 1 || ((serve || plan || check_steps) && !model.study && !model.capture_context &&
                model.capacity >= model.parallel), "--parallel needs --serve and --prefill-batch at least the slot count");
    require(!model.suffix || ((serve || plan) && model.capacity >= model.lookup_t),
            "--suffix-draft needs --serve and --prefill-batch at least --lookup-max-t");
    require(!model.decode_graph || chat || plan, "--decode-graph requires chat, serve or plan");
    require(!model.gpu_sampler || chat || plan, "--gpu-sampler requires chat, serve or plan");
    if (model.gpu_sampler) std::cerr << "Strata GPU sampler (Philox, sampled top-k capped at 64)\n";
    if (model.decode_graph) std::cerr << "CUDA graphs for single-token decode and resident experts\n";
    require(model.cpu_workers || model.auto_workers || !placement.requested(),
            "CPU placement settings require --cpu-experts");
    if (model.cpu_workers || model.auto_workers) placement.configure();
    if (model.auto_workers) {
        // The runtime pool chooses the count using topology, worker lists
        // and NUMA. Before the load only the presence of workers matters.
        model.cpu_workers = -1;
        if (!model.cpu_percent && model.pcie_fraction < 0) model.auto_cpu = true;
    }
    require(!model.cpu_percent || (!model.auto_cpu && model.pcie_fraction < 0),
            "choose only one of --pcie-frac and --cpu-expert-pct");
    require(model.cpu_workers || (!model.auto_cpu && model.pcie_fraction < 0 && !model.cpu_prefill),
            "--pcie-frac and --cpu-prefill require --cpu-experts");
    require(!model.cpu_percent || model.cpu_workers, "--cpu-expert-pct requires --cpu-experts");
    require(!model.cpu_limit || model.cpu_workers, "--cpu-expert-kib requires --cpu-experts");
    require(!model.cpu_workers || chat || plan, "--cpu-experts requires chat, serve or plan");
#ifndef STRATA_NATIVE_EXPERTS
    require(!model.cpu_workers, "CPU experts require STRATA_NATIVE_EXPERTS=ON");
#endif
    require(!model.elastic || serve || plan, "--vram-elastic requires serve or plan");
    require((!model.skip_tau && !model.turbo_ssd) || chat || plan, "expert skipping needs chat, serve or plan");
    require(!model.profile.enabled() || chat || plan, "expert profiles need chat, serve or plan");
    require(!model.rp_cache || !model.cache_order.empty(), "--rp-cache requires --cache-order");
    if (model.rp_cache) std::cerr << "RP expert placement, checks every 8 tokens, margin 6, prior 2\n";
    require(!model.capture_pipeline || (model.capture_context && model.capacity <= 256 &&
            model.stride <= model.capture_context),
            "--capture-pipeline requires --capture-context covering the pool and a batch up to 256");
    // Keep all layers' KV live so every chunk can pass to the next card immediately.
    if (model.capture_pipeline) model.stride = model.capture_context;
    require(!model.file_prefetch || model.host_cap != size_t(-1) || model.auto_tier(),
            "--file-prefetch needs --host-expert-mib, --tier auto or --tier C");
    require(!model.session_config.files || model.parallel == 1,
            "session files require a single slot");
    require(!model.session_config.enabled() || serve || plan, "conversation cache requires --serve or --plan");
    require(!model.kv_resident || (!model.capture_context && !model.study_lanes), "streamed KV requires one active prefill");
    require(!(model.mode != Kv::F16 || model.fast_attention || model.fast_experts || model.split_decode) || !model.capture_context,
            "use the reference attention, experts and FP16 KV to capture calibration inputs");
    if (model.split_decode) std::cerr << "Split decode attention beyond " << short_decode_limit(model.mode, true) << " positions\n";
    if (model.fast_experts) std::cerr << "Tensor core experts for supported groups at 128 or more rows\n";
    if (model.fast_attention) std::cerr << "Tensor core attention for prompt chunks of 16 or more rows\n";
    std::cerr << kv_name(model.mode) << " KV cache, " << double(model.parallel * Layers * kv_words(model.stride, model.mode) * sizeof(half)) / GiB
                  << " GiB across " << Layers << " layers\n";
    require(!model.capture_context || (!model.study_lanes && model.capture_context % 128 == 0 &&
            model.capture_context >= model.stride && model.stride > ShortContext),
            "--capture-context needs a multiple of 128, --kv-pool above 8192 and no --study-lanes");
    if (plan || model.study || chat)
        require(inputs.empty() && prompts.empty() && csv.empty() && !compare,
                "unexpected inputs for --plan, --study or --chat");
    else if (!inputs.empty()) {
        require(prompts.empty(), "use either --input or inline prompts");
        file.open(inputs);
        require(bool(file), "cannot open input file");
        require(file.peek() != EOF, "empty input file");
    } else
        require(!prompts.empty(), "missing input");
    std::unique_ptr<Routes> routes;
    if (!csv.empty()) {
        require(!std::filesystem::exists(csv), "route stats file already exists");
        routes = std::make_unique<Routes>();
    }
    if (chat || plan || replay_mode) model.tail_rank = strata::core::tail_skip_rank();
    model.load(argv[serve ? 3 : 1], plan);
    if (plan) return 0;
    if (model.cpu_workers && std::any_of(model.cards, model.cards+model.n_cards,
            [](const Card& c) { return c.schedule.cpu_percent > 0; })) {
        const int requested = model.auto_workers ? 0 : model.cpu_workers;
        const auto limit = model.cpu_limit ? model.cpu_limit : std::numeric_limits<size_t>::max();
        if (placement.measure) {
            std::vector<CpuExperts::Sample> samples;
            for (const auto& layer : model.layers) {
                int left = 2;
                for (const auto& group : layer.groups) {
                    if (!group.host || group.layout.bytes > limit) continue;
                    const int n = std::min(left, group.count - group.resident - group.remote - int(group.file.count()));
                    for (int j = 0; j < n; ++j)
                        samples.push_back({group.layout, group.host + j * group.layout.bytes});
                    left -= n;
                    if (!left) break;
                }
            }
            CpuExperts::choose_affinity(placement, requested, samples);
        }
        model.cpu_experts = std::make_unique<CpuExperts>(requested, limit,
            model.cpu_percent ? model.cpu_percent : 100, placement);
        model.cpu_workers = model.cpu_experts->workers();
        model.cpu_experts->place_helpers();
        for (const auto& layer : model.layers)
            for (const auto& group : layer.groups) model.cpu_experts->prepare(group.layout);
        if (model.cpu_prefill)
            for (auto& c : model.cards)
                if (c.schedule.cpu_percent)
                    c.prompt_cpu = std::make_unique<CpuExperts>(*model.cpu_experts, model.capacity, model.cpu_prefill);
        std::cerr << "CPU decode workers=" << model.cpu_workers << " max_expert_bytes="
                  << model.cpu_limit << " prefill_limit=" << model.cpu_prefill << "\n";
    }
    if (!model.file_enabled) std::cerr << "GGUF files closed. Starting inference.\n";
    else std::cerr << "Loader finished. File-tier weights stay mapped during inference.\n";
#ifdef MM2_CALIBRATION
    if (replay_mode) {
        replay(model);
        return 0;
    }
    if (check_steps) {
        check_slots(model, check_steps);
        return 0;
    }
#endif
    if (chat) {
        require(!serve || model.eos == 200020, "M2.7 server expects EOS 200020");
        try {
            chat_loop(model, serve);
        } catch (const std::exception& ex) {
            if (!serve) throw;
            // The detached LineInput reader may still own stdin while the
            // client waits for a reply. Avoid blocking on it during shutdown.
            std::cerr << "strata-minimax-m2: " << ex.what() << std::endl;
            std::cout << "ERR engine inference failed" << std::endl;
            std::_Exit(1);
        }
        return 0;
    }
    if (model.study) {
        study_loop(model);
        return 0;
    }
    int samples = 0;
    auto run = [&](const auto& ids) {
        std::cerr << "sample=" << ++samples << " adaptive=" << model.adaptive
                  << " fast_projections=" << model.fast_projections << "\n";
        generate(model, ids, limit, compare && samples == 1, routes.get());
    };
    for (auto& ids : prompts)
        run(ids);
    if (file.is_open()) {
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) run(parse(line));
        }
        require(file.eof() && samples, "failed to read token samples");
    }
    if (routes) {
        std::ostringstream contents;
        routes->write(contents);
        auto bytes = contents.str();
        std::FILE* out = std::fopen(csv.c_str(), "wx");
        require(out, "cannot create new stats file " + csv);
        bool ok = std::fwrite(bytes.data(), 1, bytes.size(), out) == bytes.size();
        require(std::fclose(out) == 0 && ok, "cannot finish writing stats");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "strata-minimax-m2: " << e.what() << "\n";
    return 1;
}
