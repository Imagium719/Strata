// Run the native server loop against a deterministic forward pass, without
// allocating the model. Count positions and check the actual wire responses.
#include "cpu_experts.hpp"
#include "sampler.hpp"
#include "lookup.hpp"
#include "decode_rows.hpp"
#include "sessions.hpp"
#include "strata/core/serve_input.hpp"
#include <chrono>
#include <functional>
#include <sstream>

namespace fixture {
using mm2::CpuExperts;
using mm2::Sampler;
using mm2::History;
using Clock = std::chrono::steady_clock;
constexpr int Hidden = 3072, Vocab = Sampler::TokenCount, Top = 8, Layers = 62;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}

std::vector<int> parse_ids(const std::string& input, size_t) {
    std::istringstream stream(input);
    std::vector<int> ids;
    for (std::string part; std::getline(stream, part, ',');) ids.push_back(std::stoi(part));
    return ids;
}

struct Model {
    bool elastic = true, device_greedy = true, gpu_sampler = false;
    int picks = 0;
    std::string calibration_info() const { return {}; }
    mm2::RequestSchedule tuning;
    std::vector<mm2::RequestSchedule> schedules;
    int sample(Sampler& sampler, std::vector<float>& row, const std::vector<int>& history, int) {
        return sampler.next(row, history);
    }
    int draw_one(int token, int pos, mm2::Draw) {
        ++picks;
        std::vector<float> scores(Vocab);
        forward(&token, 1, pos, 1, &scores, false);
        return std::max_element(scores.begin(), scores.end()) - scores.begin();
    }
    std::string vram(const std::string& cmd) {
        if (cmd != "VRAM 1024 0") throw std::invalid_argument("invalid reserve");
        return "VRAM reserve_mib=1024";
    }
    int checkpoints = 0;
    bool closed = false;
    void save_profile(bool closing) { ++checkpoints; closed = closing; }
    int stride = 256, capacity = 32, eos = 200020;
    int suffix = 0, lookup_t = 4, active_slot = 0, parallel = 1;
    std::unique_ptr<CpuExperts> cpu_experts;
    std::unique_ptr<mm2::Sessions> sessions;
    struct Stats { size_t misses = 0, bytes = 0, exchange = 0, uploads = 0, cpu = 0, file_blobs = 0, file_bytes = 0, peer = 0, skipped = 0; };
    Stats take_stats() { return {}; }
    std::vector<std::pair<int, int>> chunks;

    int widest = 0;
    void decode(const mm2::DecodeRows& rows, std::vector<float>& logits, std::span<mm2::Draw> draws = {}) {
        widest = std::max(widest, rows.size);
        logits.assign(size_t(rows.size) * Vocab, 0.f);
        for (int t = 0; t < rows.size; ++t)
            logits[size_t(t) * Vocab + rows.token[t] + rows.slot[t] + rows.position[t]] = 10.f;
        for (int t = 0; t < int(draws.size()); ++t)
            draws[t].token = rows.token[t] + rows.slot[t] + rows.position[t];
    }
    void forward(const int* input, int count, int start, int, std::vector<float>* scores, bool prompt,
                 void* = nullptr, const std::function<void(int)>& progress = {}) {
        std::fill(scores->begin(), scores->end(), 0.f);
        if (prompt) {
            chunks.emplace_back(start, count);
            schedules.push_back(tuning);
            (*scores)[5] = 3.f;
            (*scores)[6] = 2.f;
            progress(count);
        } else if (suffix) {
            widest = std::max(widest, count);
            if (scores->size() != size_t(count) * Vocab) throw std::runtime_error("wrong head batch");
            for (int t = 0; t < count; ++t) {
                const int next = input[t] == 5 ? 7 : input[t] == 7 ? 22 : eos;
                (*scores)[size_t(t) * Vocab + next] = 10.f;
            }
        } else {
            (*scores)[eos] = 10.f;
        }
    }
};

#include "chat.inc"
} // namespace fixture

int main() {
    fixture::Model model;
    std::istringstream commands(
        "VRAM 1024 0\nVRAM -3\n"
        "GEN 2 penalty_repeat=2 1,2,5\n"  // modifies scores, then feeds 6
        "GEN 1 unsupported=1 1,2,5\n"     // rejected without losing the prefix
        "GEN 2 1,2,5\n"                   // retry uses the original unpenalized logits
        "GEN 1 1,2,7\n"                   // same length, different final token
        "GEN 1 1,2\n"                     // shorter prefix needs a fresh final row
        "GEN 1 logprobs=2 logit_bias=5:-100 1,2\n"
        "GEN 1 logprobs=0 allowed=5,6,7 logit_bias=7:100 1,2\n"
        "GEN 1 logit_bias=200054:1 1,2\n"
        "QUIT\n");
    std::ostringstream responses;
    auto input = std::cin.rdbuf(commands.rdbuf());
    auto output = std::cout.rdbuf(responses.rdbuf());
    fixture::chat_loop(model, true);
    std::cin.rdbuf(input);
    std::cout.rdbuf(output);
    const auto wire = responses.str();
    if (wire.find("vram_elastic=1") == std::string::npos ||
        wire.find("VRAM reserve_mib=1024\nERR invalid reserve\n") == std::string::npos) return 12;
    if (model.picks != 1) return 13;
    if (!model.closed || model.checkpoints < 2) return 11;
    if (wire.find("T 6\nT 200020\nDONE 2 3 ") == std::string::npos ||
        wire.find("ERR unsupported GEN key\nRESUME 3\nT 5\nT 200020\nDONE 2 3 ") == std::string::npos)
        return 1;
    if (wire.find("T 6\nLP ") == std::string::npos || wire.find(" 5:") == std::string::npos ||
        wire.find("T 7\nLP ") == std::string::npos || wire.find("ERR logit_bias") == std::string::npos) return 3;
    if (model.chunks != std::vector<std::pair<int, int>>{{0, 3}, {2, 1}, {1, 1}}) return 2;

    fixture::Model tuned;
    std::istringstream probes("GEN 1 pipe=192 pcie_frac=0.25 ckpt=0 1,2,3\n"
                              "GEN 1 1,2,3\nGEN 1 pipe=-1 1\nGEN 1 pcie_frac=1.5 2\nQUIT\n");
    std::ostringstream probe_wire;
    input = std::cin.rdbuf(probes.rdbuf());
    output = std::cout.rdbuf(probe_wire.rdbuf());
    fixture::chat_loop(tuned, true);
    std::cin.rdbuf(input);
    std::cout.rdbuf(output);
    if (tuned.schedules.size() != 2 || tuned.schedules[0].pipe != 192 || tuned.schedules[0].pcie != .25 ||
        tuned.schedules[1].pipe != -1 || tuned.schedules[1].pcie != -1 ||
        probe_wire.str().find("ERR invalid prefill pipe cost") == std::string::npos ||
        probe_wire.str().find("ERR invalid PCIe fraction") == std::string::npos) return 14;

    fixture::Model speculative;
    speculative.suffix = 3;
    // After 5, draft 7,8,9. The target agrees on 7 then replaces 8 with 22.
    // A later request may only reuse what actually made it through the target.
    std::istringstream repeated("GEN 7 1,2,3,5,7,8,9,1,2,3\n"
                                "GEN 1 1,2,3,5,7,8,9,1,2,3,5,7,8,9\nQUIT\n");
    std::ostringstream replies;
    input = std::cin.rdbuf(repeated.rdbuf());
    output = std::cout.rdbuf(replies.rdbuf());
    fixture::chat_loop(speculative, true);
    std::cin.rdbuf(input);
    std::cout.rdbuf(output);
    if (speculative.widest < 2 ||
        replies.str().find("T 5\nT 7\nT 22\nT 200020\nDONE 4 10 ") == std::string::npos ||
        replies.str().find("RESUME 12\n") == std::string::npos) {
        std::cerr << replies.str();
        return 4;
    }

    fixture::DecodeSlots batch(2);
    fixture::Model grouped;
    grouped.parallel = 2;
    std::string command = "BGEN 1 5 slot_read=1 1,2,3";
    if (batch.admission(command) != 1 || command != "GEN 5 slot_read=1 1,2,3") return 5;
    fixture::ChatRequest a, b;
    a.parse("GEN 3 aux_cpus=1 9", true, 256);
    if (a.tuning.aux != 1 || b.tuning.aux != -1) return 7;
    try {
        fixture::ChatRequest bad;
        bad.parse("GEN 3 aux_cpus=2 9", true, 256);
        return 8;
    } catch (const std::invalid_argument&) {}
    b.parse(command, true, 256);
    batch.slots[0].history.ids = {9, 5};
    batch.slots[1].history.ids = {1, 2, 3, 5};
    batch.start(0, a);
    batch.start(1, b);
    output = std::cout.rdbuf(replies.rdbuf());
    batch.step(grouped); // slot 0 token 6, slot 1 token 9
    batch.cancel("BSTOP 1");
    batch.step(grouped); // slot 0 token 8, limit
    std::cout.rdbuf(output);
    if (batch.running || grouped.widest != 2 ||
        batch.slots[0].history.ids != std::vector<int>{9,5,6} ||
        batch.slots[1].history.ids != std::vector<int>{1,2,3,5} ||
        replies.str().find("BT 0 6\nBT 1 9\nBDONE 1 2 cancel ") == std::string::npos ||
        replies.str().find("BT 0 8\nBDONE 0 3 length ") == std::string::npos) return 6;
}
