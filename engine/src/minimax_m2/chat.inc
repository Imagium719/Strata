// The Strata service and the original token-by-token calibration client share
// one KV prefix, sampler and inference loop. Only their wire formats differ.
static_assert(Sampler::TokenCount <= Vocab);

struct ChatRequest {
    int limit = 0, cap = 0, reuse = 1;
    Sampler sampler{};
    mm2::RequestSchedule tuning;
    bool checkpoint = true;
    int logprobs = -1;
    std::vector<int> allowed;
    std::vector<int> ids;

    void parse(const std::string& line, bool serve, int stride) {
        std::istringstream request(line);
        std::string input, extra;
        uint64_t seed = 0;
        auto& s = sampler;
        if (serve) {
            require(bool(request >> input >> limit) && input == "GEN", "expected GEN");
            s.top_p = s.repetition = 1;
            s.window = 128;
            while (request >> input) {
                auto pos = input.find('=');
                if (pos == std::string::npos) break;
                auto key = input.substr(0, pos);
                std::istringstream v(input.substr(pos+1));
                if (key == "temperature") v >> s.temperature;
                else if (key == "top_p") v >> s.top_p;
                else if (key == "top_k") v >> s.top_k;
                else if (key == "min_p") v >> s.min_p;
                else if (key == "penalty_last_n") v >> s.window;
                else if (key == "penalty_repeat") v >> s.repetition;
                else if (key == "penalty_present") v >> s.presence;
                else if (key == "penalty_freq") v >> s.frequency;
                else if (key == "seed") v >> seed;
                else if (key == "pipe") {
                    v >> tuning.pipe;
                    require(tuning.pipe >= 0 && tuning.pipe <= 262144, "invalid prefill pipe cost");
                } else if (key == "pcie_frac") {
                    v >> tuning.pcie;
                    require(tuning.pcie >= 0 && tuning.pcie <= 1, "invalid PCIe fraction");
                } else if (key == "aux_cpus") {
                    v >> tuning.aux;
                    require(tuning.aux == 0 || tuning.aux == 1, "invalid auxiliary CPU setting");
                } else if (key == "ckpt") {
                    require(v.str() == "0", "invalid ckpt");
                    checkpoint = false;
                    continue;
                } else if (key == "slot_read") {
                    require(v.str() == "1", "invalid slot_read");
                    continue;
                } else if (key == "logprobs") {
                    v >> logprobs;
                    require(logprobs >= 0 && logprobs <= 20, "logprobs expects 0..20");
                } else if (key == "allowed") {
                    allowed = parse_ids(v.str(), Sampler::TokenCount);
                    continue;
                } else if (key == "logit_bias") {
                    std::string why;
                    if (!strata::core::parse_logit_bias(v.str(), Sampler::TokenCount, s.bias, why))
                        throw std::invalid_argument(why);
                    continue;
                }
                else throw std::invalid_argument("unsupported GEN key");
                require(v && v.eof(), "invalid GEN parameter");
            }
            require(!request.fail(), "missing prompt");
        } else {
            require(bool(request >> limit >> cap >> seed >> s.temperature >> s.top_p >> s.top_k
                                 >> s.window >> s.repetition >> reuse >> input), "malformed chat request");
            if (input == "filters")
                require(bool(request >> s.min_p >> s.presence >> s.frequency >> input), "malformed sampling filters");
        }
        require(!(request >> extra), "unexpected chat fields");
        require(limit > 0 && limit <= stride && cap >= 0 && cap < limit && (reuse == 0 || reuse == 1) &&
                    s.temperature >= 0 && s.temperature <= 10 && s.top_p > 0 && s.top_p <= 1 &&
                    s.top_k >= 0 && s.top_k <= Vocab && s.window >= 0 && s.window <= stride &&
                    s.repetition >= .01 && s.repetition <= 10 && s.min_p >= 0 && s.min_p <= 1 &&
                    std::abs(s.presence) <= 2 && std::abs(s.frequency) <= 2, "invalid chat parameters");
        s.seed = seed;
        s.rng.seed(seed);
        ids = parse_ids(input, stride);
        require(*std::max_element(ids.begin(), ids.end()) < Sampler::TokenCount, "invalid prompt token");
        require(int(ids.size())+limit-1 <= stride, "chat context exceeded");
    }
};

#include "slots.inc"

void chat_loop(Model& model, bool serve) {
    constexpr int EndThink = 200051;
    strata::serve::LineInput in;
    if (serve) {
        in.start(/*reset_on_gen=*/true, /*reset_on_bgen=*/model.parallel > 1);
        const auto info = model.calibration_info();
        std::cerr << "MiniMax schedule" << info << " batch_slots=" << (model.parallel > 1 ? model.parallel : 0)
                  << std::endl;
        std::cout << "INFO engine=strata-minimax-m2 arch=minimax-m2 backend=cuda layers=" << Layers
                  << " vocab=" << Sampler::TokenCount << " chunk=" << model.capacity
                  << " session_reuse=1 logit_bias=1 images=0 spec=" << (model.suffix ? "lookup" : "off")
                  << " batch_slots=" << (model.parallel > 1 ? model.parallel : 0)
                  << " vram_elastic=" << int(model.elastic)
                  << info
                  << " slot_read=" << (model.parallel > 1)
                  << "\nREADY " << model.stride << " stop" << std::endl;
    } else std::cout << "READY" << std::endl;
    DecodeSlots batch(model.parallel);
    std::vector<float> scores(Vocab);
    for (std::string line;;) {
        if (!batch.running) model.save_profile(false);
        if (serve) {
            if (!batch.next(model, in, line)) break;
        } else if (!std::getline(std::cin, line) || line == "quit") break;
        if (serve && (line == "VRAM" || line.starts_with("VRAM "))) {
            try {
                require(!batch.running, "cannot resize VRAM during batch decode");
                std::cout << model.vram(line) << std::endl;
            } catch (const std::exception& ex) {
                std::cout << "ERR " << ex.what() << std::endl;
            }
            continue;
        }
        if (serve && (line.starts_with("SAVE ") || line.starts_with("RESTORE "))) {
            if (batch.running) std::cout << "SERR busy 0 decode active" << std::endl;
            else if (model.sessions) model.sessions->command(line, batch.slots[0].history, std::cout);
            else std::cout << "SERR invalid 0 session files disabled" << std::endl;
            continue;
        }
        const bool admission = serve && line.starts_with("BGEN ");
        ChatRequest q;
        try {
            model.active_slot = admission ? batch.admission(line) : 0;
            require(admission || !batch.running, "active batch needs BGEN");
            q.parse(line, serve, model.stride);
            require(!admission || q.limit == 1 || q.logprobs < 0, "batch tokens have no LP line");
        } catch (const std::exception& ex) {
            if (!serve) throw;
            std::cout << "ERR " << ex.what() << std::endl;
            continue;
        }
        // A batch has only one PCIe schedule. Per-request CPU shares are
        // confined to non-batched calls. The prompt cost is per admission.
        const mm2::AuxPlacement helpers(admission ? -1 : q.tuning.aux);
        model.tuning = q.tuning;
        if (admission) model.tuning.pcie = -1;
        const int slot = model.active_slot;
        auto& history = batch.slots[slot].history;
        auto& cached = history.ids;
        // Keep logits from before sampling penalties for identical retries.
        auto& prompt_scores = history.prompt_scores;
        auto& prompt_length = history.prompt_length;
        if (serve && !slot && model.sessions) model.sessions->select(q.ids, history);
        int n = int(q.ids.size()), start = 0;
        if (q.reuse)
            while (start < n-1 && start < int(cached.size()) && cached[start] == q.ids[start]) ++start;
        if (serve && prompt_length == n && start == n-1 && int(cached.size()) >= n &&
            cached[n-1] == q.ids[n-1]) start = n;
        if (serve && start) std::cout << "RESUME " << start << std::endl;
        auto before = Clock::now();
        int read = start, first_chunk = 0;
        bool yielded = false;
        struct PromptStopped {};
        auto progress = [&](int done) {
            read = start+done;
            if (!first_chunk) first_chunk = done;
            if (!serve) return;
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now()-before).count();
            std::cout << "PP " << read << " " << n << " " << ms << " " << done*1000/ms << std::endl;
            if (in.stop.load()) throw PromptStopped{};
            std::string ask;
            if (read < n && model.parallel > 1 && in.try_next(ask, "BYIELD ") &&
                ask == "BYIELD " + std::to_string(slot)) {
                yielded = true;
                throw PromptStopped{};
            }
        };
        try {
            if (start == n) scores = prompt_scores;
            else model.forward(q.ids.data()+start, n-start, start, model.capacity, &scores, true, nullptr, progress);
        } catch (const PromptStopped&) {
            // Earlier GPUs may have started later chunks. Never resume beyond
            // the last chunk that finished on every device.
            q.ids.resize(read);
        }
        prompt_length = serve && read == n ? n : 0;
        if (prompt_length && start != n) prompt_scores = scores;
        cached = std::move(q.ids);
        auto middle = Clock::now();
        const auto prompt_stats = model.take_stats();
        const double prompt_ms = std::chrono::duration<double, std::milli>(middle-before).count();
        if (!serve) std::cout << "PREFIX " << start << std::endl;
        std::string reason = "length";
        bool closed = false;
        int fed = 0, made = 0, verified = 0, accepted = 0, offered = 0;
        std::unique_ptr<mm2::Lookup> lookup;
        std::vector<float> window;
        if (model.suffix && !admission)
            lookup = std::make_unique<mm2::Lookup>(model.suffix, model.lookup_t, model.stride, cached);
        std::vector<float> raw;
        CpuExperts::DecodeHost host(model.cpu_experts.get());
        if (yielded) {
            std::cout << "YIELDED " << slot << " " << read << std::endl;
            reason = "yield";
        }
        // Retries, probabilities, penalties and verify windows need full scores.
        const bool device = q.logprobs < 0 && (model.gpu_sampler ||
                             (model.device_greedy && q.sampler.plain_greedy()));
        while (!yielded && made < q.limit) {
            if (in.stop.load()) { reason = "cancel"; break; }
            const bool decode = made != 0;
            const auto round = Clock::now();
            const int rows = decode && lookup ? lookup->prepare(n+fed, cached.back(), q.limit-made) : 1;
            int picked = -1;
            if (decode) {
                if (rows == 1 && device)
                    picked = model.draw_one(cached.back(), n+fed, {&q.sampler, cached, made});
                else if (rows == 1) model.forward(&cached.back(), 1, n+fed, 1, &scores, false);
                else {
                    window.resize(size_t(rows) * Vocab);
                    model.forward(lookup->input.data(), rows, n+fed, rows, &window, false);
                }
                verified += rows;
                offered += rows - 1;
            }
            int matches = 0;
            for (int i = 0; i < rows; ++i) {
                if (in.stop.load()) { reason = "cancel"; break; }
                fed += decode;
                if (rows > 1) std::copy_n(window.data() + size_t(i) * Vocab, Vocab, scores.begin());
                if (q.logprobs >= 0) raw = scores;
                int token = picked >= 0 ? picked : model.sample(q.sampler, scores, cached, made);
                if (!closed && q.cap && made == q.cap && token != model.eos) token = EndThink;
                closed |= token == EndThink;
                std::cout << (serve ? "T " : "TOKEN ") << token;
                if (q.logprobs >= 0)
                    std::cout << '\n' << Sampler::probabilities(raw, token, q.logprobs, q.allowed);
                std::cout << std::endl;
                ++made;
                if (!serve) {
                    if (!std::getline(std::cin, line)) return;
                    require(line == "+" || line == "-", "expected a chat acknowledgement");
                }
                if ((!serve && line == "-") || token == model.eos) { reason = "stop"; break; }
                if (made < q.limit) cached.push_back(token);
                if (lookup) lookup->index.append(token);
                if (i + 1 == rows || token != lookup->input[i+1]) break;
                ++matches;
            }
            accepted += matches;
            if (decode && lookup)
                lookup->observe(matches, std::chrono::duration<double, std::milli>(Clock::now()-round).count());
            if (admission || reason != "length") break;
            // KV beyond the verified prefix is overwritten by the next forward.
        }
        // The last emitted token has no KV until it has gone through forward().
        const bool continuing = admission && reason == "length" && made == 1 && made < q.limit;
        model.tuning = {};
        if (continuing) batch.start(slot, q);
        else if (!q.checkpoint) history = {};
        else cached.resize(q.reuse ? read+fed : 0);
        auto after = Clock::now();
        const double decode_ms = std::chrono::duration<double, std::milli>(after-middle).count();
        const auto stats = model.take_stats();
        std::cerr << "chat prompt=" << n << " reused=" << start << " prefill_s=" << prompt_ms/1000
                  << " generated=" << made << " decode_s=" << decode_ms/1000
                  << " prompt_misses=" << prompt_stats.misses << " prompt_bytes=" << prompt_stats.bytes
                  << " prompt_swaps=" << prompt_stats.exchange << " decode_misses=" << stats.misses
                  << " decode_bytes=" << stats.bytes << " decode_swaps=" << stats.exchange;
        if (lookup) std::cerr << " drafts_accepted=" << accepted << " drafts_offered=" << offered
                              << " verified=" << verified;
        if (stats.peer || prompt_stats.peer)
            std::cerr << " prompt_peer=" << prompt_stats.peer << " decode_peer=" << stats.peer;
        if (stats.file_blobs || prompt_stats.file_blobs)
            std::cerr << " prompt_file_blobs=" << prompt_stats.file_blobs << " prompt_file_bytes=" << prompt_stats.file_bytes
                      << " decode_file_blobs=" << stats.file_blobs << " decode_file_bytes=" << stats.file_bytes;
        if (stats.skipped) std::cerr << " skipped_misses=" << stats.skipped;
        if (prompt_stats.cpu) std::cerr << " prompt_cpu=" << prompt_stats.cpu;
        if (stats.cpu) std::cerr << " decode_cpu=" << stats.cpu << " decode_cpu_result_bytes="
                                 << stats.cpu*Hidden*sizeof(float);
        std::cerr << std::endl;
        if (serve) {
            // A streamed miss is already in lookups. Strata reserves offloaded
            // for routes that bypass this cache entirely (e.g. peer compute).
            // All rows actually computed, including the tail of a rejected window.
            const size_t lookups = size_t(verified)*Top*Layers - stats.peer;
            std::cout << "DONE " << made << " " << n << " " << prompt_ms << " " << decode_ms << " " << reason
                      << " " << accepted << " " << offered << " " << start << " " << lookups-stats.misses << " " << lookups
                      << " " << stats.uploads - std::min(stats.uploads, stats.file_blobs) << " " << stats.file_blobs
                      << " " << stats.file_bytes/1.e6 << " " << read-start << " " << stats.peer << " chunk=" << first_chunk
                      << " experts_streamed=" << prompt_stats.uploads << std::endl;
            if (admission) std::cout << "BADM " << slot << " " << continuing << std::endl;
        } else std::cout << "END " << reason << std::endl;
    }
    model.save_profile(true);
}
