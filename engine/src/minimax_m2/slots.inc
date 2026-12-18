// BGEN uses the same prefill and admission token as GEN. After BADM, the
// running slots share one invocation of the dense layers and MoE per round.
// Only each slot's attention, token history and sampler are independent.
struct DecodeSlots {
    struct Slot {
        History history;
        Sampler sampler{};
        Clock::time_point since;
        int made = 0, limit = 0;
        bool running = false, checkpoint = true;
    };
    explicit DecodeSlots(int count) : slots(count), row(Vocab) {}
    std::vector<Slot> slots;
    std::vector<float> logits, row;
    int running = 0;

    int admission(std::string& line) const {
        int id = -1;
        std::istringstream header(line.substr(5));
        require(slots.size() > 1 && (header >> id) && header.peek() == ' ' &&
                id >= 0 && id < int(slots.size()) && !slots[id].running, "BGEN: invalid or busy slot");
        line = "GEN" + line.substr(5 + size_t(header.tellg()));
        return id;
    }

    void start(int id, ChatRequest& request) {
        auto& s = slots.at(id);
        s.sampler = std::move(request.sampler);
        s.made = 1;
        s.limit = request.limit;
        s.checkpoint = request.checkpoint;
        s.since = Clock::now();
        s.running = true;
        ++running;
    }

    void finish(int id, const char* reason) {
        auto& s = slots[id];
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now()-s.since).count();
        s.running = false;
        if (!s.checkpoint) s.history = {};
        --running;
        std::cout << "BDONE " << id << " " << s.made << " " << reason << " " << ms << std::endl;
    }

    void cancel(const std::string& line) {
        int id = -1;
        std::istringstream read(line.substr(6));
        if (!(read >> id) || !read.eof() || id < 0 || id >= int(slots.size()) || !slots[id].running) return;
        slots[id].history.ids.pop_back();  // discard the token not yet in KV
        finish(id, "cancel");
    }

    void step(Model& model) {
        mm2::DecodeRows group;
        for (int i = 0; i < int(slots.size()); ++i) {
            if (!slots[i].running) continue;
            const auto& ids = slots[i].history.ids;
            group.add(i, int(ids.size()) - 1, ids.back());
        }
        mm2::Draw draws[mm2::DecodeRows::MaxSlots];
        if (model.gpu_sampler) {
            for (int t = 0; t < group.size; ++t) {
                auto& s = slots[group.slot[t]];
                draws[t] = {&s.sampler, s.history.ids, s.made};
            }
            model.decode(group, logits, {draws, size_t(group.size)});
        } else model.decode(group, logits);
        const auto stats = model.take_stats();
        if (group.size > 1)
            std::cerr << "batch rows=" << group.size << " misses=" << stats.misses
                      << " uploads=" << stats.uploads << " bytes=" << stats.bytes << "\n";
        for (int t = 0; t < group.size; ++t) {
            const int id = group.slot[t];
            auto& s = slots[id];
            auto& ids = s.history.ids;
            int token = draws[t].token;
            if (!model.gpu_sampler) {
                std::copy_n(logits.data() + size_t(t)*Vocab, Vocab, row.begin());
                token = s.sampler.next(row, ids);
            }
            std::cout << "BT " << id << " " << token << std::endl;
            ++s.made;
            if (token == model.eos || s.made == s.limit) finish(id, token == model.eos ? "stop" : "length");
            else ids.push_back(token);
        }
    }

    bool next(Model& model, strata::serve::LineInput& in, std::string& line) {
        for (;;) {
            if (!running) {
                if (!in.next(line)) return false;
            } else if (!in.try_next(line)) {
                step(model);
                continue;
            }
            if (line == "QUIT") return false;
            if (line.starts_with("BSTOP ")) cancel(line);
            else if (!line.starts_with("BYIELD ")) return true;  // stale after a completed prefill
        }
    }
};
