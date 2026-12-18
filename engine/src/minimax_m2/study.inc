// Included in namespace mm2. Study commands run only between completed groups.
// No file-backed experts or model edits. A mask changes only expert selection bias.
void StudyRequest::capture(int layer, int pos, int rows, const float* device, cudaStream_t stream) {
    require(pos + rows <= capture_length, "invalid capture span");
    std::vector<float> host(size_t(rows) * Hidden);
    GPU(cudaMemcpyAsync(host.data(), device, host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    GPU(cudaStreamSynchronize(stream));
    std::vector<half> packed;
    if (capture_half) {
        packed.resize(host.size());
        std::transform(host.begin(), host.end(), packed.begin(), [](float v) { return __float2half_rn(v); });
    }
    std::lock_guard guard(capture_lock);
    size_t step = capture_half ? sizeof(half) : sizeof(float);
    inputs.seekp((size_t(layer) * capture_length + pos) * Hidden * step);
    inputs.write(capture_half ? reinterpret_cast<const char*>(packed.data()) :
                 reinterpret_cast<const char*>(host.data()), host.size() * step);
    require(bool(inputs), "cannot write FFN inputs");
}

void StudyRequest::measure(int row, const std::vector<float>& logits) {
    int id = targets.at(row);
    auto best = std::max_element(logits.begin(), logits.end());
    double sum = 0;
    for (float x : logits)
        sum += std::exp(double(x) - *best);
    require(std::isfinite(sum) && sum > 0, "invalid score");
    auto log_z = std::log(sum) + *best;
    if (distributions.is_open()) {
        distributions.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
        require(bool(distributions), "cannot write logits");
    }
    metrics << row << ',' << id << ',' << (best - logits.begin()) << ',' << (logits[id] - log_z) << ','
            << (*best - log_z) << '\n';
}

void apply_mask(Model& model, const std::string& path) {
    decltype(model.mask) next{};
    if (path != "-") {
        std::ifstream in(path, std::ios::binary);
        require(bool(in.read(reinterpret_cast<char*>(next.data()), next.size())) && in.peek() == EOF,
                "invalid mask length");
        for (int i = 0; i < Layers; i++) {
            int kept = 0;
            for (int j = 0; j < Experts; j++) {
                auto v = next[i * Experts + j];
                require(v <= 1, "mask must be binary");
                kept += !v && j < model.count_experts;
            }
            require(kept >= Top, "too few experts");
        }
    }
    if (next == model.mask) return;
    bool save = model.original_bias.empty();
    if (save) model.original_bias.resize(Layers * Experts);
    for (int i = 0; i < Layers; i++) {
        auto& l = model.layers[i];
        GPU(cudaSetDevice(l.card));
        auto p = l.f32("exp_probs_b.bias");
        auto orig = model.original_bias.data() + i * Experts;
        float bias[Experts];
        if (save) GPU(cudaMemcpy(orig, p, sizeof(bias), cudaMemcpyDeviceToHost));
        for (int e = 0; e < Experts; e++)
            bias[e] = next[i * Experts + e] ? -std::numeric_limits<float>::infinity() : orig[e];
        auto stream = model.cards[l.card].stream;
        GPU(cudaMemcpyAsync(p, bias, sizeof(bias), cudaMemcpyHostToDevice, stream));
        GPU(cudaStreamSynchronize(stream));
    }
    model.mask = next;
}

struct Trial {
    std::string stem;
    int base = 0;
    std::vector<int> input, separator, answer;
    // Optional second target starts at the last prompt token and shares the same causal prefix.
    std::string second_stem;
    std::vector<int> second;
    bool same_separator = false;
    size_t span(int limit) const {
        return input.size() + std::max({size_t(limit), separator.size()+answer.size(),
                                       second.size() + (same_separator ? separator.size() : 0)});
    }
    void run(Model& model, int limit, int cap, const std::string& record) const {
        StudyRequest r;
        r.base = base;
        int n = input.size(), fed = 0, thought = 0;
        if (record == "inputs" || record == "inputs-f16") {
            r.capture_half = record == "inputs-f16";
            r.capture_length = n;
            r.inputs.open(stem + (r.capture_half ? ".f16" : ".ffn"), std::ios::binary);
            require(bool(r.inputs), "cannot open FFN input file");
        }
        r.trace_targets = record == "trace" || record == "trace-logits";
#ifdef MM2_CALIBRATION
        const bool step_logits = record == "step-logits";
        if (step_logits) r.trace_targets = true;
#endif
        const size_t entries = (r.trace_targets ? span(limit) : size_t(n + limit)) * Layers * Top;
        r.chosen.resize(entries);
        r.gates.resize(entries);
        std::vector<float> logits(Vocab);
        model.forward(input.data(), n, 0, model.capacity, limit ? &logits : nullptr, true, &r);
        if (r.capture_length) {
            r.inputs.close();
            require(bool(r.inputs), "cannot save FFN inputs");
        }
        bool closed = false, forced = false;
        std::ofstream text(stem + ".ids");
        for (int j = 0; j < limit; ++j) {
            require(std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }),
                    "invalid generation logits");
            int token = std::max_element(logits.begin(), logits.end()) - logits.begin();
            constexpr int ThinkEnd = 200051;
            if (!closed && cap && j == cap && token != model.eos && token != ThinkEnd) {
                forced = true;
                token = ThinkEnd;
            }
#ifdef MM2_CALIBRATION
            // Test the same two-newline separator as the fixed reference job.
            // Preserve natural closes and the original total token limit.
            if (forced && j == cap + 1 && token != model.eos && record == "cap-separator")
                token = 367;
#endif
            text << (j ? "," : "") << token;
            if (token == model.eos || j + 1 == limit) break;
            model.forward(&token, 1, n + fed, 1, &logits, false, &r);
            if (!closed) ++thought;
            if (token == ThinkEnd) closed = true;
            ++fed;
        }
        text << '\n';
        text.close();
        require(bool(text), "cannot save tokens");
        auto dump = [](const std::string& path, size_t rows, const auto& data) {
            std::ofstream file(path, std::ios::binary);
            require(rows * Layers * Top <= data.size(), "short route trace");
            file.write(reinterpret_cast<const char*>(data.data()), rows * Layers * Top * sizeof(data[0]));
            file.close();
            require(bool(file), "cannot write trace");
        };
        dump(stem + ".routes", n + fed, r.chosen);
        dump(stem + ".weights", n + fed, r.gates);
        // Restore the prompt boundary. Causal masking ignores the free generation's KV suffix.
        auto score = [&](const std::string& stem, int n, const std::vector<int>& separator,
                         const std::vector<int>& answer) {
            r.targets = answer;
            auto tail = separator;
            tail.insert(tail.end(), answer.begin(), answer.end() - 1);
            r.score_start = n + int(separator.size()) - 1;
            r.metrics.open(stem + ".csv");
            if (record == "logits" || record == "trace-logits"
#ifdef MM2_CALIBRATION
                || step_logits
#endif
            ) {
                r.distributions.open(stem + ".logits", std::ios::binary);
                require(bool(r.distributions), "cannot open logits file");
            }
            r.metrics << "position,target,top1,target_logp,top1_logp\n" << std::setprecision(15);
            // Keep the prompt batched. The optional calibration control feeds each
            // fixed answer token through the same one-row path as free decoding.
#ifdef MM2_CALIBRATION
            if (step_logits)
                model.forward(tail.data(), tail.size(), n, 1, nullptr, false, &r);
            else
#endif
                model.forward(tail.data(), tail.size(), n, model.capacity, nullptr, false, &r);
            if (r.trace_targets) {
                // Include the shared causal prefix, separator and every answer
                // input. The last answer token is predicted but never fed back.
                dump(stem + ".score-routes", n + tail.size(), r.chosen);
                dump(stem + ".score-weights", n + tail.size(), r.gates);
            }
            r.metrics.close();
            require(bool(r.metrics), "cannot save scores");
            if (r.distributions.is_open()) {
                r.distributions.close();
                require(bool(r.distributions), "cannot save logits");
            }
        };
        if (!answer.empty()) score(stem, n, separator, answer);
        if (!second.empty()) {
            if (same_separator) score(second_stem, n, separator, second);
            else score(second_stem, n-1, {input.back()}, second);
        }
        std::ofstream meta(stem + ".meta");
        meta << n << ' ' << thought << ' ' << fed - thought << ' ' << forced << ' ' << answer.size() << '\n';
        meta.close();
        require(bool(meta), "cannot write metadata");
    }
};

#ifdef MM2_CALIBRATION
#include "compression/layer_swap.inc"
#endif

void study_loop(Model& model) {
#ifdef MM2_CALIBRATION
    LayerSwap probe;
    const bool default_split = model.split_decode;
#endif
    std::cout << "READY" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "quit") break;
        std::istringstream cmd(line);
#ifdef MM2_CALIBRATION
        // Commands run one at a time and all workers from the previous request have joined.
        model.split_decode = default_split;
        if (line.starts_with("@probe ")) {
            std::string op, bank, tail;
            int i, q, width = Ffn;
            require(bool(cmd >> op >> i >> q >> bank), "expected @probe layer q bank [width]");
            cmd >> std::ws;
            require(cmd.eof() || (bool(cmd >> width) && !(cmd >> tail)), "bad @probe width");
            probe.replace(model, i, q, bank, width);
            std::cout << "PROBE " << i << std::endl;
            continue;
        }
#endif
        std::string dir, mask, job, record, extra, second_dir;
        int limit, cap;
        require(bool(cmd >> dir >> mask >> limit >> cap >> job) && limit >= 0 && limit <= Context &&
                    cap >= 0 && (!cap || cap < limit),
                "expected NEW_DIR MASK_OR_DASH MAX_NEW THINK_CAP JOB");
        if (cmd >> record) {
#ifdef MM2_CALIBRATION
            if (record == "step-unsplit") {
                require(default_split, "step-unsplit needs --split-decode");
                model.split_decode = false;
                record = "step-logits";
            }
#endif
            require(record == "logits" || record == "trace" || record == "trace-logits" ||
#ifdef MM2_CALIBRATION
                    (record == "step-logits" && !limit) ||
                    (record == "cap-separator" && cap > 0 && cap + 1 < limit) ||
#endif
                    ((record == "inputs" || record == "inputs-f16") && !limit) || record == "alternatives",
                    "expected logits, trace, trace-logits, inputs, inputs-f16 or alternatives");
            if (cmd >> second_dir)
                require(!(cmd >> extra) && record != "inputs" && record != "inputs-f16", "unexpected second target directory");
            require(record != "alternatives" || !second_dir.empty(), "alternatives need a second target directory");
#ifdef MM2_CALIBRATION
            require(record != "cap-separator" || second_dir.empty(), "cap-separator is for generation only");
#endif
        }
        require(!model.capture_pipeline || ((record == "inputs" || record == "inputs-f16") && !limit && mask == "-"),
                "--capture-pipeline is only for unmasked input capture");
        std::ifstream file(job);
        require(bool(file), "cannot open job");
        std::vector<Trial> trials;
        while (std::getline(file, line)) {
            if (line.empty()) continue;
            std::istringstream parts(line);
            std::string name, input, sep, answer;
            require(bool(parts >> name >> input >> sep >> answer) &&
                        name.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_") ==
                            std::string::npos,
                    "expected NAME INPUT SEPARATOR TARGET");
            Trial t;
            t.stem = dir + "/" + name;
            for (const auto& u : trials)
                require(t.stem != u.stem, "duplicate trial");
            // The study KV pool may also hold a single long history. Reserve
            // the larger continuation before placing the next trial in it.
            auto allowed = (record == "inputs" || record == "inputs-f16") && sep == "-" && !limit
                         ? std::max(model.stride, model.capture_context) : model.stride;
            t.input = parse_ids(input, allowed);
            require((sep == "-") == (answer == "-"), "missing scoring field");
            require(!model.capture_pipeline || sep == "-", "--capture-pipeline does not score targets");
            if (sep != "-") {
                t.separator = parse_ids(sep);
                t.answer = parse_ids(answer);
            }
            if (!second_dir.empty()) {
                require(!t.answer.empty() && t.input.size() >= 2 && bool(parts >> extra), "missing paired answer");
                t.second = parse_ids(extra);
                t.same_separator = record == "alternatives";
                t.second_stem = second_dir + "/" + name;
            }
            require(!(parts >> extra) && t.span(limit) <= size_t(allowed), "extra field or oversize trial");
            trials.push_back(std::move(t));
        }
        require(file.eof() && !trials.empty(), "bad job");
        require(std::filesystem::create_directory(dir), "expected new directory");
        if (!second_dir.empty()) require(std::filesystem::create_directory(second_dir), "expected new paired directory");
        apply_mask(model, mask);
        size_t done = 0;
        while (done < trials.size()) {
            auto start = Clock::now();
            int used = 0;
            // Declare the queue before the futures so exceptional unwinding joins first.
            size_t next = 0;
            std::mutex queue;
            std::vector<std::future<void>> tasks;
            if (model.study_lanes) {
                // Each worker reuses one disjoint KV slice. New prompts fully overwrite
                // the used prefix. No shared statistics are read until all workers join.
                std::stable_sort(trials.begin(), trials.end(), [limit](const Trial& a, const Trial& b) {
                    return a.span(limit) > b.span(limit);
                });
                const int width = int(trials.front().span(limit));
                const int lanes = std::min({model.study_lanes, model.stride / width, int(trials.size())});
                used = lanes * width;
                for (int lane = 0; lane < lanes; ++lane)
                    tasks.push_back(std::async(std::launch::async, [&, lanes, base = lane * width] {
                        for (;;) {
                            size_t i;
                            {
                                std::lock_guard guard(queue);
                                if (next == trials.size()) break;
                                i = next++;
                            }
                            trials[i].base = base;
                            trials[i].run(model, limit, cap, record);
                            std::lock_guard guard(queue);
                            ++done;
                            if (done % 8 == 0 && done < trials.size())
                                std::cerr << dir << " " << done << "/" << trials.size() << " lanes=" << lanes << std::endl;
                        }
                    }));
            } else {
                while (done < trials.size()) {
                    auto& tr = trials[done];
                    int span = tr.span(limit);
                    // A long input capture borrows the entire card KV area and must run alone.
                    if ((used && used + span > model.stride) || tasks.size() >= size_t(model.n_cards)) break;
                    tr.base = used;
                    used += span;
                    ++done;
                    tasks.push_back(
                        std::async(std::launch::async, [&model, &tr, limit, cap, &record] { tr.run(model, limit, cap, record); }));
                }
            }
            for (auto& t : tasks)
                t.get();
            auto stats = model.take_stats();
            std::cerr << dir << " " << done << "/" << trials.size() << " pool=" << used
                      << " seconds=" << std::chrono::duration<double>(Clock::now() - start).count()
                      << " swaps=" << stats.swaps << " cpu_selections=" << stats.misses
                      << " uploads=" << stats.uploads << " payload_bytes=" << stats.bytes
                      << " one_way_swap_bytes=" << stats.exchange << std::endl;
        }
        std::cout << "DONE " << dir << std::endl;
        if (!second_dir.empty()) std::cout << "DONE " << second_dir << std::endl;
    }
}
