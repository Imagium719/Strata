// Teacher-forced timing in the probe target. Each line is one prompt and a
// known continuation. Unlike a free generation this keeps identical input,
// output length, position and prompt chunk boundaries across configurations.
void replay(Model& model) {
    require(model.parallel == 1 && !model.suffix, "replay needs one slot without drafting");
    std::vector<float> scores(Vocab);
    Sampler greedy{};
    std::string line;
    int id = 0;
    std::cout << "sample,prompt,steps,prefill_ms,decode_ms,top1,calls,misses,uploads,bytes,cpu,peer,swaps,"
                 "prompt_uploads,prompt_bytes,prompt_cpu,swap_bytes,file_bytes\n";
    while (std::getline(std::cin, line)) {
        std::istringstream parts(line);
        std::string a, b, extra;
        require(bool(parts >> a >> b) && !(parts >> extra), "expected two comma-separated token lists per row");
        auto prompt = parse_ids(a, model.stride);
        auto target = parse_ids(b, model.stride);
        const int start = int(prompt.size()), steps = int(target.size()) - 1;
        require(steps > 0 && start + steps <= model.stride, "replay needs 2+ targets within the context");
        const auto before = Clock::now();
        model.forward(prompt.data(), start, 0, model.capacity, &scores, true);
        const auto middle = Clock::now();
        const auto pp = model.take_stats();
        int match = 0;
        auto check = [&](int expected) {
            match += greedy.next(scores, prompt) == expected;
        };
        check(target.front());
        CpuExperts::DecodeHost host(model.cpu_experts.get());
        const auto decode = Clock::now();
        for (int i = 0; i < steps; ++i) {
            if (model.device_greedy)
                match += model.draw_one(target[i], start+i, {}) == target[i+1];
            else {
                model.forward(target.data() + i, 1, start + i, 1, &scores, false);
                check(target[i + 1]);
            }
        }
        const auto end = Clock::now();
        const auto tg = model.take_stats();
        const auto ms = [](auto duration) { return std::chrono::duration<double, std::milli>(duration).count(); };
        std::cout << id++ << ',' << start << ',' << steps << ',' << ms(middle - before) << ',' << ms(end - decode)
                  << ',' << match << ',' << size_t(steps) * Top * Layers << ',' << tg.misses << ',' << tg.uploads
                  << ',' << tg.bytes << ',' << tg.cpu << ',' << tg.peer << ',' << tg.swaps << ',' << pp.uploads
                  << ',' << pp.bytes << ',' << pp.cpu << ',' << tg.exchange << ',' << tg.file_bytes << std::endl;
    }
    require(id, "no replay rows");
}
