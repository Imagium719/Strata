// Optional end-to-end regression in the probe target. Reuse the very same
// prompt KV, token and cursor for both forward calls. Alternate slot order
// so accidentally using a batch offset as a slot number cannot go unnoticed.
void check_slots(Model& model, int steps) {
    const int n = model.parallel;
    require(n >= 2 && !model.adaptive && !model.cpu_workers && !model.helper_config.reduce,
            "slot comparison needs at least two slots, fixed placement and no CPU or partial-sum rounding");
    std::vector<std::vector<int>> ids(n);
    std::vector<std::vector<float>> solo(n, std::vector<float>(Vocab));
    std::vector<float> batch;
    for (int i = 0; i < n; ++i) {
        std::string line;
        require(bool(std::getline(std::cin, line)), "expected a line of token IDs per slot");
        ids[i] = parse_ids(line, model.stride-steps);
        model.active_slot = i;
        model.forward(ids[i].data(), int(ids[i].size()), 0, model.capacity, &solo[i], true);
    }
    for (int step = 0; step < steps; ++step) {
        DecodeRows rows;
        for (int t = 0; t < n; ++t) {
            const int i = (step+t) % n;
            const int token = int(std::max_element(solo[i].begin(), solo[i].begin()+Sampler::TokenCount) -
                                  solo[i].begin());
            const int pos = int(ids[i].size());
            model.active_slot = i;
            rows.add(i, pos, token);
            model.forward(&token, 1, pos, 1, &solo[i], false);
            ids[i].push_back(token);
        }
        model.decode(rows, batch);
        for (int t = 0; t < n; ++t) {
            const auto& reference = solo[rows.slot[t]];
            const auto actual = batch.begin()+size_t(t)*Vocab;
            if (!std::equal(reference.begin(), reference.end(), actual)) {
                compare_logits(reference, {actual,actual+Vocab});
                throw std::runtime_error("slot " + std::to_string(rows.slot[t]) + " differs at step " +
                                         std::to_string(step));
            }
        }
    }
    const auto stats = model.take_stats();
    std::cout << "Identical logits for " << steps*n << " rows, file_blobs=" << stats.file_blobs
              << " peer_rows=" << stats.peer << "\n";
}
