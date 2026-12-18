// Only compiled for a calibration build. A trial temporarily overwrites a single
// resident IQ3 layer with a cheaper format. Restoring the saved bytes between
// trials keeps the other 61 layers unchanged. No change to any file on disk.
struct LayerSwap {
    int current = -1;
    K::NativeExpertLayout saved{};
    std::vector<Byte> backup;
    void replace(Model& model, int i, int q, const std::string& bank, int width = Ffn) {
        require(!model.tensor_map.empty() && model.study && !model.adaptive &&
                model.count_experts == Experts && model.capacity > 1, "use a static full expert trial");
        if (current >= 0) {
            auto& l = model.layers[current];
            auto& c = model.cards[l.card];
            GPU(cudaSetDevice(l.card));
            GPU(cudaStreamSynchronize(c.stream));
            for (int e = 0; e < Experts; ++e)
                GPU(cudaMemcpy(c.banks[0].loading_device(current, e), backup.data()+saved.bytes*e,
                               saved.bytes, cudaMemcpyHostToDevice));
            l.groups[0].layout = saved;
            current = -1;
        }
        if (i == -1) return;
        require(i >= 0 && i < Layers && width >= 256 && width <= Ffn && width % 256 == 0 &&
                (q == 16 || (q == 18 && width < Ffn) || q == 19 || q == 29) &&
                K::native_expert_supported(q, q, Hidden, width), "invalid layer probe");
        auto& l = model.layers[i];
        auto& c = model.cards[l.card];
        require(l.groups.size() == 1 && l.groups[0].resident == Experts && l.groups[0].layout.gu_type == 18 &&
                l.groups[0].layout.d_type == 18 && l.groups[0].layout.n_ff == Ffn, "expected fully resident IQ3_XXS");
        saved = l.groups[0].layout;
        auto layout = K::native_expert_layout(q, q, Hidden, width);
        require(layout.bytes && layout.bytes < saved.bytes && layout.bytes == 3*layout.up_off &&
                layout.down_off == 2*layout.up_off, "bad alternative format");
        GPU(cudaSetDevice(l.card));
        GPU(cudaStreamSynchronize(c.stream));
        backup.resize(saved.bytes * Experts);
        for (int e = 0; e < Experts; ++e)
            GPU(cudaMemcpy(backup.data()+saved.bytes*e, c.banks[0].loading_device(i, e),
                           saved.bytes, cudaMemcpyDeviceToHost));
        std::vector<Byte> chunk(layout.up_off);
        size_t off = 0;
        for (auto projection : {"gate", "up", "down"}) {
            std::ostringstream name;
            name << bank << "/" << std::setw(2) << std::setfill('0') << i << "." << projection << "." << q << ".bin";
            std::ifstream src(name.str(), std::ios::binary);
            for (int e = 0; e < Experts; ++e) {
                src.read(reinterpret_cast<char*>(chunk.data()), chunk.size());
                require(bool(src), "incomplete bank tensor");
                GPU(cudaMemcpy(c.banks[0].loading_device(i, e)+off, chunk.data(), chunk.size(), cudaMemcpyHostToDevice));
            }
            require(src.peek() == EOF, "bad bank shape");
            off += chunk.size();
        }
        l.groups[0].layout = layout;
        current = i;
    }
};
