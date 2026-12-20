// The server serializes VRAM with generation. Use ExpertCache's stable
// addresses so captured graphs and the resident KV history stay valid.
std::string Model::vram(const std::string& line) {
    require(elastic, "VRAM requires --vram-elastic");
    std::istringstream input(line);
    std::string command, text;
    input >> command;
    int target = reserve_mib, selected = -1;
    if (input >> text) {
        target = number(text, 0, 1048576);
        if (input >> text) selected = number(text, 0, n_cards - 1);
        require(!(input >> text), "expected VRAM [reserve_mib [device]]");
    }

    auto memory = [this](int d) {
        GPU(cudaSetDevice(d));
        size_t free, total;
        GPU(cudaMemGetInfo(&free, &total));
        return cards[d].budget.limit(d, free);
    };
    const size_t want = size_t(target)*MiB;
    size_t need = 0, pinned = 0;
    for (int d = 0; d < n_cards; ++d) {
        auto& c = cards[d];
        pinned += c.host_bytes;
        size_t mapped = 0;
        for (auto& bank : c.banks) {
            pinned += bank.parked_bytes();
            mapped += bank.mapped();
        }
        if (selected >= 0 && selected != d) continue;
        const size_t free = memory(d);
        if (free < want) need += std::min(mapped, want - free + segment_mib*MiB);
    }
    constexpr size_t Headroom = 3*GiB;
    if (need) {
        require(need <= shared_limit(visible), "insufficient WDDM shared memory to park experts");
        require(available() > need + Headroom, "not enough free RAM to release this much VRAM");
        require(need + pinned <= host_cap, "not enough room in --host-expert-mib to release this much VRAM");
    }
    for (int d = 0; d < n_cards; ++d) {
        if (selected >= 0 && selected != d) continue;
        auto& c = cards[d];
        const int groups = int(layers[cuts[d]].groups.size());
        size_t free = memory(d);
        GPU(cudaDeviceSynchronize());
        if (free < want) {
            // Lower-priority groups first. Each slot that straddles the
            // released tail is copied as a whole before the unmap.
            for (int g = 0; g < groups && free < want; ++g) {
                auto& bank = c.banks[g];
                while (free < want && bank.mapped()) {
                    size_t cost = bank.shrink_cost();
                    require(pinned + cost <= host_cap && available() > cost + Headroom,
                            "out of host space for parked experts");
                    bank.release_segment();
                    pinned += cost;
                    free = memory(d);
                }
            }
        } else {
            for (int g = groups-1; g >= 0; --g) {
                auto& bank = c.banks[g];
                while (bank.grow_cost() && bank.grow_cost()+want <= free) {
                    bank.restore_segment();
                    free = memory(d);
                }
            }
        }
    }
    size_t mapped = 0, full = 0, free0 = 0, on_device = 0;
    int slots = 0, capacity_slots = 0;
    std::ostringstream detail;
    for (int d = 0; d < n_cards; ++d) {
        size_t current = 0;
        for (auto& bank : cards[d].banks) {
            current += bank.mapped();
            full += bank.full_bytes();
            slots += bank.slots();
            capacity_slots += bank.full_slots();
        }
        const size_t free = memory(d)/MiB;
        if (!d) free0 = free;
        if (d == selected) on_device = free;
        mapped += current;
        detail << (d ? "|" : "") << d << ':' << current/MiB << ':' << free;
    }
    std::ostringstream out;
    out << "VRAM reserve_mib=" << target << " expert_slots=" << slots
        << " expert_slots_full=" << capacity_slots << " expert_cache_mib=" << mapped/MiB
        << " expert_cache_full_mib=" << full/MiB << " vram_free_mib=" << free0
        << " prompt_chunk=" << capacity << " cards=" << detail.str();
    if (selected >= 0) out << " device=" << selected << " vram_free_on_device_mib=" << on_device;
    return out.str();
}
