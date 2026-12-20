// Strata's --prefill auto policy for a layer split with several cache arenas
// per device. First use spare VRAM. If it is too small, park a contiguous
// tail of one bank and use the same GPU addresses as a prompt workspace.
// Every card must support the same chunk. Restore the old workspace and the
// exact bytes of the loan before resuming a graph, even on a cancelled prompt.
struct PrefillLoan {
    Model& model;
    struct Stage {
        PromptArena work;
        size_t room = 0;
        Byte* base = nullptr;
        Residency* bank = nullptr;
    };
    std::array<Stage, MaxCards> stages{};

    void release() {
        for (int d = 0; d < model.n_cards; ++d) {
            auto& p = stages[d];
            if (!p.base) continue;
            Card& c = model.cards[d];
            p.work.exchange(c, c.moe);
            GPU(cudaSetDevice(d));
            GPU(cudaStreamSynchronize(c.stream));
            if (p.bank) p.bank->reclaim();
            else GPU(cudaFree(p.base));
            p.base = nullptr;
        }
    }

    int fit(int limit) {
        size_t pinned = 0;
        for (int d = 0; d < model.n_cards; ++d) {
            Card& c = model.cards[d];
            pinned += c.host_bytes;
            for (auto& bank : c.banks) pinned += bank.parked_bytes();
            GPU(cudaSetDevice(d));
            size_t room, total;
            GPU(cudaMemGetInfo(&room, &total));
            const size_t used = total - room;
            if (model.vram_cap && model.vram_cap < total)
                room = model.vram_cap - std::min(used, model.vram_cap);
            room = c.budget.limit(d, room);
            const auto reserve = (192 + model.reserve_mib) * MiB;
            stages[d].room = room > reserve ? room - reserve : 0;
        }
        const auto free = available();
        const size_t allowed = std::min<size_t>({free > 3*GiB ? free - 3*GiB : 0,
            model.host_cap - std::min(pinned, model.host_cap), shared_limit(model.visible)});
        const int small = model.permanent_rows();
        for (int n = limit; n > small; n = ((n-1)/256)*256) {
            const size_t bytes = PromptArena{}.bind(n, model.mode);
            size_t cost = 0;
            int d = 0;
            for (; d < model.n_cards; ++d) {
                auto& p = stages[d];
                p.bank = nullptr;
                if (bytes <= p.room) continue;
                auto& c = model.cards[d];
                // Do not introduce streaming on an all-resident card.
                if (!c.host_bytes && !c.file) break;
                size_t best = 0;
                for (auto& bank : c.banks) {
                    const auto price = bank.loan_cost(bytes);
                    if (price && price <= allowed - cost && (!best || price < best)) {
                        p.bank = &bank;
                        best = price;
                    }
                }
                if (!p.bank) break;
                cost += best;
            }
            if (d != model.n_cards) continue;
            for (d = 0; d < model.n_cards; ++d) {
                GPU(cudaSetDevice(d));
                auto& p = stages[d];
                auto& c = model.cards[d];
                if (p.bank) {
                    p.base = p.bank->lend(bytes);
                    if (!p.base) break;
                } else {
                    auto status = cudaMalloc(&p.base, bytes);
                    if (status == cudaErrorMemoryAllocation) {
                        cudaGetLastError();
                        p.base = nullptr;
                        break;
                    }
                    GPU(status);
                }
                p.work.bind(n, model.mode, p.base);
                p.work.exchange(c, c.moe);
            }
            if (d == model.n_cards) {
                std::cerr << "prefill_auto chunk=" << n << " workspace_bytes_each=" << bytes
                          << " borrowed_bytes=" << cost << "\n";
                return n;
            }
            release();
        }
        std::cerr << "prefill_auto chunk=" << small << " using permanent workspace\n";
        return small;
    }
};
