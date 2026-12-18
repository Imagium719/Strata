#pragma once

#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace mm2 {

struct LayerBytes {
    std::size_t mandatory = 0;  // attention, router and KV
    std::size_t experts = 0;
};

// Each device owns at least one contiguous layer. First minimize the bytes
// which cannot fit, ignoring the rounding of individual expert slots. For
// ties distribute the load in proportion to the available device budgets.
inline std::vector<int> split_by_bytes(std::span<const LayerBytes> layers, std::span<const std::size_t> free) {
    if (layers.empty() || free.empty() || layers.size() < free.size())
        throw std::invalid_argument("invalid layer split dimensions");
    struct Cost {
        std::size_t spill = std::numeric_limits<std::size_t>::max();
        double pressure = 0;
        int start = -1;
    };
    const int n = int(layers.size()), cards = int(free.size());
    std::vector<std::vector<Cost>> table(cards+1, std::vector<Cost>(n+1));
    table[0][0] = {0, 0., 0};
    for (int d = 0; d < cards; ++d) {
        for (int end = d+1; end <= n-(cards-d-1); ++end) {
            auto& best = table[d+1][end];
            std::size_t required = 0, total = 0;
            for (int i = end-1; i >= d; --i) {
                required += layers[i].mandatory;
                if (required >= free[d]) break;
                total += layers[i].mandatory + layers[i].experts;
                const auto& prev = table[d][i];
                if (prev.start < 0) continue;
                auto spill = prev.spill + (total > free[d] ? total-free[d] : 0);
                double pressure = prev.pressure + double(total)*double(total)/double(free[d]);
                if (best.start < 0 || spill < best.spill || (spill == best.spill && pressure < best.pressure))
                    best = {spill, pressure, i};
            }
        }
    }
    if (table[cards][n].start < 0)
        throw std::runtime_error("cannot fit the per-layer dense weights and KV with this split");
    std::vector<int> cut(cards+1);
    cut[cards] = n;
    for (int d = cards; d > 0; --d) cut[d-1] = table[d][cut[d]].start;
    return cut;
}

}  // namespace mm2
