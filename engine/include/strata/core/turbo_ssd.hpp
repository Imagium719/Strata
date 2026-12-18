#pragma once

#include <algorithm>
#include <cstddef>

namespace strata::core {
// Ling-3.2 Air's optional SSD policy. A single decode token may already
// have enough routing mass in memory. Fetch the heaviest missing experts
// first and return the prefix that has to be read, plus the mass it covers.
template <class Ids, class Mass>
std::size_t cover_missing(Ids& missing, const Mass& mass, double total, double threshold, double& covered) {
    std::sort(missing.begin(), missing.end(), [&](int a, int b) {
        return mass[std::size_t(a)] > mass[std::size_t(b)];
    });
    std::size_t keep = 0;
    while (covered < threshold * total && keep < missing.size())
        covered += mass[std::size_t(missing[keep++])];
    return keep;
}
} // namespace strata::core
