#pragma once

#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace mm2 {

// A proposed token is a point mass. Sample once from the actual target row.
// A match permits the next row to be used. A mismatch already gives the
// replacement token, so neither rejection nor a bonus takes a second draw.
struct Lookup {
    static constexpr int MaxRows = 8;
    strata::spec::SuffixDrafter index;
    strata::spec::DraftPolicy policy;
    const int cap;
    std::array<int, MaxRows> input{};
    int rows = 1, match = 0;

    Lookup(int min_match, int width, int context, const std::vector<int>& prefix)
        : index(min_match, 32, context), policy(width), cap(width) {
        index.append(prefix.data(), prefix.size());
    }

    int prepare(int pos, int pending, int remaining) {
        input[0] = pending;
        const int room = std::min(cap, remaining) - 1;
        const int k = room > 0 ? index.propose(room, input.data() + 1) : 0;
        match = k ? index.last_match() : 0;
        policy.set_context(pos);
        rows = policy.choose(1, k, match).t;
        return rows;
    }

    void observe(int accepted, double ms) {
        if (rows > 1) index.observe(rows - 1, accepted);
        policy.observe(rows > 1, rows, accepted, match, ms);
    }
};
} // namespace mm2
