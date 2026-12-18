#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill {
inline int64_t pipeline_floor(int64_t fallback = 512) {
    const char* v = std::getenv("STRATA_PREFILL_PIPE_FLOOR");
    const int64_t x = v && *v ? std::atoll(v) : fallback;
    return (std::clamp<int64_t>(x, 256, 4096) + 255) / 256 * 256;
}

inline int64_t pipeline_even_chunk(int64_t n, int64_t cap, int64_t stream_min) {
    const int64_t k = (n + cap - 1) / cap;
    const int64_t last = n - (k - 1) * cap;
    if (k <= 1 || last < stream_min) return cap;
    const int64_t per = (n + k - 1) / k;
    return std::min(cap, ((per + 255) / 256) * 256);
}

// Cost in token units for a pipeline of contiguous layer ranges. r is the
// fixed cost per chunk divided by its per-token cost. Both engines require
// a 3% predicted improvement and use the same 256-token grid.
inline int64_t pipeline_chunk_for_cost(int64_t n, int64_t cap, int stages, int64_t r, int64_t lo) {
    if (stages < 2 || n <= 0 || cap <= 0 || lo <= 0 || r <= 0) return cap;
    const int64_t S1 = stages - 1;
    auto cost = [&](int64_t c) {   // chunks of c tokens, the last the rest
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t k_max = std::max<int64_t>(k_min, std::min<int64_t>(64, (n + lo - 1) / lo));
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(lo, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}
} // namespace strata::prefill
