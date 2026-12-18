#pragma once
#include "shape.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "strata/prefill/pipeline_chunk.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace mm2 {

// Optional Strata dispatch for decode. The default MiniMax policy counts
// bytes. STRATA_PCIE_MIN1 uses expert_source.cpp's routing order and
// fixed-point count instead, reserving one upload for two or more misses.
inline bool minimum_upload() {
    static const bool enabled = [] {
        const auto* v = std::getenv("STRATA_PCIE_MIN1");
        return v && std::atoi(v) != 0;
    }();
    return enabled;
}

inline unsigned cpu_ranks(unsigned cold, int percent) {
    if (percent >= 100) return cold;
    if (percent <= 0) return 0;
    int n = 0;
    for (unsigned m = cold; m; m &= m - 1) ++n;
    int gpu = (n * ((256 * (100 - percent) + 50) / 100)) >> 8;
    if (n >= 2 && !gpu) gpu = 1;
    unsigned pci = cold;
    for (int i = 0; i < n - gpu; ++i) pci &= pci - 1;
    return cold & ~pci;
}

// One accumulator per contiguous layer range. PcieAuto in generate.cpp uses
// a fixed blob size. Here a job may have a different width and quantization
// from the next one, so measure the bytes actually evaluated by the pool.
struct CpuSample {
    size_t bytes = 0;
    int jobs = 0;
    double seconds = 0;
};

struct StageSchedule {
    double link_gbps = 0, pool_gbps = 0;
    int cpu_percent = 0;
    int windows = 0, updates = 0;
    bool tuning = false;
    CpuSample sample;

    void start(double bandwidth, int stages) {
        link_gbps = bandwidth;
        const bool fast = strata::pcie_fast_link_on(true, false, std::getenv("STRATA_PCIE_FAST_LINK"));
        const auto frac = strata::pcie_start_frac_fast(link_gbps, .55, fast);
        cpu_percent = int(std::lround(100 * (1 - frac)));
        tuning = cpu_percent > 0 && link_gbps > 0 &&
                 (stages == 1 || strata::pcie_auto_split_default(
                      false, true, false, std::getenv("STRATA_PCIE_AUTO_SPLIT")));
    }

    // Call after a decode step, never during prompt ingestion or graph capture.
    bool refine(CpuSample step) {
        if (!tuning) return false;
        sample.bytes += step.bytes;
        sample.jobs += step.jobs;
        sample.seconds += step.seconds;
        if (++windows < (updates ? 48 : 12)) return false;
        if (sample.jobs < 300) {
            if (windows >= 2000) tuning = false;
            return false;
        }
        if (++updates >= 3) tuning = false;
        auto measured = sample;
        sample = {};
        windows = 0;
        if (measured.seconds <= 1e-6 * measured.jobs || !measured.bytes) return false;
        pool_gbps = measured.bytes / (1e9 * measured.seconds);
        const double frac = strata::pcie_share_for_fast(
            link_gbps, pool_gbps,
            strata::pcie_share_ceiling(true, false, std::getenv("STRATA_PCIE_SHARE_MAX")),
            strata::pcie_k_rule_default(true, false, std::getenv("STRATA_PCIE_K_RULE")),
            strata::pcie_fast_link_on(true, false, std::getenv("STRATA_PCIE_FAST_LINK")));
        const int proposed = int(std::lround(100 * (1 - frac)));
        if (std::abs(proposed - cpu_percent) >= 3) cpu_percent = proposed;
        if (!cpu_percent) tuning = false;
        return true;
    }
};

// Use the same fill/drain cost rule as Strata's --prefill-pipe. A streaming
// stage pays for another pass over cold weights when it adds a chunk. Give
// that pass a cost in equivalent tokens, using its measured link and a
// conservative per-stage throughput estimate. The allocation stays fixed.
struct PromptSchedule {
    double cost = 0;
    bool streaming = false;
    void include(size_t host_bytes, double link_gbps, int layers, int total_layers) {
        const double transfer = link_gbps > 0 ? host_bytes / (link_gbps * 1e9) : 0;
        const double estimate = 128.0 + transfer * 600.0 * total_layers / layers;
        cost = std::max(cost, std::min(estimate, 1048576.0));
        streaming |= host_bytes != 0;
    }
    int batch(int tokens, int cap, int stages) const {
        if (!(cost > 0) || stages < 2 || tokens <= 0 || cap <= 0) return cap;
        if (cost <= 1) {
            // This adapter stages only the cold experts that were selected.
            // Never add an extra weight pass just to even out a short tail.
            const char* v = std::getenv("STRATA_PREFILL_STREAM_MIN");
            const int64_t floor = v && *v ? std::max(0LL, std::atoll(v)) : 1024;
            return int(strata::prefill::pipeline_even_chunk(tokens, cap, floor));
        }
        // Extra chunks need another pass over the cold weights only when
        // experts stream. Let the cost rule account for the stage count.
        const int64_t floor = strata::prefill::pipeline_floor(streaming ? 512 : 256);
        return int(strata::prefill::pipeline_chunk_for_cost(tokens, cap, stages, std::llround(cost), floor));
    }
};

// The calibrator can try several values without loading another model. Keep
// the global stage estimates intact, including partially filled CPU samples.
struct RequestSchedule {
    double pipe = -1., pcie = -1.;
    int aux = -1;
    int percent(int usual) const {
        return pcie < 0 ? usual : int(std::lround((1. - pcie) * 100));
    }
    PromptSchedule prompt(PromptSchedule usual) const {
        if (pipe >= 0) usual.cost = pipe;
        return usual;
    }
};
} // namespace mm2
