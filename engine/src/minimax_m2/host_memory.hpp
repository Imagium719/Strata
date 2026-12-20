#pragma once
#include "strata/core/expert_source.hpp"
#include "strata/platform/memory.hpp"
#include <cuda_runtime.h>
#ifdef _WIN32
#include "strata/platform/vram_guard_driver.hpp"
#endif
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace mm2 {
namespace memory = strata::core::detail;

// The caller still checks cudaMemGetInfo. On Windows also account for the
// process's WDDM budget and desktop clients that CUDA may not see.
class DeviceBudget {
#ifdef _WIN32
    strata::platform::VramGuard guard_;
    bool initialized_ = false;
#endif
  public:
    size_t limit(int device, size_t driver_free) {
#ifdef _WIN32
        if (!initialized_) {
            auto cfg = strata::platform::make_cuda_config(device);
            cfg.read_env = false;
            guard_.init(cfg);
            initialized_ = true;
        }
        const auto snapshot = guard_.sample();
        if (snapshot.source != strata::platform::VramSnapshot::None)
            return std::min<size_t>(driver_free, snapshot.headroom_bytes);
#else
        (void) device;
#endif
        return driver_free;
    }
};

inline memory::HostMemory host_memory() {
    memory::HostMemory m;
    if (!memory::host_available_memory(m))
        throw std::runtime_error(m.why ? m.why : "cannot determine available host memory");
    return m;
}

inline size_t available() {
    const auto m = host_memory();
    return std::min(m.available, m.commit);
}

// As in FileExpertSource, on WDDM each GPU in a split may be charged for
// the entire mapped pool. A missing DXGI reading leaves the RAM check intact.
inline uint64_t shared_limit(int devices) {
#ifdef _WIN32
    if (devices < 2) return UINT64_MAX;
    uint64_t room = UINT64_MAX;
    for (int d = 0; d < devices; ++d) {
        cudaDeviceProp prop{};
        uint64_t budget = 0, usage = 0;
        std::string why;
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess)
            throw std::runtime_error("cannot query CUDA device for shared memory planning");
        if (strata::platform::gpu_shared_memory_budget(prop.luid, budget, usage, why))
            room = std::min(room, budget > usage ? budget - usage : 0);
    }
    if (room == UINT64_MAX) return room;
    const char* value = std::getenv("STRATA_WDDM_SHARED_RESERVE_MIB");
    const uint64_t reserve = (value && *value ? std::strtoull(value, nullptr, 10) : 2048ull) << 20;
    return memory::clamp_budget_to_shared_segment(room, room, reserve);
#else
    (void) devices;
    return UINT64_MAX;
#endif
}

// Include staging, host KV and read buffers in both limits. A missing
// commit/segment limit is represented by UINT64_MAX throughout Strata.
inline uint64_t host_budget(const memory::HostMemory& m, uint64_t requested, uint64_t shared) {
    return std::min(shared, memory::clamp_resident_budget(requested, m.available, m.commit, 6ull << 30));
}
} // namespace mm2
