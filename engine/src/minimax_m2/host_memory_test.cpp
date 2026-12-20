// No GPU or weights. Exercise the shape's combined RAM/commit/segment limits.
#include "environment.hpp"
#include "host_memory.hpp"
#include <cassert>
#include <string_view>

int main() {
    constexpr uint64_t GiB = 1ull << 30;
    using namespace mm2;
    memory::HostMemory m;
    m.available = 64 * GiB;
    assert(host_budget(m, 20 * GiB, UINT64_MAX) == 20 * GiB);
    assert(host_budget(m, UINT64_MAX, UINT64_MAX) == 58 * GiB - GiB/4);
    m.commit = 32 * GiB;
    assert(host_budget(m, UINT64_MAX, UINT64_MAX) == 26 * GiB - GiB/4);
    assert(host_budget(m, UINT64_MAX, 18 * GiB) == 18 * GiB);
    assert(host_budget(m, 10 * GiB, 18 * GiB) == 10 * GiB);
    assert(host_budget(m, UINT64_MAX, 0) == 0);
    m.available = 4 * GiB;
    assert(host_budget(m, UINT64_MAX, UINT64_MAX) == 0);
    assert(shared_limit(1) == UINT64_MAX);
    assert(available() > 0);
    const auto key = "STRATA_MM2_TEST_OVERRIDE";
    assert(set_env(key, "custom") == 0);
    assert(set_env(key, "default", false) == 0);
    assert(std::string_view(std::getenv(key)) == "custom");
    assert(set_env(key, nullptr) == 0 && std::getenv(key) == nullptr);
}
