#include "environment.hpp"
#include "schedule.hpp"
#include "cpu_experts.hpp"
#include <bit>
#include <cassert>

using namespace mm2;

int main() {
    for (auto key : {"STRATA_POOL_CORES", "STRATA_AUX_CPUS", "STRATA_HOST_CORE"}) mm2::set_env(key, nullptr);
    CpuPlacement pool;
    pool.cores = "2-10:2,1";
    pool.host = "sibling";
    pool.set_affinity("p-cores");
    pool.configure();
    namespace cpu = strata::kernels::cpu;
    assert(pool.affinity == cpu::PoolAffinity::PCores);
    assert(cpu::host_core_setting() == cpu::HostCore::Sibling);
    assert(cpu::pool_cores_setting() == std::vector<int>({2,4,6,8,10,1}));
    pool.set_affinity("measure");
    assert(pool.measure);
    for (auto flag : {&CpuPlacement::aux, &CpuPlacement::host, &CpuPlacement::cores}) {
        CpuPlacement bad;
        bad.*flag = "bad";
        try {
            bad.configure();
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    CpuPlacement{}.configure();
    assert(cpu::pool_cores_setting().empty());
    for (auto key : {"STRATA_PCIE_FAST_LINK", "STRATA_PCIE_SHARE_MAX", "STRATA_PCIE_K_RULE", "STRATA_PCIE_AUTO_SPLIT"})
        mm2::set_env(key, nullptr);
    for (int percent = 0; percent <= 100; ++percent) {
        for (unsigned mask = 0; mask < (1u << Top); ++mask) {
            const int n = std::popcount(mask);
            const int share = int(std::lround(256. * (100 - percent) / 100.));
            const int pci = std::max((n * share) >> 8, int(n >= 2 && percent < 100));
            const unsigned hosts = cpu_ranks(mask, percent);
            assert((hosts & ~mask) == 0 && std::popcount(hosts) == n - pci);
            for (unsigned i = 1; i <= mask; i <<= 1)
                if (hosts & i) assert((mask & (i - 1)) == (hosts & (i - 1)));
        }
    }
    StageSchedule a, b;
    a.start(10, 2);
    b.start(20, 2);
    assert(a.cpu_percent > b.cpu_percent && b.cpu_percent == 45);
    for (int step = 0; step < 108; ++step) {
        const bool change = a.refine({step % 2 ? 90000000u : 30000000u, 30, .005});
        assert(change == (step == 11 || step == 59 || step == 107));
    }
    assert(a.updates == 3 && !a.tuning && std::abs(a.pool_gbps - 12) < 1.e-6);
    assert(a.cpu_percent == 100 - std::lround(100 * strata::pcie_share_for(10, 12, .95, true)));
    for (int i = 0; i < 2000; ++i) assert(!b.refine({}));
    assert(!b.tuning && b.updates == 0);
    mm2::set_env("STRATA_PCIE_FAST_LINK", "1");
    StageSchedule fast;
    fast.start(22, 1);
    assert(fast.cpu_percent == 0 && !fast.tuning);
    PromptSchedule resident, partial;
    resident.include(0, 0, 16, 62);
    partial.include(10ull << 30, 10, 31, 62);
    mm2::set_env("STRATA_PREFILL_PIPE_FLOOR", nullptr);
    assert(resident.batch(1024, 1024, 4) == 256);
    assert(resident.batch(409, 1024, 4) == 256);
    assert(resident.batch(5092, 1024, 4) == 512);
    mm2::set_env("STRATA_PREFILL_PIPE_FLOOR", "369");
    assert(resident.batch(1024, 1024, 4) == 512);
    mm2::set_env("STRATA_PREFILL_PIPE_FLOOR", nullptr);
    RequestSchedule tuning;
    assert(tuning.percent(45) == 45 && tuning.prompt(resident).batch(409, 1024, 4) == 256);
    tuning.pipe = 128;
    // At two stages and 409 tokens the predicted gain is below 3%.
    assert(tuning.prompt(resident).batch(409, 1024, 2) == 1024);
    for (int stages = 2; stages <= 6; ++stages) {
        assert(tuning.prompt(resident).batch(480, 1024, stages) == 256);
        assert(tuning.prompt(partial).batch(480, 1024, stages) == 1024);
    }
    tuning = {0., .25};
    assert(tuning.percent(45) == 75 && tuning.prompt(resident).batch(409, 1024, 4) == 1024);
    mm2::set_env("STRATA_PREFILL_STREAM_MIN", "256");
    tuning.pipe = 1.;
    assert(tuning.prompt(partial).batch(1500, 1024, 2) == 768);
    assert(tuning.prompt(partial).batch(1033, 1024, 2) == 1024);
    mm2::set_env("STRATA_PREFILL_STREAM_MIN", nullptr);
    assert(partial.batch(1024, 1024, 2) == 1024);
    assert(resident.batch(4096, 1024, 1) == 1024);
    for (int n = 1; n <= 65536; n += 7) {
        int chunk = partial.batch(n, 768, 2);
        assert(chunk > 0 && chunk <= 768);
    }
}
