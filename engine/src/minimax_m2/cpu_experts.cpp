#include "cpu_experts.hpp"
#include <algorithm>
#include <chrono>
#include <mutex>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace mm2 {
namespace cpu = strata::kernels::cpu;
using Layout = strata::kernels::NativeExpertLayout;

void CpuPlacement::set_affinity(const std::string& name) {
    measure = name == "measure";
    if (name == "auto") affinity = Affinity::Auto;
    else if (name == "p-cores" || name == "pcores") affinity = Affinity::PCores;
    else if (name == "all" || measure) affinity = Affinity::All;
    else throw std::invalid_argument("--pool-affinity expects auto, all, p-cores or measure");
}

void CpuPlacement::configure() {
    auto option = [](std::string& value, const char* env) {
        if (value.empty())
            if (const char* fallback = std::getenv(env)) value = fallback;
    };
    option(host, "STRATA_HOST_CORE");
    option(cores, "STRATA_POOL_CORES");
    option(aux, "STRATA_AUX_CPUS");
    if (host == "last") cpu::set_host_core(cpu::HostCore::Last);
    else if (host == "sibling") cpu::set_host_core(cpu::HostCore::Sibling);
    else if (host == "first" || host.empty()) cpu::set_host_core(cpu::HostCore::First);
    else throw std::invalid_argument("--host-core expects first, last or sibling");
    std::vector<int> list;
    std::string error;
    if (!cores.empty() && !cpu::parse_pool_cores(cores, list, error))
        throw std::invalid_argument("--pool-cores: " + error);
    cpu::set_pool_cores(list);
    if (!strata::aux_cpus::configure(aux, error)) throw std::invalid_argument("--aux-cpus: " + error);
}

#ifdef STRATA_NATIVE_EXPERTS
namespace {
void checked(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
}
struct CpuExperts::Impl {
    // ExpertPool's fixed multi-token scratch is sized for the compiled
    // Qwen geometry. Use its row scheduler with M2-sized storage instead.
    struct Job {
        // All workers repeatedly read act while writing slices of ff.
        // Keep ff off the input page. Putting it immediately after the
        // 3504-byte Q8_K vector hurt even with a page-aligned input on
        // Haswell. h is not written until the gate/up workers have joined.
        alignas(4096) unsigned char act[cpu::native_act_bytes_for(Hidden)];
        alignas(4096) unsigned char h[cpu::native_act_bytes_for(Ffn)];
        alignas(64) float ff[Ffn];
        const cpu::NativeFmt* fmt;
        const unsigned char* blob;
        const unsigned char* input;
        int rank;
    };
    static_assert(sizeof(Job::act) <= 4096 && sizeof(Job::h) <= 4096);
    static_assert(offsetof(Job, ff) >= 4096);
    struct Workers {
        Workers(int n, const CpuPlacement& options)
            : pool(n, true, options.host_works, options.affinity, options.tasks),
              tasks(options.tasks ? options.tasks : 3 * (pool.workers() + int(pool.host_works()))) {}
        cpu::ExpertPool pool;
        int tasks;
        std::mutex lock;
    };
    std::shared_ptr<Workers> workers;
    size_t limit;
    std::vector<cpu::NativeFmt> formats;
    float* host = nullptr;
    // Each group shares an expert blob. The CPU kernels can reuse its
    // unpacked weights across up to eight prompt tokens per call.
    static constexpr int MaxPairs = 128;
    std::vector<Job> jobs;
    int starts[MaxPairs+1]{};
    int count = 0, groups = 0, slices = 0, capacity, rows_staged = 0;
    CpuSample sample;
    float* output;

    Impl(std::shared_ptr<Workers> w, size_t bytes, int rows, bool prompt) :
        workers(std::move(w)), limit(bytes), jobs(prompt ? MaxPairs : Top), capacity(rows) {
        checked(cudaHostAlloc(&host, (capacity+jobs.size())*Hidden*sizeof(float), cudaHostAllocPortable));
        output = host + capacity*Hidden;
    }
    ~Impl() { cudaFreeHost(host); }

    const cpu::NativeFmt* find(const Layout& l) const {
        for (const auto& f : formats)
            if (f.gu_type == l.gu_type && f.d_type == l.d_type && f.n_ff == l.n_ff) return &f;
        return nullptr;
    }
    template<bool Down> static void rows(void* ctx, int task) {
        auto& self = *static_cast<Impl*>(ctx);
        const int group = task / self.slices;
        const int index = self.starts[group], nt = self.starts[group+1] - index;
        Job& j = self.jobs[index];
        const int k = task % self.slices;
        const auto& f = *j.fmt;
        const int n = Down ? Hidden : int(f.n_ff);
        const int first = k*n/self.slices, last = (k+1)*n/self.slices;
        const void* input[Top];
        float* result[Top];
        for (int i = 0; i < nt; ++i) {
            const int t = index+i;
            input[i] = Down ? self.jobs[t].h : self.jobs[t].input;
            result[i] = Down ? self.output + t*Hidden : self.jobs[t].ff;
        }
        if constexpr (Down) cpu::native_down_rows(f, j.blob, input, nt, result, first, last);
        else cpu::native_gu_rows(f, j.blob, input, nt, result, first, last);
    }
};

CpuExperts::CpuExperts(int workers, size_t limit, int percent, CpuPlacement placement) : percent_(percent) {
    if (workers < 0 || percent < 1 || percent > 100) throw std::invalid_argument("invalid CPU expert settings");
    impl_ = std::make_unique<Impl>(std::make_shared<Impl::Workers>(workers, placement), limit, 1, false);
    host_core_ = cpu::planned_host_core(placement.affinity);
}

int CpuExperts::workers() const { return impl_->workers->pool.workers(); }

void CpuExperts::place_helpers() const {
    const auto& pool = impl_->workers->pool;
    const auto& cores = pool.worker_cores();
    const auto count = std::min<size_t>(workers(), cores.size());
    std::cerr << pool.placement_line() << "\n"
              << strata::aux_cpus::set_topology(host_core_, {cores.begin(), cores.begin() + count}) << "\n";
}

CpuExperts::CpuExperts(CpuExperts& decode, int capacity, int prompt_limit)
    : percent_(decode.percent()), prompt_limit_(prompt_limit) {
    if (capacity < 1 || capacity > MaxBatch || prompt_limit < 1 || prompt_limit > Top)
        throw std::invalid_argument("invalid CPU prefill settings");
    impl_ = std::make_unique<Impl>(decode.impl_->workers, decode.impl_->limit, capacity, true);
    impl_->formats = decode.impl_->formats;
}
CpuExperts::~CpuExperts() = default;

void CpuExperts::set_percent(int percent) {
    if (percent < 0 || percent > 100) throw std::invalid_argument("CPU percentage out of range");
    percent_ = percent;
}

CpuSample CpuExperts::take_sample() {
    auto result = impl_->sample;
    impl_->sample = {};
    return result;
}

CpuExperts::DecodeHost::DecodeHost(const CpuExperts* pool) {
    if (pool && pool->host_core() >= 0)
        previous_ = cpu::pin_current_thread(pool->host_core());
}
CpuExperts::DecodeHost::~DecodeHost() { cpu::restore_thread_affinity(previous_); }

void CpuExperts::prepare(const Layout& l) {
    if (l.bytes > impl_->limit) return;
    if (l.n_embd != Hidden || l.n_ff <= 0 || l.n_ff > Ffn || l.had_block || l.gu_nib)
        throw std::invalid_argument("unsupported CPU expert layout");
    if (!impl_->find(l)) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt_for_buffers(l.gu_type, l.d_type, Hidden, l.n_ff, f, err,
                                         sizeof(Impl::Job::act), sizeof(Impl::Job::h)))
            throw std::runtime_error(err);
        impl_->formats.push_back(f);
    }
    const auto& f = *impl_->find(l);
    if (f.bytes != l.bytes || f.up_off != l.up_off || f.down_off != l.down_off ||
        f.gu_row != l.gu_row || f.d_row != l.d_row || f.tail_off != l.tail_off)
        throw std::invalid_argument("CPU and GPU expert layouts disagree");
}

void CpuExperts::stage_input(const float* x, cudaStream_t stream, int rows) {
    if (rows < 1 || rows > impl_->capacity) throw std::invalid_argument("CPU expert input too large");
    impl_->rows_staged = rows;
    checked(cudaMemcpyAsync(impl_->host, x, rows*Hidden*sizeof(float), cudaMemcpyDeviceToHost, stream));
}

bool CpuExperts::accept(const Layout& l, const unsigned char* blob, int rank) {
    return accept_group(l, blob, {&rank, 1});
}

bool CpuExperts::accept_group(const Layout& l, const unsigned char* blob, std::span<const int> ranks) {
    auto& p = *impl_;
    if (l.bytes > p.limit || p.count+ranks.size() > p.jobs.size()) return false;
    const auto* f = p.find(l);
    if (!f || !blob || ranks.empty() || int(ranks.size()) > std::max(1, prompt_limit_))
        throw std::logic_error("invalid CPU expert job");
    for (int rank : ranks) {
        if (rank < 0 || rank >= p.rows_staged * Top) throw std::logic_error("bad CPU expert rank");
        auto& job = p.jobs[p.count++];
        job.fmt = f;
        job.blob = blob;
        job.rank = rank;
    }
    p.starts[++p.groups] = p.count;
    p.sample.bytes += l.bytes;
    ++p.sample.jobs;
    return true;
}

void CpuExperts::evaluate() {
    auto& p = *impl_;
    if (!p.count) return;
    const auto start = std::chrono::steady_clock::now();
    // Ranks of the same row see the same normalized token. The input type can differ
    // between formats, but the expert width affects only the down projection.
    // prepare() rejects layouts requiring a per-expert rotation.
    for (int i = 0; i < p.count; ++i) {
        auto& job = p.jobs[i];
        job.input = job.act;
        for (int j = 0; j < i; ++j) {
            if (p.jobs[j].rank/Top == job.rank/Top && p.jobs[j].fmt->gu_act == job.fmt->gu_act) {
                job.input = p.jobs[j].input;
                break;
            }
        }
        if (job.input == job.act)
            cpu::native_quant_act(*job.fmt, p.host + (job.rank/Top)*Hidden, job.act);
    }
    auto& pool = p.workers->pool;
    p.slices = std::min(256, (p.workers->tasks + p.groups - 1) / p.groups);
    {
        std::lock_guard lock(p.workers->lock);
        pool.run_range(p.groups*p.slices, Impl::rows<false>, &p);
        for (int i = 0; i < p.count; ++i)
            cpu::native_quant_h(*p.jobs[i].fmt, p.jobs[i].ff, p.jobs[i].h);
        pool.run_range(p.groups*p.slices, Impl::rows<true>, &p);
    }
    p.sample.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void CpuExperts::finish(float* parts, cudaStream_t stream) {
    auto& p = *impl_;
    if (!p.count) return;
    evaluate();
    for (int i = 0; i < p.count; ++i) {
        int rank = p.jobs[i].rank;
        checked(cudaMemcpyAsync(parts + rank*Hidden, p.output + i*Hidden, Hidden*sizeof(float),
                                cudaMemcpyHostToDevice, stream));
    }
    // stage_input may be captured and replayed without another host call.
    p.count = p.groups = 0;
}

// The stock hybrid-core trial assumes a common expert width. Run the same
// paired comparison on actual pinned MiniMax experts, one token at a time.
void CpuExperts::choose_affinity(CpuPlacement& options, int workers, std::span<const Sample> samples) {
    if (!options.measure) return;
    using Affinity = CpuPlacement::Affinity;
    options.affinity = Affinity::All;
    if (!cpu::detect_cpu_topology(true, Affinity::PCores).is_hybrid || samples.empty() || !options.cores.empty()) {
        std::cerr << "pool-affinity measure requires hybrid cores, RAM experts and automatic core placement\n";
        return;
    }
    auto trial = [&](Affinity mode) {
        auto placement = options;
        placement.affinity = mode;
        CpuExperts candidate(workers, SIZE_MAX, 100, placement);
        auto& p = *candidate.impl_;
        for (const auto& sample : samples) candidate.prepare(sample.layout);
        DecodeHost host(&candidate);
        p.rows_staged = 1;
        for (int i = 0; i < Hidden; ++i) p.host[i] = std::sin(float(i) * .031f);
        for (int pass = 0; pass < 5; ++pass) {
            for (size_t i = 0; i < samples.size(); i += 2) {
                for (int j = 0; j < 2 && i + j < samples.size(); ++j)
                    candidate.accept(samples[i + j].layout, samples[i + j].weights, j);
                candidate.evaluate();
                p.count = p.groups = 0;
            }
            if (!pass) candidate.take_sample();
        }
        return candidate.take_sample().seconds;
    };
    double all[3], big[3];
    for (int i = 0; i < 3; ++i) {
        if (i == 1) big[i] = trial(Affinity::PCores);
        all[i] = trial(Affinity::All);
        if (i != 1) big[i] = trial(Affinity::PCores);
    }
    std::sort(all, all + 3);
    std::sort(big, big + 3);
    if (big[1] < all[1]) options.affinity = Affinity::PCores;
    std::cerr << "pool-affinity measure all_s=" << all[1] << " p-cores_s=" << big[1] << "\n";
}
#else
struct CpuExperts::Impl {};
void CpuExperts::choose_affinity(CpuPlacement&, int, std::span<const Sample>) {}
void CpuExperts::place_helpers() const {}
int CpuExperts::workers() const { return 0; }
CpuExperts::CpuExperts(int, size_t, int, CpuPlacement) { throw std::runtime_error("CPU experts require STRATA_NATIVE_EXPERTS=ON"); }
CpuExperts::~CpuExperts() = default;
CpuExperts::DecodeHost::DecodeHost(const CpuExperts*) {}
CpuExperts::DecodeHost::~DecodeHost() = default;
void CpuExperts::prepare(const Layout&) {}
CpuExperts::CpuExperts(CpuExperts&, int, int) { throw std::runtime_error("CPU experts require STRATA_NATIVE_EXPERTS=ON"); }
void CpuExperts::set_percent(int) {}
CpuSample CpuExperts::take_sample() { return {}; }
void CpuExperts::stage_input(const float*, cudaStream_t, int) {}
bool CpuExperts::accept_group(const Layout&, const unsigned char*, std::span<const int>) { return false; }
bool CpuExperts::accept(const Layout&, const unsigned char*, int) { return false; }
void CpuExperts::finish(float*, cudaStream_t) {}
#endif
} // namespace mm2
