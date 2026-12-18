#include "cpu_experts.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace mm2 {
namespace cpu = strata::kernels::cpu;
using Layout = strata::kernels::NativeExpertLayout;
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
    cpu::ExpertPool pool;
    size_t limit;
    std::vector<cpu::NativeFmt> formats;
    float* host = nullptr;
    Job jobs[Top];
    int count = 0, slices = 0;

    Impl(int workers, size_t bytes) : pool(workers), limit(bytes) {
        checked(cudaHostAlloc(&host, (Top+1)*Hidden*sizeof(float), cudaHostAllocPortable));
    }
    ~Impl() { cudaFreeHost(host); }

    const cpu::NativeFmt* find(const Layout& l) const {
        for (const auto& f : formats)
            if (f.gu_type == l.gu_type && f.d_type == l.d_type && f.n_ff == l.n_ff) return &f;
        return nullptr;
    }
    template<bool Down> static void rows(void* ctx, int task) {
        auto& self = *static_cast<Impl*>(ctx);
        Job& j = self.jobs[task / self.slices];
        const int k = task % self.slices;
        const auto& f = *j.fmt;
        const int n = Down ? Hidden : int(f.n_ff);
        const int first = k*n/self.slices, last = (k+1)*n/self.slices;
        if constexpr (Down) {
            const void* h = j.h;
            float* output = self.host + (1+j.rank)*Hidden;
            cpu::native_down_rows(f, j.blob, &h, 1, &output, first, last);
        } else {
            const void* a = j.input;
            float* ff = j.ff;
            cpu::native_gu_rows(f, j.blob, &a, 1, &ff, first, last);
        }
    }
};

CpuExperts::CpuExperts(int workers, size_t limit, int percent) : percent_(percent) {
    if (workers < 1 || percent < 1 || percent > 100) throw std::invalid_argument("invalid CPU expert settings");
    impl_ = std::make_unique<Impl>(workers, limit);
    host_core_ = cpu::planned_host_core();
}
CpuExperts::~CpuExperts() = default;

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

void CpuExperts::stage_input(const float* x, cudaStream_t stream) {
    checked(cudaMemcpyAsync(impl_->host, x, Hidden*sizeof(float), cudaMemcpyDeviceToHost, stream));
}

bool CpuExperts::accept(const Layout& l, const unsigned char* blob, int rank) {
    auto& p = *impl_;
    if (l.bytes > p.limit) return false;
    const auto* f = p.find(l);
    if (!f || !blob || rank < 0 || rank >= Top || p.count == Top)
        throw std::logic_error("invalid CPU expert job");
    auto& job = p.jobs[p.count++];
    job.fmt = f;
    job.blob = blob;
    job.rank = rank;
    return true;
}

void CpuExperts::finish(float* parts, cudaStream_t stream) {
    auto& p = *impl_;
    if (!p.count) return;
    // Each rank sees the same normalized token. The input type can differ
    // between formats, but the expert width affects only the down projection.
    // prepare() rejects layouts requiring a per-expert rotation.
    for (int i = 0; i < p.count; ++i) {
        auto& job = p.jobs[i];
        job.input = job.act;
        for (int j = 0; j < i; ++j) {
            if (p.jobs[j].fmt->gu_act == job.fmt->gu_act) {
                job.input = p.jobs[j].input;
                break;
            }
        }
        if (job.input == job.act)
            cpu::native_quant_act(*job.fmt, p.host, job.act);
    }
    p.slices = std::min(256, (3*(p.pool.workers()+1)+p.count-1)/p.count);
    p.pool.run_range(p.count*p.slices, Impl::rows<false>, &p);
    for (int i = 0; i < p.count; ++i)
        cpu::native_quant_h(*p.jobs[i].fmt, p.jobs[i].ff, p.jobs[i].h);
    p.pool.run_range(p.count*p.slices, Impl::rows<true>, &p);
    for (int i = 0; i < p.count; ++i) {
        int rank = p.jobs[i].rank;
        checked(cudaMemcpyAsync(parts + rank*Hidden, p.host + (1+rank)*Hidden, Hidden*sizeof(float),
                                cudaMemcpyHostToDevice, stream));
    }
    // stage_input may be captured and replayed without another host call.
    p.count = 0;
}
#else
struct CpuExperts::Impl {};
CpuExperts::CpuExperts(int, size_t, int) { throw std::runtime_error("CPU experts require STRATA_NATIVE_EXPERTS=ON"); }
CpuExperts::~CpuExperts() = default;
CpuExperts::DecodeHost::DecodeHost(const CpuExperts*) {}
CpuExperts::DecodeHost::~DecodeHost() = default;
void CpuExperts::prepare(const Layout&) {}
void CpuExperts::stage_input(const float*, cudaStream_t) {}
bool CpuExperts::accept(const Layout&, const unsigned char*, int) { return false; }
void CpuExperts::finish(float*, cudaStream_t) {}
#endif
} // namespace mm2
