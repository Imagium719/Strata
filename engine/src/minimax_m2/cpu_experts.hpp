#pragma once

#include "ops.hpp"
#include "schedule.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/platform/aux_cpus.hpp"
#include <memory>
#include <string>

namespace mm2 {
struct CpuPlacement {
    using Affinity = strata::kernels::cpu::PoolAffinity;
    Affinity affinity = Affinity::All;
    std::string cores, host, aux;
    bool measure = false, host_works = true;
    int tasks = 0;

    void configure();
    void set_affinity(const std::string& name);
    bool requested() const {
        return measure || affinity != Affinity::All || tasks || !host_works ||
               !cores.empty() || !host.empty() || !aux.empty();
    }
};

// As in Strata's generate, requests can toggle the startup spare-CPU
// plan. The host and the pool workers must keep their own affinity.
class AuxPlacement {
    bool restore_, changed_;
  public:
    explicit AuxPlacement(int value) : restore_(strata::aux_cpus::enabled()),
                                       changed_(value >= 0 && (value != 0) != restore_) {
        if (changed_) strata::aux_cpus::set_enabled(!restore_);
        else if (restore_) strata::aux_cpus::sweep();
    }
    ~AuxPlacement() {
        if (changed_) strata::aux_cpus::set_enabled(restore_);
    }
};

// Shared by the serial decode stages. Inputs and outputs are pinned across
// devices. Each layer's route synchronization retires the previous copies.
class CpuExperts {
  public:
    CpuExperts(int workers, size_t max_bytes, int percent = 100, CpuPlacement placement = {});
    int workers() const;
    void place_helpers() const;
    struct Sample {
        strata::kernels::NativeExpertLayout layout;
        const unsigned char* weights;
    };
    static void choose_affinity(CpuPlacement& placement, int workers, std::span<const Sample> samples);
    // A prompt pipeline may have several active cards. They own separate
    // buffers and share one worker pool, with serialized pool submissions.
    CpuExperts(CpuExperts& decode, int capacity, int prompt_limit);
    void set_percent(int percent);
    CpuSample take_sample();
    int prompt_limit() const { return prompt_limit_; }
    int percent() const { return percent_; }
    int host_core() const { return host_core_; }
    ~CpuExperts();
    // Limit the host pin to the decode loop. Prompt pipeline threads must
    // inherit the original affinity mask on the next request.
    class DecodeHost {
      public:
        explicit DecodeHost(const CpuExperts* pool);
        ~DecodeHost();
        DecodeHost(const DecodeHost&) = delete;
        DecodeHost& operator=(const DecodeHost&) = delete;
      private:
        strata::kernels::cpu::ThreadAffinity previous_;
    };
    void prepare(const strata::kernels::NativeExpertLayout& layout);
    void stage_input(const float* x, cudaStream_t stream, int rows = 1);
    bool accept(const strata::kernels::NativeExpertLayout& layout, const unsigned char* blob, int rank);
    bool accept_group(const strata::kernels::NativeExpertLayout& layout, const unsigned char* blob,
                      std::span<const int> ranks);
    void finish(float* parts, cudaStream_t stream);
  private:
    void evaluate();
    int percent_, host_core_ = -1, prompt_limit_ = 0;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace mm2
