#pragma once

#include "ops.hpp"
#include "schedule.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <memory>

namespace mm2 {
// Shared by the serial decode stages. Inputs and outputs are pinned across
// devices. Each layer's route synchronization retires the previous copies.
class CpuExperts {
  public:
    CpuExperts(int workers, size_t max_bytes, int percent = 100);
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
    int percent_, host_core_ = -1, prompt_limit_ = 0;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace mm2
