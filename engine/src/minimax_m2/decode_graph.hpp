#pragma once

#include "batch_moe.hpp"
#include <functional>
#include <memory>

namespace mm2 {

// A single decoder owns these buffers for the life of the card. The graph
// captures their addresses. A new token changes the contents in place.
class DecodeGraph {
  public:
    struct Buffers {
        const int *ids, *indices, *tokens;
        const float *norm, *weights;
        float *parts, *output;
        unsigned char *staging, *quant, *scratch;
        size_t slot_bytes;
        // Needed only for opt-in mass-based expert skipping. The graph
        // copies into its pinned buffer before publishing the router IDs.
        float* host_weights = nullptr;
    };

    DecodeGraph();
    ~DecodeGraph();
    DecodeGraph(const DecodeGraph&) = delete;
    DecodeGraph& operator=(const DecodeGraph&) = delete;

    void init(const Buffers& buffers);
    // project enqueues the dense path up to and including routing. It runs
    // only at capture, so it must read the current position from the device.
    // Placement may change between calls. Each group's format and size stay fixed.
    BatchMoe::Stats run(int layer, bool tiled, std::span<const BatchMoe::Range> ranges, int* selected,
                        cudaStream_t stream, CpuExperts* cpu, const std::function<void()>& project,
                        const std::function<void()>& ready = {}, const BatchMoe::Partition* part = nullptr);

    // This layer must stay entirely on the GPU at fixed addresses. Graphs
    // capture the projection through routing, all experts, and the residual.
    void run_resident(int layer, bool tiled, std::span<const BatchMoe::Range> ranges, cudaStream_t stream,
                      const std::function<void()>& project, const std::function<void()>& residual);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mm2
