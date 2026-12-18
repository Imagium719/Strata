#pragma once
#include "shape.hpp"
#include "strata/core/conversation_file.hpp"
#include <array>
#include <chrono>
#include <string>
#include <stdexcept>
#include <vector>

namespace mm2 {

// Strata STRP placement. Layers can collect observations on independent
// pipeline threads. Only the server thread reads all counts, between turns.
class ExpertProfile {
  public:
    using Order = std::vector<std::pair<int32_t, int32_t>>;
    std::string input, output;
    double minutes = 10;
    bool enabled() const { return !input.empty() || !output.empty(); }
    bool collecting() const { return !heat_.empty(); }
    void open(int count, const std::vector<strata::core::SessionModelFile>& files, Order& priority);
    void observe(int layer, const int* ids, int rows) {
        auto* counts = heat_.data() + layer*count_;
        for (int k = 0; k < rows*Top; ++k) {
            if (unsigned(ids[k]) >= unsigned(count_)) throw std::out_of_range("profile: invalid route");
            ++counts[ids[k]];
        }
        seen_[layer] += rows;
    }
    bool due(bool closing) const;
    void save(const std::vector<uint8_t>& resident);

  private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point last_{};
    int count_ = 0;
    uint64_t model_ = 0, saved_ = 0;
    std::array<uint64_t, Layers> seen_{};
    Order prior_;
    std::vector<double> heat_;
};

} // namespace mm2
