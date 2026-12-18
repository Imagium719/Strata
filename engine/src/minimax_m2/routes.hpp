#pragma once
#include "ops.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace mm2 {
// One stage owns a layer throughout a prefill. Its counters never mix residency
// decisions with router selections and are independent of the cache heat window.
class Routes {
    struct Expert {
        uint64_t count = 0, samples = 0, last = 0;
        double weight = 0;
    };
    struct Layer {
        std::array<Expert, Experts> expert{};
        uint64_t rows = 0;
    };
    using Phase = std::array<Layer, Layers>;
    Phase prompt_{}, decode_{};
    uint64_t sample_ = 0;

  public:
    void next_sample() { ++sample_; }
    void observe(bool prompt, int layer, int rows, const int* ids, const float* weights) {
        auto& l = (prompt ? prompt_ : decode_).at(layer);
        for (int t = 0; t < rows; t++) {
            double sum = 0.;
            for (int j = 0; j < Top; j++) {
                int i = t * Top + j;
                int id = ids[i];
                float w = weights[i];
                if (id < 0 || id >= Experts || !(w >= 0 && w <= 1)) throw std::runtime_error("invalid route");
                auto& e = l.expert[id];
                e.count++;
                e.weight += w;
                sum += w;
                if (e.last != sample_) {
                    e.last = sample_;
                    ++e.samples;
                }
            }
            if (std::abs(sum - 1) > 1e-4) throw std::runtime_error("router weights do not sum to 1");
        }
        l.rows += rows;
    }
    void write(std::ostream& out) const {
        out << "phase,layer,expert,tokens,hits,weight_sum,samples_hit,total_samples\n" << std::setprecision(14);
        for (bool prompt : {true, false}) {
            auto& p = prompt ? prompt_ : decode_;
            for (int i = 0; i < Layers; i++) {
                auto& l = p[i];
                if (l.rows != p[0].rows) throw std::runtime_error("inconsistent layer coverage");
                for (int id = 0; id < Experts; id++) {
                    auto& e = l.expert[id];
                    out << (prompt ? "prefill" : "decode") << ',' << i << ',' << id << ',' << l.rows << ',' << e.count
                        << ',' << e.weight << ',' << e.samples << ',' << sample_ << '\n';
                }
            }
        }
    }
};
} // namespace mm2
