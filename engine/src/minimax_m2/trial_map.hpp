#pragma once
// Internal compression experiments only. Load selected rows from local tensor banks,
// avoiding a full copy of every development candidate to SSD. Never used by default.
#include <algorithm>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm2 {
class TrialMap {
  public:
    struct Entry {
        std::string path;
        uint64_t base, row;
        std::vector<unsigned> ids;
        unsigned block = 0;
        std::vector<float> scale;

        // Mirror the offline packer's optional down-projection gain. IQ1_M
        // distributes the 16 bits of its multiplier over four scale words.
        void rescale(char* dst, size_t index) const {
            const float gain = scale[index];
            for (uint64_t b = 0; b < row; b += block) {
                uint16_t words[4], h = 0;
                if (block == 56) {
                    std::memcpy(words, dst + b + 48, sizeof words);
                    for (int k = 0; k < 4; ++k) h |= (words[k] >> 12) << (4 * k);
                } else {
                    std::memcpy(&h, dst + b, sizeof h);
                }
                __half_raw a{h};
                __half_raw v = __float2half(__half2float(__half(a)) * gain);
                if (block == 56) {
                    for (int k = 0; k < 4; ++k)
                        words[k] = (words[k] & 4095) | (((v.x >> (4 * k)) & 15) << 12);
                    std::memcpy(dst + b + 48, words, sizeof words);
                } else {
                    std::memcpy(dst + b, &v.x, sizeof v.x);
                }
            }
        }
        bool read(size_t offset, void* buffer, size_t bytes) const {
            std::ifstream src(path, std::ios::binary);
            if (!src) return false;
            auto* dst = static_cast<char*>(buffer);
            if (ids.empty()) {
                src.seekg(base + offset);
                return bool(src.read(dst, bytes));
            }
            if (offset % row || bytes % row || offset / row + bytes / row > ids.size()) return false;
            auto it = ids.begin() + offset / row, end = it + bytes / row;
            while (it != end) {
                auto next = it + 1;
                while (next != end && *next == *(next - 1) + 1) ++next;
                auto n = (next - it) * row;
                src.seekg(base + *it * row);
                if (!src.read(dst, n)) return false;
                if (block) {
                    for (auto j = it; j != next; ++j)
                        rescale(dst + (j - it) * row, j - ids.begin());
                }
                dst += n;
                it = next;
            }
            return true;
        }
    };

    void open(const std::string& path, size_t expected) {
        std::ifstream in(path);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream s(line);
            std::string name;
            Entry e;
            size_t n;
            if (!(s >> name >> std::quoted(e.path) >> e.base >> e.row >> n) || !e.row || n > 256)
                throw std::runtime_error("invalid trial tensor entry");
            e.ids.resize(n);
            for (unsigned& id : e.ids)
                if (!(s >> id) || id >= 256) throw std::runtime_error("invalid trial tensor index");
            std::string op;
            if (s >> op) {
                if (op != "rescale" || !n || name.find(".ffn_down_") == std::string::npos ||
                    !(s >> e.block) || (e.block != 50 && e.block != 56 && e.block != 66 && e.block != 74 &&
                                        e.block != 82 && e.block != 98) || e.row % e.block)
                    throw std::runtime_error("invalid trial rescale");
                e.scale.resize(n);
                for (float& x : e.scale)
                    if (!(s >> x) || !(x >= .5f && x <= 2.f)) throw std::runtime_error("invalid trial gain");
                if (s >> op) throw std::runtime_error("trailing trial gain");
            }
            if (!by_name_.emplace(name, std::move(e)).second) throw std::runtime_error("duplicate trial tensor");
        }
        if (by_name_.size() != expected) throw std::runtime_error("incomplete trial map");
    }

    const Entry* tensor(const std::string& name, size_t bytes) const {
        if (by_name_.empty()) return nullptr;
        const auto& e = by_name_.at(name);
        size_t n = std::max(size_t(1), e.ids.size());
        if (bytes % n || bytes/n != e.row) throw std::runtime_error("incompatible trial tensor " + name);
        return &e;
    }

  private:
    std::map<std::string, Entry> by_name_;
};
} // namespace mm2
