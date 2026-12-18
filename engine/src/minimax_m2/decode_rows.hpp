#pragma once
#include <array>

namespace mm2 {
// One row per live conversation. Each slot owns a complete KV plane in
// every layer. The dense and expert work can be shared across all rows.
struct DecodeRows {
    static constexpr int MaxSlots = 8;
    int size = 0;
    std::array<int, MaxSlots> slot{}, position{}, token{};

    void add(int id, int pos, int pending) {
        slot[size] = id;
        position[size] = pos;
        token[size++] = pending;
    }
};
} // namespace mm2
