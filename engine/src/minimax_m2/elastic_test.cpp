// Cross-segment slots, swaps and partial VMM failures, without model files.
#include "residency.hpp"
#include "strata/core/expert_cache_refuse.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main() {
    using namespace mm2;
    namespace ec = strata::core::ec_test;
    constexpr int First = 11;
    const std::vector<Residency::Plan> plan{{12, 571093, 18}, {11, 841789, 11}};
    auto gpu = [](cudaError_t result) { assert(result == cudaSuccess); };
    auto fill = [](int layer, int id, size_t size) {
        std::vector<unsigned char> data(size);
        for (size_t i = 0; i < size; ++i) data[i] = (i*79 + i/67 + id*3 + layer*47) & 255;
        return data;
    };
    Residency bank;
    bank.segment(2 << 20);
    bank.open(First, plan, true);
    if (!bank.segmented()) return 77;
    unsigned char* host = nullptr;
    gpu(cudaMallocHost(&host, (plan[0].count-plan[0].resident)*plan[0].bytes));
    bank.bind_host(First, host);
    bank.bind_host(First+1, nullptr);
    auto verify = [&](bool writing = false) {
        int live = 0;
        for (int l = 0; l < 2; ++l) {
            const auto& map = bank.at(l+First);
            bool full = true;
            for (int id = 0; id < plan[l].count; ++id) {
                auto expected = fill(l, id, plan[l].bytes);
                const auto* d = map.device[id];
                const auto* h = map.host[id];
                assert(bool(d) != bool(h));
                if (d) ++live;
                else full = false;
                if (writing) {
                    if (d) gpu(cudaMemcpy(bank.loading_device(l+First,id), expected.data(), expected.size(),
                                          cudaMemcpyHostToDevice));
                    else std::memcpy(bank.loading_host(l+First,id), expected.data(), expected.size());
                } else if (d) {
                    std::vector<unsigned char> actual(expected.size());
                    gpu(cudaMemcpy(actual.data(), d, actual.size(), cudaMemcpyDeviceToHost));
                    assert(actual == expected);
                } else assert(!std::memcmp(h, expected.data(), expected.size()));
            }
            assert(bank.full(l+First) == full);
        }
        assert(bank.slots() == live);
    };
    verify(true);
    auto promote = [&](int id) {
        std::vector<int> ids(Top*64);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = i%Top ? i%Top : id;
        return bank.observe(First, ids.data(), 64, nullptr);
    };
    assert(promote(12) == 1);
    verify();
    const auto bytes = bank.mapped();
    // Driver refusal before and after a successful unmap.
    for (bool after : {false, true}) {
        static const char* fail;
        fail = after ? "release" : "unmap";
        ec::refuse_segment_call = [](const char* call, int64_t) { return !std::strcmp(call, fail); };
        try { bank.release_segment(); assert(false); } catch (const std::runtime_error&) {}
        ec::refuse_segment_call = nullptr;
        assert((bank.mapped() < bytes) == after);
        verify();
        if (after) bank.restore_segment();
        verify();
    }
    const auto old = bank.at(First+1).device;
    while (bank.mapped()) {
        const auto parked = bank.parked_bytes(), cost = bank.shrink_cost();
        bank.release_segment();
        assert(bank.full_bytes() == bytes);
        assert(bank.parked_bytes() == parked+cost);
        if (bank.slots() && bank.slots() < 12) promote(16);
        verify();
    }
    assert(!bank.slots() && !bank.full(First+1) && bank.parked_bytes());
    assert(promote(17) == 0);
    while (bank.grow_cost()) {
        auto next = bank.mapped()+bank.grow_cost();
        bank.restore_segment();
        assert(bank.mapped() == next);
        verify();
    }
    assert(bank.full(First+1) && !bank.parked_bytes() && bank.mapped() == bytes);
    assert(old == bank.at(First+1).device);
    gpu(cudaFreeHost(host));
    std::cout << "All parked bytes, slot mappings and restored addresses match\n";
}
