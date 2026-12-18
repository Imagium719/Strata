// Standalone GPU test. Uses synthetic byte labels instead of model files.
#include "residency.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using namespace mm2;
using Byte = unsigned char;
constexpr int First = Layers - 5;
const std::vector<Residency::Plan> plans = {{8, 351}, {23, 351}, {128, 737, 208}, {0, 512}, {224, 512, 224}};

void check(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}
void gpu(cudaError_t e) { check(e == cudaSuccess, cudaGetErrorString(e)); }

std::vector<Byte> label(int i, int id) {
    std::vector<Byte> v(plans.at(i).bytes);
    for (size_t j = 0; j < v.size(); ++j)
        v[j] = Byte(id + i * 73 + j * 17);
    return v;
}

void verify(const Residency& r) {
    std::set<const Byte*> seen;
    for (int i = 0; i < int(plans.size()); ++i) {
        const auto& map = r.at(First + i);
        int slots = 0;
        for (int id = 0; id < Experts; ++id) {
            auto d = map.device[id], h = map.host[id];
            if (id >= plans[i].count) {
                check(!d && !h, "padded expert has storage");
                continue;
            }
            check(bool(d) != bool(h), "expected exactly one owner");
            check(seen.insert(d ? d : h).second, "two experts share storage");
            auto expected = label(i, id);
            if (d) {
                ++slots;
                std::vector<Byte> got(expected.size());
                gpu(cudaMemcpy(got.data(), d, got.size(), cudaMemcpyDeviceToHost));
                check(got == expected, "wrong VRAM contents");
            } else {
                check(std::equal(expected.begin(), expected.end(), h), "wrong RAM contents");
            }
        }
        check(slots == plans[i].resident, "layer capacity changed");
    }
}
} // namespace

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    cudaStream_t s;
    gpu(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<Byte*> pinned(plans.size());
    Residency r;
    r.open(First, plans, false);
    for (int i = 0; i < int(plans.size()); ++i) {
        auto p = plans[i];
        if (p.resident < p.count) gpu(cudaMallocHost(&pinned[i], p.bytes * (p.count - p.resident)));
        r.bind_host(First + i, pinned[i]);
        for (int id = 0; id < p.count; ++id) {
            auto bytes = label(i, id);
            if (auto d = r.loading_device(First + i, id))
                gpu(cudaMemcpy(d, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
            else
                std::copy(bytes.begin(), bytes.end(), r.loading_host(First + i, id));
        }
    }

    verify(r);
    check(!r.loan_cost(0) && !r.loan_cost(size_t(-1)), "invalid prefill loan");
    for (size_t need : {1u, 777u, 131072u}) {
        const auto cost = r.loan_cost(need);
        check(cost >= need + 512, "loan lacks boundary guard");
        auto* work = r.lend(need);
        check(work && !r.loan_cost(1) && !r.full(Layers-1) && r.parked_bytes() == cost, "loan not active");
        check(!r.loading_device(Layers-1, 223) && r.loading_host(Layers-1, 223), "missing backup");
        gpu(cudaMemset(work, 0xff, need));
        gpu(cudaStreamSynchronize(nullptr));
        r.reclaim();
        check(!r.parked_bytes() && r.full(Layers-1), "loan not returned");
        verify(r);
    }

    // A single repeated miss among seven high-frequency resident experts.
    auto feed = [&](int i, int hot, int count) {
        std::vector<int> ids;
        for (int n = 0; n < count; ++n) {
            for (int j = 1; j < Top; ++j) ids.push_back(j);
            ids.push_back(hot);
        }
        return r.observe(First + i, ids.data(), count, s);
    };
    verify(r);
    check(!feed(0, 255, 128) && r.at(First).host[255], "static placement changed");
    r.set_adaptive(true);
    check(!feed(0, 255, 31), "swapped before the observation window");
    check(feed(0, 255, 1) == 1 && r.at(First).device[255] && r.at(First).host[0], "promotion failed");
    check(feed(1, 251, 128) == 1 && r.at(First + 1).device[251], "shared spare was not recycled");
    check(feed(2, 200, 128) == 1 && r.at(First + 2).device[200], "other blob size failed");
    check(!feed(3, 255, 64) && !feed(4, 223, 64), "an endpoint without a swap partner changed");
    bool rejected = false;
    try {
        feed(2, 208, 1);
    } catch (const std::out_of_range&) {
        rejected = true;
    }
    check(rejected, "accepted a padded expert");
    verify(r);
    check(feed(0, 0, 256) == 1 && r.at(First).device[0], "cooled expert stayed resident");
    check(!feed(0, 0, 128), "stable routing caused churn");
    r.set_adaptive(false);
    check(!feed(0, 255, 256) && r.at(First).host[255], "disabled adaptation changed mapping");
    verify(r);
    // The optional Strata decode-window policy pairs several independent
    // misses, discounts old observations and never admits the same slot twice.
    r.set_adaptive(true);
    std::vector<Residency::Candidate> moves;
    std::array<int, Top> step{240, 241, 1, 2, 3, 4, 5, 6};
    r.count_window(First, step.data(), 1);
    r.rank_window(First, 1.f, 1.5f, moves);
    check(moves.empty(), "one miss should not qualify");
    r.count_window(First, step.data(), 1);
    r.rank_window(First, 0.f, 1.5f, moves);
    check(moves.size() == 2 && moves[0].cold != moves[1].cold, "expected two independent swaps");
    AdaptCopies copies;
    for (auto& swap : moves) swap.owner->apply(swap, s, &copies);
    if (devices > 1) {
        // A window spanning cards rejoins on the final stage's stream.
        cudaStream_t last;
        gpu(cudaSetDevice(1));
        gpu(cudaStreamCreateWithFlags(&last, cudaStreamNonBlocking));
        gpu(cudaSetDevice(0));
        copies.join(last);
        gpu(cudaSetDevice(1));
        gpu(cudaStreamSynchronize(last));
        gpu(cudaStreamDestroy(last));
        gpu(cudaSetDevice(0));
    } else {
        copies.join(s);
        gpu(cudaStreamSynchronize(s));
    }
    check(r.at(First).device[240] && r.at(First).device[241], "wrong promoted experts");
    verify(r);
    moves.clear();
    r.rank_window(First, 1.f, 1.5f, moves);
    check(moves.empty(), "decay zero retained counts");
    {
        Residency upper;
        upper.open(0, {{4, 128, 16, 32, 48}}, true);
        Byte* base;
        gpu(cudaMallocHost(&base, 12*128));
        upper.bind_host(0, base);
        std::vector<int> ids(32*Top);
        for (int i = 0; i < 32; ++i) {
            for (int j = 0; j < Top-1; ++j) ids[i*Top+j] = j;
            ids[i*Top+Top-1] = 47;
        }
        check(upper.observe(0, ids.data(), 32, s) == 1 && upper.at(0).device[15],
              "high group did not translate the global router index");
        check(upper.at(0).host[0] != nullptr, "low-group entries counted as high-group hits");
        gpu(cudaFreeHost(base));
    }
    {
        Residency guarded;
        guarded.open(0, {{1, 128, 16, 32, 48, {4}}}, true, true);
        Byte* base;
        gpu(cudaMallocHost(&base, 15*128));
        guarded.bind_host(0, base);
        std::vector<Byte> bytes(128, 17);
        gpu(cudaMemcpy(guarded.loading_device(0, 4), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        std::fill_n(guarded.loading_host(0, 15), 128, Byte{45});
        std::vector<int> ids(8*Top);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < Top-1; ++j) ids[i*Top+j] = j;
            ids[i*Top+Top-1] = i == 7 ? 7 : 47;
        }
        check(!guarded.observe(0, ids.data(), 8, s), "RP prior failed to protect the original member");
        check(!guarded.observe(0, ids.data(), 1, s), "RP admission too early");
        for (int i = 0; i < 8; ++i) ids[i*Top+Top-1] = 7;
        check(guarded.observe(0, ids.data(), 7, s) == 1 && guarded.at(0).device[15],
              "RP policy failed to promote on the scheduled boundary");
        check(guarded.at(0).host[4][0] == 17, "RP eviction lost the previous weights");
        Byte got;
        gpu(cudaMemcpy(&got, guarded.at(0).device[15], 1, cudaMemcpyDeviceToHost));
        check(got == 45, "RP promotion loaded wrong weights");
        gpu(cudaFreeHost(base));
    }
    {
        Residency warm;
        warm.open(0, {{4, 64, 16, 0, 16, {9, 5, 3, 15}}}, true);
        Byte* base;
        gpu(cudaMallocHost(&base, 12*64));
        warm.bind_host(0, base);
        const auto& map = warm.at(0);
        check(map.device[9] && !map.host[9] && map.device[15] && map.device[5] && map.device[3], "warm slot missing");
        check(map.host[0] == base && map.host[14] == base+11*64 && !map.device[14], "warm complement failed");
        gpu(cudaFreeHost(base));
        bool bad = false;
        try {
            Residency invalid;
            invalid.open(0, {{2, 64, 16, 0, 16, {4, 4}}}, true);
        } catch (const std::invalid_argument&) {
            bad = true;
        }
        check(bad, "accepted an expert twice");
    }
    gpu(cudaStreamDestroy(s));
    for (auto p : pinned)
        if (p) gpu(cudaFreeHost(p));
    std::puts("M2 residency: static, promotion, complement recycling, decay, freeze and byte checks passed.");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
