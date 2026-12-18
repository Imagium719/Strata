#include "file_tier.hpp"
#include "residency.hpp"
#include "strata/core/expert_source.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("MiniMax file tier test failed");
}

int main() {
    using namespace mm2;
    // Nonadjacent role ranges and different blob sizes in a real sparse mapping.
    auto file = std::tmpfile();
    check(file);
    const std::string path = "/proc/self/fd/" + std::to_string(fileno(file));
    std::vector<uint8_t> data(5*4096);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (i*93 + i/115) % 255;
    check(std::fwrite(data.data(), 1, data.size(), file) == data.size() && std::fflush(file) == 0);
    {
        FileTier tier(3, 5);
        tier.add(3, 1, {5, 412, 9872}, {128, 128, 256});
        tier.add(3, 200, {10122, 341, 789}, {32, 32, 32});
        tier.add(4, 1, {214, 412, 967}, {64, 64, 64});
        check(tier.total_bytes() == 800 && tier.staging_bytes() == 608);
        int routes[] = {1, 200, 2, 3, 4, 5, 6, 200};
        // The last ID is the zero-weight duplicate left by expert pruning.
        float gates[] = {.05f, .15f, .40f, .15f, .10f, .10f, .05f, 0.f};
        std::bitset<Experts> omitted;
        check(!tier.turbo(3, routes, gates, 1.f, omitted) && omitted.none());
        check(tier.turbo(3, routes, gates, .90f, omitted));
        check(omitted.count() == 1 && omitted[1] && !gates[0] && !gates[7]);
        check(std::abs(gates[1] - .15f/.95f) < 1.e-6f);
        check(tier.turbo(3, routes, gates, .75f, omitted));
        check(omitted.count() == 2 && omitted[200] && !gates[1]);
        check(std::abs(gates[2] - .5f) < 1.e-6f);
        tier.open(path);
        check(!tier.staging(3, 2) && tier.staging(4, 1) == tier.staging(3, 1));
        float* router = nullptr;
        check(cudaMalloc(&router, size_t(Experts)*Hidden*sizeof(float)) == cudaSuccess);
        check(cudaMemset(router, 0, size_t(Experts)*Hidden*sizeof(float)) == cudaSuccess);
        tier.predict(8, {router, router});
        tier.stage_input(router, 1, nullptr);
        check(cudaDeviceSynchronize() == cudaSuccess);
        const int ids[Top*2] = {1,2,3,4,5,6,7,8, 200,5,1,21,43,7,53,9};
        auto reads = tier.load(3, ids, 2);
        check(reads.bytes == 608 && reads.blobs == 2);
        std::bitset<Experts> omit;
        omit.set(200);
        check(tier.load(3, ids, 2, omit).bytes == 512);
        auto equal = [&](const uint8_t* p, int at, int n) {
            return std::equal(p, p+n, data.data()+at);
        };
        auto a = tier.staging(3, 1), b = tier.staging(3, 200);
        check(equal(a, 5, 128) && equal(a+128, 412, 128) && equal(a+256, 9872, 256));
        check(equal(b, 10122, 32) && equal(b+32, 341, 32) && equal(b+64, 789, 32));
        check(tier.load(4, ids, 1).bytes == 192 && equal(a, 214, 64));
        check(tier.load(3, ids, 1).blobs == 1 && equal(a, 5, 128));

        // None of the staging addresses may enter the adaptive swap ring.
        std::vector<uint8_t*> stage(8, a);
        stage[0] = nullptr;
        Residency bank;
        bank.open(3, {{1, 512, 8}}, true);
        bank.bind_host(3, nullptr, stage);
        std::vector<int> all(Top*64);
        for (size_t i = 0; i < all.size(); ++i) all[i] = i%7+1;
        check(bank.observe(3, all.data(), 64, nullptr) == 0 && bank.at(3).host[1] == a);
        check(cudaFree(router) == cudaSuccess);
    }
    std::string err;
    strata::core::FileExpertSource source;
    strata::core::FileExpertSource::RoleRow bad{{{0, 16}, {10, 1}, {data.size()-2, 3}}};
    check(!source.open_sparse_gguf(path, {bad}, err));
    // A split GGUF can put the gate and down projections in different shards.
    auto sibling = std::tmpfile();
    check(sibling);
    const auto name = std::to_string(fileno(sibling));
    std::reverse(data.begin(), data.end());
    check(std::fwrite(data.data(), 1, data.size(), sibling) == data.size() && !std::fflush(sibling));
    {
        FileTier tier(3, 5);
        tier.add(3, 1, {5, 412, 9872}, {128, 128, 256}, {name, "", name});
        tier.open(path);
        const int ids[Top] = {1,2,3,4,5,6,7,8};
        check(tier.load(3, ids, 1).blobs == 1);
        auto a = tier.staging(3, 1);
        check(std::equal(a, a+128, data.data()+5));
        check(std::equal(a+128, a+256, data.rbegin()+412));
        check(std::equal(a+256, a+512, data.data()+9872));
    }
    bad[2] = {0, 100};
    check(!source.open_sparse_gguf(path, {bad}, err, {name}));
    check(!source.open_sparse_gguf(path, {bad}, err, {name, "../fd/"+name, ""}));
    std::fclose(sibling);
    std::fclose(file);
    std::cout << "Sparse role reads, staging reuse, prefetch and promotion guards passed\n";
}
