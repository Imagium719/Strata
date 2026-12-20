#include "profile.hpp"
#include "strata/core/expert_cache.hpp"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include "temp_dir.hpp"

int main() {
    using namespace mm2;
    namespace fs = std::filesystem;
    namespace core = strata::core;
    mm2::TempDir tmp;
    const auto temp = tmp.dir.string();
    const auto model = fs::path(temp)/"model";
    std::ofstream(model) << "original";
    const std::string name = std::string(temp)+"/learned.bin";
    ExpertProfile::Order initial;
    for (int i = 0; i < Layers; ++i)
        for (int e = 0; e < Top; ++e) initial.emplace_back(i, e);
    auto priority = initial;
    ExpertProfile p;
    p.output = name;
    p.minutes = 0;
    p.open(Top, {{"model", model.string()}}, priority);
    assert(priority == initial && !p.due(true));
    int ids[Top] = {7, 6, 5, 4, 0, 1, 2, 3};
    p.observe(0, ids, 1);
    p.observe(4, ids, 1);
    p.observe(4, ids, 1);
    assert(!p.due(false) && p.due(true));
    std::vector<uint8_t> resident(Layers*Top);
    resident[2] = 1;
    p.save(resident);
    assert(!p.due(true));
    assert(std::filesystem::is_regular_file(name));
#ifndef _WIN32
    assert((std::filesystem::status(name).permissions() & std::filesystem::perms::all) ==
           (std::filesystem::perms::owner_read | std::filesystem::perms::owner_write));
#endif

    // Standard readers and the next MiniMax start agree on all slots.
    ExpertProfile::Order from_disk;
    int64_t slots = -1;
    std::string error;
    assert(core::read_expert_profile(name, Layers, Top, from_disk, slots, error));
    assert(from_disk[0] == initial[2] && from_disk[1] == initial[4*Top]);
    ExpertProfile next;
    next.output = name;
    next.open(Top, {{"model", model.string()}}, priority);
    assert(priority == from_disk && next.collecting());
    next.observe(0, ids, 1);
    next.save(resident);

    // Same shape, different model, and a non-profile target: no overwrite.
    std::ofstream(model) << "different";
    for (const auto& target : {name, model.string()}) {
        auto bytes = fs::file_size(target);
        ExpertProfile other;
        other.output = target;
        auto order = initial;
        other.open(Top, {{"model", model.string()}}, order);
        assert(order == initial && !other.collecting() && fs::file_size(target) == bytes);
    }
    ExpertProfile read;
    read.input = std::string(temp)+"/partial.bin";
    assert(core::write_expert_profile(read.input, Layers, Top, {{5,1}}, error));
    auto order = initial;
    read.open(Top, {{"model", model.string()}}, order);
    assert(order.size() == initial.size() && order.front() == initial[5*Top+1] && order[1] == initial[0]);
    assert(core::write_expert_profile(read.input, Layers, Top, {{5,1},{5,1}}, error));
    try { read.open(Top, {{"model", model.string()}}, order); assert(false); }
    catch (const std::invalid_argument&) {}
    std::cout << "Saved, restored and validated STRP expert profiles\n";
}
