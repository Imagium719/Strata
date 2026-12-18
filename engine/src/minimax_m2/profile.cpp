#include "profile.hpp"
#include "strata/core/expert_cache.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace mm2 {
namespace {
namespace fs = std::filesystem;
namespace core = strata::core;

// Standard STRP readers consume the ranked pairs. A trailer lets this adapter
// distinguish models with the same layer/expert count but different ID maps.
constexpr uint64_t Tag = 0x31465045324d4d53ULL;
using Stamp = std::array<uint64_t, 2>;

bool matches(const fs::path& path, uint64_t model) {
    if (!fs::is_regular_file(path) || fs::is_symlink(path)) return false;
    Stamp id{};
    std::ifstream f(path, std::ios::binary);
    return f.seekg(-std::streamoff(sizeof(id)), std::ios::end).read(
               reinterpret_cast<char*>(id.data()), sizeof(id)) && id == Stamp{Tag, model};
}

struct Temp {
    fs::path dir;
    explicit Temp(const fs::path& target) {
        auto pattern = (target.parent_path()/".strata-profile-XXXXXX").string();
        if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot create private expert profile directory");
        dir = pattern;
    }
    ~Temp() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};
} // namespace

void ExpertProfile::open(int count, const std::vector<core::SessionModelFile>& files, Order& priority) {
    if (count < Top || count > Experts || priority.size() != size_t(Layers*count))
        throw std::invalid_argument("expert profile needs the model's full initial order");
    count_ = count;
    std::string error, load = input;
    if (!output.empty()) {
        if (!core::session_model_fingerprint(files, model_, error)) throw std::runtime_error(error);
        if (fs::exists(output) || fs::is_symlink(output)) {
            if (!matches(output, model_)) {
                std::cerr << "Incompatible learned expert profile. Keeping the original file and placement.\n";
                output.clear();
            } else load = output;
        }
        if (!output.empty()) heat_.resize(Layers*count);
    }
    if (!load.empty()) {
        Order learned;
        int64_t slots;
        if (!core::read_expert_profile(load, Layers, count, learned, slots, error)) throw std::runtime_error(error);
        std::vector<uint8_t> used(Layers*count);
        for (auto [l,e] : learned) {
            if (used[l*count+e]++) throw std::invalid_argument("duplicate expert in STRP profile");
        }
        for (auto [l,e] : priority)
            if (!used[l*count+e]) learned.emplace_back(l,e);
        priority.swap(learned);
        std::cerr << "Loaded STRP expert placement from " << load << "\n";
    }
    prior_ = priority;
    last_ = Clock::now();
}

bool ExpertProfile::due(bool closing) const {
    return collecting() && seen_[0] != saved_ && (closing ||
            (minutes > 0 && Clock::now()-last_ >= std::chrono::duration<double>(60*minutes)));
}

void ExpertProfile::save(const std::vector<uint8_t>& resident) {
    last_ = Clock::now();
    auto ranking = core::rank_learned_profile(Layers, count_, resident, heat_, prior_);
    std::string error;
    Temp temp(output);
    const auto path = temp.dir/"profile";
    if (!core::write_expert_profile(path.string(), Layers, count_, ranking, error))
        throw std::runtime_error(error);
    const Stamp id{Tag, model_};
    std::ofstream file(path, std::ios::app | std::ios::binary);
    file.write(reinterpret_cast<const char*>(id.data()), sizeof(id));
    file.close();
    if (!file) throw std::runtime_error("cannot finish writing expert profile");
    fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write);
    if (fs::exists(output) && !matches(output, model_))
        throw std::runtime_error("expert profile belongs to a different model");
    fs::rename(path, output);
    saved_ = seen_[0];
    std::cerr << "Saved STRP expert placement after " << saved_ << " tokens\n";
}
} // namespace mm2
