// Exercise the real Strata snapshot container, LRU, file hashes and line
// protocol with host KV layers. No model, CUDA hardware or downloads.
#include "sessions.hpp"
#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include "temp_dir.hpp"

namespace {
using namespace mm2;

void test(const std::filesystem::path& dir, Kv mode) {
    constexpr int Stride = 48;
    Sessions::Planes planes;
    const size_t words = kv_words(Stride, mode);
    std::vector<half> storage(words*Layers);
    for (int i = 0; i < Layers; ++i) planes[i].host = storage.data()+i*words;
    std::vector<strata::core::SessionModelFile> files{{"model", (dir/"model").string()}};
    SessionConfig cfg;
    cfg.budget = 20ull << 20;
    cfg.slots = 2;
    cfg.files = true;
    size_t free = 8ull << 30;
    auto available = [&]{ return free; };
    Sessions sessions(cfg, Stride, mode, planes, available, files, "arith1");
    History live;
    auto select = [&](std::initializer_list<int> prompt) { sessions.select(prompt, live); };
    auto fill = [&](std::initializer_list<int> ids, int value) {
        live.ids = ids;
        live.prompt_length = 3;
        live.prompt_scores.assign(Vocab, float(value));
        std::memset(static_cast<void*>(storage.data()), value, storage.size()*2);
    };
    auto verify = [&](std::initializer_list<int> ids, int value) {
        assert(live.ids == std::vector<int>(ids));
        assert(live.prompt_length == 3 && live.prompt_scores == std::vector<float>(Vocab, float(value)));
        std::vector<unsigned char> compact(kv_words(int(ids.size()),mode)*2);
        for (auto& l : planes) {
            copy_kv_rows(mode, compact.data(), int(ids.size()), 0, l.host, Stride, 0, int(ids.size()),
                         cudaMemcpyHostToHost, nullptr);
            for (auto c : compact) assert(c == value);
        }
    };
    std::string path = (dir/"first session.bin").string();
    auto command = [&](const std::string& cmd, const char* response) {
        std::ostringstream text;
        assert(sessions.command(cmd+path, live, text));
        assert(text.str().find(response) != std::string::npos);
    };
    command("SAVE ", "SERR invalid");
    fill({1,2,3,4,5}, 7);
    command("SAVE ", "SAVED 5 ");
    assert(std::filesystem::is_regular_file(path));
#ifndef _WIN32
    assert((std::filesystem::status(path).permissions() & std::filesystem::perms::all) ==
           (std::filesystem::perms::owner_read | std::filesystem::perms::owner_write));
#endif
    select({1,6,7});
    fill({1,6,7,8}, 9);
    select({1,2,3,9}); // resume only the matching prefix of a sibling turn
    verify({1,2,3,4,5}, 7);
    select({1,6,7});
    verify({1,6,7,8}, 9);
    free = 0;
    command("RESTORE ", "SERR memory");
    command("SAVE ", "SERR memory");
    verify({1,6,7,8}, 9);
    free = 8ull << 30;
    command("RESTORE ", "RESTORED 5 ");
    verify({1,2,3,4,5}, 7);
    fill({1,8,9}, 13);
    Sessions different(cfg, Stride, mode, planes, available, files, "arith2");
    std::ostringstream reply;
    assert(different.command("RESTORE "+path, live, reply));
    assert(reply.str().find("SERR invalid") != std::string::npos);
    verify({1,8,9}, 13);
    {
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(-7, std::ios::end);
        file.put(126);
        assert(file);
    }
    command("RESTORE ", "SERR invalid");
    verify({1,8,9}, 13);
}
} // namespace

int main() {
    mm2::TempDir tmp;
    const auto dir = tmp.dir.string();
    std::ofstream(std::filesystem::path(dir)/"model") << "test model identity";
    for (auto mode : {Kv::F16, Kv::Q4, Kv::Q8, Kv::K8V4}) test(dir, mode);
}
