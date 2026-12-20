#pragma once
#include <cstdlib>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

namespace mm2 {
// Reserve a fresh directory beside the destination for atomic profile replacement.
class TempDir {
  public:
    std::filesystem::path dir;
    explicit TempDir(const std::filesystem::path& parent = std::filesystem::temp_directory_path()) {
#ifdef _WIN32
        std::random_device random;
        for (int i = 0; i < 32; ++i) {
            dir = parent / (".strata-m2-" + std::to_string(random()) + "-" + std::to_string(random()));
            if (std::filesystem::create_directory(dir)) return;
        }
#else
        auto pattern = (parent / ".strata-m2-XXXXXX").string();
        if (mkdtemp(pattern.data())) {
            dir = pattern;
            return;
        }
#endif
        throw std::runtime_error("cannot create MiniMax temporary directory");
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};
} // namespace mm2
