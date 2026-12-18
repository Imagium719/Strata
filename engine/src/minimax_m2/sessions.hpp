#pragma once
#include "kv_storage.hpp"
#include "strata/core/conversation_file.hpp"
#include <array>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

namespace mm2 {

struct History {
    // ids is exactly the prefix for which all layers have valid KV.
    std::vector<int> ids;
    std::vector<float> prompt_scores;
    int prompt_length = 0;
    int common(const std::vector<int>& prompt) const {
        return int(std::mismatch(ids.begin(), ids.end(), prompt.begin(), prompt.end()).first - ids.begin());
    }
};

struct SessionConfig {
    size_t budget = 0, slots = 4, min_free = 2560ull << 20;
    int min_tokens = 0, rewind = 0;
    bool files = false;
    bool enabled() const { return files || (slots && budget); }
};

class Sessions {
  public:
    using Planes = std::array<KvStorage, Layers>;
    Sessions(SessionConfig config, int stride, Kv mode, Planes planes, std::function<size_t()> available,
             const std::vector<strata::core::SessionModelFile>& files, const std::string& arithmetic);
    void select(const std::vector<int>& prompt, History& live);
    // SAVE/RESTORE are serialized by the existing server FIFO. They never
    // interpret filenames supplied in the prompt.
    bool command(const std::string& line, History& live, std::ostream& reply);

  private:
    using Snapshot = strata::core::SavedConversation;
    using Identity = strata::core::SessionFileIdentity;
    using Geometry = std::array<int64_t, 18>;
    SessionConfig config_;
    int stride_;
    Kv mode_;
    Planes planes_;
    std::function<size_t()> available_;
    strata::core::ConversationCache cache_;
    Geometry geometry_;
    Identity identity_;
    std::vector<unsigned char> buffer_;

    size_t estimate(size_t tokens) const;
    bool admit(size_t bytes) const;
    bool validate(const Snapshot& image) const;
    void transfer(Snapshot& image, bool save);
    Snapshot capture(const History& live);
    void activate(Snapshot& image, History& live);
    void park(const History& live);
};
} // namespace mm2
