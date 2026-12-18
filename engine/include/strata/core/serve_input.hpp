#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <string_view>
#include <utility>

namespace strata::serve {
// stdin on its own thread: STOP is seen while a request runs
class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = state_->stop;
    // Serialized GEN clients may send a trailing STOP after observing EOS.
    // Reset on the input thread, in wire order. Clearing in the consumer
    // could either keep that stale STOP or lose one just after the new GEN.
    void start(bool reset_on_gen = false, bool reset_on_bgen = false) {
        std::thread([state = state_, reset_on_gen, reset_on_bgen] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    state->stop.store(true);
                    continue;
                }
                if ((reset_on_gen && line.compare(0, 4, "GEN ") == 0) ||
                    (reset_on_bgen && line.compare(0, 5, "BGEN ") == 0)) state->stop.store(false);
                const bool quit = line == "QUIT";
                std::lock_guard<std::mutex> lk(state->mutex);
                state->lines.push_back(std::move(line));
                state->ready.notify_one();
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(state->mutex);
            state->eof = true;
            state->ready.notify_all();
        }).detach();
    }
    // Continuous decode runs another round when there is no new admission.
    bool try_next(std::string& out, std::string_view prefix = {}) {
        std::lock_guard<std::mutex> lk(state_->mutex);
        if (state_->lines.empty()) {
            if (!prefix.empty() || !state_->eof) return false;
            out = "QUIT";
            return true;
        }
        if (state_->lines.front().compare(0, prefix.size(), prefix) != 0) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
    bool next(std::string& out) {   // false at EOF with nothing left
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

} // namespace strata::serve
