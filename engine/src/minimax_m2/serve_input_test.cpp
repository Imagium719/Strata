// A consumer may be busy in CUDA while the pipe reader observes STOP.
#include "strata/core/serve_input.hpp"
#include <sstream>
#include <vector>

static bool check(const std::string& commands, bool cancelled) {
    std::istringstream pipe(commands);
    auto original = std::cin.rdbuf(pipe.rdbuf());
    strata::serve::LineInput input;
    input.start(/*reset_on_gen=*/true);
    std::vector<std::string> received;
    std::string line;
    while (input.next(line)) received.push_back(line);
    std::cin.rdbuf(original);
    return received == std::vector<std::string>{"GEN 1 4", "GEN 1 5", "QUIT"} &&
           input.stop.load() == cancelled;
}

int main() {
    // The first STOP follows EOS. Only the one after GEN 1 5 cancels it.
    if (!check("GEN 1 4\nSTOP\nGEN 1 5\nQUIT\n", false)) return 1;
    if (!check("GEN 1 4\nSTOP\nGEN 1 5\nSTOP\nQUIT\n", true)) return 2;
}
