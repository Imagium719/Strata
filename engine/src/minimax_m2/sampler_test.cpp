#include "sampler.hpp"
#include <cassert>
#include <iostream>
#include <limits>

int main() {
    using mm2::Sampler;
    std::vector<float> scores(Sampler::TokenCount + 10, -1000.f);
    std::fill(scores.begin() + Sampler::TokenCount, scores.end(), 1000.f);
    scores[Sampler::TokenCount - 1] = 3.f;
    Sampler s{};
    s.temperature = s.top_p = s.repetition = 1.;
    for (int top : {0, 1, 40, 1024, 200054, 200064}) {
        s.top_k = top;
        assert(s.next(scores, {}) == Sampler::TokenCount - 1);
    }
    s.temperature = 0.;
    scores[5] = scores[13] = 3.f;
    assert(s.next(scores, {}) == 5);
    s.repetition = 2.;
    s.window = 3;
    scores[2] = -2.f;
    assert(s.next(scores, {13, 5, 5, 2}) == 13);
    assert(scores[5] == 1.5f && scores[2] == -4.f);
    s.presence = .25;
    s.frequency = .5;
    scores[5] = 8;
    scores[13] = 3.5;
    scores[2] = -2;
    assert(s.next(scores, {13, 5, 5, 2}) == 13);
    assert(scores[5] == 2.75f && scores[2] == -4.75f && scores[13] == 3.5f);
    // The next draw sees the new window only.
    s.frequency = -.5;
    s.repetition = 1;
    assert(s.next(scores, {13, 5, 5, 5}) == 5);
    assert(scores[5] == 4.f && scores[13] == 3.5f);
    s.min_p = .8;
    s.temperature = 1.;
    for (int top : {0, 2, 1024}) {
        s.top_k = top;
        assert(s.next(scores, {}) == 5);
    }
    // Temperature changes which scores clear the relative probability floor.
    s.temperature = 3.;
    s.rng.seed(27);
    bool second = false;
    for (int j = 0; j < 32; ++j) {
        int token = s.next(scores, {});
        assert(token == 5 || token == 13);
        second |= token == 13;
    }
    assert(second);
    s.min_p = 1.;
    assert(s.next(scores, {}) == 5);
    scores[2] = std::numeric_limits<float>::infinity();
    try {
        s.next(scores, {});
        return 1;
    } catch (const std::runtime_error&) {
    }
    std::cout << "M2 sampler tests passed\n";
}
