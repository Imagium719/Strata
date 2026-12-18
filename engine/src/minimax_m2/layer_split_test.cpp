#include "layer_split.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <utility>

using mm2::LayerBytes;
using mm2::split_by_bytes;
using namespace std;
using Score = pair<size_t, double>;

static Score evaluate(const vector<LayerBytes>& layers, const vector<size_t>& free, const vector<int>& cuts) {
    if (cuts.size() != free.size() + 1 || cuts[0] != 0 || size_t(cuts.back()) != layers.size())
        throw runtime_error("bad endpoints");
    Score score{0, 0.};
    for (size_t d = 0; d < free.size(); ++d) {
        if (cuts[d] >= cuts[d+1]) throw runtime_error("empty segment");
        size_t fixed = 0, total = 0;
        for (int i = cuts[d]; i < cuts[d+1]; ++i) {
            fixed += layers.at(i).mandatory;
            total += layers.at(i).mandatory + layers.at(i).experts;
        }
        if (fixed >= free[d]) return {size_t(-1), 0.};
        score.first += total - min(total, free[d]);
        score.second += double(total)*double(total)/double(free[d]);
    }
    return score;
}

int main() {
    vector<LayerBytes> m(12, {1, 9});
    if (split_by_bytes(m, vector<size_t>{40, 80}) != vector<int>{0, 4, 12}) return 1;
    if (split_by_bytes(m, vector<size_t>{19, 38}) != vector<int>{0, 4, 12}) return 2;
    if (split_by_bytes(m, vector<size_t>{20}) != vector<int>{0, 12}) return 3;
    for (const auto& bad : vector<vector<size_t>>{{}, {11}, {1, 400}, vector<size_t>(13, 100)}) {
        try {
            split_by_bytes(m, bad);
            return 4;
        } catch (const exception&) {}
    }

    // Putting the large cards last or first should move the split with them.
    vector<LayerBytes> mixed(62, {1, 9});
    if (split_by_bytes(mixed, vector<size_t>{50, 70, 90, 110, 130, 170}) !=
        vector<int>{0, 5, 12, 21, 32, 45, 62}) return 7;
    if (split_by_bytes(mixed, vector<size_t>{170, 130, 110, 90, 70, 50}) !=
        vector<int>{0, 17, 30, 41, 50, 57, 62}) return 8;

    mt19937 gen(7001);
    for (int n = 3; n <= 16; ++n) {
        for (int t = 0; t < 200; ++t) {
            vector<LayerBytes> layers(n);
            for (auto& l : layers) l = {gen()%15 + 1, gen()%160 + 1};
            vector<size_t> free{gen()%300, gen()%1300, gen()%500};
            Score best{size_t(-1), 0};
            for (int a = 1; a < n; ++a)
                for (int b = a+1; b < n; ++b)
                    best = min(best, evaluate(layers, free, {0,a,b,n}));
            try {
                auto cuts = split_by_bytes(layers, free);
                auto got = evaluate(layers, free, cuts);
                if (got.first != best.first || got.first == size_t(-1) ||
                    abs(got.second - best.second) > 1e-8) return 5;
            } catch (const runtime_error&) {
                if (best.first != size_t(-1)) return 6;
            }
        }
    }
    cout << "Layer split matched exhaustive search in 2800 random cases\n";
}
