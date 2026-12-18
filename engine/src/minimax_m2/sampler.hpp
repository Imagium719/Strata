#pragma once
#include "strata/core/logit_bias.hpp"
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <span>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace mm2 {
struct Sampler {
    // The published head includes ten padding rows after the last tokenizer ID.
    // Keep full logits for scoring. Only sample IDs that the text client can decode.
    static constexpr int TokenCount = 200054;
    double temperature, top_p, repetition;
    double min_p = 0., presence = 0., frequency = 0.;
    int top_k, window;
    uint64_t seed = 0;
    std::mt19937_64 rng;
    std::vector<int> order;
    std::vector<double> sums;
    std::vector<int> counts, touched;
    std::vector<float> bias;

    bool plain_greedy() const {
        return (!temperature || top_k == 1) && bias.empty() &&
               (!window || (repetition == 1. && !presence && !frequency));
    }

    // Strata's LP protocol reports raw head scores, before sampling filters,
    // private logit biases or penalties. Skip the padding at the end of M2.
    static std::string probabilities(const std::vector<float>& raw, int token, int k, const std::vector<int>& ids) {
        const auto first = raw.begin(), last = first + TokenCount;
        const double high = *std::max_element(first, last);
        double sum = 0;
        for (auto it = first; it != last; ++it) sum += std::exp(double(*it)-high);
        const double log_z = high + std::log(sum);
        std::ostringstream lp;
        lp << std::fixed << std::setprecision(6) << "LP " << raw[token]-log_z;
        if (!ids.empty()) {
            for (auto i : ids) if (i != token && i >= 0 && i < TokenCount) lp << ' ' << i << ':' << raw[i]-log_z;
        } else if (k > 0) {
            std::vector<int> order(TokenCount);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin()+k, order.end(), [&](int a, int b) {
                return raw[a] == raw[b] ? a < b : raw[a] > raw[b];
            });
            for (int j = 0; j < k; ++j) lp << ' ' << order[j] << ':' << raw[order[j]]-log_z;
        }
        return lp.str();
    }

    int next(std::vector<float>& scores, const std::vector<int>& history) {
        if (scores.size() < TokenCount || top_k < 0 ||
            !std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid chat logits or top-k");
        if (window > 0 && (repetition != 1. || presence || frequency)) {
            counts.resize(scores.size());
            touched.clear();
            for (auto it = history.end() - std::min<size_t>(history.size(), window); it != history.end(); ++it) {
                if (*it < 0 || size_t(*it) >= scores.size()) throw std::runtime_error("invalid chat history ID");
                if (!counts[*it]++) touched.push_back(*it);
            }
            for (int id : touched) {
                auto& x = scores[id];
                if (repetition != 1.) x = x < 0 ? x*repetition : x/repetition;
                if (presence || frequency) x -= presence + frequency*counts[id];
                counts[id] = 0;
            }
        }
        if (!bias.empty()) {
            if (bias.size() != TokenCount) throw std::runtime_error("invalid MiniMax bias vector");
            for (int i = 0; i < TokenCount; ++i) scores[i] += bias[i];
        }
        if (!temperature || top_k == 1)
            return std::max_element(scores.begin(), scores.begin() + TokenCount) - scores.begin();
        int k = top_k == 0 ? TokenCount : std::min(TokenCount, top_k);
        order.resize(TokenCount);
        if (min_p > 0.) {
            // Compare with the most likely token after temperature scaling.
            // Filtering before sorting also keeps top_k=0 cheap for small tails.
            const double best = *std::max_element(scores.begin(), scores.begin() + TokenCount);
            const double cutoff = best + temperature*std::log(min_p);
            int count = 0;
            for (int i = 0; i < TokenCount; ++i)
                if (scores[i] >= cutoff) order[count++] = i;
            if (count == 0) throw std::runtime_error("empty min-p sample");
            order.resize(count);
            k = std::min(k, count);
        } else {
            std::iota(order.begin(), order.end(), 0);
        }
        auto above = [&](int i, int j) { return scores[i] == scores[j] ? i < j : scores[i] > scores[j]; };
        if (k < 512) {
            std::partial_sort(order.begin(), order.begin() + k, order.end(), above);
        } else {
            if (k < int(order.size())) std::nth_element(order.begin(), order.begin() + k, order.end(), above);
            std::sort(order.begin(), order.begin() + k, above);
        }
        sums.resize(k);
        double total = 0;
        for (int i = 0; i < k; i++) {
            total += std::exp((double(scores[order[i]])-scores[order[0]])/temperature);
            sums[i] = total;
        }
        auto last = std::lower_bound(sums.begin(), sums.end(), top_p * total);
        double pick = std::generate_canonical<double, 53>(rng) * *last;
        auto it = std::upper_bound(sums.begin(), last + 1, pick);
        return order[(it == last + 1 ? last : it) - sums.begin()];
    }
};

// A row on the last GPU. Each slot has its own seed, draw index, optional
// bias and penalty window. The input history is borrowed for a single call.
struct Draw {
    const Sampler* params = nullptr;
    std::span<const int> history;
    int step = 0;
    int token = -1;
};
} // namespace mm2
