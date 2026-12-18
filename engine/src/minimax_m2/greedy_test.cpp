#include "gpu_sampler.hpp"
#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using namespace mm2;
    Sampler sampler{};
    sampler.window = 128;
    sampler.repetition = 1.;
    assert(sampler.plain_greedy());
    sampler.frequency = 1;
    assert(!sampler.plain_greedy());
    sampler.window = 0;
    sampler.temperature = .75;
    assert(!sampler.plain_greedy());
    sampler.top_k = 1;
    assert(sampler.plain_greedy());
    sampler.bias.resize(Sampler::TokenCount);
    assert(!sampler.plain_greedy());

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    SamplingHead head;
    float* logits;
    cudaStream_t stream;
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    assert(cudaMalloc(&logits, 3 * Vocab * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&head.scratch, GreedyHead::bytes()) == cudaSuccess);
    assert(cudaMalloc(&head.result, 3*sizeof(GreedyHead::Result)) == cudaSuccess);
    assert(cudaMalloc(&head.bias, Sampler::TokenCount*sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&head.recent, 16*sizeof(int)) == cudaSuccess);
    assert(cudaMemsetAsync(head.scratch, 0, GreedyHead::bytes(), stream) == cudaSuccess);
    std::vector<float> scores(Vocab, -100);
    auto run = [&]() {
        GreedyHead::Result result;
        assert(cudaMemcpyAsync(logits, scores.data(), Vocab * sizeof(float),
                               cudaMemcpyHostToDevice, stream) == cudaSuccess);
        head.launch(logits, stream);
        assert(cudaMemcpyAsync(&result, head.result, sizeof result, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
        return GreedyHead::checked(result);
    };
    scores.back() = 100;
    assert(run() == 0);
    scores[Sampler::TokenCount-1] = 2;
    assert(run() == Sampler::TokenCount-1);
    scores[17] = 2;
    assert(run() == 17);
    for (int id : {0, Vocab-1}) {
        for (auto bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
            const float restore = scores[id];
            scores[id] = bad;
            bool failed = false;
            try { run(); } catch (const std::runtime_error&) { failed = true; }
            assert(failed);
            scores[id] = restore;
            assert(run() == 17);
        }
    }
    // Three independent slots, with ten high padding logits on every row.
    // An argmax, a penalized row with a short window and a sampled row with
    // an explicit bias share a stream and a single readback.
    std::vector<float> rows(3 * Vocab, -100);
    for (int i = 0; i < 3; ++i) {
        float* x = rows.data() + i * Vocab;
        std::fill(x + Sampler::TokenCount, x + Vocab, 1000.f);
        x[7] = 4;
        x[9] = 3;
    }
    assert(cudaMemcpyAsync(logits, rows.data(), rows.size()*sizeof(float),
                           cudaMemcpyHostToDevice, stream) == cudaSuccess);
    Sampler penalty{}, sampled{};
    penalty.temperature = 0;
    penalty.repetition = 2;
    penalty.window = 2;
    penalty.top_p = 1;
    sampled.temperature = .9;
    sampled.repetition = 1.;
    sampled.top_p = .95;
    sampled.top_k = 40;
    sampled.bias.resize(Sampler::TokenCount);
    sampled.bias[Sampler::TokenCount-1] = 200;
    std::vector<int> tokens{9, 9, 6, 7};
    Draw draws[] = {{}, {&penalty, tokens, 2}, {&sampled, tokens, 3}};
    head.pick(logits, draws, stream);
    assert(draws[0].token == 7 && draws[1].token == 9 && draws[2].token == Sampler::TokenCount-1);
    sampled.bias.clear();
    sampled.seed = 99;
    bool picked7 = false, picked9 = false;
    for (int n = 0; n < 32; ++n) {
        draws[0] = draws[1] = {&sampled, tokens, n};
        head.pick(logits, draws, stream);
        assert(draws[0].token == draws[1].token);
        picked7 |= draws[0].token == 7;
        picked9 |= draws[0].token == 9;
    }
    assert(picked7 && picked9);
    assert(cudaFree(head.bias) == cudaSuccess);
    assert(cudaFree(head.recent) == cudaSuccess);
    assert(cudaFree(head.scratch) == cudaSuccess);
    assert(cudaFree(head.result) == cudaSuccess);
    assert(cudaFree(logits) == cudaSuccess);
    assert(cudaStreamDestroy(stream) == cudaSuccess);
}
