#include "greedy.hpp"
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
    GreedyHead head;
    float* logits;
    cudaStream_t stream;
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    assert(cudaMalloc(&logits, Vocab * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&head.scratch, GreedyHead::bytes()) == cudaSuccess);
    assert(cudaMalloc(&head.result, sizeof(GreedyHead::Result)) == cudaSuccess);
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
    assert(cudaFree(head.scratch) == cudaSuccess);
    assert(cudaFree(head.result) == cudaSuccess);
    assert(cudaFree(logits) == cudaSuccess);
    assert(cudaStreamDestroy(stream) == cudaSuccess);
}
