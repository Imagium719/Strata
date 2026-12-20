// Compare batched attention projections and router logits against the
// single-row decoder with just the first layer of a local M2.7 checkpoint.
#include "environment.hpp"
#include "dense.hpp"
#include "ops.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template <class T> T* device(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
} // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    using namespace mm2;
    if (mm2::set_env("STRATA_KQ_SPLIT", "1", false)) return 1;
    namespace K = strata::kernels;
    if (argc != 2) throw std::runtime_error("usage: dense-test MODEL.gguf");
    const auto file = strata::GgufModel::open(argv[1]);
    cudaStream_t s;
    check(cudaStreamCreate(&s));
    cudaEvent_t a, b, c;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    check(cudaEventCreate(&c));
    constexpr int MaxRows = 256;
    std::mt19937 rng(27);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> input(MaxRows * Q);
    for (float& f : input)
        f = dist(rng);
    auto x = device<float>(input.size()), y = device<float>(input.size()), ref = device<float>(input.size());
    auto q = device<unsigned char>(input.size() / 32 * 36);
    check(cudaMemcpy(x, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
    constexpr size_t q8stride = Hidden / 32 * 34;
    constexpr int projected = Q + 2 * KV;
    auto* stacked = device<unsigned char>(projected * q8stride);
    size_t offset = 0;
    for (std::string name : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_inp"}) {
        const bool router = name == "ffn_gate_inp";
        size_t shard;
        auto t = file.find("blk.0." + name + ".weight", &shard);
        if (!t || !file.in_bounds(*t, shard) || t->type != unsigned(router ? 0 : 8) || t->shape.size() != 2)
            throw std::runtime_error("unsupported tensor " + name);
        int in = name == "attn_output" ? Q : Hidden;
        int out = router ? Experts : name == "attn_output" ? Hidden : name == "attn_q" ? Q : KV;
        if (t->shape[0] != unsigned(in) || t->shape[1] != unsigned(out)) throw std::runtime_error("wrong shape");
        std::vector<unsigned char> data(strata::tensor_payload_bytes(*t));
        auto& f = file.shard(shard);
        if (!f.pread_at(f.data_start() + t->offset, data.data(), data.size())) throw std::runtime_error("short read");
        auto w = device<float>(data.size() / 4);
        check(cudaMemcpy(w, data.data(), data.size(), cudaMemcpyHostToDevice));
        if (!router && in == Hidden) {
            check(cudaMemcpy(stacked + offset, data.data(), data.size(), cudaMemcpyHostToDevice));
            offset += data.size();
        }
        if (!router) K::quantize_q8_1_rows(x, MaxRows, in, q, s);
        auto single = [&](int rows) {
            for (int r = 0; r < rows; r++) {
                if (router)
                    gate(x + r * in, w, ref + r * out, s);
                else
                    K::iq_mmvq(8, w, q + r * (in / 32) * 36, ref + r * out, in, out, 1, s);
            }
        };
        for (bool fast : {false, true}) {
            if (fast && router) continue;
            auto batch = [&](int rows) {
                if (router)
                    dense_gate(x, w, y, rows, s);
                else
                    dense_q8(w, q, y, in, out, rows, s, fast);
            };
            single(MaxRows);
            batch(MaxRows);
            check(cudaStreamSynchronize(s));
            std::vector<float> test(MaxRows * out), reference(MaxRows * out);
            check(cudaMemcpy(reference.data(), ref, reference.size() * 4, cudaMemcpyDeviceToHost));
            double worst = 0;
            for (int rows : {1, 2, 7, 8, 9, 16, 17, 24, 25, 32, 33, 63, 64, 65, 129, 255, 256}) {
                check(cudaMemsetAsync(y, 0xff, test.size() * 4, s));
                batch(rows);
                check(cudaMemcpyAsync(test.data(), y, test.size() * 4, cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                double e = 0, mag = 0;
                for (int i = 0; i < rows * out; i++) {
                    double diff = double(test[i]) - reference[i];
                    e += diff * diff;
                    mag += double(reference[i]) * reference[i];
                }
                double err = std::sqrt(e / mag);
                if (!std::isfinite(err) || err > (fast ? 1e-5 : 0.))
                    throw std::runtime_error(name + " rows=" + std::to_string(rows) +
                                             " relative L2=" + std::to_string(err));
                worst = std::max(worst, err);
                for (size_t i = rows * out; i < test.size(); ++i)
                    if (!std::isnan(test[i])) throw std::runtime_error("tail overwritten");
            }
            constexpr int Trials = 5;
            check(cudaEventRecord(a, s));
            for (int i = 0; i < Trials; i++)
                single(MaxRows);
            check(cudaEventRecord(b, s));
            for (int i = 0; i < Trials; i++)
                batch(MaxRows);
            check(cudaEventRecord(c, s));
            check(cudaEventSynchronize(c));
            float seq, bat;
            check(cudaEventElapsedTime(&seq, a, b));
            check(cudaEventElapsedTime(&bat, b, c));
            std::printf("%s  fast=%d  worst_rel_l2=%.8g  256 rows  single_ms=%.3f  batch_ms=%.3f\n", name.c_str(), fast,
                        worst, seq / Trials, bat / Trials);
        }
        check(cudaFree(w));
    }
    if (offset != projected * q8stride) throw std::runtime_error("incomplete QKV matrix");
    K::quantize_q8_1_rows(x, MaxRows, Hidden, q, s);
    for (int rows : {1, 2, 8, 17, 64, 65}) {
        for (bool fast : {false, true}) {
            dense_q8(stacked, q, ref, Hidden, Q, rows, s, fast);
            dense_q8(stacked + Q * q8stride, q, ref + rows * Q, Hidden, KV, rows, s, fast);
            dense_q8(stacked + (Q + KV) * q8stride, q, ref + rows * (Q + KV), Hidden, KV, rows, s, fast);
            dense_qkv(stacked, q, y, rows, s, fast);
            std::vector<float> expected(rows * projected), result(rows * projected);
            check(cudaMemcpyAsync(expected.data(), ref, expected.size() * 4, cudaMemcpyDeviceToHost, s));
            check(cudaMemcpyAsync(result.data(), y, result.size() * 4, cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            if (result != expected) throw std::runtime_error("stacked QKV projection differs");
        }
    }
    check(cudaFree(stacked));
    check(cudaFree(x));
    check(cudaFree(y));
    check(cudaFree(ref));
    check(cudaFree(q));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaEventDestroy(c));
    check(cudaStreamDestroy(s));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "dense test failed: %s\n", e.what());
    return 1;
}
