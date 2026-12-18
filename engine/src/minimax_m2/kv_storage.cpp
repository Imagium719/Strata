#include "kv_storage.hpp"
#include <cstring>
#include <stdexcept>

namespace mm2 {
void copy_kv_rows(Kv mode, void* dst, int dst_stride, int dst_pos, const void* src, int src_stride,
                  int src_pos, int rows, cudaMemcpyKind kind, cudaStream_t stream) {
    if (!dst || !src || rows < 0 || dst_pos < 0 || src_pos < 0 || dst_stride < rows ||
        src_stride < rows || dst_pos > dst_stride-rows || src_pos > src_stride-rows)
        throw std::invalid_argument("invalid KV transfer");
    if (!rows) return;
    auto* d = static_cast<unsigned char*>(dst);
    auto* s = static_cast<const unsigned char*>(src);
    auto copy = [&](size_t offset, size_t row_bytes, size_t columns) {
        const size_t dp = dst_stride * row_bytes, sp = src_stride * row_bytes;
        auto* base_out = d + offset*dst_stride + row_bytes*dst_pos;
        auto* base_in = s + offset*src_stride + row_bytes*src_pos;
        size_t width = row_bytes*rows;
        if (kind == cudaMemcpyHostToHost) {
            for (size_t c = 0; c < columns; ++c) std::memcpy(base_out+c*dp, base_in+c*sp, width);
        } else {
            auto status = cudaMemcpy2DAsync(base_out, dp, base_in, sp, width, columns, kind, stream);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
    };
    const size_t k = key_bytes(mode), v = value_bytes(mode), scales = 2*(KV/KVGroup);
    const size_t element = mode == Kv::F16 ? 2 : 1;
    copy(0, element, k/element);
    copy(k, v, 1);
    if (mode != Kv::F16) {
        copy(k+v, 2, KV/KVGroup);
        copy(k+v+scales, scales, 1);
    }
}
} // namespace mm2
