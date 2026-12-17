#include "nn/embedding.h"

#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>

namespace seppia::nn {

void Embedding::forward(Ctx& c, const std::int32_t* token_ids, int tokens,
                        Tensor<__nv_bfloat16> out) const {
    if (tokens < 0 || out.rows != tokens || out.cols != dim() || dim() <= 0) {
        throw std::invalid_argument("Embedding::forward(bf16): shape mismatch");
    }
    if (tokens == 0 || c.is_measuring()) return;
    if (token_ids == nullptr || table.data == nullptr) {
        throw std::invalid_argument("Embedding::forward(bf16): null pointer");
    }

    weights::Dense gather = table;
    gather.rows = tokens;
    gather.row_map = token_ids;
    kernels::dense::dequant_rows(gather, out.data, c.stream, table.rows);
    if (has_norm()) {
        kernels::norm::rms_norm(out.data, norm_w, tokens, dim(), norm_eps, out.data, c.stream);
    }
}

void Embedding::forward(Ctx& c, const std::int64_t* token_ids, int tokens,
                        Tensor<float> out) const {
    if (tokens < 0 || out.rows != tokens || out.cols != dim() || dim() <= 0) {
        throw std::invalid_argument("Embedding::forward(f32): shape mismatch");
    }
    if (!has_norm()) throw std::invalid_argument("Embedding::forward(f32): requires norm_w");
    if (tokens == 0 || c.is_measuring()) return;
    if (token_ids == nullptr || table.data == nullptr) {
        throw std::invalid_argument("Embedding::forward(f32): null pointer");
    }

    kernels::dense::embed(token_ids, tokens, table, norm_w, out.data, detail::resolve_paths(paths),
                          c.stream);
}

void Embedding::forward_host(Ctx& c, std::span<const std::int32_t> host_token_ids,
                             Tensor<__nv_bfloat16> out) const {
    const int tokens = static_cast<int>(host_token_ids.size());
    if (out.rows != tokens || out.cols != dim() || dim() <= 0) {
        throw std::invalid_argument("Embedding::forward_host: shape mismatch");
    }
    if (table.format != weights::DenseFormat::bf16) {
        throw std::invalid_argument("Embedding::forward_host: requires bf16 host table");
    }
    if (tokens == 0 || c.is_measuring()) return;
    if (table.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("Embedding::forward_host: null pointer");
    }

    cudaPointerAttributes attr{};
    const cudaError_t attr_err = cudaPointerGetAttributes(&attr, table.data);
    if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
        perf::state().note("pageable_h2d", "Embedding::forward_host: unpinned host table");
    } else if (attr.type != cudaMemoryTypeHost) {
        perf::state().note("pageable_h2d", "Embedding::forward_host: pageable host table");
    }

    const auto* base = static_cast<const __nv_bfloat16*>(table.data);
    const std::size_t row_bytes = std::size_t(dim()) * sizeof(__nv_bfloat16);
    for (int t = 0; t < tokens; ++t) {
        const std::int32_t id = host_token_ids[static_cast<std::size_t>(t)];
        if (id < 0 || id >= vocab_size()) {
            throw std::out_of_range("Embedding::forward_host: token id out of range");
        }
        CUDA_CHECK(cudaMemcpyAsync(out.row(t), base + std::size_t(id) * std::size_t(dim()),
                                   row_bytes, cudaMemcpyHostToDevice, c.stream));
    }
    if (has_norm()) {
        kernels::norm::rms_norm(out.data, norm_w, tokens, dim(), norm_eps, out.data, c.stream);
    }
}

}
