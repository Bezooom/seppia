#pragma once

#include "kernels/attn/mla.h"
#include "kernels/attn/sparse_indexer.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/grouped_proj.h"
#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

struct DualLatentCacheView {
    void* window_ring = nullptr;
    void* compressed_kv = nullptr;
    void* indexer_k = nullptr;
    const std::int32_t* block_table = nullptr;
    kernels::attn::mla::CompressState compress_state{};
    int ring_slots = 136;
    int page_tokens = kernels::attn::mla::k_default_page_tokens;
    int compress_len = 0;
    const std::int32_t* compress_len_dev = nullptr;
    const std::int32_t* post_compress_len_dev = nullptr;
    const std::int64_t* comp_pos_i64_dev = nullptr;
    int compress_ratio = 2;
    kernels::attn::mla::LatentKvFormat kv_format = kernels::attn::mla::LatentKvFormat::fp8_fp4;
};
static_assert(std::is_trivially_copyable_v<DualLatentCacheView>);
static_assert(!std::is_polymorphic_v<DualLatentCacheView>);

struct DualLatentAttention {
    weights::Dense wq_a{};
    weights::Dense wq_b{};
    weights::Dense wkv_a{};
    weights::Dense wo_a{};
    weights::Dense wo_b{};
    weights::Dense compress_kv_w{};
    weights::Dense compress_gate_w_mat{};
    const float* q_norm_w = nullptr;
    const float* kv_norm_w = nullptr;
    const float* compress_gate_w = nullptr;
    const float* compress_norm_w = nullptr;
    const float* attn_sink = nullptr;
    weights::Dense indexer_wq{};
    weights::Dense indexer_wk{};
    weights::Dense indexer_w_proj{};
    const float* indexer_k_norm_w = nullptr;
    const float* indexer_k_norm_b = nullptr;
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    kernels::attn::mla::RopeSpec rope{};
    int hidden = 5120;
    int q_heads = 64;
    int head_dim = kernels::attn::mla::k_latent_dim;
    int rope_dim = 64;
    int q_lora_rank = 1280;
    int o_lora_rank = 1024;
    int o_groups = 8;
    int window_size = 128;
    int indexer_heads = kernels::attn::sparse_indexer::k_indexer_heads;
    int indexer_head_dim = kernels::attn::sparse_indexer::k_indexer_head_dim;
    int indexer_topk = 512;
    int candidate_block_size = 8;
    int candidate_topk_blocks = 2048;
    float rms_eps = 1e-6f;
    bool is_kv_source = true;
    bool is_index_source = true;
    bool is_bidirectional_block = false;
    std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

    void forward(Ctx& c, Tensor<const __nv_bfloat16> x, int pos_base,
                 const std::int32_t* pos_dev, DualLatentCacheView& cache,
                 Tensor<__nv_bfloat16> out,
                 const std::int32_t* external_selected_indices = nullptr,
                 std::int32_t* out_selected_indices = nullptr,
                 bool update_cache = true,
                 const std::uint8_t* candidate_block_mask = nullptr,
                 std::uint8_t* out_candidate_block_mask = nullptr,
                 int candidate_mask_stride = 0,
                 const std::int64_t* pos_i64_dev = nullptr) const;
};
static_assert(std::is_trivially_copyable_v<DualLatentAttention>);
static_assert(!std::is_polymorphic_v<DualLatentAttention>);

}  // namespace seppia::nn
