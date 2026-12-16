#pragma once

#include "kernels/attn/mla.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::sparse_indexer {

inline constexpr int k_indexer_heads = 32;
inline constexpr int k_indexer_head_dim = 128;
inline constexpr int k_indexer_rope_dim = 64;
inline constexpr int k_indexer_row_mxfp4_bytes = 80;
inline constexpr int k_indexer_row_fp16_bytes = 256;

enum class IndexMode : uint8_t {
    full = 0,
    level1 = 1,
    level2 = 2,
};

struct PackKArgs {
    const void* k_unrot_bf16 = nullptr;
    int count = 0;
    int dst_offset = 0;
    const int32_t* dst_offset_dev = nullptr;
    int compress_ratio = 2;
    void* cache_out = nullptr;
    const int32_t* block_table = nullptr;
    int page_tokens = mla::k_default_page_tokens;
    mla::RopeSpec rope{};
    mla::LatentKvFormat kv_format = mla::LatentKvFormat::fp8_fp4;
};
static_assert(std::is_trivially_copyable_v<PackKArgs>);
static_assert(!std::is_polymorphic_v<PackKArgs>);

struct SelectArgs {
    const void* iq_bf16 = nullptr;
    const float* iw_f32 = nullptr;
    const void* ik_cache = nullptr;
    const int32_t* block_table = nullptr;
    float* scratch_scores = nullptr;
    int32_t* out_indices = nullptr;
    const uint8_t* candidate_block_mask = nullptr;
    uint8_t* out_candidate_block_mask = nullptr;
    int candidate_mask_stride = 0;
    int tokens = 1;
    int heads = k_indexer_heads;
    int head_dim = k_indexer_head_dim;
    int compress_len = 0;
    const int32_t* compress_len_dev = nullptr;
    int pos_base = 0;
    const int32_t* pos_dev = nullptr;
    int compress_ratio = 2;
    int top_k = 512;
    int page_tokens = mla::k_default_page_tokens;
    int candidate_block_size = 8;
    int candidate_topk_blocks = 2048;
    int scratch_stride = 0;
    float weight_scale = 1.0f / 64.0f;
    IndexMode mode = IndexMode::full;
    mla::LatentKvFormat kv_format = mla::LatentKvFormat::fp8_fp4;
};
static_assert(std::is_trivially_copyable_v<SelectArgs>);
static_assert(!std::is_polymorphic_v<SelectArgs>);

constexpr std::size_t row_bytes(mla::LatentKvFormat fmt) noexcept {
    return fmt == mla::LatentKvFormat::fp16 ? static_cast<std::size_t>(k_indexer_row_fp16_bytes)
                                            : static_cast<std::size_t>(k_indexer_row_mxfp4_bytes);
}

void pack_k_mxfp4(const PackKArgs& args, Stream stream);

void score_and_select(const SelectArgs& args, Stream stream);

}  // namespace seppia::kernels::attn::sparse_indexer
