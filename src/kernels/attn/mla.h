#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::mla {

inline constexpr int k_latent_dim = 512;
inline constexpr int k_window_row_fp8_bytes = 528;
inline constexpr int k_compressed_row_fp4_bytes = 288;
inline constexpr int k_latent_row_fp16_bytes = 1024;
inline constexpr int k_default_page_tokens = 64;

enum class LatentKvFormat : uint8_t {
    fp8_fp4 = 0,
    fp16 = 1,
};

enum class PrecisionMode : uint8_t {
    fp16_tc = 0,
    fp16_split = 1,
};

struct RopeSpec {
    float theta = 10000.0f;
    int rotary_dim = 64;
    float scale = 1.0f;
    float yarn_attn_scale = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int orig_max_pos = 0;
};
static_assert(std::is_trivially_copyable_v<RopeSpec>);
static_assert(!std::is_polymorphic_v<RopeSpec>);

struct CompressState {
    float* state_kv = nullptr;
    float* state_score = nullptr;
    int32_t* state_valid = nullptr;
    int dim = k_latent_dim;
    float* verify_hist_kv = nullptr;
    float* verify_hist_score = nullptr;
    int verify_hist_cap = 0;
};
static_assert(std::is_trivially_copyable_v<CompressState>);
static_assert(!std::is_polymorphic_v<CompressState>);

struct DualBranchArgs {
    const void* q_bf16 = nullptr;
    const void* window_cache = nullptr;
    const void* compressed_cache = nullptr;
    const int32_t* selected_indices = nullptr;
    const int32_t* block_table = nullptr;
    const float* attn_sink = nullptr;
    void* out_bf16 = nullptr;
    int batch = 1;
    int q_heads = 64;
    int head_dim = k_latent_dim;
    int rope_dim = 64;
    int window_size = 128;
    int ring_slots = 136;
    int max_selected = 512;
    int page_tokens = k_default_page_tokens;
    int compress_ratio = 2;
    int pos_base = 0;
    const int32_t* pos_dev = nullptr;
    int compress_len = 0;
    const int32_t* compress_len_dev = nullptr;
    const int32_t* batch_slot_ids = nullptr;
    std::size_t window_slot_stride_bytes = 0;
    std::size_t compressed_slot_stride_bytes = 0;
    int block_table_stride = 0;
    bool is_bidirectional_block = false;
    bool apply_inverse_rope = true;
    RopeSpec rope{};
    LatentKvFormat kv_format = LatentKvFormat::fp8_fp4;
    PrecisionMode precision = PrecisionMode::fp16_tc;
    float softmax_scale = 0.0f;
};
static_assert(std::is_trivially_copyable_v<DualBranchArgs>);
static_assert(!std::is_polymorphic_v<DualBranchArgs>);

constexpr std::size_t window_row_bytes(LatentKvFormat fmt) noexcept {
    return fmt == LatentKvFormat::fp16 ? static_cast<std::size_t>(k_latent_row_fp16_bytes)
                                       : static_cast<std::size_t>(k_window_row_fp8_bytes);
}

constexpr std::size_t compressed_row_bytes(LatentKvFormat fmt) noexcept {
    return fmt == LatentKvFormat::fp16 ? static_cast<std::size_t>(k_latent_row_fp16_bytes)
                                       : static_cast<std::size_t>(k_compressed_row_fp4_bytes);
}

void pack_window_fp8(const void* latent_bf16, int count, int start_pos, int ring_slots,
                     void* ring_out, Stream stream, const int32_t* pos_dev = nullptr);

void pack_window_fp16(const void* latent_bf16, int count, int start_pos, int ring_slots,
                      void* ring_out, Stream stream, const int32_t* pos_dev = nullptr);

void pack_compressed_fp4(const void* latent_bf16, int count, int dst_offset, void* cache_out,
                         const int32_t* block_table, int page_tokens, Stream stream,
                         const int32_t* dst_offset_dev = nullptr);

void pack_compressed_fp16(const void* latent_bf16, int count, int dst_offset, void* cache_out,
                          const int32_t* block_table, int page_tokens, Stream stream,
                          const int32_t* dst_offset_dev = nullptr);

void compress_pool(const void* latent_bf16, int count, int ratio, const float* gate_w_f32,
                   const float* norm_w_f32, float rms_eps, CompressState state, void* out_bf16,
                   int32_t* out_count_dev, Stream stream);

void compress_pool_scored(const void* kv_bf16, const void* scores_bf16, int count, int ratio,
                          const float* norm_w_f32, float rms_eps, CompressState state,
                          void* out_bf16, int32_t* out_count_dev, Stream stream);

void compress_window(const void* latent_bf16, int count, int ratio, const float* gate_w_f32,
                     const float* norm_w_f32, float rms_eps, CompressState state,
                     void* scratch_out_bf16, float* scratch_kv, float* scratch_score,
                     int32_t* scratch_valid, Stream stream);

void compress_window_commit(const void* latent_bf16, int n_acc, const int32_t* n_acc_dev, int ratio,
                            const float* gate_w_f32, const float* norm_w_f32, float rms_eps,
                            CompressState state, int dst_offset, const int32_t* dst_offset_dev,
                            void* out_bf16_opt, void* cache_out, const int32_t* block_table,
                            int page_tokens, LatentKvFormat kv_format, Stream stream);

void dual_branch_decode(const DualBranchArgs& args, Stream stream);

void dual_branch_prefill(const DualBranchArgs& args, Stream stream);

}  // namespace seppia::kernels::attn::mla
