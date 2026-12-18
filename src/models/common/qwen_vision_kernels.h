#pragma once

#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen_vk {

inline constexpr int k_layers = 27;
inline constexpr int k_hidden = 1152;
inline constexpr int k_heads = 16;
inline constexpr int k_head_dim = 72;
inline constexpr int k_head_dim_pad = 80;
inline constexpr int k_patch_px = 16;
inline constexpr int k_tile_px = 32;
inline constexpr int k_patch_dim = 768;
inline constexpr int k_pos_grid = 48;
inline constexpr int k_mlp_dim = 4304;
inline constexpr int k_mlp_dim_pad = 4352;
inline constexpr int k_merged = 4608;
inline constexpr int k_llm_hidden = 2048;
inline constexpr int k_rope_freqs = 18;
inline constexpr int k_token_chunk = 2048;
inline constexpr int k_merge_n_chunk = 1024;
inline constexpr int k_weight_group = 128;
inline constexpr int k_mxfp8_group = 32;
inline constexpr int k_int4_group = 32;
inline constexpr int k_nvfp4_group = 16;
inline constexpr float k_ln_eps = 1e-6f;
inline constexpr float k_rope_theta = 10000.0f;

enum class ActKind : uint8_t {
    none = 0,
    gelu_tanh = 1,
    gelu_exact = 2,
};

struct BlasScratch {
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    gpu::PrefillGemmPath gemm_path = gpu::PrefillGemmPath::heuristic;
    int sms = 0;
    bool has_fp8 = false;
};

struct AttentionWeights {
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    const void* wqkv = nullptr;
    const float* wqkv_scale = nullptr;
    const float* wqkv_row_scale = nullptr;
    const float* wqkv_inv_row_scale = nullptr;
    const float* bqkv = nullptr;
    const void* wo = nullptr;
    const float* wo_scale = nullptr;
    const float* wo_row_scale = nullptr;
    const float* wo_inv_row_scale = nullptr;
    const float* bo = nullptr;
    const float* inv_freq = nullptr;
};

struct AttentionScratch {
    uint16_t* xb_bf16 = nullptr;
    uint8_t* x_fp8 = nullptr;
    float* x_scale = nullptr;
    uint16_t* w_bf16 = nullptr;
    float* gemm_f32 = nullptr;
    uint16_t* q_bf16 = nullptr;
    uint16_t* k_bf16 = nullptr;
    uint16_t* v_bf16 = nullptr;
};

struct MlpWeights {
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    const void* fc = nullptr;
    const float* fc_scale = nullptr;
    const float* fc_row_scale = nullptr;
    const float* fc_inv_row_scale = nullptr;
    const float* bfc = nullptr;
    const void* proj = nullptr;
    const float* proj_scale = nullptr;
    const float* proj_row_scale = nullptr;
    const float* proj_inv_row_scale = nullptr;
    const float* bproj = nullptr;
};

struct MlpScratch {
    uint16_t* xb_bf16 = nullptr;
    uint8_t* x_fp8 = nullptr;
    float* x_scale = nullptr;
    uint16_t* w_bf16 = nullptr;
    float* gemm_f32 = nullptr;
    uint16_t* act_bf16 = nullptr;
};

struct MergeWeights {
    const float* post_ln_w = nullptr;
    const float* post_ln_b = nullptr;
    const void* proj_in = nullptr;
    const float* proj_in_scale = nullptr;
    const float* proj_in_row_scale = nullptr;
    const float* proj_in_inv_row_scale = nullptr;
    const float* proj_in_bias = nullptr;
    const void* proj_out = nullptr;
    const float* proj_out_scale = nullptr;
    const float* proj_out_row_scale = nullptr;
    const float* proj_out_inv_row_scale = nullptr;
    const float* proj_out_bias = nullptr;
};

struct MergeScratch {
    uint16_t* in_bf16 = nullptr;
    uint8_t* x_fp8 = nullptr;
    float* x_scale = nullptr;
    uint16_t* w_bf16 = nullptr;
    float* gemm_f32 = nullptr;
    uint16_t* mid_bf16 = nullptr;
};

static_assert(std::is_trivially_copyable_v<BlasScratch>);
static_assert(std::is_trivially_copyable_v<AttentionWeights>);
static_assert(std::is_trivially_copyable_v<AttentionScratch>);
static_assert(std::is_trivially_copyable_v<MlpWeights>);
static_assert(std::is_trivially_copyable_v<MlpScratch>);
static_assert(std::is_trivially_copyable_v<MergeWeights>);
static_assert(std::is_trivially_copyable_v<MergeScratch>);

void patchify(const uint8_t* rgb, int height_px, int width_px, int rows, int cols,
              uint16_t* out_bf16, int out_rows, Stream stream);

void embed_assemble(const float* patches_f32, const float* patch_bias_f32,
                    const float* pos_table_f32, int rows, int cols, float* h_f32, int out_rows,
                    Stream stream);

void layernorm(const float* x_f32, const float* w_f32, const float* b_f32, int rows, void* out,
               bool out_fp32, Stream stream);

void layernorm_fp8(const float* x_f32, const float* w_f32, const float* b_f32, int rows,
                   uint8_t* out_fp8, float* out_scales, Stream stream);

void quantize_bf16_to_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                          float* out_scales, Stream stream);

void dequant_weights(const void* w_q, const float* scales, int rows, int cols,
                     gpu::VisionFormat fmt, uint16_t* out_bf16, Stream stream);

void dequant_int4_to_fp8(const void* w_q4, const float* group_scales, const float* inv_row_scales,
                         int rows, int cols, uint8_t* out_fp8, Stream stream);

void dequant_mxfp8_to_fp8(const void* w_fp8, const uint8_t* ue8m0_scales,
                          const float* inv_row_scales, int rows, int cols, uint8_t* out_fp8,
                          Stream stream);

void dequant_nvfp4_to_fp8(const void* w_q4, const uint8_t* e4m3_scales, int rows, int cols,
                          uint8_t* out_fp8, Stream stream);

void bias_residual_layernorm(const float* y_f32, const float* bias_f32, const float* x_scale,
                             const float* w_scale, const float* ln_w, const float* ln_b, int rows,
                             float* h_f32, uint16_t* out_bf16, Stream stream);

void bias_residual_layernorm_fp8(const float* y_f32, const float* bias_f32, const float* x_scale,
                                 const float* w_scale, const float* ln_w, const float* ln_b,
                                 int rows, float* h_f32, uint8_t* out_fp8, float* out_scales,
                                 Stream stream);

void qkv_post(const float* qkv_f32, const float* bias_f32, const float* x_scale,
              const float* w_scale, const float* inv_freq_f32, int rows, int cols, int token_base,
              int token_count, int seq_padded, uint16_t* q_bf16, uint16_t* k_bf16,
              uint16_t* v_bf16, Stream stream);

void flash_attention(const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
                     int seq_valid, int seq_padded, uint16_t* out_bf16, Stream stream);

void bias_act(const float* x_f32, const float* bias_f32, const float* x_scale, const float* w_scale,
              int rows, int cols, int valid_cols, ActKind act, uint16_t* out_bf16, Stream stream);

void bias_act_fp8(const float* x_f32, const float* bias_f32, const float* x_scale,
                  const float* w_scale, int rows, int cols, int valid_cols, ActKind act,
                  uint8_t* out_fp8, float* out_scales, Stream stream);

void bias_residual(const float* y_f32, const float* bias_f32, const float* x_scale,
                   const float* w_scale, int rows, float* h_f32, Stream stream);

void gemm_bf16(const uint16_t* x_bf16, int ldx, const uint16_t* w_bf16, int ldw, void* y, int ldy,
               bool y_f32, int m, int n, int k, const BlasScratch& blas, Stream stream);

void attention_block(float* h_f32, int rows, int cols, int seq_padded, gpu::VisionFormat fmt,
                     const AttentionWeights& weights, const AttentionScratch& scratch,
                     const BlasScratch& blas, Stream stream);

void mlp_block(float* h_f32, int seq_padded, gpu::VisionFormat fmt, const MlpWeights& weights,
               const MlpScratch& scratch, const BlasScratch& blas, Stream stream);

void layer_block(float* h_f32, int rows, int cols, int seq_padded, gpu::VisionFormat fmt,
                 const AttentionWeights& aw, const MlpWeights& mw, const AttentionScratch& as,
                 const MlpScratch& ms, uint16_t* attn_bf16, const BlasScratch& blas, Stream stream);

void merge_project(const float* h_f32, int tiles, int tiles_padded, gpu::VisionFormat fmt,
                   const MergeWeights& weights, const MergeScratch& scratch, uint16_t* out_bf16,
                   const BlasScratch& blas, Stream stream);

}  // namespace seppia::models::qwen_vk
