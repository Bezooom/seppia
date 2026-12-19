#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::nemochonk::kernels_nc {

inline constexpr int k_wy_strip_tokens = 1024;

struct GdpShape {
    int heads = 24;
    int qk_dim = 128;
    int v_dim = 64;
    int num_updates = 3;
    int conv_k = 4;
    float rms_eps = 1e-5f;
    float decay_min = 0.0f;

    constexpr int channels() const noexcept {
        return heads * (qk_dim + num_updates * (qk_dim + v_dim));
    }
    constexpr int q_dim() const noexcept { return heads * qk_dim; }
    constexpr int k_dim() const noexcept { return num_updates * heads * qk_dim; }
    constexpr int v_all_dim() const noexcept { return num_updates * heads * v_dim; }
    constexpr int out_dim() const noexcept { return heads * v_dim; }
};
static_assert(std::is_trivially_copyable_v<GdpShape>);
static_assert(!std::is_polymorphic_v<GdpShape>);

struct GdpCommitLayerDesc {
    const void* a_stash = nullptr;
    const void* b_stash = nullptr;
    const void* conv_in_stash = nullptr;
    const float* conv_w = nullptr;
    const float* neg_exp_a = nullptr;
    const float* dt_bias = nullptr;
    float* conv_state = nullptr;
    float* rec_state = nullptr;
    int64_t conv_slot_stride_elems = 0;
    int64_t rec_slot_stride_elems = 0;
    int a_stride = 0;
    int b_stride = 0;
};
static_assert(std::is_trivially_copyable_v<GdpCommitLayerDesc>);
static_assert(!std::is_polymorphic_v<GdpCommitLayerDesc>);

struct WideResOutSpec {
    const float* read_w3 = nullptr;
    const float* norm_w = nullptr;
    void* out_bf16 = nullptr;
    int32_t* q8_qs = nullptr;
    float* q8_ds = nullptr;
    bool q8_needs_sum = false;
};
static_assert(std::is_trivially_copyable_v<WideResOutSpec>);
static_assert(!std::is_polymorphic_v<WideResOutSpec>);

struct GdpFusedDecodeArgs {
    const void* z_bf16 = nullptr;
    const float* o_norm = nullptr;
    const float* conv_w = nullptr;
    float* conv_state = nullptr;
    int32_t* q8_qs = nullptr;
    float* q8_ds = nullptr;
    const kernels::SlotInput* slots_dev = nullptr;
    int64_t rec_slot_stride_elems = 0;
    int64_t conv_slot_stride_elems = 0;
    bool q8_needs_sum = false;
    bool enable_pdl = false;
};
static_assert(std::is_trivially_copyable_v<GdpFusedDecodeArgs>);
static_assert(!std::is_polymorphic_v<GdpFusedDecodeArgs>);

void wide_res_init(const void* emb_bf16, float* streams_f32, int tokens, int dim, Stream stream);

void wide_res_read_norm(const float* streams_f32, const float* read_w3, const float* norm_w,
                        void* out_bf16, int tokens, int dim, float eps, Stream stream,
                        int32_t* q8_qs = nullptr, float* q8_ds = nullptr,
                        bool q8_needs_sum = false, bool enable_pdl = false);

void wide_res_read_norm_dual(const float* streams_f32, const WideResOutSpec& out0,
                             const WideResOutSpec& out1, int tokens, int dim, float eps,
                             Stream stream, bool enable_pdl = false);

void wide_res_write_mix(float* streams_f32, const float* mix_w3, const float* write_w3,
                        const void* update_bf16, const void* extra_update_bf16, int tokens,
                        int dim, Stream stream, const float* steer_f32 = nullptr,
                        bool enable_pdl = false);

void wide_res_write_mix_read_norm(float* streams_f32, const float* mix_w3, const float* write_w3,
                                  const void* update_bf16, const void* extra_update_bf16,
                                  const float* steer_f32, const WideResOutSpec& out0,
                                  const WideResOutSpec* out1, int tokens, int dim, float eps,
                                  Stream stream, bool enable_pdl = false);

void concat_bf16_rows(const void* a_bf16, const void* b_bf16, void* dst_bf16, int rows, int dim,
                      Stream stream);

void apply_logit_softcap_f32(float* logits_f32, std::size_t elems, float cap, Stream stream);

void argmax_and_max_prob_f32(const float* logits_f32, int vocab, int32_t* out_id, float* out_prob,
                             Stream stream);

void gdp_decode(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                const float* neg_exp_a, const float* dt_bias, float* rec_state_f32, void* out_bf16,
                int tokens, const GdpShape& shape, bool update_state,
                const uint8_t* tree_parent_dev, Stream stream,
                const GdpFusedDecodeArgs* fused = nullptr);

void gdp_decode_slots(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                      const float* neg_exp_a, const float* dt_bias, float* rec_state_base,
                      int64_t rec_slot_stride_elems, const kernels::SlotInput* slots_dev,
                      int bucket_slots, void* out_bf16, const GdpShape& shape, bool update_state,
                      Stream stream, bool enable_pdl = false);

void gdp_commit_all_layers(const GdpCommitLayerDesc* descs_dev, int num_layers,
                           const kernels::TreeCommit* commit_dev, const GdpShape& shape,
                           Stream stream);

void gdp_commit_slots_all_layers(const GdpCommitLayerDesc* descs_dev, int num_layers,
                                 const kernels::SlotInput* slots_dev,
                                 const int32_t* slot_accepted_dev,
                                 const kernels::SlotTreeCommit* slot_commits_dev, int bucket_slots,
                                 const GdpShape& shape, Stream stream);

std::size_t gdp_prefill_wy_scratch_bytes(int strip_tokens, const GdpShape& shape) noexcept;

void gdp_prefill_wy(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                    const float* neg_exp_a, const float* dt_bias, float* rec_state_f32,
                    void* out_bf16, int tokens, const GdpShape& shape, void* scratch,
                    std::size_t scratch_bytes, Stream stream);

void gdp_mamba2_norm_gate(const void* o_bf16, const void* z_bf16, const float* norm_w,
                          void* out_bf16, int tokens, int heads, int v_dim, float eps,
                          Stream stream, int32_t* q8_qs = nullptr, float* q8_ds = nullptr,
                          bool q8_needs_sum = false, bool enable_pdl = false);

void strided_slice_rows_bf16(const void* src_bf16, int src_stride_cols, void* dst_bf16,
                             int col_offset, int copy_cols, int rows, Stream stream);

void reorder_updates_rows_bf16(const void* src_bf16, void* dst_bf16, int rows, int heads,
                               int updates, int head_dim, Stream stream);

void pixtral_patch_conv(const float* rgb_f32, const void* conv_w_bf16, void* out_bf16, int height,
                        int width, int patch_size, int hidden, bool apply_clip_norm,
                        Stream stream);

void pixtral_rope_2d_interleaved(void* q_bf16, void* k_bf16, int grid_h, int grid_w, int heads,
                                 int head_dim, float rope_theta, Stream stream);

void pixtral_vit_attn_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                           void* out_bf16, int tokens, int heads, int head_dim, Stream stream);

void pixtral_patch_merge_channel_major(const void* in_bf16, void* out_bf16, int grid_h, int grid_w,
                                       int hidden, int merge_size, Stream stream);

void pixtral_scatter_image_tokens(void* hidden_bf16, const void* patch_bf16,
                                  const void* break_emb_bf16, const void* end_emb_bf16,
                                  int dst_offset_rows, int img_tok_start, int img_tok_count,
                                  int grid_h, int grid_w, int hidden, Stream stream);

}  // namespace seppia::models::nemochonk::kernels_nc
