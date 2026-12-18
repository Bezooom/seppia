#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "seppia/kv.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::hybrid_ops {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_max_ple_ngram = 4;

struct QsaDirectKvStore {
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    kv::Format kv_fmt = kv::Format::bf16;
    int64_t kv_pos0 = 0;
    const int64_t* kv_pos_dev = nullptr;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<QsaDirectKvStore>);
static_assert(!std::is_polymorphic_v<QsaDirectKvStore>);

struct SoloStepArgs {
    int64_t verify_pos[2]{};
    int64_t commit_pos0 = 0;
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float softcap = 0.0f;
    int32_t ple_prev[k_max_ple_ngram]{};
    int32_t ple_prev_count = 0;
    int32_t top_k = 0;
};
static_assert(std::is_trivially_copyable_v<SoloStepArgs>);
static_assert(!std::is_polymorphic_v<SoloStepArgs>);

struct SoloStepOut {
    kernels::head::AcceptResult accept{};
    int32_t emitted[k_max_decode_m]{};
};
static_assert(std::is_trivially_copyable_v<SoloStepOut>);
static_assert(!std::is_polymorphic_v<SoloStepOut>);

bool grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream,
                           int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs = nullptr, float* q8_ds = nullptr,
                     const float* cvec_dir = nullptr);

bool hc_post_combine_moe_slots(__nv_bfloat16* hc_state, const float* moe_slots_f32,
                               const int32_t* slot_idx, int top_k, int experts,
                               const __nv_bfloat16* shared_out,
                               const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                               const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                               int hidden, int hc_count, float eps, cudaStream_t stream,
                               int32_t* q8_qs = nullptr, float* q8_ds = nullptr,
                               const float* cvec_dir = nullptr);

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream);

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream);

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream);

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope, cudaStream_t stream,
                       const int8_t* tree_depth_dev = nullptr,
                       const QsaDirectKvStore* kv_store = nullptr);

void qsa_qkv_prep_slots_bf16(const __nv_bfloat16* qg, int qg_row_stride,
                             const __nv_bfloat16* k_src, int k_row_stride,
                             const __nv_bfloat16* v_src, int v_row_stride, const float* q_norm_w,
                             const float* k_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int max_rows, int q_heads, int kv_heads,
                             int head_dim, int rotary_dim, float eps, float rope_theta,
                             bool apply_rope, cudaStream_t stream,
                             const QsaDirectKvStore* kv_store = nullptr,
                             const kernels::TreeSpec* slot_trees_dev = nullptr,
                             const int64_t* slot_rope_deltas_dev = nullptr);

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp = false);

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream);

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream);

void select_last_row_bf16(const __nv_bfloat16* src, const int32_t* active_rows_dev, int max_rows,
                          int cols, __nv_bfloat16* dst, cudaStream_t stream);

void compact_rows_u16(uint16_t* buf, int row_elems, const kernels::TreeCommit* commit_dev,
                      cudaStream_t stream);

void compact_batch_rows_u16(uint16_t* const* bufs_dev, int num_bufs, int row_elems,
                            const kernels::TreeCommit* commit_dev, cudaStream_t stream);

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream);

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream);

void copy_strided_bf16(const __nv_bfloat16* src, int src_row_stride, __nv_bfloat16* dst,
                       int dst_row_stride, int rows, int cols, cudaStream_t stream);

void zero_inactive_rows_bf16(__nv_bfloat16* rows_bf16, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int batch_rows, int cols, cudaStream_t stream);

void mask_inactive_router_rows(int32_t* top_idx, float* top_wts, int tokens, int top_k,
                               const int32_t* active_rows_dev, cudaStream_t stream);

void patch_batch_draft_tokens(int32_t* batch_tokens, int32_t* sampler_draft_tokens,
                              const kernels::SlotInput* slots_dev, int bucket_slots,
                              const int32_t* const* src_tokens_ptr_dev,
                              const int32_t* src_stride_dev, const int8_t* src_slot_idx_dev,
                              int max_rows, cudaStream_t stream);

void patch_batch_tree_specs(int32_t* batch_tokens, kernels::TreeSpec* dst_trees_dev,
                            const kernels::SlotInput* slots_dev, int bucket_slots,
                            const kernels::TreeSpec* const* src_trees_ptr_dev,
                            const int8_t* src_slot_idx_dev, int max_rows, cudaStream_t stream);

void apply_solo_step_args(const SoloStepArgs* args_dev, int64_t* dev_pos, int32_t* dev_ple_prev,
                          int ple_prev_cap, cudaStream_t stream);

void verify_accept_tree_topk_dev(const int32_t* topk_ids, const float* topk_vals, int top_k,
                                 const kernels::TreeSpec* tree_spec_dev,
                                 const SoloStepArgs* args_dev,
                                 kernels::head::AcceptResult* accept_out,
                                 kernels::TreeCommit* commit_out, int32_t* emitted_out,
                                 cudaStream_t stream);

}  // namespace seppia::models::hybrid_ops
