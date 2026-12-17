#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "models/qwen4/arch.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream);

bool grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream,
                           int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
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

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope, cudaStream_t stream,
                       const int8_t* tree_depth_dev = nullptr,
                       const QsaDirectKvStore* kv_store = nullptr);

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream, const int8_t* tree_depth_dev = nullptr);

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp = false);

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream);

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream);

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream,
                                 float* state_snapshots = nullptr, int commit_tokens = -1,
                                 int snap_tokens = -1);

void ple_dilated_conv1d_silu_add_deferred(const __nv_bfloat16* x_norm,
                                          const __nv_bfloat16* gated_val, const float* conv_w,
                                          const float* state_in, __nv_bfloat16* hc_state,
                                          __nv_bfloat16* conv_in_stash, int tokens, int channels,
                                          int conv_k, int dilation,
                                          const kernels::TreeSpec* tree_spec, cudaStream_t stream);

void ple_dilated_conv1d_commit(const __nv_bfloat16* conv_in_stash, float* state, int channels,
                               const kernels::TreeCommit* commit_dev, int linear_count,
                               cudaStream_t stream, const int32_t* linear_count_dev = nullptr);

struct PleDeviceParams {
    uint64_t multipliers[k_max_ple_ngram];
    uint32_t head_vocab_sizes[k_max_ple_heads];
    uint32_t head_offsets[k_max_ple_heads];
    uint64_t total_rows;
    int ngram_size;
    int heads_per_ngram;
    int n_heads;
    int head_dim;
    int32_t eos_token_id;
    int32_t fallback_token_id;
    float fp8_scale = 1.0f;
};
static_assert(std::is_trivially_copyable_v<PleDeviceParams>);
static_assert(!std::is_polymorphic_v<PleDeviceParams>);

constexpr bool supports_ple_uva_storage(weights::Storage storage) noexcept {
    return storage == weights::Storage::iq4_nl || storage == weights::Storage::q4_1 ||
           storage == weights::Storage::q8_0 || storage == weights::Storage::fp8_e4m3;
}

void ple_uva_gather_dequant(weights::Storage storage, const void* table_dev,
                            const PleDeviceParams& params, const int32_t* tokens_dev,
                            const int32_t* prev_tokens_dev, const int8_t* tree_parent_dev,
                            int tokens, __nv_bfloat16* out_bf16, cudaStream_t stream);

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream);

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

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream);

void ple_dilated_conv1d_slots(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                              const float* conv_w, float* state_base,
                              int64_t state_slot_stride_elems, __nv_bfloat16* hc_state,
                              const kernels::SlotInput* slots_dev, int bucket_slots, int channels,
                              int conv_k, int dilation, cudaStream_t stream);

void ple_dilated_conv1d_deferred_slots(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                       const float* conv_w, const float* state_base,
                                       int64_t state_slot_stride_elems, __nv_bfloat16* hc_state,
                                       __nv_bfloat16* conv_in_stash,
                                       const kernels::SlotInput* slots_dev, int bucket_slots,
                                       int channels, int conv_k, int dilation, cudaStream_t stream,
                                       const kernels::TreeSpec* slot_trees_dev = nullptr);

void ple_dilated_conv1d_commit_slots(const __nv_bfloat16* conv_in_stash, float* state_base,
                                     int64_t state_slot_stride_elems, int channels,
                                     const kernels::SlotInput* slots_dev,
                                     const int32_t* slot_accepted_dev, int bucket_slots,
                                     cudaStream_t stream,
                                     const kernels::SlotTreeCommit* slot_commits_dev = nullptr);

void ple_uva_gather_dequant_slots(weights::Storage storage, const void* table_dev,
                                  const PleDeviceParams& params, const int32_t* tokens_dev,
                                  const int32_t* slot_prev_tokens_dev, int prev_stride_elems,
                                  const kernels::SlotInput* slots_dev, int bucket_slots,
                                  int max_rows, __nv_bfloat16* out_bf16, cudaStream_t stream,
                                  const kernels::TreeSpec* slot_trees_dev = nullptr);

void qsa_qkv_prep_slots_bf16(const __nv_bfloat16* qg, int qg_row_stride,
                             const __nv_bfloat16* k_src, int k_row_stride,
                             const __nv_bfloat16* v_src, int v_row_stride, const float* q_norm_w,
                             const float* k_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int max_rows, int q_heads, int kv_heads,
                             int head_dim, int rotary_dim, float eps, float rope_theta,
                             bool apply_rope, cudaStream_t stream,
                             const QsaDirectKvStore* kv_store = nullptr,
                             const kernels::TreeSpec* slot_trees_dev = nullptr);

void qsa_idx_prep_slots_bf16(const __nv_bfloat16* qk_src, int src_row_stride,
                             const float* q_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             const kernels::SlotInput* slots_dev, int bucket_slots, int max_rows,
                             int idx_q_heads, int idx_kv_heads, int head_dim, int rotary_dim,
                             float eps, float rope_theta, bool prepare_q, bool copy_k,
                             cudaStream_t stream,
                             const kernels::TreeSpec* slot_trees_dev = nullptr);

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
    int32_t pad = 0;
};
static_assert(std::is_trivially_copyable_v<SoloStepArgs>);
static_assert(!std::is_polymorphic_v<SoloStepArgs>);

struct SoloStepOut {
    kernels::head::AcceptResult accept{};
    int32_t emitted[k_max_decode_m]{};
};
static_assert(std::is_trivially_copyable_v<SoloStepOut>);
static_assert(!std::is_polymorphic_v<SoloStepOut>);

void apply_solo_step_args(const SoloStepArgs* args_dev, int64_t* dev_pos, int32_t* dev_ple_prev,
                          int ple_prev_cap, cudaStream_t stream);

void verify_accept_tree_topk_dev(const int32_t* topk_ids, const float* topk_vals, int top_k,
                                 const kernels::TreeSpec* tree_spec_dev,
                                 const SoloStepArgs* args_dev,
                                 kernels::head::AcceptResult* accept_out,
                                 kernels::TreeCommit* commit_out, int32_t* emitted_out,
                                 cudaStream_t stream);

inline constexpr int k_hc_norm_down_max_tokens = 16;

struct HcWriteSpec {
    void* hc_state = nullptr;
    const float* inject_w = nullptr;
    bool hc_state_is_f32 = false;
    const __nv_bfloat16* shared_out = nullptr;
    const void* shared_gate_logit = nullptr;
    bool shared_gate_is_f32 = false;
    const float* cvec_dir = nullptr;
};
static_assert(std::is_trivially_copyable_v<HcWriteSpec>);
static_assert(!std::is_polymorphic_v<HcWriteSpec>);

bool supports_hc_norm_down_fp8(int tokens, int hidden, int hc_lowrank, const weights::Dense& down,
                               const weights::Dense* inject) noexcept;

void hc_norm_down_fp8(const __nv_bfloat16* hc_state, int tokens, int hidden, int hc_lowrank,
                      const float* hc_norm, const weights::Dense& down,
                      const weights::Dense* inject, float eps, __nv_bfloat16* xn_out,
                      __nv_bfloat16* lo_out, float* inject_out,
                      const kernels::dense::Fp8A16Workspace& ws, const gpu::Facts& facts,
                      const gpu::Paths& paths, cudaStream_t stream);

void hc_mix_fp8(const __nv_bfloat16* lo_bf16, const __nv_bfloat16* xn_bf16, int tokens,
                const weights::Dense& w_up, __nv_bfloat16* mixed_out,
                const kernels::dense::Fp8A16Workspace& ws, const gpu::Facts& facts,
                const gpu::Paths& paths, cudaStream_t stream, uint16_t* taps = nullptr,
                int num_taps = 0, int tap_slot = -1);

void hc_write_fp8(const __nv_bfloat16* x_bf16, int tokens, const weights::Dense& w_proj,
                  const HcWriteSpec& spec, const kernels::dense::Fp8A16Workspace& ws,
                  const gpu::Facts& facts, const gpu::Paths& paths, cudaStream_t stream);

}  // namespace seppia::models::qwen4::kernels_q4
