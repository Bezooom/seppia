#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "models/common/hybrid_ops.h"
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

using hybrid_ops::apply_imrope_neox_bf16;
using hybrid_ops::apply_solo_step_args;
using hybrid_ops::compact_batch_rows_u16;
using hybrid_ops::compact_rows_u16;
using hybrid_ops::copy_strided_bf16;
using hybrid_ops::gdn_compute_gates_strided;
using hybrid_ops::grouped_rms_norm_bf16;
using hybrid_ops::hc_post_combine;
using hybrid_ops::hc_post_combine_moe_slots;
using hybrid_ops::mask_inactive_router_rows;
using hybrid_ops::mtp_concat_eh_bf16;
using hybrid_ops::patch_batch_draft_tokens;
using hybrid_ops::patch_batch_tree_specs;
using hybrid_ops::q_extract_rmsnorm;
using hybrid_ops::qsa_qkv_prep_bf16;
using hybrid_ops::qsa_qkv_prep_slots_bf16;
using hybrid_ops::QsaDirectKvStore;
using hybrid_ops::scale_bf16_unpad;
using hybrid_ops::select_last_row_bf16;
using hybrid_ops::select_row_bf16;
using hybrid_ops::SoloStepArgs;
using hybrid_ops::SoloStepOut;
using hybrid_ops::split_cols_bf16;
using hybrid_ops::split_qkv_bf16;
using hybrid_ops::verify_accept_tree_topk_dev;
using hybrid_ops::zero_inactive_rows_bf16;

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream);

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
                int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream, const int8_t* tree_depth_dev = nullptr);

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
           storage == weights::Storage::q8_0 || storage == weights::Storage::fp8_e4m3 ||
           storage == weights::Storage::bf16;
}

void ple_uva_gather_dequant(weights::Storage storage, const void* table_dev,
                            const PleDeviceParams& params, const int32_t* tokens_dev,
                            const int32_t* prev_tokens_dev, const int8_t* tree_parent_dev,
                            int tokens, __nv_bfloat16* out_bf16, cudaStream_t stream);

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream);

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

void qsa_idx_prep_slots_bf16(const __nv_bfloat16* qk_src, int src_row_stride,
                             const float* q_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             const kernels::SlotInput* slots_dev, int bucket_slots, int max_rows,
                             int idx_q_heads, int idx_kv_heads, int head_dim, int rotary_dim,
                             float eps, float rope_theta, bool prepare_q, bool copy_k,
                             cudaStream_t stream,
                             const kernels::TreeSpec* slot_trees_dev = nullptr);

void mtp_gather_slot_hc(const __nv_bfloat16* pool, const int32_t* slot_ids_dev, int exec_slots,
                        int hc_dim, __nv_bfloat16* out, cudaStream_t stream);

void mtp_gather_step_tokens(const int32_t* draft_tokens_mat, int exec_slots, int stride,
                            int src_step, int32_t* out_step_toks, cudaStream_t stream);

void mtp_scatter_draft_step_tokens(const int32_t* step_toks, int exec_slots, int stride,
                                   int dst_step, int32_t* draft_tokens_mat, cudaStream_t stream);

void mtp_sample_batch_step_tokens(const int32_t* cand_ids, const float* cand_logits, int exec_slots,
                                  int k_elems, const float* temp_dev, const int32_t* top_k_dev,
                                  const float* top_p_dev, const uint64_t* seed_dev, int step_idx,
                                  int stride, int32_t* draft_tokens_mat, cudaStream_t stream);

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

enum class HcPrefillQuant : uint8_t {
    none = 0,
    fp8 = 1,
    int8 = 2,
};

struct HcReadPrefillArgs {
    __nv_bfloat16* hc_state = nullptr;
    const __nv_bfloat16* hc_state_ro = nullptr;
    int tokens = 0;
    int hidden = 0;
    int hc_count = 0;
    float eps = 1e-6f;
    const __nv_bfloat16* block_bf16 = nullptr;
    const __nv_bfloat16* moe_down_bf16 = nullptr;
    const float* moe_wts = nullptr;
    int moe_top_k = 0;
    const __nv_bfloat16* shared_out = nullptr;
    const __nv_bfloat16* shared_gate_logit = nullptr;
    const float* inject_in = nullptr;
    const float* cvec_dir = nullptr;
    const float* next_norm_w = nullptr;
    weights::Dense next_inject{};
    float* rs_out = nullptr;
    __nv_bfloat16* xn_bf16_out = nullptr;
    void* xq_out = nullptr;
    float* xs_out = nullptr;
    float* next_inject_out = nullptr;
    HcPrefillQuant quant_mode = HcPrefillQuant::none;
};
static_assert(std::is_trivially_copyable_v<HcReadPrefillArgs>);
static_assert(!std::is_polymorphic_v<HcReadPrefillArgs>);

bool supports_hc_read_prefill(int hidden, int hc_count) noexcept;

bool supports_hc_read_inject(const weights::Dense& w, int hc_count, int hidden) noexcept;

void hc_read_prefill(const HcReadPrefillArgs& args, cudaStream_t stream);

void hc_silu_div_quant(const __nv_bfloat16* raw_lo, int src_stride, void* lq_out, float* ls_out,
                       float* inject_out, int tokens, int lo_dim, int hc_count, bool merged_inject,
                       bool is_fp8, cudaStream_t stream);

bool supports_hc_up_pre_mix_prefill(const weights::Dense& w_up, int hidden, int hc_count,
                                    int hc_lowrank, const gpu::Facts& facts) noexcept;

void hc_up_pre_mix_prefill(const void* lo_q, const float* lo_s, const weights::Dense& w_up,
                           const __nv_bfloat16* hc_state, const float* rs, const float* norm_w,
                           __nv_bfloat16* mixed_out, int tokens, int hidden, int hc_count,
                           int hc_lowrank, cudaStream_t stream, uint16_t* taps = nullptr,
                           int num_taps = 0, int tap_slot = -1);

}  // namespace seppia::models::qwen4::kernels_q4
