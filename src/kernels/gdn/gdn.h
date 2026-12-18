#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {

enum class HeadMap : uint8_t {
    grouped = 0,
    tiled = 1,
};

enum class GateAct : uint8_t {
    sigmoid = 0,
    silu = 1,
};

struct Shape {
    int k_heads = 16;
    int v_heads = 32;
    int head_dim = 128;
    int conv_k = 4;
    float rms_eps = 1e-6f;
    HeadMap head_map = HeadMap::grouped;
    bool persist_state_l2 = false;
    GateAct gate_act = GateAct::sigmoid;

    [[nodiscard]] constexpr int key_dim() const noexcept { return k_heads * head_dim; }
    [[nodiscard]] constexpr int value_dim() const noexcept { return v_heads * head_dim; }
    [[nodiscard]] constexpr int qkv_dim() const noexcept { return 2 * key_dim() + value_dim(); }
    [[nodiscard]] constexpr int v_per_k() const noexcept { return v_heads / k_heads; }
    [[nodiscard]] constexpr std::size_t conv_state_elems() const noexcept {
        return static_cast<std::size_t>(conv_k - 1) * static_cast<std::size_t>(qkv_dim());
    }
    [[nodiscard]] constexpr std::size_t recurrent_state_elems() const noexcept {
        return static_cast<std::size_t>(v_heads) * static_cast<std::size_t>(head_dim) *
               static_cast<std::size_t>(head_dim);
    }
};

void conv1d_silu(const __nv_bfloat16* x, const float* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots = nullptr, int commit_tokens = -1,
                 int snap_tokens = -1);

void conv1d_silu(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots = nullptr, int commit_tokens = -1,
                 int snap_tokens = -1);

void conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                         const float* state_in, float* state_out, __nv_bfloat16* out, int tokens,
                         int channels, int conv_k, cudaStream_t stream,
                         float* state_snapshots = nullptr, int commit_tokens = -1,
                         int snap_tokens = -1);

void conv1d_silu_deferred(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                          const float* state_in, __nv_bfloat16* out, __nv_bfloat16* conv_in_stash,
                          int tokens, int channels, int conv_k, const TreeSpec* tree_spec,
                          cudaStream_t stream);

void compute_gates(const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                   const float* dt_bias, int tokens, int v_heads, float* g_out, float* beta_out,
                   cudaStream_t stream, bool a_is_neg_exp = false);

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    float* out, int tokens, cudaStream_t stream, float* state_snapshots = nullptr,
                    int commit_tokens = -1, int snap_tokens = -1);

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    __nv_bfloat16* out, int tokens, cudaStream_t stream,
                    float* state_snapshots = nullptr, int commit_tokens = -1, int snap_tokens = -1);

void recurrent_step_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                           const float* g, const float* beta, const __half* state_in,
                           __half* state_out, float* out, int tokens, cudaStream_t stream,
                           __half* state_snapshots, int commit_tokens = -1, int snap_tokens = -1);

void recurrent_step_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                           const float* g, const float* beta, const __half* state_in,
                           __half* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                           __half* state_snapshots, int commit_tokens = -1, int snap_tokens = -1);

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, float* out, int tokens, cudaStream_t stream,
                          float* state_snapshots = nullptr, int commit_tokens = -1,
                          int snap_tokens = -1, int ba_stride = 0);

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                          float* state_snapshots = nullptr, int commit_tokens = -1,
                          int snap_tokens = -1, int ba_stride = 0);

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                                 float* state_out, float* out, int tokens, cudaStream_t stream,
                                 __half* state_snapshots, int commit_tokens = -1,
                                 int snap_tokens = -1, int ba_stride = 0);

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                                 float* state_out, __nv_bfloat16* out, int tokens,
                                 cudaStream_t stream, __half* state_snapshots,
                                 int commit_tokens = -1, int snap_tokens = -1, int ba_stride = 0);

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const __half* state_in,
                                 __half* state_out, float* out, int tokens, cudaStream_t stream,
                                 __half* state_snapshots, int commit_tokens = -1,
                                 int snap_tokens = -1, int ba_stride = 0);

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const __half* state_in,
                                 __half* state_out, __nv_bfloat16* out, int tokens,
                                 cudaStream_t stream, __half* state_snapshots,
                                 int commit_tokens = -1, int snap_tokens = -1, int ba_stride = 0);

bool recurrent_step_fused_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* state_in,
    float* state_out, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters, int tokens,
    cudaStream_t stream, __half* state_snapshots = nullptr, int commit_tokens = -1,
    int snap_tokens = -1, int ba_stride = 0);

bool recurrent_step_conv_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* qkv_raw, const float* conv_w, float* conv_state,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* state_in, float* state_out, const __nv_bfloat16* z,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    cudaStream_t stream);

bool recurrent_step_deferred_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* state_in,
    const __nv_bfloat16* z, int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs,
    float* q8_ds, int32_t* head_counters, int tokens, const TreeSpec* tree_spec,
    cudaStream_t stream, int ba_stride = 0);

struct DeferredBanks {
    float* conv_state[2] = {nullptr, nullptr};
    __nv_bfloat16* qkv_conv[2] = {nullptr, nullptr};
    __nv_bfloat16* conv_in[2] = {nullptr, nullptr};
    __nv_bfloat16* a[2] = {nullptr, nullptr};
    __nv_bfloat16* b[2] = {nullptr, nullptr};
    int qkv_stride = 0;
    int ba_stride = 0;
    const int32_t* cur_bank_dev = nullptr;
    const TreeCommit* prev_tree_commit = nullptr;
    const int32_t* prev_slot_offsets = nullptr;
    const int32_t* prev_slot_accepted = nullptr;
    const SlotTreeCommit* prev_slot_commits = nullptr;
};
static_assert(std::is_trivially_copyable_v<DeferredBanks>);
static_assert(!std::is_polymorphic_v<DeferredBanks>);

bool conv1d_recurrent_deferred_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, __nv_bfloat16* qkv_conv_stash, __nv_bfloat16* conv_in_stash,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* rec_state_in, const __nv_bfloat16* z, int z_stride,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    int tokens, const TreeSpec* tree_spec, cudaStream_t stream, int ba_stride = 0);

bool conv1d_recurrent_deferred_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, float* rec_state, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters, int tokens,
    const TreeSpec* tree_spec, const DeferredBanks& banks, cudaStream_t stream, int ba_stride = 0);

struct CommitLayerDesc {
    const __nv_bfloat16* qkv_conv = nullptr;
    const __nv_bfloat16* conv_in = nullptr;
    const __nv_bfloat16* a = nullptr;
    const __nv_bfloat16* b = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    float* conv_state = nullptr;
    float* rec_state = nullptr;
    int qkv_stride = 0;
    int ba_stride = 0;
    bool a_is_neg_exp = false;
    int64_t conv_slot_stride_elems = 0;
    int64_t rec_slot_stride_elems = 0;
};
static_assert(std::is_trivially_copyable_v<CommitLayerDesc>);
static_assert(!std::is_polymorphic_v<CommitLayerDesc>);

void commit_conv_all_layers(const CommitLayerDesc* layers_dev, int num_layers, int channels,
                            int conv_k, const TreeCommit* commit_dev, int linear_count,
                            cudaStream_t stream, const int32_t* linear_count_dev = nullptr);

void commit_rec_all_layers(const Shape& shape, const CommitLayerDesc* layers_dev, int num_layers,
                           const TreeCommit* commit_dev, int linear_count, cudaStream_t stream,
                           const int32_t* linear_count_dev = nullptr);

void commit_all_layers(const Shape& shape, const CommitLayerDesc* layers_dev, int num_layers,
                       const TreeCommit* commit_dev, int linear_count, cudaStream_t stream,
                       const int32_t* linear_count_dev = nullptr);

void conv1d_silu_slots(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                       float* conv_state_base, int64_t conv_slot_stride_elems, __nv_bfloat16* out,
                       const SlotInput* slots_dev, int bucket_slots, int channels, int conv_k,
                       cudaStream_t stream);

struct DeferredCommitInputs {
    const __nv_bfloat16* prev_qkv = nullptr;
    const __nv_bfloat16* prev_a = nullptr;
    const __nv_bfloat16* prev_b = nullptr;
    const int32_t* prev_slot_offsets = nullptr;
    const int32_t* prev_slot_accepted = nullptr;
    int prev_qkv_stride = 0;
    int prev_ba_stride = 0;
};
static_assert(std::is_trivially_copyable_v<DeferredCommitInputs>);
static_assert(!std::is_polymorphic_v<DeferredCommitInputs>);

void conv1d_silu_deferred_slots(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                                const float* conv_state_base, int64_t conv_slot_stride_elems,
                                __nv_bfloat16* out, __nv_bfloat16* conv_in_stash,
                                const SlotInput* slots_dev, int bucket_slots, int channels,
                                int conv_k, cudaStream_t stream);

void conv1d_silu_deferred_slots(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                                float* conv_state_base, int64_t conv_slot_stride_elems,
                                __nv_bfloat16* out, __nv_bfloat16* conv_in_stash,
                                const SlotInput* slots_dev, int bucket_slots, int channels,
                                int conv_k, const __nv_bfloat16* prev_conv_in,
                                const int32_t* prev_slot_offsets,
                                const int32_t* prev_slot_accepted, cudaStream_t stream);

void recurrent_step_slots(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, float* rec_state_base,
                          int64_t rec_slot_stride_elems, __nv_bfloat16* out,
                          const SlotInput* slots_dev, int bucket_slots, cudaStream_t stream,
                          int ba_stride = 0);

bool recurrent_step_fused_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, cudaStream_t stream, int ba_stride = 0);

bool recurrent_step_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, cudaStream_t stream,
    int ba_stride = 0);

bool recurrent_step_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, cudaStream_t stream,
    int ba_stride, const DeferredCommitInputs& deferred);

bool conv1d_recurrent_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_base, int64_t conv_slot_stride_elems, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, cudaStream_t stream,
    int ba_stride = 0, const TreeSpec* slot_trees = nullptr);

bool conv1d_recurrent_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    int64_t conv_slot_stride_elems, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, const DeferredBanks& banks,
    cudaStream_t stream, int ba_stride = 0, const TreeSpec* slot_trees = nullptr);

void commit_conv_all_layers_slots(const CommitLayerDesc* layers_dev, int num_layers, int channels,
                                  int conv_k, const SlotInput* slots_dev,
                                  const int32_t* slot_accepted_dev, int bucket_slots,
                                  cudaStream_t stream,
                                  const SlotTreeCommit* slot_commits_dev = nullptr);

void commit_rec_all_layers_slots(const Shape& shape, const CommitLayerDesc* layers_dev,
                                 int num_layers, const SlotInput* slots_dev,
                                 const int32_t* slot_accepted_dev, int bucket_slots,
                                 cudaStream_t stream,
                                 const SlotTreeCommit* slot_commits_dev = nullptr);

void commit_all_layers_slots(const Shape& shape, const CommitLayerDesc* layers_dev, int num_layers,
                             const SlotInput* slots_dev, const int32_t* slot_accepted_dev,
                             int bucket_slots, cudaStream_t stream,
                             const SlotTreeCommit* slot_commits_dev = nullptr);

[[nodiscard]] std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept;

struct PrefillConvArgs {
    const __nv_bfloat16* qkv = nullptr;
    int qkv_stride = 0;
    const float* conv_w = nullptr;
    const float* conv_state_in = nullptr;
    float* conv_state_out = nullptr;
    const __nv_bfloat16* a = nullptr;
    const __nv_bfloat16* b = nullptr;
    int ba_stride = 0;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    bool a_is_neg_exp = false;
    const float* state_in = nullptr;
    float* state_out = nullptr;
    __nv_bfloat16* out = nullptr;
    int tokens = 0;
    int sms = 0;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<PrefillConvArgs>);
static_assert(!std::is_polymorphic_v<PrefillConvArgs>);

[[nodiscard]] std::size_t prefill_conv_workspace_bytes(const Shape& shape, int tokens) noexcept;

void prefill_conv(const Shape& shape, const PrefillConvArgs& args, cudaStream_t stream);

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace = nullptr, std::size_t workspace_bytes = 0);

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace = nullptr,
             std::size_t workspace_bytes = 0);

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const __half* state_in, __half* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace = nullptr, std::size_t workspace_bytes = 0);

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const __half* state_in, __half* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace = nullptr,
             std::size_t workspace_bytes = 0);

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const float* weight, int rows,
                            int head_dim, float eps, __nv_bfloat16* out, cudaStream_t stream,
                            GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const __nv_bfloat16* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream, GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream, GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z,
                            const __nv_bfloat16* weight, int rows, int head_dim, float eps,
                            __nv_bfloat16* out, cudaStream_t stream,
                            GateAct gate_act = GateAct::sigmoid);

bool rms_norm_gated_sigmoid_q8(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                               int rows, int head_dim, float eps, __nv_bfloat16* out,
                               int32_t* q8_qs, float* q8_ds, cudaStream_t stream,
                               GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                    int z_row_stride, const float* weight, int tokens, int v_heads,
                                    int head_dim, float eps, __nv_bfloat16* out,
                                    cudaStream_t stream, GateAct gate_act = GateAct::sigmoid);

bool rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                       int z_row_stride, const float* weight, int tokens,
                                       int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                       int32_t* q8_qs, float* q8_ds, cudaStream_t stream,
                                       GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid_quant_fp8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                      int z_row_stride, const float* weight, int tokens,
                                      int padded_tokens, int v_heads, int head_dim, float eps,
                                      uint8_t* out_fp8, float* out_scales, cudaStream_t stream,
                                      GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid_quant_int8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                       int z_row_stride, const float* weight, int tokens,
                                       int v_heads, int head_dim, float eps, int8_t* out_i8,
                                       float* out_scales, cudaStream_t stream,
                                       GateAct gate_act = GateAct::sigmoid);

}  // namespace seppia::kernels::gdn
