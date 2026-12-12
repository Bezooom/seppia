#pragma once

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

struct Shape {
    int k_heads = 16;
    int v_heads = 32;
    int head_dim = 128;
    int conv_k = 4;
    float rms_eps = 1e-6f;
    HeadMap head_map = HeadMap::grouped;
    bool persist_state_l2 = false;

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
};
static_assert(std::is_trivially_copyable_v<CommitLayerDesc>);
static_assert(!std::is_polymorphic_v<CommitLayerDesc>);

void commit_conv_all_layers(const CommitLayerDesc* layers_dev, int num_layers, int channels,
                            int conv_k, const TreeCommit* commit_dev, int linear_count,
                            cudaStream_t stream);

void commit_rec_all_layers(const Shape& shape, const CommitLayerDesc* layers_dev, int num_layers,
                           const TreeCommit* commit_dev, int linear_count, cudaStream_t stream);

void commit_all_layers(const Shape& shape, const CommitLayerDesc* layers_dev, int num_layers,
                       const TreeCommit* commit_dev, int linear_count, cudaStream_t stream);

[[nodiscard]] std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept;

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
                            int head_dim, float eps, __nv_bfloat16* out, cudaStream_t stream);

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const __nv_bfloat16* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream);

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream);

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z,
                            const __nv_bfloat16* weight, int rows, int head_dim, float eps,
                            __nv_bfloat16* out, cudaStream_t stream);

bool rms_norm_gated_sigmoid_q8(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                               int rows, int head_dim, float eps, __nv_bfloat16* out,
                               int32_t* q8_qs, float* q8_ds, cudaStream_t stream);

void rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                    int z_row_stride, const float* weight, int tokens, int v_heads,
                                    int head_dim, float eps, __nv_bfloat16* out,
                                    cudaStream_t stream);

bool rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                       int z_row_stride, const float* weight, int tokens,
                                       int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                       int32_t* q8_qs, float* q8_ds, cudaStream_t stream);

namespace detail {

[[nodiscard]] bool device_pdl_enabled();

}  // namespace detail

}  // namespace seppia::kernels::gdn
