#pragma once

#include "core/math.h"
#include "kernels/common/slot_input.h"
#include "seppia/edit_visit.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace seppia::kernels::dense {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_mxfp8_lt_min_m = 16;
inline constexpr int k_mxfp8_lt_mid_min_m = 48;
inline constexpr int k_mxfp8_lt_wide_min_m = 96;
inline constexpr int k_max_batch_decode_m = 32;
inline constexpr int k_small_gemm_max_m = 48;
inline constexpr int k_max_mix_blocks = 5;
inline constexpr int k_max_mix_queries = 4;
inline constexpr int k_max_gates = 3;
inline constexpr int k_gate_rank = 64;
inline constexpr int k_head_hidden = 2304;
inline constexpr int k_gemv_topk_max_k = 32;
inline constexpr int k_gemv_topk_max_blocks = 2048;

struct WorkspaceBytes {
    std::size_t scratch_bytes = 0;
    std::size_t counter_bytes = 0;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    uint32_t* counters = nullptr;
    std::size_t counter_bytes = 0;
};

WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths, int max_m,
                               int experts = 128);

void proj(const void* xin_bf16, int m, const weights::Dense& w, const int* segments, int nseg,
          float* out, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void proj_conv(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
               float* conv_state, float* out, float* conv_hist, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream);

void proj_conv_tree(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
                    float* conv_state, float* out, float* conv_hist, const uint8_t* tree_mask,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void head(const void* x_bf16, int m, const weights::Dense& w, float* out, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream);

bool supports_gemv(const weights::Dense& w, int rows) noexcept;

bool supports_native_wide_gemv(const weights::Dense& w, int rows) noexcept;

void gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out,
          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void gemv_bf16(const void* x_bf16, int m, int k, const weights::Dense& w, void* out_bf16,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void gemv_bf16_wide(const void* x_bf16, int m, int cols, const weights::Dense& w, void* out_bf16,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

bool supports_small_gemm_q8(const weights::Dense& w, int m) noexcept;

std::size_t small_gemm_q8_scratch_bytes(int m, int cols) noexcept;

void prepare_small_gemm_q8(const void* x_bf16, int m, int cols, bool needs_sum, void* ws,
                           std::size_t ws_bytes, Stream stream);

void small_gemm_bf16(const void* x_bf16, int m, int cols, const weights::Dense& w, void* out_bf16,
                     void* ws, std::size_t ws_bytes, bool x_q8_ready, const gpu::Facts& facts,
                     const gpu::Paths& paths, Stream stream);

bool supports_small_gemm_gated_mix(const weights::Dense& down_w, const weights::Dense& up_w, int m,
                                   int silu_rows, int tail_rows, int groups,
                                   int group_dim) noexcept;

std::size_t small_gemm_gated_mix_scratch_bytes(int m, int in_cols, int down_rows,
                                               int silu_rows) noexcept;

void small_gemm_gated_mix(const void* xn_bf16, int m, int in_cols, const weights::Dense& down_w,
                          const weights::Dense& up_w, int silu_rows, int tail_rows, int groups,
                          int group_dim, float pre_scale, float tail_scale, float* tail_out,
                          void* out_bf16, void* tap_out, std::size_t tap_row_elems,
                          std::size_t tap_col_offset, void* ws, std::size_t ws_bytes,
                          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                          int q8_out_slot = -1);

bool supports_bf16_row1_dot(const weights::Dense& w) noexcept;

void bf16_row1_dot(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16,
                   Stream stream);

struct MxMmaWorkspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
};

bool supports_mx_mma(const weights::Dense& w, int m, const gpu::Facts& facts,
                     const gpu::Paths& paths) noexcept;

bool supports_mx_mma_pair(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                          const gpu::Facts& facts, const gpu::Paths& paths) noexcept;

std::size_t mx_mma_scratch_bytes(int rows, int cols, int m, const gpu::Facts& facts,
                                 bool pair_rows = false) noexcept;

void mx_mma_bf16(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16,
                 const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                 const MxMmaWorkspace& ws = {});

void mx_mma_gate_up_bf16(const void* x_bf16, int m, const weights::Dense& w_gate,
                         const weights::Dense& w_up, void* out_bf16, const gpu::Facts& facts,
                         const gpu::Paths& paths, Stream stream,
                         const MxMmaWorkspace& ws = {});

bool supports_block_gemm_120a(const weights::Dense& w, int m, const gpu::Facts& facts,
                              const gpu::Paths& paths) noexcept;

std::size_t block_gemm_120a_scratch_bytes(const weights::Dense& w, int m) noexcept;

void block_gemm_120a(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16, void* ws,
                     std::size_t ws_bytes, const gpu::Facts& facts, const gpu::Paths& paths,
                     Stream stream);

struct Q8Scratch {
    int32_t* qs = nullptr;
    float* ds = nullptr;
};

constexpr std::size_t q8_1_scratch_bytes(int m, int cols) noexcept {
    if (m <= 0 || cols <= 0 || (cols & 31) != 0) return 0;
    const std::size_t total_blocks = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols >> 5);
    const std::size_t qs_b = math::align_up(total_blocks * 8u * sizeof(int32_t), std::size_t{256});
    const std::size_t ds_b = math::align_up(total_blocks * 2u * sizeof(float), std::size_t{256});
    return qs_b + ds_b;
}

inline Q8Scratch bind_q8_1_scratch(void* base, std::size_t bytes, int m, int cols) noexcept {
    const std::size_t need = q8_1_scratch_bytes(m, cols);
    if (base == nullptr || need == 0 || bytes < need) return Q8Scratch{};
    const std::size_t total_blocks = static_cast<std::size_t>(m) * static_cast<std::size_t>(cols >> 5);
    const std::size_t qs_b = math::align_up(total_blocks * 8u * sizeof(int32_t), std::size_t{256});
    auto* p = static_cast<std::byte*>(base);
    return Q8Scratch{reinterpret_cast<int32_t*>(p), reinterpret_cast<float*>(p + qs_b)};
}

constexpr bool is_native_format(weights::DenseFormat fmt) noexcept {
    return fmt == weights::DenseFormat::bf16 || fmt == weights::DenseFormat::fp8 ||
           fmt == weights::DenseFormat::int8;
}

constexpr bool q8_1_needs_sum(weights::DenseFormat fmt) noexcept {
    return weights::dense_spec(fmt).needs_q8_sum;
}

struct SiluQ8Spec {
    int silu_rows = 0;
    int tail_rows = 0;
    float pre_scale = 1.0f;
    float tail_scale = 2.0f;
    int q8_in_slot = 0;
    int q8_out_slot = 1;
};
static_assert(std::is_trivially_copyable_v<SiluQ8Spec>);
static_assert(!std::is_polymorphic_v<SiluQ8Spec>);

Q8Scratch q8_1_scratch(int slot = 0);

void q8_1_prewarm_scratch(Stream stream);

bool can_prepare_q8_1(const weights::Dense& w, int m) noexcept;

void prepare_q8_1(const void* x_bf16, int m, int cols, bool needs_sum, Stream stream,
                  int slot = 0);

void gemv_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w,
                        void* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths,
                        Stream stream, int q8_slot = 0);

void gemv_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w,
                        void* out_bf16, const Q8Scratch& q8, const gpu::Facts& facts,
                        const gpu::Paths& paths, Stream stream);

bool can_gemv_silu_q8(const weights::Dense& w, int m, int silu_rows, int tail_rows,
                      bool require_q8_out = false) noexcept;

void gemv_silu_q8(const void* x_bf16, int m, int cols, const weights::Dense& w,
                  const SiluQ8Spec& spec, bool x_q8_ready, void* silu_bf16_out, float* tail_out,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct GatedMixSpec {
    int groups = 0;
    int group_dim = 0;
    int q8_in_slot = 1;
    int q8_out_slot = 0;
    bool emit_q8 = false;
    void* tap_out = nullptr;
    std::size_t tap_row_elems = 0;
    std::size_t tap_col_offset = 0;
};
static_assert(std::is_trivially_copyable_v<GatedMixSpec>);
static_assert(!std::is_polymorphic_v<GatedMixSpec>);

bool can_gemv_gated_mix(const weights::Dense& w, int m, int groups, int group_dim) noexcept;

void gemv_gated_mix(const void* x_bf16, const void* xn_bf16, int m, int cols,
                    const weights::Dense& w, const GatedMixSpec& spec, bool x_q8_ready,
                    void* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths,
                    Stream stream);

bool supports_gemv_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up,
                          int m) noexcept;

bool can_gemv_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up, int m) noexcept;

bool gemv_swiglu_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w_gate,
                               const weights::Dense& w_up, void* out_bf16, const gpu::Facts& facts,
                               const gpu::Paths& paths, Stream stream, int q8_in_slot = 0,
                               int q8_out_slot = -1);

inline constexpr int k_fp8_a16_max_m = 32;

struct Fp8A16Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<Fp8A16Workspace>);
static_assert(!std::is_polymorphic_v<Fp8A16Workspace>);

struct SigmoidGateSpec {
    void* dst = nullptr;
    const void* gate_logit = nullptr;
    int gate_stride = 1;
    int ld = 0;
    bool dst_is_f32 = true;
    bool gate_is_f32 = true;
    bool add_to_dst = false;
};
static_assert(std::is_trivially_copyable_v<SigmoidGateSpec>);
static_assert(!std::is_polymorphic_v<SigmoidGateSpec>);

struct ResidualSpec {
    void* dst = nullptr;
    const float* stream_weights = nullptr;
    int stream_count = 1;
    bool dst_is_f32 = false;
    const void* add_bf16 = nullptr;
    const void* add_gate_logit = nullptr;
    bool add_gate_is_f32 = false;
    const float* bias_vec = nullptr;
};
static_assert(std::is_trivially_copyable_v<ResidualSpec>);
static_assert(!std::is_polymorphic_v<ResidualSpec>);

bool supports_fp8_a16(const weights::Dense& w, int m) noexcept;

std::size_t fp8_a16_scratch_bytes(int rows, int cols, int m, const gpu::Facts& facts,
                                  bool pair_rows = false) noexcept;

void fp8_a16_bf16(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16, int out_ld,
                  const Fp8A16Workspace& ws, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream);

void fp8_a16_f32(const void* x_bf16, int m, const weights::Dense& w, float* out_f32, int out_ld,
                 bool round_to_bf16, float logit_softcap, const Fp8A16Workspace& ws,
                 const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void fp8_a16_swiglu_bf16(const void* x_bf16, int m, const weights::Dense& w_gate,
                         const weights::Dense& w_up, void* out_bf16, int out_ld,
                         const Fp8A16Workspace& ws, const gpu::Facts& facts,
                         const gpu::Paths& paths, Stream stream);

void fp8_a16_silu_tail(const void* x_bf16, int m, const weights::Dense& w, const SiluQ8Spec& spec,
                       void* silu_bf16_out, float* tail_out, const Fp8A16Workspace& ws,
                       const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void fp8_a16_sigmoid_gate_add(const void* x_bf16, int m, const weights::Dense& w,
                              const SigmoidGateSpec& spec, const Fp8A16Workspace& ws,
                              const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void fp8_a16_gated_mix(const void* x_bf16, const void* xn_bf16, int m, const weights::Dense& w,
                       const GatedMixSpec& spec, void* out_bf16, const Fp8A16Workspace& ws,
                       const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void fp8_a16_scaled_residual_add(const void* x_bf16, int m, const weights::Dense& w,
                                 const ResidualSpec& spec, const Fp8A16Workspace& ws,
                                 const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

constexpr int gemv_topk_blocks(int valid_rows) noexcept {
    if (valid_rows <= 0) return 0;
    const int tiles = (valid_rows + 63) / 64;
    return tiles < k_gemv_topk_max_blocks ? tiles : k_gemv_topk_max_blocks;
}

bool supports_gemv_topk(const weights::Dense& w, int m, int top_k) noexcept;

void gemv_topk(const void* x_bf16, int m, int k, const weights::Dense& w, int valid_rows, int top_k,
               float* stage_vals, int32_t* stage_ids, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream);

void dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream, int max_source_rows = 0);

void dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales, Stream stream);

void dequant_int8_rows(const weights::Dense& w, int8_t* out_i8, float* out_scales, Stream stream);

struct W8A8Gemm {
    const void* x_i8 = nullptr;
    int ldx = 0;
    const void* w_i8 = nullptr;
    int ldw = 0;
    const float* x_scales = nullptr;
    const float* w_scales = nullptr;
    void* y_bf16 = nullptr;
    int ldy = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    bool w_sign_mag = false;
};
static_assert(std::is_trivially_copyable_v<W8A8Gemm>);
static_assert(!std::is_polymorphic_v<W8A8Gemm>);

bool supports_w8a8_gemm(int m, int n, int k, int ldx, int ldw, int ldy,
                        const gpu::Facts& facts) noexcept;

void w8a8_gemm(const W8A8Gemm& args, const gpu::Facts& facts, Stream stream);

struct Q8TcGemm {
    const void* x_i8 = nullptr;
    const float* x_d = nullptr;
    const weights::Dense* w = nullptr;
    void* y_bf16 = nullptr;
    int ldy = 0;
    int m = 0;
};
static_assert(std::is_trivially_copyable_v<Q8TcGemm>);
static_assert(!std::is_polymorphic_v<Q8TcGemm>);

bool supports_q8_tc_gemm_shape(const weights::Dense& w, const gpu::Facts& facts) noexcept;

bool supports_q8_tc_gemm(const weights::Dense& w, int m, const gpu::Facts& facts) noexcept;

void quantize_act_q8_tc(const void* x_bf16, int m, int k, int8_t* out_i8, float* out_d,
                        Stream stream);

void q8_tc_gemm(const Q8TcGemm& args, const gpu::Facts& facts, Stream stream);

void quantize_fp8_rows(const void* w_bf16, int rows, int cols, void* out_fp8, float* out_scales,
                       Stream stream);

void quantize_int8_rows(const void* w_bf16, int rows, int cols, void* out_int8, float* out_scales,
                        Stream stream);

void split_q8_0(const void* src_raw, std::size_t num_blocks, void* dst_qs, void* dst_ds,
                Stream stream);

void pack_bf16_to_q8_0(const void* src_bf16, int rows, int cols, void* dst_raw, Stream stream);

constexpr bool s8tc_supports_format(weights::DenseFormat fmt) noexcept {
    return weights::dense_spec(fmt).s8tc_tile_bytes > 0;
}

constexpr std::size_t s8tc_tile_bytes(weights::DenseFormat fmt) noexcept {
    return weights::dense_spec(fmt).s8tc_tile_bytes;
}

constexpr std::size_t s8tc_matrix_bytes(weights::DenseFormat fmt, int rows, int cols) noexcept {
    const weights::FormatSpec spec = weights::dense_spec(fmt);
    if (spec.s8tc_tile_bytes == 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0 ||
        (cols % spec.qk) != 0) {
        return 0;
    }
    const std::size_t row_tiles = (static_cast<std::size_t>(rows) + 15u) / 16u;
    const std::size_t col_tiles = static_cast<std::size_t>(cols / 32);
    if (row_tiles > (std::numeric_limits<std::size_t>::max() / spec.s8tc_tile_bytes) / col_tiles) {
        return 0;
    }
    return row_tiles * col_tiles * spec.s8tc_tile_bytes;
}

void repack_to_s8tc(const void* src_raw, weights::DenseFormat fmt, int rows, int cols,
                    void* dst_tiles, Stream stream);

bool exl3_supports_gemv(const weights::Dense& w, int rows) noexcept;

constexpr int exl3_gemv_topk_blocks(const weights::Dense& w, int valid_rows) noexcept {
    if (w.strip_map != nullptr) return w.map_strips > 0 ? w.map_strips : 0;
    if (valid_rows <= 0 || w.rows <= 0) return 0;
    const int strips = (valid_rows + 127) / 128;
    const int max_strips = w.rows / 128;
    return strips < max_strips ? strips : max_strips;
}

bool exl3_supports_gemv_topk(const weights::Dense& w, int m, int top_k) noexcept;

std::size_t exl3_gemv_scratch_bytes(int m, const weights::Dense& w, int sms = 0,
                                    int valid_vocab = 0) noexcept;

std::size_t exl3_dequant_fp8_stage_bytes(const weights::Dense& w) noexcept;

void exl3_gemv_topk(const void* x_bf16, int m, const weights::Dense& w, int valid_vocab, int top_k,
                    float* stage_vals, int32_t* stage_ids, void* ws, std::size_t ws_bytes, int sms,
                    Stream stream, const void* bias_f16 = nullptr);

void exl3_repack_strips(const void* src, void* dst, int rows, int cols, int bits, Stream stream);

void exl3_repack_strips_batched(const void* src, void* dst, int count, int rows, int cols, int bits,
                                Stream stream);

void exl3_gemv(const void* x_bf16, int m, const weights::Dense& w, float* out_f32, void* out_bf16,
               void* ws, std::size_t ws_bytes, int sms, Stream stream,
               const void* bias_f16 = nullptr);

void exl3_dequant_rows_bf16(const weights::Dense& w, void* out_bf16, Stream stream);

void exl3_dequant_rows_f32(const weights::Dense& w, float* out_f32, Stream stream);

void exl3_dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales,
                           void* stage_bf16, std::size_t stage_bytes, Stream stream);

void exl3_dequant_int8_rows(const weights::Dense& w, int8_t* out_i8, float* out_scales,
                            void* stage_bf16, std::size_t stage_bytes, Stream stream);

void exl3_quant_f32_to_split_q8_0(const float* src_f32, int rows, int cols, void* dst_qs,
                                  void* dst_ds, uint32_t* bad_cnt_dev, Stream stream);

void exl3_quant_bf16_to_split_q8_0(const void* src_bf16, int rows, int cols, void* dst_qs,
                                   void* dst_ds, uint32_t* bad_cnt_dev, Stream stream);

void exl3_transcode_dense_chunked(const weights::Dense& src_exl3, void* dst_qs, void* dst_ds,
                                  float* f32_stage, std::size_t f32_stage_bytes,
                                  uint32_t* bad_cnt_dev, Stream stream);

struct MixRowCopy {
    const float* src = nullptr;
    int64_t src_stride = 0;
    float* dst = nullptr;
    int64_t dst_stride = 0;
    int cols = 0;
};

struct Mix {
    const float* const* blocks = nullptr;
    int nblocks = 0;
    const float* base = nullptr;
    const float* write = nullptr;
    edit::Visit visit{};
    float* partial_out = nullptr;
    const float* queries = nullptr;
    int queries_count = 1;
    const float* norm_w = nullptr;
    void* out_bf16 = nullptr;
    float* out_f32 = nullptr;
    void* new_bf16 = nullptr;
    int64_t new_bf16_stride = 0;
    void* out_copy = nullptr;
    int64_t out_copy_stride = 0;
    MixRowCopy copies[2]{};
    int m = 1;
    int hidden = 2304;
};

void mix(const Mix& args, const gpu::Paths& paths, Stream stream);

void mix_pair(const Mix& primary, const Mix& msg, const gpu::Paths& paths, Stream stream);

void embed(const int64_t* tokens, int m, const void* table_bf16, int vocab_rows,
           const float* norm_w, float* out, const gpu::Paths& paths, Stream stream,
           int hidden = 2304);

void embed(const int64_t* tokens, int m, const weights::Dense& table, const float* norm_w,
           float* out, const gpu::Paths& paths, Stream stream);

struct Gates {
    const float* h = nullptr;
    bool h_shared = false;
    const float* msg = nullptr;
    int num_gates = 1;
    int m = 1;
    const void* w_down = nullptr;
    const void* w_forget = nullptr;
    const void* w_gain = nullptr;
    const float* w_down_scales = nullptr;
    const float* w_forget_scales = nullptr;
    const float* w_gain_scales = nullptr;
    weights::DenseFormat weight_format = weights::DenseFormat::bf16;
    const float* norm_w = nullptr;
    void* out_bf16 = nullptr;
    float* out_f32 = nullptr;
    int hidden = 2304;
    Workspace workspace{};
};

void gates(const Gates& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct Router {
    const void* x_bf16 = nullptr;
    int m = 1;
    const void* w_bf16 = nullptr;
    const float* bias = nullptr;
    int* idx = nullptr;
    float* wts = nullptr;
    int hidden = 2304;
    int experts = 128;
    int top_k = 8;
    Workspace workspace{};
    RouterScore score = RouterScore::sigmoid;
    float routed_scaling_factor = 1.0f;
    const float* bias_alt = nullptr;
    const uint8_t* alt_bias_mask = nullptr;
    const void* extra_row_w_bf16 = nullptr;
    void* extra_row_out_bf16 = nullptr;
};

void router(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void mix_router(const Mix& mix_args, const Router& router_args, const gpu::Facts& facts,
                const gpu::Paths& paths, Stream stream);

void mix_pair_gates(const Mix& primary, const Mix& msg, const Gates& gate_args,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void mix_gate_router(const Mix& mix_args, const Gates& gate_args, const Router& router_args,
                     const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct GateRows {
    const float* h[k_max_gates]{};
    const float* msg[k_max_gates]{};
};

void rms_norm(const float* x, const float* norm_w, int rows, int cols, void* out_bf16,
              float* out_f32, Stream stream);

void static_conv(const void* x_bf16, int ld, int tokens, int cols, const float* w,
                 const float* state, float* out, Stream stream);

void conv_state_update(float* state, const void* x_bf16, int ld, int tokens, int cols,
                       Stream stream);

void static_conv_slots(const void* x_bf16, int ld, int cols, const float* w, float* state_base,
                       int64_t state_slot_stride_elems, const SlotInput* slots_dev,
                       int bucket_slots, bool update_state, float* out, Stream stream);

void conv_state_commit_slots(const void* x_bf16, int ld, int cols, float* state_base,
                             int64_t state_slot_stride_elems, const SlotInput* slots_dev,
                             const int32_t* slot_accepted_dev, int bucket_slots, Stream stream);

void gate_inputs(const GateRows& rows, int num_gates, int tokens, void* gin_bf16, Stream stream);

void gate_apply(const float* h, const float* msg, const float* f, const float* g,
                const float* norm_w, int tokens, void* out_bf16, Stream stream);

void block_residual_prefill(const Mix& args, Stream stream);

void widen_ids(const int32_t* in, int tokens, int64_t* out, int32_t negative_as, Stream stream);

void put_rows(const void* src_bf16, int count, float* dst, Stream stream);

void cast_bf16_to_f32(const void* src_bf16, std::size_t elems, float* dst, Stream stream);

void store_tap(const float* x, int tokens, void* out_bf16, int64_t out_stride, Stream stream);

void head_logits(const void* x_bf16, const weights::Dense& w, float* out, Stream stream);

void quantize_act_fp8(const void* x_bf16, int rows, int cols, void* out_fp8, float* out_scales,
                      Stream stream);

inline constexpr std::size_t mxfp8_swizzled_scale_bytes(int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 0;
    const std::size_t rows_pad = (static_cast<std::size_t>(rows) + 127u) & ~std::size_t{127u};
    const std::size_t k_sf = static_cast<std::size_t>(cols >> 5);
    const std::size_t k_sf_pad = (k_sf + 3u) & ~std::size_t{3u};
    return rows_pad * k_sf_pad;
}

inline constexpr int mxfp8_cublaslt_min_m(const weights::Dense& w,
                                          const gpu::Facts& facts) noexcept {
    const int64_t sms = facts.sms > 0 ? static_cast<int64_t>(facts.sms) : int64_t{128};
    const int64_t rows = w.rows > 0 ? static_cast<int64_t>(w.rows) : int64_t{0};
    const int64_t grid_n = (rows + 127) / 128;
    if (grid_n * 4 <= sms) return k_mxfp8_lt_min_m;
    if (grid_n * 2 < sms) return k_mxfp8_lt_mid_min_m;
    return k_mxfp8_lt_wide_min_m;
}

inline constexpr bool supports_mxfp8_cublaslt_shape(const weights::Dense& w, int m,
                                                    const gpu::Facts& facts) noexcept {
    return facts.has_block_scaled_mma && w.format == weights::DenseFormat::mxfp8 &&
           w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
           w.swizzled_scales != nullptr && w.zeros == nullptr && w.group_elems == 0 &&
           w.rows >= 64 && (w.rows % 16) == 0 && w.cols >= 256 && (w.cols % 32) == 0 &&
           m >= mxfp8_cublaslt_min_m(w, facts);
}

void quantize_mxfp8_rows(const void* x_bf16, int rows, int rows_pad, int cols, uint8_t* out_fp8,
                         uint8_t* out_scales_linear, uint8_t* out_scales_swz, Stream stream);

void quantize_act_int8(const void* x_bf16, int slots, int slot_rows, int slot_stride, int cols,
                       int8_t* out_i8, float* out_scales, Stream stream);

void scale_bf16_unpad(const void* src, int src_ld, void* dst, int dst_ld, const float* row_scales,
                      const float* col_scales, int rows, int cols, Stream stream);

void scale_bf16_rows_cols(void* y_bf16, int ldy, const float* row_scales, const float* col_scales,
                          int rows, int cols, Stream stream);

void scale_wproj_bf16(void* proj_bf16, int ldy, const float* row_scales, int row_stride,
                      const float* col_scales, int rows, int cols, Stream stream);

void unpack_int8_rows(const weights::Dense& w, int8_t* out_i8, int pad_rows, Stream stream);

void unpack_int8_to_fp8(const weights::Dense& w, void* out_fp8, Stream stream);

void pack_dense_to_q4_0(const weights::Dense& src, void* out_q4_0, Stream stream);

bool supports_s8tc_q6k_topk(const weights::Dense& w, int m, int top_k) noexcept;

std::size_t s8tc_q6k_topk_scratch_bytes(int m, int cols, int valid_vocab, int top_k) noexcept;

void s8tc_q6k_topk(const void* x_bf16, int m, const weights::Dense& w, int valid_vocab, int top_k,
                   int32_t* ids_out, float* vals_out, void* scratch, std::size_t scratch_bytes,
                   const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

}  // namespace seppia::kernels::dense
