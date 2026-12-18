#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/expert_types.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_mxfp4_max_decode_m = 16;
inline constexpr int k_mxfp4_max_slots = 160;
inline constexpr int k_max_batch_decode_m = 32;
inline constexpr int k_tile_rows_decode = 16;
inline constexpr int k_down_tiles = 2304 / k_tile_rows_decode;
inline constexpr std::size_t k_workspace_align_bytes = 256;

enum class TileSpec : uint8_t {
    generic = 0,
    h2304_i1152_e128,
    h2048_i512_e256,
};

enum class MoeAct : uint8_t {
    swiglu = 0,
    squared_relu_tanh = 1,
};

enum class UpActMode : uint8_t {
    nongated_sqrelu_tanh = 0,
    gated_interleaved = 1,
    gated_interleaved_softcap = 2,
    gated_split = 3,
    gated_split_softcap = 4,
};

constexpr bool is_supported_moe_act_layout(GateUpLayout layout, MoeAct act) noexcept {
    return (layout == GateUpLayout::nongated && act == MoeAct::squared_relu_tanh) ||
           (layout != GateUpLayout::nongated && act == MoeAct::swiglu);
}

struct LaunchPolicy {
    int cc = 0;
    int sms = 0;
    int smem_block_optin_bytes = 0;
    bool has_fp8 = false;
    bool has_clusters = false;
    bool pdl = false;
    bool l2_evict_first = false;
    bool block_scaled_mma = false;
    bool split_down_nvfp4 = true;
    bool split_down_mxfp8 = false;
};

struct Shape {
    int hidden = 2304;
    int inter = 1152;
    int experts = 128;
    int top_k = 8;
    bool softcap_act = true;
    float swiglu_limit = 0.0f;
    MoeAct act = MoeAct::swiglu;
    float act_clamp = 0.0f;

    constexpr bool matches(int h, int i, int e, int k = 8) const noexcept {
        return hidden == h && inter == i && experts == e && top_k == k;
    }

    constexpr TileSpec tile_spec() const noexcept {
        if (act != MoeAct::swiglu) return TileSpec::generic;
        if (matches(2304, 1152, 128)) return TileSpec::h2304_i1152_e128;
        if (matches(2048, 512, 256)) return TileSpec::h2048_i512_e256;
        return TileSpec::generic;
    }

    constexpr bool has_fast_tile() const noexcept {
        return tile_spec() != TileSpec::generic;
    }
};

constexpr UpActMode resolve_up_act_mode(GateUpLayout layout, const Shape& shape) noexcept {
    if (layout == GateUpLayout::nongated) return UpActMode::nongated_sqrelu_tanh;
    if (layout == GateUpLayout::split) {
        return shape.softcap_act ? UpActMode::gated_split_softcap : UpActMode::gated_split;
    }
    return shape.softcap_act ? UpActMode::gated_interleaved_softcap : UpActMode::gated_interleaved;
}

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

struct alignas(16) TileDesc {
    int32_t expert = 0;
    int32_t pair_begin = 0;
    int32_t pairs = 0;
    int32_t pad = 0;
};
static_assert(sizeof(TileDesc) == 16 && alignof(TileDesc) == 16);
static_assert(std::is_trivially_copyable_v<LaunchPolicy>);
static_assert(std::is_trivially_copyable_v<Shape>);
static_assert(std::is_trivially_copyable_v<TileDesc>);

struct RouteWork {
    int32_t* counts = nullptr;
    int32_t* tiles_n = nullptr;
    TileDesc* tiles = nullptr;
    int32_t* pair_token = nullptr;
    int32_t* pair_dst = nullptr;
    int max_tiles = 0;
    int tile_rows = 0;
    Shape shape{};
};

struct LoraProj {
    const uint16_t* a = nullptr;
    const uint16_t* b = nullptr;
    int a_experts = 0;
    int b_experts = 0;
    int rank = 0;
    float scale = 0.0f;
};

struct ExpertLora {
    static constexpr int k_max_adapters = 4;
    LoraProj w1[k_max_adapters]{};
    LoraProj w3[k_max_adapters]{};
    LoraProj w2[k_max_adapters]{};
    int n_w1 = 0;
    int n_w3 = 0;
    int n_w2 = 0;

    constexpr bool has_up() const noexcept { return n_w1 > 0 || n_w3 > 0; }
    constexpr bool has_down() const noexcept { return n_w2 > 0; }
    constexpr bool empty() const noexcept { return !has_up() && !has_down(); }

    constexpr int max_up_rank() const noexcept {
        int r = 0;
        for (int i = 0; i < n_w1; ++i) r = w1[i].rank > r ? w1[i].rank : r;
        for (int i = 0; i < n_w3; ++i) r = w3[i].rank > r ? w3[i].rank : r;
        return r;
    }

    constexpr int max_down_rank() const noexcept {
        int r = 0;
        for (int i = 0; i < n_w2; ++i) r = w2[i].rank > r ? w2[i].rank : r;
        return r;
    }
};
static_assert(std::is_trivially_copyable_v<LoraProj>);
static_assert(std::is_trivially_copyable_v<ExpertLora>);

constexpr int down_tiles(int hidden = 2304) noexcept {
    return hidden > 0 ? math::ceil_div(hidden, k_tile_rows_decode) : 0;
}

constexpr int tile_rows(int tokens) noexcept { return tokens <= 512 ? 32 : 128; }

constexpr int max_tiles(int tokens, const Shape& shape = {}) noexcept {
    if (tokens <= 0) return 0;
    return math::ceil_div(tokens * shape.top_k, tile_rows(tokens)) + shape.experts;
}

constexpr int tiles_capacity(int max_prefill_tokens, const Shape& shape = {}) noexcept {
    if (max_prefill_tokens <= 0) return 0;
    const int small = max_tiles(max_prefill_tokens < 512 ? max_prefill_tokens : 512, shape);
    const int full = max_tiles(max_prefill_tokens, shape);
    return small > full ? small : full;
}

constexpr std::size_t decode_scratch_bytes(int max_m, const Shape& shape = {}) noexcept {
    if (max_m <= 0) return 0;
    const int m = max_m > k_max_decode_m ? k_max_decode_m : max_m;
    const std::size_t elems = static_cast<std::size_t>(down_tiles(shape.hidden)) *
                              static_cast<std::size_t>(shape.top_k * m) *
                              static_cast<std::size_t>(k_tile_rows_decode) *
                              static_cast<std::size_t>(m);
    return math::align_up(elems * sizeof(uint16_t), k_workspace_align_bytes);
}

constexpr std::size_t decode_counter_bytes(int max_m, const Shape& shape = {}) noexcept {
    if (max_m <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(down_tiles(shape.hidden)) * sizeof(uint32_t),
                          k_workspace_align_bytes);
}

constexpr std::size_t decode_split_u_bytes(int hidden) noexcept {
    return math::align_up(static_cast<std::size_t>(down_tiles(hidden)) * 4u *
                              static_cast<std::size_t>(k_max_decode_m) *
                              static_cast<std::size_t>(k_tile_rows_decode) * sizeof(float),
                          k_workspace_align_bytes);
}

inline constexpr int k_s8tc_max_decode_m = 64;
inline constexpr std::size_t k_s8tc_wl_bytes = 12288u;

struct SharedExpert {
    weights::Dense gate{};
    weights::Dense up{};
    weights::Dense down{};
    void* out_bf16 = nullptr;

    constexpr int inter() const noexcept { return gate.rows; }
};
static_assert(std::is_trivially_copyable_v<SharedExpert>);
static_assert(!std::is_polymorphic_v<SharedExpert>);

constexpr std::size_t s8tc_decode_scratch_bytes(int max_m, const Shape& shape = {},
                                                int shared_inter = 0) noexcept {
    if (max_m <= 0 || shape.hidden <= 0 || shape.inter <= 0 || shape.top_k <= 0) return 0;
    const int m = max_m > k_s8tc_max_decode_m ? k_s8tc_max_decode_m : max_m;
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t wl_bytes = math::align_up(k_s8tc_wl_bytes, k_workspace_align_bytes);
    const std::size_t x_blks =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.hidden / 32);
    const std::size_t x_q8_bytes =
        math::align_up(x_blks * 32u, k_workspace_align_bytes) +
        math::align_up(x_blks * 8u, k_workspace_align_bytes);
    const std::size_t inter_blks = nslots * static_cast<std::size_t>(shape.inter / 32);
    const std::size_t inter_q8_bytes =
        math::align_up(inter_blks * 32u, k_workspace_align_bytes) +
        math::align_up(inter_blks * 8u, k_workspace_align_bytes);
    std::size_t sh_q8_bytes = 0;
    if (shared_inter > 0) {
        const std::size_t sh_blks =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(shared_inter / 32);
        sh_q8_bytes = math::align_up(sh_blks * 32u, k_workspace_align_bytes) +
                      math::align_up(sh_blks * 8u, k_workspace_align_bytes);
    }
    const std::size_t part_bytes =
        math::align_up(nslots * static_cast<std::size_t>(shape.hidden) * sizeof(float),
                       k_workspace_align_bytes);
    const std::size_t tail_bytes = x_q8_bytes > part_bytes ? x_q8_bytes : part_bytes;
    return wl_bytes + inter_q8_bytes + sh_q8_bytes + tail_bytes;
}

constexpr std::size_t route_scratch_bytes(int max_prefill_tokens, const Shape& shape = {}) noexcept {
    if (max_prefill_tokens <= 0) return 0;
    const std::size_t pairs =
        static_cast<std::size_t>(max_prefill_tokens) * static_cast<std::size_t>(shape.top_k);
    const std::size_t cap_tiles = static_cast<std::size_t>(tiles_capacity(max_prefill_tokens, shape));
    std::size_t bytes = 0;
    bytes += math::align_up(static_cast<std::size_t>(shape.experts) * sizeof(int32_t),
                            k_workspace_align_bytes);
    bytes += math::align_up(sizeof(int32_t), k_workspace_align_bytes);
    bytes += math::align_up(cap_tiles * sizeof(TileDesc), k_workspace_align_bytes);
    bytes += math::align_up(pairs * sizeof(int32_t), k_workspace_align_bytes);
    bytes += math::align_up(pairs * sizeof(int32_t), k_workspace_align_bytes);
    return bytes;
}

constexpr WorkspaceBytes workspace_bytes(const LaunchPolicy& policy, int max_m,
                                         int max_prefill_tokens, const Shape& shape = {}) noexcept {
    const int m_clamped = max_m > k_max_decode_m ? k_max_decode_m : max_m;
    const bool has_split_u = m_clamped >= 1 && shape.hidden > 0 && shape.inter > 0;
    const bool need_decode_split =
        shape.has_fast_tile() &&
        (policy.split_down_nvfp4 || policy.split_down_mxfp8 ||
         ((policy.sms >= 100 || policy.sms > down_tiles(shape.hidden)) && max_m > 1));
    const std::size_t q8_blks =
        (m_clamped >= 1 && shape.inter > 0 && shape.top_k > 0)
            ? static_cast<std::size_t>(m_clamped) * static_cast<std::size_t>(shape.top_k) *
                  static_cast<std::size_t>(shape.inter / 32)
            : 0;
    const std::size_t q8_dec =
        q8_blks > 0 ? (math::align_up(q8_blks * 32u, k_workspace_align_bytes) +
                       math::align_up(q8_blks * 8u, k_workspace_align_bytes))
                    : 0;
    const std::size_t split_u_dec = has_split_u ? decode_split_u_bytes(shape.hidden) : 0;
    const std::size_t split_dec = need_decode_split ? decode_scratch_bytes(max_m, shape) : 0;
    const int s8tc_m = max_m > k_s8tc_max_decode_m ? k_s8tc_max_decode_m : max_m;
    const std::size_t s8tc_dec =
        s8tc_m > 1 ? s8tc_decode_scratch_bytes(s8tc_m, shape) : 0;
    const std::size_t dec_base =
        split_dec > (q8_dec + split_u_dec) ? split_dec : (q8_dec + split_u_dec);
    const std::size_t dec = dec_base > s8tc_dec ? dec_base : s8tc_dec;
    const std::size_t pre = route_scratch_bytes(max_prefill_tokens, shape);
    const bool need_counters = need_decode_split || has_split_u;
    return WorkspaceBytes{dec > pre ? dec : pre,
                          need_counters ? decode_counter_bytes(max_m, shape) : 0};
}

inline RouteWork bind_route_work(const Workspace& ws, int max_prefill_tokens,
                                 const Shape& shape = {}) {
    SEPPIA_CHECK(max_prefill_tokens > 0, "moe::bind_route_work: max_prefill_tokens must be > 0");
    const std::size_t need = route_scratch_bytes(max_prefill_tokens, shape);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need,
                 "moe::bind_route_work: insufficient workspace scratch");
    auto* base = static_cast<uint8_t*>(ws.scratch);
    std::size_t off = 0;
    auto take = [&](std::size_t n_bytes) -> void* {
        void* p = base + off;
        off += math::align_up(n_bytes, k_workspace_align_bytes);
        return p;
    };
    const int cap_tiles = tiles_capacity(max_prefill_tokens, shape);
    const std::size_t pairs =
        static_cast<std::size_t>(max_prefill_tokens) * static_cast<std::size_t>(shape.top_k);
    RouteWork w{};
    w.counts =
        static_cast<int32_t*>(take(static_cast<std::size_t>(shape.experts) * sizeof(int32_t)));
    w.tiles_n = static_cast<int32_t*>(take(sizeof(int32_t)));
    w.tiles = static_cast<TileDesc*>(take(static_cast<std::size_t>(cap_tiles) * sizeof(TileDesc)));
    w.pair_token = static_cast<int32_t*>(take(pairs * sizeof(int32_t)));
    w.pair_dst = static_cast<int32_t*>(take(pairs * sizeof(int32_t)));
    w.max_tiles = cap_tiles;
    w.tile_rows = tile_rows(max_prefill_tokens);
    w.shape = shape;
    return w;
}

void up(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
        uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
        const Shape& shape = {}, const float2* delta_gu = nullptr,
        const Workspace* ws = nullptr);

bool supports_fused_s8tc_decode(const Expert& expert, int m, const Shape& shape) noexcept;

bool supports_fused_s8tc_shared_decode(const Expert& expert, const SharedExpert& shared, int m,
                                       const Shape& shape) noexcept;

void up_down_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                  float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
                  const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape = {},
                  const float2* delta_gu = nullptr, const int32_t* x_q8_qs = nullptr,
                  const float* x_q8_ds = nullptr);

const float* up_down_s8tc_slots(const uint16_t* x_bf16, int m, const int32_t* idx,
                                const float* wts, const Expert& expert, const Workspace& ws,
                                const LaunchPolicy& policy, cudaStream_t stream,
                                const Shape& shape = {}, const float2* delta_gu = nullptr,
                                const int32_t* x_q8_qs = nullptr,
                                const float* x_q8_ds = nullptr,
                                const SharedExpert* shared = nullptr);

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const LaunchPolicy& policy,
          cudaStream_t stream, const Shape& shape = {});

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape = {});

void dequant_experts(const void* codes, const void* scales, const float* factor,
                     const int32_t* experts, int n, int rows, int cols, ExpertFormat format,
                     uint16_t* out_bf16, cudaStream_t stream,
                     ExpertLayout layout = ExpertLayout::row_major);

void repack_s8tc_inplace(void* data, int experts, int rows, int cols, ExpertFormat format,
                         cudaStream_t stream);

void topk(const float* logits_f32, const float* bias_f32, int tokens, int32_t* idx, float* wts,
          int32_t* counts, cudaStream_t stream, const Shape& shape = {},
          RouterScore score = RouterScore::sigmoid, float routed_scaling_factor = 1.0f,
          const float* bias_alt_f32 = nullptr, const uint8_t* alt_bias_mask = nullptr);

void route(const int32_t* idx, int tokens, const RouteWork& work, cudaStream_t stream);

void wgemm_gate_up(const Expert& expert, const uint16_t* x_bf16, int tokens, const RouteWork& work,
                   uint16_t* act_bf16, const LaunchPolicy& policy, cudaStream_t stream,
                   const float2* delta_gu = nullptr);

void wgemm_down(const Expert& expert, const uint16_t* act_bf16, int tokens, const RouteWork& work,
                uint16_t* down_bf16, const LaunchPolicy& policy, cudaStream_t stream);

bool wgemm_nvfp4_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                           const LaunchPolicy& policy, const Shape& shape = {}) noexcept;

void quantize_nvfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, float* out_factors, cudaStream_t stream);

void wgemm_gate_up_nvfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         const float* x_factors, int tokens, const RouteWork& work,
                         uint16_t* act_bf16, const LaunchPolicy& policy, cudaStream_t stream);

void wgemm_down_nvfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      const float* act_factors, int tokens, const RouteWork& work,
                      uint16_t* down_bf16, const LaunchPolicy& policy, cudaStream_t stream);

bool wgemm_mxfp4_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                           const LaunchPolicy& policy, const Shape& shape = {}) noexcept;

void quantize_mxfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, cudaStream_t stream);

void wgemm_gate_up_mxfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         int tokens, const RouteWork& work, uint16_t* act_bf16,
                         const LaunchPolicy& policy, cudaStream_t stream);

void wgemm_down_mxfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      int tokens, const RouteWork& work, uint16_t* down_bf16,
                      const LaunchPolicy& policy, cudaStream_t stream);

bool wgemm_mxfp4_w4a8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                                const LaunchPolicy& policy, const Shape& shape = {}) noexcept;

void wgemm_gate_up_mxfp4_w4a8_quant(const Expert& expert, const uint8_t* x_codes,
                                    const uint8_t* x_scales, int tokens, const RouteWork& work,
                                    uint8_t* act_mx_codes, uint8_t* act_mx_scales,
                                    const LaunchPolicy& policy, cudaStream_t stream);

void wgemm_down_mxfp4_w4a8(const Expert& expert, const uint8_t* act_codes,
                           const uint8_t* act_scales, int tokens, const RouteWork& work,
                           uint16_t* down_bf16, const LaunchPolicy& policy, cudaStream_t stream);

bool wgemm_mxfp8_120a_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                                const LaunchPolicy& policy, const Shape& shape = {}) noexcept;

void quantize_mxfp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, cudaStream_t stream);

void wgemm_gate_up_mxfp8_120a(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                              int tokens, const RouteWork& work, uint16_t* act_bf16,
                              const LaunchPolicy& policy, cudaStream_t stream);

void wgemm_down_mxfp8_120a(const Expert& expert, const uint8_t* act_codes,
                           const uint8_t* act_scales, int tokens, const RouteWork& work,
                           uint16_t* down_bf16, const LaunchPolicy& policy, cudaStream_t stream);

bool wgemm_fp8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                         const LaunchPolicy& policy, const Shape& shape = {}) noexcept;

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8, float* out_scales,
                  cudaStream_t stream);

void wgemm_gate_up_fp8(const Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const LaunchPolicy& policy, cudaStream_t stream);

void wgemm_down_fp8(const Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const LaunchPolicy& policy, cudaStream_t stream);

bool wgemm_int8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                          const LaunchPolicy& policy, const Shape& shape = {}) noexcept;

void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_scales,
                   cudaStream_t stream);

void wgemm_gate_up_int8(const Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const LaunchPolicy& policy, cudaStream_t stream);

void wgemm_down_int8(const Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const LaunchPolicy& policy, cudaStream_t stream);

bool wgemm_q8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                        const LaunchPolicy& policy, const Shape& shape = {}) noexcept;

void quantize_q8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_ds,
                 cudaStream_t stream);

void wgemm_gate_up_q8(const Expert& expert, const int8_t* x_i8, const float* x_ds, int tokens,
                      const RouteWork& work, uint16_t* act_bf16, const LaunchPolicy& policy,
                      cudaStream_t stream);

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds, int tokens,
                   const RouteWork& work, uint16_t* down_bf16, const LaunchPolicy& policy,
                   cudaStream_t stream);

void combine(const uint16_t* down_bf16, const float* wts, int tokens, uint16_t* out_bf16,
             cudaStream_t stream, const Shape& shape = {});

void lora_gate_up_decode(const uint16_t* x_bf16, int m, const int32_t* idx, const ExpertLora& lora,
                         float2* delta_gu, float* z_buf, const Shape& shape, cudaStream_t stream);

void lora_gate_up_prefill(const uint16_t* x_bf16, int tokens, const int32_t* idx,
                          const RouteWork& work, const ExpertLora& lora, float2* delta_gu,
                          float* z_buf, const Shape& shape, cudaStream_t stream);

void lora_down_decode(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                      const ExpertLora& lora, const float* conv_w, float* conv_state,
                      float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
                      float* z_buf, float* z_sum, const Shape& shape, cudaStream_t stream);

void lora_down_prefill(const uint16_t* act_bf16, int tokens, const int32_t* idx, const float* wts,
                       const RouteWork& work, const ExpertLora& lora, uint16_t* out_bf16,
                       int32_t* slot_to_pos, float* z_buf, float* z_sum, const Shape& shape,
                       cudaStream_t stream);

inline constexpr int k_exl3_moe_max_m = 16;

bool exl3_supports_v2(const Expert& expert, int m, const Shape& shape) noexcept;

std::size_t exl3_v2_scratch_bytes(int m, const Shape& shape) noexcept;

const float* exl3_up_down_slots(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                                const Expert& expert, void* ws, std::size_t ws_bytes,
                                const LaunchPolicy& policy, cudaStream_t stream,
                                const Shape& shape = {}, uint16_t* opt_act_bf16 = nullptr);

void exl3_reduce_slots_f32(const float* slot_partials, int m, int top_k, int hidden, float* out_f32,
                           cudaStream_t stream);

bool exl3_prefill_v2_supported(const Expert& expert, const Shape& shape) noexcept;

void exl3_prefill_rot_x(const uint16_t* x_bf16, int tokens, const void* w13_suh_f16,
                        uint16_t* xh_f16, int hidden, cudaStream_t stream);

void exl3_wgemm_gate_up_v2(const Expert& expert, const uint16_t* xh_f16, int tokens,
                           const RouteWork& work, uint16_t* act_xh_f16, cudaStream_t stream,
                           uint16_t* opt_act_bf16 = nullptr);

void exl3_wgemm_down_v2(const Expert& expert, const uint16_t* act_xh_f16, int tokens,
                        const RouteWork& work, uint16_t* down_bf16, cudaStream_t stream);

}  // namespace seppia::kernels::moe
