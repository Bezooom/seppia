#include "nn/moe.h"

#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/nvfp4_decode.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {
namespace {

constexpr int k_prefill_stage_slots = 32;
constexpr int k_w4a4_min_tokens = 16;

struct StageBinding {
    weights::Expert experts{};
    kernels::moe::cache::StagePlanes planes{};
};

const kernels::moe::cache::Plane* find_plane(const kernels::moe::cache::Table& t,
                                             const void* dst_ptr) noexcept {
    if (dst_ptr == nullptr) return nullptr;
    for (int i = 0; i < t.plane_count; ++i) {
        if (t.planes[i].dst == dst_ptr) return &t.planes[i];
    }
    return nullptr;
}

StageBinding bind_stage(Ctx& c, const weights::Expert& cached, const kernels::moe::cache::Table& t,
                        bool is_gate_up, int stage_slots) {
    StageBinding out{cached, {}};
    auto stage_ptr = [&](const void*& ptr) {
        const kernels::moe::cache::Plane* pl = find_plane(t, ptr);
        if (pl == nullptr) return;
        const std::size_t bytes = static_cast<std::size_t>(stage_slots) * pl->stride_bytes;
        auto ws = c.alloc_ws(bytes);
        ptr = ws.data;
        out.planes.planes[out.planes.plane_count++] = kernels::moe::cache::Plane{
            pl->src, static_cast<std::byte*>(ws.data), pl->stride_bytes};
    };
    if (is_gate_up) {
        stage_ptr(out.experts.w13);
        stage_ptr(out.experts.w13_scale);
        const void* f13 = out.experts.w13_factor;
        stage_ptr(f13);
        out.experts.w13_factor = static_cast<const float*>(f13);
    } else {
        stage_ptr(out.experts.w2);
        stage_ptr(out.experts.w2_scale);
        const void* f2 = out.experts.w2_factor;
        stage_ptr(f2);
        out.experts.w2_factor = static_cast<const float*>(f2);
    }
    return out;
}

struct MissContext {
    const kernels::moe::cache::Table* cache = nullptr;
    const PrefillMissStage* prefill_stage = nullptr;
    const kernels::moe::RouteWork* miss_work = nullptr;
    const std::int32_t* miss_experts = nullptr;
    const std::int32_t* miss_exp_n = nullptr;
    int max_tiles = 0;
    int max_misses = 0;
    bool active = false;
};

enum class PrefillGemmKind : std::uint8_t { nvfp4, mxfp4_120a, mxfp8_120a, fp8, q8, int8, bf16 };

PrefillGemmKind pick_prefill_gemm(weights::ExpertFormat fmt, weights::GateUpLayout layout,
                                  bool is_gate_up, int tokens,
                                  const kernels::moe::LaunchPolicy& policy,
                                  const kernels::moe::Shape& shape, bool force_bf16) noexcept {
    if (force_bf16) return PrefillGemmKind::bf16;
    if (kernels::moe::wgemm_nvfp4_supported(fmt, layout, is_gate_up, policy, shape)) {
        return tokens >= k_w4a4_min_tokens ? PrefillGemmKind::nvfp4 : PrefillGemmKind::bf16;
    }
    if (kernels::moe::wgemm_mxfp4_supported(fmt, layout, is_gate_up, policy, shape)) {
        return tokens >= k_w4a4_min_tokens ? PrefillGemmKind::mxfp4_120a : PrefillGemmKind::bf16;
    }
    if (kernels::moe::wgemm_mxfp8_120a_supported(fmt, layout, is_gate_up, policy, shape)) {
        return tokens > kernels::moe::k_max_decode_m ? PrefillGemmKind::mxfp8_120a
                                                     : PrefillGemmKind::bf16;
    }
    if (kernels::moe::wgemm_fp8_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::fp8;
    }
    if (kernels::moe::wgemm_q8_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::q8;
    }
    if (!policy.has_fp8 &&
        kernels::moe::wgemm_int8_supported(fmt, layout, is_gate_up, policy, shape)) {
        return PrefillGemmKind::int8;
    }
    return PrefillGemmKind::bf16;
}

bool is_block_scaled_moe_fmt(weights::ExpertFormat fmt) noexcept {
    return fmt == weights::ExpertFormat::nvfp4 || fmt == weights::ExpertFormat::mxfp4 ||
           fmt == weights::ExpertFormat::mxfp8 || fmt == weights::ExpertFormat::mxfp8_block32 ||
           fmt == weights::ExpertFormat::fp8_block;
}

template <typename LaunchFn>
void dispatch_stage_with_misses(Ctx& c, const weights::Expert& experts, bool is_gate_up,
                                const kernels::moe::RouteWork& work, const MissContext* miss,
                                const kernels::moe::LaunchPolicy& policy,
                                const kernels::moe::Shape& shape, LaunchFn&& launch_fn) {
    auto stage_scope = c.scope();
    const bool reserve_stage =
        (miss != nullptr && miss->cache != nullptr && miss->prefill_stage == nullptr);
    const int stage_slots =
        reserve_stage
            ? (c.is_measuring() ? std::min(k_prefill_stage_slots, shape.experts)
                                : std::min(k_prefill_stage_slots, std::max(1, miss->max_misses)))
            : 0;
    StageBinding stage{};
    kernels::moe::RouteWork batch_work = work;
    std::int32_t* batch_count = nullptr;
    if (reserve_stage) {
        stage = bind_stage(c, experts, *miss->cache, is_gate_up, stage_slots);
        const std::size_t tile_ws_bytes =
            static_cast<std::size_t>(miss->max_tiles) * sizeof(kernels::moe::TileDesc) +
            2 * sizeof(std::int32_t);
        auto bws = c.alloc_ws(tile_ws_bytes);
        if (!c.is_measuring()) {
            batch_work.tiles = static_cast<kernels::moe::TileDesc*>(bws.data);
            batch_work.tiles_n = reinterpret_cast<std::int32_t*>(batch_work.tiles + miss->max_tiles);
            batch_count = batch_work.tiles_n + 1;
        }
    }
    if (c.is_measuring()) return;
    launch_fn(experts, work);
    if (miss == nullptr || !miss->active) return;
    if (miss->prefill_stage != nullptr) {
        launch_fn(miss->prefill_stage->staged_experts, *miss->miss_work);
        return;
    }
    if (miss->max_misses <= 0) return;
    const int batches = math::ceil_div(miss->max_misses, stage_slots);
    for (int b = 0; b < batches; ++b) {
        kernels::moe::cache::stage_batch(
            shape.experts, miss->miss_work->tiles, miss->miss_work->tiles_n, miss->miss_experts,
            miss->miss_exp_n, b * stage_slots, stage_slots, batch_work.tiles, batch_work.tiles_n,
            batch_count, stage.planes, policy.sms, c.stream);
        launch_fn(stage.experts, batch_work);
    }
}

void run_prefill_stage(Ctx& c, const weights::Expert& experts, weights::ExpertFormat fmt,
                       weights::GateUpLayout layout, bool is_gate_up, const std::uint16_t* in_bf16,
                       int q_rows, int q_cols, int tokens, const kernels::moe::RouteWork& work,
                       const MissContext* miss, std::uint16_t* out_bf16,
                       const kernels::moe::LaunchPolicy& policy, const kernels::moe::Shape& shape,
                       bool force_bf16 = false, const float2* delta_gu = nullptr) {
    force_bf16 = force_bf16 || (delta_gu != nullptr);
    const PrefillGemmKind kind =
        pick_prefill_gemm(fmt, layout, is_gate_up, tokens, policy, shape, force_bf16);
    const int mma_min_tokens =
        (fmt == weights::ExpertFormat::nvfp4 || fmt == weights::ExpertFormat::mxfp4)
            ? k_w4a4_min_tokens
            : (kernels::moe::k_max_decode_m + 1);
    if (!c.is_measuring() && is_block_scaled_moe_fmt(fmt) && tokens >= mma_min_tokens) {
        const bool hit_120a = (kind == PrefillGemmKind::nvfp4 ||
                               kind == PrefillGemmKind::mxfp4_120a ||
                               kind == PrefillGemmKind::mxfp8_120a);
        if (hit_120a) {
            perf::state().moe_mma.hit(true);
        } else if (policy.block_scaled_mma) {
            perf::state().moe_mma.hit(
                false, force_bf16 ? "lora delta requires bf16" : "block-scaled moe wgemm unsupported",
                !force_bf16);
        }
    }

    auto tmp = c.scope();
    auto dispatch = [&](auto&& launch_fn) {
        dispatch_stage_with_misses(c, experts, is_gate_up, work, miss, policy, shape, launch_fn);
    };

    switch (kind) {
        case PrefillGemmKind::nvfp4: {
            auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols / 2);
            auto q_scales = c.alloc<std::uint8_t>(q_rows, q_cols / 16);
            auto q_factors = c.alloc<float>(q_rows, 1);
            if (!c.is_measuring()) {
                kernels::moe::quantize_nvfp4(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                             q_factors.data, c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_nvfp4 : kernels::moe::wgemm_down_nvfp4;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, q_factors.data, tokens, rw, out_bf16, policy,
                   c.stream);
            });
            return;
        }
        case PrefillGemmKind::mxfp4_120a: {
            auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols / 2);
            auto q_scales = c.alloc<std::uint8_t>(q_rows, q_cols / 32);
            if (!c.is_measuring()) {
                kernels::moe::quantize_mxfp4(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                             c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_mxfp4 : kernels::moe::wgemm_down_mxfp4;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::mxfp8_120a: {
            auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols);
            auto q_scales = c.alloc<std::uint8_t>(q_rows, q_cols / 32);
            if (!c.is_measuring()) {
                kernels::moe::quantize_mxfp8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                             c.stream);
            }
            const auto fn = is_gate_up ? kernels::moe::wgemm_gate_up_mxfp8_120a
                                       : kernels::moe::wgemm_down_mxfp8_120a;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::fp8: {
            auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols);
            auto q_scales = c.alloc<float>(q_rows, 1);
            if (!c.is_measuring()) {
                kernels::moe::quantize_fp8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                           c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_fp8 : kernels::moe::wgemm_down_fp8;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::q8: {
            auto q_codes = c.alloc<std::int8_t>(q_rows, q_cols);
            auto q_ds = c.alloc<float>(q_rows, (q_cols / 32) * 2);
            if (!c.is_measuring()) {
                kernels::moe::quantize_q8(in_bf16, q_rows, q_cols, q_codes.data, q_ds.data,
                                          c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_q8 : kernels::moe::wgemm_down_q8;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_ds.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::int8: {
            auto q_codes = c.alloc<std::int8_t>(q_rows, q_cols);
            auto q_scales = c.alloc<float>(q_rows, 1);
            if (!c.is_measuring()) {
                kernels::moe::quantize_int8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data,
                                            c.stream);
            }
            const auto fn =
                is_gate_up ? kernels::moe::wgemm_gate_up_int8 : kernels::moe::wgemm_down_int8;
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                fn(ex, q_codes.data, q_scales.data, tokens, rw, out_bf16, policy, c.stream);
            });
            return;
        }
        case PrefillGemmKind::bf16: {
            dispatch([&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                if (is_gate_up) {
                    kernels::moe::wgemm_gate_up(ex, in_bf16, tokens, rw, out_bf16, policy, c.stream,
                                                delta_gu);
                } else {
                    kernels::moe::wgemm_down(ex, in_bf16, tokens, rw, out_bf16, policy, c.stream);
                }
            });
            return;
        }
    }
}

void run_prefill_routed_impl(const MoE& self, Ctx& c, Tensor<const __nv_bfloat16> x,
                             const float* router_logits, Tensor<__nv_bfloat16> down_out,
                             Tensor<float> wts_out, Tensor<__nv_bfloat16> combine_out,
                             const kernels::moe::Workspace& ws,
                             const kernels::moe::cache::Table* cache,
                             std::optional<RouterScore> score,
                             const std::uint8_t* alt_bias_mask,
                             const PrefillMissStage* prefill_miss_stage,
                             std::int32_t* top_idx_out) {
    const gpu::Facts& f = detail::resolve_facts(self.facts);
    const gpu::Paths& p = detail::resolve_paths(self.paths);
    const int tokens = x.rows;
    const bool use_stage = (prefill_miss_stage != nullptr);
    const bool use_cache = (!use_stage && cache != nullptr && cache->active());
    const bool has_lora_up = (self.lora != nullptr && self.lora->has_up());
    const bool has_lora_down = (self.lora != nullptr && self.lora->has_down());

    auto tmp = c.scope();
    Tensor<std::int32_t> idx_buf{};
    std::int32_t* idx_ptr = top_idx_out;
    if (idx_ptr == nullptr) {
        idx_buf = c.alloc<std::int32_t>(tokens, self.shape.top_k);
        idx_ptr = idx_buf.data;
    }

    kernels::moe::Workspace route_ws = ws;
    if (route_ws.scratch == nullptr) {
        auto rw = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, self.shape));
        route_ws.scratch = rw.data;
        route_ws.scratch_bytes = rw.bytes;
    }

    const float* logits = router_logits;
    Tensor<float> logits_buf{};
    if (logits == nullptr && self.router_w != nullptr) {
        logits_buf = c.alloc<float>(tokens, self.shape.experts);
        auto blas_scope = c.scope();
        auto blas_ws = c.alloc_ws(self.blas_workspace_bytes);
        if (!c.is_measuring()) {
            kernels::blas::bf16_gemm(x.data, self.shape.hidden, self.router_w, self.shape.hidden,
                                     logits_buf.data, self.shape.experts, true, tokens,
                                     self.shape.experts, self.shape.hidden, blas_ws.data,
                                     blas_ws.bytes, c.stream, p.prefill_gemm, f.sms);
        }
        logits = logits_buf.data;
    }

    kernels::moe::RouteWork work{};
    if (!c.is_measuring()) {
        work = kernels::moe::bind_route_work(route_ws, tokens, self.shape);
        const RouterScore active_score = score.value_or(self.router_score);
        kernels::moe::topk(logits, self.router_bias, tokens, idx_ptr, wts_out.data, work.counts,
                           c.stream, self.shape, active_score, self.routed_scaling_factor,
                           self.router_bias_alt, alt_bias_mask);
        kernels::moe::route(idx_ptr, tokens, work, c.stream);
    }

    const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
    auto* down_u16 = reinterpret_cast<std::uint16_t*>(down_out.data);
    const bool use_exl3_v2 = !use_stage && !use_cache && !has_lora_up &&
                             kernels::moe::exl3_prefill_v2_supported(self.experts, self.shape);
    const kernels::moe::LaunchPolicy pol = moe_policy(f, p);
    const bool use_mxfp4_w4a8 =
        !use_exl3_v2 && !has_lora_up && !has_lora_down &&
        self.experts.w13_format == weights::ExpertFormat::mxfp4 &&
        self.experts.w2_format == weights::ExpertFormat::mxfp4 &&
        kernels::moe::wgemm_mxfp4_w4a8_supported(self.experts.w13_format, self.experts.gate_up,
                                                 true, pol, self.shape) &&
        kernels::moe::wgemm_mxfp4_w4a8_supported(self.experts.w2_format,
                                                 weights::GateUpLayout::nongated, false, pol,
                                                 self.shape);
    Tensor<__nv_bfloat16> act{};
    if (!use_mxfp4_w4a8) {
        act = c.alloc<__nv_bfloat16>(tokens * self.shape.top_k, self.shape.inter);
    }
    auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
    if (use_exl3_v2) {
        auto xh_buf = c.alloc<std::uint16_t>(tokens, self.shape.hidden);
        if (!c.is_measuring()) {
            kernels::moe::exl3_prefill_rot_x(x_u16, tokens, self.experts.w13_scale, xh_buf.data,
                                             self.shape.hidden, c.stream);
            kernels::moe::exl3_wgemm_gate_up_v2(self.experts, xh_buf.data, tokens, work, act_u16,
                                                c.stream);
            kernels::moe::exl3_wgemm_down_v2(self.experts, act_u16, tokens, work, down_u16,
                                             c.stream);
        }
    } else {
        const bool reserve_cache_split = (!use_stage && cache != nullptr && cache->is_backed());
        const bool reserve_split = use_stage || reserve_cache_split;
        kernels::moe::RouteWork hit_work = work;
        kernels::moe::RouteWork miss_work = work;
        MissContext miss_ctx{};
        auto split_scope = c.scope();
        if (reserve_split) {
            const int max_tiles = kernels::moe::tiles_capacity(tokens, self.shape);
            const std::size_t one_bytes =
                math::align_up(static_cast<std::size_t>(max_tiles) *
                                       sizeof(kernels::moe::TileDesc) +
                                   sizeof(std::int32_t),
                               std::size_t{256});
            auto hit_ws = c.alloc_ws(one_bytes);
            auto miss_ws = c.alloc_ws(one_bytes);
            miss_ctx.miss_work = &miss_work;
            miss_ctx.max_tiles = max_tiles;
            if (use_stage) {
                const bool stage_active = (prefill_miss_stage->slot_table_dev != nullptr &&
                                           prefill_miss_stage->miss_slot_map_dev != nullptr);
                miss_ctx.prefill_stage = stage_active ? prefill_miss_stage : nullptr;
                miss_ctx.active = stage_active;
                if (!c.is_measuring() && stage_active) {
                    hit_work.tiles = static_cast<kernels::moe::TileDesc*>(hit_ws.data);
                    hit_work.tiles_n = reinterpret_cast<std::int32_t*>(hit_work.tiles + max_tiles);
                    miss_work.tiles = static_cast<kernels::moe::TileDesc*>(miss_ws.data);
                    miss_work.tiles_n =
                        reinterpret_cast<std::int32_t*>(miss_work.tiles + max_tiles);
                    kernels::moe::cache::split_tiles_by_slot_map(
                        prefill_miss_stage->slot_table_dev, prefill_miss_stage->miss_slot_map_dev,
                        self.shape.experts, work, hit_work.tiles, hit_work.tiles_n, miss_work.tiles,
                        miss_work.tiles_n, c.stream);
                }
            } else {
                auto exp_ws = c.alloc_ws(static_cast<std::size_t>(self.shape.experts + 1) *
                                         sizeof(std::int32_t));
                miss_ctx.cache = cache;
                miss_ctx.active = use_cache;
                const int unique_max = std::min(self.shape.experts, tokens * self.shape.top_k);
                miss_ctx.max_misses =
                    std::min(unique_max, std::max(0, cache->experts - cache->min_occupied_slots));
                if (!c.is_measuring() && use_cache) {
                    hit_work.tiles = static_cast<kernels::moe::TileDesc*>(hit_ws.data);
                    hit_work.tiles_n = reinterpret_cast<std::int32_t*>(hit_work.tiles + max_tiles);
                    miss_work.tiles = static_cast<kernels::moe::TileDesc*>(miss_ws.data);
                    miss_work.tiles_n =
                        reinterpret_cast<std::int32_t*>(miss_work.tiles + max_tiles);
                    auto* miss_exp = static_cast<std::int32_t*>(exp_ws.data);
                    auto* miss_exp_n = miss_exp + self.shape.experts;
                    miss_ctx.miss_experts = miss_exp;
                    miss_ctx.miss_exp_n = miss_exp_n;
                    kernels::moe::cache::split_tiles(*cache, work, hit_work.tiles, hit_work.tiles_n,
                                                     miss_work.tiles, miss_work.tiles_n, miss_exp,
                                                     miss_exp_n, c.stream);
                }
            }
        }
        const MissContext* miss_ptr = reserve_split ? &miss_ctx : nullptr;
        if (use_mxfp4_w4a8) {
            auto w4a8_sc = c.scope();
            auto x_codes = c.alloc<std::uint8_t>(tokens, self.shape.hidden);
            auto x_scales = c.alloc<std::uint8_t>(tokens, self.shape.hidden / 32);
            const int act_rows = tokens * self.shape.top_k;
            auto act_codes = c.alloc<std::uint8_t>(act_rows, self.shape.inter);
            auto act_scales = c.alloc<std::uint8_t>(act_rows, self.shape.inter / 32);
            if (!c.is_measuring()) {
                perf::state().moe_mma.hit(true);
                kernels::moe::quantize_mxfp8(x_u16, tokens, self.shape.hidden, x_codes.data,
                                             x_scales.data, c.stream);
            }
            dispatch_stage_with_misses(
                c, self.experts, true, hit_work, miss_ptr, pol, self.shape,
                [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                    kernels::moe::wgemm_gate_up_mxfp4_w4a8_quant(ex, x_codes.data, x_scales.data,
                                                                 tokens, rw, act_codes.data,
                                                                 act_scales.data, pol, c.stream);
                });
            dispatch_stage_with_misses(
                c, self.experts, false, hit_work, miss_ptr, pol, self.shape,
                [&](const weights::Expert& ex, const kernels::moe::RouteWork& rw) {
                    kernels::moe::wgemm_down_mxfp4_w4a8(ex, act_codes.data, act_scales.data, tokens,
                                                        rw, down_u16, pol, c.stream);
                });
        } else {
            {
                auto up_lora_scope = c.scope();
                Tensor<float2> delta_gu{};
                if (has_lora_up) {
                    delta_gu = c.alloc<float2>(tokens * self.shape.top_k, self.shape.inter);
                    auto z_up = c.alloc<float>(tokens * self.shape.top_k, self.lora->max_up_rank());
                    if (!c.is_measuring()) {
                        kernels::moe::lora_gate_up_prefill(x_u16, tokens, idx_ptr, work,
                                                           *self.lora, delta_gu.data, z_up.data,
                                                           self.shape, c.stream);
                    }
                }
                const float2* dgu = has_lora_up ? delta_gu.data : nullptr;
                run_prefill_stage(c, self.experts, self.experts.w13_format, self.experts.gate_up,
                                  true, x_u16, tokens, self.shape.hidden, tokens, hit_work,
                                  miss_ptr, act_u16, pol, self.shape, has_lora_up, dgu);
            }
            run_prefill_stage(c, self.experts, self.experts.w2_format,
                              weights::GateUpLayout::interleaved, false, act_u16,
                              tokens * self.shape.top_k, self.shape.inter, tokens, hit_work,
                              miss_ptr, down_u16, pol, self.shape);
        }
    }

    if (combine_out.data == nullptr) return;
    auto* out_u16 = reinterpret_cast<std::uint16_t*>(combine_out.data);
    if (!c.is_measuring()) {
        kernels::moe::combine(down_u16, wts_out.data, tokens, out_u16, c.stream, self.shape);
    }
    if (has_lora_down) {
        auto down_lora_scope = c.scope();
        const int r_down = self.lora->max_down_rank();
        auto slot_to_pos = c.alloc<std::int32_t>(tokens * self.shape.top_k, 1);
        auto z_down = c.alloc<float>(tokens * self.shape.top_k, r_down);
        auto z_sum = c.alloc<float>(tokens, r_down);
        if (!c.is_measuring()) {
            kernels::moe::lora_down_prefill(act_u16, tokens, idx_ptr, wts_out.data, work,
                                            *self.lora, out_u16, slot_to_pos.data, z_down.data,
                                            z_sum.data, self.shape, c.stream);
        }
    }
}

}  // namespace

kernels::moe::WorkspaceBytes MoE::workspace_bytes(int max_m,
                                                  int max_prefill_tokens) const noexcept {
    kernels::moe::WorkspaceBytes wb = kernels::moe::workspace_bytes(
        moe_policy(detail::resolve_facts(facts), detail::resolve_paths(paths)), max_m,
        max_prefill_tokens, shape);
    if (experts.w13_format == weights::ExpertFormat::nvfp4 ||
        experts.w2_format == weights::ExpertFormat::nvfp4) {
        const int nv_m = std::max(max_m, std::min(max_prefill_tokens, kernels::moe::k_nvfp4_max_decode_m));
        wb.scratch_bytes =
            std::max(wb.scratch_bytes, kernels::moe::nvfp4_bf16tc_scratch_bytes(nv_m, shape));
    }
    return wb;
}

void MoE::decode(Ctx& c, Tensor<const __nv_bfloat16> x, const std::int32_t* idx, const float* wts,
                 const float* conv_w, float* conv_state, float* out_f32, float* conv_hist_f32,
                 const std::uint8_t* tree_mask, const kernels::moe::Workspace& ws) const {
    if ((experts.gate_up == weights::GateUpLayout::nongated) !=
        (shape.act == kernels::moe::MoeAct::squared_relu_tanh)) {
        throw std::invalid_argument("MoE::decode: gate_up layout and activation mismatch");
    }
    if (x.rows <= 0) return;
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const bool wide_nvfp4 =
        conv_w == nullptr && tree_mask == nullptr && !has_lora_down &&
        kernels::moe::supports_nvfp4_bf16tc_decode(experts, x.rows, shape);
    const bool wide_s8tc =
        conv_w == nullptr && tree_mask == nullptr && !has_lora_down &&
        kernels::moe::supports_fused_s8tc_decode(experts, x.rows, shape);
    const bool wide_mxfp4 =
        conv_w == nullptr && tree_mask == nullptr && !has_lora_up && !has_lora_down &&
        experts.w13_format == weights::ExpertFormat::mxfp4 &&
        experts.w2_format == weights::ExpertFormat::mxfp4 &&
        static_cast<std::size_t>(x.rows) * static_cast<std::size_t>(shape.top_k) <=
            static_cast<std::size_t>(kernels::moe::k_mxfp4_max_slots);
    const bool use_exl3_v2 =
        conv_w == nullptr && tree_mask == nullptr && !has_lora_up && !has_lora_down &&
        kernels::moe::exl3_supports_v2(experts, x.rows, shape);
    int max_decode_rows = kernels::dense::k_max_decode_m;
    if (wide_nvfp4) max_decode_rows = std::max(max_decode_rows, kernels::moe::k_nvfp4_max_decode_m);
    if (wide_s8tc) max_decode_rows = std::max(max_decode_rows, kernels::moe::k_s8tc_max_decode_m);
    if (wide_mxfp4) max_decode_rows = std::max(max_decode_rows, kernels::moe::k_mxfp4_max_decode_m);
    if (use_exl3_v2) max_decode_rows = std::max(max_decode_rows, kernels::moe::k_exl3_moe_max_m);
    if (x.rows > max_decode_rows || x.cols != shape.hidden) {
        throw std::invalid_argument("MoE::decode: shape mismatch");
    }

    const kernels::moe::LaunchPolicy pol =
        moe_policy(detail::resolve_facts(facts), detail::resolve_paths(paths));
    if (use_exl3_v2) {
        auto tmp = c.scope();
        auto exl3_ws = c.alloc_ws(kernels::moe::exl3_v2_scratch_bytes(x.rows, shape));
        if (c.is_measuring()) return;
        const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
        const float* slots = kernels::moe::exl3_up_down_slots(
            x_u16, x.rows, idx, wts, experts, exl3_ws.data, exl3_ws.bytes, pol, c.stream, shape);
        kernels::moe::exl3_reduce_slots_f32(slots, x.rows, shape.top_k, shape.hidden, out_f32,
                                            c.stream);
        return;
    }
    const bool fused_s8tc =
        !has_lora_down && kernels::moe::supports_fused_s8tc_decode(experts, x.rows, shape);

    auto tmp = c.scope();
    Tensor<__nv_bfloat16> act{};
    if (!fused_s8tc) act = c.alloc<__nv_bfloat16>(x.rows * shape.top_k, shape.inter);
    Tensor<float2> delta_gu{};
    Tensor<float> z_up{};
    if (has_lora_up) {
        delta_gu = c.alloc<float2>(x.rows * shape.top_k, shape.inter);
        z_up = c.alloc<float>(x.rows * shape.top_k, lora->max_up_rank());
    }
    Tensor<float> z_down{};
    Tensor<float> z_sum{};
    if (has_lora_down) {
        const int r_down = lora->max_down_rank();
        z_down = c.alloc<float>(x.rows * shape.top_k, r_down);
        z_sum = c.alloc<float>(x.rows, r_down);
    }
    kernels::moe::Workspace mws = ws;
    auto wb = kernels::moe::workspace_bytes(pol, x.rows, 0, shape);
    if (wide_nvfp4) {
        wb.scratch_bytes =
            std::max(wb.scratch_bytes, kernels::moe::nvfp4_down_slots_scratch_bytes(x.rows, shape));
    }
    if (!detail::bind_scratch(c, mws, wb)) return;

    const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
    if (has_lora_up) {
        kernels::moe::lora_gate_up_decode(x_u16, x.rows, idx, *lora, delta_gu.data, z_up.data,
                                          shape, c.stream);
    }
    if (fused_s8tc) {
        kernels::moe::up_down_s8tc(x_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                                   conv_hist_f32, tree_mask, mws, pol, c.stream, shape,
                                   has_lora_up ? delta_gu.data : nullptr);
        return;
    }
    auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
    kernels::moe::up(x_u16, x.rows, idx, experts, act_u16, pol, c.stream, shape,
                     has_lora_up ? delta_gu.data : nullptr, &mws);
    if (has_lora_down) {
        if (tree_mask != nullptr) {
            kernels::moe::down_tree(act_u16, x.rows, idx, wts, experts, nullptr, nullptr, out_f32,
                                    nullptr, tree_mask, mws, pol, c.stream, shape);
        } else {
            kernels::moe::down(act_u16, x.rows, idx, wts, experts, nullptr, nullptr, out_f32,
                               nullptr, mws, pol, c.stream, shape);
        }
        kernels::moe::lora_down_decode(act_u16, x.rows, idx, wts, *lora, conv_w, conv_state,
                                       out_f32, conv_hist_f32, tree_mask, z_down.data, z_sum.data,
                                       shape, c.stream);
    } else if (tree_mask != nullptr) {
        kernels::moe::down_tree(act_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                                conv_hist_f32, tree_mask, mws, pol, c.stream, shape);
    } else {
        kernels::moe::down(act_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                           conv_hist_f32, mws, pol, c.stream, shape);
    }
}

bool MoE::can_prefill_routed(int tokens, const kernels::moe::cache::Table* cache,
                             const PrefillMissStage* prefill_miss_stage) const noexcept {
    if (tokens <= 0) return false;
    const bool use_cache = (cache != nullptr && cache->active()) || (prefill_miss_stage != nullptr);
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    if (has_lora_down) return false;
    const bool use_nvfp4_bf16tc =
        !use_cache && !has_lora_up && tokens <= kernels::moe::k_nvfp4_max_decode_m &&
        kernels::moe::supports_nvfp4_bf16tc_decode(experts, tokens, shape);
    return !use_nvfp4_bf16tc;
}

void MoE::prefill_routed(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                         Tensor<__nv_bfloat16> down_out, Tensor<float> wts_out,
                         const kernels::moe::Workspace& ws,
                         const kernels::moe::cache::Table* cache,
                         std::optional<RouterScore> score,
                         const std::uint8_t* alt_bias_mask,
                         const PrefillMissStage* prefill_miss_stage,
                         std::int32_t* top_idx_out) const {
    const int tokens = x.rows;
    if (x.cols != shape.hidden || down_out.rows != tokens * shape.top_k ||
        down_out.cols != shape.hidden || wts_out.rows != tokens || wts_out.cols != shape.top_k) {
        throw std::invalid_argument("MoE::prefill_routed: shape mismatch");
    }
    if ((experts.gate_up == weights::GateUpLayout::nongated) !=
        (shape.act == kernels::moe::MoeAct::squared_relu_tanh)) {
        throw std::invalid_argument("MoE::prefill_routed: gate_up layout and activation mismatch");
    }
    if (x.empty()) return;
    if (!c.is_measuring() && router_logits == nullptr && router_w == nullptr) {
        throw std::invalid_argument("MoE::prefill_routed: requires router_logits or router_w");
    }
    run_prefill_routed_impl(*this, c, x, router_logits, down_out, wts_out, {}, ws, cache, score,
                            alt_bias_mask, prefill_miss_stage, top_idx_out);
}

void MoE::prefill(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                  Tensor<__nv_bfloat16> out, const kernels::moe::Workspace& ws,
                  const kernels::moe::cache::Table* cache, std::optional<RouterScore> score,
                  const std::uint8_t* alt_bias_mask,
                  const PrefillMissStage* prefill_miss_stage,
                  std::int32_t* top_idx_out) const {
    if (x.cols != shape.hidden || out.rows != x.rows || out.cols != shape.hidden) {
        throw std::invalid_argument("MoE::prefill: shape mismatch");
    }
    if ((experts.gate_up == weights::GateUpLayout::nongated) !=
        (shape.act == kernels::moe::MoeAct::squared_relu_tanh)) {
        throw std::invalid_argument("MoE::prefill: gate_up layout and activation mismatch");
    }
    if (x.empty()) return;
    if (!c.is_measuring() && router_logits == nullptr && router_w == nullptr) {
        throw std::invalid_argument("MoE::prefill: requires router_logits or router_w");
    }

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);
    const int tokens = x.rows;

    const bool use_cache = (cache != nullptr && cache->active()) || (prefill_miss_stage != nullptr);
    const bool has_lora_up = (lora != nullptr && lora->has_up());
    const bool has_lora_down = (lora != nullptr && lora->has_down());
    const bool use_nvfp4_bf16tc =
        !use_cache && !has_lora_up && !has_lora_down && top_idx_out == nullptr &&
        tokens <= kernels::moe::k_nvfp4_max_decode_m &&
        kernels::moe::supports_nvfp4_bf16tc_decode(experts, tokens, shape);
    if (use_nvfp4_bf16tc) {
        auto tmp = c.scope();
        auto idx = c.alloc<std::int32_t>(tokens, shape.top_k);
        auto wts = c.alloc<float>(tokens, shape.top_k);
        auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        auto out_f32 = c.alloc<float>(tokens, shape.hidden);
        auto counts = c.alloc<std::int32_t>(shape.experts, 1);

        const float* logits = router_logits;
        Tensor<float> logits_buf{};
        if (logits == nullptr && router_w != nullptr) {
            logits_buf = c.alloc<float>(tokens, shape.experts);
            auto blas_scope = c.scope();
            auto blas_ws = c.alloc_ws(blas_workspace_bytes);
            if (!c.is_measuring()) {
                kernels::blas::bf16_gemm(x.data, shape.hidden, router_w, shape.hidden,
                                         logits_buf.data, shape.experts, true, tokens,
                                         shape.experts, shape.hidden, blas_ws.data, blas_ws.bytes,
                                         c.stream, p.prefill_gemm, f.sms);
            }
            logits = logits_buf.data;
        }

        const kernels::moe::LaunchPolicy pol = moe_policy(f, p);
        kernels::moe::Workspace mws = ws;
        kernels::moe::WorkspaceBytes wb{};
        wb.scratch_bytes = kernels::moe::nvfp4_down_slots_scratch_bytes(tokens, shape);
        if (!detail::bind_scratch(c, mws, wb)) return;

        const RouterScore active_score = score.value_or(router_score);
        kernels::moe::topk(logits, router_bias, tokens, idx.data, wts.data, counts.data, c.stream,
                           shape, active_score, routed_scaling_factor, router_bias_alt,
                           alt_bias_mask);
        const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
        auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
        kernels::moe::up_nvfp4_bf16tc(x_u16, tokens, idx.data, experts, act_u16, &mws, pol,
                                      c.stream, shape);
        kernels::moe::down_nvfp4_bf16tc(act_u16, tokens, idx.data, wts.data, experts, nullptr,
                                        nullptr, out_f32.data, nullptr, nullptr, mws, pol, c.stream,
                                        shape);
        kernels::norm::f32_to_bf16(out_f32.data, out.data, out.numel(), c.stream);
        perf::state().moe_mma.hit(true);
        return;
    }

    auto tmp = c.scope();
    auto wts = c.alloc<float>(tokens, shape.top_k);
    auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.hidden);
    run_prefill_routed_impl(*this, c, x, router_logits, down_buf, wts, out, ws, cache, score,
                            alt_bias_mask, prefill_miss_stage, top_idx_out);
}

}  // namespace seppia::nn
