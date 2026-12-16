#include "models/common/head_policy.h"
#include "models/qwen4/internal.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/log.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/small_gemm.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/nvfp4_decode.h"
#include "kernels/norm/norm.h"
#include "models/common/weight_helpers.h"
#include "nn/moe.h"
#include "kernels/rope/rope.h"
#include "models/common/suffix.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <initializer_list>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

bool prepare_shared_x(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                      std::initializer_list<const weights::Dense*> ws) {
    if (c.is_measuring() || x.rows <= 0 || x.rows > kernels::dense::k_max_batch_decode_m) {
        return false;
    }
    int n_dp4a = 0;
    bool needs_sum = false;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || !kernels::dense::can_prepare_q8_1(*w, x.rows)) continue;
        ++n_dp4a;
        needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
    }
    if (n_dp4a < 2) return false;
    kernels::dense::prepare_q8_1(x.data, x.rows, x.cols, needs_sum, c.stream);
    return true;
}

bool can_prefill_quant_dense(const weights::Dense& w, int m) noexcept {
    if (m < 64 || w.rows < 64 || w.cols < 256 || (w.cols % 16) != 0) {
        return false;
    }
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            return (w.cols % 32) == 0;
        case weights::DenseFormat::q2_k:
        case weights::DenseFormat::q3_k:
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            return (w.cols % 256) == 0;
        case weights::DenseFormat::exl3:
            return (w.rows % 128) == 0 && (w.cols % 128) == 0 &&
                   (w.exl3_bits == 4 || w.exl3_bits == 8) &&
                   w.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        default:
            return false;
    }
}

bool can_prefill_native_fp8(const weights::Dense& w, int m) noexcept {
    return w.format == weights::DenseFormat::fp8 &&
           w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
           w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0 && m >= 9 &&
           w.rows >= 64 && w.cols >= 256 && (w.cols % 16) == 0;
}

bool can_prefill_native_int8(const weights::Dense& w, int m) noexcept {
    return w.format == weights::DenseFormat::int8 &&
           w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
           w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0 && m >= 128 &&
           w.rows >= 512 && w.cols >= 512 && (w.cols % 32) == 0 &&
           (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
}

bool use_prefill_w8a8(const weights::Dense& w, int m, const gpu::Facts& facts) noexcept {
    if (facts.cc_major < 8 || m < 128 || w.rows < 512 || (w.cols % 32) != 0) {
        return false;
    }
    if (can_prefill_native_int8(w, m)) return true;
    return !facts.has_fp8 && w.cols >= 1024 && can_prefill_quant_dense(w, m);
}

kernels::attn::GqaSealWinCopy make_seal_win_copy(const ModelConfig& model, const State& state,
                                                 void* backup_base) noexcept {
    kernels::attn::GqaSealWinCopy args{};
    args.layers = state.num_full;
    args.backup_base = backup_base;
    for (int f = 0; f < state.num_full; ++f) {
        args.k_win[f] = state.kv_k_win[f];
        args.v_win[f] = state.kv_v_win[f];
    }
    args.shape = kernels::attn::GqaShape{
        .q_heads = model.q_heads,
        .kv_heads = model.kv_heads,
        .head_dim = model.head_dim,
    };
    return args;
}

static_assert(draft::k_suffix_wide_max_tokens + 1 < kv::k_seal_distance_tokens);

struct PlePrefetchGuard {
    State* st = nullptr;
    ~PlePrefetchGuard() noexcept {
        if (st != nullptr && st->has_ple) st->ple_prefetch.cancel_noexcept();
    }
};

}  // namespace

nn::Linear Qwen4Runtime::make_linear(const weights::Dense& w) const noexcept {
    nn::Linear lin{};
    lin.w = w;
    lin.facts = &cfg_.facts;
    lin.paths = &cfg_.profile.precision.paths;
    return lin;
}

nn::LmHead Qwen4Runtime::make_lm_head() const noexcept {
    nn::LmHead head{};
    head.w = weights_->lm_head;
    head.facts = &cfg_.facts;
    head.paths = &cfg_.profile.precision.paths;
    return head;
}

int Qwen4Runtime::prefill_chunk_cap() const noexcept {
    if (state_ != nullptr && state_->prefill_chunk_cap > 0) {
        return state_->prefill_chunk_cap;
    }
    int cap = std::max(1, cfg_.profile.prefill_chunk_tokens);
    if (state_ != nullptr && state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    return cap;
}

Qwen4Runtime::QuantAct Qwen4Runtime::prepare_prefill_act(
    nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
    std::initializer_list<const weights::Dense*> ws) const {
    QuantAct act{};
    if (x.rows <= kernels::dense::k_max_decode_m || x.cols < 256 || (x.cols % 16) != 0) return act;
    int fp8_eligible = 0;
    int i8_eligible = 0;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || w->data == nullptr) continue;
        if (cfg_.facts.has_fp8 &&
            (can_prefill_quant_dense(*w, x.rows) || can_prefill_native_fp8(*w, x.rows))) {
            ++fp8_eligible;
        } else if (cfg_.facts.cc_major >= 8 && x.rows >= 128 && (x.cols % 32) == 0 &&
                   use_prefill_w8a8(*w, x.rows, cfg_.facts)) {
            ++i8_eligible;
        }
    }
    const bool do_i8 = i8_eligible >= 2 && i8_eligible >= fp8_eligible;
    const bool do_fp8 = !do_i8 && fp8_eligible >= 2;
    if (do_fp8) {
        const int m_pad = math::align_up(x.rows, 16);
        act.rows = x.rows;
        act.m_pad = m_pad;
        act.cols = x.cols;
        act.is_fp8 = true;
        act.active = true;
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_scales = c.alloc<float>(m_pad, 1);
        act.data = x_fp8.data;
        act.scales = x_scales.data;
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, x.cols, x_fp8.data, x_scales.data,
                                             c.stream);
            if (m_pad != x.rows) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8.data + static_cast<std::size_t>(x.rows) * x.cols, 0,
                    static_cast<std::size_t>(m_pad - x.rows) * x.cols, c.stream));
            }
        }
        return act;
    }
    if (do_i8) {
        act.rows = x.rows;
        act.m_pad = x.rows;
        act.cols = x.cols;
        act.is_fp8 = false;
        act.active = true;
        auto x_i8 = c.alloc<int8_t>(x.rows, x.cols);
        auto x_scales = c.alloc<float>(x.rows, 1);
        act.data = x_i8.data;
        act.scales = x_scales.data;
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, x.cols, x_i8.data,
                                              x_scales.data, c.stream);
        }
        return act;
    }

    if (cfg_.facts.cc_major >= 8 && x.rows <= kernels::dense::k_small_gemm_max_m &&
        (x.cols & 255) == 0) {
        int small_eligible = 0;
        bool needs_sum = false;
        for (const weights::Dense* w : ws) {
            if (w == nullptr || w->data == nullptr) continue;
            const bool handled_large =
                (cfg_.facts.has_fp8 &&
                 (can_prefill_quant_dense(*w, x.rows) || can_prefill_native_fp8(*w, x.rows))) ||
                use_prefill_w8a8(*w, x.rows, cfg_.facts);
            if (handled_large || !kernels::dense::supports_small_gemm_q8(*w, x.rows)) continue;
            ++small_eligible;
            needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
        }
        if (small_eligible >= 2) {
            auto qws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(x.rows, x.cols));
            act.data = qws.data;
            act.ws_bytes = qws.bytes;
            act.rows = x.rows;
            act.cols = x.cols;
            act.is_q8_small = true;
            act.has_sum = needs_sum;
            act.active = true;
            if (!c.is_measuring()) {
                kernels::dense::prepare_small_gemm_q8(x.data, x.rows, x.cols, needs_sum, qws.data,
                                                      qws.bytes, c.stream);
            }
            return act;
        }
    }
    return act;
}

void Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                   nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> out,
                                   const QuantAct* prefill_act) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16: shape mismatch");
    if (kernels::dense::supports_block_gemm_120a(w, x.rows, cfg_.facts,
                                                 cfg_.profile.precision.paths)) {
        auto sc = c.scope();
        auto ws = c.alloc_ws(kernels::dense::block_gemm_120a_scratch_bytes(w, x.rows));
        if (c.is_measuring()) return;
        kernels::dense::block_gemm_120a(x.data, x.rows, w, out.data, ws.data, ws.bytes, cfg_.facts,
                                        cfg_.profile.precision.paths, c.stream);
        return;
    }
    if (kernels::dense::supports_mx_mma(w, x.rows, cfg_.facts, cfg_.profile.precision.paths)) {
        if (c.is_measuring()) return;
        kernels::dense::mx_mma_bf16(x.data, x.rows, w, out.data, cfg_.facts,
                                    cfg_.profile.precision.paths, c.stream);
        return;
    }
    if (kernels::dense::supports_bf16_row1_dot(w) &&
        (c.is_measuring() || (reinterpret_cast<std::uintptr_t>(x.data) & 15u) == 0u)) {
        if (c.is_measuring()) return;
        kernels::dense::bf16_row1_dot(x.data, x.rows, w, out.data, c.stream);
        return;
    }
    if (kernels::dense::supports_gemv(w, x.rows)) {
        if (w.format == weights::DenseFormat::exl3) {
            auto sc = c.scope();
            auto ws = c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(x.rows, w, cfg_.facts.sms));
            if (c.is_measuring()) return;
            kernels::dense::exl3_gemv(x.data, x.rows, w, nullptr, out.data, ws.data, ws.bytes,
                                      cfg_.facts.sms, c.stream);
            return;
        }
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                  cfg_.profile.precision.paths, c.stream);
        return;
    }
    const bool is_native_fp8 = can_prefill_native_fp8(w, x.rows);
    if ((is_native_fp8 || can_prefill_quant_dense(w, x.rows)) && cfg_.facts.has_fp8) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        const int n_pad = math::align_up(w.rows, 16);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_fp8 && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols;
        const bool zero_copy_w = is_native_fp8 && (n_pad == w.rows);
        nn::Tensor<uint8_t> w_fp8 =
            zero_copy_w ? nn::Tensor<uint8_t>{} : c.alloc<uint8_t>(n_pad, w.cols);
        nn::Tensor<float> w_scales =
            is_native_fp8 ? nn::Tensor<float>{} : c.alloc<float>(n_pad, 1);
        nn::Tensor<uint8_t> x_fp8_local{};
        nn::Tensor<float> x_scales_local{};
        if (!reuse_x) {
            x_fp8_local = c.alloc<uint8_t>(m_pad, w.cols);
            x_scales_local = c.alloc<float>(m_pad, 1);
        }
        const bool need_y_pad = (m_pad != x.rows) || (n_pad != w.rows);
        if (w.format == weights::DenseFormat::exl3) {
            auto dq_sc = c.scope();
            auto stage = c.alloc_ws(kernels::dense::exl3_dequant_fp8_stage_bytes(w));
            if (!c.is_measuring()) {
                kernels::dense::exl3_dequant_fp8_rows(w, w_fp8.data, w_scales.data, stage.data,
                                                      stage.bytes, c.stream);
            }
        }
        auto y_pad = (need_y_pad || c.is_measuring()) ? c.alloc<__nv_bfloat16>(m_pad, n_pad) : out;
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) return;
        const void* x_q_ptr = reuse_x ? prefill_act->data : x_fp8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, w.cols, x_fp8_local.data,
                                             x_scales_local.data, c.stream);
            if (m_pad != x.rows) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8_local.data + static_cast<std::size_t>(x.rows) * w.cols, 0,
                    static_cast<std::size_t>(m_pad - x.rows) * w.cols, c.stream));
            }
        }
        const void* w_q_ptr = zero_copy_w ? w.data : w_fp8.data;
        const float* w_s_ptr =
            is_native_fp8 ? static_cast<const float*>(w.scales) : w_scales.data;
        if (!zero_copy_w) {
            if (is_native_fp8) {
                CUDA_CHECK(cudaMemcpyAsync(
                    w_fp8.data, w.data, static_cast<std::size_t>(w.rows) * w.cols,
                    cudaMemcpyDeviceToDevice, c.stream));
            } else if (w.format != weights::DenseFormat::exl3) {
                kernels::dense::dequant_fp8_rows(w, w_fp8.data, w_scales.data, c.stream);
            }
            if (n_pad != w.rows) {
                CUDA_CHECK(cudaMemsetAsync(
                    w_fp8.data + static_cast<std::size_t>(w.rows) * w.cols, 0,
                    static_cast<std::size_t>(n_pad - w.rows) * w.cols, c.stream));
                if (!is_native_fp8) {
                    CUDA_CHECK(cudaMemsetAsync(
                        w_scales.data + w.rows, 0,
                        static_cast<std::size_t>(n_pad - w.rows) * sizeof(float), c.stream));
                }
            }
        }
        const bool ok = kernels::blas::fp8_gemm(
            x_q_ptr, w.cols, w_q_ptr, w.cols, y_pad.data, n_pad, false, m_pad, n_pad, w.cols,
            false, blas_ws.data, blas_ws.bytes, c.stream, cfg_.profile.precision.paths.prefill_gemm,
            cfg_.facts.sms);
        if (ok) {
            if (!need_y_pad && (w.rows % 8) == 0) {
                kernels::dense::scale_bf16_rows_cols(out.data, w.rows, x_s_ptr, w_s_ptr, x.rows,
                                                     w.rows, c.stream);
            } else {
                kernels_q4::scale_bf16_unpad(y_pad.data, n_pad, out.data, w.rows, x_s_ptr, w_s_ptr,
                                             x.rows, w.rows, c.stream);
            }
            return;
        }
        perf::state().note("fp8_gemm_fallback", "fp8_gemm unsupported; using bf16 linear");
    } else if (use_prefill_w8a8(w, x.rows, cfg_.facts)) {
        auto sc = c.scope();
        const bool is_native_i8 = can_prefill_native_int8(w, x.rows);
        const bool unpack_native_i8 = is_native_i8 && x.rows >= 1024;
        const bool zero_copy_w = is_native_i8 && !unpack_native_i8;
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             !prefill_act->is_fp8 && !prefill_act->is_q8_small &&
                             prefill_act->rows == x.rows && prefill_act->cols == w.cols;
        nn::Tensor<int8_t> w_i8 =
            zero_copy_w ? nn::Tensor<int8_t>{} : c.alloc<int8_t>(w.rows, w.cols);
        nn::Tensor<float> w_scales =
            is_native_i8 ? nn::Tensor<float>{} : c.alloc<float>(w.rows, 1);
        nn::Tensor<int8_t> x_i8_local{};
        nn::Tensor<float> x_scales_local{};
        if (!reuse_x) {
            x_i8_local = c.alloc<int8_t>(x.rows, w.cols);
            x_scales_local = c.alloc<float>(x.rows, 1);
        }
        if (!is_native_i8) {
            if (w.format == weights::DenseFormat::exl3) {
                auto dq_sc = c.scope();
                auto stage = c.alloc_ws(kernels::dense::exl3_dequant_fp8_stage_bytes(w));
                if (!c.is_measuring()) {
                    kernels::dense::exl3_dequant_int8_rows(w, w_i8.data, w_scales.data, stage.data,
                                                           stage.bytes, c.stream);
                }
            } else if (!c.is_measuring()) {
                kernels::dense::dequant_int8_rows(w, w_i8.data, w_scales.data, c.stream);
            }
        } else if (unpack_native_i8 && !c.is_measuring()) {
            kernels::dense::unpack_int8_rows(w, w_i8.data, w.rows, c.stream);
        }
        if (c.is_measuring()) return;
        const auto* x_q_ptr =
            reuse_x ? static_cast<const int8_t*>(prefill_act->data) : x_i8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, w.cols, x_i8_local.data,
                                              x_scales_local.data, c.stream);
        }
        const void* w_q_ptr = zero_copy_w ? w.data : w_i8.data;
        const float* w_s_ptr =
            is_native_i8 ? static_cast<const float*>(w.scales) : w_scales.data;
        kernels::dense::w8a8_gemm(
            kernels::dense::W8A8Gemm{
                .x_i8 = x_q_ptr,
                .ldx = w.cols,
                .w_i8 = w_q_ptr,
                .ldw = w.cols,
                .x_scales = x_s_ptr,
                .w_scales = w_s_ptr,
                .y_bf16 = out.data,
                .ldy = w.rows,
                .m = x.rows,
                .n = w.rows,
                .k = w.cols,
                .w_sign_mag = zero_copy_w,
            },
            cfg_.facts, c.stream);
        return;
    } else if (cfg_.facts.cc_major >= 8 && kernels::dense::supports_small_gemm_q8(w, x.rows)) {
        const bool needs_sum = kernels::dense::q8_1_needs_sum(w.format);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_q8_small && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols && (!needs_sum || prefill_act->has_sum);
        if (reuse_x) {
            if (c.is_measuring()) return;
            kernels::dense::small_gemm_bf16(x.data, x.rows, w.cols, w, out.data, prefill_act->data,
                                            prefill_act->ws_bytes, true, cfg_.facts,
                                            cfg_.profile.precision.paths, c.stream);
            return;
        }
        auto sc = c.scope();
        auto qws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(x.rows, w.cols));
        if (c.is_measuring()) return;
        kernels::dense::small_gemm_bf16(x.data, x.rows, w.cols, w, out.data, qws.data, qws.bytes,
                                        false, cfg_.facts, cfg_.profile.precision.paths, c.stream);
        return;
    }
    make_linear(w).forward(c, x, out);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                                        nn::Tensor<const __nv_bfloat16> x,
                                                        const QuantAct* prefill_act) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16(c, w, x, out, prefill_act);
    return out;
}

void Qwen4Runtime::run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                            nn::Tensor<const __nv_bfloat16> x,
                                            nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                            const QuantAct* prefill_act, int q8_slot) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16_prepared: shape mismatch");
    if (q8_ready && kernels::dense::can_prepare_q8_1(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16_prepared(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream, q8_slot);
        return;
    }
    run_linear_bf16(c, w, x, out, prefill_act);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16_prepared(
    nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
    const QuantAct* prefill_act, int q8_slot) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16_prepared(c, w, x, out, q8_ready, prefill_act, q8_slot);
    return out;
}

const float* Qwen4Runtime::next_layer_norm_w(int layer_idx, int end_layer,
                                             bool fuse_head_norm) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return nlw.has_ple ? nullptr : nlw.hc_attn.norm;
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return weights_->hc_head.norm;
    }
    return nullptr;
}

bool Qwen4Runtime::next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                          int tokens) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return !nlw.has_ple && hc_down_is_dp4a(nlw.hc_attn, tokens);
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return hc_down_is_dp4a(weights_->hc_head, tokens);
    }
    return false;
}

void Qwen4Runtime::stage_ple_sync_slot(int slot, std::span<const int32_t> tokens,
                                       std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    SEPPIA_CHECK(slot == 0 || slot == 1, "qwen4: invalid PLE staging slot");
    state_->ple_prefetch.wait_slot(slot);
    const PleParams& pp = weights_->ple_table.params();
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    const auto idx = static_cast<std::size_t>(slot);
    if (state_->ple_host_in_flight[idx]) {
        cuda::sync_stage(state_->ple_host_done[idx]);
        state_->ple_host_in_flight[idx] = false;
    }
    std::byte* host_dst = state_->ple_host_ring[idx].data();
    constexpr std::size_t k_stack_rows =
        static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(k_max_ple_heads);
    if (n_rows <= k_stack_rows) {
        std::array<int32_t, k_stack_rows> stack_ids{};
        const std::span<int32_t> id_span(stack_ids.data(), n_rows);
        hash_tokens(pp, tokens, prev_tokens, id_span);
        weights_->ple_table.gather_rows_raw(id_span, host_dst);
    } else {
        std::vector<int32_t> row_ids(n_rows);
        hash_tokens(pp, tokens, prev_tokens, row_ids);
        weights_->ple_table.gather_rows_raw(row_ids, host_dst);
    }
    if (state_->ple_dev_in_use[idx]) {
        state_->ple_consumed_event[idx].wait(state_->ple_copy_stream.get());
        state_->ple_dev_in_use[idx] = false;
    }
    const std::size_t copy_bytes = n_rows * state_->ple_row_bytes;
    state_->ple_dev_raw[idx].copy_from_host_async(host_dst, copy_bytes,
                                                  state_->ple_copy_stream.get());
    state_->ple_ready_event[idx].record(state_->ple_copy_stream.get());
    state_->ple_host_done[idx].record(state_->ple_copy_stream.get());
    state_->ple_host_in_flight[idx] = true;
    state_->ple_active_slot = slot;
}

void Qwen4Runtime::submit_ple_prefetch_rows(int slot, std::vector<int32_t> row_ids) {
    if (!state_->has_ple || row_ids.empty()) return;
    SEPPIA_CHECK(slot == 0 || slot == 1, "qwen4: invalid PLE prefetch slot");
    const std::size_t n_rows = row_ids.size();
    const auto idx = static_cast<std::size_t>(slot);

    const int dev_id = state_->ple_device_id;
    const bool wait_host = state_->ple_host_in_flight[idx];
    const bool wait_dev = state_->ple_dev_in_use[idx];
    const std::size_t copy_bytes = n_rows * state_->ple_row_bytes;
    std::byte* const host_dst = state_->ple_host_ring[idx].data();
    cuda::DeviceBuffer* const dev_dst = &state_->ple_dev_raw[idx];
    const Stream copy_stream = state_->ple_copy_stream.get();
    cuda::Event* const host_done = &state_->ple_host_done[idx];
    cuda::Event* const consumed_ev = &state_->ple_consumed_event[idx];
    cuda::Event* const ready_ev = &state_->ple_ready_event[idx];

    PlePrefetchJob job{};
    job.slot = slot;
    job.table = &weights_->ple_table;
    job.row_ids = std::move(row_ids);
    job.host_dst = host_dst;
    job.before_gather = [dev_id, wait_host, host_done] {
        CUDA_CHECK(cudaSetDevice(dev_id));
        if (wait_host) cuda::sync_stage(*host_done);
    };
    job.after_gather = [wait_dev, consumed_ev, dev_dst, host_dst, copy_bytes, copy_stream, ready_ev,
                        host_done] {
        if (wait_dev) consumed_ev->wait(copy_stream);
        dev_dst->copy_from_host_async(host_dst, copy_bytes, copy_stream);
        ready_ev->record(copy_stream);
        host_done->record(copy_stream);
    };
    state_->ple_prefetch.submit(std::move(job));
    state_->ple_host_in_flight[idx] = true;
}

void Qwen4Runtime::submit_ple_prefetch(int slot, std::span<const int32_t> tokens,
                                       std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    const PleParams& pp = weights_->ple_table.params();
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    std::vector<int32_t> row_ids(n_rows);
    hash_tokens(pp, tokens, prev_tokens, row_ids);
    submit_ple_prefetch_rows(slot, std::move(row_ids));
}

void Qwen4Runtime::upload_prefill_tokens_single(std::span<const int32_t> tokens,
                                                int32_t* dev_tokens_dst, cudaStream_t stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || dev_tokens_dst == nullptr) return;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(int32_t);
    const int ring_slot = state_->prefill_tok_ring_slot;
    const auto idx = static_cast<std::size_t>(ring_slot);
    int32_t* host_dst = nullptr;
    if (state_->host_prefill_tokens_pinned[idx] != nullptr && n <= state_->prefill_tok_ring_cap) {
        host_dst = state_->host_prefill_tokens_pinned[idx];
    } else if (state_->host_wide_tokens_pinned[idx] != nullptr &&
               n <= draft::k_suffix_wide_max_tokens + 1) {
        host_dst = state_->host_wide_tokens_pinned[idx];
    }
    if (host_dst != nullptr) {
        state_->prefill_tok_ring_slot ^= 1;
        if (state_->prefill_tok_in_flight[idx]) {
            cuda::sync_stage(state_->prefill_tok_done[idx]);
            state_->prefill_tok_in_flight[idx] = false;
        }
        std::memcpy(host_dst, tokens.data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_dst, host_dst, bytes, cudaMemcpyHostToDevice, stream));
        state_->prefill_tok_done[idx].record(stream);
        state_->prefill_tok_in_flight[idx] = true;
    } else {
        perf::state().note("pageable_h2d",
                           "qwen4::prefill: token upload fell back to pageable H2D");
        CUDA_CHECK(
            cudaMemcpyAsync(dev_tokens_dst, tokens.data(), bytes, cudaMemcpyHostToDevice, stream));
    }
}

void Qwen4Runtime::upload_prefill_tokens(std::span<const PrefillRequest> reqs,
                                         int32_t* dev_tokens_dst, bool upload_ple_prev,
                                         cudaStream_t stream) {
    const int ring_slot = state_->prefill_tok_ring_slot;
    state_->prefill_tok_ring_slot ^= 1;
    const auto idx = static_cast<std::size_t>(ring_slot);
    if (state_->prefill_tok_in_flight[idx]) {
        cuda::sync_stage(state_->prefill_tok_done[idx]);
        state_->prefill_tok_in_flight[idx] = false;
    }
    int total_tokens = 0;
    if (dev_tokens_dst != nullptr) {
        int32_t* const host_toks = state_->host_prefill_tokens_pinned[idx];
        SEPPIA_CHECK(host_toks != nullptr,
                     "qwen4::upload_prefill_tokens: pinned token ring not initialized");
        for (const PrefillRequest& req : reqs) {
            const int n = static_cast<int>(req.tokens.size());
            SEPPIA_CHECK(total_tokens + n <= state_->prefill_tok_ring_cap,
                         "qwen4::upload_prefill_tokens: total tokens exceed ring capacity");
            std::memcpy(host_toks + total_tokens, req.tokens.data(),
                        static_cast<std::size_t>(n) * sizeof(int32_t));
            total_tokens += n;
        }
        if (total_tokens > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dev_tokens_dst, host_toks,
                                       static_cast<std::size_t>(total_tokens) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
    }
    if (upload_ple_prev) {
        int32_t* const host_prev = state_->host_prefill_ple_prev_pinned[idx];
        SEPPIA_CHECK(host_prev != nullptr && state_->dev_slot_ple_prev != nullptr,
                     "qwen4::upload_prefill_tokens: pinned PLE prev ring not initialized");
        const int n_prev = std::min(k_max_ple_ngram - 1,
                                    std::max(0, weights_->ple_table.params().ngram_size - 1));
        const int slots = std::max(1, state_->max_slots);
        std::fill(host_prev, host_prev + static_cast<std::size_t>(slots) * k_max_ple_ngram,
                  int32_t{-1});
        if (n_prev > 0) {
            for (const PrefillRequest& req : reqs) {
                const auto sid = static_cast<std::size_t>(req.slot_id);
                int32_t* const dst = host_prev + sid * k_max_ple_ngram;
                const auto& src = state_->host_slot_ple_prev[sid];
                for (int i = 0; i < n_prev; ++i) {
                    dst[i] = src[static_cast<std::size_t>(i)];
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_slot_ple_prev, host_prev,
            static_cast<std::size_t>(slots) * k_max_ple_ngram * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
    }
    if (total_tokens > 0 || upload_ple_prev) {
        state_->prefill_tok_done[idx].record(stream);
        state_->prefill_tok_in_flight[idx] = true;
    }
}

void Qwen4Runtime::stage_embed_if_host(std::span<const int32_t> tokens) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= k_max_decode_m, "qwen4: host embed stage exceeds k_max_decode_m");
    const std::size_t rb = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(id >= 0 && id < model_.vocab_size, "qwen4: token id out of range");
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_embed_stage + static_cast<std::size_t>(i) * model_.hidden,
            base + static_cast<std::size_t>(id) * rb, rb, cudaMemcpyHostToDevice, stream_.get()));
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                                   nn::Tensor<const __nv_bfloat16> hc_state,
                                                   nn::Tensor<const __nv_bfloat16> pre_normed,
                                                   float* inject_out, bool xn_q8_ready,
                                                   bool emit_x_q8, uint16_t* taps, int num_taps,
                                                   int tap_slot, bool& x_q8_ready) const {
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_lowrank = model_.hc_lowrank > 0 ? model_.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    x_q8_ready = false;

    auto mixed = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();
    nn::Tensor<const __nv_bfloat16> xn = pre_normed;
    bool q8_xn = (pre_normed.rows > 0) && xn_q8_ready;
    if (pre_normed.rows == 0) {
        auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
        if (!c.is_measuring()) {
            const bool want_xn_q8 = hc_down_is_dp4a(hc, tokens);
            const kernels::dense::Q8Scratch q8_xn_buf =
                want_xn_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            q8_xn = kernels_q4::grouped_rms_norm_bf16(
                hc_state.data, hc.norm, xn_buf.data, tokens, hc_count, hidden, model_.rms_norm_eps,
                c.stream, want_xn_q8 ? q8_xn_buf.qs : nullptr, want_xn_q8 ? q8_xn_buf.ds : nullptr);
        }
        xn = xn_buf;
    }

    const weights::Dense& down_w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    const int tail_rows = (inject_out != nullptr && hc.has_merged_down_inject()) ? hc_count : 0;
    const bool use_small_hc_mix =
        cfg_.facts.cc_major >= 8 &&
        (!emit_x_q8 || tokens <= kernels::dense::k_max_batch_decode_m) &&
        (inject_out == nullptr || hc.has_merged_down_inject()) &&
        kernels::dense::supports_small_gemm_hc_mix(down_w, hc.up, tokens, hc_lowrank, tail_rows,
                                                   hc_count, hidden);
    if (use_small_hc_mix) {
        auto hws = c.alloc_ws(kernels::dense::small_gemm_hc_mix_scratch_bytes(
            tokens, hc_dim, down_w.rows, hc_lowrank));
        if (!c.is_measuring()) {
            const bool want_tap =
                (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps);
            kernels::dense::small_gemm_hc_mix(
                xn.data, tokens, hc_dim, down_w, hc.up, hc_lowrank, tail_rows, hc_count, hidden,
                1.0f / static_cast<float>(hc_count), 2.0f, tail_rows > 0 ? inject_out : nullptr,
                mixed.data, want_tap ? taps : nullptr,
                want_tap ? static_cast<std::size_t>(num_taps) * hidden : 0u,
                want_tap ? static_cast<std::size_t>(tap_slot) * hidden : 0u, hws.data, hws.bytes,
                cfg_.facts, cfg_.profile.precision.paths, c.stream, emit_x_q8 ? 0 : -1);
            x_q8_ready = emit_x_q8;
        }
        return mixed;
    }
    const bool want_lo_q8 = kernels::dense::can_prepare_q8_1(hc.up, tokens);
    const bool use_fused_down =
        (want_lo_q8 || kernels::dense::is_native_format(down_w.format)) &&
        (inject_out == nullptr || hc.has_merged_down_inject()) &&
        kernels::dense::can_gemv_silu_q8(down_w, tokens, hc_lowrank, tail_rows);
    const bool use_fused_up =
        (!emit_x_q8 || !kernels::dense::is_native_format(hc.up.format)) &&
        kernels::dense::can_gemv_gated_mix(hc.up, tokens, hc_count, hidden);
    const int lo_q8_slot = (use_fused_down || use_fused_up) ? 1 : 0;
    bool lo_q8 = false;
    nn::Tensor<__nv_bfloat16> lo{nullptr, tokens, hc_lowrank};
    if (use_fused_down) {
        lo_q8 = want_lo_q8;
        if (!want_lo_q8) lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
        if (!c.is_measuring()) {
            kernels::dense::SiluQ8Spec spec{};
            spec.silu_rows = hc_lowrank;
            spec.tail_rows = tail_rows;
            spec.pre_scale = 1.0f / static_cast<float>(hc_count);
            spec.tail_scale = 2.0f;
            spec.q8_in_slot = 0;
            spec.q8_out_slot = lo_q8_slot;
            kernels::dense::gemv_silu_q8(xn.data, tokens, hc_dim, down_w, spec, q8_xn,
                                         want_lo_q8 ? nullptr : lo.data,
                                         tail_rows > 0 ? inject_out : nullptr, cfg_.facts,
                                         cfg_.profile.precision.paths, c.stream);
        }
    } else {
        lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
        const bool emit_lo_q8 = !c.is_measuring() && want_lo_q8;
        const kernels::dense::Q8Scratch q8_lo =
            emit_lo_q8 ? kernels::dense::q8_1_scratch(lo_q8_slot) : kernels::dense::Q8Scratch{};
        if (hc.has_merged_down_inject()) {
            auto raw = run_linear_bf16_prepared(c, hc.down_inject, xn, q8_xn);
            if (!c.is_measuring()) {
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw.data, nullptr, lo.data, inject_out, tokens, hc_lowrank, hc_count, true,
                    c.stream, q8_lo.qs, q8_lo.ds);
            }
        } else {
            if (!q8_xn && inject_out != nullptr && hc.inject.data != nullptr) {
                q8_xn = prepare_shared_x(c, xn, {&hc.down, &hc.inject});
            }
            const QuantAct qx_hc =
                (inject_out != nullptr && hc.inject.data != nullptr)
                    ? prepare_prefill_act(c, xn, {&hc.down, &hc.inject})
                    : QuantAct{};
            auto raw_lo = run_linear_bf16_prepared(c, hc.down, xn, q8_xn, &qx_hc);
            nn::Tensor<__nv_bfloat16> raw_inj{};
            if (inject_out != nullptr && hc.inject.data != nullptr) {
                raw_inj = run_linear_bf16_prepared(c, hc.inject, xn, q8_xn, &qx_hc);
            }
            if (!c.is_measuring()) {
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw_lo.data, raw_inj.data, lo.data, inject_out, tokens, hc_lowrank, hc_count,
                    false, c.stream, q8_lo.qs, q8_lo.ds);
            }
        }
    }

    if (use_fused_up) {
        if (!c.is_measuring()) {
            kernels::dense::GatedMixSpec spec{};
            spec.groups = hc_count;
            spec.group_dim = hidden;
            spec.q8_in_slot = lo_q8_slot;
            spec.q8_out_slot = 0;
            spec.emit_q8 = emit_x_q8;
            if (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps) {
                spec.tap_out = taps;
                spec.tap_row_elems = static_cast<std::size_t>(num_taps) * hidden;
                spec.tap_col_offset = static_cast<std::size_t>(tap_slot) * hidden;
            }
            kernels::dense::gemv_gated_mix(lo.data, xn.data, tokens, hc_lowrank, hc.up, spec,
                                           lo_q8, mixed.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream);
        }
        x_q8_ready = emit_x_q8;
    } else {
        auto gate = run_linear_bf16_prepared(c, hc.up, lo, lo_q8, nullptr, lo_q8_slot);
        if (!c.is_measuring()) {
            const kernels::dense::Q8Scratch q8_x =
                emit_x_q8 ? kernels::dense::q8_1_scratch(0) : kernels::dense::Q8Scratch{};
            x_q8_ready = kernels_q4::hc_pre_mix(xn.data, gate.data, mixed.data, tokens, hidden,
                                                hc_count, c.stream, taps, num_taps, tap_slot,
                                                q8_x.qs, q8_x.ds);
        }
    }
    return mixed;
}

void Qwen4Runtime::run_ple_layer(nn::Ctx& c, const LayerWeights& lw,
                                 nn::Tensor<__nv_bfloat16> hc_state, int tokens,
                                 const DeferredStash* deferred, const int32_t* ple_tokens_dev,
                                 int slot_id,
                                 std::span<const PrefillSlotSlice> prefill_slices) const {
    if (!state_->has_ple || !lw.ple.valid() || tokens <= 0) return;

    const PleParams& pp = weights_->ple_table.params();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, 0, nullptr};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);

    auto tmp = c.scope();
    auto ple_emb = c.alloc<__nv_bfloat16>(tokens, pp.embed_dim);
    if (!c.is_measuring()) {
        if (weights_->ple_uva_dev_ptr != nullptr && ple_tokens_dev != nullptr) {
            if (!prefill_slices.empty()) {
                for (const PrefillSlotSlice& sl : prefill_slices) {
                    kernels_q4::ple_uva_gather_dequant(
                        weights_->ple_table.storage(), weights_->ple_uva_dev_ptr,
                        weights_->ple_dev_params,
                        ple_tokens_dev + static_cast<std::size_t>(sl.offset),
                        state_->dev_slot_ple_prev +
                            static_cast<std::size_t>(sl.slot_id) * k_max_ple_ngram,
                        nullptr, sl.tokens,
                        ple_emb.data + static_cast<std::size_t>(sl.offset) *
                                           static_cast<std::size_t>(pp.embed_dim),
                        c.stream);
                }
            } else {
                const int8_t* tree_parent =
                    (deferred != nullptr && deferred->tree_spec != nullptr)
                        ? deferred->tree_spec->parent
                        : nullptr;
                kernels_q4::ple_uva_gather_dequant(
                    weights_->ple_table.storage(), weights_->ple_uva_dev_ptr,
                    weights_->ple_dev_params, ple_tokens_dev, state_->dev_ple_prev, tree_parent,
                    tokens, ple_emb.data, c.stream);
            }
        } else {
            const weights::Storage st = weights_->ple_table.storage();
            void* const raw_dev =
                state_->ple_dev_raw[static_cast<std::size_t>(state_->ple_active_slot)].data();
            if (const auto dfmt = model::storage_to_dense(st); dfmt.has_value()) {
                weights::Dense raw_d{raw_dev, nullptr, nullptr, nullptr,
                                     tokens * pp.n_heads, pp.head_dim, 0, *dfmt};
                kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
            } else {
                kernels_q4::dequant_ple_scalar(raw_dev, st, weights_->ple_table.fp8_scale(),
                                               tokens * pp.embed_dim, ple_emb.data, c.stream);
            }
        }
    }

    const bool q8_ple = prepare_shared_x(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    const QuantAct qx_ple = prepare_prefill_act(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    auto key = run_linear_bf16_prepared(c, lw.ple.key, ple_emb, q8_ple, &qx_ple);
    auto val = run_linear_bf16_prepared(c, lw.ple.value, ple_emb, q8_ple, &qx_ple);
    auto query = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);

    if (!c.is_measuring()) {
        kernels_q4::grouped_rms_norm_bf16(key.data, lw.ple.norm_key, key.data, tokens, hc_count,
                                          hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, query.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::ple_gate_value(key.data, query.data, val.data, gated.data, tokens, hc_count,
                                   hidden, c.stream);
        kernels_q4::grouped_rms_norm_bf16(gated.data, lw.ple.norm_conv, gated_norm.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        if (deferred != nullptr && deferred->ple_conv_in != nullptr) {
            float* const ple_conv_s =
                state_->ple_conv +
                static_cast<std::size_t>(slot_id) *
                    static_cast<std::size_t>(state_->ple_conv_slot_stride);
            kernels_q4::ple_dilated_conv1d_silu_add_deferred(
                gated_norm.data, gated.data, lw.ple.conv_w, ple_conv_s, hc_state.data,
                deferred->ple_conv_in, tokens, hc_dim, pp.conv_k, pp.ngram_size,
                deferred->tree_spec, c.stream);
        } else {
            for (const PrefillSlotSlice& sl : slices) {
                const std::size_t row_off =
                    static_cast<std::size_t>(sl.offset) * static_cast<std::size_t>(hc_dim);
                float* const ple_conv_s =
                    state_->ple_conv +
                    static_cast<std::size_t>(sl.slot_id) *
                        static_cast<std::size_t>(state_->ple_conv_slot_stride);
                kernels_q4::ple_dilated_conv1d_silu_add(
                    gated_norm.data + row_off, gated.data + row_off, lw.ple.conv_w, ple_conv_s,
                    ple_conv_s, hc_state.data + row_off, sl.tokens, hc_dim, pp.conv_k,
                    pp.ngram_size, c.stream, nullptr, -1, 0);
            }
        }
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_gdn_layer(
    nn::Ctx& c, const LayerWeights& lw, int gdn_idx, nn::Tensor<const __nv_bfloat16> x,
    bool x_q8_ready, bool is_prefill, const DeferredStash* deferred, int slot_id,
    std::span<const PrefillSlotSlice> prefill_slices) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, 0, nullptr};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);
    const bool l2_persist_on =
        cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
    const kernels::gdn::Shape shape =
        make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, lw.gdn.head_map, 1,
                       l2_persist_on);
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool use_deferred = (deferred != nullptr && deferred->gdn_qkv != nullptr);
    const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
    const std::optional<weights::Dense> qkvz_only =
        (merged_qkvz && lw.gdn.qkv_z_has_ba && use_deferred)
            ? slice_dense_rows(lw.gdn.qkv_z, 0, qkv_dim + val_dim)
            : std::nullopt;
    const weights::Dense& qkvz_w = qkvz_only.has_value() ? *qkvz_only : lw.gdn.qkv_z;
    const bool merged_qkvz_ba = merged_qkvz && lw.gdn.qkv_z_has_ba && !qkvz_only.has_value();
    const bool merged_ba = (lw.gdn.ba.data != nullptr);

    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {merged_qkvz ? &qkvz_w : &lw.gdn.qkv,
                          merged_qkvz ? nullptr : &lw.gdn.z,
                          merged_qkvz_ba ? nullptr : (merged_ba ? &lw.gdn.ba : &lw.gdn.b),
                          (merged_qkvz_ba || merged_ba) ? nullptr : &lw.gdn.a});

    const QuantAct qx_gdn =
        is_prefill
            ? prepare_prefill_act(c, x,
                                  {merged_qkvz ? &qkvz_w : &lw.gdn.qkv,
                                   merged_qkvz ? nullptr : &lw.gdn.z,
                                   merged_qkvz_ba ? nullptr : (merged_ba ? &lw.gdn.ba : &lw.gdn.b),
                                   (merged_qkvz_ba || merged_ba) ? nullptr : &lw.gdn.a})
            : QuantAct{};

    const auto is_par_ba_fmt = [](weights::DenseFormat f) noexcept {
        return f == weights::DenseFormat::fp8 || f == weights::DenseFormat::int8 ||
               f == weights::DenseFormat::bf16 || f == weights::DenseFormat::q5_k ||
               f == weights::DenseFormat::q6_k || f == weights::DenseFormat::q4_k ||
               f == weights::DenseFormat::q8_0;
    };
    const int eff_sms = cfg_.facts.sms > 0 ? cfg_.facts.sms : 82;
    const bool qkvz_no_splitk = (qkvz_w.layout == weights::DenseLayout::s8tc_16x32)
                                    ? ((qkvz_w.rows / 16) >= 3 * eff_sms)
                                    : ((qkvz_w.rows / 16) >= eff_sms);
    const bool qkvz_q8_ok = kernels::dense::is_native_format(qkvz_w.format) || q8_x;
    const bool ba_q8_ok = kernels::dense::is_native_format(lw.gdn.ba.format) || q8_x;
    const bool par_ba = !is_prefill && !c.is_measuring() && state_->aux_stream && qkvz_q8_ok &&
                        ba_q8_ok && merged_qkvz && merged_ba && !merged_qkvz_ba &&
                        is_par_ba_fmt(qkvz_w.format) && is_par_ba_fmt(lw.gdn.ba.format) &&
                        (kernels::dense::supports_gemv(qkvz_w, tokens) ||
                         kernels::dense::can_prepare_q8_1(qkvz_w, tokens)) &&
                        (kernels::dense::supports_gemv(lw.gdn.ba, tokens) ||
                         kernels::dense::can_prepare_q8_1(lw.gdn.ba, tokens)) &&
                        qkvz_no_splitk;
    const cudaStream_t gdn_main_stream = c.stream;
    const __nv_bfloat16* qkv_in = nullptr;
    const __nv_bfloat16* z_in = nullptr;
    int qkv_stride = qkv_dim;
    int z_stride = val_dim;
    int ba_stride = merged_ba ? (2 * shape.v_heads) : shape.v_heads;
    nn::Tensor<__nv_bfloat16> ba{};
    nn::Tensor<__nv_bfloat16> b{};
    nn::Tensor<__nv_bfloat16> a{};
    if (par_ba) {
        ba = use_deferred ? nn::Tensor<__nv_bfloat16>{deferred->gdn_ba[gdn_idx], tokens,
                                                      2 * shape.v_heads}
                          : c.alloc<__nv_bfloat16>(tokens, 2 * shape.v_heads);
        state_->fork_event.record(gdn_main_stream);
    }
    if (merged_qkvz) {
        auto qkvz = run_linear_bf16_prepared(c, qkvz_w, x, q8_x, &qx_gdn);
        const int row_stride = qkv_dim + val_dim + (merged_qkvz_ba ? (2 * shape.v_heads) : 0);
        qkv_in = qkvz.data;
        z_in = qkvz.data ? (qkvz.data + qkv_dim) : nullptr;
        qkv_stride = row_stride;
        z_stride = row_stride;
        if (merged_qkvz_ba) {
            ba = {qkvz.data ? (qkvz.data + qkv_dim + val_dim) : nullptr, tokens,
                  2 * shape.v_heads};
            ba_stride = row_stride;
            if (use_deferred && !c.is_measuring() && deferred->gdn_ba != nullptr &&
                deferred->gdn_ba[gdn_idx] != nullptr) {
                kernels_q4::copy_strided_bf16(ba.data, row_stride, deferred->gdn_ba[gdn_idx],
                                              2 * shape.v_heads, tokens, 2 * shape.v_heads,
                                              c.stream);
            }
            if (tokens == 1) {
                b = {ba.data, 1, shape.v_heads};
                a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
            }
        }
    } else {
        auto qkv = run_linear_bf16_prepared(c, lw.gdn.qkv, x, q8_x, &qx_gdn);
        auto z = run_linear_bf16_prepared(c, lw.gdn.z, x, q8_x, &qx_gdn);
        qkv_in = qkv.data;
        z_in = z.data;
    }
    if (par_ba) {
        state_->fork_event.wait(state_->aux_stream.get());
        c.stream = state_->aux_stream.get();
        run_linear_bf16_prepared(c, lw.gdn.ba, x, ba, q8_x, &qx_gdn);
        state_->join_event.record(state_->aux_stream.get());
        c.stream = gdn_main_stream;
        if (tokens == 1) {
            b = {ba.data, 1, shape.v_heads};
            a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
        }
    }

    if (!par_ba && !merged_qkvz_ba) {
        if (merged_ba) {
            if (use_deferred) {
                ba = {deferred->gdn_ba[gdn_idx], tokens, 2 * shape.v_heads};
                run_linear_bf16_prepared(c, lw.gdn.ba, x, ba, q8_x, &qx_gdn);
            } else {
                ba = run_linear_bf16_prepared(c, lw.gdn.ba, x, q8_x, &qx_gdn);
            }
            if (tokens == 1) {
                b = {ba.data, 1, shape.v_heads};
                a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
            }
        } else {
            if (use_deferred) {
                __nv_bfloat16* const ba_base = deferred->gdn_ba[gdn_idx];
                b = {ba_base, tokens, shape.v_heads};
                a = {ba_base ? (ba_base + static_cast<std::size_t>(deferred->gdn_ba_split_stride) *
                                              shape.v_heads)
                             : nullptr,
                     tokens, shape.v_heads};
                run_linear_bf16_prepared(c, lw.gdn.b, x, b, q8_x, &qx_gdn);
                run_linear_bf16_prepared(c, lw.gdn.a, x, a, q8_x, &qx_gdn);
            } else {
                b = run_linear_bf16_prepared(c, lw.gdn.b, x, q8_x, &qx_gdn);
                a = run_linear_bf16_prepared(c, lw.gdn.a, x, q8_x, &qx_gdn);
            }
        }
    }

    nn::Tensor<__nv_bfloat16> qkv_conv =
        use_deferred ? nn::Tensor<__nv_bfloat16>{deferred->gdn_qkv[gdn_idx], tokens, qkv_dim}
                     : c.alloc<__nv_bfloat16>(tokens, qkv_dim);
    auto core_out = c.alloc<__nv_bfloat16>(tokens, val_dim);

    const auto gi = static_cast<std::size_t>(gdn_idx);
    float* const conv_s =
        gi < state_->gdn_conv.size()
            ? (state_->gdn_conv[gi] +
               static_cast<std::size_t>(slot_id) *
                   static_cast<std::size_t>(state_->gdn_conv_slot_stride))
            : nullptr;
    float* const rec_s =
        gi < state_->gdn_rec.size()
            ? (state_->gdn_rec[gi] +
               static_cast<std::size_t>(slot_id) *
                   static_cast<std::size_t>(state_->gdn_rec_slot_stride))
            : nullptr;

    bool out_q8 = false;
    bool norm_done = false;
    bool fused_conv_done = false;
    bool waited_ba = false;
    if (!is_prefill && !use_deferred && !c.is_measuring() && tokens == 1 &&
        shape.head_dim == 128 && shape.conv_k == 4 && state_->gdn_norm_counters != nullptr &&
        kernels::dense::can_prepare_q8_1(lw.gdn.out, 1)) {
        if (par_ba) {
            state_->join_event.wait(gdn_main_stream);
            waited_ba = true;
        }
        const __nv_bfloat16* const a_ptr = merged_ba ? (ba.data + shape.v_heads) : a.data;
        const __nv_bfloat16* const b_ptr = merged_ba ? ba.data : b.data;
        const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch();
        if (kernels::gdn::recurrent_step_conv_norm_gated_q8(
                shape, qkv_in, lw.gdn.conv_w, conv_s, a_ptr, b_ptr, lw.gdn.a_log, lw.gdn.dt_bias,
                lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in, lw.gdn.norm_w, core_out.data, q8.qs, q8.ds,
                state_->gdn_norm_counters, c.stream)) {
            out_q8 = true;
            norm_done = true;
            fused_conv_done = true;
        }
    }

    if (!c.is_measuring() && !fused_conv_done) {
        if (use_deferred) {
            kernels::gdn::conv1d_silu_deferred(
                qkv_in, qkv_stride, lw.gdn.conv_w, conv_s, qkv_conv.data,
                deferred->gdn_conv_in[gdn_idx], tokens, qkv_dim, shape.conv_k, deferred->tree_spec,
                c.stream);
        } else if (is_prefill) {
            for (const PrefillSlotSlice& sl : slices) {
                float* const conv_slot =
                    gi < state_->gdn_conv.size()
                        ? (state_->gdn_conv[gi] +
                           static_cast<std::size_t>(sl.slot_id) *
                               static_cast<std::size_t>(state_->gdn_conv_slot_stride))
                        : nullptr;
                const std::size_t in_off =
                    static_cast<std::size_t>(sl.offset) * static_cast<std::size_t>(qkv_stride);
                const std::size_t out_off =
                    static_cast<std::size_t>(sl.offset) * static_cast<std::size_t>(qkv_dim);
                kernels::gdn::conv1d_silu_strided(
                    qkv_in + in_off, qkv_stride, lw.gdn.conv_w, conv_slot, conv_slot,
                    qkv_conv.data + out_off, sl.tokens, qkv_dim, shape.conv_k, c.stream, nullptr,
                    -1, 0);
            }
        } else {
            kernels::gdn::conv1d_silu_strided(qkv_in, qkv_stride, lw.gdn.conv_w, conv_s, conv_s,
                                              qkv_conv.data, tokens, qkv_dim, shape.conv_k,
                                              c.stream, nullptr, -1, 0);
        }
        if (par_ba && !waited_ba) {
            state_->join_event.wait(gdn_main_stream);
        }
    }

    const __nv_bfloat16* const q_ptr = qkv_conv.data;
    const __nv_bfloat16* const k_ptr = qkv_conv.data ? (qkv_conv.data + key_dim) : nullptr;
    const __nv_bfloat16* const v_ptr = qkv_conv.data ? (qkv_conv.data + 2 * key_dim) : nullptr;

    if (!is_prefill) {
        if (!c.is_measuring() && !fused_conv_done) {
            const __nv_bfloat16* const a_ptr = merged_ba ? (ba.data + shape.v_heads) : a.data;
            const __nv_bfloat16* const b_ptr = merged_ba ? ba.data : b.data;
            const bool want_q8 = kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens);
            if (use_deferred) {
                const kernels::dense::Q8Scratch q8 =
                    want_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
                out_q8 = kernels::gdn::recurrent_step_deferred_norm_gated_q8(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, z_in, z_stride,
                    lw.gdn.norm_w, core_out.data, want_q8 ? q8.qs : nullptr,
                    want_q8 ? q8.ds : nullptr, state_->gdn_norm_counters, tokens,
                    deferred->tree_spec, c.stream, ba_stride);
                norm_done = true;
            } else if (want_q8 && state_->gdn_norm_counters != nullptr) {
                const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch();
                out_q8 = kernels::gdn::recurrent_step_fused_norm_gated_q8(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in,
                    z_stride, lw.gdn.norm_w, core_out.data, q8.qs, q8.ds,
                    state_->gdn_norm_counters, tokens, c.stream, nullptr, -1, 0, ba_stride);
                norm_done = true;
            } else {
                kernels::gdn::recurrent_step_fused_snap16(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, core_out.data,
                    tokens, c.stream, nullptr, -1, 0, ba_stride);
            }
        }
    } else {
        auto g_buf = c.alloc<float>(tokens, shape.v_heads);
        auto beta_buf = c.alloc<float>(tokens, shape.v_heads);
        const std::size_t wy_bytes = kernels::gdn::prefill_workspace_bytes(shape, tokens);
        auto wy_buf =
            wy_bytes > 0 ? c.alloc<uint8_t>(1, static_cast<int>(wy_bytes)) : nn::Tensor<uint8_t>{};
        if (!c.is_measuring()) {
            if ((merged_ba || merged_qkvz_ba) && tokens > 1) {
                kernels_q4::gdn_compute_gates_strided(ba.data, ba_stride, lw.gdn.a_log,
                                                      lw.gdn.dt_bias, tokens, shape.v_heads,
                                                      g_buf.data, beta_buf.data, c.stream,
                                                      lw.gdn.a_is_neg_exp);
            } else {
                kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias, tokens,
                                            shape.v_heads, g_buf.data, beta_buf.data, c.stream,
                                            lw.gdn.a_is_neg_exp);
            }
            for (const PrefillSlotSlice& sl : slices) {
                float* const rec_slot =
                    gi < state_->gdn_rec.size()
                        ? (state_->gdn_rec[gi] +
                           static_cast<std::size_t>(sl.slot_id) *
                               static_cast<std::size_t>(state_->gdn_rec_slot_stride))
                        : nullptr;
                const std::size_t qkv_off =
                    static_cast<std::size_t>(sl.offset) * static_cast<std::size_t>(qkv_dim);
                const std::size_t gate_off =
                    static_cast<std::size_t>(sl.offset) * static_cast<std::size_t>(shape.v_heads);
                const std::size_t out_off =
                    static_cast<std::size_t>(sl.offset) * static_cast<std::size_t>(val_dim);
                kernels::gdn::prefill(shape, q_ptr + qkv_off, k_ptr + qkv_off, v_ptr + qkv_off,
                                      qkv_dim, qkv_dim, qkv_dim, g_buf.data + gate_off,
                                      beta_buf.data + gate_off, rec_slot,
                                      use_deferred ? nullptr : rec_slot, core_out.data + out_off,
                                      sl.tokens, c.stream, wy_buf.data, wy_bytes);
            }
        }
    }

    if (!c.is_measuring() && !norm_done) {
        const bool use_strided_z = merged_qkvz && tokens > 1;
        if (!is_prefill && kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens)) {
            const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch();
            out_q8 = use_strided_z
                         ? kernels::gdn::rms_norm_gated_sigmoid_strided_q8(
                               core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds, c.stream)
                         : kernels::gdn::rms_norm_gated_sigmoid_q8(
                               core_out.data, z_in, lw.gdn.norm_w, tokens * shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds,
                               c.stream);
        } else if (use_strided_z) {
            kernels::gdn::rms_norm_gated_sigmoid_strided(
                core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads, shape.head_dim,
                shape.rms_eps, core_out.data, c.stream);
        } else {
            kernels::gdn::rms_norm_gated_sigmoid(core_out.data, z_in, lw.gdn.norm_w,
                                                 tokens * shape.v_heads, shape.head_dim,
                                                 shape.rms_eps, core_out.data, c.stream);
        }
    }
    run_linear_bf16_prepared(c, lw.gdn.out, core_out, out, out_q8);
    return out;
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_qsa_layer(
    nn::Ctx& c, const LayerWeights& lw, int full_idx, nn::Tensor<const __nv_bfloat16> x,
    bool x_q8_ready, int pos0, const int64_t* pos_dev, const int32_t* mrope_thw, bool is_prefill,
    bool sparse_qsa, const DeferredStash* deferred, int slot_id, const int32_t* block_table,
    std::span<const PrefillSlotSlice> prefill_slices) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int idx_q_heads = model_.indexer_q_heads > 0 ? model_.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = idx_budget / idx_ratio;
    const PrefillSlotSlice single_slice{slot_id, 0, tokens, pos0, block_table};
    const std::span<const PrefillSlotSlice> slices =
        !prefill_slices.empty() ? prefill_slices : std::span<const PrefillSlotSlice>(&single_slice, 1);
    const bool is_packed = !prefill_slices.empty();

    const kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    bool any_sparse = false;
    if (top_blocks > 0) {
        if (is_prefill && pos_dev == nullptr) {
            for (const PrefillSlotSlice& sl : slices) {
                if (((sl.start_pos + sl.tokens) / idx_ratio) > top_blocks) {
                    any_sparse = true;
                    break;
                }
            }
        } else {
            any_sparse = sparse_qsa;
        }
    }
    const bool need_idx_q = any_sparse || c.is_measuring();
    const int idx_q_dim = idx_q_heads * idx_hd;
    const int idx_k_dim = idx_kv_heads * idx_hd;
    const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
    const auto idx_k_slice = (merged_idx_qk && !need_idx_q)
                                 ? slice_dense_rows(lw.qsa.idx_qk, idx_q_dim, idx_k_dim)
                                 : std::nullopt;
    const bool run_merged_idx_qk = merged_idx_qk && !idx_k_slice.has_value();
    const weights::Dense& idx_k_w = idx_k_slice.has_value() ? *idx_k_slice : lw.qsa.idx_k;
    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                          run_merged_idx_qk ? &lw.qsa.idx_qk
                                            : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                          run_merged_idx_qk ? nullptr : &idx_k_w});

    const QuantAct qx_qsa =
        is_prefill
            ? prepare_prefill_act(c, x,
                                  {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                   lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                   lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                   run_merged_idx_qk ? &lw.qsa.idx_qk
                                                     : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                                   run_merged_idx_qk ? nullptr : &idx_k_w})
            : QuantAct{};

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
    const bool stash_k_idx = (deferred != nullptr && deferred->qsa_k_idx != nullptr);
    const auto is_par_idx_w = [&](const weights::Dense& w) noexcept {
        const bool fmt_ok = w.format == weights::DenseFormat::bf16 ||
                            w.format == weights::DenseFormat::fp8 ||
                            w.format == weights::DenseFormat::int8 ||
                            w.format == weights::DenseFormat::q5_k ||
                            w.format == weights::DenseFormat::q6_k ||
                            w.format == weights::DenseFormat::q4_k ||
                            w.format == weights::DenseFormat::q8_0;
        const bool q8_ok = kernels::dense::is_native_format(w.format) || q8_x;
        return fmt_ok && q8_ok &&
               (kernels::dense::supports_gemv(w, tokens) ||
                kernels::dense::can_prepare_q8_1(w, tokens));
    };
    const int eff_sms_qsa = cfg_.facts.sms > 0 ? cfg_.facts.sms : 82;
    const bool qkv_no_splitk = (lw.qsa.qkv.layout == weights::DenseLayout::s8tc_16x32)
                                   ? ((lw.qsa.qkv.rows / 16) >= 3 * eff_sms_qsa)
                                   : ((lw.qsa.qkv.rows / 16) >= eff_sms_qsa);
    const bool fork_idx =
        !is_prefill && !c.is_measuring() && state_->aux_stream && merged_qkv && qkv_no_splitk &&
        (kernels::dense::is_native_format(lw.qsa.qkv.format) || q8_x) &&
        (kernels::dense::supports_gemv(lw.qsa.qkv, tokens) ||
         kernels::dense::can_prepare_q8_1(lw.qsa.qkv, tokens)) &&
        lw.qsa.qkv.format != weights::DenseFormat::exl3 && lw.qsa.qkv.rows > 2048 &&
        (run_merged_idx_qk ? is_par_idx_w(lw.qsa.idx_qk)
                           : ((!need_idx_q || is_par_idx_w(lw.qsa.idx_q)) &&
                              is_par_idx_w(idx_k_w)));
    const cudaStream_t main_stream = c.stream;
    if (fork_idx) state_->fork_event.record(main_stream);

    const __nv_bfloat16* qg_ptr = nullptr;
    const __nv_bfloat16* k_src_ptr = nullptr;
    const __nv_bfloat16* v_src_ptr = nullptr;
    int qg_row_stride = qg_dim;
    int k_src_stride = kv_dim;
    int v_src_stride = kv_dim;
    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (merged_qkv) {
        auto qkv = run_linear_bf16_prepared(c, lw.qsa.qkv, x, q8_x, &qx_qsa);
        const int qkv_stride = qg_dim + 2 * kv_dim;
        qg_ptr = qkv.data;
        k_src_ptr = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src_ptr = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        qg_row_stride = (tokens == 1) ? qg_dim : qkv_stride;
        k_src_stride = qkv_stride;
        v_src_stride = qkv_stride;
        if (tokens == 1 && (qg_dim & 7) == 0 && (kv_dim & 7) == 0) {
            k = {qkv.data ? qkv.data + qg_dim : nullptr, 1, kv_dim};
            v = {qkv.data ? qkv.data + qg_dim + kv_dim : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        }
    } else {
        auto qg = run_linear_bf16_prepared(c, lw.qsa.q, x, q8_x, &qx_qsa);
        k = run_linear_bf16_prepared(c, lw.qsa.k, x, q8_x, &qx_qsa);
        v = run_linear_bf16_prepared(c, lw.qsa.v, x, q8_x, &qx_qsa);
        qg_ptr = qg.data;
        k_src_ptr = k.data;
        v_src_ptr = v.data;
    }

    const __nv_bfloat16* idx_src_ptr = nullptr;
    int idx_src_stride = idx_q_dim;
    nn::Tensor<__nv_bfloat16> q_idx{};
    nn::Tensor<__nv_bfloat16> k_idx{};
    if (fork_idx) {
        state_->fork_event.wait(state_->aux_stream.get());
        c.stream = state_->aux_stream.get();
    }
    if (run_merged_idx_qk) {
        auto qk_idx = run_linear_bf16_prepared(c, lw.qsa.idx_qk, x, q8_x, &qx_qsa);
        idx_src_ptr = qk_idx.data;
        idx_src_stride = idx_q_dim + idx_k_dim;
        if (!stash_k_idx && tokens == 1 && (idx_q_dim & 7) == 0) {
            if (need_idx_q) q_idx = {qk_idx.data, 1, idx_q_dim};
            k_idx = {qk_idx.data ? qk_idx.data + idx_q_dim : nullptr, 1, idx_k_dim};
        } else {
            if (need_idx_q) q_idx = c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
            k_idx = stash_k_idx ? nn::Tensor<__nv_bfloat16>{deferred->qsa_k_idx[full_idx], tokens,
                                                            idx_k_dim}
                                : c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
        }
    } else {
        if (need_idx_q) {
            q_idx = run_linear_bf16_prepared(c, lw.qsa.idx_q, x, q8_x, &qx_qsa);
            idx_src_ptr = q_idx.data;
        }
        if (stash_k_idx) {
            k_idx = {deferred->qsa_k_idx[full_idx], tokens, idx_k_dim};
            run_linear_bf16_prepared(c, idx_k_w, x, k_idx, q8_x, &qx_qsa);
        } else {
            k_idx = run_linear_bf16_prepared(c, idx_k_w, x, q8_x, &qx_qsa);
        }
    }
    if (fork_idx) {
        state_->join_event.record(state_->aux_stream.get());
        c.stream = main_stream;
    }

    auto offset_bytes = [](void* p, int slot, int64_t stride) noexcept -> void* {
        if (p == nullptr || slot == 0 || stride == 0) return p;
        return static_cast<std::byte*>(p) +
               static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
    };

    auto q = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    const __nv_bfloat16* const gate_ptr = qg_ptr ? (qg_ptr + head_dim) : nullptr;
    const int gate_hs = 2 * head_dim;
    const int gate_rs = qg_row_stride;
    const bool copy_k_idx = run_merged_idx_qk && (k_idx.data != idx_src_ptr + idx_q_dim);

    if (!is_prefill) {
        void* const k_sink_slot =
            offset_bytes(state_->kv_k_sink[full_idx], slot_id, state_->sink_slot_stride);
        void* const v_sink_slot =
            offset_bytes(state_->kv_v_sink[full_idx], slot_id, state_->sink_slot_stride);
        void* const k_win_slot =
            offset_bytes(state_->kv_k_win[full_idx], slot_id, state_->win_slot_stride);
        void* const v_win_slot =
            offset_bytes(state_->kv_v_win[full_idx], slot_id, state_->win_slot_stride);
        float* const qsa_tail_slot =
            state_->qsa_k_tail[full_idx]
                ? (state_->qsa_k_tail[full_idx] +
                   static_cast<std::size_t>(slot_id) *
                       static_cast<std::size_t>(state_->qsa_tail_slot_stride))
                : nullptr;
        if (!c.is_measuring()) {
            const int64_t rope_pos0 = static_cast<int64_t>(pos0) + state_->rope_pos_delta;
            const int8_t* tree_depth =
                (deferred != nullptr && deferred->tree_spec != nullptr) ? deferred->tree_spec->depth
                                                                        : nullptr;
            if (head_dim <= 256) {
                kernels_q4::qsa_qkv_prep_bf16(
                    qg_ptr, qg_row_stride, k_src_ptr, k_src_stride, v_src_ptr, v_src_stride,
                    lw.qsa.q_norm, lw.qsa.k_norm, q.data, k.data, v.data, tokens, q_heads, kv_heads,
                    head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta,
                    pos_dev ? int64_t{0} : rope_pos0, pos_dev ? (pos_dev + 1) : nullptr,
                    mrope_thw == nullptr, c.stream, tree_depth);
                if (mrope_thw != nullptr) {
                    kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                                       kv_heads, head_dim, rotary_dim,
                                                       model_.rope_theta, c.stream);
                }
            } else {
                if (merged_qkv && tokens > 1) {
                    auto qg_tmp = c.alloc<__nv_bfloat16>(tokens, qg_dim);
                    kernels_q4::split_qkv_bf16(qg_ptr, qg_tmp.data, k.data, v.data, tokens, qg_dim,
                                               kv_dim, kv_dim, c.stream);
                    kernels_q4::q_extract_rmsnorm(qg_tmp.data, lw.qsa.q_norm, q.data, tokens,
                                                  q_heads, head_dim, model_.rms_norm_eps, c.stream);
                } else {
                    kernels_q4::q_extract_rmsnorm(qg_ptr, lw.qsa.q_norm, q.data, tokens, q_heads,
                                                  head_dim, model_.rms_norm_eps, c.stream);
                }
                kernels::norm::rms_norm(k.data, lw.qsa.k_norm, tokens * kv_heads, head_dim,
                                        model_.rms_norm_eps, k.data, c.stream);
                if (mrope_thw != nullptr) {
                    kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                                       kv_heads, head_dim, rotary_dim,
                                                       model_.rope_theta, c.stream);
                } else {
                    kernels::rope::Args ra{};
                    ra.q = q.data;
                    ra.k = k.data;
                    ra.tokens = tokens;
                    ra.q_heads = q_heads;
                    ra.kv_heads = kv_heads;
                    ra.pos_offset = pos_dev ? int64_t{0} : rope_pos0;
                    ra.positions = pos_dev ? (pos_dev + 1) : nullptr;
                    ra.pos_stride = 0;
                    ra.params.theta = model_.rope_theta;
                    ra.params.head_dim = head_dim;
                    ra.params.rotary_dim = rotary_dim;
                    kernels::rope::apply_neox(ra, c.stream);
                }
            }
            if (fork_idx) state_->join_event.wait(main_stream);

            if (idx_hd <= 128) {
                if (any_sparse || copy_k_idx) {
                    kernels_q4::qsa_idx_prep_bf16(
                        idx_src_ptr, idx_src_stride, lw.qsa.idx_q_norm,
                        any_sparse ? q_idx.data : nullptr, copy_k_idx ? k_idx.data : nullptr,
                        tokens, idx_q_heads, idx_kv_heads, idx_hd, rotary_dim, model_.rms_norm_eps,
                        model_.rope_theta, pos_dev ? 0 : pos0, pos_dev, any_sparse, copy_k_idx,
                        c.stream, tree_depth);
                }
            } else {
                if (copy_k_idx) {
                    auto q_tmp = any_sparse ? q_idx : c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
                    kernels_q4::split_cols_bf16(idx_src_ptr, q_tmp.data, k_idx.data, tokens,
                                                idx_q_dim, idx_k_dim, c.stream);
                }
                if (any_sparse) {
                    kernels::norm::rms_norm(q_idx.data, lw.qsa.idx_q_norm, tokens * idx_q_heads,
                                            idx_hd, model_.rms_norm_eps, q_idx.data, c.stream);
                    kernels::rope::Args ira{};
                    ira.q = q_idx.data;
                    ira.tokens = tokens;
                    ira.q_heads = idx_q_heads;
                    ira.pos_offset = pos_dev ? 0 : pos0;
                    ira.positions = pos_dev;
                    ira.pos_stride = 0;
                    ira.params.theta = model_.rope_theta;
                    ira.params.head_dim = idx_hd;
                    ira.params.rotary_dim = rotary_dim;
                    kernels::rope::apply_neox(ira, c.stream);
                }
            }

            kernels::attn::GqaPackKv pk{};
            pk.format = state_->kv_fmt;
            pk.k = k.data;
            pk.v = v.data;
            pk.tokens = tokens;
            pk.pos0 = pos_dev ? 0 : pos0;
            pk.pos_dev = pos_dev;
            pk.k_cache = state_->kv_k[full_idx];
            pk.v_cache = state_->kv_v[full_idx];
            pk.aux_cache = state_->kv_aux[full_idx];
            pk.k_sink = k_sink_slot;
            pk.v_sink = v_sink_slot;
            pk.k_win = k_win_slot;
            pk.v_win = v_win_slot;
            pk.block_table = block_table;
            pk.max_pages = state_->max_pages_per_slot;
            pk.shape = shape;

            const bool is_tree = (deferred != nullptr && deferred->tree_spec != nullptr);
            if (stash_k_idx && (is_tree || !any_sparse)) {
                kernels::attn::gqa_pack_kv(pk, c.stream);
            } else {
                kernels::attn::QsaIndexAppend app{};
                app.k_raw = k_idx.data;
                app.k_norm_weight = lw.qsa.idx_k_norm;
                app.norm_eps = model_.rms_norm_eps;
                app.rotary_dim = rotary_dim;
                app.rope_theta = model_.rope_theta;
                app.head_dim = idx_hd;
                app.compress_ratio = idx_ratio;
                app.tokens = tokens;
                app.pos0 = pos_dev ? 0 : pos0;
                app.pos_dev = pos_dev;
                app.k_raw_tail = qsa_tail_slot;
                app.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                app.save_tail = !stash_k_idx;
                app.block_table = block_table;
                app.max_pages = state_->max_pages_per_slot;
                kernels::attn::gqa_pack_and_index_append(pk, app, c.stream);
            }
        }

        nn::Tensor<int32_t> sel_blocks{};
        nn::Tensor<int32_t> sel_counts{};
        nn::Workspace sel_ws{};
        if (any_sparse || c.is_measuring()) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
            sel_counts = c.alloc<int32_t>(tokens, 1);
            sel_ws = c.alloc_ws(
                kernels::attn::qsa_index_select_scratch_bytes(tokens, state_->max_qsa_blocks));
        }
        auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_scratch_bytes(tokens, shape));

        if (!c.is_measuring()) {
            const bool is_tree = (deferred != nullptr && deferred->tree_spec != nullptr);
            if (any_sparse) {
                kernels::attn::QsaIndexSelect sel{};
                sel.q_idx = q_idx.data;
                sel.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                sel.m = tokens;
                sel.q_heads = idx_q_heads;
                sel.head_dim = idx_hd;
                sel.compress_ratio = idx_ratio;
                sel.budget_tokens = idx_budget;
                sel.pos0 = pos_dev ? 0 : pos0;
                sel.pos_dev = pos_dev;
                sel.max_blocks = state_->max_qsa_blocks;
                sel.scratch = sel_ws.data;
                sel.scratch_bytes = sel_ws.bytes;
                sel.selected_blocks = sel_blocks.data;
                sel.selected_counts = sel_counts.data;
                sel.tree_mode = is_tree;
                sel.sort_output = false;
                sel.block_table = block_table;
                sel.max_pages = state_->max_pages_per_slot;
                kernels::attn::qsa_index_select(sel, c.stream);
            }

            kernels::attn::GqaDecode dec{};
            dec.q = q.data;
            dec.gate = gate_ptr;
            dec.gate_head_stride = gate_hs;
            dec.gate_row_stride = gate_rs;
            dec.m = tokens;
            dec.format = state_->kv_fmt;
            dec.k_cache = state_->kv_k[full_idx];
            dec.v_cache = state_->kv_v[full_idx];
            dec.aux_cache = state_->kv_aux[full_idx];
            dec.k_sink = state_->kv_k_sink[full_idx];
            dec.v_sink = state_->kv_v_sink[full_idx];
            dec.k_win = state_->kv_k_win[full_idx];
            dec.v_win = state_->kv_v_win[full_idx];
            dec.pos0 = pos_dev ? 0 : pos0;
            dec.pos_dev = pos_dev;
            dec.max_ctx_tokens = state_->max_ctx;
            dec.selected_blocks = any_sparse ? sel_blocks.data : nullptr;
            dec.top_blocks = any_sparse ? top_blocks : 0;
            dec.compress_ratio = idx_ratio;
            dec.budget_tokens = idx_budget;
            dec.scratch = dec_ws.data;
            dec.scratch_bytes = dec_ws.bytes;
            dec.out = attn_out.data;
            dec.tree_attn_mask = is_tree ? deferred->tree_spec->attn_mask : nullptr;
            dec.block_table = block_table;
            dec.max_pages = state_->max_pages_per_slot;
            dec.shape = shape;
            dec.sms = cfg_.facts.sms;
            kernels::attn::gqa_decode(dec, c.stream);
        }
    } else {
        constexpr int k_min_sel_slice = 16;
        constexpr std::size_t k_max_sel_scratch_bytes = std::size_t{32} << 20;
        nn::Tensor<int32_t> sel_blocks{};
        if ((any_sparse || c.is_measuring()) && top_blocks > 0) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
        }
        if (c.is_measuring() && top_blocks > 0) {
            auto sel_sc = c.scope();
            const std::size_t full_sel_bytes =
                kernels::attn::qsa_index_select_scratch_bytes(tokens, state_->max_qsa_blocks);
            const std::size_t min_sel_bytes = kernels::attn::qsa_index_select_scratch_bytes(
                std::min(tokens, k_min_sel_slice), state_->max_qsa_blocks);
            const std::size_t sel_ws_bytes =
                std::max(min_sel_bytes, std::min(full_sel_bytes, k_max_sel_scratch_bytes));
            (void)c.alloc_ws(sel_ws_bytes);
        }
        if (!c.is_measuring()) {
            const int8_t* tree_depth =
                (deferred != nullptr && deferred->tree_spec != nullptr) ? deferred->tree_spec->depth
                                                                        : nullptr;
            for (const PrefillSlotSlice& sl : slices) {
                void* const k_sink_slot = offset_bytes(state_->kv_k_sink[full_idx], sl.slot_id,
                                                       state_->sink_slot_stride);
                void* const v_sink_slot = offset_bytes(state_->kv_v_sink[full_idx], sl.slot_id,
                                                       state_->sink_slot_stride);
                void* const k_win_slot = offset_bytes(state_->kv_k_win[full_idx], sl.slot_id,
                                                      state_->win_slot_stride);
                void* const v_win_slot = offset_bytes(state_->kv_v_win[full_idx], sl.slot_id,
                                                      state_->win_slot_stride);
                float* const qsa_tail_slot =
                    state_->qsa_k_tail[full_idx]
                        ? (state_->qsa_k_tail[full_idx] +
                           static_cast<std::size_t>(sl.slot_id) *
                               static_cast<std::size_t>(state_->qsa_tail_slot_stride))
                        : nullptr;
                const bool use_sparse_s =
                    top_blocks > 0 && (pos_dev == nullptr
                                           ? (((sl.start_pos + sl.tokens) / idx_ratio) > top_blocks)
                                           : sparse_qsa);
                const int64_t rope_pos0 =
                    is_packed ? static_cast<int64_t>(sl.start_pos)
                              : (static_cast<int64_t>(sl.start_pos) + state_->rope_pos_delta);
                const std::size_t off = static_cast<std::size_t>(sl.offset);
                const __nv_bfloat16* const qg_s =
                    qg_ptr + off * static_cast<std::size_t>(qg_row_stride);
                const __nv_bfloat16* const k_src_s =
                    k_src_ptr + off * static_cast<std::size_t>(k_src_stride);
                const __nv_bfloat16* const v_src_s =
                    v_src_ptr + off * static_cast<std::size_t>(v_src_stride);
                __nv_bfloat16* const q_s =
                    q.data + off * static_cast<std::size_t>(q_heads * head_dim);
                __nv_bfloat16* const k_s = k.data + off * static_cast<std::size_t>(kv_dim);
                __nv_bfloat16* const v_s = v.data + off * static_cast<std::size_t>(kv_dim);
                const __nv_bfloat16* const idx_src_s =
                    idx_src_ptr ? (idx_src_ptr + off * static_cast<std::size_t>(idx_src_stride))
                                : nullptr;
                __nv_bfloat16* const q_idx_s =
                    q_idx.data ? (q_idx.data + off * static_cast<std::size_t>(idx_q_dim)) : nullptr;
                __nv_bfloat16* const k_idx_s =
                    k_idx.data + off * static_cast<std::size_t>(idx_k_dim);
                const __nv_bfloat16* const gate_s =
                    gate_ptr ? (gate_ptr + off * static_cast<std::size_t>(gate_rs)) : nullptr;
                __nv_bfloat16* const attn_out_s =
                    attn_out.data + off * static_cast<std::size_t>(q_heads * head_dim);
                const int32_t* const mrope_s = is_packed ? nullptr : mrope_thw;

                if (head_dim <= 256) {
                    kernels_q4::qsa_qkv_prep_bf16(
                        qg_s, qg_row_stride, k_src_s, k_src_stride, v_src_s, v_src_stride,
                        lw.qsa.q_norm, lw.qsa.k_norm, q_s, k_s, v_s, sl.tokens, q_heads, kv_heads,
                        head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta,
                        pos_dev ? int64_t{0} : rope_pos0, pos_dev ? (pos_dev + 1) : nullptr,
                        mrope_s == nullptr, c.stream, tree_depth);
                    if (mrope_s != nullptr) {
                        kernels_q4::apply_imrope_neox_bf16(q_s, k_s, mrope_s, sl.tokens, q_heads,
                                                           kv_heads, head_dim, rotary_dim,
                                                           model_.rope_theta, c.stream);
                    }
                } else {
                    if (merged_qkv && tokens > 1) {
                        auto split_sc = c.scope();
                        auto qg_tmp = c.alloc<__nv_bfloat16>(sl.tokens, qg_dim);
                        kernels_q4::split_qkv_bf16(qg_s, qg_tmp.data, k_s, v_s, sl.tokens, qg_dim,
                                                   kv_dim, kv_dim, c.stream);
                        kernels_q4::q_extract_rmsnorm(qg_tmp.data, lw.qsa.q_norm, q_s, sl.tokens,
                                                      q_heads, head_dim, model_.rms_norm_eps,
                                                      c.stream);
                    } else {
                        kernels_q4::q_extract_rmsnorm(qg_s, lw.qsa.q_norm, q_s, sl.tokens, q_heads,
                                                      head_dim, model_.rms_norm_eps, c.stream);
                    }
                    kernels::norm::rms_norm(k_s, lw.qsa.k_norm, sl.tokens * kv_heads, head_dim,
                                            model_.rms_norm_eps, k_s, c.stream);
                    if (mrope_s != nullptr) {
                        kernels_q4::apply_imrope_neox_bf16(q_s, k_s, mrope_s, sl.tokens, q_heads,
                                                           kv_heads, head_dim, rotary_dim,
                                                           model_.rope_theta, c.stream);
                    } else {
                        kernels::rope::Args ra{};
                        ra.q = q_s;
                        ra.k = k_s;
                        ra.tokens = sl.tokens;
                        ra.q_heads = q_heads;
                        ra.kv_heads = kv_heads;
                        ra.pos_offset = pos_dev ? int64_t{0} : rope_pos0;
                        ra.positions = pos_dev ? (pos_dev + 1) : nullptr;
                        ra.pos_stride = 0;
                        ra.params.theta = model_.rope_theta;
                        ra.params.head_dim = head_dim;
                        ra.params.rotary_dim = rotary_dim;
                        kernels::rope::apply_neox(ra, c.stream);
                    }
                }

                if (idx_hd <= 128) {
                    if (use_sparse_s || copy_k_idx) {
                        kernels_q4::qsa_idx_prep_bf16(
                            idx_src_s, idx_src_stride, lw.qsa.idx_q_norm,
                            use_sparse_s ? q_idx_s : nullptr, copy_k_idx ? k_idx_s : nullptr,
                            sl.tokens, idx_q_heads, idx_kv_heads, idx_hd, rotary_dim,
                            model_.rms_norm_eps, model_.rope_theta, pos_dev ? 0 : sl.start_pos,
                            pos_dev, use_sparse_s, copy_k_idx, c.stream, tree_depth);
                    }
                } else {
                    if (copy_k_idx) {
                        auto split_sc = c.scope();
                        __nv_bfloat16* const q_tmp_ptr =
                            use_sparse_s ? q_idx_s : c.alloc<__nv_bfloat16>(sl.tokens, idx_q_dim).data;
                        kernels_q4::split_cols_bf16(idx_src_s, q_tmp_ptr, k_idx_s, sl.tokens,
                                                    idx_q_dim, idx_k_dim, c.stream);
                    }
                    if (use_sparse_s) {
                        kernels::norm::rms_norm(q_idx_s, lw.qsa.idx_q_norm, sl.tokens * idx_q_heads,
                                                idx_hd, model_.rms_norm_eps, q_idx_s, c.stream);
                        kernels::rope::Args ira{};
                        ira.q = q_idx_s;
                        ira.tokens = sl.tokens;
                        ira.q_heads = idx_q_heads;
                        ira.pos_offset = pos_dev ? 0 : sl.start_pos;
                        ira.positions = pos_dev;
                        ira.pos_stride = 0;
                        ira.params.theta = model_.rope_theta;
                        ira.params.head_dim = idx_hd;
                        ira.params.rotary_dim = rotary_dim;
                        kernels::rope::apply_neox(ira, c.stream);
                    }
                }

                if (sl.block_table != nullptr && pos_dev == nullptr) {
                    kernels::attn::GqaPackKvPaged pk{};
                    pk.format = state_->kv_fmt;
                    pk.k = k_s;
                    pk.v = v_s;
                    pk.tokens = sl.tokens;
                    pk.pos0 = sl.start_pos;
                    pk.block_table = sl.block_table;
                    pk.max_pages = state_->max_pages_per_slot;
                    pk.k_cache = state_->kv_k[full_idx];
                    pk.v_cache = state_->kv_v[full_idx];
                    pk.aux_cache = state_->kv_aux[full_idx];
                    pk.k_page_stride_bytes = state_->kv_k_page_stride;
                    pk.v_page_stride_bytes = state_->kv_v_page_stride;
                    pk.aux_page_stride_bytes = state_->kv_aux_page_stride;
                    pk.k_sink = k_sink_slot;
                    pk.v_sink = v_sink_slot;
                    pk.k_win = k_win_slot;
                    pk.v_win = v_win_slot;
                    pk.shape = shape;
                    kernels::attn::gqa_pack_kv_paged(pk, c.stream);

                    kernels::attn::QsaIndexAppendPaged app{};
                    app.k_raw = k_idx_s;
                    app.k_norm_weight = lw.qsa.idx_k_norm;
                    app.norm_eps = model_.rms_norm_eps;
                    app.rotary_dim = rotary_dim;
                    app.rope_theta = model_.rope_theta;
                    app.head_dim = idx_hd;
                    app.compress_ratio = idx_ratio;
                    app.tokens = sl.tokens;
                    app.pos0 = sl.start_pos;
                    app.block_table = sl.block_table;
                    app.max_pages = state_->max_pages_per_slot;
                    app.k_raw_tail = qsa_tail_slot;
                    app.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                    app.save_tail = !stash_k_idx;
                    kernels::attn::qsa_index_append_paged(app, c.stream);
                } else {
                    kernels::attn::GqaPackKv pk{};
                    pk.format = state_->kv_fmt;
                    pk.k = k_s;
                    pk.v = v_s;
                    pk.tokens = sl.tokens;
                    pk.pos0 = pos_dev ? 0 : sl.start_pos;
                    pk.pos_dev = pos_dev;
                    pk.k_cache = state_->kv_k[full_idx];
                    pk.v_cache = state_->kv_v[full_idx];
                    pk.aux_cache = state_->kv_aux[full_idx];
                    pk.k_sink = k_sink_slot;
                    pk.v_sink = v_sink_slot;
                    pk.k_win = k_win_slot;
                    pk.v_win = v_win_slot;
                    pk.block_table = sl.block_table;
                    pk.max_pages = state_->max_pages_per_slot;
                    pk.shape = shape;

                    if (stash_k_idx && !use_sparse_s) {
                        kernels::attn::gqa_pack_kv(pk, c.stream);
                    } else {
                        kernels::attn::QsaIndexAppend app{};
                        app.k_raw = k_idx_s;
                        app.k_norm_weight = lw.qsa.idx_k_norm;
                        app.norm_eps = model_.rms_norm_eps;
                        app.rotary_dim = rotary_dim;
                        app.rope_theta = model_.rope_theta;
                        app.head_dim = idx_hd;
                        app.compress_ratio = idx_ratio;
                        app.tokens = sl.tokens;
                        app.pos0 = pos_dev ? 0 : sl.start_pos;
                        app.pos_dev = pos_dev;
                        app.k_raw_tail = qsa_tail_slot;
                        app.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                        app.save_tail = !stash_k_idx;
                        app.block_table = sl.block_table;
                        app.max_pages = state_->max_pages_per_slot;
                        kernels::attn::gqa_pack_and_index_append(pk, app, c.stream);
                    }
                }

                if (use_sparse_s) {
                    auto sel_sc = c.scope();
                    const int blocks_for_alloc =
                        (pos_dev != nullptr)
                            ? state_->max_qsa_blocks
                            : std::min(state_->max_qsa_blocks,
                                       (sl.start_pos + sl.tokens) / idx_ratio);
                    if (blocks_for_alloc > 0) {
                        const std::size_t full_sel_bytes =
                            kernels::attn::qsa_index_select_scratch_bytes(sl.tokens,
                                                                          blocks_for_alloc);
                        const std::size_t min_sel_bytes =
                            kernels::attn::qsa_index_select_scratch_bytes(
                                std::min(sl.tokens, k_min_sel_slice), blocks_for_alloc);
                        const std::size_t sel_ws_bytes = std::max(
                            min_sel_bytes, std::min(full_sel_bytes, k_max_sel_scratch_bytes));
                        auto sel_ws = c.alloc_ws(sel_ws_bytes);
                        const std::size_t bytes_per_tok =
                            kernels::attn::qsa_index_select_scratch_bytes(1, blocks_for_alloc);
                        int sel_slice = sl.tokens;
                        if (pos_dev == nullptr && bytes_per_tok > 0) {
                            const int fit = static_cast<int>(sel_ws.bytes / bytes_per_tok);
                            sel_slice = std::clamp(fit, 1, sl.tokens);
                            if (sel_slice >= k_min_sel_slice && sel_slice < sl.tokens) {
                                sel_slice &= ~(k_min_sel_slice - 1);
                            }
                        }
                        for (int sub = 0; sub < sl.tokens; sub += sel_slice) {
                            const int m_sub = std::min(sel_slice, sl.tokens - sub);
                            kernels::attn::QsaIndexSelect sel{};
                            sel.q_idx = q_idx_s + static_cast<std::size_t>(sub) *
                                                      static_cast<std::size_t>(idx_q_heads * idx_hd);
                            sel.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                            sel.m = m_sub;
                            sel.q_heads = idx_q_heads;
                            sel.head_dim = idx_hd;
                            sel.compress_ratio = idx_ratio;
                            sel.budget_tokens = idx_budget;
                            sel.pos0 = pos_dev ? 0 : (sl.start_pos + sub);
                            sel.pos_dev = pos_dev;
                            sel.max_blocks = blocks_for_alloc;
                            sel.scratch = sel_ws.data;
                            sel.scratch_bytes = sel_ws.bytes;
                            sel.selected_blocks =
                                sel_blocks.data +
                                static_cast<std::size_t>(sub) * static_cast<std::size_t>(top_blocks);
                            sel.selected_counts = nullptr;
                            sel.sort_output = true;
                            sel.block_table = sl.block_table;
                            sel.max_pages = state_->max_pages_per_slot;
                            kernels::attn::qsa_index_select(sel, c.stream);
                        }
                    }
                }

                const bool direct_bf16 =
                    (deferred == nullptr && pos_dev == nullptr && sl.start_pos == 0 &&
                     kv::is_sealed(state_->kv_fmt));
                kernels::attn::GqaPrefill pre{};
                pre.q = q_s;
                pre.gate = gate_s;
                pre.gate_head_stride = gate_hs;
                pre.gate_row_stride = gate_rs;
                pre.format = direct_bf16 ? kv::Format::bf16 : state_->kv_fmt;
                pre.k_cache =
                    direct_bf16 ? static_cast<const void*>(k_s) : state_->kv_k[full_idx];
                pre.v_cache =
                    direct_bf16 ? static_cast<const void*>(v_s) : state_->kv_v[full_idx];
                pre.aux_cache = direct_bf16 ? nullptr : state_->kv_aux[full_idx];
                pre.k_sink = direct_bf16 ? nullptr : k_sink_slot;
                pre.v_sink = direct_bf16 ? nullptr : v_sink_slot;
                pre.k_win = direct_bf16 ? nullptr : k_win_slot;
                pre.v_win = direct_bf16 ? nullptr : v_win_slot;
                pre.tokens = sl.tokens;
                pre.pos0 = pos_dev ? 0 : sl.start_pos;
                pre.pos_dev = pos_dev;
                pre.kv_len = pos_dev ? 0 : (sl.start_pos + sl.tokens);
                pre.selected_blocks = use_sparse_s ? sel_blocks.data : nullptr;
                pre.top_blocks = use_sparse_s ? top_blocks : 0;
                pre.compress_ratio = idx_ratio;
                pre.budget_tokens = idx_budget;
                pre.out = attn_out_s;
                pre.shape = shape;
                if (!direct_bf16 && sl.block_table != nullptr) {
                    pre.block_table = sl.block_table;
                    pre.max_pages = state_->max_pages_per_slot;
                    pre.k_page_stride_bytes = state_->kv_k_page_stride;
                    pre.v_page_stride_bytes = state_->kv_v_page_stride;
                    pre.aux_page_stride_bytes = state_->kv_aux_page_stride;
                }
                kernels::attn::gqa_prefill(pre, c.stream);
            }
        }
    }

    run_linear_bf16(c, lw.qsa.o, attn_out, out);
    return out;
}

void Qwen4Runtime::run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw,
                                       nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                       nn::Tensor<__nv_bfloat16> hc_state, const float* inject_w,
                                       const float* next_norm_w,
                                       nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                                       bool& next_hc_q8_ready, bool is_prefill,
                                       const float* cvec_dir) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const kernels::moe::Shape shape = nn::moe_shape(model_);
    next_hc_q8_ready = false;

    auto tmp = c.scope();

    const bool use_fused_s8tc_wide =
        !is_prefill && tokens > kernels::dense::k_max_decode_m &&
        tokens <= kernels::moe::k_s8tc_max_decode_m &&
        kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, tokens, shape);
    const bool use_fused_nvfp4_wide =
        !is_prefill && tokens > kernels::dense::k_max_decode_m &&
        tokens <= kernels::moe::k_nvfp4_max_decode_m &&
        kernels::moe::supports_nvfp4_fp16tc_decode(lw.moe.experts, tokens, shape);
    const bool use_prefill_moe =
        is_prefill ||
        (tokens > kernels::dense::k_max_decode_m && !use_fused_s8tc_wide && !use_fused_nvfp4_wide);
    const bool piggyback_gate =
        !use_prefill_moe && lw.moe.shared_gate_inp.format == weights::DenseFormat::bf16 &&
        lw.moe.shared_gate_inp.rows == 1 && lw.moe.shared_gate_inp.cols == shape.hidden &&
        shape.experts == 256 && shape.top_k == 8 && shape.hidden == 2048;

    auto shared_out = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_down.rows);
    auto shared_gate = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate_inp.rows);
    nn::Tensor<int32_t> top_idx{};
    nn::Tensor<int32_t> slot_idx{};
    nn::Tensor<float> top_wts{};
    nn::Tensor<__nv_bfloat16> up_act{};
    nn::Tensor<float> moe_acc{};
    const kernels::moe::cache::Table& cache = lw.moe.cache;
    const bool fused_s8tc =
        !use_prefill_moe && kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, tokens, shape);
    const bool fused_nvfp4 =
        !use_prefill_moe && !fused_s8tc &&
        kernels::moe::supports_nvfp4_fp16tc_decode(lw.moe.experts, tokens, shape);
    if (!use_prefill_moe) {
        top_idx = c.alloc<int32_t>(tokens, shape.top_k);
        slot_idx = cache.is_backed() ? c.alloc<int32_t>(tokens, shape.top_k) : top_idx;
        top_wts = c.alloc<float>(tokens, shape.top_k);
        if (!fused_s8tc && !fused_nvfp4) {
            up_act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
            moe_acc = c.alloc<float>(tokens, hidden);
        }
    }
    auto run_shared = [&]() {
        auto sh_sc = c.scope();
        const bool q8_x =
            x_q8_ready ||
            prepare_shared_x(c, x,
                             {&lw.moe.shared_gate, &lw.moe.shared_up,
                              piggyback_gate ? nullptr : &lw.moe.shared_gate_inp});
        if (!piggyback_gate) {
            run_linear_bf16_prepared(c, lw.moe.shared_gate_inp, x, shared_gate, q8_x);
        }
        bool gate_q8_ready = false;
        int gate_q8_slot = 0;
        nn::Tensor<__nv_bfloat16> gate_buf{nullptr, tokens, lw.moe.shared_gate.rows};
        const bool want_gate_q8 = kernels::dense::can_prepare_q8_1(lw.moe.shared_down, tokens) &&
                                  kernels::dense::can_gemv_swiglu_q8(lw.moe.shared_gate,
                                                                     lw.moe.shared_up, tokens);
        if (kernels::dense::supports_mx_mma_pair(lw.moe.shared_gate, lw.moe.shared_up, tokens,
                                                 cfg_.facts, cfg_.profile.precision.paths)) {
            gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            if (!c.is_measuring()) {
                kernels::dense::mx_mma_gate_up_bf16(x.data, tokens, lw.moe.shared_gate,
                                                    lw.moe.shared_up, gate_buf.data, cfg_.facts,
                                                    cfg_.profile.precision.paths, c.stream);
            }
        } else if ((q8_x || kernels::dense::is_native_format(lw.moe.shared_gate.format)) &&
                   kernels::dense::supports_gemv_swiglu(lw.moe.shared_gate, lw.moe.shared_up,
                                                        tokens)) {
            gate_q8_ready = want_gate_q8;
            gate_q8_slot = want_gate_q8 ? 1 : 0;
            if (!want_gate_q8) {
                gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            }
            if (!c.is_measuring()) {
                (void)kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, tokens, x.cols, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                    cfg_.facts, cfg_.profile.precision.paths, c.stream, 0,
                    want_gate_q8 ? gate_q8_slot : -1);
            }
        } else {
            const QuantAct qx_sh =
                (tokens > kernels::dense::k_max_decode_m)
                    ? prepare_prefill_act(c, x, {&lw.moe.shared_gate, &lw.moe.shared_up})
                    : QuantAct{};
            gate_buf = run_linear_bf16_prepared(c, lw.moe.shared_gate, x, q8_x, &qx_sh);
            auto up_sc = c.scope();
            auto up_buf = run_linear_bf16_prepared(c, lw.moe.shared_up, x, q8_x, &qx_sh);
            if (!c.is_measuring()) {
                kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                              gate_buf.numel(), c.stream);
            }
        }
        run_linear_bf16_prepared(c, lw.moe.shared_down, gate_buf, shared_out, gate_q8_ready, nullptr,
                                 gate_q8_slot);
    };

    if (!use_prefill_moe) {
        const cudaStream_t main_stream = c.stream;
        const bool is_exl3_moe = lw.moe.experts.w13_format == weights::ExpertFormat::exl3 ||
                                 lw.moe.experts.w2_format == weights::ExpertFormat::exl3;
        const bool use_exl3_v2 = !cache.active() &&
                                 kernels::moe::exl3_supports_v2(lw.moe.experts, tokens, shape);
        SEPPIA_CHECK(!is_exl3_moe || use_exl3_v2,
                     "qwen4: EXL3 MoE decode requires V2-compatible 4-bit stripped experts");
        auto exl3_ws = use_exl3_v2
                           ? c.alloc_ws(kernels::moe::exl3_v2_scratch_bytes(tokens, shape))
                           : nn::Workspace{};
        const bool fork_shared = !c.is_measuring() && state_->aux_stream;
        if (!c.is_measuring()) {
            kernels::dense::Router rcall{};
            rcall.x_bf16 = x.data;
            rcall.m = tokens;
            rcall.w_bf16 = lw.moe.router_w;
            rcall.idx = top_idx.data;
            rcall.wts = top_wts.data;
            rcall.hidden = shape.hidden;
            rcall.experts = shape.experts;
            rcall.top_k = shape.top_k;
            rcall.workspace = kernels::dense::Workspace{
                state_->router_scratch, state_->router_scratch_bytes, state_->router_counters,
                state_->router_counter_bytes};
            rcall.score = RouterScore::softmax;
            if (piggyback_gate) {
                rcall.extra_row_w_bf16 = lw.moe.shared_gate_inp.data;
                rcall.extra_row_out_bf16 = shared_gate.data;
            }
            if (fork_shared) state_->fork_event.record(main_stream);
            kernels::dense::router(rcall, cfg_.facts, cfg_.profile.precision.paths, c.stream);
            if (cache.active()) {
                const bool use_pdl = cfg_.profile.precision.paths.pdl == gpu::PdlMode::on;
                kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k,
                                           slot_idx.data, c.stream, use_pdl);
                kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream, use_pdl);
            }

            const int32_t* const exec_idx = cache.active() ? slot_idx.data : top_idx.data;
            const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
            const float* moe_slots_f32 = nullptr;
            const kernels::moe::LaunchPolicy mpol =
                nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths);
            if (use_exl3_v2) {
                moe_slots_f32 = kernels::moe::exl3_up_down_slots(
                    x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, exl3_ws.data,
                    exl3_ws.bytes, mpol, c.stream, shape);
            } else if (fused_s8tc) {
                kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                            state_->moe_counters, state_->moe_counter_bytes};
                const bool aux_writes_q8_slot0 =
                    fork_shared && kernels::dense::can_prepare_q8_1(lw.moe.shared_down, tokens) &&
                    !kernels::dense::can_gemv_swiglu_q8(lw.moe.shared_gate, lw.moe.shared_up,
                                                        tokens);
                const kernels::dense::Q8Scratch q8_in =
                    (x_q8_ready && !aux_writes_q8_slot0) ? kernels::dense::q8_1_scratch(0)
                                                         : kernels::dense::Q8Scratch{};
                moe_slots_f32 = kernels::moe::up_down_s8tc_slots(
                    x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, mws, mpol, c.stream,
                    shape, nullptr, q8_in.qs, q8_in.ds);
            } else if (fused_nvfp4) {
                kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                            state_->moe_counters, state_->moe_counter_bytes};
                moe_slots_f32 = kernels::moe::up_down_nvfp4_slots(
                    x_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, mws, mpol, c.stream,
                    shape, nullptr);
            } else {
                kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                            state_->moe_counters, state_->moe_counter_bytes};
                auto* act_u16 = reinterpret_cast<uint16_t*>(up_act.data);
                kernels::moe::up(x_u16, tokens, exec_idx, lw.moe.experts, act_u16, mpol, c.stream,
                                 shape, nullptr, &mws);

                kernels::moe::down(act_u16, tokens, exec_idx, top_wts.data, lw.moe.experts, nullptr,
                                   nullptr, moe_acc.data, nullptr, mws, mpol, c.stream, shape);
            }
            if (fork_shared) {
                state_->fork_event.wait(state_->aux_stream.get());
                c.stream = state_->aux_stream.get();
            }
            run_shared();
            if (fork_shared) {
                state_->join_event.record(state_->aux_stream.get());
                c.stream = main_stream;
                state_->join_event.wait(main_stream);
            }
            const bool emit_q8 = want_next_hc_q8 && next_norm_w != nullptr &&
                                 hc_norm_out.data != nullptr;
            const kernels::dense::Q8Scratch q8 =
                emit_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            if (moe_slots_f32 != nullptr) {
                next_hc_q8_ready = kernels_q4::hc_post_combine_moe_slots(
                    hc_state.data, moe_slots_f32, exec_idx, shape.top_k, shape.experts,
                    shared_out.data, shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                    emit_q8 ? q8.qs : nullptr, emit_q8 ? q8.ds : nullptr, cvec_dir);
            } else {
                next_hc_q8_ready = kernels_q4::hc_post_combine(
                    hc_state.data, moe_acc.data, nullptr, shared_out.data, shared_gate.data,
                    inject_w, next_norm_w, hc_norm_out.data, tokens, hidden, hc_count,
                    model_.rms_norm_eps, c.stream, emit_q8 ? q8.qs : nullptr,
                    emit_q8 ? q8.ds : nullptr, cvec_dir);
            }
        } else {
            run_shared();
        }
        return;
    }

    run_shared();

    auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
    const nn::MoE moe{lw.moe.experts, lw.moe.router_w, nullptr, &cfg_.facts,
                      &cfg_.profile.precision.paths, shape};
    moe.prefill(c, x, nullptr, moe_bf16, {}, cache.is_backed() ? &cache : nullptr,
                RouterScore::softmax);

    if (!c.is_measuring()) {
        kernels_q4::hc_post_combine(hc_state.data, nullptr, moe_bf16.data, shared_out.data,
                                    shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                                    nullptr, nullptr, cvec_dir);
    }
}

void Qwen4Runtime::run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                             nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid,
                             bool& hc_q8_valid, const float* next_norm_w, bool want_next_hc_q8,
                             int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
                             bool is_prefill, bool sparse_qsa, const DeferredStash* deferred,
                             uint16_t* taps_out, const int32_t* ple_tokens_dev, int slot_id,
                             const int32_t* block_table,
                             std::span<const PrefillSlotSlice> prefill_slices) const {
    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(layer_idx)];
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int full_iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;

    if (lw.has_ple) {
        run_ple_layer(c, lw, hc_state, tokens, deferred, ple_tokens_dev, slot_id, prefill_slices);
        hc_norm_valid = false;
        hc_q8_valid = false;
    }

    const int prev_slot =
        (layer_idx > 0) ? tap_slot_[static_cast<std::size_t>(layer_idx - 1)] : -1;
    uint16_t* const attn_taps = (prev_slot >= 0) ? taps_out : nullptr;

    {
        auto sc = c.scope();
        auto inj = c.alloc<float>(tokens, hc_count);
        const bool want_attn_q8 =
            !is_prefill &&
            (lw.full_attn
                 ? any_dp4a_weight(tokens,
                                   {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                    lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : &lw.qsa.idx_k})
                 : any_dp4a_weight(tokens,
                                   {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                    lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                    lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b}));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj.data, hc_q8_valid, want_attn_q8, attn_taps, num_taps_, prev_slot,
                            x_q8_ready);
        auto attn_out =
            lw.full_attn
                ? run_qsa_layer(c, lw, full_attn_index(layer_idx, full_iv), x, x_q8_ready, pos0,
                                pos_dev, mrope_thw, is_prefill, sparse_qsa, deferred, slot_id,
                                block_table, prefill_slices)
                : run_gdn_layer(c, lw, gdn_index(layer_idx, full_iv), x, x_q8_ready, is_prefill,
                                deferred, slot_id, prefill_slices);
        hc_q8_valid = false;
        if (!c.is_measuring()) {
            const bool emit_mlp_q8 = !is_prefill && hc_down_is_dp4a(lw.hc_mlp, tokens);
            const kernels::dense::Q8Scratch q8 =
                emit_mlp_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            hc_q8_valid = kernels_q4::hc_post_combine(
                hc_state.data, nullptr, attn_out.data, nullptr, nullptr, inj.data, lw.hc_mlp.norm,
                hc_norm.data, tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                emit_mlp_q8 ? q8.qs : nullptr, emit_mlp_q8 ? q8.ds : nullptr);
        }
        hc_norm_valid = true;
    }

    {
        auto sc = c.scope();
        auto inj = c.alloc<float>(tokens, hc_count);
        const bool want_mlp_q8 =
            !is_prefill &&
            (any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up}) ||
             kernels::moe::supports_fused_s8tc_decode(lw.moe.experts, tokens,
                                                      nn::moe_shape(model_)));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj.data, hc_q8_valid, want_mlp_q8,
                            nullptr, 0, -1, x_q8_ready);
        bool next_q8 = false;
        const edit::Visit mlp_edit = edit_plan_.mlp_at(layer_idx);
        const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        run_moe_and_combine(c, lw, x, x_q8_ready, hc_state, inj.data, next_norm_w,
                            next_norm_w ? hc_norm : nn::Tensor<__nv_bfloat16>{}, want_next_hc_q8,
                            next_q8, is_prefill, cvec_dir);
        hc_norm_valid = (next_norm_w != nullptr);
        hc_q8_valid = hc_norm_valid && next_q8;
    }
}

const int32_t* Qwen4Runtime::slot0_block_table() const noexcept {
    if (!state_ || !state_->batch_pool_initialized || state_->dev_block_tables == nullptr ||
        state_->max_pages_per_slot <= 0 || state_->host_slot_pages.empty() ||
        state_->host_slot_pages[0].empty()) {
        return nullptr;
    }
    return state_->dev_block_tables;
}

void Qwen4Runtime::seal_step_all_layers(int m, cudaStream_t stream) const {
    if (!kv::is_sealed(state_->kv_fmt) || state_->num_full <= 0) return;
    kernels::attn::GqaSealStep st{};
    st.format = state_->kv_fmt;
    st.pos = state_->dev_pos;
    st.m = m;
    st.layers = state_->num_full;
    for (int f = 0; f < state_->num_full; ++f) {
        st.k_cache[f] = state_->kv_k[f];
        st.v_cache[f] = state_->kv_v[f];
        st.aux_cache[f] = state_->kv_aux[f];
        st.k_win[f] = state_->kv_k_win[f];
        st.v_win[f] = state_->kv_v_win[f];
    }
    st.block_table = slot0_block_table();
    st.max_pages = state_->max_pages_per_slot;
    st.shape = kernels::attn::GqaShape{
        .q_heads = model_.q_heads,
        .kv_heads = model_.kv_heads,
        .head_dim = model_.head_dim,
    };
    kernels::attn::gqa_seal_step(st, stream);
}

void Qwen4Runtime::emit_decode_full(nn::Ctx& c, int m, bool deferred_commit, bool sparse_qsa,
                                    models::HeadPath head_mode, int pruned_top_k,
                                    const kernels::TreeSpec* tree_spec_dev) const {
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const bool is_tree = (tree_spec_dev != nullptr);

    DeferredStash def{};
    const DeferredStash* def_ptr = nullptr;
    if (deferred_commit && state_->spec_deferred_ready) {
        def.gdn_qkv = state_->gdn_qkv_stash.data();
        def.gdn_conv_in = state_->gdn_conv_in_stash.data();
        def.gdn_ba = state_->gdn_ba_stash.data();
        def.gdn_ba_split_stride = k_max_decode_m;
        def.ple_conv_in = state_->ple_conv_in_stash;
        def.qsa_k_idx = state_->qsa_k_idx_stash.data();
        def.tree_spec = tree_spec_dev;
        def_ptr = &def;
    }

    const int32_t* const tok_dev = is_tree ? tree_spec_dev->tokens : state_->dev_tokens;

    nn::Tensor<__nv_bfloat16> hc_state{state_->dev_hc_mid, m, hc_dim};
    {
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, m, hidden};
        } else {
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            emb_out = emb(c, tok_dev, m);
        }
        if (!c.is_measuring()) {
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, m, hidden, hc_count,
                                          c.stream);
        }
    }

    auto hc_norm = c.alloc<__nv_bfloat16>(m, hc_dim);
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    const int32_t* const bt0 = slot0_block_table();
    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, true),
                  next_layer_wants_hc_q8(il, model_.num_layers, true, m), 0, state_->dev_pos,
                  nullptr, false, sparse_qsa, def_ptr, state_->dev_taps, tok_dev, 0, bt0);
    }
    if (!c.is_measuring()) {
        seal_step_all_layers(m, c.stream);
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (last_slot >= 0) ? state_->dev_taps : nullptr;
    bool dummy_q8 = false;
    auto final_h = run_hc_mix(c, weights_->hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, hc_q8_valid, false, head_taps, num_taps_, last_slot,
                              dummy_q8);
    const int req_top_k =
        head_mode == models::HeadPath::pruned_argmax ? 1
        : (head_mode == models::HeadPath::pruned_topk ? pruned_top_k : 0);
    const models::HeadPath head_path = models::select_head_path({
        .m = m,
        .top_k = req_top_k,
        .pruned_max_m = kernels::head::pruned::k_max_rows,
        .pruned_max_k = kernels::head::pruned::k_max_top_k,
        .has_pruned = state_->pruned_unembed.ready,
        .has_s8tc_q6k = req_top_k > 0 &&
                        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m, req_top_k),
    });
    if (head_path == models::HeadPath::pruned_argmax) {
        if (!c.is_measuring()) {
            kernels::head::pruned::argmax(
                final_h.data, m, state_->pruned_unembed.weights, state_->pruned_unembed.index,
                state_->dev_argmax, state_->pruned_unembed.ws, c.stream, nullptr, 0.0f);
        }
    } else if (head_path == models::HeadPath::pruned_topk) {
        if (!c.is_measuring()) {
            kernels::head::pruned::topk(final_h.data, m, pruned_top_k,
                                        state_->pruned_unembed.weights,
                                        state_->pruned_unembed.index, state_->dev_topk_ids,
                                        state_->dev_topk_vals, state_->pruned_unembed.ws, c.stream,
                                        nullptr, false);
        }
    } else if (head_path == models::HeadPath::s8tc_q6k_topk) {
        auto sc = c.scope();
        auto ws = c.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
            m, weights_->lm_head.cols, model_.vocab_size, req_top_k));
        if (!c.is_measuring()) {
            const bool is_argmax = (req_top_k == 1);
            kernels::dense::s8tc_q6k_topk(
                final_h.data, m, weights_->lm_head, model_.vocab_size, req_top_k,
                is_argmax ? state_->dev_argmax : state_->dev_topk_ids,
                is_argmax ? nullptr : state_->dev_topk_vals, ws.data, ws.bytes, cfg_.facts,
                cfg_.profile.precision.paths, c.stream);
        }
    } else {
        make_lm_head().forward(c, final_h, {state_->dev_logits, m, model_.vocab_size});
    }
}

const float* Qwen4Runtime::run_decode_impl(int m, bool allow_graph, bool record_snapshots,
                                           models::HeadPath head_mode, int pruned_top_k,
                                           const kernels::TreeSpec* tree_spec_dev) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4: decode width out of range");
    sync_pending_draft_prompt();
    flush_pending_gdn_commits(stream_.get());
    ensure_kv_capacity(state_->cur_pos + m);

    const bool is_tree = (tree_spec_dev != nullptr);
    if (is_tree && tree_spec_dev != bound_tree_spec_dev_) {
        graphs_.clear(stream_.get());
        bound_tree_spec_dev_ = tree_spec_dev;
    }

    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (!is_tree) {
        const std::span<const int32_t> tok_span(state_->last_set_tokens.data(),
                                                static_cast<std::size_t>(m));
        stage_embed_if_host(tok_span);
        if (ple_uva) {
            upload_ple_prev_from_slot(0);
        } else if (state_->has_ple) {
            stage_ple_from_slot(0, 0, tok_span);
            state_->ple_ready_event[0].wait(stream_.get());
        }
    } else if (ple_uva) {
        upload_ple_prev_from_slot(0);
    }

    const bool use_graph = allow_graph && graphs_enabled_;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int top_blocks = idx_budget / idx_ratio;
    const bool sparse_qsa = top_blocks > 0 && ((state_->cur_pos + m) / idx_ratio) > top_blocks;

    if (use_graph) {
        const GraphKey key{m,
                           record_snapshots,
                           sparse_qsa,
                           head_mode,
                           head_mode == models::HeadPath::pruned_topk ? pruned_top_k : 0,
                           is_tree,
                           slot0_block_table() != nullptr};
        const auto r = model::capture_or_replay(graphs_, key, stream_.get(), [&] {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_full(c, m, record_snapshots, sparse_qsa, head_mode, pruned_top_k,
                             tree_spec_dev);
        });
        if (r.status == model::GraphReplay::fallback) {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_full(c, m, record_snapshots, sparse_qsa, head_mode, pruned_top_k,
                             tree_spec_dev);
        }
        model::record_graph_result(
            record_snapshots ? perf::state().spec_graph : perf::state().decode_graph, r);
    } else {
        if (!graphs_enabled_) {
            if (record_snapshots) {
                perf::state().spec_graph.hit(false, "disabled by config", false);
            } else {
                perf::state().decode_graph.hit(false, "disabled by config", false);
            }
        }
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        emit_decode_full(c, m, record_snapshots, sparse_qsa, head_mode, pruned_top_k,
                         tree_spec_dev);
    }

    if (state_->has_ple && !ple_uva && !is_tree) {
        state_->ple_consumed_event[0].record(stream_.get());
        state_->ple_dev_in_use[0] = true;
    }

    return state_->dev_logits;
}

void Qwen4Runtime::shift_slot_ple_prev(int slot_id, std::span<const int32_t> tokens) noexcept {
    if (!state_->has_ple || tokens.empty() || slot_id < 0 ||
        static_cast<std::size_t>(slot_id) >= state_->host_slot_ple_prev.size()) {
        return;
    }
    const int n_prev = std::min(k_max_ple_ngram - 1,
                                std::max(0, weights_->ple_table.params().ngram_size - 1));
    if (n_prev <= 0) return;
    auto& prev = state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)];
    const int take = std::min(n_prev, static_cast<int>(tokens.size()));
    const int keep = n_prev - take;
    for (int i = 0; i < keep; ++i) {
        prev[static_cast<std::size_t>(i)] = prev[static_cast<std::size_t>(i + take)];
    }
    for (int i = 0; i < take; ++i) {
        prev[static_cast<std::size_t>(keep + i)] =
            tokens[tokens.size() - static_cast<std::size_t>(take - i)];
    }
}

void Qwen4Runtime::upload_ple_prev_from_slot(int slot_id) {
    const int n_prev = std::min(k_max_ple_ngram - 1,
                                std::max(0, weights_->ple_table.params().ngram_size - 1));
    if (n_prev <= 0 || slot_id < 0 ||
        slot_id >= static_cast<int>(state_->host_slot_ple_prev.size())) {
        return;
    }
    const int ring = state_->ple_prev_ring_slot;
    state_->ple_prev_ring_slot = (ring + 1) & 63;
    int32_t* host_prev =
        state_->host_ple_prev_ring + static_cast<std::size_t>(ring) * k_max_ple_ngram;
    const auto& src = state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)];
    for (int i = 0; i < n_prev; ++i) {
        host_prev[i] = src[static_cast<std::size_t>(i)];
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_ple_prev, host_prev,
                               static_cast<std::size_t>(n_prev) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
}

void Qwen4Runtime::stage_ple_from_slot(int slot, int slot_id, std::span<const int32_t> tokens) {
    const int n_prev = std::min(k_max_ple_ngram - 1,
                                std::max(0, weights_->ple_table.params().ngram_size - 1));
    std::span<const int32_t> prev{};
    if (n_prev > 0 && slot_id >= 0 &&
        static_cast<std::size_t>(slot_id) < state_->host_slot_ple_prev.size()) {
        prev = std::span<const int32_t>(
            state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)].data(),
            static_cast<std::size_t>(n_prev));
    }
    stage_ple_sync_slot(slot, tokens, prev);
}

void Qwen4Runtime::commit_qsa_deferred(int keep_tokens, int round_pos, bool compact_tree,
                                       Stream s) {
    if (state_->num_full <= 0 || keep_tokens <= 0) return;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int rotary_dim = model_.effective_rotary_dim();
    const int full_iv =
        model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    if (compact_tree && keep_tokens > 1 && state_->dev_qsa_k_idx_ptrs != nullptr) {
        kernels_q4::compact_batch_rows_u16(state_->dev_qsa_k_idx_ptrs, state_->num_full,
                                           idx_kv_heads * idx_hd, state_->dev_tree_commit, s);
    }
    kernels::attn::QsaIndexAppendBatch batch{};
    batch.layers = state_->num_full;
    batch.norm_eps = model_.rms_norm_eps;
    batch.rotary_dim = rotary_dim;
    batch.rope_theta = model_.rope_theta;
    batch.head_dim = idx_hd;
    batch.compress_ratio = idx_ratio;
    batch.tokens = keep_tokens;
    batch.pos0 = round_pos;
    batch.pos_dev = nullptr;
    batch.block_table = slot0_block_table();
    batch.max_pages = state_->max_pages_per_slot;
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        if (!lw.full_attn) continue;
        const int f = full_attn_index(il, full_iv);
        batch.k_raw[f] = state_->qsa_k_idx_stash[static_cast<std::size_t>(f)];
        batch.k_norm_weight[f] = lw.qsa.idx_k_norm;
        batch.k_raw_tail[f] = state_->qsa_k_tail[f];
        batch.k_pool_fp8[f] = state_->qsa_k_pool[f];
    }
    kernels::attn::qsa_index_append_batch(batch, s);
}

void Qwen4Runtime::commit_decode_deferred(int linear_count,
                                          const kernels::TreeCommit* commit_dev,
                                          Stream commit_stream, int round_pos) {
    if (commit_dev == nullptr && linear_count <= 0) return;
    Stream s = commit_stream ? commit_stream : stream_.get();
    if (state_->num_gdn > 0) {
        kernels::gdn::HeadMap hm = kernels::gdn::HeadMap::grouped;
        for (int il = 0; il < model_.num_layers; ++il) {
            const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
            if (!lw.full_attn) {
                hm = lw.gdn.head_map;
                break;
            }
        }
        const bool l2_persist_on =
            cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
        const kernels::gdn::Shape shape =
            make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, hm, 1,
                           l2_persist_on);
        kernels::gdn::commit_all_layers(shape, state_->dev_gdn_commit_descs, state_->num_gdn,
                                        commit_dev, linear_count, s);
    }
    if (state_->has_ple && state_->ple_conv_in_stash != nullptr) {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        kernels_q4::ple_dilated_conv1d_commit(state_->ple_conv_in_stash, state_->ple_conv, hc_dim,
                                              commit_dev, linear_count, s);
    }
    if (commit_dev == nullptr && linear_count > 0 && round_pos >= 0) {
        commit_qsa_deferred(linear_count, round_pos, false, s);
    }
}

void Qwen4Runtime::commit_decode_tree(int keep_tokens, int round_pos, bool need_dflash_taps,
                                      Stream commit_stream, bool taps_already_compacted) {
    if (keep_tokens <= 0) return;
    Stream s = commit_stream ? commit_stream : stream_.get();
    commit_decode_deferred(0, state_->dev_tree_commit, s);
    if (state_->num_full > 0 && keep_tokens > 1) {
        kernels::attn::GqaCompactKv ckv{};
        ckv.format = state_->kv_fmt;
        ckv.pos0 = round_pos;
        ckv.pos_dev = nullptr;
        ckv.layers = state_->num_full;
        for (int f = 0; f < state_->num_full; ++f) {
            ckv.k_cache[f] = state_->kv_k[f];
            ckv.v_cache[f] = state_->kv_v[f];
            ckv.k_sink[f] = state_->kv_k_sink[f];
            ckv.v_sink[f] = state_->kv_v_sink[f];
            ckv.k_win[f] = state_->kv_k_win[f];
            ckv.v_win[f] = state_->kv_v_win[f];
        }
        ckv.block_table = slot0_block_table();
        ckv.max_pages = state_->max_pages_per_slot;
        ckv.shape = kernels::attn::GqaShape{
            .q_heads = model_.q_heads,
            .kv_heads = model_.kv_heads,
            .head_dim = model_.head_dim,
        };
        kernels::attn::gqa_compact_kv(ckv, state_->dev_tree_commit, s);
    }
    if (!taps_already_compacted && need_dflash_taps && state_->dev_taps != nullptr &&
        keep_tokens > 1) {
        kernels_q4::compact_rows_u16(state_->dev_taps, num_taps_ * model_.hidden,
                                     state_->dev_tree_commit, s);
    }
    commit_qsa_deferred(keep_tokens, round_pos, true, s);
}

Qwen4Runtime::WideDeferredStash Qwen4Runtime::layout_wide_stash(nn::Ctx& c, int n) const {
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;

    WideDeferredStash ws{};
    if (kv::is_sealed(state_->kv_fmt) && state_->num_full > 0) {
        auto seal_win_bak = c.alloc_ws(static_cast<std::size_t>(state_->num_full) * 2 *
                                       kv::seal_win_visit_bytes(model_));
        ws.seal_win_bak = seal_win_bak.data;
        if (!c.is_measuring()) {
            SEPPIA_CHECK(ws.seal_win_bak == state_->prefill_scratch.data(),
                         "qwen4::layout_wide_stash: seal win backup must start at scratch base");
        }
    }
    ws.gdn_qkv.resize(static_cast<std::size_t>(state_->num_gdn));
    ws.gdn_conv_in.resize(static_cast<std::size_t>(state_->num_gdn));
    ws.gdn_ba.resize(static_cast<std::size_t>(state_->num_gdn));
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        ws.gdn_qkv[gi] = c.alloc<__nv_bfloat16>(n, qkv_dim).data;
        ws.gdn_conv_in[gi] = c.alloc<__nv_bfloat16>(n, qkv_dim).data;
        ws.gdn_ba[gi] = c.alloc<__nv_bfloat16>(n, 2 * v_heads).data;
    }
    if (state_->has_ple) {
        ws.ple_conv_in = c.alloc<__nv_bfloat16>(n, hc_dim).data;
    }
    for (int f = 0; f < state_->num_full; ++f) {
        ws.qsa_k_idx[static_cast<std::size_t>(f)] =
            c.alloc<__nv_bfloat16>(n, idx_kv_heads * idx_hd).data;
    }
    return ws;
}

void Qwen4Runtime::emit_wide_greedy_head(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> final_h) const {
    const int n = final_h.rows;
    if (n <= 0) return;
    if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, n, 1)) {
        auto sc = c.scope();
        auto ws = c.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
            n, weights_->lm_head.cols, model_.vocab_size, 1));
        if (!c.is_measuring()) {
            kernels::dense::s8tc_q6k_topk(final_h.data, n, weights_->lm_head, model_.vocab_size, 1,
                                          state_->dev_argmax, nullptr, ws.data, ws.bytes,
                                          cfg_.facts, cfg_.profile.precision.paths, c.stream);
        }
    } else if (state_->pruned_unembed.ready || (c.is_measuring() && can_use_pruned_unembed())) {
        auto sc = c.scope();
        constexpr int k_strip_rows = kernels::head::pruned::k_max_batch_rows;
        const int max_chunk = std::min(k_strip_rows, n);
        const bool need_wide_ws = max_chunk > kernels::head::pruned::k_max_rows;
        auto wide_ws_buf = need_wide_ws
                               ? c.alloc_ws(kernels::head::pruned::workspace_bytes(
                                     max_chunk, model_.vocab_size))
                               : nn::Workspace{};
        if (!c.is_measuring()) {
            const kernels::head::pruned::Workspace pws =
                need_wide_ws ? kernels::head::pruned::Workspace{wide_ws_buf.data, wide_ws_buf.bytes}
                             : state_->pruned_unembed.ws;
            for (int off = 0; off < n; off += k_strip_rows) {
                const int slice_m = std::min(k_strip_rows, n - off);
                kernels::head::pruned::argmax(
                    final_h.data + static_cast<std::size_t>(off) * model_.hidden, slice_m,
                    state_->pruned_unembed.weights, state_->pruned_unembed.index,
                    state_->dev_argmax + off, pws, c.stream, nullptr, 0.0f);
            }
        }
    } else {
        SEPPIA_CHECK(c.is_measuring(), "qwen4::emit_wide_greedy_head: unsupported head");
    }
}

void Qwen4Runtime::commit_wide_deferred(int total_tokens, int keep_tokens, int round_pos) {
    if (keep_tokens <= 0) return;
    const int bucket = wide_bucket_index(total_tokens);
    SEPPIA_CHECK(bucket >= 0, "qwen4::commit_wide_deferred: invalid wide bucket");
    SEPPIA_CHECK(keep_tokens <= total_tokens,
                 "qwen4::commit_wide_deferred: keep_tokens exceeds total_tokens");
    const int full_iv =
        model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const auto emit_commit = [&](bool use_dev_args) {
        nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                                  state_->prefill_scratch.capacity_bytes(), stream_.get());
        const WideDeferredStash ws = layout_wide_stash(c, total_tokens);
        const int32_t* const keep_dev =
            use_dev_args ? &state_->dev_wide_commit_args->keep_tokens : nullptr;
        const int64_t* const pos_dev =
            use_dev_args ? &state_->dev_wide_commit_args->pos0 : nullptr;

        if (state_->num_gdn > 0) {
            kernels::gdn::HeadMap hm = kernels::gdn::HeadMap::grouped;
            for (int il = 0; il < model_.num_layers; ++il) {
                const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
                if (!lw.full_attn) {
                    hm = lw.gdn.head_map;
                    break;
                }
            }
            const bool l2_persist_on =
                cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
            const kernels::gdn::Shape shape =
                make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, hm, 1,
                               l2_persist_on);
            kernels::gdn::commit_all_layers(
                shape, state_->dev_wide_commit_descs[static_cast<std::size_t>(bucket)],
                state_->num_gdn, nullptr, use_dev_args ? 0 : keep_tokens, stream_.get(), keep_dev);
        }
        if (state_->has_ple && ws.ple_conv_in != nullptr) {
            const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
            const int hc_dim = hc_count * model_.hidden;
            kernels_q4::ple_dilated_conv1d_commit(ws.ple_conv_in, state_->ple_conv, hc_dim, nullptr,
                                                  use_dev_args ? 0 : keep_tokens, stream_.get(),
                                                  keep_dev);
        }
        if (state_->num_full > 0 && kv::is_sealed(state_->kv_fmt) &&
            (use_dev_args || keep_tokens < total_tokens)) {
            auto rsw = make_seal_win_copy(model_, *state_, ws.seal_win_bak);
            if (use_dev_args) {
                rsw.pos_dev = pos_dev;
                rsw.offset_dev = keep_dev;
                rsw.total_tokens = total_tokens;
            } else {
                rsw.begin_pos = static_cast<int64_t>(round_pos) + keep_tokens;
                rsw.end_pos = static_cast<int64_t>(round_pos) + total_tokens;
            }
            kernels::attn::gqa_restore_seal_win(rsw, stream_.get());
        }
        if (state_->num_full > 0) {
            const int idx_hd =
                model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
            const int idx_ratio =
                model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
            const int rotary_dim = model_.effective_rotary_dim();
            kernels::attn::QsaIndexAppendBatch batch{};
            batch.layers = state_->num_full;
            batch.norm_eps = model_.rms_norm_eps;
            batch.rotary_dim = rotary_dim;
            batch.rope_theta = model_.rope_theta;
            batch.head_dim = idx_hd;
            batch.compress_ratio = idx_ratio;
            batch.tokens = use_dev_args ? total_tokens : keep_tokens;
            batch.pos0 = use_dev_args ? 0 : static_cast<int64_t>(round_pos);
            batch.pos_dev = pos_dev;
            batch.tokens_dev = keep_dev;
            batch.block_table = slot0_block_table();
            batch.max_pages = state_->max_pages_per_slot;
            for (int il = 0; il < model_.num_layers; ++il) {
                const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
                if (!lw.full_attn) continue;
                const int f = full_attn_index(il, full_iv);
                batch.k_raw[f] = ws.qsa_k_idx[static_cast<std::size_t>(f)];
                batch.k_norm_weight[f] = lw.qsa.idx_k_norm;
                batch.k_raw_tail[f] = state_->qsa_k_tail[f];
                batch.k_pool_fp8[f] = state_->qsa_k_pool[f];
            }
            kernels::attn::qsa_index_append_batch(batch, stream_.get());
        }
    };

    if (graphs_enabled_ && state_->dev_wide_commit_args != nullptr) {
        state_->host_wide_commit_args_pinned->pos0 = static_cast<int64_t>(round_pos);
        state_->host_wide_commit_args_pinned->keep_tokens = keep_tokens;
        state_->host_wide_commit_args_pinned->pad = 0;
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_wide_commit_args,
                                   state_->host_wide_commit_args_pinned, sizeof(WideCommitArgs),
                                   cudaMemcpyHostToDevice, stream_.get()));
        const WideCommitGraphKey ckey{total_tokens, slot0_block_table() != nullptr};
        const auto r = model::capture_or_replay(wide_commit_graphs_, ckey, stream_.get(),
                                                [&] { emit_commit(true); });
        if (r.status == model::GraphReplay::fallback) {
            perf::state().note("wide_commit_graph_fallback",
                               r.error ? r.error : "wide commit graph capture failed");
            emit_commit(false);
        }
        model::record_graph_result(perf::state().spec_graph, r, "wide_commit_graph_fallback");
    } else {
        emit_commit(false);
    }
}

Qwen4Runtime::WidePassOut Qwen4Runtime::run_wide_layers(std::span<const int32_t> tokens, int pos0,
                                                        bool record_taps,
                                                        models::HeadPath head_mode) {
    const int n = static_cast<int>(tokens.size());
    SEPPIA_CHECK(wide_bucket_index(n) >= 0 && n <= prefill_chunk_cap(),
                 "qwen4::run_wide_layers: width out of range");
    SEPPIA_CHECK(pos0 >= 0 && pos0 + n <= state_->max_ctx,
                 "qwen4::run_wide_layers: position exceeds max_ctx_tokens");
    SEPPIA_CHECK(head_mode == models::HeadPath::dense_logits ||
                     head_mode == models::HeadPath::pruned_argmax,
                 "qwen4::run_wide_layers: invalid head_mode");

    ensure_kv_capacity(pos0 + n);

    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;
    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (ple_uva) {
        upload_ple_prev_from_slot(0);
    } else if (state_->has_ple && ple_layer == 0) {
        stage_ple_from_slot(0, 0, tokens);
    }

    nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                              state_->prefill_scratch.capacity_bytes(), stream_.get());
    WideDeferredStash ws = layout_wide_stash(c, n);
    auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
    auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
    auto taps = record_taps ? c.alloc<uint16_t>(n, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
    auto wide_emb =
        weights_->embed_on_host ? c.alloc<__nv_bfloat16>(n, hidden) : nn::Tensor<__nv_bfloat16>{};
    auto ple_tok_dev =
        (ple_uva || !weights_->embed_on_host) ? c.alloc<int32_t>(n, 1) : nn::Tensor<int32_t>{};

    DeferredStash def{};
    def.gdn_qkv = ws.gdn_qkv.data();
    def.gdn_conv_in = ws.gdn_conv_in.data();
    def.gdn_ba = ws.gdn_ba.data();
    def.gdn_ba_split_stride = n;
    def.ple_conv_in = ws.ple_conv_in;
    def.qsa_k_idx = ws.qsa_k_idx.data();
    def.tree_spec = nullptr;

    if (weights_->embed_on_host) {
        nn::Embedding emb{};
        emb.table = weights_->embed;
        emb.paths = &cfg_.profile.precision.paths;
        emb.forward_host(c, tokens, wide_emb);
    }
    if (ple_tok_dev.data != nullptr) {
        int32_t* const pinned_dst = state_->host_wide_tokens_pinned[0];
        std::memcpy(pinned_dst, tokens.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(ple_tok_dev.data, pinned_dst,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, c.stream));
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const bool crosses_budget = (pos0 < idx_budget) && (pos0 + n > idx_budget);
    const bool sparse_wide = (pos0 >= idx_budget) && ((idx_budget / idx_ratio) > 0);
    const bool sparse_ws_ok =
        !sparse_wide ||
        kernels::attn::qsa_index_select_scratch_bytes(n, state_->max_qsa_blocks) <=
            (std::size_t{32} << 20);
    const bool can_graph_wide =
        graphs_enabled_ && !crosses_budget && sparse_ws_ok && (!state_->has_ple || ple_uva);

    nn::Tensor<__nv_bfloat16> final_h{};
    auto run_body = [&](nn::Ctx& body_c, const int64_t* pos_dev_arg) {
        if (kv::is_sealed(state_->kv_fmt) && state_->num_full > 0) {
            auto bak = make_seal_win_copy(model_, *state_, ws.seal_win_bak);
            if (pos_dev_arg != nullptr) {
                bak.pos_dev = pos_dev_arg;
                bak.total_tokens = n;
            } else {
                bak.begin_pos = static_cast<int64_t>(pos0);
                bak.end_pos = static_cast<int64_t>(pos0) + n;
            }
            kernels::attn::gqa_backup_seal_win(bak, body_c.stream);
        }

        if (weights_->embed_on_host) {
            kernels_q4::broadcast_hc_init(wide_emb.data, hc_state.data, n, hidden, hc_count,
                                          body_c.stream);
        } else {
            auto sc = body_c.scope();
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            auto emb_out = emb(body_c, ple_tok_dev.data, n);
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                          body_c.stream);
        }

        if (pos_dev_arg != nullptr && kv::is_sealed(state_->kv_fmt)) {
            seal_step_all_layers(n, body_c.stream);
        }

        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        const int32_t* const bt0 = slot0_block_table();
        for (int il = 0; il < model_.num_layers; ++il) {
            if (il == ple_layer && !ple_uva) {
                if (ple_layer > 0) stage_ple_from_slot(0, 0, tokens);
                state_->ple_ready_event[0].wait(stream_.get());
                state_->ple_active_slot = 0;
            }
            run_layer(body_c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false,
                      pos_dev_arg ? 0 : pos0, pos_dev_arg, nullptr, true, sparse_wide, &def,
                      record_taps ? taps.data : nullptr, ple_uva ? ple_tok_dev.data : nullptr, 0,
                      bt0);
            if (state_->has_ple && !ple_uva && il == ple_layer) {
                state_->ple_consumed_event[0].record(stream_.get());
                state_->ple_dev_in_use[0] = true;
            }
        }

        bool dummy_q8 = false;
        uint16_t* const head_taps = (record_taps && last_slot >= 0) ? taps.data : nullptr;
        final_h = run_hc_mix(body_c, weights_->hc_head, hc_state, {}, nullptr, false, false,
                             head_taps, num_taps_, last_slot, dummy_q8);
        if (head_mode == models::HeadPath::pruned_argmax) {
            emit_wide_greedy_head(body_c, final_h);
        }
    };

    if (can_graph_wide) {
        state_->host_pos_pinned[0] = static_cast<int64_t>(pos0);
        state_->host_pos_pinned[1] = static_cast<int64_t>(pos0) + state_->rope_pos_delta;
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned, 2 * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
        const WideGraphKey wkey{n, sparse_wide, record_taps, head_mode,
                                slot0_block_table() != nullptr};
        model::GraphCacheEntry<WideGraphKey, WideGraphPayload>* entry = nullptr;
        const auto r = model::capture_or_replay(
            wide_graphs_, wkey, stream_.get(),
            [&] {
                auto sc = c.scope();
                run_body(c, state_->dev_pos);
            },
            [&] { return WideGraphPayload{final_h.data}; }, &entry);
        if (r.status == model::GraphReplay::fallback) {
            perf::state().note("wide_graph_fallback",
                               r.error ? r.error : "wide verify graph capture failed");
            run_body(c, nullptr);
        } else if (entry != nullptr && head_mode == models::HeadPath::dense_logits) {
            final_h = nn::Tensor<__nv_bfloat16>{entry->payload.final_h, n, hidden};
        }
        model::record_graph_result(perf::state().spec_graph, r, "wide_graph_fallback");
    } else {
        run_body(c, nullptr);
    }

    const uint16_t* const tap_ptr =
        record_taps
            ? taps.data
            : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state.data) : nullptr);
    return WidePassOut{
        head_mode == models::HeadPath::dense_logits ? final_h : nn::Tensor<__nv_bfloat16>{},
        tap_ptr};
}

void Qwen4Runtime::sync_pending_batch_commit() noexcept {
    if (!state_ || !state_->batch_commit_pending) return;
    state_->ev_batch_commit_done.wait(stream_.get());
    state_->batch_commit_pending = false;
}

void Qwen4Runtime::sync_pending_draft_prompt() noexcept {
    sync_pending_batch_commit();
    if (!state_ || !state_->prefill_draft_pending) return;
    state_->prefill_draft_event.wait(stream_.get());
    state_->prefill_draft_pending = false;
}

PrefillResult Qwen4Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    sync_pending_draft_prompt();
    flush_pending_gdn_commits(stream_.get());
    cuda::L2PersistSuspendGuard l2_suspend(
        stream_.get(), state_->aux_stream ? state_->aux_stream.get() : nullptr);
    const int total = static_cast<int>(req.tokens.size());
    const int slot_id = req.slot_id;
    SEPPIA_CHECK(total > 0, "qwen4::prefill: empty prompt");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen4::prefill: slot_id out of range");
    const bool paged = !req.page_ids.empty();
    if (!paged) {
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                     "qwen4::prefill: prompt exceeds max_ctx_tokens");
        if (slot_id == 0 && !state_->host_slot_pages.empty()) {
            state_->host_slot_pages[0].clear();
        }
    } else {
        SEPPIA_CHECK(req.start_pos >= 0 &&
                         req.start_pos + total <= static_cast<int>(req.page_ids.size()) *
                                                      kernels::attn::k_kv_page_tokens,
                     "qwen4::prefill: prompt exceeds provided page table");
        set_slot_pages(slot_id, req.page_ids);
    }
    const int32_t* const block_table =
        (paged && state_->dev_block_tables != nullptr && state_->max_pages_per_slot > 0)
            ? (state_->dev_block_tables +
               static_cast<std::size_t>(slot_id) *
                   static_cast<std::size_t>(state_->max_pages_per_slot))
            : nullptr;

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    const bool record_taps =
        req.record_taps && active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0;

    const int chunk_cap = prefill_chunk_cap();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;

    if (req.start_pos == 0 &&
        static_cast<std::size_t>(slot_id) < state_->host_slot_ple_prev.size()) {
        state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)].fill(-1);
    }

    const bool has_images = !req.images.empty();
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;
    std::vector<int32_t> mrope_thw;
    struct EncodedImage {
        int begin = 0;
        int end = 0;
        cuda::DeviceBuffer emb;
    };
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3);
        int p = 0;
        std::size_t img_idx = 0;
        for (int c_pos = 0; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, vk::k_tile_px);
                const int nx = math::ceil_div(im.width_px, vk::k_tile_px);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    SEPPIA_CHECK(vision_ != nullptr,
                                 "qwen4::prefill: prompt contains images but vision is disabled");
                    encoded_imgs.push_back(EncodedImage{
                        c_pos,
                        c_pos + n_im,
                        vision_->encode(im.rgb->data(), im.height_px, im.width_px),
                    });
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3;
                mrope_thw[off + 0] = p;
                mrope_thw[off + 1] = p;
                mrope_thw[off + 2] = p;
                ++p;
                ++c_pos;
            }
        }
        state_->rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        state_->rope_pos_delta = 0;
    }

    std::vector<int32_t> all_sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, all_sanitized, img_pad_id);
    }

    PlePrefetchGuard ple_guard{state_.get()};

    constexpr int k_ple_async_min_tokens = 256;
    const bool has_ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    auto wants_ple_async = [&](int chunk_n) noexcept {
        return state_->has_ple && (!has_ple_uva || chunk_n >= k_ple_async_min_tokens);
    };
    int prefetched_slot = -1;
    int prefetched_done = -1;

    int done = 0;
    float* last_logits_ptr = nullptr;
    auto slot_ple_prev_span = [&]() -> std::span<const int32_t> {
        const int n_prev = std::min(k_max_ple_ngram - 1,
                                    std::max(0, weights_->ple_table.params().ngram_size - 1));
        if (n_prev <= 0 || static_cast<std::size_t>(slot_id) >= state_->host_slot_ple_prev.size()) {
            return {};
        }
        return std::span<const int32_t>(
            state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)].data(),
            static_cast<std::size_t>(n_prev));
    };
    log::progress("prefill", "done=0 total=" + std::to_string(total));
    while (done < total) {
        if (req.cancel.is_requested()) {
            if (prefetched_slot >= 0) {
                state_->ple_prefetch.cancel_pending();
                prefetched_slot = -1;
            }
            return PrefillResult{nullptr, done, true};
        }
        const int n = std::min(chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        if (!paged) ensure_kv_capacity(pos0 + n);
        const std::span<const int32_t> chunk_toks =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n));
        const std::span<const int32_t> safe_toks =
            all_sanitized.empty()
                ? chunk_toks
                : std::span<const int32_t>(all_sanitized.data() + done, static_cast<std::size_t>(n));

        const bool use_ple_async = wants_ple_async(n);
        const bool ple_uva = state_->has_ple && has_ple_uva && !use_ple_async;
        int chunk_ple_slot = 0;
        if (use_ple_async) {
            if (prefetched_slot >= 0 && prefetched_done == done) {
                chunk_ple_slot = prefetched_slot;
                prefetched_slot = -1;
                prefetched_done = -1;
            } else {
                chunk_ple_slot = state_->ple_ring_slot;
                state_->ple_ring_slot ^= 1;
                submit_ple_prefetch(chunk_ple_slot, chunk_toks, slot_ple_prev_span());
            }
        } else if (ple_uva) {
            upload_ple_prev_from_slot(slot_id);
        }

        nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                                  state_->prefill_scratch.capacity_bytes(), stream_.get());
        auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
        auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
        auto taps =
            record_taps ? c.alloc<uint16_t>(n, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
        auto mrope_dev = has_images ? c.alloc<int32_t>(n, 3) : nn::Tensor<int32_t>{};
        if (has_images) {
            CUDA_CHECK(cudaMemcpyAsync(
                mrope_dev.data, mrope_thw.data() + static_cast<std::size_t>(pos0) * 3,
                static_cast<std::size_t>(n) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                c.stream));
        }
        auto ple_tok_dev = ple_uva ? c.alloc<int32_t>(n, 1) : nn::Tensor<int32_t>{};
        if (ple_uva) {
            upload_prefill_tokens_single(chunk_toks, ple_tok_dev.data, c.stream);
        }
        {
            auto sc = c.scope();
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            nn::Tensor<__nv_bfloat16> emb_out{};
            if (weights_->embed_on_host) {
                emb_out = emb.forward_host(c, safe_toks);
            } else if (ple_uva && all_sanitized.empty()) {
                emb_out = emb(c, ple_tok_dev.data, n);
            } else {
                auto tok_dev = c.alloc<int32_t>(n, 1);
                upload_prefill_tokens_single(safe_toks, tok_dev.data, c.stream);
                emb_out = emb(c, tok_dev.data, n);
            }
            for (const EncodedImage& ei : encoded_imgs) {
                const int ov_lo = std::max(pos0, ei.begin);
                const int ov_hi = std::min(pos0 + n, ei.end);
                if (ov_lo < ov_hi) {
                    const std::size_t row_bytes =
                        static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                    const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                      static_cast<std::size_t>(ov_lo - ei.begin) * row_bytes;
                    auto* dst = reinterpret_cast<std::byte*>(emb_out.data) +
                                static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst, src,
                                               static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
            }
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                          c.stream);
        }

        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            if (il == ple_layer && use_ple_async) {
                const auto slot_idx = static_cast<std::size_t>(chunk_ple_slot);
                state_->ple_prefetch.wait_slot(chunk_ple_slot);
                state_->ple_ready_event[slot_idx].wait(stream_.get());
                state_->ple_active_slot = chunk_ple_slot;
            }
            run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false, pos0, nullptr,
                      has_images ? mrope_dev.data : nullptr, true, false, nullptr,
                      record_taps ? taps.data : nullptr,
                      ple_uva ? ple_tok_dev.data : nullptr, slot_id, block_table);
            if (il == ple_layer && use_ple_async) {
                const auto slot_idx = static_cast<std::size_t>(chunk_ple_slot);
                state_->ple_consumed_event[slot_idx].record(stream_.get());
                state_->ple_dev_in_use[slot_idx] = true;
                if (done + n < total) {
                    const int next_done = done + n;
                    const int next_n = std::min(chunk_cap, total - next_done);
                    if (wants_ple_async(next_n)) {
                        const int next_slot = state_->ple_ring_slot;
                        state_->ple_ring_slot ^= 1;
                        const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
                        std::array<int32_t, k_max_ple_ngram> next_prev_buf{};
                        const int from_chunk = std::min(n_prev, n);
                        const std::span<const int32_t> cur_prev = slot_ple_prev_span();
                        const int cur_prev_len = static_cast<int>(cur_prev.size());
                        const int from_hist = std::min(n_prev - from_chunk, cur_prev_len);
                        int prev_count = 0;
                        for (int i = 0; i < from_hist; ++i) {
                            next_prev_buf[static_cast<std::size_t>(prev_count++)] =
                                cur_prev[static_cast<std::size_t>(cur_prev_len - from_hist + i)];
                        }
                        for (int i = 0; i < from_chunk; ++i) {
                            next_prev_buf[static_cast<std::size_t>(prev_count++)] =
                                chunk_toks[static_cast<std::size_t>(n - from_chunk + i)];
                        }
                        const std::span<const int32_t> next_toks = req.tokens.subspan(
                            static_cast<std::size_t>(next_done), static_cast<std::size_t>(next_n));
                        submit_ple_prefetch(next_slot, next_toks,
                                            std::span<const int32_t>(next_prev_buf.data(),
                                                                     static_cast<std::size_t>(prev_count)));
                        prefetched_slot = next_slot;
                        prefetched_done = next_done;
                    }
                }
            }
        }

        const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
        if (record_taps && last_slot >= 0) {
            bool dummy_q8 = false;
            (void)run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false, taps.data,
                             num_taps_, last_slot, dummy_q8);
        }

        if (done + n == total && req.wants_logits) {
            auto last_hc = c.alloc<__nv_bfloat16>(1, hc_dim);
            kernels_q4::select_row_bf16(hc_state.data, n - 1, hc_dim, last_hc.data, c.stream);
            bool dummy_q8 = false;
            auto final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                      nullptr, 0, -1, dummy_q8);
            last_logits_ptr =
                (state_->dev_batch_logits != nullptr && slot_id < state_->batch_logits_rows)
                    ? (state_->dev_batch_logits +
                       static_cast<std::size_t>(slot_id) *
                           static_cast<std::size_t>(model_.vocab_size))
                    : state_->dev_logits;
            make_lm_head().forward(c, final_h, {last_logits_ptr, 1, model_.vocab_size});
        }

        if (active_drafter != nullptr) {
            const uint16_t* tap_ptr =
                record_taps
                    ? taps.data
                    : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state.data) : nullptr);
            if (slot_id == 0 && done + n == total && state_->aux_stream && !has_images) {
                state_->fork_event.record(c.stream);
                state_->fork_event.wait(state_->aux_stream.get());
                if (paged) {
                    active_drafter->observe_slot(0, pos0, safe_toks, tap_ptr,
                                                 state_->aux_stream.get());
                } else {
                    active_drafter->note_prompt(safe_toks, tap_ptr, pos0, state_->aux_stream.get());
                }
                state_->prefill_draft_event.record(state_->aux_stream.get());
                state_->prefill_draft_pending = true;
            } else if (paged || slot_id > 0) {
                active_drafter->observe_slot(slot_id, pos0, safe_toks, tap_ptr, c.stream);
            } else {
                active_drafter->note_prompt(safe_toks, tap_ptr, pos0, c.stream);
            }
        }

        if (slot_id == 0) state_->cur_pos = pos0 + n;
        shift_slot_ple_prev(slot_id, chunk_toks);
        if (static_cast<std::size_t>(slot_id) < state_->host_slot_pos.size()) {
            state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = pos0 + n;
        }
        done += n;
        log::progress("prefill",
                      "done=" + std::to_string(done) + " total=" + std::to_string(total));
    }

    if (has_images) {
        cuda::sync_setup(stream_.get());
        encoded_imgs.clear();
    }

    return PrefillResult{req.wants_logits ? last_logits_ptr : nullptr, done, false};
}

void Qwen4Runtime::emit_prefill_batch_logits(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> hc_state,
                                             nn::Tensor<const __nv_bfloat16> final_h_all,
                                             std::span<const PrefillRequest> reqs,
                                             std::span<const PrefillSlotSlice> slices,
                                             std::span<PrefillResult> results) const {
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int vocab = model_.vocab_size;

    std::vector<std::size_t> logit_indices;
    logit_indices.reserve(reqs.size());
    for (std::size_t b = 0; b < reqs.size(); ++b) {
        if (reqs[b].wants_logits) logit_indices.push_back(b);
    }
    if (logit_indices.empty()) return;

    const std::size_t vocab_bytes = static_cast<std::size_t>(vocab) * sizeof(float);
    for (std::size_t base = 0; base < logit_indices.size(); base += k_lm_head_strip_rows) {
        const int strip = static_cast<int>(
            std::min(static_cast<std::size_t>(k_lm_head_strip_rows), logit_indices.size() - base));
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> final_h{};
        if (final_h_all.data != nullptr) {
            final_h = c.alloc<__nv_bfloat16>(strip, hidden);
            for (int j = 0; j < strip; ++j) {
                const PrefillSlotSlice& sl =
                    slices[logit_indices[base + static_cast<std::size_t>(j)]];
                const int last_row = sl.offset + sl.tokens - 1;
                kernels_q4::select_row_bf16(
                    final_h_all.data, last_row, hidden,
                    final_h.data + static_cast<std::size_t>(j) * static_cast<std::size_t>(hidden),
                    c.stream);
            }
        } else {
            auto last_hc = c.alloc<__nv_bfloat16>(strip, hc_dim);
            for (int j = 0; j < strip; ++j) {
                const PrefillSlotSlice& sl =
                    slices[logit_indices[base + static_cast<std::size_t>(j)]];
                const int last_row = sl.offset + sl.tokens - 1;
                kernels_q4::select_row_bf16(
                    hc_state.data, last_row, hc_dim,
                    last_hc.data + static_cast<std::size_t>(j) * static_cast<std::size_t>(hc_dim),
                    c.stream);
            }
            bool dummy_q8 = false;
            final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr, false, false, nullptr,
                                 0, -1, dummy_q8);
        }

        if (strip == 1) {
            const std::size_t b = logit_indices[base];
            float* const dst = state_->dev_batch_logits +
                               static_cast<std::size_t>(slices[b].slot_id) *
                                   static_cast<std::size_t>(vocab);
            make_lm_head().forward(c, final_h, {dst, 1, vocab});
            results[b].last_logits_dev = dst;
        } else {
            auto logits_tmp = c.alloc<float>(strip, vocab);
            make_lm_head().forward(c, final_h, logits_tmp);
            for (int j = 0; j < strip; ++j) {
                const std::size_t b = logit_indices[base + static_cast<std::size_t>(j)];
                float* const dst = state_->dev_batch_logits +
                                   static_cast<std::size_t>(slices[b].slot_id) *
                                       static_cast<std::size_t>(vocab);
                const float* const src =
                    logits_tmp.data + static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab);
                CUDA_CHECK(
                    cudaMemcpyAsync(dst, src, vocab_bytes, cudaMemcpyDeviceToDevice, c.stream));
                results[b].last_logits_dev = dst;
            }
        }
    }
}

std::vector<PrefillResult> Qwen4Runtime::prefill_batch(std::span<const PrefillRequest> reqs,
                                                       draft::Drafter* drafter) {
    if (reqs.empty()) return {};
    if (reqs.size() == 1) return {prefill(reqs[0], drafter)};

    const int effective_cap = std::min(prefill_chunk_cap(), state_->prefill_tok_ring_cap);
    const char* fallback_reason = nullptr;
    int total_tokens = 0;
    if (!batch_spec().supports_packed_prefill()) {
        fallback_reason = "packed prefill pool not ready";
    }
    for (const PrefillRequest& req : reqs) {
        if (fallback_reason != nullptr) break;
        if (!req.images.empty()) {
            fallback_reason = "multimodal request in batch";
            break;
        }
        if (req.page_ids.empty()) {
            fallback_reason = "unpaged request in batch";
            break;
        }
        total_tokens += static_cast<int>(req.tokens.size());
        if (total_tokens > effective_cap) {
            fallback_reason = "packed token count exceeds chunk cap";
            break;
        }
    }
    if (fallback_reason != nullptr) {
        perf::state().note("packed_prefill_fallback", fallback_reason);
        return ModelRuntime::prefill_batch(reqs, drafter);
    }

    SEPPIA_CHECK(state_->dev_block_tables != nullptr && state_->max_pages_per_slot > 0,
                 "qwen4::prefill_batch: block tables not initialized");
    SEPPIA_CHECK(state_->dev_batch_logits != nullptr,
                 "qwen4::prefill_batch: batch logits not initialized");
    SEPPIA_CHECK(total_tokens > 0 && total_tokens <= state_->prefill_tok_ring_cap &&
                     total_tokens <= prefill_chunk_cap(),
                 "qwen4::prefill_batch: total tokens out of range");

    sync_pending_draft_prompt();
    flush_pending_gdn_commits(stream_.get());
    cuda::L2PersistSuspendGuard l2_suspend(
        stream_.get(), state_->aux_stream ? state_->aux_stream.get() : nullptr);

    std::array<bool, k_max_active_slots> seen_slots{};
    std::vector<PrefillSlotSlice> slices;
    slices.reserve(reqs.size());
    std::vector<PrefillResult> results(reqs.size());
    int offset = 0;
    for (std::size_t b = 0; b < reqs.size(); ++b) {
        const PrefillRequest& req = reqs[b];
        const int n = static_cast<int>(req.tokens.size());
        SEPPIA_CHECK(n > 0, "qwen4::prefill_batch: empty request in batch");
        SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + n <= state_->max_ctx,
                     "qwen4::prefill_batch: prompt exceeds max_ctx_tokens");
        SEPPIA_CHECK(req.start_pos + n <= static_cast<int>(req.page_ids.size()) *
                                              kernels::attn::k_kv_page_tokens,
                     "qwen4::prefill_batch: prompt exceeds provided page table");
        SEPPIA_CHECK(req.slot_id >= 0 && req.slot_id < state_->max_slots &&
                         req.slot_id < state_->batch_logits_rows,
                     "qwen4::prefill_batch: slot_id out of range");
        SEPPIA_CHECK(!seen_slots[static_cast<std::size_t>(req.slot_id)],
                     "qwen4::prefill_batch: duplicate slot_id in batch");
        seen_slots[static_cast<std::size_t>(req.slot_id)] = true;
        set_slot_pages(req.slot_id, req.page_ids);
        if (req.start_pos == 0) {
            if (static_cast<std::size_t>(req.slot_id) < state_->host_slot_ple_prev.size()) {
                state_->host_slot_ple_prev[static_cast<std::size_t>(req.slot_id)].fill(-1);
            }
            if (req.slot_id == 0) state_->rope_pos_delta = 0;
        }
        const int32_t* const bt = state_->dev_block_tables +
                                  static_cast<std::size_t>(req.slot_id) *
                                      static_cast<std::size_t>(state_->max_pages_per_slot);
        slices.push_back(PrefillSlotSlice{req.slot_id, offset, n, req.start_pos, bt});
        results[b] = PrefillResult{nullptr, n, false};
        offset += n;
    }

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    bool any_record_taps = false;
    if (active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0) {
        for (const PrefillRequest& req : reqs) {
            if (req.record_taps) {
                any_record_taps = true;
                break;
            }
        }
    }

    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;

    PlePrefetchGuard ple_guard{state_.get()};
    constexpr int k_ple_async_min_tokens = 256;
    const bool has_ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    const bool use_ple_async =
        state_->has_ple && (!has_ple_uva || total_tokens >= k_ple_async_min_tokens);
    const bool ple_uva = state_->has_ple && has_ple_uva && !use_ple_async;

    int chunk_ple_slot = 0;
    if (use_ple_async) {
        chunk_ple_slot = state_->ple_ring_slot;
        state_->ple_ring_slot ^= 1;
        const PleParams& pp = weights_->ple_table.params();
        const int n_prev = std::min(k_max_ple_ngram - 1, std::max(0, pp.ngram_size - 1));
        std::vector<int32_t> row_ids(static_cast<std::size_t>(total_tokens) *
                                     static_cast<std::size_t>(pp.n_heads));
        for (std::size_t b = 0; b < reqs.size(); ++b) {
            const PrefillSlotSlice& sl = slices[b];
            std::span<const int32_t> prev{};
            if (n_prev > 0 &&
                static_cast<std::size_t>(sl.slot_id) < state_->host_slot_ple_prev.size()) {
                prev = std::span<const int32_t>(
                    state_->host_slot_ple_prev[static_cast<std::size_t>(sl.slot_id)].data(),
                    static_cast<std::size_t>(n_prev));
            }
            const std::size_t dst_off =
                static_cast<std::size_t>(sl.offset) * static_cast<std::size_t>(pp.n_heads);
            const std::size_t dst_len =
                static_cast<std::size_t>(sl.tokens) * static_cast<std::size_t>(pp.n_heads);
            hash_tokens(pp, reqs[b].tokens, prev,
                        std::span<int32_t>(row_ids.data() + dst_off, dst_len));
        }
        submit_ple_prefetch_rows(chunk_ple_slot, std::move(row_ids));
    }

    nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                              state_->prefill_scratch.capacity_bytes(), stream_.get());
    auto hc_state = c.alloc<__nv_bfloat16>(total_tokens, hc_dim);
    auto hc_norm = c.alloc<__nv_bfloat16>(total_tokens, hc_dim);
    auto taps =
        any_record_taps ? c.alloc<uint16_t>(total_tokens, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
    auto ple_tok_dev = ple_uva ? c.alloc<int32_t>(total_tokens, 1) : nn::Tensor<int32_t>{};
    if (ple_uva) {
        upload_prefill_tokens(reqs, ple_tok_dev.data, true, c.stream);
    }

    {
        auto sc = c.scope();
        nn::Embedding emb{};
        emb.table = weights_->embed;
        emb.paths = &cfg_.profile.precision.paths;
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = c.alloc<__nv_bfloat16>(total_tokens, hidden);
            for (std::size_t b = 0; b < reqs.size(); ++b) {
                const PrefillSlotSlice& sl = slices[b];
                emb.forward_host(
                    c, reqs[b].tokens,
                    {emb_out.data + static_cast<std::size_t>(sl.offset) *
                                        static_cast<std::size_t>(hidden),
                     sl.tokens, hidden});
            }
        } else if (ple_uva) {
            emb_out = emb(c, ple_tok_dev.data, total_tokens);
        } else {
            auto tok_dev = c.alloc<int32_t>(total_tokens, 1);
            upload_prefill_tokens(reqs, tok_dev.data, false, c.stream);
            emb_out = emb(c, tok_dev.data, total_tokens);
        }
        kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, total_tokens, hidden, hc_count,
                                      c.stream);
    }

    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        if (il == ple_layer && use_ple_async) {
            const auto slot_idx = static_cast<std::size_t>(chunk_ple_slot);
            state_->ple_prefetch.wait_slot(chunk_ple_slot);
            state_->ple_ready_event[slot_idx].wait(stream_.get());
            state_->ple_active_slot = chunk_ple_slot;
        }
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr, true,
                  false, nullptr, any_record_taps ? taps.data : nullptr,
                  ple_uva ? ple_tok_dev.data : nullptr, 0, nullptr, slices);
        if (il == ple_layer && use_ple_async) {
            const auto slot_idx = static_cast<std::size_t>(chunk_ple_slot);
            state_->ple_consumed_event[slot_idx].record(stream_.get());
            state_->ple_dev_in_use[slot_idx] = true;
        }
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    nn::Tensor<__nv_bfloat16> final_h_all{};
    if (any_record_taps && last_slot >= 0) {
        bool dummy_q8 = false;
        final_h_all = run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false,
                                 taps.data, num_taps_, last_slot, dummy_q8);
    }

    emit_prefill_batch_logits(c, hc_state, final_h_all, reqs, slices, results);

    if (active_drafter != nullptr) {
        for (std::size_t b = 0; b < reqs.size(); ++b) {
            const PrefillSlotSlice& sl = slices[b];
            const uint16_t* tap_b = nullptr;
            if (reqs[b].record_taps) {
                if (any_record_taps) {
                    tap_b = taps.data + static_cast<std::size_t>(sl.offset) *
                                            static_cast<std::size_t>(num_taps_) *
                                            static_cast<std::size_t>(hidden);
                } else if (wants_raw_hc_) {
                    tap_b = reinterpret_cast<const uint16_t*>(
                        hc_state.data +
                        static_cast<std::size_t>(sl.offset) * static_cast<std::size_t>(hc_dim));
                }
            }
            active_drafter->observe_slot(sl.slot_id, sl.start_pos, reqs[b].tokens, tap_b, c.stream);
        }
    }

    for (std::size_t b = 0; b < reqs.size(); ++b) {
        const PrefillSlotSlice& sl = slices[b];
        if (sl.slot_id == 0) state_->cur_pos = sl.start_pos + sl.tokens;
        shift_slot_ple_prev(sl.slot_id, reqs[b].tokens);
        if (static_cast<std::size_t>(sl.slot_id) < state_->host_slot_pos.size()) {
            state_->host_slot_pos[static_cast<std::size_t>(sl.slot_id)] = sl.start_pos + sl.tokens;
        }
    }

    return results;
}

}  // namespace seppia::models::qwen4
