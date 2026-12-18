#include "nn/linear.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace seppia::nn {
namespace {

enum class LinearPath : uint8_t {
    bf16_row1,
    mxfp8_lt,
    block_gemm_120a,
    mx_mma,
    fp8_a16,
    gemv,
    native_fp8,
    native_wide,
    q8_tc,
    fp8_dequant,
    w8a8,
    small_gemm_q8,
    bf16_dequant,
};

void copy_unpad_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int rows, int cols, int src_ld,
                     Stream stream) {
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpy2DAsync(dst, row_bytes, src,
                                 static_cast<std::size_t>(src_ld) * sizeof(__nv_bfloat16),
                                 row_bytes, static_cast<std::size_t>(rows),
                                 cudaMemcpyDeviceToDevice, stream));
}

template <class T>
void zero_pad_tail(T* base, int valid_rows, int pad_rows, int row_elems, Stream stream) {
    if (pad_rows <= valid_rows) return;
    CUDA_CHECK(cudaMemsetAsync(
        base + static_cast<std::size_t>(valid_rows) * row_elems, 0,
        static_cast<std::size_t>(pad_rows - valid_rows) * row_elems * sizeof(T), stream));
}

bool can_native_fp8(const weights::Dense& w, int step, const gpu::Facts& facts) noexcept {
    return facts.has_fp8 && w.format == weights::DenseFormat::fp8 &&
           w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
           w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0 &&
           step > kernels::dense::k_fp8_a16_max_m && w.rows >= 64 && w.cols >= 256 &&
           (w.cols % 16) == 0;
}

bool can_native_mxfp8_lt(const weights::Dense& w, int step, const gpu::Facts& facts) noexcept {
    return kernels::dense::supports_mxfp8_cublaslt_shape(w, step, facts) &&
           kernels::blas::supports_mxfp8_gemm();
}

bool can_prefill_fp8_dequant(const weights::Dense& w, int step, const gpu::Facts& facts) noexcept {
    if (!facts.has_fp8 || step < 64 || w.row_map != nullptr || w.rows < 64 || w.cols < 256 ||
        (w.cols % 16) != 0) {
        return false;
    }
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q4_1:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q5_1:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
            return (w.cols % 32) == 0;
        case weights::DenseFormat::q2_0:
            return (w.cols % 64) == 0;
        case weights::DenseFormat::mxfp4:
            return w.layout == weights::DenseLayout::row_major && (w.cols % 32) == 0;
        case weights::DenseFormat::q2_k:
        case weights::DenseFormat::q3_k:
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
        case weights::DenseFormat::iq1_s:
        case weights::DenseFormat::iq1_m:
        case weights::DenseFormat::iq2_xxs:
        case weights::DenseFormat::iq2_xs:
        case weights::DenseFormat::iq2_s:
        case weights::DenseFormat::iq3_xxs:
        case weights::DenseFormat::iq3_s:
            return (w.cols % 256) == 0;
        case weights::DenseFormat::int4:
            return w.layout == weights::DenseLayout::row_major && w.group_elems == 128 &&
                   w.scales != nullptr && (w.cols % 128) == 0;
        case weights::DenseFormat::exl3:
            return w.strip_map == nullptr && (w.rows % 128) == 0 && (w.cols % 128) == 0 &&
                   (w.exl3_bits == 2 || w.exl3_bits == 3 || w.exl3_bits == 4 || w.exl3_bits == 6 ||
                    w.exl3_bits == 8) &&
                   w.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        default:
            return false;
    }
}

bool can_w8a8_linear(const weights::Dense& w) noexcept {
    if (w.row_map != nullptr || w.rows < 512 || (w.cols % 32) != 0) return false;
    if (w.format == weights::DenseFormat::int8) {
        return w.cols >= 512 && w.layout == weights::DenseLayout::row_major &&
               w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0 &&
               (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
    }
    if (w.cols < 1024) return false;
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::q4_1:
        case weights::DenseFormat::q5_1:
        case weights::DenseFormat::iq4_nl:
            return true;
        case weights::DenseFormat::q2_0:
            return (w.cols % 64) == 0;
        case weights::DenseFormat::mxfp4:
            return w.layout == weights::DenseLayout::row_major;
        case weights::DenseFormat::q2_k:
        case weights::DenseFormat::q3_k:
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
        case weights::DenseFormat::iq1_s:
        case weights::DenseFormat::iq1_m:
        case weights::DenseFormat::iq2_xxs:
        case weights::DenseFormat::iq2_xs:
        case weights::DenseFormat::iq2_s:
        case weights::DenseFormat::iq3_xxs:
        case weights::DenseFormat::iq3_s:
            return (w.cols % 256) == 0;
        case weights::DenseFormat::int4:
            return w.layout == weights::DenseLayout::row_major && w.group_elems == 128 &&
                   w.scales != nullptr && (w.cols % 128) == 0;
        case weights::DenseFormat::exl3:
            return w.strip_map == nullptr && (w.rows % 128) == 0 && (w.cols % 128) == 0 &&
                   (w.exl3_bits == 2 || w.exl3_bits == 3 || w.exl3_bits == 4 || w.exl3_bits == 6 ||
                    w.exl3_bits == 8) &&
                   w.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        default:
            return false;
    }
}

LinearPath pick_linear_path(const weights::Dense& w, int step, const gpu::Facts& facts,
                            const gpu::Paths& paths, bool x_aligned16,
                            const QuantAct* prefill_act) noexcept {
    if (prefill_act != nullptr && prefill_act->kind == QuantActKind::int8 && facts.cc_major >= 8 &&
        w.format == weights::DenseFormat::int8 && w.layout == weights::DenseLayout::row_major &&
        w.row_map == nullptr && w.scales != nullptr && w.zeros == nullptr && w.group_elems == 0 &&
        (w.cols % 32) == 0 &&
        (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u)) {
        return LinearPath::w8a8;
    }
    if (x_aligned16 && kernels::dense::supports_bf16_row1_dot(w)) return LinearPath::bf16_row1;
    if (can_native_mxfp8_lt(w, step, facts)) return LinearPath::mxfp8_lt;
    if (kernels::dense::supports_block_gemm_120a(w, step, facts, paths)) {
        return LinearPath::block_gemm_120a;
    }
    if (kernels::dense::supports_mx_mma(w, step, facts, paths)) return LinearPath::mx_mma;
    if (kernels::dense::supports_fp8_a16(w, step)) return LinearPath::fp8_a16;
    if (kernels::dense::supports_gemv(w, step)) return LinearPath::gemv;
    if (can_native_fp8(w, step, facts)) return LinearPath::native_fp8;
    if (facts.cc_major >= 8 && kernels::dense::supports_native_wide_gemv(w, step)) {
        return LinearPath::native_wide;
    }
    if (!facts.has_fp8 && kernels::dense::supports_q8_tc_gemm(w, step, facts)) {
        return LinearPath::q8_tc;
    }
    if (can_prefill_fp8_dequant(w, step, facts)) return LinearPath::fp8_dequant;
    if (facts.cc_major >= 8 && step >= 128 && can_w8a8_linear(w)) return LinearPath::w8a8;
    if (facts.cc_major >= 8 && kernels::dense::supports_small_gemm_q8(w, step)) {
        return LinearPath::small_gemm_q8;
    }
    return LinearPath::bf16_dequant;
}

bool is_unexpected_dequant_fallback(const weights::Dense& w, int step,
                                    const gpu::Facts& facts) noexcept {
    if (w.format == weights::DenseFormat::bf16) return false;
    const bool is_block_scaled_fmt =
        w.format == weights::DenseFormat::nvfp4 || w.format == weights::DenseFormat::mxfp8 ||
        w.format == weights::DenseFormat::mxfp8_block32 ||
        w.format == weights::DenseFormat::fp8_block;
    return step <= kernels::dense::k_max_decode_m ||
           (facts.has_block_scaled_mma && is_block_scaled_fmt) || w.row_map != nullptr;
}

void run_gemv_chunk(const Linear& lin, Ctx& c, Tensor<const __nv_bfloat16> in, int n,
                    detail::OutKind out_kind, Tensor<__nv_bfloat16> slice_dst,
                    Tensor<float> y_f32, Workspace exl3_ws, Tensor<__nv_bfloat16> y_tmp,
                    const gpu::Facts& facts, const gpu::Paths& paths) {
    const int in_cols = lin.in_features();
    const int out_cols = lin.out_features();
    if (out_kind == detail::OutKind::write_y) {
        if (lin.w.format == weights::DenseFormat::exl3) {
            kernels::dense::exl3_gemv(in.data, n, lin.w, nullptr, slice_dst.data, exl3_ws.data,
                                      exl3_ws.bytes, facts.sms, c.stream);
        } else {
            kernels::dense::gemv_bf16(in.data, n, in_cols, lin.w, slice_dst.data, facts, paths,
                                      c.stream);
        }
        if (lin.has_bias()) kernels::norm::add_bias(slice_dst.data, lin.bias, n, out_cols, c.stream);
        return;
    }
    if (lin.w.format == weights::DenseFormat::exl3) {
        kernels::dense::exl3_gemv(in.data, n, lin.w, y_f32.data, nullptr, exl3_ws.data,
                                  exl3_ws.bytes, facts.sms, c.stream);
    } else {
        kernels::dense::gemv(in.data, n, in_cols, lin.w, y_f32.data, facts, paths, c.stream);
    }
    if (lin.has_bias()) {
        kernels::norm::f32_to_bf16(y_f32.data, y_tmp.data, y_f32.numel(), c.stream);
        kernels::norm::add_bias(y_tmp.data, lin.bias, n, out_cols, c.stream);
        add_inplace(c, slice_dst, y_tmp);
    } else {
        kernels::norm::add_f32_to_bf16(slice_dst.data, y_f32.data, y_f32.numel(), c.stream);
    }
}

void run_linear(const Linear& lin, Ctx& c, detail::NormSpec norm, Tensor<const __nv_bfloat16> x,
                detail::OutKind out_kind, Tensor<__nv_bfloat16> dst_buf,
                const QuantAct* prefill_act) {
    SEPPIA_CHECK(!norm.active() || prefill_act == nullptr,
                 "nn::Linear: prefill_act cannot be combined with fused RmsNorm");
    const int rows = x.rows;
    const int in_cols = lin.in_features();
    const int out_cols = lin.out_features();
    if (x.cols != in_cols) throw std::invalid_argument("Linear: input cols mismatch");
    if (dst_buf.rows != rows || dst_buf.cols != out_cols) {
        throw std::invalid_argument(out_kind == detail::OutKind::write_y
                                        ? "Linear::forward: output shape mismatch"
                                        : "Linear::add_to: hidden shape mismatch");
    }
    if (rows <= 0 || in_cols <= 0 || out_cols <= 0) return;

    const bool has_prefill_act = (prefill_act != nullptr && prefill_act->valid());
    if (has_prefill_act) {
        SEPPIA_CHECK(prefill_act->rows == rows && prefill_act->cols == in_cols,
                     "nn::Linear: prefill_act shape mismatch");
        if (!c.is_measuring()) {
            SEPPIA_CHECK(prefill_act->data != nullptr, "nn::Linear: null prefill_act data");
        }
    }

    const gpu::Facts& facts = detail::resolve_facts(lin.facts);
    const gpu::Paths& paths = detail::resolve_paths(lin.paths);
    const int step = has_prefill_act ? rows : detail::effective_chunk(rows, lin.chunk_rows);
    const bool x_aligned16 =
        c.is_measuring() || norm.active() || (reinterpret_cast<std::uintptr_t>(x.data) & 15u) == 0u;
    const LinearPath path =
        pick_linear_path(lin.w, step, facts, paths, x_aligned16, has_prefill_act ? prefill_act : nullptr);

    const bool use_bf16_row1 = (path == LinearPath::bf16_row1);
    const bool use_mxfp8_lt = (path == LinearPath::mxfp8_lt);
    const bool use_block_120a = (path == LinearPath::block_gemm_120a);
    const bool use_mx_mma = (path == LinearPath::mx_mma);
    const bool use_fp8_a16 = (path == LinearPath::fp8_a16);
    const bool use_gemv = (path == LinearPath::gemv);
    const bool use_native_fp8 = (path == LinearPath::native_fp8);
    const bool use_native_wide = (path == LinearPath::native_wide);
    const bool use_q8_tc = (path == LinearPath::q8_tc);
    const bool use_fp8_dequant = (path == LinearPath::fp8_dequant);
    const bool use_fp8 = use_native_fp8 || use_fp8_dequant;
    const bool use_w8a8 = (path == LinearPath::w8a8);
    const bool use_small_q8 = (path == LinearPath::small_gemm_q8);
    const bool use_bf16 = (path == LinearPath::bf16_dequant);

    const bool reuse_mxfp8 = has_prefill_act && prefill_act->kind == QuantActKind::mxfp8;
    const bool reuse_fp8 = has_prefill_act && prefill_act->kind == QuantActKind::fp8;
    const bool reuse_int8 = has_prefill_act && prefill_act->kind == QuantActKind::int8;
    const bool reuse_q8_tc = has_prefill_act && prefill_act->kind == QuantActKind::q8_tc;
    const bool small_needs_sum = use_small_q8 && kernels::dense::q8_1_needs_sum(lin.w.format);
    const bool reuse_small_q8 = has_prefill_act && prefill_act->kind == QuantActKind::q8_small &&
                                (!small_needs_sum || prefill_act->has_sum);
    const bool uses_prequant = (use_mxfp8_lt && reuse_mxfp8) || (use_fp8 && reuse_fp8) ||
                               (use_w8a8 && reuse_int8) || (use_q8_tc && reuse_q8_tc) ||
                               (use_small_q8 && reuse_small_q8);
    if (has_prefill_act && !uses_prequant) {
        SEPPIA_CHECK(prefill_act->source_valid, "nn::Linear: fallback requires valid BF16 source");
    }

    const bool w_native_i8 = use_w8a8 && (lin.w.format == weights::DenseFormat::int8);
    const bool unpack_native_i8 = w_native_i8 && step >= 1024;
    const int fp8_n_pad = use_fp8 ? math::align_up(out_cols, 16) : out_cols;
    const bool pad_fp8_n = use_fp8 && (fp8_n_pad != out_cols);
    const bool zero_copy_fp8_w = use_native_fp8 && !pad_fp8_n;
    const bool need_dequant =
        use_bf16 && (lin.w.format != weights::DenseFormat::bf16 || lin.w.row_map != nullptr);
    const bool pad_bf16_n =
        use_bf16 && (out_cols % 8) != 0 && step >= 16 && out_cols <= 1024 && in_cols >= 256 &&
        (in_cols % 16) == 0 &&
        (need_dequant ||
         (lin.w.format == weights::DenseFormat::bf16 &&
          lin.w.layout == weights::DenseLayout::row_major && lin.w.row_map == nullptr));
    const int bf16_n_pad = pad_bf16_n ? math::align_up(out_cols, 8) : out_cols;
    const bool need_y_tmp = out_kind == detail::OutKind::add_h && (!use_gemv || lin.has_bias());
    const bool need_y_f32 = use_gemv && (out_kind != detail::OutKind::write_y);

    if (!c.is_measuring() && use_bf16 && is_unexpected_dequant_fallback(lin.w, step, facts)) {
        perf::state().note("dense_dequant_fallback",
                           "nn::Linear accelerated format fell back to bf16 dequant");
    }

    auto require_bf16_source = [&]() {
        SEPPIA_CHECK(x.data != nullptr && (prefill_act == nullptr || prefill_act->source_valid),
                     "nn::Linear: fallback requires valid BF16 source");
    };

    auto outer = c.scope();
    auto w_bf16_buf = (need_dequant || pad_bf16_n) ? c.alloc<__nv_bfloat16>(bf16_n_pad, in_cols)
                                                   : Tensor<__nv_bfloat16>{};
    auto w_i8_buf = (use_w8a8 && (!w_native_i8 || unpack_native_i8))
                        ? c.alloc<int8_t>(out_cols, in_cols)
                        : Tensor<int8_t>{};
    auto w_i8_scales = (use_w8a8 && !w_native_i8) ? c.alloc<float>(out_cols, 1) : Tensor<float>{};
    auto w_fp8_buf =
        (use_fp8 && !zero_copy_fp8_w) ? c.alloc<uint8_t>(fp8_n_pad, in_cols) : Tensor<uint8_t>{};
    auto w_fp8_scales_buf =
        (use_fp8_dequant || pad_fp8_n) ? c.alloc<float>(fp8_n_pad, 1) : Tensor<float>{};
    auto blas_ws = (use_mxfp8_lt || use_fp8 || use_bf16) ? c.alloc_ws(lin.blas_workspace_bytes)
                                                         : Workspace{};

    const void* w_bf16 = lin.w.data;
    const void* w_fp8_ptr = zero_copy_fp8_w ? lin.w.data : w_fp8_buf.data;
    const float* w_fp8_scales =
        (use_native_fp8 && !pad_fp8_n) ? static_cast<const float*>(lin.w.scales)
                                       : w_fp8_scales_buf.data;
    const void* w_i8_ptr = (w_native_i8 && !unpack_native_i8) ? lin.w.data : w_i8_buf.data;
    const float* w_i8_scales_ptr =
        w_native_i8 ? static_cast<const float*>(lin.w.scales) : w_i8_scales.data;

    if (use_w8a8 && !w_native_i8) {
        if (lin.w.format == weights::DenseFormat::exl3) {
            auto dq_sc = c.scope();
            auto stage = c.alloc_ws(kernels::dense::exl3_dequant_fp8_stage_bytes(lin.w));
            if (!c.is_measuring()) {
                kernels::dense::exl3_dequant_int8_rows(lin.w, w_i8_buf.data, w_i8_scales.data,
                                                       stage.data, stage.bytes, c.stream);
            }
        } else if (!c.is_measuring()) {
            kernels::dense::dequant_int8_rows(lin.w, w_i8_buf.data, w_i8_scales.data, c.stream);
        }
    } else if (unpack_native_i8 && !c.is_measuring()) {
        kernels::dense::unpack_int8_rows(lin.w, w_i8_buf.data, out_cols, c.stream);
    }

    if (use_fp8_dequant && lin.w.format == weights::DenseFormat::exl3) {
        auto dq_sc = c.scope();
        auto stage = c.alloc_ws(kernels::dense::exl3_dequant_fp8_stage_bytes(lin.w));
        if (!c.is_measuring()) {
            kernels::dense::exl3_dequant_fp8_rows(lin.w, w_fp8_buf.data, w_fp8_scales_buf.data,
                                                  stage.data, stage.bytes, c.stream);
        }
    }

    if (!c.is_measuring()) {
        if (need_dequant || pad_bf16_n) {
            if (need_dequant) {
                kernels::dense::dequant_rows(lin.w, w_bf16_buf.data, c.stream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(
                    w_bf16_buf.data, lin.w.data,
                    static_cast<std::size_t>(out_cols) * in_cols * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            }
            if (pad_bf16_n) zero_pad_tail(w_bf16_buf.data, out_cols, bf16_n_pad, in_cols, c.stream);
            w_bf16 = w_bf16_buf.data;
        } else if (use_fp8 && !zero_copy_fp8_w) {
            if (use_native_fp8) {
                const std::size_t valid_bytes = static_cast<std::size_t>(out_cols) * in_cols;
                CUDA_CHECK(cudaMemcpyAsync(w_fp8_buf.data, lin.w.data, valid_bytes,
                                           cudaMemcpyDeviceToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(w_fp8_scales_buf.data, lin.w.scales,
                                           static_cast<std::size_t>(out_cols) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, c.stream));
            } else if (lin.w.format != weights::DenseFormat::exl3) {
                kernels::dense::dequant_fp8_rows(lin.w, w_fp8_buf.data, w_fp8_scales_buf.data,
                                                 c.stream);
            }
            zero_pad_tail(w_fp8_buf.data, out_cols, fp8_n_pad, in_cols, c.stream);
            zero_pad_tail(w_fp8_scales_buf.data, out_cols, fp8_n_pad, 1, c.stream);
        }
    }

    for (int r0 = 0; r0 < rows; r0 += step) {
        auto tmp = c.scope();
        const int n = std::min(step, rows - r0);
        auto norm_tmp = norm.active() ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
        auto y_f32 = need_y_f32 ? c.alloc<float>(n, out_cols) : Tensor<float>{};
        auto exl3_ws = (use_gemv && lin.w.format == weights::DenseFormat::exl3)
                           ? c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(n, lin.w, facts.sms))
                           : Workspace{};
        auto bg_ws = use_block_120a
                         ? c.alloc_ws(kernels::dense::block_gemm_120a_scratch_bytes(lin.w, n))
                         : Workspace{};
        const std::size_t mx_mma_ws_bytes =
            use_mx_mma ? kernels::dense::mx_mma_scratch_bytes(out_cols, in_cols, n, facts) : 0;
        auto mx_mma_ws = mx_mma_ws_bytes > 0 ? c.alloc_ws(mx_mma_ws_bytes) : Workspace{};
        const std::size_t fp8_a16_ws_bytes =
            use_fp8_a16 ? kernels::dense::fp8_a16_scratch_bytes(out_cols, in_cols, n, facts) : 0;
        auto fp8_a16_ws = fp8_a16_ws_bytes > 0 ? c.alloc_ws(fp8_a16_ws_bytes) : Workspace{};
        auto y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, out_cols) : Tensor<__nv_bfloat16>{};
        const bool run_mxfp8 = use_mxfp8_lt && n >= kernels::dense::k_mxfp8_lt_min_m;
        const bool run_fp8 = use_fp8 && n >= 16;
        const int m_pad = (run_mxfp8 || run_fp8) ? math::align_up(n, 16) : 0;
        const bool pad_y_fp8 = run_fp8 && (m_pad != n || pad_fp8_n);
        auto y_bf16_pad =
            pad_bf16_n ? c.alloc<__nv_bfloat16>(n, bf16_n_pad) : Tensor<__nv_bfloat16>{};

        if (c.is_measuring()) {
            if (use_q8_tc && !reuse_q8_tc) {
                auto q_sc = c.scope();
                (void)c.alloc<int8_t>(n, in_cols);
                (void)c.alloc<float>(n, in_cols / 32);
            }
            if (use_w8a8 && !reuse_int8) {
                auto i8_sc = c.scope();
                (void)c.alloc<int8_t>(n, in_cols);
                (void)c.alloc<float>(n, 1);
            }
            if (use_small_q8 && !reuse_small_q8) {
                auto sq_sc = c.scope();
                (void)c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(n, in_cols));
            }
            if (run_mxfp8) {
                auto mx_sc = c.scope();
                if (!reuse_mxfp8) {
                    (void)c.alloc<uint8_t>(m_pad, in_cols);
                    (void)c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, in_cols));
                }
                if (m_pad != n) (void)c.alloc<__nv_bfloat16>(m_pad, out_cols);
            }
            if (run_fp8) {
                auto fp8_sc = c.scope();
                if (!reuse_fp8) {
                    (void)c.alloc<uint8_t>(m_pad, in_cols);
                    (void)c.alloc<float>(m_pad, 1);
                }
                if (pad_y_fp8) (void)c.alloc<__nv_bfloat16>(m_pad, fp8_n_pad);
            }
            if ((use_fp8 || use_mxfp8_lt) && (prefill_act == nullptr || prefill_act->source_valid)) {
                auto fb_sc = c.scope();
                (void)c.alloc<__nv_bfloat16>(out_cols, in_cols);
            }
            continue;
        }

        Tensor<const __nv_bfloat16> in = (x.data != nullptr) ? x.slice(r0, n) : Tensor<const __nv_bfloat16>{};
        if (norm.active()) {
            norm.apply(c, in, norm_tmp);
            in = norm_tmp;
        }
        auto slice_dst = dst_buf.slice(r0, n);
        if (use_gemv) {
            require_bf16_source();
            run_gemv_chunk(lin, c, in, n, out_kind, slice_dst, y_f32, exl3_ws, y_tmp, facts, paths);
            continue;
        }

        Tensor<__nv_bfloat16> gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
        bool gemm_done = false;
        if (use_bf16_row1) {
            require_bf16_source();
            kernels::dense::bf16_row1_dot(in.data, n, lin.w, gemm_dst.data, c.stream);
            gemm_done = true;
        } else if (run_mxfp8) {
            auto mx_sc = c.scope();
            auto x_fp8 = reuse_mxfp8 ? Tensor<uint8_t>{} : c.alloc<uint8_t>(m_pad, in_cols);
            auto x_sc_ws = reuse_mxfp8
                               ? Workspace{}
                               : c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, in_cols));
            auto y_mx_pad = (m_pad != n) ? c.alloc<__nv_bfloat16>(m_pad, out_cols)
                                         : Tensor<__nv_bfloat16>{};
            const void* x_q_ptr = reuse_mxfp8 ? prefill_act->data : x_fp8.data;
            const void* x_s_ptr = reuse_mxfp8 ? prefill_act->scales : x_sc_ws.data;
            if (!reuse_mxfp8) {
                require_bf16_source();
                kernels::dense::quantize_mxfp8_rows(in.data, n, m_pad, in_cols, x_fp8.data, nullptr,
                                                    static_cast<uint8_t*>(x_sc_ws.data), c.stream);
            }
            Tensor<__nv_bfloat16> mx_dst = (m_pad != n) ? y_mx_pad : gemm_dst;
            if (kernels::blas::mxfp8_gemm(x_q_ptr, x_s_ptr, in_cols, lin.w.data,
                                          lin.w.swizzled_scales, in_cols, mx_dst.data, out_cols,
                                          m_pad, out_cols, in_cols, blas_ws.data, blas_ws.bytes,
                                          c.stream)) {
                if (m_pad != n) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        gemm_dst.data, mx_dst.data,
                        static_cast<std::size_t>(n) * out_cols * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, c.stream));
                }
                gemm_done = true;
            } else {
                require_bf16_source();
                perf::state().note("mxfp8_gemm_fallback",
                                   "nn::Linear mxfp8_gemm unsupported; using bf16");
            }
        } else if (use_block_120a) {
            require_bf16_source();
            kernels::dense::block_gemm_120a(in.data, n, lin.w, gemm_dst.data, bg_ws.data,
                                            bg_ws.bytes, facts, paths, c.stream);
            gemm_done = true;
        } else if (use_mx_mma) {
            require_bf16_source();
            const kernels::dense::MxMmaWorkspace mws{mx_mma_ws.data, mx_mma_ws.bytes};
            kernels::dense::mx_mma_bf16(in.data, n, lin.w, gemm_dst.data, facts, paths, c.stream,
                                        mws);
            gemm_done = true;
        } else if (use_fp8_a16) {
            require_bf16_source();
            const kernels::dense::Fp8A16Workspace fws{fp8_a16_ws.data, fp8_a16_ws.bytes};
            kernels::dense::fp8_a16_bf16(in.data, n, lin.w, gemm_dst.data, out_cols, fws, facts,
                                         paths, c.stream);
            gemm_done = true;
        } else if (use_native_wide) {
            require_bf16_source();
            kernels::dense::gemv_bf16_wide(in.data, n, in_cols, lin.w, gemm_dst.data, facts, paths,
                                           c.stream);
            gemm_done = true;
        } else if (use_q8_tc) {
            auto q_sc = c.scope();
            auto x_i8 = reuse_q8_tc ? Tensor<int8_t>{} : c.alloc<int8_t>(n, in_cols);
            auto x_d = reuse_q8_tc ? Tensor<float>{} : c.alloc<float>(n, in_cols / 32);
            const void* x_q_ptr = reuse_q8_tc ? prefill_act->data : x_i8.data;
            const float* x_d_ptr =
                reuse_q8_tc ? static_cast<const float*>(prefill_act->scales) : x_d.data;
            if (!reuse_q8_tc) {
                require_bf16_source();
                kernels::dense::quantize_act_q8_tc(in.data, n, in_cols, x_i8.data, x_d.data,
                                                   c.stream);
            }
            kernels::dense::q8_tc_gemm(
                kernels::dense::Q8TcGemm{
                    .x_i8 = x_q_ptr,
                    .x_d = x_d_ptr,
                    .w = &lin.w,
                    .y_bf16 = gemm_dst.data,
                    .ldy = out_cols,
                    .m = n,
                },
                facts, c.stream);
            gemm_done = true;
        } else if (use_w8a8) {
            auto i8_sc = c.scope();
            auto x_i8 = reuse_int8 ? Tensor<int8_t>{} : c.alloc<int8_t>(n, in_cols);
            auto x_scales = reuse_int8 ? Tensor<float>{} : c.alloc<float>(n, 1);
            const void* x_q_ptr = reuse_int8 ? prefill_act->data : x_i8.data;
            const float* x_s_ptr =
                reuse_int8 ? static_cast<const float*>(prefill_act->scales) : x_scales.data;
            if (!reuse_int8) {
                require_bf16_source();
                kernels::dense::quantize_act_int8(in.data, 1, n, n, in_cols, x_i8.data,
                                                  x_scales.data, c.stream);
            }
            kernels::dense::w8a8_gemm(
                kernels::dense::W8A8Gemm{
                    .x_i8 = x_q_ptr,
                    .ldx = in_cols,
                    .w_i8 = w_i8_ptr,
                    .ldw = in_cols,
                    .x_scales = x_s_ptr,
                    .w_scales = w_i8_scales_ptr,
                    .y_bf16 = gemm_dst.data,
                    .ldy = out_cols,
                    .m = n,
                    .n = out_cols,
                    .k = in_cols,
                    .w_sign_mag = w_native_i8 && !unpack_native_i8,
                },
                facts, c.stream);
            gemm_done = true;
        } else if (run_fp8) {
            auto fp8_sc = c.scope();
            auto x_fp8 = reuse_fp8 ? Tensor<uint8_t>{} : c.alloc<uint8_t>(m_pad, in_cols);
            auto x_scales = reuse_fp8 ? Tensor<float>{} : c.alloc<float>(m_pad, 1);
            auto y_fp8_pad =
                pad_y_fp8 ? c.alloc<__nv_bfloat16>(m_pad, fp8_n_pad) : Tensor<__nv_bfloat16>{};
            const void* x_q_ptr = reuse_fp8 ? prefill_act->data : x_fp8.data;
            const float* x_s_ptr =
                reuse_fp8 ? static_cast<const float*>(prefill_act->scales) : x_scales.data;
            if (!reuse_fp8) {
                require_bf16_source();
                kernels::dense::quantize_act_fp8(in.data, n, in_cols, x_fp8.data, x_scales.data,
                                                 c.stream);
                zero_pad_tail(x_fp8.data, n, m_pad, in_cols, c.stream);
            }
            Tensor<__nv_bfloat16> fp8_dst = pad_y_fp8 ? y_fp8_pad : gemm_dst;
            if (kernels::blas::fp8_gemm(x_q_ptr, in_cols, w_fp8_ptr, in_cols, fp8_dst.data,
                                        fp8_n_pad, false, m_pad, fp8_n_pad, in_cols, false,
                                        blas_ws.data, blas_ws.bytes, c.stream, paths.prefill_gemm,
                                        facts.sms)) {
                if (!pad_y_fp8 && (out_cols % 8) == 0) {
                    kernels::dense::scale_bf16_rows_cols(gemm_dst.data, out_cols, x_s_ptr,
                                                         w_fp8_scales, n, out_cols, c.stream);
                } else {
                    kernels::dense::scale_bf16_unpad(fp8_dst.data, fp8_n_pad, gemm_dst.data,
                                                     out_cols, x_s_ptr, w_fp8_scales, n, out_cols,
                                                     c.stream);
                }
                gemm_done = true;
            } else {
                require_bf16_source();
                perf::state().note("fp8_gemm_fallback", "nn::Linear fp8_gemm unsupported; using bf16");
            }
        } else if (use_small_q8) {
            auto sq_sc = c.scope();
            auto qws = reuse_small_q8
                           ? Workspace{}
                           : c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(n, in_cols));
            if (!reuse_small_q8) require_bf16_source();
            kernels::dense::small_gemm_bf16(
                in.data, n, in_cols, lin.w, gemm_dst.data,
                reuse_small_q8 ? const_cast<void*>(prefill_act->data) : qws.data,
                reuse_small_q8 ? prefill_act->ws_bytes : qws.bytes, reuse_small_q8, facts, paths,
                c.stream);
            gemm_done = true;
        }
        if (!gemm_done) {
            require_bf16_source();
            auto fb_sc = c.scope();
            const void* w_ptr = w_bf16;
            if (use_fp8 || use_mxfp8_lt) {
                auto w_tmp = c.alloc<__nv_bfloat16>(out_cols, in_cols);
                kernels::dense::dequant_rows(lin.w, w_tmp.data, c.stream);
                w_ptr = w_tmp.data;
            }
            Tensor<__nv_bfloat16> out_mat = pad_bf16_n ? y_bf16_pad : gemm_dst;
            const int n_gemm = pad_bf16_n ? bf16_n_pad : out_cols;
            kernels::blas::bf16_gemm(in.data, in_cols, w_ptr, in_cols, out_mat.data, n_gemm, false,
                                     n, n_gemm, in_cols, blas_ws.data, blas_ws.bytes, c.stream,
                                     paths.prefill_gemm, facts.sms);
            if (pad_bf16_n) {
                copy_unpad_bf16(gemm_dst.data, y_bf16_pad.data, n, out_cols, bf16_n_pad, c.stream);
            }
        }
        if (lin.has_bias()) kernels::norm::add_bias(gemm_dst.data, lin.bias, n, out_cols, c.stream);
        if (out_kind == detail::OutKind::add_h) add_inplace(c, slice_dst, y_tmp);
    }
}

}  // namespace

QuantAct prepare_quant_act(Ctx& c, Tensor<const __nv_bfloat16> x,
                           std::span<const weights::Dense* const> ws, const gpu::Facts& facts,
                           const gpu::Paths& paths) {
    if (x.rows <= kernels::dense::k_max_decode_m || x.cols < 256 || (x.cols % 16) != 0) return {};
    int mx_n = 0;
    int q8tc_n = 0;
    int fp8_n = 0;
    int i8_n = 0;
    int small_n = 0;
    bool small_sum = false;
    const bool allow_small =
        facts.cc_major >= 8 && x.rows <= kernels::dense::k_small_gemm_max_m && (x.cols & 255) == 0;

    for (const weights::Dense* w : ws) {
        if (w == nullptr || w->data == nullptr) continue;
        if (can_native_mxfp8_lt(*w, x.rows, facts)) {
            ++mx_n;
        } else if (kernels::dense::supports_block_gemm_120a(*w, x.rows, facts, paths) ||
                   kernels::dense::supports_mx_mma(*w, x.rows, facts, paths) ||
                   kernels::dense::supports_fp8_a16(*w, x.rows) ||
                   kernels::dense::supports_gemv(*w, x.rows)) {
            continue;
        } else if (!facts.has_fp8 && kernels::dense::supports_q8_tc_gemm(*w, x.rows, facts)) {
            ++q8tc_n;
        } else if (facts.has_fp8 &&
                   (can_native_fp8(*w, x.rows, facts) ||
                    can_prefill_fp8_dequant(*w, x.rows, facts))) {
            ++fp8_n;
        } else if (facts.cc_major >= 8 && x.rows >= 128 && (x.cols % 32) == 0 &&
                   can_w8a8_linear(*w)) {
            ++i8_n;
        } else if (allow_small && kernels::dense::supports_small_gemm_q8(*w, x.rows)) {
            ++small_n;
            small_sum = small_sum || kernels::dense::q8_1_needs_sum(w->format);
        }
    }

    if (mx_n >= 2) {
        const int m_pad = math::align_up(x.rows, 16);
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_sc_ws = c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, x.cols));
        if (!c.is_measuring()) {
            kernels::dense::quantize_mxfp8_rows(x.data, x.rows, m_pad, x.cols, x_fp8.data, nullptr,
                                                static_cast<uint8_t*>(x_sc_ws.data), c.stream);
        }
        return QuantAct{QuantActKind::mxfp8, x_fp8.data, x_sc_ws.data, 0, x.rows, x.cols, false,
                        true};
    }
    if (q8tc_n >= 2) {
        auto x_i8 = c.alloc<int8_t>(x.rows, x.cols);
        auto x_d = c.alloc<float>(x.rows, x.cols / 32);
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_q8_tc(x.data, x.rows, x.cols, x_i8.data, x_d.data,
                                               c.stream);
        }
        return QuantAct{QuantActKind::q8_tc, x_i8.data, x_d.data, 0, x.rows, x.cols, false, true};
    }
    if (fp8_n >= 2) {
        const int m_pad = math::align_up(x.rows, 16);
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_scales = c.alloc<float>(m_pad, 1);
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, x.cols, x_fp8.data, x_scales.data,
                                             c.stream);
            zero_pad_tail(x_fp8.data, x.rows, m_pad, x.cols, c.stream);
        }
        return QuantAct{QuantActKind::fp8, x_fp8.data, x_scales.data, 0, x.rows, x.cols, false,
                        true};
    }
    if (i8_n >= 2) {
        auto x_i8 = c.alloc<int8_t>(x.rows, x.cols);
        auto x_scales = c.alloc<float>(x.rows, 1);
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, x.cols, x_i8.data,
                                              x_scales.data, c.stream);
        }
        return QuantAct{QuantActKind::int8, x_i8.data, x_scales.data, 0, x.rows, x.cols, false,
                        true};
    }
    if (allow_small && small_n >= 2) {
        auto qws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(x.rows, x.cols));
        if (!c.is_measuring()) {
            kernels::dense::prepare_small_gemm_q8(x.data, x.rows, x.cols, small_sum, qws.data,
                                                  qws.bytes, c.stream);
        }
        return QuantAct{QuantActKind::q8_small, qws.data, nullptr, qws.bytes, x.rows, x.cols,
                        small_sum, true};
    }
    return {};
}

void Linear::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
                     const QuantAct* prefill_act) const {
    run_linear(*this, c, {}, x, detail::OutKind::write_y, y, prefill_act);
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                     Tensor<__nv_bfloat16> y) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y, nullptr);
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                     Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y, nullptr);
}

void Linear::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h,
                    const QuantAct* prefill_act) const {
    run_linear(*this, c, {}, x, detail::OutKind::add_h, h, prefill_act);
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                    Tensor<__nv_bfloat16> h) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::add_h, h, nullptr);
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                    Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::add_h, h, nullptr);
}

}  // namespace seppia::nn
