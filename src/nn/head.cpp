#include "nn/head.h"

#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {

void LmHead::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> logits) const {
    if (x.rows != logits.rows || x.cols != in_features() || logits.cols != vocab_size()) {
        throw std::invalid_argument("LmHead::forward: shape mismatch");
    }
    if (x.empty() || vocab_size() <= 0) return;

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);

    if (w.format == weights::DenseFormat::exl3 && kernels::dense::exl3_supports_gemv(w, 1)) {
        auto tmp = c.scope();
        auto ws = c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(x.rows, w, f.sms));
        if (c.is_measuring()) return;
        kernels::dense::exl3_gemv(x.data, x.rows, w, logits.data, nullptr, ws.data, ws.bytes,
                                  f.sms, c.stream);
        return;
    }
    if (kernels::dense::supports_mxfp8_cublaslt_shape(w, x.rows, f) &&
        kernels::blas::supports_mxfp8_gemm()) {
        auto tmp = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        auto x_fp8 = c.alloc<uint8_t>(m_pad, in_features());
        auto x_sc_ws = c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, in_features()));
        auto y_bf16 = c.alloc<__nv_bfloat16>(m_pad, vocab_size());
        auto blas_ws = c.alloc_ws(blas_workspace_bytes);
        if (c.is_measuring()) return;
        kernels::dense::quantize_mxfp8_rows(x.data, x.rows, m_pad, in_features(), x_fp8.data,
                                            nullptr, static_cast<uint8_t*>(x_sc_ws.data), c.stream);
        if (kernels::blas::mxfp8_gemm(x_fp8.data, x_sc_ws.data, in_features(), w.data,
                                      w.swizzled_scales, in_features(), y_bf16.data, vocab_size(),
                                      m_pad, vocab_size(), in_features(), blas_ws.data,
                                      blas_ws.bytes, c.stream)) {
            kernels::norm::bf16_to_f32(y_bf16.data, logits.data, logits.numel(), c.stream);
            return;
        }
        perf::state().note("mxfp8_gemm_fallback", "nn::LmHead mxfp8_gemm unsupported; using bf16");
    }
    if (kernels::dense::supports_block_gemm_120a(w, x.rows, f, p)) {
        auto tmp = c.scope();
        auto y_bf16 = c.alloc<__nv_bfloat16>(x.rows, vocab_size());
        auto ws = c.alloc_ws(kernels::dense::block_gemm_120a_scratch_bytes(w, x.rows));
        if (c.is_measuring()) return;
        kernels::dense::block_gemm_120a(x.data, x.rows, w, y_bf16.data, ws.data, ws.bytes, f, p,
                                        c.stream);
        kernels::norm::bf16_to_f32(y_bf16.data, logits.data, logits.numel(), c.stream);
        return;
    }
    if (kernels::dense::supports_mx_mma(w, x.rows, f, p)) {
        auto tmp = c.scope();
        auto y_bf16 = c.alloc<__nv_bfloat16>(x.rows, vocab_size());
        const std::size_t mx_ws_bytes =
            kernels::dense::mx_mma_scratch_bytes(w.rows, w.cols, x.rows, f);
        auto mx_ws = mx_ws_bytes > 0 ? c.alloc_ws(mx_ws_bytes) : Workspace{};
        if (c.is_measuring()) return;
        const kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
        kernels::dense::mx_mma_bf16(x.data, x.rows, w, y_bf16.data, f, p, c.stream, mws);
        kernels::norm::bf16_to_f32(y_bf16.data, logits.data, logits.numel(), c.stream);
        return;
    }
    if (x.rows <= kernels::dense::k_max_decode_m && in_features() == kernels::dense::k_head_hidden &&
        kernels::dense::supports_gemv(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::head(x.data, x.rows, w, logits.data, f, p, c.stream);
        return;
    }
    if (kernels::dense::supports_fp8_a16(w, x.rows)) {
        auto tmp = c.scope();
        const std::size_t ws_bytes =
            kernels::dense::fp8_a16_scratch_bytes(w.rows, w.cols, x.rows, f);
        auto ws = ws_bytes > 0 ? c.alloc_ws(ws_bytes) : Workspace{};
        if (c.is_measuring()) return;
        const kernels::dense::Fp8A16Workspace fws{ws.data, ws.bytes};
        kernels::dense::fp8_a16_f32(x.data, x.rows, w, logits.data, logits.cols, false, 0.0f, fws,
                                    f, p, c.stream);
        return;
    }
    if (kernels::dense::supports_gemv(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv(x.data, x.rows, in_features(), w, logits.data, f, p, c.stream);
        return;
    }
    constexpr int k_head_strip_max_rows = 64;
    if (f.cc_major >= 8 && x.rows <= k_head_strip_max_rows &&
        kernels::dense::supports_small_gemm_q8(
            w, std::min(x.rows, kernels::dense::k_small_gemm_max_m))) {
        const int strip_rows = std::min(x.rows, kernels::dense::k_small_gemm_max_m);
        auto tmp = c.scope();
        auto y_bf16 = c.alloc<__nv_bfloat16>(strip_rows, vocab_size());
        auto qws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(strip_rows, in_features()));
        if (c.is_measuring()) return;
        const auto cols_u = static_cast<std::size_t>(in_features());
        const auto vocab_u = static_cast<std::size_t>(vocab_size());
        for (int off = 0; off < x.rows; off += strip_rows) {
            const int chunk = std::min(strip_rows, x.rows - off);
            kernels::dense::small_gemm_bf16(x.data + static_cast<std::size_t>(off) * cols_u, chunk,
                                            in_features(), w, y_bf16.data, qws.data, qws.bytes,
                                            false, f, p, c.stream);
            kernels::norm::bf16_to_f32(
                y_bf16.data, logits.data + static_cast<std::size_t>(off) * vocab_u,
                static_cast<std::size_t>(chunk) * vocab_u, c.stream);
        }
        return;
    }
    if (w.format != weights::DenseFormat::bf16 && x.rows <= k_head_strip_max_rows &&
        kernels::dense::supports_gemv(w, std::min(x.rows, kernels::dense::k_max_decode_m))) {
        if (c.is_measuring()) return;
        const auto cols_u = static_cast<std::size_t>(in_features());
        const auto vocab_u = static_cast<std::size_t>(vocab_size());
        for (int off = 0; off < x.rows; off += kernels::dense::k_max_decode_m) {
            const int chunk = std::min(kernels::dense::k_max_decode_m, x.rows - off);
            kernels::dense::gemv(x.data + static_cast<std::size_t>(off) * cols_u, chunk,
                                 in_features(), w,
                                 logits.data + static_cast<std::size_t>(off) * vocab_u, f, p,
                                 c.stream);
        }
        return;
    }

    auto tmp = c.scope();
    const bool need_dequant = (w.format != weights::DenseFormat::bf16 || w.row_map != nullptr);
    constexpr int k_nvfp4_strip_rows = 16384;
    const bool strip_nvfp4 = need_dequant && w.format == weights::DenseFormat::nvfp4 &&
                             w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
                             w.scales != nullptr && (w.cols % 16 == 0) &&
                             vocab_size() > k_nvfp4_strip_rows;
    const int dequant_rows_n = strip_nvfp4 ? k_nvfp4_strip_rows : vocab_size();
    auto w_dequant = need_dequant ? c.alloc<__nv_bfloat16>(dequant_rows_n, in_features())
                                  : Tensor<__nv_bfloat16>{};
    auto blas_ws = c.alloc_ws(blas_workspace_bytes);
    if (c.is_measuring()) return;

    if (strip_nvfp4) {
        perf::state().note("head_dequant_fallback", "nn::LmHead fell back to bf16 dequant");
        const auto data_row_bytes = static_cast<std::size_t>(w.cols >> 1);
        const auto scale_row_bytes = static_cast<std::size_t>(w.cols >> 4);
        for (int off = 0; off < vocab_size(); off += k_nvfp4_strip_rows) {
            const int chunk = std::min(k_nvfp4_strip_rows, vocab_size() - off);
            weights::Dense sub = w;
            sub.rows = chunk;
            sub.data =
                static_cast<const std::byte*>(w.data) + static_cast<std::size_t>(off) * data_row_bytes;
            sub.scales = static_cast<const std::byte*>(w.scales) +
                         static_cast<std::size_t>(off) * scale_row_bytes;
            kernels::dense::dequant_rows(sub, w_dequant.data, c.stream);
            kernels::blas::bf16_gemm(x.data, in_features(), w_dequant.data, in_features(),
                                     logits.data + off, vocab_size(), true, x.rows, chunk,
                                     in_features(), blas_ws.data, blas_ws.bytes, c.stream,
                                     p.prefill_gemm, f.sms);
        }
        return;
    }

    const void* w_bf16 = w.data;
    if (need_dequant) {
        perf::state().note("head_dequant_fallback", "nn::LmHead fell back to bf16 dequant");
        kernels::dense::dequant_rows(w, w_dequant.data, c.stream);
        w_bf16 = w_dequant.data;
    }
    kernels::blas::bf16_gemm(x.data, in_features(), w_bf16, in_features(), logits.data,
                             vocab_size(), true, x.rows, vocab_size(), in_features(), blas_ws.data,
                             blas_ws.bytes, c.stream, p.prefill_gemm, f.sms);
}

void Sampler::argmax(Ctx& c, Tensor<const float> logits, std::int32_t* out,
                     std::int64_t stride_elems, const kernels::head::Workspace& ws) const {
    if (logits.empty()) return;
    auto tmp = c.scope();
    auto hws = ws;
    if (!detail::bind_scratch(c, hws, kernels::head::workspace_bytes(logits.rows))) return;
    const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
    kernels::head::argmax(logits.data, logits.rows, logits.cols, stride, out, hws, c.stream);
}

void Sampler::sample(Ctx& c, Tensor<const float> logits, kernels::head::SamplerRng& rng,
                     std::int32_t* out, std::int64_t stride_elems,
                     const kernels::head::Workspace& ws) const {
    if (logits.empty()) return;
    auto tmp = c.scope();
    auto hws = ws;
    if (!detail::bind_scratch(c, hws, kernels::head::workspace_bytes(logits.rows))) return;
    const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
    kernels::head::sample(logits.data, logits.rows, logits.cols, stride, params, rng, out, hws,
                          c.stream);
}

void Sampler::verify(Ctx& c, Tensor<const float> target_logits, const draft::Proposal& proposal,
                     kernels::head::SamplerRng& rng, kernels::head::AcceptResult* out,
                     std::int64_t stride_elems, const kernels::head::VerifyScratch& verify_scratch,
                     const kernels::head::Workspace& ws) const {
    if (target_logits.empty()) return;
    auto tmp = c.scope();
    auto hws = ws;
    const bool live =
        detail::bind_scratch(c, hws, kernels::head::workspace_bytes(target_logits.rows));
    kernels::head::VerifyScratch vsc = verify_scratch;
    if (vsc.probs_f32 == nullptr && params.temperature > 0.0f) {
        auto probs_ws =
            c.alloc_ws(kernels::head::verify_probs_bytes(target_logits.rows, target_logits.cols));
        auto resid_ws = c.alloc_ws(kernels::head::verify_resid_bytes(target_logits.cols));
        vsc.probs_f32 = static_cast<float*>(probs_ws.data);
        vsc.resid_f32 = static_cast<float*>(resid_ws.data);
    }
    if (!live) return;
    const std::int64_t stride = stride_elems > 0 ? stride_elems : target_logits.cols;
    kernels::head::verify_accept(target_logits.data, target_logits.rows, target_logits.cols, stride,
                                 proposal, params, rng, vsc, out, hws, c.stream);
}

}
