#include "nn/mlp.h"

#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {
namespace {

void run_activation_inplace(Activation act, float act_clamp, Tensor<__nv_bfloat16> buf,
                            cudaStream_t stream) {
    if (act == Activation::gelu_tanh) kernels::norm::gelu_tanh(buf.data, buf.numel(), stream);
    else if (act == Activation::gelu_exact) kernels::norm::gelu_exact(buf.data, buf.numel(), stream);
    else if (act == Activation::silu) kernels::norm::silu(buf.data, buf.numel(), stream);
    else if (act == Activation::squared_relu_tanh) {
        kernels::norm::squared_relu_tanh(buf.data, buf.numel(), act_clamp, stream);
    }
}

void run_mlp(const Mlp& mlp, Ctx& c, detail::NormSpec norm, Tensor<const __nv_bfloat16> x,
             detail::OutKind out_kind, Tensor<__nv_bfloat16> dst_buf) {
    const int rows = x.rows;
    const int in_cols = mlp.in_features();
    const int hidden = mlp.hidden_features();
    const int out_cols = mlp.out_features();
    const bool split = mlp.is_split_gate();

    if (x.cols != in_cols) throw std::invalid_argument("Mlp: input cols mismatch");
    if (split) {
        if (mlp.act != Activation::swiglu) {
            throw std::invalid_argument("Mlp: split gate/up requires Activation::swiglu");
        }
        if (mlp.fc1.out_features() != hidden || mlp.up.out_features() != hidden ||
            mlp.up.in_features() != in_cols) {
            throw std::invalid_argument("Mlp: split gate/up shape mismatch");
        }
    } else {
        const int want_fc1_out = (mlp.act == Activation::swiglu) ? (2 * hidden) : hidden;
        if (mlp.fc1.out_features() != want_fc1_out) {
            throw std::invalid_argument("Mlp: fc1/fc2 hidden width mismatch");
        }
    }
    if (dst_buf.rows != rows || dst_buf.cols != out_cols) {
        throw std::invalid_argument(out_kind == detail::OutKind::write_y
                                        ? "Mlp::forward: output shape mismatch"
                                        : "Mlp::add_to: hidden shape mismatch");
    }
    if (rows <= 0 || in_cols <= 0 || hidden <= 0 || out_cols <= 0) return;

    const int step = detail::effective_chunk(rows, mlp.chunk_rows);

    for (int r0 = 0; r0 < rows; r0 += step) {
        auto tmp = c.scope();
        const int n = std::min(step, rows - r0);

        Tensor<const __nv_bfloat16> in = x.slice(r0, n);
        if (norm.active()) {
            auto norm_tmp = c.alloc<__nv_bfloat16>(n, in_cols);
            norm.apply(c, in, norm_tmp);
            in = norm_tmp;
        }

        Tensor<__nv_bfloat16> act_in{};
        if (split) {
            const gpu::Facts& facts = detail::resolve_facts(mlp.fc1.facts);
            const gpu::Paths& paths = detail::resolve_paths(mlp.fc1.paths);
            if (!mlp.fc1.has_bias() && !mlp.up.has_bias() &&
                !kernels::dense::supports_block_gemm_120a(mlp.fc1.w, n, facts, paths) &&
                kernels::dense::supports_mx_mma_pair(mlp.fc1.w, mlp.up.w, n, facts, paths)) {
                auto act_buf = c.alloc<__nv_bfloat16>(n, hidden);
                auto mx_sc = c.scope();
                const std::size_t mx_ws_bytes =
                    kernels::dense::mx_mma_scratch_bytes(hidden, in_cols, n, facts, true);
                auto mx_ws = mx_ws_bytes > 0 ? c.alloc_ws(mx_ws_bytes) : Workspace{};
                if (!c.is_measuring()) {
                    const kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
                    kernels::dense::mx_mma_gate_up_bf16(in.data, n, mlp.fc1.w, mlp.up.w,
                                                        act_buf.data, facts, paths, c.stream, mws);
                }
                act_in = act_buf;
            } else {
                auto gate_buf = c.alloc<__nv_bfloat16>(n, hidden);
                {
                    auto up_scope = c.scope();
                    auto up_buf = c.alloc<__nv_bfloat16>(n, hidden);
                    mlp.fc1.forward(c, in, gate_buf);
                    mlp.up.forward(c, in, up_buf);
                    if (!c.is_measuring()) {
                        kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                                    gate_buf.numel(), c.stream);
                    }
                }
                act_in = gate_buf;
            }
        } else if (mlp.act == Activation::swiglu) {
            auto act_buf = c.alloc<__nv_bfloat16>(n, hidden);
            {
                auto fc1_scope = c.scope();
                auto fc1_out = c.alloc<__nv_bfloat16>(n, mlp.fc1.out_features());
                mlp.fc1.forward(c, in, fc1_out);
                if (!c.is_measuring()) {
                    kernels::norm::swiglu(fc1_out.data, act_buf.data, n, hidden, c.stream);
                }
            }
            act_in = act_buf;
        } else {
            auto fc1_out = c.alloc<__nv_bfloat16>(n, hidden);
            mlp.fc1.forward(c, in, fc1_out);
            const bool fuse_sqrelu_q8 =
                mlp.act == Activation::squared_relu_tanh &&
                out_kind == detail::OutKind::write_y && !mlp.fc2.has_bias() &&
                n <= kernels::dense::k_max_decode_m && (hidden & 31) == 0 &&
                kernels::dense::can_prepare_q8_1(mlp.fc2.w, n);
            if (fuse_sqrelu_q8) {
                auto q8_sc = c.scope();
                const std::size_t q8_bytes = kernels::dense::q8_1_scratch_bytes(n, hidden);
                auto q8_ws = c.alloc_ws(q8_bytes);
                if (!c.is_measuring()) {
                    const kernels::dense::Q8Scratch q8 =
                        kernels::dense::bind_q8_1_scratch(q8_ws.data, q8_ws.bytes, n, hidden);
                    const bool needs_sum = kernels::dense::q8_1_needs_sum(mlp.fc2.w.format);
                    kernels::norm::squared_relu_tanh_to_q8_1(
                        fc1_out.data, n, hidden, mlp.act_clamp, q8.qs, q8.ds, needs_sum, c.stream);
                    const gpu::Facts& facts = detail::resolve_facts(mlp.fc2.facts);
                    const gpu::Paths& paths = detail::resolve_paths(mlp.fc2.paths);
                    kernels::dense::gemv_bf16_prepared(fc1_out.data, n, hidden, mlp.fc2.w,
                                                       dst_buf.slice(r0, n).data, q8, facts, paths,
                                                       c.stream);
                }
                continue;
            }
            if (!c.is_measuring()) run_activation_inplace(mlp.act, mlp.act_clamp, fc1_out, c.stream);
            act_in = fc1_out;
        }

        if (out_kind == detail::OutKind::write_y) mlp.fc2.forward(c, act_in, dst_buf.slice(r0, n));
        else mlp.fc2.add_to(c, act_in, dst_buf.slice(r0, n));
    }
}

}

void Mlp::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
    run_mlp(*this, c, {}, x, detail::OutKind::write_y, y);
}

void Mlp::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                  Tensor<__nv_bfloat16> y) const {
    run_mlp(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y);
}

void Mlp::forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<const __nv_bfloat16> x,
                  Tensor<__nv_bfloat16> y) const {
    run_mlp(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y);
}

void Mlp::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
    run_mlp(*this, c, {}, x, detail::OutKind::add_h, h);
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h) const {
    run_mlp(*this, c, detail::NormSpec::from(norm), Tensor<const __nv_bfloat16>(h),
            detail::OutKind::add_h, h);
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<__nv_bfloat16> h) const {
    run_mlp(*this, c, detail::NormSpec::from(norm), Tensor<const __nv_bfloat16>(h),
            detail::OutKind::add_h, h);
}

}
