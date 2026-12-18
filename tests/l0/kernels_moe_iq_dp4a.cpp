#include "l0_common.h"

#include "kernels/moe/moe.h"
#include "nn/moe.h"
#include "seppia/weights.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kmoe = seppia::kernels::moe;

double sqrelu_tanh_f64(double x, double clamp) noexcept {
    const double t = clamp > 0.0 ? clamp * std::tanh(x / clamp) : x;
    const double r = t > 0.0 ? t : 0.0;
    return r * r;
}

double rel_l2_err(const std::vector<float>& got, const std::vector<double>& ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::vector<uint8_t> make_iq_blocks(LockGen& gen, weights::ExpertFormat fmt, int rows, int cols) {
    const std::size_t blk_b = weights::expert_spec(fmt).block_bytes;
    const int nchunks = cols / 256;
    const std::size_t rb = static_cast<std::size_t>(nchunks) * blk_b;
    std::vector<uint8_t> out(static_cast<std::size_t>(rows) * rb, 0u);
    const uint16_t d_f16 = f32_to_f16(0.0625f);
    const uint16_t dmin_f16 = f32_to_f16(0.03125f);
    for (int r = 0; r < rows; ++r) {
        for (int ch = 0; ch < nchunks; ++ch) {
            uint8_t* p = out.data() + static_cast<std::size_t>(r) * rb +
                         static_cast<std::size_t>(ch) * blk_b;
            for (std::size_t i = 0; i < blk_b; ++i) {
                p[i] = static_cast<uint8_t>(gen.next() & 0xFFu);
            }
            if (fmt == weights::ExpertFormat::q2_k) {
                std::memcpy(p + 80, &d_f16, 2);
                std::memcpy(p + 82, &dmin_f16, 2);
            } else if (fmt == weights::ExpertFormat::iq1_m) {
                uint16_t s[4];
                for (int i = 0; i < 4; ++i) {
                    const uint16_t nib = static_cast<uint16_t>((d_f16 >> (4 * i)) & 0x000Fu);
                    s[i] = static_cast<uint16_t>((static_cast<uint16_t>(gen.next()) & 0x0FFFu) |
                                                 (nib << 12));
                }
                std::memcpy(p + 48, s, 8);
            } else {
                std::memcpy(p, &d_f16, 2);
            }
        }
    }
    return out;
}

std::vector<double> dequant_via_gpu_f64(const DeviceArray<uint8_t>& d_w, weights::ExpertFormat fmt,
                                        int experts, int rows, int cols, cudaStream_t stream) {
    std::vector<int32_t> eids(static_cast<std::size_t>(experts));
    for (int e = 0; e < experts; ++e) eids[static_cast<std::size_t>(e)] = e;
    DeviceArray<int32_t> d_eids(eids);
    DeviceArray<uint16_t> d_bf16(static_cast<std::size_t>(experts) * rows * cols);
    kmoe::dequant_experts(d_w.get(), nullptr, nullptr, d_eids.get(), experts, rows, cols, fmt,
                          d_bf16.get(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto h_bf16 = d_bf16.download();
    std::vector<double> out(h_bf16.size());
    for (std::size_t i = 0; i < h_bf16.size(); ++i) out[i] = static_cast<double>(bf16_to_f32(h_bf16[i]));
    return out;
}

void test_format(const GpuContext& ctx, weights::ExpertFormat fmt, weights::GateUpLayout layout,
                 kmoe::MoeAct act, float act_clamp) {
    LockGen gen(0x1C00D4A0ULL ^ static_cast<uint64_t>(fmt) * 997ULL);
    const int hidden = 512;
    const int inter = 256;
    const int experts = 8;
    const int top_k = 4;
    const int w13_r = kernels::w13_rows(layout, inter);

    const auto h_w13 = make_iq_blocks(gen, fmt, experts * w13_r, hidden);
    const auto h_w2 = make_iq_blocks(gen, fmt, experts * hidden, inter);
    DeviceArray<uint8_t> d_w13(h_w13);
    DeviceArray<uint8_t> d_w2(h_w2);

    const auto w13_ref =
        dequant_via_gpu_f64(d_w13, fmt, experts, w13_r, hidden, ctx.stream.get());
    const auto w2_ref =
        dequant_via_gpu_f64(d_w2, fmt, experts, hidden, inter, ctx.stream.get());

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = fmt;
    ex.w2_format = fmt;
    ex.gate_up = layout;

    kmoe::Shape shape{};
    shape.hidden = hidden;
    shape.inter = inter;
    shape.experts = experts;
    shape.top_k = top_k;
    shape.softcap_act = false;
    shape.act = act;
    shape.act_clamp = act_clamp;

    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);

    for (int m : {1, 4}) {
        const int nslots = m * top_k;
        auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.7f);
        if (m == 1) {
            for (int i = 0; i < 32; ++i) h_xf[i] = 0.0f;
        }
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
        std::vector<float> h_wts(static_cast<std::size_t>(nslots), 1.0f / static_cast<float>(top_k));
        for (int p = 0; p < nslots; ++p) h_idx[static_cast<std::size_t>(p)] = (p * 3) % experts;

        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<int32_t> d_idx(h_idx);
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<float> d_out(static_cast<std::size_t>(m) * hidden);
        d_out.poison_nan(ctx.stream.get());

        nn::MoE moe_layer{};
        moe_layer.shape = shape;
        moe_layer.experts = ex;
        moe_layer.facts = &ctx.facts;
        moe_layer.paths = &ctx.paths;

        nn::Ctx meas_ctx = nn::Ctx::measure();
        moe_layer.decode(
            meas_ctx,
            nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m,
                                            hidden},
            d_idx.get(), d_wts.get(), nullptr, nullptr, d_out.get(), nullptr, nullptr, {});
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(meas_ctx.peak_bytes, 256));
        d_ws.poison(0xA5, ctx.stream.get());
        nn::Ctx run_ctx = nn::Ctx::over(d_ws.get(), d_ws.bytes(), ctx.stream.get());
        moe_layer.decode(run_ctx,
                         nn::Tensor<const __nv_bfloat16>{
                             reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, hidden},
                         d_idx.get(), d_wts.get(), nullptr, nullptr, d_out.get(), nullptr, nullptr,
                         {});
        ctx.sync();
        const auto got_out = d_out.download();

        std::vector<double> ref_out(static_cast<std::size_t>(m) * hidden, 0.0);
        for (int t = 0; t < m; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int sl = t * top_k + k;
                const int e = h_idx[static_cast<std::size_t>(sl)];
                std::vector<double> act_v(inter, 0.0);
                for (int i = 0; i < inter; ++i) {
                    if (layout == weights::GateUpLayout::nongated) {
                        const std::size_t r = static_cast<std::size_t>(e) * inter + i;
                        double acc = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            acc += static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                                   w13_ref[r * hidden + h];
                        }
                        act_v[i] = static_cast<double>(bf16_to_f32(
                            f32_to_bf16(static_cast<float>(sqrelu_tanh_f64(acc, act_clamp)))));
                    } else {
                        const bool sp = (layout == weights::GateUpLayout::split);
                        const std::size_t rg =
                            static_cast<std::size_t>(e) * (2 * inter) + (sp ? i : (2 * i));
                        const std::size_t ru =
                            static_cast<std::size_t>(e) * (2 * inter) + (sp ? (inter + i) : (2 * i + 1));
                        double g = 0.0, u = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            const double xv =
                                static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                            g += xv * w13_ref[rg * hidden + h];
                            u += xv * w13_ref[ru * hidden + h];
                        }
                        act_v[i] = static_cast<double>(
                            bf16_to_f32(f32_to_bf16(static_cast<float>(silu_f64(g) * u))));
                    }
                }
                const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(sl)]);
                for (int h = 0; h < hidden; ++h) {
                    const std::size_t r = static_cast<std::size_t>(e) * hidden + h;
                    double acc = 0.0;
                    for (int i = 0; i < inter; ++i) acc += act_v[i] * w2_ref[r * inter + i];
                    ref_out[static_cast<std::size_t>(t) * hidden + h] += wt * acc;
                }
            }
        }
        SEPPIA_TEST_CHECK(rel_l2_err(got_out, ref_out) < 1.5e-2);
    }

    const int tokens = 36;
    const int nslots = tokens * top_k;
    const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 0.5f);
    std::vector<uint16_t> h_xb(h_xf.size());
    for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
    for (int p = 0; p < nslots; ++p) h_idx[static_cast<std::size_t>(p)] = (p * 5) % experts;

    DeviceArray<uint16_t> d_x(h_xb);
    DeviceArray<int32_t> d_idx(h_idx);
    DeviceArray<uint8_t> d_rws(kmoe::route_scratch_bytes(tokens, shape));
    kmoe::Workspace rws{d_rws.get(), d_rws.bytes(), nullptr, 0};
    const kmoe::RouteWork rw = kmoe::bind_route_work(rws, tokens, shape);
    kmoe::route(d_idx.get(), tokens, rw, ctx.stream.get());

    DeviceArray<uint16_t> d_act(static_cast<std::size_t>(nslots) * inter);
    DeviceArray<uint16_t> d_down(static_cast<std::size_t>(nslots) * hidden);
    kmoe::wgemm_gate_up(ex, d_x.get(), tokens, rw, d_act.get(), pol, ctx.stream.get());
    kmoe::wgemm_down(ex, d_act.get(), tokens, rw, d_down.get(), pol, ctx.stream.get());
    ctx.sync();

    const auto got_down_u16 = d_down.download();
    std::vector<float> got_down(got_down_u16.size());
    for (std::size_t i = 0; i < got_down_u16.size(); ++i) got_down[i] = bf16_to_f32(got_down_u16[i]);

    std::vector<double> ref_down(static_cast<std::size_t>(nslots) * hidden, 0.0);
    for (int p = 0; p < nslots; ++p) {
        const int t = p / top_k;
        const int e = h_idx[static_cast<std::size_t>(p)];
        std::vector<double> act_v(inter, 0.0);
        for (int i = 0; i < inter; ++i) {
            if (layout == weights::GateUpLayout::nongated) {
                const std::size_t r = static_cast<std::size_t>(e) * inter + i;
                double acc = 0.0;
                for (int h = 0; h < hidden; ++h) {
                    acc += static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                           w13_ref[r * hidden + h];
                }
                act_v[i] = static_cast<double>(bf16_to_f32(
                    f32_to_bf16(static_cast<float>(sqrelu_tanh_f64(acc, act_clamp)))));
            } else {
                const bool sp = (layout == weights::GateUpLayout::split);
                const std::size_t rg =
                    static_cast<std::size_t>(e) * (2 * inter) + (sp ? i : (2 * i));
                const std::size_t ru =
                    static_cast<std::size_t>(e) * (2 * inter) + (sp ? (inter + i) : (2 * i + 1));
                double g = 0.0, u = 0.0;
                for (int h = 0; h < hidden; ++h) {
                    const double xv =
                        static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                    g += xv * w13_ref[rg * hidden + h];
                    u += xv * w13_ref[ru * hidden + h];
                }
                act_v[i] = static_cast<double>(
                    bf16_to_f32(f32_to_bf16(static_cast<float>(silu_f64(g) * u))));
            }
        }
        for (int h = 0; h < hidden; ++h) {
            const std::size_t r = static_cast<std::size_t>(e) * hidden + h;
            double acc = 0.0;
            for (int i = 0; i < inter; ++i) acc += act_v[i] * w2_ref[r * inter + i];
            ref_down[static_cast<std::size_t>(p) * hidden + h] = acc;
        }
    }
    SEPPIA_TEST_CHECK(rel_l2_err(got_down, ref_down) < 5e-3);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_iq_dp4a", [] {
        GpuContext ctx;
        const weights::ExpertFormat fmts[] = {
            weights::ExpertFormat::iq1_s,  weights::ExpertFormat::iq1_m,
            weights::ExpertFormat::iq2_xxs, weights::ExpertFormat::iq2_xs,
            weights::ExpertFormat::iq2_s,  weights::ExpertFormat::iq3_xxs,
            weights::ExpertFormat::iq3_s,  weights::ExpertFormat::q2_k,
        };
        for (weights::ExpertFormat fmt : fmts) {
            test_format(ctx, fmt, weights::GateUpLayout::nongated, kmoe::MoeAct::squared_relu_tanh,
                        16.0f);
        }
        test_format(ctx, weights::ExpertFormat::iq1_s, weights::GateUpLayout::split,
                    kmoe::MoeAct::swiglu, 0.0f);
        test_format(ctx, weights::ExpertFormat::iq2_s, weights::GateUpLayout::interleaved,
                    kmoe::MoeAct::swiglu, 0.0f);
    });
}
