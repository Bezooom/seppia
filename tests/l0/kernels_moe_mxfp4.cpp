#include "l0_common.h"

#include "core/perf.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"
#include "nn/moe.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kmoe = seppia::kernels::moe;

constexpr float k_e2m1_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

double sqrelu_tanh_f64(double x, double clamp) noexcept {
    const double t = clamp > 0.0 ? clamp * std::tanh(x / clamp) : x;
    const double r = t > 0.0 ? t : 0.0;
    return r * r;
}

std::vector<uint8_t> make_mxfp4_matrix(LockGen& gen, int rows, int cols,
                                       bool extreme_ue8m0 = false) {
    const int nblks = cols / 32;
    std::vector<uint8_t> out(static_cast<std::size_t>(rows) * nblks *
                             sizeof(kernels::BlockMXFP4));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblks; ++b) {
            uint8_t* p = out.data() +
                         (static_cast<std::size_t>(r) * nblks + b) * sizeof(kernels::BlockMXFP4);
            uint8_t e = static_cast<uint8_t>(120 + (gen.next() % 11u));
            if (extreme_ue8m0 && ((r + b) % 7 == 0)) {
                e = ((r + b) & 1) ? 0x00u : 0x7Eu;
            }
            p[0] = e;
            for (int i = 0; i < 16; ++i) {
                p[1 + i] = static_cast<uint8_t>(gen.next() & 0xFFu);
            }
        }
    }
    return out;
}

std::vector<double> dequant_mxfp4_f64(const std::vector<uint8_t>& raw, int rows, int cols) {
    const int nblks = cols / 32;
    std::vector<double> out(static_cast<std::size_t>(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblks; ++b) {
            const uint8_t* p =
                raw.data() +
                (static_cast<std::size_t>(r) * nblks + b) * sizeof(kernels::BlockMXFP4);
            const double sc = static_cast<double>(ue8m0_to_f32(p[0]));
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = p[1 + i];
                out[static_cast<std::size_t>(r) * cols + b * 32 + i] =
                    static_cast<double>(k_e2m1_lut[byte & 0x0Fu]) * sc;
                out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + i] =
                    static_cast<double>(k_e2m1_lut[byte >> 4]) * sc;
            }
        }
    }
    return out;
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

void run_decode_case(const GpuContext& ctx, int hidden, int inter, int experts, int top_k,
                     weights::GateUpLayout layout, kmoe::MoeAct act, float act_clamp,
                     const std::vector<int>& m_values, bool use_counters, bool extreme_ue8m0) {
    LockGen gen(0x4F4D0001ULL ^ static_cast<uint64_t>(hidden * 17 + inter * 31 + experts));
    const int w13_r = kernels::w13_rows(layout, inter);
    const auto h_w13 = make_mxfp4_matrix(gen, experts * w13_r, hidden, extreme_ue8m0);
    const auto h_w2 = make_mxfp4_matrix(gen, experts * hidden, inter, extreme_ue8m0);
    const auto w13_ref = dequant_mxfp4_f64(h_w13, experts * w13_r, hidden);
    const auto w2_ref = dequant_mxfp4_f64(h_w2, experts * hidden, inter);

    DeviceArray<uint8_t> d_w13(h_w13);
    DeviceArray<uint8_t> d_w2(h_w2);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = weights::ExpertFormat::mxfp4;
    ex.w2_format = weights::ExpertFormat::mxfp4;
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
    const auto wb = kmoe::workspace_bytes(pol, 8, 0, shape);
    DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256));
    DeviceArray<uint32_t> d_counters(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
    d_counters.zero(ctx.stream.get());

    kmoe::Workspace ws{};
    ws.scratch = d_scratch.get();
    ws.scratch_bytes = d_scratch.bytes();
    ws.counters = use_counters ? d_counters.get() : nullptr;
    ws.counter_bytes = use_counters ? d_counters.bytes() : 0;

    std::vector<float> m1_row0;
    std::vector<float> m4_row0;
    std::vector<uint16_t> shared_x0(static_cast<std::size_t>(hidden));
    const auto shared_xf0 = gen.vec_bf16(static_cast<std::size_t>(hidden), 0.5f);
    for (int i = 0; i < hidden; ++i) shared_x0[i] = f32_to_bf16(shared_xf0[i]);

    for (int m : m_values) {
        const int nslots = m * top_k;
        std::vector<float> h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.5f);
        for (int i = 0; i < hidden; ++i) h_xf[i] = shared_xf0[i];
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);

        std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
        std::vector<float> h_wts(static_cast<std::size_t>(nslots));
        for (int t = 0; t < m; ++t) {
            for (int k = 0; k < top_k; ++k) {
                int e = (t == 0) ? ((k * 37 + 13) % experts) : ((k * 37 + 13 + (t & 1) * 5) % experts);
                if (k == top_k - 1) e = experts - 1;
                h_idx[static_cast<std::size_t>(t * top_k + k)] = e;
                h_wts[static_cast<std::size_t>(t * top_k + k)] = 1.0f / static_cast<float>(top_k);
            }
        }

        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<int32_t> d_idx(h_idx);
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<uint16_t> d_act(static_cast<std::size_t>(nslots) * inter);
        DeviceArray<float> d_out(static_cast<std::size_t>(m) * hidden);
        d_act.poison(0xA5, ctx.stream.get());
        d_out.poison_nan(ctx.stream.get());

        kmoe::up(d_x.get(), m, d_idx.get(), ex, d_act.get(), pol, ctx.stream.get(), shape, nullptr,
                 &ws);
        kmoe::down(d_act.get(), m, d_idx.get(), d_wts.get(), ex, nullptr, nullptr, d_out.get(),
                   nullptr, ws, pol, ctx.stream.get(), shape);
        ctx.sync();

        const auto got_act_u16 = d_act.download();
        const auto got_out = d_out.download();

        std::vector<double> ref_act(static_cast<std::size_t>(nslots) * inter, 0.0);
        std::vector<double> ref_out(static_cast<std::size_t>(m) * hidden, 0.0);
        for (int t = 0; t < m; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int sl = t * top_k + k;
                const int e = h_idx[static_cast<std::size_t>(sl)];
                for (int i = 0; i < inter; ++i) {
                    double av = 0.0;
                    if (layout == weights::GateUpLayout::nongated) {
                        const std::size_t r = static_cast<std::size_t>(e) * inter + i;
                        double acc = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            acc += static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                                   w13_ref[r * hidden + h];
                        }
                        av = sqrelu_tanh_f64(acc, static_cast<double>(act_clamp));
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
                        const double gb =
                            static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(g))));
                        const double ub =
                            static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(u))));
                        av = silu_f64(gb) * ub;
                    }
                    ref_act[static_cast<std::size_t>(sl) * inter + i] =
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                }
                const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(sl)]);
                for (int h = 0; h < hidden; ++h) {
                    const std::size_t r = static_cast<std::size_t>(e) * hidden + h;
                    double acc = 0.0;
                    for (int i = 0; i < inter; ++i) {
                        acc += ref_act[static_cast<std::size_t>(sl) * inter + i] *
                               w2_ref[r * inter + i];
                    }
                    ref_out[static_cast<std::size_t>(t) * hidden + h] += wt * acc;
                }
            }
        }

        std::vector<float> got_act(got_act_u16.size());
        for (std::size_t i = 0; i < got_act_u16.size(); ++i) got_act[i] = bf16_to_f32(got_act_u16[i]);
        SEPPIA_TEST_CHECK(rel_l2_err(got_act, ref_act) < 2e-3);
        SEPPIA_TEST_CHECK(rel_l2_err(got_out, ref_out) < 2e-3);

        if (m == 1) m1_row0.assign(got_out.begin(), got_out.begin() + hidden);
        if (m == 4) m4_row0.assign(got_out.begin(), got_out.begin() + hidden);
    }

    if (!m1_row0.empty() && !m4_row0.empty()) {
        std::vector<double> m1_d(m1_row0.begin(), m1_row0.end());
        SEPPIA_TEST_CHECK(rel_l2_err(m4_row0, m1_d) < 1e-4);
    }
}

void test_graph_replay_split_u4(const GpuContext& ctx) {
    LockGen gen(0x4F4D9999ULL);
    const int hidden = 768;
    const int inter = 1024;
    const int experts = 32;
    const int top_k = 10;
    const auto h_w13 = make_mxfp4_matrix(gen, experts * inter, hidden);
    const auto h_w2 = make_mxfp4_matrix(gen, experts * hidden, inter);
    DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = weights::ExpertFormat::mxfp4;
    ex.w2_format = weights::ExpertFormat::mxfp4;
    ex.gate_up = weights::GateUpLayout::nongated;

    kmoe::Shape shape{};
    shape.hidden = hidden;
    shape.inter = inter;
    shape.experts = experts;
    shape.top_k = top_k;
    shape.act = kmoe::MoeAct::squared_relu_tanh;
    shape.act_clamp = 16.0f;

    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    const auto wb = kmoe::workspace_bytes(pol, 1, 0, shape);
    DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256));
    DeviceArray<uint32_t> d_counters(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
    d_counters.zero(ctx.stream.get());
    kmoe::Workspace ws{d_scratch.get(), d_scratch.bytes(), d_counters.get(), d_counters.bytes()};

    std::vector<uint16_t> h_x(hidden);
    const auto h_xf = gen.vec_bf16(hidden, 0.5f);
    for (int i = 0; i < hidden; ++i) h_x[i] = f32_to_bf16(h_xf[i]);
    std::vector<int32_t> h_idx(top_k);
    std::vector<float> h_wts(top_k, 1.0f / static_cast<float>(top_k));
    for (int k = 0; k < top_k; ++k) h_idx[k] = (k * 3) % experts;

    DeviceArray<uint16_t> d_x(h_x);
    DeviceArray<int32_t> d_idx(h_idx);
    DeviceArray<float> d_wts(h_wts);
    DeviceArray<uint16_t> d_act(static_cast<std::size_t>(top_k) * inter);
    DeviceArray<float> d_out(hidden);

    kmoe::up(d_x.get(), 1, d_idx.get(), ex, d_act.get(), pol, ctx.stream.get(), shape, nullptr, &ws);
    kmoe::down(d_act.get(), 1, d_idx.get(), d_wts.get(), ex, nullptr, nullptr, d_out.get(), nullptr,
               ws, pol, ctx.stream.get(), shape);
    ctx.sync();
    const auto ref = d_out.download();

    cuda::Graph graph;
    graph.capture(ctx.stream.get(), [&] {
        kmoe::up(d_x.get(), 1, d_idx.get(), ex, d_act.get(), pol, ctx.stream.get(), shape, nullptr,
                 &ws);
        kmoe::down(d_act.get(), 1, d_idx.get(), d_wts.get(), ex, nullptr, nullptr, d_out.get(),
                   nullptr, ws, pol, ctx.stream.get(), shape);
    });
    graph.instantiate(ctx.stream.get());
    for (int r = 0; r < 5; ++r) {
        d_out.poison_nan(ctx.stream.get());
        graph.launch(ctx.stream.get());
        ctx.sync();
        const auto got = d_out.download();
        for (int i = 0; i < hidden; ++i) {
            SEPPIA_TEST_NEAR(got[i], ref[i], 1e-5);
        }
    }
}

void test_wgemm_mxfp4_prefill(const GpuContext& ctx) {
    LockGen gen(0x4F4D7777ULL);
    const int hidden = 512;
    const int inter = 512;
    const int experts = 8;
    const int top_k = 4;
    const int tokens = 36;
    const int nslots = tokens * top_k;

    const auto h_w13 = make_mxfp4_matrix(gen, experts * inter, hidden);
    const auto h_w2 = make_mxfp4_matrix(gen, experts * hidden, inter);
    const auto w13_ref = dequant_mxfp4_f64(h_w13, experts * inter, hidden);
    const auto w2_ref = dequant_mxfp4_f64(h_w2, experts * hidden, inter);
    DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = weights::ExpertFormat::mxfp4;
    ex.w2_format = weights::ExpertFormat::mxfp4;
    ex.gate_up = weights::GateUpLayout::nongated;

    kmoe::Shape shape{};
    shape.hidden = hidden;
    shape.inter = inter;
    shape.experts = experts;
    shape.top_k = top_k;
    shape.act = kmoe::MoeAct::squared_relu_tanh;
    shape.act_clamp = 16.0f;

    const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 0.4f);
    std::vector<uint16_t> h_xb(h_xf.size());
    for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
    for (int p = 0; p < nslots; ++p) h_idx[static_cast<std::size_t>(p)] = (p * 3) % experts;

    DeviceArray<uint16_t> d_x(h_xb);
    DeviceArray<int32_t> d_idx(h_idx);
    DeviceArray<uint8_t> d_rws(kmoe::route_scratch_bytes(tokens, shape));
    kmoe::Workspace rws{d_rws.get(), d_rws.bytes(), nullptr, 0};
    const kmoe::RouteWork rw = kmoe::bind_route_work(rws, tokens, shape);
    kmoe::route(d_idx.get(), tokens, rw, ctx.stream.get());

    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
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
        std::vector<double> act(inter);
        for (int i = 0; i < inter; ++i) {
            const std::size_t r = static_cast<std::size_t>(e) * inter + i;
            double acc = 0.0;
            for (int h = 0; h < hidden; ++h) {
                acc += static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                       w13_ref[r * hidden + h];
            }
            act[i] = static_cast<double>(
                bf16_to_f32(f32_to_bf16(static_cast<float>(sqrelu_tanh_f64(acc, 16.0)))));
        }
        for (int h = 0; h < hidden; ++h) {
            const std::size_t r = static_cast<std::size_t>(e) * hidden + h;
            double acc = 0.0;
            for (int i = 0; i < inter; ++i) acc += act[i] * w2_ref[r * inter + i];
            ref_down[static_cast<std::size_t>(p) * hidden + h] = acc;
        }
    }
    SEPPIA_TEST_CHECK(rel_l2_err(got_down, ref_down) < 3e-3);

    if (kmoe::wgemm_mxfp4_supported(weights::ExpertFormat::mxfp4, weights::GateUpLayout::nongated,
                                    true, pol, shape)) {
        DeviceArray<uint8_t> d_xc(static_cast<std::size_t>(tokens) * (hidden / 2));
        DeviceArray<uint8_t> d_xs(static_cast<std::size_t>(tokens) * (hidden / 32));
        DeviceArray<uint16_t> d_act_120a(static_cast<std::size_t>(nslots) * inter);
        kmoe::quantize_mxfp4(d_x.get(), tokens, hidden, d_xc.get(), d_xs.get(), ctx.stream.get());
        kmoe::wgemm_gate_up_mxfp4(ex, d_xc.get(), d_xs.get(), tokens, rw, d_act_120a.get(), pol,
                                  ctx.stream.get());
        ctx.sync();
    }
}

void test_unhappy_paths(const GpuContext& ctx) {
    weights::Expert ex{};
    ex.w13 = reinterpret_cast<const void*>(0x1000);
    ex.w2 = reinterpret_cast<const void*>(0x1000);
    ex.w13_format = weights::ExpertFormat::mxfp4;
    ex.w2_format = weights::ExpertFormat::mxfp4;
    ex.gate_up = weights::GateUpLayout::nongated;

    kmoe::Shape bad_act{};
    bad_act.hidden = 256;
    bad_act.inter = 256;
    bad_act.experts = 4;
    bad_act.top_k = 2;
    bad_act.act = kmoe::MoeAct::swiglu;

    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    bool threw = false;
    try {
        kmoe::up(reinterpret_cast<const uint16_t*>(0x1000), 1,
                 reinterpret_cast<const int32_t*>(0x1000), ex,
                 reinterpret_cast<uint16_t*>(0x1000), pol, ctx.stream.get(), bad_act);
    } catch (const std::exception&) {
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_mxfp4", [] {
        GpuContext ctx;
        run_decode_case(ctx, 768, 512, 64, 10, weights::GateUpLayout::nongated,
                        kmoe::MoeAct::squared_relu_tanh, 16.0f, {1, 2, 3, 4, 8, 16}, true, true);
        run_decode_case(ctx, 768, 512, 16, 16, weights::GateUpLayout::nongated,
                        kmoe::MoeAct::squared_relu_tanh, 16.0f, {1, 8}, false, false);
        run_decode_case(ctx, 512, 256, 16, 4, weights::GateUpLayout::split, kmoe::MoeAct::swiglu,
                        0.0f, {1, 4, 7}, true, false);
        run_decode_case(ctx, 512, 256, 16, 4, weights::GateUpLayout::interleaved,
                        kmoe::MoeAct::swiglu, 0.0f, {1, 4}, true, false);
        test_graph_replay_split_u4(ctx);
        test_wgemm_mxfp4_prefill(ctx);
        test_unhappy_paths(ctx);
    });
}
