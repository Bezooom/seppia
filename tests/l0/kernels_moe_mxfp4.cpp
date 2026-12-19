#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"
#include "nn/moe.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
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

struct CompareMetrics {
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
};

CompareMetrics compare_bf16(const std::vector<uint16_t>& got_u16,
                            const std::vector<uint16_t>& ref_u16) noexcept {
    double num = 0.0;
    double den_g = 0.0;
    double den_r = 0.0;
    double dot = 0.0;
    for (std::size_t i = 0; i < ref_u16.size(); ++i) {
        const double g = static_cast<double>(bf16_to_f32(got_u16[i]));
        const double r = static_cast<double>(bf16_to_f32(ref_u16[i]));
        const double d = g - r;
        num += d * d;
        den_g += g * g;
        den_r += r * r;
        dot += g * r;
    }
    const double rel = den_r > 0.0 ? std::sqrt(num / den_r) : std::sqrt(num);
    const double cos =
        (den_g > 0.0 && den_r > 0.0) ? (dot / std::sqrt(den_g * den_r)) : 1.0;
    return {rel, cos};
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

    const kmoe::Shape sh_ok{4096, 1536, 8, 4, false, 0.0f, kmoe::MoeAct::swiglu, 0.0f};
    const kmoe::Shape sh_ng{4096, 1536, 8, 4, false, 0.0f, kmoe::MoeAct::squared_relu_tanh, 16.0f};
    const kmoe::Shape sh_bad_k{192, 256, 4, 2, false};
    const kmoe::Shape sh_bad_n{256, 192, 4, 2, false, 0.0f, kmoe::MoeAct::squared_relu_tanh, 16.0f};
    kmoe::LaunchPolicy pol_sm75 = pol;
    pol_sm75.cc = 75;
    SEPPIA_TEST_CHECK(
        kmoe::wgemm_q8_supported(weights::ExpertFormat::mxfp4, weights::GateUpLayout::split, true,
                                 pol, sh_ok));
    SEPPIA_TEST_CHECK(kmoe::wgemm_q8_supported(weights::ExpertFormat::mxfp4,
                                               weights::GateUpLayout::interleaved, true, pol,
                                               sh_ok));
    SEPPIA_TEST_CHECK(kmoe::wgemm_q8_supported(weights::ExpertFormat::mxfp4,
                                               weights::GateUpLayout::nongated, true, pol, sh_ng));
    SEPPIA_TEST_CHECK(!kmoe::wgemm_q8_supported(weights::ExpertFormat::mxfp4,
                                                weights::GateUpLayout::nongated, true, pol, sh_ok));
    SEPPIA_TEST_CHECK(!kmoe::wgemm_q8_supported(weights::ExpertFormat::mxfp4,
                                                weights::GateUpLayout::split, true, pol, sh_ng));
    SEPPIA_TEST_CHECK(!kmoe::wgemm_q8_supported(weights::ExpertFormat::mxfp4,
                                                weights::GateUpLayout::split, true, pol, sh_bad_k));
    SEPPIA_TEST_CHECK(!kmoe::wgemm_q8_supported(
        weights::ExpertFormat::mxfp4, weights::GateUpLayout::nongated, true, pol, sh_bad_n));
    SEPPIA_TEST_CHECK(!kmoe::wgemm_q8_supported(
        weights::ExpertFormat::mxfp4, weights::GateUpLayout::split, true, pol_sm75, sh_ok));

    weights::Expert mis_ex{};
    mis_ex.w13 = reinterpret_cast<const void*>(0x1001);
    mis_ex.w2 = reinterpret_cast<const void*>(0x1001);
    mis_ex.w13_format = weights::ExpertFormat::mxfp4;
    mis_ex.w2_format = weights::ExpertFormat::mxfp4;
    mis_ex.gate_up = weights::GateUpLayout::split;
    kmoe::RouteWork dummy_rw{};
    dummy_rw.shape = sh_ok;
    dummy_rw.tiles_n = reinterpret_cast<int32_t*>(0x1000);
    dummy_rw.tiles = reinterpret_cast<kmoe::TileDesc*>(0x1000);
    dummy_rw.pair_token = reinterpret_cast<int32_t*>(0x1000);
    dummy_rw.pair_dst = reinterpret_cast<int32_t*>(0x1000);
    SEPPIA_TEST_THROWS(
        kmoe::wgemm_gate_up_q8(mis_ex, reinterpret_cast<const int8_t*>(0x1000),
                               reinterpret_cast<const float*>(0x1000), 16, dummy_rw,
                               reinterpret_cast<uint16_t*>(0x1000), pol, ctx.stream.get()),
        std::runtime_error);
}

void run_q8_prefill_case(const GpuContext& ctx, int hidden, int inter, int experts, int top_k,
                         weights::GateUpLayout layout, kmoe::MoeAct act, bool softcap,
                         float swiglu_limit, float act_clamp, const std::vector<int>& m_values,
                         bool extreme_ue8m0) {
    LockGen gen(0x4F4D8800ULL ^
                static_cast<uint64_t>(hidden * 13 + inter * 29 + experts * 7 +
                                      static_cast<int>(layout) * 101));
    const int w13_r = kernels::w13_rows(layout, inter);
    const auto h_w13 = make_mxfp4_matrix(gen, experts * w13_r, hidden, extreme_ue8m0);
    const auto h_w2 = make_mxfp4_matrix(gen, experts * hidden, inter, extreme_ue8m0);
    DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);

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
    shape.softcap_act = softcap;
    shape.swiglu_limit = swiglu_limit;
    shape.act = act;
    shape.act_clamp = act_clamp;

    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    SEPPIA_TEST_CHECK(kmoe::wgemm_q8_supported(weights::ExpertFormat::mxfp4, layout, true, pol,
                                               shape));
    SEPPIA_TEST_CHECK(kmoe::wgemm_q8_supported(weights::ExpertFormat::mxfp4,
                                               weights::GateUpLayout::interleaved, false, pol,
                                               shape));

    for (int tokens : m_values) {
        const int nslots = tokens * top_k;
        const float x_amp = 2.0f / std::sqrt(static_cast<float>(hidden));
        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, x_amp);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
        for (int t = 0; t < tokens; ++t) {
            for (int k = 0; k < top_k; ++k) {
                h_idx[static_cast<std::size_t>(t * top_k + k)] = (t * 5 + k * 3) % experts;
            }
        }

        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<int32_t> d_idx(h_idx);
        DeviceArray<uint8_t> d_rws(kmoe::route_scratch_bytes(tokens, shape));
        kmoe::Workspace rws{d_rws.get(), d_rws.bytes(), nullptr, 0};
        const kmoe::RouteWork rw = kmoe::bind_route_work(rws, tokens, shape);
        kmoe::route(d_idx.get(), tokens, rw, ctx.stream.get());

        DeviceArray<uint16_t> d_act_ref(static_cast<std::size_t>(nslots) * inter);
        DeviceArray<uint16_t> d_dn_ref(static_cast<std::size_t>(nslots) * hidden);
        d_act_ref.poison(0xA5, ctx.stream.get());
        d_dn_ref.poison(0xA5, ctx.stream.get());
        kmoe::wgemm_gate_up(ex, d_x.get(), tokens, rw, d_act_ref.get(), pol, ctx.stream.get());
        kmoe::wgemm_down(ex, d_act_ref.get(), tokens, rw, d_dn_ref.get(), pol, ctx.stream.get());

        DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(tokens) * hidden);
        DeviceArray<float> d_x_ds(static_cast<std::size_t>(tokens) * (hidden / 32) * 2);
        DeviceArray<uint16_t> d_act_q8(static_cast<std::size_t>(nslots) * inter);
        DeviceArray<int8_t> d_act_i8(static_cast<std::size_t>(nslots) * inter);
        DeviceArray<float> d_act_ds(static_cast<std::size_t>(nslots) * (inter / 32) * 2);
        DeviceArray<uint16_t> d_dn_q8(static_cast<std::size_t>(nslots) * hidden);
        DeviceArray<uint16_t> d_dn_chain(static_cast<std::size_t>(nslots) * hidden);
        d_act_q8.poison(0x5A, ctx.stream.get());
        d_dn_q8.poison(0x5A, ctx.stream.get());
        d_dn_chain.poison(0x5A, ctx.stream.get());

        kmoe::quantize_q8(d_x.get(), tokens, hidden, d_x_i8.get(), d_x_ds.get(), ctx.stream.get());
        kmoe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, rw, d_act_q8.get(), pol,
                               ctx.stream.get());
        kmoe::quantize_q8(d_act_ref.get(), nslots, inter, d_act_i8.get(), d_act_ds.get(),
                          ctx.stream.get());
        kmoe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, rw, d_dn_q8.get(), pol,
                            ctx.stream.get());
        kmoe::quantize_q8(d_act_q8.get(), nslots, inter, d_act_i8.get(), d_act_ds.get(),
                          ctx.stream.get());
        kmoe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, rw, d_dn_chain.get(), pol,
                            ctx.stream.get());
        ctx.sync();

        const auto h_act_ref = d_act_ref.download();
        const auto h_dn_ref = d_dn_ref.download();
        const auto up_m = compare_bf16(d_act_q8.download(), h_act_ref);
        const auto dn_m = compare_bf16(d_dn_q8.download(), h_dn_ref);
        const auto ch_m = compare_bf16(d_dn_chain.download(), h_dn_ref);
        if (up_m.rel_l2 >= 1e-2 || up_m.cos_sim <= 0.999 || dn_m.rel_l2 >= 1e-2 ||
            dn_m.cos_sim <= 0.999 || ch_m.rel_l2 >= 1.5e-2 || ch_m.cos_sim <= 0.999) {
            std::fprintf(stderr,
                         "FAIL mxfp4 i8tc H=%d I=%d E=%d K=%d lay=%d M=%d "
                         "up(rel=%.5f cos=%.6f) dn(rel=%.5f cos=%.6f) ch(rel=%.5f cos=%.6f)\n",
                         hidden, inter, experts, top_k, static_cast<int>(layout), tokens,
                         up_m.rel_l2, up_m.cos_sim, dn_m.rel_l2, dn_m.cos_sim, ch_m.rel_l2,
                         ch_m.cos_sim);
        }
        SEPPIA_TEST_CHECK(up_m.rel_l2 < 1e-2);
        SEPPIA_TEST_CHECK(up_m.cos_sim > 0.999);
        SEPPIA_TEST_CHECK(dn_m.rel_l2 < 1e-2);
        SEPPIA_TEST_CHECK(dn_m.cos_sim > 0.999);
        SEPPIA_TEST_CHECK(ch_m.rel_l2 < 1.5e-2);
        SEPPIA_TEST_CHECK(ch_m.cos_sim > 0.999);
    }
}

void test_nn_moe_prefill_dispatch(const GpuContext& ctx) {
    LockGen gen(0x4F4D1234ULL);
    const int hidden = 512;
    const int inter = 512;
    const int experts = 8;
    const int top_k = 4;
    const int tokens = 64;

    const auto h_w13 = make_mxfp4_matrix(gen, experts * 2 * inter, hidden);
    const auto h_w2 = make_mxfp4_matrix(gen, experts * hidden, inter);
    DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = weights::ExpertFormat::mxfp4;
    ex.w2_format = weights::ExpertFormat::mxfp4;
    ex.gate_up = weights::GateUpLayout::split;

    kmoe::Shape shape{};
    shape.hidden = hidden;
    shape.inter = inter;
    shape.experts = experts;
    shape.top_k = top_k;
    shape.softcap_act = false;
    shape.act = kmoe::MoeAct::swiglu;

    nn::MoE mod{};
    mod.experts = ex;
    mod.shape = shape;
    mod.facts = &ctx.facts;
    mod.paths = &ctx.paths;
    mod.router_score = RouterScore::softmax;

    const float x_amp = 2.0f / std::sqrt(static_cast<float>(hidden));
    const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, x_amp);
    std::vector<uint16_t> h_xb(h_xf.size());
    for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    const auto h_logits = gen.vec_bf16(static_cast<std::size_t>(tokens) * experts, 1.0f);

    DeviceArray<uint16_t> d_x(h_xb);
    DeviceArray<float> d_logits(h_logits);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(tokens) * hidden);
    d_out.poison(0xA5, ctx.stream.get());

    const auto wb = mod.workspace_bytes(1, tokens);
    DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256));
    kmoe::Workspace mws{d_ws.get(), d_ws.bytes(), nullptr, 0};

    auto x_view = nn::Tensor<const __nv_bfloat16>{
        reinterpret_cast<const __nv_bfloat16*>(d_x.get()), tokens, hidden};
    auto out_view =
        nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out.get()), tokens, hidden};

    nn::Ctx mctx = nn::Ctx::measure();
    mod.prefill(mctx, x_view, d_logits.get(), out_view, mws, nullptr, RouterScore::softmax);
    DeviceArray<uint8_t> d_arena(std::max<std::size_t>(mctx.peak_bytes, 256));
    nn::Ctx ectx = nn::Ctx::over(d_arena.get(), d_arena.bytes(), ctx.stream.get());
    mod.prefill(ectx, x_view, d_logits.get(), out_view, mws, nullptr, RouterScore::softmax);

    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * top_k);
    DeviceArray<float> d_wts(static_cast<std::size_t>(tokens) * top_k);
    DeviceArray<uint8_t> d_rws(kmoe::route_scratch_bytes(tokens, shape));
    kmoe::Workspace rws{d_rws.get(), d_rws.bytes(), nullptr, 0};
    const kmoe::RouteWork rw = kmoe::bind_route_work(rws, tokens, shape);
    kmoe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), rw.counts,
               ctx.stream.get(), shape, RouterScore::softmax);
    kmoe::route(d_idx.get(), tokens, rw, ctx.stream.get());
    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    DeviceArray<uint16_t> d_act(static_cast<std::size_t>(tokens * top_k) * inter);
    DeviceArray<uint16_t> d_dn(static_cast<std::size_t>(tokens * top_k) * hidden);
    DeviceArray<uint16_t> d_ref(static_cast<std::size_t>(tokens) * hidden);
    kmoe::wgemm_gate_up(ex, d_x.get(), tokens, rw, d_act.get(), pol, ctx.stream.get());
    kmoe::wgemm_down(ex, d_act.get(), tokens, rw, d_dn.get(), pol, ctx.stream.get());
    kmoe::combine(d_dn.get(), d_wts.get(), tokens, d_ref.get(), ctx.stream.get(), shape);
    ctx.sync();

    const auto m = compare_bf16(d_out.download(), d_ref.download());
    if (m.rel_l2 >= 1.5e-2 || m.cos_sim <= 0.999) {
        std::fprintf(stderr, "FAIL nn::MoE::prefill mxfp4 rel=%.5f cos=%.6f peak=%zu\n",
                     m.rel_l2, m.cos_sim, mctx.peak_bytes);
    }
    if (ctx.facts.cc() >= 80 && ctx.facts.cc() < 120) {
        const std::size_t q8_extra =
            static_cast<std::size_t>(tokens * top_k) * inter +
            static_cast<std::size_t>(tokens * top_k) * (inter / 32) * 2 * sizeof(float);
        const std::size_t base_min =
            static_cast<std::size_t>(tokens * top_k) * (inter + hidden) * sizeof(uint16_t);
        SEPPIA_TEST_CHECK(mctx.peak_bytes >= base_min + q8_extra);
    }
    SEPPIA_TEST_CHECK(m.rel_l2 < 1.5e-2);
    SEPPIA_TEST_CHECK(m.cos_sim > 0.999);
}

void test_decode_misses_and_overlap(const GpuContext& ctx) {
    struct Case {
        int hidden;
        int inter;
        int experts;
        int top_k;
        weights::GateUpLayout layout;
        kmoe::MoeAct act;
        float act_clamp;
        int sms_override;
    };
    const Case cases[] = {
        {768, 1024, 32, 10, weights::GateUpLayout::nongated, kmoe::MoeAct::squared_relu_tanh,
         16.0f, 82},
        {768, 1024, 32, 10, weights::GateUpLayout::nongated, kmoe::MoeAct::squared_relu_tanh,
         16.0f, 128},
        {768, 1024, 32, 10, weights::GateUpLayout::nongated, kmoe::MoeAct::squared_relu_tanh,
         16.0f, 188},
        {512, 256, 16, 4, weights::GateUpLayout::split, kmoe::MoeAct::swiglu, 0.0f, 82},
        {2048, 512, 16, 8, weights::GateUpLayout::split, kmoe::MoeAct::swiglu, 0.0f, 188},
    };
    enum class MissPattern { none, mixed, all_miss };

    for (const Case& tc : cases) {
        LockGen gen(0x4F4D5500ULL ^
                    static_cast<uint64_t>(tc.hidden * 11 + tc.inter * 19 + tc.sms_override * 37));
        const int w13_r = kernels::w13_rows(tc.layout, tc.inter);
        const auto h_w13 = make_mxfp4_matrix(gen, tc.experts * w13_r, tc.hidden);
        const auto h_w2 = make_mxfp4_matrix(gen, tc.experts * tc.hidden, tc.inter);
        const auto w13_ref = dequant_mxfp4_f64(h_w13, tc.experts * w13_r, tc.hidden);
        const auto w2_ref = dequant_mxfp4_f64(h_w2, tc.experts * tc.hidden, tc.inter);
        DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w2 = d_w2.get();
        ex.w13_format = weights::ExpertFormat::mxfp4;
        ex.w2_format = weights::ExpertFormat::mxfp4;
        ex.gate_up = tc.layout;

        kmoe::Shape shape{};
        shape.hidden = tc.hidden;
        shape.inter = tc.inter;
        shape.experts = tc.experts;
        shape.top_k = tc.top_k;
        shape.softcap_act = false;
        shape.act = tc.act;
        shape.act_clamp = tc.act_clamp;

        kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
        pol.sms = tc.sms_override;
        const auto wb = kmoe::workspace_bytes(pol, 8, 0, shape);
        DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> d_counters(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        d_counters.zero(ctx.stream.get());
        kmoe::Workspace ws{d_scratch.get(), d_scratch.bytes(), d_counters.get(), d_counters.bytes()};

        const std::vector<int> ms =
            (tc.top_k <= 10) ? std::vector<int>{1, 2, 3, 4, 8, 16} : std::vector<int>{1, 2, 4, 8};
        for (int m : ms) {
            if (m * tc.top_k > kmoe::k_mxfp4_max_slots) continue;
            for (MissPattern pat : {MissPattern::none, MissPattern::mixed, MissPattern::all_miss}) {
                if (pat != MissPattern::none && tc.sms_override != 128 && m > 4) continue;
                const int nslots = m * tc.top_k;
                const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * tc.hidden, 0.45f);
                std::vector<uint16_t> h_xb(h_xf.size());
                for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);

                std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
                std::vector<float> h_wts(static_cast<std::size_t>(nslots));
                for (int t = 0; t < m; ++t) {
                    for (int k = 0; k < tc.top_k; ++k) {
                        const int sl = t * tc.top_k + k;
                        // Heavy MTP/C=4 overlap: first ~60% of k share experts across tokens.
                        int e = (k * 2 < tc.top_k) ? ((k * 3 + (t / 4)) % tc.experts)
                                                   : ((k * 5 + t * 2) % tc.experts);
                        if (pat == MissPattern::all_miss) {
                            e = -1;
                        } else if (pat == MissPattern::mixed) {
                            if (sl == 0 || sl == nslots - 1 || ((t + k) % 3 == 0)) e = -1;
                        }
                        h_idx[static_cast<std::size_t>(sl)] = e;
                        h_wts[static_cast<std::size_t>(sl)] =
                            (e < 0) ? 0.0f : (0.7f + 0.05f * static_cast<float>(k)) / tc.top_k;
                    }
                }

                DeviceArray<uint16_t> d_x(h_xb);
                DeviceArray<int32_t> d_idx(h_idx);
                DeviceArray<float> d_wts(h_wts);
                DeviceArray<uint16_t> d_act(static_cast<std::size_t>(nslots) * tc.inter);
                DeviceArray<float> d_out(static_cast<std::size_t>(m) * tc.hidden);
                d_act.poison(0xA5, ctx.stream.get());
                d_out.poison_nan(ctx.stream.get());

                kmoe::up(d_x.get(), m, d_idx.get(), ex, d_act.get(), pol, ctx.stream.get(), shape,
                         nullptr, &ws);
                kmoe::down(d_act.get(), m, d_idx.get(), d_wts.get(), ex, nullptr, nullptr,
                           d_out.get(), nullptr, ws, pol, ctx.stream.get(), shape);
                ctx.sync();

                const auto got_out = d_out.download();
                if (pat == MissPattern::all_miss) {
                    for (float v : got_out) SEPPIA_TEST_CHECK(v == 0.0f);
                    continue;
                }

                std::vector<double> ref_out(static_cast<std::size_t>(m) * tc.hidden, 0.0);
                for (int t = 0; t < m; ++t) {
                    for (int k = 0; k < tc.top_k; ++k) {
                        const int sl = t * tc.top_k + k;
                        const int e = h_idx[static_cast<std::size_t>(sl)];
                        if (e < 0) continue;
                        std::vector<double> act_row(static_cast<std::size_t>(tc.inter), 0.0);
                        for (int i = 0; i < tc.inter; ++i) {
                            double av = 0.0;
                            if (tc.layout == weights::GateUpLayout::nongated) {
                                const std::size_t r = static_cast<std::size_t>(e) * tc.inter + i;
                                double acc = 0.0;
                                for (int h = 0; h < tc.hidden; ++h) {
                                    acc += static_cast<double>(
                                               h_xf[static_cast<std::size_t>(t) * tc.hidden + h]) *
                                           w13_ref[r * tc.hidden + h];
                                }
                                av = sqrelu_tanh_f64(acc, static_cast<double>(tc.act_clamp));
                            } else {
                                const std::size_t rg =
                                    static_cast<std::size_t>(e) * (2 * tc.inter) + i;
                                const std::size_t ru = rg + tc.inter;
                                double g = 0.0, u = 0.0;
                                for (int h = 0; h < tc.hidden; ++h) {
                                    const double xv = static_cast<double>(
                                        h_xf[static_cast<std::size_t>(t) * tc.hidden + h]);
                                    g += xv * w13_ref[rg * tc.hidden + h];
                                    u += xv * w13_ref[ru * tc.hidden + h];
                                }
                                const double gb = static_cast<double>(
                                    bf16_to_f32(f32_to_bf16(static_cast<float>(g))));
                                const double ub = static_cast<double>(
                                    bf16_to_f32(f32_to_bf16(static_cast<float>(u))));
                                av = silu_f64(gb) * ub;
                            }
                            act_row[static_cast<std::size_t>(i)] = static_cast<double>(
                                bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                        }
                        const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(sl)]);
                        for (int h = 0; h < tc.hidden; ++h) {
                            const std::size_t r = static_cast<std::size_t>(e) * tc.hidden + h;
                            double acc = 0.0;
                            for (int i = 0; i < tc.inter; ++i) {
                                acc += act_row[static_cast<std::size_t>(i)] * w2_ref[r * tc.inter + i];
                            }
                            ref_out[static_cast<std::size_t>(t) * tc.hidden + h] += wt * acc;
                        }
                    }
                }
                const double err = rel_l2_err(got_out, ref_out);
                if (!(err < 2e-3)) {
                    std::fprintf(stderr,
                                 "FAIL mxfp4 miss/overlap H=%d I=%d sms=%d M=%d pat=%d err=%.6f\n",
                                 tc.hidden, tc.inter, tc.sms_override, m, static_cast<int>(pat),
                                 err);
                }
                SEPPIA_TEST_CHECK(err < 2e-3);
            }
        }
    }

    // Cross-M CUDA Graph replay sharing one counter buffer (M=1 -> M=4 -> M=8 -> M=1).
    {
        LockGen gen(0x4F4DAAAAULL);
        const int hidden = 768, inter = 1024, experts = 32, top_k = 10;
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
        const auto wb = kmoe::workspace_bytes(pol, 8, 0, shape);
        DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> d_counters(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        d_counters.zero(ctx.stream.get());
        kmoe::Workspace ws{d_scratch.get(), d_scratch.bytes(), d_counters.get(), d_counters.bytes()};

        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(8) * hidden, 0.5f);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<int32_t> h_idx(8 * top_k);
        std::vector<float> h_wts(8 * top_k, 1.0f / top_k);
        for (int t = 0; t < 8; ++t) {
            for (int k = 0; k < top_k; ++k) {
                h_idx[static_cast<std::size_t>(t * top_k + k)] = (k * 3 + (t & 1)) % experts;
            }
        }
        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<int32_t> d_idx(h_idx);
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<uint16_t> d_act(static_cast<std::size_t>(8 * top_k) * inter);
        DeviceArray<float> d_out1(hidden), d_out4(4 * hidden), d_out8(8 * hidden);

        auto run_seq = [&] {
            kmoe::up(d_x.get(), 1, d_idx.get(), ex, d_act.get(), pol, ctx.stream.get(), shape,
                     nullptr, &ws);
            kmoe::down(d_act.get(), 1, d_idx.get(), d_wts.get(), ex, nullptr, nullptr, d_out1.get(),
                       nullptr, ws, pol, ctx.stream.get(), shape);
            kmoe::up(d_x.get(), 4, d_idx.get(), ex, d_act.get(), pol, ctx.stream.get(), shape,
                     nullptr, &ws);
            kmoe::down(d_act.get(), 4, d_idx.get(), d_wts.get(), ex, nullptr, nullptr, d_out4.get(),
                       nullptr, ws, pol, ctx.stream.get(), shape);
            kmoe::up(d_x.get(), 8, d_idx.get(), ex, d_act.get(), pol, ctx.stream.get(), shape,
                     nullptr, &ws);
            kmoe::down(d_act.get(), 8, d_idx.get(), d_wts.get(), ex, nullptr, nullptr, d_out8.get(),
                       nullptr, ws, pol, ctx.stream.get(), shape);
        };
        run_seq();
        ctx.sync();
        const auto ref1 = d_out1.download();
        const auto ref4 = d_out4.download();
        const auto ref8 = d_out8.download();

        cuda::Graph graph;
        graph.capture(ctx.stream.get(), run_seq);
        graph.instantiate(ctx.stream.get());
        for (int r = 0; r < 4; ++r) {
            d_out1.poison_nan(ctx.stream.get());
            d_out4.poison_nan(ctx.stream.get());
            d_out8.poison_nan(ctx.stream.get());
            graph.launch(ctx.stream.get());
            ctx.sync();
            const auto g1 = d_out1.download();
            const auto g4 = d_out4.download();
            const auto g8 = d_out8.download();
            for (std::size_t i = 0; i < ref1.size(); ++i) SEPPIA_TEST_NEAR(g1[i], ref1[i], 1e-5);
            for (std::size_t i = 0; i < ref4.size(); ++i) SEPPIA_TEST_NEAR(g4[i], ref4[i], 1e-5);
            for (std::size_t i = 0; i < ref8.size(); ++i) SEPPIA_TEST_NEAR(g8[i], ref8[i], 1e-5);
        }
    }
}

void run_decode_bench(const GpuContext& ctx) {
    struct BenchCfg {
        const char* name;
        int hidden;
        int inter;
        int experts;
        int top_k;
        weights::GateUpLayout layout;
        kmoe::MoeAct act;
        int sms_override;
        int overlap_pct;
    };
    const BenchCfg cfgs[] = {
        {"NemoChonk-sms82", 768, 4096, 128, 10, weights::GateUpLayout::nongated,
         kmoe::MoeAct::squared_relu_tanh, 82, 50},
        {"NemoChonk-native", 768, 4096, 128, 10, weights::GateUpLayout::nongated,
         kmoe::MoeAct::squared_relu_tanh, 0, 50},
        {"NemoChonk-sms188", 768, 4096, 128, 10, weights::GateUpLayout::nongated,
         kmoe::MoeAct::squared_relu_tanh, 188, 50},
        {"NemoChonk-0overlap", 768, 4096, 128, 10, weights::GateUpLayout::nongated,
         kmoe::MoeAct::squared_relu_tanh, 0, 0},
        {"Qwen4-native", 2048, 512, 128, 8, weights::GateUpLayout::split, kmoe::MoeAct::swiglu, 0,
         50},
    };
    const int ms[] = {1, 2, 3, 4, 8, 16};
    cuda::Event ev0 = cuda::Event::create(0);
    cuda::Event ev1 = cuda::Event::create(0);

    for (const BenchCfg& cfg : cfgs) {
        LockGen gen(0x4F4DDEC0ULL ^
                    static_cast<uint64_t>(cfg.hidden + cfg.inter * 3 + cfg.sms_override * 7));
        const int w13_r = kernels::w13_rows(cfg.layout, cfg.inter);
        const std::size_t one_e_up =
            static_cast<std::size_t>(w13_r) * (cfg.hidden / 32) * sizeof(kernels::BlockMXFP4);
        const std::size_t one_e_dn =
            static_cast<std::size_t>(cfg.hidden) * (cfg.inter / 32) * sizeof(kernels::BlockMXFP4);
        // Ensure total expert table exceeds max(192 MiB, 3 * L2) for Cold-L2 rotating expert sets.
        const std::size_t target_bytes =
            std::max<std::size_t>(192ULL << 20, static_cast<std::size_t>(ctx.facts.l2_bytes) * 3u);
        const int total_experts =
            std::max(cfg.experts, static_cast<int>(target_bytes / std::max(one_e_up, one_e_dn)) + 1);
        const auto h_w13 = make_mxfp4_matrix(gen, total_experts * w13_r, cfg.hidden);
        const auto h_w2 = make_mxfp4_matrix(gen, total_experts * cfg.hidden, cfg.inter);
        DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w2 = d_w2.get();
        ex.w13_format = weights::ExpertFormat::mxfp4;
        ex.w2_format = weights::ExpertFormat::mxfp4;
        ex.gate_up = cfg.layout;

        kmoe::Shape shape{};
        shape.hidden = cfg.hidden;
        shape.inter = cfg.inter;
        shape.experts = total_experts;
        shape.top_k = cfg.top_k;
        shape.softcap_act = false;
        shape.act = cfg.act;
        shape.act_clamp = (cfg.act == kmoe::MoeAct::squared_relu_tanh) ? 16.0f : 0.0f;

        kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
        if (cfg.sms_override > 0) pol.sms = cfg.sms_override;
        const auto wb = kmoe::workspace_bytes(pol, 8, 0, shape);
        DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> d_counters(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        d_counters.zero(ctx.stream.get());
        kmoe::Workspace ws{d_scratch.get(), d_scratch.bytes(), d_counters.get(), d_counters.bytes()};

        std::printf("\n=== Cold-L2 Decode Graph: %s (H=%d I=%d K=%d sms=%d ov=%d%% E_pool=%d) ===\n",
                    cfg.name, cfg.hidden, cfg.inter, cfg.top_k, pol.sms, cfg.overlap_pct,
                    total_experts);
        std::printf("  M  | uniq | up_us  | dn_us  | tot_us | eff_GBs(up/dn)\n");

        for (int m : ms) {
            if (m * cfg.top_k > kmoe::k_mxfp4_max_slots) continue;
            const int nslots = m * cfg.top_k;
            constexpr int k_rot = 8;
            std::vector<DeviceArray<int32_t>> d_idxs;
            d_idxs.reserve(k_rot);
            int uniq_cnt = 0;
            for (int r = 0; r < k_rot; ++r) {
                std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
                const int base_e = (r * (total_experts / k_rot)) % total_experts;
                const int shared_k = (cfg.top_k * cfg.overlap_pct) / 100;
                int next_u = shared_k;
                for (int t = 0; t < m; ++t) {
                    for (int k = 0; k < cfg.top_k; ++k) {
                        int rel = (k < shared_k) ? k : (next_u++);
                        h_idx[static_cast<std::size_t>(t * cfg.top_k + k)] =
                            (base_e + rel) % total_experts;
                    }
                }
                if (r == 0) {
                    std::vector<int32_t> sorted = h_idx;
                    std::sort(sorted.begin(), sorted.end());
                    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
                    uniq_cnt = static_cast<int>(sorted.size());
                }
                d_idxs.emplace_back(h_idx);
            }

            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * cfg.hidden, 0.5f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<float> d_wts(std::vector<float>(static_cast<std::size_t>(nslots),
                                                        1.0f / static_cast<float>(cfg.top_k)));
            DeviceArray<uint16_t> d_act(static_cast<std::size_t>(nslots) * cfg.inter);
            DeviceArray<float> d_out(static_cast<std::size_t>(m) * cfg.hidden);

            auto bench_graph = [&](auto&& body) -> double {
                cuda::Graph g;
                g.capture(ctx.stream.get(), [&] {
                    for (int r = 0; r < k_rot; ++r) body(d_idxs[static_cast<std::size_t>(r)].get());
                });
                g.instantiate(ctx.stream.get());
                for (int w = 0; w < 4; ++w) g.launch(ctx.stream.get());
                constexpr int k_iters = 16;
                ev0.record(ctx.stream.get());
                for (int it = 0; it < k_iters; ++it) g.launch(ctx.stream.get());
                ev1.record(ctx.stream.get());
                cuda::sync_diagnostic(ev1);
                float ms_el = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms_el, ev0.get(), ev1.get()));
                return static_cast<double>(ms_el) * 1000.0 / (k_iters * k_rot);
            };

            const double up_us = bench_graph([&](const int32_t* idp) {
                kmoe::up(d_x.get(), m, idp, ex, d_act.get(), pol, ctx.stream.get(), shape, nullptr,
                         &ws);
            });
            const double dn_us = bench_graph([&](const int32_t* idp) {
                kmoe::down(d_act.get(), m, idp, d_wts.get(), ex, nullptr, nullptr, d_out.get(),
                           nullptr, ws, pol, ctx.stream.get(), shape);
            });
            const double tot_us = bench_graph([&](const int32_t* idp) {
                kmoe::up(d_x.get(), m, idp, ex, d_act.get(), pol, ctx.stream.get(), shape, nullptr,
                         &ws);
                kmoe::down(d_act.get(), m, idp, d_wts.get(), ex, nullptr, nullptr, d_out.get(),
                           nullptr, ws, pol, ctx.stream.get(), shape);
            });
            const double up_gbs = (static_cast<double>(uniq_cnt) * one_e_up) / (up_us * 1e3);
            const double dn_gbs = (static_cast<double>(uniq_cnt) * one_e_dn) / (dn_us * 1e3);
            std::printf("  %2d | %4d | %6.1f | %6.1f | %6.1f | %6.1f / %6.1f\n", m, uniq_cnt, up_us,
                        dn_us, tot_us, up_gbs, dn_gbs);
        }
    }
}

enum class RunMode : uint8_t { test, bench, bench_decode, ncu_bf16, ncu_q8 };

void run_bench_or_ncu(const GpuContext& ctx, RunMode mode, int ncu_m, int ncu_inter,
                      bool ncu_nongated) {
    struct BenchCase {
        const char* name;
        int hidden;
        int inter;
        int experts;
        int top_k;
        weights::GateUpLayout layout;
        kmoe::MoeAct act;
        std::vector<int> ms;
    };
    std::vector<BenchCase> cases;
    if (mode == RunMode::bench) {
        cases.push_back({"NemoChonk-gated-I1536", 4096, 1536, 16, 4, weights::GateUpLayout::split,
                         kmoe::MoeAct::swiglu, {16, 64, 256, 512, 1024, 2048}});
        cases.push_back({"NemoChonk-nongated-I3072", 4096, 3072, 16, 4,
                         weights::GateUpLayout::nongated, kmoe::MoeAct::squared_relu_tanh,
                         {16, 64, 256, 512, 1024, 2048}});
        cases.push_back({"Qwen4-gated-I512", 2048, 512, 32, 8, weights::GateUpLayout::split,
                         kmoe::MoeAct::swiglu, {64, 256, 1024, 2048}});
    } else {
        cases.push_back({ncu_nongated ? "NCU-nongated" : "NCU-gated", 4096, ncu_inter, 16, 4,
                         ncu_nongated ? weights::GateUpLayout::nongated
                                      : weights::GateUpLayout::split,
                         ncu_nongated ? kmoe::MoeAct::squared_relu_tanh : kmoe::MoeAct::swiglu,
                         {ncu_m}});
    }

    const kmoe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    cuda::Event ev0 = cuda::Event::create(0);
    cuda::Event ev1 = cuda::Event::create(0);

    for (const auto& tc : cases) {
        LockGen gen(0x4F4DBECCULL ^ static_cast<uint64_t>(tc.hidden + tc.inter * 7));
        const int w13_r = kernels::w13_rows(tc.layout, tc.inter);
        const auto h_w13 = make_mxfp4_matrix(gen, tc.experts * w13_r, tc.hidden);
        const auto h_w2 = make_mxfp4_matrix(gen, tc.experts * tc.hidden, tc.inter);
        DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w2 = d_w2.get();
        ex.w13_format = weights::ExpertFormat::mxfp4;
        ex.w2_format = weights::ExpertFormat::mxfp4;
        ex.gate_up = tc.layout;

        kmoe::Shape shape{};
        shape.hidden = tc.hidden;
        shape.inter = tc.inter;
        shape.experts = tc.experts;
        shape.top_k = tc.top_k;
        shape.softcap_act = false;
        shape.act = tc.act;
        shape.act_clamp = (tc.act == kmoe::MoeAct::squared_relu_tanh) ? 16.0f : 0.0f;

        if (mode == RunMode::bench) {
            std::printf("\n=== %s (H=%d, I=%d, w13_N=%d, E=%d, K=%d) ===\n", tc.name, tc.hidden,
                        tc.inter, w13_r, tc.experts, tc.top_k);
            std::printf(
                "  M    | BF16 up/dn/tot (us)      | Q8 up/dn/tot+q (us)      | TFLOPS B->Q  | "
                "Speedup | rel_l2(up/dn)\n");
        }

        for (int tokens : tc.ms) {
            const int nslots = tokens * tc.top_k;
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * tc.hidden, 0.35f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
            for (int t = 0; t < tokens; ++t) {
                for (int k = 0; k < tc.top_k; ++k) {
                    h_idx[static_cast<std::size_t>(t * tc.top_k + k)] =
                        (t * 7 + k * 3) % tc.experts;
                }
            }

            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<int32_t> d_idx(h_idx);
            DeviceArray<uint8_t> d_rws(kmoe::route_scratch_bytes(tokens, shape));
            kmoe::Workspace rws{d_rws.get(), d_rws.bytes(), nullptr, 0};
            const kmoe::RouteWork rw = kmoe::bind_route_work(rws, tokens, shape);
            kmoe::route(d_idx.get(), tokens, rw, ctx.stream.get());

            DeviceArray<uint16_t> d_act_bf(static_cast<std::size_t>(nslots) * tc.inter);
            DeviceArray<uint16_t> d_dn_bf(static_cast<std::size_t>(nslots) * tc.hidden);
            DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(tokens) * tc.hidden);
            DeviceArray<float> d_x_ds(static_cast<std::size_t>(tokens) * (tc.hidden / 32) * 2);
            DeviceArray<uint16_t> d_act_q8(static_cast<std::size_t>(nslots) * tc.inter);
            DeviceArray<int8_t> d_act_i8(static_cast<std::size_t>(nslots) * tc.inter);
            DeviceArray<float> d_act_ds(static_cast<std::size_t>(nslots) * (tc.inter / 32) * 2);
            DeviceArray<uint16_t> d_dn_q8(static_cast<std::size_t>(nslots) * tc.hidden);

            if (mode == RunMode::ncu_bf16) {
                kmoe::wgemm_gate_up(ex, d_x.get(), tokens, rw, d_act_bf.get(), pol,
                                    ctx.stream.get());
                kmoe::wgemm_down(ex, d_act_bf.get(), tokens, rw, d_dn_bf.get(), pol,
                                 ctx.stream.get());
                ctx.sync();
                continue;
            }
            if (mode == RunMode::ncu_q8) {
                kmoe::quantize_q8(d_x.get(), tokens, tc.hidden, d_x_i8.get(), d_x_ds.get(),
                                  ctx.stream.get());
                kmoe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, rw, d_act_q8.get(),
                                       pol, ctx.stream.get());
                kmoe::quantize_q8(d_act_q8.get(), nslots, tc.inter, d_act_i8.get(), d_act_ds.get(),
                                  ctx.stream.get());
                kmoe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, rw, d_dn_q8.get(),
                                    pol, ctx.stream.get());
                ctx.sync();
                continue;
            }

            kmoe::wgemm_gate_up(ex, d_x.get(), tokens, rw, d_act_bf.get(), pol, ctx.stream.get());
            kmoe::wgemm_down(ex, d_act_bf.get(), tokens, rw, d_dn_bf.get(), pol, ctx.stream.get());
            kmoe::quantize_q8(d_x.get(), tokens, tc.hidden, d_x_i8.get(), d_x_ds.get(),
                              ctx.stream.get());
            kmoe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, rw, d_act_q8.get(), pol,
                                   ctx.stream.get());
            kmoe::quantize_q8(d_act_q8.get(), nslots, tc.inter, d_act_i8.get(), d_act_ds.get(),
                              ctx.stream.get());
            kmoe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, rw, d_dn_q8.get(), pol,
                                ctx.stream.get());
            ctx.sync();
            const auto up_m = compare_bf16(d_act_q8.download(), d_act_bf.download());
            const auto dn_m = compare_bf16(d_dn_q8.download(), d_dn_bf.download());

            auto time_us = [&](auto&& fn) -> double {
                constexpr int k_warm = 5;
                constexpr int k_iters = 20;
                for (int i = 0; i < k_warm; ++i) fn();
                ev0.record(ctx.stream.get());
                for (int i = 0; i < k_iters; ++i) fn();
                ev1.record(ctx.stream.get());
                cuda::sync_diagnostic(ev1);
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
                return static_cast<double>(ms) * 1000.0 / k_iters;
            };

            const double bf_up = time_us([&] {
                kmoe::wgemm_gate_up(ex, d_x.get(), tokens, rw, d_act_bf.get(), pol,
                                    ctx.stream.get());
            });
            const double bf_dn = time_us([&] {
                kmoe::wgemm_down(ex, d_act_bf.get(), tokens, rw, d_dn_bf.get(), pol,
                                 ctx.stream.get());
            });
            const double q8_up = time_us([&] {
                kmoe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, rw, d_act_q8.get(),
                                       pol, ctx.stream.get());
            });
            const double q8_dn = time_us([&] {
                kmoe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, rw, d_dn_q8.get(),
                                    pol, ctx.stream.get());
            });
            const double q8_tot = time_us([&] {
                kmoe::quantize_q8(d_x.get(), tokens, tc.hidden, d_x_i8.get(), d_x_ds.get(),
                                  ctx.stream.get());
                kmoe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, rw, d_act_q8.get(),
                                       pol, ctx.stream.get());
                kmoe::quantize_q8(d_act_q8.get(), nslots, tc.inter, d_act_i8.get(), d_act_ds.get(),
                                  ctx.stream.get());
                kmoe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, rw, d_dn_q8.get(),
                                    pol, ctx.stream.get());
            });
            const double bf_tot = time_us([&] {
                kmoe::wgemm_gate_up(ex, d_x.get(), tokens, rw, d_act_bf.get(), pol,
                                    ctx.stream.get());
                kmoe::wgemm_down(ex, d_act_bf.get(), tokens, rw, d_dn_bf.get(), pol,
                                 ctx.stream.get());
            });
            const double flops_up =
                2.0 * static_cast<double>(nslots) * static_cast<double>(w13_r) * tc.hidden;
            const double flops_dn =
                2.0 * static_cast<double>(nslots) * static_cast<double>(tc.hidden) * tc.inter;
            const double flops_tot = flops_up + flops_dn;
            const double tf_bf = flops_tot / (bf_tot * 1e6);
            const double tf_q8 = flops_tot / (q8_tot * 1e6);
            std::printf(
                "%5d | %6.1f / %6.1f / %6.1f | %6.1f / %6.1f / %6.1f | %5.1f->%5.1f | %5.2fx  | "
                "%.4f/%.4f\n",
                tokens, bf_up, bf_dn, bf_tot, q8_up, q8_dn, q8_tot, tf_bf, tf_q8,
                bf_tot / q8_tot, up_m.rel_l2, dn_m.rel_l2);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    RunMode mode = RunMode::test;
    bool fast = false;
    int ncu_m = 1024;
    int ncu_inter = 1536;
    bool ncu_nongated = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--fast") fast = true;
        else if (arg == "--bench") mode = RunMode::bench;
        else if (arg == "--bench-decode") mode = RunMode::bench_decode;
        else if (arg == "--ncu-bf16") mode = RunMode::ncu_bf16;
        else if (arg == "--ncu-q8") mode = RunMode::ncu_q8;
        else if (arg == "--nongated") ncu_nongated = true;
        else if (arg == "--M" && i + 1 < argc) ncu_m = std::atoi(argv[++i]);
        else if (arg == "--inter" && i + 1 < argc) ncu_inter = std::atoi(argv[++i]);
    }
    if (mode == RunMode::bench_decode) {
        GpuContext ctx;
        run_decode_bench(ctx);
        return 0;
    }
    if (mode != RunMode::test) {
        GpuContext ctx;
        run_bench_or_ncu(ctx, mode, ncu_m, ncu_inter, ncu_nongated);
        return 0;
    }
    return seppia::test::run("kernels_moe_mxfp4", [fast] {
        GpuContext ctx;
        run_decode_case(ctx, 768, 512, 64, 10, weights::GateUpLayout::nongated,
                        kmoe::MoeAct::squared_relu_tanh, 16.0f, {1, 2, 3, 4, 8, 16}, true, true);
        run_decode_case(ctx, 768, 512, 16, 16, weights::GateUpLayout::nongated,
                        kmoe::MoeAct::squared_relu_tanh, 16.0f, {1, 8}, false, false);
        run_decode_case(ctx, 512, 256, 16, 4, weights::GateUpLayout::split, kmoe::MoeAct::swiglu,
                        0.0f, {1, 4, 7}, true, false);
        run_decode_case(ctx, 512, 256, 16, 4, weights::GateUpLayout::interleaved,
                        kmoe::MoeAct::swiglu, 0.0f, {1, 4}, true, false);
        test_decode_misses_and_overlap(ctx);
        test_graph_replay_split_u4(ctx);
        test_wgemm_mxfp4_prefill(ctx);
        const std::vector<int> ms_small = fast ? std::vector<int>{16, 64}
                                               : std::vector<int>{16, 64, 256, 1024};
        run_q8_prefill_case(ctx, 512, 256, 8, 4, weights::GateUpLayout::split, kmoe::MoeAct::swiglu,
                            false, 0.0f, 0.0f, ms_small, true);
        run_q8_prefill_case(ctx, 512, 256, 8, 4, weights::GateUpLayout::interleaved,
                            kmoe::MoeAct::swiglu, true, 0.0f, 0.0f, {16, 64}, false);
        run_q8_prefill_case(ctx, 512, 256, 8, 4, weights::GateUpLayout::split, kmoe::MoeAct::swiglu,
                            false, 7.0f, 0.0f, {64}, false);
        run_q8_prefill_case(ctx, 512, 256, 8, 4, weights::GateUpLayout::nongated,
                            kmoe::MoeAct::squared_relu_tanh, false, 0.0f, 16.0f, ms_small, true);
        if (!fast) {
            run_q8_prefill_case(ctx, 2048, 512, 16, 4, weights::GateUpLayout::split,
                                kmoe::MoeAct::swiglu, false, 0.0f, 0.0f, {64, 1024}, false);
            run_q8_prefill_case(ctx, 4096, 1536, 8, 4, weights::GateUpLayout::split,
                                kmoe::MoeAct::swiglu, false, 0.0f, 0.0f, {16, 64, 256, 1024, 2048},
                                false);
            run_q8_prefill_case(ctx, 4096, 1536, 8, 4, weights::GateUpLayout::nongated,
                                kmoe::MoeAct::squared_relu_tanh, false, 0.0f, 16.0f,
                                {64, 1024, 2048}, false);
        }
        test_nn_moe_prefill_dispatch(ctx);
        test_unhappy_paths(ctx);
    });
}
