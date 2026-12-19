#include "l0_common.h"

#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kdense = seppia::kernels::dense;
namespace kmoe = seppia::kernels::moe;

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

double softplus_sqrt_f64(double x) noexcept {
    const double sp = x > 20.0 ? x : std::log1p(std::exp(x));
    return std::sqrt(sp);
}

void ref_topk_row(const float* logits, const float* bias, int experts, int top_k,
                  RouterScore score, float scale, std::vector<int32_t>& out_idx,
                  std::vector<float>& out_wts) {
    std::vector<double> key(static_cast<std::size_t>(experts));
    std::vector<double> raw_w(static_cast<std::size_t>(experts));
    if (score == RouterScore::softmax) {
        double mx = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < experts; ++e) {
            if (std::isfinite(logits[e])) mx = std::max(mx, static_cast<double>(logits[e]));
        }
        double tot = 0.0;
        for (int e = 0; e < experts; ++e) {
            if (std::isfinite(logits[e]) && std::isfinite(mx)) {
                const double p = std::exp(static_cast<double>(logits[e]) - mx);
                raw_w[e] = std::isfinite(p) ? p : 0.0;
                tot += raw_w[e];
            } else {
                raw_w[e] = 0.0;
            }
        }
        const double inv = (tot > 0.0 && std::isfinite(tot)) ? (1.0 / tot) : 0.0;
        for (int e = 0; e < experts; ++e) {
            if (std::isfinite(logits[e]) && std::isfinite(mx)) {
                raw_w[e] *= inv;
                key[e] = raw_w[e];
            } else {
                raw_w[e] = 0.0;
                key[e] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    } else {
        for (int e = 0; e < experts; ++e) {
            const double l = static_cast<double>(logits[e]);
            const double b = bias != nullptr ? static_cast<double>(bias[e]) : 0.0;
            const double raw_s =
                (score == RouterScore::softplus_sqrt) ? softplus_sqrt_f64(l) : sigmoid_f64(l);
            const bool valid_s = !std::isnan(l) && std::isfinite(raw_s);
            const double s = valid_s ? raw_s : 0.0;
            const double sel =
                (score == RouterScore::normalized_sigmoid_logit_bias) ? l : s;
            const double k = sel + b;
            key[e] = (valid_s && !std::isnan(k)) ? k : std::numeric_limits<double>::quiet_NaN();
            raw_w[e] = s;
        }
    }

    std::vector<int> order(static_cast<std::size_t>(experts));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const bool na = std::isnan(key[a]);
        const bool nb = std::isnan(key[b]);
        if (na != nb) return !na;
        if (na && nb) return a < b;
        if (key[a] != key[b]) return key[a] > key[b];
        return a < b;
    });

    out_idx.resize(static_cast<std::size_t>(top_k));
    out_wts.resize(static_cast<std::size_t>(top_k));
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) {
        out_idx[k] = order[k];
        sum += raw_w[out_idx[k]];
    }
    double mult = 0.0;
    if (score == RouterScore::softmax) {
        mult = sum > 0.0 ? (static_cast<double>(scale) / sum) : 0.0;
    } else if (score == RouterScore::sigmoid) {
        mult = (static_cast<double>(top_k) * static_cast<double>(scale)) / (sum + 1e-20);
    } else {
        mult = static_cast<double>(scale) / (sum + 1e-20);
    }
    for (int k = 0; k < top_k; ++k) {
        out_wts[k] = static_cast<float>(raw_w[out_idx[k]] * mult);
    }
}

void test_standalone_topk_edge_cases(const GpuContext& ctx) {
    const RouterScore scores[] = {
        RouterScore::sigmoid,
        RouterScore::softmax,
        RouterScore::softplus_sqrt,
        RouterScore::normalized_sigmoid_score_bias,
        RouterScore::normalized_sigmoid_logit_bias,
    };
    for (RouterScore sc : scores) {
        for (int experts : {13, 128, 250, 512, 1024}) {
            const int top_k = std::min(10, experts);
            const int m = 4;
            LockGen gen(0x709C0001ULL ^ static_cast<uint64_t>(experts * 31 + static_cast<int>(sc)));
            std::vector<float> h_logits(static_cast<std::size_t>(m) * experts);
            std::vector<float> h_bias(static_cast<std::size_t>(experts));
            for (int e = 0; e < experts; ++e) h_bias[e] = 0.15f * gen.unit();
            for (int r = 0; r < m; ++r) {
                for (int e = 0; e < experts; ++e) {
                    h_logits[static_cast<std::size_t>(r) * experts + e] = 2.0f * gen.unit();
                }
            }
            if (experts >= 512) {
                h_logits[0 * experts + 7] = 5.0f;
                h_logits[0 * experts + 263] = 5.0f;
                h_bias[7] = 0.0f;
                h_bias[263] = 0.0f;
                h_logits[1 * experts + 0] = std::numeric_limits<float>::quiet_NaN();
                h_logits[1 * experts + 256] = -0.0f;
                h_logits[1 * experts + 511] = +0.0f;
                for (int e = 0; e < experts; ++e) {
                    h_logits[2 * experts + e] = -5.0f - 0.001f * static_cast<float>(e);
                }
                h_logits[3 * experts + 11] = std::numeric_limits<float>::infinity();
                h_logits[3 * experts + 267] = -std::numeric_limits<float>::infinity();
            }

            DeviceArray<float> d_logits(h_logits);
            DeviceArray<float> d_bias(h_bias);
            DeviceArray<int32_t> d_idx(static_cast<std::size_t>(m) * top_k);
            DeviceArray<float> d_wts(static_cast<std::size_t>(m) * top_k);
            DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(experts));
            d_cnt.zero(ctx.stream.get());

            kmoe::Shape shape{};
            shape.hidden = 256;
            shape.inter = 256;
            shape.experts = experts;
            shape.top_k = top_k;
            const float* bias_ptr = (sc == RouterScore::softmax) ? nullptr : d_bias.get();
            const float* h_bias_ptr = (sc == RouterScore::softmax) ? nullptr : h_bias.data();
            const float scale = (sc == RouterScore::normalized_sigmoid_score_bias) ? 2.5f : 1.0f;
            kmoe::topk(d_logits.get(), bias_ptr, m, d_idx.get(), d_wts.get(), d_cnt.get(),
                       ctx.stream.get(), shape, sc, scale);
            ctx.sync();

            const auto got_idx = d_idx.download();
            const auto got_wts = d_wts.download();
            for (int r = 0; r < m; ++r) {
                std::vector<int32_t> ref_i;
                std::vector<float> ref_w;
                ref_topk_row(h_logits.data() + static_cast<std::size_t>(r) * experts, h_bias_ptr,
                             experts, top_k, sc, scale, ref_i, ref_w);
                for (int k = 0; k < top_k; ++k) {
                    SEPPIA_TEST_EQ(got_idx[static_cast<std::size_t>(r) * top_k + k], ref_i[k]);
                    SEPPIA_TEST_NEAR(got_wts[static_cast<std::size_t>(r) * top_k + k], ref_w[k],
                                     2e-5);
                }
            }
        }
    }
}

void test_fused_router_and_graph_28_calls(const GpuContext& ctx) {
    const RouterScore scores[] = {
        RouterScore::sigmoid,
        RouterScore::softmax,
        RouterScore::softplus_sqrt,
        RouterScore::normalized_sigmoid_score_bias,
        RouterScore::normalized_sigmoid_logit_bias,
    };

    for (int hidden : {768, 6144}) {
        const int experts = 512;
        const int top_k = 10;
        LockGen gen(0xA0B10001ULL ^ static_cast<uint64_t>(hidden));
        const auto h_wf = gen.vec_bf16(static_cast<std::size_t>(experts) * hidden, 0.25f);
        std::vector<uint16_t> h_wb(h_wf.size());
        for (std::size_t i = 0; i < h_wf.size(); ++i) h_wb[i] = f32_to_bf16(h_wf[i]);
        std::vector<float> h_bias(experts);
        for (int e = 0; e < experts; ++e) h_bias[e] = 0.05f * gen.unit();

        DeviceArray<uint16_t> d_w(h_wb);
        DeviceArray<float> d_bias(h_bias);
        DeviceArray<float> d_ws_logits(static_cast<std::size_t>(8) * experts);
        DeviceArray<uint32_t> d_ws_cnt(16);
        d_ws_cnt.zero(ctx.stream.get());

        for (int m : {1, 2, 4, 8}) {
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.5f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<int32_t> d_idx(static_cast<std::size_t>(m) * top_k);
            DeviceArray<float> d_wts(static_cast<std::size_t>(m) * top_k);

            std::vector<float> ref_logits(static_cast<std::size_t>(m) * experts, 0.0f);
            for (int r = 0; r < m; ++r) {
                for (int e = 0; e < experts; ++e) {
                    double acc = 0.0;
                    for (int h = 0; h < hidden; ++h) {
                        acc += static_cast<double>(h_xf[static_cast<std::size_t>(r) * hidden + h]) *
                               static_cast<double>(h_wf[static_cast<std::size_t>(e) * hidden + h]);
                    }
                    ref_logits[static_cast<std::size_t>(r) * experts + e] = static_cast<float>(acc);
                }
            }

            for (RouterScore sc : scores) {
                if (hidden == 6144 && m != 1 && sc != RouterScore::normalized_sigmoid_score_bias) {
                    continue;
                }
                kdense::Router args{};
                args.x_bf16 = d_x.get();
                args.m = m;
                args.w_bf16 = d_w.get();
                args.bias = (sc == RouterScore::softmax) ? nullptr : d_bias.get();
                args.idx = d_idx.get();
                args.wts = d_wts.get();
                args.hidden = hidden;
                args.experts = experts;
                args.top_k = top_k;
                args.workspace = kdense::Workspace{
                    d_ws_logits.get(), d_ws_logits.bytes(), d_ws_cnt.get(), d_ws_cnt.bytes()};
                args.score = sc;
                args.routed_scaling_factor = 1.5f;

                kdense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
                ctx.sync();

                const auto got_idx = d_idx.download();
                const auto got_wts = d_wts.download();
                for (int r = 0; r < m; ++r) {
                    std::vector<int32_t> ref_i;
                    std::vector<float> ref_w;
                    ref_topk_row(ref_logits.data() + static_cast<std::size_t>(r) * experts,
                                 h_bias.data(), experts, top_k, sc, 1.5f, ref_i, ref_w);
                    for (int k = 0; k < top_k; ++k) {
                        SEPPIA_TEST_EQ(got_idx[static_cast<std::size_t>(r) * top_k + k], ref_i[k]);
                        SEPPIA_TEST_NEAR(got_wts[static_cast<std::size_t>(r) * top_k + k], ref_w[k],
                                         5e-4);
                    }
                }
            }
        }
    }

    const int hidden = 768;
    const int experts = 512;
    const int top_k = 10;
    LockGen gen(0x28282828ULL);
    const auto h_wf = gen.vec_bf16(static_cast<std::size_t>(experts) * hidden, 0.25f);
    std::vector<uint16_t> h_wb(h_wf.size());
    for (std::size_t i = 0; i < h_wf.size(); ++i) h_wb[i] = f32_to_bf16(h_wf[i]);
    const auto h_xf = gen.vec_bf16(hidden, 0.5f);
    std::vector<uint16_t> h_xb(hidden);
    for (int i = 0; i < hidden; ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    std::vector<float> h_bias(experts, 0.0f);

    DeviceArray<uint16_t> d_w(h_wb), d_x(h_xb);
    DeviceArray<float> d_bias(h_bias);
    DeviceArray<float> d_ws_logits(experts);
    DeviceArray<uint32_t> d_ws_cnt(1);
    d_ws_cnt.zero(ctx.stream.get());
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(28) * top_k);
    DeviceArray<float> d_wts(static_cast<std::size_t>(28) * top_k);

    cuda::Graph graph;
    graph.capture(ctx.stream.get(), [&] {
        for (int l = 0; l < 28; ++l) {
            kdense::Router args{};
            args.x_bf16 = d_x.get();
            args.m = 1;
            args.w_bf16 = d_w.get();
            args.bias = d_bias.get();
            args.idx = d_idx.get() + l * top_k;
            args.wts = d_wts.get() + l * top_k;
            args.hidden = hidden;
            args.experts = experts;
            args.top_k = top_k;
            args.workspace = kdense::Workspace{
                d_ws_logits.get(), d_ws_logits.bytes(), d_ws_cnt.get(), d_ws_cnt.bytes()};
            args.score = RouterScore::normalized_sigmoid_score_bias;
            args.routed_scaling_factor = 1.0f;
            kdense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
        }
    });
    graph.instantiate(ctx.stream.get());
    for (int rep = 0; rep < 3; ++rep) {
        graph.launch(ctx.stream.get());
        ctx.sync();
        const auto got_idx = d_idx.download();
        const auto got_wts = d_wts.download();
        for (int l = 1; l < 28; ++l) {
            for (int k = 0; k < top_k; ++k) {
                SEPPIA_TEST_EQ(got_idx[l * top_k + k], got_idx[k]);
                SEPPIA_TEST_NEAR(got_wts[l * top_k + k], got_wts[k], 1e-6);
            }
        }
    }
    const auto final_cnt = d_ws_cnt.download();
    SEPPIA_TEST_EQ(final_cnt[0], 0u);
}

void test_exhaustive_topk_bit_exact(const GpuContext& ctx) {
    const int expert_counts[] = {1, 13, 31, 32, 64, 128, 256, 512, 768, 1024, 1025, 2048};
    const int top_ks[] = {1, 2, 4, 6, 8, 10, 16, 24, 32};
    const int ms[] = {1, 4, 16, 128};
    const RouterScore scores[] = {
        RouterScore::normalized_sigmoid_score_bias,
        RouterScore::softmax,
        RouterScore::normalized_sigmoid_logit_bias,
    };

    for (int experts : expert_counts) {
        const std::size_t max_rows = (experts <= 1024) ? 128 : 4;
        for (int top_k : top_ks) {
            if (top_k > experts) continue;
            if (experts > 1024 && top_k != 1 && top_k != 10 && top_k != 16) continue;
            for (int m : ms) {
                if (static_cast<std::size_t>(m) > max_rows) continue;
                if (m == 128 && top_k != 8 && top_k != 10 && top_k != 16) continue;
                const RouterScore sc =
                    scores[(static_cast<std::size_t>(experts) + static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(m)) %
                           3];
                const bool zero_bias_case = ((experts + top_k) & 1) == 0;
                LockGen gen(0xBEEF0001ULL ^ static_cast<uint64_t>(experts * 131 + top_k * 17 + m));
                std::vector<float> h_logits(static_cast<std::size_t>(m) * experts);
                std::vector<float> h_bias(static_cast<std::size_t>(experts), 0.0f);
                if (!zero_bias_case) {
                    for (int e = 0; e < experts; ++e) {
                        h_bias[e] = (e % 5 == 0) ? 0.0f : 0.125f * gen.unit();
                    }
                }
                const int tie_ids[] = {0, 3, 31, 32, 35, experts - 1};
                for (int idx : tie_ids) {
                    if (idx >= 0 && idx < experts) h_bias[idx] = 0.0f;
                }
                for (int r = 0; r < m; ++r) {
                    float* row = h_logits.data() + static_cast<std::size_t>(r) * experts;
                    if (r == 1) {
                        for (int e = 0; e < experts; ++e) {
                            row[e] = zero_bias_case ? ((e & 1) == 0 ? -0.0f : +0.0f) : 1.25f;
                        }
                    } else if (r == 2) {
                        for (int e = 0; e < experts; ++e) {
                            const int tag = e & 7;
                            if (tag == 0) row[e] = -1e30f;
                            else if (tag == 1) row[e] = 1e30f;
                            else if (tag == 2) row[e] = -0.0f;
                            else if (tag == 3) row[e] = +0.0f;
                            else if (tag == 4) row[e] = -std::numeric_limits<float>::infinity();
                            else if (tag == 5) row[e] = std::numeric_limits<float>::infinity();
                            else if (tag == 6) row[e] = std::numeric_limits<float>::quiet_NaN();
                            else row[e] = -2.5f;
                        }
                    } else if (r == 3) {
                        std::fill(row, row + experts, std::numeric_limits<float>::quiet_NaN());
                    } else {
                        for (int e = 0; e < experts; ++e) {
                            row[e] = std::round(gen.unit() * 16.0f) * 0.25f;
                        }
                        for (int idx : tie_ids) {
                            if (idx >= 0 && idx < experts) row[idx] = 6.0f;
                        }
                    }
                }

                DeviceArray<float> d_logits(h_logits);
                DeviceArray<float> d_bias(h_bias);
                DeviceArray<int32_t> d_idx(static_cast<std::size_t>(m) * top_k);
                DeviceArray<float> d_wts(static_cast<std::size_t>(m) * top_k);
                DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(experts));
                d_cnt.zero(ctx.stream.get());

                kmoe::Shape shape{};
                shape.hidden = 256;
                shape.inter = 256;
                shape.experts = experts;
                shape.top_k = top_k;
                const float* bias_ptr = (sc == RouterScore::softmax) ? nullptr : d_bias.get();
                const float* h_bias_ptr = (sc == RouterScore::softmax) ? nullptr : h_bias.data();
                const float scale = (sc == RouterScore::normalized_sigmoid_score_bias) ? 1.75f : 1.0f;
                kmoe::topk(d_logits.get(), bias_ptr, m, d_idx.get(), d_wts.get(), d_cnt.get(),
                           ctx.stream.get(), shape, sc, scale);
                ctx.sync();

                const auto got_idx = d_idx.download();
                const auto got_wts = d_wts.download();
                const auto got_cnt = d_cnt.download();
                std::vector<int32_t> ref_cnt(static_cast<std::size_t>(experts), 0);
                for (int r = 0; r < m; ++r) {
                    std::vector<int32_t> ref_i;
                    std::vector<float> ref_w;
                    ref_topk_row(h_logits.data() + static_cast<std::size_t>(r) * experts,
                                 h_bias_ptr, experts, top_k, sc, scale, ref_i, ref_w);
                    for (int k = 0; k < top_k; ++k) {
                        const int32_t gi = got_idx[static_cast<std::size_t>(r) * top_k + k];
                        SEPPIA_TEST_EQ(gi, ref_i[k]);
                        SEPPIA_TEST_NEAR(got_wts[static_cast<std::size_t>(r) * top_k + k], ref_w[k],
                                         2e-5);
                        ref_cnt[static_cast<std::size_t>(ref_i[k])] += 1;
                    }
                }
                for (int e = 0; e < experts; ++e) {
                    SEPPIA_TEST_EQ(got_cnt[static_cast<std::size_t>(e)],
                                   ref_cnt[static_cast<std::size_t>(e)]);
                }
            }
        }
    }

    DeviceArray<float> d_dummy_logits(std::vector<float>(8, 0.0f));
    DeviceArray<int32_t> d_dummy_idx(8);
    DeviceArray<float> d_dummy_wts(8);
    kmoe::Shape invalid_shape{};
    invalid_shape.hidden = 256;
    invalid_shape.inter = 256;
    invalid_shape.experts = 4;
    for (int bad_top_k : {0, 5}) {
        invalid_shape.top_k = bad_top_k;
        bool threw = false;
        try {
            kmoe::topk(d_dummy_logits.get(), nullptr, 1, d_dummy_idx.get(), d_dummy_wts.get(),
                       nullptr, ctx.stream.get(), invalid_shape, RouterScore::softmax, 1.0f);
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_dense_router_fused", [] {
        GpuContext ctx;
        test_standalone_topk_edge_cases(ctx);
        test_exhaustive_topk_bit_exact(ctx);
        test_fused_router_and_graph_28_calls(ctx);
    });
}
