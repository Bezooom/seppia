#include "l0_common.h"

#include "kernels/blas/blas.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/norm/norm.h"
#include "models/common/pruned_head.h"
#include "nn/linear.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kblas = seppia::kernels::blas;
namespace kdense = seppia::kernels::dense;
namespace knorm = seppia::kernels::norm;
namespace kpruned = seppia::kernels::head::pruned;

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

void make_split_q8_0(LockGen& gen, int rows, int cols, std::vector<int8_t>& qs,
                     std::vector<uint16_t>& scales, std::vector<double>& ref_f64) {
    const int nb = cols / 32;
    qs.resize(static_cast<std::size_t>(rows) * cols);
    scales.resize(static_cast<std::size_t>(rows) * nb);
    ref_f64.resize(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float sc = 0.01f * (1.0f + std::fabs(gen.unit()));
            const uint16_t sc16 = f32_to_f16(sc);
            scales[static_cast<std::size_t>(r) * nb + b] = sc16;
            const double d = static_cast<double>(f16_to_f32(sc16));
            for (int i = 0; i < 32; ++i) {
                const int8_t q = static_cast<int8_t>(static_cast<int>(gen.next() % 251u) - 125);
                qs[static_cast<std::size_t>(r) * cols + b * 32 + i] = q;
                ref_f64[static_cast<std::size_t>(r) * cols + b * 32 + i] =
                    d * static_cast<double>(q);
            }
        }
    }
}

void test_rms_norm_f32_to_bf16_and_sqrelu_tanh(const GpuContext& ctx) {
    LockGen gen(0x90010001ULL);
    const int rows = 7;
    const int cols = 768;
    const float eps = 1e-6f;
    std::vector<float> h_x(static_cast<std::size_t>(rows) * cols);
    std::vector<float> h_w(cols);
    for (float& v : h_x) v = 2.0f * gen.unit();
    for (float& v : h_w) v = 0.5f + gen.unit();

    DeviceArray<float> d_x(h_x), d_w(h_w);
    DeviceArray<__nv_bfloat16> d_out(h_x.size());
    knorm::rms_norm(d_x.get(), d_w.get(), rows, cols, eps, d_out.get(), ctx.stream.get());
    ctx.sync();
    const auto got = d_out.download();

    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double xv = static_cast<double>(h_x[static_cast<std::size_t>(r) * cols + c]);
            ss += xv * xv;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(cols) + static_cast<double>(eps));
        for (int c = 0; c < cols; ++c) {
            const double want = static_cast<double>(h_x[static_cast<std::size_t>(r) * cols + c]) *
                                inv * static_cast<double>(h_w[c]);
            SEPPIA_TEST_NEAR(__bfloat162float(got[static_cast<std::size_t>(r) * cols + c]), want,
                             2e-2);
        }
    }

    std::vector<float> h_act = {-3.0f, -0.5f, 0.0f, 0.5f, 2.0f, 5.0f, 10.0f};
    std::vector<__nv_bfloat16> h_act_bf(h_act.size());
    for (std::size_t i = 0; i < h_act.size(); ++i) h_act_bf[i] = __float2bfloat16(h_act[i]);
    DeviceArray<float> d_af(h_act);
    DeviceArray<__nv_bfloat16> d_ab(h_act_bf);
    knorm::squared_relu_tanh(d_af.get(), h_act.size(), 16.0f, ctx.stream.get());
    knorm::squared_relu_tanh(d_ab.get(), h_act_bf.size(), 16.0f, ctx.stream.get());
    ctx.sync();
    const auto gf = d_af.download();
    const auto gb = d_ab.download();
    for (std::size_t i = 0; i < h_act.size(); ++i) {
        const double x = static_cast<double>(h_act[i]);
        const double t = 16.0 * std::tanh(x / 16.0);
        const double r = t > 0.0 ? t : 0.0;
        const double want = r * r;
        SEPPIA_TEST_NEAR(gf[i], want, 1e-5);
        SEPPIA_TEST_NEAR(__bfloat162float(gb[i]), want, 0.25);
    }
}

void test_strided_batched_f32_gemm(const GpuContext& ctx) {
    LockGen gen(0xB1A50001ULL);
    const int batch = 5;
    const int m = 19;
    const int n = 23;
    const int k = 17;
    DeviceArray<uint8_t> d_ws(std::size_t{4} << 20);

    for (bool trans_a : {false, true}) {
        for (bool trans_b : {false, true}) {
            for (float beta : {0.0f, 0.5f}) {
                const int a_rows = trans_a ? k : m;
                const int a_cols = trans_a ? m : k;
                const int b_rows = trans_b ? n : k;
                const int b_cols = trans_b ? k : n;
                const int64_t sa = static_cast<int64_t>(a_rows) * a_cols;
                const int64_t sb = static_cast<int64_t>(b_rows) * b_cols;
                const int64_t sc = static_cast<int64_t>(m) * n;

                std::vector<float> h_a(static_cast<std::size_t>(batch) * sa);
                std::vector<float> h_b(static_cast<std::size_t>(batch) * sb);
                std::vector<float> h_c(static_cast<std::size_t>(batch) * sc);
                for (float& v : h_a) v = gen.unit();
                for (float& v : h_b) v = gen.unit();
                for (float& v : h_c) v = gen.unit();

                DeviceArray<float> d_a(h_a), d_b(h_b), d_c(h_c);
                const float alpha = 1.25f;
                for (int rep = 0; rep < 2; ++rep) {
                    d_c.upload(h_c);
                    kblas::f32_gemm_strided_batched(
                        d_a.get(), a_cols, sa, trans_a, d_b.get(), b_cols, sb, trans_b, d_c.get(),
                        n, sc, m, n, k, batch, alpha, beta, false, d_ws.get(), d_ws.bytes(),
                        ctx.stream.get());
                    ctx.sync();
                }
                const auto got = d_c.download();

                std::vector<double> ref(static_cast<std::size_t>(batch) * sc, 0.0);
                for (int bi = 0; bi < batch; ++bi) {
                    for (int r = 0; r < m; ++r) {
                        for (int c = 0; c < n; ++c) {
                            double acc = 0.0;
                            for (int kk = 0; kk < k; ++kk) {
                                const double av = static_cast<double>(
                                    trans_a ? h_a[bi * sa + kk * m + r] : h_a[bi * sa + r * k + kk]);
                                const double bv = static_cast<double>(
                                    trans_b ? h_b[bi * sb + c * k + kk] : h_b[bi * sb + kk * n + c]);
                                acc += av * bv;
                            }
                            ref[bi * sc + r * n + c] =
                                static_cast<double>(alpha) * acc +
                                static_cast<double>(beta) * static_cast<double>(h_c[bi * sc + r * n + c]);
                        }
                    }
                }
                SEPPIA_TEST_CHECK(rel_l2_err(got, ref) < 1e-5);
            }
        }
    }
}

void test_smallk_q8_and_caller_owned_prepared_graph(const GpuContext& ctx) {
    LockGen gen(0xC8001234ULL);
    for (int cols : {384, 768, 1024, 3072}) {
        const int rows = 256;
        std::vector<int8_t> h_qs;
        std::vector<uint16_t> h_sc;
        std::vector<double> w_ref;
        make_split_q8_0(gen, rows, cols, h_qs, h_sc, w_ref);
        DeviceArray<int8_t> d_qs(h_qs);
        DeviceArray<uint16_t> d_sc(h_sc);

        weights::Dense w{};
        w.data = d_qs.get();
        w.scales = d_sc.get();
        w.rows = rows;
        w.cols = cols;
        w.group_elems = 32;
        w.format = weights::DenseFormat::q8_0;

        for (int m : {1, 4}) {
            auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * cols, 0.7f);
            if (cols == 384 && m == 1) {
                for (int i = 0; i < 32; ++i) h_xf[i] = 0.0f;
            }
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(m) * rows);

            DeviceArray<uint8_t> d_q8(kdense::q8_1_scratch_bytes(m, cols));
            const kdense::Q8Scratch q8 = kdense::bind_q8_1_scratch(d_q8.get(), d_q8.bytes(), m, cols);
            SEPPIA_TEST_CHECK(q8.qs != nullptr && q8.ds != nullptr);

            auto run_once = [&] {
                kdense::gemv_bf16(d_x.get(), m, cols, w, d_out.get(), ctx.facts, ctx.paths,
                                  ctx.stream.get());
            };
            run_once();
            ctx.sync();
            const auto got_u16 = d_out.download();

            std::vector<double> ref(static_cast<std::size_t>(m) * rows, 0.0);
            for (int r = 0; r < m; ++r) {
                for (int o = 0; o < rows; ++o) {
                    double acc = 0.0;
                    for (int c = 0; c < cols; ++c) {
                        acc += static_cast<double>(h_xf[static_cast<std::size_t>(r) * cols + c]) *
                               w_ref[static_cast<std::size_t>(o) * cols + c];
                    }
                    ref[static_cast<std::size_t>(r) * rows + o] = acc;
                }
            }
            std::vector<float> got(got_u16.size());
            for (std::size_t i = 0; i < got_u16.size(); ++i) got[i] = bf16_to_f32(got_u16[i]);
            SEPPIA_TEST_CHECK(rel_l2_err(got, ref) < 1.5e-2);

            nn::Linear lin{};
            lin.w = w;
            lin.facts = &ctx.facts;
            lin.paths = &ctx.paths;
            nn::Ctx meas_ctx = nn::Ctx::measure();
            lin.forward(
                meas_ctx,
                nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                                                m, cols},
                nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out.get()), m, rows});
            SEPPIA_TEST_EQ(meas_ctx.peak_bytes, std::size_t{0});
            DeviceArray<uint8_t> d_lin_ws(256);
            nn::Ctx lin_ctx = nn::Ctx::over(d_lin_ws.get(), d_lin_ws.bytes(), ctx.stream.get());
            d_out.poison(0xA5, ctx.stream.get());
            lin.forward(
                lin_ctx,
                nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                                                m, cols},
                nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out.get()), m, rows});
            ctx.sync();
            const auto got_lin_u16 = d_out.download();
            for (std::size_t i = 0; i < got_lin_u16.size(); ++i) {
                SEPPIA_TEST_EQ(got_lin_u16[i], got_u16[i]);
            }

            if (cols == 768 && m == 1) {
                cuda::Graph graph;
                graph.capture(ctx.stream.get(), [&] {
                    kdense::prepare_q8_1(d_x.get(), 1, cols, false, ctx.stream.get(), 0);
                    const auto g_q8 = kdense::q8_1_scratch(0);
                    kdense::gemv_bf16_prepared(d_x.get(), 1, cols, w, d_out.get(), g_q8, ctx.facts,
                                               ctx.paths, ctx.stream.get());
                });
                graph.instantiate(ctx.stream.get());
                d_out.poison(0xA5, ctx.stream.get());
                graph.launch(ctx.stream.get());
                ctx.sync();
                const auto got_g = d_out.download();
                for (std::size_t i = 0; i < got_g.size(); ++i) {
                    SEPPIA_TEST_EQ(got_g[i], got_u16[i]);
                }
            }
        }
    }
}

void test_pruned_head_split_q8_0(const GpuContext& ctx) {
    LockGen gen(0x9A800001ULL);
    const int vocab = 1024;
    const int hidden = 512;
    const int top_k = 16;
    std::vector<int8_t> h_qs;
    std::vector<uint16_t> h_sc;
    std::vector<double> w_ref;
    make_split_q8_0(gen, vocab, hidden, h_qs, h_sc, w_ref);
    DeviceArray<int8_t> d_qs(h_qs);
    DeviceArray<uint16_t> d_sc(h_sc);

    weights::Dense w{};
    w.data = d_qs.get();
    w.scales = d_sc.get();
    w.rows = vocab;
    w.cols = hidden;
    w.group_elems = 32;
    w.format = weights::DenseFormat::q8_0;
    SEPPIA_TEST_CHECK(model::PrunedHead::supports(w));

    model::PrunedHead head{};
    const bool ok = head.init(w, vocab, ctx.facts, ctx.stream.get(), 0, "pruned_head test");
    ctx.sync();
    SEPPIA_TEST_CHECK(ok && head.ready);

    const auto h_xf = gen.vec_bf16(hidden, 0.5f);
    std::vector<uint16_t> h_xb(hidden);
    for (int i = 0; i < hidden; ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    DeviceArray<uint16_t> d_x(h_xb);
    DeviceArray<int32_t> d_ids(top_k);
    DeviceArray<float> d_vals(top_k);

    kpruned::topk(d_x.get(), 1, top_k, head.weights, head.index, d_ids.get(), d_vals.get(),
                  head.ws, ctx.stream.get(), nullptr, false);
    ctx.sync();
    const auto got_ids = d_ids.download();
    const auto got_vals = d_vals.download();

    std::vector<std::pair<double, int>> full(vocab);
    for (int v = 0; v < vocab; ++v) {
        double acc = 0.0;
        for (int h = 0; h < hidden; ++h) {
            acc += static_cast<double>(h_xf[h]) * w_ref[static_cast<std::size_t>(v) * hidden + h];
        }
        full[v] = {acc, v};
    }
    std::partial_sort(full.begin(), full.begin() + top_k, full.end(),
                      [](const auto& a, const auto& b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
    SEPPIA_TEST_EQ(got_ids[0], full[0].second);
    SEPPIA_TEST_NEAR(got_vals[0], full[0].first, 1e-2);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_q8_fusion_and_pruned", [] {
        GpuContext ctx;
        test_rms_norm_f32_to_bf16_and_sqrelu_tanh(ctx);
        test_strided_batched_f32_gemm(ctx);
        test_smallk_q8_and_caller_owned_prepared_graph(ctx);
        test_pruned_head_split_q8_0(ctx);
    });
}
