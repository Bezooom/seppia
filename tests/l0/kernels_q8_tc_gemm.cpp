#include "l0_quant_helpers.h"

#include "core/convert.h"
#include "kernels/dense/dense.h"
#include "nn/ctx.h"
#include "nn/linear.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace dense = seppia::kernels::dense;

namespace {

weights::Dense pack_split_q8(const DenseMat& mat, DeviceArray<uint8_t>& d_q,
                             DeviceArray<uint16_t>& d_sc) {
    const int nb = mat.cols / 32;
    std::vector<uint8_t> q(sz(mat.rows, mat.cols));
    std::vector<uint16_t> sc(sz(mat.rows, nb));
    for (int r = 0; r < mat.rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = mat.raw_host.data() + (sz(r, nb) + sz(b)) * std::size_t{34};
            std::memcpy(&sc[sz(r, nb) + sz(b)], blk, 2);
            std::memcpy(&q[sz(r, mat.cols) + sz(b) * 32u], blk + 2, 32);
        }
    }
    d_q = DeviceArray<uint8_t>(q);
    d_sc = DeviceArray<uint16_t>(sc);
    weights::Dense w = mat.desc();
    w.data = d_q.get();
    w.scales = d_sc.get();
    return w;
}

std::vector<double> matmul_fp64_ref(const DenseMat& w, const std::vector<float>& x, int m) {
    std::vector<double> ref(sz(m, w.rows));
    for (int r = 0; r < m; ++r) {
        const float* xr = &x[sz(r, w.cols)];
        for (int c = 0; c < w.rows; ++c) {
            ref[sz(r, w.rows) + sz(c)] = w.dot(c, xr);
        }
    }
    return ref;
}

double rel_l2_err(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

bool run_q8_tc_case(const GpuContext& ctx, Rng& rng, int m, int n, int k, bool split, int pad_ld,
                    bool subnormal_mix) {
    const DenseMat raw = make_dense(rng, n, k, weights::DenseFormat::q8_0, 0.05);
    DeviceArray<uint8_t> d_q;
    DeviceArray<uint16_t> d_sc;
    const weights::Dense w = split ? pack_split_q8(raw, d_q, d_sc) : raw.desc();
    SEPPIA_TEST_CHECK(dense::supports_q8_tc_gemm_shape(w, ctx.facts));

    std::vector<float> x = randn_bf16(rng, sz(m, k), 0.5);
    if (subnormal_mix) {
        for (int c = 0; c < k; ++c) x[c] = 0.0f;
        if (m > 1) {
            for (int c = 0; c < k; ++c) x[sz(1, k) + sz(c)] = 1e-40f;
        }
    }

    const int ldy = n + pad_ld;
    constexpr uint16_t k_canary = 0xBEEFu;
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int8_t> dx_i8(sz(m, k));
    DeviceArray<float> dx_d(sz(m, k / 32));
    DeviceArray<uint16_t> dy(std::vector<uint16_t>(sz(m, ldy), k_canary));

    dense::quantize_act_q8_tc(dx.get(), m, k, dx_i8.get(), dx_d.get(), ctx.stream.get());
    dense::q8_tc_gemm(
        dense::Q8TcGemm{
            .x_i8 = dx_i8.get(),
            .x_d = dx_d.get(),
            .w = &w,
            .y_bf16 = dy.get(),
            .ldy = ldy,
            .m = m,
        },
        ctx.facts, ctx.stream.get());
    ctx.sync();

    const auto got_raw = dy.download();
    std::vector<float> got(sz(m, n));
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            got[sz(r, n) + sz(c)] = bf16_to_f32(got_raw[sz(r, ldy) + sz(c)]);
        }
        for (int c = n; c < ldy; ++c) {
            if (got_raw[sz(r, ldy) + sz(c)] != k_canary) {
                std::fprintf(stderr, "FAIL q8_tc_gemm canary clobbered r=%d c=%d\n", r, c);
                return false;
            }
        }
    }

    const auto h_xi8 = dx_i8.download();
    const auto h_xd = dx_d.download();
    std::vector<float> x_deq(sz(m, k));
    for (int r = 0; r < m; ++r) {
        for (int b = 0; b < k / 32; ++b) {
            const float d = h_xd[sz(r, k / 32) + sz(b)];
            for (int i = 0; i < 32; ++i) {
                x_deq[sz(r, k) + sz(b) * 32u + sz(i)] =
                    static_cast<float>(h_xi8[sz(r, k) + sz(b) * 32u + sz(i)]) * d;
            }
        }
    }
    const auto ref = matmul_fp64_ref(raw, x, m);
    const auto ref_q = matmul_fp64_ref(raw, x_deq, m);
    std::vector<double> ref_q_bf16(ref_q.size());
    for (std::size_t i = 0; i < ref_q.size(); ++i) ref_q_bf16[i] = rbf(ref_q[i]);
    const double rel = rel_l2_err(got, ref);
    const double rel_q = rel_l2_err(got, ref_q_bf16);
    const bool ok = std::isfinite(rel) && std::isfinite(rel_q) && rel < 8e-3 && rel_q < 5e-4;
    if (!ok) {
        std::fprintf(stderr, "FAIL q8_tc_gemm split=%d M=%d N=%d K=%d rel=%.6g rel_q=%.6g\n",
                     int(split), m, n, k, rel, rel_q);
    }
    return ok;
}

bool test_unhappy_paths(const GpuContext& ctx) {
    alignas(16) uint8_t d_raw[64]{};
    alignas(16) uint16_t d_sc[8]{};
    weights::Dense w{};
    w.data = d_raw;
    w.scales = d_sc;
    w.rows = 256;
    w.cols = 256;
    w.format = weights::DenseFormat::q8_0;
    w.layout = weights::DenseLayout::row_major;

    SEPPIA_TEST_CHECK(!dense::supports_q8_tc_gemm(w, 48, ctx.facts));
    SEPPIA_TEST_CHECK(dense::supports_q8_tc_gemm(w, 49, ctx.facts));

    weights::Dense bad_k = w;
    bad_k.cols = 288;
    SEPPIA_TEST_CHECK(!dense::supports_q8_tc_gemm_shape(bad_k, ctx.facts));

    weights::Dense bad_align = w;
    bad_align.data = d_raw + 1;
    SEPPIA_TEST_CHECK(!dense::supports_q8_tc_gemm_shape(bad_align, ctx.facts));

    weights::Dense bad_sc = w;
    bad_sc.scales = reinterpret_cast<const uint8_t*>(d_sc) + 1;
    SEPPIA_TEST_CHECK(!dense::supports_q8_tc_gemm_shape(bad_sc, ctx.facts));

    weights::Dense bad_raw = w;
    bad_raw.scales = nullptr;
    bad_raw.data = d_raw + 2;
    SEPPIA_TEST_CHECK(!dense::supports_q8_tc_gemm_shape(bad_raw, ctx.facts));

    SEPPIA_TEST_THROWS(
        dense::q8_tc_gemm(dense::Q8TcGemm{.x_i8 = nullptr, .x_d = nullptr, .w = &w, .y_bf16 = d_raw,
                                          .ldy = 256, .m = 64},
                          ctx.facts, ctx.stream.get()),
        std::runtime_error);

    {
        constexpr int m = 64, n = 128, k = 256, col_off = 4;
        Rng rng(991122u);
        const DenseMat raw = make_dense(rng, n, k, weights::DenseFormat::q8_0, 0.05);
        const weights::Dense w_raw = raw.desc();
        const std::vector<float> x = randn_bf16(rng, sz(m, k), 0.5);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<int8_t> dx_i8(sz(m, k));
        DeviceArray<float> dx_d(sz(m, k / 32));
        DeviceArray<uint16_t> dy(sz(m, n) + col_off);
        dense::quantize_act_q8_tc(dx.get(), m, k, dx_i8.get(), dx_d.get(), ctx.stream.get());
        dense::q8_tc_gemm(dense::Q8TcGemm{.x_i8 = dx_i8.get(),
                                          .x_d = dx_d.get(),
                                          .w = &w_raw,
                                          .y_bf16 = dy.get() + col_off,
                                          .ldy = n,
                                          .m = m},
                          ctx.facts, ctx.stream.get());
        ctx.sync();
        const auto got_raw = dy.download();
        std::vector<float> got(sz(m, n));
        for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(got_raw[i + col_off]);
        SEPPIA_TEST_CHECK(rel_l2_err(got, matmul_fp64_ref(raw, x, m)) < 8e-3);
    }
    return true;
}

bool test_nn_linear_multi_chunk_tail_and_sibling(const GpuContext& ctx, Rng& rng, bool fast) {
    const int n0 = 128;
    const int n1 = 192;
    const int k = 256;
    const DenseMat r0 = make_dense(rng, n0, k, weights::DenseFormat::q8_0, 0.05);
    const DenseMat r1 = make_dense(rng, n1, k, weights::DenseFormat::q8_0, 0.05);
    DeviceArray<uint8_t> dq0, dq1;
    DeviceArray<uint16_t> ds0, ds1;
    const weights::Dense w0 = pack_split_q8(r0, dq0, ds0);
    const weights::Dense w1 = pack_split_q8(r1, dq1, ds1);

    gpu::Facts f86 = ctx.facts;
    f86.has_fp8 = false;
    f86.has_block_scaled_mma = false;

    nn::Linear l0{.w = w0, .facts = &f86, .paths = &ctx.paths, .chunk_rows = 64};
    nn::Linear l1{.w = w1, .facts = &f86, .paths = &ctx.paths, .chunk_rows = 64};

    {
        constexpr int m = 192;
        const std::vector<float> x = randn_bf16(rng, sz(m, k), 0.5);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<uint16_t> dy0(sz(m, n0)), dy1(sz(m, n1));

        nn::Ctx mc = nn::Ctx::measure();
        const nn::Tensor<const __nv_bfloat16> tx{nullptr, m, k};
        const nn::Tensor<__nv_bfloat16> ty0{nullptr, m, n0};
        const nn::Tensor<__nv_bfloat16> ty1{nullptr, m, n1};
        const nn::QuantAct mqa = nn::prepare_quant_act(mc, tx, {&w0, &w1}, f86, ctx.paths);
        SEPPIA_TEST_EQ(mqa.kind, nn::QuantActKind::q8_tc);
        const std::size_t peak_after_prep = mc.peak_bytes;
        l0.forward(mc, tx, ty0, &mqa);
        l1.forward(mc, tx, ty1, &mqa);
        SEPPIA_TEST_EQ(mc.peak_bytes, peak_after_prep);

        DeviceArray<uint8_t> scratch(mc.total_bytes());
        nn::Ctx run = nn::Ctx::over(scratch.get(), scratch.bytes(), ctx.stream.get());
        const nn::Tensor<const __nv_bfloat16> rx{
            reinterpret_cast<const __nv_bfloat16*>(dx.get()), m, k};
        const nn::Tensor<__nv_bfloat16> ry0{reinterpret_cast<__nv_bfloat16*>(dy0.get()), m, n0};
        const nn::Tensor<__nv_bfloat16> ry1{reinterpret_cast<__nv_bfloat16*>(dy1.get()), m, n1};
        const nn::QuantAct qa = nn::prepare_quant_act(run, rx, {&w0, &w1}, f86, ctx.paths);
        l0.forward(run, rx, ry0, &qa);
        l1.forward(run, rx, ry1, &qa);
        ctx.sync();

        const double e0 = rel_l2_err(bf16_download(dy0), matmul_fp64_ref(r0, x, m));
        const double e1 = rel_l2_err(bf16_download(dy1), matmul_fp64_ref(r1, x, m));
        SEPPIA_TEST_CHECK(e0 < 8e-3 && e1 < 8e-3);
    }

    if (!fast) {
        constexpr int m = 4120;
        const std::vector<float> x = randn_bf16(rng, sz(m, k), 0.5);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<uint16_t> dy0(sz(m, n0));
        nn::Linear ltail{.w = w0, .facts = &f86, .paths = &ctx.paths, .chunk_rows = 4096};
        nn::Ctx mc = nn::Ctx::measure();
        const nn::Tensor<const __nv_bfloat16> tx{nullptr, m, k};
        const nn::Tensor<__nv_bfloat16> ty{nullptr, m, n0};
        ltail.forward(mc, tx, ty);
        DeviceArray<uint8_t> scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx run = nn::Ctx::over(scratch.get(), scratch.bytes(), ctx.stream.get());
        ltail.forward(
            run, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(dx.get()),
                                                 m, k},
            nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(dy0.get()), m, n0});
        ctx.sync();
        const auto got = bf16_download(dy0);
        const int tail_rows = 24;
        std::vector<float> got_tail(got.end() - sz(tail_rows, n0), got.end());
        std::vector<float> x_tail(x.end() - sz(tail_rows, k), x.end());
        const double e_tail = rel_l2_err(got_tail, matmul_fp64_ref(r0, x_tail, tail_rows));
        SEPPIA_TEST_CHECK(e_tail < 8e-3);
    }

    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const bool fast = (argc > 1 && std::strcmp(argv[1], "--fast") == 0);
    return seppia::test::run("kernels_q8_tc_gemm", [&] {
        GpuContext ctx;
        Rng rng(20261218u);
        bool ok = true;

        ok &= test_unhappy_paths(ctx);
        if (fast) {
            for (bool split : {true, false}) {
                for (int m : {1, 24, 49, 64, 129, 255}) {
                    ok &= run_q8_tc_case(ctx, rng, m, 100, 320, split, 7, m == 24);
                }
                ok &= run_q8_tc_case(ctx, rng, 97, 260, 512, split, 0, false);
            }
        } else {
            for (bool split : {true, false}) {
                for (int m : {1, 24, 49, 64, 97, 128, 129, 255, 512, 1025}) {
                    ok &= run_q8_tc_case(ctx, rng, m, 260, 320, split, 11, m == 24);
                }
                for (int n : {64, 65, 100, 512, 2048, 4096}) {
                    ok &= run_q8_tc_case(ctx, rng, 64, n, 256, split, 3, false);
                }
                for (int k : {256, 320, 512, 2048, 3072}) {
                    ok &= run_q8_tc_case(ctx, rng, 64, 128, k, split, 0, false);
                }
            }
        }
        ok &= test_nn_linear_multi_chunk_tail_and_sibling(ctx, rng, fast);
        SEPPIA_TEST_CHECK(ok);
        std::printf("PASS kernels_q8_tc_gemm (fast=%d)\n", int(fast));
    });
}
