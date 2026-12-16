#include "l0_common.h"

#include "core/graph.h"
#include "kernels/norm/mhc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::kernels::norm;
using namespace seppia::test::l0;

namespace {

void ref_compute_mixes_f64(const std::vector<float>& x, int tokens, int hidden, int hc,
                           const std::vector<float>& fn, const std::vector<float>& alpha,
                           const std::vector<float>& bias, int sinkhorn_iters, double rms_eps,
                           double hc_eps, std::vector<double>& pre_out,
                           std::vector<double>& post_out, std::vector<double>& comb_out) {
    const int flat = hc * hidden;
    const int n_out = 2 * hc + hc * hc;
    pre_out.assign(static_cast<std::size_t>(tokens) * hc, 0.0);
    post_out.assign(static_cast<std::size_t>(tokens) * hc, 0.0);
    comb_out.assign(static_cast<std::size_t>(tokens) * hc * hc, 0.0);

    for (int t = 0; t < tokens; ++t) {
        const float* xt = x.data() + static_cast<std::size_t>(t) * flat;
        double ss = 0.0;
        for (int i = 0; i < flat; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
        const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(flat) + rms_eps);

        std::vector<double> raw(static_cast<std::size_t>(n_out), 0.0);
        for (int o = 0; o < n_out; ++o) {
            double dot = 0.0;
            const float* wrow = fn.data() + static_cast<std::size_t>(o) * flat;
            for (int i = 0; i < flat; ++i) {
                dot += static_cast<double>(xt[i]) * static_cast<double>(wrow[i]);
            }
            const double sc = alpha.empty() ? 1.0 : static_cast<double>(alpha[o]);
            const double bs = bias.empty() ? 0.0 : static_cast<double>(bias[o]);
            raw[static_cast<std::size_t>(o)] = dot * rstd * sc + bs;
        }

        for (int c = 0; c < hc; ++c) {
            const double zp = raw[static_cast<std::size_t>(c)];
            const double zq = raw[static_cast<std::size_t>(hc + c)];
            pre_out[static_cast<std::size_t>(t) * hc + c] = 1.0 / (1.0 + std::exp(-zp)) + hc_eps;
            post_out[static_cast<std::size_t>(t) * hc + c] = 2.0 / (1.0 + std::exp(-zq));
        }

        std::vector<double> mat(static_cast<std::size_t>(hc * hc), 0.0);
        for (int r = 0; r < hc; ++r) {
            double rmax = -1e300;
            for (int c = 0; c < hc; ++c) {
                rmax = std::max(rmax, raw[static_cast<std::size_t>(2 * hc + r * hc + c)]);
            }
            double rsum = 0.0;
            for (int c = 0; c < hc; ++c) {
                double e = std::exp(raw[static_cast<std::size_t>(2 * hc + r * hc + c)] - rmax);
                mat[static_cast<std::size_t>(r * hc + c)] = e;
                rsum += e;
            }
            for (int c = 0; c < hc; ++c) {
                mat[static_cast<std::size_t>(r * hc + c)] =
                    mat[static_cast<std::size_t>(r * hc + c)] / rsum + hc_eps;
            }
        }
        for (int c = 0; c < hc; ++c) {
            double csum = 0.0;
            for (int r = 0; r < hc; ++r) csum += mat[static_cast<std::size_t>(r * hc + c)];
            for (int r = 0; r < hc; ++r) mat[static_cast<std::size_t>(r * hc + c)] /= (csum + hc_eps);
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int r = 0; r < hc; ++r) {
                double rsum = 0.0;
                for (int c = 0; c < hc; ++c) rsum += mat[static_cast<std::size_t>(r * hc + c)];
                for (int c = 0; c < hc; ++c) {
                    mat[static_cast<std::size_t>(r * hc + c)] /= (rsum + hc_eps);
                }
            }
            for (int c = 0; c < hc; ++c) {
                double csum = 0.0;
                for (int r = 0; r < hc; ++r) csum += mat[static_cast<std::size_t>(r * hc + c)];
                for (int r = 0; r < hc; ++r) {
                    mat[static_cast<std::size_t>(r * hc + c)] /= (csum + hc_eps);
                }
            }
        }
        for (int k = 0; k < hc * hc; ++k) {
            comb_out[static_cast<std::size_t>(t) * hc * hc + k] = mat[static_cast<std::size_t>(k)];
        }
    }
}

void test_mhc_oracles_and_mutations(GpuContext& ctx, bool fast) {
    const int hidden = fast ? 256 : 5120;
    const int hc = 4;
    const int tokens = fast ? 3 : 8;
    const int flat = hc * hidden;
    const int n_out = 2 * hc + hc * hc;

    Rng rng(20260701ULL);
    std::vector<uint16_t> x_bf(static_cast<std::size_t>(tokens) * flat);
    std::vector<float> x_f32(x_bf.size());
    for (std::size_t i = 0; i < x_bf.size(); ++i) {
        const float v = static_cast<float>(rng.normal() * 0.5);
        x_bf[i] = f32_to_bf16(v);
        x_f32[i] = bf16_to_f32(x_bf[i]);
    }

    std::vector<uint16_t> fn_bf(static_cast<std::size_t>(n_out) * flat);
    std::vector<float> fn_f32(fn_bf.size());
    const double fn_scale = 1.0 / std::sqrt(static_cast<double>(flat));
    for (std::size_t i = 0; i < fn_bf.size(); ++i) {
        const float v = static_cast<float>(rng.normal() * fn_scale);
        fn_bf[i] = f32_to_bf16(v);
        fn_f32[i] = bf16_to_f32(fn_bf[i]);
    }
    std::vector<float> alpha(static_cast<std::size_t>(n_out));
    std::vector<float> bias(static_cast<std::size_t>(n_out));
    for (int i = 0; i < n_out; ++i) {
        alpha[static_cast<std::size_t>(i)] = static_cast<float>(0.5 + 0.5 * rng.uniform());
        bias[static_cast<std::size_t>(i)] = static_cast<float>(rng.normal() * 0.3);
    }

    std::vector<double> ref_pre, ref_post, ref_comb;
    ref_compute_mixes_f64(x_f32, tokens, hidden, hc, fn_f32, alpha, bias, 20, 1e-20, 1e-6,
                          ref_pre, ref_post, ref_comb);

    DeviceArray<uint16_t> x_dev(x_bf);
    DeviceArray<uint16_t> fn_dev(fn_bf);
    DeviceArray<float> alpha_dev(alpha);
    DeviceArray<float> bias_dev(bias);
    DeviceArray<float> pre_dev(static_cast<std::size_t>(tokens) * hc);
    DeviceArray<float> post_dev(static_cast<std::size_t>(tokens) * hc);
    DeviceArray<float> comb_dev(static_cast<std::size_t>(tokens) * hc * hc);

    const mhc::Params p{
        .hidden = hidden,
        .hc_count = hc,
        .sinkhorn_iters = 20,
        .rms_eps = 1e-20f,
        .sinkhorn_eps = 1e-6f,
    };

    mhc::compute_mixes(x_dev.get(), tokens, fn_dev.get(), alpha_dev.get(), bias_dev.get(),
                       pre_dev.get(), post_dev.get(), comb_dev.get(), p, ctx.stream.get());
    ctx.sync();

    const auto got_pre = pre_dev.download();
    const auto got_post = post_dev.download();
    const auto got_comb = comb_dev.download();

    double max_err = 0.0;
    for (std::size_t i = 0; i < got_pre.size(); ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(got_pre[i]) - ref_pre[i]));
        max_err = std::max(max_err, std::abs(static_cast<double>(got_post[i]) - ref_post[i]));
    }
    for (std::size_t i = 0; i < got_comb.size(); ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(got_comb[i]) - ref_comb[i]));
    }
    SEPPIA_TEST_CHECK(max_err < 1e-4);

    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < hc; ++r) {
            double rsum = 0.0;
            double csum = 0.0;
            for (int c = 0; c < hc; ++c) {
                rsum += got_comb[static_cast<std::size_t>(t * hc * hc + r * hc + c)];
                csum += got_comb[static_cast<std::size_t>(t * hc * hc + c * hc + r)];
            }
            SEPPIA_TEST_CHECK(std::abs(rsum - 1.0) < 1e-5);
            SEPPIA_TEST_CHECK(std::abs(csum - 1.0) < 1e-5);
        }
    }

    DeviceArray<uint16_t> pre_col_dev(static_cast<std::size_t>(tokens) * hidden);
    mhc::pre_collapse(x_dev.get(), pre_dev.get(), tokens, hidden, hc, pre_col_dev.get(),
                      ctx.stream.get());

    DeviceArray<uint16_t> mean_dev(static_cast<std::size_t>(tokens) * hidden);
    mhc::mean_streams(x_dev.get(), tokens, hidden, hc, mean_dev.get(), ctx.stream.get());

    std::vector<uint16_t> sub_bf(static_cast<std::size_t>(tokens) * hidden);
    std::vector<float> sub_f32(sub_bf.size());
    for (std::size_t i = 0; i < sub_bf.size(); ++i) {
        const float v = static_cast<float>(rng.normal() * 0.25);
        sub_bf[i] = f32_to_bf16(v);
        sub_f32[i] = bf16_to_f32(sub_bf[i]);
    }
    DeviceArray<uint16_t> sub_dev(sub_bf);

    std::vector<float> asym_comb(static_cast<std::size_t>(tokens) * hc * hc, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        const float m[16] = {
            0.05f, 0.70f, 0.15f, 0.10f,
            0.10f, 0.05f, 0.75f, 0.10f,
            0.15f, 0.10f, 0.05f, 0.70f,
            0.70f, 0.15f, 0.05f, 0.10f,
        };
        std::memcpy(asym_comb.data() + static_cast<std::size_t>(t) * 16, m, sizeof(m));
    }
    DeviceArray<float> asym_comb_dev(asym_comb);
    DeviceArray<uint16_t> post_out_dev(static_cast<std::size_t>(tokens) * flat);
    mhc::post_expand(sub_dev.get(), x_dev.get(), post_dev.get(), asym_comb_dev.get(), tokens,
                     hidden, hc, post_out_dev.get(), ctx.stream.get());
    ctx.sync();

    const auto got_post_out = post_out_dev.download();
    double err_right = 0.0;
    double err_transposed = 0.0;
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < hc; ++c) {
            for (int d = 0; d < hidden; ++d) {
                double ref_rc = static_cast<double>(got_post[static_cast<std::size_t>(t * hc + c)]) *
                                static_cast<double>(sub_f32[static_cast<std::size_t>(t * hidden + d)]);
                double ref_cr = ref_rc;
                for (int r = 0; r < hc; ++r) {
                    const double rv =
                        static_cast<double>(x_f32[static_cast<std::size_t>((t * hc + r) * hidden + d)]);
                    ref_rc += static_cast<double>(asym_comb[static_cast<std::size_t>(t * 16 + r * hc + c)]) * rv;
                    ref_cr += static_cast<double>(asym_comb[static_cast<std::size_t>(t * 16 + c * hc + r)]) * rv;
                }
                const double got =
                    static_cast<double>(bf16_to_f32(got_post_out[static_cast<std::size_t>((t * hc + c) * hidden + d)]));
                err_right = std::max(err_right, std::abs(got - ref_rc));
                err_transposed = std::max(err_transposed, std::abs(got - ref_cr));
            }
        }
    }
    SEPPIA_TEST_CHECK(err_right < 0.05);
    SEPPIA_TEST_CHECK(err_transposed > 0.25);

    std::vector<float> init_pre = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> shifted_pre = {0.1f, 0.2f, 0.3f, 0.4f};
    DeviceArray<float> init_pre_dev(init_pre);
    DeviceArray<float> shifted_pre_dev(shifted_pre);
    DeviceArray<uint16_t> out_init_dev(static_cast<std::size_t>(hidden));
    DeviceArray<uint16_t> out_shift_dev(static_cast<std::size_t>(hidden));
    mhc::pre_collapse(x_dev.get(), init_pre_dev.get(), 1, hidden, hc, out_init_dev.get(),
                      ctx.stream.get());
    mhc::pre_collapse(x_dev.get(), shifted_pre_dev.get(), 1, hidden, hc, out_shift_dev.get(),
                      ctx.stream.get());
    ctx.sync();
    const auto v_init = out_init_dev.download();
    const auto v_shift = out_shift_dev.download();
    double diff_shift = 0.0;
    for (int d = 0; d < hidden; ++d) {
        diff_shift += std::abs(bf16_to_f32(v_init[static_cast<std::size_t>(d)]) -
                               bf16_to_f32(v_shift[static_cast<std::size_t>(d)]));
    }
    SEPPIA_TEST_CHECK(diff_shift > 1.0);

    mhc::compute_mixes(x_dev.get(), 0, fn_dev.get(), alpha_dev.get(), bias_dev.get(),
                       pre_dev.get(), post_dev.get(), comb_dev.get(), p, ctx.stream.get());
    mhc::pre_collapse(x_dev.get(), pre_dev.get(), 0, hidden, hc, pre_col_dev.get(), ctx.stream.get());
    mhc::post_expand(sub_dev.get(), x_dev.get(), post_dev.get(), comb_dev.get(), 0, hidden, hc,
                     post_out_dev.get(), ctx.stream.get());
    mhc::mean_streams(x_dev.get(), 0, hidden, hc, mean_dev.get(), ctx.stream.get());
    ctx.sync();

    DeviceArray<float> pre_g(static_cast<std::size_t>(tokens) * hc);
    DeviceArray<float> post_g(static_cast<std::size_t>(tokens) * hc);
    DeviceArray<float> comb_g(static_cast<std::size_t>(tokens) * hc * hc);
    cuda::Graph g;
    g.capture(ctx.stream.get(), [&]() {
        mhc::compute_mixes(x_dev.get(), tokens, fn_dev.get(), alpha_dev.get(), bias_dev.get(),
                           pre_g.get(), post_g.get(), comb_g.get(), p, ctx.stream.get());
    });
    g.instantiate(ctx.stream.get());
    g.launch(ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(pre_g.download() == got_pre);
    SEPPIA_TEST_CHECK(post_g.download() == got_post);
    SEPPIA_TEST_CHECK(comb_g.download() == got_comb);
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return 0;
    GpuContext ctx;
    VramScope vram;
    test_mhc_oracles_and_mutations(ctx, fast);
    vram.check_clean("kernels_mhc");
    std::printf("[PASS] kernels_mhc\n");
    return 0;
}
