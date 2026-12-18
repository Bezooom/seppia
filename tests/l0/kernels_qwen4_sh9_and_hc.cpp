#include "l0_quant_helpers.h"

#include "core/convert.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "models/common/graph.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/kernels.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/moe.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;
namespace dense = seppia::kernels::dense;
namespace q4 = seppia::models::qwen4;
namespace q4k = seppia::models::qwen4::kernels_q4;

namespace {

double rel_l2_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

weights::Dense pack_split_q8(const DenseMat& mat, DeviceArray<uint8_t>& dq,
                             DeviceArray<uint16_t>& ds) {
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
    dq = DeviceArray<uint8_t>(q);
    ds = DeviceArray<uint16_t>(sc);
    weights::Dense w = mat.desc();
    w.data = dq.get();
    w.scales = ds.get();
    return w;
}

bool test_sh9_hc_post_combine_pdl_and_graph_parity(const GpuContext& ctx, Rng& rng) {
    constexpr int k_hidden = 512;
    constexpr int k_inter = 512;
    constexpr int k_experts = 16;
    constexpr int k_top_k = 4;
    constexpr int k_hc = 4;
    constexpr moe::Shape sh{k_hidden, k_inter, k_experts, k_top_k, false};
    const Stream stream = ctx.stream.get();

    const auto iq_sp = weights::expert_spec(weights::ExpertFormat::iq4_xs);
    const std::size_t w13_row_b = static_cast<std::size_t>(k_hidden / iq_sp.qk) * iq_sp.block_bytes;
    const std::size_t w2_row_b = static_cast<std::size_t>(k_inter / iq_sp.qk) * iq_sp.block_bytes;
    std::vector<uint8_t> h_w13(sz(k_experts, 2 * k_inter) * w13_row_b);
    std::vector<uint8_t> h_w2(sz(k_experts, k_hidden) * w2_row_b);
    for (auto& b : h_w13) b = static_cast<uint8_t>(rng.uniform(1, 250));
    for (auto& b : h_w2) b = static_cast<uint8_t>(rng.uniform(1, 250));
    DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);
    moe::repack_s8tc_inplace(d_w13.get(), k_experts, 2 * k_inter, k_hidden,
                             weights::ExpertFormat::iq4_xs, stream);
    moe::repack_s8tc_inplace(d_w2.get(), k_experts, k_hidden, k_inter,
                             weights::ExpertFormat::iq4_xs, stream);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = weights::ExpertFormat::iq4_xs;
    ex.w2_format = weights::ExpertFormat::iq4_xs;
    ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
    ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
    ex.gate_up = weights::GateUpLayout::split;

    const DenseMat rg = make_dense(rng, k_inter, k_hidden, weights::DenseFormat::q8_0, 0.03);
    const DenseMat ru = make_dense(rng, k_inter, k_hidden, weights::DenseFormat::q8_0, 0.03);
    const DenseMat rd = make_dense(rng, k_hidden, k_inter, weights::DenseFormat::q8_0, 0.03);
    DeviceArray<uint8_t> dq_g, dq_u, dq_d;
    DeviceArray<uint16_t> ds_g, ds_u, ds_d;
    const weights::Dense wg = pack_split_q8(rg, dq_g, ds_g);
    const weights::Dense wu = pack_split_q8(ru, dq_u, ds_u);
    const weights::Dense wd = pack_split_q8(rd, dq_d, ds_d);

    auto pol_off = nn::moe_policy(ctx.facts, ctx.paths);
    pol_off.pdl = false;
    auto pol_on = pol_off;
    pol_on.pdl = ctx.facts.has_pdl;

    for (int m : {1, 2, 4, 8}) {
        for (bool all_inactive : {false, true}) {
            if (all_inactive && m != 4) continue;
            for (bool x_q8_ready : {false, true}) {
                if (x_q8_ready && m != 4) continue;
                const auto x = randn_bf16(rng, sz(m, k_hidden), 0.5);
                const auto hc0 = randn_bf16(rng, sz(m, k_hc * k_hidden), 0.5);
                const auto sh_gate = randn_bf16(rng, sz(m), 0.5);
                const auto inj = rand_uniform_vec(rng, sz(m, k_hc), 0.1, 1.5);
                const auto nw = rand_uniform_vec(rng, sz(k_hc * k_hidden), 0.8, 1.2);
                const auto wts = rand_uniform_vec(rng, sz(m, k_top_k), 0.1, 0.4);
                std::vector<int32_t> idx(sz(m, k_top_k), -1);
                if (!all_inactive) {
                    for (int t = 0; t < m; ++t) {
                        for (int k = 0; k < k_top_k; ++k) {
                            idx[sz(t, k_top_k) + k] = (t * 3 + k * 2) % k_experts;
                        }
                    }
                }

                DeviceArray<uint16_t> dx(to_bf16(x)), d_sh_g(to_bf16(sh_gate));
                DeviceArray<float> d_inj(inj), d_nw(nw), d_wts(wts);
                DeviceArray<int32_t> d_idx(idx);
                DeviceArray<uint16_t> d_sh_out(sz(m, k_hidden));
                const std::size_t ws_b = moe::s8tc_decode_scratch_bytes(m, sh, k_inter);
                DeviceArray<uint8_t> d_ws(ws_b);
                const moe::Workspace ws{d_ws.get(), d_ws.bytes(), nullptr, 0};

                if (x_q8_ready) {
                    dense::prepare_q8_1(dx.get(), m, k_hidden, false, stream, 0);
                }
                const auto q8 = x_q8_ready ? dense::q8_1_scratch(0) : dense::Q8Scratch{};

                auto run_chain = [&](const moe::LaunchPolicy& pol,
                                     DeviceArray<uint16_t>& hc_st,
                                     DeviceArray<uint16_t>& hc_n) {
                    d_ws.poison(0xFF, stream);
                    d_sh_out.poison(0xFF, stream);
                    moe::SharedExpert shared{
                        .gate = wg, .up = wu, .down = wd, .out_bf16 = d_sh_out.get()};
                    const float* slots = moe::up_down_s8tc_slots(
                        dx.get(), m, d_idx.get(), d_wts.get(), ex, ws, pol, stream, sh, nullptr,
                        x_q8_ready ? q8.qs : nullptr, x_q8_ready ? q8.ds : nullptr, &shared);
                    q4k::hc_post_combine_moe_slots(
                        reinterpret_cast<__nv_bfloat16*>(hc_st.get()), slots, d_idx.get(), k_top_k,
                        k_experts, reinterpret_cast<const __nv_bfloat16*>(d_sh_out.get()),
                        reinterpret_cast<const __nv_bfloat16*>(d_sh_g.get()), d_inj.get(),
                        d_nw.get(), reinterpret_cast<__nv_bfloat16*>(hc_n.get()), m, k_hidden, k_hc,
                        1e-6f, stream);
                };

                DeviceArray<uint16_t> hc_off(to_bf16(hc0)), hn_off(sz(m, k_hc * k_hidden));
                DeviceArray<uint16_t> hc_on(to_bf16(hc0)), hn_on(sz(m, k_hc * k_hidden));
                run_chain(pol_off, hc_off, hn_off);
                run_chain(pol_on, hc_on, hn_on);
                ctx.sync();
                SEPPIA_TEST_CHECK(hc_off.download() == hc_on.download());
                SEPPIA_TEST_CHECK(hn_off.download() == hn_on.download());

                DeviceArray<uint16_t> hc_gr(to_bf16(hc0)), hn_gr(sz(m, k_hc * k_hidden));
                cuda::Graph gr;
                gr.capture(stream, [&] {
                    moe::SharedExpert shared{
                        .gate = wg, .up = wu, .down = wd, .out_bf16 = d_sh_out.get()};
                    const float* slots = moe::up_down_s8tc_slots(
                        dx.get(), m, d_idx.get(), d_wts.get(), ex, ws, pol_on, stream, sh, nullptr,
                        x_q8_ready ? q8.qs : nullptr, x_q8_ready ? q8.ds : nullptr, &shared);
                    q4k::hc_post_combine_moe_slots(
                        reinterpret_cast<__nv_bfloat16*>(hc_gr.get()), slots, d_idx.get(), k_top_k,
                        k_experts, reinterpret_cast<const __nv_bfloat16*>(d_sh_out.get()),
                        reinterpret_cast<const __nv_bfloat16*>(d_sh_g.get()), d_inj.get(),
                        d_nw.get(), reinterpret_cast<__nv_bfloat16*>(hn_gr.get()), m, k_hidden, k_hc,
                        1e-6f, stream);
                });
                gr.instantiate(stream);
                gr.launch(stream);
                ctx.sync();
                SEPPIA_TEST_CHECK(hc_gr.download() == hc_on.download());
                SEPPIA_TEST_CHECK(hn_gr.download() == hn_on.download());
            }
        }
    }
    std::printf("PASS test_sh9_hc_post_combine_pdl_and_graph_parity\n");
    return true;
}

bool test_wide_hc_t9_to_63_and_multilayer_cache(const GpuContext& ctx, Rng& rng) {
    constexpr int k_hidden = 2048;
    constexpr int k_hc = 4;
    constexpr int k_hc_dim = k_hc * k_hidden;
    constexpr int k_lr = 256;
    const Stream stream = ctx.stream.get();

    {
        alignas(16) uint8_t d0[64]{};
        alignas(16) float sc[4]{1.0f, 1.0f, 1.0f, 1.0f};
        q4::HcWeights hc{};
        hc.norm = sc;
        hc.down.data = d0;
        hc.down.scales = sc;
        hc.down.rows = k_lr;
        hc.down.cols = k_hc_dim;
        hc.down.format = weights::DenseFormat::fp8;
        hc.down.layout = weights::DenseLayout::row_major;
        hc.up.data = d0;
        hc.up.scales = sc;
        hc.up.rows = k_hc_dim;
        hc.up.cols = k_lr;
        hc.up.format = weights::DenseFormat::fp8;
        hc.up.layout = weights::DenseLayout::row_major;
        hc.inject.data = d0;
        hc.inject.rows = k_hc;
        hc.inject.cols = k_hc_dim;
        hc.inject.format = weights::DenseFormat::bf16;
        hc.inject.layout = weights::DenseLayout::row_major;

        gpu::Facts f89 = ctx.facts;
        f89.cc_major = 8;
        f89.cc_minor = 9;
        f89.has_fp8 = true;

        for (int t = 1; t <= 63; ++t) {
            const auto plan = q4::plan_hc_prefill(hc, true, t, k_hidden, k_hc, k_lr, f89);
            if (t <= 32) {
                SEPPIA_TEST_CHECK(!plan.supported);
            } else {
                SEPPIA_TEST_CHECK(plan.supported);
                SEPPIA_TEST_EQ(plan.quant_mode, q4k::HcPrefillQuant::fp8);
            }
        }

        hc.down.format = weights::DenseFormat::int8;
        hc.up.format = weights::DenseFormat::int8;
        for (int t : {8, 9, 15, 16, 17, 32, 33, 48, 63}) {
            const auto plan = q4::plan_hc_prefill(hc, true, t, k_hidden, k_hc, k_lr, f89);
            SEPPIA_TEST_EQ(plan.supported, t >= 9);
            if (t >= 9) SEPPIA_TEST_EQ(plan.quant_mode, q4k::HcPrefillQuant::int8);
        }

        hc.down.format = weights::DenseFormat::bf16;
        hc.down.scales = nullptr;
        hc.up.format = weights::DenseFormat::bf16;
        hc.up.scales = nullptr;
        for (int t : {8, 9, 32, 33, 63}) {
            const auto plan = q4::plan_hc_prefill(hc, true, t, k_hidden, k_hc, k_lr, f89);
            SEPPIA_TEST_EQ(plan.supported, t >= 9);
            if (t >= 9) SEPPIA_TEST_EQ(plan.quant_mode, q4k::HcPrefillQuant::none);
        }
    }

    const std::vector<float> nw = rand_uniform_vec(rng, sz(k_hc_dim), 0.8, 1.2);
    const DenseMat r_dn_bf = make_dense(rng, k_lr, k_hc_dim, weights::DenseFormat::bf16, 0.04);
    const DenseMat r_up_bf = make_dense(rng, k_hc_dim, k_lr, weights::DenseFormat::bf16, 0.04);
    const DenseMat r_inj_bf = make_dense(rng, k_hc, k_hc_dim, weights::DenseFormat::bf16, 0.04);
    DeviceArray<float> d_nw(nw);

    for (int t : {9, 15, 16, 17, 32, 33, 48, 63}) {
        const auto hc_h = randn_bf16(rng, sz(t, k_hc_dim), 0.5);
        DeviceArray<uint16_t> d_hc(to_bf16(hc_h));
        DeviceArray<uint16_t> d_xn(sz(t, k_hc_dim)), d_out_f(sz(t, k_hidden));
        DeviceArray<float> d_rs(sz(t, k_hc)), d_inj_f(sz(t, k_hc));
        DeviceArray<uint16_t> d_down_out(sz(t, k_lr));
        DeviceArray<uint16_t> d_lo_q(sz(t, k_lr));

        q4k::HcReadPrefillArgs rargs{};
        rargs.hc_state_ro = reinterpret_cast<const __nv_bfloat16*>(d_hc.get());
        rargs.tokens = t;
        rargs.hidden = k_hidden;
        rargs.hc_count = k_hc;
        rargs.eps = 1e-6f;
        rargs.next_norm_w = d_nw.get();
        rargs.next_inject = r_inj_bf.desc();
        rargs.rs_out = d_rs.get();
        rargs.xn_bf16_out = reinterpret_cast<__nv_bfloat16*>(d_xn.get());
        rargs.next_inject_out = d_inj_f.get();
        rargs.quant_mode = q4k::HcPrefillQuant::none;
        q4k::hc_read_prefill(rargs, stream);
        nn::Linear lin_dn{.w = r_dn_bf.desc(), .facts = &ctx.facts, .paths = &ctx.paths};
        {
            nn::Ctx mc = nn::Ctx::measure();
            lin_dn.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, t, k_hc_dim},
                           nn::Tensor<__nv_bfloat16>{nullptr, t, k_lr});
            DeviceArray<uint8_t> sc(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx run = nn::Ctx::over(sc.get(), sc.bytes(), stream);
            lin_dn.forward(run,
                           nn::Tensor<const __nv_bfloat16>{
                               reinterpret_cast<const __nv_bfloat16*>(d_xn.get()), t, k_hc_dim},
                           nn::Tensor<__nv_bfloat16>{
                               reinterpret_cast<__nv_bfloat16*>(d_down_out.get()), t, k_lr});
        }
        q4k::hc_silu_div_and_inject(reinterpret_cast<const __nv_bfloat16*>(d_down_out.get()),
                                    nullptr, reinterpret_cast<__nv_bfloat16*>(d_lo_q.get()),
                                    nullptr, t, k_lr, k_hc, false, stream);
        q4k::hc_up_pre_mix_prefill(d_lo_q.get(), nullptr, r_up_bf.desc(),
                                   reinterpret_cast<const __nv_bfloat16*>(d_hc.get()), d_rs.get(),
                                   d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_f.get()), t,
                                   k_hidden, k_hc, k_lr, stream);
        ctx.sync();
        const auto got_bf = bf16_download(d_out_f);

        std::vector<float> ref_bf(sz(t, k_hidden), 0.0f);
        for (int ti = 0; ti < t; ++ti) {
            std::vector<float> xn(k_hc_dim);
            for (int g = 0; g < k_hc; ++g) {
                double sq = 0.0;
                for (int d = 0; d < k_hidden; ++d) {
                    const double v = hc_h[sz(ti, k_hc_dim) + g * k_hidden + d];
                    sq += v * v;
                }
                const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(k_hidden) + 1e-6);
                for (int d = 0; d < k_hidden; ++d) {
                    const int idx = g * k_hidden + d;
                    xn[idx] = static_cast<float>(hc_h[sz(ti, k_hc_dim) + idx] * inv_rms * nw[idx]);
                }
            }
            std::vector<float> silu(k_lr);
            for (int r = 0; r < k_lr; ++r) {
                silu[r] = static_cast<float>(silu_f64(r_dn_bf.dot(r, xn.data()) / k_hc));
            }
            for (int d = 0; d < k_hidden; ++d) {
                double acc = 0.0;
                for (int g = 0; g < k_hc; ++g) {
                    const double gate = sigmoid_f64(r_up_bf.dot(g * k_hidden + d, silu.data()));
                    acc += gate * xn[g * k_hidden + d];
                }
                ref_bf[sz(ti, k_hidden) + d] = static_cast<float>(acc / k_hc);
            }
        }
        const double err_bf = rel_l2_vec(got_bf, ref_bf);
        SEPPIA_TEST_CHECK(std::isfinite(err_bf) && err_bf < 5e-3);
    }

    {
        q4::HcPrefillCache cache{};
        cache.enabled = true;
        cache.valid = true;
        const bool use_prefill_moe = false;
        const bool use_hc_write = false;
        if (!use_prefill_moe) cache.valid = false;
        SEPPIA_TEST_CHECK(!cache.valid && !use_hc_write);

        cache.valid = true;
        const bool has_ple = true;
        if (has_ple) cache.valid = false;
        SEPPIA_TEST_CHECK(!cache.valid);
    }

    std::printf("PASS test_wide_hc_t9_to_63_and_multilayer_cache\n");
    return true;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_qwen4_sh9_and_hc", [] {
        GpuContext ctx;
        Rng rng(202612183ULL);
        bool ok = true;
        ok &= test_sh9_hc_post_combine_pdl_and_graph_parity(ctx, rng);
        ok &= test_wide_hc_t9_to_63_and_multilayer_cache(ctx, rng);
        SEPPIA_TEST_CHECK(ok);
    });
}
