#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace dense = seppia::kernels::dense;
namespace gdn = seppia::kernels::gdn;
namespace head = seppia::kernels::head;
namespace moe = seppia::kernels::moe;
namespace norm = seppia::kernels::norm;

namespace {

constexpr int k_waves = 30;

std::vector<uint8_t> make_q6k_raw(Rng& rng, int rows, int cols, double sd) {
    const int blocks_per_row = cols / 256;
    std::vector<kernels::BlockQ6_K> blks(static_cast<std::size_t>(rows) * blocks_per_row);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks_per_row; ++b) {
            auto& blk = blks[static_cast<std::size_t>(r) * blocks_per_row + b];
            blk.d = f32_to_f16(static_cast<float>(sd / 16.0 * rng.uniform(0.5, 1.5)));
            for (uint8_t& x : blk.ql) x = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& x : blk.qh) x = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (int8_t& x : blk.scales) {
                x = static_cast<int8_t>(static_cast<int>(rng.next() % 61) - 30);
            }
        }
    }
    std::vector<uint8_t> raw(blks.size() * sizeof(kernels::BlockQ6_K));
    std::memcpy(raw.data(), blks.data(), raw.size());
    return raw;
}

void test_norm_dense_chain(const GpuContext& ctx, Rng& rng) {
    constexpr int k_rows = 512;
    constexpr int k_cols = 512;
    const std::vector<uint8_t> raw = make_q6k_raw(rng, k_rows, k_cols, 0.04);
    DeviceArray<uint8_t> w_raw(raw);
    const std::size_t s8_bytes = dense::s8tc_matrix_bytes(weights::DenseFormat::q6_k, k_rows, k_cols);
    DeviceArray<uint8_t> w_s8(s8_bytes);
    dense::repack_to_s8tc(w_raw.get(), weights::DenseFormat::q6_k, k_rows, k_cols, w_s8.get(),
                          ctx.stream.get());
    ctx.sync();

    weights::Dense w_desc{};
    w_desc.data = w_s8.get();
    w_desc.rows = k_rows;
    w_desc.cols = k_cols;
    w_desc.format = weights::DenseFormat::q6_k;
    w_desc.layout = weights::DenseLayout::s8tc_16x32;

    DeviceArray<float> norm_w(randn(rng, k_cols, 0.1, 1.0));
    dense::q8_1_prewarm_scratch(ctx.stream.get());
    ctx.sync();

    gpu::Paths paths_off = ctx.paths;
    paths_off.pdl = gpu::PdlMode::off;
    gpu::Paths paths_on = ctx.paths;
    paths_on.pdl = gpu::PdlMode::on;

    for (int m : {1, 4}) {
        std::vector<DeviceArray<uint16_t>> x_waves;
        x_waves.reserve(k_waves);
        for (int w = 0; w < k_waves; ++w) {
            x_waves.emplace_back(to_bf16(randn_bf16(rng, static_cast<std::size_t>(m) * k_cols, 0.5)));
        }

        DeviceArray<uint16_t> norm_out(static_cast<std::size_t>(m) * k_cols);
        DeviceArray<uint16_t> y_out(static_cast<std::size_t>(m) * k_rows);

        auto run_waves = [&](const gpu::Paths& p) {
            std::vector<std::vector<uint16_t>> outs(k_waves);
            for (int w = 0; w < k_waves; ++w) {
                norm_out.poison_nan(ctx.stream.get());
                y_out.poison_nan(ctx.stream.get());
                norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(x_waves[w].get()),
                               norm_w.get(), m, k_cols, 1e-6f,
                               reinterpret_cast<__nv_bfloat16*>(norm_out.get()), ctx.stream.get());
                dense::gemv_bf16(norm_out.get(), m, k_cols, w_desc, y_out.get(), ctx.facts, p,
                                 ctx.stream.get());
                ctx.sync();
                outs[w] = y_out.download();
                for (uint16_t v : outs[w]) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(v)));
            }
            return outs;
        };

        const auto ref_waves = run_waves(paths_off);
        const auto pdl_waves = run_waves(paths_on);
        for (int w = 0; w < k_waves; ++w) {
            SEPPIA_TEST_CHECK(ref_waves[w] == pdl_waves[w]);
        }

        verify_graph_capture_parity(
            ctx.stream.get(),
            [&] {
                norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(x_waves[0].get()),
                               norm_w.get(), m, k_cols, 1e-6f,
                               reinterpret_cast<__nv_bfloat16*>(norm_out.get()), ctx.stream.get());
                dense::gemv_bf16(norm_out.get(), m, k_cols, w_desc, y_out.get(), ctx.facts,
                                 paths_on, ctx.stream.get());
            },
            y_out,
            [&] { norm_out.poison_nan(ctx.stream.get()); });
    }
    std::printf("PASS pdl_graph norm+s8tc_q6k (30 waves x M=1,4 + CUDA graph)\n");
}

void test_moe_chain(const GpuContext& ctx, Rng& rng) {
    const moe::Shape shape{.hidden = 512, .inter = 256, .experts = 16, .top_k = 4, .softcap_act = false};
    const std::size_t w13_elems =
        static_cast<std::size_t>(shape.experts) * static_cast<std::size_t>(2 * shape.inter) *
        static_cast<std::size_t>(shape.hidden);
    const std::size_t w2_elems =
        static_cast<std::size_t>(shape.experts) * static_cast<std::size_t>(shape.hidden) *
        static_cast<std::size_t>(shape.inter);

    DeviceArray<uint16_t> w13_dev(to_bf16(randn_bf16(rng, w13_elems, 0.05)));
    DeviceArray<uint16_t> w2_dev(to_bf16(randn_bf16(rng, w2_elems, 0.05)));
    weights::Expert expert{};
    expert.w13 = w13_dev.get();
    expert.w2 = w2_dev.get();
    expert.w13_format = weights::ExpertFormat::bf16;
    expert.w2_format = weights::ExpertFormat::bf16;
    expert.gate_up = weights::GateUpLayout::split;

    moe::LaunchPolicy pol_off{};
    pol_off.cc = ctx.facts.cc_major * 10 + ctx.facts.cc_minor;
    pol_off.sms = ctx.facts.sms;
    pol_off.smem_block_optin_bytes = ctx.facts.smem_block_optin_bytes;
    pol_off.has_fp8 = ctx.facts.has_fp8;
    pol_off.has_clusters = ctx.facts.has_clusters;
    pol_off.pdl = false;

    moe::LaunchPolicy pol_on = pol_off;
    pol_on.pdl = ctx.facts.has_pdl;

    const moe::WorkspaceBytes wb = moe::workspace_bytes(pol_on, 4, 0, shape);
    DeviceArray<uint8_t> ws_scratch(std::max<std::size_t>(wb.scratch_bytes, 256));
    DeviceArray<uint32_t> ws_cnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 16));
    moe::Workspace ws{ws_scratch.get(), ws_scratch.bytes(), ws_cnt.get(), ws_cnt.bytes()};

    for (int m : {1, 4}) {
        std::vector<DeviceArray<uint16_t>> x_waves;
        std::vector<DeviceArray<int32_t>> idx_waves;
        std::vector<DeviceArray<float>> wts_waves;
        x_waves.reserve(k_waves);
        idx_waves.reserve(k_waves);
        wts_waves.reserve(k_waves);

        for (int w = 0; w < k_waves; ++w) {
            x_waves.emplace_back(to_bf16(randn_bf16(rng, static_cast<std::size_t>(m) * shape.hidden, 0.4)));
            std::vector<int32_t> idx(static_cast<std::size_t>(m) * shape.top_k);
            std::vector<float> wts(static_cast<std::size_t>(m) * shape.top_k);
            for (int r = 0; r < m; ++r) {
                float sum = 0.0f;
                for (int k = 0; k < shape.top_k; ++k) {
                    idx[static_cast<std::size_t>(r) * shape.top_k + k] =
                        static_cast<int32_t>((w + r * 3 + k * 4) % shape.experts);
                    const float wk = static_cast<float>(rng.uniform(0.1, 1.0));
                    wts[static_cast<std::size_t>(r) * shape.top_k + k] = wk;
                    sum += wk;
                }
                for (int k = 0; k < shape.top_k; ++k) {
                    wts[static_cast<std::size_t>(r) * shape.top_k + k] /= sum;
                }
            }
            idx_waves.emplace_back(idx);
            wts_waves.emplace_back(wts);
        }

        DeviceArray<uint16_t> act_buf(static_cast<std::size_t>(m) * shape.top_k * shape.inter);
        DeviceArray<float> out_buf(static_cast<std::size_t>(m) * shape.hidden);

        auto run_waves = [&](const moe::LaunchPolicy& pol) {
            std::vector<std::vector<float>> outs(k_waves);
            for (int w = 0; w < k_waves; ++w) {
                ws_scratch.poison(0xFF, ctx.stream.get());
                act_buf.poison_nan(ctx.stream.get());
                out_buf.poison_nan(ctx.stream.get());
                moe::up(x_waves[w].get(), m, idx_waves[w].get(), expert, act_buf.get(), pol,
                        ctx.stream.get(), shape);
                moe::down(act_buf.get(), m, idx_waves[w].get(), wts_waves[w].get(), expert, nullptr,
                          nullptr, out_buf.get(), nullptr, ws, pol, ctx.stream.get(), shape);
                ctx.sync();
                outs[w] = out_buf.download();
                for (float v : outs[w]) SEPPIA_TEST_CHECK(std::isfinite(v));
            }
            return outs;
        };

        const auto ref_waves = run_waves(pol_off);
        const auto pdl_waves = run_waves(pol_on);
        for (int w = 0; w < k_waves; ++w) {
            SEPPIA_TEST_CHECK(std::memcmp(ref_waves[w].data(), pdl_waves[w].data(),
                                          ref_waves[w].size() * sizeof(float)) == 0);
        }

        verify_graph_capture_parity(
            ctx.stream.get(),
            [&] {
                moe::up(x_waves[0].get(), m, idx_waves[0].get(), expert, act_buf.get(), pol_on,
                        ctx.stream.get(), shape);
                moe::down(act_buf.get(), m, idx_waves[0].get(), wts_waves[0].get(), expert, nullptr,
                          nullptr, out_buf.get(), nullptr, ws, pol_on, ctx.stream.get(), shape);
            },
            out_buf,
            [&] {
                ws_scratch.poison(0xFF, ctx.stream.get());
                act_buf.poison_nan(ctx.stream.get());
            });
    }
    std::printf("PASS pdl_graph moe up+down (30 waves x M=1,4 + CUDA graph)\n");
}

void test_gdn_head_chain(const GpuContext& ctx, Rng& rng) {
    const gdn::Shape shape{.k_heads = 2, .v_heads = 4, .head_dim = 128, .conv_k = 4, .rms_eps = 1e-6f};
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    constexpr int k_vocab = 512;
    constexpr int k_m = 2;

    DeviceArray<float> conv_w(randn(rng, static_cast<std::size_t>(shape.conv_k) * qkv_dim, 0.05));
    DeviceArray<float> a_log(randn(rng, shape.v_heads, 0.1, -0.5));
    DeviceArray<float> dt_bias(randn(rng, shape.v_heads, 0.05));
    DeviceArray<uint16_t> head_w_dev(to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_vocab) * val_dim, 0.05)));

    weights::Dense head_w{};
    head_w.data = head_w_dev.get();
    head_w.rows = k_vocab;
    head_w.cols = val_dim;
    head_w.format = weights::DenseFormat::bf16;

    const std::vector<float> init_conv_state = randn(rng, shape.conv_state_elems(), 0.1);
    const std::vector<float> init_rec_state = randn(rng, shape.recurrent_state_elems(), 0.05);
    DeviceArray<float> init_conv_dev(init_conv_state);
    DeviceArray<float> init_rec_dev(init_rec_state);
    DeviceArray<float> conv_state(shape.conv_state_elems());
    DeviceArray<float> rec_state(shape.recurrent_state_elems());

    DeviceArray<uint16_t> conv_out(static_cast<std::size_t>(k_m) * qkv_dim);
    DeviceArray<uint16_t> gdn_out(static_cast<std::size_t>(k_m) * val_dim);
    DeviceArray<float> logits(static_cast<std::size_t>(k_m) * k_vocab);
    DeviceArray<int32_t> argmax_out(k_m);

    const head::WorkspaceBytes hwb = head::workspace_bytes(k_m);
    DeviceArray<uint8_t> hws_scratch(hwb.scratch_bytes);
    DeviceArray<uint32_t> hws_cnt(hwb.counter_bytes / sizeof(uint32_t));
    const head::Workspace hws{hws_scratch.get(), hws_scratch.bytes(), hws_cnt.get(), hws_cnt.bytes()};

    std::vector<DeviceArray<uint16_t>> qkv_waves;
    std::vector<DeviceArray<uint16_t>> a_waves;
    std::vector<DeviceArray<uint16_t>> b_waves;
    qkv_waves.reserve(k_waves);
    a_waves.reserve(k_waves);
    b_waves.reserve(k_waves);
    for (int w = 0; w < k_waves; ++w) {
        qkv_waves.emplace_back(to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_m) * qkv_dim, 0.3)));
        a_waves.emplace_back(to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_m) * shape.v_heads, 0.2)));
        b_waves.emplace_back(to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_m) * shape.v_heads, 0.2)));
    }

    gpu::Paths paths_off = ctx.paths;
    paths_off.pdl = gpu::PdlMode::off;
    gpu::Paths paths_on = ctx.paths;
    paths_on.pdl = gpu::PdlMode::on;

    auto launch_step = [&](int w, const gpu::Paths& p) {
        gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(qkv_waves[w].get()), conv_w.get(),
                         conv_state.get(), conv_state.get(),
                         reinterpret_cast<__nv_bfloat16*>(conv_out.get()), k_m, qkv_dim,
                         shape.conv_k, ctx.stream.get());
        const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(conv_out.get());
        const auto* k_ptr = q_ptr + shape.key_dim();
        const auto* v_ptr = k_ptr + shape.key_dim();
        gdn::recurrent_step_fused(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim,
                                  reinterpret_cast<const __nv_bfloat16*>(a_waves[w].get()),
                                  reinterpret_cast<const __nv_bfloat16*>(b_waves[w].get()),
                                  a_log.get(), dt_bias.get(), true, rec_state.get(),
                                  rec_state.get(),
                                  reinterpret_cast<__nv_bfloat16*>(gdn_out.get()), k_m,
                                  ctx.stream.get());
        dense::gemv(gdn_out.get(), k_m, val_dim, head_w, logits.get(), ctx.facts, p,
                    ctx.stream.get());
        head::argmax(logits.get(), k_m, k_vocab, k_vocab, argmax_out.get(), hws, ctx.stream.get());
    };

    auto run_waves = [&](const gpu::Paths& p) {
        CUDA_CHECK(cudaMemcpyAsync(conv_state.get(), init_conv_dev.get(), conv_state.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(rec_state.get(), init_rec_dev.get(), rec_state.bytes(),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
        struct WaveOut {
            std::vector<float> logits;
            std::vector<int32_t> argmax;
        };
        std::vector<WaveOut> outs(k_waves);
        for (int w = 0; w < k_waves; ++w) {
            conv_out.poison_nan(ctx.stream.get());
            gdn_out.poison_nan(ctx.stream.get());
            logits.poison_nan(ctx.stream.get());
            hws_scratch.poison(0xFF, ctx.stream.get());
            argmax_out.poison(0xFF, ctx.stream.get());
            launch_step(w, p);
            ctx.sync();
            outs[w].logits = logits.download();
            outs[w].argmax = argmax_out.download();
            for (float v : outs[w].logits) SEPPIA_TEST_CHECK(std::isfinite(v));
            for (int32_t tok : outs[w].argmax) SEPPIA_TEST_CHECK(tok >= 0 && tok < k_vocab);
        }
        return outs;
    };

    const auto ref_waves = run_waves(paths_off);
    const auto pdl_waves = run_waves(paths_on);
    for (int w = 0; w < k_waves; ++w) {
        SEPPIA_TEST_CHECK(std::memcmp(ref_waves[w].logits.data(), pdl_waves[w].logits.data(),
                                      ref_waves[w].logits.size() * sizeof(float)) == 0);
        SEPPIA_TEST_CHECK(ref_waves[w].argmax == pdl_waves[w].argmax);
    }

    verify_graph_capture_parity(
        ctx.stream.get(),
        [&] { launch_step(0, paths_on); },
        argmax_out,
        [&] {
            CUDA_CHECK(cudaMemcpyAsync(conv_state.get(), init_conv_dev.get(), conv_state.bytes(),
                                       cudaMemcpyDeviceToDevice, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(rec_state.get(), init_rec_dev.get(), rec_state.bytes(),
                                       cudaMemcpyDeviceToDevice, ctx.stream.get()));
            conv_out.poison_nan(ctx.stream.get());
            gdn_out.poison_nan(ctx.stream.get());
            logits.poison_nan(ctx.stream.get());
            hws_scratch.poison(0xFF, ctx.stream.get());
        });
    std::printf("PASS pdl_graph gdn+head+argmax (30 waves M=%d + CUDA graph)\n", k_m);
}

void test_s8tc_router_qwen4_moe_pdl_chain(const GpuContext& ctx, Rng& rng) {
    gpu::Facts f188 = ctx.facts;
    f188.sms = 188;
    gpu::Paths paths_off = ctx.paths;
    paths_off.pdl = gpu::PdlMode::off;
    gpu::Paths paths_on = ctx.paths;
    paths_on.pdl = gpu::PdlMode::on;
    dense::q8_1_prewarm_scratch(ctx.stream.get());
    ctx.sync();

    auto make_s8tc = [&](int rows, int cols, DeviceArray<uint8_t>& tiles) {
        const std::vector<uint8_t> raw = make_q6k_raw(rng, rows, cols, 0.03);
        DeviceArray<uint8_t> w_raw(raw);
        const std::size_t bytes = dense::s8tc_matrix_bytes(weights::DenseFormat::q6_k, rows, cols);
        tiles = DeviceArray<uint8_t>(bytes);
        dense::repack_to_s8tc(w_raw.get(), weights::DenseFormat::q6_k, rows, cols, tiles.get(),
                              ctx.stream.get());
        weights::Dense w{};
        w.data = tiles.get();
        w.rows = rows;
        w.cols = cols;
        w.format = weights::DenseFormat::q6_k;
        w.layout = weights::DenseLayout::s8tc_16x32;
        return w;
    };

    DeviceArray<uint8_t> t_dn, t_up, t_g, t_u, t_o;
    const weights::Dense w_dn = make_s8tc(260, 8192, t_dn);
    const weights::Dense w_up = make_s8tc(8192, 256, t_up);
    const weights::Dense w_g = make_s8tc(512, 2048, t_g);
    const weights::Dense w_u = make_s8tc(512, 2048, t_u);
    const weights::Dense w_o = make_s8tc(2048, 512, t_o);
    DeviceArray<uint16_t> r_w(to_bf16(randn_bf16(rng, std::size_t{256} * 2048, 0.03)));
    DeviceArray<uint16_t> ex_w(to_bf16(randn_bf16(rng, 2048, 0.03)));
    ctx.sync();

    for (int m : {1, 8}) {
        std::vector<DeviceArray<uint16_t>> xn_waves;
        xn_waves.reserve(k_waves);
        for (int w = 0; w < k_waves; ++w) {
            xn_waves.emplace_back(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(m) * 8192, 0.4)));
        }
        DeviceArray<uint16_t> silu_out(static_cast<std::size_t>(m) * 256);
        DeviceArray<float> tail_out(static_cast<std::size_t>(m) * 4);
        DeviceArray<uint16_t> mix_out(static_cast<std::size_t>(m) * 2048);
        DeviceArray<uint16_t> sw_out(static_cast<std::size_t>(m) * 512);
        DeviceArray<uint16_t> dn_out(static_cast<std::size_t>(m) * 2048);
        DeviceArray<uint16_t> ex_out(static_cast<std::size_t>(m));
        DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * 8);
        DeviceArray<float> wts(static_cast<std::size_t>(m) * 8);
        const dense::WorkspaceBytes rwb = dense::workspace_bytes(f188, paths_on, m, 256);
        DeviceArray<uint8_t> rscr(
            std::max(rwb.scratch_bytes, static_cast<std::size_t>(m) * 256 * sizeof(float)));
        DeviceArray<uint32_t> rcnt(std::max<std::size_t>(rwb.counter_bytes / sizeof(uint32_t), 16));

        dense::SiluQ8Spec sspec{256, 4, 0.25f, 2.0f, 0, 1};
        dense::GatedMixSpec mspec{4, 2048, 1, 0, true, nullptr, 0, 0};

        auto launch_chain = [&](int w, const gpu::Paths& p) {
            dense::gemv_silu_q8(xn_waves[w].get(), m, 8192, w_dn, sspec, false, silu_out.get(),
                                tail_out.get(), f188, p, ctx.stream.get());
            dense::gemv_gated_mix(silu_out.get(), xn_waves[w].get(), m, 256, w_up, mspec, true,
                                  mix_out.get(), f188, p, ctx.stream.get());
            SEPPIA_TEST_CHECK(dense::gemv_swiglu_bf16_prepared(
                mix_out.get(), m, 2048, w_g, w_u, sw_out.get(), f188, p, ctx.stream.get(), 0, 1));
            dense::gemv_bf16_prepared(sw_out.get(), m, 512, w_o, dn_out.get(), f188, p,
                                      ctx.stream.get(), 1);
            dense::Router rargs{};
            rargs.x_bf16 = dn_out.get();
            rargs.m = m;
            rargs.w_bf16 = r_w.get();
            rargs.idx = idx.get();
            rargs.wts = wts.get();
            rargs.hidden = 2048;
            rargs.experts = 256;
            rargs.top_k = 8;
            rargs.score = RouterScore::softmax;
            rargs.extra_row_w_bf16 = ex_w.get();
            rargs.extra_row_out_bf16 = ex_out.get();
            rargs.workspace = {rscr.get(), rscr.bytes(), rcnt.get(), rcnt.bytes()};
            dense::router(rargs, f188, p, ctx.stream.get());
        };

        auto run_waves = [&](const gpu::Paths& p) {
            CUDA_CHECK(cudaMemsetAsync(rcnt.get(), 0, rcnt.bytes(), ctx.stream.get()));
            std::vector<std::vector<int32_t>> idxs(k_waves);
            std::vector<std::vector<float>> wtss(k_waves);
            for (int w = 0; w < k_waves; ++w) {
                silu_out.poison_nan(ctx.stream.get());
                tail_out.poison_nan(ctx.stream.get());
                mix_out.poison_nan(ctx.stream.get());
                sw_out.poison_nan(ctx.stream.get());
                dn_out.poison_nan(ctx.stream.get());
                rscr.poison(0xFF, ctx.stream.get());
                idx.poison(0xFF, ctx.stream.get());
                wts.poison_nan(ctx.stream.get());
                launch_chain(w, p);
                ctx.sync();
                idxs[w] = idx.download();
                wtss[w] = wts.download();
                for (float v : wtss[w]) SEPPIA_TEST_CHECK(std::isfinite(v));
            }
            return std::make_pair(idxs, wtss);
        };

        const auto [ref_i, ref_w] = run_waves(paths_off);
        const auto [pdl_i, pdl_w] = run_waves(paths_on);
        for (int w = 0; w < k_waves; ++w) {
            SEPPIA_TEST_CHECK(ref_i[w] == pdl_i[w]);
            SEPPIA_TEST_CHECK(std::memcmp(ref_w[w].data(), pdl_w[w].data(),
                                          ref_w[w].size() * sizeof(float)) == 0);
        }

        verify_graph_capture_parity(
            ctx.stream.get(),
            [&] { launch_chain(0, paths_on); },
            wts,
            [&] {
                CUDA_CHECK(cudaMemsetAsync(rcnt.get(), 0, rcnt.bytes(), ctx.stream.get()));
                silu_out.poison_nan(ctx.stream.get());
                mix_out.poison_nan(ctx.stream.get());
                sw_out.poison_nan(ctx.stream.get());
                dn_out.poison_nan(ctx.stream.get());
                rscr.poison(0xFF, ctx.stream.get());
            });
    }
    std::printf("PASS pdl_graph s8tc_split+router256 (30 waves x M=1,8 + CUDA graph)\n");

    const moe::Shape q4_sh{.hidden = 2048, .inter = 512, .experts = 256, .top_k = 8, .softcap_act = false};
    constexpr int k_q4_max_m = 8;
    constexpr int k_q4_e_alloc = 32;
    auto make_kquant_w2 = [&](weights::ExpertFormat fmt) {
        const std::size_t blk_bytes = (fmt == weights::ExpertFormat::q4_k)
                                          ? sizeof(kernels::BlockQ4_K)
                                          : (fmt == weights::ExpertFormat::q5_k)
                                                ? sizeof(kernels::BlockQ5_K)
                                                : sizeof(kernels::BlockQ6_K);
        const std::size_t rb = static_cast<std::size_t>(q4_sh.inter / 256) * blk_bytes;
        std::vector<uint8_t> buf(static_cast<std::size_t>(k_q4_e_alloc) * q4_sh.hidden * rb);
        for (uint8_t& b : buf) b = static_cast<uint8_t>(rng.next() & 0x3Fu);
        return DeviceArray<uint8_t>(buf);
    };
    moe::LaunchPolicy pol_off{};
    pol_off.cc = ctx.facts.cc_major * 10 + ctx.facts.cc_minor;
    pol_off.sms = 188;
    pol_off.smem_block_optin_bytes = ctx.facts.smem_block_optin_bytes;
    pol_off.has_fp8 = ctx.facts.has_fp8;
    pol_off.has_clusters = ctx.facts.has_clusters;
    pol_off.pdl = false;
    moe::LaunchPolicy pol_on = pol_off;
    pol_on.pdl = ctx.facts.has_pdl;
    const moe::WorkspaceBytes mwb = moe::workspace_bytes(pol_on, k_q4_max_m, 0, q4_sh);
    DeviceArray<uint8_t> mscr(std::max<std::size_t>(mwb.scratch_bytes, 256));
    DeviceArray<uint32_t> mcnt(std::max<std::size_t>(mwb.counter_bytes / sizeof(uint32_t), 128));
    moe::Workspace mws{mscr.get(), mscr.bytes(), mcnt.get(), mcnt.bytes()};
    DeviceArray<uint16_t> act_buf(to_bf16(
        randn_bf16(rng, static_cast<std::size_t>(k_q4_max_m) * q4_sh.top_k * q4_sh.inter, 0.3)));
    std::vector<int32_t> idx_h(static_cast<std::size_t>(k_q4_max_m) * q4_sh.top_k);
    std::vector<float> wts_h(static_cast<std::size_t>(k_q4_max_m) * q4_sh.top_k, 0.125f);
    for (int mi = 0; mi < k_q4_max_m; ++mi) {
        for (int k = 0; k < q4_sh.top_k; ++k) {
            idx_h[static_cast<std::size_t>(mi) * q4_sh.top_k + k] =
                (mi * 3 + k * 4) % k_q4_e_alloc;
        }
    }
    DeviceArray<int32_t> didx(idx_h);
    DeviceArray<float> dwts(wts_h);

    for (auto fmt : {weights::ExpertFormat::q4_k, weights::ExpertFormat::q5_k,
                     weights::ExpertFormat::q6_k}) {
        DeviceArray<uint8_t> w2_dev = make_kquant_w2(fmt);
        weights::Expert ex{};
        ex.w2 = w2_dev.get();
        ex.w2_format = fmt;
        for (int q4_m : {1, k_q4_max_m}) {
            DeviceArray<float> mout(static_cast<std::size_t>(q4_m) * q4_sh.hidden);
            auto run_once = [&](const moe::LaunchPolicy& pol) {
                mscr.poison(0xFF, ctx.stream.get());
                mout.poison_nan(ctx.stream.get());
                moe::down(act_buf.get(), q4_m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                          mout.get(), nullptr, mws, pol, ctx.stream.get(), q4_sh);
                ctx.sync();
                return mout.download();
            };
            const auto ref_o = run_once(pol_off);
            const auto pdl_o = run_once(pol_on);
            SEPPIA_TEST_CHECK(
                std::memcmp(ref_o.data(), pdl_o.data(), ref_o.size() * sizeof(float)) == 0);
            verify_graph_capture_parity(
                ctx.stream.get(),
                [&] {
                    moe::down(act_buf.get(), q4_m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                              mout.get(), nullptr, mws, pol_on, ctx.stream.get(), q4_sh);
                },
                mout,
                [&] { mscr.poison(0xFF, ctx.stream.get()); });
        }
    }
    std::printf("PASS pdl_graph qwen4 moe::down q4_k/q5_k/q6_k (M=1,8 + CUDA graph)\n");
}

void test_wave2a_s8tc_m64_and_sh9_pdl(const GpuContext& ctx, Rng& rng) {
    constexpr int k_h = 512;
    constexpr int k_i = 512;
    constexpr int k_e = 16;
    constexpr int k_k = 4;
    constexpr moe::Shape sh{k_h, k_i, k_e, k_k, false};
    const Stream stream = ctx.stream.get();

    const auto iq_sp = weights::expert_spec(weights::ExpertFormat::iq4_xs);
    const std::size_t w13_rb = static_cast<std::size_t>(k_h / iq_sp.qk) * iq_sp.block_bytes;
    const std::size_t w2_rb = static_cast<std::size_t>(k_i / iq_sp.qk) * iq_sp.block_bytes;
    std::vector<uint8_t> h13(static_cast<std::size_t>(k_e) * 2 * k_i * w13_rb);
    std::vector<uint8_t> h2(static_cast<std::size_t>(k_e) * k_h * w2_rb);
    for (auto& b : h13) b = static_cast<uint8_t>(rng.uniform(1, 250));
    for (auto& b : h2) b = static_cast<uint8_t>(rng.uniform(1, 250));
    DeviceArray<uint8_t> dw13(h13), dw2(h2);
    moe::repack_s8tc_inplace(dw13.get(), k_e, 2 * k_i, k_h, weights::ExpertFormat::iq4_xs, stream);
    moe::repack_s8tc_inplace(dw2.get(), k_e, k_h, k_i, weights::ExpertFormat::iq4_xs, stream);

    weights::Expert ex{};
    ex.w13 = dw13.get();
    ex.w2 = dw2.get();
    ex.w13_format = weights::ExpertFormat::iq4_xs;
    ex.w2_format = weights::ExpertFormat::iq4_xs;
    ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
    ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
    ex.gate_up = weights::GateUpLayout::split;

    moe::LaunchPolicy pol_off{};
    pol_off.cc = ctx.facts.cc();
    pol_off.sms = ctx.facts.sms;
    pol_off.smem_block_optin_bytes = ctx.facts.smem_block_optin_bytes;
    pol_off.pdl = false;
    moe::LaunchPolicy pol_on = pol_off;
    pol_on.pdl = ctx.facts.has_pdl;

    {
        constexpr int m = 64;
        DeviceArray<uint16_t> dx(to_bf16(randn_bf16(rng, static_cast<std::size_t>(m) * k_h, 0.5)));
        std::vector<int32_t> idx(static_cast<std::size_t>(m) * k_k);
        for (int t = 0; t < m; ++t) {
            for (int k = 0; k < k_k; ++k) idx[static_cast<std::size_t>(t) * k_k + k] = (t + k * 3) % k_e;
        }
        DeviceArray<int32_t> didx(idx);
        DeviceArray<float> dwts(std::vector<float>(static_cast<std::size_t>(m) * k_k, 0.25f));
        DeviceArray<float> dout_off(static_cast<std::size_t>(m) * k_h);
        DeviceArray<float> dout_on(static_cast<std::size_t>(m) * k_h);
        DeviceArray<uint8_t> dws(moe::s8tc_decode_scratch_bytes(m, sh));
        const moe::Workspace ws{dws.get(), dws.bytes(), nullptr, 0};

        dws.poison(0xFF, stream);
        dout_off.poison_nan(stream);
        moe::up_down_s8tc(dx.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout_off.get(),
                          nullptr, nullptr, ws, pol_off, stream, sh);
        ctx.sync();
        const auto ref_v = dout_off.download();

        for (int wave = 0; wave < 30; ++wave) {
            dws.poison(0xFF, stream);
            dout_on.poison_nan(stream);
            moe::up_down_s8tc(dx.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                              dout_on.get(), nullptr, nullptr, ws, pol_on, stream, sh);
        }
        ctx.sync();
        const auto got_v = dout_on.download();
        SEPPIA_TEST_CHECK(
            std::memcmp(ref_v.data(), got_v.data(), ref_v.size() * sizeof(float)) == 0);
    }

    {
        constexpr int m = 4;
        std::vector<uint8_t> qg(static_cast<std::size_t>(k_i) * k_h, 7);
        std::vector<uint16_t> sg(static_cast<std::size_t>(k_i) * (k_h / 32), 0x3800u);
        DeviceArray<uint8_t> dqg(qg), dqu(qg), dqd(qg);
        DeviceArray<uint16_t> dsg(sg), dsu(sg), dsd(sg);
        auto make_w = [](const void* q, const void* s, int r, int c) {
            weights::Dense w{};
            w.data = q;
            w.scales = s;
            w.rows = r;
            w.cols = c;
            w.format = weights::DenseFormat::q8_0;
            w.layout = weights::DenseLayout::row_major;
            return w;
        };
        DeviceArray<uint16_t> dx(to_bf16(randn_bf16(rng, static_cast<std::size_t>(m) * k_h, 0.5)));
        std::vector<int32_t> idx(static_cast<std::size_t>(m) * k_k);
        for (int t = 0; t < m; ++t) {
            for (int k = 0; k < k_k; ++k) idx[static_cast<std::size_t>(t) * k_k + k] = (t + k) % k_e;
        }
        DeviceArray<int32_t> didx(idx);
        DeviceArray<float> dwts(std::vector<float>(static_cast<std::size_t>(m) * k_k, 0.25f));
        DeviceArray<uint16_t> dsh_off(static_cast<std::size_t>(m) * k_h);
        DeviceArray<uint16_t> dsh_on(static_cast<std::size_t>(m) * k_h);
        DeviceArray<uint8_t> dws(moe::s8tc_decode_scratch_bytes(m, sh, k_i));
        const moe::Workspace ws{dws.get(), dws.bytes(), nullptr, 0};

        moe::SharedExpert shared_off{
            .gate = make_w(dqg.get(), dsg.get(), k_i, k_h),
            .up = make_w(dqu.get(), dsu.get(), k_i, k_h),
            .down = make_w(dqd.get(), dsd.get(), k_h, k_i),
            .out_bf16 = dsh_off.get(),
        };
        moe::SharedExpert shared_on = shared_off;
        shared_on.out_bf16 = dsh_on.get();

        dws.poison(0xFF, stream);
        dsh_off.poison(0xFF, stream);
        (void)moe::up_down_s8tc_slots(dx.get(), m, didx.get(), dwts.get(), ex, ws, pol_off, stream,
                                      sh, nullptr, nullptr, nullptr, &shared_off);
        ctx.sync();
        const auto ref_sh = dsh_off.download();

        for (int wave = 0; wave < 30; ++wave) {
            dws.poison(0xFF, stream);
            dsh_on.poison(0xFF, stream);
            (void)moe::up_down_s8tc_slots(dx.get(), m, didx.get(), dwts.get(), ex, ws, pol_on,
                                          stream, sh, nullptr, nullptr, nullptr, &shared_on);
        }
        ctx.sync();
        SEPPIA_TEST_CHECK(dsh_on.download() == ref_sh);
    }
    std::printf("PASS pdl_graph wave2a s8tc M=64 & SharedExpert 30-wave poison_nan parity\n");
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_pdl_graph", [] {
        GpuContext ctx;
        Rng rng(0x9D16AA9FULL);
        test_norm_dense_chain(ctx, rng);
        test_moe_chain(ctx, rng);
        test_gdn_head_chain(ctx, rng);
        test_s8tc_router_qwen4_moe_pdl_chain(ctx, rng);
        test_wave2a_s8tc_m64_and_sh9_pdl(ctx, rng);
    });
}
