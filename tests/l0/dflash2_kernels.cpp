#include "core/convert.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "dflash2_oracle.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "l0_common.h"
#include "models/common/dflash2.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::dflash2;
using namespace seppia::test::l0;

const __nv_bfloat16* bf16_c(const DeviceArray<uint16_t>& a) {
    return reinterpret_cast<const __nv_bfloat16*>(a.get());
}
__nv_bfloat16* bf16_m(DeviceArray<uint16_t>& a) {
    return reinterpret_cast<__nv_bfloat16*>(a.get());
}

std::vector<double> ref_gemv(const std::vector<float>& x, const std::vector<double>& w, int m,
                             int rows, int cols, const std::vector<float>* init = nullptr,
                             bool add = false) {
    std::vector<double> ref(static_cast<std::size_t>(m) * rows, 0.0);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < rows; ++r) {
            double acc = (add && init != nullptr)
                             ? static_cast<double>((*init)[static_cast<std::size_t>(mi) * rows + r])
                             : 0.0;
            for (int c = 0; c < cols; ++c) {
                acc += static_cast<double>(x[static_cast<std::size_t>(mi) * cols + c]) *
                       w[static_cast<std::size_t>(r) * cols + c];
            }
            ref[static_cast<std::size_t>(mi) * rows + r] = acc;
        }
    }
    return ref;
}

double top1_softmax_prob(const std::vector<double>& scores, int slot, int top_k, double temp) {
    const std::size_t base = static_cast<std::size_t>(slot) * top_k;
    double mx = scores[base];
    for (int c = 1; c < top_k; ++c) mx = std::max(mx, scores[base + c]);
    double z = 0.0;
    for (int c = 0; c < top_k; ++c) z += std::exp((scores[base + c] - mx) / temp);
    return 1.0 / z;
}

void test_grouped_conv(GpuContext& ctx) {
    Rng rng(101);
    const int tokens = 8, hidden = 2304, block_size = 8, taps = 2, group_size = 16;
    const int ng = hidden / group_size, delta_stride = 2 * taps * ng;

    const auto x_f = randn_bf16(rng, tokens * hidden, 0.5);
    const auto d_f = randn_bf16(rng, tokens * delta_stride, 0.25);
    const auto b_f = randn_bf16(rng, 2 * taps * hidden, 0.5);
    const auto res_f = randn_bf16(rng, tokens * hidden, 0.5);

    DeviceArray<uint16_t> x_dev(to_bf16(x_f)), d_dev(to_bf16(d_f)), b_dev(to_bf16(b_f));
    DeviceArray<uint16_t> out_dev(tokens * hidden), res_dev(to_bf16(res_f));

    dflash2::kernels::grouped_conv(bf16_c(x_dev), bf16_c(d_dev), bf16_c(b_dev), bf16_m(out_dev),
                                   tokens, hidden, block_size, taps, group_size, delta_stride, 0,
                                   false, ctx.stream.get());
    dflash2::kernels::grouped_conv(bf16_c(x_dev), bf16_c(d_dev),
                                   bf16_c(b_dev) + static_cast<std::size_t>(taps) * hidden,
                                   bf16_m(res_dev), tokens, hidden, block_size, taps, group_size,
                                   delta_stride, taps * ng, true, ctx.stream.get());
    ctx.sync();

    const auto x_d = to_f64(x_f), d_d = to_f64(d_f);
    const auto ref0 = grouped_conv_ref(x_d, d_d, to_f64(std::vector<float>(b_f.begin(), b_f.begin() + taps * hidden)),
                                       tokens, hidden, block_size, taps, group_size, delta_stride, 0);
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_grouped_conv_side0", 1e-2, 1e-2, 1.0})(bf16_download(out_dev), ref0));

    auto ref1 = grouped_conv_ref(x_d, d_d, to_f64(std::vector<float>(b_f.begin() + taps * hidden, b_f.end())),
                                 tokens, hidden, block_size, taps, group_size, delta_stride, taps * ng);
    for (std::size_t i = 0; i < ref1.size(); ++i) ref1[i] += static_cast<double>(res_f[i]);
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_grouped_conv_side1_add", 1.5e-2, 1.5e-2, 1.0})(bf16_download(res_dev), ref1));
}

void test_block_attention(GpuContext& ctx) {
    struct Case { int hd; int64_t prefix; int ring; int win; bool causal; uint64_t seed; const char* label; };
    for (const Case& tc : {
             Case{128, 0, 256, 256, false, 201, "dflash2_attn_d128_empty"},
             {128, 73, 256, 256, false, 202, "dflash2_attn_d128_mid"},
             {128, 619, 256, 256, false, 203, "dflash2_attn_d128_wrap"},
             {64, 150, 128, 128, false, 204, "dflash2_attn_d64_wrap"},
             {128, 0, 256, 256, true, 205, "dflash2_attn_d128_causal_empty"},
             {128, 619, 256, 256, true, 206, "dflash2_attn_d128_causal_wrap"},
             {128, 800, 512, 512, false, 207, "dflash2_attn_d128_win512"},
         }) {
        Rng rng(tc.seed);
        const int bs = 8, qh = 32, kvh = 8, qd = qh * tc.hd, kvd = kvh * tc.hd;
        const auto q_f = randn_bf16(rng, bs * qd, 0.35), kb_f = randn_bf16(rng, bs * kvd, 0.35),
                   vb_f = randn_bf16(rng, bs * kvd, 0.35), kr_f = randn_bf16(rng, tc.ring * kvd, 0.35),
                   vr_f = randn_bf16(rng, tc.ring * kvd, 0.35);
        DeviceArray<uint16_t> q_d(to_bf16(q_f)), kb_d(to_bf16(kb_f)), vb_d(to_bf16(vb_f)),
            kr_d(to_bf16(kr_f)), vr_d(to_bf16(vr_f)), out_d(bs * qd), out_sp_d(bs * qd);
        DeviceArray<int64_t> pos_d(std::vector<int64_t>{tc.prefix});
        const std::size_t ws_b = dflash2::kernels::block_attention_scratch_bytes(bs, qh, kvh, tc.hd);
        DeviceArray<float> ws_d(ws_b / sizeof(float));

        dflash2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(kr_d), bf16_c(vr_d),
                                          bf16_m(out_d), bs, qh, kvh, tc.hd, pos_d.get(), 0, tc.ring, tc.win,
                                          tc.causal, ctx.stream.get());
        dflash2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(kr_d), bf16_c(vr_d),
                                          bf16_m(out_sp_d), bs, qh, kvh, tc.hd, pos_d.get(), 0, tc.ring, tc.win,
                                          tc.causal, ctx.stream.get(), ws_d.get(), ws_b);
        ctx.sync();
        const auto ref = block_attention_ref(to_f64(q_f), to_f64(kb_f), to_f64(vb_f), to_f64(kr_f), to_f64(vr_f),
                                             bs, qh, kvh, tc.hd, tc.prefix, tc.ring, tc.win, tc.causal);
        OracleCheck chk{tc.label, 1.5e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(out_d), ref) && chk(bf16_download(out_sp_d), ref));
    }
}

void test_topk_candidates(GpuContext& ctx) {
    Rng rng(301);
    const int rows = 7, valid_vocab = 200058, row_stride = 200064;
    std::vector<float> logits(static_cast<std::size_t>(rows) * row_stride, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * row_stride;
        for (int c = 0; c < valid_vocab; ++c) logits[base + c] = static_cast<float>(rng.normal() * 4.0);
        logits[base + 100] = 25.0f;
        logits[base + 50000] = 25.0f;
        for (int c = valid_vocab; c < row_stride; ++c) logits[base + c] = 1e6f;
    }
    DeviceArray<float> logits_dev(logits);
    for (int top_k : {1, 16, 24, 32}) {
        DeviceArray<float> sv(static_cast<std::size_t>(rows) * k_topk_chunks * top_k),
            uvals(static_cast<std::size_t>(rows) * top_k);
        DeviceArray<int32_t> si(static_cast<std::size_t>(rows) * k_topk_chunks * top_k),
            cids(static_cast<std::size_t>(rows) * top_k);
        dflash2::kernels::topk_candidates(logits_dev.get(), rows, valid_vocab, row_stride, top_k, 1.0f, 0.0f,
                                          sv.get(), si.get(), cids.get(), uvals.get(), ctx.stream.get());
        ctx.sync();
        const auto got_ids = cids.download();
        const auto got_vals = uvals.download();
        for (int r = 0; r < rows; ++r) {
            std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
            std::iota(order.begin(), order.end(), 0);
            const float* rp = logits.data() + static_cast<std::size_t>(r) * row_stride;
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [rp](int32_t a, int32_t b) {
                return rp[a] != rp[b] ? rp[a] > rp[b] : a < b;
            });
            for (int k = 0; k < top_k; ++k) {
                const std::size_t idx = static_cast<std::size_t>(r) * top_k + k;
                SEPPIA_TEST_CHECK(got_ids[idx] < valid_vocab);
                SEPPIA_TEST_EQ(got_ids[idx], order[static_cast<std::size_t>(k)]);
                SEPPIA_TEST_NEAR(got_vals[idx], rp[order[static_cast<std::size_t>(k)]], 1e-6);
            }
        }
    }
}

void run_gemv_topk_case(GpuContext& ctx, const DeviceArray<uint16_t>& x_dev, const weights::Dense& w,
                        int m, int k, int valid_vocab, int top_k, float mult, float cap) {
    const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(valid_vocab);
    DeviceArray<float> fsv(static_cast<std::size_t>(m) * n_blocks * top_k),
        fvals(static_cast<std::size_t>(m) * top_k), logits(static_cast<std::size_t>(m) * w.rows),
        rsv(static_cast<std::size_t>(m) * k_topk_chunks * top_k), rvals(static_cast<std::size_t>(m) * top_k);
    DeviceArray<int32_t> fsi(static_cast<std::size_t>(m) * n_blocks * top_k),
        fids(static_cast<std::size_t>(m) * top_k), rsi(static_cast<std::size_t>(m) * k_topk_chunks * top_k),
        rids(static_cast<std::size_t>(m) * top_k);

    seppia::kernels::dense::gemv_topk(x_dev.get(), m, k, w, valid_vocab, top_k, fsv.get(), fsi.get(),
                                      ctx.facts, ctx.paths, ctx.stream.get());
    dflash2::kernels::topk_merge(fsv.get(), fsi.get(), m, n_blocks, top_k, mult, cap, fids.get(),
                                 fvals.get(), ctx.stream.get());
    for (int row_off = 0; row_off < m; row_off += 8) {
        const int chunk = std::min(8, m - row_off);
        seppia::kernels::dense::gemv(
            x_dev.get() + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(k), chunk, k,
            w, logits.get() + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.rows),
            ctx.facts, ctx.paths, ctx.stream.get());
    }
    dflash2::kernels::topk_candidates(logits.get(), m, valid_vocab, w.rows, top_k, mult, cap, rsv.get(),
                                      rsi.get(), rids.get(), rvals.get(), ctx.stream.get());
    ctx.sync();

    const auto gids = fids.download(), eids = rids.download();
    const auto gvals = fvals.download(), evals = rvals.download();
    for (std::size_t i = 0; i < gids.size(); ++i) {
        SEPPIA_TEST_CHECK(gids[i] >= 0 && gids[i] < valid_vocab);
        SEPPIA_TEST_EQ(gids[i], eids[i]);
        SEPPIA_TEST_NEAR(gvals[i], evals[i], 1e-4);
    }
}

void test_gemv_topk(GpuContext& ctx) {
    Rng rng(351);
    const int k = 2304, padded = 4224, valid = 4150, top_k = 16;
    auto w_f = randn_bf16(rng, padded * k, 0.25);
    for (int r = valid; r < padded; ++r) {
        for (int c = 0; c < k; ++c) w_f[static_cast<std::size_t>(r) * k + c] = (r % 2 == 0) ? 8.0f : -8.0f;
    }
    DeviceArray<uint16_t> w_bf16_dev(to_bf16(w_f));
    DeviceArray<uint8_t> i8_q(static_cast<std::size_t>(padded) * k), fp8_q(static_cast<std::size_t>(padded) * k);
    DeviceArray<float> i8_s(padded), fp8_s(padded);
    seppia::kernels::dense::quantize_int8_rows(w_bf16_dev.get(), padded, k, i8_q.get(), i8_s.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_fp8_rows(w_bf16_dev.get(), padded, k, fp8_q.get(), fp8_s.get(), ctx.stream.get());

    const weights::Dense ws[] = {
        {w_bf16_dev.get(), nullptr, nullptr, nullptr, padded, k, 0, weights::DenseFormat::bf16},
        {i8_q.get(), i8_s.get(), nullptr, nullptr, padded, k, 0, weights::DenseFormat::int8},
        {fp8_q.get(), fp8_s.get(), nullptr, nullptr, padded, k, 0, weights::DenseFormat::fp8},
    };
    for (int m : {7, 14, 28, 32}) {
        const auto x_f = randn_bf16(rng, m * k, 0.3);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        for (float cap : {0.0f, 30.0f}) {
            for (const auto& w : ws) run_gemv_topk_case(ctx, x_dev, w, m, k, valid, top_k, 1.0f, cap);
        }
    }
}

void test_gemv_dflash2_shapes(GpuContext& ctx) {
    Rng rng(361);
    const int m = 8, n = 256;
    for (int k : {4096, 6912}) {
        const auto x_f = randn_bf16(rng, m * k, 0.25), w_f = randn_bf16(rng, n * k, 0.25);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f)), w_dev(to_bf16(w_f)), w_i8_deq(static_cast<std::size_t>(n) * k);
        DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(n) * k);
        DeviceArray<float> w_i8_s(n), out_bf16(m * n), out_i8(m * n);

        const weights::Dense wb{w_dev.get(), nullptr, nullptr, nullptr, n, k, 0, weights::DenseFormat::bf16};
        const weights::Dense wi{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, n, k, 0, weights::DenseFormat::int8};
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wb, out_bf16.get(), ctx.facts, ctx.paths, ctx.stream.get());
        seppia::kernels::dense::quantize_int8_rows(w_dev.get(), n, k, w_i8_q.get(), w_i8_s.get(), ctx.stream.get());
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wi, out_i8.get(), ctx.facts, ctx.paths, ctx.stream.get());
        seppia::kernels::dense::dequant_rows(wi, w_i8_deq.get(), ctx.stream.get());
        ctx.sync();

        const auto w_i8_d = to_f64(bf16_download(w_i8_deq));
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_gemv_bf16", 2e-2, 2e-2, 1.0})(
            out_bf16.download(), ref_gemv(x_f, to_f64(w_f), m, n, k)));
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_gemv_int8", 2e-2, 2e-2, 1.0})(
            out_i8.download(), ref_gemv(x_f, w_i8_d, m, n, k)));
    }
}

void test_selector_walk(GpuContext& ctx) {
    Rng rng(401);
    const int slots = 7, top_k = 16, rank = 256, vocab = 2048;
    const int32_t anchor = 42;
    std::vector<int32_t> cand_ids(slots * top_k);
    for (int i = 0; i < slots * top_k; ++i) cand_ids[i] = static_cast<int32_t>(rng.next() % vocab);
    const auto unary_f = randn(rng, slots * top_k, 3.0);
    const auto h_f = randn_bf16(rng, slots * rank, 0.3), pred_f = randn_bf16(rng, vocab * rank, 0.3),
               succ_f = randn_bf16(rng, vocab * rank, 0.3);

    DeviceArray<int32_t> cand_dev(cand_ids), out_toks(slots), out_cnt(1);
    DeviceArray<float> unary_dev(unary_f), out_conf(slots);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f)), pred_dev(to_bf16(pred_f)), succ_dev(to_bf16(succ_f));
    const weights::Dense pred_bf16{pred_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0, weights::DenseFormat::bf16};
    const weights::Dense succ_bf16{succ_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0, weights::DenseFormat::bf16};
    const auto ref_greedy = selector_walk_ref(cand_ids, to_f64(unary_f), to_f64(h_f), to_f64(pred_f),
                                              to_f64(succ_f), anchor, slots, top_k, rank, 30.0, 0.0, 0);

    std::vector<float> conf_t0;
    for (const std::pair<float, float> tc : {std::pair{0.0f, 0.0f}, {0.7f, 0.0f}, {0.0f, 0.35f}}) {
        dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), pred_bf16, succ_bf16,
                                        nullptr, anchor, nullptr, tc.first, slots, top_k, rank, 30.0f,
                                        out_toks.get(), out_cnt.get(), out_conf.get(), tc.second, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
        SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);
        const auto conf = out_conf.download();
        if (tc.second > 0.0f) {
            for (int s = 0; s < slots; ++s) SEPPIA_TEST_EQ(conf[s], conf_t0[s] > tc.second ? 1.0f : 0.0f);
        } else {
            const double t = tc.first > 0.0f ? tc.first : 1.0;
            for (int s = 0; s < slots; ++s) SEPPIA_TEST_NEAR(conf[s], top1_softmax_prob(ref_greedy.scores, s, top_k, t), 1e-3);
            if (tc.first == 0.0f) conf_t0 = conf;
        }
    }

    DeviceArray<uint8_t> pq8(vocab * rank), sq8(vocab * rank);
    DeviceArray<float> ps8(vocab), ss8(vocab), zero_u_dev(std::vector<float>(slots * top_k, 0.0f));
    seppia::kernels::dense::quantize_int8_rows(pred_dev.get(), vocab, rank, pq8.get(), ps8.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_dev.get(), vocab, rank, sq8.get(), ss8.get(), ctx.stream.get());
    const weights::Dense pred_i8{pq8.get(), ps8.get(), nullptr, nullptr, vocab, rank, 0, weights::DenseFormat::int8};
    const weights::Dense succ_i8{sq8.get(), ss8.get(), nullptr, nullptr, vocab, rank, 0, weights::DenseFormat::int8};
    const auto ref_sel_only = selector_walk_ref(cand_ids, std::vector<double>(slots * top_k, 0.0), to_f64(h_f),
                                                to_f64(pred_f), to_f64(succ_f), anchor, slots, top_k, rank, 30.0, 0.0, 0);
    dflash2::kernels::selector_walk(cand_dev.get(), zero_u_dev.get(), bf16_c(h_dev), pred_i8, succ_i8,
                                    nullptr, anchor, nullptr, 0.0f, slots, top_k, rank, 30.0f,
                                    out_toks.get(), out_cnt.get(), nullptr, 0.0f, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(out_toks.download() == ref_sel_only.tokens);

    DeviceArray<uint32_t> pq4(vocab * (rank / 8)), sq4(vocab * (rank / 8));
    DeviceArray<uint16_t> ps4(vocab * (rank / 128)), ss4(vocab * (rank / 128));
    dflash2::kernels::quantize_int4_g128(bf16_c(pred_dev), vocab, rank, pq4.get(), ps4.get(), ctx.stream.get());
    dflash2::kernels::quantize_int4_g128(bf16_c(succ_dev), vocab, rank, sq4.get(), ss4.get(), ctx.stream.get());
    const weights::Dense pred_i4{pq4.get(), ps4.get(), nullptr, nullptr, vocab, rank, 128, weights::DenseFormat::int4};
    const weights::Dense succ_i4{sq4.get(), ss4.get(), nullptr, nullptr, vocab, rank, 128, weights::DenseFormat::int4};
    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), pred_i4, succ_i4,
                                    nullptr, anchor, nullptr, 0.0f, slots, top_k, rank, 30.0f,
                                    out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);

    std::vector<int32_t> unique_cands(slots * top_k);
    for (int s = 0; s < slots; ++s) {
        for (int c = 0; c < top_k; ++c) unique_cands[s * top_k + c] = (s * 37 + c * 19 + 3) % vocab;
    }
    DeviceArray<int32_t> ucand_dev(unique_cands), topk_dev(std::vector<int32_t>{10}),
        sp_ids_dev(slots * k_max_top_k);
    DeviceArray<float> temp_dev(std::vector<float>{1.0f}), topp_dev(std::vector<float>{0.90f}),
        sp_probs_dev(slots * k_max_top_k);
    DeviceArray<uint64_t> seed_dev(1);
    const auto pred_d = to_f64(pred_f), succ_d = to_f64(succ_f), h_d = to_f64(h_f), unary_d = to_f64(unary_f);

    std::vector<double> slot0_ref_p(top_k, 0.0);
    std::vector<int32_t> slot0_ref_id(top_k, -1);
    std::vector<long> slot0_counts(top_k, 0);
    const int trials = 2000;
    for (int t = 0; t < trials; ++t) {
        seed_dev.upload(std::vector<uint64_t>{static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL});
        dflash2::kernels::selector_walk(ucand_dev.get(), unary_dev.get(), bf16_c(h_dev), pred_bf16, succ_bf16,
                                        nullptr, anchor, temp_dev.get(), 0.0f, slots, top_k, rank, 30.0f,
                                        out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f, ctx.stream.get(),
                                        topk_dev.get(), topp_dev.get(), seed_dev.get(), sp_ids_dev.get(),
                                        sp_probs_dev.get());
        ctx.sync();
        const auto toks = out_toks.download();
        if (t == 0) {
            const auto sp_ids = sp_ids_dev.download();
            const auto sp_p = sp_probs_dev.download();
            int32_t pred_tok = anchor;
            for (int s = 0; s < slots; ++s) {
                std::vector<std::pair<double, int32_t>> sc(top_k);
                for (int c = 0; c < top_k; ++c) {
                    const int32_t cid = unique_cands[s * top_k + c];
                    double dot = 0.0;
                    for (int r = 0; r < rank; ++r) {
                        dot += h_d[s * rank + r] * pred_d[pred_tok * rank + r] * succ_d[cid * rank + r];
                    }
                    sc[c] = {30.0 * std::tanh((unary_d[s * top_k + c] + dot) / 30.0), cid};
                }
                std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                std::vector<double> rp(top_k, 0.0);
                double z = 0.0, cdf = 0.0, z2 = 0.0;
                for (int c = 0; c < 10; ++c) { rp[c] = std::exp(sc[c].first - sc[0].first); z += rp[c]; }
                for (int c = 0; c < 10; ++c) {
                    rp[c] /= z;
                    const bool keep = (c == 0) || (cdf < 0.90);
                    cdf += rp[c];
                    if (!keep) rp[c] = 0.0;
                    z2 += rp[c];
                }
                for (int c = 0; c < 10; ++c) rp[c] /= z2;
                double sum_got = 0.0;
                bool chosen_in_support = false;
                for (int c = 0; c < top_k; ++c) {
                    const std::size_t off = static_cast<std::size_t>(s) * k_max_top_k + c;
                    sum_got += sp_p[off];
                    SEPPIA_TEST_NEAR(sp_p[off], rp[c], 1e-3);
                    const int32_t want_id = (rp[c] > 0.0) ? sc[c].second : -1;
                    SEPPIA_TEST_EQ(sp_ids[off], want_id);
                    if (sp_ids[off] == toks[s] && sp_p[off] > 0.0f) chosen_in_support = true;
                    if (s == 0) { slot0_ref_p[c] = rp[c]; slot0_ref_id[c] = want_id; }
                }
                SEPPIA_TEST_NEAR(sum_got, 1.0, 1e-4);
                SEPPIA_TEST_CHECK(chosen_in_support);
                pred_tok = toks[s];
            }
        }
        bool matched = false;
        for (int c = 0; c < top_k; ++c) {
            if (slot0_ref_id[c] == toks[0] && slot0_ref_p[c] > 0.0) { ++slot0_counts[c]; matched = true; break; }
        }
        SEPPIA_TEST_CHECK(matched);
    }
    for (int c = 0; c < top_k; ++c) {
        if (slot0_ref_p[c] > 0.0) {
            const double freq = static_cast<double>(slot0_counts[c]) / trials;
            const double sd = std::sqrt(slot0_ref_p[c] * (1.0 - slot0_ref_p[c]) / trials + 1e-12);
            SEPPIA_TEST_CHECK(std::fabs(freq - slot0_ref_p[c]) < 5.0 * sd);
        }
    }

    DeviceArray<uint16_t> zero_h_dev(std::vector<uint16_t>(slots * rank, 0u));
    auto run_adaptive = [&](const std::vector<float>& u_logits, float step_cost, float c0, float temp) {
        DeviceArray<float> u_dev(u_logits), t_dev(std::vector<float>{temp}), tp_dev(std::vector<float>{0.95f});
        DeviceArray<int32_t> tk_dev(std::vector<int32_t>{top_k});
        DeviceArray<uint64_t> sd_dev(std::vector<uint64_t>{12345ULL});
        dflash2::kernels::selector_walk(cand_dev.get(), u_dev.get(), bf16_c(zero_h_dev), pred_bf16, succ_bf16,
                                        nullptr, anchor, t_dev.get(), temp, slots, top_k, rank, 0.0f,
                                        out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f, ctx.stream.get(),
                                        tk_dev.get(), tp_dev.get(), sd_dev.get(), sp_ids_dev.get(),
                                        sp_probs_dev.get(), step_cost, c0);
        ctx.sync();
        return out_cnt.download()[0];
    };
    std::vector<float> sharp_u(slots * top_k, 0.0f), flat_u(slots * top_k, 0.0f), decay_u(slots * top_k, 0.0f);
    for (int s = 0; s < slots; ++s) sharp_u[s * top_k] = 12.0f;
    decay_u[0] = 12.0f;
    decay_u[top_k] = 12.0f;
    SEPPIA_TEST_EQ(run_adaptive(sharp_u, 0.095f, 0.80f, 0.0f), slots);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f), 0);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.0f, 0.0f), 1);
    SEPPIA_TEST_EQ(run_adaptive(decay_u, 0.095f, 0.80f, 0.0f), 2);
    SEPPIA_TEST_EQ(run_adaptive(decay_u, 0.095f, 0.80f, 0.8f), 2);
}

void test_selector_uva_codebooks(GpuContext& ctx) {
    test::ScopedEnv clear_pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
    Rng rng(409);
    const int slots = 7, top_k = 16, rank = 256, vocab = 2048;
    const int32_t anchor = 37;
    std::vector<int32_t> cand_ids(slots * top_k);
    for (int s = 0; s < slots; ++s) {
        for (int c = 0; c < top_k; ++c) cand_ids[s * top_k + c] = (s * 71 + c * 29 + 11) % vocab;
    }
    DeviceArray<int32_t> cand_dev(cand_ids), topk_dev(std::vector<int32_t>{12});
    DeviceArray<float> unary_dev(randn(rng, slots * top_k, 2.5)), temp_dev(std::vector<float>{0.7f}),
        topp_dev(std::vector<float>{0.92f});
    DeviceArray<uint64_t> seed_dev(std::vector<uint64_t>{0x123456789ABCDEF0ULL});
    DeviceArray<uint16_t> h_dev(to_bf16(randn_bf16(rng, slots * rank, 0.35))),
        pred_bf16(to_bf16(randn_bf16(rng, vocab * rank, 0.3))),
        succ_bf16(to_bf16(randn_bf16(rng, vocab * rank, 0.3)));
    DeviceArray<uint8_t> pq8(vocab * rank), sq8(vocab * rank);
    DeviceArray<float> ps8(vocab), ss8(vocab);
    seppia::kernels::dense::quantize_int8_rows(pred_bf16.get(), vocab, rank, pq8.get(), ps8.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_bf16.get(), vocab, rank, sq8.get(), ss8.get(), ctx.stream.get());
    DeviceArray<uint32_t> pq4(vocab * (rank / 8)), sq4(vocab * (rank / 8));
    DeviceArray<uint16_t> ps4(vocab * (rank / 128)), ss4(vocab * (rank / 128));
    dflash2::kernels::quantize_int4_g128(bf16_c(pred_bf16), vocab, rank, pq4.get(), ps4.get(), ctx.stream.get());
    dflash2::kernels::quantize_int4_g128(bf16_c(succ_bf16), vocab, rank, sq4.get(), ss4.get(), ctx.stream.get());
    ctx.sync();

    struct FmtCase { weights::DenseFormat fmt; weights::Dense pv, sv; std::size_t db, sb; };
    const FmtCase cases[] = {
        {weights::DenseFormat::bf16,
         {pred_bf16.get(), nullptr, nullptr, nullptr, vocab, rank, 0, weights::DenseFormat::bf16},
         {succ_bf16.get(), nullptr, nullptr, nullptr, vocab, rank, 0, weights::DenseFormat::bf16},
         pred_bf16.bytes(), 0},
        {weights::DenseFormat::int8,
         {pq8.get(), ps8.get(), nullptr, nullptr, vocab, rank, 0, weights::DenseFormat::int8},
         {sq8.get(), ss8.get(), nullptr, nullptr, vocab, rank, 0, weights::DenseFormat::int8},
         pq8.bytes(), ps8.bytes()},
        {weights::DenseFormat::int4,
         {pq4.get(), ps4.get(), nullptr, nullptr, vocab, rank, 128, weights::DenseFormat::int4},
         {sq4.get(), ss4.get(), nullptr, nullptr, vocab, rank, 128, weights::DenseFormat::int4},
         pq4.bytes(), ps4.bytes()},
    };
    struct WalkOut {
        DeviceArray<int32_t> toks, cnt, sp_ids;
        DeviceArray<float> conf, sp_probs;
        explicit WalkOut(int n) : toks(n), cnt(1), sp_ids(n * k_max_top_k), conf(n), sp_probs(n * k_max_top_k) {}
        void poison(Stream s) {
            toks.poison(0xAA, s); cnt.poison(0xAA, s); conf.poison(0xAA, s);
            sp_ids.poison(0xAA, s); sp_probs.poison(0xAA, s);
        }
    };
    WalkOut ref_w(slots), uva_w(slots);
    DeviceArray<DeviceParams> ref_p(1), uva_p(1);
    SuffixHint hint{};
    hint.match_len = 8; hint.count = 3;
    hint.tokens[0] = cand_ids[0]; hint.tokens[1] = cand_ids[top_k]; hint.tokens[2] = cand_ids[2 * top_k];

    for (const FmtCase& fc : cases) {
        std::size_t cur = 0;
        auto place = [&](std::size_t b) {
            const std::size_t off = cur;
            if (b > 0) cur = math::align_up(cur + b, std::size_t{256});
            return off;
        };
        const std::size_t pdo = place(fc.db), pso = place(fc.sb), sdo = place(fc.db), sso = place(fc.sb);
        auto pinned = cuda::try_pin(cur);
        SEPPIA_TEST_CHECK(pinned.has_value() && pinned->device_ptr() != nullptr);
        std::byte* hb = pinned->data();
        auto* db = static_cast<std::byte*>(pinned->device_ptr());
        CUDA_CHECK(cudaMemcpy(hb + pdo, fc.pv.data, fc.db, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb + sdo, fc.sv.data, fc.db, cudaMemcpyDeviceToHost));
        if (fc.sb > 0) {
            CUDA_CHECK(cudaMemcpy(hb + pso, fc.pv.scales, fc.sb, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb + sso, fc.sv.scales, fc.sb, cudaMemcpyDeviceToHost));
        }
        const weights::Dense p_uva{db + pdo, fc.sb > 0 ? db + pso : nullptr, nullptr, nullptr, vocab, rank, fc.pv.group_elems, fc.fmt};
        const weights::Dense s_uva{db + sdo, fc.sb > 0 ? db + sso : nullptr, nullptr, nullptr, vocab, rank, fc.sv.group_elems, fc.fmt};

        for (bool stoch : {false, true}) {
            auto launch = [&](const weights::Dense& p, const weights::Dense& s, WalkOut& o) {
                dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), p, s, nullptr, anchor,
                                                stoch ? temp_dev.get() : nullptr, 0.0f, slots, top_k, rank, 30.0f,
                                                o.toks.get(), o.cnt.get(), o.conf.get(), 0.0f, ctx.stream.get(),
                                                stoch ? topk_dev.get() : nullptr, stoch ? topp_dev.get() : nullptr,
                                                stoch ? seed_dev.get() : nullptr, stoch ? o.sp_ids.get() : nullptr,
                                                stoch ? o.sp_probs.get() : nullptr, stoch ? 0.0f : 0.095f, stoch ? 0.0f : 0.80f);
            };
            ref_w.poison(ctx.stream.get());
            launch(fc.pv, fc.sv, ref_w);
            ctx.sync();
            const auto wt = ref_w.toks.download(), wc = ref_w.cnt.download(), wsi = ref_w.sp_ids.download();
            const auto wcf = ref_w.conf.download(), wsp = ref_w.sp_probs.download();
            auto launch_uva = [&] { launch(p_uva, s_uva, uva_w); };
            cuda::Graph g;
            g.capture(ctx.stream.get(), launch_uva);
            g.instantiate(ctx.stream.get());
            for (int mode = 0; mode < 3; ++mode) {
                uva_w.poison(ctx.stream.get());
                if (mode == 0) launch_uva(); else g.launch(ctx.stream.get());
                ctx.sync();
                const auto gcf = uva_w.conf.download();
                SEPPIA_TEST_CHECK(uva_w.cnt.download() == wc && uva_w.toks.download() == wt &&
                                  std::memcmp(gcf.data(), wcf.data(), wcf.size() * sizeof(float)) == 0);
                if (stoch) {
                    const auto gsp = uva_w.sp_probs.download();
                    SEPPIA_TEST_CHECK(uva_w.sp_ids.download() == wsi &&
                                      std::memcmp(gsp.data(), wsp.data(), wsp.size() * sizeof(float)) == 0);
                }
            }
        }
        for (float tt : {0.0f, 0.7f}) {
            auto reset_p = [&](DeviceArray<DeviceParams>& dst) {
                dst.zero(ctx.stream.get());
                dflash2::kernels::set_params(dst.get(), anchor, nullptr, 0, slots + 1, 0, 0.0f,
                                             ctx.stream.get(), 0, 1.0f, 42ULL, tt, 0.95f, 4, hint);
            };
            auto launch_t = [&](const weights::Dense& p, const weights::Dense& s, DeviceArray<DeviceParams>& dst) {
                dflash2::kernels::selector_tree(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), p, s,
                                                dst.get(), slots, top_k, rank, 30.0f, ctx.stream.get());
            };
            reset_p(ref_p);
            launch_t(fc.pv, fc.sv, ref_p);
            ctx.sync();
            const DeviceParams wp = ref_p.download()[0];
            auto launch_ut = [&] { launch_t(p_uva, s_uva, uva_p); };
            cuda::Graph g;
            g.capture(ctx.stream.get(), launch_ut);
            g.instantiate(ctx.stream.get());
            for (int mode = 0; mode < 3; ++mode) {
                reset_p(uva_p);
                if (mode == 0) launch_ut(); else g.launch(ctx.stream.get());
                ctx.sync();
                const DeviceParams gp = uva_p.download()[0];
                SEPPIA_TEST_CHECK(std::memcmp(&gp.tree_spec, &wp.tree_spec, sizeof(seppia::kernels::TreeSpec)) == 0);
            }
        }
    }
}

void test_dflash2_host_codebooks_load_and_fallback(GpuContext& ctx) {
    test::ScopedEnv clear_pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
    constexpr int k_h = 256, k_i = 256, k_nh = 2, k_nkvh = 2, k_hd = 128, k_v = 4096, k_r = 256;
    constexpr int k_taps = 2, k_grp = 16, k_cproj = 2 * k_taps * (k_h / k_grp);

    test::TempDir tmp("dflash2_host_cb");
    test::write_text_file(
        tmp.child("config.json"),
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":256,)"
        R"("num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":128,)"
        R"("vocab_size":4096,"sliding_window":64,"use_sliding_window":true,"is_causal":true,)"
        R"("rms_norm_eps":1e-6,"rope_theta":10000.0,"dflash_config":{"block_size":8,)"
        R"("target_layer_ids":[0],"mask_token_id":4095,"conv_kernel_size":2,"conv_group_size":16,)"
        R"("selector_rank":256,"selector_top_k":16,"output_multiplier":1.0}})");

    Rng rng(707);
    std::deque<std::vector<uint16_t>> bf16_bufs;
    std::deque<std::vector<float>> f32_bufs;
    std::vector<safetensors::WriteTensor> tensors;
    struct TSpec { const char* name; std::vector<int64_t> shape; double scale; double off; bool f32; };
    for (const TSpec& ts : {
             TSpec{"fc.weight", {k_h, k_h}, 0.1, 0.0, false},
             {"hidden_norm.weight", {k_h}, 0.05, 1.0, false},
             {"norm.weight", {k_h}, 0.05, 1.0, false},
             {"candidate_selector.hidden_projection.weight", {k_r, k_h}, 0.1, 0.0, false},
             {"candidate_selector.predecessor_codebook", {k_v, k_r}, 0.2, 0.0, false},
             {"candidate_selector.successor_codebook", {k_v, k_r}, 0.2, 0.0, true},
             {"layers.0.input_layernorm.weight", {k_h}, 0.05, 1.0, false},
             {"layers.0.post_attention_layernorm.weight", {k_h}, 0.05, 1.0, false},
             {"layers.0.self_attn.q_norm.weight", {k_hd}, 0.05, 1.0, false},
             {"layers.0.self_attn.k_norm.weight", {k_hd}, 0.05, 1.0, false},
             {"layers.0.self_attn.q_proj.weight", {k_nh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.k_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.v_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.o_proj.weight", {k_h, k_nh * k_hd}, 0.1, 0.0, false},
             {"layers.0.mlp.gate_proj.weight", {k_i, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp.up_proj.weight", {k_i, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp.down_proj.weight", {k_h, k_i}, 0.1, 0.0, false},
             {"layers.0.attention_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0, false},
             {"layers.0.attention_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0, false},
         }) {
        std::size_t n = 1;
        for (int64_t d : ts.shape) n *= static_cast<std::size_t>(d);
        if (ts.f32) {
            const auto& v = f32_bufs.emplace_back(randn(rng, n, ts.scale));
            tensors.push_back({ts.name, weights::Storage::f32, ts.shape, std::as_bytes(std::span<const float>(v))});
        } else {
            const auto& v = bf16_bufs.emplace_back(to_bf16(randn(rng, n, ts.scale, ts.off)));
            tensors.push_back({ts.name, weights::Storage::bf16, ts.shape, std::as_bytes(std::span<const uint16_t>(v))});
        }
    }
    safetensors::write_file(tmp.child("model.safetensors"), tensors);

    DeviceArray<uint16_t> emb_d(to_bf16(randn(rng, k_v * k_h, 0.2))),
        unemb_d(to_bf16(randn(rng, k_v * k_h, 0.2))), taps_d(to_bf16(randn(rng, 4 * k_h, 0.2)));
    draft::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::DenseFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::DenseFormat::bf16};
    shared.valid_vocab_size = k_v;

    const std::array<int32_t, 4> prompt_toks = {12, 34, 56, 78};
    struct ProposeOut { std::vector<int32_t> toks; int32_t cnt = 0; seppia::kernels::TreeSpec tree{}; };
    auto run_propose = [&](DFlash2& df, bool tree_mode) {
        df.reset(ctx.stream.get());
        df.set_tree_mode(tree_mode, 0.0f, 0.95f, 4);
        df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
        const draft::Proposal p = df.propose(99, static_cast<int>(prompt_toks.size()), 0.0f, 42ULL, ctx.stream.get());
        ctx.sync();
        ProposeOut out{};
        out.toks.resize(static_cast<std::size_t>(p.max_tokens));
        CUDA_CHECK(cudaMemcpy(out.toks.data(), p.tokens_dev, out.toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&out.cnt, p.count_dev, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (tree_mode) {
            SEPPIA_TEST_CHECK(p.tree_spec_dev != nullptr);
            CUDA_CHECK(cudaMemcpy(&out.tree, p.tree_spec_dev, sizeof(out.tree), cudaMemcpyDeviceToHost));
        }
        return out;
    };

    std::size_t vram_i8_heap = 0;
    ProposeOut vram_i8_out{};
    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::int8, weights::DenseFormat::int4}) {
        draft::Settings vs{};
        vs.weights_path = tmp.path(); vs.weight_format = fmt; vs.host_codebooks = false;
        draft::Settings hs = vs; hs.host_codebooks = true;
        perf::state().reset();
        DFlash2 vdf(vs, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_EQ(test::perf_note_count("dflash2_codebook_vram"), std::size_t{0});
        DFlash2 hdf(hs, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_EQ(test::perf_note_count("dflash2_codebook_vram"), std::size_t{0});
        SEPPIA_TEST_CHECK(!vdf.codebooks_on_host() && hdf.codebooks_on_host() && hdf.codebook_bytes() > 0);
        SEPPIA_TEST_EQ(hdf.codebook_bytes(), vdf.codebook_bytes());
        SEPPIA_TEST_EQ(vdf.heap_bytes() - hdf.heap_bytes(), hdf.codebook_bytes());
        SEPPIA_TEST_EQ(hdf.fingerprint_hash(), vdf.fingerprint_hash());
        for (bool tree : {false, true}) {
            const auto v = run_propose(vdf, tree), h = run_propose(hdf, tree);
            SEPPIA_TEST_CHECK(h.cnt == v.cnt && h.toks == v.toks);
            if (tree) SEPPIA_TEST_CHECK(std::memcmp(&h.tree, &v.tree, sizeof(h.tree)) == 0);
            if (fmt == weights::DenseFormat::int8 && !tree) { vram_i8_heap = vdf.heap_bytes(); vram_i8_out = v; }
        }
    }
    {
        perf::state().reset();
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");
        draft::Settings s{}; s.weights_path = tmp.path(); s.weight_format = weights::DenseFormat::int8; s.host_codebooks = true;
        DFlash2 df(s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_CHECK(!df.codebooks_on_host() && df.heap_bytes() == vram_i8_heap &&
                          test::perf_note_count("dflash2_codebook_vram") == 1);
        const auto fb = run_propose(df, false);
        SEPPIA_TEST_CHECK(fb.cnt == vram_i8_out.cnt && fb.toks == vram_i8_out.toks);
    }
    {
        perf::state().reset();
        draft::Settings s{}; s.weights_path = tmp.path(); s.weight_format = weights::DenseFormat::int8;
        DFlash2 adf(s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_CHECK(!adf.codebooks_on_host() && adf.heap_bytes() == vram_i8_heap &&
                          test::perf_note_count("dflash2_host_codebooks") == 0);
        std::size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        s.vram_reserve_bytes = free_b;
        DFlash2 tdf(s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_CHECK(tdf.codebooks_on_host() && test::perf_note_count("dflash2_host_codebooks") == 1);
        const auto to = run_propose(tdf, false);
        SEPPIA_TEST_CHECK(to.cnt == vram_i8_out.cnt && to.toks == vram_i8_out.toks);
    }
    {
        draft::Settings hs{}; hs.weights_path = tmp.path(); hs.weight_format = weights::DenseFormat::bf16; hs.host_codebooks = false;
        auto hybrid = make_hybrid_dflash2(hs, ctx.facts, true, tmp.path(), shared, 256, ctx.stream.get());
        hybrid->reset(ctx.stream.get());
        hybrid->set_tree_mode(true, 1.25f, 0.95f, 4);
        std::vector<int32_t> rp;
        for (int i = 0; i < 40; ++i) rp.push_back(100 + i);
        for (int i = 0; i < 12; ++i) rp.push_back(100 + i);
        DeviceArray<uint16_t> rep_taps(to_bf16(randn(rng, rp.size() * k_h, 0.2)));
        hybrid->note_prompt(rp, rep_taps.get(), 0, ctx.stream.get());
        const draft::Proposal pw = hybrid->propose(112, static_cast<int>(rp.size()), 0.0f, 7ULL, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(pw.tree_spec_dev == nullptr && pw.count_dev == nullptr && pw.host_count == hybrid->max_tokens());
        std::vector<int32_t> got_toks(static_cast<std::size_t>(pw.host_count));
        CUDA_CHECK(cudaMemcpy(got_toks.data(), pw.tokens_dev, got_toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < pw.host_count; ++i) SEPPIA_TEST_EQ(got_toks[i], 113 + i);

        const std::array<int32_t, 2> non_match = {3001, 3002};
        const draft::Proposal pt = hybrid->advance(non_match, nullptr, rep_taps.get(),
                                                   static_cast<int>(rp.size()) + 1, 0.0f, 8ULL, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(pt.tree_spec_dev != nullptr);
        seppia::kernels::TreeSpec ts{};
        CUDA_CHECK(cudaMemcpy(&ts, pt.tree_spec_dev, sizeof(ts), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(ts.tokens[0], non_match.back());
    }
}

void test_int4_quant_and_gemv(GpuContext& ctx) {
    Rng rng(501);
    struct Shape { int m, rows, cols; bool add; const char* label; };
    for (const Shape& sh : {
             Shape{8, 2048, 2048, false, "dflash2_int4_2048x2048_m8"},
             {8, 2048, 2048, true, "dflash2_int4_2048x2048_m8_add"},
             {7, 512, 2048, false, "dflash2_int4_512x2048_m7_sk8"},
             {8, 2304, 6912, false, "dflash2_int4_2304x6912_m8"},
             {1, 2048, 10240, false, "dflash2_int4_2048x10240_m1"},
             {3, 256, 2304, true, "dflash2_int4_256x2304_m3_sk8_add"},
         }) {
        const auto x_f = randn_bf16(rng, sh.m * sh.cols, 0.3), w_f = randn_bf16(rng, sh.rows * sh.cols, 0.25),
                   init_f = randn_bf16(rng, sh.m * sh.rows, 0.5);
        DeviceArray<uint16_t> x_d(to_bf16(x_f)), w_d(to_bf16(w_f)), w_dq_d(sh.rows * sh.cols),
            out128_d(to_bf16(init_f)), out32_d(to_bf16(init_f));
        DeviceArray<uint32_t> q128_d(sh.rows * (sh.cols / 8)), q32_d(sh.rows * (sh.cols / 8));
        DeviceArray<uint16_t> s128_d(sh.rows * (sh.cols / 128)), s32_d(sh.rows * (sh.cols / 32));

        dflash2::kernels::quantize_int4_g128(bf16_c(w_d), sh.rows, sh.cols, q128_d.get(), s128_d.get(), ctx.stream.get());
        const weights::Dense w128{q128_d.get(), s128_d.get(), nullptr, nullptr, sh.rows, sh.cols, 128, weights::DenseFormat::int4};
        seppia::kernels::dense::dequant_rows(w128, w_dq_d.get(), ctx.stream.get());
        dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), sh.m, w128, bf16_m(out128_d), sh.add, ctx.stream.get());

        dflash2::kernels::quantize_int4_g32(bf16_c(w_d), sh.rows, sh.cols, q32_d.get(), s32_d.get(), ctx.stream.get());
        const weights::Dense w32{q32_d.get(), s32_d.get(), nullptr, nullptr, sh.rows, sh.cols, 32, weights::DenseFormat::int4};
        dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), sh.m, w32, bf16_m(out32_d), sh.add, ctx.stream.get());
        ctx.sync();

        const auto q128_h = q128_d.download(), q32_h = q32_d.download();
        const auto s128_h = s128_d.download(), s32_h = s32_d.download();
        std::vector<double> w128_ex(sh.rows * sh.cols), w32_ex(sh.rows * sh.cols);
        for (int r = 0; r < sh.rows; ++r) {
            for (int c = 0; c < sh.cols; ++c) {
                const uint32_t qw128 = q128_h[static_cast<std::size_t>(r) * (sh.cols / 8) + (c >> 3)];
                w128_ex[static_cast<std::size_t>(r) * sh.cols + c] =
                    static_cast<double>(static_cast<int>((qw128 >> (4 * (c & 7))) & 0xFu) - 8) *
                    seppia::kernels::quant_f16_to_f32(s128_h[static_cast<std::size_t>(r) * (sh.cols / 128) + (c >> 7)]);

                const int sg = c >> 7, rem = c & 127, s = rem >> 5, t = (rem & 31) >> 3, nib = rem & 7;
                const uint32_t qw32 = q32_h[static_cast<std::size_t>(r) * (sh.cols / 8) +
                                            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u + s];
                w32_ex[static_cast<std::size_t>(r) * sh.cols + c] =
                    static_cast<double>(static_cast<int>((qw32 >> (4 * nib)) & 0xFu) - 8) *
                    seppia::kernels::quant_f16_to_f32(s32_h[static_cast<std::size_t>(r) * (sh.cols / 32) + (c >> 5)]);
            }
        }
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_int4_dequant_layout", 1e-2, 1e-2, 1.0})(bf16_download(w_dq_d), w128_ex));
        OracleCheck chk{sh.label, 1.5e-2, 1.5e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(out128_d), ref_gemv(x_f, w128_ex, sh.m, sh.rows, sh.cols, &init_f, sh.add)));
        SEPPIA_TEST_CHECK(chk(bf16_download(out32_d), ref_gemv(x_f, w32_ex, sh.m, sh.rows, sh.cols, &init_f, sh.add)));
    }
}

void test_q6k_lm_head_topk(GpuContext& ctx) {
    Rng rng(601);
    struct Case { int m, rows, valid, cols, top_k; float mult, cap; };
    for (const Case& tc : {Case{7, 4096, 4096, 2048, 16, 1.0f, 0.0f},
                           {1, 1024, 997, 2048, 16, 0.5f, 30.0f},
                           {4, 2051, 2051, 2048, 16, 1.0f, 30.0f}}) {
        const int nchunks = tc.cols / 256;
        std::vector<uint8_t> raw(static_cast<std::size_t>(tc.rows) * nchunks * sizeof(seppia::kernels::BlockQ6_K));
        for (int r = 0; r < tc.rows; ++r) {
            uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * nchunks * sizeof(seppia::kernels::BlockQ6_K);
            for (int b = 0; b < nchunks; ++b) {
                seppia::kernels::BlockQ6_K blk{};
                blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
                for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (int8_t& s : blk.scales) s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
            }
        }
        DeviceArray<uint8_t> w_dev(raw);
        DeviceArray<uint16_t> x_dev(to_bf16(randn_bf16(rng, tc.m * tc.cols, 0.5)));
        const weights::Dense w_q6k{w_dev.get(), nullptr, nullptr, nullptr, tc.rows, tc.cols, 0, weights::DenseFormat::q6_k};
        const int n_blocks = q6k_topk_blocks(tc.valid), n_q8 = tc.cols / 32;
        DeviceArray<int32_t> q8_qs(tc.m * n_q8 * 8), st_ids(tc.m * n_blocks * tc.top_k), got_ids(tc.m * tc.top_k),
            r_si(tc.m * k_topk_chunks * tc.top_k), r_ids(tc.m * tc.top_k);
        DeviceArray<float> q8_d(tc.m * n_q8), st_vals(tc.m * n_blocks * tc.top_k), got_vals(tc.m * tc.top_k),
            logits(tc.m * tc.rows), r_sv(tc.m * k_topk_chunks * tc.top_k), r_vals(tc.m * tc.top_k);

        dflash2::kernels::q6k_lm_head_topk(bf16_c(x_dev), tc.m, tc.cols, w_q6k, tc.valid, tc.top_k, q8_qs.get(),
                                           q8_d.get(), st_vals.get(), st_ids.get(), ctx.stream.get());
        dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), tc.m, n_blocks, tc.top_k, tc.mult, tc.cap,
                                     got_ids.get(), got_vals.get(), ctx.stream.get());
        seppia::kernels::dense::gemv(x_dev.get(), tc.m, tc.cols, w_q6k, logits.get(), ctx.facts, ctx.paths, ctx.stream.get());
        dflash2::kernels::topk_candidates(logits.get(), tc.m, tc.valid, tc.rows, tc.top_k, tc.mult, tc.cap,
                                          r_sv.get(), r_si.get(), r_ids.get(), r_vals.get(), ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(got_ids.download() == r_ids.download());
        const auto gv = got_vals.download(), rv = r_vals.download();
        for (std::size_t i = 0; i < gv.size(); ++i) SEPPIA_TEST_NEAR(gv[i], rv[i], 1e-4);

        const int map_len = (tc.valid > 256) ? (tc.valid - 123) : tc.valid;
        std::vector<int32_t> h_rmap(map_len);
        for (int i = 0; i < map_len; ++i) h_rmap[i] = (i < map_len - 32) ? i : (tc.rows - 1 - (i - (map_len - 32)));
        DeviceArray<int32_t> rmap_dev(h_rmap);
        weights::Dense w_mapped = w_q6k;
        w_mapped.row_map = rmap_dev.get();
        const int mb = q6k_topk_blocks(map_len);
        DeviceArray<float> msv(tc.m * mb * tc.top_k), mgv(tc.m * tc.top_k);
        DeviceArray<int32_t> msi(tc.m * mb * tc.top_k), mgi(tc.m * tc.top_k);
        dflash2::kernels::q6k_lm_head_topk(bf16_c(x_dev), tc.m, tc.cols, w_mapped, map_len, tc.top_k, q8_qs.get(),
                                           q8_d.get(), msv.get(), msi.get(), ctx.stream.get());
        dflash2::kernels::topk_merge(msv.get(), msi.get(), tc.m, mb, tc.top_k, tc.mult, tc.cap,
                                     mgi.get(), mgv.get(), ctx.stream.get(), w_mapped.row_map);
        ctx.sync();
        const auto all_logits = logits.download(), mg_vals = mgv.download();
        const auto mg_ids = mgi.download();
        for (int r = 0; r < tc.m; ++r) {
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(map_len);
            const float* rp = all_logits.data() + static_cast<std::size_t>(r) * tc.rows;
            for (int i = 0; i < map_len; ++i) cand.emplace_back(rp[h_rmap[i]], h_rmap[i]);
            std::partial_sort(cand.begin(), cand.begin() + tc.top_k, cand.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            for (int k = 0; k < tc.top_k; ++k) {
                const std::size_t idx = static_cast<std::size_t>(r) * tc.top_k + k;
                float ev = cand[k].first * tc.mult;
                if (tc.cap > 0.0f) ev = tc.cap * std::tanh(ev / tc.cap);
                SEPPIA_TEST_EQ(mg_ids[idx], cand[k].second);
                SEPPIA_TEST_NEAR(mg_vals[idx], ev, 1e-4);
            }
        }
    }
}

void test_fused_norm_rope_and_conv(GpuContext& ctx) {
    Rng rng(701);
    for (int hd : {128, 64}) {
        const int tokens = 8, qh = 16, kvh = 4, qd = qh * hd, kvd = kvh * hd, ring = 2048;
        const float eps = 1e-6f, theta = 10000000.0f;
        const int64_t prefix = 2045;
        const auto qkv_u16 = to_bf16(randn_bf16(rng, tokens * (qd + 2 * kvd), 0.5));
        DeviceArray<uint16_t> qkv_d(qkv_u16), qw_d(to_bf16(randn_bf16(rng, hd, 0.5))),
            kw_d(to_bf16(randn_bf16(rng, hd, 0.5)));
        DeviceArray<int64_t> pos_d(std::vector<int64_t>{prefix});
        DeviceArray<uint16_t> q_f(tokens * qd), k_f(tokens * kvd), v_f(tokens * kvd),
            q_r(tokens * qd), k_r(tokens * kvd), v_r(tokens * kvd);
        dflash2::kernels::fused_qkv_norm_rope(bf16_c(qkv_d), bf16_c(qw_d), bf16_c(kw_d), bf16_m(q_f),
                                              bf16_m(k_f), bf16_m(v_f), tokens, qh, kvh, hd, eps, theta,
                                              pos_d.get(), 0, ctx.stream.get());
        {
            std::vector<uint16_t> qh_v(tokens * qd), kh_v(tokens * kvd), vh_v(tokens * kvd);
            const int stride = qd + 2 * kvd;
            for (int t = 0; t < tokens; ++t) {
                std::memcpy(qh_v.data() + t * qd, qkv_u16.data() + t * stride, qd * 2);
                std::memcpy(kh_v.data() + t * kvd, qkv_u16.data() + t * stride + qd, kvd * 2);
                std::memcpy(vh_v.data() + t * kvd, qkv_u16.data() + t * stride + qd + kvd, kvd * 2);
            }
            q_r.upload(qh_v); k_r.upload(kh_v); v_r.upload(vh_v);
        }
        seppia::kernels::norm::rms_norm(bf16_c(q_r), bf16_c(qw_d), tokens * qh, hd, eps, bf16_m(q_r), ctx.stream.get());
        seppia::kernels::norm::rms_norm(bf16_c(k_r), bf16_c(kw_d), tokens * kvh, hd, eps, bf16_m(k_r), ctx.stream.get());
        seppia::kernels::rope::Args ra{};
        ra.q = bf16_m(q_r); ra.k = bf16_m(k_r); ra.tokens = tokens; ra.q_heads = qh; ra.kv_heads = kvh;
        ra.positions = pos_d.get(); ra.pos_stride = 0; ra.params.head_dim = hd; ra.params.theta = theta;
        seppia::kernels::rope::apply_neox(ra, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_fused_qkv_q", 1e-2, 1e-2, 1.0})(bf16_download(q_f), to_f64(bf16_download(q_r))));
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_fused_qkv_k", 1e-2, 1e-2, 1.0})(bf16_download(k_f), to_f64(bf16_download(k_r))));
        SEPPIA_TEST_CHECK(v_f.download() == v_r.download());

        const auto kv_u16 = to_bf16(randn_bf16(rng, tokens * 2 * kvd, 0.5));
        DeviceArray<uint16_t> kv_d(kv_u16), kr_f(ring * kvd), vr_f(ring * kvd), kr_r(ring * kvd), vr_r(ring * kvd),
            k_tmp(tokens * kvd), v_tmp(tokens * kvd);
        kr_f.zero(ctx.stream.get()); vr_f.zero(ctx.stream.get());
        dflash2::kernels::fused_kv_norm_rope_store(bf16_c(kv_d), bf16_c(kw_d), bf16_m(kr_f), bf16_m(vr_f),
                                                   tokens, kvh, hd, eps, theta, pos_d.get(), 0, ring, ctx.stream.get());
        {
            std::vector<uint16_t> kh_v(tokens * kvd), vh_v(tokens * kvd);
            for (int t = 0; t < tokens; ++t) {
                std::memcpy(kh_v.data() + t * kvd, kv_u16.data() + t * 2 * kvd, kvd * 2);
                std::memcpy(vh_v.data() + t * kvd, kv_u16.data() + t * 2 * kvd + kvd, kvd * 2);
            }
            k_tmp.upload(kh_v); v_tmp.upload(vh_v);
        }
        seppia::kernels::norm::rms_norm(bf16_c(k_tmp), bf16_c(kw_d), tokens * kvh, hd, eps, bf16_m(k_tmp), ctx.stream.get());
        seppia::kernels::rope::Args kra{};
        kra.q = bf16_m(k_tmp); kra.tokens = tokens; kra.q_heads = kvh; kra.pos_offset = prefix;
        kra.params.head_dim = hd; kra.params.theta = theta;
        seppia::kernels::rope::apply_neox(kra, ctx.stream.get());
        ctx.sync();
        {
            const auto kh_v = k_tmp.download(), vh_v = v_tmp.download();
            std::vector<uint16_t> kr_h(ring * kvd, 0), vr_h(ring * kvd, 0);
            for (int t = 0; t < tokens; ++t) {
                const int slot = static_cast<int>((prefix + t) % ring);
                std::memcpy(kr_h.data() + slot * kvd, kh_v.data() + t * kvd, kvd * 2);
                std::memcpy(vr_h.data() + slot * kvd, vh_v.data() + t * kvd, kvd * 2);
            }
            kr_r.upload(kr_h); vr_r.upload(vr_h);
        }
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_fused_kv_ring_k", 1e-2, 1e-2, 1.0})(bf16_download(kr_f), to_f64(bf16_download(kr_r))));
        SEPPIA_TEST_CHECK(vr_f.download() == vr_r.download());
    }

    const int tokens = 8, hidden = 2304, taps = 2, group = 16, ng = hidden / group, dstride = 2 * taps * ng;
    const auto res_u16 = to_bf16(randn_bf16(rng, tokens * hidden, 0.5));
    DeviceArray<uint16_t> x_d(to_bf16(randn_bf16(rng, tokens * hidden, 0.5))),
        d_d(to_bf16(randn_bf16(rng, tokens * dstride, 0.25))),
        b_d(to_bf16(randn_bf16(rng, taps * hidden, 0.5))), nw_d(to_bf16(randn_bf16(rng, hidden, 0.5))),
        res_f(res_u16), h_f(tokens * hidden), res_r(res_u16), h_r(tokens * hidden);
    dflash2::kernels::grouped_conv_add_norm(bf16_c(x_d), bf16_c(d_d), bf16_c(b_d), bf16_c(nw_d),
                                            bf16_m(res_f), bf16_m(h_f), tokens, hidden, tokens, taps, group,
                                            dstride, taps * ng, 1e-6f, ctx.stream.get());
    dflash2::kernels::grouped_conv(bf16_c(x_d), bf16_c(d_d), bf16_c(b_d), bf16_m(res_r), tokens, hidden,
                                   tokens, taps, group, dstride, taps * ng, true, ctx.stream.get());
    seppia::kernels::norm::rms_norm(bf16_c(res_r), bf16_c(nw_d), tokens, hidden, 1e-6f, bf16_m(h_r), ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(res_f.download() == res_r.download());
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_grouped_conv_add_norm", 5e-3, 5e-3, 1.0})(
        bf16_download(h_f), to_f64(bf16_download(h_r))));
}

void run_dflash2_bench(GpuContext& ctx) {
    const Stream s = ctx.stream.get();
    std::printf("GPU facts: sms=%d sm=%d.%d\n", ctx.facts.sms, ctx.facts.cc_major, ctx.facts.cc_minor);
    DeviceArray<uint16_t> x(8 * 16384), out(8 * 16384);
    CUDA_CHECK(cudaMemset(x.get(), 0x3c, x.bytes()));
    struct BenchShape { const char* tag; int rows, cols, m; };
    for (const BenchShape& b : {BenchShape{"int4 [2048,6144]", 2048, 6144, 8}, {"int4 [2048,2048]", 2048, 2048, 8},
                                {"int4 [12288,2048]", 12288, 2048, 8}, {"int4 [2560,2048]", 2560, 2048, 8},
                                {"int4 [512,2048]", 512, 2048, 8}}) {
        const std::size_t qb = static_cast<std::size_t>(b.rows) * (b.cols / 2);
        const std::size_t sb = static_cast<std::size_t>(b.rows) * (b.cols / 128) * 2;
        const std::size_t slot_b = math::align_up(qb + sb, std::size_t{4096});
        const int slots = static_cast<int>(std::max<std::size_t>(2, (192ull << 20) / slot_b + 1));
        DeviceArray<uint8_t> pool(slot_b * slots);
        CUDA_CHECK(cudaMemset(pool.get(), 0x11, pool.bytes()));
        cuda::sync_setup(nullptr);
        const double us = graph_avg_us(s, slots * 4, [&](int it) {
            uint8_t* base = pool.get() + static_cast<std::size_t>(it % slots) * slot_b;
            const weights::Dense w{base, base + math::align_up(qb, std::size_t{256}), nullptr, nullptr,
                                   b.rows, b.cols, 128, weights::DenseFormat::int4};
            dflash2::kernels::int4_gemv_bf16(bf16_c(x), b.m, w, bf16_m(out), false, s);
        });
        std::printf("%-28s M=%d | %8.2f us | %7.1f GB/s\n", b.tag, b.m, us, static_cast<double>(qb + sb) / (us * 1e3));
    }

    const int vocab = 65536, cols = 2048, m = 7, top_k = 16, slots = 2;
    const std::size_t wb = static_cast<std::size_t>(vocab) * (cols / 256) * 210;
    DeviceArray<uint8_t> wpool(wb * slots);
    CUDA_CHECK(cudaMemset(wpool.get(), 0x11, wpool.bytes()));
    std::vector<int32_t> rmap_h(vocab);
    std::iota(rmap_h.begin(), rmap_h.end(), 0);
    DeviceArray<int32_t> rmap(rmap_h);
    const int nb = q6k_topk_blocks(vocab), nq8 = cols / 32;
    DeviceArray<int32_t> q8_qs(m * nq8 * 8), st_ids(m * nb * top_k);
    DeviceArray<float> q8_d(m * nq8), st_vals(m * nb * top_k);
    for (bool mapped : {true, false}) {
        const double us = graph_avg_us(s, 8, [&](int it) {
            const weights::Dense w{wpool.get() + static_cast<std::size_t>(it % slots) * wb, nullptr, nullptr,
                                   mapped ? rmap.get() : nullptr, vocab, cols, 0, weights::DenseFormat::q6_k};
            dflash2::kernels::q6k_lm_head_topk(bf16_c(x), m, cols, w, vocab, top_k, q8_qs.get(), q8_d.get(),
                                               st_vals.get(), st_ids.get(), s);
        });
        std::printf("%-28s M=%d | %8.2f us | %7.1f GB/s\n",
                    mapped ? "q6k_topk 65K mapped" : "q6k_topk 65K identity", m, us, static_cast<double>(wb) / (us * 1e3));
    }

    const int q4_prefix = 65024;
    const int q4_total = 65536;
    const std::size_t q4_b = q4_lm_head_bytes(q4_prefix, cols);
    const int q4_slots = static_cast<int>(std::max<std::size_t>(3, (224ull << 20) / q4_b + 1));
    DeviceArray<uint8_t> q4_pool(q4_b * q4_slots);
    CUDA_CHECK(cudaMemset(q4_pool.get(), 0x33, q4_pool.bytes()));
    DeviceArray<uint16_t> x32(32 * cols);
    CUDA_CHECK(cudaMemset(x32.get(), 0x3c, x32.bytes()));
    const int q4_nb = q4_topk_blocks(q4_prefix) + q4_hot_tail_blocks(q4_total - q4_prefix);
    DeviceArray<int32_t> q4_qs(32 * nq8 * 8), q4_ids(32 * q4_nb * top_k);
    DeviceArray<float> q4_d(32 * nq8), q4_vals(32 * q4_nb * top_k);
    const weights::Dense hot_w{wpool.get(), nullptr, nullptr, nullptr, q4_total, cols, 0,
                               weights::DenseFormat::q6_k};
    dflash2::kernels::prewarm_topk_attributes();
    for (int qm : {7, 16, 20, 28}) {
        const double us = graph_avg_us(s, q4_slots * 4, [&](int it) {
            const void* tiles = q4_pool.get() + static_cast<std::size_t>(it % q4_slots) * q4_b;
            dflash2::kernels::q4_lm_head_topk(bf16_c(x32), qm, cols, tiles, q4_prefix, hot_w,
                                              q4_total, top_k, q4_qs.get(), q4_d.get(),
                                              q4_vals.get(), q4_ids.get(), s);
        });
        std::printf("%-28s M=%2d | %8.2f us | %7.1f GB/s\n", "q4_topk 65K Cold-L2", qm, us,
                    static_cast<double>(q4_b) / (us * 1e3));
    }
}

void test_q4_lm_head_topk_batched(GpuContext& ctx) {
    Rng rng(733);
    const int rows = 2048;
    const int cols = 2048;
    const int prefix_vocab = 1536;
    const int total_vocab = 1800;
    const int top_k = 16;
    const int nchunks = cols / 256;
    std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * nchunks * sizeof(seppia::kernels::BlockQ6_K));
    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * nchunks * sizeof(seppia::kernels::BlockQ6_K);
        for (int b = 0; b < nchunks; ++b) {
            seppia::kernels::BlockQ6_K blk{};
            blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
            for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (int8_t& s : blk.scales) s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
            std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
        }
    }
    DeviceArray<uint8_t> w_dev(raw);
    const weights::Dense w_q6k{w_dev.get(), nullptr, nullptr, nullptr, rows, cols, 0, weights::DenseFormat::q6_k};
    cuda::DeviceBuffer q4_buf(q4_lm_head_bytes(prefix_vocab, cols));
    dflash2::kernels::repack_to_q4_tiles(w_q6k, prefix_vocab, q4_buf.data(), ctx.stream.get());
    dflash2::kernels::prewarm_topk_attributes();

    const int q4_blocks = q4_topk_blocks(prefix_vocab);
    const int hot_blocks = q4_hot_tail_blocks(total_vocab - prefix_vocab);
    const int total_chunks = q4_blocks + hot_blocks;
    const int n_q8 = cols / 32;

    for (int m : {7, 14, 28, 32}) {
        const auto x_f = randn_bf16(rng, m * cols, 0.4);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<int32_t> q8_qs(m * n_q8 * 8), st_ids(m * total_chunks * top_k), got_ids(m * top_k);
        DeviceArray<float> q8_d(m * n_q8), st_vals(m * total_chunks * top_k), got_vals(m * top_k);

        dflash2::kernels::q4_lm_head_topk(bf16_c(x_dev), m, cols, q4_buf.data(), prefix_vocab, w_q6k,
                                          total_vocab, top_k, q8_qs.get(), q8_d.get(), st_vals.get(),
                                          st_ids.get(), ctx.stream.get());
        dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), m, total_chunks, top_k, 1.0f, 0.0f,
                                     got_ids.get(), got_vals.get(), ctx.stream.get());

        std::vector<int32_t> ref_ids(static_cast<std::size_t>(m * top_k));
        std::vector<float> ref_vals(static_cast<std::size_t>(m * top_k));
        for (int off = 0; off < m; off += 4) {
            const int chunk = std::min(4, m - off);
            const int eff = chunk < 2 ? 2 : chunk;
            DeviceArray<int32_t> c_qs(eff * n_q8 * 8), c_si(eff * total_chunks * top_k), c_gi(eff * top_k);
            DeviceArray<float> c_qd(eff * n_q8), c_sv(eff * total_chunks * top_k), c_gv(eff * top_k);
            const int start_row = (chunk < 2) ? (m - 2) : off;
            dflash2::kernels::q4_lm_head_topk(
                bf16_c(x_dev) + static_cast<std::size_t>(start_row) * cols, eff, cols, q4_buf.data(),
                prefix_vocab, w_q6k, total_vocab, top_k, c_qs.get(), c_qd.get(), c_sv.get(),
                c_si.get(), ctx.stream.get());
            dflash2::kernels::topk_merge(c_sv.get(), c_si.get(), eff, total_chunks, top_k, 1.0f, 0.0f,
                                         c_gi.get(), c_gv.get(), ctx.stream.get());
            ctx.sync();
            const auto ci = c_gi.download();
            const auto cv = c_gv.download();
            for (int r = 0; r < chunk; ++r) {
                const int src_r = (chunk < 2) ? (eff - chunk + r) : r;
                std::copy_n(ci.data() + static_cast<std::size_t>(src_r * top_k), top_k,
                            ref_ids.data() + static_cast<std::size_t>((off + r) * top_k));
                std::copy_n(cv.data() + static_cast<std::size_t>(src_r * top_k), top_k,
                            ref_vals.data() + static_cast<std::size_t>((off + r) * top_k));
            }
        }
        ctx.sync();
        SEPPIA_TEST_CHECK(got_ids.download() == ref_ids);
        const auto gv = got_vals.download();
        for (std::size_t i = 0; i < gv.size(); ++i) SEPPIA_TEST_NEAR(gv[i], ref_vals[i], 1e-4);
    }
}

void test_int4_gemv_swiglu(GpuContext& ctx) {
    Rng rng(751);
    struct Shape {
        int m, inter, cols;
        const char* label;
    };
    for (const Shape& sh : {
             Shape{1, 128, 1024, "dflash2_int4_swiglu_128x1024_m1_sk8"},
             {7, 256, 2048, "dflash2_int4_swiglu_256x2048_m7_sk8"},
             {1, 2576, 2304, "dflash2_int4_swiglu_2576x2304_m1_sk4"},
             {14, 128, 2048, "dflash2_int4_swiglu_128x2048_m14_mb2"},
             {28, 128, 2304, "dflash2_int4_swiglu_128x2304_m28_mb4"},
         }) {
        const int rows = 2 * sh.inter;
        const auto x_f = randn_bf16(rng, sh.m * sh.cols, 0.25);
        const auto w_f = randn_bf16(rng, rows * sh.cols, 0.2);
        DeviceArray<uint16_t> x_d(to_bf16(x_f)), w_d(to_bf16(w_f));
        DeviceArray<uint32_t> q128_d(rows * (sh.cols / 8)), q32_d(rows * (sh.cols / 8));
        DeviceArray<uint16_t> s128_d(rows * (sh.cols / 128)), s32_d(rows * (sh.cols / 32));
        DeviceArray<uint16_t> fused128_d(sh.m * sh.inter), fused32_d(sh.m * sh.inter);
        DeviceArray<uint16_t> unfused_fc1_d(sh.m * rows), unfused128_d(sh.m * sh.inter),
            unfused32_d(sh.m * sh.inter);

        dflash2::kernels::quantize_int4_g128(bf16_c(w_d), rows, sh.cols, q128_d.get(),
                                             s128_d.get(), ctx.stream.get());
        const weights::Dense w128{q128_d.get(), s128_d.get(), nullptr, nullptr, rows, sh.cols, 128,
                                  weights::DenseFormat::int4};
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv_swiglu(w128, sh.m));
        dflash2::kernels::int4_gemv_swiglu_bf16(bf16_c(x_d), sh.m, w128, bf16_m(fused128_d),
                                               ctx.stream.get());
        dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), sh.m, w128, bf16_m(unfused_fc1_d), false,
                                         ctx.stream.get());
        seppia::kernels::norm::swiglu(bf16_c(unfused_fc1_d), bf16_m(unfused128_d), sh.m, sh.inter,
                                      ctx.stream.get());

        dflash2::kernels::quantize_int4_g32(bf16_c(w_d), rows, sh.cols, q32_d.get(), s32_d.get(),
                                            ctx.stream.get());
        const weights::Dense w32{q32_d.get(), s32_d.get(), nullptr, nullptr, rows, sh.cols, 32,
                                 weights::DenseFormat::int4};
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv_swiglu(w32, sh.m));
        dflash2::kernels::int4_gemv_swiglu_bf16(bf16_c(x_d), sh.m, w32, bf16_m(fused32_d),
                                               ctx.stream.get());
        dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), sh.m, w32, bf16_m(unfused_fc1_d), false,
                                         ctx.stream.get());
        seppia::kernels::norm::swiglu(bf16_c(unfused_fc1_d), bf16_m(unfused32_d), sh.m, sh.inter,
                                      ctx.stream.get());
        ctx.sync();

        OracleCheck chk{sh.label, 2e-2, 2e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(fused128_d), to_f64(bf16_download(unfused128_d))));
        SEPPIA_TEST_CHECK(chk(bf16_download(fused32_d), to_f64(bf16_download(unfused32_d))));
    }
}

void test_universal_q4_lm_head_topk(GpuContext& ctx) {
    Rng rng(781);
    dflash2::kernels::prewarm_topk_attributes();

    auto verify_head = [&](const weights::Dense& w_base, int cols, int prefix_vocab,
                           int total_vocab, int top_k, const std::vector<int>& ms,
                           const std::vector<int32_t>& h_rmap, const std::vector<float>& x_base) {
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_compact_q4_head(w_base));
        cuda::DeviceBuffer q4_buf(q4_lm_head_bytes(prefix_vocab, cols));
        dflash2::kernels::repack_to_q4_tiles(w_base, prefix_vocab, q4_buf.data(), ctx.stream.get());

        DeviceArray<int32_t> rmap_dev(h_rmap);
        weights::Dense hot_w = w_base;
        hot_w.row_map = rmap_dev.get();
        const int q4_blocks = q4_topk_blocks(prefix_vocab);
        const int hot_blocks = q4_hot_tail_blocks(total_vocab - prefix_vocab);
        const int total_chunks = q4_blocks + hot_blocks;
        const int n_q8 = cols / 32;

        const int max_m = *std::max_element(ms.begin(), ms.end());
        DeviceArray<uint16_t> x_all_dev(to_bf16(x_base));
        DeviceArray<float> ref_logits_dev(static_cast<std::size_t>(max_m) * w_base.rows);
        for (int off = 0; off < max_m; off += 8) {
            const int chunk = std::min(8, max_m - off);
            seppia::kernels::dense::gemv(x_all_dev.get() + static_cast<std::size_t>(off) * cols,
                                         chunk, cols, w_base,
                                         ref_logits_dev.get() +
                                             static_cast<std::size_t>(off) * w_base.rows,
                                         ctx.facts, ctx.paths, ctx.stream.get());
        }
        ctx.sync();
        const auto ref_logits = ref_logits_dev.download();

        std::vector<int32_t> single_ids;
        std::vector<float> single_vals;
        for (int m : ms) {
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(hot_w, m, top_k));
            DeviceArray<int32_t> q8_qs(m * n_q8 * 8), st_ids(m * total_chunks * top_k),
                got_ids(m * top_k);
            DeviceArray<float> q8_d(m * n_q8), st_vals(m * total_chunks * top_k),
                got_vals(m * top_k);
            dflash2::kernels::q4_lm_head_topk(bf16_c(x_all_dev), m, cols, q4_buf.data(),
                                              prefix_vocab, hot_w, total_vocab, top_k, q8_qs.get(),
                                              q8_d.get(), st_vals.get(), st_ids.get(),
                                              ctx.stream.get());
            dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), m, total_chunks, top_k, 1.0f,
                                         0.0f, got_ids.get(), got_vals.get(), ctx.stream.get(),
                                         hot_w.row_map);
            ctx.sync();
            const auto gi = got_ids.download();
            const auto gv = got_vals.download();

            for (int r = 0; r < m; ++r) {
                std::vector<std::pair<float, int32_t>> cand;
                cand.reserve(static_cast<std::size_t>(total_vocab));
                const float* rp = ref_logits.data() + static_cast<std::size_t>(r) * w_base.rows;
                for (int i = 0; i < total_vocab; ++i) cand.emplace_back(rp[h_rmap[i]], h_rmap[i]);
                std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first != b.first ? a.first > b.first
                                                                : a.second < b.second;
                                  });
                const int32_t ref_top0 = cand[0].second;
                const int32_t got_top0 = gi[static_cast<std::size_t>(r) * top_k];
                SEPPIA_TEST_EQ(got_top0, ref_top0);
                if (ref_top0 >= prefix_vocab) {
                    const float diff =
                        std::fabs(gv[static_cast<std::size_t>(r) * top_k] - cand[0].first);
                    SEPPIA_TEST_CHECK(diff <= std::max(0.05f, 0.01f * std::fabs(cand[0].first)));
                } else {
                    const float diff =
                        std::fabs(gv[static_cast<std::size_t>(r) * top_k] - cand[0].first);
                    SEPPIA_TEST_CHECK(diff <= std::max(0.5f, 0.15f * std::fabs(cand[0].first)));
                }
            }
            if (m == 1) {
                single_ids = gi;
                single_vals = gv;
            } else if (!single_ids.empty()) {
                for (int k = 0; k < top_k; ++k) {
                    SEPPIA_TEST_EQ(gi[k], single_ids[k]);
                    SEPPIA_TEST_NEAR(gv[k], single_vals[k], 1e-3);
                }
            }
        }
    };

    for (int cols : {2304, 3072}) {
        const int rows = 512;
        const int prefix_vocab = 256;
        const int total_vocab = 320;
        const int max_m = 14;
        auto w_f = randn_bf16(rng, rows * cols, 0.15);
        auto x_f = randn_bf16(rng, max_m * cols, 0.25);

        std::vector<int32_t> h_rmap(static_cast<std::size_t>(total_vocab));
        for (int i = 0; i < prefix_vocab; ++i) h_rmap[i] = i;
        for (int i = prefix_vocab; i < total_vocab; ++i) {
            h_rmap[i] = rows - 1 - (i - prefix_vocab);
        }
        for (int r = 0; r < max_m; ++r) {
            const int target_row = (r % 2 == 0) ? (17 + r * 11) : h_rmap[prefix_vocab + r * 3];
            for (int c = 0; c < cols; ++c) {
                w_f[static_cast<std::size_t>(target_row) * cols + c] =
                    x_f[static_cast<std::size_t>(r) * cols + c] * 0.6f;
            }
        }
        DeviceArray<uint16_t> w_bf16_d(to_bf16(w_f));
        const weights::Dense w_bf16{w_bf16_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                    weights::DenseFormat::bf16};
        verify_head(w_bf16, cols, prefix_vocab, total_vocab, 16,
                    cols == 2304 ? std::vector<int>{1, 7, 14} : std::vector<int>{1, 7}, h_rmap,
                    x_f);
        if (cols == 2304) {
            verify_head(w_bf16, cols, prefix_vocab, 300, 3, {1, 7},
                        std::vector<int32_t>(h_rmap.begin(), h_rmap.begin() + 300), x_f);

            DeviceArray<uint8_t> w_i8_d(static_cast<std::size_t>(rows) * cols);
            DeviceArray<float> s_i8_d(rows);
            seppia::kernels::dense::quantize_int8_rows(w_bf16_d.get(), rows, cols, w_i8_d.get(),
                                                       s_i8_d.get(), ctx.stream.get());
            ctx.sync();
            const weights::Dense w_i8{w_i8_d.get(), s_i8_d.get(), nullptr, nullptr, rows, cols, 0,
                                      weights::DenseFormat::int8};
            verify_head(w_i8, cols, prefix_vocab, total_vocab, 16, {1, 7}, h_rmap, x_f);

            DeviceArray<uint8_t> w_fp8_d(static_cast<std::size_t>(rows) * cols);
            DeviceArray<float> s_fp8_d(rows);
            seppia::kernels::dense::quantize_fp8_rows(w_bf16_d.get(), rows, cols, w_fp8_d.get(),
                                                      s_fp8_d.get(), ctx.stream.get());
            ctx.sync();
            const weights::Dense w_fp8{w_fp8_d.get(), s_fp8_d.get(), nullptr, nullptr, rows, cols,
                                       0, weights::DenseFormat::fp8};
            verify_head(w_fp8, cols, prefix_vocab, total_vocab, 16, {7}, h_rmap, x_f);

            const std::size_t q8_bytes =
                static_cast<std::size_t>(rows) * (cols / 32) * sizeof(seppia::kernels::BlockQ8_0);
            DeviceArray<uint8_t> w_q8_d(q8_bytes);
            seppia::kernels::dense::pack_bf16_to_q8_0(w_bf16_d.get(), rows, cols, w_q8_d.get(),
                                                      ctx.stream.get());
            ctx.sync();
            const weights::Dense w_q8{w_q8_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                      weights::DenseFormat::q8_0};
            verify_head(w_q8, cols, prefix_vocab, total_vocab, 16, {7}, h_rmap, x_f);

            const std::size_t s8_bytes =
                seppia::kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q8_0, rows, cols);
            DeviceArray<uint8_t> w_q8_s8_d(s8_bytes);
            seppia::kernels::dense::repack_to_s8tc(w_q8_d.get(), weights::DenseFormat::q8_0, rows,
                                                   cols, w_q8_s8_d.get(), ctx.stream.get());
            ctx.sync();
            weights::Dense w_q8_s8{w_q8_s8_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                   weights::DenseFormat::q8_0};
            w_q8_s8.layout = weights::DenseLayout::s8tc_16x32;
            verify_head(w_q8_s8, cols, prefix_vocab, total_vocab, 16, {1, 7, 14}, h_rmap, x_f);

            const int nchunks = cols / 256;
            std::vector<uint8_t> raw_q6(static_cast<std::size_t>(rows) * nchunks *
                                        sizeof(seppia::kernels::BlockQ6_K));
            for (int r = 0; r < rows; ++r) {
                uint8_t* rp = raw_q6.data() + static_cast<std::size_t>(r) * nchunks *
                                                  sizeof(seppia::kernels::BlockQ6_K);
                for (int b = 0; b < nchunks; ++b) {
                    seppia::kernels::BlockQ6_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
                    for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (int8_t& s : blk.scales) {
                        s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                    }
                    std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
                }
            }
            DeviceArray<uint8_t> w_q6_d(raw_q6);
            const weights::Dense w_q6{w_q6_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                      weights::DenseFormat::q6_k};
            const std::size_t q6_s8_bytes =
                seppia::kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q6_k, rows, cols);
            DeviceArray<uint8_t> w_q6_s8_d(q6_s8_bytes);
            seppia::kernels::dense::repack_to_s8tc(w_q6_d.get(), weights::DenseFormat::q6_k, rows,
                                                   cols, w_q6_s8_d.get(), ctx.stream.get());
            ctx.sync();
            weights::Dense w_q6_s8{w_q6_s8_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                   weights::DenseFormat::q6_k};
            w_q6_s8.layout = weights::DenseLayout::s8tc_16x32;
            DeviceArray<uint16_t> x_q6_d(to_bf16(x_f));
            const std::vector<int32_t> q6_map(h_rmap.begin(), h_rmap.begin() + 300);
            for (const weights::Dense& wq : {w_q6, w_q6_s8}) {
                cuda::DeviceBuffer qb(q4_lm_head_bytes(prefix_vocab, cols));
                dflash2::kernels::repack_to_q4_tiles(wq, prefix_vocab, qb.data(), ctx.stream.get());
                DeviceArray<int32_t> rm(q6_map);
                weights::Dense hw = wq;
                hw.row_map = rm.get();
                const int qb_n = q4_topk_blocks(prefix_vocab);
                const int hb_n = q4_hot_tail_blocks(300 - prefix_vocab);
                const int tc_n = qb_n + hb_n;
                DeviceArray<int32_t> q8_qs(7 * (cols / 32) * 8), si(7 * tc_n * 16), gi(7 * 16);
                DeviceArray<float> q8_d(7 * (cols / 32)), sv(7 * tc_n * 16), gv(7 * 16);
                dflash2::kernels::q4_lm_head_topk(bf16_c(x_q6_d), 7, cols, qb.data(),
                                                  prefix_vocab, hw, 300, 16, q8_qs.get(),
                                                  q8_d.get(), sv.get(), si.get(), ctx.stream.get());
                dflash2::kernels::topk_merge(sv.get(), si.get(), 7, tc_n, 16, 1.0f, 0.0f, gi.get(),
                                             gv.get(), ctx.stream.get(), hw.row_map);
                ctx.sync();
                const auto ids = gi.download();
                for (int32_t id : ids) SEPPIA_TEST_CHECK(id >= 0 && id < rows);
            }
        }
    }
}

void test_compact_q4_vram_reserve_and_tiers(GpuContext& ctx) {
    constexpr int k_h = 128, k_i = 256, k_nh = 2, k_nkvh = 1, k_hd = 64, k_v = 106496, k_rank = 128;
    constexpr int k_taps = 2, k_cgrp = 16, k_cproj = 2 * k_taps * (k_h / k_cgrp);
    test::TempDir tmp("dflash2_compact_q4_vram");
    test::write_text_file(tmp.child("config.json"), R"({
      "architectures":["DFlash2DraftModel"],"hidden_size":128,"intermediate_size":256,
      "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,
      "vocab_size":106496,"rms_norm_eps":1e-6,"rope_theta":10000.0,"sliding_window":64,
      "use_sliding_window":true,"is_causal":true,
      "dflash_config":{"block_size":8,"target_layer_ids":[0],"mask_token_id":106488,
        "conv_kernel_size":2,"conv_group_size":16,"selector_rank":128,"selector_top_k":16}
    })");

    Rng rng(809);
    std::deque<std::vector<uint16_t>> bf16_bufs;
    std::deque<std::vector<float>> f32_bufs;
    std::vector<safetensors::WriteTensor> tensors;
    struct TSpec {
        const char* name;
        std::vector<int64_t> shape;
        double scale, off;
        bool f32;
    };
    for (const TSpec& ts : {
             TSpec{"fc.weight", {k_h, k_h}, 0.1, 0.0, false},
             {"hidden_norm.weight", {k_h}, 0.05, 1.0, false},
             {"norm.weight", {k_h}, 0.05, 1.0, false},
             {"candidate_selector.hidden_projection.weight", {k_rank, k_h}, 0.1, 0.0, false},
             {"candidate_selector.predecessor_codebook", {k_v, k_rank}, 0.1, 0.0, false},
             {"candidate_selector.successor_codebook", {k_v, k_rank}, 0.1, 0.0, false},
             {"layers.0.input_layernorm.weight", {k_h}, 0.05, 1.0, false},
             {"layers.0.post_attention_layernorm.weight", {k_h}, 0.05, 1.0, false},
             {"layers.0.self_attn.q_norm.weight", {k_hd}, 0.05, 1.0, false},
             {"layers.0.self_attn.k_norm.weight", {k_hd}, 0.05, 1.0, false},
             {"layers.0.self_attn.q_proj.weight", {k_nh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.k_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.v_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.o_proj.weight", {k_h, k_nh * k_hd}, 0.1, 0.0, false},
             {"layers.0.mlp.gate_proj.weight", {k_i, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp.up_proj.weight", {k_i, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp.down_proj.weight", {k_h, k_i}, 0.1, 0.0, false},
             {"layers.0.attention_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0, false},
             {"layers.0.attention_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0, false},
         }) {
        std::size_t n = 1;
        for (int64_t d : ts.shape) n *= static_cast<std::size_t>(d);
        if (ts.f32) {
            const auto& v = f32_bufs.emplace_back(randn(rng, n, ts.scale));
            tensors.push_back(
                {ts.name, weights::Storage::f32, ts.shape, std::as_bytes(std::span<const float>(v))});
        } else {
            const auto& v = bf16_bufs.emplace_back(to_bf16(randn(rng, n, ts.scale, ts.off)));
            tensors.push_back({ts.name, weights::Storage::bf16, ts.shape,
                               std::as_bytes(std::span<const uint16_t>(v))});
        }
    }
    safetensors::write_file(tmp.child("model.safetensors"), tensors);

    DeviceArray<uint16_t> emb_d(to_bf16(randn(rng, static_cast<std::size_t>(k_v) * k_h, 0.15)));
    DeviceArray<uint16_t> unemb_d(to_bf16(randn(rng, static_cast<std::size_t>(k_v) * k_h, 0.15)));
    DeviceArray<uint16_t> taps_d(to_bf16(randn(rng, 4 * k_h, 0.2)));
    draft::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::DenseFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                      weights::DenseFormat::bf16};
    shared.valid_vocab_size = k_v;
    const std::array<int32_t, 4> prompt_toks = {10, 20, 30, 40};

    perf::state().reset();
    draft::Settings ok_s{};
    ok_s.weights_path = tmp.path();
    ok_s.weight_format = weights::DenseFormat::bf16;
    ok_s.host_codebooks = false;
    DFlash2 ok_df(ok_s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
    SEPPIA_TEST_EQ(ok_df.num_shortlist_tiers(), 2);
    SEPPIA_TEST_EQ(ok_df.compact_q4_vocab(), k_shortlist_tier0 - k_shortlist_hot_slots);
    SEPPIA_TEST_EQ(test::perf_note_count("dflash2_compact_q4_skipped_vram"), std::size_t{0});
    ok_df.reset(ctx.stream.get());
    ok_df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
    const draft::Proposal p_ok = ok_df.propose(55, 4, 0.0f, 1ULL, ctx.stream.get());
    ctx.sync();
    std::vector<int32_t> ok_toks(static_cast<std::size_t>(p_ok.max_tokens));
    CUDA_CHECK(cudaMemcpy(ok_toks.data(), p_ok.tokens_dev, ok_toks.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    for (int32_t t : ok_toks) SEPPIA_TEST_CHECK(t >= 0 && t < k_v);

    perf::state().reset();
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    draft::Settings tight_s = ok_s;
    tight_s.vram_reserve_bytes = free_b;
    DFlash2 tight_df(tight_s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
    SEPPIA_TEST_EQ(tight_df.num_shortlist_tiers(), 2);
    SEPPIA_TEST_EQ(tight_df.compact_q4_vocab(), 0);
    SEPPIA_TEST_EQ(test::perf_note_count("dflash2_compact_q4_skipped_vram"), std::size_t{1});
    tight_df.reset(ctx.stream.get());
    tight_df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
    const draft::Proposal p_tight = tight_df.propose(55, 4, 0.0f, 1ULL, ctx.stream.get());
    ctx.sync();
    std::vector<int32_t> tight_toks(static_cast<std::size_t>(p_tight.max_tokens));
    CUDA_CHECK(cudaMemcpy(tight_toks.data(), p_tight.tokens_dev, tight_toks.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    for (int32_t t : tight_toks) SEPPIA_TEST_CHECK(t >= 0 && t < k_v);
}

void test_boot_graph_warm_budget_and_clean_state(GpuContext& ctx) {
    DeviceArray<int32_t> state_buf(std::vector<int32_t>{12345});
    DeviceArray<int32_t> src_buf(std::vector<int32_t>{99999});
    model::GraphCache<int, std::monostate, 4> cache;

    auto mutate_state = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(state_buf.get(), src_buf.get(), sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
    };
    const auto cap = model::capture_only(cache, 1, ctx.stream.get(), mutate_state);
    ctx.sync();
    SEPPIA_TEST_CHECK(cap.status == model::GraphReplay::captured);
    SEPPIA_TEST_EQ(state_buf.download()[0], 12345);

    const auto hit = model::capture_only(cache, 1, ctx.stream.get(), mutate_state);
    ctx.sync();
    SEPPIA_TEST_CHECK(hit.status == model::GraphReplay::hit);
    SEPPIA_TEST_EQ(state_buf.download()[0], 12345);

    const auto replay = model::capture_or_replay(cache, 1, ctx.stream.get(), mutate_state);
    ctx.sync();
    SEPPIA_TEST_CHECK(replay.status == model::GraphReplay::hit);
    SEPPIA_TEST_EQ(state_buf.download()[0], 99999);
}

void test_selector_tree_meta_evict_and_rope_offset(GpuContext& ctx) {
    Rng rng(907);
    constexpr int k_slots = 7;
    constexpr int k_top_k = 16;
    constexpr int k_rank = 64;
    constexpr int k_vocab = 256;
    constexpr int32_t k_anchor = 13;

    std::vector<int32_t> cand_ids(k_slots * k_top_k);
    std::vector<float> unary_sharp(k_slots * k_top_k, 0.0f);
    std::vector<float> unary_flat(k_slots * k_top_k, 0.0f);
    for (int s = 0; s < k_slots; ++s) {
        for (int c = 0; c < k_top_k; ++c) {
            cand_ids[static_cast<std::size_t>(s * k_top_k + c)] = (s * 19 + c * 7 + 5) % k_vocab;
        }
        unary_sharp[static_cast<std::size_t>(s * k_top_k)] = 10.0f;
        unary_flat[static_cast<std::size_t>(s * k_top_k)] = 0.8f;
    }

    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> sharp_dev(unary_sharp), flat_dev(unary_flat);
    DeviceArray<uint16_t> h_dev(std::vector<uint16_t>(k_slots * k_rank, 0u));
    DeviceArray<uint16_t> pred_dev(std::vector<uint16_t>(k_vocab * k_rank, 0u));
    DeviceArray<uint16_t> succ_dev(std::vector<uint16_t>(k_vocab * k_rank, 0u));
    const weights::Dense pred_w{pred_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::DenseFormat::bf16};
    const weights::Dense succ_w{succ_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::DenseFormat::bf16};

    DeviceArray<DeviceParams> p_dev(1);
    auto run_tree = [&](const DeviceArray<float>& u_dev) {
        dflash2::kernels::set_params(p_dev.get(), k_anchor, nullptr, 0, 8, 32, 0.0f,
                                     ctx.stream.get(), 0, 1.0f, 42ULL, 1.25f, 0.95f, 4);
        dflash2::kernels::selector_tree(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        p_dev.get(), k_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        ctx.sync();
        return p_dev.download()[0];
    };

    const DeviceParams sharp_out = run_tree(sharp_dev);
    SEPPIA_TEST_EQ(sharp_out.tree_spec.num_nodes, 8);
    SEPPIA_TEST_EQ(sharp_out.tree_spec_5.num_nodes, 5);
    SEPPIA_TEST_EQ(sharp_out.tree_spec_5.tokens[0], k_anchor);
    SEPPIA_TEST_EQ(sharp_out.tree_spec_5.parent[0], -1);
    SEPPIA_TEST_CHECK(sharp_out.tree_meta.exp_tokens_5 >= 4.5f);
    SEPPIA_TEST_CHECK(sharp_out.tree_meta.exp_tokens_8 > sharp_out.tree_meta.exp_tokens_5 + 2.0f);
    SEPPIA_TEST_CHECK(sharp_out.tree_meta.depth7_prob > 0.85f);
    SEPPIA_TEST_EQ(sharp_out.tree_meta.spine_len, 8);
    SEPPIA_TEST_EQ(sharp_out.tree_meta.spine_tokens[0], k_anchor);
    for (int s = 0; s < k_slots; ++s) {
        SEPPIA_TEST_EQ(sharp_out.tree_meta.spine_tokens[static_cast<std::size_t>(s + 1)],
                       cand_ids[static_cast<std::size_t>(s * k_top_k)]);
    }

    const DeviceParams flat_out = run_tree(flat_dev);
    SEPPIA_TEST_EQ(flat_out.tree_spec.num_nodes, 8);
    SEPPIA_TEST_EQ(flat_out.tree_spec_5.num_nodes, 5);
    SEPPIA_TEST_CHECK(flat_out.tree_meta.exp_tokens_5 <= flat_out.tree_meta.exp_tokens_8 + 1e-5f);
    SEPPIA_TEST_CHECK(flat_out.tree_meta.depth7_prob < 0.05f);

    constexpr int k_blk = 8;
    constexpr int k_hq = 4;
    constexpr int k_hkv = 2;
    constexpr int k_hd = 64;
    constexpr int k_qkv_dim = (k_hq + 2 * k_hkv) * k_hd;
    const auto qkv_h = randn_bf16(rng, k_blk * k_qkv_dim, 0.5);
    const auto nw_h = randn_bf16(rng, k_hd, 0.3);
    DeviceArray<uint16_t> qkv_d(to_bf16(qkv_h));
    DeviceArray<uint16_t> nw_d(to_bf16(nw_h));
    DeviceArray<uint16_t> q_ref(k_blk * k_hq * k_hd), k_ref(k_blk * k_hkv * k_hd),
        v_ref(k_blk * k_hkv * k_hd);
    DeviceArray<uint16_t> q_off(k_blk * k_hq * k_hd), k_off(k_blk * k_hkv * k_hd),
        v_off(k_blk * k_hkv * k_hd);
    DeviceArray<int64_t> pos_direct(std::vector<int64_t>{39});
    DeviceArray<int64_t> pos_base(std::vector<int64_t>{32});
    DeviceArray<int64_t> rope_off(std::vector<int64_t>{7});

    dflash2::kernels::fused_qkv_norm_rope(bf16_c(qkv_d), bf16_c(nw_d), bf16_c(nw_d), bf16_m(q_ref),
                                          bf16_m(k_ref), bf16_m(v_ref), k_blk, k_hq, k_hkv, k_hd,
                                          1e-6f, 1000000.0f, pos_direct.get(), 0, ctx.stream.get());
    dflash2::kernels::fused_qkv_norm_rope(bf16_c(qkv_d), bf16_c(nw_d), bf16_c(nw_d), bf16_m(q_off),
                                          bf16_m(k_off), bf16_m(v_off), k_blk, k_hq, k_hkv, k_hd,
                                          1e-6f, 1000000.0f, pos_base.get(), 0, ctx.stream.get(), 1,
                                          rope_off.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(q_ref.download() == q_off.download());
    SEPPIA_TEST_CHECK(k_ref.download() == k_off.download());
    SEPPIA_TEST_CHECK(v_ref.download() == v_off.download());
}

void test_adversarial_sentinel_guards(const GpuContext& ctx) {
    using namespace seppia::dflash2;
    constexpr int k_vocab = 64;
    constexpr int k_rank = 64;
    constexpr int k_top_k = 8;
    constexpr int k_slots = 7;
    constexpr int32_t k_mask = 5;

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    DeviceArray<float> nan_logits(std::vector<float>(static_cast<std::size_t>(2 * k_vocab), qnan));
    DeviceArray<float> stage_vals(static_cast<std::size_t>(2 * 64 * k_top_k));
    DeviceArray<int32_t> stage_ids(static_cast<std::size_t>(2 * 64 * k_top_k));
    DeviceArray<int32_t> out_ids(static_cast<std::size_t>(2 * k_top_k));
    DeviceArray<float> out_vals(static_cast<std::size_t>(2 * k_top_k));
    dflash2::kernels::topk_candidates(nan_logits.get(), 2, k_vocab, k_vocab, k_top_k, 1.0f, 0.0f,
                                      stage_vals.get(), stage_ids.get(), out_ids.get(),
                                      out_vals.get(), ctx.stream.get());
    ctx.sync();
    for (int32_t id : out_ids.download()) {
        SEPPIA_TEST_CHECK(id >= 0 && id < k_vocab);
    }

    DeviceArray<DeviceParams> p_dev(1);
    DeviceArray<int32_t> bad_neg(std::vector<int32_t>{-1});
    DeviceArray<int32_t> bad_oob(std::vector<int32_t>{k_vocab + 7});
    dflash2::kernels::set_params(p_dev.get(), -1, bad_neg.get(), k_mask, 8, 16, 0.0f,
                                 ctx.stream.get(), 0, 1.0f, 0ULL, 0.0f, 0.95f, 4, {}, 0, k_vocab);
    ctx.sync();
    SEPPIA_TEST_EQ(p_dev.download()[0].block_ids[0], k_mask);

    dflash2::kernels::set_advance_params(p_dev.get(), 0, bad_oob.get(), k_mask, 8, 0, 16, 0.0f,
                                         ctx.stream.get(), 0, 1.0f, 0ULL, 0.0f, 0.95f, 4, {}, 0,
                                         k_vocab);
    ctx.sync();
    SEPPIA_TEST_EQ(p_dev.download()[0].block_ids[0], k_mask);

    Rng rng(0xD41A5421ULL);
    const std::size_t cb_elems = static_cast<std::size_t>(k_vocab) * k_rank;
    const std::vector<float> cb_f = randn(rng, cb_elems, 0.1);
    const std::vector<uint16_t> cb_bf16 = to_bf16(cb_f);
    DeviceArray<uint16_t> pred_bf(cb_bf16);
    DeviceArray<uint16_t> succ_bf(cb_bf16);
    DeviceArray<uint8_t> pred_i8(cb_elems);
    DeviceArray<float> pred_i8_sc(static_cast<std::size_t>(k_vocab));
    DeviceArray<uint8_t> succ_i8(cb_elems);
    DeviceArray<float> succ_i8_sc(static_cast<std::size_t>(k_vocab));
    seppia::kernels::dense::quantize_int8_rows(pred_bf.get(), k_vocab, k_rank, pred_i8.get(),
                                               pred_i8_sc.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_bf.get(), k_vocab, k_rank, succ_i8.get(),
                                               succ_i8_sc.get(), ctx.stream.get());

    std::vector<int32_t> bad_cands(static_cast<std::size_t>(k_slots * k_top_k), 0x7FFFFFFF);
    for (int s = 0; s < k_slots; ++s) {
        bad_cands[static_cast<std::size_t>(s * k_top_k + 0)] = -1;
        bad_cands[static_cast<std::size_t>(s * k_top_k + 1)] = 0x7FFFFFFF;
        bad_cands[static_cast<std::size_t>(s * k_top_k + 2)] = k_vocab + 1000;
        bad_cands[static_cast<std::size_t>(s * k_top_k + 3)] = 3;
    }
    DeviceArray<int32_t> cand_dev(bad_cands);
    DeviceArray<float> u_dev(std::vector<float>(static_cast<std::size_t>(k_slots * k_top_k), 0.5f));
    DeviceArray<uint16_t> h_dev(
        to_bf16(randn(rng, static_cast<std::size_t>(k_slots) * k_rank, 0.2)));
    DeviceArray<int32_t> draft_toks(k_slots);
    DeviceArray<int32_t> draft_cnt(1);
    DeviceArray<float> draft_conf(k_slots);

    BatchDeviceParams bp_h{};
    bp_h.in.anchor_tokens[0] = -1;
    bp_h.in.temperatures[0] = 0.0f;
    DeviceArray<BatchDeviceParams> bp_dev(std::vector<BatchDeviceParams>{bp_h});

    for (bool use_i8 : {false, true}) {
        weights::Dense pred_w{};
        pred_w.rows = k_vocab;
        pred_w.cols = k_rank;
        pred_w.format = use_i8 ? weights::DenseFormat::int8 : weights::DenseFormat::bf16;
        pred_w.data = use_i8 ? static_cast<const void*>(pred_i8.get())
                             : static_cast<const void*>(pred_bf.get());
        pred_w.scales = use_i8 ? static_cast<const void*>(pred_i8_sc.get()) : nullptr;

        weights::Dense succ_w = pred_w;
        succ_w.data = use_i8 ? static_cast<const void*>(succ_i8.get())
                             : static_cast<const void*>(succ_bf.get());
        succ_w.scales = use_i8 ? static_cast<const void*>(succ_i8_sc.get()) : nullptr;

        dflash2::kernels::selector_walk(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        bad_neg.get(), -1, nullptr, 0.0f, k_slots, k_top_k, k_rank,
                                        0.0f, draft_toks.get(), draft_cnt.get(), draft_conf.get(),
                                        0.0f, ctx.stream.get());
        dflash2::kernels::selector_tree(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        p_dev.get(), k_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        dflash2::kernels::selector_walk(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        bp_dev.get(), 1, k_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        dflash2::kernels::selector_tree_slots(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w,
                                              succ_w, bp_dev.get(), 1, k_slots, k_top_k, k_rank,
                                              0.0f, ctx.stream.get());
        ctx.sync();
    }
    std::printf("PASS dflash2 adversarial -1/0x7FFFFFFF sentinel guards\n");
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    GpuContext ctx;
    if (const char* env = std::getenv("SEPPIA_DFLASH2_BENCH");
        env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0) {
        run_dflash2_bench(ctx);
        return 0;
    }
    return seppia::test::run("dflash2_kernels", [&] {
        test_grouped_conv(ctx);
        test_block_attention(ctx);
        test_topk_candidates(ctx);
        test_gemv_topk(ctx);
        test_gemv_dflash2_shapes(ctx);
        test_selector_walk(ctx);
        test_selector_uva_codebooks(ctx);
        test_dflash2_host_codebooks_load_and_fallback(ctx);
        test_int4_quant_and_gemv(ctx);
        test_q6k_lm_head_topk(ctx);
        test_q4_lm_head_topk_batched(ctx);
        test_int4_gemv_swiglu(ctx);
        test_universal_q4_lm_head_topk(ctx);
        test_compact_q4_vram_reserve_and_tiers(ctx);
        test_boot_graph_warm_budget_and_clean_state(ctx);
        test_selector_tree_meta_evict_and_rope_offset(ctx);
        test_fused_norm_rope_and_conv(ctx);
        test_adversarial_sentinel_guards(ctx);
    });
}
