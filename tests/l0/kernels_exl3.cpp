#include "l0_common.h"

#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "nn/moe.h"
#include "models/qwen4/kernels.h"
#include "seppia/gpu.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace kdense = seppia::kernels::dense;
namespace kmoe = seppia::kernels::moe;
namespace kq4 = seppia::models::qwen4::kernels_q4;

namespace {

inline float decode_mcg_state(uint32_t s) noexcept {
    const uint32_t x = ((s * weights::k_exl3_mcg_mult) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float lo = f16_to_f32(static_cast<uint16_t>(x & 0xFFFFu));
    const float hi = f16_to_f32(static_cast<uint16_t>(x >> 16));
    return f16_to_f32(f32_to_f16(lo + hi));
}

void fwht128_f64(double* x) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

void decode_tile_mcg(const uint32_t* tile, int bits, double out_16x16[16][16]) noexcept {
    const int total_bits = 256 * bits;
    auto get_bit_be = [&](int pos) -> uint32_t {
        const int m = ((pos % total_bits) + total_bits) % total_bits;
        return (tile[m >> 5] >> (31 - (m & 31))) & 1u;
    };
    for (int lane = 0; lane < 32; ++lane) {
        const int r_lo = 2 * (lane & 3);
        const int c0 = lane >> 2;
        for (int j = 0; j < 8; ++j) {
            const int idx = lane * 8 + j;
            const int end = (idx + 1) * bits - 1;
            uint32_t st = 0u;
            for (int b = 0; b < 16; ++b) {
                st = (st << 1) | get_bit_be(end - 15 + b);
            }
            const int r = r_lo + (j & 1) + 8 * ((j >> 1) & 1);
            const int c = c0 + 8 * (j >> 2);
            out_16x16[r][c] = static_cast<double>(decode_mcg_state(st));
        }
    }
}

std::vector<double> reconstruct_dense_ref_f64(const std::vector<uint32_t>& trellis,
                                              const std::vector<uint16_t>& suh,
                                              const std::vector<uint16_t>& svh, int rows, int cols,
                                              int bits) {
    const int kt = cols / 16;
    const int nt = rows / 16;
    const int tw = 8 * bits;
    std::vector<double> w_kn(static_cast<std::size_t>(cols) * rows, 0.0);
    double t16[16][16];
    for (int k = 0; k < kt; ++k) {
        for (int n = 0; n < nt; ++n) {
            const std::size_t off = (static_cast<std::size_t>(k) * nt + n) * tw;
            decode_tile_mcg(trellis.data() + off, bits, t16);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    w_kn[static_cast<std::size_t>(k * 16 + r) * rows + (n * 16 + c)] = t16[r][c];
                }
            }
        }
    }
    for (int r = 0; r < cols; ++r) {
        for (int n0 = 0; n0 < rows; n0 += 128) {
            double* row = w_kn.data() + static_cast<std::size_t>(r) * rows + n0;
            fwht128_f64(row);
            for (int j = 0; j < 128; ++j) row[j] *= static_cast<double>(f16_to_f32(svh[n0 + j]));
        }
    }
    std::vector<double> col_tmp(128);
    std::vector<double> w_nk(static_cast<std::size_t>(rows) * cols, 0.0);
    for (int c = 0; c < rows; ++c) {
        for (int k0 = 0; k0 < cols; k0 += 128) {
            for (int j = 0; j < 128; ++j) {
                col_tmp[j] = w_kn[static_cast<std::size_t>(k0 + j) * rows + c];
            }
            fwht128_f64(col_tmp.data());
            for (int j = 0; j < 128; ++j) {
                w_nk[static_cast<std::size_t>(c) * cols + (k0 + j)] =
                    col_tmp[j] * static_cast<double>(f16_to_f32(suh[k0 + j]));
            }
        }
    }
    return w_nk;
}

std::vector<uint32_t> make_trellis(LockGen& gen, std::size_t n_words) {
    std::vector<uint32_t> out(n_words);
    for (uint32_t& w : out) w = static_cast<uint32_t>(gen.next());
    return out;
}

std::vector<uint16_t> make_had_scales(LockGen& gen, int n, float mag = 0.08f) {
    std::vector<uint16_t> out(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float sign = (gen.next() & 1u) ? 1.0f : -1.0f;
        const float v = sign * mag * (0.6f + 0.8f * std::fabs(gen.unit()));
        out[static_cast<std::size_t>(i)] = f32_to_f16(v);
    }
    return out;
}

void dirty_fill(DeviceArray<uint8_t>& buf, cudaStream_t stream) {
    if (buf.count() > 0) CUDA_CHECK(cudaMemsetAsync(buf.get(), 0xA5, buf.count(), stream));
}

void test_dense_suite(const gpu::Facts& facts, cudaStream_t stream) {
    LockGen gen(0xE13D0001ULL);
    for (int bits : {2, 3, 4, 6, 8}) {
        const int rows = 512;
        const int cols = 512;
        const std::size_t words = static_cast<std::size_t>(cols / 16) * (rows / 16) * (8 * bits);
        const auto h_tr = make_trellis(gen, words);
        const auto h_suh = make_had_scales(gen, cols, 0.25f);
        const auto h_svh = make_had_scales(gen, rows, 0.25f);
        const auto h_bias = make_had_scales(gen, rows, 0.05f);
        const auto w_ref = reconstruct_dense_ref_f64(h_tr, h_suh, h_svh, rows, cols, bits);

        DeviceArray<uint32_t> d_tr(h_tr);
        DeviceArray<uint32_t> d_strip(words);
        DeviceArray<uint16_t> d_suh(h_suh);
        DeviceArray<uint16_t> d_svh(h_svh);
        DeviceArray<uint16_t> d_bias(h_bias);
        kdense::exl3_repack_strips(d_tr.get(), d_strip.get(), rows, cols, bits, stream);

        weights::Dense w_nat{d_tr.get(), d_suh.get(), d_svh.get(), nullptr, rows, cols, 128,
                             weights::DenseFormat::exl3, static_cast<uint8_t>(bits),
                             static_cast<uint8_t>(weights::Exl3Codebook::mcg), 0u};
        weights::Dense w_str = w_nat;
        w_str.data = d_strip.get();
        w_str.exl3_flags = weights::k_exl3_flag_strips;

        DeviceArray<float> d_rec(static_cast<std::size_t>(rows) * cols);
        kdense::exl3_dequant_rows_f32(w_nat, d_rec.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SEPPIA_TEST_CHECK(max_abs(d_rec.download(), w_ref) < 2e-5);

        kdense::exl3_dequant_rows_f32(w_str, d_rec.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SEPPIA_TEST_CHECK(max_abs(d_rec.download(), w_ref) < 2e-5);

        DeviceArray<uint16_t> d_bf16(static_cast<std::size_t>(rows) * cols);
        kdense::exl3_dequant_rows_bf16(w_str, d_bf16.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_bf16 = d_bf16.download();
        for (std::size_t i = 0; i < h_bf16.size(); ++i) {
            SEPPIA_TEST_NEAR(bf16_to_f32(h_bf16[i]), w_ref[i], 2e-3);
        }

        const std::size_t stage_b = kdense::exl3_dequant_fp8_stage_bytes(w_str);
        DeviceArray<uint8_t> d_stage(stage_b);
        DeviceArray<uint8_t> d_fp8(static_cast<std::size_t>(rows) * cols);
        DeviceArray<float> d_sc(rows);
        kdense::exl3_dequant_fp8_rows(w_str, d_fp8.get(), d_sc.get(), d_stage.get(), stage_b, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_sc = d_sc.download();
        for (float s : h_sc) SEPPIA_TEST_CHECK(std::isfinite(s) && s > 0.0f);

        for (int m : {1, 4, 7, 8, 12, 19}) {
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * cols, 1.0f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<float> d_yf(static_cast<std::size_t>(m) * rows);
            const std::size_t ws_b = kdense::exl3_gemv_scratch_bytes(m, w_str, facts.sms);
            SEPPIA_TEST_CHECK(ws_b > 0);
            DeviceArray<uint8_t> d_ws(ws_b);
            dirty_fill(d_ws, stream);
            kdense::exl3_gemv(d_x.get(), m, w_str, d_yf.get(), nullptr, d_ws.get(), ws_b,
                              facts.sms, stream, d_bias.get());
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<double> y_ref(static_cast<std::size_t>(m) * rows, 0.0);
            for (int r = 0; r < m; ++r) {
                for (int n = 0; n < rows; ++n) {
                    double acc = static_cast<double>(f16_to_f32(h_bias[n]));
                    for (int k = 0; k < cols; ++k) {
                        acc += static_cast<double>(h_xf[static_cast<std::size_t>(r) * cols + k]) *
                               w_ref[static_cast<std::size_t>(n) * cols + k];
                    }
                    y_ref[static_cast<std::size_t>(r) * rows + n] = acc;
                }
            }
            SEPPIA_TEST_CHECK(max_abs(d_yf.download(), y_ref) < 2e-2);

            if (m == 1 || m == 4) {
                DeviceArray<uint16_t> d_yb(static_cast<std::size_t>(m) * rows);
                dirty_fill(d_ws, stream);
                kdense::exl3_gemv(d_x.get(), m, w_str, nullptr, d_yb.get(), d_ws.get(), ws_b,
                                  facts.sms, stream, d_bias.get());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto h_yb = d_yb.download();
                for (std::size_t i = 0; i < h_yb.size(); ++i) {
                    SEPPIA_TEST_NEAR(bf16_to_f32(h_yb[i]), y_ref[i], 3e-2);
                }
            }

            if (m == 7) {
                const int top_k = 8;
                const int valid_vocab = rows - 19;
                const std::vector<int32_t> h_smap{3, 1, 0};
                DeviceArray<int32_t> d_smap(h_smap);
                weights::Dense w_map = w_str;
                w_map.strip_map = d_smap.get();
                w_map.map_strips = static_cast<int>(h_smap.size());
                const int nb = kdense::exl3_gemv_topk_blocks(w_map, valid_vocab);
                SEPPIA_TEST_EQ(nb, 3);
                DeviceArray<float> d_sv(static_cast<std::size_t>(m) * nb * top_k);
                DeviceArray<int32_t> d_si(static_cast<std::size_t>(m) * nb * top_k);
                const std::size_t tws_b =
                    kdense::exl3_gemv_scratch_bytes(m, w_map, facts.sms, valid_vocab);
                DeviceArray<uint8_t> d_tws(tws_b);
                dirty_fill(d_tws, stream);
                kdense::exl3_gemv_topk(d_x.get(), m, w_map, valid_vocab, top_k, d_sv.get(),
                                       d_si.get(), d_tws.get(), tws_b, facts.sms, stream,
                                       d_bias.get());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto got_v = d_sv.download();
                const auto got_i = d_si.download();
                for (int r = 0; r < m; ++r) {
                    for (int si = 0; si < nb; ++si) {
                        const int phys_s = h_smap[static_cast<std::size_t>(si)];
                        std::vector<std::pair<double, int32_t>> cand;
                        for (int j = 0; j < 128; ++j) {
                            const int32_t gid = phys_s * 128 + j;
                            if (gid < valid_vocab) {
                                cand.emplace_back(
                                    y_ref[static_cast<std::size_t>(r) * rows + gid], gid);
                            }
                        }
                        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                            return a.first != b.first ? a.first > b.first : a.second < b.second;
                        });
                        const std::size_t base =
                            (static_cast<std::size_t>(r) * nb + si) * top_k;
                        for (int k = 0; k < top_k; ++k) {
                            SEPPIA_TEST_CHECK(got_i[base + k] < valid_vocab);
                            SEPPIA_TEST_NEAR(got_v[base + k], cand[static_cast<std::size_t>(k)].first,
                                             2e-2);
                        }
                    }
                }
            }
        }

        const std::size_t qs_b = static_cast<std::size_t>(rows) * cols;
        const std::size_t ds_b = static_cast<std::size_t>(rows) * (cols / 32);
        DeviceArray<int8_t> d_qs(qs_b);
        DeviceArray<uint16_t> d_ds(ds_b);
        DeviceArray<float> d_f32_st(std::size_t{256} * cols);
        DeviceArray<uint32_t> d_bad(1);
        kdense::exl3_transcode_dense_chunked(w_nat, d_qs.get(), d_ds.get(), d_f32_st.get(),
                                             d_f32_st.bytes(), d_bad.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SEPPIA_TEST_EQ(d_bad.download()[0], uint32_t{0});
        const auto h_qs = d_qs.download();
        const auto h_ds = d_ds.download();
        double worst_q8 = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
                const float d = f16_to_f32(h_ds[idx / 32]);
                const double dq = static_cast<double>(h_qs[idx]) * static_cast<double>(d);
                worst_q8 = std::max(worst_q8, std::fabs(dq - w_ref[idx]));
            }
        }
        SEPPIA_TEST_CHECK(worst_q8 < 5e-3);

        DeviceArray<uint8_t> tiny(16);
        DeviceArray<uint16_t> dx1(cols);
        DeviceArray<float> dy1(rows);
        SEPPIA_TEST_THROWS(kdense::exl3_gemv(dx1.get(), 1, w_str, dy1.get(), nullptr, tiny.get(),
                                             16, facts.sms, stream),
                           std::runtime_error);
    }
}

void test_moe_v2_and_hc_suite(const gpu::Facts& facts, cudaStream_t stream) {
    LockGen gen(0xE13E0002ULL);
    const int experts = 4;
    const int hidden = 256;
    const int inter = 256;
    const int top_k = 2;
    const std::size_t gu_words = static_cast<std::size_t>(hidden / 16) * (inter / 16) * 32;
    const std::size_t dn_words = static_cast<std::size_t>(inter / 16) * (hidden / 16) * 32;

    const auto h_w13_raw = make_trellis(gen, static_cast<std::size_t>(experts) * 2 * gu_words);
    const auto h_w2_raw = make_trellis(gen, static_cast<std::size_t>(experts) * dn_words);
    const auto h_w13_suh = make_had_scales(gen, hidden, 0.20f);
    const auto h_w13_svh = make_had_scales(gen, experts * 2 * inter, 0.20f);
    const auto h_w2_suh = make_had_scales(gen, experts * inter, 0.20f);
    const auto h_w2_svh = make_had_scales(gen, experts * hidden, 0.20f);

    std::vector<std::vector<double>> wg_ref(experts), wu_ref(experts), wd_ref(experts);
    for (int e = 0; e < experts; ++e) {
        auto ei = static_cast<std::size_t>(e);
        std::vector<uint32_t> tg(h_w13_raw.begin() + (2 * ei) * gu_words,
                                 h_w13_raw.begin() + (2 * ei + 1) * gu_words);
        std::vector<uint32_t> tu(h_w13_raw.begin() + (2 * ei + 1) * gu_words,
                                 h_w13_raw.begin() + (2 * ei + 2) * gu_words);
        std::vector<uint32_t> td(h_w2_raw.begin() + ei * dn_words,
                                 h_w2_raw.begin() + (ei + 1) * dn_words);
        std::vector<uint16_t> sg(h_w13_svh.begin() + (2 * ei) * inter,
                                 h_w13_svh.begin() + (2 * ei + 1) * inter);
        std::vector<uint16_t> su(h_w13_svh.begin() + (2 * ei + 1) * inter,
                                 h_w13_svh.begin() + (2 * ei + 2) * inter);
        std::vector<uint16_t> sd_i(h_w2_suh.begin() + ei * inter,
                                   h_w2_suh.begin() + (ei + 1) * inter);
        std::vector<uint16_t> sd_o(h_w2_svh.begin() + ei * hidden,
                                   h_w2_svh.begin() + (ei + 1) * hidden);
        wg_ref[ei] = reconstruct_dense_ref_f64(tg, h_w13_suh, sg, inter, hidden, 4);
        wu_ref[ei] = reconstruct_dense_ref_f64(tu, h_w13_suh, su, inter, hidden, 4);
        wd_ref[ei] = reconstruct_dense_ref_f64(td, sd_i, sd_o, hidden, inter, 4);
    }

    DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
    DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
    kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts * 2, inter, hidden, 4,
                                       stream);
    kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, 4,
                                       stream);
    DeviceArray<uint16_t> d_w13_suh(h_w13_suh), d_w13_svh(h_w13_svh);
    DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w13_scale = d_w13_suh.get();
    ex.w13_svh = d_w13_svh.get();
    ex.w2 = d_w2.get();
    ex.w2_scale = d_w2_suh.get();
    ex.w2_svh = d_w2_svh.get();
    ex.w13_format = weights::ExpertFormat::exl3;
    ex.w2_format = weights::ExpertFormat::exl3;
    ex.gate_up = weights::GateUpLayout::split;
    ex.exl3_w13_bits = 4;
    ex.exl3_w2_bits = 4;
    ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    ex.exl3_flags = weights::k_exl3_flag_shared_w13_suh | weights::k_exl3_flag_moe_strips;

    gpu::Paths paths{};
    for (bool softcap : {false, true}) {
        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = softcap;

        for (int m : {1, 3, 8, 12}) {
            const int p_count = m * top_k;
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.8f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            std::vector<int32_t> h_idx(static_cast<std::size_t>(p_count));
            std::vector<float> h_wts(static_cast<std::size_t>(p_count));
            for (int p = 0; p < p_count; ++p) {
                h_idx[static_cast<std::size_t>(p)] = (p == p_count - 1 && m > 1)
                                                         ? -1
                                                         : static_cast<int32_t>((p * 3) % experts);
                h_wts[static_cast<std::size_t>(p)] = 0.25f + 0.5f * ((p % 2) == 0 ? 1.0f : 0.0f);
            }
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<int32_t> d_idx(h_idx);
            DeviceArray<float> d_wts(h_wts);
            const std::size_t ws_b = kmoe::exl3_v2_scratch_bytes(m, shape);
            DeviceArray<uint8_t> d_ws(ws_b);
            dirty_fill(d_ws, stream);
            const float* d_slots = kmoe::exl3_up_down_slots(
                d_x.get(), m, d_idx.get(), d_wts.get(), ex, d_ws.get(), ws_b,
                nn::moe_policy(facts, paths), stream, shape);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_slots(static_cast<std::size_t>(p_count) * hidden);
            CUDA_CHECK(cudaMemcpy(h_slots.data(), d_slots, h_slots.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            std::vector<double> tok_ref(static_cast<std::size_t>(m) * hidden, 0.0);
            for (int t = 0; t < m; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    const int p = t * top_k + k;
                    const int e = h_idx[static_cast<std::size_t>(p)];
                    if (e < 0 || e >= experts) continue;
                    std::vector<double> act(inter);
                    for (int i = 0; i < inter; ++i) {
                        double g = 0.0, u = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            const double xv =
                                static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                            g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                            u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                        }
                        const double av =
                            softcap ? ((30.0 * std::tanh(g / 30.0)) / (1.0 + std::exp(-g))) *
                                          (30.0 * std::tanh(u / 30.0))
                                    : silu_f64(g) * u;
                        act[static_cast<std::size_t>(i)] =
                            static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                    }
                    const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(p)]);
                    for (int h = 0; h < hidden; ++h) {
                        double acc = 0.0;
                        for (int i = 0; i < inter; ++i) {
                            acc += act[static_cast<std::size_t>(i)] *
                                   wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                        }
                        const double want = acc * wt;
                        SEPPIA_TEST_NEAR(h_slots[static_cast<std::size_t>(p) * hidden + h], want,
                                         2e-2);
                        tok_ref[static_cast<std::size_t>(t) * hidden + h] += want;
                    }
                }
            }

            if (m == 3 && !softcap) {
                const int hc_count = 2;
                DeviceArray<__nv_bfloat16> d_hc(static_cast<std::size_t>(m) * hc_count * hidden);
                std::vector<float> h_inj(static_cast<std::size_t>(m) * hc_count, 1.0f);
                DeviceArray<float> d_inj(h_inj);
                kq4::hc_post_combine_moe_slots(d_hc.get(), d_slots, d_idx.get(), top_k, experts,
                                               nullptr, nullptr, d_inj.get(), nullptr, nullptr, m,
                                               hidden, hc_count, 1e-6f, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto got_hc = d_hc.download();
                for (int t = 0; t < m; ++t) {
                    for (int h = 0; h < hidden; ++h) {
                        const float v = __bfloat162float(
                            got_hc[static_cast<std::size_t>(t * hc_count) * hidden + h]);
                        SEPPIA_TEST_NEAR(v, tok_ref[static_cast<std::size_t>(t) * hidden + h], 3e-2);
                    }
                }
            }
        }

        const int tokens = 70;
        const int p_count = tokens * top_k;
        const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 0.7f);
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<kmoe::TileDesc> h_tiles;
        std::vector<int32_t> h_ptok, h_pdst;
        std::vector<int32_t> h_assign(static_cast<std::size_t>(p_count));
        for (int p = 0; p < p_count; ++p) h_assign[static_cast<std::size_t>(p)] = (p * 5) % experts;
        for (int e = 0; e < experts; ++e) {
            const int begin = static_cast<int>(h_ptok.size());
            for (int p = 0; p < p_count; ++p) {
                if (h_assign[static_cast<std::size_t>(p)] == e) {
                    h_ptok.push_back(p / top_k);
                    h_pdst.push_back(p);
                }
            }
            const int cnt = static_cast<int>(h_ptok.size()) - begin;
            if (cnt > 0) h_tiles.push_back(kmoe::TileDesc{e, begin, cnt});
        }
        const int32_t n_tiles = static_cast<int32_t>(h_tiles.size());
        DeviceArray<int32_t> d_tn(std::span<const int32_t>(&n_tiles, 1));
        DeviceArray<kmoe::TileDesc> d_tiles(h_tiles);
        DeviceArray<int32_t> d_ptok(h_ptok), d_pdst(h_pdst);
        kmoe::RouteWork rw{};
        rw.tiles = d_tiles.get();
        rw.tiles_n = d_tn.get();
        rw.pair_token = d_ptok.get();
        rw.pair_dst = d_pdst.get();
        rw.tile_rows = 64;
        rw.shape = shape;

        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<uint16_t> d_xh(static_cast<std::size_t>(tokens) * hidden);
        DeviceArray<uint16_t> d_axh(static_cast<std::size_t>(p_count) * inter);
        DeviceArray<uint16_t> d_down(static_cast<std::size_t>(p_count) * hidden);
        kmoe::exl3_prefill_rot_x(d_x.get(), tokens, ex.w13_scale, d_xh.get(), hidden, stream);
        kmoe::exl3_wgemm_gate_up_v2(ex, d_xh.get(), tokens, rw, d_axh.get(), stream);
        kmoe::exl3_wgemm_down_v2(ex, d_axh.get(), tokens, rw, d_down.get(), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto h_down = d_down.download();

        for (int p = 0; p < p_count; p += 7) {
            const int t = p / top_k;
            const int e = h_assign[static_cast<std::size_t>(p)];
            std::vector<double> act(inter);
            for (int i = 0; i < inter; ++i) {
                double g = 0.0, u = 0.0;
                for (int h = 0; h < hidden; ++h) {
                    const double xv =
                        static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                    g += xv * wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                    u += xv * wu_ref[e][static_cast<std::size_t>(i) * hidden + h];
                }
                const double av = softcap ? ((30.0 * std::tanh(g / 30.0)) / (1.0 + std::exp(-g))) *
                                                (30.0 * std::tanh(u / 30.0))
                                          : silu_f64(g) * u;
                act[static_cast<std::size_t>(i)] =
                    static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
            }
            for (int h = 0; h < hidden; ++h) {
                double acc = 0.0;
                for (int i = 0; i < inter; ++i) {
                    acc += act[static_cast<std::size_t>(i)] *
                           wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                }
                SEPPIA_TEST_NEAR(bf16_to_f32(h_down[static_cast<std::size_t>(p) * hidden + h]), acc,
                                 3e-2);
            }
        }
    }
}

void test_moe_v2_multibit_512e_nongated(const gpu::Facts& facts, cudaStream_t stream) {
    LockGen gen(0xE13E5120ULL);
    const int experts = 512;
    const int hidden = 256;
    const int inter = 256;
    const int top_k = 10;
    const int active_ids[5] = {0, 255, 256, 384, 511};
    const std::pair<int, int> bit_pairs[] = {{2, 3}, {3, 4}};
    gpu::Paths paths{};

    for (const auto [b13, b2] : bit_pairs) {
        const std::size_t gu_words =
            static_cast<std::size_t>(hidden / 16) * (inter / 16) * (8 * b13);
        const std::size_t dn_words =
            static_cast<std::size_t>(inter / 16) * (hidden / 16) * (8 * b2);

        std::vector<uint32_t> h_w13_raw(static_cast<std::size_t>(experts) * gu_words, 0u);
        std::vector<uint32_t> h_w2_raw(static_cast<std::size_t>(experts) * dn_words, 0u);
        const auto h_w13_suh = make_had_scales(gen, hidden, 0.20f);
        std::vector<uint16_t> h_w13_svh(static_cast<std::size_t>(experts) * inter, f32_to_f16(0.1f));
        std::vector<uint16_t> h_w2_suh(static_cast<std::size_t>(experts) * inter, f32_to_f16(0.1f));
        std::vector<uint16_t> h_w2_svh(static_cast<std::size_t>(experts) * hidden, f32_to_f16(0.1f));

        std::vector<std::vector<double>> wg_ref(experts), wd_ref(experts);
        for (int e : active_ids) {
            const auto ei = static_cast<std::size_t>(e);
            const auto tg = make_trellis(gen, gu_words);
            const auto td = make_trellis(gen, dn_words);
            const auto sg = make_had_scales(gen, inter, 0.20f);
            const auto sdi = make_had_scales(gen, inter, 0.20f);
            const auto sdo = make_had_scales(gen, hidden, 0.20f);
            std::copy(tg.begin(), tg.end(), h_w13_raw.begin() + ei * gu_words);
            std::copy(td.begin(), td.end(), h_w2_raw.begin() + ei * dn_words);
            std::copy(sg.begin(), sg.end(), h_w13_svh.begin() + ei * inter);
            std::copy(sdi.begin(), sdi.end(), h_w2_suh.begin() + ei * inter);
            std::copy(sdo.begin(), sdo.end(), h_w2_svh.begin() + ei * hidden);
            wg_ref[ei] = reconstruct_dense_ref_f64(tg, h_w13_suh, sg, inter, hidden, b13);
            wd_ref[ei] = reconstruct_dense_ref_f64(td, sdi, sdo, hidden, inter, b2);
        }

        DeviceArray<uint32_t> d_w13_raw(h_w13_raw), d_w13(h_w13_raw.size());
        DeviceArray<uint32_t> d_w2_raw(h_w2_raw), d_w2(h_w2_raw.size());
        kdense::exl3_repack_strips_batched(d_w13_raw.get(), d_w13.get(), experts, inter, hidden,
                                           b13, stream);
        kdense::exl3_repack_strips_batched(d_w2_raw.get(), d_w2.get(), experts, hidden, inter, b2,
                                           stream);
        DeviceArray<uint16_t> d_w13_suh(h_w13_suh), d_w13_svh(h_w13_svh);
        DeviceArray<uint16_t> d_w2_suh(h_w2_suh), d_w2_svh(h_w2_svh);

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w13_scale = d_w13_suh.get();
        ex.w13_svh = d_w13_svh.get();
        ex.w2 = d_w2.get();
        ex.w2_scale = d_w2_suh.get();
        ex.w2_svh = d_w2_svh.get();
        ex.w13_format = weights::ExpertFormat::exl3;
        ex.w2_format = weights::ExpertFormat::exl3;
        ex.gate_up = weights::GateUpLayout::nongated;
        ex.exl3_w13_bits = static_cast<uint8_t>(b13);
        ex.exl3_w2_bits = static_cast<uint8_t>(b2);
        ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
        ex.exl3_flags = weights::k_exl3_flag_shared_w13_suh | weights::k_exl3_flag_moe_strips;

        kmoe::Shape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.act = kmoe::MoeAct::squared_relu_tanh;
        shape.act_clamp = 16.0f;

        SEPPIA_TEST_CHECK(kmoe::exl3_supports_v2(ex, 1, shape));
        SEPPIA_TEST_CHECK(kmoe::exl3_supports_v2(ex, 4, shape));

        nn::MoE moe_layer{};
        moe_layer.shape = shape;
        moe_layer.experts = ex;
        moe_layer.facts = &facts;
        moe_layer.paths = &paths;

        for (int m : {1, 4}) {
            const int p_count = m * top_k;
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.8f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            std::vector<int32_t> h_idx(static_cast<std::size_t>(p_count));
            std::vector<float> h_wts(static_cast<std::size_t>(p_count), 0.1f);
            for (int p = 0; p < p_count; ++p) {
                h_idx[static_cast<std::size_t>(p)] = active_ids[p % 5];
            }
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<int32_t> d_idx(h_idx);
            DeviceArray<float> d_wts(h_wts);
            DeviceArray<float> d_out(static_cast<std::size_t>(m) * hidden);

            nn::Ctx meas_ctx = nn::Ctx::measure();
            moe_layer.decode(
                meas_ctx,
                nn::Tensor<const __nv_bfloat16>{
                    reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, hidden},
                d_idx.get(), d_wts.get(), nullptr, nullptr, d_out.get(), nullptr, nullptr, {});
            SEPPIA_TEST_CHECK(meas_ctx.peak_bytes >= kmoe::exl3_v2_scratch_bytes(m, shape));
            DeviceArray<uint8_t> d_ws(meas_ctx.peak_bytes);
            dirty_fill(d_ws, stream);
            nn::Ctx run_ctx = nn::Ctx::over(d_ws.get(), d_ws.bytes(), stream);
            moe_layer.decode(
                run_ctx,
                nn::Tensor<const __nv_bfloat16>{
                    reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, hidden},
                d_idx.get(), d_wts.get(), nullptr, nullptr, d_out.get(), nullptr, nullptr, {});
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto got_out = d_out.download();

            for (int t = 0; t < m; ++t) {
                std::vector<double> tok_ref(hidden, 0.0);
                for (int k = 0; k < top_k; ++k) {
                    const int p = t * top_k + k;
                    const int e = h_idx[static_cast<std::size_t>(p)];
                    std::vector<double> act(inter);
                    for (int i = 0; i < inter; ++i) {
                        double g = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            g += static_cast<double>(
                                     h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                                 wg_ref[e][static_cast<std::size_t>(i) * hidden + h];
                        }
                        const double t_c = 16.0 * std::tanh(g / 16.0);
                        const double r_c = t_c > 0.0 ? t_c : 0.0;
                        const double av = r_c * r_c;
                        act[i] = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(av))));
                    }
                    const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(p)]);
                    for (int h = 0; h < hidden; ++h) {
                        double acc = 0.0;
                        for (int i = 0; i < inter; ++i) {
                            acc += act[i] * wd_ref[e][static_cast<std::size_t>(h) * inter + i];
                        }
                        tok_ref[h] += acc * wt;
                    }
                }
                for (int h = 0; h < hidden; ++h) {
                    SEPPIA_TEST_NEAR(got_out[static_cast<std::size_t>(t) * hidden + h], tok_ref[h],
                                     3e-2);
                }
            }
        }
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_exl3", [] {
        GpuContext ctx;
        test_dense_suite(ctx.facts, ctx.stream.get());
        test_moe_v2_and_hc_suite(ctx.facts, ctx.stream.get());
        test_moe_v2_multibit_512e_nongated(ctx.facts, ctx.stream.get());
    });
}
