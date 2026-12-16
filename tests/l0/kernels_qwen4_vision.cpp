#include "l0_common.h"

#include "core/convert.h"
#include "core/memory.h"
#include "kernels/common/slot_input.h"
#include "models/common/nvfp4_reorder.h"
#include "models/qwen4/kernels/vision/vision.h"
#include "models/qwen4/kernels.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/vision.h"
#include <cstdlib>

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace vk = seppia::models::qwen4::vk;
namespace q4k = seppia::models::qwen4::kernels_q4;

namespace {

void patch_position(int p, int cols, int& row, int& col) noexcept {
    const int tile = p / 4;
    const int in = p % 4;
    row = (tile / cols) * 2 + in / 2;
    col = (tile % cols) * 2 + in % 2;
}

bool test_patchify(const GpuContext& ctx, Rng& rng, int height, int width) {
    const int rows = (height + vk::k_tile_px - 1) / vk::k_tile_px;
    const int cols = (width + vk::k_tile_px - 1) / vk::k_tile_px;
    const int patches = 4 * rows * cols;
    const int out_rows = ((patches + 63) / 64) * 64;
    std::vector<uint8_t> rgb(static_cast<std::size_t>(height) * width * 3);
    for (uint8_t& v : rgb) v = static_cast<uint8_t>(rng.next() & 0xFFu);

    DeviceArray<uint8_t> d_rgb(rgb);
    DeviceArray<uint16_t> d_out(
        std::vector<uint16_t>(static_cast<std::size_t>(out_rows) * vk::k_patch_dim, 0xFFFFu));
    vk::patchify(d_rgb.get(), height, width, rows, cols, d_out.get(), out_rows, ctx.stream.get());
    ctx.sync();

    const auto got = d_out.download();
    const int dst_h = rows * vk::k_tile_px;
    const int dst_w = cols * vk::k_tile_px;
    double max_err = 0.0;
    std::size_t wrong_pad = 0;
    for (int p = 0; p < out_rows; ++p) {
        int row = 0;
        int col = 0;
        if (p < patches) patch_position(p, cols, row, col);
        for (int e = 0; e < vk::k_patch_dim; ++e) {
            const uint16_t g = got[static_cast<std::size_t>(p) * vk::k_patch_dim + e];
            if (p >= patches) {
                if (g != 0) ++wrong_pad;
                continue;
            }
            const int c = e >> 8;
            const int rem = e & 255;
            const int py = rem >> 4;
            const int px = rem & 15;
            const int y = row * vk::k_patch_px + py;
            const int x = col * vk::k_patch_px + px;
            double v = 0.0;
            if (height == dst_h && width == dst_w) {
                v = static_cast<double>(rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c]);
            } else {
                const double sy = (y + 0.5) * height / dst_h - 0.5;
                const double sx = (x + 0.5) * width / dst_w - 0.5;
                const double ly = std::floor(sy);
                const double lx = std::floor(sx);
                const double wy = sy - ly;
                const double wx = sx - lx;
                const int y0 = std::clamp(static_cast<int>(ly), 0, height - 1);
                const int y1 = std::clamp(static_cast<int>(ly) + 1, 0, height - 1);
                const int x0 = std::clamp(static_cast<int>(lx), 0, width - 1);
                const int x1 = std::clamp(static_cast<int>(lx) + 1, 0, width - 1);
                const double p00 = rgb[(static_cast<std::size_t>(y0) * width + x0) * 3 + c];
                const double p01 = rgb[(static_cast<std::size_t>(y0) * width + x1) * 3 + c];
                const double p10 = rgb[(static_cast<std::size_t>(y1) * width + x0) * 3 + c];
                const double p11 = rgb[(static_cast<std::size_t>(y1) * width + x1) * 3 + c];
                const double top = p00 + (p01 - p00) * wx;
                const double bot = p10 + (p11 - p10) * wx;
                v = top + (bot - top) * wy;
            }
            const double ref = (v - 127.5) / 127.5;
            max_err = std::max(max_err, std::fabs(static_cast<double>(bf16_to_f32(g)) - ref));
        }
    }
    const bool ok = wrong_pad == 0 && max_err < 1.2e-2;
    std::printf("%s patchify %dx%d: max_err=%.5f wrong_pad=%zu\n", ok ? "PASS" : "FAIL", width,
                height, max_err, wrong_pad);
    return ok;
}

bool test_embed_assemble(const GpuContext& ctx, Rng& rng, int rows, int cols) {
    const int patches = 4 * rows * cols;
    const int out_rows = ((patches + 63) / 64) * 64;
    const auto x = randn(rng, static_cast<std::size_t>(patches) * vk::k_hidden, 1.0);
    const auto pb = randn(rng, vk::k_hidden, 0.25);
    const auto table =
        randn(rng, static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * vk::k_hidden, 0.5);

    DeviceArray<float> d_x(x), d_pb(pb), d_table(table),
        d_h(std::vector<float>(static_cast<std::size_t>(out_rows) * vk::k_hidden, 7.0f));
    vk::embed_assemble(d_x.get(), d_pb.get(), d_table.get(), rows, cols, d_h.get(), out_rows,
                       ctx.stream.get());
    ctx.sync();

    const auto got = d_h.download();
    std::vector<double> ref(got.size(), 0.0);
    auto taps = [](int idx, int size, int& t0, int& t1, double& w1) {
        if (size <= 1) {
            t0 = 0;
            t1 = 0;
            w1 = 0.0;
            return;
        }
        const double src = static_cast<double>(idx) * (vk::k_pos_grid - 1) / (size - 1);
        const double lo = std::floor(src);
        w1 = src - lo;
        t0 = std::clamp(static_cast<int>(lo), 0, vk::k_pos_grid - 1);
        t1 = std::clamp(static_cast<int>(lo) + 1, 0, vk::k_pos_grid - 1);
    };
    for (int p = 0; p < patches; ++p) {
        int row = 0;
        int col = 0;
        int r0 = 0;
        int r1 = 0;
        int c0 = 0;
        int c1 = 0;
        double wr = 0.0;
        double wc = 0.0;
        patch_position(p, cols, row, col);
        taps(row, rows * 2, r0, r1, wr);
        taps(col, cols * 2, c0, c1, wc);
        const double w00 = (1.0 - wr) * (1.0 - wc);
        const double w01 = (1.0 - wr) * wc;
        const double w10 = wr * (1.0 - wc);
        const double w11 = wr * wc;
        for (int c = 0; c < vk::k_hidden; ++c) {
            const double pos =
                w00 * table[static_cast<std::size_t>(r0 * vk::k_pos_grid + c0) * vk::k_hidden + c] +
                w01 * table[static_cast<std::size_t>(r0 * vk::k_pos_grid + c1) * vk::k_hidden + c] +
                w10 * table[static_cast<std::size_t>(r1 * vk::k_pos_grid + c0) * vk::k_hidden + c] +
                w11 * table[static_cast<std::size_t>(r1 * vk::k_pos_grid + c1) * vk::k_hidden + c];
            ref[static_cast<std::size_t>(p) * vk::k_hidden + c] =
                x[static_cast<std::size_t>(p) * vk::k_hidden + c] + pb[c] + pos;
        }
    }
    double max_err = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    const bool ok = max_err < 1e-5;
    std::printf("%s embed_assemble %dx%d: max_err=%.2e\n", ok ? "PASS" : "FAIL", rows, cols,
                max_err);
    return ok;
}

bool test_layernorm(const GpuContext& ctx, Rng& rng) {
    const int n = 19;
    const auto x = randn(rng, static_cast<std::size_t>(n) * vk::k_hidden, 1.5);
    const auto w = randn(rng, vk::k_hidden, 0.5);
    const auto b = randn(rng, vk::k_hidden, 0.25);

    DeviceArray<float> d_x(x), d_w(w), d_b(b), d_out(std::vector<float>(x.size(), 0.0f));
    vk::layernorm(d_x.get(), d_w.get(), d_b.get(), n, d_out.get(), true, ctx.stream.get());
    ctx.sync();
    const auto got = d_out.download();

    double max_err = 0.0;
    for (int r = 0; r < n; ++r) {
        double mean = 0.0;
        for (int c = 0; c < vk::k_hidden; ++c) mean += x[static_cast<std::size_t>(r) * vk::k_hidden + c];
        mean /= vk::k_hidden;
        double var = 0.0;
        for (int c = 0; c < vk::k_hidden; ++c) {
            const double d = x[static_cast<std::size_t>(r) * vk::k_hidden + c] - mean;
            var += d * d;
        }
        var /= vk::k_hidden;
        const double inv = 1.0 / std::sqrt(var + vk::k_ln_eps);
        for (int c = 0; c < vk::k_hidden; ++c) {
            const double ref =
                (x[static_cast<std::size_t>(r) * vk::k_hidden + c] - mean) * inv * w[c] + b[c];
            max_err = std::max(
                max_err,
                std::fabs(static_cast<double>(got[static_cast<std::size_t>(r) * vk::k_hidden + c]) -
                          ref));
        }
    }
    const bool ok = max_err < 5e-6;
    std::printf("%s layernorm: max_err=%.2e\n", ok ? "PASS" : "FAIL", max_err);
    return ok;
}

bool test_dequant_int4(const GpuContext& ctx, Rng& rng) {
    const int rows = 32;
    const int cols = 256;
    const int gpr = cols / vk::k_int4_group;
    std::vector<uint8_t> packed(static_cast<std::size_t>(rows) * (cols / 2));
    std::vector<float> gscales(static_cast<std::size_t>(rows) * gpr);
    std::vector<float> rscales(rows);
    std::vector<float> inv_rscales(rows);
    std::vector<double> ref(static_cast<std::size_t>(rows) * cols);

    auto* sm_out = reinterpret_cast<uint32_t*>(gscales.data());
    for (int r = 0; r < rows; ++r) {
        float row_amax = 0.0f;
        for (int g = 0; g < gpr; ++g) {
            const uint16_t s16 = f32_to_f16(0.01f + 0.04f * static_cast<float>(rng.next() & 255u) / 255.0f);
            const uint16_t m16 = f32_to_f16(-0.3f + 0.2f * static_cast<float>(rng.next() & 255u) / 255.0f);
            sm_out[static_cast<std::size_t>(r) * gpr + g] =
                static_cast<uint32_t>(s16) | (static_cast<uint32_t>(m16) << 16);
            const float sd = f16_to_f32(s16);
            const float md = f16_to_f32(m16);
            row_amax = std::max(row_amax, std::max(std::fabs(md), std::fabs(md + 15.0f * sd)));
            for (int c = 0; c < vk::k_int4_group; c += 2) {
                const int q0 = static_cast<int>(rng.next() & 15u);
                const int q1 = static_cast<int>(rng.next() & 15u);
                packed[static_cast<std::size_t>(r) * (cols / 2) + g * (vk::k_int4_group / 2) +
                       c / 2] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                ref[static_cast<std::size_t>(r) * cols + g * vk::k_int4_group + c] =
                    static_cast<double>(q0) * sd + md;
                ref[static_cast<std::size_t>(r) * cols + g * vk::k_int4_group + c + 1] =
                    static_cast<double>(q1) * sd + md;
            }
        }
        rscales[r] = row_amax / 448.0f;
        inv_rscales[r] = 448.0f / row_amax;
    }

    DeviceArray<uint8_t> d_q4(packed);
    DeviceArray<float> d_gs(gscales), d_irs(inv_rscales);
    DeviceArray<uint16_t> d_bf16(std::vector<uint16_t>(ref.size(), 0));
    vk::dequant_weights(d_q4.get(), d_gs.get(), rows, cols, gpu::VisionFormat::int4, d_bf16.get(),
                        ctx.stream.get());
    ctx.sync();
    const auto got_bf16 = d_bf16.download();
    double max_err_bf16 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_err_bf16 = std::max(max_err_bf16, std::fabs(bf16_to_f32(got_bf16[i]) - ref[i]));
    }
    const bool ok = max_err_bf16 < 5e-3;
    std::printf("%s dequant_int4->bf16: max_err=%.2e\n", ok ? "PASS" : "FAIL", max_err_bf16);
    return ok;
}

bool test_qkv_and_attention(const GpuContext& ctx, Rng& rng, int rows, int cols) {
    const int seq_valid = 4 * rows * cols;
    const int seq_padded = ((seq_valid + 63) / 64) * 64;
    const auto qkv = randn(rng, static_cast<std::size_t>(seq_padded) * 3 * vk::k_hidden, 0.5);
    const auto bias = randn(rng, 3 * vk::k_hidden, 0.2);
    std::vector<float> inv_freq(vk::k_rope_freqs);
    for (int i = 0; i < vk::k_rope_freqs; ++i) {
        inv_freq[i] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(vk::k_rope_theta),
                           static_cast<double>(2 * i) / static_cast<double>(vk::k_head_dim / 2)));
    }

    DeviceArray<float> d_qkv(qkv), d_bias(bias), d_inv(inv_freq);
    const std::size_t qkv_elems =
        static_cast<std::size_t>(vk::k_heads) * seq_padded * vk::k_head_dim_pad;
    DeviceArray<uint16_t> d_q(std::vector<uint16_t>(qkv_elems, 0xFFFFu));
    DeviceArray<uint16_t> d_k(std::vector<uint16_t>(qkv_elems, 0xFFFFu));
    DeviceArray<uint16_t> d_v(std::vector<uint16_t>(qkv_elems, 0xFFFFu));
    DeviceArray<uint16_t> d_out(
        std::vector<uint16_t>(static_cast<std::size_t>(seq_padded) * vk::k_hidden, 0xFFFFu));

    vk::qkv_post(d_qkv.get(), d_bias.get(), nullptr, nullptr, d_inv.get(), rows, cols, 0,
                 seq_padded, seq_padded, d_q.get(), d_k.get(), d_v.get(), ctx.stream.get());
    vk::flash_attention(d_q.get(), d_k.get(), d_v.get(), seq_valid, seq_padded, d_out.get(),
                        ctx.stream.get());
    ctx.sync();

    const auto got_q = d_q.download();
    const auto got_k = d_k.download();
    const auto got_v = d_v.download();
    const auto got_out = d_out.download();

    const int half_d = vk::k_head_dim / 2;
    std::vector<double> ref_q(qkv_elems, 0.0), ref_k(qkv_elems, 0.0), ref_v(qkv_elems, 0.0);
    for (int t = 0; t < seq_valid; ++t) {
        int r = 0;
        int c = 0;
        patch_position(t, cols, r, c);
        for (int h = 0; h < vk::k_heads; ++h) {
            for (int j = 0; j < half_d; ++j) {
                const double angle =
                    (j < vk::k_rope_freqs ? static_cast<double>(r) : static_cast<double>(c)) *
                    inv_freq[j < vk::k_rope_freqs ? j : (j - vk::k_rope_freqs)];
                const double cs = std::cos(angle);
                const double sn = std::sin(angle);
                const int c0 = h * vk::k_head_dim + j;
                const int c1 = c0 + half_d;
                const std::size_t src = static_cast<std::size_t>(t) * 3 * vk::k_hidden;
                const double qa = qkv[src + c0] + bias[c0];
                const double qb = qkv[src + c1] + bias[c1];
                const double ka = qkv[src + vk::k_hidden + c0] + bias[vk::k_hidden + c0];
                const double kb = qkv[src + vk::k_hidden + c1] + bias[vk::k_hidden + c1];
                const double va = qkv[src + 2 * vk::k_hidden + c0] + bias[2 * vk::k_hidden + c0];
                const double vb = qkv[src + 2 * vk::k_hidden + c1] + bias[2 * vk::k_hidden + c1];
                const std::size_t dst =
                    (static_cast<std::size_t>(h) * seq_padded + t) * vk::k_head_dim_pad;
                ref_q[dst + j] = qa * cs - qb * sn;
                ref_q[dst + j + half_d] = qa * sn + qb * cs;
                ref_k[dst + j] = ka * cs - kb * sn;
                ref_k[dst + j + half_d] = ka * sn + kb * cs;
                ref_v[dst + j] = va;
                ref_v[dst + j + half_d] = vb;
            }
        }
    }

    double q_err = 0.0;
    for (std::size_t i = 0; i < qkv_elems; ++i) {
        q_err = std::max(q_err, std::fabs(bf16_to_f32(got_q[i]) - ref_q[i]));
    }

    const double scale = 1.0 / std::sqrt(static_cast<double>(vk::k_head_dim));
    double fa_max_err = 0.0;
    for (int h = 0; h < vk::k_heads; ++h) {
        for (int qi = 0; qi < seq_valid; ++qi) {
            std::vector<double> scores(seq_valid);
            double mx = -1e30;
            for (int ki = 0; ki < seq_valid; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < vk::k_head_dim; ++d) {
                    const std::size_t qo =
                        (static_cast<std::size_t>(h) * seq_padded + qi) * vk::k_head_dim_pad + d;
                    const std::size_t ko =
                        (static_cast<std::size_t>(h) * seq_padded + ki) * vk::k_head_dim_pad + d;
                    dot += static_cast<double>(bf16_to_f32(got_q[qo])) *
                           static_cast<double>(bf16_to_f32(got_k[ko]));
                }
                scores[ki] = dot * scale;
                mx = std::max(mx, scores[ki]);
            }
            double sum = 0.0;
            for (int ki = 0; ki < seq_valid; ++ki) {
                scores[ki] = std::exp(scores[ki] - mx);
                sum += scores[ki];
            }
            for (int d = 0; d < vk::k_head_dim; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < seq_valid; ++ki) {
                    const std::size_t vo =
                        (static_cast<std::size_t>(h) * seq_padded + ki) * vk::k_head_dim_pad + d;
                    acc += (scores[ki] / sum) * static_cast<double>(bf16_to_f32(got_v[vo]));
                }
                const float g = bf16_to_f32(
                    got_out[static_cast<std::size_t>(qi) * vk::k_hidden + h * vk::k_head_dim + d]);
                fa_max_err = std::max(fa_max_err, std::fabs(static_cast<double>(g) - acc));
            }
        }
    }
    const bool ok = q_err < 1.5e-2 && fa_max_err < 1.5e-2;
    std::printf("%s qkv+flash_attn seq=%d (pad=%d): q_err=%.4f fa_err=%.4f\n",
                ok ? "PASS" : "FAIL", seq_valid, seq_padded, q_err, fa_max_err);
    return ok;
}

bool test_w4a8_mlp_parity(const GpuContext& ctx, Rng& rng) {
    const int seq = 64;
    const auto h_init = randn(rng, static_cast<std::size_t>(seq) * vk::k_hidden, 0.8);
    const auto ln_w = randn(rng, vk::k_hidden, 0.3);
    const auto ln_b = randn(rng, vk::k_hidden, 0.1);
    const auto fc_f = randn(rng, static_cast<std::size_t>(vk::k_mlp_dim_pad) * vk::k_hidden, 0.05);
    const auto bfc = randn(rng, vk::k_mlp_dim_pad, 0.05);
    const auto proj_f = randn(rng, static_cast<std::size_t>(vk::k_hidden) * vk::k_mlp_dim_pad, 0.05);
    const auto bproj = randn(rng, vk::k_hidden, 0.05);

    auto quant_int4 = [](const std::vector<float>& mat, int rows, int cols,
                         std::vector<uint8_t>& out_q4, std::vector<float>& out_gs,
                         std::vector<float>& out_rs, std::vector<float>& out_irs) {
        const int gpr = cols / vk::k_int4_group;
        out_q4.resize(static_cast<std::size_t>(rows) * (cols / 2));
        out_gs.resize(static_cast<std::size_t>(rows) * gpr);
        out_rs.resize(rows);
        out_irs.resize(rows);
        auto* sm_out = reinterpret_cast<uint32_t*>(out_gs.data());
        for (int r = 0; r < rows; ++r) {
            float row_amax = 0.0f;
            for (int g = 0; g < gpr; ++g) {
                const float* gx = mat.data() + static_cast<std::size_t>(r) * cols + g * vk::k_int4_group;
                float lo = gx[0], hi = gx[0];
                for (int c = 1; c < vk::k_int4_group; ++c) {
                    lo = std::min(lo, gx[c]);
                    hi = std::max(hi, gx[c]);
                }
                const float sc = hi > lo ? ((hi - lo) / 15.0f) : 0.0f;
                const uint16_t s16 = f32_to_f16(sc);
                const uint16_t m16 = f32_to_f16(lo);
                sm_out[static_cast<std::size_t>(r) * gpr + g] =
                    static_cast<uint32_t>(s16) | (static_cast<uint32_t>(m16) << 16);
                const float sd = f16_to_f32(s16);
                const float md = f16_to_f32(m16);
                const float inv = sd > 0.0f ? (1.0f / sd) : 0.0f;
                row_amax = std::max(row_amax, std::max(std::fabs(md), std::fabs(md + 15.0f * sd)));
                for (int c = 0; c < vk::k_int4_group; c += 2) {
                    const int q0 = static_cast<int>(std::clamp(std::lrintf((gx[c] - md) * inv), 0L, 15L));
                    const int q1 = static_cast<int>(std::clamp(std::lrintf((gx[c + 1] - md) * inv), 0L, 15L));
                    out_q4[static_cast<std::size_t>(r) * (cols / 2) + g * (vk::k_int4_group / 2) +
                           c / 2] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
            out_rs[r] = row_amax > 0.0f ? (row_amax / 448.0f) : 1.0f;
            out_irs[r] = row_amax > 0.0f ? (448.0f / row_amax) : 0.0f;
        }
    };

    std::vector<uint16_t> fc_bf16(fc_f.size()), proj_bf16(proj_f.size());
    for (std::size_t i = 0; i < fc_f.size(); ++i) fc_bf16[i] = f32_to_bf16(fc_f[i]);
    for (std::size_t i = 0; i < proj_f.size(); ++i) proj_bf16[i] = f32_to_bf16(proj_f[i]);

    std::vector<uint8_t> fc_q4, proj_q4;
    std::vector<float> fc_gs, fc_rs, fc_irs, proj_gs, proj_rs, proj_irs;
    quant_int4(fc_f, vk::k_mlp_dim_pad, vk::k_hidden, fc_q4, fc_gs, fc_rs, fc_irs);
    quant_int4(proj_f, vk::k_hidden, vk::k_mlp_dim_pad, proj_q4, proj_gs, proj_rs, proj_irs);

    DeviceArray<float> d_h_bf16(h_init), d_h_w4a8(h_init), d_ln_w(ln_w), d_ln_b(ln_b),
        d_bfc(bfc), d_bproj(bproj);
    DeviceArray<uint16_t> d_fc_bf16(fc_bf16), d_proj_bf16(proj_bf16);
    DeviceArray<uint8_t> d_fc_q4(fc_q4), d_proj_q4(proj_q4);
    DeviceArray<float> d_fc_gs(fc_gs), d_fc_rs(fc_rs), d_fc_irs(fc_irs);
    DeviceArray<float> d_proj_gs(proj_gs), d_proj_rs(proj_rs), d_proj_irs(proj_irs);

    DeviceArray<uint8_t> d_ws(std::vector<uint8_t>(std::size_t{8} << 20, 0));
    DeviceArray<uint16_t> d_xb(std::vector<uint16_t>(static_cast<std::size_t>(seq) * vk::k_hidden, 0));
    DeviceArray<uint8_t> d_xfp8(std::vector<uint8_t>(static_cast<std::size_t>(seq) * vk::k_hidden, 0));
    DeviceArray<float> d_xscale(std::vector<float>(seq, 0.0f));
    DeviceArray<uint16_t> d_w_deq(
        std::vector<uint16_t>(static_cast<std::size_t>(vk::k_mlp_dim_pad) * vk::k_hidden, 0));
    DeviceArray<float> d_gemm(
        std::vector<float>(static_cast<std::size_t>(seq) * vk::k_mlp_dim_pad, 0.0f));
    DeviceArray<uint16_t> d_act(
        std::vector<uint16_t>(static_cast<std::size_t>(seq) * vk::k_mlp_dim_pad, 0));

    vk::BlasScratch blas{d_ws.get(), d_ws.bytes(), gpu::PrefillGemmPath::heuristic, ctx.facts.sms,
                         ctx.facts.has_fp8};
    vk::MlpScratch ms{d_xb.get(), d_xfp8.get(), d_xscale.get(), d_w_deq.get(), d_gemm.get(),
                      d_act.get()};

    vk::MlpWeights mw_bf16{d_ln_w.get(), d_ln_b.get(), d_fc_bf16.get(), nullptr, nullptr, nullptr,
                           d_bfc.get(), d_proj_bf16.get(), nullptr, nullptr, nullptr,
                           d_bproj.get()};
    vk::mlp_block(d_h_bf16.get(), seq, gpu::VisionFormat::bf16, mw_bf16, ms, blas,
                  ctx.stream.get());

    vk::MlpWeights mw_w4a8{d_ln_w.get(), d_ln_b.get(), d_fc_q4.get(), d_fc_gs.get(), d_fc_rs.get(),
                           d_fc_irs.get(), d_bfc.get(), d_proj_q4.get(), d_proj_gs.get(),
                           d_proj_rs.get(), d_proj_irs.get(), d_bproj.get()};
    vk::mlp_block(d_h_w4a8.get(), seq, gpu::VisionFormat::int4, mw_w4a8, ms, blas,
                  ctx.stream.get());
    ctx.sync();

    const auto y_bf16 = d_h_bf16.download();
    const auto y_w4a8 = d_h_w4a8.download();
    double dot = 0.0;
    double n1 = 0.0;
    double n2 = 0.0;
    for (std::size_t i = 0; i < y_bf16.size(); ++i) {
        const double a = y_bf16[i];
        const double b = y_w4a8[i];
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
    }
    const double cos = dot / (std::sqrt(n1) * std::sqrt(n2));
    vk::BlasScratch blas_nofp8 = blas;
    blas_nofp8.has_fp8 = false;
    DeviceArray<float> d_h_i4bf16(h_init);
    vk::mlp_block(d_h_i4bf16.get(), seq, gpu::VisionFormat::int4, mw_w4a8, ms, blas_nofp8,
                  ctx.stream.get());
    ctx.sync();
    const auto y_i4bf16 = d_h_i4bf16.download();
    double d_fp8 = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < y_w4a8.size(); ++i) {
        d_fp8 += static_cast<double>(y_w4a8[i]) * static_cast<double>(y_i4bf16[i]);
        na += static_cast<double>(y_w4a8[i]) * static_cast<double>(y_w4a8[i]);
        nb += static_cast<double>(y_i4bf16[i]) * static_cast<double>(y_i4bf16[i]);
    }
    const double cos_w4a8_vs_i4bf16 = d_fp8 / (std::sqrt(na) * std::sqrt(nb));
    const bool ok = cos > 0.990 && cos_w4a8_vs_i4bf16 > 0.999;
    std::printf("%s mlp_block bf16 vs w4a8(fp8=%d): cos=%.6f (w4a8_vs_i4bf16=%.6f)\n",
                ok ? "PASS" : "FAIL", ctx.facts.has_fp8 ? 1 : 0, cos, cos_w4a8_vs_i4bf16);
    return ok;
}

bool test_imrope(const GpuContext& ctx, Rng& rng) {
    const int tokens = 8;
    const int q_heads = 16;
    const int kv_heads = 2;
    const int head_dim = 256;
    const int rotary_dim = 64;
    const float theta = 10000000.0f;

    const auto q_f = randn(rng, static_cast<std::size_t>(tokens) * q_heads * head_dim, 1.0);
    const auto k_f = randn(rng, static_cast<std::size_t>(tokens) * kv_heads * head_dim, 1.0);
    std::vector<uint16_t> q_bf16(q_f.size()), k_bf16(k_f.size());
    for (std::size_t i = 0; i < q_f.size(); ++i) q_bf16[i] = f32_to_bf16(q_f[i]);
    for (std::size_t i = 0; i < k_f.size(); ++i) k_bf16[i] = f32_to_bf16(k_f[i]);

    std::vector<int32_t> mrope(tokens * 3);
    for (int t = 0; t < tokens; ++t) {
        mrope[t * 3 + 0] = 5;
        mrope[t * 3 + 1] = 5 + (t / 4);
        mrope[t * 3 + 2] = 5 + (t % 4);
    }

    DeviceArray<uint16_t> d_q(q_bf16), d_k(k_bf16);
    DeviceArray<int32_t> d_mrope(mrope);
    q4k::apply_imrope_neox_bf16(reinterpret_cast<__nv_bfloat16*>(d_q.get()),
                                reinterpret_cast<__nv_bfloat16*>(d_k.get()), d_mrope.get(), tokens,
                                q_heads, kv_heads, head_dim, rotary_dim, theta, ctx.stream.get());
    ctx.sync();
    const auto got_q = d_q.download();
    const auto got_k = d_k.download();

    const int half = rotary_dim / 2;
    double max_err = 0.0;
    auto check_mat = [&](const std::vector<uint16_t>& orig, const std::vector<uint16_t>& got,
                         int heads) {
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < heads; ++h) {
                const std::size_t base = (static_cast<std::size_t>(t) * heads + h) * head_dim;
                for (int p = 0; p < half; ++p) {
                    const int pos = mrope[t * 3 + (p % 3)];
                    const double inv_f = std::pow(static_cast<double>(theta),
                                                  -2.0 * p / static_cast<double>(rotary_dim));
                    const double ang = static_cast<double>(pos) * inv_f;
                    const double cs = std::cos(ang);
                    const double sn = std::sin(ang);
                    const double x0 = bf16_to_f32(orig[base + p]);
                    const double x1 = bf16_to_f32(orig[base + p + half]);
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(got[base + p]) - (x0 * cs - x1 * sn)));
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(got[base + p + half]) - (x0 * sn + x1 * cs)));
                }
                for (int d = rotary_dim; d < head_dim; ++d) {
                    if (got[base + d] != orig[base + d]) max_err = 1e9;
                }
            }
        }
    };
    check_mat(q_bf16, got_q, q_heads);
    check_mat(k_bf16, got_k, kv_heads);
    const bool ok = max_err < 1.5e-2;
    std::printf("%s apply_imrope_neox_bf16: max_err=%.4f\n", ok ? "PASS" : "FAIL", max_err);
    return ok;
}

bool test_hc_post_combine(const GpuContext& ctx, Rng& rng, int tokens, bool has_shared,
                          bool block_is_f32, bool with_norm, bool emit_q8) {
    constexpr int k_hidden = 2048;
    constexpr int k_hc = 4;
    constexpr float k_eps = 1e-6f;
    const std::size_t hc_elems = static_cast<std::size_t>(tokens) * k_hc * k_hidden;
    const std::size_t blk_elems = static_cast<std::size_t>(tokens) * k_hidden;
    const std::size_t nw_elems = static_cast<std::size_t>(k_hc) * k_hidden;
    const std::vector<float> hc_in = randn_bf16(rng, hc_elems, 0.5);
    auto randn_f32 = [&](std::size_t n, double mean, double sd) {
        std::vector<float> v(n);
        for (float& x : v) x = static_cast<float>(mean + sd * rng.normal());
        return v;
    };
    const std::vector<float> blk_f32_h = randn_f32(blk_elems, 0.0, 0.5);
    const std::vector<float> blk_bf16_h = randn_bf16(rng, blk_elems, 0.5);
    const std::vector<float> sh_h = randn_bf16(rng, blk_elems, 0.5);
    const std::vector<float> sh_gate_h = randn_bf16(rng, static_cast<std::size_t>(tokens), 1.0);
    const std::vector<float> inj_h = randn_f32(static_cast<std::size_t>(tokens) * k_hc, 0.5, 0.25);
    const std::vector<float> nw_h = randn_f32(nw_elems, 1.0, 0.2);

    DeviceArray<uint16_t> d_hc(to_bf16(hc_in));
    DeviceArray<float> d_blk_f32(blk_f32_h);
    DeviceArray<uint16_t> d_blk_bf16(to_bf16(blk_bf16_h));
    DeviceArray<uint16_t> d_sh(to_bf16(sh_h));
    DeviceArray<uint16_t> d_sh_gate(to_bf16(sh_gate_h));
    DeviceArray<float> d_inj(inj_h);
    DeviceArray<float> d_nw(nw_h);
    DeviceArray<uint16_t> d_norm_out(hc_elems);
    const std::size_t nblocks = hc_elems / 32;
    DeviceArray<int32_t> d_qs(nblocks * 8);
    DeviceArray<float> d_ds(nblocks * 2);

    const bool got_q8 = seppia::models::qwen4::kernels_q4::hc_post_combine(
        reinterpret_cast<__nv_bfloat16*>(d_hc.get()), block_is_f32 ? d_blk_f32.get() : nullptr,
        block_is_f32 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(d_blk_bf16.get()),
        has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_sh.get()) : nullptr,
        has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_sh_gate.get()) : nullptr,
        d_inj.get(), with_norm ? d_nw.get() : nullptr,
        with_norm ? reinterpret_cast<__nv_bfloat16*>(d_norm_out.get()) : nullptr, tokens, k_hidden,
        k_hc, k_eps, ctx.stream.get(), emit_q8 ? d_qs.get() : nullptr,
        emit_q8 ? d_ds.get() : nullptr);
    ctx.sync();
    SEPPIA_TEST_CHECK(got_q8 == (with_norm && emit_q8));

    const auto got_hc = bf16_download(d_hc);
    std::vector<double> ref_hc(hc_elems);
    std::vector<double> ref_norm(hc_elems);
    for (int t = 0; t < tokens; ++t) {
        const double sh_g = has_shared ? (1.0 / (1.0 + std::exp(-static_cast<double>(sh_gate_h[t])))) : 0.0;
        for (int c = 0; c < k_hc; ++c) {
            const int tc = t * k_hc + c;
            const double inj = inj_h[tc];
            double ss = 0.0;
            for (int d = 0; d < k_hidden; ++d) {
                const std::size_t bo = static_cast<std::size_t>(t) * k_hidden + d;
                const std::size_t ho = static_cast<std::size_t>(tc) * k_hidden + d;
                double blk = block_is_f32 ? static_cast<double>(blk_f32_h[bo])
                                          : static_cast<double>(blk_bf16_h[bo]);
                if (has_shared) {
                    blk = rbf(sh_g * static_cast<double>(sh_h[bo]) + blk);
                }
                const double hn = rbf(inj * blk + static_cast<double>(hc_in[ho]));
                ref_hc[ho] = hn;
                ss += hn * hn;
            }
            if (with_norm) {
                const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(k_hidden) + k_eps);
                for (int d = 0; d < k_hidden; ++d) {
                    const std::size_t ho = static_cast<std::size_t>(tc) * k_hidden + d;
                    const std::size_t wo = static_cast<std::size_t>(c) * k_hidden + d;
                    ref_norm[ho] = rbf(ref_hc[ho] * inv_rms * static_cast<double>(nw_h[wo]));
                }
            }
        }
    }
    bool ok = OracleCheck{"hc_post_combine state", 1.0 / 64.0, 1e-4, 0.01}(got_hc, ref_hc, &ref_hc);
    if (with_norm) {
        const auto got_norm = bf16_download(d_norm_out);
        ok &= OracleCheck{"hc_post_combine norm", 1.0 / 32.0, 2e-4, 0.02}(got_norm, ref_norm,
                                                                          &ref_norm);
        if (emit_q8) {
            const auto qs_h = d_qs.download();
            const auto ds_h = d_ds.download();
            std::vector<float> deq(hc_elems);
            std::vector<double> ref_deq(hc_elems);
            for (std::size_t b = 0; b < nblocks; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(got_norm[b * 32 + j]));
                }
                const float ref_d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const float scale = ds_h[b * 2];
                for (int w = 0; w < 8; ++w) {
                    const uint32_t word = static_cast<uint32_t>(qs_h[b * 8 + w]);
                    for (int k = 0; k < 4; ++k) {
                        const int j = w * 4 + k;
                        const int8_t q = static_cast<int8_t>((word >> (k * 8)) & 0xFFu);
                        deq[b * 32 + j] = static_cast<float>(q) * scale;
                        const int rq = std::max(
                            -127, std::min(127, static_cast<int>(std::nearbyint(
                                                    got_norm[b * 32 + j] * inv_d))));
                        ref_deq[b * 32 + j] = static_cast<double>(rq) * static_cast<double>(ref_d);
                    }
                }
            }
            ok &= OracleCheck{"hc_post_combine q8", 1e-4, 1e-4, 0.0}(deq, ref_deq);
        }
    }
    return ok;
}

bool test_ple_uva_gather_dequant(const GpuContext& ctx, Rng& rng, weights::Storage storage,
                                 int head_dim, int tokens, float fp8_scale = 1.0f) {
    namespace q4 = seppia::models::qwen4;
    constexpr int k_ngram = 3;
    constexpr int k_per_ngram = 4;
    constexpr int k_heads = (k_ngram - 1) * k_per_ngram;
    constexpr std::array<uint32_t, k_heads> k_vocabs{7, 11, 13, 17, 19, 23, 29, 31};

    q4::PleParams pp{};
    pp.ngram_size = k_ngram;
    pp.heads_per_ngram = k_per_ngram;
    pp.n_heads = k_heads;
    pp.head_dim = head_dim;
    pp.embed_dim = k_heads * head_dim;
    pp.eos_token_id = 2;
    pp.image_token_id = 3;
    uint64_t off = 0;
    for (int i = 0; i < k_ngram; ++i) {
        pp.multipliers[static_cast<std::size_t>(i)] = 1000003ULL + static_cast<uint64_t>(i) * 97ULL;
    }
    for (int h = 0; h < k_heads; ++h) {
        pp.head_vocab_sizes[static_cast<std::size_t>(h)] = k_vocabs[static_cast<std::size_t>(h)];
        pp.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(off);
        off += k_vocabs[static_cast<std::size_t>(h)];
    }
    pp.total_rows = off;

    const std::size_t row_bytes = q4::storage_row_bytes(storage, head_dim);
    const std::size_t blk_bytes =
        storage == weights::Storage::fp8_e4m3
            ? 32u
            : (storage == weights::Storage::q8_0 ? 34u
                                                 : (storage == weights::Storage::q4_1 ? 20u : 18u));
    const int n_blocks = head_dim / 32;
    std::vector<uint8_t> table(static_cast<std::size_t>(pp.total_rows) * row_bytes);
    if (storage == weights::Storage::fp8_e4m3) {
        for (std::size_t i = 0; i < table.size(); ++i) {
            const uint32_t idx = static_cast<uint32_t>(i % 254u);
            table[i] = static_cast<uint8_t>(idx < 127u ? idx : (idx + 1u));
        }
    } else {
        for (uint64_t r = 0; r < pp.total_rows; ++r) {
            for (int b = 0; b < n_blocks; ++b) {
                uint8_t* bp = table.data() + static_cast<std::size_t>(r) * row_bytes +
                              static_cast<std::size_t>(b) * blk_bytes;
                const uint16_t d_f16 = static_cast<uint16_t>(0x3400u + (rng.next() & 0x07FFu));
                bp[0] = static_cast<uint8_t>(d_f16 & 0xFFu);
                bp[1] = static_cast<uint8_t>(d_f16 >> 8);
                std::size_t qs_off = 2;
                int qs_bytes = 16;
                if (storage == weights::Storage::q4_1) {
                    const uint16_t m_f16 =
                        static_cast<uint16_t>(((rng.next() & 1u) ? 0xB400u : 0x3400u) +
                                              (rng.next() & 0x03FFu));
                    bp[2] = static_cast<uint8_t>(m_f16 & 0xFFu);
                    bp[3] = static_cast<uint8_t>(m_f16 >> 8);
                    qs_off = 4;
                } else if (storage == weights::Storage::q8_0) {
                    qs_bytes = 32;
                }
                for (int q = 0; q < qs_bytes; ++q) {
                    bp[qs_off + static_cast<std::size_t>(q)] =
                        static_cast<uint8_t>(rng.next() & 0xFFu);
                }
            }
        }
    }

    q4k::PleDeviceParams dp{};
    for (int i = 0; i < k_ngram; ++i) dp.multipliers[i] = pp.multipliers[static_cast<std::size_t>(i)];
    for (int h = 0; h < k_heads; ++h) {
        dp.head_vocab_sizes[h] = pp.head_vocab_sizes[static_cast<std::size_t>(h)];
        dp.head_offsets[h] = pp.head_offsets[static_cast<std::size_t>(h)];
    }
    dp.total_rows = pp.total_rows;
    dp.ngram_size = pp.ngram_size;
    dp.heads_per_ngram = pp.heads_per_ngram;
    dp.n_heads = pp.n_heads;
    dp.head_dim = pp.head_dim;
    dp.eos_token_id = pp.eos_token_id;
    dp.fallback_token_id = pp.image_token_id;
    dp.fp8_scale = fp8_scale;

    std::vector<int32_t> prev_h{10, 21};
    std::vector<int32_t> tok_h(static_cast<std::size_t>(tokens));
    for (int t = 0; t < tokens; ++t) {
        tok_h[static_cast<std::size_t>(t)] = (t == 3) ? -1 : static_cast<int32_t>(100 + t * 17);
    }

    std::vector<int32_t> row_ids(static_cast<std::size_t>(tokens) * k_heads);
    q4::hash_tokens(pp, tok_h, prev_h, row_ids);

    const bool is_fp8 = (storage == weights::Storage::fp8_e4m3);
    const double rel_bar = is_fp8 ? (1.0 / 128.0) : 2e-2;
    const double abs_bar = is_fp8 ? 1e-6 : 1e-2;

    const std::size_t out_elems = static_cast<std::size_t>(tokens) * pp.embed_dim;
    std::vector<double> ref(out_elems);
    std::vector<float> row_f32(static_cast<std::size_t>(head_dim));
    std::vector<uint8_t> staged_raw(static_cast<std::size_t>(tokens) * k_heads * row_bytes);
    auto dequant_row = [&](const uint8_t* src_row, double* dst_row) {
        if (is_fp8) {
            for (int d = 0; d < head_dim; ++d) {
                dst_row[d] = static_cast<double>(
                    bf16_to_f32(f32_to_bf16(fp8_e4m3_to_f32(src_row[d]) * fp8_scale)));
            }
        } else {
            model::dequant_row_f32(storage, src_row, head_dim, row_f32.data());
            for (int d = 0; d < head_dim; ++d) {
                dst_row[d] = static_cast<double>(
                    bf16_to_f32(f32_to_bf16(row_f32[static_cast<std::size_t>(d)])));
            }
        }
    };
    for (std::size_t i = 0; i < row_ids.size(); ++i) {
        const uint8_t* src_row = table.data() + static_cast<std::size_t>(row_ids[i]) * row_bytes;
        std::memcpy(staged_raw.data() + i * row_bytes, src_row, row_bytes);
        dequant_row(src_row, &ref[i * static_cast<std::size_t>(head_dim)]);
    }

    DeviceArray<uint8_t> d_table(table);
    DeviceArray<int32_t> d_tok(tok_h);
    DeviceArray<int32_t> d_prev(prev_h);
    DeviceArray<uint16_t> d_out(out_elems);
    CUDA_CHECK(cudaMemsetAsync(d_out.get(), 0xFF, d_out.bytes(), ctx.stream.get()));
    q4k::ple_uva_gather_dequant(storage, d_table.get(), dp, d_tok.get(), d_prev.get(), nullptr,
                                tokens, reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                ctx.stream.get());
    ctx.sync();

    bool ok = OracleCheck{"ple_uva_gather_dequant", rel_bar, abs_bar, 0.0}(bf16_download(d_out), ref);
    if (tokens == 8) {
        const int n_prev = static_cast<int>(prev_h.size());
        std::vector<int32_t> slot_prev(static_cast<std::size_t>(2 * n_prev), -1);
        for (int i = 0; i < n_prev; ++i) {
            slot_prev[static_cast<std::size_t>(i)] = prev_h[static_cast<std::size_t>(i)];
            slot_prev[static_cast<std::size_t>(n_prev + i)] =
                tok_h[static_cast<std::size_t>(4 - n_prev + i)];
        }
        std::array<kernels::SlotInput, 2> h_slots{};
        h_slots[0].slot_id = 0;
        h_slots[0].token_id = tok_h[0];
        h_slots[0].offset_rows = 0;
        h_slots[0].draft_tokens = 3;
        h_slots[1].slot_id = 1;
        h_slots[1].token_id = tok_h[4];
        h_slots[1].offset_rows = 4;
        h_slots[1].draft_tokens = 3;
        DeviceArray<int32_t> d_slot_prev(slot_prev);
        DeviceArray<kernels::SlotInput> d_slots(
            std::vector<kernels::SlotInput>(h_slots.begin(), h_slots.end()));
        DeviceArray<uint16_t> d_slots_out(out_elems);
        CUDA_CHECK(cudaMemsetAsync(d_slots_out.get(), 0xFF, d_slots_out.bytes(), ctx.stream.get()));
        q4k::ple_uva_gather_dequant_slots(
            storage, d_table.get(), dp, d_tok.get(), d_slot_prev.get(), n_prev, d_slots.get(), 2,
            tokens, reinterpret_cast<__nv_bfloat16*>(d_slots_out.get()), ctx.stream.get());
        ctx.sync();
        ok &= OracleCheck{"ple_uva_gather_dequant_slots", rel_bar, abs_bar, 0.0}(
            bf16_download(d_slots_out), ref);
    }
    if (storage == weights::Storage::q4_1 || is_fp8) {
        DeviceArray<uint8_t> d_staged(staged_raw);
        DeviceArray<uint16_t> d_scalar_out(out_elems);
        CUDA_CHECK(cudaMemsetAsync(d_scalar_out.get(), 0xFF, d_scalar_out.bytes(), ctx.stream.get()));
        q4k::dequant_ple_scalar(d_staged.get(), storage, fp8_scale, static_cast<int>(out_elems),
                                reinterpret_cast<__nv_bfloat16*>(d_scalar_out.get()),
                                ctx.stream.get());
        ctx.sync();
        ok &= OracleCheck{is_fp8 ? "dequant_ple_scalar_fp8" : "dequant_ple_scalar_q4_1", rel_bar,
                          abs_bar, 0.0}(bf16_download(d_scalar_out), ref);
    }

    if (head_dim == 128 && tokens == 8) {
        std::string pin_err;
        if (auto uva_pin = cuda::try_pin(table.size() + 2, 0, &pin_err); uva_pin.has_value()) {
            if (void* uva_dev = uva_pin->device_ptr(&pin_err); uva_dev != nullptr) {
                std::memcpy(uva_pin->data(), table.data(), table.size());
                DeviceArray<uint16_t> d_uva_out(out_elems);
                CUDA_CHECK(
                    cudaMemsetAsync(d_uva_out.get(), 0xFF, d_uva_out.bytes(), ctx.stream.get()));
                q4k::ple_uva_gather_dequant(storage, uva_dev, dp, d_tok.get(), d_prev.get(), nullptr,
                                            tokens, reinterpret_cast<__nv_bfloat16*>(d_uva_out.get()),
                                            ctx.stream.get());
                ctx.sync();
                ok &= OracleCheck{"ple_uva_pinned", rel_bar, abs_bar, 0.0}(bf16_download(d_uva_out),
                                                                           ref);

                std::memcpy(uva_pin->data() + 2, table.data(), table.size());
                CUDA_CHECK(
                    cudaMemsetAsync(d_uva_out.get(), 0xFF, d_uva_out.bytes(), ctx.stream.get()));
                q4k::ple_uva_gather_dequant(storage, static_cast<const uint8_t*>(uva_dev) + 2, dp,
                                            d_tok.get(), d_prev.get(), nullptr, tokens,
                                            reinterpret_cast<__nv_bfloat16*>(d_uva_out.get()),
                                            ctx.stream.get());
                ctx.sync();
                ok &= OracleCheck{"ple_uva_pinned_unaligned", rel_bar, abs_bar, 0.0}(
                    bf16_download(d_uva_out), ref);
            }
        }

        const std::vector<int8_t> tree_parent{-1, 0, 0, 1, 1, 2, 3, 4};
        std::vector<double> tree_ref(out_elems);
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < k_heads; ++h) {
                const int target_n = (h / k_per_ngram) + 2;
                const int32_t cur = tok_h[static_cast<std::size_t>(t)];
                const uint64_t c0 = static_cast<uint64_t>(
                    cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(pp.image_token_id));
                uint64_t mixed = c0 * pp.multipliers[0];
                bool cut = false;
                int node = t;
                int prev_back = 0;
                for (int s = 1; s < target_n; ++s) {
                    int32_t tk = -1;
                    if (!cut) {
                        if (node >= 0) node = static_cast<int>(tree_parent[static_cast<std::size_t>(node)]);
                        if (node >= 0) {
                            tk = tok_h[static_cast<std::size_t>(node)];
                        } else {
                            ++prev_back;
                            const int pi = (k_ngram - 1) - prev_back;
                            if (pi >= 0) tk = prev_h[static_cast<std::size_t>(pi)];
                        }
                    }
                    int64_t cs = pp.eos_token_id;
                    if (cut || tk < 0 || tk == pp.eos_token_id) {
                        cut = true;
                        cs = pp.eos_token_id;
                    } else {
                        cs = static_cast<int64_t>(tk);
                    }
                    mixed ^= static_cast<uint64_t>(cs) * pp.multipliers[static_cast<std::size_t>(s)];
                }
                const uint64_t rid = (mixed % k_vocabs[static_cast<std::size_t>(h)]) +
                                     pp.head_offsets[static_cast<std::size_t>(h)];
                const uint8_t* src_row = table.data() + static_cast<std::size_t>(rid) * row_bytes;
                const std::size_t out_row = static_cast<std::size_t>(t * k_heads + h);
                dequant_row(src_row, &tree_ref[out_row * static_cast<std::size_t>(head_dim)]);
            }
        }
        DeviceArray<int8_t> d_parent(tree_parent);
        DeviceArray<uint16_t> d_tree_out(out_elems);
        CUDA_CHECK(cudaMemsetAsync(d_tree_out.get(), 0xFF, d_tree_out.bytes(), ctx.stream.get()));
        q4k::ple_uva_gather_dequant(storage, d_table.get(), dp, d_tok.get(), d_prev.get(),
                                    d_parent.get(), tokens,
                                    reinterpret_cast<__nv_bfloat16*>(d_tree_out.get()),
                                    ctx.stream.get());
        ctx.sync();
        ok &= OracleCheck{"ple_uva_tree", rel_bar, abs_bar, 0.0}(bf16_download(d_tree_out),
                                                                 tree_ref);
    }
    if (is_fp8 && head_dim == 128 && tokens == 1) {
        for (float bad : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN()}) {
            q4k::PleDeviceParams bad_dp = dp;
            bad_dp.fp8_scale = bad;
            bool threw = false;
            try {
                q4k::ple_uva_gather_dequant(storage, d_table.get(), bad_dp, d_tok.get(),
                                            d_prev.get(), nullptr, tokens,
                                            reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                            ctx.stream.get());
            } catch (const std::exception&) {
                threw = true;
            }
            ok &= threw;
        }
    }
    return ok;
}

bool test_ple_dilated_conv1d_commit_dev_count(const GpuContext& ctx, Rng& rng) {
    constexpr int k_channels = 512;
    constexpr int k_conv_k = 4;
    constexpr int k_dilation = 3;
    constexpr int k_hist = (k_conv_k - 1) * k_dilation;
    constexpr int k_bucket = 32;
    const std::vector<int> keeps = {1, 5, 9, 16, 32};

    const auto x_norm = to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_bucket) * k_channels, 0.5));
    const auto gated = to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_bucket) * k_channels, 0.5));
    const auto conv_w = randn(rng, static_cast<std::size_t>(k_channels) * k_conv_k, 0.4);
    const auto state0 = randn(rng, static_cast<std::size_t>(k_hist) * k_channels, 0.3);

    DeviceArray<uint16_t> d_x(x_norm);
    DeviceArray<uint16_t> d_g(gated);
    DeviceArray<uint16_t> d_hc_ref(static_cast<std::size_t>(k_bucket) * k_channels);
    DeviceArray<uint16_t> d_hc_dev(static_cast<std::size_t>(k_bucket) * k_channels);
    DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_bucket) * k_channels);
    DeviceArray<float> d_w(conv_w);
    DeviceArray<float> d_s_ref(state0);
    DeviceArray<float> d_s_dev(state0);
    DeviceArray<int32_t> d_keep(std::vector<int32_t>{0});

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeThreadLocal));
    q4k::ple_dilated_conv1d_commit(reinterpret_cast<const __nv_bfloat16*>(d_stash.get()),
                                   d_s_dev.get(), k_channels, nullptr, 0, ctx.stream.get(),
                                   d_keep.get());
    CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    bool ok = true;
    for (int keep : keeps) {
        q4k::ple_dilated_conv1d_silu_add_deferred(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_g.get()), d_w.get(), d_s_dev.get(),
            reinterpret_cast<__nv_bfloat16*>(d_hc_dev.get()),
            reinterpret_cast<__nv_bfloat16*>(d_stash.get()), k_bucket, k_channels, k_conv_k,
            k_dilation, nullptr, ctx.stream.get());
        const int32_t keep32 = keep;
        CUDA_CHECK(cudaMemcpyAsync(d_keep.get(), &keep32, sizeof(int32_t), cudaMemcpyHostToDevice,
                                   ctx.stream.get()));
        CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));

        q4k::ple_dilated_conv1d_silu_add(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_g.get()), d_w.get(), d_s_ref.get(),
            d_s_ref.get(), reinterpret_cast<__nv_bfloat16*>(d_hc_ref.get()), keep, k_channels,
            k_conv_k, k_dilation, ctx.stream.get(), nullptr, -1, 0);
        ctx.sync();
        if (d_s_ref.download() != d_s_dev.download()) ok = false;
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    std::printf("%s ple_dilated_conv1d_commit_dev_count (graphed)\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_hc_pre_mix_and_scale_unpad(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_hidden = 2048;
    constexpr int k_hc = 4;
    for (const int tokens : {8, 64, 73}) {
        const std::size_t in_n = static_cast<std::size_t>(tokens) * k_hc * k_hidden;
        const std::size_t out_n = static_cast<std::size_t>(tokens) * k_hidden;
        std::vector<uint16_t> xn(in_n), gate(in_n);
        for (std::size_t i = 0; i < in_n; ++i) {
            xn[i] = f32_to_bf16(static_cast<float>(0.6 * rng.normal()));
            gate[i] = f32_to_bf16(static_cast<float>(0.8 * rng.normal()));
        }
        DeviceArray<uint16_t> d_xn(xn), d_gate(gate), d_mixed(out_n), d_taps(out_n * 2u);
        q4k::hc_pre_mix(reinterpret_cast<const __nv_bfloat16*>(d_xn.get()),
                        reinterpret_cast<const __nv_bfloat16*>(d_gate.get()),
                        reinterpret_cast<__nv_bfloat16*>(d_mixed.get()), tokens, k_hidden, k_hc,
                        ctx.stream.get(), d_taps.get(), 2, 1);
        ctx.sync();

        const auto got_mixed = d_mixed.download();
        const auto got_taps = d_taps.download();
        std::vector<double> ref(out_n, 0.0);
        std::vector<float> got_f(out_n), tap_f(out_n);
        for (int t = 0; t < tokens; ++t) {
            for (int d = 0; d < k_hidden; ++d) {
                double acc = 0.0;
                for (int c = 0; c < k_hc; ++c) {
                    const std::size_t off =
                        (static_cast<std::size_t>(t) * k_hc + c) * k_hidden + d;
                    const double x = bf16_to_f32(xn[off]);
                    const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(bf16_to_f32(gate[off]))));
                    acc += x * g;
                }
                const std::size_t oi = static_cast<std::size_t>(t) * k_hidden + d;
                ref[oi] = acc / static_cast<double>(k_hc);
                got_f[oi] = bf16_to_f32(got_mixed[oi]);
                tap_f[oi] = bf16_to_f32(got_taps[(static_cast<std::size_t>(t) * 2u + 1u) * k_hidden + d]);
            }
        }
        ok &= OracleCheck{"hc_pre_mix", 2e-2, 2e-2, 0.0}(got_f, ref);
        ok &= OracleCheck{"hc_pre_mix_taps", 2e-2, 2e-2, 0.0}(tap_f, ref);
    }

    for (const int cols : {256, 260, 512, 520}) {
        const int src_ld = (cols + 15) & ~15;
        for (const int rows : {8, 64, 73}) {
            std::vector<uint16_t> src(static_cast<std::size_t>(rows) * src_ld, 0u);
            std::vector<float> rs(rows), cs(cols);
            for (int r = 0; r < rows; ++r) {
                rs[r] = static_cast<float>(0.5 * rng.normal());
                for (int c = 0; c < cols; ++c) {
                    src[static_cast<std::size_t>(r) * src_ld + c] =
                        f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
                }
            }
            for (int c = 0; c < cols; ++c) cs[c] = static_cast<float>(0.5 * rng.normal());
            DeviceArray<uint16_t> d_src(src), d_dst(static_cast<std::size_t>(rows) * cols);
            DeviceArray<float> d_rs(rs), d_cs(cs);
            q4k::scale_bf16_unpad(reinterpret_cast<const __nv_bfloat16*>(d_src.get()), src_ld,
                                  reinterpret_cast<__nv_bfloat16*>(d_dst.get()), cols, d_rs.get(),
                                  d_cs.get(), rows, cols, ctx.stream.get());
            ctx.sync();
            const auto got = d_dst.download();
            std::vector<float> got_f(got.size());
            std::vector<double> ref(got.size());
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const std::size_t di = static_cast<std::size_t>(r) * cols + c;
                    got_f[di] = bf16_to_f32(got[di]);
                    ref[di] = static_cast<double>(bf16_to_f32(src[static_cast<std::size_t>(r) * src_ld + c])) *
                              rs[r] * cs[c];
                }
            }
            ok &= OracleCheck{"scale_bf16_unpad", 2e-2, 2e-2, 0.0}(got_f, ref);
        }
    }
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_qwen4_vision", [] {
        GpuContext ctx;
        Rng rng(20261204ULL);
        bool ok = true;
        ok &= test_patchify(ctx, rng, 64, 96);
        ok &= test_patchify(ctx, rng, 50, 70);
        ok &= test_embed_assemble(ctx, rng, 2, 3);
        ok &= test_layernorm(ctx, rng);
        ok &= test_dequant_int4(ctx, rng);
        ok &= test_qkv_and_attention(ctx, rng, 4, 4);
        ok &= test_qkv_and_attention(ctx, rng, 3, 7);
        ok &= test_w4a8_mlp_parity(ctx, rng);
        ok &= test_imrope(ctx, rng);
        if (const char* mmproj = std::getenv("SEPPIA_QWEN4_MMPROJ"); mmproj && *mmproj) {
            using seppia::models::qwen4::VisionEncoder;
            const int h = 768;
            const int w = 768;
            std::vector<uint8_t> rgb(static_cast<std::size_t>(h) * w * 3);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 3;
                    rgb[off + 0] = static_cast<uint8_t>((x * 255) / w);
                    rgb[off + 1] = static_cast<uint8_t>((y * 255) / h);
                    rgb[off + 2] = static_cast<uint8_t>(((x ^ y) & 255));
                }
            }
            const int n_tiles = (h / vk::k_tile_px) * (w / vk::k_tile_px);
            const std::size_t elems = static_cast<std::size_t>(n_tiles) * vk::k_llm_hidden;
            gpu::Paths paths{};
            std::vector<uint16_t> ref_bf16(elems);
            auto run_fmt = [&](gpu::VisionFormat fmt, const char* label, bool is_ref) {
                std::size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
                CUDA_CHECK(cudaMemGetInfo(&free0, &tot0));
                VisionEncoder enc(mmproj, ctx.facts, paths, fmt, ctx.stream.get());
                CUDA_CHECK(cudaMemGetInfo(&free1, &tot1));
                const double idle_mib =
                    free0 > free1 ? static_cast<double>(free0 - free1) / (1024.0 * 1024.0) : 0.0;
                auto buf0 = enc.encode(rgb.data(), h, w);
                const double cold_ms = enc.last_encode_ms();
                buf0 = cuda::DeviceBuffer{};
                auto buf = enc.encode(rgb.data(), h, w);
                const double warm_ms = enc.last_encode_ms();
                std::vector<uint16_t> out(elems);
                CUDA_CHECK(cudaMemcpy(out.data(), buf.data(), elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost));
                buf = cuda::DeviceBuffer{};
                std::size_t free2 = 0, tot2 = 0;
                CUDA_CHECK(cudaMemGetInfo(&free2, &tot2));
                const double after_mib =
                    free0 > free2 ? static_cast<double>(free0 - free2) / (1024.0 * 1024.0) : 0.0;
                double cos = 1.0;
                if (is_ref) {
                    ref_bf16 = out;
                } else {
                    cos = cosine_bf16(ref_bf16, out);
                }
                std::printf("  [mmproj %s] host=%.1f MiB idle_vram=%.1f MiB after_vram=%.1f MiB "
                            "cold=%.2f ms warm=%.2f ms cos_vs_bf16=%.6f\n",
                            label, static_cast<double>(enc.host_bytes()) / (1024.0 * 1024.0),
                            idle_mib, after_mib, cold_ms, warm_ms, cos);
                return after_mib <= 4.0 && (is_ref ? true : (cos > 0.96));
            };
            ok &= run_fmt(gpu::VisionFormat::bf16, "bf16", true);
            ok &= run_fmt(gpu::VisionFormat::int8, "int8", false);
            ok &= run_fmt(gpu::VisionFormat::fp8, "fp8", false);
            ok &= run_fmt(gpu::VisionFormat::int4, "w4a8/int4", false);
            {
                gpu::Facts no_fp8 = ctx.facts;
                no_fp8.has_fp8 = false;
                VisionEncoder enc(mmproj, no_fp8, paths, gpu::VisionFormat::int4, ctx.stream.get());
                auto buf = enc.encode(rgb.data(), h, w);
                const double ms = enc.last_encode_ms();
                std::vector<uint16_t> out(elems);
                CUDA_CHECK(cudaMemcpy(out.data(), buf.data(), elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                std::printf("  [mmproj int4->bf16] warm=%.2f ms cos_vs_bf16=%.6f\n", ms,
                            cosine_bf16(ref_bf16, out));
            }
        }
        for (int m : {1, 8, 64, 73}) {
            ok &= test_hc_post_combine(ctx, rng, m, false, false, true, true);
            ok &= test_hc_post_combine(ctx, rng, m, false, false, false, false);
            ok &= test_hc_post_combine(ctx, rng, m, true, true, true, true);
            ok &= test_hc_post_combine(ctx, rng, m, true, false, true, false);
        }
        ok &= test_hc_pre_mix_and_scale_unpad(ctx, rng);
        static_assert(q4k::supports_ple_uva_storage(weights::Storage::iq4_nl));
        static_assert(q4k::supports_ple_uva_storage(weights::Storage::q4_1));
        static_assert(q4k::supports_ple_uva_storage(weights::Storage::q8_0));
        static_assert(q4k::supports_ple_uva_storage(weights::Storage::fp8_e4m3));
        static_assert(!q4k::supports_ple_uva_storage(weights::Storage::bf16));
        for (weights::Storage st :
             {weights::Storage::iq4_nl, weights::Storage::q4_1, weights::Storage::q8_0}) {
            for (int hd : {128, 64}) {
                for (int m : {1, 8}) {
                    ok &= test_ple_uva_gather_dequant(ctx, rng, st, hd, m);
                }
            }
        }
        for (float sc : {0.005126953125f, 3.5f}) {
            for (int hd : {128, 64}) {
                for (int m : {1, 8}) {
                    ok &= test_ple_uva_gather_dequant(ctx, rng, weights::Storage::fp8_e4m3, hd, m,
                                                      sc);
                }
            }
        }
        ok &= test_ple_dilated_conv1d_commit_dev_count(ctx, rng);
        SEPPIA_TEST_CHECK(ok);
    });
}
