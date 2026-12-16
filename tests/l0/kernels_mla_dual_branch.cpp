#include "l0_common.h"

#include "core/graph.h"
#include "kernels/attn/mla.h"
#include "kernels/attn/sparse_indexer.h"
#include "kernels/dense/grouped_proj.h"
#include "kernels/rope/rope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::test::l0;

namespace {

double e4m3_to_f64(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 0xF && mant == 0x7) return std::numeric_limits<double>::quiet_NaN();
    double v = 0.0;
    if (exp == 0) {
        v = std::ldexp(static_cast<double>(mant) / 8.0, -6);
    } else {
        v = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
    }
    return sign ? -v : v;
}

double e2m1_to_f64(uint8_t nib) {
    static constexpr double k_tbl[16] = {
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return k_tbl[nib & 0xFu];
}

double ue8m0_to_f64(uint8_t e) {
    uint32_t u = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return static_cast<double>(f);
}

std::vector<double> dequant_window_fp8_row(const uint8_t* row) {
    std::vector<double> out(512, 0.0);
    for (int d = 0; d < 512; ++d) {
        out[static_cast<std::size_t>(d)] = e4m3_to_f64(row[d]) * ue8m0_to_f64(row[512 + (d >> 5)]);
    }
    return out;
}

std::vector<double> dequant_compressed_fp4_row(const uint8_t* row) {
    std::vector<double> out(512, 0.0);
    for (int d = 0; d < 512; ++d) {
        const uint8_t packed = row[d >> 1];
        const uint8_t nib = (d & 1) == 0 ? (packed & 0x0Fu) : (packed >> 4);
        out[static_cast<std::size_t>(d)] = e2m1_to_f64(nib) * e4m3_to_f64(row[256 + (d >> 4)]);
    }
    return out;
}

void test_pack_oracles(GpuContext& ctx) {
    Rng rng(1001ULL);
    std::vector<uint16_t> lat_bf(3u * 512u, 0u);
    std::vector<double> lat_f64(3u * 512u, 0.0);
    for (int d = 0; d < 512; ++d) {
        const float v = static_cast<float>(rng.normal() * 0.7);
        lat_bf[static_cast<std::size_t>(d)] = f32_to_bf16(v);
        lat_f64[static_cast<std::size_t>(d)] = bf16_to_f32(lat_bf[static_cast<std::size_t>(d)]);
        lat_bf[512u + d] = f32_to_bf16(0.0f);
        lat_bf[1024u + d] = f32_to_bf16(1e-7f);
    }
    DeviceArray<uint16_t> lat_dev(lat_bf);
    DeviceArray<uint8_t> win_dev(8u * attn::mla::k_window_row_fp8_bytes);
    DeviceArray<uint8_t> comp_dev(8u * attn::mla::k_compressed_row_fp4_bytes);

    attn::mla::pack_window_fp8(lat_dev.get(), 3, 2, 8, win_dev.get(), ctx.stream.get());
    attn::mla::pack_compressed_fp4(lat_dev.get(), 3, 1, comp_dev.get(), nullptr, 64,
                                   ctx.stream.get());
    ctx.sync();

    const auto win_h = win_dev.download();
    const auto comp_h = comp_dev.download();
    const auto dec_win0 = dequant_window_fp8_row(win_h.data() + 2u * 528u);
    const auto dec_win1 = dequant_window_fp8_row(win_h.data() + 3u * 528u);
    const auto dec_comp0 = dequant_compressed_fp4_row(comp_h.data() + 1u * 288u);

    double err_w = 0.0;
    double ref_n = 0.0;
    for (int d = 0; d < 512; ++d) {
        const double diff = dec_win0[static_cast<std::size_t>(d)] - lat_f64[static_cast<std::size_t>(d)];
        err_w += diff * diff;
        ref_n += lat_f64[static_cast<std::size_t>(d)] * lat_f64[static_cast<std::size_t>(d)];
        SEPPIA_TEST_CHECK(std::isfinite(dec_win1[static_cast<std::size_t>(d)]));
        SEPPIA_TEST_CHECK(std::abs(dec_win1[static_cast<std::size_t>(d)]) < 1e-6);
        SEPPIA_TEST_CHECK(std::isfinite(dec_comp0[static_cast<std::size_t>(d)]));
    }
    SEPPIA_TEST_CHECK(std::sqrt(err_w / std::max(ref_n, 1e-12)) < 0.08);
}

void test_interleaved_rope_and_indexer_pitfall(GpuContext& ctx) {
    Rng rng(2002ULL);
    const int heads = 4;
    const int head_dim = 512;
    const int rope_dim = 64;
    const int offset = 448;
    std::vector<uint16_t> q_bf(static_cast<std::size_t>(heads) * head_dim);
    for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal()));

    const std::vector<int> positions = {73, 65536, 131072, 524288};
    for (int pos : positions) {
        DeviceArray<uint16_t> q_dev(q_bf);
        rope::Args args{};
        args.q = reinterpret_cast<__nv_bfloat16*>(q_dev.get());
        args.q_heads = heads;
        args.kv_heads = 0;
        args.q_row_stride = heads * head_dim;
        args.rope_offset = offset;
        args.tokens = 1;
        args.pos_offset = pos;
        args.inverse = false;
        args.params.theta = 160000.0f;
        args.params.head_dim = head_dim;
        args.params.rotary_dim = rope_dim;
        args.params.scale = 16.0f;
        args.params.yarn_attn_scale = 1.0f;
        args.params.yarn_beta_fast = 32.0f;
        args.params.yarn_beta_slow = 1.0f;
        args.params.orig_max_pos = 65536;
        rope::apply_interleaved(args, ctx.stream.get());
        ctx.sync();

        const auto rot = q_dev.download();
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < offset; ++d) {
                SEPPIA_TEST_EQ(rot[static_cast<std::size_t>(h * head_dim + d)],
                               q_bf[static_cast<std::size_t>(h * head_dim + d)]);
            }
        }

        args.inverse = true;
        rope::apply_interleaved(args, ctx.stream.get());
        ctx.sync();
        const auto back = q_dev.download();
        double max_abs = 0.0;
        for (std::size_t i = 0; i < back.size(); ++i) {
            max_abs = std::max(
                max_abs, static_cast<double>(std::abs(bf16_to_f32(back[i]) - bf16_to_f32(q_bf[i]))));
        }
        SEPPIA_TEST_CHECK(max_abs < 0.05);
    }

    std::vector<uint16_t> unrot_k(128u);
    for (auto& v : unrot_k) v = f32_to_bf16(static_cast<float>(rng.normal()));
    DeviceArray<uint16_t> unrot_dev(unrot_k);
    DeviceArray<uint16_t> prerot_dev(unrot_k);
    rope::Args pre_args{};
    pre_args.q = reinterpret_cast<__nv_bfloat16*>(prerot_dev.get());
    pre_args.q_heads = 1;
    pre_args.q_row_stride = 128;
    pre_args.rope_offset = 64;
    pre_args.tokens = 1;
    pre_args.pos_offset = 73;
    pre_args.params.theta = 160000.0f;
    pre_args.params.head_dim = 128;
    pre_args.params.rotary_dim = 64;
    rope::apply_interleaved(pre_args, ctx.stream.get());

    DeviceArray<uint8_t> k_good(80u);
    DeviceArray<uint8_t> k_mut(80u);
    attn::mla::RopeSpec rspec{.theta = 160000.0f, .rotary_dim = 64};
    attn::sparse_indexer::PackKArgs pk{};
    pk.k_unrot_bf16 = unrot_dev.get();
    pk.count = 1;
    pk.dst_offset = 0;
    pk.compress_ratio = 2;
    pk.cache_out = k_good.get();
    pk.rope = rspec;
    attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());
    pk.k_unrot_bf16 = prerot_dev.get();
    pk.cache_out = k_mut.get();
    attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(k_good.download() != k_mut.download());
}

void test_dual_branch_and_grouped_proj(GpuContext& ctx, bool fast) {
    Rng rng(3003ULL);
    const int q_heads = 64;
    const int head_dim = 512;
    const int pos = 73;
    const int ring_slots = 136;
    const int comp_rows = 12;

    std::vector<uint16_t> q_bf(static_cast<std::size_t>(q_heads) * head_dim);
    for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));

    std::vector<uint16_t> win_lat(static_cast<std::size_t>(pos + 1) * head_dim);
    for (auto& v : win_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));

    std::vector<uint16_t> comp_lat(static_cast<std::size_t>(comp_rows) * head_dim);
    for (auto& v : comp_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));

    std::vector<float> sink(static_cast<std::size_t>(q_heads), 2.5f);
    std::vector<int32_t> sel(512u, -1);
    for (int i = 0; i < comp_rows; ++i) sel[static_cast<std::size_t>(i)] = i;

    DeviceArray<uint16_t> q_dev(q_bf);
    DeviceArray<uint16_t> win_lat_dev(win_lat);
    DeviceArray<uint16_t> comp_lat_dev(comp_lat);
    DeviceArray<uint8_t> win_fp8(static_cast<std::size_t>(ring_slots) * 528u);
    DeviceArray<uint8_t> comp_fp4(static_cast<std::size_t>(comp_rows) * 288u);
    DeviceArray<uint8_t> win_fp16(static_cast<std::size_t>(ring_slots) * 1024u);
    DeviceArray<uint8_t> comp_fp16(static_cast<std::size_t>(comp_rows) * 1024u);
    DeviceArray<float> sink_dev(sink);
    DeviceArray<int32_t> sel_dev(sel);
    DeviceArray<uint16_t> out_tc(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceArray<uint16_t> out_split(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceArray<uint16_t> out_no_inv(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceArray<uint16_t> out_no_sink(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceArray<uint16_t> out_fp16(static_cast<std::size_t>(q_heads) * head_dim);

    attn::mla::pack_window_fp8(win_lat_dev.get(), pos + 1, 0, ring_slots, win_fp8.get(),
                               ctx.stream.get());
    attn::mla::pack_compressed_fp4(comp_lat_dev.get(), comp_rows, 0, comp_fp4.get(), nullptr, 64,
                                   ctx.stream.get());
    attn::mla::pack_window_fp16(win_lat_dev.get(), pos + 1, 0, ring_slots, win_fp16.get(),
                                ctx.stream.get());
    attn::mla::pack_compressed_fp16(comp_lat_dev.get(), comp_rows, 0, comp_fp16.get(), nullptr, 64,
                                    ctx.stream.get());

    attn::mla::DualBranchArgs da{};
    da.q_bf16 = q_dev.get();
    da.window_cache = win_fp8.get();
    da.compressed_cache = comp_fp4.get();
    da.selected_indices = sel_dev.get();
    da.attn_sink = sink_dev.get();
    da.out_bf16 = out_tc.get();
    da.batch = 1;
    da.q_heads = q_heads;
    da.head_dim = head_dim;
    da.rope_dim = 64;
    da.window_size = 128;
    da.ring_slots = ring_slots;
    da.max_selected = 512;
    da.compress_ratio = 2;
    da.pos_base = pos;
    da.compress_len = comp_rows;
    da.apply_inverse_rope = true;
    da.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = 64};
    da.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
    da.precision = attn::mla::PrecisionMode::fp16_tc;

    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.out_bf16 = out_split.get();
    da.precision = attn::mla::PrecisionMode::fp16_split;
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.out_bf16 = out_no_inv.get();
    da.precision = attn::mla::PrecisionMode::fp16_tc;
    da.apply_inverse_rope = false;
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.out_bf16 = out_no_sink.get();
    da.apply_inverse_rope = true;
    da.attn_sink = nullptr;
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.out_bf16 = out_fp16.get();
    da.window_cache = win_fp16.get();
    da.compressed_cache = comp_fp16.get();
    da.attn_sink = sink_dev.get();
    da.kv_format = attn::mla::LatentKvFormat::fp16;
    attn::mla::dual_branch_prefill(da, ctx.stream.get());
    ctx.sync();

    const auto h_tc = out_tc.download();
    const auto h_split = out_split.download();
    const auto h_no_inv = out_no_inv.download();
    const auto h_no_sink = out_no_sink.download();
    const auto h_fp16 = out_fp16.download();

    double diff_split = 0.0;
    double diff_inv = 0.0;
    double diff_sink = 0.0;
    double norm_tc = 0.0;
    for (std::size_t i = 0; i < h_tc.size(); ++i) {
        const double a = bf16_to_f32(h_tc[i]);
        const double b = bf16_to_f32(h_split[i]);
        const double c = bf16_to_f32(h_no_inv[i]);
        const double d = bf16_to_f32(h_no_sink[i]);
        SEPPIA_TEST_CHECK(std::isfinite(a) && std::isfinite(bf16_to_f32(h_fp16[i])));
        diff_split += (a - b) * (a - b);
        diff_inv += (a - c) * (a - c);
        diff_sink += (a - d) * (a - d);
        norm_tc += a * a;
    }
    SEPPIA_TEST_CHECK(std::sqrt(diff_split / std::max(norm_tc, 1e-12)) < 0.01);
    SEPPIA_TEST_CHECK(std::sqrt(diff_inv / std::max(norm_tc, 1e-12)) > 0.1);
    SEPPIA_TEST_CHECK(std::sqrt(diff_sink / std::max(norm_tc, 1e-12)) > 0.1);

    const std::vector<int> ms = fast ? std::vector<int>{0, 1, 3} : std::vector<int>{0, 1, 3, 17, 63, 65};
    const int groups = 4;
    const int g_in = 64;
    const int g_out = 32;
    std::vector<uint16_t> w_bf(static_cast<std::size_t>(groups) * g_out * g_in);
    for (auto& v : w_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.2));
    DeviceArray<uint16_t> w_dev(w_bf);
    weights::Dense wd{};
    wd.data = w_dev.get();
    wd.rows = groups * g_out;
    wd.cols = g_in;
    wd.format = weights::DenseFormat::bf16;

    for (int m : ms) {
        std::vector<uint16_t> x_bf(static_cast<std::size_t>(std::max(1, m)) * groups * g_in);
        for (auto& v : x_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.2));
        DeviceArray<uint16_t> x_dev(x_bf);
        DeviceArray<uint16_t> y_dev(static_cast<std::size_t>(std::max(1, m)) * groups * g_out);
        dense::GroupedProjArgs gp{};
        gp.x_bf16 = x_dev.get();
        gp.out_bf16 = y_dev.get();
        gp.weight = wd.data;
        gp.tokens = m;
        gp.groups = groups;
        gp.group_out = g_out;
        gp.group_in = g_in;
        gp.format = wd.format;
        dense::grouped_proj(gp, ctx.stream.get());
        ctx.sync();
        if (m == 0) continue;
        const auto y_h = y_dev.download();
        double max_abs = 0.0;
        for (int t = 0; t < m; ++t) {
            for (int g = 0; g < groups; ++g) {
                for (int r = 0; r < g_out; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < g_in; ++k) {
                        ref += static_cast<double>(bf16_to_f32(
                                   x_bf[static_cast<std::size_t>((t * groups + g) * g_in + k)])) *
                               static_cast<double>(bf16_to_f32(
                                   w_bf[static_cast<std::size_t>((g * g_out + r) * g_in + k)]));
                    }
                    const double got = bf16_to_f32(
                        y_h[static_cast<std::size_t>((t * groups + g) * g_out + r)]);
                    max_abs = std::max(max_abs, std::abs(got - ref));
                }
            }
        }
        SEPPIA_TEST_CHECK(max_abs < 0.05);
    }
}

void test_sparse_indexer_edges_and_graphs(GpuContext& ctx, bool fast) {
    Rng rng(4004ULL);
    const int heads = 32;
    const int hd = 128;
    const int topk = 512;

    std::vector<uint16_t> iq_bf(static_cast<std::size_t>(heads) * hd);
    for (auto& v : iq_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
    std::vector<float> iw(static_cast<std::size_t>(heads), 1.0f);
    DeviceArray<uint16_t> iq_dev(iq_bf);
    DeviceArray<float> iw_dev(iw);

    const int max_comp = fast ? 600 : 16500;
    DeviceArray<uint8_t> ik_dev(static_cast<std::size_t>(max_comp) * 80u);
    std::vector<uint16_t> k_tmp(static_cast<std::size_t>(std::min(max_comp, 1024)) * hd);
    for (auto& v : k_tmp) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
    DeviceArray<uint16_t> k_tmp_dev(k_tmp);
    attn::mla::RopeSpec rspec{.theta = 160000.0f, .rotary_dim = 64};
    for (int off = 0; off < max_comp; off += 1024) {
        const int n = std::min(1024, max_comp - off);
        attn::sparse_indexer::PackKArgs pk{};
        pk.k_unrot_bf16 = k_tmp_dev.get();
        pk.count = n;
        pk.dst_offset = off;
        pk.compress_ratio = 2;
        pk.cache_out = ik_dev.get();
        pk.rope = rspec;
        attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());
    }

    DeviceArray<int32_t> out_idx(static_cast<std::size_t>(topk));
    DeviceArray<float> scores_ws(static_cast<std::size_t>(max_comp));

    const std::vector<int> lens =
        fast ? std::vector<int>{0, 1, 63, 64, 65, 511, 512, 513}
             : std::vector<int>{0, 1, 63, 64, 65, 511, 512, 513, 16384, 16385};
    for (int clen : lens) {
        attn::sparse_indexer::SelectArgs sa{};
        sa.iq_bf16 = iq_dev.get();
        sa.iw_f32 = iw_dev.get();
        sa.ik_cache = ik_dev.get();
        sa.scratch_scores = scores_ws.get();
        sa.out_indices = out_idx.get();
        sa.tokens = 1;
        sa.pos_base = std::max(0, clen * 2);
        sa.compress_len = clen;
        sa.compress_ratio = 2;
        sa.top_k = topk;
        sa.scratch_stride = max_comp;
        sa.mode = (clen > 16384) ? attn::sparse_indexer::IndexMode::level2
                                 : attn::sparse_indexer::IndexMode::level1;
        attn::sparse_indexer::score_and_select(sa, ctx.stream.get());
        ctx.sync();
        const auto got = out_idx.download();
        if (clen == 0) {
            for (int32_t v : got) SEPPIA_TEST_EQ(v, -1);
        } else {
            int valid = 0;
            int32_t prev = -1;
            for (int32_t v : got) {
                if (v >= 0) {
                    SEPPIA_TEST_CHECK(v < clen);
                    SEPPIA_TEST_CHECK(v > prev);
                    prev = v;
                    ++valid;
                }
            }
            SEPPIA_TEST_EQ(valid, std::min(clen, topk));
        }
    }

    DeviceArray<int32_t> graph_out(static_cast<std::size_t>(topk));
    for (int clen : (fast ? std::vector<int>{510, 520} : std::vector<int>{510, 520, 16400})) {
        attn::sparse_indexer::SelectArgs sa{};
        sa.iq_bf16 = iq_dev.get();
        sa.iw_f32 = iw_dev.get();
        sa.ik_cache = ik_dev.get();
        sa.scratch_scores = scores_ws.get();
        sa.out_indices = out_idx.get();
        sa.tokens = 1;
        sa.pos_base = clen * 2;
        sa.compress_len = clen;
        sa.compress_ratio = 2;
        sa.top_k = topk;
        sa.scratch_stride = max_comp;
        sa.mode = (clen > 16384) ? attn::sparse_indexer::IndexMode::level2
                                 : attn::sparse_indexer::IndexMode::level1;
        attn::sparse_indexer::score_and_select(sa, ctx.stream.get());
        ctx.sync();
        const auto eager = out_idx.download();

        sa.out_indices = graph_out.get();
        cuda::Graph g;
        g.capture(ctx.stream.get(), [&]() {
            attn::sparse_indexer::score_and_select(sa, ctx.stream.get());
        });
        g.instantiate(ctx.stream.get());
        g.launch(ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(graph_out.download() == eager);
    }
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
    test_pack_oracles(ctx);
    test_interleaved_rope_and_indexer_pitfall(ctx);
    test_dual_branch_and_grouped_proj(ctx, fast);
    test_sparse_indexer_edges_and_graphs(ctx, fast);
    vram.check_clean("kernels_mla_dual_branch");
    std::printf("[PASS] kernels_mla_dual_branch\n");
    return 0;
}
