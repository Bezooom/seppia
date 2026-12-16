#include "l0_common.h"

#include "core/graph.h"
#include "kernels/attn/mla.h"
#include "kernels/norm/norm.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/dspark.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::models::deepseek;
using namespace seppia::test::l0;

namespace {

void test_markov_conf_and_gumbel(GpuContext& ctx, bool fast) {
    const int vocab = fast ? 1024 : 8192;
    const int hidden = fast ? 256 : 5120;
    const int rank = 256;
    const int n_out = 4;

    Rng rng(7001ULL);
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    for (auto& v : logits) v = static_cast<float>(rng.normal() * 1.5);
    std::vector<uint16_t> w1(static_cast<std::size_t>(vocab) * rank);
    std::vector<uint16_t> w2(static_cast<std::size_t>(vocab) * rank);
    for (auto& v : w1) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.05));
    for (auto& v : w2) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.05));

    const int32_t prev_tok = 42;
    DeviceArray<int32_t> prev_dev(std::vector<int32_t>{prev_tok});
    DeviceArray<float> logits_dev(logits);
    DeviceArray<uint16_t> w1_dev(w1);
    DeviceArray<uint16_t> w2_dev(w2);
    DeviceArray<uint16_t> feat_dev(static_cast<std::size_t>(rank));

    dk::markov_adjust_logits(logits_dev.get(), prev_dev.get(),
                             reinterpret_cast<const __nv_bfloat16*>(w1_dev.get()),
                             reinterpret_cast<const __nv_bfloat16*>(w2_dev.get()), vocab, rank,
                             reinterpret_cast<__nv_bfloat16*>(feat_dev.get()), ctx.stream.get());
    ctx.sync();
    const auto got_logits = logits_dev.download();
    double max_m_err = 0.0;
    for (int v = 0; v < std::min(vocab, 64); ++v) {
        double dot = 0.0;
        for (int r = 0; r < rank; ++r) {
            dot += static_cast<double>(bf16_to_f32(w1[static_cast<std::size_t>(v) * rank + r])) *
                   static_cast<double>(bf16_to_f32(w2[static_cast<std::size_t>(prev_tok) * rank + r]));
        }
        max_m_err = std::max(max_m_err, std::abs(static_cast<double>(got_logits[static_cast<std::size_t>(v)]) -
                                                 (static_cast<double>(logits[static_cast<std::size_t>(v)]) + dot)));
    }
    SEPPIA_TEST_CHECK(max_m_err < 1e-3);

    std::vector<uint16_t> hcout_pre(static_cast<std::size_t>(n_out) * hidden);
    for (auto& v : hcout_pre) v = f32_to_bf16(static_cast<float>(rng.normal() * 3.5));
    std::vector<uint16_t> mfeat(static_cast<std::size_t>(n_out) * rank);
    for (auto& v : mfeat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.2));
    std::vector<uint16_t> conf_w(static_cast<std::size_t>(hidden + rank));
    for (auto& v : conf_w) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.08));
    std::vector<float> norm_w(static_cast<std::size_t>(hidden), 1.0f);

    DeviceArray<uint16_t> hpre_dev(hcout_pre);
    DeviceArray<uint16_t> hpost_dev(static_cast<std::size_t>(n_out) * hidden);
    DeviceArray<float> norm_w_dev(norm_w);
    DeviceArray<uint16_t> mfeat_dev(mfeat);
    DeviceArray<uint16_t> conf_w_dev(conf_w);
    DeviceArray<float> conf_pre_dev(static_cast<std::size_t>(n_out));
    DeviceArray<float> conf_post_dev(static_cast<std::size_t>(n_out));

    kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(hpre_dev.get()),
                            norm_w_dev.get(), n_out, hidden, 1e-6f,
                            reinterpret_cast<__nv_bfloat16*>(hpost_dev.get()), ctx.stream.get());
    dk::eval_conf_pre_norm(reinterpret_cast<const __nv_bfloat16*>(hpre_dev.get()),
                           reinterpret_cast<const __nv_bfloat16*>(mfeat_dev.get()),
                           reinterpret_cast<const __nv_bfloat16*>(conf_w_dev.get()), hidden, rank,
                           n_out, conf_pre_dev.get(), ctx.stream.get());
    dk::eval_conf_pre_norm(reinterpret_cast<const __nv_bfloat16*>(hpost_dev.get()),
                           reinterpret_cast<const __nv_bfloat16*>(mfeat_dev.get()),
                           reinterpret_cast<const __nv_bfloat16*>(conf_w_dev.get()), hidden, rank,
                           n_out, conf_post_dev.get(), ctx.stream.get());
    ctx.sync();

    const auto c_pre = conf_pre_dev.download();
    const auto c_post = conf_post_dev.download();
    double mut_diff = 0.0;
    for (int r = 0; r < n_out; ++r) {
        double dot = 0.0;
        for (int d = 0; d < hidden; ++d) {
            dot += static_cast<double>(bf16_to_f32(hcout_pre[static_cast<std::size_t>(r) * hidden + d])) *
                   static_cast<double>(bf16_to_f32(conf_w[static_cast<std::size_t>(d)]));
        }
        for (int d = 0; d < rank; ++d) {
            dot += static_cast<double>(bf16_to_f32(mfeat[static_cast<std::size_t>(r) * rank + d])) *
                   static_cast<double>(bf16_to_f32(conf_w[static_cast<std::size_t>(hidden + d)]));
        }
        const double ref = 1.0 / (1.0 + std::exp(-dot));
        SEPPIA_TEST_CHECK(std::abs(static_cast<double>(c_pre[static_cast<std::size_t>(r)]) - ref) < 5e-4);
        mut_diff += std::abs(c_pre[static_cast<std::size_t>(r)] - c_post[static_cast<std::size_t>(r)]);
    }
    SEPPIA_TEST_CHECK(mut_diff > 0.05);

    DeviceArray<int32_t> out_tok(4u);
    DeviceArray<int32_t> sparse_ids(4u * 64u);
    DeviceArray<float> sparse_probs(4u * 64u);
    dk::sample_sparse_gumbel(logits_dev.get(), vocab, 0, 64, 0.8f, 9999ULL, 10, out_tok.get(),
                             sparse_ids.get(), sparse_probs.get(), ctx.stream.get());
    ctx.sync();
    const auto sids = sparse_ids.download();
    const auto sprobs = sparse_probs.download();
    const auto toks = out_tok.download();
    bool sampled_in_topk = false;
    float psum = 0.0f;
    for (int i = 0; i < 64; ++i) {
        SEPPIA_TEST_CHECK(sids[static_cast<std::size_t>(i)] >= 0 &&
                         sids[static_cast<std::size_t>(i)] < vocab);
        SEPPIA_TEST_CHECK(sprobs[static_cast<std::size_t>(i)] >= 0.0f);
        psum += sprobs[static_cast<std::size_t>(i)];
        if (sids[static_cast<std::size_t>(i)] == toks[0]) sampled_in_topk = true;
    }
    SEPPIA_TEST_CHECK(sampled_in_topk);
    SEPPIA_TEST_CHECK(psum > 0.0f && psum <= 1.001f);
}

void test_compress_rollback_and_tap_ring(GpuContext& ctx) {
    Rng rng(8002ULL);
    const int dim = 512;
    std::vector<float> gate_w(static_cast<std::size_t>(dim), 0.1f);
    std::vector<float> norm_w(static_cast<std::size_t>(dim), 1.0f);
    DeviceArray<float> gate_dev(gate_w);
    DeviceArray<float> norm_dev(norm_w);

    std::vector<uint16_t> seq_lat(10u * dim);
    for (auto& v : seq_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));
    DeviceArray<uint16_t> seq_dev(seq_lat);

    DeviceArray<float> st_kv_a(static_cast<std::size_t>(dim));
    DeviceArray<float> st_sc_a(1u);
    DeviceArray<int32_t> st_v_a(1u);
    DeviceArray<uint8_t> comp_a(8u * 288u);

    DeviceArray<float> st_kv_b(static_cast<std::size_t>(dim));
    DeviceArray<float> st_sc_b(1u);
    DeviceArray<int32_t> st_v_b(1u);
    DeviceArray<uint8_t> comp_b(8u * 288u);
    DeviceArray<uint16_t> scratch_out(8u * dim);
    DeviceArray<float> scratch_kv(static_cast<std::size_t>(dim));
    DeviceArray<float> scratch_sc(1u);
    DeviceArray<int32_t> scratch_v(1u);

    kernels::attn::mla::CompressState csa{st_kv_a.get(), st_sc_a.get(), st_v_a.get(), dim};
    kernels::attn::mla::CompressState csb{st_kv_b.get(), st_sc_b.get(), st_v_b.get(), dim};

    kernels::attn::mla::compress_window_commit(seq_dev.get(), 5, nullptr, 2, gate_dev.get(),
                                               norm_dev.get(), 1e-6f, csa, 0, nullptr, nullptr,
                                               comp_a.get(), nullptr, 64,
                                               kernels::attn::mla::LatentKvFormat::fp8_fp4,
                                               ctx.stream.get());

    kernels::attn::mla::compress_window(seq_dev.get(), 8, 2, gate_dev.get(), norm_dev.get(), 1e-6f,
                                        csb, scratch_out.get(), scratch_kv.get(), scratch_sc.get(),
                                        scratch_v.get(), ctx.stream.get());
    kernels::attn::mla::compress_window_commit(seq_dev.get(), 3, nullptr, 2, gate_dev.get(),
                                               norm_dev.get(), 1e-6f, csb, 0, nullptr, nullptr,
                                               comp_b.get(), nullptr, 64,
                                               kernels::attn::mla::LatentKvFormat::fp8_fp4,
                                               ctx.stream.get());
    kernels::attn::mla::compress_window_commit(
        seq_dev.get() + 3u * dim, 2, nullptr, 2, gate_dev.get(), norm_dev.get(), 1e-6f, csb, 1,
        nullptr, nullptr, comp_b.get(), nullptr, 64, kernels::attn::mla::LatentKvFormat::fp8_fp4,
        ctx.stream.get());
    ctx.sync();

    SEPPIA_TEST_CHECK(comp_a.download() == comp_b.download());
    SEPPIA_TEST_CHECK(st_v_a.download() == st_v_b.download());

    const int row_elems = 3 * 128;
    DeviceArray<uint16_t> ring(static_cast<std::size_t>(k_dspark_tap_ring_rows) * row_elems);
    DeviceArray<uint16_t> out_lin(static_cast<std::size_t>(row_elems));
    std::vector<uint16_t> src_rows(5u * row_elems);
    for (std::size_t i = 0; i < src_rows.size(); ++i) {
        src_rows[i] = f32_to_bf16(static_cast<float>((i % 31) + 1));
    }
    DeviceArray<uint16_t> src_dev(src_rows);

    for (int round = 0; round < 16; ++round) {
        const int base_pos = 133 + round;
        dk::copy_tap_rows_to_ring(reinterpret_cast<const __nv_bfloat16*>(src_dev.get()),
                                  reinterpret_cast<__nv_bfloat16*>(ring.get()),
                                  base_pos % k_dspark_tap_ring_rows, 5, row_elems,
                                  k_dspark_tap_ring_rows, ctx.stream.get());
        dk::copy_ring_to_linear(reinterpret_cast<const __nv_bfloat16*>(ring.get()),
                                reinterpret_cast<__nv_bfloat16*>(out_lin.get()),
                                (base_pos + 2) % k_dspark_tap_ring_rows, 1, row_elems,
                                k_dspark_tap_ring_rows, ctx.stream.get());
    }
    ctx.sync();
    const auto lin_h = out_lin.download();
    for (int i = 0; i < row_elems; ++i) {
        SEPPIA_TEST_EQ(lin_h[static_cast<std::size_t>(i)],
                       src_rows[static_cast<std::size_t>(2 * row_elems + i)]);
    }

    std::vector<int32_t> active_map(32);
    for (int i = 0; i < 32; ++i) active_map[static_cast<std::size_t>(i)] = i * 3 + 1;
    std::vector<int32_t> local_idx = {0, 5, 17, 31};
    DeviceArray<int32_t> map_dev(active_map);
    DeviceArray<int32_t> loc_dev(local_idx);
    DeviceArray<int32_t> glob_dev(4u);
    dk::remap_expert_indices(loc_dev.get(), map_dev.get(), 4, glob_dev.get(), ctx.stream.get());
    ctx.sync();
    const auto glob_h = glob_dev.download();
    for (int i = 0; i < 4; ++i) {
        SEPPIA_TEST_EQ(glob_h[static_cast<std::size_t>(i)],
                       active_map[static_cast<std::size_t>(local_idx[static_cast<std::size_t>(i)])]);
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
    test_markov_conf_and_gumbel(ctx, fast);
    test_compress_rollback_and_tap_ring(ctx);
    vram.check_clean("kernels_deepseek_dspark");
    std::printf("[PASS] kernels_deepseek_dspark\n");
    return 0;
}
