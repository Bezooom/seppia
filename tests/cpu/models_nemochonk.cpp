#include "core/convert.h"
#include "gguf_writer.h"
#include "image/image.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/registry.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/load_host.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/probe.h"
#include "models/nemochonk/prompt.h"
#include "nemochonk_chat_fixture.h"
#include "seppia/kv.h"
#include "test_chat_format.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
namespace nc = seppia::models::nemochonk;

void test_schedule_parsing() {
    const nc::Schedule nano = nc::parse_hybrid_pattern(nc::k_nano_pattern);
    SEPPIA_TEST_EQ(nano.num_blocks(), 40);
    SEPPIA_TEST_EQ(nano.num_gdp, 32);
    SEPPIA_TEST_EQ(nano.num_dsa, 8);
    SEPPIA_TEST_EQ(nano.num_moe, 28);
    SEPPIA_TEST_EQ(nano.num_dense_ffn, 4);
    SEPPIA_TEST_EQ(nano.blocks[0].mixer, nc::MixerKind::gdp);
    SEPPIA_TEST_EQ(nano.blocks[0].ffn, nc::FfnKind::dense);
    SEPPIA_TEST_EQ(nano.blocks[2].mixer, nc::MixerKind::gdp);
    SEPPIA_TEST_EQ(nano.blocks[2].ffn, nc::FfnKind::none);
    SEPPIA_TEST_EQ(nano.blocks[3].mixer, nc::MixerKind::dsa);
    SEPPIA_TEST_EQ(nano.blocks[3].ffn, nc::FfnKind::moe);

    const nc::Schedule flash = nc::parse_hybrid_pattern(nc::k_flash_pattern);
    SEPPIA_TEST_EQ(flash.num_blocks(), 52);
    SEPPIA_TEST_EQ(flash.num_gdp, 40);
    SEPPIA_TEST_EQ(flash.num_dsa, 12);

    SEPPIA_TEST_THROWS(nc::parse_hybrid_pattern(""), std::invalid_argument);
    SEPPIA_TEST_THROWS(nc::parse_hybrid_pattern("-M"), std::invalid_argument);
    SEPPIA_TEST_THROWS(nc::parse_hybrid_pattern("M--"), std::invalid_argument);
    SEPPIA_TEST_THROWS(nc::parse_hybrid_pattern("MX"), std::invalid_argument);

    const std::vector<uint64_t> kv_arr{0, 0, 1, 0};
    const std::vector<uint64_t> ffn_arr{12288, 0, 0, 12288};
    const std::vector<uint64_t> exp_arr{0, 4096, 4096, 0};
    const nc::Schedule from_gguf = nc::schedule_from_gguf_arrays(4, kv_arr, ffn_arr, exp_arr);
    SEPPIA_TEST_EQ(from_gguf.pattern, std::string("M-ME*EM-"));
    SEPPIA_TEST_EQ(from_gguf.num_gdp, 3);
    SEPPIA_TEST_EQ(from_gguf.num_dsa, 1);
    SEPPIA_TEST_EQ(from_gguf.num_moe, 2);
    SEPPIA_TEST_EQ(from_gguf.num_dense_ffn, 2);
}

void test_arch_validation_and_helpers() {
    nc::ArchConfig good{};
    good.base = nc::default_nano_model_config();
    good.schedule = nc::parse_hybrid_pattern(nc::k_nano_pattern);
    nc::validate_arch_config(good);

    {
        nc::ArchConfig bad = good;
        bad.base.hc_count = 4;
        SEPPIA_TEST_THROWS(nc::validate_arch_config(bad), std::invalid_argument);
    }
    {
        nc::ArchConfig bad = good;
        bad.num_householder = 2;
        SEPPIA_TEST_THROWS(nc::validate_arch_config(bad), std::invalid_argument);
    }
    {
        nc::ArchConfig bad = good;
        bad.act_clamp = 8.0f;
        SEPPIA_TEST_THROWS(nc::validate_arch_config(bad), std::invalid_argument);
    }
    {
        nc::ArchConfig bad = good;
        bad.mtp.enabled = true;
        bad.mtp.index_share_for_mtp_iteration = true;
        SEPPIA_TEST_THROWS(nc::validate_arch_config(bad), std::invalid_argument);
    }

    SEPPIA_TEST_CHECK(nc::is_supported_kv_format(kv::Format::bf16));
    SEPPIA_TEST_CHECK(nc::is_supported_kv_format(kv::Format::fp8));
    SEPPIA_TEST_CHECK(nc::is_supported_kv_format(kv::Format::int8));
    SEPPIA_TEST_CHECK(nc::is_supported_kv_format(kv::Format::seal4));
    SEPPIA_TEST_CHECK(!nc::is_supported_kv_format(kv::Format::k8v4));
    SEPPIA_TEST_CHECK(!nc::is_supported_kv_format(kv::Format::tq4));
    SEPPIA_TEST_THROWS(nc::require_kv_format(kv::Format::k8v4), std::invalid_argument);

    SEPPIA_TEST_EQ(nc::adaptive_mtp_depth(3, 65536, false), 3);
    SEPPIA_TEST_EQ(nc::adaptive_mtp_depth(3, 131072, false), 2);
    SEPPIA_TEST_EQ(nc::adaptive_mtp_depth(3, 262144, false), 0);
    SEPPIA_TEST_EQ(nc::adaptive_mtp_depth(3, 262144, true), 3);

    const image::GridSpec gs = nc::vision_grid_spec();
    SEPPIA_TEST_EQ(gs.tile_px, 28);
    SEPPIA_TEST_EQ(gs.row_extra_tokens, 1);
    SEPPIA_TEST_EQ(gs.max_side_px, 1540);
    SEPPIA_TEST_EQ(gs.resize_policy, image::ResizePolicy::max_side_deferred_f32);
}

void test_load_host_conversions() {
    {
        const std::array<float, 3> logits{0.0f, 1.0f, -1.0f};
        std::array<float, 3> rd{};
        std::array<float, 3> wr{};
        std::array<float, 3> mx{};
        nc::wide_read_from_logit(logits.data(), rd.data(), 3);
        nc::wide_write_from_logit(logits.data(), wr.data(), 3);
        nc::wide_mix_from_retention_logit(logits.data(), mx.data(), 3, 0.1f);
        SEPPIA_TEST_NEAR(rd[0], 0.5f, 1e-6f);
        SEPPIA_TEST_NEAR(wr[0], 1.0f, 1e-6f);
        SEPPIA_TEST_NEAR(mx[0], 0.95f, 1e-6f);
        SEPPIA_TEST_CHECK(mx[1] > 0.95f && mx[1] <= 1.0f);
        SEPPIA_TEST_CHECK(mx[2] >= 0.9f && mx[2] < 0.95f);
    }
    {
        const std::array<float, 9> diag{0.91f, 0.0f, 0.0f, 0.0f, 0.95f, 0.0f, 0.0f, 0.0f, 0.99f};
        std::array<float, 3> d{};
        nc::wide_mix_from_gguf_matrix(diag.data(), d.data());
        SEPPIA_TEST_NEAR(d[0], 0.91f, 1e-6f);
        SEPPIA_TEST_NEAR(d[1], 0.95f, 1e-6f);
        SEPPIA_TEST_NEAR(d[2], 0.99f, 1e-6f);

        const std::array<float, 9> bad{0.91f, 0.05f, 0.0f, 0.0f, 0.95f, 0.0f, 0.0f, 0.0f, 0.99f};
        SEPPIA_TEST_THROWS(nc::wide_mix_from_gguf_matrix(bad.data(), d.data()),
                           std::runtime_error);
    }
    {
        const int h = 2;
        const int r = 3;
        const int hd = 2;
        const int cols = 2;
        std::vector<float> src(static_cast<std::size_t>(h * r * hd * cols));
        for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i + 1);
        std::vector<float> dst(src.size(), 0.0f);
        nc::reorder_updates_f32(src.data(), dst.data(), h, r, hd, cols);
        for (int u = 0; u < r; ++u) {
            for (int hi = 0; hi < h; ++hi) {
                for (int d = 0; d < hd; ++d) {
                    const std::size_t s_row =
                        static_cast<std::size_t>(((hi * r) + u) * hd + d) * cols;
                    const std::size_t d_row =
                        static_cast<std::size_t>(((u * h) + hi) * hd + d) * cols;
                    for (int c = 0; c < cols; ++c) {
                        SEPPIA_TEST_NEAR(dst[d_row + c], src[s_row + c], 1e-6f);
                    }
                }
            }
        }
    }
    {
        const std::array<float, 2> alog{0.0f, 1.0f};
        std::array<float, 2> out{};
        nc::gdp_neg_exp_a_log(alog.data(), out.data(), 2);
        SEPPIA_TEST_NEAR(out[0], -1.0f, 1e-6f);
        SEPPIA_TEST_NEAR(out[1], -std::exp(1.0f), 1e-5f);
    }
    {
        std::vector<uint16_t> w_bf16(32);
        for (int i = 0; i < 32; ++i) w_bf16[static_cast<std::size_t>(i)] = seppia::f32_to_bf16(0.25f * (i - 16));
        const float qscale = 2.0f;
        std::vector<uint8_t> fp8(32);
        uint8_t e8m0 = 0;
        nc::quantize_bf16_mxfp8(w_bf16.data(), &qscale, fp8.data(), &e8m0, 1, 32);
        SEPPIA_TEST_CHECK(e8m0 != 0);
        std::vector<uint16_t> rt(32);
        const float eff_scale = seppia::ue8m0_to_f32(e8m0);
        nc::dequant_f8_e4m3_to_bf16(fp8.data(), &eff_scale, rt.data(), 1, 32);
        for (int i = 0; i < 32; ++i) {
            const float ref = seppia::bf16_to_f32(w_bf16[static_cast<std::size_t>(i)]);
            const float got = seppia::bf16_to_f32(rt[static_cast<std::size_t>(i)]);
            SEPPIA_TEST_CHECK(std::fabs(got - ref) <= 0.35f);
        }
        std::vector<uint8_t> fp8_online(32);
        uint8_t e8m0_online = 0;
        nc::quantize_bf16_mxfp8(w_bf16.data(), nullptr, fp8_online.data(), &e8m0_online, 1, 32);
        SEPPIA_TEST_CHECK(e8m0_online != 0);
    }
    {
        std::vector<uint8_t> w_u8(16, 0x21u);
        const uint8_t scale = 127u;
        std::array<uint8_t, 17> blk{};
        nc::repack_mxfp4_even_odd_to_split_half(w_u8.data(), &scale, blk.data(), 1, 32);
        SEPPIA_TEST_EQ(blk[0], 127u);
        for (int i = 0; i < 16; ++i) {
            const uint8_t want = (i & 1) ? 0x22u : 0x11u;
            SEPPIA_TEST_EQ(blk[1 + i], want);
        }
    }
    {
        auto dequant_q6_k_ref = [](const uint8_t* src, int rows, int cols, std::vector<float>& out) {
            out.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
            const int nb = (rows * cols) / 256;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<std::size_t>(b) * 210u;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk + 208, sizeof(uint16_t));
                const float d = seppia::f16_to_f32(d_bits);
                float* y = out.data() + static_cast<std::size_t>(b) * 256u;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 =
                            static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 =
                            static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 =
                            static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 =
                            static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[n + l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        y[n + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        y[n + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        y[n + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
        };

        constexpr int k_rows = 4;
        constexpr int k_cols = 512;
        std::vector<float> src_f32(k_rows * k_cols, 0.0f);
        std::vector<uint16_t> src_bf16(k_rows * k_cols, 0u);
        for (int r = 0; r < k_rows; ++r) {
            for (int c = 0; c < k_cols; ++c) {
                const float v = (r == 3) ? 0.0f : std::sin(0.13f * static_cast<float>(r * k_cols + c)) *
                                                      (0.25f + 0.75f * static_cast<float>(c % 17) / 16.0f);
                src_f32[static_cast<std::size_t>(r * k_cols + c)] = v;
                src_bf16[static_cast<std::size_t>(r * k_cols + c)] = seppia::f32_to_bf16(v);
            }
        }

        const std::size_t q6_bytes = static_cast<std::size_t>(k_rows * (k_cols / 256)) * 210u;
        std::vector<uint8_t> q6_from_f32(q6_bytes);
        std::vector<uint8_t> q6_from_bf16(q6_bytes);
        nc::pack_f32_to_q6_k_host(src_f32.data(), q6_from_f32.data(), k_rows, k_cols);
        nc::pack_bf16_to_q6_k_host(src_bf16.data(), q6_from_bf16.data(), k_rows, k_cols);

        std::vector<float> rt_f32;
        std::vector<float> rt_bf16;
        dequant_q6_k_ref(q6_from_f32.data(), k_rows, k_cols, rt_f32);
        dequant_q6_k_ref(q6_from_bf16.data(), k_rows, k_cols, rt_bf16);

        double sq_err = 0.0;
        float max_err = 0.0f;
        for (std::size_t i = 0; i < src_f32.size(); ++i) {
            const float e1 = std::fabs(rt_f32[i] - src_f32[i]);
            const float e2 = std::fabs(rt_bf16[i] - seppia::bf16_to_f32(src_bf16[i]));
            max_err = std::max({max_err, e1, e2});
            sq_err += static_cast<double>(e1) * static_cast<double>(e1);
            if (i >= static_cast<std::size_t>(3 * k_cols)) {
                SEPPIA_TEST_NEAR(rt_f32[i], 0.0f, 1e-7f);
            }
        }
        const double rmse = std::sqrt(sq_err / static_cast<double>(src_f32.size()));
        SEPPIA_TEST_CHECK(rmse < 0.015);
        SEPPIA_TEST_CHECK(max_err < 0.06f);

        const std::size_t n_q8 = static_cast<std::size_t>(k_rows * k_cols) / 32u;
        std::vector<uint8_t> src_q8(n_q8 * 34u, 0u);
        for (std::size_t g = 0; g < n_q8; ++g) {
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(src_f32[g * 32u + k]));
            const float d = amax / 127.0f;
            const uint16_t d_f16 = seppia::f32_to_f16(d);
            uint8_t* dst = src_q8.data() + g * 34u;
            std::memcpy(dst, &d_f16, sizeof(uint16_t));
            const float inv_d = (d > 0.0f) ? (1.0f / seppia::f16_to_f32(d_f16)) : 0.0f;
            for (int k = 0; k < 32; ++k) {
                dst[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(
                    std::clamp(static_cast<int>(std::lrint(src_f32[g * 32u + k] * inv_d)), -127, 127)));
            }
        }
        std::vector<uint8_t> q6_from_q8(q6_bytes);
        nc::pack_q8_0_to_q6_k_host(src_q8.data(), q6_from_q8.data(), k_rows, k_cols);
        std::vector<float> rt_q8;
        dequant_q6_k_ref(q6_from_q8.data(), k_rows, k_cols, rt_q8);
        double sq_err_q8 = 0.0;
        for (std::size_t i = 0; i < src_f32.size(); ++i) {
            const double e = static_cast<double>(rt_q8[i] - src_f32[i]);
            sq_err_q8 += e * e;
        }
        SEPPIA_TEST_CHECK(std::sqrt(sq_err_q8 / static_cast<double>(src_f32.size())) < 0.02);

        SEPPIA_TEST_THROWS(nc::pack_f32_to_q6_k_host(src_f32.data(), q6_from_f32.data(), 1, 128),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS(nc::pack_bf16_to_q6_k_host(nullptr, q6_from_bf16.data(), 1, 256),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS(nc::pack_q8_0_to_q6_k_host(src_q8.data(), nullptr, 1, 256),
                           std::invalid_argument);

        std::vector<float> nan_row(256, 0.0f);
        nan_row[17] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> one_blk(210u);
        SEPPIA_TEST_THROWS(nc::pack_f32_to_q6_k_host(nan_row.data(), one_blk.data(), 1, 256),
                           std::invalid_argument);
        nan_row[17] = std::numeric_limits<float>::infinity();
        SEPPIA_TEST_THROWS(nc::pack_f32_to_q6_k_host(nan_row.data(), one_blk.data(), 1, 256),
                           std::invalid_argument);

        std::vector<uint8_t> nan_q8(8u * 34u, 0u);
        const uint16_t f16_nan = 0x7E00u;
        std::memcpy(nan_q8.data(), &f16_nan, sizeof(uint16_t));
        SEPPIA_TEST_THROWS(nc::pack_q8_0_to_q6_k_host(nan_q8.data(), one_blk.data(), 1, 256),
                           std::invalid_argument);

        std::vector<float> huge_row(256, 1e8f);
        nc::pack_f32_to_q6_k_host(huge_row.data(), one_blk.data(), 1, 256);
        std::vector<float> rt_huge;
        dequant_q6_k_ref(one_blk.data(), 1, 256, rt_huge);
        for (float v : rt_huge) {
            SEPPIA_TEST_CHECK(std::isfinite(v));
        }

        std::vector<uint8_t> mt_bf16(q6_bytes, 0u);
        std::vector<uint8_t> mt_q8(q6_bytes, 0u);
        const std::size_t row_q6_bytes = static_cast<std::size_t>(k_cols / 256) * 210u;
        const std::size_t row_q8_bytes = static_cast<std::size_t>(k_cols / 32) * 34u;
        std::vector<std::thread> threads;
        threads.reserve(k_rows);
        for (int r = 0; r < k_rows; ++r) {
            threads.emplace_back([&, r]() {
                nc::pack_bf16_to_q6_k_host(
                    src_bf16.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k_cols),
                    mt_bf16.data() + static_cast<std::size_t>(r) * row_q6_bytes, 1, k_cols);
                nc::pack_q8_0_to_q6_k_host(
                    src_q8.data() + static_cast<std::size_t>(r) * row_q8_bytes,
                    mt_q8.data() + static_cast<std::size_t>(r) * row_q6_bytes, 1, k_cols);
            });
        }
        for (std::thread& th : threads) th.join();
        SEPPIA_TEST_CHECK(mt_bf16 == q6_from_bf16);
        SEPPIA_TEST_CHECK(mt_q8 == q6_from_q8);
    }
}

void test_names_and_probe() {
    const nc::Schedule sched = nc::parse_hybrid_pattern(nc::k_nano_pattern);
    const auto m0 = nc::map_safetensors_key("layers.0.attention.wq.weight", sched);
    SEPPIA_TEST_CHECK(m0.has_value());
    SEPPIA_TEST_EQ(m0->canonical, std::string("blk.0.attn_q.weight"));
    SEPPIA_TEST_EQ(m0->block_idx, 0);

    const auto m_head = nc::map_safetensors_key("wide_residual_readout.read_logit", sched);
    SEPPIA_TEST_CHECK(m_head.has_value());
    SEPPIA_TEST_EQ(m_head->canonical, std::string("hc_head_read.weight"));

    SEPPIA_TEST_CHECK(nc::is_bf16_excluded_from_mxfp8("token_embd.weight"));
    SEPPIA_TEST_CHECK(nc::is_bf16_excluded_from_mxfp8("output.weight"));
    SEPPIA_TEST_CHECK(nc::is_bf16_excluded_from_mxfp8("blk.3.ffn_gate_inp.weight"));
    SEPPIA_TEST_CHECK(nc::is_bf16_excluded_from_mxfp8("blk.3.indexer.proj.weight"));
    SEPPIA_TEST_CHECK(nc::is_bf16_excluded_from_mxfp8("blk.0.attn_gate.weight", true, true));
    SEPPIA_TEST_CHECK(!nc::is_bf16_excluded_from_mxfp8("blk.0.attn_gate.weight", true, false));
    SEPPIA_TEST_CHECK(!nc::is_bf16_excluded_from_mxfp8("blk.3.attn_q.weight", false, false));

    const models::Family& fam = nc::family();
    SEPPIA_TEST_EQ(fam.id, models::ArchFamily::nemochonk);
    SEPPIA_TEST_CHECK(fam.matches_arch("nemochonk"));
    SEPPIA_TEST_CHECK(fam.matches_arch("nemochonkforcausallm"));
    SEPPIA_TEST_CHECK(!fam.matches_arch("qwen4exp"));

    const Sampling def_s = fam.default_sampling();
    SEPPIA_TEST_NEAR(def_s.temperature, 1.0f, 1e-6f);
    SEPPIA_TEST_NEAR(def_s.top_p, 1.0f, 1e-6f);
    SEPPIA_TEST_NEAR(def_s.min_p, 0.005f, 1e-6f);

    nlohmann::json params = {
        {"dim", 3072},
        {"n_layers", 72},
        {"hybrid_layer_pattern", std::string(nc::k_nano_pattern)},
        {"n_heads", 16},
        {"n_kv_heads", 1},
        {"head_dim", 256},
        {"hidden_dim", 12288},
        {"vocab_size", 262144},
        {"norm_eps", 1e-5},
        {"residual", {{"wide_residual", {{"num_residuals", 3}, {"max_forget", 0.1}}}}},
        {"gdp", {{"n_qk_heads", 24}, {"n_v_heads", 24}, {"qk_head_dim", 128}, {"v_head_dim", 64},
                 {"num_householder", 3}, {"conv_kernel_size", 4}}},
        {"dsa", {{"n_heads", 4}, {"head_dim", 128}, {"top_k", 2048}}},
        {"moe", {{"num_experts", 512}, {"num_experts_per_tok", 10}, {"latent_size", 768},
                 {"expert_hidden_dim", 4096}, {"routed_scaling_factor", 3.16},
                 {"router_bias_space", "score"}}},
    };
    const models::JsonProbeView view{params, params};
    SEPPIA_TEST_CHECK(fam.matches_json(view));
    const nc::ArchConfig parsed = nc::parse_arch_json(view);
    SEPPIA_TEST_EQ(parsed.schedule.num_blocks(), 40);
    SEPPIA_TEST_EQ(parsed.moe_latent_dim, 768);
    SEPPIA_TEST_EQ(parsed.base.router_score, RouterScore::normalized_sigmoid_score_bias);

    const text::ChatDialect& dial = nc::chat_dialect();
    SEPPIA_TEST_EQ(dial.tool_framing, text::ToolFraming::control_token_json);
    SEPPIA_TEST_EQ(dial.effort_policy, text::EffortPolicy::three_tier_lhm);
    SEPPIA_TEST_EQ(dial.think_open, std::string_view("[THINK]"));
    SEPPIA_TEST_EQ(dial.think_close, std::string_view("[/THINK]"));
    SEPPIA_TEST_EQ(dial.tool_open, std::string_view("[TOOL_CALLS]"));
    SEPPIA_TEST_EQ(dial.tool_call_id_sep, std::string_view("[CALL_ID]"));
    SEPPIA_TEST_EQ(dial.tool_args_sep, std::string_view("[ARGS]"));
}

class StartGate {
public:
    explicit StartGate(int count) : waiting_(count) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mu_);
        if (--waiting_ == 0) {
            released_ = true;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&] { return released_; });
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    int waiting_ = 0;
    bool released_ = false;
};

void test_nemochonk_concurrent_host_paths() {
    constexpr int k_threads = 16;
    StartGate gate(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    nlohmann::json params = {
        {"dim", 3072},
        {"n_layers", 72},
        {"hybrid_layer_pattern", std::string(nc::k_nano_pattern)},
        {"n_heads", 16},
        {"n_kv_heads", 1},
        {"head_dim", 256},
        {"hidden_dim", 12288},
        {"vocab_size", 262144},
        {"norm_eps", 1e-5},
        {"residual", {{"wide_residual", {{"num_residuals", 3}, {"max_forget", 0.1}}}}},
        {"gdp", {{"n_qk_heads", 24}, {"n_v_heads", 24}, {"qk_head_dim", 128}, {"v_head_dim", 64},
                 {"num_householder", 3}, {"conv_kernel_size", 4}}},
        {"dsa", {{"n_heads", 4}, {"head_dim", 128}, {"top_k", 2048}}},
        {"moe", {{"num_experts", 512}, {"num_experts_per_tok", 10}, {"latent_size", 768},
                 {"expert_hidden_dim", 4096}, {"routed_scaling_factor", 3.16},
                 {"router_bias_space", "score"}}},
    };
    const std::vector<uint8_t> img(16 * 16 * 3, 128);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            gate.arrive_and_wait();
            try {
                for (int i = 0; i < 16; ++i) {
                    const nc::Schedule sched = nc::parse_hybrid_pattern(nc::k_nano_pattern);
                    if (sched.num_blocks() != 40) failures.fetch_add(1, std::memory_order_relaxed);
                    const models::JsonProbeView view{params, params};
                    if (!nc::family().matches_json(view)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const nc::ArchConfig ac = nc::parse_arch_json(view);
                    if (ac.moe_latent_dim != 768) failures.fetch_add(1, std::memory_order_relaxed);
                    const auto mk = nc::map_safetensors_key("layers.0.attention.wq.weight", sched);
                    if (!mk.has_value()) failures.fetch_add(1, std::memory_order_relaxed);
                    if (!nc::is_bf16_excluded_from_mxfp8("token_embd.weight")) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const auto& d = nc::chat_dialect();
                    if (d.tool_framing != text::ToolFraming::control_token_json) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const auto rz = image::resize_bicubic_opencv(img, 16, 16, 28, 28);
                    if (rz.size() != 28 * 28 * 3) failures.fetch_add(1, std::memory_order_relaxed);
                    (void)t;
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();
    SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
}

void test_tekken_chat_template_and_tool_fallback() {
    const std::array<std::string_view, 22> specials = {
        "<unk>",          "<s>",           "</s>",           "[INST]",
        "[/INST]",        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]","[TOOL_CALLS]",  "[IMG]",          "<pad>",
        "[IMG_BREAK]",    "[IMG_END]",     "[SYSTEM_PROMPT]","[/SYSTEM_PROMPT]",
        "[ARGS]",         "[CALL_ID]",     "[THINK]",        "[/THINK]",
        "[MODEL_SETTINGS]","[/MODEL_SETTINGS]",
    };
    const text::Tokenizer tok =
        text::Tokenizer::from_json(seppia::test::make_byte_tokenizer_json(specials));
    const text::ChatDialect& dial = nc::chat_dialect();

    const std::string broken_gguf_stub =
        R"jinja({{- bos_token -}}{%- for m in messages -%}{%- if m['role'] == 'user' -%}{{- '[INST]' + m['content'] + '[/INST]' -}}{%- else -%}{{- raise_exception('Expected text messages with user, assistant or initial system role') -}}{%- endif -%}{%- endfor -%})jinja";
    const text::ChatFormat fmt = text::ChatFormat::from_parts(tok, broken_gguf_stub, dial);

    const nlohmann::ordered_json tools = nlohmann::ordered_json::parse(
        R"([{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])");
    const nlohmann::ordered_json msgs = nlohmann::ordered_json::parse(R"([
        {"role":"user","content":"Weather in Paris?"},
        {"role":"assistant","reasoning_content":"Need weather tool","content":"Checking   ","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
        {"role":"tool","tool_call_id":"call_1","content":"20C sunny"}
    ])");

    text::ChatOptions opts{};
    const text::RenderedPrompt rendered = fmt.render(msgs, tools, opts);
    SEPPIA_TEST_CHECK(rendered.text.find("[AVAILABLE_TOOLS]") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.text.find("get_weather") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.text.find("[TOOL_CALLS]get_weather[ARGS]") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.text.find("[TOOL_RESULTS]20C sunny[/TOOL_RESULTS]") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.text.find("Checking   ") == std::string::npos);
    SEPPIA_TEST_CHECK(rendered.text.find("Checking") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.text.find("[THINK]Need weather tool[/THINK]") != std::string::npos);

    text::StreamParser sp = fmt.parser({});
    std::vector<text::Delta> deltas;
    const int32_t t_open = *tok.token_id("[THINK]");
    const int32_t t_close = *tok.token_id("[/THINK]");
    const auto enc_think = tok.encode("ok", false);
    const auto enc_ans = tok.encode("\n  Hello", false);
    sp.feed(t_open, deltas);
    for (int32_t id : enc_think) sp.feed(id, deltas);
    sp.feed(t_close, deltas);
    for (int32_t id : enc_ans) sp.feed(id, deltas);
    sp.finish(deltas);
    const text::Completion comp = sp.result();
    SEPPIA_TEST_EQ(comp.reasoning_content, std::string("ok"));
    SEPPIA_TEST_EQ(comp.content, std::string("  Hello"));
}

void test_nemochonk_preserve_thinking_multiturn() {
    const text::ChatFormat fmt = seppia::test::make_nemochonk_chat_format();
    const nlohmann::ordered_json tools = nlohmann::ordered_json::parse(
        R"([{"type":"function","function":{"name":"read_file","description":"Read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])");
    const nlohmann::ordered_json msgs = nlohmann::ordered_json::parse(R"([
        {"role":"user","content":"Turn 1"},
        {"role":"assistant","reasoning_content":"First turn reasoning","content":"First answer"},
        {"role":"user","content":"Turn 2"},
        {"role":"assistant","reasoning_content":"Second turn reasoning","content":[{"type":"text","text":"Second answer"}]},
        {"role":"user","content":"Turn 3"},
        {"role":"assistant","reasoning_content":"Active tool reasoning","tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a.py\"}"}}]},
        {"role":"tool","tool_call_id":"c1","content":"ok"}
    ])");

    const text::RenderedPrompt def = fmt.render(msgs, tools, text::ChatOptions{});
    SEPPIA_TEST_CHECK(def.text.find("[THINK]First turn reasoning[/THINK]") != std::string::npos);
    SEPPIA_TEST_CHECK(def.text.find("[THINK]Second turn reasoning[/THINK]") != std::string::npos);
    SEPPIA_TEST_CHECK(def.text.find("[THINK]Active tool reasoning[/THINK]") != std::string::npos);

    text::ChatOptions explicit_true{};
    explicit_true.template_kwargs = nlohmann::ordered_json{{"preserve_thinking", true}};
    const text::RenderedPrompt kept = fmt.render(msgs, tools, explicit_true);
    SEPPIA_TEST_EQ(kept.text, def.text);

    text::ChatOptions explicit_false{};
    explicit_false.template_kwargs = nlohmann::ordered_json{{"preserve_thinking", false}};
    const text::RenderedPrompt stripped = fmt.render(msgs, tools, explicit_false);
    SEPPIA_TEST_CHECK(stripped.text.find("[THINK]First turn reasoning[/THINK]") == std::string::npos);
    SEPPIA_TEST_CHECK(stripped.text.find("[THINK]Second turn reasoning[/THINK]") == std::string::npos);
    SEPPIA_TEST_CHECK(stripped.text.find("First answer") != std::string::npos);
    SEPPIA_TEST_CHECK(stripped.text.find("Second answer") != std::string::npos);
    SEPPIA_TEST_CHECK(stripped.text.find("[THINK]Active tool reasoning[/THINK]") != std::string::npos);
}

void test_jinja_unary_minus_after_keywords() {
    const std::array<std::string_view, 4> specials = {"<unk>", "<s>", "</s>", "[INST]"};
    const text::Tokenizer tok =
        text::Tokenizer::from_json(seppia::test::make_byte_tokenizer_json(specials));
    const text::ChatDialect dial{};

    const std::string tpl =
        R"jinja({%- set x = 5 -%}
{%- set a = 1 if false else -1 -%}
{%- set b = 1 if false else -x -%}
{%- set c = 1 if false else - 2 -%}
{%- set d = 1 if -1 < 0 else 0 -%}
{%- set e = 2 if false else (3 if -2 < -1 else 0) -%}
{%- set f = (true and -3) -%}
{%- set g = (false or -4) -%}
{%- set h = 1 if not -0 else 0 -%}
{%- set k = (x - 1) -%}
{%- set obj = namespace(in=10) -%}
{%- set m = (obj.in - 1) -%}
{%- set p = +7 -%}
{%- set run = namespace(strip_idx=2, think=false) -%}
{%- set msg = messages[0] -%}
{%- set strip = run.strip_idx if msg.role == 'assistant' and not run.think else -1 -%}
{{ a }},{{ b }},{{ c }},{{ d }},{{ e }},{{ f }},{{ g }},{{ h }},{{ k }},{{ m }},{{ p }},{{ strip }})jinja";

    const text::ChatFormat fmt = text::ChatFormat::from_parts(tok, tpl, dial);
    const nlohmann::ordered_json msgs =
        nlohmann::ordered_json::parse(R"([{"role":"user","content":"hi"}])");
    text::ChatOptions opts{};
    const text::RenderedPrompt rendered = fmt.render(msgs, nlohmann::ordered_json::array(), opts);
    SEPPIA_TEST_EQ(rendered.text, std::string("-1,-5,-2,1,3,-3,-4,1,4,9,7,-1"));

    const std::string elif_tpl =
        R"jinja({%- if false -%}no{%- elif -5 < 0 -%}yes{%- else -%}no{%- endif -%})jinja";
    const text::ChatFormat elif_fmt = text::ChatFormat::from_parts(tok, elif_tpl, dial);
    SEPPIA_TEST_EQ(elif_fmt.render(msgs, nlohmann::ordered_json::array(), opts).text,
                   std::string("yes"));
}

void test_moe_spill_slots_match_memory_plan() {
    const nc::Schedule sched = nc::parse_hybrid_pattern(nc::k_nano_pattern);
    constexpr int k_experts = 512;
    constexpr int k_top_k = 10;
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    constexpr std::size_t k_kib = std::size_t{1} << 10;

    auto make_fp = [&]() {
        gpu::ModelFootprint fp{};
        fp.static_dense_bytes = std::size_t{5500} * k_mib;
        fp.embed_bytes = std::size_t{1536} * k_mib;
        fp.decode_scratch_bytes = 256 * k_mib;
        fp.prefill_peak_bytes = 512 * k_mib;
        fp.graph_overhead_bytes = 256 * k_mib;
        fp.drafter_bytes = std::size_t{1800} * k_mib;
        fp.vmm_plane_overhead_per_layer_bytes = 8 * k_mib;
        fp.supports_nvme_experts = false;
        fp.default_kv_format = kv::Format::int8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] =
            gpu::KvFormatFootprint{.page_tokens = 16, .bytes_per_page = 64 * k_kib, .fixed_bytes = 0};
        for (int b = 0; b < sched.num_blocks(); ++b) {
            if (sched.blocks[static_cast<std::size_t>(b)].ffn != nc::FfnKind::moe) continue;
            fp.moe_layers.push_back(gpu::LayerExpertFootprint{
                .layer = b,
                .experts = k_experts,
                .top_k = k_top_k,
                .expert_slab_bytes = std::size_t{3260} << 10,
                .size_class_id = 0,
            });
        }
        return fp;
    };

    gpu::DeviceSnapshot dev3090{};
    dev3090.device_id = 0;
    dev3090.total_vram_bytes = 24 * k_gib;
    dev3090.cuda_free_bytes = 23 * k_gib;
    dev3090.is_blas_prewarmed = true;

    gpu::HostSnapshot host64{};
    host64.mem = HostMemInfo{std::size_t{65704808} * 1024u, std::size_t{60824104} * 1024u,
                             std::size_t{60824104} * 1024u, 0};
    host64.pin_limit_bytes = default_host_pin_limit_bytes(host64.mem.total_bytes, false);
    host64.pin_headroom_bytes = 2 * k_gib;

    const gpu::ModelFootprint fp = make_fp();
    const std::array<gpu::DeviceSnapshot, 1> devs{dev3090};

    for (bool has_drafter : {false, true}) {
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::int8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 65536};
        req.kv_grow = true;
        req.has_drafter = has_drafter;
        req.max_decode_m = has_drafter ? 8 : 1;

        const gpu::MemoryPlan plan = gpu::plan_memory(devs, host64, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.expert_layers.size(), static_cast<std::size_t>(sched.num_moe));

        const nc::MoeSpillSlotPlan resolved =
            nc::resolve_moe_spill_slots(plan, sched, k_experts, k_top_k);
        SEPPIA_TEST_CHECK(resolved.is_spilled);
        SEPPIA_TEST_EQ(resolved.floor_slots, 1);

        std::size_t planned_total = 0;
        std::size_t resolved_total = 0;
        const int min_live = req.max_decode_m * k_top_k;
        for (std::size_t i = 0; i < plan.expert_layers.size(); ++i) {
            SEPPIA_TEST_EQ(plan.expert_layers[i].fetch_scratch_slots, 0);
            SEPPIA_TEST_EQ(resolved.layer_fetch_scratch_slots[i], 0);
            SEPPIA_TEST_CHECK(plan.expert_layers[i].primary_vram_slots >= min_live);
            SEPPIA_TEST_CHECK(resolved.layer_vram_slots[i] < k_experts);
            planned_total += static_cast<std::size_t>(plan.expert_layers[i].primary_vram_slots);
            resolved_total += static_cast<std::size_t>(resolved.layer_vram_slots[i]);
        }
        SEPPIA_TEST_EQ(resolved_total, planned_total);
    }

    gpu::MemoryPlan zero_lru_plan{};
    for (int b = 0; b < sched.num_blocks(); ++b) {
        if (sched.blocks[static_cast<std::size_t>(b)].ffn != nc::FfnKind::moe) continue;
        zero_lru_plan.expert_layers.push_back(gpu::LayerExpertPlan{
            .layer = b,
            .fetch_scratch_slots = 80,
            .primary_vram_slots = 0,
            .ram_slots = k_experts,
        });
    }
    const nc::MoeSpillSlotPlan zero_lru =
        nc::resolve_moe_spill_slots(zero_lru_plan, sched, k_experts, k_top_k);
    SEPPIA_TEST_CHECK(zero_lru.is_spilled);
    SEPPIA_TEST_EQ(zero_lru.floor_slots, 0);
    for (int i = 0; i < sched.num_moe; ++i) {
        SEPPIA_TEST_EQ(zero_lru.layer_vram_slots[static_cast<std::size_t>(i)], 0);
        SEPPIA_TEST_EQ(zero_lru.layer_fetch_scratch_slots[static_cast<std::size_t>(i)], 80);
    }

    gpu::ModelFootprint hybrid_fp = make_fp();
    hybrid_fp.supports_cpu_miss_compute = true;
    for (std::size_t mi = 0; mi < hybrid_fp.moe_layers.size(); ++mi) {
        hybrid_fp.moe_layers[mi].slot_weight = nc::k_moe_miss_weights[mi];
    }
    gpu::HostSnapshot hybrid_host = host64;
    hybrid_host.supports_avx2 = true;
    hybrid_host.usable_physical_cores = 16;
    for (bool has_drafter : {false, true}) {
        gpu::PlanRequest req{};
        req.kv_format = kv::Format::int8;
        req.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 65536};
        req.kv_grow = true;
        req.has_drafter = has_drafter;
        req.max_decode_m = has_drafter ? 8 : 1;
        req.spill_mode = SpillMode::auto_pick;

        const gpu::MemoryPlan plan = gpu::plan_memory(devs, hybrid_host, hybrid_fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.resolved_spill_mode, SpillMode::hybrid);
        const nc::MoeSpillSlotPlan resolved =
            nc::resolve_moe_spill_slots(plan, sched, k_experts, k_top_k);
        SEPPIA_TEST_CHECK(resolved.is_spilled);
        SEPPIA_TEST_EQ(resolved.floor_slots, k_top_k);
        SEPPIA_TEST_CHECK(resolved.layer_vram_slots.front() > resolved.layer_vram_slots.back());
        std::size_t planned_total = 0;
        std::size_t resolved_total = 0;
        for (std::size_t i = 0; i < plan.expert_layers.size(); ++i) {
            SEPPIA_TEST_EQ(plan.expert_layers[i].fetch_scratch_slots, 0);
            SEPPIA_TEST_EQ(resolved.layer_fetch_scratch_slots[i], 0);
            planned_total += static_cast<std::size_t>(plan.expert_layers[i].primary_vram_slots);
            resolved_total += static_cast<std::size_t>(resolved.layer_vram_slots[i]);
        }
        SEPPIA_TEST_EQ(resolved_total, planned_total);
    }
}

void test_external_drafter_probe_excludes_embed_and_head() {
    test::TempDir tmp("nc_ext_drafter_probe");
    const std::filesystem::path mtp_path = tmp.child("mtp_with_dups.gguf");
    const std::filesystem::path dup_only_path = tmp.child("mtp_dup_only.gguf");

    uint64_t seed = 0x123456789ABCDEF0ULL;
    {
        test::GgufWriter gw;
        gw.header(0, 1);
        gw.kv_str("general.architecture", "nemochonk");
        gw.add_det_bf16_tensor("token_embd.weight", {64, 256}, seed, 0.1f);
        gw.add_det_bf16_tensor("output.weight", {64, 256}, seed, 0.1f);
        gw.add_det_bf16_tensor("blk.40.nextn.eh_proj.weight", {64, 32}, seed, 0.1f);
        gw.emit_tensors();
        gw.write_to(mtp_path);
    }
    {
        test::GgufWriter gw;
        gw.header(0, 1);
        gw.kv_str("general.architecture", "nemochonk");
        gw.add_det_bf16_tensor("token_embd.weight", {64, 256}, seed, 0.1f);
        gw.add_det_bf16_tensor("output.weight", {64, 256}, seed, 0.1f);
        gw.emit_tensors();
        gw.write_to(dup_only_path);
    }

    gpu::Profile bf16_prof{};
    bf16_prof.precision.dense = weights::DenseFormat::bf16;
    const std::size_t expected_bf16 = math::align_up(std::size_t{64} * 32u * 2u, std::size_t{256});
    SEPPIA_TEST_EQ(models::probe_external_drafter_bytes(mtp_path, bf16_prof), expected_bf16);
    SEPPIA_TEST_EQ(models::probe_external_drafter_bytes(dup_only_path, bf16_prof), std::size_t{0});

    gpu::Profile int8_prof{};
    int8_prof.precision.dense = weights::DenseFormat::int8;
    const std::size_t expected_int8 = math::align_up(std::size_t{64} * 32u, std::size_t{256});
    SEPPIA_TEST_EQ(models::probe_external_drafter_bytes(mtp_path, int8_prof), expected_int8);
    SEPPIA_TEST_EQ(models::probe_external_drafter_bytes(dup_only_path, int8_prof), std::size_t{0});
}

void test_repacked_mxfp4_cache_probe_before_space_check() {
    test::TempDir tmp("nc_repack_cache");
    const std::filesystem::path qcache_dir = tmp.child("qcache");
    const std::filesystem::path model_dir = tmp.child("model");
    std::filesystem::create_directories(qcache_dir);
    std::filesystem::create_directories(model_dir);
    const std::filesystem::path model_file = model_dir / "model.safetensors";
    test::write_text_file(model_file, "stub");

    nc::RepackedMxfp4Header hdr{};
    hdr.num_layers = 2;
    hdr.experts = 4;
    hdr.fingerprint = 0xCAFEBABE12345678ULL;
    hdr.blocks_hash = 0x0102030405060708ULL;
    hdr.w1_stride_bytes = 4096;
    hdr.w2_stride_bytes = 4096;
    hdr.w2_plane_offset_bytes = 4096;
    hdr.layer_stride_bytes = 8192;
    hdr.total_file_bytes = sizeof(nc::RepackedMxfp4Header) + 4096;

    const auto dirs = nc::repacked_mxfp4_cache_dirs(model_file, qcache_dir);
    SEPPIA_TEST_EQ(dirs.size(), std::size_t{2});
    SEPPIA_TEST_EQ(dirs[0], qcache_dir);
    SEPPIA_TEST_EQ(dirs[1], model_dir);
    const auto dedup_dirs = nc::repacked_mxfp4_cache_dirs(model_file, model_dir);
    SEPPIA_TEST_EQ(dedup_dirs.size(), std::size_t{1});
    SEPPIA_TEST_EQ(dedup_dirs[0], model_dir);
    const auto bare_dirs =
        nc::repacked_mxfp4_cache_dirs(std::filesystem::path("model.safetensors"), {});
    SEPPIA_TEST_EQ(bare_dirs.size(), std::size_t{1});
    SEPPIA_TEST_EQ(bare_dirs[0], std::filesystem::path("."));

    const std::string fname = nc::repacked_mxfp4_cache_filename(hdr.fingerprint);
    auto write_cache = [](const std::filesystem::path& p, const nc::RepackedMxfp4Header& h,
                          std::size_t total_bytes) {
        std::vector<std::byte> bytes(total_bytes, std::byte{0});
        std::memcpy(bytes.data(), &h, sizeof(h));
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.flush();
        SEPPIA_TEST_CHECK(static_cast<bool>(out));
    };

    SEPPIA_TEST_CHECK(!nc::find_repacked_mxfp4_cache(model_file, qcache_dir, hdr).has_value());

    const std::filesystem::path qc_file = qcache_dir / fname;
    write_cache(qc_file, hdr, hdr.total_file_bytes);
    {
        const auto hit_qc = nc::find_repacked_mxfp4_cache(model_file, qcache_dir, hdr);
        SEPPIA_TEST_CHECK(hit_qc.has_value());
        SEPPIA_TEST_EQ(hit_qc->path(), qc_file);
    }

    nc::RepackedMxfp4Header bad_hdr = hdr;
    bad_hdr.blocks_hash ^= 1u;
    write_cache(qc_file, bad_hdr, hdr.total_file_bytes);
    const std::filesystem::path model_cache_file = model_dir / fname;
    write_cache(model_cache_file, hdr, hdr.total_file_bytes);
    {
        const auto hit_model = nc::find_repacked_mxfp4_cache(model_file, qcache_dir, hdr);
        SEPPIA_TEST_CHECK(hit_model.has_value());
        SEPPIA_TEST_EQ(hit_model->path(), model_cache_file);
    }

    SEPPIA_TEST_EQ(nc::choose_repack_cache_dir(model_file, qcache_dir, 4096), qcache_dir);
    SEPPIA_TEST_THROWS(
        (void)nc::choose_repack_cache_dir(model_file, qcache_dir, std::size_t{1} << 60),
        std::runtime_error);
}

}  // namespace

int main() {
    test_schedule_parsing();
    test_arch_validation_and_helpers();
    test_load_host_conversions();
    test_names_and_probe();
    test_nemochonk_concurrent_host_paths();
    test_tekken_chat_template_and_tool_fallback();
    test_nemochonk_preserve_thinking_multiturn();
    test_jinja_unary_minus_after_keywords();
    test_moe_spill_slots_match_memory_plan();
    test_external_drafter_probe_excludes_embed_and_head();
    test_repacked_mxfp4_cache_probe_before_space_check();
    return 0;
}
