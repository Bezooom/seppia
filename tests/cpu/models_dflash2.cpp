#include "models/common/dflash2_config.h"
#include "models/common/spec/round.h"
#ifdef SEPPIA_HAS_CUDA
#include "kernels/dense/dense.h"
#include "models/common/dflash2.h"
#endif
#include "seppia/draft.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace seppia;
using namespace seppia::dflash2;

constexpr const char* k_qwen4_dflash2_json = R"({
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "rope_theta": 10000000,
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default"
  },
  "attention_sink_bias": false,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"],
  "torch_dtype": "bfloat16"
})";

constexpr const char* k_inkling_dflash2_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "attention_bias": false,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "final_logit_softcapping": 30.0,
    "mask_token_id": 200056,
    "selector_rank": 256,
    "selector_softcap_mode": "after_correction",
    "selector_top_k": 16,
    "target_layer_ids": [5, 23, 41, 48]
  },
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "intermediate_size": 6912,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 48,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  },
  "sliding_window": 2048,
  "tie_word_embeddings": false,
  "use_sliding_window": true,
  "vocab_size": 201024
})";

void test_enum_and_config() {
    static_assert(draft::name_of(draft::Kind::dflash2) == "dflash2");
    static_assert(draft::parse("dflash2") == draft::Kind::dflash2);

    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    SEPPIA_TEST_EQ(cfg.hidden_size, 2304);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 6912);
    SEPPIA_TEST_EQ(cfg.num_layers, 5);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 32);
    SEPPIA_TEST_EQ(cfg.num_kv_heads, 8);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.vocab_size, 201024);
    SEPPIA_TEST_EQ(cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(!cfg.is_causal);
    SEPPIA_TEST_NEAR(cfg.rms_norm_eps, 1e-6, 1e-12);
    SEPPIA_TEST_NEAR(cfg.rope_theta, 10000.0, 1e-6);
    SEPPIA_TEST_EQ(cfg.block_size, 8);
    SEPPIA_TEST_EQ(cfg.num_draft_tokens(), 7);
    SEPPIA_TEST_EQ(cfg.mask_token_id, 200056);
    SEPPIA_TEST_EQ(cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(cfg.conv_num_groups(), 144);
    SEPPIA_TEST_EQ(cfg.conv_proj_out(), 576);
    SEPPIA_TEST_EQ(cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(cfg.final_logit_softcapping, 30.0, 1e-6);
    SEPPIA_TEST_CHECK(cfg.softcap_mode == SoftcapMode::after_correction);
    SEPPIA_TEST_EQ(cfg.num_taps(), 4);
    SEPPIA_TEST_EQ(cfg.effective_ring_slots(65536), 2048);

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    SEPPIA_TEST_EQ(q4_cfg.hidden_size, 2048);
    SEPPIA_TEST_EQ(q4_cfg.intermediate_size, 6144);
    SEPPIA_TEST_EQ(q4_cfg.num_layers, 5);
    SEPPIA_TEST_EQ(q4_cfg.num_attention_heads, 16);
    SEPPIA_TEST_EQ(q4_cfg.num_kv_heads, 2);
    SEPPIA_TEST_EQ(q4_cfg.head_dim, 128);
    SEPPIA_TEST_EQ(q4_cfg.vocab_size, 248320);
    SEPPIA_TEST_EQ(q4_cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(q4_cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(q4_cfg.is_causal);
    SEPPIA_TEST_NEAR(q4_cfg.rope_theta, 1e7, 1.0);
    SEPPIA_TEST_EQ(q4_cfg.block_size, 8);
    SEPPIA_TEST_EQ(q4_cfg.mask_token_id, 248077);
    SEPPIA_TEST_EQ(q4_cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(q4_cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(q4_cfg.conv_proj_out(), 512);
    SEPPIA_TEST_EQ(q4_cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(q4_cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(q4_cfg.final_logit_softcapping, 0.0, 1e-6);
    SEPPIA_TEST_EQ(q4_cfg.num_taps(), 5);
    SEPPIA_TEST_EQ(q4_cfg.target_layer_ids[0], 19);
    SEPPIA_TEST_EQ(q4_cfg.target_layer_ids[4], 35);
}

void test_checkpoint_detection() {
    test::TempDir tmp("dflash2_detect");
    const std::filesystem::path df_dir = tmp.child("df");
    const std::filesystem::path q4_dir = tmp.child("q4");
    const std::filesystem::path other_dir = tmp.child("other");

    test::write_text_file(df_dir / "config.json", k_inkling_dflash2_json);
    test::write_text_file(q4_dir / "config.json", k_qwen4_dflash2_json);
    test::write_text_file(other_dir / "config.json",
                          R"({"architectures":["Inkling2ForCausalLM"],"hidden_size":2304})");
    test::write_text_file(tmp.child("mtp.safetensors"), "stub");

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir));
    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir / "config.json"));
    const Config disk_ink = load_config(df_dir);
    SEPPIA_TEST_EQ(disk_ink.hidden_size, 2304);
    SEPPIA_TEST_EQ(disk_ink.mask_token_id, 200056);
    SEPPIA_TEST_CHECK(disk_ink.softcap_mode == SoftcapMode::after_correction);

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(q4_dir));
    const Config disk_q4 = load_config(q4_dir);
    SEPPIA_TEST_EQ(disk_q4.hidden_size, 2048);
    SEPPIA_TEST_EQ(disk_q4.mask_token_id, 248077);
    SEPPIA_TEST_CHECK(disk_q4.is_causal);

    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(other_dir));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.child("mtp.safetensors")));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.child("nonexistent")));
}

void test_codebook_layout_and_vram_policy() {
    const CodebookLayout i4 = plan_codebook_layout(248320, 256, weights::DenseFormat::int4);
    const CodebookLayout i8 = plan_codebook_layout(248320, 256, weights::DenseFormat::int8);
    SEPPIA_TEST_EQ(i4.total_bytes, std::size_t{65556480});
    SEPPIA_TEST_EQ(i8.total_bytes, std::size_t{129126400});
    const double i4_mib = static_cast<double>(i4.total_bytes) / (1024.0 * 1024.0);
    const double i8_mib = static_cast<double>(i8.total_bytes) / (1024.0 * 1024.0);
    SEPPIA_TEST_NEAR(i4_mib, 62.52, 0.05);
    SEPPIA_TEST_NEAR(i8_mib, 123.14, 0.05);

    constexpr std::size_t k_base = std::size_t{500} << 20;
    constexpr std::size_t k_reserve = std::size_t{256} << 20;
    const std::size_t exact_fit =
        k_reserve + k_base + i4.total_bytes + k_codebook_vram_headroom_bytes;

    SEPPIA_TEST_CHECK(!should_use_host_codebooks(false, 0, k_reserve, k_base, i4.total_bytes));
    SEPPIA_TEST_CHECK(
        should_use_host_codebooks(true, std::size_t{24} << 30, 0, k_base, i4.total_bytes));
    SEPPIA_TEST_CHECK(
        !should_use_host_codebooks(std::nullopt, exact_fit, k_reserve, k_base, i4.total_bytes));
    SEPPIA_TEST_CHECK(
        should_use_host_codebooks(std::nullopt, exact_fit - 1, k_reserve, k_base, i4.total_bytes));
    SEPPIA_TEST_CHECK(should_use_host_codebooks(std::nullopt, std::size_t{1} << 30,
                                                std::size_t{2} << 30, k_base, i4.total_bytes));
}

void test_dflash2_discovery_and_suffix_policy() {
    test::TempDir tmp("dflash2_discover");
    const std::filesystem::path model_dir = tmp.child("Qwen4-35B");
    const std::filesystem::path upper_df = model_dir / "DFlash2";
    test::write_text_file(model_dir / "config.json", R"({"architectures":["Qwen4ForCausalLM"]})");
    test::write_text_file(upper_df / "config.json", k_qwen4_dflash2_json);

    const auto found = discover_checkpoint(model_dir);
    SEPPIA_TEST_CHECK(found.has_value());
    SEPPIA_TEST_EQ(found->filename().string(), std::string("DFlash2"));

    const std::filesystem::path sib_model = tmp.child("Inkling-2-Mini");
    const std::filesystem::path sib_df = tmp.child("Inkling-2-Mini-DFlash2");
    test::write_text_file(sib_model / "config.json", R"({"architectures":["Inkling2ForCausalLM"]})");
    test::write_text_file(sib_df / "config.json", k_inkling_dflash2_json);
    const auto found_sib = discover_checkpoint(sib_model);
    SEPPIA_TEST_CHECK(found_sib.has_value());
    SEPPIA_TEST_EQ(found_sib->filename().string(), std::string("Inkling-2-Mini-DFlash2"));

    const std::filesystem::path plain_model = tmp.child("PlainModel");
    test::write_text_file(plain_model / "config.json", R"({"architectures":["Other"]})");
    SEPPIA_TEST_CHECK(!discover_checkpoint(plain_model).has_value());

    draft::Settings default_s{};
    SEPPIA_TEST_CHECK(default_s.has_dflash2_suffix);
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::dflash2, default_s, model_dir));
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::hybrid, default_s, model_dir));
    SEPPIA_TEST_CHECK(!wants_hybrid_dflash2(draft::Kind::hybrid, default_s, plain_model));

    draft::Settings no_suf{};
    no_suf.has_dflash2_suffix = false;
    SEPPIA_TEST_CHECK(!wants_hybrid_dflash2(draft::Kind::dflash2, no_suf, model_dir));
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::hybrid, no_suf, model_dir));

    draft::Settings explicit_path{};
    explicit_path.weights_path = upper_df;
    SEPPIA_TEST_CHECK(wants_hybrid_dflash2(draft::Kind::hybrid, explicit_path, plain_model));
}

void test_shortlist_tier_plan_and_compact_q4_policy() {
    static_assert(k_shortlist_tier0 == 98304);
    static_assert(k_max_shortlist_tiers == 4);

    const ShortlistTierPlan p_qwen = plan_shortlist_tiers(248320, 16);
    SEPPIA_TEST_EQ(p_qwen.count, 4);
    SEPPIA_TEST_EQ(p_qwen.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_qwen.vocabs[1], 196608);
    SEPPIA_TEST_EQ(p_qwen.vocabs[2], 221184);
    SEPPIA_TEST_EQ(p_qwen.vocabs[3], 248320);

    const ShortlistTierPlan p_ink = plan_shortlist_tiers(200064, 16);
    SEPPIA_TEST_EQ(p_ink.count, 3);
    SEPPIA_TEST_EQ(p_ink.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_ink.vocabs[1], 147456);
    SEPPIA_TEST_EQ(p_ink.vocabs[2], 200064);

    const ShortlistTierPlan p_mid = plan_shortlist_tiers(129280, 16);
    SEPPIA_TEST_EQ(p_mid.count, 3);
    SEPPIA_TEST_EQ(p_mid.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_mid.vocabs[1], 110592);
    SEPPIA_TEST_EQ(p_mid.vocabs[2], 129280);

    const ShortlistTierPlan p_110k = plan_shortlist_tiers(110592, 16);
    SEPPIA_TEST_EQ(p_110k.count, 2);
    SEPPIA_TEST_EQ(p_110k.vocabs[0], 98304);
    SEPPIA_TEST_EQ(p_110k.vocabs[1], 110592);

    const ShortlistTierPlan p_boundary = plan_shortlist_tiers(102400, 16);
    SEPPIA_TEST_EQ(p_boundary.count, 1);
    SEPPIA_TEST_EQ(p_boundary.vocabs[0], 102400);

    const ShortlistTierPlan p_small = plan_shortlist_tiers(64000, 16);
    SEPPIA_TEST_EQ(p_small.count, 1);
    SEPPIA_TEST_EQ(p_small.vocabs[0], 64000);

    for (int v : {32000, 40960, 68000, 129280, 200064, 248320, 524288}) {
        const ShortlistTierPlan p = plan_shortlist_tiers(v, 16);
        SEPPIA_TEST_CHECK(p.count >= 1 && p.count <= k_max_shortlist_tiers);
        SEPPIA_TEST_EQ(p.vocabs[static_cast<std::size_t>(p.count - 1)], v);
        for (int i = 1; i < p.count; ++i) {
            SEPPIA_TEST_CHECK(p.vocabs[static_cast<std::size_t>(i)] >
                              p.vocabs[static_cast<std::size_t>(i - 1)]);
        }
    }

    const std::size_t q4_2304 = q4_lm_head_bytes(65024, 2304);
    const std::size_t q4_3072 = q4_lm_head_bytes(32256, 3072);
    SEPPIA_TEST_EQ(q4_2304, std::size_t{4064} * 72u * 288u);
    SEPPIA_TEST_EQ(q4_3072, std::size_t{2016} * 96u * 288u);

    constexpr std::size_t k_reserve = std::size_t{512} << 20;
    const std::size_t exact = k_reserve + q4_2304 + k_compact_q4_vram_headroom_bytes;
    SEPPIA_TEST_CHECK(!should_build_compact_q4(exact, k_reserve, 0));
    SEPPIA_TEST_CHECK(should_build_compact_q4(exact, k_reserve, q4_2304));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(exact - 1, k_reserve, q4_2304));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(k_reserve / 2, k_reserve, q4_2304));
}

#ifdef SEPPIA_HAS_CUDA
void test_nn_ctx_measure_sizing() {
    const auto* aligned_ptr = reinterpret_cast<const void*>(std::uintptr_t{0x1000});
    const auto* unaligned_ptr = reinterpret_cast<const void*>(std::uintptr_t{0x1002});
    auto make_unembed = [&](int rows, int cols,
                            weights::DenseFormat fmt = weights::DenseFormat::bf16,
                            const void* ptr = nullptr) {
        return weights::Dense{ptr, nullptr, nullptr, nullptr, rows, cols, 0, fmt};
    };

    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    const weights::Dense ink_unembed = make_unembed(200064, cfg.hidden_size);
    const std::size_t draft_bf16 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::bf16, ink_unembed);
    const std::size_t draft_int8 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::int8, ink_unembed);
    const std::size_t draft_int4 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::int4, ink_unembed);
    const std::size_t commit_bf16 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::bf16, k_ctx_chunk_rows);
    const std::size_t commit_int8 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::int8, k_ctx_chunk_rows);
    const std::size_t commit_int4 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::int4, k_ctx_chunk_rows);

    SEPPIA_TEST_CHECK(draft_bf16 > (256u << 10) && draft_bf16 < (8u << 20));
    SEPPIA_TEST_CHECK(draft_int8 == draft_bf16);
    SEPPIA_TEST_CHECK(draft_int4 == draft_bf16);
    SEPPIA_TEST_CHECK(commit_int4 >= commit_bf16 && commit_int4 < (128u << 20));
    SEPPIA_TEST_CHECK(commit_bf16 > (4u << 20) && commit_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(commit_int8 >= commit_bf16 && commit_int8 < (128u << 20));
    SEPPIA_TEST_EQ(draft_bf16 % 256u, std::size_t{0});
    SEPPIA_TEST_EQ(commit_int8 % 256u, std::size_t{0});

    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                                     weights::DenseFormat::int8}) {
        const weights::Dense w_o{nullptr, nullptr, nullptr, nullptr, 2304, 4096, 0, fmt};
        const weights::Dense w_d{nullptr, nullptr, nullptr, nullptr, 2304, 6912, 0, fmt};
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 200064, 2304, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_o, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_d, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 32, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_o, 7, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_h, 33, 16));
    }
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(200064),
                   seppia::kernels::dense::k_gemv_topk_max_blocks);
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(100), 2);

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    const std::size_t q4_draft_bf16 = measure_draft_scratch_bytes(
        q4_cfg, weights::DenseFormat::bf16, make_unembed(248320, q4_cfg.hidden_size));
    const std::size_t q4_draft_q6k = measure_draft_scratch_bytes(
        q4_cfg, weights::DenseFormat::bf16,
        make_unembed(248320, q4_cfg.hidden_size, weights::DenseFormat::q6_k, aligned_ptr));
    const std::size_t q4_commit_bf16 =
        measure_commit_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, k_ctx_chunk_rows);
    const std::size_t q4_commit_int8 =
        measure_commit_scratch_bytes(q4_cfg, weights::DenseFormat::int8, k_ctx_chunk_rows);
    SEPPIA_TEST_CHECK(q4_draft_bf16 > (256u << 10) && q4_draft_bf16 < (8u << 20));
    SEPPIA_TEST_CHECK(q4_draft_q6k > (256u << 10) && q4_draft_q6k < (4u << 20));
    SEPPIA_TEST_CHECK(q4_commit_bf16 > (4u << 20) && q4_commit_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(q4_commit_int8 >= q4_commit_bf16 && q4_commit_int8 < (128u << 20));

    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                                     weights::DenseFormat::int8}) {
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 248320, 2048, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
    }
    const weights::Dense w_q6k{nullptr, nullptr, nullptr, nullptr, 248320, 2048, 0,
                               weights::DenseFormat::q6_k};
    SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_q6k, 7, 16));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 7, 16));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 64, 16));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 65, 16));
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_q6k, 7));
    const weights::Dense w_i4{nullptr, nullptr, nullptr, nullptr, 2048, 10240, 128,
                              weights::DenseFormat::int4};
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 8));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 32));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 64));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_int4_gemv(w_i4, 65));
    const weights::Dense w_fc1_g128{nullptr, nullptr, nullptr, nullptr, 13824, 2304, 128,
                                    weights::DenseFormat::int4};
    const weights::Dense w_fc1_g32{nullptr, nullptr, nullptr, nullptr, 12288, 2048, 32,
                                   weights::DenseFormat::int4};
    const weights::Dense w_fc1_odd{nullptr, nullptr, nullptr, nullptr, 1025, 2048, 128,
                                   weights::DenseFormat::int4};
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_g128, 7));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_g32, 32));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_int4_gemv_swiglu(w_fc1_odd, 7));

    const auto* dummy_map = reinterpret_cast<const int32_t*>(std::uintptr_t{0x2000});
    for (int cols : {2048, 2304, 3072}) {
        for (weights::DenseFormat fmt :
             {weights::DenseFormat::bf16, weights::DenseFormat::fp8, weights::DenseFormat::int8,
              weights::DenseFormat::q8_0, weights::DenseFormat::q4_k, weights::DenseFormat::q6_k,
              weights::DenseFormat::nvfp4}) {
            const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 200064, cols, 0, fmt};
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_compact_q4_head(w_h));
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_h, 1, 16));
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_h, 7, 16));
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_h, 64, 16));
            SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(w_h, 0, 16));
            SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(w_h, 65, 16));
            SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(w_h, 7, 17));
            weights::Dense w_mapped = w_h;
            w_mapped.row_map = dummy_map;
            SEPPIA_TEST_CHECK(!dflash2::kernels::supports_compact_q4_head(w_mapped));
            SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_mapped, 7, 16));
        }
    }
    for (weights::DenseFormat fmt :
         {weights::DenseFormat::q8_0, weights::DenseFormat::q4_k, weights::DenseFormat::q6_k}) {
        weights::Dense w_s8{nullptr, nullptr, nullptr, nullptr, 200064, 2304, 0, fmt};
        w_s8.layout = weights::DenseLayout::s8tc_16x32;
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_compact_q4_head(w_s8));
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(w_s8, 7, 16));
    }
    const weights::Dense w_bad_cols{nullptr, nullptr, nullptr, nullptr, 200064, 2032, 0,
                                    weights::DenseFormat::bf16};
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_compact_q4_head(w_bad_cols));
    const weights::Dense w_bad_kquant{nullptr, nullptr, nullptr, nullptr, 200064, 224, 0,
                                      weights::DenseFormat::q6_k};
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_compact_q4_head(w_bad_kquant));

    const std::size_t ink_q4_scratch = measure_draft_scratch_bytes(
        cfg, weights::DenseFormat::bf16, ink_unembed, 200064, false, 0, 0, 0, true);
    SEPPIA_TEST_CHECK(ink_q4_scratch >= draft_bf16 && ink_q4_scratch < (8u << 20));

    const weights::Dense w_q6k_aligned =
        make_unembed(248320, 2048, weights::DenseFormat::q6_k, aligned_ptr);
    const weights::Dense w_q6k_unaligned =
        make_unembed(248320, 2048, weights::DenseFormat::q6_k, unaligned_ptr);
    const std::size_t q4_draft_q6k_aligned =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q6k_aligned, 248320);
    const std::size_t q4_draft_q6k_unaligned =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q6k_unaligned, 248320);
    SEPPIA_TEST_EQ(q4_draft_q6k_aligned, q4_draft_q6k);
    SEPPIA_TEST_CHECK(q4_draft_q6k_unaligned > q4_draft_q6k_aligned);

    const weights::Dense w_q8 = make_unembed(248320, 2048, weights::DenseFormat::q8_0, aligned_ptr);
    const std::size_t q4_draft_q8_full =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8, 248320);
    const std::size_t q4_draft_q8_default =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8);
    const std::size_t q4_draft_q8_pruned =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8, 151936);
    SEPPIA_TEST_EQ(q4_draft_q8_default, q4_draft_q8_full);
    SEPPIA_TEST_CHECK(q4_draft_q8_pruned < q4_draft_q8_full);

    constexpr std::size_t k_max_draft_ws = std::size_t{64} << 20;
    static constexpr int32_t k_dummy_row_map = 0;
    for (weights::DenseFormat fmt :
         {weights::DenseFormat::bf16, weights::DenseFormat::fp8, weights::DenseFormat::int8,
          weights::DenseFormat::q8_0, weights::DenseFormat::q4_k, weights::DenseFormat::q5_k,
          weights::DenseFormat::q6_k, weights::DenseFormat::nvfp4, weights::DenseFormat::mxfp8,
          weights::DenseFormat::mxfp8_block32, weights::DenseFormat::fp8_block}) {
        weights::Dense w = make_unembed(248320, 2048, fmt, aligned_ptr);
        if (fmt == weights::DenseFormat::fp8 || fmt == weights::DenseFormat::int8 ||
            fmt == weights::DenseFormat::nvfp4 || fmt == weights::DenseFormat::mxfp8 ||
            fmt == weights::DenseFormat::mxfp8_block32 || fmt == weights::DenseFormat::fp8_block) {
            w.scales = aligned_ptr;
        }
        const std::size_t solo_ws =
            measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::int8, w, 248320);
        const std::size_t batch_ws = measure_draft_scratch_bytes(
            q4_cfg, weights::DenseFormat::int8, w, 248320, false, 0, 4, 16, false);
        SEPPIA_TEST_CHECK(solo_ws < k_max_draft_ws);
        SEPPIA_TEST_CHECK(batch_ws < k_max_draft_ws);

        weights::Dense mapped_w = w;
        mapped_w.row_map = &k_dummy_row_map;
        const std::size_t mapped_ws = measure_draft_scratch_bytes(
            q4_cfg, weights::DenseFormat::int8, mapped_w, 32768, false, 0, 4, 16, false);
        SEPPIA_TEST_CHECK(mapped_ws < k_max_draft_ws);

        if (w.scales != nullptr) {
            weights::Dense no_scale_w = w;
            no_scale_w.scales = nullptr;
            const std::size_t no_scale_ws = measure_draft_scratch_bytes(
                q4_cfg, weights::DenseFormat::int8, no_scale_w, 248320, false, 0, 4, 8, false);
            SEPPIA_TEST_CHECK(no_scale_ws < k_max_draft_ws);
        }
    }

    weights::Dense exl3_unaligned{};
    exl3_unaligned.data = aligned_ptr;
    exl3_unaligned.rows = 201024;
    exl3_unaligned.cols = 2304;
    exl3_unaligned.format = weights::DenseFormat::exl3;
    exl3_unaligned.exl3_bits = 4;
    exl3_unaligned.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    Config exl3_cfg = cfg;
    exl3_cfg.vocab_size = 201024;
    exl3_cfg.valid_vocab_size = 201024;
    const std::size_t exl3_ws = measure_draft_scratch_bytes(
        exl3_cfg, weights::DenseFormat::int8, exl3_unaligned, 201024, false, 0, 4, 8, false);
    SEPPIA_TEST_CHECK(exl3_ws < k_max_draft_ws);

    SEPPIA_TEST_THROWS(measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8, -1),
                       std::runtime_error);
    const weights::Dense w_bad = make_unembed(248320, 1024, weights::DenseFormat::bf16, aligned_ptr);
    SEPPIA_TEST_THROWS(measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_bad),
                       std::runtime_error);
}
#endif

void test_shared_weights_vocab_and_anchor_validation() {
    const Config cfg = parse_config_json(k_qwen4_dflash2_json);
    alignas(16) std::byte dummy_buf[16]{};

    draft::SharedWeights sw{};
    sw.embed = weights::Dense{dummy_buf, nullptr, nullptr, nullptr, cfg.vocab_size, cfg.hidden_size,
                              0, weights::DenseFormat::bf16};
    sw.unembed = weights::Dense{dummy_buf, nullptr, nullptr, nullptr, cfg.vocab_size,
                                cfg.hidden_size, 0, weights::DenseFormat::bf16};
    validate_shared_weights(cfg, sw);

    draft::SharedWeights smaller_unembed = sw;
    smaller_unembed.unembed.rows = cfg.vocab_size - 128;
    validate_shared_weights(cfg, smaller_unembed);

    draft::SharedWeights oversized_unembed = sw;
    oversized_unembed.unembed.rows = cfg.vocab_size + 1;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, oversized_unembed), std::runtime_error);

    draft::SharedWeights tiny_embed = sw;
    tiny_embed.embed.rows = cfg.mask_token_id;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, tiny_embed), std::runtime_error);

    draft::SharedWeights wrong_hidden = sw;
    wrong_hidden.unembed.cols = cfg.hidden_size / 2;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, wrong_hidden), std::runtime_error);

    draft::SharedWeights null_embed = sw;
    null_embed.embed.data = nullptr;
    SEPPIA_TEST_THROWS(validate_shared_weights(cfg, null_embed), std::runtime_error);

    constexpr int k_vocab = 248320;
    for (int32_t valid_tok : {0, 1, k_vocab / 2, k_vocab - 1}) {
        models::validate_sampled_token(valid_tok, k_vocab);
    }
    const std::array<int32_t, 5> bad_toks{
        -1, std::numeric_limits<int32_t>::min(), k_vocab, k_vocab + 1,
        std::numeric_limits<int32_t>::max()};
    for (int32_t bad_tok : bad_toks) {
        bool caught = false;
        try {
            models::validate_sampled_token(bad_tok, k_vocab);
        } catch (const std::runtime_error& e) {
            caught = (std::string_view(e.what()) == "invalid_logits");
        }
        SEPPIA_TEST_CHECK(caught);

        const std::array<int32_t, 3> seq{42, bad_tok, 7};
        SEPPIA_TEST_THROWS(models::validate_sampled_tokens(seq, k_vocab), std::runtime_error);
    }
}

}

int main() {
    return seppia::test::run("models_dflash2", [] {
        test_enum_and_config();
        test_checkpoint_detection();
        test_codebook_layout_and_vram_policy();
        test_dflash2_discovery_and_suffix_policy();
        test_shortlist_tier_plan_and_compact_q4_policy();
        test_shared_weights_vocab_and_anchor_validation();
#ifdef SEPPIA_HAS_CUDA
        test_nn_ctx_measure_sizing();
#endif
    });
}
