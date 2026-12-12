#include "models/common/dflash2.h"
#ifdef SEPPIA_HAS_CUDA
#include "kernels/dense/dense.h"
#endif
#include "seppia/draft.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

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
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_o, 7, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_h, 9, 16));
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
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_q6k, 7));
    const weights::Dense w_i4{nullptr, nullptr, nullptr, nullptr, 2048, 10240, 128,
                              weights::DenseFormat::int4};
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 8));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_int4_gemv(w_i4, 9));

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

    SEPPIA_TEST_THROWS(measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_q8, -1),
                       std::runtime_error);
    const weights::Dense w_bad = make_unembed(248320, 1024, weights::DenseFormat::bf16, aligned_ptr);
    SEPPIA_TEST_THROWS(measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, w_bad),
                       std::runtime_error);
}
#endif

}

int main() {
    return seppia::test::run("models_dflash2", [] {
        test_enum_and_config();
        test_checkpoint_detection();
#ifdef SEPPIA_HAS_CUDA
        test_nn_ctx_measure_sizing();
#endif
    });
}
