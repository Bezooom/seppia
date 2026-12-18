#include "gguf_writer.h"
#include "models/common/registry.h"
#include "models/qwen35/arch.h"
#include "models/qwen35/probe.h"
#include "models/qwen35/prompt.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace {

using namespace seppia;
namespace q35 = seppia::models::qwen35;

void write_synthetic_qwen35_gguf(const std::filesystem::path& path, uint32_t block_count,
                                 uint32_t nextn_layers) {
    test::GgufWriter w;
    w.header(0, 21);
    w.kv_str("general.architecture", "qwen35moe");
    w.kv_u32("qwen35moe.embedding_length", 2048);
    w.kv_u32("qwen35moe.block_count", block_count);
    w.kv_u32("qwen35moe.attention.head_count", 16);
    w.kv_u32("qwen35moe.attention.head_count_kv", 2);
    w.kv_u32("qwen35moe.attention.key_length", 256);
    w.kv_u32("qwen35moe.expert_feed_forward_length", 512);
    w.kv_u32("qwen35moe.expert_shared_feed_forward_length", 512);
    w.kv_u32("qwen35moe.expert_count", 256);
    w.kv_u32("qwen35moe.expert_used_count", 8);
    w.kv_u32("qwen35moe.vocab_size", 248320);
    w.kv_u32("qwen35moe.rope.dimension_count", 64);
    w.kv_f32("qwen35moe.rope.freq_base", 10000000.0f);
    w.kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32("qwen35moe.full_attention_interval", 4);
    w.kv_u32("qwen35moe.ssm.group_count", 16);
    w.kv_u32("qwen35moe.ssm.time_step_rank", 32);
    w.kv_u32("qwen35moe.ssm.state_size", 128);
    w.kv_u32("qwen35moe.ssm.conv_kernel", 4);
    w.kv_u32("qwen35moe.nextn_predict_layers", nextn_layers);
    w.kv_u32("tokenizer.ggml.eos_token_id", 248044);
    w.pad_to(32);
    w.write_to(path);
}

void verify_qwen35_config(const ModelConfig& cfg) {
    SEPPIA_TEST_EQ(cfg.hidden, 2048);
    SEPPIA_TEST_EQ(cfg.num_layers, 40);
    SEPPIA_TEST_EQ(cfg.full_visits, 10);
    SEPPIA_TEST_EQ(cfg.q_heads, 16);
    SEPPIA_TEST_EQ(cfg.kv_heads, 2);
    SEPPIA_TEST_EQ(cfg.head_dim, 256);
    SEPPIA_TEST_EQ(cfg.rotary_dim, 64);
    SEPPIA_TEST_EQ(cfg.inter_size, 512);
    SEPPIA_TEST_EQ(cfg.shared_inter_size, 512);
    SEPPIA_TEST_EQ(cfg.experts, 256);
    SEPPIA_TEST_EQ(cfg.top_k, 8);
    SEPPIA_TEST_EQ(cfg.vocab_size, 248320);
    SEPPIA_TEST_EQ(cfg.hc_count, 1);
    SEPPIA_TEST_EQ(cfg.hc_lowrank, 0);
    SEPPIA_TEST_EQ(cfg.full_attn_interval, 4);
    SEPPIA_TEST_EQ(cfg.gdn_k_heads, 16);
    SEPPIA_TEST_EQ(cfg.gdn_v_heads, 32);
    SEPPIA_TEST_EQ(cfg.gdn_head_dim, 128);
    SEPPIA_TEST_EQ(cfg.gdn_conv_k, 4);
    SEPPIA_TEST_EQ(cfg.indexer_q_heads, 0);
    SEPPIA_TEST_EQ(cfg.indexer_head_dim, 0);
    SEPPIA_TEST_EQ(cfg.indexer_budget, 0);
    SEPPIA_TEST_EQ(cfg.indexer_compress_ratio, 0);
    SEPPIA_TEST_EQ(cfg.ple_layer_idx, -1);
    SEPPIA_TEST_CHECK(cfg.rope_theta > 9999000.0f && cfg.rope_theta < 10001000.0f);
    SEPPIA_TEST_CHECK(cfg.rms_norm_eps > 0.9e-6f && cfg.rms_norm_eps < 1.1e-6f);
}

void test_classify_and_registry_dispatch() {
    SEPPIA_TEST_CHECK(models::classify_arch("qwen3_5_moe") == models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen3_5_moe_text") == models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen35moe") == models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(models::classify_arch("Qwen3_5MoeForConditionalGeneration") ==
                      models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen3_6_moe") == models::ArchFamily::qwen35);

    SEPPIA_TEST_CHECK(models::classify_arch("qwen3") == models::ArchFamily::qwen3);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen3_moe") == models::ArchFamily::qwen3);
    SEPPIA_TEST_CHECK(models::classify_arch("Qwen3MoeForCausalLM") == models::ArchFamily::qwen3);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4_moe") == models::ArchFamily::qwen4);
}

void test_hf_config_probe() {
    test::TempDir tmp("seppia_qwen35_hf_probe");
    const std::filesystem::path dir = tmp.child("qwen36_35b_a3b");
    test::write_text_file(
        dir / "config.json",
        R"({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "image_token_id": 248056,
            "eos_token_id": 248044,
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "vocab_size": 248320,
                "full_attention_interval": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "mtp_num_hidden_layers": 1,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10]
                }
            },
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "num_heads": 16,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "out_hidden_size": 2048
            }
        })");

    const std::string st_hdr =
        R"({"model.language_model.norm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
    {
        std::string bytes;
        const uint64_t hdr_len = static_cast<uint64_t>(st_hdr.size());
        bytes.append(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        bytes.append(st_hdr);
        bytes.append(4, '\0');
        test::write_text_file(dir / "model.safetensors", bytes);
    }

    const models::DetectedModel det = models::detect_model(dir);
    SEPPIA_TEST_CHECK(det.family == models::ArchFamily::qwen35);
    verify_qwen35_config(det.config);
    SEPPIA_TEST_EQ(det.config.ple_image_token_id, 248056);
    SEPPIA_TEST_CHECK(det.config.has_mtp);
    SEPPIA_TEST_EQ(det.config.num_nextn_predict_layers, 1);

    const models::Family* fam = models::find_family(models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(fam != nullptr);
    models::FootprintProbeInput fp_in{};
    fp_in.model_path = dir;
    fp_in.config = det.config;
    const gpu::ModelFootprint fp = models::probe_footprint(det, fp_in);
    SEPPIA_TEST_EQ(fp.default_kv_format, kv::Format::int8);
    SEPPIA_TEST_CHECK(fp.prefer_default_kv_format);
    SEPPIA_TEST_CHECK(fp.has_slot_checkpoints);
    SEPPIA_TEST_CHECK(fp.bytes_per_checkpoint >= q35::gdn_state_bytes(det.config));
    SEPPIA_TEST_CHECK(fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)].bytes_per_page > 0);
    SEPPIA_TEST_EQ(fp.kv_by_format[static_cast<std::size_t>(kv::Format::tq4)].bytes_per_page,
                   std::size_t{0});
}

void test_gguf_probe() {
    test::TempDir tmp("seppia_qwen35_gguf_probe");
    const std::filesystem::path gguf_path = tmp.child("qwen35_35b_a3b.gguf");
    write_synthetic_qwen35_gguf(gguf_path, 41, 1);

    const models::DetectedModel det = models::detect_model(gguf_path);
    SEPPIA_TEST_CHECK(det.family == models::ArchFamily::qwen35);
    verify_qwen35_config(det.config);
    SEPPIA_TEST_CHECK(det.config.has_mtp);
    SEPPIA_TEST_EQ(det.config.num_nextn_predict_layers, 1);

    const std::filesystem::path gguf_no_mtp = tmp.child("qwen35_no_mtp.gguf");
    write_synthetic_qwen35_gguf(gguf_no_mtp, 40, 0);
    const models::DetectedModel det2 = models::detect_model(gguf_no_mtp);
    SEPPIA_TEST_CHECK(det2.family == models::ArchFamily::qwen35);
    SEPPIA_TEST_EQ(det2.config.num_layers, 40);
    SEPPIA_TEST_CHECK(!det2.config.has_mtp);
    SEPPIA_TEST_EQ(det2.config.num_nextn_predict_layers, 0);
}

void test_layer_layout_and_kv_sizing() {
    const ModelConfig cfg = ModelConfig::qwen35_35b_a3b();
    verify_qwen35_config(cfg);

    SEPPIA_TEST_EQ(q35::full_layer_count(cfg), 10);
    SEPPIA_TEST_EQ(q35::gdn_layer_count(cfg), 30);

    int full_seen = 0;
    int gdn_seen = 0;
    for (int il = 0; il < cfg.num_layers; ++il) {
        if (q35::is_full_layer(il, cfg.full_attn_interval)) {
            SEPPIA_TEST_EQ(q35::full_layer_slot(il, cfg.full_attn_interval), full_seen);
            ++full_seen;
        } else {
            SEPPIA_TEST_EQ(q35::gdn_layer_slot(il, cfg.full_attn_interval), gdn_seen);
            ++gdn_seen;
        }
    }
    SEPPIA_TEST_EQ(full_seen, 10);
    SEPPIA_TEST_EQ(gdn_seen, 30);

    const std::size_t kv_bf16 = q35::total_kv_bytes(kv::Format::bf16, 1024, cfg);
    const std::size_t kv_int8 = q35::total_kv_bytes(kv::Format::int8, 1024, cfg);
    const std::size_t kv_fp8 = q35::total_kv_bytes(kv::Format::fp8, 1024, cfg);
    const std::size_t kv_seal4 = q35::total_kv_bytes(kv::Format::seal4, 1024, cfg);
    const std::size_t kv_seal2 = q35::total_kv_bytes(kv::Format::seal2, 1024, cfg);
    SEPPIA_TEST_CHECK(kv_bf16 > kv_int8);
    SEPPIA_TEST_CHECK(kv_int8 > 0);
    SEPPIA_TEST_CHECK(kv_fp8 > 0);
    SEPPIA_TEST_CHECK(kv_seal4 > 0);
    SEPPIA_TEST_CHECK(kv_seal2 > 0);
    const std::size_t pg_int8 = q35::layer_kv_bytes(kv::Format::int8, 1024, cfg).total();
    const std::size_t pg_seal4 = q35::layer_kv_bytes(kv::Format::seal4, 1024, cfg).total();
    const std::size_t pg_seal2 = q35::layer_kv_bytes(kv::Format::seal2, 1024, cfg).total();
    SEPPIA_TEST_CHECK(pg_seal4 > 0 && pg_seal4 < pg_int8);
    SEPPIA_TEST_CHECK(pg_seal2 > 0 && pg_seal2 < pg_seal4);
    SEPPIA_TEST_CHECK(q35::gdn_state_bytes(cfg) > 0);

    SEPPIA_TEST_CHECK(q35::supports_kv_format(kv::Format::bf16));
    SEPPIA_TEST_CHECK(q35::supports_kv_format(kv::Format::fp8));
    SEPPIA_TEST_CHECK(q35::supports_kv_format(kv::Format::int8));
    SEPPIA_TEST_CHECK(q35::supports_kv_format(kv::Format::seal4));
    SEPPIA_TEST_CHECK(q35::supports_kv_format(kv::Format::seal2));
    SEPPIA_TEST_CHECK(!q35::supports_kv_format(kv::Format::tq4));

    const text::ChatDialect& dialect = q35::chat_dialect();
    SEPPIA_TEST_CHECK(!dialect.probe_token.empty());
    SEPPIA_TEST_CHECK(!dialect.image_placeholder.empty());
    SEPPIA_TEST_CHECK(!dialect.fallback_template.empty());
}

void write_safetensors_file(const std::filesystem::path& path, const std::string& header_json,
                            std::size_t payload_bytes) {
    std::string bytes;
    const uint64_t hdr_len = static_cast<uint64_t>(header_json.size());
    bytes.append(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    bytes.append(header_json);
    bytes.append(payload_bytes, '\0');
    test::write_text_file(path, bytes);
}

void test_official_fp8_and_bf16_footprint() {
    test::TempDir tmp("seppia_qwen36_fp8_bf16_probe");
    const std::filesystem::path fp8_dir = tmp.child("qwen36_fp8");
    test::write_text_file(
        fp8_dir / "config.json",
        R"({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "image_token_id": 248056,
            "eos_token_id": 248044,
            "quantization_config": {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": ["model.visual.*"]
            },
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "vocab_size": 248320,
                "full_attention_interval": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "mtp_num_hidden_layers": 1,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10]
                }
            },
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "num_heads": 16,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "out_hidden_size": 2048
            }
        })");

    const std::string fp8_hdr =
        R"({"model.language_model.layers.0.linear_attn.in_proj_qkv.weight":{"dtype":"F8_E4M3","shape":[128,128],"data_offsets":[0,16384]},)"
        R"("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv":{"dtype":"BF16","shape":[1,1],"data_offsets":[16384,16386]},)"
        R"("model.language_model.layers.0.linear_attn.in_proj_z.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[16386,49154]},)"
        R"("model.language_model.layers.0.mlp.experts.0.gate_proj.weight":{"dtype":"F8_E4M3","shape":[128,128],"data_offsets":[49154,65538]},)"
        R"("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv":{"dtype":"BF16","shape":[1,1],"data_offsets":[65538,65540]},)"
        R"("lm_head.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[65540,98308]},)"
        R"("model.visual.merger.linear_fc2.weight":{"dtype":"BF16","shape":[16,16],"data_offsets":[98308,98820]}})";
    write_safetensors_file(fp8_dir / "model.safetensors", fp8_hdr, 98820);

    const models::DetectedModel det_fp8 = models::detect_model(fp8_dir);
    SEPPIA_TEST_CHECK(det_fp8.family == models::ArchFamily::qwen35);
    verify_qwen35_config(det_fp8.config);
    SEPPIA_TEST_CHECK(det_fp8.config.has_mtp);

    models::FootprintProbeInput in_fp8{};
    in_fp8.model_path = fp8_dir;
    in_fp8.config = det_fp8.config;
    in_fp8.profile.precision.dense = weights::DenseFormat::fp8;
    const gpu::ModelFootprint fp_fp8 = models::probe_footprint(det_fp8, in_fp8);
    SEPPIA_TEST_CHECK(fp_fp8.static_dense_bytes > 0);
    SEPPIA_TEST_CHECK(fp_fp8.lm_head_bytes > 0);
    SEPPIA_TEST_CHECK(
        fp_fp8.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)].bytes_per_page > 0);

    models::FootprintProbeInput in_bf16 = in_fp8;
    in_bf16.profile.precision.dense = weights::DenseFormat::bf16;
    const gpu::ModelFootprint fp_bf16 = models::probe_footprint(det_fp8, in_bf16);

    models::FootprintProbeInput in_mx = in_fp8;
    in_mx.profile.precision.dense = weights::DenseFormat::mxfp8;
    const gpu::ModelFootprint fp_mx = models::probe_footprint(det_fp8, in_mx);

    SEPPIA_TEST_CHECK(fp_bf16.static_dense_bytes > fp_fp8.static_dense_bytes);
    SEPPIA_TEST_EQ(fp_mx.static_dense_bytes, fp_fp8.static_dense_bytes);
    SEPPIA_TEST_EQ(fp_mx.lm_head_bytes, fp_fp8.lm_head_bytes);
}

void test_mxfp8_slice_dense_rows() {
    std::vector<uint8_t> data(std::size_t{12352} * 2048u, 0u);
    std::vector<uint8_t> scales(std::size_t{12352} * (2048u / 32u), 0u);
    std::vector<uint8_t> swz(std::size_t{97} * 16u * 512u, 0u);

    weights::Dense w{};
    w.data = data.data();
    w.scales = scales.data();
    w.swizzled_scales = swz.data();
    w.rows = 12352;
    w.cols = 2048;
    w.format = weights::DenseFormat::mxfp8;

    const auto ba = q35::slice_dense_rows(w, 12288, 64);
    SEPPIA_TEST_CHECK(ba.has_value());
    SEPPIA_TEST_EQ(ba->rows, 64);
    SEPPIA_TEST_EQ(ba->cols, 2048);
    SEPPIA_TEST_EQ(ba->data, static_cast<const void*>(data.data() + std::size_t{12288} * 2048u));
    SEPPIA_TEST_EQ(ba->scales,
                   static_cast<const void*>(scales.data() + std::size_t{12288} * (2048u / 32u)));
    SEPPIA_TEST_CHECK(ba->swizzled_scales == nullptr);

    const auto kv = q35::slice_dense_rows(w, 8192, 1024);
    SEPPIA_TEST_CHECK(kv.has_value());
    SEPPIA_TEST_EQ(kv->rows, 1024);
    SEPPIA_TEST_EQ(kv->swizzled_scales,
                   static_cast<const void*>(swz.data() + std::size_t{64} * 16u * 512u));
}

}  // namespace

int main() {
    test_classify_and_registry_dispatch();
    test_hf_config_probe();
    test_gguf_probe();
    test_layer_layout_and_kv_sizing();
    test_official_fp8_and_bf16_footprint();
    test_mxfp8_slice_dense_rows();
    return 0;
}
