#include "core/os.h"
#include "image/image.h"
#include "models/common/registry.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/name_map.h"
#include "models/deepseek/probe.h"
#include "models/deepseek/prompt_format.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace seppia;
using namespace seppia::models::deepseek;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        path = fs::temp_directory_path() / (std::string("seppia_ds_probe_") + tag);
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_file(const fs::path& p, const std::string& content) {
    std::ofstream f(p, std::ios::binary);
    SEPPIA_TEST_CHECK(f.good());
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.close();
}

void test_arch_detection_and_kv_math() {
    SEPPIA_TEST_EQ(models::classify_arch("DeepseekV41ForCausalLM"), models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek_v41"), models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek41"), models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(models::classify_arch("DeepseekV3ForCausalLM"), models::ArchFamily::unknown);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek_v3"), models::ArchFamily::unknown);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek_v2"), models::ArchFamily::unknown);

    TempDir td("hf_valid");
    nlohmann::json cfg = {
        {"model_type", "deepseek_v41"},
        {"architectures", {"DeepseekV41ForCausalLM"}},
        {"hidden_size", 5120},
        {"num_hidden_layers", 40},
        {"num_attention_heads", 64},
        {"kv_lora_rank", 512},
        {"qk_rope_head_dim", 64},
        {"q_lora_rank", 1280},
        {"o_lora_rank", 1024},
        {"o_groups", 8},
        {"moe_intermediate_size", 2304},
        {"shared_expert_intermediate_size", 2304},
        {"n_routed_experts", 384},
        {"num_experts_per_tok", 6},
        {"vocab_size", 129280},
        {"hc_count", 4},
        {"hc_sinkhorn_iters", 20},
        {"routed_scaling_factor", 1.5},
        {"swiglu_limit", 10.0},
        {"num_nextn_predict_layers", 3},
    };
    write_file(td.path / "config.json", cfg.dump(2));

    const auto det = models::detect_model(td.path);
    SEPPIA_TEST_EQ(det.family, models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(det.config.hidden, 5120);
    SEPPIA_TEST_EQ(det.config.num_layers, 40);
    SEPPIA_TEST_EQ(det.config.experts, 384);
    SEPPIA_TEST_EQ(det.config.top_k, 6);
    SEPPIA_TEST_EQ(det.config.router_score, RouterScore::softplus_sqrt);
    SEPPIA_TEST_EQ(det.config.rope_kind, RopeKind::interleaved);
    SEPPIA_TEST_EQ(det.config.kv_bytes_per_token_fp8, 920);
    SEPPIA_TEST_EQ(det.config.kv_bytes_per_token_fp16, 3200);

    const std::size_t fp8_1m = kv::total_bytes(kv::Format::fp8, 1048576, det.config);
    const std::size_t fp16_1m = kv::total_bytes(kv::Format::bf16, 1048576, det.config);
    SEPPIA_TEST_EQ(fp8_1m, 1048576ULL * 920ULL);
    SEPPIA_TEST_EQ(fp16_1m, 1048576ULL * 3200ULL);

    {
        std::ofstream sf(td.path / "model.safetensors", std::ios::binary | std::ios::trunc);
        const uint64_t hlen = 2;
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write("{}", 2);
    }
    models::FootprintProbeInput fpin{};
    fpin.model_path = td.path;
    fpin.config = det.config;
    const gpu::ModelFootprint fp = models::probe_footprint(det, fpin);
    SEPPIA_TEST_EQ(fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)].bytes_per_page,
                   std::size_t{920} * 16u);
    SEPPIA_TEST_EQ(fp.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)].bytes_per_page,
                   std::size_t{3200} * 16u);

    const Schedule sched = Schedule::from_model_path(td.path, det.config);
    SEPPIA_TEST_EQ(sched.kv_bytes_per_token(false), 920);
    SEPPIA_TEST_EQ(sched.kv_bytes_per_token(true), 3200);
    SEPPIA_TEST_CHECK(sched.is_kv_source(2));
    SEPPIA_TEST_CHECK(sched.is_kv_source(8));
    SEPPIA_TEST_CHECK(sched.is_kv_source(14));
    SEPPIA_TEST_CHECK(sched.is_kv_source(20));
    SEPPIA_TEST_CHECK(!sched.is_kv_source(0));
    SEPPIA_TEST_CHECK(sched.is_engram_layer(1));
    SEPPIA_TEST_CHECK(sched.is_engram_layer(14));
}

void test_unhappy_configs() {
    {
        TempDir td("bad_hc");
        nlohmann::json cfg = {
            {"model_type", "deepseek_v41"},
            {"num_hidden_layers", 4},
            {"hc_count", 2},
        };
        write_file(td.path / "config.json", cfg.dump());
        SEPPIA_TEST_THROWS(models::detect_model(td.path), std::exception);
    }
    {
        TempDir td("bad_ratios");
        nlohmann::json cfg = {
            {"model_type", "deepseek_v41"},
            {"num_hidden_layers", 4},
            {"hc_count", 4},
            {"compress_ratios", {0, 2}},
        };
        write_file(td.path / "config.json", cfg.dump());
        SEPPIA_TEST_THROWS(models::detect_model(td.path), std::exception);
    }
    {
        TempDir td("corrupt_json");
        write_file(td.path / "config.json", "{not_json");
        SEPPIA_TEST_THROWS(models::detect_model(td.path), std::exception);
    }
}

void test_vision_grid_spec() {
    const int n_h = 6;
    const int n_w = 8;
    const int h_px = n_h * k_vision_grid.tile_px;
    const int w_px = n_w * k_vision_grid.tile_px;
    SEPPIA_TEST_EQ(k_vision_grid.tokens(h_px, w_px), n_h * (n_w + 1) + 2);
    SEPPIA_TEST_EQ(image::tokens(h_px, w_px, k_vision_grid), n_h * (n_w + 1) + 2);

    const auto [fit_h, fit_w] = image::fit(2000, 1000, k_vision_grid);
    SEPPIA_TEST_CHECK(fit_h % k_vision_grid.tile_px == 0);
    SEPPIA_TEST_CHECK(fit_w % k_vision_grid.tile_px == 0);
    SEPPIA_TEST_CHECK(k_vision_grid.tokens(fit_h, fit_w) <= k_vision_grid.max_tokens);
}

void test_mxfp4_repack_oracle() {
    constexpr int rows = 2;
    constexpr int cols = 64;
    constexpr std::size_t n_blk = rows * (cols / 32);
    std::vector<uint8_t> hf_codes(n_blk * 16u);
    std::vector<uint8_t> hf_scales(n_blk);
    for (std::size_t b = 0; b < n_blk; ++b) {
        hf_scales[b] = static_cast<uint8_t>(120u + b);
        for (int i = 0; i < 16; ++i) {
            const uint8_t lo = static_cast<uint8_t>((2 * i + b) & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>((2 * i + 1 + b) & 0x0Fu);
            hf_codes[b * 16u + static_cast<std::size_t>(i)] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    std::vector<uint8_t> ggml(n_blk * 17u, 0u);
    repack_mxfp4_hf_to_ggml(hf_codes, hf_scales, ggml, rows, cols);

    for (std::size_t b = 0; b < n_blk; ++b) {
        const uint8_t* blk = ggml.data() + b * 17u;
        SEPPIA_TEST_EQ(blk[0], hf_scales[b]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t expected_lo = static_cast<uint8_t>((j + b) & 0x0Fu);
            const uint8_t expected_hi = static_cast<uint8_t>((j + 16 + b) & 0x0Fu);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(blk[1 + j] & 0x0Fu), expected_lo);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(blk[1 + j] >> 4), expected_hi);
        }
    }
}

void test_tokenizer_split_and_dsml_chat() {
    nlohmann::json vocab = nlohmann::json::object();
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const uint32_t cp = direct ? static_cast<uint32_t>(b) : (256u + static_cast<uint32_t>(extra++));
        std::string s;
        if (cp < 0x80u) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        vocab[s] = b;
    }
    nlohmann::json tj = {
        {"version", "1.0"},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           {{{"type", "Split"}, {"pattern", {{"Regex", "\\p{N}{1,3}"}}}, {"behavior", "Isolated"}},
            {{"type", "Split"},
             {"pattern", {{"Regex", "[\\p{Han}\\p{Hiragana}\\p{Katakana}]+"}}},
             {"behavior", "Isolated"}},
            {{"type", "Split"},
             {"pattern", {{"Regex", "\\s+|\\w+|[^\\s\\w]+"}}},
             {"behavior", "Isolated"}},
            {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}}}}},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"vocab", vocab},
          {"merges", nlohmann::json::array()}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", nlohmann::json::array()},
    };
    const text::Tokenizer tok = text::Tokenizer::from_json(tj.dump());
    SEPPIA_TEST_EQ(tok.split_rule(), text::Tokenizer::SplitRule::cjk_numeric_v1);
    const auto ids = tok.encode("Hello 1234567!", false);
    SEPPIA_TEST_EQ(tok.decode(ids), std::string("Hello 1234567!"));

    const text::ChatDialect& d = chat_dialect();
    SEPPIA_TEST_CHECK(d.tag_tools.active());
    SEPPIA_TEST_EQ(d.tag_tools.invoke_open, "<｜DSML｜invoke name=\"");
    SEPPIA_TEST_EQ(d.tag_tools.param_string_true_attr, "\" string=\"true");
    SEPPIA_TEST_EQ(d.tag_tools.param_string_false_attr, "\" string=\"false");
    SEPPIA_TEST_EQ(d.fallback_image_placeholder_id, 129264);
}

}  // namespace

int main() {
    test_arch_detection_and_kv_math();
    test_unhappy_configs();
    test_vision_grid_spec();
    test_mxfp4_repack_oracle();
    test_tokenizer_split_and_dsml_chat();
    return 0;
}
