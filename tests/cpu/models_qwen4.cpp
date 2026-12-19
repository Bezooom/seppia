#include "core/os.h"
#include "core/safetensors.h"
#include "kernels/common/format_predicates.h"
#include "models/common/registry.h"
#include "models/common/weight_helpers.h"
#include "models/qwen4/arch.h"
#include "models/common/mtp_window.h"
#include "models/qwen4/ple.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/memory_plan.h"
#include "gguf_writer.h"
#include "test_support.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace seppia;
namespace q4 = seppia::models::qwen4;

void write_synthetic_qwen4_gguf(const std::filesystem::path& path) {
    test::GgufWriter w;
    w.header(0, 27);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.embedding_length", 2048);
    w.kv_u32("qwen4exp.block_count", 40);
    w.kv_u32("qwen4exp.attention.head_count", 16);
    w.kv_u32("qwen4exp.attention.head_count_kv", 2);
    w.kv_u32("qwen4exp.attention.key_length", 256);
    w.kv_u32("qwen4exp.expert_feed_forward_length", 512);
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length", 512);
    w.kv_u32("qwen4exp.expert_count", 256);
    w.kv_u32("qwen4exp.expert_used_count", 8);
    w.kv_u32("qwen4exp.vocab_size", 248320);
    w.kv_u32("qwen4exp.rope.dimension_count", 64);
    w.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32("qwen4exp.full_attention_interval", 4);
    w.kv_u32("qwen4exp.hyper_connection.count", 4);
    w.kv_u32("qwen4exp.hyper_connection.low_rank", 256);
    w.kv_u32("qwen4exp.ssm.group_count", 16);
    w.kv_u32("qwen4exp.ssm.time_step_rank", 32);
    w.kv_u32("qwen4exp.ssm.state_size", 128);
    w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
    w.kv_u32("qwen4exp.attention.indexer.head_count", 4);
    w.kv_u32("qwen4exp.attention.indexer.key_length", 128);
    w.kv_u32("qwen4exp.attention.indexer.top_k", 2048);
    const std::array<uint32_t, 4> cr{0, 0, 0, 4};
    w.kv_u32_array("qwen4exp.attention.compress_ratios", cr);
    const std::array<uint32_t, 1> ple_l{1};
    w.kv_u32_array("qwen4exp.ple.layers", ple_l);
    w.kv_u32("qwen4exp.embedding_length_per_layer_input", 128);
    w.pad_to(32);
    w.write_to(path);
}

void verify_qwen4_config(const ModelConfig& cfg) {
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
    SEPPIA_TEST_EQ(cfg.hc_count, 4);
    SEPPIA_TEST_EQ(cfg.hc_lowrank, 256);
    SEPPIA_TEST_EQ(cfg.full_attn_interval, 4);
    SEPPIA_TEST_EQ(cfg.gdn_k_heads, 16);
    SEPPIA_TEST_EQ(cfg.gdn_v_heads, 32);
    SEPPIA_TEST_EQ(cfg.gdn_head_dim, 128);
    SEPPIA_TEST_EQ(cfg.gdn_conv_k, 4);
    SEPPIA_TEST_EQ(cfg.indexer_q_heads, 4);
    SEPPIA_TEST_EQ(cfg.indexer_head_dim, 128);
    SEPPIA_TEST_EQ(cfg.indexer_budget, 2048);
    SEPPIA_TEST_EQ(cfg.indexer_compress_ratio, 4);
    SEPPIA_TEST_EQ(cfg.ple_layer_idx, 1);
    SEPPIA_TEST_EQ(cfg.ple_embed_dim, 2048);
    SEPPIA_TEST_EQ(cfg.ple_ngram_size, 3);
    SEPPIA_TEST_EQ(cfg.ple_heads_per_ngram, 8);
    SEPPIA_TEST_EQ(cfg.ple_conv_k, 4);
    SEPPIA_TEST_CHECK(cfg.rope_theta > 9999000.0f && cfg.rope_theta < 10001000.0f);
    SEPPIA_TEST_CHECK(cfg.rms_norm_eps > 0.9e-6f && cfg.rms_norm_eps < 1.1e-6f);
}

void test_classify_and_detect() {
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4_moe") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4_moe_text") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4moe") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4exp") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("Qwen4MoeForConditionalGeneration") ==
                      models::ArchFamily::qwen4);

    test::TempDir tmp("seppia_qwen4_detect");
    const std::filesystem::path meta_dir = tmp.child("meta");
    test::write_text_file(
        meta_dir / "config.json",
        R"({"model_type":"qwen4_moe","image_token_id":248056,"text_config":{"model_type":"qwen4_moe_text",
            "hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,
            "head_dim":256,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
            "num_experts":256,"num_experts_per_tok":8,"vocab_size":248320,"rope_theta":10000000.0,
            "partial_rotary_factor":0.25,"rms_norm_eps":1e-6,"full_attention_interval":4,
            "hc_count":4,"hc_lowrank":256,"linear_num_key_heads":16,"linear_num_value_heads":32,
            "linear_key_head_dim":128,"linear_conv_kernel_dim":4,"indexer_n_heads":4,
            "indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
            "ple_layer_ids":[2],"ple_embed_dim":2048,"ngram_size":3,"heads_per_ngram":8,
            "ple_conv_kernel_size":4,"eos_token_id":[248044]}})");
    const models::DetectedModel det = models::detect_model(meta_dir);
    SEPPIA_TEST_CHECK(det.family == models::ArchFamily::qwen4);
    verify_qwen4_config(det.config);
    SEPPIA_TEST_EQ(det.config.ple_eos_token_id, 248044);
    SEPPIA_TEST_EQ(det.config.ple_image_token_id, 248056);

    const std::filesystem::path gguf_path = tmp.child("qwen4_synth.gguf");
    write_synthetic_qwen4_gguf(gguf_path);
    const models::DetectedModel gg = models::detect_model(gguf_path);
    SEPPIA_TEST_CHECK(gg.family == models::ArchFamily::qwen4);
    verify_qwen4_config(gg.config);
}

void test_layer_pattern() {
    int n_full = 0;
    int n_gdn = 0;
    for (int l = 0; l < 40; ++l) {
        if (q4::is_full_attn(l)) {
            SEPPIA_TEST_EQ(q4::full_attn_index(l), n_full);
            SEPPIA_TEST_EQ((l + 1) % 4, 0);
            ++n_full;
        } else {
            SEPPIA_TEST_EQ(q4::gdn_index(l), n_gdn);
            ++n_gdn;
        }
    }
    SEPPIA_TEST_EQ(n_full, 10);
    SEPPIA_TEST_EQ(n_gdn, 30);
}

void test_ple_hash_parity() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);
    SEPPIA_TEST_EQ(pp.n_heads, 16);
    SEPPIA_TEST_EQ(pp.head_dim, 128);
    SEPPIA_TEST_EQ(pp.multipliers[0], 29530122731463ULL);
    SEPPIA_TEST_EQ(pp.multipliers[1], 34567581377701ULL);
    SEPPIA_TEST_EQ(pp.multipliers[2], 28039637850985ULL);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[0], 10000019u);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[1], 10000079u);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[15], 10000339u);
    SEPPIA_TEST_EQ(pp.head_offsets[0], 0u);
    SEPPIA_TEST_EQ(pp.head_offsets[1], 10000019u);
    SEPPIA_TEST_EQ(pp.head_offsets[15], 150002747u);
    SEPPIA_TEST_EQ(pp.total_rows, 160003584ULL);

    const std::array<int32_t, 6> toks{100, 200, 300, 248044, 400, 500};
    std::array<int32_t, 6 * 16> rows{};
    q4::hash_tokens(pp, toks, {}, rows);

    SEPPIA_TEST_EQ(rows[0 * 16 + 0], 2913731);
    SEPPIA_TEST_EQ(rows[0 * 16 + 7], 79490590);
    SEPPIA_TEST_EQ(rows[0 * 16 + 8], 81114071);
    SEPPIA_TEST_EQ(rows[0 * 16 + 15], 150935214);

    SEPPIA_TEST_EQ(rows[1 * 16 + 0], 681080);
    SEPPIA_TEST_EQ(rows[1 * 16 + 15], 153009237);

    SEPPIA_TEST_EQ(rows[2 * 16 + 0], 7521405);
    SEPPIA_TEST_EQ(rows[2 * 16 + 15], 155698908);

    SEPPIA_TEST_EQ(rows[3 * 16 + 0], 6455991);
    SEPPIA_TEST_EQ(rows[3 * 16 + 15], 156871535);

    SEPPIA_TEST_EQ(rows[4 * 16 + 0], 2397995);
    SEPPIA_TEST_EQ(rows[4 * 16 + 15], 156627850);

    SEPPIA_TEST_EQ(rows[5 * 16 + 0], 822562);
    SEPPIA_TEST_EQ(rows[5 * 16 + 15], 154627477);

    std::array<int32_t, 6 * 16> step_rows{};
    for (std::size_t i = 0; i < toks.size(); ++i) {
        const std::span<const int32_t> prev(toks.data(), i);
        const std::span<const int32_t> cur(toks.data() + i, 1);
        const std::span<int32_t> dst(step_rows.data() + i * 16, 16);
        q4::hash_tokens(pp, cur, prev, dst);
    }
    SEPPIA_TEST_CHECK(step_rows == rows);
}

void test_memory_math_and_profiles() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const std::size_t gdn_b = q4::gdn_state_bytes(cfg);
    SEPPIA_TEST_EQ(gdn_b, std::size_t{30} * (3 * 8192 + 32 * 128 * 128) * sizeof(float));

    const std::size_t ple_conv_b = q4::ple_conv_state_bytes(cfg);
    SEPPIA_TEST_EQ(ple_conv_b, std::size_t{9} * 8192 * sizeof(float));

    const std::size_t kv_bf16 = q4::kv_cache_bytes(kv::Format::bf16, 4096, cfg);
    const std::size_t kv_fp8 = q4::kv_cache_bytes(kv::Format::fp8, 4096, cfg);
    const std::size_t kv_int8 = q4::kv_cache_bytes(kv::Format::int8, 4096, cfg);
    const std::size_t kv_seal2 = q4::kv_cache_bytes(kv::Format::seal2, 4096, cfg);
    SEPPIA_TEST_EQ(kv_bf16, std::size_t{10} * 4096 * 2 * 256 * 2 * 2);
    SEPPIA_TEST_EQ(kv_fp8, std::size_t{10} * 4096 * 2 * (256 + 256 + 8));
    SEPPIA_TEST_EQ(kv_int8, std::size_t{10} * 4096 * 2 * (256 + 256 + 32));
    SEPPIA_TEST_CHECK(kv_seal2 < kv_fp8 && kv_fp8 < kv_int8);

    for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
                           kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        SEPPIA_TEST_CHECK(q4::is_supported_kv_format(fmt));
        SEPPIA_TEST_CHECK(q4::resolve_kv_format(fmt) == fmt);
        SEPPIA_TEST_CHECK(q4::require_kv_format(fmt) == fmt);
        SEPPIA_TEST_CHECK(q4::kv_cache_bytes(fmt, 4096, cfg) > 0);
    }
    for (kv::Format fmt : {kv::Format::k8v4, kv::Format::int4, kv::Format::fp4, kv::Format::tq4,
                           kv::Format::tq3}) {
        SEPPIA_TEST_CHECK(!q4::is_supported_kv_format(fmt));
        SEPPIA_TEST_CHECK(!q4::resolve_kv_format(fmt).has_value());
        SEPPIA_TEST_THROWS((void)q4::require_kv_format(fmt), std::invalid_argument);
        SEPPIA_TEST_EQ(q4::kv_cache_bytes(fmt, 4096, cfg), std::size_t{0});
    }

    const std::size_t qsa_b = q4::qsa_index_bytes(65536, cfg);
    SEPPIA_TEST_EQ(qsa_b, std::size_t{10} * (4 * 128 * sizeof(float) + 16384 * 128));
    SEPPIA_TEST_EQ(q4::qsa_pool_bytes_per_token(cfg), std::size_t{320});
    const q4::KvLayerBytes fp8_page = q4::single_layer_kv_bytes(kv::Format::fp8, 16, cfg);
    SEPPIA_TEST_EQ(fp8_page.k, std::size_t{16} * 2 * 256);
    SEPPIA_TEST_EQ(fp8_page.v, std::size_t{16} * 2 * 256);
    SEPPIA_TEST_EQ(fp8_page.aux, std::size_t{16} * 2 * 8);
    SEPPIA_TEST_EQ(fp8_page.pool, std::size_t{4} * 128);
    SEPPIA_TEST_EQ(std::size_t{10} * fp8_page.sum(), std::size_t{16} * (10400 + 320));
    const q4::KvLayerBytes i8_page = q4::single_layer_kv_bytes(kv::Format::int8, 16, cfg);
    SEPPIA_TEST_EQ(i8_page.k, std::size_t{16} * 2 * 256);
    SEPPIA_TEST_EQ(i8_page.v, std::size_t{16} * 2 * 256);
    SEPPIA_TEST_EQ(i8_page.aux, std::size_t{16} * 2 * 32);
    SEPPIA_TEST_EQ(i8_page.pool, std::size_t{4} * 128);
    SEPPIA_TEST_EQ(std::size_t{10} * i8_page.sum(), std::size_t{16} * (10880 + 320));

    gpu::Facts f3090{};
    f3090.cc_major = 8;
    f3090.cc_minor = 6;
    f3090.sms = 82;
    f3090.vram_bytes = std::size_t{24} << 30;
    f3090.l2_bytes = std::size_t{6} << 20;
    f3090.has_fp8 = false;
    const gpu::Profile p3090 = gpu::pick(f3090, gpu::Preset::auto_pick, {}, cfg);
    SEPPIA_TEST_CHECK(p3090.precision.dense == weights::DenseFormat::int8);

    const std::size_t q4_seal2_fixed = kv::fixed_bytes(kv::Format::seal2, cfg) + q4::qsa_index_bytes(0, cfg);
    const gpu::KvFormatFootprint q4_seal2{
        .page_tokens = 16,
        .bytes_per_page = (q4::kv_cache_bytes(kv::Format::seal2, 16, cfg) -
                           kv::fixed_bytes(kv::Format::seal2, cfg)) +
                          (q4::qsa_index_bytes(16, cfg) - q4::qsa_index_bytes(0, cfg)),
        .fixed_bytes = q4_seal2_fixed,
    };
    const int fitted_4090 = gpu::largest_context(
        (std::size_t{4} << 30) - (std::size_t{320} << 20), q4_seal2, 131072);
    SEPPIA_TEST_EQ(fitted_4090, 131072);
}

std::size_t write_bf16_ple_safetensors(const std::filesystem::path& path, int rows, int cols) {
    const std::size_t data_bytes = static_cast<std::size_t>(rows) * cols * sizeof(uint16_t);
    const std::string header =
        "{\"model.layers.1.ple.ple_embedding.ngram_embedding.weight\":"
        "{\"dtype\":\"BF16\",\"shape\":[" +
        std::to_string(rows) + "," + std::to_string(cols) + "],\"data_offsets\":[0," +
        std::to_string(data_bytes) + "]}}";
    const uint64_t hlen = static_cast<uint64_t>(header.size());
    std::vector<uint16_t> raw(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            raw[static_cast<std::size_t>(r) * cols + c] =
                static_cast<uint16_t>((r << 8) | (c & 0xFF));
        }
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(data_bytes));
    return data_bytes;
}

void test_ple_host_table_gather_and_pretouch() {
    const test::ScopedEnv force_prefault("SEPPIA_PLE_PREFAULT", "1");
    const seppia::test::TempDir tmp("seppia_ple_test");
    constexpr int k_rows = 32;
    constexpr int k_cols = 128;
    const std::size_t data_bytes =
        write_bf16_ple_safetensors(tmp.child("model.safetensors"), k_rows, k_cols);

    const checkpoint::Bundle bundle(tmp.path());
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);
    q4::PleHostTable table;
    SEPPIA_TEST_CHECK(table.load_from_bundle(pp, bundle));
    SEPPIA_TEST_EQ(table.total_rows(), uint64_t{k_rows});
    SEPPIA_TEST_EQ(table.row_bytes(), static_cast<std::size_t>(k_cols) * sizeof(uint16_t));

    const std::array<int32_t, 5> ids{31, 0, 17, 5, 29};
    table.gather_rows_raw(ids, nullptr);

    std::vector<uint16_t> gathered(ids.size() * k_cols, 0);
    table.gather_rows_raw(ids, reinterpret_cast<std::byte*>(gathered.data()));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        for (int c = 0; c < k_cols; ++c) {
            const uint16_t expect = static_cast<uint16_t>((ids[i] << 8) | (c & 0xFF));
            SEPPIA_TEST_EQ(gathered[i * k_cols + c], expect);
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!table.prefault_done() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    SEPPIA_TEST_CHECK(table.prefault_done());
    SEPPIA_TEST_EQ(table.prefaulted_bytes(), data_bytes);

    q4::PleHostTable moved(std::move(table));
    SEPPIA_TEST_CHECK(moved.loaded());
    SEPPIA_TEST_CHECK(moved.prefault_done());

    q4::PleHostTable reassigned;
    SEPPIA_TEST_CHECK(reassigned.load_from_bundle(pp, bundle));
    reassigned = std::move(moved);
    SEPPIA_TEST_CHECK(reassigned.loaded());
    reassigned.stop_prefault();
}

std::filesystem::path pick_direct_test_root() {
#ifdef __linux__
    std::error_code ec;
    const std::filesystem::path var_tmp("/var/tmp");
    if (std::filesystem::is_directory(var_tmp, ec) && !ec) return var_tmp;
#endif
    return std::filesystem::temp_directory_path();
}

void write_ple_gguf(const std::filesystem::path& path, int rows, int cols, uint32_t ggml_type,
                    std::size_t row_bytes) {
    test::GgufWriter w;
    w.header(1, 1);
    w.kv_str("general.architecture", "qwen4exp");
    w.str("per_layer_token_embd.weight");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(static_cast<uint64_t>(cols));
    w.pod<uint64_t>(static_cast<uint64_t>(rows));
    w.pod<uint32_t>(ggml_type);
    w.pod<uint64_t>(0u);
    w.pad_to(32);

    std::vector<std::byte> payload(static_cast<std::size_t>(rows) * row_bytes);
    for (int r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < row_bytes; ++b) {
            payload[static_cast<std::size_t>(r) * row_bytes + b] =
                static_cast<std::byte>(((r * 131u) ^ (b * 17u) ^ (r >> 3)) & 0xFFu);
        }
    }
    w.raw(payload.data(), payload.size());
    w.write_to(path);
}

q4::PleHostTable load_direct_ple(const q4::PleParams& pp, const checkpoint::Bundle& bundle,
                                 std::size_t cache_bytes) {
    q4::PleHostTable tbl;
    SEPPIA_TEST_CHECK(tbl.load_from_bundle(pp, bundle, false));
    (void)tbl.enable_direct_io(cache_bytes);
    return tbl;
}

void verify_direct_vs_mmap_parity(const q4::PleParams& pp, const checkpoint::Bundle& bundle,
                                  const std::vector<int32_t>& ids, bool expect_single_shard) {
    q4::PleHostTable mmap_tbl;
    SEPPIA_TEST_CHECK(mmap_tbl.load_from_bundle(pp, bundle, false));
    SEPPIA_TEST_EQ(mmap_tbl.is_single_shard(), expect_single_shard);
    SEPPIA_TEST_CHECK(mmap_tbl.io_mode() == q4::PleIoMode::mmap);

    q4::PleHostTable direct_tbl;
    SEPPIA_TEST_CHECK(direct_tbl.load_from_bundle(pp, bundle, false));
    const bool unbuffered = direct_tbl.enable_direct_io();
    SEPPIA_TEST_CHECK(direct_tbl.io_mode() == q4::PleIoMode::direct);
    SEPPIA_TEST_EQ(direct_tbl.is_unbuffered_direct(), unbuffered);
    direct_tbl.start_prefault();
    SEPPIA_TEST_CHECK(!direct_tbl.prefault_done());
    SEPPIA_TEST_EQ(direct_tbl.prefaulted_bytes(), std::size_t{0});

    direct_tbl.gather_rows_raw(ids, nullptr);

    const std::size_t rb = mmap_tbl.row_bytes();
    SEPPIA_TEST_EQ(direct_tbl.row_bytes(), rb);
    SEPPIA_TEST_EQ(direct_tbl.total_rows(), mmap_tbl.total_rows());

    std::vector<std::byte> ref(ids.size() * rb, std::byte{0xAA});
    std::vector<std::byte> got(ids.size() * rb, std::byte{0x55});
    mmap_tbl.gather_rows_raw(ids, ref.data());
    direct_tbl.gather_rows_raw(ids, got.data());
    SEPPIA_TEST_CHECK(std::memcmp(ref.data(), got.data(), ref.size()) == 0);

    q4::PleHostTable cached_tbl;
    SEPPIA_TEST_CHECK(cached_tbl.load_from_bundle(pp, bundle, false));
    (void)cached_tbl.enable_direct_io(std::size_t{1} << 20);
    SEPPIA_TEST_CHECK(cached_tbl.io_mode() == q4::PleIoMode::direct);
    SEPPIA_TEST_CHECK(cached_tbl.has_ram_cache());
    SEPPIA_TEST_CHECK(cached_tbl.ram_cache_slots() >= 1024);
    SEPPIA_TEST_CHECK(cached_tbl.ram_cache_bytes() <= (std::size_t{1} << 20));
    std::vector<std::byte> got_cached(ids.size() * rb, std::byte{0x77});
    cached_tbl.gather_rows_raw(ids, got_cached.data());
    SEPPIA_TEST_CHECK(std::memcmp(ref.data(), got_cached.data(), ref.size()) == 0);

    const std::array<int32_t, 1> oob{static_cast<int32_t>(direct_tbl.total_rows())};
    const std::array<int32_t, 2> neg{0, -1};
    std::vector<std::byte> two(2 * rb);
    const uint64_t reads_before_oob = cached_tbl.cache_stats().disk_reads;
    SEPPIA_TEST_THROWS(direct_tbl.gather_rows_raw(oob, two.data()), std::exception);
    SEPPIA_TEST_THROWS(cached_tbl.gather_rows_raw(oob, two.data()), std::exception);
    SEPPIA_TEST_THROWS(cached_tbl.gather_rows_raw(neg, two.data()), std::exception);
    SEPPIA_TEST_EQ(cached_tbl.cache_stats().disk_reads, reads_before_oob);

    q4::PleHostTable moved(std::move(cached_tbl));
    SEPPIA_TEST_CHECK(moved.io_mode() == q4::PleIoMode::direct);
    SEPPIA_TEST_CHECK(moved.has_ram_cache());
    std::vector<std::byte> got_moved(ids.size() * rb, std::byte{0x33});
    moved.gather_rows_raw(ids, got_moved.data());
    SEPPIA_TEST_CHECK(std::memcmp(ref.data(), got_moved.data(), ref.size()) == 0);
}

void test_ple_direct_io_parity() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);
    const test::TempDir tmp("seppia_ple_direct", pick_direct_test_root());
    const std::filesystem::path& root = tmp.path();

    SEPPIA_TEST_EQ(q4::storage_row_bytes(weights::Storage::q4_1, 128), std::size_t{80});
    SEPPIA_TEST_THROWS(q4::storage_row_bytes(weights::Storage::q4_1, 48), std::exception);

    for (const auto& [filename, st, ggml_type, want_rb] : {
             std::tuple{"ple_iq4nl.gguf", weights::Storage::iq4_nl, uint32_t{20}, std::size_t{72}},
             std::tuple{"ple_q4_1.gguf", weights::Storage::q4_1, uint32_t{3}, std::size_t{80}},
             std::tuple{"ple_q8_0.gguf", weights::Storage::q8_0, uint32_t{8}, std::size_t{136}},
         }) {
        const std::filesystem::path gguf_path = root / filename;
        constexpr int k_rows = 300;
        constexpr int k_cols = 128;
        const std::size_t rb = q4::storage_row_bytes(st, k_cols);
        SEPPIA_TEST_EQ(rb, want_rb);

        write_ple_gguf(gguf_path, k_rows, k_cols, ggml_type, rb);

        const os::MappedFile probe(gguf_path);
        const std::size_t align = probe.direct_align_bytes();
        const checkpoint::Bundle bundle(gguf_path);

        std::vector<int32_t> small_ids{0, 1, 55, 56, 57, 113, 114, 170, 227, 298, 299};
        verify_direct_vs_mmap_parity(pp, bundle, small_ids, true);

        std::vector<int32_t> parallel_ids(2048);
        for (std::size_t i = 0; i < parallel_ids.size(); ++i) {
            parallel_ids[i] = static_cast<int32_t>((i * 37u + 13u) % k_rows);
        }
        verify_direct_vs_mmap_parity(pp, bundle, parallel_ids, true);

        if (align > 0) {
            q4::PleHostTable tbl;
            SEPPIA_TEST_CHECK(tbl.load_from_bundle(pp, bundle, false));
            SEPPIA_TEST_CHECK(tbl.enable_direct_io());
            SEPPIA_TEST_CHECK(tbl.is_unbuffered_direct());
        }
    }

    {
        const std::filesystem::path st_dir = root / "sharded";
        std::filesystem::create_directories(st_dir);
        constexpr int k_cols = 128;
        const std::size_t rb = static_cast<std::size_t>(k_cols) * sizeof(uint16_t);
        auto make_rows = [&](int row_base, int count) {
            std::vector<std::byte> out(static_cast<std::size_t>(count) * rb);
            for (int r = 0; r < count; ++r) {
                for (std::size_t b = 0; b < rb; ++b) {
                    out[static_cast<std::size_t>(r) * rb + b] =
                        static_cast<std::byte>(((row_base + r) * 29u + b * 7u + 3u) & 0xFFu);
                }
            }
            return out;
        };

        const std::string pfx = "model.layers.1.ple.ple_embedding.ngram_embedding.";
        const auto s0 = make_rows(0, 45);
        const auto s1 = make_rows(45, 37);
        const auto s2 = make_rows(82, 61);
        const std::vector<safetensors::WriteTensor> p0_tensors = {
            {pfx + "shard_0.weight", weights::Storage::bf16, {45, k_cols}, s0},
            {pfx + "shard_1.weight", weights::Storage::bf16, {37, k_cols}, s1},
        };
        const safetensors::WriteTensor p1_tensor{
            pfx + "shard_2.weight", weights::Storage::bf16, {61, k_cols}, s2};
        safetensors::write_file(st_dir / "part0.safetensors", p0_tensors);
        safetensors::write_file(st_dir / "part1.safetensors", std::span(&p1_tensor, 1));
        {
            std::ofstream idx(st_dir / "model.safetensors.index.json", std::ios::trunc);
            idx << "{\"weight_map\":{\"" << pfx << "shard_0.weight\":\"part0.safetensors\",\""
                << pfx << "shard_1.weight\":\"part0.safetensors\",\"" << pfx
                << "shard_2.weight\":\"part1.safetensors\"}}";
            SEPPIA_TEST_CHECK(idx.good());
        }

        const checkpoint::Bundle bundle(st_dir);
        constexpr int k_total_rows = 45 + 37 + 61;

        std::vector<int32_t> boundary_ids{0, 14, 15, 16, 44, 45, 60, 81, 82, 97, 98, 141, 142};
        verify_direct_vs_mmap_parity(pp, bundle, boundary_ids, false);

        std::vector<int32_t> parallel_ids(1536);
        for (std::size_t i = 0; i < parallel_ids.size(); ++i) {
            parallel_ids[i] = static_cast<int32_t>((i * 53u + 11u) % k_total_rows);
        }
        verify_direct_vs_mmap_parity(pp, bundle, parallel_ids, false);
    }

    {
        test::ScopedEnv low_ram("SEPPIA_HOST_RAM_MB", "64");
        SEPPIA_TEST_CHECK(q4::select_ple_host_io_mode(std::size_t{32} << 20) ==
                          q4::PleIoMode::direct);
        SEPPIA_TEST_EQ(q4::select_ple_cache_bytes(std::size_t{1} << 30, std::nullopt),
                       std::size_t{0});
        SEPPIA_TEST_EQ(q4::select_ple_cache_bytes(std::size_t{1} << 30, std::size_t{512} << 20),
                       std::size_t{0});
    }
    SEPPIA_TEST_EQ(q4::select_ple_cache_bytes(std::size_t{1} << 30, std::size_t{0}),
                   std::size_t{0});
    if (os::host_mem_info().effective_available_bytes() > (std::size_t{8} << 30)) {
        SEPPIA_TEST_CHECK(q4::select_ple_host_io_mode(std::size_t{1} << 20) == q4::PleIoMode::mmap);
        SEPPIA_TEST_EQ(q4::select_ple_cache_bytes(std::size_t{32} << 20, std::size_t{1} << 30),
                       std::size_t{32} << 20);
        const std::size_t auto_b = q4::select_ple_cache_bytes(std::size_t{8} << 30, std::nullopt);
        SEPPIA_TEST_CHECK(auto_b >= (std::size_t{64} << 20) && auto_b <= (std::size_t{2} << 30));
    }
}

void test_ple_direct_cache_dedup_collision_and_concurrency() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);
    const test::TempDir tmp("seppia_ple_cache_stress", pick_direct_test_root());
    const std::filesystem::path gguf_path = tmp.child("ple_stress.gguf");

    constexpr int k_rows = 4096;
    constexpr int k_cols = 128;
    const std::size_t rb = q4::storage_row_bytes(weights::Storage::iq4_nl, k_cols);

    write_ple_gguf(gguf_path, k_rows, k_cols, 20u, rb);

    {
        const os::MappedFile mf(gguf_path);
        std::array<std::byte, 64> buf{};
        const std::array<os::DirectReadOp, 2> zero_ops{
            os::DirectReadOp{0, nullptr, 0},
            os::DirectReadOp{0, buf.data(), 0},
        };
        mf.read_direct_batch(zero_ops);
        const std::array<os::DirectReadOp, 2> null_ops{
            os::DirectReadOp{0, buf.data(), 0},
            os::DirectReadOp{0, nullptr, 4096},
        };
        SEPPIA_TEST_THROWS(mf.read_direct_batch(null_ops), std::invalid_argument);
        const std::array<os::DirectReadOp, 2> oob_ops{
            os::DirectReadOp{0, buf.data(), 0},
            os::DirectReadOp{mf.size(), buf.data(), 4096},
        };
        SEPPIA_TEST_THROWS(mf.read_direct_batch(oob_ops), std::out_of_range);
    }

    const checkpoint::Bundle bundle(gguf_path);
    q4::PleHostTable ref_tbl;
    SEPPIA_TEST_CHECK(ref_tbl.load_from_bundle(pp, bundle, false));

    const std::array<int32_t, 4> dups{5, 5, 5, 5};
    std::vector<std::byte> dup_ref(dups.size() * rb);
    ref_tbl.gather_rows_raw(dups, dup_ref.data());

    {
        q4::PleHostTable uncached = load_direct_ple(pp, bundle, 0);
        SEPPIA_TEST_CHECK(!uncached.has_ram_cache());
        std::vector<std::byte> out(dups.size() * rb);
        uncached.gather_rows_raw(dups, out.data());
        SEPPIA_TEST_CHECK(std::memcmp(dup_ref.data(), out.data(), dup_ref.size()) == 0);
        const q4::PleCacheStats st = uncached.cache_stats();
        SEPPIA_TEST_EQ(st.disk_reads, uint64_t{1});
        SEPPIA_TEST_EQ(st.dedup_hits, uint64_t{3});

        const std::array<int32_t, 5> adj{55, 56, 57, 113, 114};
        std::vector<std::byte> adj_ref(adj.size() * rb);
        std::vector<std::byte> adj_out(adj.size() * rb);
        ref_tbl.gather_rows_raw(adj, adj_ref.data());
        uncached.gather_rows_raw(adj, adj_out.data());
        SEPPIA_TEST_CHECK(std::memcmp(adj_ref.data(), adj_out.data(), adj_ref.size()) == 0);
        SEPPIA_TEST_EQ(uncached.cache_stats().disk_reads, uint64_t{2});
    }

    {
        q4::PleHostTable cached = load_direct_ple(pp, bundle, std::size_t{1} << 20);
        SEPPIA_TEST_CHECK(cached.has_ram_cache());

        std::vector<std::byte> out(dups.size() * rb);
        cached.gather_rows_raw(dups, out.data());
        SEPPIA_TEST_CHECK(std::memcmp(dup_ref.data(), out.data(), dup_ref.size()) == 0);
        const q4::PleCacheStats s1 = cached.cache_stats();
        SEPPIA_TEST_EQ(s1.hits, uint64_t{0});
        SEPPIA_TEST_EQ(s1.dedup_hits, uint64_t{3});
        SEPPIA_TEST_EQ(s1.disk_reads, uint64_t{1});

        std::fill(out.begin(), out.end(), std::byte{0});
        cached.gather_rows_raw(dups, out.data());
        SEPPIA_TEST_CHECK(std::memcmp(dup_ref.data(), out.data(), dup_ref.size()) == 0);
        const q4::PleCacheStats s2 = cached.cache_stats();
        SEPPIA_TEST_EQ(s2.hits, uint64_t{4});
        SEPPIA_TEST_EQ(s2.disk_reads, uint64_t{1});

        const std::array<int32_t, 6> warm_ids{10, 11, 12, 200, 1500, 4095};
        cached.gather_rows_raw(warm_ids, nullptr);
        const uint64_t reads_after_warm = cached.cache_stats().disk_reads;
        SEPPIA_TEST_EQ(reads_after_warm - s2.disk_reads, uint64_t{4});
        std::vector<std::byte> warm_out(warm_ids.size() * rb);
        std::vector<std::byte> warm_ref(warm_ids.size() * rb);
        ref_tbl.gather_rows_raw(warm_ids, warm_ref.data());
        cached.gather_rows_raw(warm_ids, warm_out.data());
        SEPPIA_TEST_CHECK(std::memcmp(warm_ref.data(), warm_out.data(), warm_ref.size()) == 0);
        SEPPIA_TEST_EQ(cached.cache_stats().disk_reads, reads_after_warm);
    }

    {
        const std::size_t tiny_bytes = std::size_t{1024} * (rb + sizeof(uint32_t));
        q4::PleHostTable tiny = load_direct_ple(pp, bundle, tiny_bytes);
        SEPPIA_TEST_EQ(tiny.ram_cache_slots(), std::size_t{1024});

        std::vector<int32_t> all_ids(k_rows);
        for (int i = 0; i < k_rows; ++i) all_ids[static_cast<std::size_t>(i)] = i;
        std::vector<std::byte> ref_all(all_ids.size() * rb);
        ref_tbl.gather_rows_raw(all_ids, ref_all.data());
        std::vector<std::byte> got_all(all_ids.size() * rb);

        for (int round = 0; round < 10; ++round) {
            std::vector<int32_t> perm(k_rows);
            for (int i = 0; i < k_rows; ++i) {
                perm[static_cast<std::size_t>(i)] = (i * 257 + round * 97) % k_rows;
            }
            tiny.gather_rows_raw(perm, got_all.data());
            for (int i = 0; i < k_rows; ++i) {
                const std::size_t id = static_cast<std::size_t>(perm[static_cast<std::size_t>(i)]);
                SEPPIA_TEST_CHECK(std::memcmp(got_all.data() + static_cast<std::size_t>(i) * rb,
                                              ref_all.data() + id * rb, rb) == 0);
            }
        }

        std::atomic<bool> failed{false};
        std::thread pretoucher([&] {
            std::vector<int32_t> batch(512);
            for (int r = 0; r < 24; ++r) {
                for (int i = 0; i < 512; ++i) {
                    batch[static_cast<std::size_t>(i)] = (r * 173 + i * 31) % k_rows;
                }
                tiny.gather_rows_raw(batch, nullptr);
            }
        });
        std::thread reader([&] {
            std::vector<int32_t> batch(512);
            std::vector<std::byte> out(batch.size() * rb);
            for (int r = 0; r < 24; ++r) {
                for (int i = 0; i < 512; ++i) {
                    batch[static_cast<std::size_t>(i)] = (r * 131 + i * 29) % k_rows;
                }
                tiny.gather_rows_raw(batch, out.data());
                for (int i = 0; i < 512; ++i) {
                    const std::size_t id =
                        static_cast<std::size_t>(batch[static_cast<std::size_t>(i)]);
                    if (std::memcmp(out.data() + static_cast<std::size_t>(i) * rb,
                                    ref_all.data() + id * rb, rb) != 0) {
                        failed.store(true, std::memory_order_release);
                    }
                }
            }
        });
        pretoucher.join();
        reader.join();
        SEPPIA_TEST_CHECK(!failed.load(std::memory_order_acquire));
    }
}

void test_mtp_window() {
    using models::MtpWindow;
    MtpWindow w{32768, 0};

    SEPPIA_TEST_EQ(w.reanchor_for_prompt(0, 2048), 0);
    SEPPIA_TEST_EQ(w.pos_base, 0);
    SEPPIA_TEST_EQ(w.cell_of(0), 0);
    SEPPIA_TEST_EQ(w.cell_of(2047), 2047);
    SEPPIA_TEST_CHECK(w.contains(32767));
    SEPPIA_TEST_CHECK(!w.contains(32768));

    SEPPIA_TEST_EQ(w.reanchor_for_prompt(32768, 2048), 0);
    SEPPIA_TEST_EQ(w.pos_base, 32768);
    SEPPIA_TEST_CHECK(!w.contains(32767));
    SEPPIA_TEST_EQ(w.cell_of(32768), 0);
    SEPPIA_TEST_EQ(w.cell_of(34815), 2047);

    SEPPIA_TEST_EQ(w.reanchor_for_prompt(119100, 24), 0);
    SEPPIA_TEST_EQ(w.pos_base, 119100);
    const auto meta = w.encode_meta(119123);
    SEPPIA_TEST_EQ(meta[0], 119123);
    SEPPIA_TEST_EQ(meta[1], 119100);

    MtpWindow restored{32768, 0};
    SEPPIA_TEST_CHECK(restored.can_adopt_meta(meta));
    int pos = -1;
    int base = 0;
    SEPPIA_TEST_CHECK(restored.decode_meta(meta, pos, base));
    SEPPIA_TEST_EQ(pos, 119123);
    SEPPIA_TEST_EQ(base, 119100);
    restored.pos_base = base;
    SEPPIA_TEST_EQ(restored.cell_of(119123), 23);
    SEPPIA_TEST_EQ(restored.reanchor_for_prompt(119124, 24), 0);
    SEPPIA_TEST_EQ(restored.pos_base, 119100);

    const std::array<int32_t, 1> short_meta{5000};
    SEPPIA_TEST_CHECK(!restored.can_adopt_meta(short_meta));
    SEPPIA_TEST_CHECK(!restored.decode_meta(short_meta, pos, base));

    const std::array<int32_t, 2> bad_span{119123, 50000};
    SEPPIA_TEST_CHECK(!restored.can_adopt_meta(bad_span));

    const std::array<int32_t, 2> bad_neg_base{100, -1};
    SEPPIA_TEST_CHECK(!restored.can_adopt_meta(bad_neg_base));

    const std::array<int32_t, 2> empty_ok{-1, 0};
    SEPPIA_TEST_CHECK(restored.can_adopt_meta(empty_ok));
    const std::array<int32_t, 2> empty_bad{-1, 100};
    SEPPIA_TEST_CHECK(!restored.can_adopt_meta(empty_bad));

    MtpWindow tiny{64, 0};
    const int skip = tiny.reanchor_for_prompt(1000, 200);
    SEPPIA_TEST_EQ(skip, 168);
    SEPPIA_TEST_EQ(tiny.pos_base, 1168);
    SEPPIA_TEST_CHECK(tiny.contains(1199));
    SEPPIA_TEST_EQ(tiny.cell_of(1199), 31);
    SEPPIA_TEST_EQ(tiny.remaining_from(1199), 33);

    tiny.reanchor_at(200000);
    SEPPIA_TEST_EQ(tiny.pos_base, 200000);
    SEPPIA_TEST_EQ(tiny.cell_of(200000), 0);
    SEPPIA_TEST_EQ(tiny.remaining_from(200000), 64);

    constexpr int k_chunk = 128;
    const auto probes = models::mtp_kv_scratch_probe_tokens(k_chunk);
    const std::vector<int> widths(probes.begin(), probes.end());
    SEPPIA_TEST_EQ(widths.size(), static_cast<std::size_t>(k_chunk));
    for (int n = 1; n <= k_chunk; ++n) {
        SEPPIA_TEST_EQ(widths[static_cast<std::size_t>(n - 1)], n);
    }
    SEPPIA_TEST_CHECK(models::mtp_kv_scratch_probe_tokens(0).empty());
    auto fp8_kv_scratch_bytes = [](int m) -> std::size_t {
        const std::size_t k_blas_ws = std::size_t{32} << 20;
        const std::size_t m_pad = static_cast<std::size_t>((m + 15) & ~15);
        const std::size_t qkv_rows = 1024;
        const std::size_t hidden = 2048;
        const std::size_t io = (m_pad * hidden + m_pad * qkv_rows) * 2u;
        const std::size_t w_dequant =
            (m > 8 && m < 64) ? (qkv_rows * hidden * 2u) : std::size_t{0};
        const std::size_t eh_m = static_cast<std::size_t>(m * 4);
        const std::size_t eh_dequant =
            (eh_m > 8 && eh_m < 64) ? (hidden * (2u * hidden) * 2u) : std::size_t{0};
        return k_blas_ws + std::max(io + w_dequant, eh_m * hidden * 4u + eh_dequant);
    };
    std::size_t probed_peak = 0;
    for (int p : probes) {
        if (p > 0) probed_peak = std::max(probed_peak, fp8_kv_scratch_bytes(p));
    }
    SEPPIA_TEST_CHECK(probed_peak > fp8_kv_scratch_bytes(k_chunk));
    // A backend can have an isolated workspace peak at an intermediate KV tail width.
    constexpr auto short_kv_tail_bytes = [](int m) -> std::size_t {
        return m == 27 ? 52322304 : 51585024;
    };
    std::size_t short_tail_peak = 0;
    for (int m : probes) short_tail_peak = std::max(short_tail_peak, short_kv_tail_bytes(m));
    SEPPIA_TEST_EQ(short_tail_peak, std::size_t{52322304});
    for (int m = 1; m <= k_chunk; ++m) {
        SEPPIA_TEST_CHECK(probed_peak >= fp8_kv_scratch_bytes(m));
    }
}

void test_ple_fp8_sharded_and_planes() {
    const q4::Fp8BlockExpertPlanes pl = q4::fp8_block_expert_planes(256, 512, 2048);
    SEPPIA_TEST_EQ(pl.gate_w_bytes, std::size_t{1048576});
    SEPPIA_TEST_EQ(pl.gate_sc_bytes, std::size_t{256});
    SEPPIA_TEST_EQ(pl.down_w_bytes, std::size_t{1048576});
    SEPPIA_TEST_EQ(pl.down_sc_bytes, std::size_t{256});
    SEPPIA_TEST_EQ(pl.w13_total_bytes, std::size_t{536870912});
    SEPPIA_TEST_EQ(pl.w13_scale_total_bytes, std::size_t{131072});
    SEPPIA_TEST_EQ(pl.w2_total_bytes, std::size_t{268435456});
    SEPPIA_TEST_EQ(pl.w2_scale_total_bytes, std::size_t{65536});
    SEPPIA_TEST_EQ(pl.aligned_total_bytes(), std::size_t{805502976});
    SEPPIA_TEST_EQ(pl.aligned_total_bytes() * std::size_t{40}, std::size_t{32220119040});
    SEPPIA_TEST_EQ(q4::fp8_block_expert_planes(256, 100, 2048).aligned_total_bytes(),
                   std::size_t{0});

    const test::ScopedEnv force_prefault("SEPPIA_PLE_PREFAULT", "1");
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);

    auto write_st = [](const std::filesystem::path& path, const std::string& header,
                       const std::vector<std::byte>& payload) {
        const uint64_t hlen = static_cast<uint64_t>(header.size());
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    };

    const std::string pfx =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    {
        const seppia::test::TempDir tmp("seppia_ple_fp8_sharded");
        constexpr int k_shards = 3;
        constexpr int k_rows_per = 16;
        constexpr int k_cols = 128;
        constexpr std::size_t k_shard_bytes = static_cast<std::size_t>(k_rows_per) * k_cols;
        const uint16_t scale_bf16 = 0x3ba8u;
        std::vector<std::byte> expected(k_shards * k_shard_bytes);
        for (int s = 0; s < k_shards; ++s) {
            std::vector<std::byte> payload(k_shard_bytes + (s == 0 ? 2u : 0u));
            for (std::size_t i = 0; i < k_shard_bytes; ++i) {
                uint8_t v = static_cast<uint8_t>((s * 73u + i * 19u) & 0xFFu);
                if ((v & 0x7Fu) == 0x7Fu) v ^= 1u;
                payload[i] = static_cast<std::byte>(v);
                expected[static_cast<std::size_t>(s) * k_shard_bytes + i] = payload[i];
            }
            std::string hdr = "{\"" + pfx + "shard_" + std::to_string(s) +
                              ".weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[16,128],"
                              "\"data_offsets\":[0," +
                              std::to_string(k_shard_bytes) + "]}";
            if (s == 0) {
                std::memcpy(payload.data() + k_shard_bytes, &scale_bf16, sizeof(scale_bf16));
                hdr += ",\"" + pfx + "weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],"
                       "\"data_offsets\":[" +
                       std::to_string(k_shard_bytes) + "," + std::to_string(k_shard_bytes + 2u) +
                       "]}";
            }
            hdr += "}";
            write_st(tmp.child("model-0000" + std::to_string(s + 1) + "-of-00003.safetensors"), hdr,
                     payload);
        }
        {
            std::string idx = "{\"weight_map\":{";
            idx += "\"" + pfx + "weight_scale\":\"model-00001-of-00003.safetensors\"";
            for (int s = 0; s < k_shards; ++s) {
                idx += ",\"" + pfx + "shard_" + std::to_string(s) + ".weight\":\"model-0000" +
                       std::to_string(s + 1) + "-of-00003.safetensors\"";
            }
            idx += "}}";
            std::ofstream out(tmp.child("model.safetensors.index.json"), std::ios::binary);
            out.write(idx.data(), static_cast<std::streamsize>(idx.size()));
        }

        const checkpoint::Bundle bundle(tmp.path());
        q4::PleHostTable tbl;
        SEPPIA_TEST_CHECK(tbl.load_from_bundle(pp, bundle, true));
        SEPPIA_TEST_CHECK(!tbl.is_single_shard());
        SEPPIA_TEST_CHECK(tbl.storage() == weights::Storage::fp8_e4m3);
        SEPPIA_TEST_EQ(tbl.total_rows(), uint64_t{k_shards * k_rows_per});
        SEPPIA_TEST_EQ(tbl.row_bytes(), std::size_t{k_cols});
        SEPPIA_TEST_EQ(tbl.total_bytes(), expected.size());
        SEPPIA_TEST_EQ(tbl.fp8_scale(), 0.005126953125f);

        std::vector<std::byte> contiguous(tbl.total_bytes(), std::byte{0xFF});
        tbl.copy_all_shards_to(contiguous.data());
        SEPPIA_TEST_CHECK(std::memcmp(contiguous.data(), expected.data(), expected.size()) == 0);

        tbl.adopt_external_contiguous(contiguous.data());
        SEPPIA_TEST_CHECK(tbl.is_single_shard());
        SEPPIA_TEST_CHECK(tbl.io_mode() == q4::PleIoMode::ram);
        std::vector<int32_t> all_ids(k_shards * k_rows_per);
        for (int i = 0; i < k_shards * k_rows_per; ++i) {
            all_ids[static_cast<std::size_t>(i)] = i;
        }
        std::vector<std::byte> gathered(expected.size(), std::byte{0xAA});
        tbl.gather_rows_raw(all_ids, gathered.data());
        SEPPIA_TEST_CHECK(std::memcmp(gathered.data(), expected.data(), expected.size()) == 0);
    }

    {
        const seppia::test::TempDir tmp("seppia_ple_fp8_missing_scale");
        constexpr std::size_t k_bytes = 8u * 128u;
        std::vector<std::byte> payload(k_bytes, std::byte{0x38});
        const std::string hdr = "{\"" + pfx +
                                "weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[8,128],"
                                "\"data_offsets\":[0," +
                                std::to_string(k_bytes) + "]}}";
        write_st(tmp.child("model.safetensors"), hdr, payload);
        const checkpoint::Bundle bundle(tmp.path());
        q4::PleHostTable tbl;
        SEPPIA_TEST_THROWS(tbl.load_from_bundle(pp, bundle, false), std::exception);
    }

    {
        const seppia::test::TempDir tmp("seppia_ple_fp8_zero_scale");
        constexpr std::size_t k_bytes = 8u * 128u;
        std::vector<std::byte> payload(k_bytes + 2u, std::byte{0});
        const std::string hdr = "{\"" + pfx +
                                "weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[8,128],"
                                "\"data_offsets\":[0," +
                                std::to_string(k_bytes) + "]},\"" + pfx +
                                "weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],"
                                "\"data_offsets\":[" +
                                std::to_string(k_bytes) + "," + std::to_string(k_bytes + 2u) +
                                "]}}";
        write_st(tmp.child("model.safetensors"), hdr, payload);
        const checkpoint::Bundle bundle(tmp.path());
        q4::PleHostTable tbl;
        SEPPIA_TEST_THROWS(tbl.load_from_bundle(pp, bundle, false), std::exception);
    }
}

void test_ple_prefetch_worker_lifecycle() {
    const seppia::test::TempDir tmp("seppia_ple_prefetch_worker");
    constexpr int k_rows = 64;
    constexpr int k_cols = 128;
    constexpr int k_batch_rows = 16;
    const std::size_t row_bytes = static_cast<std::size_t>(k_cols) * sizeof(uint16_t);
    write_bf16_ple_safetensors(tmp.child("model.safetensors"), k_rows, k_cols);

    const checkpoint::Bundle bundle(tmp.path());
    q4::PleHostTable tbl;
    SEPPIA_TEST_CHECK(
        tbl.load_from_bundle(q4::PleParams::from_config(ModelConfig::qwen4_35b_a3b()), bundle,
                             false));

    std::array<std::vector<std::byte>, 2> host_slots = {
        std::vector<std::byte>(k_batch_rows * row_bytes),
        std::vector<std::byte>(k_batch_rows * row_bytes),
    };
    std::array<std::vector<std::byte>, 2> dev_slots = {
        std::vector<std::byte>(k_batch_rows * row_bytes),
        std::vector<std::byte>(k_batch_rows * row_bytes),
    };

    {
        q4::PlePrefetchWorker worker;
        auto submit_chunk = [&](int slot, int chunk_idx) {
            std::vector<int32_t> ids(k_batch_rows);
            for (int i = 0; i < k_batch_rows; ++i) {
                ids[static_cast<std::size_t>(i)] = (chunk_idx * 7 + i * 3) % k_rows;
            }
            const auto s = static_cast<std::size_t>(slot);
            q4::PlePrefetchJob job{slot, &tbl, ids, host_slots[s].data(),
                                   [&host_slots, s] {
                                       std::fill(host_slots[s].begin(), host_slots[s].end(),
                                                 std::byte{0xAA});
                                   },
                                   [&host_slots, &dev_slots, s] {
                                       std::memcpy(dev_slots[s].data(), host_slots[s].data(),
                                                   host_slots[s].size());
                                   }};
            worker.submit(std::move(job));
            return ids;
        };

        std::array<std::vector<int32_t>, 2> expected_ids;
        expected_ids[0] = submit_chunk(0, 0);
        for (int chunk = 0; chunk < 16; ++chunk) {
            const int cur = chunk & 1;
            worker.wait_slot(cur);
            if (chunk + 1 < 16) {
                expected_ids[static_cast<std::size_t>(cur ^ 1)] = submit_chunk(cur ^ 1, chunk + 1);
            }
            const auto* got =
                reinterpret_cast<const uint16_t*>(dev_slots[static_cast<std::size_t>(cur)].data());
            const auto& ids = expected_ids[static_cast<std::size_t>(cur)];
            for (int i = 0; i < k_batch_rows; ++i) {
                for (int c = 0; c < k_cols; ++c) {
                    SEPPIA_TEST_EQ(
                        got[static_cast<std::size_t>(i) * k_cols + c],
                        static_cast<uint16_t>((ids[static_cast<std::size_t>(i)] << 8) | (c & 0xFF)));
                }
            }
        }
        worker.drain();

        auto run_cancel_case = [&](bool noexcept_cancel) {
            std::mutex gate_mu;
            std::condition_variable gate_cv;
            bool slot0_entered = false;
            bool release_slot0 = false;
            std::atomic<int> slot1_ran{0};

            worker.submit(q4::PlePrefetchJob{
                0, &tbl, {1, 2, 3}, host_slots[0].data(),
                [&] {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    slot0_entered = true;
                    gate_cv.notify_all();
                    gate_cv.wait(lk, [&] { return release_slot0; });
                },
                {}});
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&] { return slot0_entered; });
            }

            std::shared_ptr<void> unblock_on_drop(nullptr, [&](void*) {
                std::lock_guard<std::mutex> lk(gate_mu);
                release_slot0 = true;
                gate_cv.notify_all();
            });
            worker.submit(q4::PlePrefetchJob{
                1, &tbl, {4, 5, 6}, host_slots[1].data(), {},
                [&, guard = std::move(unblock_on_drop)] {
                    (void)guard;
                    slot1_ran.fetch_add(1, std::memory_order_relaxed);
                }});
            if (noexcept_cancel) {
                worker.cancel_noexcept();
            } else {
                worker.cancel_pending();
            }
            SEPPIA_TEST_EQ(slot1_ran.load(std::memory_order_acquire), 0);
        };
        run_cancel_case(false);
        run_cancel_case(true);

        worker.submit(q4::PlePrefetchJob{0, &tbl, {k_rows + 5}, host_slots[0].data(), {}, {}});
        SEPPIA_TEST_THROWS(worker.wait_slot(0), std::exception);

        worker.submit(q4::PlePrefetchJob{
            1, &tbl, {0}, host_slots[1].data(), {},
            [] { throw std::runtime_error("synthetic dma error"); }});
        SEPPIA_TEST_THROWS(worker.drain(), std::runtime_error);

        const auto ok_ids = submit_chunk(0, 3);
        worker.wait_slot(0);
        SEPPIA_TEST_EQ(reinterpret_cast<const uint16_t*>(dev_slots[0].data())[0],
                       static_cast<uint16_t>(ok_ids[0] << 8));
        SEPPIA_TEST_THROWS(worker.wait_slot(2), std::exception);
    }

    for (int iter = 0; iter < 32; ++iter) {
        q4::PlePrefetchWorker ephemeral;
        const int s = iter & 1;
        ephemeral.submit(q4::PlePrefetchJob{
            s, &tbl, {iter % k_rows, (iter + 1) % k_rows},
            host_slots[static_cast<std::size_t>(s)].data(), {}, {}});
    }
}

void test_ple_params_split_gguf_reads_shard0_metadata() {
    test::TempDir tmp("seppia_ple_split_gguf");
    const std::filesystem::path s1 = tmp.child("qwen4-00001-of-00002.gguf");
    const std::filesystem::path s2 = tmp.child("qwen4-00002-of-00002.gguf");

    const std::array<uint64_t, 3> custom_mults{111111111ULL, 222222222ULL, 333333333ULL};
    std::array<uint64_t, 16> custom_offs{};
    std::array<uint64_t, 16> custom_vocs{};
    for (std::size_t h = 0; h < 16; ++h) {
        custom_offs[h] = h * 4096ULL;
        custom_vocs[h] = 4093ULL;
    }

    auto write_u64_arr = [](test::GgufWriter& w, std::string_view key,
                            std::span<const uint64_t> vals) {
        w.kv_header(key, gguf::ValueType::array);
        w.pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::uint64));
        w.pod<uint64_t>(static_cast<uint64_t>(vals.size()));
        for (uint64_t v : vals) w.pod<uint64_t>(v);
    };

    test::GgufWriter w1;
    w1.header(1, 6);
    w1.kv_str("general.architecture", "qwen4exp");
    w1.kv_u32("split.no", 0);
    w1.kv_u32("split.count", 2);
    write_u64_arr(w1, "qwen4exp.ple.layer_multipliers", custom_mults);
    write_u64_arr(w1, "qwen4exp.ple.head_offsets", custom_offs);
    write_u64_arr(w1, "qwen4exp.ple.head_vocab_sizes", custom_vocs);
    const std::array<float, 4> dummy_w{1.0f, 2.0f, 3.0f, 4.0f};
    w1.add_f32_tensor("token_embd.weight", {4}, dummy_w);
    w1.emit_tensors();
    w1.write_to(s1);

    test::GgufWriter w2;
    w2.header(1, 2);
    w2.kv_u32("split.no", 1);
    w2.kv_u32("split.count", 2);
    w2.add_f32_tensor("per_layer_token_embd.weight", {4}, dummy_w);
    w2.emit_tensors();
    w2.write_to(s2);

    const checkpoint::Bundle bundle(s1);
    ModelConfig cfg{};
    cfg.vocab_size = 248320;
    cfg.ple_layer_idx = 1;
    cfg.ple_embed_dim = 2048;
    cfg.ple_ngram_size = 3;
    cfg.ple_heads_per_ngram = 8;
    const q4::PleParams pp = q4::PleParams::from_bundle(cfg, bundle);
    for (int i = 0; i < 3; ++i) {
        SEPPIA_TEST_EQ(pp.multipliers[static_cast<std::size_t>(i)],
                       custom_mults[static_cast<std::size_t>(i)]);
    }
    for (int h = 0; h < 16; ++h) {
        SEPPIA_TEST_EQ(pp.head_offsets[static_cast<std::size_t>(h)],
                       static_cast<uint32_t>(custom_offs[static_cast<std::size_t>(h)]));
        SEPPIA_TEST_EQ(pp.head_vocab_sizes[static_cast<std::size_t>(h)],
                       static_cast<uint32_t>(custom_vocs[static_cast<std::size_t>(h)]));
    }
}

void test_ct_nvfp4_and_storage_u8_guard() {
    SEPPIA_TEST_CHECK(!model::storage_to_dense(weights::Storage::u8).has_value());
    SEPPIA_TEST_CHECK(!model::storage_to_expert(weights::Storage::u8).has_value());

    test::TempDir tmp("seppia_qwen4_ct_nvfp4");
    const std::filesystem::path sf = tmp.child("model.safetensors");
    const std::string hdr =
        R"({"model.layers.0.self_attn.o_proj.weight_packed":{"dtype":"U8","shape":[16,8],"data_offsets":[0,128]},)"
        R"("model.layers.0.self_attn.o_proj.weight_scale":{"dtype":"F8_E4M3","shape":[16,1],"data_offsets":[128,144]},)"
        R"("model.layers.0.self_attn.o_proj.weight_global_scale":{"dtype":"F32","shape":[1],"data_offsets":[144,148]}})";
    std::ofstream out(sf, std::ios::binary);
    const uint64_t hdr_len = hdr.size();
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    std::vector<uint8_t> payload(148, 0u);
    const float gs = 4.0f;
    std::memcpy(payload.data() + 144, &gs, sizeof(gs));
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
    out.close();

    const checkpoint::Bundle bundle(sf);
    const auto ct = model::detect_ct_nvfp4(bundle, "model.layers.0.self_attn.o_proj");
    SEPPIA_TEST_CHECK(ct.has_value());
    SEPPIA_TEST_EQ(ct->weight_packed, "model.layers.0.self_attn.o_proj.weight_packed");
    SEPPIA_TEST_EQ(ct->weight_scale, "model.layers.0.self_attn.o_proj.weight_scale");
    SEPPIA_TEST_EQ(ct->weight_global_scale, "model.layers.0.self_attn.o_proj.weight_global_scale");
    SEPPIA_TEST_CHECK(!model::detect_ct_nvfp4(bundle, "model.layers.0.self_attn.q_proj").has_value());
}

void test_ple_path_override_duplicate_tensor() {
    test::TempDir tmp("seppia_qwen4_ple_override");
    const std::filesystem::path base_gguf = tmp.child("qwen4_base.gguf");
    const std::filesystem::path ple_gguf = tmp.child("qwen4_ple_override.gguf");

    const std::array<float, 4> embed_vals{1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<float, 4> base_ple_vals{5.0f, 6.0f, 7.0f, 8.0f};
    const std::array<float, 8> ext_ple_vals{10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};

    {
        test::GgufWriter w;
        w.header(2, 1);
        w.kv_str("general.architecture", "qwen4exp");
        w.add_f32_tensor("token_embd.weight", {4}, embed_vals);
        w.add_f32_tensor("per_layer_token_embd.weight", {4}, base_ple_vals);
        w.emit_tensors();
        w.write_to(base_gguf);
    }
    {
        test::GgufWriter w;
        w.header(1, 1);
        w.kv_str("general.architecture", "qwen4exp");
        w.add_f32_tensor("per_layer_token_embd.weight", {8}, ext_ple_vals);
        w.emit_tensors();
        w.write_to(ple_gguf);
    }

    const std::array<std::filesystem::path, 1> extras{ple_gguf};
    SEPPIA_TEST_THROWS(
        (void)checkpoint::Bundle(base_gguf, extras, checkpoint::BundleOptions{.allow_override = false}),
        std::runtime_error);

    const checkpoint::Bundle overridden(base_gguf, extras,
                                        checkpoint::BundleOptions{.allow_override = true});
    const checkpoint::TensorInfo* ple = overridden.find("per_layer_token_embd.weight");
    SEPPIA_TEST_CHECK(ple != nullptr);
    SEPPIA_TEST_EQ(ple->bytes, ext_ple_vals.size() * sizeof(float));
    SEPPIA_TEST_CHECK(ple->external);
    const std::vector<float> got_ple = overridden.read_f32("per_layer_token_embd.weight");
    SEPPIA_TEST_EQ(got_ple.size(), ext_ple_vals.size());
    for (std::size_t i = 0; i < ext_ple_vals.size(); ++i) {
        SEPPIA_TEST_EQ(got_ple[i], ext_ple_vals[i]);
    }
    SEPPIA_TEST_CHECK(overridden.contains("token_embd.weight"));

    models::DetectedModel det{};
    det.family = models::ArchFamily::qwen4;
    det.config = ModelConfig::qwen4_35b_a3b();
    models::FootprintProbeInput in{};
    in.model_path = base_gguf;
    in.config = det.config;
    in.profile = gpu::pick(gpu::Facts{}, gpu::Preset::auto_pick, {}, det.config);
    in.ple_path = ple_gguf;
    const gpu::ModelFootprint fp = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp.aux_mmap_bytes, ext_ple_vals.size() * sizeof(float));
}

void test_spilled_moe_decode_routing_sweep() {
    constexpr int k_exp = q4::k_experts;
    constexpr int k_tk = q4::k_top_k;
    for (int live_slots : {0, 19, 40, 64, 120, 191, 192, 255, 256}) {
        for (int fetch_scratch : {8, 64}) {
            const bool active = live_slots < k_exp || fetch_scratch > 0;
            for (int tokens : {1, 8, 16, 20, 24, 32, 48}) {
                for (bool fast_wide : {false, true}) {
                    const bool can_s8tc = fast_wide && tokens <= 32;
                    const bool can_nvfp4 = !fast_wide && tokens <= 32;
                    const bool use_prefill = q4::should_use_prefill_moe(
                        false, tokens, can_s8tc, can_nvfp4, active, live_slots, fetch_scratch,
                        k_exp, k_tk);
                    if (!use_prefill) {
                        SEPPIA_TEST_CHECK(!active || live_slots >= k_exp ||
                                          tokens * k_tk <= live_slots + fetch_scratch);
                    }
                    if (live_slots == 19 && fetch_scratch == 64) {
                        SEPPIA_TEST_EQ(use_prefill, tokens > 8);
                    }
                    if (live_slots == k_exp) {
                        SEPPIA_TEST_EQ(use_prefill, tokens > 32);
                    }
                }
            }
        }
    }
    SEPPIA_TEST_CHECK(q4::should_use_prefill_moe(true, 1, true, true, false, 256, 0, k_exp, k_tk));
    SEPPIA_TEST_CHECK(!q4::should_use_prefill_moe(false, 16, true, false, false, 256, 0, k_exp, k_tk));
    SEPPIA_TEST_CHECK(q4::should_use_prefill_moe(false, 16, true, false, true, 19, 64, k_exp, k_tk));
    SEPPIA_TEST_CHECK(q4::should_use_prefill_moe(false, 32, false, true, true, 191, 64, k_exp, k_tk));
    SEPPIA_TEST_CHECK(!q4::should_use_prefill_moe(false, 32, false, true, true, 192, 64, k_exp, k_tk));
}

void test_qwen4_mtp_window_and_batch_keys() {
    alignas(16) uint8_t dummy_data[64]{};
    alignas(16) float dummy_scales[4]{1.0f, 1.0f, 1.0f, 1.0f};
    gpu::Facts sm86{};
    sm86.cc_major = 8;
    sm86.cc_minor = 6;
    gpu::Facts sm75{};
    sm75.cc_major = 7;
    sm75.cc_minor = 5;

    weights::Dense q8_split{};
    q8_split.data = dummy_data;
    q8_split.scales = dummy_scales;
    q8_split.rows = 2048;
    q8_split.cols = 2048;
    q8_split.format = weights::DenseFormat::q8_0;
    q8_split.layout = weights::DenseLayout::row_major;
    SEPPIA_TEST_CHECK(kernels::supports_q8_tc_gemm_shape(q8_split, sm86));
    SEPPIA_TEST_CHECK(!kernels::supports_q8_tc_gemm_shape(q8_split, sm75));

    weights::Dense q8_raw = q8_split;
    q8_raw.scales = nullptr;
    SEPPIA_TEST_CHECK(kernels::supports_q8_tc_gemm_shape(q8_raw, sm86));

    weights::Dense q8_raw_bad_align = q8_raw;
    q8_raw_bad_align.data = dummy_data + 2;
    SEPPIA_TEST_CHECK(!kernels::supports_q8_tc_gemm_shape(q8_raw_bad_align, sm86));

    weights::Dense q8_bad_align = q8_split;
    q8_bad_align.data = dummy_data + 1;
    SEPPIA_TEST_CHECK(!kernels::supports_q8_tc_gemm_shape(q8_bad_align, sm86));

    weights::Dense q8_bad_cols = q8_split;
    q8_bad_cols.cols = 288;
    SEPPIA_TEST_CHECK(!kernels::supports_q8_tc_gemm_shape(q8_bad_cols, sm86));

    SEPPIA_TEST_CHECK(kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::q6_k, kernels::GateUpLayout::interleaved, true, 17, 512, 2048));
    SEPPIA_TEST_CHECK(kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::q3_k, kernels::GateUpLayout::split, true, 64, 512, 256));
    SEPPIA_TEST_CHECK(kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::q8_0, kernels::GateUpLayout::interleaved, false, 33, 256, 128));
    SEPPIA_TEST_CHECK(!kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::q8_0, kernels::GateUpLayout::nongated, true, 33, 256, 256));
    SEPPIA_TEST_CHECK(kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::mxfp4, kernels::GateUpLayout::split, true, 33, 3072, 4096, true));
    SEPPIA_TEST_CHECK(kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::mxfp4, kernels::GateUpLayout::interleaved, true, 33, 3072, 4096,
        true));
    SEPPIA_TEST_CHECK(kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::mxfp4, kernels::GateUpLayout::nongated, true, 33, 1536, 4096,
        false));
    SEPPIA_TEST_CHECK(!kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::mxfp4, kernels::GateUpLayout::nongated, true, 33, 1536, 4096, true));
    SEPPIA_TEST_CHECK(!kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::mxfp4, kernels::GateUpLayout::split, true, 33, 3072, 4096, false));
    SEPPIA_TEST_CHECK(kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::mxfp4, kernels::GateUpLayout::interleaved, false, 33, 4096, 1536,
        false));
    SEPPIA_TEST_CHECK(!kernels::wgemm_q8_supported_shape(
        kernels::ExpertFormat::mxfp4, kernels::GateUpLayout::split, true, 33, 3072, 192, true));
    SEPPIA_TEST_CHECK(kernels::supports_s8tc_decode_shape(
        kernels::ExpertFormat::iq4_xs, kernels::ExpertFormat::iq4_xs,
        kernels::GateUpLayout::interleaved, 64, 2048, 512, 256, 8));
    SEPPIA_TEST_CHECK(!kernels::supports_s8tc_decode_shape(
        kernels::ExpertFormat::iq4_xs, kernels::ExpertFormat::iq4_xs,
        kernels::GateUpLayout::interleaved, 65, 2048, 512, 256, 8));
    SEPPIA_TEST_CHECK(!kernels::supports_s8tc_decode_shape(
        kernels::ExpertFormat::iq4_xs, kernels::ExpertFormat::iq4_xs,
        kernels::GateUpLayout::nongated, 32, 2048, 512, 256, 8));

    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(0), 1);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(1), 1);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(2), 2);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(3), 4);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(4), 4);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(5), 8);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(8), 8);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(9), 12);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(12), 12);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(13), 16);
    SEPPIA_TEST_EQ(models::bucket_mtp_batch_slots(16), 16);

    SEPPIA_TEST_EQ(models::mtp_slot_caps_bytes(100, 200, 0, 50, 256), std::size_t{768});
    SEPPIA_TEST_EQ(models::mtp_slot_caps_bytes(100, 200, 12, 50, 256), std::size_t{1024});

    models::MtpWindow w{.max_ctx = 64, .pos_base = 100};
    SEPPIA_TEST_EQ(w.remaining_from(99), 0);
    SEPPIA_TEST_EQ(w.remaining_from(100), 64);
    SEPPIA_TEST_EQ(w.remaining_from(160), 4);
    SEPPIA_TEST_EQ(w.remaining_from(163), 1);
    SEPPIA_TEST_EQ(w.remaining_from(164), 0);

    const models::MtpGraphKey base{
        .mode = models::MtpGraphMode::batch_propose,
        .accepted = 0,
        .steps = 4,
        .draft_vocab = 248320,
        .taps_ptr = nullptr,
        .exec_slots = 4,
        .stochastic = false,
    };
    models::MtpGraphKey diff_mode = base;
    diff_mode.mode = models::MtpGraphMode::propose_full;
    models::MtpGraphKey diff_acc = base;
    diff_acc.accepted = 2;
    models::MtpGraphKey diff_steps = base;
    diff_steps.steps = 3;
    models::MtpGraphKey diff_vocab = base;
    diff_vocab.draft_vocab = 16384;
    models::MtpGraphKey diff_slots = base;
    diff_slots.exec_slots = 8;
    models::MtpGraphKey diff_stoch = base;
    diff_stoch.stochastic = true;
    SEPPIA_TEST_CHECK(base == base);
    SEPPIA_TEST_CHECK(!(base == diff_mode));
    SEPPIA_TEST_CHECK(!(base == diff_acc));
    SEPPIA_TEST_CHECK(!(base == diff_steps));
    SEPPIA_TEST_CHECK(!(base == diff_vocab));
    SEPPIA_TEST_CHECK(!(base == diff_slots));
    SEPPIA_TEST_CHECK(!(base == diff_stoch));
}

}  // namespace

int main() {
    return seppia::test::run("models_qwen4", [] {
        test_classify_and_detect();
        test_layer_pattern();
        test_ple_hash_parity();
        test_ple_params_split_gguf_reads_shard0_metadata();
        test_ple_host_table_gather_and_pretouch();
        test_ple_direct_io_parity();
        test_ple_direct_cache_dedup_collision_and_concurrency();
        test_ple_fp8_sharded_and_planes();
        test_ple_prefetch_worker_lifecycle();
        test_memory_math_and_profiles();
        test_mtp_window();
        test_ct_nvfp4_and_storage_u8_guard();
        test_ple_path_override_duplicate_tensor();
        test_spilled_moe_decode_routing_sweep();
        test_qwen4_mtp_window_and_batch_keys();
    });
}
