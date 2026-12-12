#include "core/convert.h"
#include "core/gguf.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "lora/lora.h"
#include "test_support.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

std::vector<std::byte> to_bytes(const std::vector<float>& v) {
    std::vector<std::byte> out(v.size() * sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<std::byte> to_bf16_bytes(const std::vector<float>& v) {
    std::vector<uint16_t> bf(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) bf[i] = f32_to_bf16(v[i]);
    std::vector<std::byte> out(bf.size() * sizeof(uint16_t));
    if (!out.empty()) std::memcpy(out.data(), bf.data(), out.size());
    return out;
}

struct GgufTensorSpec {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t ggml_type = 0;
    std::vector<std::byte> data;
};

void write_gguf_lora(const std::filesystem::path& path, std::string_view arch, float alpha,
                     const std::vector<GgufTensorSpec>& tensors,
                     std::string_view general_type = "adapter",
                     std::string_view adapter_type = "lora") {
    test::GgufWriter w;
    w.header(tensors.size(), 4);
    w.kv_str("general.type", general_type);
    w.kv_str("adapter.type", adapter_type);
    w.kv_str("general.architecture", arch);
    w.kv_f32("adapter.lora.alpha", alpha);

    uint64_t offset = 0;
    for (const GgufTensorSpec& t : tensors) {
        w.str(t.name);
        w.pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
        for (const uint64_t d : t.ne) w.pod<uint64_t>(d);
        w.pod<uint32_t>(t.ggml_type);
        w.pod<uint64_t>(offset);
        offset = ((offset + t.data.size() + 31u) / 32u) * 32u;
    }

    w.pad_to(32);
    const std::size_t data_start = w.buf.size();
    uint64_t cur = 0;
    for (const GgufTensorSpec& t : tensors) {
        w.buf.resize(data_start + static_cast<std::size_t>(cur), std::byte{0});
        w.raw(t.data.data(), t.data.size());
        cur = ((cur + t.data.size() + 31u) / 32u) * 32u;
    }
    w.write_to(path);
}

void test_key_parsing_and_helpers() {
    SEPPIA_TEST_EQ(lora::strip_prefixes("base_model.model.model.language_model.layers.0.self_attn.q_proj"),
                   std::string_view("layers.0.self_attn.q_proj"));
    SEPPIA_TEST_EQ(lora::strip_prefixes("blk.0.attn_q.weight"),
                   std::string_view("blk.0.attn_q.weight"));

    const auto peft_a = lora::parse_adapter_key("base_model.model.layers.0.self_attn.q_proj.lora_A.weight");
    SEPPIA_TEST_CHECK(peft_a.has_value());
    SEPPIA_TEST_EQ(peft_a->stem, std::string_view("base_model.model.layers.0.self_attn.q_proj"));
    SEPPIA_TEST_CHECK(peft_a->role == lora::KeyRole::lora_down);

    const auto named_peft = lora::parse_adapter_key("layers.0.self_attn.v_proj.lora_B.default.weight");
    SEPPIA_TEST_CHECK(named_peft.has_value());
    SEPPIA_TEST_EQ(named_peft->stem, std::string_view("layers.0.self_attn.v_proj"));
    SEPPIA_TEST_EQ(named_peft->adapter_name, std::string_view("default"));
    SEPPIA_TEST_CHECK(named_peft->role == lora::KeyRole::lora_up);

    const auto kohya = lora::parse_adapter_key("lora_unet_blocks_0_proj.lora_up.weight");
    SEPPIA_TEST_CHECK(kohya.has_value());
    SEPPIA_TEST_CHECK(kohya->role == lora::KeyRole::lora_up);

    const auto lokr = lora::parse_adapter_key("blk.0.proj.lokr_w2");
    SEPPIA_TEST_CHECK(lokr.has_value() && lokr->role == lora::KeyRole::lokr_w2);

    const auto loha = lora::parse_adapter_key("blk.0.proj.hada_w1_a");
    SEPPIA_TEST_CHECK(loha.has_value() && loha->role == lora::KeyRole::hada_w1_a);

    SEPPIA_TEST_CHECK(lora::seed_of("blk.0.attn_q.weight") != lora::seed_of("blk.1.attn_q.weight"));
}

void test_peft_safetensors_and_config() {
    test::TempDir tmp("seppia_lora_peft");
    const std::filesystem::path dir = tmp.child("peft_dir");
    std::filesystem::create_directories(dir);

    const std::vector<float> a_vals(static_cast<std::size_t>(2 * 8), 0.25f);
    const std::vector<float> b_vals(static_cast<std::size_t>(4 * 2), 0.5f);
    const auto a_bytes = to_bytes(a_vals);
    const auto b_bytes = to_bytes(b_vals);

    const std::vector<safetensors::WriteTensor> tensors = {
        {"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
         weights::Storage::f32, {2, 8}, a_bytes},
        {"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
         weights::Storage::f32, {4, 2}, b_bytes},
    };
    safetensors::write_file(dir / "adapter_model.safetensors", tensors);
    test::write_text_file(dir / "adapter_config.json",
                          R"({"r": 2, "lora_alpha": 8, "use_rslora": false})");

    const std::vector<lora::Linear> linears = {
        {"blk.0.attn_qkv.weight", 12, 8},
    };
    lora::KeyPolicy policy{};
    policy.alias = [](const void*, std::string_view key) -> std::optional<lora::Alias> {
        if (key == "layers.0.self_attn.q_proj") {
            return lora::Alias{"blk.0.attn_qkv.weight", 4, false};
        }
        return std::nullopt;
    };

    const lora::File files[] = {{dir, 0.5f, lora::Apply::fold}};
    const lora::Stack st = lora::open(files, linears, policy);
    SEPPIA_TEST_EQ(st.stats[0].matched_adapters, std::size_t{1});
    SEPPIA_TEST_EQ(st.stats[0].skipped_tensors, std::size_t{0});
    SEPPIA_TEST_CHECK(lora::has_entries(st, lora::Apply::fold, "blk.0.attn_qkv.weight"));

    const lora::HostFactors hf = lora::read_host(st, lora::Apply::fold, "blk.0.attn_qkv.weight");
    SEPPIA_TEST_EQ(hf.items.size(), std::size_t{1});
    const lora::Factors& f = hf.items[0];
    SEPPIA_TEST_CHECK(f.kind == lora::AdapterKind::lora);
    SEPPIA_TEST_EQ(f.row_offset, 4);
    SEPPIA_TEST_EQ(f.out_rows, 4);
    SEPPIA_TEST_EQ(f.lora.rank, 8);
    SEPPIA_TEST_NEAR(f.alpha_scale, 4.0f, 1e-6f);
    SEPPIA_TEST_NEAR(f.scale, 2.0f, 1e-6f);
    SEPPIA_TEST_NEAR(bf16_to_f32(f.lora.a[0]), 0.25f, 1e-3f);
    SEPPIA_TEST_NEAR(bf16_to_f32(f.lora.a[2 * 8]), 0.0f, 1e-6f);
    SEPPIA_TEST_NEAR(bf16_to_f32(f.lora.b[0]), 0.5f, 1e-3f);
    SEPPIA_TEST_NEAR(bf16_to_f32(f.lora.b[2]), 0.0f, 1e-6f);

    std::vector<lora::Factors> sliced;
    SEPPIA_TEST_CHECK(lora::try_slice_factors(hf.items, 4, 2, sliced));
    SEPPIA_TEST_EQ(sliced.size(), std::size_t{1});
    SEPPIA_TEST_EQ(sliced[0].row_offset, 0);
    SEPPIA_TEST_EQ(sliced[0].out_rows, 2);

    const lora::Factors rebased = lora::rebase(f, 0x1000, 0x2000);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(rebased.lora.a) -
                       reinterpret_cast<std::uintptr_t>(f.lora.a),
                   std::uintptr_t{0x1000});
    SEPPIA_TEST_CHECK(lora::hash(f) != lora::hash(rebased));
}

void test_kohya_kron_diff_and_bias() {
    test::TempDir tmp("seppia_lora_kohya");
    const std::filesystem::path p = tmp.child("kohya.safetensors");

    const std::vector<float> a_vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const std::vector<float> b_vals = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> alpha_val = {4.0f};
    const std::vector<float> w1_vals = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> w2_vals = {0.5f, -0.5f, 1.0f, -1.0f, 0.25f, 0.75f, -0.25f, -0.75f};
    const std::vector<float> diff_b_vals = {1.0f, 2.0f, 3.0f, 4.0f};

    const auto a_b = to_bf16_bytes(a_vals);
    const auto b_b = to_bf16_bytes(b_vals);
    const auto alpha_b = to_bytes(alpha_val);
    const auto w1_b = to_bf16_bytes(w1_vals);
    const auto w2_b = to_bf16_bytes(w2_vals);
    const auto db_b = to_bytes(diff_b_vals);

    const std::vector<safetensors::WriteTensor> tensors = {
        {"lora_unet_blk_0_p0.lora_down.weight", weights::Storage::bf16, {1, 8}, a_b},
        {"lora_unet_blk_0_p0.lora_up.weight", weights::Storage::bf16, {4, 1}, b_b},
        {"lora_unet_blk_0_p0.alpha", weights::Storage::f32, {}, alpha_b},
        {"blk.0.p1.lokr_w1", weights::Storage::bf16, {2, 2}, w1_b},
        {"blk.0.p1.lokr_w2", weights::Storage::bf16, {2, 4}, w2_b},
        {"blk.0.p0.diff_b", weights::Storage::f32, {4}, db_b},
    };
    safetensors::write_file(p, tensors);

    const std::vector<lora::Linear> linears = {
        {"blk.0.p0", 4, 8, 0, true},
        {"blk.0.p1", 4, 8, 0, false},
    };
    const lora::File files[] = {{p, 0.5f, lora::Apply::fold}};
    const lora::Stack st = lora::open(files, linears);
    SEPPIA_TEST_CHECK(lora::has_entries(st, lora::Apply::fold, "blk.0.p0"));
    SEPPIA_TEST_CHECK(lora::has_entries(st, lora::Apply::fold, "blk.0.p1"));
    SEPPIA_TEST_CHECK(lora::has_bias_entries(st, lora::Apply::fold, "blk.0.p0"));

    const lora::HostFactors h0 = lora::read_host(st, lora::Apply::fold, "blk.0.p0");
    SEPPIA_TEST_EQ(h0.items.size(), std::size_t{1});
    SEPPIA_TEST_NEAR(h0.items[0].scale, 2.0f, 1e-6f);

    const lora::HostFactors h1 = lora::read_host(st, lora::Apply::fold, "blk.0.p1");
    SEPPIA_TEST_EQ(h1.items.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(h1.items[0].kind == lora::AdapterKind::kron);
    SEPPIA_TEST_EQ(h1.items[0].kron.r1, 2);
    SEPPIA_TEST_EQ(h1.items[0].kron.c1, 2);
    SEPPIA_TEST_EQ(h1.items[0].kron.r2, 2);
    SEPPIA_TEST_EQ(h1.items[0].kron.c2, 4);

    std::vector<float> bias = {10.0f, 20.0f, 30.0f, 40.0f};
    lora::fold_bias(st, lora::Apply::fold, "blk.0.p0", bias);
    SEPPIA_TEST_NEAR(bias[0], 10.5f, 1e-6f);
    SEPPIA_TEST_NEAR(bias[3], 42.0f, 1e-6f);
}

void test_gguf_rank1_1d_and_stacking() {
    test::TempDir tmp("seppia_lora_gguf");
    const std::filesystem::path g1 = tmp.child("r1.gguf");
    const std::filesystem::path g2 = tmp.child("r2.gguf");

    const std::vector<float> a1(8, 0.5f);
    const std::vector<float> b1(4, 1.0f);
    write_gguf_lora(g1, "test_arch", 4.0f,
                    {
                        {"blk.0.attn_qkv.weight.lora_a", {8}, 0, to_bytes(a1)},
                        {"blk.0.attn_qkv.weight.lora_b", {1, 4}, 0, to_bytes(b1)},
                    });

    const std::vector<float> a2(static_cast<std::size_t>(8 * 2), 0.25f);
    const std::vector<float> b2(static_cast<std::size_t>(2 * 4), -0.5f);
    write_gguf_lora(g2, "test_arch", 0.0f,
                    {
                        {"blk.0.attn_gate.weight.lora_a", {8, 2}, 0, to_bytes(a2)},
                        {"blk.0.attn_gate.weight.lora_b", {2, 4}, 0, to_bytes(b2)},
                    });

    const std::vector<lora::Linear> linears = {
        {"blk.0.attn_qkv_gate.weight", 8, 8},
    };
    lora::KeyPolicy policy{};
    policy.expected_arch = "test_arch";
    policy.alias = [](const void*, std::string_view key) -> std::optional<lora::Alias> {
        if (key == "blk.0.attn_qkv.weight") return lora::Alias{"blk.0.attn_qkv_gate.weight", 0, false};
        if (key == "blk.0.attn_gate.weight") return lora::Alias{"blk.0.attn_qkv_gate.weight", 4, false};
        return std::nullopt;
    };

    const lora::File files[] = {
        {g1, 0.5f, lora::Apply::fold},
        {g2, 0.75f, lora::Apply::fold},
    };
    const lora::Stack st = lora::open(files, linears, policy);
    SEPPIA_TEST_EQ(st.stats[0].matched_adapters, std::size_t{1});
    SEPPIA_TEST_EQ(st.stats[1].matched_adapters, std::size_t{1});
    const lora::HostFactors hf = lora::read_host(st, lora::Apply::fold, "blk.0.attn_qkv_gate.weight");
    SEPPIA_TEST_EQ(hf.items.size(), std::size_t{2});
    SEPPIA_TEST_EQ(hf.items[0].row_offset, 0);
    SEPPIA_TEST_EQ(hf.items[0].out_rows, 4);
    SEPPIA_TEST_NEAR(hf.items[0].scale, 2.0f, 1e-6f);
    SEPPIA_TEST_EQ(hf.items[1].row_offset, 4);
    SEPPIA_TEST_EQ(hf.items[1].out_rows, 4);
    SEPPIA_TEST_NEAR(hf.items[1].scale, 0.75f, 1e-6f);

    lora::KeyPolicy bad_arch = policy;
    bad_arch.expected_arch = "other_arch";
    SEPPIA_TEST_THROWS((void)lora::open(files, linears, bad_arch), std::runtime_error);
}

void test_invalid_inputs_rejected() {
    test::TempDir tmp("seppia_lora_invalid");
    const std::filesystem::path bad_shape = tmp.child("bad_shape.gguf");
    const std::vector<float> a_bad(16, 1.0f);
    const std::vector<float> b_bad(12, 1.0f);
    write_gguf_lora(bad_shape, "test_arch", 1.0f,
                    {
                        {"blk.0.w.lora_a", {8, 2}, 0, to_bytes(a_bad)},
                        {"blk.0.w.lora_b", {3, 4}, 0, to_bytes(b_bad)},
                    });

    const std::vector<lora::Linear> linears = {{"blk.0.w", 4, 8}};
    const lora::File f_bad[] = {{bad_shape, 1.0f, lora::Apply::fold}};
    SEPPIA_TEST_THROWS((void)lora::open(f_bad, linears), std::runtime_error);

    const lora::File f_nan[] = {{bad_shape, std::numeric_limits<float>::quiet_NaN(), lora::Apply::fold}};
    SEPPIA_TEST_THROWS((void)lora::open(f_nan, linears), std::runtime_error);
}

}  // namespace

int main() {
    return seppia::test::run("models_lora", [] {
        test_key_parsing_and_helpers();
        test_peft_safetensors_and_config();
        test_kohya_kron_diff_and_bias();
        test_gguf_rank1_1d_and_stacking();
        test_invalid_inputs_rejected();
    });
}
