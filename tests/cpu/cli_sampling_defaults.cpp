#include "cli/sampling_defaults.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "pack_v3_writer.h"
#include "test_support.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using cli::sampling::Origin;

struct GgufKv {
    std::string key;
    std::optional<float> f32;
    std::optional<int32_t> i32;
};

void write_gguf(const std::filesystem::path& path, const std::vector<GgufKv>& kvs) {
    test::GgufWriter w;
    w.header(0, kvs.size() + 1);
    w.kv_str("general.architecture", "qwen4");
    for (const GgufKv& kv : kvs) {
        if (kv.f32) {
            w.kv_f32(kv.key, *kv.f32);
        } else {
            w.kv_header(kv.key, gguf::ValueType::int32);
            w.pod<int32_t>(*kv.i32);
        }
    }
    w.pad_to(32);
    w.write_to(path);
}

GgufKv f32(std::string_view key, float v) { return {std::string(key), v, std::nullopt}; }
GgufKv i32(std::string_view key, int32_t v) { return {std::string(key), std::nullopt, v}; }

void test_qwen4_recommended_defaults() {
    test::TempDir tmp("seppia_sampling_qwen4");
    const auto path = tmp.child("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    write_gguf(path, {f32("general.sampling.temp", 1.0f), i32("general.sampling.top_k", 20),
                      f32("general.sampling.top_p", 0.95f)});
    const auto d = cli::sampling::load(path);
    SEPPIA_TEST_EQ(d.origin, Origin::gguf);
    SEPPIA_TEST_NEAR(d.values.temperature, 1.0f, 1e-6);
    SEPPIA_TEST_NEAR(d.values.top_p, 0.95f, 1e-6);
    SEPPIA_TEST_CHECK(d.values.top_k.has_value());
    SEPPIA_TEST_EQ(*d.values.top_k, 20);
    SEPPIA_TEST_NEAR(d.values.min_p, 0.0f, 1e-6);
    SEPPIA_TEST_NEAR(d.values.repeat_penalty, 1.0f, 1e-6);
    SEPPIA_TEST_EQ(d.values.repeat_last_n, 0);
}

void test_top_k_zero_is_off() {
    test::TempDir tmp("seppia_sampling_inkling");
    const auto path = tmp.child("inkling.gguf");
    write_gguf(path, {f32("general.sampling.temp", 0.7f), i32("general.sampling.top_k", 0),
                      f32("general.sampling.top_p", 1.0f), f32("general.sampling.min_p", 0.05f)});
    const auto d = cli::sampling::load(path);
    SEPPIA_TEST_EQ(d.origin, Origin::gguf);
    SEPPIA_TEST_NEAR(d.values.temperature, 0.7f, 1e-6);
    SEPPIA_TEST_CHECK(!d.values.top_k.has_value());
    SEPPIA_TEST_NEAR(d.values.top_p, 1.0f, 1e-6);
    SEPPIA_TEST_NEAR(d.values.min_p, 0.05f, 1e-6);
}

void test_out_of_range_values_ignored() {
    test::TempDir tmp("seppia_sampling_range");
    const auto path = tmp.child("bad.gguf");
    write_gguf(path, {f32("general.sampling.temp", 3.0f), f32("general.sampling.top_p", 0.0f),
                      f32("general.sampling.min_p", 1.5f), i32("general.sampling.top_k", -5),
                      f32("general.sampling.penalty_repeat", -1.0f),
                      i32("general.sampling.penalty_last_n", -7)});
    const auto d = cli::sampling::load(path);
    const Sampling builtin;
    SEPPIA_TEST_EQ(d.origin, Origin::gguf);
    SEPPIA_TEST_NEAR(d.values.temperature, builtin.temperature, 1e-6);
    SEPPIA_TEST_NEAR(d.values.top_p, builtin.top_p, 1e-6);
    SEPPIA_TEST_NEAR(d.values.min_p, builtin.min_p, 1e-6);
    SEPPIA_TEST_CHECK(!d.values.top_k.has_value());
    SEPPIA_TEST_NEAR(d.values.repeat_penalty, builtin.repeat_penalty, 1e-6);
    SEPPIA_TEST_EQ(d.values.repeat_last_n, builtin.repeat_last_n);
}

void test_repeat_penalty_mapping() {
    test::TempDir tmp("seppia_sampling_penalty");
    const auto windowed = tmp.child("windowed.gguf");
    write_gguf(windowed, {f32("general.sampling.penalty_repeat", 1.1f),
                          i32("general.sampling.penalty_last_n", 64)});
    const auto w = cli::sampling::load(windowed);
    SEPPIA_TEST_EQ(w.origin, Origin::gguf);
    SEPPIA_TEST_NEAR(w.values.repeat_penalty, 1.1f, 1e-6);
    SEPPIA_TEST_EQ(w.values.repeat_last_n, 64);

    const auto whole = tmp.child("whole.gguf");
    write_gguf(whole, {f32("general.sampling.penalty_repeat", 1.05f),
                       i32("general.sampling.penalty_last_n", -1)});
    const auto c = cli::sampling::load(whole);
    SEPPIA_TEST_NEAR(c.values.repeat_penalty, 1.05f, 1e-6);
    SEPPIA_TEST_EQ(c.values.repeat_last_n, -1);

    const auto disabled = tmp.child("disabled.gguf");
    write_gguf(disabled, {f32("general.sampling.penalty_repeat", 1.1f),
                          i32("general.sampling.penalty_last_n", 0)});
    const auto off = cli::sampling::load(disabled);
    SEPPIA_TEST_EQ(off.origin, Origin::gguf);
    SEPPIA_TEST_NEAR(off.values.repeat_penalty, 1.0f, 1e-6);
    SEPPIA_TEST_EQ(off.values.repeat_last_n, 0);
}

void test_gguf_without_sampling_keys() {
    test::TempDir tmp("seppia_sampling_none");
    const auto path = tmp.child("plain.gguf");
    write_gguf(path, {});
    const auto d = cli::sampling::load(path);
    SEPPIA_TEST_EQ(d.origin, Origin::builtin);
    SEPPIA_TEST_CHECK(!d.values.top_k.has_value());
    SEPPIA_TEST_NEAR(d.values.top_p, 1.0f, 1e-6);
}

void test_gguf_detected_by_magic() {
    test::TempDir tmp("seppia_sampling_magic");
    const auto path = tmp.child("weights.bin");
    write_gguf(path, {i32("general.sampling.top_k", 40)});
    const auto d = cli::sampling::load(path);
    SEPPIA_TEST_EQ(d.origin, Origin::gguf);
    SEPPIA_TEST_EQ(*d.values.top_k, 40);
}

void test_directory_reads_generation_config() {
    test::TempDir tmp("seppia_sampling_dir");
    {
        std::ofstream out(tmp.child("generation_config.json"));
        out << R"({"temperature": 0.6, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.2})";
    }
    write_gguf(tmp.child("mmproj-side.gguf"), {f32("general.sampling.temp", 1.5f)});
    const auto d = cli::sampling::load(tmp.path());
    SEPPIA_TEST_EQ(d.origin, Origin::generation_config);
    SEPPIA_TEST_NEAR(d.values.temperature, 0.6f, 1e-6);
    SEPPIA_TEST_NEAR(d.values.top_p, 0.9f, 1e-6);
    SEPPIA_TEST_EQ(*d.values.top_k, 50);
    SEPPIA_TEST_NEAR(d.values.repeat_penalty, 1.2f, 1e-6);
}

void test_truncated_gguf_keeps_builtins() {
    test::TempDir tmp("seppia_sampling_truncated");
    const auto path = tmp.child("truncated.gguf");
    test::GgufWriter w;
    w.header(0, 3);
    w.kv_f32("general.sampling.temp", 0.5f);
    w.write_to(path);
    const auto d = cli::sampling::load(path);
    const Sampling builtin;
    SEPPIA_TEST_EQ(d.origin, Origin::builtin);
    SEPPIA_TEST_NEAR(d.values.temperature, builtin.temperature, 1e-6);
}

void test_generation_config_top_k_zero_is_off() {
    test::TempDir tmp("seppia_sampling_dir_k0");
    {
        std::ofstream out(tmp.child("generation_config.json"));
        out << R"({"top_k": 0, "top_p": 0.8})";
    }
    const auto d = cli::sampling::load(tmp.path());
    SEPPIA_TEST_EQ(d.origin, Origin::generation_config);
    SEPPIA_TEST_CHECK(!d.values.top_k.has_value());
    SEPPIA_TEST_NEAR(d.values.top_p, 0.8f, 1e-6);
}

void test_describe_and_label() {
    Sampling s;
    s.top_p = 0.95f;
    s.top_k = 20;
    SEPPIA_TEST_EQ(cli::sampling::describe(s),
                   std::string("temperature=1.00 top_p=0.95 top_k=20 min_p=0.00 presence_penalty=0.00 "
                               "frequency_penalty=0.00 repeat_penalty=1.00 repeat_last_n=0"));
    s.top_k.reset();
    SEPPIA_TEST_CHECK(cli::sampling::describe(s).find("top_k=off") != std::string::npos);
    SEPPIA_TEST_EQ(cli::sampling::label(Origin::gguf), std::string_view("gguf general.sampling"));
    SEPPIA_TEST_EQ(cli::sampling::label(Origin::builtin), std::string_view("built-in"));
}

void test_multipart_pack_and_standalone_safetensors_defaults() {
    test::TempDir tmp("seppia_sampling_r5");
    const auto s1 = tmp.child("split-00001-of-00002.gguf");
    const auto s2 = tmp.child("split-00002-of-00002.gguf");
    write_gguf(s1, {f32("general.sampling.temp", 0.65f), i32("general.sampling.top_k", 32)});
    write_gguf(s2, {});
    const auto d_shard2 = cli::sampling::load(s2);
    SEPPIA_TEST_EQ(d_shard2.origin, Origin::gguf);
    SEPPIA_TEST_NEAR(d_shard2.values.temperature, 0.65f, 1e-6);
    SEPPIA_TEST_EQ(*d_shard2.values.top_k, 32);

    test::GgufWriter gw;
    gw.header(0, 3);
    gw.kv_str("general.architecture", "qwen3");
    gw.kv_f32("general.sampling.temp", 0.85f);
    gw.kv_f32("general.sampling.top_p", 0.9f);
    gw.pad_to(32);
    const auto pack_path = tmp.child("packed.seppia");
    test::write_pack_v3_fixture(pack_path, {{"gguf", gw.buf, 0}});
    const auto d_pack = cli::sampling::load(pack_path);
    SEPPIA_TEST_EQ(d_pack.origin, Origin::gguf);
    SEPPIA_TEST_NEAR(d_pack.values.temperature, 0.85f, 1e-6);
    SEPPIA_TEST_NEAR(d_pack.values.top_p, 0.9f, 1e-6);

    const auto st_dir = tmp.child("st_dir");
    std::filesystem::create_directories(st_dir);
    const std::vector<float> v = {1.0f};
    const safetensors::WriteTensor wt{"w", weights::Storage::f32, {1}, std::as_bytes(std::span<const float>(v))};
    safetensors::write_file(st_dir / "custom.safetensors", std::span<const safetensors::WriteTensor>(&wt, 1));
    test::write_text_file(st_dir / "generation_config.json", R"({"temperature": 0.42, "top_k": 15})");
    const auto d_st = cli::sampling::load(st_dir / "custom.safetensors");
    SEPPIA_TEST_EQ(d_st.origin, Origin::generation_config);
    SEPPIA_TEST_NEAR(d_st.values.temperature, 0.42f, 1e-6);
    SEPPIA_TEST_EQ(*d_st.values.top_k, 15);
}

}  // namespace

int main() {
    return seppia::test::run("cli_sampling_defaults", [] {
        test_qwen4_recommended_defaults();
        test_top_k_zero_is_off();
        test_out_of_range_values_ignored();
        test_repeat_penalty_mapping();
        test_gguf_without_sampling_keys();
        test_gguf_detected_by_magic();
        test_directory_reads_generation_config();
        test_truncated_gguf_keeps_builtins();
        test_generation_config_top_k_zero_is_off();
        test_describe_and_label();
        test_multipart_pack_and_standalone_safetensors_defaults();
    });
}
