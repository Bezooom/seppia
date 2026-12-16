#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "test_support.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace seppia;

std::span<const std::byte> as_bytes(const void* p, std::size_t n) {
    return {static_cast<const std::byte*>(p), n};
}

void test_single_file_and_dtypes() {
    test::TempDir tmp("seppia_st_single");
    const auto file_path = tmp.child("model.safetensors");

    const std::vector<float> f32_vals = {1.0f, -2.5f, 3.25f, 0.5f};
    const std::vector<uint16_t> bf16_vals = {f32_to_bf16(0.25f), f32_to_bf16(-4.0f)};
    const std::vector<uint16_t> f16_vals = {f32_to_f16(1.5f), f32_to_f16(-0.125f)};
    const std::vector<int8_t> i8_vals = {1, -2, 3, -4, 5, -6};

    const std::vector<safetensors::WriteTensor> write_list = {
        {"w.f32", weights::Storage::f32, {2, 2}, as_bytes(f32_vals.data(), f32_vals.size() * 4)},
        {"w.bf16", weights::Storage::bf16, {2}, as_bytes(bf16_vals.data(), bf16_vals.size() * 2)},
        {"w.f16", weights::Storage::f16, {2}, as_bytes(f16_vals.data(), f16_vals.size() * 2)},
        {"w.i8", weights::Storage::i8, {2, 3}, as_bytes(i8_vals.data(), i8_vals.size())},
    };
    safetensors::StringMap<std::string> meta;
    meta.emplace("format", "pt");
    safetensors::write_file(file_path, write_list, meta);

    safetensors::File sf(file_path);
    SEPPIA_TEST_EQ(sf.metadata().at("format"), std::string("pt"));
    SEPPIA_TEST_EQ(sf.tensors().size(), std::size_t{4});
    SEPPIA_TEST_CHECK(sf.contains("w.f32"));
    SEPPIA_TEST_CHECK(!sf.contains("missing"));
    SEPPIA_TEST_THROWS(sf.require("missing"), std::runtime_error);

    const auto f32_read = sf.read_f32("w.f32");
    SEPPIA_TEST_EQ(f32_read.size(), std::size_t{4});
    for (std::size_t i = 0; i < 4; ++i) SEPPIA_TEST_EQ(f32_read[i], f32_vals[i]);

    const auto bf16_read = sf.read_f32("w.bf16");
    SEPPIA_TEST_NEAR(bf16_read[0], 0.25f, 1e-6);
    SEPPIA_TEST_NEAR(bf16_read[1], -4.0f, 1e-6);

    const auto f16_read = sf.read_f32("w.f16");
    SEPPIA_TEST_NEAR(f16_read[0], 1.5f, 1e-6);
    SEPPIA_TEST_NEAR(f16_read[1], -0.125f, 1e-6);

    std::vector<int8_t> i8_read(6);
    sf.read_bytes("w.i8", i8_read.data(), i8_read.size());
    for (std::size_t i = 0; i < 6; ++i) SEPPIA_TEST_EQ(i8_read[i], i8_vals[i]);

    checkpoint::Bundle ckpt(tmp.path());
    SEPPIA_TEST_EQ(static_cast<int>(ckpt.container()), static_cast<int>(weights::Container::safetensors));
    SEPPIA_TEST_CHECK(ckpt.gguf() == nullptr);
    SEPPIA_TEST_CHECK(ckpt.safetensors() != nullptr);
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{4});
    SEPPIA_TEST_NEAR(ckpt.read_f32("w.bf16")[1], -4.0f, 1e-6);
}

void test_sharded_bundle() {
    test::TempDir tmp("seppia_st_sharded");
    const std::vector<float> a_vals = {10.0f, 20.0f};
    const std::vector<float> b_vals = {30.0f, 40.0f, 50.0f};

    const safetensors::WriteTensor t0{"layer.0.w", weights::Storage::f32, {2},
                                      as_bytes(a_vals.data(), a_vals.size() * 4)};
    const safetensors::WriteTensor t1{"layer.1.w", weights::Storage::f32, {3},
                                      as_bytes(b_vals.data(), b_vals.size() * 4)};
    safetensors::write_file(tmp.child("shard-00001.safetensors"), std::span(&t0, 1));
    safetensors::write_file(tmp.child("shard-00002.safetensors"), std::span(&t1, 1));

    {
        std::ofstream idx(tmp.child("model.safetensors.index.json"));
        idx << R"({"metadata": {}, "weight_map": {
            "layer.0.w": "shard-00001.safetensors",
            "layer.1.w": "shard-00002.safetensors"
        }})";
    }

    safetensors::Bundle bundle(tmp.path());
    SEPPIA_TEST_EQ(bundle.files().size(), std::size_t{2});
    SEPPIA_TEST_EQ(bundle.size(), std::size_t{2});
    SEPPIA_TEST_EQ(bundle.read_f32("layer.0.w")[1], 20.0f);
    SEPPIA_TEST_EQ(bundle.read_f32("layer.1.w")[2], 50.0f);

    checkpoint::Bundle ckpt(tmp.path());
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{2});
    SEPPIA_TEST_EQ(ckpt.read_f32("layer.1.w")[0], 30.0f);
}

void test_bounds_and_corruption() {
    test::TempDir tmp("seppia_st_bad");

    const auto tiny = tmp.child("tiny.safetensors");
    {
        std::ofstream out(tiny, std::ios::binary);
        out << "abc";
    }
    SEPPIA_TEST_THROWS(safetensors::File{tiny}, std::runtime_error);

    const auto oob = tmp.child("oob.safetensors");
    {
        const std::string hdr = R"({"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
        const uint64_t len = hdr.size();
        std::ofstream out(oob, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&len), 8);
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const char short_payload[8]{};
        out.write(short_payload, 8);
    }
    SEPPIA_TEST_THROWS(safetensors::File{oob}, std::runtime_error);

    const auto mismatch = tmp.child("mismatch.safetensors");
    {
        const std::string hdr = R"({"x":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}})";
        const uint64_t len = hdr.size();
        std::ofstream out(mismatch, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&len), 8);
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const char payload[8]{};
        out.write(payload, 8);
    }
    SEPPIA_TEST_THROWS(safetensors::File{mismatch}, std::runtime_error);
}

void test_fp8_e8m0_e5m2_roundtrip_and_sharded() {
    test::TempDir tmp("seppia_st_fp8_scales");
    std::vector<uint8_t> all256(256);
    for (int i = 0; i < 256; ++i) all256[static_cast<std::size_t>(i)] = static_cast<uint8_t>(i);

    const std::vector<safetensors::WriteTensor> shard0 = {
        {"w.scale_e8m0", weights::Storage::fp8_e8m0, {16, 16}, as_bytes(all256.data(), all256.size())},
        {"w.e4m3", weights::Storage::fp8_e4m3, {256}, as_bytes(all256.data(), all256.size())},
    };
    const std::vector<safetensors::WriteTensor> shard1 = {
        {"w.e5m2", weights::Storage::fp8_e5m2, {256}, as_bytes(all256.data(), all256.size())},
    };

    const auto single_path = tmp.child("single.safetensors");
    std::vector<safetensors::WriteTensor> combined = shard0;
    combined.push_back(shard1[0]);
    safetensors::write_file(single_path, combined);

    {
        safetensors::File sf(single_path);
        const auto* te = sf.find("w.scale_e8m0");
        SEPPIA_TEST_CHECK(te != nullptr && te->storage == weights::Storage::fp8_e8m0);
        const auto* t5 = sf.find("w.e5m2");
        SEPPIA_TEST_CHECK(t5 != nullptr && t5->storage == weights::Storage::fp8_e5m2);

        const auto e8_f32 = sf.read_f32("w.scale_e8m0");
        SEPPIA_TEST_EQ(e8_f32.size(), std::size_t{256});
        SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(e8_f32[0x00]), uint32_t{0x00400000u});
        SEPPIA_TEST_EQ(e8_f32[0x7F], 1.0f);
        SEPPIA_TEST_EQ(e8_f32[0x80], 2.0f);
        SEPPIA_TEST_CHECK(std::isnan(e8_f32[0xFF]));

        const auto e5_f32 = sf.read_f32("w.e5m2");
        SEPPIA_TEST_EQ(e5_f32.size(), std::size_t{256});
        SEPPIA_TEST_EQ(e5_f32[0x00], 0.0f);
        SEPPIA_TEST_EQ(e5_f32[0x3C], 1.0f);
        SEPPIA_TEST_EQ(e5_f32[0x7B], 57344.0f);
        SEPPIA_TEST_CHECK(std::isinf(e5_f32[0x7C]) && e5_f32[0x7C] > 0.0f);
        SEPPIA_TEST_CHECK(std::isinf(e5_f32[0xFC]) && e5_f32[0xFC] < 0.0f);
        SEPPIA_TEST_CHECK(std::isnan(e5_f32[0x7D]));
        SEPPIA_TEST_CHECK(std::isnan(e5_f32[0x7F]));
        SEPPIA_TEST_NEAR(e5_f32[0x01], std::ldexp(1.0f, -16), 1e-12);
        SEPPIA_TEST_NEAR(e5_f32[0x03], 1.5f * std::ldexp(1.0f, -15), 1e-12);

        checkpoint::Bundle ckpt_single(single_path);
        const auto* ce = ckpt_single.find("w.scale_e8m0");
        SEPPIA_TEST_CHECK(ce != nullptr && ce->storage == weights::Storage::fp8_e8m0);
        const auto* c5 = ckpt_single.find("w.e5m2");
        SEPPIA_TEST_CHECK(c5 != nullptr && c5->storage == weights::Storage::fp8_e5m2);
    }

    test::TempDir shard_dir("seppia_st_fp8_shards");
    safetensors::write_file(shard_dir.child("s1.safetensors"), shard0);
    safetensors::write_file(shard_dir.child("s2.safetensors"), shard1);
    {
        std::ofstream idx(shard_dir.child("model.safetensors.index.json"));
        idx << R"({"metadata":{},"weight_map":{
            "w.scale_e8m0":"s1.safetensors",
            "w.e4m3":"s1.safetensors",
            "w.e5m2":"s2.safetensors"
        }})";
    }
    checkpoint::Bundle ckpt(shard_dir.path());
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{3});
    SEPPIA_TEST_CHECK(ckpt.find("w.scale_e8m0") != nullptr);
    SEPPIA_TEST_EQ(ckpt.find("w.scale_e8m0")->storage, weights::Storage::fp8_e8m0);
    SEPPIA_TEST_CHECK(ckpt.find("w.e5m2") != nullptr);
    SEPPIA_TEST_EQ(ckpt.find("w.e5m2")->storage, weights::Storage::fp8_e5m2);
    SEPPIA_TEST_EQ(ckpt.read_f32("w.scale_e8m0")[0x7F], 1.0f);
    SEPPIA_TEST_EQ(ckpt.read_f32("w.e5m2")[0x3C], 1.0f);

    SEPPIA_TEST_THROWS((void)safetensors::dtype_name_of(weights::Storage::q4_k),
                       std::invalid_argument);
    for (std::string_view name :
         {"F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "F8_E8M0", "U8", "I8", "I16", "I32", "I64"}) {
        const auto st = safetensors::parse_dtype(name);
        SEPPIA_TEST_CHECK(st.has_value());
        SEPPIA_TEST_EQ(safetensors::dtype_name_of(*st), name);
    }
}

void test_unrecognized_dtype_warns_not_silent() {
    test::TempDir tmp("seppia_st_warn_dtype");
    const auto file_path = tmp.child("mixed.safetensors");
    {
        const std::string hdr =
            R"({"ok_e8m0":{"dtype":"F8_E8M0","shape":[2],"data_offsets":[0,2]},)"
            R"("flag_a":{"dtype":"BOOL","shape":[2],"data_offsets":[2,4]},)"
            R"("flag_b":{"dtype":"BOOL","shape":[1],"data_offsets":[4,5]},)"
            R"("dbl":{"dtype":"F64","shape":[1],"data_offsets":[5,13]}})";
        const uint64_t len = hdr.size();
        std::ofstream out(file_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&len), 8);
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const uint8_t payload[13]{0x7Fu, 0x80u, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        out.write(reinterpret_cast<const char*>(payload), sizeof(payload));
    }
    log::clear_recent();
    checkpoint::Bundle ckpt(file_path);
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(ckpt.find("ok_e8m0") != nullptr);
    SEPPIA_TEST_CHECK(ckpt.find("flag_a") == nullptr);
    SEPPIA_TEST_CHECK(ckpt.find("dbl") == nullptr);

    const auto entries = log::recent();
    int bool_warns = 0;
    int f64_warns = 0;
    for (const log::Entry& e : entries) {
        if (e.level != "warn") continue;
        if (e.message.find("BOOL") != std::string::npos &&
            e.message.find("2 tensor(s)") != std::string::npos) {
            ++bool_warns;
        }
        if (e.message.find("F64") != std::string::npos &&
            e.message.find("1 tensor(s)") != std::string::npos) {
            ++f64_warns;
        }
    }
    SEPPIA_TEST_EQ(bool_warns, 1);
    SEPPIA_TEST_EQ(f64_warns, 1);
}

}  // namespace

int main() {
    return seppia::test::run("core_safetensors", [] {
        test_single_file_and_dtypes();
        test_sharded_bundle();
        test_bounds_and_corruption();
        test_fp8_e8m0_e5m2_roundtrip_and_sharded();
        test_unrecognized_dtype_warns_not_silent();
    });
}
