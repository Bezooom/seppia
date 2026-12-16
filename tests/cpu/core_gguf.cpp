#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/gguf.h"
#include "core/math.h"
#include "gguf_writer.h"
#include "kernels/common/quant_blocks.cuh"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

void test_all_13_kv_types_and_nvfp4_and_alignment() {
    test::TempDir tmp("seppia_gguf_full");
    const auto path = tmp.child("synthetic.gguf");

    test::GgufWriter w;
    w.raw("GGUF", 4);
    w.pod<uint32_t>(3);
    w.pod<uint64_t>(5);
    w.pod<uint64_t>(14);

    w.kv_header("general.alignment", gguf::ValueType::uint32);
    w.pod<uint32_t>(64);

    w.kv_header("k.u8", gguf::ValueType::uint8);
    w.pod<uint8_t>(200);

    w.kv_header("k.i8", gguf::ValueType::int8);
    w.pod<int8_t>(-42);

    w.kv_header("k.u16", gguf::ValueType::uint16);
    w.pod<uint16_t>(60000);

    w.kv_header("k.i16", gguf::ValueType::int16);
    w.pod<int16_t>(-12345);

    w.kv_header("k.u32", gguf::ValueType::uint32);
    w.pod<uint32_t>(3000000000u);

    w.kv_header("k.i32", gguf::ValueType::int32);
    w.pod<int32_t>(-999999);

    w.kv_header("k.f32", gguf::ValueType::float32);
    w.pod<float>(3.5f);

    w.kv_header("k.bool", gguf::ValueType::bool_);
    w.pod<uint8_t>(1);

    w.kv_header("k.str", gguf::ValueType::string);
    w.str("generic_arch");

    w.kv_header("k.arr_str", gguf::ValueType::array);
    w.pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::string));
    w.pod<uint64_t>(2);
    w.str("tok_a");
    w.str("tok_b");

    w.kv_header("k.u64", gguf::ValueType::uint64);
    w.pod<uint64_t>(9000000000000ULL);

    w.kv_header("k.i64", gguf::ValueType::int64);
    w.pod<int64_t>(-9000000000000LL);

    w.kv_header("k.f64", gguf::ValueType::float64);
    w.pod<double>(2.718281828);

    w.str("t.f32");
    w.pod<uint32_t>(1);
    w.pod<uint64_t>(4);
    w.pod<uint32_t>(0);
    w.pod<uint64_t>(0);

    w.str("t.bf16");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(4);
    w.pod<uint64_t>(2);
    w.pod<uint32_t>(30);
    w.pod<uint64_t>(64);

    w.str("t.nvfp4");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(64);
    w.pod<uint64_t>(3);
    w.pod<uint32_t>(40);
    w.pod<uint64_t>(128);

    w.str("t.q4k");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(256);
    w.pod<uint64_t>(2);
    w.pod<uint32_t>(12);
    w.pod<uint64_t>(256);

    w.str("t.q4_1");
    w.pod<uint32_t>(1);
    w.pod<uint64_t>(64);
    w.pod<uint32_t>(3);
    w.pod<uint64_t>(576);

    w.pad_to(64);
    const std::size_t data_start = w.buf.size();

    const float f32_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    w.raw(f32_data, sizeof(f32_data));
    w.buf.resize(data_start + 64, std::byte{0});

    uint16_t bf16_data[8];
    for (int i = 0; i < 8; ++i) bf16_data[i] = f32_to_bf16(static_cast<float>(i) - 3.0f);
    w.raw(bf16_data, sizeof(bf16_data));
    w.buf.resize(data_start + 128, std::byte{0});

    std::vector<uint8_t> nvfp4_data(3 * 36, 0x5Au);
    w.raw(nvfp4_data.data(), nvfp4_data.size());
    w.buf.resize(data_start + 256, std::byte{0});

    std::vector<uint8_t> q4k_data(2 * 144, 0x3Cu);
    w.raw(q4k_data.data(), q4k_data.size());
    w.buf.resize(data_start + 576, std::byte{0});

    std::vector<uint8_t> q4_1_data(2 * 20, 0x2Au);
    w.raw(q4_1_data.data(), q4_1_data.size());

    w.write_to(path);

    gguf::File gf(path);
    SEPPIA_TEST_EQ(gf.version(), uint32_t{3});
    SEPPIA_TEST_EQ(gf.alignment(), std::size_t{64});
    SEPPIA_TEST_EQ(gf.data_offset(), static_cast<uint64_t>(data_start));

    SEPPIA_TEST_EQ(gf.kv_u64("k.u8").value(), uint64_t{200});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i8").value(), int64_t{-42});
    SEPPIA_TEST_EQ(gf.kv_u64("k.u16").value(), uint64_t{60000});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i16").value(), int64_t{-12345});
    SEPPIA_TEST_EQ(gf.kv_u64("k.u32").value(), uint64_t{3000000000u});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i32").value(), int64_t{-999999});
    SEPPIA_TEST_NEAR(gf.kv_f64("k.f32").value(), 3.5, 1e-6);
    SEPPIA_TEST_EQ(gf.kv_bool("k.bool").value(), true);
    SEPPIA_TEST_EQ(gf.kv_string("k.str").value(), std::string_view("generic_arch"));
    const auto* arr = gf.kv_string_array("k.arr_str");
    SEPPIA_TEST_CHECK(arr != nullptr && arr->size() == 2 && (*arr)[0] == "tok_a" && (*arr)[1] == "tok_b");
    SEPPIA_TEST_EQ(gf.kv_u64("k.u64").value(), uint64_t{9000000000000ULL});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i64").value(), int64_t{-9000000000000LL});
    SEPPIA_TEST_NEAR(gf.kv_f64("k.f64").value(), 2.718281828, 1e-9);

    const gguf::TensorInfo& t_nvfp4 = gf.require("t.nvfp4");
    SEPPIA_TEST_EQ(static_cast<int>(t_nvfp4.storage), static_cast<int>(weights::Storage::nvfp4_ggml));
    SEPPIA_TEST_EQ(t_nvfp4.bytes, std::size_t{108});
    SEPPIA_TEST_EQ(static_cast<uint8_t>(t_nvfp4.data[0]), uint8_t{0x5Au});

    const gguf::TensorInfo& t_q4k = gf.require("t.q4k");
    SEPPIA_TEST_EQ(static_cast<int>(t_q4k.storage), static_cast<int>(weights::Storage::q4_k));
    SEPPIA_TEST_EQ(t_q4k.bytes, std::size_t{288});

    const gguf::TensorInfo& t_q4_1 = gf.require("t.q4_1");
    SEPPIA_TEST_EQ(static_cast<int>(t_q4_1.storage), static_cast<int>(weights::Storage::q4_1));
    SEPPIA_TEST_EQ(t_q4_1.bytes, std::size_t{40});

    const auto f32_out = gf.read_f32("t.f32");
    SEPPIA_TEST_EQ(f32_out.size(), std::size_t{4});
    SEPPIA_TEST_EQ(f32_out[3], 4.0f);

    const auto bf16_out = gf.read_f32("t.bf16");
    SEPPIA_TEST_EQ(bf16_out.size(), std::size_t{8});
    SEPPIA_TEST_NEAR(bf16_out[0], -3.0f, 1e-6);
    SEPPIA_TEST_NEAR(bf16_out[7], 4.0f, 1e-6);

    checkpoint::Bundle ckpt(path);
    SEPPIA_TEST_EQ(static_cast<int>(ckpt.container()), static_cast<int>(weights::Container::gguf));
    SEPPIA_TEST_CHECK(ckpt.gguf() != nullptr);
    SEPPIA_TEST_CHECK(ckpt.safetensors() == nullptr);
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{5});
    SEPPIA_TEST_EQ(ckpt.require("t.nvfp4").bytes, std::size_t{108});
    SEPPIA_TEST_EQ(ckpt.read_f32("t.f32")[2], 3.0f);
}

void test_default_alignment_and_rejections() {
    test::TempDir tmp("seppia_gguf_err");

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(2);
        w.pod<uint64_t>(0);
        w.pod<uint64_t>(0);
        const auto p = tmp.child("v2.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(1);
        w.pod<uint64_t>(0);
        w.str("bad_q4k");
        w.pod<uint32_t>(2);
        w.pod<uint64_t>(128);
        w.pod<uint64_t>(2);
        w.pod<uint32_t>(12);
        w.pod<uint64_t>(0);
        w.pad_to(32);
        w.buf.resize(w.buf.size() + 512, std::byte{0});
        const auto p = tmp.child("bad_row.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(1);
        w.pod<uint64_t>(0);
        w.str("trunc_nvfp4");
        w.pod<uint32_t>(1);
        w.pod<uint64_t>(64);
        w.pod<uint32_t>(40);
        w.pod<uint64_t>(0);
        w.pad_to(32);
        w.buf.resize(w.buf.size() + 20, std::byte{0});
        const auto p = tmp.child("trunc.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(0);
        w.pod<uint64_t>(0);
        w.pad_to(32);
        const auto p = tmp.child("empty_default_align.gguf");
        w.write_to(p);
        gguf::File gf(p);
        SEPPIA_TEST_EQ(gf.alignment(), std::size_t{32});
        SEPPIA_TEST_EQ(gf.data_offset(), uint64_t{32});
    }

    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(0);
        w.pod<uint64_t>(1);
        w.kv_str("general.architecture", "deepseek41");
        const auto p = tmp.child("metadata_only_unpadded.gguf");
        w.write_to(p);
        gguf::File gf(p);
        SEPPIA_TEST_EQ(gf.tensors().size(), std::size_t{0});
        SEPPIA_TEST_EQ(gf.kv_string("general.architecture").value_or(""), "deepseek41");
        SEPPIA_TEST_EQ(gf.data_offset(), static_cast<uint64_t>(w.buf.size()));
    }
}


void write_single_f32_gguf(const std::filesystem::path& path, std::string_view tensor_name,
                           const std::vector<float>& vals) {
    test::GgufWriter w;
    w.raw("GGUF", 4);
    w.pod<uint32_t>(3);
    w.pod<uint64_t>(1);
    w.pod<uint64_t>(0);
    w.str(tensor_name);
    w.pod<uint32_t>(1);
    w.pod<uint64_t>(vals.size());
    w.pod<uint32_t>(0);
    w.pod<uint64_t>(0);
    w.pad_to(32);
    w.raw(vals.data(), vals.size() * sizeof(float));
    w.write_to(path);
}

void test_split_and_external_gguf() {
    test::TempDir tmp("seppia_gguf_split");
    const auto shard1 = tmp.child("Qwen4-UD-IQ4_XS-00001-of-00002.gguf");
    const auto shard2 = tmp.child("Qwen4-UD-IQ4_XS-00002-of-00002.gguf");
    write_single_f32_gguf(shard1, "blk.0.attn_q.weight", {1.5f, -2.0f, 3.25f, 4.0f});
    write_single_f32_gguf(shard2, "per_layer_token_embd.weight", {10.0f, 20.0f, 30.0f, 40.0f});

    checkpoint::Bundle ckpt(shard1);
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{2});
    SEPPIA_TEST_EQ(ckpt.gguf_files().size(), std::size_t{2});

    const checkpoint::TensorInfo& main_t = ckpt.require("blk.0.attn_q.weight");
    SEPPIA_TEST_CHECK(!main_t.external);
    SEPPIA_TEST_EQ(main_t.file_path, shard1);
    SEPPIA_TEST_EQ(main_t.file_offset, ckpt.gguf_files()[0]->data_offset());
    SEPPIA_TEST_NEAR(ckpt.read_f32("blk.0.attn_q.weight")[2], 3.25f, 1e-6);

    const checkpoint::TensorInfo* ple_t = ckpt.find("per_layer_token_embd.weight");
    SEPPIA_TEST_CHECK(ple_t != nullptr);
    SEPPIA_TEST_CHECK(ple_t->external);
    SEPPIA_TEST_EQ(ple_t->file_path, shard2);
    SEPPIA_TEST_EQ(ple_t->file_offset, ckpt.gguf_files()[1]->data_offset());
    SEPPIA_TEST_NEAR(ckpt.read_f32("per_layer_token_embd.weight")[3], 40.0f, 1e-6);

    checkpoint::Bundle dedup(shard1, shard2);
    SEPPIA_TEST_EQ(dedup.size(), std::size_t{2});
    SEPPIA_TEST_EQ(dedup.gguf_files().size(), std::size_t{2});

    const auto main_gguf = tmp.child("main_model.gguf");
    const auto ext_ple = tmp.child("external_ple.gguf");
    write_single_f32_gguf(main_gguf, "token_embd.weight", {5.0f, 6.0f});
    write_single_f32_gguf(ext_ple, "per_layer_token_embd.weight", {7.0f, 8.0f});

    checkpoint::Bundle explicit_ext(main_gguf, ext_ple);
    SEPPIA_TEST_EQ(explicit_ext.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(!explicit_ext.require("token_embd.weight").external);
    SEPPIA_TEST_CHECK(explicit_ext.require("per_layer_token_embd.weight").external);
    SEPPIA_TEST_EQ(explicit_ext.require("per_layer_token_embd.weight").file_path, ext_ple);
    SEPPIA_TEST_NEAR(explicit_ext.read_f32("per_layer_token_embd.weight")[1], 8.0f, 1e-6);

    SEPPIA_TEST_THROWS(checkpoint::Bundle(main_gguf, tmp.child("missing_ple.gguf")),
                       std::runtime_error);
}

void test_q2_k_and_q3_k_parse_and_dequant() {
    test::TempDir tmp("seppia_gguf_q2k_q3k");
    const auto path = tmp.child("q2k_q3k.gguf");

    SEPPIA_TEST_EQ(static_cast<int>(gguf::storage_from_ggml_type(10).value()),
                   static_cast<int>(weights::Storage::q2_k));
    SEPPIA_TEST_EQ(static_cast<int>(gguf::storage_from_ggml_type(11).value()),
                   static_cast<int>(weights::Storage::q3_k));
    SEPPIA_TEST_EQ(weights::storage_bytes(weights::Storage::q2_k, 256, 3).value(),
                   std::size_t{252});
    SEPPIA_TEST_EQ(weights::storage_bytes(weights::Storage::q3_k, 256, 3).value(),
                   std::size_t{330});
    SEPPIA_TEST_CHECK(!weights::storage_bytes(weights::Storage::q2_k, 128, 1).has_value());
    SEPPIA_TEST_CHECK(!weights::storage_bytes(weights::Storage::q3_k, 128, 1).has_value());
    SEPPIA_TEST_EQ(weights::name_of(weights::DenseFormat::q2_k), std::string_view("q2_k"));
    SEPPIA_TEST_EQ(weights::name_of(weights::DenseFormat::q3_k), std::string_view("q3_k"));
    SEPPIA_TEST_EQ(weights::name_of(weights::ExpertFormat::q2_k), std::string_view("q2_k"));
    SEPPIA_TEST_EQ(weights::name_of(weights::ExpertFormat::q3_k), std::string_view("q3_k"));

    kernels::BlockQ2_K b2{};
    b2.d = f32_to_f16(0.25f);
    b2.dmin = f32_to_f16(0.125f);
    for (int i = 0; i < 16; ++i) {
        b2.scales[i] = static_cast<uint8_t>(((i * 3 + 1) & 0x0F) | (((15 - i) & 0x0F) << 4));
    }
    for (int i = 0; i < 64; ++i) {
        b2.qs[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFF);
    }
    float out2[256]{};
    kernels::dequant_block(b2, out2);
    const float d2 = f16_to_f32(b2.d);
    const float dm2 = f16_to_f32(b2.dmin);
    for (int idx = 0; idx < 256; ++idx) {
        const int half = idx >> 7;
        const int j = (idx >> 5) & 3;
        const int l = idx & 31;
        const uint8_t sc = b2.scales[idx >> 4];
        const int q = (b2.qs[half * 32 + l] >> (2 * j)) & 3;
        const float expect = (d2 * static_cast<float>(sc & 0x0Fu)) * static_cast<float>(q) -
                             (dm2 * static_cast<float>(sc >> 4));
        SEPPIA_TEST_EQ(out2[idx], expect);
    }

    kernels::BlockQ3_K b3{};
    b3.d = f32_to_f16(0.5f);
    for (int i = 0; i < 32; ++i) b3.hmask[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFF);
    for (int i = 0; i < 64; ++i) b3.qs[i] = static_cast<uint8_t>((i * 97 + 11) & 0xFF);
    for (int i = 0; i < 12; ++i) b3.scales[i] = static_cast<uint8_t>((i * 41 + 29) & 0xFF);
    float out3[256]{};
    kernels::dequant_block(b3, out3);

    uint32_t aux[4]{};
    std::memcpy(aux, b3.scales, 12);
    const uint32_t tmp_sc = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp_sc >> 4) & 0x03030303u) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp_sc >> 6) & 0x03030303u) << 4);
    aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp_sc >> 0) & 0x03030303u) << 4);
    aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp_sc >> 2) & 0x03030303u) << 4);
    int8_t ref_sc[16]{};
    std::memcpy(ref_sc, aux, 16);
    const float d3 = f16_to_f32(b3.d);
    for (int idx = 0; idx < 256; ++idx) {
        const int half = idx >> 7;
        const int sb = idx >> 5;
        const int j = sb & 3;
        const int l = idx & 31;
        const uint8_t m_bit = static_cast<uint8_t>(1u << sb);
        const int q =
            static_cast<int>((b3.qs[half * 32 + l] >> (2 * j)) & 3u) - ((b3.hmask[l] & m_bit) ? 0 : 4);
        const float expect = (d3 * static_cast<float>(ref_sc[idx >> 4] - 32)) * static_cast<float>(q);
        SEPPIA_TEST_EQ(out3[idx], expect);
    }

    test::GgufWriter w;
    w.raw("GGUF", 4);
    w.pod<uint32_t>(3);
    w.pod<uint64_t>(2);
    w.pod<uint64_t>(0);

    w.str("blk.0.ffn_down_exps.weight");
    w.pod<uint32_t>(3);
    w.pod<uint64_t>(256);
    w.pod<uint64_t>(2);
    w.pod<uint64_t>(1);
    w.pod<uint32_t>(10);
    w.pod<uint64_t>(0);

    w.str("blk.1.ffn_gate_exps.weight");
    w.pod<uint32_t>(3);
    w.pod<uint64_t>(256);
    w.pod<uint64_t>(2);
    w.pod<uint64_t>(1);
    w.pod<uint32_t>(11);
    w.pod<uint64_t>(192);

    w.pad_to(32);
    const std::size_t data_start = w.buf.size();
    w.raw(&b2, sizeof(b2));
    w.raw(&b2, sizeof(b2));
    w.buf.resize(data_start + 192, std::byte{0});
    w.raw(&b3, sizeof(b3));
    w.raw(&b3, sizeof(b3));
    w.write_to(path);

    gguf::File gf(path);
    const gguf::TensorInfo& t2 = gf.require("blk.0.ffn_down_exps.weight");
    SEPPIA_TEST_EQ(static_cast<int>(t2.storage), static_cast<int>(weights::Storage::q2_k));
    SEPPIA_TEST_EQ(t2.bytes, std::size_t{2 * 84});
    const gguf::TensorInfo& t3 = gf.require("blk.1.ffn_gate_exps.weight");
    SEPPIA_TEST_EQ(static_cast<int>(t3.storage), static_cast<int>(weights::Storage::q3_k));
    SEPPIA_TEST_EQ(t3.bytes, std::size_t{2 * 110});
}

void test_all_23_quant_types_and_storage_bytes() {
    using S = weights::Storage;
    struct Case {
        uint32_t ggml_id;
        S st;
        std::size_t qk;
        std::size_t block_bytes;
    };
    constexpr Case k_cases[] = {
        {2,  S::q4_0,       32,  18},
        {3,  S::q4_1,       32,  20},
        {6,  S::q5_0,       32,  22},
        {7,  S::q5_1,       32,  24},
        {8,  S::q8_0,       32,  34},
        {10, S::q2_k,       256, 84},
        {11, S::q3_k,       256, 110},
        {12, S::q4_k,       256, 144},
        {13, S::q5_k,       256, 176},
        {14, S::q6_k,       256, 210},
        {16, S::iq2_xxs,    256, 66},
        {17, S::iq2_xs,     256, 74},
        {18, S::iq3_xxs,    256, 98},
        {19, S::iq1_s,      256, 50},
        {20, S::iq4_nl,     32,  18},
        {21, S::iq3_s,      256, 110},
        {22, S::iq2_s,      256, 82},
        {23, S::iq4_xs,     256, 136},
        {29, S::iq1_m,      256, 56},
        {39, S::mxfp4,      32,  17},
        {40, S::nvfp4_ggml, 64,  36},
        {42, S::q2_0,       64,  18},
        {43, S::fp8_e4m3,   1,   1},
        {46, S::mxfp8_ggml, 128, 132},
    };
    for (const Case& tc : k_cases) {
        const auto parsed = gguf::storage_from_ggml_type(tc.ggml_id);
        SEPPIA_TEST_CHECK(parsed.has_value());
        SEPPIA_TEST_EQ(static_cast<int>(*parsed), static_cast<int>(tc.st));
        SEPPIA_TEST_EQ(weights::storage_bytes(tc.st, tc.qk, 1).value(), tc.block_bytes);
        SEPPIA_TEST_EQ(weights::storage_bytes(tc.st, tc.qk * 2, 3).value(), tc.block_bytes * 6);
        SEPPIA_TEST_EQ(weights::storage_bytes(tc.st, tc.qk, 0).value(), std::size_t{0});
        if (tc.qk > 1) {
            SEPPIA_TEST_CHECK(!weights::storage_bytes(tc.st, tc.qk / 2, 1).has_value());
        }
    }

    for (uint32_t bad : {41u, 44u, 45u, 47u, 9999u}) {
        SEPPIA_TEST_CHECK(!gguf::storage_from_ggml_type(bad).has_value());
    }

    constexpr S k_all_storages[] = {
        S::f32, S::f16, S::bf16, S::fp8_e4m3, S::fp8_e5m2, S::fp8_e8m0, S::i8, S::u8, S::i16,
        S::i32, S::i64, S::q4_0, S::q4_1, S::q5_0, S::q5_1, S::q8_0, S::q2_0, S::q2_k, S::q3_k,
        S::q4_k, S::q5_k, S::q6_k, S::iq1_s, S::iq1_m, S::iq2_xxs, S::iq2_xs, S::iq2_s,
        S::iq3_xxs, S::iq3_s, S::iq4_nl, S::iq4_xs, S::mxfp4, S::nvfp4_ggml, S::mxfp8_ggml,
    };
    for (S st : k_all_storages) {
        SEPPIA_TEST_EQ(weights::storage_bytes(st, 256, 0).value(), std::size_t{0});
        SEPPIA_TEST_CHECK(
            !weights::storage_bytes(st, std::numeric_limits<std::size_t>::max() - 255u, 256)
                 .has_value());
    }

    test::TempDir tmp("seppia_gguf_new_types");
    const auto ok_path = tmp.child("new_types.gguf");
    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(4);
        w.pod<uint64_t>(0);
        auto add_t = [&](std::string_view name, uint64_t n0, uint32_t tid, uint64_t off) {
            w.str(name);
            w.pod<uint32_t>(2);
            w.pod<uint64_t>(n0);
            w.pod<uint64_t>(2);
            w.pod<uint32_t>(tid);
            w.pod<uint64_t>(off);
        };
        add_t("q2_0.w", 64, 42, 0);
        add_t("iq1_s.w", 256, 19, 64);
        add_t("mxfp8.w", 128, 46, 192);
        add_t("fp8.w", 32, 43, 480);
        w.pad_to(32);
        std::vector<uint8_t> zeros(544, 0u);
        w.raw(zeros.data(), zeros.size());
        w.write_to(ok_path);
    }
    gguf::File gf(ok_path);
    SEPPIA_TEST_EQ(gf.require("q2_0.w").bytes, std::size_t{36});
    SEPPIA_TEST_EQ(gf.require("iq1_s.w").bytes, std::size_t{100});
    SEPPIA_TEST_EQ(gf.require("mxfp8.w").bytes, std::size_t{264});
    SEPPIA_TEST_EQ(gf.require("fp8.w").bytes, std::size_t{64});
    SEPPIA_TEST_THROWS((void)gf.read_f32("fp8.w"), std::runtime_error);

    auto check_bad_gguf = [&](const char* fname, uint64_t ne0, uint32_t tid) {
        const auto p = tmp.child(fname);
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(1);
        w.pod<uint64_t>(0);
        w.str("bad.w");
        w.pod<uint32_t>(1);
        w.pod<uint64_t>(ne0);
        w.pod<uint32_t>(tid);
        w.pod<uint64_t>(0);
        w.pad_to(32);
        std::vector<uint8_t> z(256, 0u);
        w.raw(z.data(), z.size());
        w.write_to(p);
        SEPPIA_TEST_THROWS((void)gguf::File(p), std::runtime_error);
    };
    check_bad_gguf("bad_q2_0.gguf", 32, 42);
    check_bad_gguf("bad_mxfp8.gguf", 64, 46);
    check_bad_gguf("bad_iq1s.gguf", 128, 19);
    check_bad_gguf("bad_q5_1.gguf", 16, 7);
    check_bad_gguf("bad_unk41.gguf", 64, 41);
}

}  // namespace

int main() {
    return seppia::test::run("core_gguf", [] {
        test_all_13_kv_types_and_nvfp4_and_alignment();
        test_default_alignment_and_rejections();
        test_split_and_external_gguf();
        test_q2_k_and_q3_k_parse_and_dequant();
        test_all_23_quant_types_and_storage_bytes();
    });
}
