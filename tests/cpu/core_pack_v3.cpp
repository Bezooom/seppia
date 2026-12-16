#include "core/gguf.h"
#include "core/os.h"
#include "core/pack_v3.h"
#include "gguf_writer.h"
#include "pack_v3_writer.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
namespace fs = std::filesystem;

std::string hex_digest(const pack::Sha256Digest& d) {
    static constexpr char k_hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[i * 2] = k_hex[(d[i] >> 4u) & 0xFu];
        out[i * 2 + 1] = k_hex[d[i] & 0xFu];
    }
    return out;
}

std::vector<std::byte> to_bytes(std::string_view s) {
    std::vector<std::byte> out(s.size());
    if (!s.empty()) std::memcpy(out.data(), s.data(), s.size());
    return out;
}

std::vector<std::byte> read_raw_file(const fs::path& p) {
    return os::read_file(p);
}

void write_raw_file(const fs::path& p, const std::vector<std::byte>& data) {
    test::detail::write_bytes_file(p, data);
}

std::vector<std::byte> make_test_gguf_bytes(const std::vector<float>& values) {
    test::GgufWriter w;
    w.header(1, 2);
    w.kv_str("general.architecture", "testarch");
    w.kv_u32("testarch.context_length", 1024);
    w.add_f32_tensor("blk.0.attn_norm.weight", {static_cast<uint64_t>(values.size())}, values);
    w.emit_tensors(32);
    return w.buf;
}

template <class Fn>
void expect_throws_containing(Fn&& fn, std::string_view needle) {
    bool threw = false;
    std::string msg;
    try {
        fn();
    } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
    }
    SEPPIA_TEST_CHECK(threw);
    if (!needle.empty()) {
        SEPPIA_TEST_CHECK(msg.find(needle) != std::string::npos);
    }
}

void test_sha256_nist_vectors() {
    SEPPIA_TEST_EQ(hex_digest(pack::Sha256::hash(nullptr, 0)),
                   std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    SEPPIA_TEST_EQ(hex_digest(pack::Sha256::hash("abc", 3)),
                   std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    const std::string v448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    SEPPIA_TEST_EQ(hex_digest(pack::Sha256::hash(v448.data(), v448.size())),
                   std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));

    std::string million_a(1000000, 'a');
    SEPPIA_TEST_EQ(hex_digest(pack::Sha256::hash(million_a.data(), million_a.size())),
                   std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));

    const std::string one_mib_a(std::size_t{1} << 20, 'a');
    const pack::Sha256Digest full_1m = pack::Sha256::hash(one_mib_a.data(), one_mib_a.size());
    for (const std::size_t step : {std::size_t{1}, std::size_t{63}, std::size_t{64}, std::size_t{65}}) {
        pack::Sha256 h;
        h.update(nullptr, 10);
        for (std::size_t off = 0; off < one_mib_a.size(); off += step) {
            const std::size_t chunk = std::min(step, one_mib_a.size() - off);
            h.update(one_mib_a.data() + off, chunk);
        }
        const pack::Sha256Digest d1 = h.finalize();
        const pack::Sha256Digest d2 = h.finalize();
        SEPPIA_TEST_CHECK(d1 == full_1m);
        SEPPIA_TEST_CHECK(d2 == full_1m);
    }
}

void test_single_and_multipart_roundtrip() {
    test::TempDir tmp("seppia_pack_v3_rt");
    const std::vector<float> weights = {1.25f, -2.5f, 3.75f, 0.5f, 9.0f, -0.125f, 4.0f, 8.0f};
    const std::vector<std::byte> gguf_bytes = make_test_gguf_bytes(weights);

    {
        const fs::path p = tmp.path() / "single.seppia";
        test::write_pack_v3_fixture(
            p,
            {
                {"gguf", gguf_bytes, 0},
                {"empty.meta", {}, 0},
                {"tokenizer/tokenizer.json", to_bytes(R"({"version":"1.0"})"), 0},
            },
            {.magic = pack::Magic::seppia_mf,
             .version = pack::k_version_v3,
             .zero_pack_id_single = true});

        SEPPIA_TEST_CHECK(pack::is_pack_file(p));
        const pack::PackFile pf(p);
        SEPPIA_TEST_EQ(pf.magic(), pack::Magic::seppia_mf);
        SEPPIA_TEST_EQ(pf.version(), pack::k_version_v3);
        SEPPIA_TEST_EQ(pf.part_count(), uint8_t{1});
        SEPPIA_TEST_EQ(pf.sections().size(), std::size_t{3});
        SEPPIA_TEST_CHECK(pf.verify_all());
        SEPPIA_TEST_CHECK(pf.verify_section("empty.meta"));
        SEPPIA_TEST_CHECK(pf.find_section("tokenizer/tokenizer.json") != nullptr);

        const pack::Section& gsec = pf.require_section("gguf");
        gguf::File gf = gguf::File::open_slice(gsec.mapped, gsec.offset, gsec.bytes);
        SEPPIA_TEST_EQ(gf.slice_base_offset(), gsec.offset);
        const gguf::TensorInfo& ti = gf.require("blk.0.attn_norm.weight");
        SEPPIA_TEST_EQ(ti.file_offset, gsec.offset + gf.data_offset() + ti.rel_offset);
        const std::vector<float> decoded = gf.read_f32("blk.0.attn_norm.weight");
        SEPPIA_TEST_EQ(decoded.size(), weights.size());
        for (std::size_t i = 0; i < weights.size(); ++i) {
            SEPPIA_TEST_NEAR(decoded[i], weights[i], 1e-6);
        }

        gguf::File moved(std::move(gf));
        (void)gf.path();
        SEPPIA_TEST_EQ(moved.require("blk.0.attn_norm.weight").file_offset, ti.file_offset);
        const std::vector<float> moved_vals = moved.read_f32("blk.0.attn_norm.weight");
        SEPPIA_TEST_EQ(moved_vals.size(), weights.size());
        SEPPIA_TEST_NEAR(moved_vals[0], weights[0], 1e-6);

        const fs::path standalone_gguf = tmp.path() / "standalone.gguf";
        write_raw_file(standalone_gguf, gguf_bytes);
        gguf::File sg(standalone_gguf);
        gguf::File sg_moved = std::move(sg);
        SEPPIA_TEST_CHECK(sg.path().empty());
        SEPPIA_TEST_EQ(sg_moved.require("blk.0.attn_norm.weight").bytes, ti.bytes);
        sg_moved = gguf::File::open_slice(gsec.mapped, gsec.offset, gsec.bytes);
        SEPPIA_TEST_EQ(sg_moved.slice_base_offset(), gsec.offset);
    }

    {
        const fs::path p = tmp.path() / "basalt_v2.basalt";
        test::write_pack_v3_fixture(
            p,
            {
                {"config.json", to_bytes(R"({"model_type":"test"})"), 0},
            },
            {.magic = pack::Magic::basalt_mf,
             .version = pack::k_version_v2,
             .zero_pack_id_single = false});

        SEPPIA_TEST_CHECK(pack::is_pack_file(p));
        const pack::PackFile pf(p);
        SEPPIA_TEST_EQ(pf.magic(), pack::Magic::basalt_mf);
        SEPPIA_TEST_EQ(pf.version(), pack::k_version_v2);
        SEPPIA_TEST_CHECK(pf.verify_all());
    }

    for (const bool subset_tables : {true, false}) {
        const fs::path p1 =
            tmp.path() / (subset_tables ? "multi_sub-01.seppia" : "multi_nosub-01.basalt");
        const auto paths = test::write_pack_v3_fixture(
            p1,
            {
                {"gguf", gguf_bytes, 0},
                {"tokenizer/tokenizer.json", to_bytes(R"({"tok":1})"), 1},
                {"vision/mmproj", to_bytes("vision-payload-bytes"), 2},
                {"empty_in_part2", {}, 2},
            },
            {.magic = subset_tables ? pack::Magic::seppia_mf : pack::Magic::basalt_mf,
             .version = pack::k_version_v3,
             .zero_pack_id_single = false,
             .write_subset_tables = subset_tables});
        SEPPIA_TEST_EQ(paths.size(), std::size_t{3});

        const pack::PackFile pf(p1);
        SEPPIA_TEST_EQ(pf.part_count(), uint8_t{3});
        SEPPIA_TEST_EQ(pf.sections().size(), std::size_t{4});
        SEPPIA_TEST_CHECK(pf.verify_all());
        SEPPIA_TEST_EQ(pf.require_section("vision/mmproj").part, uint8_t{2});
        SEPPIA_TEST_EQ(pf.require_section("tokenizer/tokenizer.json").part, uint8_t{1});
        SEPPIA_TEST_THROWS(pf.part_file(3), std::out_of_range);

        expect_throws_containing([&] { (void)pack::PackFile(paths[1]); }, "not part 1");
    }
}

void test_open_slice_preconditions() {
    test::TempDir tmp("seppia_open_slice");
    const fs::path p = tmp.path() / "tiny.bin";
    write_raw_file(p, std::vector<std::byte>(64, std::byte{0}));
    const os::MappedFile mf(p);

    SEPPIA_TEST_THROWS(gguf::File::open_slice(nullptr, 0, 32), std::invalid_argument);
    const os::MappedFile empty_mf;
    SEPPIA_TEST_THROWS(gguf::File::open_slice(&empty_mf, 0, 32), std::invalid_argument);
    SEPPIA_TEST_THROWS(gguf::File::open_slice(&mf, 65, 24), std::out_of_range);
    SEPPIA_TEST_THROWS(gguf::File::open_slice(&mf, 40, 32), std::out_of_range);
    SEPPIA_TEST_THROWS(gguf::File::open_slice(&mf, 16, UINT64_MAX - 8), std::out_of_range);
    SEPPIA_TEST_THROWS(gguf::File::open_slice(&mf, 0, 23), std::runtime_error);
}

void test_corruption_and_bounds_matrix() {
    test::TempDir tmp("seppia_pack_v3_corrupt");
    const std::vector<std::byte> sec_a = to_bytes("alpha-payload-123456");
    const std::vector<std::byte> sec_b = to_bytes("beta-payload-abcdef");

    const fs::path base_p1 = tmp.path() / "valid-01.seppia";
    const auto base_paths = test::write_pack_v3_fixture(
        base_p1,
        {
            {"sec_a", sec_a, 0},
            {"sec_b", sec_b, 1},
        },
        {.magic = pack::Magic::seppia_mf,
         .version = pack::k_version_v3,
         .zero_pack_id_single = false,
         .write_subset_tables = true});

    auto clone_pair = [&](std::string_view prefix) -> std::pair<fs::path, fs::path> {
        const fs::path c1 = tmp.path() / (std::string(prefix) + "-01.seppia");
        const fs::path c2 = tmp.path() / (std::string(prefix) + "-02.seppia");
        write_raw_file(c1, read_raw_file(base_paths[0]));
        write_raw_file(c2, read_raw_file(base_paths[1]));
        return {c1, c2};
    };

    {
        const auto [c1, c2] = clone_pair("missing");
        fs::remove(c2);
        expect_throws_containing([&] { (void)pack::PackFile(c1); }, "missing");
    }

    {
        const auto [c1, c2] = clone_pair("swapped");
        const fs::path other_p1 = tmp.path() / "other-01.seppia";
        const auto other_paths = test::write_pack_v3_fixture(
            other_p1,
            {
                {"sec_a", to_bytes("DIFFERENT"), 0},
                {"sec_b", sec_b, 1},
            },
            {.magic = pack::Magic::seppia_mf, .version = pack::k_version_v3});
        write_raw_file(c2, read_raw_file(other_paths[1]));
        expect_throws_containing([&] { (void)pack::PackFile(c1); }, "not this pack");
    }

    {
        const auto [c1, c2] = clone_pair("trunc1");
        auto raw = read_raw_file(c1);
        raw.pop_back();
        write_raw_file(c1, raw);
        expect_throws_containing([&] { (void)pack::PackFile(c1); }, "truncated");
    }

    {
        const auto [c1, c2] = clone_pair("trunc2");
        auto raw = read_raw_file(c2);
        raw.pop_back();
        write_raw_file(c2, raw);
        expect_throws_containing([&] { (void)pack::PackFile(c1); }, "truncated");
    }

    {
        const auto [c1, c2] = clone_pair("trailing");
        auto raw = read_raw_file(c1);
        raw.push_back(std::byte{0x42});
        write_raw_file(c1, raw);
        expect_throws_containing([&] { (void)pack::PackFile(c1); }, "trailing");
    }

    {
        const auto [c1, c2] = clone_pair("flip_payload");
        auto raw = read_raw_file(c2);
        raw.back() ^= std::byte{0x01};
        write_raw_file(c2, raw);
        const pack::PackFile pf(c1);
        SEPPIA_TEST_CHECK(pf.verify_section("sec_a"));
        SEPPIA_TEST_CHECK(!pf.verify_section("sec_b"));
        SEPPIA_TEST_CHECK(!pf.verify_all());
    }

    {
        const fs::path p = tmp.path() / "nostem.seppia";
        write_raw_file(p, read_raw_file(base_paths[0]));
        expect_throws_containing([&] { (void)pack::PackFile(p); }, "-01");
    }

    const fs::path s_base = tmp.path() / "sbase.seppia";
    test::write_pack_v3_fixture(s_base, {{"s0", sec_a, 0}, {"s1", sec_b, 0}});
    const std::vector<std::byte> s_raw = read_raw_file(s_base);

    auto test_mutated_single = [&](std::string_view tag, auto mutator) {
        std::vector<std::byte> raw = s_raw;
        mutator(raw);
        const fs::path p = tmp.path() / (std::string(tag) + ".seppia");
        write_raw_file(p, raw);
        SEPPIA_TEST_THROWS((void)pack::PackFile(p), std::runtime_error);
    };

    test_mutated_single("bad_magic", [](auto& r) { r[0] = std::byte{'X'}; });
    test_mutated_single("ver1", [](auto& r) { test::detail::put_le32(r.data() + 8, 1); });
    test_mutated_single("ver4", [](auto& r) { test::detail::put_le32(r.data() + 8, 4); });
    test_mutated_single("v2_multi", [](auto& r) {
        test::detail::put_le32(r.data() + 8, 2);
        r[25] = std::byte{1};
    });
    test_mutated_single("hdr_rsv", [](auto& r) { r[26] = std::byte{1}; });
    test_mutated_single("sec_rsv", [](auto& r) { r[64 + 113] = std::byte{1}; });
    test_mutated_single("name_trail", [](auto& r) { r[64 + 10] = std::byte{'z'}; });
    test_mutated_single("name_empty", [](auto& r) { std::memset(r.data() + 64, 0, 64); });
    test_mutated_single("name_lead_slash", [](auto& r) {
        std::memset(r.data() + 64, 0, 64);
        std::memcpy(r.data() + 64, "/bad", 4);
    });
    test_mutated_single("name_dotdot", [](auto& r) {
        std::memset(r.data() + 64, 0, 64);
        std::memcpy(r.data() + 64, "a/../b", 6);
    });
    test_mutated_single("name_bslash", [](auto& r) {
        std::memset(r.data() + 64, 0, 64);
        std::memcpy(r.data() + 64, "a\\b", 3);
    });
    test_mutated_single("name_ctrl", [](auto& r) {
        std::memset(r.data() + 64, 0, 64);
        r[64] = std::byte{'a'};
        r[65] = std::byte{0x07};
    });
    test_mutated_single("dup_name", [](auto& r) {
        std::memcpy(r.data() + 64 + 128, r.data() + 64, 64);
    });
    test_mutated_single("zero_secs", [](auto& r) { test::detail::put_le32(r.data() + 12, 0); });
    test_mutated_single("wrap_secs", [](auto& r) { test::detail::put_le32(r.data() + 12, 0xFFFFFFFFu); });
    test_mutated_single("table_overflow", [](auto& r) {
        test::detail::put_le32(r.data() + 12, 511);
        r[25] = std::byte{10};
    });
    test_mutated_single("too_many_parts", [](auto& r) { r[25] = std::byte{99}; });
    test_mutated_single("overlap", [](auto& r) {
        std::memcpy(r.data() + 64 + 128 + 64, r.data() + 64 + 64, 8);
    });
    test_mutated_single("unaligned_off", [](auto& r) {
        test::detail::put_le64(r.data() + 64 + 64, pack::k_header_bytes + 4096);
    });
    test_mutated_single("u64_overflow", [](auto& r) {
        test::detail::put_le64(r.data() + 64 + 72, UINT64_MAX - 16);
    });
    test_mutated_single("bad_single_pack_id", [](auto& r) { r[32] = std::byte{0xAB}; });

    {
        const auto [c1, c2] = clone_pair("part_entry_bytes");
        auto raw = read_raw_file(c1);
        test::detail::put_le64(raw.data() + 64 + 2 * 128, 12345);
        write_raw_file(c1, raw);
        SEPPIA_TEST_THROWS((void)pack::PackFile(c1), std::runtime_error);
    }

    {
        const auto [c1, c2] = clone_pair("part_entry_id");
        auto raw = read_raw_file(c1);
        raw[64 + 2 * 128 + 8] ^= std::byte{0xFF};
        write_raw_file(c1, raw);
        SEPPIA_TEST_THROWS((void)pack::PackFile(c1), std::runtime_error);
    }

    {
        const auto [c1, c2] = clone_pair("part2_magic");
        auto raw = read_raw_file(c2);
        std::memcpy(raw.data(), "BASALTMF", 8);
        write_raw_file(c2, raw);
        expect_throws_containing([&] { (void)pack::PackFile(c1); }, "not this pack");
    }

    {
        const auto [c1, c2] = clone_pair("part2_extra_parts");
        auto raw = read_raw_file(c2);
        raw[25] = std::byte{2};
        write_raw_file(c2, raw);
        expect_throws_containing([&] { (void)pack::PackFile(c1); }, "not this pack");
    }

    {
        const auto [c1, c2] = clone_pair("part2_subset_bad");
        auto raw = read_raw_file(c2);
        raw[64 + 80] ^= std::byte{0x01};
        write_raw_file(c2, raw);
        SEPPIA_TEST_THROWS((void)pack::PackFile(c1), std::runtime_error);
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_pack_v3", [] {
        test_sha256_nist_vectors();
        test_single_and_multipart_roundtrip();
        test_open_slice_preconditions();
        test_corruption_and_bounds_matrix();
    });
}
