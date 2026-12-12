#include "core/check.h"
#include "core/convert.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "seppia/types.h"
#include "test_support.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace seppia;

void test_math() {
    SEPPIA_TEST_EQ(math::ceil_div(0u, 16u), 0u);
    SEPPIA_TEST_EQ(math::ceil_div(1u, 16u), 1u);
    SEPPIA_TEST_EQ(math::ceil_div(16u, 16u), 1u);
    SEPPIA_TEST_EQ(math::ceil_div(17u, 16u), 2u);

    SEPPIA_TEST_EQ(math::align_up(std::size_t{0}, std::size_t{256}), std::size_t{0});
    SEPPIA_TEST_EQ(math::align_up(std::size_t{1}, std::size_t{256}), std::size_t{256});
    SEPPIA_TEST_EQ(math::align_up(std::size_t{256}, std::size_t{256}), std::size_t{256});
    SEPPIA_TEST_EQ(math::align_up(std::size_t{257}, std::size_t{256}), std::size_t{512});
    SEPPIA_TEST_EQ(math::align_up(std::size_t{37}, std::size_t{36}), std::size_t{72});

    SEPPIA_TEST_CHECK(math::is_pow2(1));
    SEPPIA_TEST_CHECK(math::is_pow2(256));
    SEPPIA_TEST_CHECK(!math::is_pow2(0));
    SEPPIA_TEST_CHECK(!math::is_pow2(24));

    const uint64_t h0 = math::splitmix64(0);
    const uint64_t h1 = math::splitmix64(1);
    SEPPIA_TEST_CHECK(h0 != 0 && h1 != 0 && h0 != h1);
    SEPPIA_TEST_EQ(h0, uint64_t{0xe220a8397b1dcdafULL});

    SEPPIA_TEST_EQ(math::fnv1a64(""), uint64_t{14695981039346656037ULL});
    SEPPIA_TEST_EQ(math::fnv1a64("seppia"),
                   math::fnv1a64("seppia", 6));
    SEPPIA_TEST_CHECK(math::fnv1a64("seppia") != math::fnv1a64("sepia"));
}

void test_convert() {
    SEPPIA_TEST_EQ(bf16_to_f32(f32_to_bf16(0.0f)), 0.0f);
    SEPPIA_TEST_EQ(bf16_to_f32(f32_to_bf16(-0.0f)), -0.0f);
    SEPPIA_TEST_CHECK(std::signbit(bf16_to_f32(f32_to_bf16(-0.0f))));
    SEPPIA_TEST_EQ(bf16_to_f32(f32_to_bf16(1.0f)), 1.0f);
    SEPPIA_TEST_EQ(bf16_to_f32(f32_to_bf16(-3.5f)), -3.5f);
    SEPPIA_TEST_CHECK(std::isinf(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::infinity()))));
    SEPPIA_TEST_CHECK(std::isnan(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::quiet_NaN()))));

    SEPPIA_TEST_EQ(f32_to_bf16(std::bit_cast<float>(uint32_t{0x3F808000u})), uint16_t{0x3F80u});
    SEPPIA_TEST_EQ(f32_to_bf16(std::bit_cast<float>(uint32_t{0x3F818000u})), uint16_t{0x3F82u});

    SEPPIA_TEST_EQ(f16_to_f32(f32_to_f16(0.0f)), 0.0f);
    SEPPIA_TEST_CHECK(std::signbit(f16_to_f32(f32_to_f16(-0.0f))));
    SEPPIA_TEST_EQ(f16_to_f32(f32_to_f16(1.0f)), 1.0f);
    SEPPIA_TEST_EQ(f16_to_f32(f32_to_f16(-65504.0f)), -65504.0f);
    SEPPIA_TEST_CHECK(std::isinf(f16_to_f32(f32_to_f16(70000.0f))));
    SEPPIA_TEST_CHECK(std::isinf(f16_to_f32(f32_to_f16(-std::numeric_limits<float>::infinity()))));
    SEPPIA_TEST_CHECK(std::isnan(f16_to_f32(f32_to_f16(std::numeric_limits<float>::quiet_NaN()))));

    const uint16_t min_sub = f32_to_f16(5.960464477539063e-8f);
    SEPPIA_TEST_EQ(min_sub, uint16_t{0x0001u});
    SEPPIA_TEST_NEAR(f16_to_f32(min_sub), 5.960464477539063e-8f, 1e-12);

    SEPPIA_TEST_EQ(fp8_e4m3_to_f32(0x38u), 1.0f);
    SEPPIA_TEST_EQ(fp8_e4m3_to_f32(0x7Eu), 448.0f);
    SEPPIA_TEST_EQ(fp8_e4m3_to_f32(0x01u), 1.0f / 512.0f);
    SEPPIA_TEST_CHECK(std::isnan(fp8_e4m3_to_f32(0x7Fu)));
}

void test_parse() {
    SEPPIA_TEST_EQ(parse::ascii_lower("HeLLo-42_G"), std::string("hello-42_g"));
    SEPPIA_TEST_EQ(parse::named("kv", "k8v4", kv::k_format_names), kv::Format::k8v4);
    SEPPIA_TEST_EQ(parse::name_of(kv::k_format_names, kv::Format::fp4), std::string_view("fp4"));
    SEPPIA_TEST_THROWS(parse::named("kv", "bogus", kv::k_format_names), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::fail("opt", "bad", "reason"), std::invalid_argument);

    SEPPIA_TEST_EQ(parse::bytes("0"), std::size_t{0});
    SEPPIA_TEST_EQ(parse::bytes("512"), std::size_t{512});
    SEPPIA_TEST_EQ(parse::bytes("64K"), std::size_t{64} << 10);
    SEPPIA_TEST_EQ(parse::bytes("32MiB"), std::size_t{32} << 20);
    SEPPIA_TEST_EQ(parse::bytes("budget", "2.5G"), std::size_t{2684354560ULL});
    SEPPIA_TEST_EQ(parse::bytes("1T"), std::size_t{1} << 40);
    SEPPIA_TEST_EQ(parse::try_bytes("16777215tb").value(), std::size_t{16777215} << 40);
    SEPPIA_TEST_CHECK(!parse::try_bytes("16777216tb").has_value());
    SEPPIA_TEST_CHECK(!parse::try_bytes("18446744073709551616b").has_value());
    SEPPIA_TEST_CHECK(!parse::try_bytes("-1").has_value());
    SEPPIA_TEST_CHECK(!parse::try_bytes("-4gb").has_value());
    SEPPIA_TEST_CHECK(!parse::try_bytes("nan").has_value());
    SEPPIA_TEST_CHECK(!parse::try_bytes("inf").has_value());
    SEPPIA_TEST_THROWS(parse::bytes("16777216tb"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::bytes("18446744073709551616b"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::bytes("-1"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::bytes("-4gb"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::bytes("nan"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::bytes("inf"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::bytes("-1G"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::bytes("12XB"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse::bytes(""), std::invalid_argument);

    SEPPIA_TEST_EQ(parse::number<int>("k", "42", "42"), 42);
    SEPPIA_TEST_NEAR(parse::number<float>("temp", "0.75", "0.75"), 0.75f, 1e-6);
    SEPPIA_TEST_THROWS(parse::number<int>("k", "12x", "12x"), std::invalid_argument);
}

void test_os_and_env() {
    SEPPIA_TEST_CHECK(os::ram_total_bytes() > (std::size_t{1} << 28));
    SEPPIA_TEST_CHECK(os::ram_available_bytes() > 0);
    (void)os::is_tty_stdout();

    const char* key = "SEPPIA_TEST_ENV_VAR_UNIT";
    os::unset_env(key);
    SEPPIA_TEST_EQ(env::str(key), std::string());
    SEPPIA_TEST_CHECK(!env::integer(key).has_value());
    SEPPIA_TEST_EQ(env::integer_or(key, 99), 99);
    SEPPIA_TEST_NEAR(env::floating_or(key, 1.25f), 1.25f, 1e-6);
    SEPPIA_TEST_CHECK(!env::flag(key).has_value());

    os::set_env(key, "42");
    SEPPIA_TEST_EQ(env::str(key), std::string("42"));
    SEPPIA_TEST_EQ(env::integer(key).value(), 42);
    SEPPIA_TEST_EQ(env::flag(key).value(), true);

    os::set_env(key, "0.5");
    SEPPIA_TEST_NEAR(env::floating(key).value(), 0.5f, 1e-6);
    SEPPIA_TEST_CHECK(!env::integer(key).has_value());

    os::set_env(key, "false");
    SEPPIA_TEST_EQ(env::flag(key).value(), false);
    os::set_env(key, "on");
    SEPPIA_TEST_EQ(env::flag(key).value(), true);
    os::unset_env(key);

    test::TempDir tmp("seppia_os");
    const auto p = tmp.child("sample.bin");
    {
        std::ofstream out(p, std::ios::binary);
        out << "hello seppia";
    }
    const auto raw = os::read_file(p);
    SEPPIA_TEST_EQ(raw.size(), std::size_t{12});
    os::MappedFile mf(p);
    SEPPIA_TEST_EQ(mf.size(), std::size_t{12});
    SEPPIA_TEST_EQ(std::string_view(reinterpret_cast<const char*>(mf.data()), mf.size()),
                   std::string_view("hello seppia"));
    mf.advise_sequential();
    mf.advise_dontneed();
}

void test_check_and_log() {
    SEPPIA_CHECK(1 + 1 == 2, "basic arithmetic");
    SEPPIA_TEST_THROWS(SEPPIA_CHECK(false, "expected failure"), std::runtime_error);

    static_assert(draft::parse("mtp") == draft::Kind::mtp);
    static_assert(draft::parse("suffix") == draft::Kind::suffix);
    static_assert(draft::parse("hybrid") == draft::Kind::hybrid);
    static_assert(!draft::parse("ngram").has_value());
    static_assert(draft::name_of(draft::Kind::dspark) == "dspark");
    static_assert(draft::name_of(draft::Kind::mtp) == "mtp");

    DeviceSpan empty{};
    SEPPIA_TEST_CHECK(empty.rows == 0 && empty.packed_bytes() == 0);
    DeviceSpan rw{nullptr, 64, 0, 4};
    ConstDeviceSpan ro = rw;
    SEPPIA_TEST_CHECK(ro.effective_stride_bytes() == 64 && ro.packed_bytes() == 256);

    perf::State ps{};
    ps.note(nullptr, nullptr);
    ps.decode_graph.hit(true);
    SEPPIA_TEST_CHECK(ps.decode_graph.seen && !ps.decode_graph.off);

    log::init(log::Level::warn);
    log::emit("test", "suite=core_parse_math ok=1");
}

}  // namespace

int main() {
    return seppia::test::run("core_parse_math", [] {
        test_math();
        test_convert();
        test_parse();
        test_os_and_env();
        test_check_and_log();
    });
}
