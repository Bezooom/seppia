#include "seppia/weights_policy.h"
#include "test_support.h"

#include <limits>
#include <stdexcept>
#include <string>

int main() {
    return seppia::test::run("weights_policy", [] {
    using namespace seppia;
    using namespace seppia::weights;

    {
        const LayerOverrides empty = parse_overrides("   ");
        const Policy p = resolve(DenseFormat::int8, false, empty);
        for (int i = 0; i < ModelConfig::inkling2_mini().num_layers; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == DenseFormat::int8);
            SEPPIA_TEST_CHECK(p.wo[i] == DenseFormat::int8);
            SEPPIA_TEST_CHECK(p.w13_expert[i] == ExpertFormat::nvfp4);
            SEPPIA_TEST_CHECK(p.w2_expert[i] == ExpertFormat::nvfp4);
        }
        SEPPIA_TEST_CHECK(p.head == DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.embed == DenseFormat::bf16);
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(summarize(p) == "int8");
    }

    {
        const LayerOverrides ov =
            parse_overrides("L0-5:bf16,L6-17:int8,head:bf16,embed:int8,wproj0-5:fp8,wo0-5:int4");
        const Policy p = resolve(DenseFormat::q4_k, true, ov);
        for (int i = 0; i <= 5; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == DenseFormat::fp8);
            SEPPIA_TEST_CHECK(p.wo[i] == DenseFormat::int4);
        }
        for (int i = 6; i <= 17; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == DenseFormat::int8);
            SEPPIA_TEST_CHECK(p.wo[i] == DenseFormat::int8);
        }
        for (int i = 18; i < ModelConfig::inkling2_mini().num_layers; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == DenseFormat::q4_k);
            SEPPIA_TEST_CHECK(p.wo[i] == DenseFormat::q4_k);
        }
        SEPPIA_TEST_CHECK(p.head == DenseFormat::bf16);
        SEPPIA_TEST_CHECK(p.embed == DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.is_embed_host);

        const std::string s = summarize(p);
        SEPPIA_TEST_CHECK(s.find("wproj0-5:fp8") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("wo0-5:int4") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("head:bf16") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("embed:int8") != std::string::npos);
    }

    {
        const LayerOverrides ov = parse_overrides("all:int4,L3:fp8");
        const Policy p = resolve(DenseFormat::bf16, false, ov);
        SEPPIA_TEST_CHECK(p.wproj[3] == DenseFormat::fp8);
        SEPPIA_TEST_CHECK(p.wo[3] == DenseFormat::fp8);
        SEPPIA_TEST_CHECK(p.wproj[0] == DenseFormat::int4);
        SEPPIA_TEST_CHECK(p.head == DenseFormat::int4);
        SEPPIA_TEST_CHECK(p.embed == DenseFormat::bf16);
    }

    {
        LayerOverrides ov = parse_overrides("L0-5:bf16,L6-17:int8");
        const Policy host_off = resolve(DenseFormat::fp8, false, ov);
        const Policy host_on = resolve(DenseFormat::fp8, true, ov);
        SEPPIA_TEST_CHECK(hash(host_off) == hash(host_on));

        Policy diff_wo = host_off;
        diff_wo.wo[0] = DenseFormat::int4;
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_wo));

        Policy diff_expert = host_off;
        diff_expert.w2_expert[12] = ExpertFormat::q6_k;
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_expert));

        Policy diff_dir = host_off;
        diff_dir.quant_override_dir = "/tmp/gptq_int4";
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_dir));
    }

    SEPPIA_TEST_THROWS((void)parse_overrides("L0-24:bf16");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L5-2:bf16");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:bogus");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("foo:bf16");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:bf16,");, std::invalid_argument);

    {
        ModelConfig llama32{};
        llama32.num_layers = 32;
        const LayerOverrides ov = parse_overrides("L0-3:bf16,L28-31:fp8", llama32);
        const Policy p = resolve(DenseFormat::int8, false, ov, llama32);
        SEPPIA_TEST_EQ(p.num_layers(), 32);
        SEPPIA_TEST_CHECK(p.wproj[0] == DenseFormat::bf16);
        SEPPIA_TEST_CHECK(p.wproj[15] == DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.wproj[31] == DenseFormat::fp8);
        SEPPIA_TEST_THROWS((void)parse_overrides("L32:bf16", llama32);, std::invalid_argument);
    }

    {
        static_assert(storage_bytes(Storage::nvfp4_ggml, 64, 1) == 36);
        static_assert(storage_bytes(Storage::q4_k, 2304, 2304) == 9ULL * 144 * 2304);
        static_assert(!storage_bytes(Storage::q4_k, ModelConfig::inkling2_mini().inter_size, 128 * 2304).has_value());
        static_assert(storage_bytes(Storage::q4_k, 256, 0) == 0);
        static_assert(!storage_bytes(Storage::f32, std::numeric_limits<std::size_t>::max() / 2, 2).has_value());
        static_assert(!storage_bytes(static_cast<Storage>(255), 64, 1).has_value());
        static_assert(storage_bytes(Storage::q5_0, ModelConfig::inkling2_mini().inter_size, 1).has_value());
        static_assert(storage_bytes(Storage::q8_0, ModelConfig::inkling2_mini().inter_size, 1).has_value());

        SEPPIA_TEST_EQ(storage_bytes(Storage::i16, 128, 4).value(), std::size_t{1024});
        SEPPIA_TEST_CHECK(parse_dense("exl3") == DenseFormat::exl3);
        SEPPIA_TEST_CHECK(parse_expert("exl3") == ExpertFormat::exl3);
        SEPPIA_TEST_CHECK(parse_exl3_dense("native") == Exl3DenseMode::native);
        SEPPIA_TEST_CHECK(parse_exl3_dense("q8_0") == Exl3DenseMode::q8_0);
        SEPPIA_TEST_CHECK(!parse_exl3_dense("q8q6").has_value());
        SEPPIA_TEST_CHECK(!parse_exl3_dense("q8_hc6").has_value());
        SEPPIA_TEST_EQ(name_of(Exl3DenseMode::native), std::string_view("native"));
        SEPPIA_TEST_EQ(name_of(Exl3DenseMode::q8_0), std::string_view("q8_0"));
    }

    });
}
