#include "core/log.h"
#include "models/common/registry.h"
#include "inkling2_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "text/chat.h"
#include "gguf_writer.h"
#include "test_support.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;

void write_synthetic_gguf(const std::filesystem::path& path, std::string_view arch) {
    test::GgufWriter w;
    w.header(0, 7);
    const std::string pfx = std::string(arch) + ".";
    w.kv_str("general.architecture", arch);
    w.kv_u32(pfx + "block_count", 28u);
    w.kv_u32(pfx + "embedding_length", 2048u);
    w.kv_u32(pfx + "attention.head_count", 16u);
    w.kv_u32(pfx + "attention.head_count_kv", 8u);
    w.kv_u32(pfx + "feed_forward_length", 6144u);
    w.kv_f32(pfx + "rope.freq_base", 1000000.0f);
    w.pad_to(32);
    w.write_to(path);
}

void test_classify_arch() {
    SEPPIA_TEST_EQ(models::classify_arch("inkling2"), models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(models::classify_arch("inkling2_loop"), models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(models::classify_arch("Inkling2ForConditionalGeneration"),
                   models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(models::classify_arch("qwen3"), models::ArchFamily::qwen3);
    SEPPIA_TEST_EQ(models::classify_arch("Qwen3MoeForCausalLM"), models::ArchFamily::qwen3);
    SEPPIA_TEST_EQ(models::classify_arch("llama"), models::ArchFamily::llama);
    SEPPIA_TEST_EQ(models::classify_arch("gemma3"), models::ArchFamily::gemma);
    SEPPIA_TEST_EQ(models::classify_arch("deepseek_v3"), models::ArchFamily::deepseek);
    SEPPIA_TEST_EQ(models::classify_arch("unknown_arch"), models::ArchFamily::unknown);
}

void test_detect_config_json() {
    test::TempDir tmp("seppia_test_registry_json");

    test::write_text_file(
        tmp.child("config.json"),
        R"({"model_type":"inkling2","hidden_size":2304,"num_hidden_layers":24,"vision_config":{"hidden_size":1024}})");
    const models::DetectedModel ink = models::detect_model(tmp.path());
    SEPPIA_TEST_EQ(ink.family, models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(ink.config.hidden, 2304);
    SEPPIA_TEST_EQ(ink.config.num_layers, 24);
    SEPPIA_TEST_EQ(ink.config.num_visits, 48);
    SEPPIA_TEST_CHECK(ink.config.has_vision);

    test::write_text_file(
        tmp.child("config.json"),
        R"({"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"hidden_size":2560,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"intermediate_size":9728,"vocab_size":151936,"rope_theta":1000000.0,"rms_norm_eps":1e-6})");
    const models::DetectedModel q3 = models::detect_model(tmp.path());
    SEPPIA_TEST_EQ(q3.family, models::ArchFamily::qwen3);
    SEPPIA_TEST_EQ(q3.config.hidden, 2560);
    SEPPIA_TEST_EQ(q3.config.num_layers, 36);
    SEPPIA_TEST_EQ(q3.config.q_heads, 32);
    SEPPIA_TEST_EQ(q3.config.kv_heads, 8);
    SEPPIA_TEST_EQ(q3.config.head_dim, 128);
    SEPPIA_TEST_EQ(q3.config.inter_size, 9728);
    SEPPIA_TEST_EQ(q3.config.vocab_size, 151936);
    SEPPIA_TEST_EQ(q3.config.rope_kind, RopeKind::neox);

    bool threw = false;
    try {
        models::RuntimeConfig rc{};
        rc.model_path = tmp.path();
        (void)models::open_model(rc, edit::Plan{});
    } catch (const std::runtime_error& e) {
        SEPPIA_TEST_CHECK(std::string_view(e.what()).find("qwen3") != std::string_view::npos);
        threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
}

void test_detect_gguf() {
    test::TempDir tmp("seppia_test_registry_gguf");

    const auto qwen_path = tmp.child("qwen3_test.gguf");
    write_synthetic_gguf(qwen_path, "qwen3");
    const models::DetectedModel q3 = models::detect_model(qwen_path);
    SEPPIA_TEST_EQ(q3.family, models::ArchFamily::qwen3);
    SEPPIA_TEST_EQ(q3.arch_name, std::string("qwen3"));
    SEPPIA_TEST_EQ(q3.config.num_layers, 28);
    SEPPIA_TEST_EQ(q3.config.hidden, 2048);
    SEPPIA_TEST_EQ(q3.config.q_heads, 16);
    SEPPIA_TEST_EQ(q3.config.kv_heads, 8);
    SEPPIA_TEST_EQ(q3.config.head_dim, 128);
    SEPPIA_TEST_EQ(q3.config.inter_size, 6144);

    const auto ink_path = tmp.child("inkling_test.gguf");
    write_synthetic_gguf(ink_path, "inkling2_loop");
    const models::DetectedModel ink = models::detect_model(ink_path);
    SEPPIA_TEST_EQ(ink.family, models::ArchFamily::inkling2);
    SEPPIA_TEST_EQ(ink.config.num_visits, 48);
}

void test_log_ring_buffer() {
    log::clear_recent();
    for (int i = 0; i < 250; ++i) {
        log::info("ring_msg_" + std::to_string(i));
    }
    const auto entries = log::recent(200);
    SEPPIA_TEST_EQ(entries.size(), std::size_t{200});
    SEPPIA_TEST_EQ(entries.front().message, std::string("ring_msg_50"));
    SEPPIA_TEST_EQ(entries.back().message, std::string("ring_msg_249"));
    SEPPIA_TEST_CHECK(!entries.back().time.empty());
    SEPPIA_TEST_EQ(entries.back().level, std::string("info"));

    const auto tail5 = log::recent(5);
    SEPPIA_TEST_EQ(tail5.size(), std::size_t{5});
    SEPPIA_TEST_EQ(tail5.front().message, std::string("ring_msg_245"));
}


void test_family_table_and_chat_format() {
    const auto fams = models::families();
    SEPPIA_TEST_CHECK(fams.size() >= std::size_t{6});

    const models::Family* ink = models::find_family(models::ArchFamily::inkling2);
    const models::Family* q4 = models::find_family(models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(ink != nullptr && ink->default_config != nullptr && ink->chat_dialect != nullptr);
    SEPPIA_TEST_CHECK(q4 != nullptr && q4->default_config != nullptr && q4->chat_dialect != nullptr);
    SEPPIA_TEST_EQ(models::probe_family("Inkling2ForConditionalGeneration"), ink);
    SEPPIA_TEST_EQ(models::probe_family("Qwen4MoeForConditionalGeneration"), q4);
    SEPPIA_TEST_CHECK(models::probe_family("does_not_exist") == nullptr);
    SEPPIA_TEST_EQ(ink->chat_dialect().name, std::string_view("inkling2"));
    SEPPIA_TEST_EQ(q4->chat_dialect().name, std::string_view("chatml"));

    test::TempDir tmp("seppia_test_registry_chat");

    const auto ink_dir = tmp.child("ink");
    test::write_text_file(ink_dir / "config.json", R"({"model_type":"inkling2"})");
    test::write_text_file(ink_dir / "tokenizer.json",
                          test::make_byte_tokenizer_json(test::k_inkling2_specials));
    test::write_text_file(ink_dir / "chat_template.jinja", "{{ messages[0].content }}");
    const text::ChatFormat ink_fmt = models::load_chat_format(ink_dir);
    SEPPIA_TEST_EQ(ink_fmt.dialect().name, std::string_view("inkling2"));

    const auto q4_dir = tmp.child("q4");
    test::write_text_file(q4_dir / "config.json", R"({"model_type":"qwen4_moe"})");
    test::write_text_file(q4_dir / "tokenizer.json",
                          test::make_byte_tokenizer_json(test::k_qwen4_specials));
    test::write_text_file(q4_dir / "chat_template.jinja", test::k_qwen4_chat_template);
    const text::ChatFormat q4_fmt = models::load_chat_format(q4_dir);
    SEPPIA_TEST_EQ(q4_fmt.dialect().name, std::string_view("chatml"));
}

}

int main() {
    return seppia::test::run("models_registry", [] {
        test_classify_arch();
        test_detect_config_json();
        test_detect_gguf();
        test_family_table_and_chat_format();
        test_log_ring_buffer();
    });
}
