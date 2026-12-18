#include "core/gguf.h"
#include "gguf_writer.h"
#include "models/inkling2/prompt.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia::text;
using namespace seppia::models::inkling2;
using Json = nlohmann::json;

constexpr std::string_view k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_qwen4_split_pattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

std::array<std::string, 256> byte_symbols() {
    std::array<std::string, 256> out;
    std::int32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        out[static_cast<std::size_t>(b)] = unicode::codepoint_to_utf8(visible ? b : next++);
    }
    return out;
}

std::string to_byte_level(std::string_view raw, const std::array<std::string, 256>& syms) {
    std::string out;
    for (const char c : raw) out += syms[static_cast<unsigned char>(c)];
    return out;
}

struct SyntheticVocab {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> token_types;
    std::vector<std::string> merges;
    std::int32_t bos_id = -1;
    std::int32_t eos_id = -1;
    std::string hf_json;
    std::string chat_template;
};

SyntheticVocab build_synthetic_vocab(std::string_view split_pattern = k_split_pattern) {
    SyntheticVocab v;
    const auto syms = byte_symbols();
    Json vocab_obj = Json::object();

    for (int b = 0; b < 256; ++b) {
        vocab_obj[syms[static_cast<std::size_t>(b)]] = b;
        v.tokens.push_back(syms[static_cast<std::size_t>(b)]);
        v.token_types.push_back(1);
    }

    const auto add_merge = [&](std::string_view left_raw, std::string_view right_raw) {
        const std::string l = to_byte_level(left_raw, syms);
        const std::string r = to_byte_level(right_raw, syms);
        const std::string merged = l + r;
        const auto id = static_cast<std::int32_t>(v.tokens.size());
        vocab_obj[merged] = id;
        v.tokens.push_back(merged);
        v.token_types.push_back(1);
        v.merges.push_back(l + " " + r);
    };

    add_merge("H", "e");
    add_merge("He", "l");
    add_merge("Hel", "l");
    add_merge("Hell", "o");
    add_merge(" ", "w");
    add_merge(" w", "o");
    add_merge(" wo", "r");
    add_merge(" wor", "l");
    add_merge(" worl", "d");
    add_merge("'", "m");
    add_merge("'", "t");
    add_merge("d", "o");
    add_merge("do", "n");
    add_merge("'", "h");
    add_merge("'h", "i");
    add_merge("1", "2");
    add_merge(" ", " ");

    Json added_arr = Json::array();
    const auto add_special = [&](std::string_view content, std::int32_t gguf_type, bool special) {
        const auto id = static_cast<std::int32_t>(v.tokens.size());
        v.tokens.push_back(std::string(content));
        v.token_types.push_back(gguf_type);
        added_arr.push_back({{"id", id},
                               {"content", std::string(content)},
                               {"single_word", false},
                               {"lstrip", false},
                               {"rstrip", false},
                               {"normalized", false},
                               {"special", special}});
        return id;
    };

    v.bos_id = add_special(k_message_system, 3, true);
    v.eos_id = add_special(k_endoftext, 3, true);
    add_special(k_message_user, 3, true);
    add_special(k_message_model, 3, true);
    add_special(k_message_tool, 3, true);
    add_special(k_content_text, 3, true);
    add_special(k_content_thinking, 3, true);
    add_special(k_content_image, 3, true);
    add_special(k_content_invoke_tool_json, 3, true);
    add_special(k_content_invoke_tool_text, 3, true);
    add_special(k_content_tool_error, 3, true);
    add_special(k_end_message, 3, true);
    add_special(k_end_sampling, 3, true);
    add_special(k_image_placeholder, 5, true);
    add_special("<|custom_user_tok|>", 4, false);
    add_special("<|custom_user_tok_long|>", 4, false);

    Json root = {
          {"normalizer", nullptr},
          {"pre_tokenizer",
             {{"type", "Sequence"},
                {"pretokenizers",
                  Json::array({{{"type", "Split"},
                                     {"pattern", {{"Regex", std::string(split_pattern)}}},
                                     {"behavior", "Isolated"},
                                     {"invert", false}},
                                  {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
          {"decoder", {{"type", "ByteLevel"}}},
          {"added_tokens", added_arr},
          {"model",
             {{"type", "BPE"},
                {"ignore_merges", true},
                {"byte_fallback", false},
                {"dropout", nullptr},
                {"vocab", vocab_obj},
                {"merges", v.merges}}},
    };
    v.hf_json = root.dump();
    v.chat_template =
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' -%}<|message_system|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'user' -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'assistant' -%}"
        "{%- if m.reasoning_content -%}<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>{%- endif -%}"
        "{%- if m.content -%}<|message_model|><|content_text|>{{ m.content }}<|end_message|>{%- endif -%}"
        "{%- endif -%}"
        "{%- endfor -%}";
    return v;
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void check_gguf_load_paths(const std::filesystem::path& dir, std::size_t expected_vocab) {
    const Tokenizer gguf_via_dir = Tokenizer::load(dir);
    SEPPIA_TEST_EQ(gguf_via_dir.vocab_size(), expected_vocab);
    bool missing_threw = false;
    try {
        (void)Tokenizer::load(dir / "does_not_exist.gguf");
    } catch (const std::runtime_error& e) {
        const std::string_view msg(e.what());
        SEPPIA_TEST_CHECK(msg.find("does not exist") != std::string_view::npos);
        SEPPIA_TEST_CHECK(msg.find("tokenizer.json") == std::string_view::npos);
        missing_threw = true;
    }
    SEPPIA_TEST_CHECK(missing_threw);
}

}  // namespace

int main() {
    return seppia::test::run("text_tokenizer", [] {
        const SyntheticVocab sv = build_synthetic_vocab();
        const Tokenizer hf_tok = Tokenizer::from_json(sv.hf_json);

        seppia::test::TempDir tmp("seppia_tok_test");
        const auto gguf_path = tmp.child("synthetic.gguf");
        {
            seppia::test::GgufWriter w;
            w.header(0, 8);
            w.kv_str("tokenizer.ggml.model", "gpt2");
            w.kv_str("tokenizer.ggml.pre", "o200k");
            w.kv_u32("tokenizer.ggml.bos_token_id", static_cast<std::uint32_t>(sv.bos_id));
            w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<std::uint32_t>(sv.eos_id));
            w.kv_str_array("tokenizer.ggml.tokens", sv.tokens);
            w.kv_i32_array("tokenizer.ggml.token_type", sv.token_types);
            w.kv_str_array("tokenizer.ggml.merges", sv.merges);
            w.kv_str("tokenizer.chat_template", sv.chat_template);
            w.pad_to(32);
            w.write_to(gguf_path);
        }

        const seppia::gguf::File gfile(gguf_path);
        const Tokenizer gguf_tok = Tokenizer::from_gguf(gfile);
        const Tokenizer gguf_via_load = Tokenizer::load(gguf_path);
        check_gguf_load_paths(tmp.path(), gguf_tok.vocab_size());

        SEPPIA_TEST_EQ(gguf_tok.vocab_size(), hf_tok.vocab_size());
        SEPPIA_TEST_EQ(gguf_tok.added_tokens().size(), hf_tok.added_tokens().size());
        SEPPIA_TEST_CHECK(gguf_tok.bos_token_id().has_value());
        SEPPIA_TEST_EQ(*gguf_tok.bos_token_id(), sv.bos_id);
        SEPPIA_TEST_CHECK(gguf_tok.eos_token_id().has_value());
        SEPPIA_TEST_EQ(*gguf_tok.eos_token_id(), sv.eos_id);
        SEPPIA_TEST_EQ(gguf_tok.pre_tokenizer(), std::string_view("o200k"));

        const auto custom_id = gguf_tok.token_id("<|custom_user_tok|>");
        const auto custom_long_id = gguf_tok.token_id("<|custom_user_tok_long|>");
        const auto unused_id = gguf_tok.token_id(k_image_placeholder);
        SEPPIA_TEST_CHECK(custom_id.has_value() && custom_long_id.has_value() && unused_id.has_value());
        SEPPIA_TEST_CHECK(gguf_tok.is_added(*custom_id) && !gguf_tok.is_special(*custom_id));
        SEPPIA_TEST_CHECK(gguf_tok.is_added(*unused_id) && gguf_tok.is_special(*unused_id));

        const std::vector<std::string> samples = {
              "",
              "Hello world",
              "  Hello world! I'm 123456789.",
              "café 中文 😀👍🏽",
              "<|message_user|><|content_text|>Hello world<|end_message|><|endoftext|>",
              "<|custom_user_tok_long|><|custom_user_tok|>Hello",
              "a<|unused_200054|>b",
        };

        for (const std::string& s : samples) {
            const auto hf_sp = hf_tok.encode(s, true);
            const auto gg_sp = gguf_tok.encode(s, true);
            const auto ld_sp = gguf_via_load.encode(s, true);
            SEPPIA_TEST_CHECK(hf_sp == gg_sp);
            SEPPIA_TEST_CHECK(hf_sp == ld_sp);
            SEPPIA_TEST_EQ(gguf_tok.decode(gg_sp), s);
            SEPPIA_TEST_EQ(gguf_tok.decode_lossy(gg_sp), s);

            const auto hf_pl = hf_tok.encode(s, false);
            const auto gg_pl = gguf_tok.encode(s, false);
            SEPPIA_TEST_CHECK(hf_pl == gg_pl);
            SEPPIA_TEST_EQ(gguf_tok.decode(gg_pl), s);
        }

        const auto merged_hello = gguf_tok.encode("Hello world", false);
        SEPPIA_TEST_EQ(merged_hello.size(), std::size_t{2});

        const auto lm_ids = gguf_tok.encode("<|custom_user_tok_long|>", true);
        SEPPIA_TEST_EQ(lm_ids.size(), std::size_t{1});
        SEPPIA_TEST_EQ(lm_ids[0], *custom_long_id);

        std::vector<int32_t> b_ids;
        std::vector<TokenBoundary> boundaries;
        const std::string b_text = "Hello<|end_message|> world<|endoftext|>";
        gguf_tok.encode_special(b_text, b_ids, &boundaries, 10);
        SEPPIA_TEST_EQ(boundaries.size(), std::size_t{2});
        SEPPIA_TEST_EQ(boundaries[0].byte, std::size_t{10 + 5 + k_end_message.size()});
        SEPPIA_TEST_EQ(boundaries[1].byte, std::size_t{10 + b_text.size()});
        SEPPIA_TEST_EQ(boundaries[1].tokens, b_ids.size());

        SEPPIA_TEST_CHECK(gguf_tok.token_bytes(-1).empty());
        SEPPIA_TEST_CHECK(gguf_tok.token_bytes(1 << 20).empty());
        SEPPIA_TEST_CHECK(gguf_tok.token_bytes_view(-1).empty());
        SEPPIA_TEST_CHECK(!gguf_tok.token_id("<|missing|>").has_value());

        const ChatFormat gguf_fmt = ChatFormat::from_gguf(gfile, chat_dialect());
        const ChatFormat load_fmt = ChatFormat::load(gguf_path, chat_dialect());
        const nlohmann::ordered_json msgs = {
              {{"role", "developer"}, {"content", "Be concise."}},
              {{"role", "user"}, {"content", "Hello world"}},
              {{"role", "assistant"}, {"reasoning", "think"}, {"content", "Hi"}},
              {{"role", "user"}, {"content", "Again"}},
        };
        ChatOptions opts;
        opts.enable_thinking = false;
        const RenderedPrompt p1 = gguf_fmt.render(msgs, nullptr, opts);
        const RenderedPrompt p2 = load_fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_EQ(p1.text, p2.text);
        SEPPIA_TEST_CHECK(p1.ids == p2.ids);
        SEPPIA_TEST_CHECK(p1.prefill_ids == gguf_fmt.no_thinking_prefill());
        SEPPIA_TEST_CHECK(p1.text.find("<|message_system|><|content_text|>Be concise.<|end_message|>") != std::string::npos);
        SEPPIA_TEST_CHECK(p1.text.find("<|message_model|><|content_thinking|>think<|end_message|>") != std::string::npos);
        SEPPIA_TEST_CHECK(p1.text.ends_with("<|message_model|><|content_text|>"));

        const RenderedPrompt p_warm = gguf_fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_EQ(p_warm.text, p1.text);
        SEPPIA_TEST_CHECK(p_warm.ids == p1.ids);

        const auto bad_gguf = tmp.child("bad.gguf");
        {
            seppia::test::GgufWriter w;
            w.header(0, 1);
            w.kv_str("tokenizer.ggml.model", "gpt2");
            w.pad_to(32);
            w.write_to(bad_gguf);
        }
        const seppia::gguf::File bad_file(bad_gguf);
        SEPPIA_TEST_THROWS(Tokenizer::from_gguf(bad_file), std::invalid_argument);
        SEPPIA_TEST_THROWS(ChatFormat::from_gguf(bad_file, chat_dialect()), std::invalid_argument);

        const SyntheticVocab q4_sv = build_synthetic_vocab(k_qwen4_split_pattern);
        const Tokenizer q4_json_tok = Tokenizer::from_json(q4_sv.hf_json);
        const auto q4_gguf_path = tmp.child("qwen4_tok.gguf");
        {
            seppia::test::GgufWriter w;
            w.header(0, 5);
            w.kv_str("tokenizer.ggml.model", "gpt2");
            w.kv_str("tokenizer.ggml.pre", "qwen35");
            w.kv_str_array("tokenizer.ggml.tokens", q4_sv.tokens);
            w.kv_i32_array("tokenizer.ggml.token_type", q4_sv.token_types);
            w.kv_str_array("tokenizer.ggml.merges", q4_sv.merges);
            w.pad_to(32);
            w.write_to(q4_gguf_path);
        }
        const seppia::gguf::File q4_gfile(q4_gguf_path);
        const Tokenizer q4_gguf_tok = Tokenizer::from_gguf(q4_gfile);
        SEPPIA_TEST_EQ(q4_gguf_tok.pre_tokenizer(), std::string_view("qwen35"));
        SEPPIA_TEST_CHECK(hf_tok.split_rule() == Tokenizer::SplitRule::gpt4_o200k);
        SEPPIA_TEST_CHECK(gguf_tok.split_rule() == Tokenizer::SplitRule::gpt4_o200k);
        SEPPIA_TEST_CHECK(q4_json_tok.split_rule() == Tokenizer::SplitRule::qwen2);
        SEPPIA_TEST_CHECK(q4_gguf_tok.split_rule() == Tokenizer::SplitRule::qwen2);

        SEPPIA_TEST_EQ(hf_tok.encode("123", false).size(), std::size_t{2});
        SEPPIA_TEST_EQ(q4_json_tok.encode("123", false).size(), std::size_t{3});
        SEPPIA_TEST_EQ(q4_json_tok.encode("don't", false).size(), std::size_t{2});
        SEPPIA_TEST_EQ(q4_json_tok.encode("'hi", false).size(), std::size_t{1});

        for (const std::string_view s : {"don't I'm 12345 'hi Hello world!\n  ", "caf\xc3\xa9 9876"}) {
            const auto a = q4_json_tok.encode(s, false);
            const auto b = q4_gguf_tok.encode(s, false);
            SEPPIA_TEST_CHECK(a == b);
            SEPPIA_TEST_EQ(q4_json_tok.decode(a), std::string(s));
        }

        {
            const seppia::test::TempDir tt_dir("seppia_tiktoken_test");
            auto b64 = [](std::string_view in) {
                static constexpr char k_tab[] =
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                std::string out;
                for (std::size_t i = 0; i < in.size(); i += 3) {
                    const uint32_t v0 = static_cast<unsigned char>(in[i]);
                    const uint32_t v1 = i + 1 < in.size() ? static_cast<unsigned char>(in[i + 1]) : 0u;
                    const uint32_t v2 = i + 2 < in.size() ? static_cast<unsigned char>(in[i + 2]) : 0u;
                    const uint32_t w = (v0 << 16) | (v1 << 8) | v2;
                    out.push_back(k_tab[(w >> 18) & 63u]);
                    out.push_back(k_tab[(w >> 12) & 63u]);
                    out.push_back(i + 1 < in.size() ? k_tab[(w >> 6) & 63u] : '=');
                    out.push_back(i + 2 < in.size() ? k_tab[w & 63u] : '=');
                }
                return out;
            };
            std::string model_txt;
            for (int b = 0; b < 256; ++b) {
                const char ch = static_cast<char>(b);
                model_txt += b64(std::string_view(&ch, 1)) + " " + std::to_string(b) + "\n";
            }
            const std::array<std::string_view, 7> merges_b{"He", "ll", "lo", "Hel", "Hello", " wor", " world"};
            for (std::size_t i = 0; i < merges_b.size(); ++i) {
                model_txt += b64(merges_b[i]) + " " + std::to_string(256 + i) + "\n";
            }
            {
                std::ofstream out(tt_dir.child("tiktoken.model"), std::ios::binary);
                out.write(model_txt.data(), static_cast<std::streamsize>(model_txt.size()));
            }
            const std::string cfg_txt =
                "{\"tokenizer_class\":\"Qwen4Tokenizer\","
                "\"eos_token\":\"<|im_end|>\","
                "\"added_tokens_decoder\":{"
                "\"263\":{\"content\":\"<|endoftext|>\",\"special\":true},"
                "\"264\":{\"content\":\"<|im_start|>\",\"special\":true},"
                "\"265\":{\"content\":\"<|im_end|>\",\"special\":true},"
                "\"266\":{\"content\":\"<think>\",\"special\":true},"
                "\"267\":{\"content\":\"</think>\",\"special\":true}}}";
            {
                std::ofstream out(tt_dir.child("tokenizer_config.json"), std::ios::binary);
                out.write(cfg_txt.data(), static_cast<std::streamsize>(cfg_txt.size()));
            }

            const Tokenizer tt = Tokenizer::load(tt_dir.path());
            SEPPIA_TEST_CHECK(tt.split_rule() == Tokenizer::SplitRule::qwen2);
            SEPPIA_TEST_EQ(*tt.eos_token_id(), 265);
            const auto enc_hw = tt.encode("Hello world", false);
            SEPPIA_TEST_EQ(enc_hw.size(), std::size_t{2});
            SEPPIA_TEST_EQ(enc_hw[0], 260);
            SEPPIA_TEST_EQ(enc_hw[1], 262);
            const std::string sp_sample = "<|im_start|>user\nHello world! caf\xc3\xa9<|im_end|>";
            const auto enc_sp = tt.encode(sp_sample, true);
            SEPPIA_TEST_EQ(enc_sp.front(), 264);
            SEPPIA_TEST_EQ(enc_sp.back(), 265);
            SEPPIA_TEST_EQ(tt.decode(enc_sp), sp_sample);

            ChatDialect fb_dialect = chat_dialect();
            fb_dialect.require_template = true;
            fb_dialect.probe_token = "<|im_start|>";
            fb_dialect.probe_token_alt = "<|im_end|>";
            fb_dialect.framing = ChatFraming::inline_tags;
            fb_dialect.turn_open = "<|im_start|>";
            fb_dialect.turn_close = "<|im_end|>";
            fb_dialect.think_open = "<think>";
            fb_dialect.think_close = "</think>";
            fb_dialect.required_stops = {"<|im_end|>"};
            fb_dialect.optional_stops = {"<|endoftext|>"};
            fb_dialect.fallback_template =
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                "<|im_start|>assistant\n<think>";
            const ChatFormat q4_fmt = ChatFormat::load(tt_dir.path(), fb_dialect);
            const nlohmann::ordered_json q4_msgs = {{{"role", "user"}, {"content", "Hello world"}}};
            const RenderedPrompt rp = q4_fmt.render(q4_msgs, nullptr, ChatOptions{});
            SEPPIA_TEST_CHECK(rp.text.find("<|im_start|>user\nHello world<|im_end|>\n") != std::string::npos);
            SEPPIA_TEST_CHECK(rp.text.ends_with("<|im_start|>assistant\n<think>"));

            const Tokenizer tt_null =
                Tokenizer::from_tiktoken(model_txt, "{\"pretokenize_regex\":null}");
            SEPPIA_TEST_CHECK(tt_null.split_rule() == Tokenizer::SplitRule::qwen2);
            SEPPIA_TEST_THROWS(Tokenizer::from_tiktoken("QQ== 9999999999999\n"),
                               std::invalid_argument);
            SEPPIA_TEST_THROWS(Tokenizer::from_tiktoken("A 0\n"), std::invalid_argument);
            SEPPIA_TEST_THROWS(Tokenizer::from_tiktoken(model_txt + b64("He") + " 999\n"),
                               std::invalid_argument);
        }
        {
            Json nfc_root = Json::parse(q4_sv.hf_json);
            nfc_root["normalizer"] = {{"type", "NFC"}};
            nfc_root["model"]["ignore_merges"] = false;
            const Tokenizer nfc_tok = Tokenizer::from_json(nfc_root.dump());
            const std::string nfd_cafe = "cafe\xcc\x81";
            const std::string nfc_cafe = "caf\xc3\xa9";
            SEPPIA_TEST_EQ(nfc_tok.encode(nfd_cafe, false), nfc_tok.encode(nfc_cafe, false));
            SEPPIA_TEST_EQ(nfc_tok.decode(nfc_tok.encode(nfd_cafe, false)), nfc_cafe);

            Json bad_norm = nfc_root;
            bad_norm["normalizer"] = {{"type", "NFD"}};
            SEPPIA_TEST_THROWS(Tokenizer::from_json(bad_norm.dump()), std::invalid_argument);
        }
    });
}
