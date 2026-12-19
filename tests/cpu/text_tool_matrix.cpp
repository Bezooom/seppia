#include "inkling2_chat_fixture.h"
#include "models/deepseek/prompt.h"
#include "models/nemochonk/prompt.h"
#include "models/qwen35/prompt.h"
#include "models/qwen4/prompt.h"
#include "nemochonk_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "test_chat_format.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::text;
using OJson = nlohmann::ordered_json;
using Json = nlohmann::json;

struct TokenPart {
    bool is_special = false;
    std::string bytes;
};

struct ChunkedEncoding {
    ChatFormat fmt;
    std::vector<int32_t> ids;
};

std::string byte_level_encode(std::string_view raw) {
    static const std::array<std::string, 256> k_table = [] {
        std::array<std::string, 256> t{};
        std::int32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const bool visible =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            t[static_cast<std::size_t>(b)] = unicode::codepoint_to_utf8(visible ? b : next_cp++);
        }
        return t;
    }();
    std::string out;
    out.reserve(raw.size() * 2);
    for (const char c : raw) out += k_table[static_cast<unsigned char>(c)];
    return out;
}

ChunkedEncoding make_chunked_encoding(std::span<const std::string_view> specials,
                                      std::string_view chat_template,
                                      const ChatDialect& dialect,
                                      const std::vector<TokenPart>& parts) {
    Json vocab = Json::object();
    std::unordered_map<std::string, int32_t> piece_to_id;
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible =
            (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::string sym = unicode::codepoint_to_utf8(visible ? b : next_cp++);
        vocab[sym] = b;
        piece_to_id[sym] = b;
    }

    Json added = Json::array();
    std::unordered_map<std::string, int32_t> special_to_id;
    int32_t next_id = 256;
    for (const std::string_view tok : specials) {
        special_to_id[std::string(tok)] = next_id;
        added.push_back(Json{{"id", next_id++},
                             {"content", std::string(tok)},
                             {"single_word", false},
                             {"lstrip", false},
                             {"rstrip", false},
                             {"normalized", false},
                             {"special", true}});
    }

    std::vector<int32_t> ids;
    ids.reserve(parts.size());
    for (const TokenPart& part : parts) {
        if (part.is_special) {
            const auto it = special_to_id.find(part.bytes);
            SEPPIA_TEST_CHECK(it != special_to_id.end());
            ids.push_back(it->second);
            continue;
        }
        if (part.bytes.empty()) continue;
        const std::string sym = byte_level_encode(part.bytes);
        auto [it, inserted] = piece_to_id.emplace(sym, next_id);
        if (inserted) {
            vocab[sym] = next_id;
            ++next_id;
        }
        ids.push_back(it->second);
    }

    const Json root = {
        {"version", "1.0"},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({
               {{"type", "Split"},
                {"pattern", {{"Regex", std::string(test::k_test_split_regex)}}},
                {"behavior", "Isolated"},
                {"invert", false}},
               {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
           })}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", added},
        {"model",
         {{"type", "BPE"},
          {"ignore_merges", true},
          {"byte_fallback", false},
          {"dropout", nullptr},
          {"vocab", vocab},
          {"merges", Json::array()}}},
    };

    return ChunkedEncoding{
        ChatFormat::from_parts(Tokenizer::from_json(root.dump()), std::string(chat_template), dialect),
        std::move(ids),
    };
}

enum class ChunkRegime { whole, fixed_1, fixed_2, fixed_3, fixed_7, seeded_random };

std::vector<TokenPart> split_parts(const std::vector<TokenPart>& base, ChunkRegime regime,
                                   uint32_t seed = 1337u) {
    if (regime == ChunkRegime::whole) return base;
    std::mt19937 rng(seed);
    std::vector<TokenPart> out;
    for (const TokenPart& part : base) {
        if (part.is_special) {
            out.push_back(part);
            continue;
        }
        std::size_t off = 0;
        while (off < part.bytes.size()) {
            std::size_t step = 1;
            if (regime == ChunkRegime::fixed_1) step = 1;
            else if (regime == ChunkRegime::fixed_2) step = 2;
            else if (regime == ChunkRegime::fixed_3) step = 3;
            else if (regime == ChunkRegime::fixed_7) step = 7;
            else step = 1u + static_cast<std::size_t>(rng() % 9u);
            const std::size_t take = std::min(step, part.bytes.size() - off);
            out.push_back(TokenPart{false, part.bytes.substr(off, take)});
            off += take;
        }
    }
    return out;
}

struct ParsedPair {
    Completion accumulated;
    Completion from_stream_deltas;
    std::vector<Delta> raw_deltas;
};

ParsedPair parse_both_modes(const ChatFormat& fmt, std::span<const int32_t> ids,
                            std::span<const int32_t> prefill_ids = {},
                            StreamOptions base_opts = {}) {
    int acc_counter = 0;
    StreamOptions acc_opts = base_opts;
    acc_opts.accumulate = true;
    acc_opts.id_factory = [&acc_counter] { return "call_" + std::to_string(acc_counter++); };
    StreamParser p_acc = fmt.parser(prefill_ids, std::move(acc_opts));
    std::vector<Delta> acc_deltas;
    for (const int32_t id : ids) {
        if (p_acc.finished()) break;
        p_acc.feed(id, acc_deltas);
    }
    p_acc.finish(acc_deltas);

    int str_counter = 0;
    StreamOptions str_opts = std::move(base_opts);
    str_opts.accumulate = false;
    str_opts.id_factory = [&str_counter] { return "call_" + std::to_string(str_counter++); };
    StreamParser p_str = fmt.parser(prefill_ids, std::move(str_opts));
    std::vector<Delta> str_deltas;
    for (const int32_t id : ids) {
        if (p_str.finished()) break;
        p_str.feed(id, str_deltas);
    }
    p_str.finish(str_deltas);

    Completion reconstructed;
    for (const Delta& d : merge_deltas(str_deltas)) {
        reconstructed.reasoning_content += d.reasoning_content;
        reconstructed.content += d.content;
        if (d.tool_call.has_value()) {
            const ToolCallDelta& tc = *d.tool_call;
            if (tc.id.has_value()) {
                SEPPIA_TEST_EQ(tc.index, static_cast<int>(reconstructed.tool_calls.size()));
                reconstructed.tool_calls.push_back(
                    ToolCall{*tc.id, tc.name.value_or(""), tc.arguments});
            } else {
                SEPPIA_TEST_CHECK(tc.index >= 0 &&
                                  static_cast<std::size_t>(tc.index) < reconstructed.tool_calls.size());
                reconstructed.tool_calls[static_cast<std::size_t>(tc.index)].arguments += tc.arguments;
            }
        }
    }
    reconstructed.finish_reason = p_str.finish_reason();
    reconstructed.stop_sequence = p_str.stop_sequence();
    reconstructed.reasoning_tokens = p_str.reasoning_tokens();

    const Completion acc_res = p_acc.result();
    SEPPIA_TEST_EQ(acc_res.reasoning_content, reconstructed.reasoning_content);
    SEPPIA_TEST_EQ(acc_res.content, reconstructed.content);
    SEPPIA_TEST_CHECK(acc_res.tool_calls == reconstructed.tool_calls);
    SEPPIA_TEST_CHECK(acc_res.finish_reason == reconstructed.finish_reason);
    return ParsedPair{acc_res, reconstructed, std::move(str_deltas)};
}

constexpr std::array<std::string_view, 8> k_qwen35_specials = {
    models::qwen35::k_endoftext,  models::qwen35::k_im_start,    models::qwen35::k_im_end,
    models::qwen35::k_think_open, models::qwen35::k_think_close, models::qwen35::k_tool_open,
    models::qwen35::k_tool_close, models::qwen35::k_image_pad,
};

constexpr std::array<std::string_view, 9> k_deepseek_specials = {
    models::deepseek::k_bos_token,       models::deepseek::k_eos_token,
    models::deepseek::k_user_token,      models::deepseek::k_assistant_token,
    models::deepseek::k_think_open,      models::deepseek::k_think_close,
    models::deepseek::k_dsml_calls_open, models::deepseek::k_dsml_calls_close,
    models::deepseek::k_image_placeholder,
};

ChatFormat make_qwen35_format() {
    const ChatDialect& dial = models::qwen35::chat_dialect();
    return test::make_chat_format(k_qwen35_specials, dial.fallback_template, dial);
}

ChatFormat make_deepseek_format() {
    const ChatDialect& dial = models::deepseek::chat_dialect();
    return test::make_chat_format(k_deepseek_specials, dial.fallback_template, dial);
}

void test_nemochonk_embedded_tags_and_escapes_matrix() {
    const ChatDialect& dial = models::nemochonk::chat_dialect();
    const std::string expected_content =
        "x = '[THINK] [TOOL_CALLS] [/THINK] [ARGS] [CALL_ID] [INST] </tool_call>'\n"
        "q = \"escaped \\\"[THINK]\\\" and trail \\\\\" + \"\\\"[TOOL_CALLS]\\\"\"\n"
        "u = \"quote \\u0022\" + \"é中😀\"\n"
        "nested = {\"inner\": \"[TOOL_CALLS]fn[ARGS]{}\"}";
    const std::string json_content_escaped = OJson(expected_content).dump();
    const std::string expected_args_json =
        std::string(R"({"path":"src/a.py","content":)") + json_content_escaped +
        R"(,"meta":{"braces":"}{"}})";

    const std::vector<TokenPart> special_injected = {
        {true, "[THINK]"},
        {false, "plan with escapes and unicode é中😀"},
        {true, "[/THINK]"},
        {false, "\n"},
        {false, "Writing file now."},
        {true, "[TOOL_CALLS]"},
        {false, "write_file"},
        {true, "[CALL_ID]"},
        {false, "call_mistral_1"},
        {true, "[ARGS]"},
        {false, R"({"path":"src/a.py","content":"x = ')"},
        {true, "[THINK]"},
        {false, " "},
        {true, "[TOOL_CALLS]"},
        {false, " "},
        {true, "[/THINK]"},
        {false, " "},
        {true, "[ARGS]"},
        {false, " "},
        {true, "[CALL_ID]"},
        {false, " "},
        {true, "[INST]"},
        {false, R"( </tool_call>'\nq = \"escaped \\\")"},
        {true, "[THINK]"},
        {false, R"(\\\" and trail \\\\\" + \"\\\")"},
        {true, "[TOOL_CALLS]"},
        {false, R"(\\\"\"\nu = \"quote \\u0022\" + \"é中😀\"\nnested = {\"inner\": \")"},
        {true, "[TOOL_CALLS]"},
        {false, "fn"},
        {true, "[ARGS]"},
        {false, R"({}\"}","meta":{"braces":"}{"}})"},
        {true, "</s>"},
    };

    const std::vector<TokenPart> literal_only = {
        {true, "[THINK]"},
        {false, "plan with escapes and unicode é中😀"},
        {true, "[/THINK]"},
        {false, "\nWriting file now."},
        {true, "[TOOL_CALLS]"},
        {false, "write_file"},
        {true, "[CALL_ID]"},
        {false, "call_mistral_1"},
        {true, "[ARGS]"},
        {false, expected_args_json},
        {true, "</s>"},
    };

    for (const auto* seq : {&special_injected, &literal_only}) {
        for (const ChunkRegime regime : {ChunkRegime::whole, ChunkRegime::fixed_1, ChunkRegime::fixed_2,
                                         ChunkRegime::fixed_3, ChunkRegime::fixed_7,
                                         ChunkRegime::seeded_random}) {
            const auto parts = split_parts(*seq, regime, 42u);
            const auto enc = make_chunked_encoding(test::k_nemochonk_specials, dial.fallback_template,
                                                   dial, parts);
            const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids);
            const Completion& c = parsed.accumulated;
            SEPPIA_TEST_EQ(c.reasoning_content, "plan with escapes and unicode é中😀");
            SEPPIA_TEST_EQ(c.content, "Writing file now.");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(c.tool_calls[0].id, "call_mistral_1");
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "write_file");
            SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
            const OJson args = OJson::parse(c.tool_calls[0].arguments);
            SEPPIA_TEST_EQ(args.at("path").get<std::string>(), "src/a.py");
            SEPPIA_TEST_EQ(args.at("meta").at("braces").get<std::string>(), "}{");
            if (seq == &literal_only) {
                SEPPIA_TEST_EQ(args.at("content").get<std::string>(), expected_content);
            } else {
                const std::string got = args.at("content").get<std::string>();
                SEPPIA_TEST_CHECK(got.find("[THINK]") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("[/THINK]") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("[TOOL_CALLS]") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("[ARGS]") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("[CALL_ID]") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("[INST]") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("é中😀") != std::string::npos);
            }
        }
    }

    const std::vector<TokenPart> boundary_escape_split = {
        {true, "[TOOL_CALLS]"},
        {false, "write_file"},
        {true, "[ARGS]"},
        {false, R"({"a":"hello\)"},
        {false, "\""},
        {true, "[THINK]"},
        {false, R"(\)"},
        {false, R"(\)"},
        {false, "\""},
        {false, R"(,"b":"x\\)"},
        {false, R"(\)"},
        {false, "\""},
        {true, "[TOOL_CALLS]"},
        {false, R"(\u0022)"},
        {false, "\xF0\x9F"},
        {false, "\x98\x80"},
        {false, R"("})"},
        {true, "</s>"},
    };
    const auto enc = make_chunked_encoding(test::k_nemochonk_specials, dial.fallback_template, dial,
                                           boundary_escape_split);
    const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids);
    SEPPIA_TEST_EQ(parsed.accumulated.tool_calls.size(), std::size_t{1});
    const OJson args = OJson::parse(parsed.accumulated.tool_calls[0].arguments);
    SEPPIA_TEST_EQ(args.at("a").get<std::string>(), "hello\"[THINK]\\");
    SEPPIA_TEST_EQ(args.at("b").get<std::string>(), "x\\\"[TOOL_CALLS]\"😀");
    SEPPIA_TEST_EQ(*parsed.accumulated.finish_reason, "tool_calls");
}

void test_nemochonk_truncated_and_invalid_fallbacks() {
    const ChatDialect& dial = models::nemochonk::chat_dialect();
    struct RecoverableCase {
        std::string name;
        std::string args;
    };
    const std::vector<RecoverableCase> recoverable_cases = {
        {"write_file", R"({"pa)"},
        {"write_file", R"({"path":"a.py","content":"def f():\n)"},
        {"write_file", "{\"path\":\"a.py\",\"content\":\"raw\nnewline\"}"},
        {"write_file", R"({"path":"a.py","content":"esc\)"},
        {"write_file", R"({"path":"a.py","nested":{"x":1})"},
        {"write_file", R"({"items":[1,2)"},
        {"write_file", R"({bad: json})"},
        {"write_file", R"({"a":1,})"},
        {"write_file", R"([1,2,3])"},
        {"write_file", R"("raw_string")"},
        {"write_file", R"(42)"},
        {"write_file", ""},
    };

    for (const bool with_eos : {false, true}) {
        for (const RecoverableCase& tc : recoverable_cases) {
            std::vector<TokenPart> base = {
                {true, "[TOOL_CALLS]"},
                {false, tc.name},
                {true, "[ARGS]"},
            };
            if (!tc.args.empty()) base.push_back({false, tc.args});
            if (with_eos) base.push_back({true, "</s>"});

            for (const ChunkRegime regime : {ChunkRegime::whole, ChunkRegime::fixed_1,
                                             ChunkRegime::fixed_3}) {
                const auto enc = make_chunked_encoding(
                    test::k_nemochonk_specials, dial.fallback_template, dial,
                    split_parts(base, regime, 77u));
                const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids);
                const Completion& c = parsed.accumulated;
                SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
                SEPPIA_TEST_EQ(c.tool_calls[0].name, tc.name);
                SEPPIA_TEST_EQ(c.tool_calls[0].arguments, tc.args);
                SEPPIA_TEST_EQ(c.content, "");
                SEPPIA_TEST_EQ(*c.finish_reason, with_eos ? "tool_calls" : "length");
            }
        }
    }

    struct FallbackCase {
        std::string name;
        bool has_args_sep;
        std::string args;
        std::string expect_substr;
    };
    const std::vector<FallbackCase> fallback_cases = {
        {"write_file", false, "", "write_file"},
        {"   ", true, R"({"a":1})", R"({"a":1})"},
        {"", true, R"({"a":1})", R"({"a":1})"},
    };
    for (const bool with_eos : {false, true}) {
        for (const FallbackCase& tc : fallback_cases) {
            std::vector<TokenPart> base = {{true, "[TOOL_CALLS]"}};
            if (!tc.name.empty()) base.push_back({false, tc.name});
            if (tc.has_args_sep) base.push_back({true, "[ARGS]"});
            if (!tc.args.empty()) base.push_back({false, tc.args});
            if (with_eos) base.push_back({true, "</s>"});

            for (const ChunkRegime regime : {ChunkRegime::whole, ChunkRegime::fixed_1,
                                             ChunkRegime::fixed_3}) {
                const auto enc = make_chunked_encoding(
                    test::k_nemochonk_specials, dial.fallback_template, dial,
                    split_parts(base, regime, 77u));
                const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids);
                const Completion& c = parsed.accumulated;
                SEPPIA_TEST_CHECK(c.tool_calls.empty());
                for (const Delta& d : parsed.raw_deltas) {
                    SEPPIA_TEST_CHECK(!d.tool_call.has_value());
                }
                SEPPIA_TEST_CHECK(c.content.find(tc.expect_substr) != std::string::npos);
                SEPPIA_TEST_EQ(*c.finish_reason, with_eos ? "stop" : "length");
            }
        }
    }
}

void test_nemochonk_mixed_parallel_and_thinking() {
    const ChatDialect& dial = models::nemochonk::chat_dialect();

    {
        const std::vector<TokenPart> mixed_valid_then_trunc = {
            {true, "[TOOL_CALLS]"},
            {false, "read_file"},
            {true, "[ARGS]"},
            {false, R"({"path":"a.py"})"},
            {true, "[TOOL_CALLS]"},
            {false, "write_file"},
            {true, "[ARGS]"},
            {false, R"({"path":"b.py","content":"cut off mid string)"},
        };
        for (const ChunkRegime regime : {ChunkRegime::whole, ChunkRegime::fixed_2, ChunkRegime::fixed_7}) {
            const auto enc = make_chunked_encoding(
                test::k_nemochonk_specials, dial.fallback_template, dial,
                split_parts(mixed_valid_then_trunc, regime, 99u));
            const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids);
            const Completion& c = parsed.accumulated;
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
            SEPPIA_TEST_EQ(c.tool_calls[0].id, "call_0");
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "read_file");
            SEPPIA_TEST_EQ(c.tool_calls[0].arguments, R"({"path":"a.py"})");
            SEPPIA_TEST_EQ(c.tool_calls[1].id, "call_1");
            SEPPIA_TEST_EQ(c.tool_calls[1].name, "write_file");
            SEPPIA_TEST_EQ(c.tool_calls[1].arguments, R"({"path":"b.py","content":"cut off mid string)");
            SEPPIA_TEST_EQ(c.content, "");
            SEPPIA_TEST_EQ(*c.finish_reason, "length");
        }
    }

    {
        const std::vector<TokenPart> mixed_trunc_then_valid = {
            {true, "[TOOL_CALLS]"},
            {false, "broken_fn"},
            {true, "[ARGS]"},
            {false, R"({"a":1)"},
            {true, "[TOOL_CALLS]"},
            {false, "good_fn"},
            {true, "[ARGS]"},
            {false, R"({})"},
            {true, "</s>"},
        };
        const auto enc = make_chunked_encoding(test::k_nemochonk_specials, dial.fallback_template,
                                               dial, split_parts(mixed_trunc_then_valid, ChunkRegime::fixed_2));
        const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids);
        const Completion& c = parsed.accumulated;
        SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(c.tool_calls[0].id, "call_0");
        SEPPIA_TEST_EQ(c.tool_calls[0].name, "broken_fn");
        SEPPIA_TEST_EQ(c.tool_calls[0].arguments, R"({"a":1)");
        SEPPIA_TEST_EQ(c.tool_calls[1].id, "call_1");
        SEPPIA_TEST_EQ(c.tool_calls[1].name, "good_fn");
        SEPPIA_TEST_EQ(c.tool_calls[1].arguments, "{}");
        SEPPIA_TEST_EQ(c.content, "");
        SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
    }

    {
        const std::vector<TokenPart> mixed_no_args_then_valid = {
            {true, "[TOOL_CALLS]"},
            {false, "orphan_text"},
            {true, "[TOOL_CALLS]"},
            {false, "good_fn"},
            {true, "[ARGS]"},
            {false, R"({})"},
            {true, "</s>"},
        };
        const auto enc = make_chunked_encoding(test::k_nemochonk_specials, dial.fallback_template,
                                               dial, split_parts(mixed_no_args_then_valid, ChunkRegime::fixed_2));
        const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids);
        const Completion& c = parsed.accumulated;
        SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(c.tool_calls[0].id, "call_0");
        SEPPIA_TEST_EQ(c.tool_calls[0].name, "good_fn");
        SEPPIA_TEST_EQ(c.tool_calls[0].arguments, "{}");
        SEPPIA_TEST_EQ(c.content, "orphan_text");
        SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
    }

    {
        const std::vector<TokenPart> parallel_and_text = {
            {false, "Before."},
            {true, "[TOOL_CALLS]"},
            {false, "fn1"},
            {true, "[ARGS]"},
            {false, R"({"x":1})"},
            {false, "\n"},
            {true, "[TOOL_CALLS]"},
            {false, "fn2"},
            {true, "[CALL_ID]"},
            {false, "explicit_2"},
            {true, "[ARGS]"},
            {false, R"({})"},
            {false, "\nAfter."},
            {true, "</s>"},
        };
        const auto enc = make_chunked_encoding(test::k_nemochonk_specials, dial.fallback_template,
                                               dial, split_parts(parallel_and_text, ChunkRegime::fixed_3));
        const ParsedPair par_on = parse_both_modes(enc.fmt, enc.ids);
        SEPPIA_TEST_EQ(par_on.accumulated.content, "Before.After.");
        SEPPIA_TEST_EQ(par_on.accumulated.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(par_on.accumulated.tool_calls[0].name, "fn1");
        SEPPIA_TEST_EQ(par_on.accumulated.tool_calls[1].id, "explicit_2");
        SEPPIA_TEST_EQ(par_on.accumulated.tool_calls[1].arguments, "{}");
        SEPPIA_TEST_EQ(*par_on.accumulated.finish_reason, "tool_calls");

        StreamOptions single;
        single.parallel_tool_calls = false;
        const ParsedPair par_off = parse_both_modes(enc.fmt, enc.ids, {}, single);
        SEPPIA_TEST_EQ(par_off.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(par_off.accumulated.tool_calls[0].name, "fn1");
        SEPPIA_TEST_EQ(*par_off.accumulated.finish_reason, "tool_calls");
    }

    {
        const std::vector<TokenPart> think_tag_split = {
            {false, "[TH"},
            {false, "INK]step"},
            {false, " 1[/TH"},
            {false, "INK]\nAnswer"},
            {true, "</s>"},
        };
        const auto enc = make_chunked_encoding(test::k_nemochonk_specials, dial.fallback_template,
                                               dial, think_tag_split);
        StreamOptions opts;
        opts.parse_think_tags = true;
        const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids, {}, opts);
        SEPPIA_TEST_EQ(parsed.accumulated.reasoning_content, "step 1");
        SEPPIA_TEST_EQ(parsed.accumulated.content, "Answer");
        SEPPIA_TEST_EQ(*parsed.accumulated.finish_reason, "stop");
    }
}

void test_qwen_embedded_tags_and_fallbacks_matrix() {
    const ChatDialect& q4 = models::qwen4::chat_dialect();
    const std::string inner_code =
        "s = '</tool_call> <tool_call> <think> </think> [THINK] [TOOL_CALLS]'\n"
        "q = \"escaped \\\"</tool_call>\\\" \\\\ end \\u0022 é中😀\"";
    const std::string raw_json =
        std::string(R"({"name":"write","arguments":{"path":"a.py","content":)") +
        OJson(inner_code).dump() + R"(}})";

    const std::vector<TokenPart> literal_raw = {
        {false, "plan"},
        {true, "</think>"},
        {false, "\n<tool_call>\n"},
        {false, raw_json},
        {false, "\n</tool_call>"},
        {true, "<|im_end|>"},
    };

    const std::vector<TokenPart> special_raw = {
        {false, "plan"},
        {true, "</think>"},
        {true, "<tool_call>"},
        {false, R"({"name":"write","arguments":{"path":"a.py","content":"a )"},
        {true, "</tool_call>"},
        {false, " "},
        {true, "<tool_call>"},
        {false, " "},
        {true, "<think>"},
        {false, " "},
        {true, "</think>"},
        {false, R"( \" )"},
        {true, "</tool_call>"},
        {false, R"( \\" } })"},
        {true, "</tool_call>"},
        {true, "<|im_end|>"},
    };

    for (const auto* seq : {&literal_raw, &special_raw}) {
        for (const ChunkRegime regime : {ChunkRegime::whole, ChunkRegime::fixed_1, ChunkRegime::fixed_2,
                                         ChunkRegime::fixed_3, ChunkRegime::fixed_7,
                                         ChunkRegime::seeded_random}) {
            const auto enc = make_chunked_encoding(
                test::k_qwen4_specials, q4.fallback_template, q4, split_parts(*seq, regime, 123u));
            const std::vector<int32_t> prefill = {*enc.fmt.tokenizer().token_id("<think>")};
            const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids, prefill);
            const Completion& c = parsed.accumulated;
            SEPPIA_TEST_EQ(c.reasoning_content, "plan");
            SEPPIA_TEST_EQ(c.content, "");
            SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(c.tool_calls[0].name, "write");
            SEPPIA_TEST_EQ(*c.finish_reason, "tool_calls");
            const OJson args = OJson::parse(c.tool_calls[0].arguments);
            SEPPIA_TEST_EQ(args.at("path").get<std::string>(), "a.py");
            if (seq == &literal_raw) {
                SEPPIA_TEST_EQ(args.at("content").get<std::string>(), inner_code);
            } else {
                const std::string got = args.at("content").get<std::string>();
                SEPPIA_TEST_CHECK(got.find("</tool_call>") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("<tool_call>") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("<think>") != std::string::npos);
                SEPPIA_TEST_CHECK(got.find("</think>") != std::string::npos);
            }
        }
    }

    {
        const std::vector<TokenPart> q35_seq = {
            {false, "plan"},
            {true, "</think>"},
            {true, "<tool_call>"},
            {false, R"({"name":"write","arguments":{"content":"tag )"},
            {true, "</tool_call>"},
            {false, R"( kept"}})"},
            {true, "</tool_call>"},
            {true, "<|im_end|>"},
        };
        const ChatDialect& d35 = models::qwen35::chat_dialect();
        const auto enc35 = make_chunked_encoding(
            k_qwen35_specials, d35.fallback_template, d35, split_parts(q35_seq, ChunkRegime::fixed_2));
        const std::vector<int32_t> prefill35 = {*enc35.fmt.tokenizer().token_id("<think>")};
        const ParsedPair p35 = parse_both_modes(enc35.fmt, enc35.ids, prefill35);
        SEPPIA_TEST_EQ(p35.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(OJson::parse(p35.accumulated.tool_calls[0].arguments)
                              .at("content")
                              .get<std::string>()
                              .find("</tool_call>") != std::string::npos);
    }

    const std::vector<std::pair<std::string, std::string>> recoverable_raws = {
        {R"({"name":"write","arguments":{"path":"a.py","content":"trunc)",
         R"({"path":"a.py","content":"trunc)"},
        {R"({"name":"write","arguments":{"path":"a.py","content":"esc\)",
         R"({"path":"a.py","content":"esc\)"},
        {R"({"name":"write","arguments":{"items":[1,2)", R"({"items":[1,2)"},
        {R"({"name":"write","arguments":"{\"path\":\"a.py\",\"content\":\"trunc"})",
         R"({"path":"a.py","content":"trunc)"},
        {R"({"name":"write","arguments":[1,2,3]})", "[1,2,3]"},
        {R"({"name":"write","arguments":"[1,2,3]"})", "[1,2,3]"},
    };
    for (const bool with_eos : {false, true}) {
        for (const auto& [body, expect_args] : recoverable_raws) {
            std::vector<TokenPart> parts = {{true, "<tool_call>"}, {false, body}};
            if (with_eos) {
                if (body.front() == '{' && body.back() == '}') parts.push_back({true, "</tool_call>"});
                parts.push_back({true, "<|im_end|>"});
            }
            const auto enc = make_chunked_encoding(
                test::k_qwen4_specials, q4.fallback_template, q4,
                split_parts(parts, ChunkRegime::fixed_3, 55u));
            const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids, enc.fmt.no_thinking_prefill());
            SEPPIA_TEST_EQ(parsed.accumulated.tool_calls.size(), std::size_t{1});
            SEPPIA_TEST_EQ(parsed.accumulated.tool_calls[0].name, "write");
            SEPPIA_TEST_EQ(parsed.accumulated.tool_calls[0].arguments, expect_args);
            SEPPIA_TEST_EQ(*parsed.accumulated.finish_reason, with_eos ? "tool_calls" : "length");
        }
    }

    const std::vector<std::string> nameless_raws = {
        "not a tool call",
        R"({"no_name":1})",
        R"({"name":"","arguments":{"a":1}})",
        R"(<function=write_file)",
    };
    for (const bool with_eos : {false, true}) {
        for (const std::string& body : nameless_raws) {
            std::vector<TokenPart> parts = {{true, "<tool_call>"}, {false, body}};
            if (with_eos) {
                if (body.front() != '<') parts.push_back({true, "</tool_call>"});
                parts.push_back({true, "<|im_end|>"});
            }
            const auto enc = make_chunked_encoding(
                test::k_qwen4_specials, q4.fallback_template, q4,
                split_parts(parts, ChunkRegime::fixed_3, 55u));
            const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids, enc.fmt.no_thinking_prefill());
            SEPPIA_TEST_CHECK(parsed.accumulated.tool_calls.empty());
            for (const Delta& d : parsed.raw_deltas) {
                SEPPIA_TEST_CHECK(!d.tool_call.has_value());
            }
            SEPPIA_TEST_CHECK(!parsed.accumulated.content.empty());
            SEPPIA_TEST_EQ(*parsed.accumulated.finish_reason, with_eos ? "stop" : "length");
        }
    }
}

void test_deepseek_and_inkling2_hardening() {
    {
        const ChatDialect& ds = models::deepseek::chat_dialect();
        const std::vector<TokenPart> ds_embedded = {
            {true, std::string(models::deepseek::k_dsml_calls_open)},
            {false, R"({"name":"write","arguments":{"content":"end tag )"},
            {true, std::string(models::deepseek::k_dsml_calls_close)},
            {false, R"( inside string"}})"},
            {true, std::string(models::deepseek::k_dsml_calls_close)},
            {true, std::string(models::deepseek::k_eos_token)},
        };
        const auto enc = make_chunked_encoding(
            k_deepseek_specials, ds.fallback_template, ds, split_parts(ds_embedded, ChunkRegime::fixed_2));
        const ParsedPair parsed = parse_both_modes(enc.fmt, enc.ids);
        SEPPIA_TEST_EQ(parsed.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(parsed.accumulated.tool_calls[0].name, "write");
        const OJson args = OJson::parse(parsed.accumulated.tool_calls[0].arguments);
        SEPPIA_TEST_CHECK(args.at("content").get<std::string>().find(
                              models::deepseek::k_dsml_calls_close) != std::string::npos);

        const std::vector<TokenPart> ds_trunc = {
            {true, std::string(models::deepseek::k_dsml_calls_open)},
            {false, R"({"name":"write","arguments":{"content":"trunc)"},
        };
        const auto enc_t =
            make_chunked_encoding(k_deepseek_specials, ds.fallback_template, ds, ds_trunc);
        const ParsedPair pt = parse_both_modes(enc_t.fmt, enc_t.ids);
        SEPPIA_TEST_EQ(pt.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(pt.accumulated.tool_calls[0].name, "write");
        SEPPIA_TEST_EQ(pt.accumulated.tool_calls[0].arguments, R"({"content":"trunc)");
        SEPPIA_TEST_EQ(*pt.accumulated.finish_reason, "length");

        const std::vector<TokenPart> ds_nameless = {
            {true, std::string(models::deepseek::k_dsml_calls_open)},
            {false, "plain fallback text"},
            {true, std::string(models::deepseek::k_dsml_calls_close)},
            {true, std::string(models::deepseek::k_eos_token)},
        };
        const auto enc_n =
            make_chunked_encoding(k_deepseek_specials, ds.fallback_template, ds, ds_nameless);
        const ParsedPair pn = parse_both_modes(enc_n.fmt, enc_n.ids);
        SEPPIA_TEST_CHECK(pn.accumulated.tool_calls.empty());
        SEPPIA_TEST_EQ(pn.accumulated.content, "plain fallback text");
        SEPPIA_TEST_EQ(*pn.accumulated.finish_reason, "stop");
    }

    {
        const ChatFormat ink = test::make_inkling2_test_format();
        const auto id_of = [&](std::string_view s) { return *ink.tokenizer().token_id(s); };
        auto encode_raw = [](std::string_view s) {
            std::vector<int32_t> out;
            for (const char c : s) out.push_back(static_cast<unsigned char>(c));
            return out;
        };
        std::vector<int32_t> ids = {id_of(models::inkling2::k_message_model)};
        for (int32_t id : encode_raw("write")) ids.push_back(id);
        ids.push_back(id_of(models::inkling2::k_content_invoke_tool_json));
        for (int32_t id : encode_raw(R"({"name":"write","args":{"c":"before )")) ids.push_back(id);
        ids.push_back(id_of(models::inkling2::k_content_thinking));
        for (int32_t id : encode_raw(R"( after"}})")) ids.push_back(id);
        ids.push_back(id_of(models::inkling2::k_end_message));
        ids.push_back(id_of(models::inkling2::k_end_sampling));
        const ParsedPair ok = parse_both_modes(ink, ids);
        SEPPIA_TEST_EQ(ok.accumulated.tool_calls.size(), std::size_t{1});
        const OJson args = OJson::parse(ok.accumulated.tool_calls[0].arguments);
        SEPPIA_TEST_CHECK(args.at("c").get<std::string>().find(
                              models::inkling2::k_content_thinking) != std::string::npos);

        std::vector<int32_t> bad_ids = {id_of(models::inkling2::k_message_model)};
        for (int32_t id : encode_raw("broken")) bad_ids.push_back(id);
        bad_ids.push_back(id_of(models::inkling2::k_content_invoke_tool_json));
        for (int32_t id : encode_raw(R"({"args":[1,2,3],"name":"broken"})")) bad_ids.push_back(id);
        bad_ids.push_back(id_of(models::inkling2::k_end_message));
        bad_ids.push_back(id_of(models::inkling2::k_end_sampling));
        const ParsedPair bad = parse_both_modes(ink, bad_ids);
        SEPPIA_TEST_EQ(bad.accumulated.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(bad.accumulated.tool_calls[0].name, "broken");
        SEPPIA_TEST_EQ(bad.accumulated.tool_calls[0].arguments, "[1,2,3]");
        SEPPIA_TEST_EQ(*bad.accumulated.finish_reason, "tool_calls");

        std::vector<int32_t> nameless_ids = {id_of(models::inkling2::k_message_model),
                                             id_of(models::inkling2::k_content_invoke_tool_json)};
        for (int32_t id : encode_raw("not_json_no_header")) nameless_ids.push_back(id);
        nameless_ids.push_back(id_of(models::inkling2::k_end_message));
        nameless_ids.push_back(id_of(models::inkling2::k_end_sampling));
        const ParsedPair nameless = parse_both_modes(ink, nameless_ids);
        SEPPIA_TEST_CHECK(nameless.accumulated.tool_calls.empty());
        SEPPIA_TEST_EQ(nameless.accumulated.content, "not_json_no_header");
        SEPPIA_TEST_EQ(*nameless.accumulated.finish_reason, "stop");
    }
}

void test_history_roundtrip_all_dialects() {
    const ChatFormat nemo = test::make_nemochonk_chat_format();
    const ChatFormat qwen4 = test::make_qwen4_chat_format();
    const ChatFormat qwen35 = make_qwen35_format();
    const ChatFormat deepseek = make_deepseek_format();
    const ChatFormat inkling = test::make_inkling2_test_format();

    const std::string truncated_write_file =
        R"({"path":"src/solver.py","content":"def solve():\n    x = '[THINK] [TOOL_CALLS]'\n)";
    const std::string deep_nested = std::string(905, '[') + std::string(905, ']');

    const OJson tools = OJson::parse(
        R"([{"type":"function","function":{"name":"write_file","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}])");

    const OJson history = {
        {{"role", "user"}, {"content", "Fix solver.py"}},
        {{"role", "assistant"},
         {"content", "Trying edits"},
         {"tool_calls",
          OJson::array({
              {{"id", "c1"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", R"({"path":"ok1.py"})"}}}},
              {{"id", "c2"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", OJson{{"path", "ok2.py"}}}}}},
              {{"id", "c3"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", ""}}}},
              {{"id", "c4"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", nullptr}}}},
              {{"id", "c5"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", truncated_write_file}}}},
              {{"id", "c6"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", "[1,2]"}}}},
              {{"id", "c7"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", "\"raw\""}}}},
              {{"id", "c8"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", "42"}}}},
              {{"id", "c9"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", OJson::array({1, 2})}}}},
              {{"id", "c10"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", 42}}}},
              {{"id", "c11"},
               {"type", "function"},
               {"function", {{"name", "write_file"}, {"arguments", deep_nested}}}},
          })}},
        {{"role", "tool"}, {"tool_call_id", "c5"}, {"content", "Error: invalid JSON arguments"}},
        {{"role", "user"}, {"content", "Please retry with valid JSON."}},
    };

    const std::array<const ChatFormat*, 5> all_fmts = {&nemo, &qwen4, &qwen35, &deepseek, &inkling};
    for (const ChatFormat* fmt : all_fmts) {
        for (const bool thinking : {true, false}) {
            ChatOptions opts;
            opts.enable_thinking = thinking;
            const RenderedPrompt rp = fmt->render(history, tools, opts);
            SEPPIA_TEST_CHECK(!rp.text.empty() && !rp.ids.empty());
            if (fmt != &inkling) {
                SEPPIA_TEST_CHECK(rp.text.find("ok1.py") != std::string::npos);
                SEPPIA_TEST_CHECK(rp.text.find("ok2.py") != std::string::npos);
                SEPPIA_TEST_CHECK(rp.text.find("src/solver.py") != std::string::npos);
                SEPPIA_TEST_CHECK(rp.text.find("[1,2]") != std::string::npos);
                SEPPIA_TEST_CHECK(rp.text.find("\"raw\"") != std::string::npos);
                SEPPIA_TEST_CHECK(rp.text.find("42") != std::string::npos);
            }
        }
    }

    for (const std::string_view effort : {"low", "high", "max"}) {
        ChatOptions opts;
        opts.reasoning_effort = std::string(effort);
        const RenderedPrompt rp = nemo.render(history, tools, opts);
        SEPPIA_TEST_CHECK(rp.text.find(std::string(effort)) != std::string::npos);
        SEPPIA_TEST_CHECK(rp.text.find("src/solver.py") != std::string::npos);
    }
    for (const std::string_view effort : {"off", "low", "high"}) {
        ChatOptions opts;
        opts.enable_thinking = (effort != "off");
        opts.reasoning_effort = std::string(effort);
        const RenderedPrompt rp = qwen4.render(history, tools, opts);
        SEPPIA_TEST_CHECK(rp.text.find("Reasoning effort is set to " + std::string(effort) + ".") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(rp.text.find("src/solver.py") != std::string::npos);
    }

    const std::vector<OJson> broken_schemas = {
        OJson::array({{{"role", "assistant"}, {"content", ""}, {"tool_calls", "not_a_list"}}}),
        OJson::array({{{"role", "assistant"}, {"content", ""}, {"tool_calls", OJson::array({"bad"})}}}),
        OJson::array({{{"role", "assistant"},
                       {"content", ""},
                       {"tool_calls", OJson::array({OJson{{"id", "c1"}, {"type", "function"}}})}}}),
        OJson::array({{{"role", "assistant"},
                       {"content", ""},
                       {"tool_calls",
                        OJson::array({OJson{{"id", "c1"}, {"function", "not_an_object"}}})}}}),
        OJson::array({{{"role", "assistant"},
                       {"content", ""},
                       {"tool_calls",
                        OJson::array({OJson{{"id", "c1"}, {"function", OJson{{"arguments", "{}"}}}}})}}}),
        OJson::array({{{"role", "assistant"},
                       {"content", ""},
                       {"tool_calls",
                        OJson::array({OJson{{"id", "c1"},
                                            {"function", OJson{{"name", 123}, {"arguments", "{}"}}}}})}}}),
    };
    for (const ChatFormat* fmt : {&nemo, &qwen4}) {
        for (const OJson& bad_msgs : broken_schemas) {
            SEPPIA_TEST_THROWS(fmt->render(bad_msgs, tools, ChatOptions{}), ChatError);
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("text_tool_matrix", [] {
        test_nemochonk_embedded_tags_and_escapes_matrix();
        test_nemochonk_truncated_and_invalid_fallbacks();
        test_nemochonk_mixed_parallel_and_thinking();
        test_qwen_embedded_tags_and_fallbacks_matrix();
        test_deepseek_and_inkling2_hardening();
        test_history_roundtrip_all_dialects();
    });
}
