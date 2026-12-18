#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "inkling2_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia::text;
using namespace seppia::models::inkling2;
using Json = nlohmann::json;

ChatFormat make_test_format() {
    return seppia::test::make_inkling2_chat_format("{{ messages[0].content }}");
}

ChatFormat make_qwen_format() { return seppia::test::make_qwen4_chat_format(); }

std::vector<int32_t> raw_bytes_to_ids(std::string_view bytes) {
    std::vector<int32_t> ids;
    ids.reserve(bytes.size());
    for (const char c : bytes) ids.push_back(static_cast<unsigned char>(c));
    return ids;
}

void append_ids(std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

void test_thinking_and_text(const ChatFormat& fmt) {
    const std::string seq =
        "<|message_model|><|content_thinking|>2+2=4<|end_message|>"
        "<|message_model|><|content_text|>The answer is 4.<|end_message|>"
        "<|content_model_end_sampling|>";
    const auto ids = fmt.tokenizer().encode(seq, true);
    StreamParser p = fmt.parser({});
    std::vector<Delta> all;
    for (const int32_t id : ids) p.feed(id, all);
    SEPPIA_TEST_CHECK(p.finished());
    p.finish(all);
    const Completion r = p.result();
    SEPPIA_TEST_EQ(r.reasoning_content, "2+2=4");
    SEPPIA_TEST_EQ(r.content, "The answer is 4.");
    SEPPIA_TEST_CHECK(r.tool_calls.empty());
    SEPPIA_TEST_CHECK(r.finish_reason.has_value());
    SEPPIA_TEST_EQ(*r.finish_reason, "stop");

    const auto merged = merge_deltas(all);
    SEPPIA_TEST_EQ(merged.size(), std::size_t{2});
    SEPPIA_TEST_EQ(merged[0].reasoning_content, "2+2=4");
    SEPPIA_TEST_EQ(merged[1].content, "The answer is 4.");

    const Completion np = fmt.parse(ids);
    SEPPIA_TEST_EQ(np.reasoning_content, r.reasoning_content);
    SEPPIA_TEST_EQ(np.content, r.content);
    SEPPIA_TEST_CHECK(np.finish_reason == r.finish_reason);
}

void test_split_utf8_and_invalid(const ChatFormat& fmt) {
    const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
    const std::string emoji_text = "é中😀👍🏽 ok";
    std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
    append_ids(ids, raw_bytes_to_ids(emoji_text));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));

    StreamParser p = fmt.parser({});
    std::vector<Delta> deltas;
    for (const int32_t id : ids) {
        const auto step = p.feed(id);
        for (const auto& d : step) {
            SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.content));
            deltas.push_back(d);
        }
        SEPPIA_TEST_CHECK(p.pending_utf8_bytes() <= 4);
    }
    p.finish(deltas);
    SEPPIA_TEST_EQ(p.result().content, emoji_text);
    SEPPIA_TEST_EQ(p.pending_utf8_bytes(), std::size_t{0});

    {
        std::vector<int32_t> cut = {id_of(k_message_model), id_of(k_content_text), 'o', 'k', 0xF0, 0x9F};
        StreamParser pc = fmt.parser({});
        for (const int32_t id : cut) (void)pc.feed(id);
        SEPPIA_TEST_EQ(pc.result().content, "ok");
        const auto fin = pc.finish();
        SEPPIA_TEST_EQ(fin.size(), std::size_t{1});
        SEPPIA_TEST_EQ(fin[0].content, "\xEF\xBF\xBD");
        SEPPIA_TEST_EQ(pc.result().content, "ok\xEF\xBF\xBD");
        SEPPIA_TEST_EQ(*pc.finish_reason(), "length");
    }

    {
        std::vector<int32_t> bad = {id_of(k_message_model), id_of(k_content_text), 'a', 0x80, 'b',
                                      id_of(k_end_message),   id_of(k_end_sampling)};
        StreamParser pb = fmt.parser({});
        std::vector<Delta> d0 = pb.feed(bad[0]);
        std::vector<Delta> d1 = pb.feed(bad[1]);
        std::vector<Delta> d2 = pb.feed(bad[2]);
        std::vector<Delta> d3 = pb.feed(bad[3]);
        std::vector<Delta> d4 = pb.feed(bad[4]);
        SEPPIA_TEST_CHECK(d0.empty() && d1.empty());
        SEPPIA_TEST_EQ(d2.size(), std::size_t{1});
        SEPPIA_TEST_EQ(d2[0].content, "a");
        SEPPIA_TEST_CHECK(d3.empty());
        SEPPIA_TEST_EQ(d4.size(), std::size_t{1});
        SEPPIA_TEST_EQ(d4[0].content, "\xEF\xBF\xBD" "b");
        (void)pb.feed(bad[5]);
        (void)pb.feed(bad[6]);
        (void)pb.finish();
        SEPPIA_TEST_EQ(pb.result().content, "a\xEF\xBF\xBD" "b");
    }
}

void test_think_tags(const ChatFormat& fmt) {
    const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
    const std::string body = "<think>step 1 <tag> step 2</think>Final answer <thi";
    std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
    append_ids(ids, raw_bytes_to_ids(body));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));

    StreamOptions opts;
    opts.parse_think_tags = true;
    StreamParser p = fmt.parser({}, opts);
    std::vector<Delta> deltas;
    for (const int32_t id : ids) {
        p.feed(id, deltas);
        SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= 7);
    }
    p.finish(deltas);
    const Completion r = p.result();
    SEPPIA_TEST_EQ(r.reasoning_content, "step 1 <tag> step 2");
    SEPPIA_TEST_EQ(r.content, "Final answer <thi");
    SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});

    StreamOptions stop_opts;
    stop_opts.parse_think_tags = true;
    stop_opts.stop = {"STOP"};
    StreamParser ps = fmt.parser({}, stop_opts);
    std::vector<int32_t> sids = {id_of(k_message_model), id_of(k_content_text)};
    append_ids(sids, raw_bytes_to_ids("Hello <think>plan</think>world"));
    sids.push_back(id_of(k_end_message));
    sids.push_back(id_of(k_end_sampling));
    std::vector<Delta> sdeltas;
    for (const int32_t id : sids) ps.feed(id, sdeltas);
    ps.finish(sdeltas);
    std::string before_reason;
    bool seen_reason = false;
    for (const auto& d : sdeltas) {
        if (!d.reasoning_content.empty()) seen_reason = true;
        if (!seen_reason) before_reason += d.content;
    }
    SEPPIA_TEST_EQ(before_reason, "Hello ");
    SEPPIA_TEST_EQ(ps.result().reasoning_content, "plan");
    SEPPIA_TEST_EQ(ps.result().content, "Hello world");
}

void test_tool_calls(const ChatFormat& fmt) {
    const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
    int counter = 0;
    auto factory = [&counter] { return "call_" + std::to_string(counter++); };

    {
        std::vector<int32_t> ids = {id_of(k_message_model)};
        append_ids(ids, raw_bytes_to_ids("get_weather"));
        ids.push_back(id_of(k_content_invoke_tool_json));
        append_ids(ids, raw_bytes_to_ids(R"({"name":"get_weather","args":{"city":"Paris","nested":{"a":1}}}   )"));
        ids.push_back(id_of(k_end_message));
        ids.push_back(id_of(k_end_sampling));

        StreamParser p = fmt.parser({}, {}, factory);
        std::vector<Delta> deltas;
        for (const int32_t id : ids) p.feed(id, deltas);
        p.finish(deltas);
        const Completion r = p.result();
        SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(r.tool_calls[0].id, "call_0");
        SEPPIA_TEST_EQ(r.tool_calls[0].name, "get_weather");
        SEPPIA_TEST_EQ(r.tool_calls[0].arguments, R"({"city":"Paris","nested":{"a":1}})");
        SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");

        const auto merged = merge_deltas(deltas);
        SEPPIA_TEST_EQ(merged.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(merged[0].tool_call.has_value());
        SEPPIA_TEST_EQ(merged[0].tool_call->arguments, R"({"city":"Paris","nested":{"a":1}})");
    }

    {
        counter = 0;
        std::vector<int32_t> ids = {id_of(k_message_model)};
        append_ids(ids, raw_bytes_to_ids("fallback_fn"));
        ids.push_back(id_of(k_content_invoke_tool_json));
        append_ids(ids, raw_bytes_to_ids(R"({"args":{"x":2},"name":""})"));
        ids.push_back(id_of(k_end_message));
        ids.push_back(id_of(k_end_sampling));

        const Completion r = fmt.parse(ids, {}, {}, factory);
        SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(r.tool_calls[0].name, "fallback_fn");
        SEPPIA_TEST_EQ(r.tool_calls[0].arguments, R"({"x":2})");
        SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");
    }

    {
        counter = 0;
        StreamOptions opts;
        opts.accumulate = false;
        opts.id_factory = factory;
        std::vector<int32_t> ids = {id_of(k_message_model)};
        append_ids(ids, raw_bytes_to_ids("f"));
        ids.push_back(id_of(k_content_invoke_tool_json));
        append_ids(ids, raw_bytes_to_ids(R"({"name":"f","args":{"k":"v"}})"));
        ids.push_back(id_of(k_end_message));
        ids.push_back(id_of(k_end_sampling));

        StreamParser p = fmt.parser({}, opts);
        std::vector<Delta> deltas;
        for (const int32_t id : ids) p.feed(id, deltas);
        p.finish(deltas);
        SEPPIA_TEST_EQ(*p.finish_reason(), "tool_calls");
        SEPPIA_TEST_CHECK(p.result().tool_calls.empty());
        const auto merged = merge_deltas(deltas);
        SEPPIA_TEST_EQ(merged.size(), std::size_t{1});
        SEPPIA_TEST_EQ(merged[0].tool_call->arguments, R"({"k":"v"})");
    }
}

void test_stop_strings(const ChatFormat& fmt) {
    const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
    std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
    append_ids(ids, raw_bytes_to_ids("hello 😀 world"));
    ids.push_back(id_of(k_end_message));

    StreamParser p = fmt.parser({}, {"😀"});
    std::vector<Delta> deltas;
    for (const int32_t id : ids) p.feed(id, deltas);
    p.finish(deltas);
    SEPPIA_TEST_CHECK(p.finished());
    SEPPIA_TEST_EQ(p.result().content, "hello ");
    SEPPIA_TEST_EQ(*p.finish_reason(), "stop");
}

void test_long_stream_stability(const ChatFormat& fmt) {
    const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
    const auto prefill = fmt.no_thinking_prefill();

    StreamOptions opts;
    opts.stop = {"<END_MARKER>"};
    opts.accumulate = false;
    opts.parse_think_tags = true;
    StreamParser p = fmt.parser(prefill, opts);

    const std::string chunk = "abc😀";
    std::vector<Delta> deltas;
    std::size_t total_bytes = 0;
    constexpr int k_tokens = 100000;
    for (int i = 0; i < k_tokens; ++i) {
        deltas.clear();
        const int32_t tok = static_cast<unsigned char>(chunk[static_cast<std::size_t>(i) % chunk.size()]);
        p.feed(tok, deltas);
        for (const auto& d : deltas) total_bytes += d.content.size() + d.reasoning_content.size();
        SEPPIA_TEST_CHECK(p.pending_utf8_bytes() <= 64);
        SEPPIA_TEST_CHECK(p.held_stop_bytes() <= 64);
        SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= 7);
    }
    deltas.clear();
    p.finish(deltas);
    for (const auto& d : deltas) total_bytes += d.content.size() + d.reasoning_content.size();
    SEPPIA_TEST_EQ(p.num_tokens(), k_tokens);
    SEPPIA_TEST_CHECK(total_bytes > 90000);
    SEPPIA_TEST_CHECK(p.result().content.empty());

    StreamOptions adv_opts;
    adv_opts.accumulate = false;
    StreamParser adv = fmt.parser(prefill, adv_opts);
    for (int i = 0; i < 10000; ++i) {
        deltas.clear();
        adv.feed(0xFF, deltas);
        SEPPIA_TEST_CHECK(adv.pending_utf8_bytes() <= 64);
    }
    deltas.clear();
    adv.finish(deltas);
    SEPPIA_TEST_EQ(adv.pending_utf8_bytes(), std::size_t{0});

    StreamOptions tool_opts;
    tool_opts.accumulate = false;
    tool_opts.id_factory = [] { return std::string("call_long"); };
    StreamParser tp = fmt.parser({}, tool_opts);
    tp.feed(id_of(k_message_model), deltas);
    tp.feed(id_of(k_content_invoke_tool_json), deltas);
    for (const int32_t id : raw_bytes_to_ids(R"({"name":"write","args":{"data":")")) {
        deltas.clear();
        tp.feed(id, deltas);
    }
    std::size_t arg_bytes = 0;
    for (int i = 0; i < 50000; ++i) {
        deltas.clear();
        tp.feed('x', deltas);
        for (const auto& d : deltas) {
            if (d.tool_call) arg_bytes += d.tool_call->arguments.size();
        }
    }
    for (const int32_t id : raw_bytes_to_ids(R"("}})")) {
        deltas.clear();
        tp.feed(id, deltas);
        for (const auto& d : deltas) {
            if (d.tool_call) arg_bytes += d.tool_call->arguments.size();
        }
    }
    deltas.clear();
    tp.feed(id_of(k_end_message), deltas);
    tp.feed(id_of(k_end_sampling), deltas);
    tp.finish(deltas);
    SEPPIA_TEST_EQ(*tp.finish_reason(), "tool_calls");
    SEPPIA_TEST_CHECK(arg_bytes >= 50000);
}

using OJson = nlohmann::ordered_json;

constexpr std::string_view k_xml_tags[] = {"<tool_call", "</tool_call", "<function", "</function", "<parameter",
                                             "</parameter"};

struct QwenRun {
    Completion result;
    std::vector<Delta> deltas;
};

OJson qwen_tools() {
    return OJson::parse(R"([
    {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {
      "filePath": {"type": "string"}, "offset": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
      "command": {"type": "string"}, "background": {"type": "boolean"}, "args": {"type": "array"},
      "env": {"type": "object"}, "label": {"type": ["string", "null"]}}}}},
    {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
      "path": {"type": "string"}, "content": {"type": "string"}}}}}
  ])");
}

std::vector<int32_t> qwen_prefill(const ChatFormat& fmt, bool thinking) {
    ChatOptions opts;
    opts.enable_thinking = thinking;
    return fmt.render(OJson::array({{{"role", "user"}, {"content", "go"}}}), OJson(), opts).prefill_ids;
}

QwenRun run_qwen(const ChatFormat& fmt, const std::vector<int32_t>& ids, bool thinking, StreamOptions opts = {}) {
    int counter = 0;
    opts.id_factory = [&counter] { return "call_" + std::to_string(counter++); };
    StreamParser p = fmt.parser(qwen_prefill(fmt, thinking), std::move(opts));
    QwenRun run;
    for (const int32_t id : ids) {
        p.feed(id, run.deltas);
        for (const Delta& d : run.deltas) {
            for (const std::string_view tag : k_xml_tags) {
                SEPPIA_TEST_CHECK(d.content.find(tag) == std::string::npos);
                SEPPIA_TEST_CHECK(d.reasoning_content.find(tag) == std::string::npos);
            }
        }
    }
    p.finish(run.deltas);
    run.result = p.result();
    return run;
}

std::vector<int32_t> special_ids(const ChatFormat& fmt, std::string_view seq) {
    return fmt.tokenizer().encode(std::string(seq), true);
}

std::vector<int32_t> literal_ids(const ChatFormat& fmt, std::string_view body) {
    std::vector<int32_t> ids = raw_bytes_to_ids(body);
    ids.push_back(*fmt.tokenizer().token_id("<|im_end|>"));
    return ids;
}

void test_qwen_special_tool_call(const ChatFormat& fmt) {
    StreamOptions opts;
    opts.tools = qwen_tools();
    const QwenRun run = run_qwen(fmt,
                                 special_ids(fmt,
                                             "\nplan it\n</think>\n\n<tool_call>\n<function=read>\n<parameter=filePath>\n"
                                             "/tmp/a.py\n</parameter>\n<parameter=offset>\n10\n</parameter>\n"
                                             "</function>\n</tool_call><|im_end|>"),
                                 true, opts);
    SEPPIA_TEST_EQ(run.result.reasoning_content, "plan it");
    SEPPIA_TEST_EQ(run.result.content, "");
    SEPPIA_TEST_EQ(run.result.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(run.result.tool_calls[0].id, "call_0");
    SEPPIA_TEST_EQ(run.result.tool_calls[0].name, "read");
    SEPPIA_TEST_EQ(run.result.tool_calls[0].arguments, R"({"filePath":"/tmp/a.py","offset":10})");
    SEPPIA_TEST_EQ(*run.result.finish_reason, "tool_calls");
}

void test_qwen_parallel_tool_calls(const ChatFormat& fmt) {
    const std::string body =
        "Checking both.\n\n<tool_call>\n<function=read>\n<parameter=filePath>\n123\n</parameter>\n</function>\n"
        "</tool_call>\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n"
        "<parameter=background>\ntrue\n</parameter>\n<parameter=args>\n[\"-l\", \"x\"]\n</parameter>\n"
        "<parameter=env>\n{\"A\": \"1\"}\n</parameter>\n<parameter=label>\nnull\n</parameter>\n</function>\n"
        "</tool_call>";
    for (const bool literal : {false, true}) {
        StreamOptions opts;
        opts.tools = qwen_tools();
        const auto ids = literal ? literal_ids(fmt, body) : special_ids(fmt, body + "<|im_end|>");
        const QwenRun run = run_qwen(fmt, ids, false, opts);
        SEPPIA_TEST_EQ(run.result.content, "Checking both.");
        SEPPIA_TEST_EQ(run.result.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(run.result.tool_calls[0].id, "call_0");
        SEPPIA_TEST_EQ(run.result.tool_calls[0].arguments, R"({"filePath":"123"})");
        SEPPIA_TEST_EQ(run.result.tool_calls[1].id, "call_1");
        SEPPIA_TEST_EQ(run.result.tool_calls[1].name, "bash");
        SEPPIA_TEST_EQ(run.result.tool_calls[1].arguments,
                       R"({"command":"ls -la","background":true,"args":["-l","x"],"env":{"A":"1"},"label":"null"})");
        SEPPIA_TEST_EQ(*run.result.finish_reason, "tool_calls");
    }
    const QwenRun untyped = run_qwen(fmt, special_ids(fmt, body + "<|im_end|>"), false);
    SEPPIA_TEST_EQ(untyped.result.tool_calls[0].arguments, R"({"filePath":123})");
    SEPPIA_TEST_EQ(untyped.result.tool_calls[1].arguments,
                   R"({"command":"ls -la","background":true,"args":["-l","x"],"env":{"A":"1"},"label":null})");
}

void test_qwen_streaming_deltas(const ChatFormat& fmt) {
    const std::string code = "def f():\n    return '<b>' + \"</div>\"\n\n\tpass\n";
    StreamOptions opts;
    opts.tools = qwen_tools();
    opts.accumulate = false;
    const QwenRun run = run_qwen(fmt,
                                 literal_ids(fmt, "<tool_call>\n<function=write>\n<parameter=path>\n/x.py\n</parameter>\n"
                                                  "<parameter=content>\n" + code +
                                                      "\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n"
                                                      "<function=read>\n<parameter=filePath>\n/y\n</parameter>\n"
                                                      "</function>\n</tool_call>"),
                                 false, opts);
    SEPPIA_TEST_CHECK(run.result.tool_calls.empty());
    SEPPIA_TEST_EQ(*run.result.finish_reason, "tool_calls");
    const auto merged = merge_deltas(run.deltas);
    SEPPIA_TEST_EQ(merged.size(), std::size_t{2});
    for (std::size_t i = 0; i < merged.size(); ++i) {
        SEPPIA_TEST_CHECK(merged[i].content.empty());
        SEPPIA_TEST_CHECK(merged[i].tool_call.has_value());
        SEPPIA_TEST_EQ(merged[i].tool_call->index, static_cast<int>(i));
        SEPPIA_TEST_EQ(*merged[i].tool_call->id, "call_" + std::to_string(i));
    }
    SEPPIA_TEST_EQ(*merged[0].tool_call->name, "write");
    const OJson args = OJson::parse(merged[0].tool_call->arguments);
    SEPPIA_TEST_EQ(args.at("path").get<std::string>(), "/x.py");
    SEPPIA_TEST_EQ(args.at("content").get<std::string>(), code);
    SEPPIA_TEST_EQ(*merged[1].tool_call->name, "read");
    SEPPIA_TEST_EQ(merged[1].tool_call->arguments, R"({"filePath":"/y"})");
}

void test_qwen_fallbacks(const ChatFormat& fmt) {
    {
        const QwenRun run = run_qwen(
            fmt,
            special_ids(fmt, "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"filePath\": \"/a\"}}\n</tool_call>"
                             "<tool_call>{\"name\": \"bash\", \"arguments\": \"{\\\"command\\\": \\\"pwd\\\"}\"}</tool_call>"
                             "<|im_end|>"),
            false);
        SEPPIA_TEST_EQ(run.result.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(run.result.tool_calls[0].name, "read");
        SEPPIA_TEST_EQ(run.result.tool_calls[0].arguments, R"({"filePath":"/a"})");
        SEPPIA_TEST_EQ(run.result.tool_calls[1].name, "bash");
        SEPPIA_TEST_EQ(run.result.tool_calls[1].arguments, R"({"command":"pwd"})");
        SEPPIA_TEST_EQ(*run.result.finish_reason, "tool_calls");
    }
    {
        const QwenRun run = run_qwen(fmt,
                                     literal_ids(fmt, "<tool_call>\n<function=noop>\n</function>\n<function=read>\n"
                                                      "<parameter=filePath>\n/a\n<parameter=offset>\n3\n</function>\n"
                                                      "</tool_call>"),
                                     false);
        SEPPIA_TEST_EQ(run.result.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(run.result.tool_calls[0].name, "noop");
        SEPPIA_TEST_EQ(run.result.tool_calls[0].arguments, "{}");
        SEPPIA_TEST_EQ(run.result.tool_calls[1].arguments, R"({"filePath":"/a","offset":3})");
    }
    {
        int counter = 0;
        StreamOptions opts;
        opts.id_factory = [&counter] { return "call_" + std::to_string(counter++); };
        StreamParser p = fmt.parser(qwen_prefill(fmt, false), opts);
        for (const int32_t id : raw_bytes_to_ids("<tool_call>\n<function=read>\n<parameter=filePath>\n/tmp/a")) p.feed(id);
        (void)p.finish();
        SEPPIA_TEST_EQ(*p.finish_reason(), "length");
        SEPPIA_TEST_EQ(p.result().tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(p.result().tool_calls[0].arguments, R"({"filePath":"/tmp/a"})");
    }
    {
        const QwenRun run = run_qwen(fmt, literal_ids(fmt, "<tool_call>\nnot a call\n</tool_call>"), false);
        SEPPIA_TEST_CHECK(run.result.tool_calls.empty());
        SEPPIA_TEST_EQ(run.result.content, "not a call");
        SEPPIA_TEST_EQ(*run.result.finish_reason, "stop");
    }
    {
        StreamOptions opts;
        opts.tools = qwen_tools();
        StreamParser p = fmt.parser(qwen_prefill(fmt, true), opts);
        for (const int32_t id : special_ids(
                 fmt, "mentions <tool_call> and </tool_call> in thought</think>"
                      "<tool_call>\n<function=write>\n<parameter=path>\n/a.md\n</parameter>\n"
                      "<parameter=content>\n<think>note</think>\n</parameter>\n</function>\n</tool_call><|im_end|>")) {
            (void)p.feed(id);
        }
        (void)p.finish();
        const Completion r = p.result();
        SEPPIA_TEST_EQ(r.reasoning_content, "mentions <tool_call> and </tool_call> in thought");
        SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(r.tool_calls[0].name, "write");
        SEPPIA_TEST_EQ(OJson::parse(r.tool_calls[0].arguments).at("content").get<std::string>(), "<think>note</think>");
        SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");
    }
}

void test_qwen_text(const ChatFormat& fmt) {
    const QwenRun run = run_qwen(fmt, special_ids(fmt, "\nreason\n\n</think>\n\nHello\n\nworld <tool_c\n<|im_end|>"), true);
    SEPPIA_TEST_EQ(run.result.reasoning_content, "reason");
    SEPPIA_TEST_EQ(run.result.content, "Hello\n\nworld <tool_c");
    SEPPIA_TEST_CHECK(run.result.tool_calls.empty());
    SEPPIA_TEST_EQ(*run.result.finish_reason, "stop");

    const Completion bare = fmt.parse(special_ids(fmt, "plain<|im_end|>"));
    SEPPIA_TEST_EQ(bare.content, "plain");

    StreamOptions stop_opts;
    stop_opts.stop = {"STOP"};
    const QwenRun stopped = run_qwen(fmt, literal_ids(fmt, "abc STOP <tool_call>\n<function=read>\n</function>"), false,
                                     stop_opts);
    SEPPIA_TEST_EQ(stopped.result.content, "abc");
    SEPPIA_TEST_CHECK(stopped.result.tool_calls.empty());
    SEPPIA_TEST_EQ(*stopped.result.finish_reason, "stop");
}

void test_qwen_render(const ChatFormat& fmt) {
    ChatOptions opts;
    const RenderedPrompt on = fmt.render(OJson::array({{{"role", "user"}, {"content", "hi"}}}), OJson(), opts);
    SEPPIA_TEST_EQ(on.text, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                            "<|im_start|>assistant\n<think>");
    SEPPIA_TEST_CHECK(on.prefill_ids == std::vector<int32_t>{*fmt.tokenizer().token_id("<think>")});

    opts.enable_thinking = false;
    const RenderedPrompt off = fmt.render(OJson::array({{{"role", "user"}, {"content", "hi"}}}), OJson(), opts);
    SEPPIA_TEST_EQ(off.text, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                             "<|im_start|>assistant\n<think></think>");
    SEPPIA_TEST_CHECK(off.prefill_ids == fmt.no_thinking_prefill());

    ChatOptions low;
    low.reasoning_effort = "minimal";
    SEPPIA_TEST_CHECK(fmt.render(OJson::array({{{"role", "user"}, {"content", "x"}}}), OJson(), low)
                          .text.find("Reasoning effort is set to low.") != std::string::npos);

    const OJson tools = OJson::parse(
        R"([{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}}}}}])");
    const OJson messages = OJson::parse(R"([
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "List"},
    {"role": "assistant", "content": null, "reasoning_content": "plan", "tool_calls": [
      {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\",\"timeout\":5}"}},
      {"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"filePath": "/a", "limit": 2.5}}}]},
    {"role": "tool", "tool_call_id": "c2", "content": "A"},
    {"role": "tool", "tool_call_id": "c1", "content": "B"},
    {"role": "user", "content": "ok"}
  ])");
    const RenderedPrompt multi = fmt.render(messages, tools, ChatOptions{});
    SEPPIA_TEST_EQ(multi.text,
        "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        "{\"type\": \"function\", \"function\": {\"name\": \"read\", \"parameters\": {\"type\": \"object\", \"properties\": {\"filePath\": {\"type\": \"string\"}}}}}\n"
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n"
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>\n<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\n"
        "List<|im_end|>\n<|im_start|>assistant\n<think>plan</think><tool_call>\n<function=bash>\n"
        "<parameter=command>\nls\n</parameter>\n<parameter=timeout>\n5\n</parameter>\n</function>\n"
        "</tool_call><tool_call>\n<function=read>\n<parameter=filePath>\n/a\n</parameter>\n"
        "<parameter=limit>\n2.5\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nB\n"
        "<|im_end|>\n<|im_start|>tool\nA\n<|im_end|>\n<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n"
        "<think>");
    SEPPIA_TEST_EQ(fmt.decode(multi.ids), multi.text);

    const std::size_t call_at = multi.text.find("</think><tool_call>") + std::string_view("</think>").size();
    const std::size_t call_end = multi.text.find("<|im_end|>", call_at) + std::string_view("<|im_end|>").size();
    const QwenRun replay = run_qwen(fmt, special_ids(fmt, multi.text.substr(call_at, call_end - call_at)), false);
    SEPPIA_TEST_EQ(replay.result.tool_calls.size(), std::size_t{2});
    SEPPIA_TEST_EQ(replay.result.tool_calls[0].name, "bash");
    SEPPIA_TEST_EQ(replay.result.tool_calls[0].arguments, R"({"command":"ls","timeout":5})");
    SEPPIA_TEST_EQ(replay.result.tool_calls[1].name, "read");
    SEPPIA_TEST_EQ(replay.result.tool_calls[1].arguments, R"({"filePath":"/a","limit":2.5})");
}

void test_inkling_tool_edges(const ChatFormat& fmt) {
    const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
    int counter = 0;
    auto factory = [&counter] { return "call_" + std::to_string(counter++); };
    std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
    append_ids(ids, raw_bytes_to_ids("Let me look."));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_message_model));
    append_ids(ids, raw_bytes_to_ids("read"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"name":"read","args":{"path":"/a"}})"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_message_model));
    append_ids(ids, raw_bytes_to_ids("bash"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"arguments":{"cmd":"ls"},"name":"bash"})"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_message_model));
    append_ids(ids, raw_bytes_to_ids("empty"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"name":"empty","args":{}})"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));
    const Completion r = fmt.parse(ids, {}, {}, factory);
    SEPPIA_TEST_EQ(r.content, "Let me look.");
    SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{3});
    SEPPIA_TEST_EQ(r.tool_calls[0].id, "call_0");
    SEPPIA_TEST_EQ(r.tool_calls[0].arguments, R"({"path":"/a"})");
    SEPPIA_TEST_EQ(r.tool_calls[1].id, "call_1");
    SEPPIA_TEST_EQ(r.tool_calls[1].name, "bash");
    SEPPIA_TEST_EQ(r.tool_calls[1].arguments, R"({"cmd":"ls"})");
    SEPPIA_TEST_EQ(r.tool_calls[2].arguments, "{}");
    SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");
}


void test_custom_chat_dialect() {
    static constexpr ChatDialect k_custom{
        .name = "custom_bot",
        .framing = ChatFraming::structured_header,
        .effort_policy = EffortPolicy::passthrough,
        .strip_generation_tags = false,
        .require_template = false,
        .add_generation_prompt = false,
        .normalize_content_parts = false,
        .trim_stream_text = false,
        .probe_token = "<|bot|>",
        .probe_token_alt = {},
        .turn_open = "<|bot|>",
        .turn_close = "<|fin|>",
        .text_channel = "<|say|>",
        .thinking_channel = "<|plan|>",
        .tool_json_channel = {},
        .tool_text_channel = {},
        .tool_error_channel = {},
        .think_open = "<think>",
        .think_close = "</think>",
        .tool_open = {},
        .tool_close = {},
        .required_stops = {"<|halt|>"},
        .optional_stops = {},
        .grammar_hard_stops = {"<|halt|>"},
        .image_placeholder = "<|pic|>",
        .fallback_image_placeholder_id = 999,
    };

    const std::array<std::string_view, 6> specials = {
        "<|bot|>", "<|fin|>", "<|say|>", "<|plan|>", "<|halt|>", "<|pic|>",
    };
    const std::array<ChatDialect, 3> candidates = {
        seppia::models::inkling2::chat_dialect(),
        seppia::models::qwen4::chat_dialect(),
        k_custom,
    };

    const Tokenizer tok = Tokenizer::from_json(seppia::test::make_byte_tokenizer_json(specials));
    const ChatDialect* matched = ChatFormat::match_dialect(tok, candidates);
    SEPPIA_TEST_CHECK(matched != nullptr);
    SEPPIA_TEST_EQ(matched->name, std::string_view("custom_bot"));

    const ChatFormat fmt = ChatFormat::from_parts(tok, "{{ messages[0].content }}", candidates);
    SEPPIA_TEST_EQ(fmt.dialect().name, std::string_view("custom_bot"));
    SEPPIA_TEST_EQ(fmt.image_placeholder_id(), *fmt.tokenizer().token_id("<|pic|>"));

    ChatOptions opts;
    opts.enable_thinking = false;
    const RenderedPrompt rendered =
        fmt.render(nlohmann::ordered_json{{{"role", "user"}, {"content", "ping"}}}, nullptr, opts);
    SEPPIA_TEST_EQ(rendered.text, std::string("ping<|bot|><|say|>"));
    SEPPIA_TEST_CHECK(rendered.prefill_ids == fmt.no_thinking_prefill());

    const auto spec = fmt.grammar_spec();
    SEPPIA_TEST_CHECK(spec.trigger_token.has_value());
    SEPPIA_TEST_EQ(*spec.trigger_token, *fmt.tokenizer().token_id("<|say|>"));
    SEPPIA_TEST_CHECK(spec.soft_stop_token.has_value());
    SEPPIA_TEST_EQ(*spec.soft_stop_token, *fmt.tokenizer().token_id("<|fin|>"));

    const auto ids = fmt.tokenizer().encode("<|bot|><|plan|>hmm<|fin|><|bot|><|say|>pong<|fin|><|halt|>", true);
    const Completion c = fmt.parse(ids);
    SEPPIA_TEST_EQ(c.reasoning_content, std::string("hmm"));
    SEPPIA_TEST_EQ(c.content, std::string("pong"));
    SEPPIA_TEST_CHECK(c.finish_reason.has_value());
    SEPPIA_TEST_EQ(*c.finish_reason, std::string("stop"));
}

void test_turn_boundary_gen_prompt(const ChatFormat& qwen, const ChatFormat& inkling) {
    const nlohmann::ordered_json msgs_a = nlohmann::ordered_json::array({
        {{"role", "user"}, {"content", "Summarize notes.txt"}},
        {{"role", "tool"}, {"content", "file contents here"}},
    });
    const nlohmann::ordered_json msgs_s = nlohmann::ordered_json::array({
        {{"role", "user"}, {"content", "Summarize notes.txt"}},
        {{"role", "tool"}, {"content", "file contents here"}},
        {{"role", "user"}, {"content", "Describe your most recent action."}},
    });
    ChatOptions think_on;
    think_on.enable_thinking = true;
    const RenderedPrompt a = qwen.render(msgs_a, nullptr, think_on);
    const RenderedPrompt s = qwen.render(msgs_s, nullptr, think_on);
    SEPPIA_TEST_CHECK(a.gen_prompt_tokens > 0);
    SEPPIA_TEST_CHECK(static_cast<std::size_t>(a.gen_prompt_tokens) < a.ids.size());
    const std::size_t split = a.ids.size() - static_cast<std::size_t>(a.gen_prompt_tokens);
    SEPPIA_TEST_EQ(a.ids[split], *qwen.tokenizer().token_id("<|im_start|>"));
    SEPPIA_TEST_CHECK(split < s.ids.size());
    SEPPIA_TEST_CHECK(std::equal(a.ids.begin(), a.ids.begin() + static_cast<std::ptrdiff_t>(split), s.ids.begin()));

    ChatOptions think_off;
    think_off.enable_thinking = false;
    const RenderedPrompt a_off = qwen.render(msgs_a, nullptr, think_off);
    const RenderedPrompt s_off = qwen.render(msgs_s, nullptr, think_off);
    SEPPIA_TEST_CHECK(a_off.gen_prompt_tokens > a.gen_prompt_tokens);
    const std::size_t split_off = a_off.ids.size() - static_cast<std::size_t>(a_off.gen_prompt_tokens);
    SEPPIA_TEST_EQ(a_off.ids[split_off], *qwen.tokenizer().token_id("<|im_start|>"));
    SEPPIA_TEST_CHECK(split_off < s_off.ids.size());
    SEPPIA_TEST_CHECK(
        std::equal(a_off.ids.begin(), a_off.ids.begin() + static_cast<std::ptrdiff_t>(split_off), s_off.ids.begin()));

    const RenderedPrompt ink_on = inkling.render(msgs_a, nullptr, think_on);
    SEPPIA_TEST_EQ(ink_on.gen_prompt_tokens, 0);
    const RenderedPrompt ink_off = inkling.render(msgs_a, nullptr, think_off);
    SEPPIA_TEST_CHECK(ink_off.gen_prompt_tokens > 0);
    const std::size_t ink_split = ink_off.ids.size() - static_cast<std::size_t>(ink_off.gen_prompt_tokens);
    SEPPIA_TEST_EQ(ink_off.ids[ink_split], *inkling.tokenizer().token_id("<|message_model|>"));
}

void test_python_literal_param_coercion(const ChatFormat& qwen) {
    const OJson tools = OJson::parse(R"([
      {"name": "get_weather", "input_schema": {"type": "object", "properties": {
        "city": {"type": "string"},
        "detailed": {"type": "boolean"},
        "dry_run": {"type": "boolean"},
        "cursor": {"type": ["integer", "null"]},
        "raw_flag": {"type": "string"}
      }}}
    ])");
    StreamOptions opts;
    opts.tools = tools;
    const QwenRun run = run_qwen(
        qwen,
        special_ids(
            qwen,
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nTokyo\n</parameter>\n"
            "<parameter=detailed>\nTrue\n</parameter>\n"
            "<parameter=dry_run>\n False \n</parameter>\n"
            "<parameter=cursor>\nNone\n</parameter>\n"
            "<parameter=raw_flag>\nTrue\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>"),
        false, std::move(opts));
    SEPPIA_TEST_EQ(run.result.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(
        run.result.tool_calls[0].arguments,
        R"({"city":"Tokyo","detailed":true,"dry_run":false,"cursor":null,"raw_flag":"True"})");

    const QwenRun schemaless = run_qwen(
        qwen,
        special_ids(
            qwen,
            "<tool_call>\n<function=ping>\n"
            "<parameter=a>\nTrue\n</parameter>\n"
            "<parameter=b>\nFalse\n</parameter>\n"
            "<parameter=c>\nNone\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>"),
        false);
    SEPPIA_TEST_EQ(schemaless.result.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(schemaless.result.tool_calls[0].arguments, R"({"a":true,"b":false,"c":null})");
}

void test_channel_no_thinking_with_tools() {
    constexpr const char* k_tmpl =
        "{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}"
        "<|message_system|><|content_text|>effort={{ eff }}<|end_message|>"
        "{%- for m in messages -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>{%- endfor -%}";
    const ChatFormat fmt = seppia::test::make_inkling2_chat_format(k_tmpl);
    const OJson msgs = OJson::array({{{"role", "user"}, {"content", "Weather in Tokyo?"}}});
    const OJson tools = OJson::parse(
        R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])");

    ChatOptions off;
    off.enable_thinking = false;

    const RenderedPrompt no_tools = fmt.render(msgs, nullptr, off);
    SEPPIA_TEST_CHECK(no_tools.text.find("effort=none") != std::string::npos);
    SEPPIA_TEST_CHECK(no_tools.text.ends_with("<|message_model|><|content_text|>"));
    SEPPIA_TEST_CHECK(no_tools.prefill_ids == fmt.no_thinking_prefill());

    const RenderedPrompt with_tools = fmt.render(msgs, tools, off);
    SEPPIA_TEST_CHECK(with_tools.text.find("effort=none") != std::string::npos);
    SEPPIA_TEST_CHECK(!with_tools.text.ends_with("<|message_model|><|content_text|>"));
    SEPPIA_TEST_CHECK(with_tools.prefill_ids.empty());

    ChatOptions off_low = off;
    off_low.reasoning_effort = "low";
    const RenderedPrompt explicit_effort = fmt.render(msgs, tools, off_low);
    SEPPIA_TEST_CHECK(explicit_effort.text.find("effort=low") != std::string::npos);
    SEPPIA_TEST_CHECK(explicit_effort.prefill_ids.empty());
}

void test_tool_call_inside_thinking(const ChatFormat& qwen) {
    {
        StreamOptions opts;
        opts.tools = qwen_tools();
        const QwenRun run = run_qwen(
            qwen,
            special_ids(
                qwen,
                "plan first\n<tool_call>\n<function=read>\n"
                "<parameter=filePath>\n/src/a.cpp\n</parameter>\n"
                "</function>\n</tool_call><|im_end|>"),
            true, std::move(opts));
        SEPPIA_TEST_EQ(run.result.reasoning_content, "plan first");
        SEPPIA_TEST_EQ(run.result.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(run.result.tool_calls[0].name, "read");
        SEPPIA_TEST_EQ(run.result.tool_calls[0].arguments, R"({"filePath":"/src/a.cpp"})");
        SEPPIA_TEST_EQ(*run.result.finish_reason, "tool_calls");
        SEPPIA_TEST_CHECK(run.result.reasoning_tokens > 0 && run.result.reasoning_tokens < 15);
    }
    {
        StreamParser p = qwen.parser(qwen_prefill(qwen, true));
        for (const int32_t id : special_ids(
                 qwen,
                 "plan\n<tool_call>\n<function=read>\n</function>\n</tool_call></think>done<|im_end|>")) {
            (void)p.feed(id);
        }
        (void)p.finish();
        const Completion r = p.result();
        SEPPIA_TEST_CHECK(r.tool_calls.empty());
        SEPPIA_TEST_EQ(r.content, "done");
        SEPPIA_TEST_CHECK(r.reasoning_content.find("<tool_call>") != std::string::npos);
    }
    {
        StreamOptions opts;
        opts.tools = qwen_tools();
        StreamParser p = qwen.parser(qwen_prefill(qwen, true), std::move(opts));
        for (const int32_t id : special_ids(
                 qwen,
                 "plan <tool_call>                    <function=read>\n</function>\n</tool_call></think>ok<|im_end|>")) {
            (void)p.feed(id);
        }
        (void)p.finish();
        const Completion r = p.result();
        SEPPIA_TEST_CHECK(r.tool_calls.empty());
        SEPPIA_TEST_EQ(r.content, "ok");
        SEPPIA_TEST_CHECK(r.reasoning_content.find("<tool_call>") != std::string::npos);
    }
}

void test_passthrough_inline_enable_thinking_and_effort_none() {
    static constexpr ChatDialect k_qwen35_like{
        .name = "qwen35-like",
        .framing = ChatFraming::inline_tags,
        .effort_policy = EffortPolicy::passthrough,
        .strip_generation_tags = true,
        .require_template = true,
        .add_generation_prompt = true,
        .normalize_content_parts = true,
        .trim_stream_text = true,
        .probe_token = "<|im_start|>",
        .probe_token_alt = "<|im_end|>",
        .think_open = "<think>",
        .think_close = "</think>",
        .required_stops = {"<|im_end|>"},
        .image_placeholder = "<|image_pad|>",
    };
    static constexpr std::array<std::string_view, 5> k_specials = {
        "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|image_pad|>",
    };
    constexpr std::string_view k_tmpl =
        "{%- for m in messages -%}{{- '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' -}}{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{{- '<|im_start|>assistant\n' -}}"
        "{%- if enable_thinking is defined and enable_thinking is false -%}"
        "{{- '<think>\n\n</think>\n\n' -}}"
        "{%- else -%}"
        "{{- '<think>\n' -}}"
        "{%- endif -%}"
        "{%- endif -%}";
    const ChatFormat fmt = seppia::test::make_chat_format(k_specials, k_tmpl, k_qwen35_like);
    const OJson msgs = OJson::array({{{"role", "user"}, {"content", "2+2?"}}});
    const int32_t think_open_id = *fmt.tokenizer().token_id("<think>");

    {
        ChatOptions opts;
        opts.enable_thinking = true;
        const RenderedPrompt p = fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_CHECK(p.text.ends_with("<|im_start|>assistant\n<think>\n"));
        SEPPIA_TEST_CHECK(p.prefill_ids == std::vector<int32_t>{think_open_id});
    }
    {
        ChatOptions opts;
        opts.enable_thinking = false;
        const RenderedPrompt p = fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_CHECK(p.text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        SEPPIA_TEST_CHECK(p.prefill_ids == fmt.no_thinking_prefill());
    }
    {
        ChatOptions opts;
        opts.enable_thinking = true;
        opts.reasoning_effort = "none";
        const RenderedPrompt p = fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_CHECK(p.text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        SEPPIA_TEST_CHECK(p.prefill_ids == fmt.no_thinking_prefill());
    }
    {
        ChatOptions opts;
        opts.enable_thinking = true;
        opts.reasoning_effort = "low";
        const RenderedPrompt p = fmt.render(msgs, nullptr, opts);
        SEPPIA_TEST_CHECK(p.text.ends_with("<|im_start|>assistant\n<think>\n"));
        SEPPIA_TEST_CHECK(p.prefill_ids == std::vector<int32_t>{think_open_id});
    }
}

}  // namespace

int main() {
    return seppia::test::run("text_stream", [] {
        const ChatFormat fmt = make_test_format();
        test_thinking_and_text(fmt);
        test_split_utf8_and_invalid(fmt);
        test_think_tags(fmt);
        test_tool_calls(fmt);
        test_stop_strings(fmt);
        test_long_stream_stability(fmt);
        test_inkling_tool_edges(fmt);
        const ChatFormat qwen = make_qwen_format();
        test_qwen_special_tool_call(qwen);
        test_qwen_parallel_tool_calls(qwen);
        test_qwen_streaming_deltas(qwen);
        test_qwen_fallbacks(qwen);
        test_qwen_text(qwen);
        test_qwen_render(qwen);
        test_python_literal_param_coercion(qwen);
        test_channel_no_thinking_with_tools();
        test_tool_call_inside_thinking(qwen);
        test_turn_boundary_gen_prompt(qwen, fmt);
        test_custom_chat_dialect();
        test_passthrough_inline_enable_thinking_and_effort_none();
    });
}
