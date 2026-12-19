#include "core/perf.h"
#include "engine/fake.h"
#include "inkling2_chat_fixture.h"
#include "models/common/spec/round.h"
#include "qwen4_chat_fixture.h"
#include "serve/chat.h"
#include "serve/http.h"
#include "serve/openai.h"
#include "serve/protocol.h"
#include "serve/telemetry.h"
#include "serve_test_helpers.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"
#include "text/unicode.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;
using namespace test;

bool bitmask_allows(const std::vector<uint32_t>& words, int32_t token_id) {
    if (token_id < 0) return false;
    const std::size_t idx = static_cast<std::size_t>(token_id >> 5);
    return idx < words.size() && ((words[idx] >> (token_id & 31)) & 1u) != 0u;
}

bool accepts_all(TokenConstraint& c, std::span<const int32_t> ids) {
    for (int32_t id : ids) {
        if (!c.try_accept(id)) return false;
    }
    return true;
}

void test_sampling_params_and_validation() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    const int vocab = static_cast<int>(fmt.tokenizer().vocab_size());
    SEPPIA_TEST_CHECK(vocab > 10);

    TestServer ts(make_reply_cfg("qwen4-spec", fmt, "thought here</think>hello world<|im_end|>"), fmt);

    const Json req = {
        {"model", "qwen4-spec"},
        {"messages", Json::array({{{"role", "developer"}, {"content", "be concise"}},
                                  {{"role", "system"}, {"content", "follow spec"}},
                                  {{"role", "user"}, {"content", "hi"}}})},
        {"temperature", 0.75}, {"top_p", 0.9}, {"top_k", 32}, {"min_p", 0.05},
        {"presence_penalty", 1.25}, {"frequency_penalty", -0.5},
        {"repeat_penalty", 1.15}, {"repeat_last_n", 64},
        {"logit_bias", {{"0", -100}, {"1", 12.5}}}, {"seed", 12345},
        {"max_tokens", 10}, {"max_completion_tokens", 77},
        {"logprobs", false}, {"store", false}, {"modalities", Json::array({"text"})},
        {"user", "u-1"}, {"metadata", {{"trace", "ok"}}}, {"service_tier", "default"},
        {"prompt_cache_key", "k1"}, {"safety_identifier", "s1"},
    };
    const Json body = post_json(ts.cli, "/v1/chat/completions", req);
    SEPPIA_TEST_EQ(body.at("object").get<std::string>(), "chat.completion");
    SEPPIA_TEST_CHECK(body.at("id").is_string() && body.at("created").is_number_integer());
    SEPPIA_TEST_EQ(body.at("model").get<std::string>(), "qwen4-spec");
    SEPPIA_TEST_EQ(body.at("choices").size(), std::size_t{1});
    const Json& c0 = body.at("choices")[0];
    SEPPIA_TEST_EQ(c0.at("index").get<int>(), 0);
    SEPPIA_TEST_CHECK(c0.at("logprobs").is_null());
    SEPPIA_TEST_EQ(c0.at("finish_reason").get<std::string>(), "stop");
    SEPPIA_TEST_EQ(c0.at("message").at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(c0.at("message").at("content").get<std::string>(), "hello world");
    SEPPIA_TEST_EQ(c0.at("message").at("reasoning_content").get<std::string>(), "thought here");
    const Json& u = body.at("usage");
    SEPPIA_TEST_CHECK(u.at("prompt_tokens").get<int>() > 0 && u.at("completion_tokens").get<int>() > 0);
    SEPPIA_TEST_EQ(u.at("total_tokens").get<int>(),
                   u.at("prompt_tokens").get<int>() + u.at("completion_tokens").get<int>());
    SEPPIA_TEST_CHECK(u.at("prompt_tokens_details").contains("cached_tokens"));
    SEPPIA_TEST_CHECK(u.at("completion_tokens_details").at("reasoning_tokens").get<int>() > 0);

    const auto calls = ts.engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    const Sampling& sp = calls[0].sampling;
    SEPPIA_TEST_NEAR(sp.temperature, 0.75f, 1e-5f);
    SEPPIA_TEST_NEAR(sp.top_p, 0.9f, 1e-5f);
    SEPPIA_TEST_CHECK(sp.top_k == 32);
    SEPPIA_TEST_NEAR(sp.min_p, 0.05f, 1e-5f);
    SEPPIA_TEST_NEAR(sp.presence_penalty, 1.25f, 1e-5f);
    SEPPIA_TEST_NEAR(sp.frequency_penalty, -0.5f, 1e-5f);
    SEPPIA_TEST_NEAR(sp.repeat_penalty, 1.15f, 1e-5f);
    SEPPIA_TEST_EQ(sp.repeat_last_n, 64);
    SEPPIA_TEST_EQ(sp.logit_bias.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(sp.seed == uint64_t{12345});
    SEPPIA_TEST_EQ(calls[0].max_new_tokens, 77);

    Json sreq = req;
    sreq["stream"] = true;
    sreq["stream_options"] = {{"include_usage", true}};
    bool saw_done = false;
    const auto chunks =
        parse_openai_sse_chunks(post_raw(ts.cli, "/v1/chat/completions", sreq.dump(), 200).body, saw_done);
    SEPPIA_TEST_CHECK(saw_done && chunks.size() >= 3);
    SEPPIA_TEST_EQ(chunks.front().at("object").get<std::string>(), "chat.completion.chunk");
    SEPPIA_TEST_EQ(chunks.front().at("choices")[0].at("delta").at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_CHECK(chunks.back().at("choices").empty());
    SEPPIA_TEST_CHECK(chunks.back().at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>() > 0);
    SEPPIA_TEST_CHECK(chunks.back().at("usage").at("prompt_tokens_details").contains("cached_tokens"));
    const serve::Json ud = serve::usage_chunk_json("id-u", 1, "m", 50, 10, 20, 4);
    SEPPIA_TEST_EQ(ud.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 20);
    SEPPIA_TEST_EQ(ud.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>(), 4);

    const std::vector<std::pair<Json, const char*>> bad_cases = {
        {{{"model", 123}}, "model"}, {{{"n", 2}}, "n"},
        {{{"temperature", -0.1}}, "temperature"}, {{{"temperature", 2.1}}, "temperature"},
        {{{"top_p", 0.0}}, "top_p"}, {{{"top_p", 1.1}}, "top_p"}, {{{"top_k", -2}}, "top_k"},
        {{{"min_p", -0.01}}, "min_p"}, {{{"min_p", 1.01}}, "min_p"},
        {{{"presence_penalty", -2.1}}, "presence_penalty"}, {{{"presence_penalty", 2.1}}, "presence_penalty"},
        {{{"frequency_penalty", -2.1}}, "frequency_penalty"}, {{{"frequency_penalty", 2.1}}, "frequency_penalty"},
        {{{"repeat_penalty", 0.0}}, "repeat_penalty"}, {{{"repetition_penalty", -1.0}}, "repetition_penalty"},
        {{{"repeat_penalty", 1.1}, {"repetition_penalty", 1.2}}, "repeat_penalty"},
        {{{"repeat_last_n", -2}}, "repeat_last_n"},
        {{{"logit_bias", Json::array()}}, "logit_bias"}, {{{"logit_bias", {{"", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"abc", 1.0}}}}, "logit_bias"}, {{{"logit_bias", {{"-1", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"07", 1.0}}}}, "logit_bias"}, {{{"logit_bias", {{" 5", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"5 ", 1.0}}}}, "logit_bias"}, {{{"logit_bias", {{"5x", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"99999999999999999999999999999", 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{std::to_string(vocab), 1.0}}}}, "logit_bias"},
        {{{"logit_bias", {{"0", true}}}}, "logit_bias"},
        {{{"logit_bias", {{"0", 101.0}}}}, "logit_bias"}, {{{"logit_bias", {{"0", -101.0}}}}, "logit_bias"},
        {{{"logprobs", "yes"}}, "logprobs"},
        {{{"top_logprobs", 21}}, "top_logprobs"}, {{{"top_logprobs", -1}}, "top_logprobs"},
        {{{"top_logprobs", 1.5}}, "top_logprobs"},
        {{{"audio", {{"voice", "alloy"}}}}, "audio"},
        {{{"modalities", Json::array({"text", "audio"})}}, "modalities"},
        {{{"prediction", {{"type", "content"}, {"content", "x"}}}}, "prediction"},
        {{{"web_search_options", Json::object()}}, "web_search_options"},
        {{{"functions", Json::array()}}, "functions"}, {{{"function_call", "auto"}}, "function_call"},
        {{{"store", true}}, "store"},
        {{{"stream", false}, {"stream_options", {{"include_usage", true}}}}, "stream_options"},
        {{{"parallel_tool_calls", "no"}}, "parallel_tool_calls"},
        {{{"seed", 1.5}}, "seed"}, {{{"seed", true}}, "seed"}, {{{"seed", "42"}}, "seed"},
        {{{"max_tokens", 0}}, "max_tokens"}, {{{"max_tokens", -1}}, "max_tokens"},
        {{{"max_tokens", 1.5}}, "max_tokens"}, {{{"max_tokens", true}}, "max_tokens"},
        {{{"max_completion_tokens", 0}}, "max_completion_tokens"},
        {{{"max_completion_tokens", -1}}, "max_completion_tokens"},
        {{{"max_completion_tokens", 1.5}}, "max_completion_tokens"},
        {{{"max_completion_tokens", true}}, "max_completion_tokens"},
        {{{"stop", 123}}, "stop"}, {{{"stop", Json::array({123})}}, "stop"},
    };
    for (const auto& [patch, param] : bad_cases) {
        const Json err = post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-spec", "hi", patch), 400);
        check_openai_error(err, "invalid_request_error", 0, param);
    }

    for (const Json& extra : {
             Json{{"enable_thinking", false}, {"thinking_budget_tokens", 4}},
             Json{{"max_completion_tokens", 8}, {"thinking_budget_tokens", 8}},
         }) {
        (void)post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-spec", "hi", extra));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);
    }
}

void test_tool_choice_and_parallel_tool_calls() {
    const text::ChatFormat qfmt = make_qwen4_chat_format();
    const Json tools = Json::parse(R"([
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}
    ])");
    TestServer qts(make_reply_cfg(
                       "qwen4-tc", qfmt,
                       "</think><tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
                       "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call><|im_end|>"),
                   qfmt);
    const Json base = chat_req("qwen4-tc", "run", {{"tools", tools}});
    const int32_t think_close = *qfmt.tokenizer().token_id("</think>");
    const int32_t tool_open = *qfmt.tokenizer().token_id("<tool_call>");

    {
        Json r = base;
        r["tool_choice"] = "required";
        (void)post_json(qts.cli, "/v1/chat/completions", r);
        const auto c = qts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr && c->try_accept(think_close) && c->is_active());
        const int words = static_cast<int>((qfmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words) && bitmask_allows(mask, tool_open));
        SEPPIA_TEST_CHECK(c->try_accept(tool_open));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(
            *c, qfmt.tokenizer().encode("\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>", true)));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!accepts_all(*c, qfmt.tokenizer().encode("\n<function=unknown>\n</function>\n</tool_call>", true)));
    }
    {
        Json r = base;
        r["tool_choice"] = {{"type", "function"}, {"function", {{"name", "bash"}}}};
        (void)post_json(qts.cli, "/v1/chat/completions", r);
        const auto c = qts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr && c->try_accept(think_close) && c->try_accept(tool_open));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(*c, qfmt.tokenizer().encode("\n<function=bash>\n</function>\n</tool_call>", true)));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!accepts_all(*c, qfmt.tokenizer().encode("\n<function=read>\n</function>\n</tool_call>", true)));
    }
    {
        Json r = base;
        r["parallel_tool_calls"] = false;
        const Json body = post_json(qts.cli, "/v1/chat/completions", r);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        SEPPIA_TEST_CHECK(body.at("choices")[0].at("message").at("content").is_null());
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls").size(), std::size_t{1});
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").get<std::string>(), "read");

        r["stream"] = true;
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(
            post_raw(qts.cli, "/v1/chat/completions", r.dump(), 200).body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(chunks.back().at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        int max_tool_idx = -1;
        for (const Json& ch : chunks) {
            const Json& delta = ch.at("choices")[0].at("delta");
            if (delta.contains("tool_calls")) {
                for (const Json& tc : delta.at("tool_calls")) {
                    max_tool_idx = std::max(max_tool_idx, tc.at("index").get<int>());
                }
            }
        }
        SEPPIA_TEST_EQ(max_tool_idx, 0);
    }
    {
        Json r_none = base;
        r_none["tool_choice"] = "none";
        (void)post_json(qts.cli, "/v1/chat/completions", r_none);
        const auto call_none = qts.engine.calls().back();
        SEPPIA_TEST_CHECK(call_none.sampling.constraint == nullptr);
        (void)post_json(qts.cli, "/v1/chat/completions", {{"model", "qwen4-tc"}, {"messages", base.at("messages")}});
        SEPPIA_TEST_CHECK(call_none.prompt_ids == qts.engine.calls().back().prompt_ids);
    }
    for (const Json& bad : {
             Json{{"model", "qwen4-tc"}, {"messages", base.at("messages")}, {"tools", tools},
                  {"tool_choice", "required"}, {"response_format", {{"type", "json_object"}}}},
             Json{{"model", "qwen4-tc"}, {"messages", base.at("messages")}, {"tools", tools},
                  {"tool_choice", {{"type", "function"}, {"function", {{"name", "missing_fn"}}}}}},
             chat_req("qwen4-tc", "hi", {{"tool_choice", "required"}}),
             Json{{"model", "qwen4-tc"}, {"messages", base.at("messages")}, {"tools", tools}, {"tool_choice", "bogus"}},
         }) {
        (void)post_raw(qts.cli, "/v1/chat/completions", bad.dump(), 400);
    }
    {
        serve::ServerOptions opts;
        opts.structured_outputs = false;
        TestServer ots(make_reply_cfg("qwen4-off", qfmt, ""), qfmt, opts);
        Json r = base;
        r["tool_choice"] = "required";
        (void)post_raw(ots.cli, "/v1/chat/completions", r.dump(), 400);
    }
    {
        const text::ChatFormat ifmt = make_inkling2_test_format();
        std::string reply;
        reply.append(models::inkling2::k_message_model).append(models::inkling2::k_content_invoke_tool_json)
            .append(R"({"name":"read","args":{"path":"a"}})").append(models::inkling2::k_end_message)
            .append(models::inkling2::k_message_model).append(models::inkling2::k_content_invoke_tool_json)
            .append(R"({"name":"bash","args":{"cmd":"ls"}})").append(models::inkling2::k_end_message)
            .append(models::inkling2::k_end_sampling);
        TestServer its(make_reply_cfg("inkling-tc", ifmt, reply), ifmt);
        Json r = base;
        r["model"] = "inkling-tc";
        r["enable_thinking"] = false;
        r["tool_choice"] = {{"type", "function"}, {"function", {{"name", "read"}}}};
        r["parallel_tool_calls"] = false;
        const Json body = post_json(its.cli, "/v1/chat/completions", r);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls").size(), std::size_t{1});
        const auto c = its.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        SEPPIA_TEST_CHECK(accepts_all(
            *c, ifmt.tokenizer().encode(
                    std::string(models::inkling2::k_message_model) +
                        std::string(models::inkling2::k_content_invoke_tool_json) +
                        R"({"name":"read","args":{"path":"a"}})" +
                        std::string(models::inkling2::k_end_message) +
                        std::string(models::inkling2::k_end_sampling),
                    true)));
    }
}

void test_responses_and_anthropic_extensions() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("qwen4-multi", fmt, "think tokens here</think>{\"ok\":true}<|im_end|>"), fmt);

    {
        const Json req = {
            {"model", "qwen4-multi"}, {"input", "hello"}, {"temperature", 0.6}, {"top_p", 0.85},
            {"top_k", 16}, {"min_p", 0.1}, {"presence_penalty", 0.7}, {"frequency_penalty", 0.3},
            {"repeat_penalty", 1.2}, {"repeat_last_n", 32}, {"seed", 99},
            {"stop", Json::array({"STOP"})}, {"parallel_tool_calls", false},
        };
        const Json body = post_json(ts.cli, "/v1/responses", req);
        SEPPIA_TEST_CHECK(body.at("usage").at("input_tokens_details").contains("cached_tokens"));
        SEPPIA_TEST_CHECK(body.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);
        const Sampling sp = ts.engine.calls().back().sampling;
        SEPPIA_TEST_NEAR(sp.min_p, 0.1f, 1e-5f);
        SEPPIA_TEST_NEAR(sp.presence_penalty, 0.7f, 1e-5f);
        SEPPIA_TEST_NEAR(sp.frequency_penalty, 0.3f, 1e-5f);
        SEPPIA_TEST_NEAR(sp.repeat_penalty, 1.2f, 1e-5f);
        SEPPIA_TEST_EQ(sp.repeat_last_n, 32);
        SEPPIA_TEST_CHECK(sp.seed == uint64_t{99});

        Json sreq = req;
        sreq["stream"] = true;
        const auto events = parse_named_sse(post_raw(ts.cli, "/v1/responses", sreq.dump(), 200).body);
        SEPPIA_TEST_CHECK(!events.empty() && events.back().event == "response.completed");
        const Json& u = events.back().data.at("response").at("usage");
        SEPPIA_TEST_CHECK(u.at("input_tokens_details").contains("cached_tokens"));
        SEPPIA_TEST_CHECK(u.at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);
        const serve::Json robj = serve::responses_object_json(
            "id-r", 1, "m", text::Completion{"t", "ok", {}, "stop", std::nullopt, 5}, 40, 12, "completed", 15);
        SEPPIA_TEST_EQ(robj.at("usage").at("input_tokens_details").at("cached_tokens").get<int>(), 15);
        SEPPIA_TEST_EQ(robj.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>(), 5);
    }
    {
        const Json req = chat_req("qwen4-multi", "hello", {
            {"max_tokens", 128},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 3}}},
            {"output_config", {{"format", {{"type", "json_schema"},
                {"schema", {{"type", "object"}, {"properties", {{"ok", {{"type", "boolean"}}}}}}}}}}},
            {"min_p", 0.08}, {"presence_penalty", 0.5}, {"seed", 77},
        });
        const Json body = post_json(ts.cli, "/v1/messages", req);
        SEPPIA_TEST_CHECK(body.at("usage").contains("cache_read_input_tokens"));
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);

        const int32_t tok_a = fmt.tokenizer().encode("a", false)[0];
        const int32_t think_close = *fmt.tokenizer().token_id("</think>");
        std::vector<int32_t> close_seq;
        if (!text::k_default_thinking_close_note.empty()) {
            close_seq = fmt.tokenizer().encode(
                "\n\n" + std::string(text::k_default_thinking_close_note), false);
        }
        close_seq.push_back(think_close);
        const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);

        SEPPIA_TEST_CHECK(!c->is_active() && c->try_accept(tok_a) && c->try_accept(tok_a));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(c->try_accept(tok_a) && c->is_active() && c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bitmask_allows(mask, close_seq[0]) && !bitmask_allows(mask, tok_a) &&
                          !c->try_accept(tok_a));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!c->is_active() && c->try_accept(tok_a) && c->is_active());
        SEPPIA_TEST_CHECK(accepts_all(*c, close_seq) && c->is_active());
        SEPPIA_TEST_CHECK(accepts_all(*c, fmt.tokenizer().encode("{\"ok\":true}<|im_end|>", true)));

        Json sreq = req;
        sreq["stream"] = true;
        bool saw_cache = false;
        for (const auto& ev : parse_named_sse(post_raw(ts.cli, "/v1/messages", sreq.dump(), 200).body)) {
            if (ev.event == "message_delta" && ev.data.at("usage").contains("cache_read_input_tokens")) {
                saw_cache = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_cache);

        for (const Json& bad_val : {Json(0), Json(-5), Json(1.5), Json("10")}) {
            Json bad_bt = req;
            bad_bt["thinking"] = {{"type", "enabled"}, {"budget_tokens", bad_val}};
            (void)post_raw(ts.cli, "/v1/messages", bad_bt.dump(), 400);
        }
        Json huge_bt = req;
        huge_bt["thinking"] = {{"type", "enabled"}, {"budget_tokens", 1e30}};
        (void)post_raw(ts.cli, "/v1/messages", huge_bt.dump(), 200);
    }
    {
        TestServer tts(make_reply_cfg(
                           "qwen4-anth-tc", fmt,
                           "</think><tool_call>\n<function=f1>\n</function>\n</tool_call>"
                           "<tool_call>\n<function=f2>\n</function>\n</tool_call><|im_end|>"),
                       fmt);
        const Json req = chat_req("qwen4-anth-tc", "call", {
            {"max_tokens", 64},
            {"tools", Json::array({{{"name", "f1"}, {"input_schema", {{"type", "object"}}}},
                                   {{"name", "f2"}, {"input_schema", {{"type", "object"}}}}})},
            {"tool_choice", {{"type", "auto"}, {"disable_parallel_tool_use", true}}},
        });
        const Json body = post_json(tts.cli, "/v1/messages", req);
        int tool_use_count = 0;
        for (const Json& blk : body.at("content")) {
            if (blk.at("type") == "tool_use") ++tool_use_count;
        }
        SEPPIA_TEST_EQ(tool_use_count, 1);
        SEPPIA_TEST_EQ(body.at("stop_reason").get<std::string>(), "tool_use");
    }
}

void test_cors_preflight_with_api_key() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        serve::ServerOptions opts;
        opts.api_key = "secret-key";
        opts.cors_origin = "*";
        TestServer ts(make_reply_cfg("cors-test", fmt, ""), fmt, opts);
        const auto pre = ts.cli.Options("/v1/chat/completions");
        SEPPIA_TEST_CHECK(pre != nullptr && pre->status == 204);
        SEPPIA_TEST_EQ(pre->get_header_value("Access-Control-Allow-Origin"), std::string("*"));
        SEPPIA_TEST_CHECK(pre->get_header_value("Access-Control-Allow-Methods").find("OPTIONS") != std::string::npos);
        SEPPIA_TEST_CHECK(pre->get_header_value("Access-Control-Allow-Headers").find("Authorization") != std::string::npos);
        const auto get = get_raw(ts.cli, "/v1/models", 200, {{"Authorization", "Bearer secret-key"}});
        SEPPIA_TEST_EQ(get.get_header_value("Access-Control-Allow-Origin"), std::string("*"));
    }
    {
        serve::ServerOptions off_opts;
        off_opts.cors_origin = "";
        TestServer ots(make_reply_cfg("cors-off", fmt, ""), fmt, off_opts);
        const auto off_pre = ots.cli.Options("/v1/chat/completions");
        SEPPIA_TEST_CHECK(off_pre != nullptr && off_pre->status == 405);
    }
    {
        FakeEngine eng(FakeConfig{});
        auto router = make_single_model_router(eng, fmt);
        for (const std::string& bad : {std::string("*\r\nX-Injected: 1"), std::string("https://a\nb"),
                                       std::string("https://a") + '\0' + "b"}) {
            serve::ServerOptions bad_opts;
            bad_opts.cors_origin = bad;
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad_opts), std::invalid_argument);
        }
    }
}

void test_stop_length_errors_and_response_format() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    serve::ServerOptions opts;
    opts.api_key = "k-secret";
    TestServer ts(make_reply_cfg("qwen4-contract", fmt, "</think>alpha beta END gamma delta epsilon<|im_end|>"),
                  fmt, opts);
    const httplib::Headers auth{{"Authorization", "Bearer k-secret"}};

    for (const Json& stop_val : {Json("END"), Json::array({"ZZZ", "END"})}) {
        const Json req = chat_req("qwen4-contract", "go", {{"stop", stop_val}});
        const Json body = post_json(ts.cli, "/v1/chat/completions", req, 200, auth);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("content").get<std::string>(), "alpha beta");

        Json sreq = req;
        sreq["stream"] = true;
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(
            post_raw(ts.cli, "/v1/chat/completions", sreq.dump(), 200, auth).body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        std::string streamed;
        for (const Json& ch : chunks) {
            const Json& delta = ch.at("choices")[0].at("delta");
            if (delta.contains("content") && delta.at("content").is_string()) {
                streamed += delta.at("content").get<std::string>();
            }
        }
        SEPPIA_TEST_EQ(streamed, "alpha beta");
        SEPPIA_TEST_EQ(chunks.back().at("choices")[0].at("finish_reason").get<std::string>(), "stop");
    }

    for (const char* cap_key : {"max_completion_tokens", "max_tokens"}) {
        const Json req = chat_req("qwen4-contract", "go", {{cap_key, 2}});
        SEPPIA_TEST_EQ(post_json(ts.cli, "/v1/chat/completions", req, 200, auth)
                           .at("choices")[0].at("finish_reason").get<std::string>(),
                       "length");
        Json sreq = req;
        sreq["stream"] = true;
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(
            post_raw(ts.cli, "/v1/chat/completions", sreq.dump(), 200, auth).body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(chunks.back().at("choices")[0].at("finish_reason").get<std::string>(), "length");
    }

    for (const std::string& raw : {
             Json{{"model", "qwen4-contract"}, {"messages", Json::array()}}.dump(),
             Json{{"model", "qwen4-contract"}}.dump(),
             Json{{"model", "qwen4-contract"}, {"messages", "not-an-array"}}.dump(),
             std::string("{not json"),
         }) {
        check_openai_error(Json::parse(post_raw(ts.cli, "/v1/chat/completions", raw, 400, auth).body),
                           "invalid_request_error", 400);
    }
    check_openai_error(get_json(ts.cli, "/v1/does-not-exist", 404, auth), "not_found_error", 404);
    check_openai_error(Json::parse(post_raw(ts.cli, "/v1/does-not-exist", "{}", 404, auth).body), "not_found_error", 404);
    check_openai_error(get_json(ts.cli, "/v1/models", 401), "authentication_error", 401);
    check_openai_error(
        Json::parse(post_raw(ts.cli, "/v1/chat/completions", "{}", 401, {{"Authorization", "Bearer wrong"}}).body),
        "authentication_error", 401);

    const int32_t think_close = *fmt.tokenizer().token_id("</think>");
    {
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-contract", "json", {{"response_format", {{"type", "text"}}}}), 200, auth);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);
    }
    {
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-contract", "json", {{"response_format", {{"type", "json_object"}}}}), 200, auth);
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr && c->try_accept(think_close));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(*c, fmt.tokenizer().encode(R"({"k":1}<|im_end|>)", true)));
        c->rollback_to(mark);
        const auto bad_toks = fmt.tokenizer().encode("plain text", false);
        SEPPIA_TEST_CHECK(!bad_toks.empty() && !c->try_accept(bad_toks[0]));
    }
    {
        const Json rf = {
            {"type", "json_schema"},
            {"json_schema", {{"name", "ans"}, {"strict", true},
                {"schema", {{"type", "object"}, {"properties", {{"ok", {{"type", "boolean"}}}}},
                            {"required", Json::array({"ok"})}, {"additionalProperties", false}}}}},
        };
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-contract", "json", {{"response_format", rf}}), 200, auth);
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr && c->try_accept(think_close));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(accepts_all(*c, fmt.tokenizer().encode(R"({"ok":true}<|im_end|>)", true)));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!accepts_all(*c, fmt.tokenizer().encode(R"({"ok":123}<|im_end|>)", true)));
    }
    for (const Json& bad_rf : {
             Json("json_object"), Json{{"type", "xml"}},
             Json{{"type", "json_schema"}, {"json_schema", {{"name", "missing_schema"}}}},
         }) {
        check_openai_error(post_json(ts.cli, "/v1/chat/completions",
                                     chat_req("qwen4-contract", "json", {{"response_format", bad_rf}}), 400, auth),
                           "invalid_request_error", 400, "response_format");
    }
    {
        serve::ServerOptions off_opts;
        off_opts.structured_outputs = false;
        TestServer ots(make_reply_cfg("qwen4-so-off", fmt, ""), fmt, off_opts);
        for (const Json& rf : {
                 Json{{"type", "json_object"}},
                 Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", {{"type", "object"}}}}}},
             }) {
            check_openai_error(post_json(ots.cli, "/v1/chat/completions",
                                         chat_req("qwen4-so-off", "json", {{"response_format", rf}}), 400),
                               "invalid_request_error", 400, "response_format");
        }
    }
}

void test_chat_completions_timings() {
    {
        GenerateStats st{};
        st.prompt_tokens = 250; st.reused_tokens = 200; st.generated_tokens = 21;
        st.prefill_s = 0.05; st.decode_s = 0.2;
        const serve::Json t = serve::timings_json(st);
        SEPPIA_TEST_EQ(t.at("cache_n").get<int>(), 200);
        SEPPIA_TEST_EQ(t.at("prompt_n").get<int>(), 50);
        SEPPIA_TEST_NEAR(t.at("prompt_ms").get<double>(), 50.0, 1e-6);
        SEPPIA_TEST_NEAR(t.at("prompt_per_token_ms").get<double>(), 1.0, 1e-6);
        SEPPIA_TEST_NEAR(t.at("prompt_per_second").get<double>(), 1000.0, 1e-6);
        SEPPIA_TEST_EQ(t.at("predicted_n").get<int>(), 21);
        SEPPIA_TEST_NEAR(t.at("predicted_ms").get<double>(), 200.0, 1e-6);
        SEPPIA_TEST_NEAR(t.at("predicted_per_token_ms").get<double>(), 10.0, 1e-6);
        SEPPIA_TEST_NEAR(t.at("predicted_per_second").get<double>(), 100.0, 1e-6);
        SEPPIA_TEST_CHECK(!t.contains("spec_rounds") && !t.contains("draft_n_accepted"));
    }
    {
        GenerateStats st{};
        st.prompt_tokens = 10; st.reused_tokens = 99; st.generated_tokens = 1;
        st.prefill_s = 0.0; st.decode_s = 0.02; st.spec_rounds = 4; st.spec_accepted_tokens = 11;
        const serve::Json t = serve::timings_json(st);
        SEPPIA_TEST_EQ(t.at("cache_n").get<int>(), 10);
        SEPPIA_TEST_EQ(t.at("prompt_n").get<int>(), 0);
        SEPPIA_TEST_NEAR(t.at("prompt_ms").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_NEAR(t.at("prompt_per_token_ms").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_NEAR(t.at("prompt_per_second").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_EQ(t.at("predicted_n").get<int>(), 1);
        SEPPIA_TEST_NEAR(t.at("predicted_per_second").get<double>(), 50.0, 1e-6);
        SEPPIA_TEST_EQ(t.at("spec_rounds").get<int>(), 4);
        SEPPIA_TEST_EQ(t.at("draft_n_accepted").get<int>(), 11);
    }
    {
        const serve::Json t = serve::timings_json(GenerateStats{});
        SEPPIA_TEST_NEAR(t.at("prompt_per_second").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_NEAR(t.at("predicted_per_second").get<double>(), 0.0, 1e-9);
    }

    const text::ChatFormat fmt = make_qwen4_chat_format();
    FakeConfig cfg = make_reply_cfg("qwen4-timings", fmt, "</think>one two three four<|im_end|>");
    cfg.token_delay_s = 0.002;
    TestServer ts(std::move(cfg), fmt);

    const Json b1 = post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-timings", "hello"));
    const Json& t1 = b1.at("timings");
    SEPPIA_TEST_EQ(t1.at("cache_n").get<int>(), 0);
    SEPPIA_TEST_EQ(t1.at("prompt_n").get<int>(), b1.at("usage").at("prompt_tokens").get<int>());
    SEPPIA_TEST_EQ(t1.at("predicted_n").get<int>(), b1.at("usage").at("completion_tokens").get<int>());
    SEPPIA_TEST_CHECK(t1.at("prompt_ms").get<double>() >= 0.0 && t1.at("predicted_ms").get<double>() > 0.0 &&
                      t1.at("predicted_per_second").get<double>() > 0.0 && !t1.contains("spec_rounds"));

    const Json req_su = {
        {"model", "qwen4-timings"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hello"}},
                                  {{"role", "assistant"}, {"content", "one two three four"}},
                                  {{"role", "user"}, {"content", "again"}}})},
        {"stream", true}, {"stream_options", {{"include_usage", true}}},
    };
    bool saw_done = false;
    const auto chunks1 = parse_openai_sse_chunks(
        post_raw(ts.cli, "/v1/chat/completions", req_su.dump(), 200).body, saw_done);
    SEPPIA_TEST_CHECK(saw_done && chunks1.size() >= 3);
    for (std::size_t i = 0; i + 1 < chunks1.size(); ++i) SEPPIA_TEST_CHECK(!chunks1[i].contains("timings"));
    const Json& last1 = chunks1.back();
    SEPPIA_TEST_CHECK(last1.at("choices").empty() && last1.contains("usage") && last1.contains("timings"));
    SEPPIA_TEST_EQ(last1.at("timings").at("cache_n").get<int>() + last1.at("timings").at("prompt_n").get<int>(),
                   last1.at("usage").at("prompt_tokens").get<int>());
    SEPPIA_TEST_EQ(last1.at("timings").at("predicted_n").get<int>(),
                   last1.at("usage").at("completion_tokens").get<int>());
    SEPPIA_TEST_CHECK(last1.at("timings").at("predicted_per_second").get<double>() > 0.0);

    const auto chunks2 = parse_openai_sse_chunks(
        post_raw(ts.cli, "/v1/chat/completions",
                 chat_req("qwen4-timings", "plain stream", {{"stream", true}}).dump(), 200).body,
        saw_done);
    SEPPIA_TEST_CHECK(saw_done && chunks2.size() >= 2);
    for (std::size_t i = 0; i + 1 < chunks2.size(); ++i) SEPPIA_TEST_CHECK(!chunks2[i].contains("timings"));
    const Json& last2 = chunks2.back();
    SEPPIA_TEST_EQ(last2.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
    SEPPIA_TEST_CHECK(last2.at("timings").is_object() && last2.at("timings").at("prompt_n").get<int>() > 0 &&
                      last2.at("timings").at("predicted_n").get<int>() > 0 &&
                      last2.at("timings").at("predicted_per_second").get<double>() > 0.0);
}

void test_anthropic_branch_checkpoint_split() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("qwen4-branch", fmt, "</think>ok<|im_end|>"), fmt);

    const Json tools = Json::array({{{"name", "read_file"}, {"description", "Read file"},
        {"input_schema", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}},
                          {"required", Json::array({"path"})}}}}});
    const Json tool_res = {{"type", "tool_result"}, {"tool_use_id", "toolu_01"}, {"content", "body"}};
    const Json base = {
        {"model", "qwen4-branch"}, {"max_tokens", 8}, {"system", "You are a coding agent."}, {"tools", tools},
        {"messages", Json::array({
            {{"role", "user"}, {"content", "Summarize notes.txt"}},
            {{"role", "assistant"}, {"content", Json::array({{{"type", "tool_use"}, {"id", "toolu_01"},
                                                              {"name", "read_file"}, {"input", {{"path", "notes.txt"}}}}})}},
        })},
    };
    Json req_a = base;
    req_a["messages"].push_back({{"role", "user"}, {"content", Json::array({tool_res})}});
    Json req_s = base;
    req_s["messages"].push_back({{"role", "user"},
                                 {"content", Json::array({tool_res, {{"type", "text"}, {"text", "Describe your action."}}})}});
    (void)post_json(ts.cli, "/v1/messages", req_a);
    (void)post_json(ts.cli, "/v1/messages", req_s);

    const auto calls = ts.engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{2});
    const auto& ca = calls[0];
    const auto& cs = calls[1];
    SEPPIA_TEST_CHECK(ca.checkpoint_split_count == 1 && ca.checkpoint_splits[0] > 0 &&
                      static_cast<std::size_t>(ca.checkpoint_splits[0]) < ca.prompt_ids.size() &&
                      static_cast<std::size_t>(ca.checkpoint_splits[0]) < cs.prompt_ids.size());
    SEPPIA_TEST_CHECK(std::equal(ca.prompt_ids.begin(),
                                 ca.prompt_ids.begin() + static_cast<std::ptrdiff_t>(ca.checkpoint_splits[0]),
                                 cs.prompt_ids.begin()));
}

void test_context_length_exceeded_message() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    TestServer ts(make_reply_cfg("ctx-err", fmt, "", 256), fmt);
    const Json err = post_json(ts.cli, "/v1/chat/completions", chat_req("ctx-err", std::string(1200, 'a')), 400);
    const std::string msg = err.at("error").at("message").get<std::string>();
    SEPPIA_TEST_CHECK(msg.find("maximum context length") != std::string::npos);
    SEPPIA_TEST_CHECK(msg.find("context_length_exceeded") != std::string::npos);
}

void test_logprobs_suite() {
    const text::ChatFormat fmt = make_qwen4_chat_format();

    {
        TestServer ts(make_reply_cfg("qwen4-lp", fmt, "hello world"), fmt);
        const Json b1 = post_json(ts.cli, "/v1/chat/completions",
                                  chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"logprobs", true}}));
        const Json& lp = b1.at("choices")[0].at("logprobs");
        SEPPIA_TEST_CHECK(!lp.is_null() && lp.at("content").is_array() && !lp.at("content").empty());
        const Json& first = lp.at("content")[0];
        SEPPIA_TEST_CHECK(first.at("logprob").is_number() && first.at("token").is_string() &&
                          first.at("bytes").is_array() && first.at("top_logprobs").is_array());

        const Json b2 = post_json(ts.cli, "/v1/chat/completions",
                                  chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"logprobs", true}, {"top_logprobs", 3}}));
        const Json& tops = b2.at("choices")[0].at("logprobs").at("content")[0].at("top_logprobs");
        SEPPIA_TEST_CHECK(tops.is_array() && tops.size() <= 3);
        for (const Json& t : tops) {
            SEPPIA_TEST_CHECK(t.at("token").is_string() && t.at("logprob").is_number() && t.at("bytes").is_array());
        }

        const Json b3 = post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-lp", "hi", {{"max_tokens", 4}}));
        SEPPIA_TEST_CHECK(b3.at("choices")[0].at("logprobs").is_null());

        const Json stream_lp = collect_stream_logprobs(
            post_raw(ts.cli, "/v1/chat/completions",
                     chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"stream", true}, {"logprobs", true}}).dump(), 200)
                .body);
        SEPPIA_TEST_CHECK(!stream_lp.empty());

        for (bool stream_out : {false, true}) {
            for (const Json& extra : {
                     Json{{"max_tokens", 4}, {"logprobs", true}, {"top_logprobs", 0}},
                     Json{{"max_tokens", 4}, {"logprobs", true}},
                 }) {
                Json r = chat_req("qwen4-lp", "hi", extra);
                if (stream_out) r["stream"] = true;
                const std::string raw = post_raw(ts.cli, "/v1/chat/completions", r.dump(), 200).body;
                const Json content = stream_out ? collect_stream_logprobs(raw)
                                                : Json::parse(raw).at("choices")[0].at("logprobs").at("content");
                SEPPIA_TEST_CHECK(!content.empty());
                for (const Json& entry : content) {
                    SEPPIA_TEST_CHECK(entry.at("top_logprobs").empty() && entry.at("logprob").is_number());
                }
            }
        }

        const std::vector<std::pair<Json, const char*>> bad_lp = {
            {{{"top_logprobs", 5}}, "top_logprobs"},
            {{{"top_logprobs", 0}}, "top_logprobs"},
            {{{"logprobs", false}, {"top_logprobs", 5}}, "top_logprobs"},
            {{{"logprobs", false}, {"top_logprobs", 0}}, "top_logprobs"},
            {{{"top_logprobs", 1.5}}, "top_logprobs"},
            {{{"top_logprobs", true}}, "top_logprobs"},
            {{{"top_logprobs", -1}}, "top_logprobs"},
            {{{"top_logprobs", 21}}, "top_logprobs"},
            {{{"logprobs", "true"}}, "logprobs"},
        };
        for (const auto& [patch, param] : bad_lp) {
            check_openai_error(post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-lp", "hi", patch), 400),
                               "invalid_request_error", 0, param);
        }
        const Json null_ok = post_json(
            ts.cli, "/v1/chat/completions",
            chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"logprobs", nullptr}, {"top_logprobs", nullptr}}));
        SEPPIA_TEST_CHECK(null_ok.at("choices")[0].at("logprobs").is_null());

        ts.engine.set_supports_logprobs(false);
        const Json no_err = post_json(ts.cli, "/v1/chat/completions",
                                      chat_req("qwen4-lp", "hi", {{"max_tokens", 4}, {"logprobs", true}}), 400);
        SEPPIA_TEST_EQ(no_err.at("error").at("param").get<std::string>(), "logprobs");
        SEPPIA_TEST_CHECK(no_err.at("error").at("message").get<std::string>().find("not supported") != std::string::npos);
    }

    {
        int32_t bad_token = -1;
        for (std::size_t id = 0; id < fmt.tokenizer().vocab_size(); ++id) {
            const std::string_view raw = fmt.tokenizer().token_bytes_view(static_cast<int32_t>(id));
            if (!raw.empty() && text::unicode::utf8_lossy(raw) != std::string(raw)) {
                bad_token = static_cast<int32_t>(id);
                break;
            }
        }
        SEPPIA_TEST_CHECK(bad_token >= 0);
        const std::string raw_bytes(fmt.tokenizer().token_bytes_view(bad_token));
        FakeConfig cfg = make_reply_cfg("qwen4-lpbytes", fmt, "");
        cfg.responder = [&](const Prompt&) {
            auto ids = fmt.tokenizer().encode("hello", true);
            ids.push_back(bad_token);
            return ids;
        };
        TestServer ts(std::move(cfg), fmt);
        const Json content =
            post_json(ts.cli, "/v1/chat/completions",
                      chat_req("qwen4-lpbytes", "hi", {{"max_tokens", 8}, {"logprobs", true}, {"top_logprobs", 2}}))
                .at("choices")[0].at("logprobs").at("content");
        SEPPIA_TEST_CHECK(!content.empty());
        const Json& last = content.back();
        SEPPIA_TEST_CHECK(last.at("token") == text::unicode::utf8_lossy(raw_bytes));
        SEPPIA_TEST_CHECK(last.at("token").get<std::string>().find("\uFFFD") != std::string::npos);
        Json expect_bytes = Json::array();
        for (char c : raw_bytes) expect_bytes.push_back(static_cast<int>(static_cast<unsigned char>(c)));
        SEPPIA_TEST_EQ(last.at("bytes").dump(), expect_bytes.dump());
    }

    {
        FakeConfig cfg = make_reply_cfg("qwen4-lperr", fmt, "");
        cfg.responder = [](const Prompt&) -> std::vector<int32_t> {
            throw std::runtime_error("capture init failed");
        };
        TestServer ts(std::move(cfg), fmt);
        const Json err = post_json(ts.cli, "/v1/chat/completions",
                                   chat_req("qwen4-lperr", "hi", {{"max_tokens", 4}, {"logprobs", true}}), 500);
        SEPPIA_TEST_CHECK(err.at("error").at("message").get<std::string>().find("capture init failed") != std::string::npos);
    }

    {
        const auto stop_ids = fmt.stop_ids();
        SEPPIA_TEST_CHECK(!stop_ids.empty());
        FakeConfig cfg = make_reply_cfg("qwen4-lpstop", fmt, "");
        cfg.responder = [&](const Prompt&) {
            auto ids = fmt.tokenizer().encode("hello world", true);
            ids.push_back(stop_ids.front());
            ids.push_back(fmt.tokenizer().encode("extra", true).front());
            return ids;
        };
        TestServer ts(std::move(cfg), fmt);
        const Json base = chat_req("qwen4-lpstop", "hi", {{"max_tokens", 8}, {"logprobs", true}, {"top_logprobs", 2}});
        const Json content_ns = post_json(ts.cli, "/v1/chat/completions", base).at("choices")[0].at("logprobs").at("content");
        Json sreq = base;
        sreq["stream"] = true;
        const Json content_st =
            collect_stream_logprobs(post_raw(ts.cli, "/v1/chat/completions", sreq.dump(), 200).body);
        SEPPIA_TEST_EQ(content_st.size(), content_ns.size());
        for (std::size_t i = 0; i < content_ns.size(); ++i) SEPPIA_TEST_EQ(content_st[i].dump(), content_ns[i].dump());
        for (const Json& entry : content_ns) SEPPIA_TEST_CHECK(entry.at("token").get<std::string>() != "</think>");
    }

    {
        const auto alpha = fmt.tokenizer().encode("alpha", true);
        SEPPIA_TEST_CHECK(!alpha.empty());
        std::vector<int32_t> sampled;
        FakeConfig cfg = make_reply_cfg("qwen4-lp-sampled", fmt, "");
        cfg.responder = [&](const Prompt&) {
            sampled = fmt.tokenizer().encode("hello world", true);
            return sampled;
        };
        cfg.logprob_fn = [alpha](int32_t tok, int top_k) {
            TokenLogprob row;
            row.token_id = tok;
            row.logprob = -1.50f;
            if (top_k > 0) row.top.push_back(TokenLogprob::Alt{alpha.front(), -0.10f});
            return row;
        };
        TestServer ts(std::move(cfg), fmt);
        const Json base = chat_req("qwen4-lp-sampled", "hi", {{"max_tokens", 4}, {"logprobs", true}, {"top_logprobs", 1}});
        for (bool stream_out : {false, true}) {
            sampled.clear();
            Json req = base;
            if (stream_out) req["stream"] = true;
            const std::string raw = post_raw(ts.cli, "/v1/chat/completions", req.dump(), 200).body;
            Json content;
            if (!stream_out) {
                const Json body = Json::parse(raw);
                SEPPIA_TEST_CHECK(body.at("choices")[0].at("message").contains("content"));
                content = body.at("choices")[0].at("logprobs").at("content");
            } else {
                content = collect_stream_logprobs(raw);
            }
            SEPPIA_TEST_CHECK(sampled.size() >= 4);
            SEPPIA_TEST_EQ(content.size(), std::size_t{4});
            const std::string alpha_tok = text::unicode::utf8_lossy(fmt.tokenizer().token_bytes_view(alpha.front()));
            for (std::size_t i = 0; i < content.size(); ++i) {
                SEPPIA_TEST_EQ(content[i].at("token"),
                               text::unicode::utf8_lossy(fmt.tokenizer().token_bytes_view(sampled[i])));
                SEPPIA_TEST_NEAR(content[i].at("logprob").get<float>(), -1.50f, 1e-4f);
                SEPPIA_TEST_EQ(content[i].at("top_logprobs").size(), std::size_t{1});
                const Json& top = content[i].at("top_logprobs")[0];
                SEPPIA_TEST_EQ(top.at("token"), alpha_tok);
                SEPPIA_TEST_CHECK(top.at("token") != content[i].at("token"));
                SEPPIA_TEST_NEAR(top.at("logprob").get<float>(), -0.10f, 1e-4f);
                SEPPIA_TEST_CHECK(top.at("logprob") > content[i].at("logprob"));
            }
        }
    }
}

class ConstraintDrivingEngine final : public Engine {
  public:
    ConstraintDrivingEngine(const text::ChatFormat& fmt, bool rollback_before_commit, bool commit_loop)
        : fmt_(fmt), rollback_before_commit_(rollback_before_commit), commit_loop_(commit_loop) {}

    std::string_view model_id() const noexcept override { return "qwen4-loop-drive"; }
    int max_ctx_tokens() const noexcept override { return 8192; }
    bool has_vision() const noexcept override { return false; }
    LiveStats live_stats() const override { return {}; }

    std::string last_warnings() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_warnings_;
    }

    GenerateStats generate(const Prompt& prompt, int, const Sampling& sampling, std::span<const int32_t>,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
                           const std::function<void(int, int)>&,
                           const std::function<void(std::span<const TokenLogprob>)>&,
                           const std::function<void(int, int)>&) override {
        perf::state().reset_request();
        const text::Tokenizer& tok = fmt_.tokenizer();
        const int32_t think_close = *tok.token_id("</think>");
        const int32_t im_end = *tok.token_id("<|im_end|>");
        std::vector<int32_t> pool;
        for (int32_t id = 0; id < static_cast<int32_t>(tok.vocab_size()) && pool.size() < 16; ++id) {
            if (!tok.is_special(id) && !tok.is_added(id)) pool.push_back(id);
        }
        std::vector<int32_t> out;
        if (sampling.constraint != nullptr) {
            TokenConstraint& c = *sampling.constraint;
            auto push = [&](int32_t id) { SEPPIA_TEST_CHECK(c.try_accept(id)); out.push_back(id); };
            std::vector<int32_t> close_seq =
                tok.encode("\n\n" + std::string(text::k_default_thinking_loop_note), false);
            close_seq.push_back(think_close);
            for (int i = 0; i < 8; ++i) push(pool[static_cast<std::size_t>(i)]);
            for (int i = 0; i < 7; ++i) push(pool[static_cast<std::size_t>(i)]);
            if (rollback_before_commit_) {
                const int mark = c.checkpoint();
                SEPPIA_TEST_CHECK(c.try_accept(pool[7]));
                for (int32_t id : close_seq) SEPPIA_TEST_CHECK(c.try_accept(id));
                c.rollback_to(mark);
            }
            push(commit_loop_ ? pool[7] : pool[12]);
            if (commit_loop_) {
                for (int32_t id : close_seq) push(id);
            } else {
                push(think_close);
            }
            for (int32_t id : tok.encode("done", false)) push(id);
            out.push_back(im_end);
        } else {
            out = tok.encode("</think>done<|im_end|>", true);
        }
        if (on_tokens) (void)on_tokens(out);
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_warnings_ = perf::state().format_warnings();
        }
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        st.generated_tokens = static_cast<int>(out.size());
        return st;
    }

  private:
    const text::ChatFormat& fmt_;
    bool rollback_before_commit_ = false;
    bool commit_loop_ = false;
    mutable std::mutex mu_;
    std::string last_warnings_;
};

void test_thinking_answer_reserve_and_loop_guard() {
    struct BudgetCase {
        int max_tok;
        std::optional<int> req;
        int reserve;
        bool has_tools;
        int expect;
    };
    for (const BudgetCase& tc : {
             BudgetCase{0, std::nullopt, 512, false, 0},
             {1, std::nullopt, 512, false, 0},
             {2, std::nullopt, 512, false, 0},
             {7, std::nullopt, 512, false, 0},
             {8, std::nullopt, 512, false, 4},
             {16, std::nullopt, 512, false, 8},
             {32, std::nullopt, 512, false, 16},
             {64, std::nullopt, 512, false, 32},
             {128, std::nullopt, 512, false, 64},
             {256, std::nullopt, 512, false, 171},
             {512, std::nullopt, 512, false, 342},
             {600, std::nullopt, 512, false, 400},
             {1024, std::nullopt, 256, false, 768},
             {1024, std::nullopt, 512, false, 683},
             {2048, std::nullopt, 512, false, 1536},
             {2048, std::nullopt, 0, false, 0},
             {3072, std::nullopt, 512, false, 2560},
             {4096, std::nullopt, 512, false, 3584},
             {4096, std::nullopt, 2000, false, 2731},
             {4096, std::nullopt, 0, false, 0},
             {256, 100, 512, false, 100},
             {256, 256, 512, false, 0},
             {256, 500, 512, false, 0},
             {256, 0, 512, false, 0},
             {256, -4, 512, false, 0},
             {0, std::nullopt, 512, true, 0},
             {7, std::nullopt, 512, true, 0},
             {8, std::nullopt, 512, true, 4},
             {16, std::nullopt, 512, true, 8},
             {64, std::nullopt, 512, true, 32},
             {256, std::nullopt, 512, true, 171},
             {512, std::nullopt, 512, true, 342},
             {1024, std::nullopt, 512, true, 683},
             {1536, std::nullopt, 512, true, 1024},
             {2048, std::nullopt, 512, true, 1366},
             {3072, std::nullopt, 512, true, 2048},
             {4096, std::nullopt, 512, true, 3072},
             {8192, std::nullopt, 512, true, 7168},
             {4096, std::nullopt, 2000, true, 2731},
             {6000, std::nullopt, 2000, true, 4000},
             {3072, std::nullopt, 0, true, 0},
             {3072, 2800, 512, true, 2800},
             {3072, 3072, 512, true, 0},
             {3072, 0, 512, true, 0},
         }) {
        SEPPIA_TEST_EQ(
            serve::effective_thinking_budget(tc.max_tok, tc.req, tc.reserve, tc.has_tools),
            tc.expect);
        if (!tc.has_tools) {
            SEPPIA_TEST_EQ(serve::effective_thinking_budget(tc.max_tok, tc.req, tc.reserve),
                           tc.expect);
        }
    }

    {
        struct CapCase {
            int max_tok;
            std::optional<int> req;
            int reserve;
            bool has_tools;
            int max_think;
            int expect;
        };
        for (const CapCase& tc : {
                 CapCase{4096, std::nullopt, 512, false, 1536, 1536},
                 {32768, std::nullopt, 512, false, 1536, 1536},
                 {32768, std::nullopt, 0, false, 1536, 1536},
                 {256, std::nullopt, 512, false, 1536, 171},
                 {256, std::nullopt, 512, false, 100, 100},
                 {256, std::nullopt, 0, false, 256, 0},
                 {256, std::nullopt, 0, false, 500, 0},
                 {256, std::nullopt, 0, false, 100, 100},
                 {4, std::nullopt, 512, false, 2, 2},
                 {4096, 3000, 512, false, 1536, 3000},
                 {4096, 5000, 512, false, 1536, 0},
                 {3072, std::nullopt, 512, true, 2500, 2048},
                 {3072, std::nullopt, 512, true, 1024, 1024},
                 {256, std::nullopt, 512, true, 1536, 171},
                 {8, std::nullopt, 512, false, 100, 4},
                 {8, std::nullopt, 512, false, 2, 2},
                 {0, std::nullopt, 512, false, 100, 0},
                 {-5, std::nullopt, 512, false, 100, 0},
             }) {
            SEPPIA_TEST_EQ(serve::effective_thinking_budget(
                               tc.max_tok, tc.req, tc.reserve, tc.has_tools, tc.max_think),
                           tc.expect);
        }

        SEPPIA_TEST_EQ(serve::normalize_default_effort(""), std::string());
        SEPPIA_TEST_EQ(serve::normalize_default_effort("OFF"), std::string("none"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort(" none "), std::string("none"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("Low"), std::string("low"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("medium"), std::string("medium"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("HIGH"), std::string("high"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("xhigh"), std::string("xhigh"));
        SEPPIA_TEST_EQ(serve::normalize_default_effort("max"), std::string("max"));
        SEPPIA_TEST_THROWS((void)serve::normalize_default_effort("turbo"), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)serve::normalize_default_effort("0.5"), std::invalid_argument);
    }

    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        FakeEngine eng(FakeConfig{});
        auto router = make_single_model_router(eng, fmt);
        for (int bad_res : {-1, -100}) {
            serve::ServerOptions bad;
            bad.thinking_answer_reserve_tokens = bad_res;
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad), std::invalid_argument);
        }
        for (int bad_max : {-1, -50}) {
            serve::ServerOptions bad;
            bad.thinking_max_tokens = bad_max;
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad), std::invalid_argument);
        }
        {
            serve::ServerOptions bad;
            bad.default_effort = "bogus";
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad), std::invalid_argument);
        }
        for (int bad_ngram : {-1, 7, 129}) {
            serve::ServerOptions bad;
            bad.thinking_loop_ngram_tokens = bad_ngram;
            SEPPIA_TEST_THROWS((void)serve::Server(*router, bad), std::invalid_argument);
        }
    }

    std::vector<int32_t> pool;
    const text::Tokenizer& tok = fmt.tokenizer();
    for (int32_t id = 0; id < static_cast<int32_t>(tok.vocab_size()) && pool.size() < 20; ++id) {
        if (!tok.is_special(id) && !tok.is_added(id)) pool.push_back(id);
    }
    auto note_count = []() -> std::size_t {
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        const auto it = perf::state().notes.find("thinking_loop_cut");
        return it == perf::state().notes.end() ? std::size_t{0} : it->second.count;
    };
    auto measure_budget = [&](TokenConstraint& c, int expected_budget) {
        perf::state().reset_request();
        for (int i = 0; i < expected_budget - 1; ++i) {
            const int blk = i / 4;
            const int lane = i % 4;
            const int32_t id = lane == 0 ? pool[16]
                             : lane == 1 ? pool[static_cast<std::size_t>(blk & 15)]
                             : lane == 2 ? pool[static_cast<std::size_t>((blk >> 4) & 15)]
                                         : pool[static_cast<std::size_t>((blk >> 8) & 15)];
            SEPPIA_TEST_CHECK(c.try_accept(id) && !c.is_active());
        }
        SEPPIA_TEST_CHECK(c.try_accept(pool[17]) && c.is_active());
        c.commit();
        SEPPIA_TEST_EQ(note_count(), std::size_t{0});
    };

    {
        serve::ServerOptions opts;
        opts.max_model_len = 32768;
        opts.thinking_answer_reserve_tokens = 512;
        opts.thinking_loop_ngram_tokens = 8;
        TestServer ts(make_reply_cfg("qwen4-guard", fmt, "ok</think>answer<|im_end|>", 32768), fmt, opts);

        const Json oai_tools = Json::parse(
            R"([{"type":"function","function":{"name":"write_file","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])");
        const Json anth_tools = Json::parse(
            R"([{"name":"write_file","description":"Write","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}])");
        const Json resp_tools = Json::parse(
            R"([{"type":"function","name":"write_file","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}])");

        struct ReqCase { const char* path; Json body; int expected_budget; };
        for (const ReqCase& tc : {
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 2048}}), 1536},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}}), 2560},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", oai_tools}}), 2048},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", oai_tools}, {"tool_choice", "none"}}), 2560},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", Json::array()}}), 2560},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", oai_tools}, {"thinking_budget_tokens", 2800}}), 2800},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 1024}}), 683},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 512}}), 342},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 64}}), 32},
                 ReqCase{"/v1/chat/completions", chat_req("qwen4-guard", "hi", {{"max_tokens", 16}}), 8},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_completion_tokens", 256}, {"thinking_budget_tokens", 5}}), 5},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 256}, {"enable_thinking", false}}), 0},
                 ReqCase{"/v1/chat/completions",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 256}, {"reasoning_effort", "none"}}), 0},
                 ReqCase{"/v1/messages", chat_req("qwen4-guard", "hi", {{"max_tokens", 1024}}), 683},
                 ReqCase{"/v1/messages",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 3072}, {"tools", anth_tools}}), 2048},
                 ReqCase{"/v1/messages",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 128}, {"thinking", {{"type", "enabled"}, {"budget_tokens", 6}}}}), 6},
                 ReqCase{"/v1/messages",
                         chat_req("qwen4-guard", "hi", {{"max_tokens", 128}, {"thinking", {{"type", "disabled"}}}}), 0},
                 ReqCase{"/v1/responses", {{"model", "qwen4-guard"}, {"input", "hi"}, {"max_output_tokens", 1024}}, 683},
                 ReqCase{"/v1/responses",
                         {{"model", "qwen4-guard"}, {"input", "hi"}, {"max_output_tokens", 3072}, {"tools", resp_tools}}, 2048},
                 ReqCase{"/v1/responses",
                         {{"model", "qwen4-guard"}, {"input", "hi"}, {"max_output_tokens", 64}, {"reasoning", {{"effort", "none"}}}}, 0},
             }) {
            (void)post_json(ts.cli, tc.path, tc.body);
            const auto c = ts.engine.calls().back().sampling.constraint;
            if (tc.expected_budget == 0) {
                SEPPIA_TEST_CHECK(c == nullptr);
            } else {
                SEPPIA_TEST_CHECK(c != nullptr);
                measure_budget(*c, tc.expected_budget);
            }
        }

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-guard", "hi", {{"max_tokens", 256}}));
        const auto c_short = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c_short != nullptr && !c_short->is_active());
        SEPPIA_TEST_EQ(c_short->remaining_before_forced_close(), 171);
        const auto g_short = models::eval_solo_constraint_gate(c_short.get(), 256, 8, 15, 16);
        SEPPIA_TEST_CHECK(g_short.allow_mega && g_short.allow_wide && g_short.allow_cascade);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-guard", "hi", {{"max_tokens", 4}}));
        const auto c_tiny = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c_tiny != nullptr && !c_tiny->is_active());
        SEPPIA_TEST_EQ(c_tiny->remaining_before_forced_close(), -1);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-guard", "hi", {{"max_completion_tokens", 32}, {"thinking_budget_tokens", 32}}));
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        for (int rep = 0; rep < 2; ++rep) {
            for (int i = 0; i < 8; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
        }
        perf::state().reset_request();
        c->commit();
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_EQ(note_count(), std::size_t{1});
    }

    {
        serve::ServerOptions opts;
        opts.max_model_len = 32768;
        opts.thinking_answer_reserve_tokens = 512;
        opts.thinking_close_note.clear();
        TestServer ts(make_reply_cfg("qwen4-raw", fmt, "ok</think>answer<|im_end|>", 32768), fmt, opts);
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-raw", "hi", {{"max_completion_tokens", 128}, {"thinking_budget_tokens", 4}}));
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        for (int i = 0; i < 4; ++i) SEPPIA_TEST_CHECK(c->try_accept(pool[static_cast<std::size_t>(i)]));
        SEPPIA_TEST_CHECK(c->is_active() && c->try_accept(*tok.token_id("</think>")) && !c->is_active());
    }

    {
        serve::ServerOptions opt_out;
        opt_out.max_model_len = 32768;
        opt_out.thinking_answer_reserve_tokens = 0;
        opt_out.thinking_loop_ngram_tokens = 0;
        TestServer ts(make_reply_cfg("qwen4-optout", fmt, "ok</think>answer<|im_end|>", 32768), fmt, opt_out);
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-optout", "hi", {{"max_tokens", 2048}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        const Json oai_tools = Json::parse(
            R"([{"type":"function","function":{"name":"write_file","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])");
        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-optout", "hi", {{"max_tokens", 3072}, {"tools", oai_tools}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);
    }

    for (bool stream : {false, true}) {
        for (bool commit_loop : {false, true}) {
            perf::state().reset();
            ConstraintDrivingEngine eng(fmt, true, commit_loop);
            serve::ServerOptions opts;
            opts.thinking_loop_ngram_tokens = 8;
            auto router = make_single_model_router(eng, fmt, opts);
            serve::Server server(*router, opts);
            SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
            server.start();
            httplib::Client cli("127.0.0.1", server.port());
            (void)post_raw(cli, "/v1/chat/completions",
                           chat_req("qwen4-loop-drive", "hi", {{"stream", stream}}).dump(), 200);
            server.stop();
            SEPPIA_TEST_EQ(note_count(), std::size_t{commit_loop ? 1u : 0u});
            SEPPIA_TEST_EQ(eng.last_warnings().find("thinking_loop_cut") != std::string::npos, commit_loop);
        }
    }
    {
        serve::ServerOptions opts;
        opts.max_model_len = 32768;
        opts.default_effort = "low";
        opts.thinking_max_tokens = 120;
        opts.thinking_answer_reserve_tokens = 512;
        TestServer ts(make_reply_cfg("qwen4-def", fmt, "ok</think>answer<|im_end|>", 32768), fmt, opts);

        auto render_prompt = [&](const Json& extra) {
            return fmt.render(Json::array({{{"role", "user"}, {"content", "hi"}}}), Json(),
                              text::ChatOptions{.reasoning_effort = extra.value("reasoning_effort", Json()),
                                                .enable_thinking = extra.value("enable_thinking", true)})
                .ids;
        };
        const auto low_ids = render_prompt({{"reasoning_effort", "low"}});
        const auto high_ids = render_prompt({{"reasoning_effort", "high"}});
        const auto off_ids = render_prompt({{"enable_thinking", false}});

        (void)post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-def", "hi", {{"max_tokens", 4096}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        (void)post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-def", "hi"));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        (void)post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-def", "hi", {{"max_tokens", 128}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 64);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"thinking_budget_tokens", 600}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 600);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"reasoning_effort", "high"}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, high_ids);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi",
                                 {{"max_tokens", 4096}, {"chat_template_kwargs", {{"reasoning_effort", "high"}}}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, high_ids);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"enable_thinking", false}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, off_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi",
                                 {{"max_tokens", 4096}, {"chat_template_kwargs", {{"enable_thinking", false}}}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, off_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"enable_thinking", true}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        (void)post_json(ts.cli, "/v1/messages", chat_req("qwen4-def", "hi", {{"max_tokens", 4096}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        (void)post_json(ts.cli, "/v1/messages",
                        chat_req("qwen4-def", "hi", {{"max_tokens", 4096}, {"thinking", {{"type", "disabled"}}}}));
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, off_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        (void)post_json(ts.cli, "/v1/responses",
                        {{"model", "qwen4-def"}, {"input", "hi"}, {"max_output_tokens", 4096}});
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, low_ids);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 120);

        (void)post_json(ts.cli, "/v1/responses",
                        {{"model", "qwen4-def"}, {"input", "hi"}, {"max_output_tokens", 4096},
                         {"reasoning", {{"effort", "high"}}}});
        SEPPIA_TEST_EQ(ts.engine.calls().back().prompt_ids, high_ids);

        const Json cnt = post_json(ts.cli, "/v1/messages/count_tokens", chat_req("qwen4-def", "hi"));
        SEPPIA_TEST_EQ(cnt.at("input_tokens").get<int>(), static_cast<int>(low_ids.size()));
    }

    {
        serve::ServerOptions opts;
        opts.max_model_len = 32768;
        opts.default_effort = "off";
        opts.thinking_answer_reserve_tokens = 512;
        TestServer ts(make_reply_cfg("qwen4-off", fmt, "answer<|im_end|>", 32768), fmt, opts);

        (void)post_json(ts.cli, "/v1/chat/completions", chat_req("qwen4-off", "hi", {{"max_tokens", 1024}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-off", "hi", {{"max_tokens", 1024}, {"enable_thinking", true}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 683);

        (void)post_json(ts.cli, "/v1/chat/completions",
                        chat_req("qwen4-off", "hi", {{"max_tokens", 1024}, {"reasoning_effort", "low"}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 683);

        (void)post_json(ts.cli, "/v1/messages",
                        chat_req("qwen4-off", "hi", {{"max_tokens", 1024}, {"thinking", {{"type", "enabled"}}}}));
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint != nullptr);
        SEPPIA_TEST_EQ(ts.engine.calls().back().sampling.constraint->remaining_before_forced_close(), 683);
    }

    perf::state().reset();
}

void test_legacy_completions_and_openrouter_compliance() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        FakeConfig cfg = make_reply_cfg("comp-model", fmt, "world!<|im_end|>");
        cfg.logprob_fn = [](int32_t tok, int top_k) {
            TokenLogprob row;
            row.token_id = tok;
            row.logprob = -0.2f;
            if (top_k > 0) row.top.push_back(TokenLogprob::Alt{tok, -0.2f});
            return row;
        };
        TestServer ts(std::move(cfg), fmt);

        const Json r1 = post_json(ts.cli, "/v1/completions",
                                  {{"model", "comp-model"}, {"prompt", "hello "}, {"suffix", " END"}, {"echo", true}});
        SEPPIA_TEST_EQ(r1.at("object").get<std::string>(), "text_completion");
        const std::string t1 = r1.at("choices")[0].at("text").get<std::string>();
        SEPPIA_TEST_CHECK(t1.starts_with("hello "));
        SEPPIA_TEST_CHECK(t1.ends_with(" END"));

        const Json r2 = post_json(ts.cli, "/v1/completions",
                                  {{"model", "comp-model"}, {"prompt", Json::array({"hello"})}, {"logprobs", 2}});
        SEPPIA_TEST_CHECK(r2.at("choices")[0].at("logprobs").is_object());
        SEPPIA_TEST_CHECK(r2.at("choices")[0].at("logprobs").contains("tokens"));

        const auto tok_ids = fmt.tokenizer().encode("hi", true);
        const Json r3 = post_json(ts.cli, "/v1/completions",
                                  {{"model", "comp-model"}, {"prompt", tok_ids}});
        SEPPIA_TEST_EQ(r3.at("object").get<std::string>(), "text_completion");

        (void)post_json(ts.cli, "/v1/completions",
                        {{"model", "comp-model"}, {"prompt", Json::array({99999999})}}, 400);
        (void)post_json(ts.cli, "/v1/completions",
                        {{"model", "comp-model"}, {"prompt", "hi"}, {"echo", true}, {"logprobs", 1}}, 400);
        (void)post_json(ts.cli, "/v1/completions",
                        {{"model", "comp-model"}, {"prompt", "hi"}, {"best_of", 2}}, 400);
        (void)post_json(ts.cli, "/v1/completions",
                        {{"model", "comp-model"}, {"prompt", "hi"}, {"n", 2}}, 400);
        (void)post_json(ts.cli, "/v1/completions",
                        {{"model", "comp-model"}, {"prompt", "hi"}, {"logprobs", 6}}, 400);

        const auto sres = post_raw(
            ts.cli, "/v1/completions",
            Json{{"model", "comp-model"}, {"prompt", "hello"}, {"stream", true},
                 {"stream_options", {{"include_usage", true}}}}.dump(),
            200);
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(sres.body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(chunks.front().at("object").get<std::string>(), "text_completion");
        SEPPIA_TEST_CHECK(chunks.back().contains("usage") && chunks.back().at("usage").is_object());
    }

    {
        TestServer ts(make_reply_cfg("cc-model", fmt, "</think>ok<|im_end|>"), fmt);
        const Json anth_cc = {
            {"model", "cc-model"},
            {"max_tokens", 16},
            {"system", Json::array({
                {{"type", "text"}, {"text", "sys block 1"}, {"cache_control", {{"type", "ephemeral"}}}},
            })},
            {"messages", Json::array({
                {{"role", "user"}, {"content", Json::array({
                    {{"type", "text"}, {"text", "turn 1"}, {"cache_control", {{"type", "ephemeral"}}}},
                })}},
                {{"role", "assistant"}, {"content", "reply 1"}},
                {{"role", "user"}, {"content", "turn 2"}},
            })},
        };
        const auto h1 = post_raw(ts.cli, "/v1/messages", anth_cc.dump(), 200,
                                 {{"X-Seppia-Cache-Namespace", "tenant-alpha"},
                                  {"X-Request-Id", "req-custom-42"}});
        SEPPIA_TEST_EQ(h1.get_header_value("X-Request-Id"), "req-custom-42");
        SEPPIA_TEST_EQ(h1.get_header_value("X-Seppia-Prefix-Hash").size(), std::size_t{16});
        const Json j1 = Json::parse(h1.body);
        const auto& u1 = j1.at("usage");
        const int total1 = u1.at("input_tokens").get<int>() +
                           u1.at("cache_read_input_tokens").get<int>() +
                           u1.at("cache_creation_input_tokens").get<int>();
        SEPPIA_TEST_EQ(total1, static_cast<int>(ts.engine.calls().back().prompt_ids.size()));
        SEPPIA_TEST_CHECK(u1.at("cache_creation_input_tokens").get<int>() > 0);
        SEPPIA_TEST_EQ(ts.engine.calls().back().checkpoint_split_count, 2);

        const auto h2 = post_raw(ts.cli, "/v1/messages", anth_cc.dump(), 200,
                                 {{"X-Seppia-Cache-Namespace", "tenant-alpha"}});
        const Json j2 = Json::parse(h2.body);
        SEPPIA_TEST_CHECK(j2.at("usage").at("cache_read_input_tokens").get<int>() > 0);
        SEPPIA_TEST_EQ(h1.get_header_value("X-Seppia-Prefix-Hash"),
                       h2.get_header_value("X-Seppia-Prefix-Hash"));

        const auto h3 = post_raw(ts.cli, "/v1/messages", anth_cc.dump(), 200,
                                 {{"X-Seppia-Cache-Namespace", "tenant-beta"}});
        const Json j3 = Json::parse(h3.body);
        SEPPIA_TEST_EQ(j3.at("usage").at("cache_read_input_tokens").get<int>(), 0);
        SEPPIA_TEST_CHECK(h1.get_header_value("X-Seppia-Prefix-Hash") !=
                          h3.get_header_value("X-Seppia-Prefix-Hash"));

        Json too_many = anth_cc;
        too_many["messages"] = Json::array({
            {{"role", "user"}, {"content", Json::array({
                {{"type", "text"}, {"text", "a"}, {"cache_control", {{"type", "ephemeral"}}}},
                {{"type", "text"}, {"text", "b"}, {"cache_control", {{"type", "ephemeral"}}}},
                {{"type", "text"}, {"text", "c"}, {"cache_control", {{"type", "ephemeral"}}}},
                {{"type", "text"}, {"text", "d"}, {"cache_control", {{"type", "ephemeral"}}}},
            })}},
        });
        (void)post_json(ts.cli, "/v1/messages", too_many, 400);

        Json bad_type = anth_cc;
        bad_type["system"][0]["cache_control"]["type"] = "persistent";
        (void)post_json(ts.cli, "/v1/messages", bad_type, 400);
    }

    {
        const auto devs = serve::telemetry::parse_visible_devices("2, 0, 5");
        SEPPIA_TEST_EQ(devs.size(), std::size_t{3});
        SEPPIA_TEST_EQ(devs[0].index, 2u);
        SEPPIA_TEST_EQ(devs[1].index, 0u);
        SEPPIA_TEST_EQ(devs[2].index, 5u);

        serve::ServerOptions zdr_opts;
        zdr_opts.zdr = true;
        zdr_opts.model_id = "zdr-model";
        TestServer ts(make_reply_cfg("zdr-model", fmt, "</think>ok<|im_end|>"), fmt, zdr_opts);
        (void)post_json(ts.cli, "/v1/chat/completions", chat_req("zdr-model", "SECRET_ZDR_CANARY"));
        const auto logs = get_raw(ts.cli, "/v1/logs", 200);
        SEPPIA_TEST_CHECK(logs.body.find("SECRET_ZDR_CANARY") == std::string::npos);
    }
}

void test_api_key_cache_isolation_modes() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    constexpr const char* k_key = "sk-test-warm-key";
    const httplib::Headers auth_only{{"Authorization", std::string("Bearer ") + k_key}};
    const httplib::Headers auth_ns_a{{"Authorization", std::string("Bearer ") + k_key},
                                     {"X-Seppia-Cache-Namespace", "ns-alpha"}};
    const httplib::Headers auth_ns_b{{"Authorization", std::string("Bearer ") + k_key},
                                     {"X-Seppia-Cache-Namespace", "ns-beta"}};

    {
        serve::ServerOptions opts;
        opts.model_id = "iso-global";
        opts.api_key = k_key;
        opts.cache_isolation = tier::CacheIsolation::global;
        TestServer ts(make_reply_cfg("iso-global", fmt, "</think>ok<|im_end|>"), fmt, opts);
        const std::string body = chat_req("iso-global", "hello").dump();

        (void)post_raw(ts.cli, "/v1/chat/completions", body, 200, auth_only);
        SEPPIA_TEST_EQ(ts.engine.calls().back().tenant_ns, uint64_t{0});

        (void)post_raw(ts.cli, "/v1/chat/completions", body, 200, auth_ns_a);
        const uint64_t ns_a = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_a != uint64_t{0});

        (void)post_raw(ts.cli, "/v1/chat/completions", body, 200, auth_ns_b);
        const uint64_t ns_b = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_b != uint64_t{0});
        SEPPIA_TEST_CHECK(ns_a != ns_b);
    }
    {
        serve::ServerOptions opts;
        opts.model_id = "iso-tenant";
        opts.api_key = k_key;
        opts.cache_isolation = tier::CacheIsolation::tenant;
        TestServer ts(make_reply_cfg("iso-tenant", fmt, "</think>ok<|im_end|>"), fmt, opts);
        const std::string body = chat_req("iso-tenant", "hello").dump();

        (void)post_raw(ts.cli, "/v1/chat/completions", body, 200, auth_only);
        const uint64_t ns_key = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_key != uint64_t{0});

        (void)post_raw(ts.cli, "/v1/chat/completions", body, 200, auth_ns_a);
        const uint64_t ns_a = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_a != uint64_t{0});
        SEPPIA_TEST_CHECK(ns_a != ns_key);

        (void)post_raw(ts.cli, "/v1/chat/completions", body, 200, auth_ns_b);
        const uint64_t ns_b = ts.engine.calls().back().tenant_ns;
        SEPPIA_TEST_CHECK(ns_b != uint64_t{0});
        SEPPIA_TEST_CHECK(ns_b != ns_key);
        SEPPIA_TEST_CHECK(ns_a != ns_b);
    }
    {
        serve::ServerOptions opts;
        opts.model_id = "iso-off";
        opts.api_key = k_key;
        opts.cache_isolation = tier::CacheIsolation::off;
        TestServer ts(make_reply_cfg("iso-off", fmt, "</think>ok<|im_end|>"), fmt, opts);
        const std::string body = chat_req("iso-off", "hello").dump();

        (void)post_raw(ts.cli, "/v1/chat/completions", body, 200, auth_ns_a);
        SEPPIA_TEST_EQ(ts.engine.calls().back().tenant_ns, uint64_t{0});
    }
}

std::string make_solid_bmp_data_uri(int width, int height) {
    const int row_stride = ((width * 3 + 3) / 4) * 4;
    const uint32_t pixel_bytes = static_cast<uint32_t>(row_stride * height);
    const uint32_t file_bytes = 54u + pixel_bytes;
    std::vector<uint8_t> bmp(file_bytes, 0u);
    auto put_u16 = [&](std::size_t off, uint16_t v) {
        bmp[off] = static_cast<uint8_t>(v & 0xFFu);
        bmp[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    auto put_u32 = [&](std::size_t off, uint32_t v) {
        bmp[off] = static_cast<uint8_t>(v & 0xFFu);
        bmp[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        bmp[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        bmp[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    bmp[0] = 'B';
    bmp[1] = 'M';
    put_u32(2, file_bytes);
    put_u32(10, 54u);
    put_u32(14, 40u);
    put_u32(18, static_cast<uint32_t>(width));
    put_u32(22, static_cast<uint32_t>(height));
    put_u16(26, 1u);
    put_u16(28, 24u);
    put_u32(34, pixel_bytes);
    static constexpr char k_b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out = "data:image/bmp;base64,";
    out.reserve(out.size() + ((bmp.size() + 2u) / 3u) * 4u);
    std::size_t i = 0;
    for (; i + 2u < bmp.size(); i += 3u) {
        const unsigned v = (unsigned(bmp[i]) << 16) | (unsigned(bmp[i + 1]) << 8) | unsigned(bmp[i + 2]);
        out += {k_b64[v >> 18], k_b64[(v >> 12) & 63], k_b64[(v >> 6) & 63], k_b64[v & 63]};
    }
    if (i + 1u == bmp.size()) {
        const unsigned v = unsigned(bmp[i]) << 16;
        out += {k_b64[v >> 18], k_b64[(v >> 12) & 63], '=', '='};
    } else if (i + 2u == bmp.size()) {
        const unsigned v = (unsigned(bmp[i]) << 16) | (unsigned(bmp[i + 1]) << 8);
        out += {k_b64[v >> 18], k_b64[(v >> 12) & 63], k_b64[(v >> 6) & 63], '='};
    }
    return out;
}

void test_vision_chunk_clamp_and_invalid_arg_http400() {
    const text::ChatFormat fmt = make_qwen4_chat_format();
    {
        FakeConfig cfg = make_reply_cfg("vision-clamp", fmt, "</think>ok<|im_end|>", 4096);
        cfg.has_vision = true;
        cfg.vision_grid = image::GridSpec{.tile_px = 32};
        cfg.initial_stats.prefill_chunk_tokens = 16;
        serve::ServerOptions opts;
        opts.images.enabled = true;
        opts.images.limits.max_tokens = 4096;
        TestServer ts(std::move(cfg), fmt, opts);

        const auto snap = ts.router->find("vision-clamp");
        SEPPIA_TEST_CHECK(snap.has_value());
        SEPPIA_TEST_EQ(snap->vision_grid.tile_px, 32);

        const Json body = {
            {"model", "vision-clamp"},
            {"max_tokens", 16},
            {"messages", Json::array({{{"role", "user"},
                {"content", Json::array({
                    {{"type", "text"}, {"text", "describe"}},
                    {{"type", "image_url"}, {"image_url", {{"url", make_solid_bmp_data_uri(256, 256)}}}},
                })}}})},
        };
        const Json resp = post_json(ts.cli, "/v1/chat/completions", body, 200);
        SEPPIA_TEST_EQ(resp.at("choices").at(0).at("message").at("content").get<std::string>(), "ok");
        SEPPIA_TEST_CHECK(!ts.engine.calls().empty());
        SEPPIA_TEST_EQ(ts.engine.calls().back().image_count, 1);
        const int img_toks = ts.engine.calls().back().image_tokens;
        SEPPIA_TEST_CHECK(img_toks > 0 && img_toks <= 16);
    }
    {
        FakeConfig cfg = make_reply_cfg("plan-invalid-arg", fmt, "");
        cfg.responder = [](const Prompt&) -> std::vector<int32_t> {
            throw std::invalid_argument("plan::validate: single prompt image exceeds prefill_chunk_tokens");
        };
        TestServer ts(std::move(cfg), fmt);
        const Json err = post_json(ts.cli, "/v1/chat/completions",
                                   chat_req("plan-invalid-arg", "hi", {{"max_tokens", 8}}), 400);
        SEPPIA_TEST_EQ(err.at("error").at("type").get<std::string>(), "invalid_request_error");
        SEPPIA_TEST_CHECK(err.at("error").at("message").get<std::string>().find("prefill_chunk_tokens") !=
                          std::string::npos);
    }
}

}  // namespace

int main() {
    return seppia::test::run("serve_openai_spec", [] {
        test_sampling_params_and_validation();
        test_tool_choice_and_parallel_tool_calls();
        test_responses_and_anthropic_extensions();
        test_cors_preflight_with_api_key();
        test_stop_length_errors_and_response_format();
        test_chat_completions_timings();
        test_anthropic_branch_checkpoint_split();
        test_context_length_exceeded_message();
        test_logprobs_suite();
        test_thinking_answer_reserve_and_loop_guard();
        test_legacy_completions_and_openrouter_compliance();
        test_api_key_cache_isolation_modes();
        test_vision_chunk_clamp_and_invalid_arg_http400();
    });
}
