#include "engine/fake.h"
#include "inkling2_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "serve/http.h"
#include "serve/openai.h"
#include "serve/protocol.h"
#include "serve_test_helpers.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

text::ChatFormat make_inkling_fmt() { return test::make_inkling2_test_format(); }

std::vector<Json> parse_openai_sse_chunks(const std::string& body, bool& saw_done) {
    std::vector<Json> chunks;
    saw_done = false;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") {
            saw_done = true;
            break;
        }
        chunks.push_back(Json::parse(payload));
    }
    return chunks;
}

using test::NamedSseEvent;
using test::parse_named_sse;
using test::TestServer;

bool bitmask_allows(const std::vector<uint32_t>& words, int32_t token_id) {
    if (token_id < 0) return false;
    const std::size_t word_idx = static_cast<std::size_t>(token_id >> 5);
    return word_idx < words.size() && ((words[word_idx] >> (token_id & 31)) & 1u) != 0u;
}

void test_sampling_params_and_validation() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    const int vocab = static_cast<int>(fmt.tokenizer().vocab_size());
    SEPPIA_TEST_CHECK(vocab > 10);

    FakeConfig cfg;
    cfg.model_id = "qwen4-spec";
    cfg.max_ctx_tokens = 8192;
    cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode("thought here</think>hello world<|im_end|>", true);
    };
    TestServer ts(std::move(cfg), fmt);
    auto& engine = ts.engine;
    auto& cli = ts.cli;

    const Json req = {
        {"model", "qwen4-spec"},
        {"messages",
         Json::array({{{"role", "developer"}, {"content", "be concise"}},
                      {{"role", "system"}, {"content", "follow spec"}},
                      {{"role", "user"}, {"content", "hi"}}})},
        {"temperature", 0.75},
        {"top_p", 0.9},
        {"top_k", 32},
        {"min_p", 0.05},
        {"presence_penalty", 1.25},
        {"frequency_penalty", -0.5},
        {"repeat_penalty", 1.15},
        {"repeat_last_n", 64},
        {"logit_bias", {{"0", -100}, {"1", 12.5}}},
        {"seed", 12345},
        {"max_tokens", 10},
        {"max_completion_tokens", 77},
        {"logprobs", false},
        {"store", false},
        {"modalities", Json::array({"text"})},
        {"user", "u-1"},
        {"metadata", {{"trace", "ok"}}},
        {"service_tier", "default"},
        {"prompt_cache_key", "k1"},
        {"safety_identifier", "s1"},
    };
    const auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
    const Json body = Json::parse(res->body);

    SEPPIA_TEST_EQ(body.at("object").get<std::string>(), "chat.completion");
    SEPPIA_TEST_CHECK(body.at("id").is_string());
    SEPPIA_TEST_CHECK(body.at("created").is_number_integer());
    SEPPIA_TEST_EQ(body.at("model").get<std::string>(), "qwen4-spec");
    SEPPIA_TEST_EQ(body.at("choices").size(), std::size_t{1});
    SEPPIA_TEST_EQ(body.at("choices")[0].at("index").get<int>(), 0);
    SEPPIA_TEST_CHECK(body.at("choices")[0].at("logprobs").is_null());
    SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
    SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("content").get<std::string>(), "hello world");
    SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("reasoning_content").get<std::string>(), "thought here");
    SEPPIA_TEST_CHECK(body.at("usage").at("prompt_tokens").get<int>() > 0);
    SEPPIA_TEST_CHECK(body.at("usage").at("completion_tokens").get<int>() > 0);
    SEPPIA_TEST_EQ(body.at("usage").at("total_tokens").get<int>(),
                   body.at("usage").at("prompt_tokens").get<int>() +
                       body.at("usage").at("completion_tokens").get<int>());
    SEPPIA_TEST_CHECK(body.at("usage").at("prompt_tokens_details").contains("cached_tokens"));
    SEPPIA_TEST_CHECK(body.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>() > 0);

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    const Sampling& sp = calls[0].sampling;
    SEPPIA_TEST_CHECK(std::fabs(sp.temperature - 0.75f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(sp.top_p - 0.9f) < 1e-5f);
    SEPPIA_TEST_CHECK(sp.top_k.has_value() && *sp.top_k == 32);
    SEPPIA_TEST_CHECK(std::fabs(sp.min_p - 0.05f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(sp.presence_penalty - 1.25f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(sp.frequency_penalty - (-0.5f)) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(sp.repeat_penalty - 1.15f) < 1e-5f);
    SEPPIA_TEST_EQ(sp.repeat_last_n, 64);
    SEPPIA_TEST_EQ(sp.logit_bias.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(sp.seed.has_value() && *sp.seed == uint64_t{12345});
    SEPPIA_TEST_EQ(calls[0].max_new_tokens, 77);

    Json stream_req = req;
    stream_req["stream"] = true;
    stream_req["stream_options"] = {{"include_usage", true}};
    const auto sres = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
    bool saw_done = false;
    const std::vector<Json> chunks = parse_openai_sse_chunks(sres->body, saw_done);
    SEPPIA_TEST_CHECK(saw_done);
    SEPPIA_TEST_CHECK(chunks.size() >= 3);
    SEPPIA_TEST_EQ(chunks.front().at("object").get<std::string>(), "chat.completion.chunk");
    SEPPIA_TEST_EQ(chunks.front().at("choices")[0].at("delta").at("role").get<std::string>(), "assistant");
    const Json& usage_chunk = chunks.back();
    SEPPIA_TEST_CHECK(usage_chunk.at("choices").empty());
    SEPPIA_TEST_CHECK(usage_chunk.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>() > 0);
    SEPPIA_TEST_CHECK(usage_chunk.at("usage").at("prompt_tokens_details").contains("cached_tokens"));
    const serve::Json uchunk_direct = serve::usage_chunk_json("id-u", 1, "m", 50, 10, 20, 4);
    SEPPIA_TEST_EQ(uchunk_direct.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>(), 20);
    SEPPIA_TEST_EQ(uchunk_direct.at("usage").at("completion_tokens_details").at("reasoning_tokens").get<int>(), 4);

    const auto expect_400 = [&](const Json& patch, std::string_view expected_param) {
        Json bad = {
            {"model", "qwen4-spec"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        for (const auto& [k, v] : patch.items()) bad[k] = v;
        const auto r = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(r != nullptr && r->status == 400);
        const Json err = Json::parse(r->body);
        SEPPIA_TEST_EQ(err.at("error").at("type").get<std::string>(), "invalid_request_error");
        if (!expected_param.empty()) {
            SEPPIA_TEST_EQ(err.at("error").at("param").get<std::string>(),
                           std::string(expected_param));
        }
    };

    expect_400({{"model", 123}}, "model");
    expect_400({{"n", 2}}, "n");
    expect_400({{"temperature", -0.1}}, "temperature");
    expect_400({{"temperature", 2.1}}, "temperature");
    expect_400({{"top_p", 0.0}}, "top_p");
    expect_400({{"top_p", 1.1}}, "top_p");
    expect_400({{"top_k", -2}}, "top_k");
    expect_400({{"min_p", -0.01}}, "min_p");
    expect_400({{"min_p", 1.01}}, "min_p");
    expect_400({{"presence_penalty", -2.1}}, "presence_penalty");
    expect_400({{"presence_penalty", 2.1}}, "presence_penalty");
    expect_400({{"frequency_penalty", -2.1}}, "frequency_penalty");
    expect_400({{"frequency_penalty", 2.1}}, "frequency_penalty");
    expect_400({{"repeat_penalty", 0.0}}, "repeat_penalty");
    expect_400({{"repetition_penalty", -1.0}}, "repetition_penalty");
    expect_400({{"repeat_penalty", 1.1}, {"repetition_penalty", 1.2}}, "repeat_penalty");
    expect_400({{"repeat_last_n", -2}}, "repeat_last_n");
    expect_400({{"logit_bias", Json::array()}}, "logit_bias");
    expect_400({{"logit_bias", {{"", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"abc", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"-1", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"07", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{" 5", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"5 ", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"5x", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"99999999999999999999999999999", 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{std::to_string(vocab), 1.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"0", true}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"0", 101.0}}}}, "logit_bias");
    expect_400({{"logit_bias", {{"0", -101.0}}}}, "logit_bias");
    expect_400({{"logprobs", true}}, "logprobs");
    expect_400({{"top_logprobs", 5}}, "top_logprobs");
    expect_400({{"audio", {{"voice", "alloy"}}}}, "audio");
    expect_400({{"modalities", Json::array({"text", "audio"})}}, "modalities");
    expect_400({{"prediction", {{"type", "content"}, {"content", "x"}}}}, "prediction");
    expect_400({{"web_search_options", Json::object()}}, "web_search_options");
    expect_400({{"functions", Json::array()}}, "functions");
    expect_400({{"function_call", "auto"}}, "function_call");
    expect_400({{"store", true}}, "store");
    expect_400({{"stream", false}, {"stream_options", {{"include_usage", true}}}}, "stream_options");
    expect_400({{"parallel_tool_calls", "no"}}, "parallel_tool_calls");
    expect_400({{"seed", 1.5}}, "seed");
    expect_400({{"seed", true}}, "seed");
    expect_400({{"seed", "42"}}, "seed");
    expect_400({{"max_tokens", 0}}, "max_tokens");
    expect_400({{"max_tokens", -1}}, "max_tokens");
    expect_400({{"max_tokens", 1.5}}, "max_tokens");
    expect_400({{"max_tokens", true}}, "max_tokens");
    expect_400({{"max_completion_tokens", 0}}, "max_completion_tokens");
    expect_400({{"max_completion_tokens", -1}}, "max_completion_tokens");
    expect_400({{"max_completion_tokens", 1.5}}, "max_completion_tokens");
    expect_400({{"max_completion_tokens", true}}, "max_completion_tokens");
    expect_400({{"stop", 123}}, "stop");
    expect_400({{"stop", Json::array({123})}}, "stop");

    {
        Json r = {{"model", "qwen4-spec"},
                  {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                  {"enable_thinking", false},
                  {"thinking_budget_tokens", 4}};
        const auto res2 = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res2 != nullptr && res2->status == 200);
        SEPPIA_TEST_CHECK(engine.calls().back().sampling.constraint == nullptr);
    }
    {
        Json r = {{"model", "qwen4-spec"},
                  {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                  {"max_completion_tokens", 8},
                  {"thinking_budget_tokens", 8}};
        const auto res2 = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res2 != nullptr && res2->status == 200);
        SEPPIA_TEST_CHECK(engine.calls().back().sampling.constraint == nullptr);
    }
}

void test_tool_choice_and_parallel_tool_calls() {
    const text::ChatFormat qfmt = test::make_qwen4_chat_format();
    const Json tools = Json::parse(R"([
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}
    ])");

    FakeConfig qcfg;
    qcfg.model_id = "qwen4-tc";
    qcfg.max_ctx_tokens = 8192;
    qcfg.responder = [&](const Prompt&) {
        return qfmt.tokenizer().encode(
            "</think><tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call><|im_end|>",
            true);
    };
    TestServer qts(std::move(qcfg), qfmt);
    auto& qengine = qts.engine;
    auto& cli = qts.cli;

    const Json base = {
        {"model", "qwen4-tc"},
        {"messages", Json::array({{{"role", "user"}, {"content", "run"}}})},
        {"tools", tools},
    };

    {
        Json r = base;
        r["tool_choice"] = "required";
        const auto res = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const auto calls = qengine.calls();
        SEPPIA_TEST_CHECK(!calls.empty());
        const auto& c = calls.back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        const int32_t think_close = *qfmt.tokenizer().token_id("</think>");
        const int32_t tool_open = *qfmt.tokenizer().token_id("<tool_call>");
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        SEPPIA_TEST_CHECK(c->is_active());
        const int words = static_cast<int>((qfmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bitmask_allows(mask, tool_open));
        SEPPIA_TEST_CHECK(c->try_accept(tool_open));
        const auto valid_seq =
            qfmt.tokenizer().encode("\n<function=read>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>", true);
        const int mark = c->checkpoint();
        for (int32_t id : valid_seq) SEPPIA_TEST_CHECK(c->try_accept(id));
        c->rollback_to(mark);
        const auto bad_seq = qfmt.tokenizer().encode("\n<function=unknown>\n</function>\n</tool_call>", true);
        bool all_ok = true;
        for (int32_t id : bad_seq) {
            if (!c->try_accept(id)) {
                all_ok = false;
                break;
            }
        }
        SEPPIA_TEST_CHECK(!all_ok);
    }

    {
        Json r = base;
        r["tool_choice"] = {{"type", "function"}, {"function", {{"name", "bash"}}}};
        const auto res = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const std::shared_ptr<TokenConstraint> c = qengine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        const int32_t think_close = *qfmt.tokenizer().token_id("</think>");
        const int32_t tool_open = *qfmt.tokenizer().token_id("<tool_call>");
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        SEPPIA_TEST_CHECK(c->try_accept(tool_open));
        const int mark = c->checkpoint();
        const auto bash_seq = qfmt.tokenizer().encode("\n<function=bash>\n</function>\n</tool_call>", true);
        for (int32_t id : bash_seq) SEPPIA_TEST_CHECK(c->try_accept(id));
        c->rollback_to(mark);
        const auto read_seq = qfmt.tokenizer().encode("\n<function=read>\n</function>\n</tool_call>", true);
        bool all_ok = true;
        for (int32_t id : read_seq) {
            if (!c->try_accept(id)) {
                all_ok = false;
                break;
            }
        }
        SEPPIA_TEST_CHECK(!all_ok);
    }

    {
        Json r = base;
        r["parallel_tool_calls"] = false;
        const auto res = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        SEPPIA_TEST_CHECK(body.at("choices")[0].at("message").at("content").is_null());
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls").size(), std::size_t{1});
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls")[0].at("function").at("name").get<std::string>(),
                       "read");

        r["stream"] = true;
        const auto sres = cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(sres->body, saw_done);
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
        Json bad = base;
        bad["tool_choice"] = "required";
        bad["response_format"] = {{"type", "json_object"}};
        const auto res = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    }
    {
        Json r_none = base;
        r_none["tool_choice"] = "none";
        const auto res_none = cli.Post("/v1/chat/completions", r_none.dump(), "application/json");
        SEPPIA_TEST_CHECK(res_none != nullptr && res_none->status == 200);
        const auto call_none = qengine.calls().back();
        SEPPIA_TEST_CHECK(call_none.sampling.constraint == nullptr);

        Json r_no_tools = {{"model", "qwen4-tc"}, {"messages", base.at("messages")}};
        const auto res_plain = cli.Post("/v1/chat/completions", r_no_tools.dump(), "application/json");
        SEPPIA_TEST_CHECK(res_plain != nullptr && res_plain->status == 200);
        SEPPIA_TEST_CHECK(call_none.prompt_ids == qengine.calls().back().prompt_ids);
    }

    {
        Json bad = base;
        bad["tool_choice"] = {{"type", "function"}, {"function", {{"name", "missing_fn"}}}};
        const auto res = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    }
    {
        Json bad = {{"model", "qwen4-tc"},
                    {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
                    {"tool_choice", "required"}};
        const auto res = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    }
    {
        Json bad = base;
        bad["tool_choice"] = "bogus";
        const auto res = cli.Post("/v1/chat/completions", bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    }
    {
        FakeConfig off_cfg;
        off_cfg.model_id = "qwen4-off";
        serve::ServerOptions opts;
        opts.structured_outputs = false;
        TestServer ots(std::move(off_cfg), qfmt, opts);
        Json r = base;
        r["tool_choice"] = "required";
        const auto res = ots.cli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    }

    {
        const text::ChatFormat ifmt = make_inkling_fmt();
        FakeConfig icfg;
        icfg.model_id = "inkling-tc";
        icfg.responder = [&](const Prompt&) {
            std::string s;
            s.append(models::inkling2::k_message_model)
                .append(models::inkling2::k_content_invoke_tool_json)
                .append(R"({"name":"read","args":{"path":"a"}})")
                .append(models::inkling2::k_end_message)
                .append(models::inkling2::k_message_model)
                .append(models::inkling2::k_content_invoke_tool_json)
                .append(R"({"name":"bash","args":{"cmd":"ls"}})")
                .append(models::inkling2::k_end_message)
                .append(models::inkling2::k_end_sampling);
            return ifmt.tokenizer().encode(s, true);
        };
        TestServer its(std::move(icfg), ifmt);
        auto& iengine = its.engine;
        auto& icli = its.cli;
        Json r = base;
        r["model"] = "inkling-tc";
        r["enable_thinking"] = false;
        r["tool_choice"] = {{"type", "function"}, {"function", {{"name", "read"}}}};
        r["parallel_tool_calls"] = false;
        const auto res = icli.Post("/v1/chat/completions", r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "tool_calls");
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("tool_calls").size(), std::size_t{1});
        const std::shared_ptr<TokenConstraint> c = iengine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        const auto seq = ifmt.tokenizer().encode(
            std::string(models::inkling2::k_message_model) +
                std::string(models::inkling2::k_content_invoke_tool_json) +
                R"({"name":"read","args":{"path":"a"}})" +
                std::string(models::inkling2::k_end_message) +
                std::string(models::inkling2::k_end_sampling),
            true);
        for (int32_t id : seq) SEPPIA_TEST_CHECK(c->try_accept(id));
    }
}

void test_responses_and_anthropic_extensions() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "qwen4-multi";
    cfg.max_ctx_tokens = 8192;
    cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode("think tokens here</think>{\"ok\":true}<|im_end|>", true);
    };
    TestServer ts(std::move(cfg), fmt);
    auto& engine = ts.engine;
    auto& cli = ts.cli;

    {
        const Json req = {
            {"model", "qwen4-multi"},
            {"input", "hello"},
            {"temperature", 0.6},
            {"top_p", 0.85},
            {"top_k", 16},
            {"min_p", 0.1},
            {"presence_penalty", 0.7},
            {"frequency_penalty", 0.3},
            {"repeat_penalty", 1.2},
            {"repeat_last_n", 32},
            {"seed", 99},
            {"stop", Json::array({"STOP"})},
            {"parallel_tool_calls", false},
        };
        const auto res = cli.Post("/v1/responses", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_CHECK(body.at("usage").at("input_tokens_details").contains("cached_tokens"));
        SEPPIA_TEST_CHECK(body.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);
        const Sampling sp = engine.calls().back().sampling;
        SEPPIA_TEST_CHECK(std::fabs(sp.min_p - 0.1f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(sp.presence_penalty - 0.7f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(sp.frequency_penalty - 0.3f) < 1e-5f);
        SEPPIA_TEST_CHECK(std::fabs(sp.repeat_penalty - 1.2f) < 1e-5f);
        SEPPIA_TEST_EQ(sp.repeat_last_n, 32);
        SEPPIA_TEST_CHECK(sp.seed.has_value() && *sp.seed == uint64_t{99});

        Json sreq = req;
        sreq["stream"] = true;
        const auto sres = cli.Post("/v1/responses", sreq.dump(), "application/json");
        SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
        const auto events = parse_named_sse(sres->body);
        SEPPIA_TEST_CHECK(!events.empty() && events.back().event == "response.completed");
        const Json& u = events.back().data.at("response").at("usage");
        SEPPIA_TEST_CHECK(u.at("input_tokens_details").contains("cached_tokens"));
        const serve::Json robj_direct =
            serve::responses_object_json("id-r", 1, "m", text::Completion{"t", "ok", {}, "stop", std::nullopt, 5}, 40, 12, "completed", 15);
        SEPPIA_TEST_EQ(robj_direct.at("usage").at("input_tokens_details").at("cached_tokens").get<int>(), 15);
        SEPPIA_TEST_EQ(robj_direct.at("usage").at("output_tokens_details").at("reasoning_tokens").get<int>(), 5);
        SEPPIA_TEST_CHECK(u.at("output_tokens_details").at("reasoning_tokens").get<int>() > 0);
    }

    {
        const Json req = {
            {"model", "qwen4-multi"},
            {"max_tokens", 128},
            {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 3}}},
            {"output_config",
             {{"format",
               {{"type", "json_schema"},
                {"schema", {{"type", "object"}, {"properties", {{"ok", {{"type", "boolean"}}}}}}}}}}},
            {"min_p", 0.08},
            {"presence_penalty", 0.5},
            {"seed", 77},
        };
        const auto res = cli.Post("/v1/messages", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_CHECK(body.at("usage").contains("cache_read_input_tokens"));
        const std::shared_ptr<TokenConstraint> c = engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);

        const int32_t tok_a = fmt.tokenizer().encode("a", false)[0];
        const int32_t think_close = *fmt.tokenizer().token_id("</think>");
        const int words = static_cast<int>((fmt.tokenizer().vocab_size() + 31) / 32);
        std::vector<uint32_t> mask(static_cast<std::size_t>(words), 0u);

        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(tok_a));
        SEPPIA_TEST_CHECK(c->try_accept(tok_a));
        const int mark = c->checkpoint();
        SEPPIA_TEST_CHECK(c->try_accept(tok_a));
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_CHECK(c->fill_bitmask(mask.data(), words));
        SEPPIA_TEST_CHECK(bitmask_allows(mask, think_close));
        SEPPIA_TEST_CHECK(!bitmask_allows(mask, tok_a));
        SEPPIA_TEST_CHECK(!c->try_accept(tok_a));
        c->rollback_to(mark);
        SEPPIA_TEST_CHECK(!c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(tok_a));
        SEPPIA_TEST_CHECK(c->is_active());
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        SEPPIA_TEST_CHECK(c->is_active());
        const auto json_toks = fmt.tokenizer().encode("{\"ok\":true}<|im_end|>", true);
        for (int32_t id : json_toks) SEPPIA_TEST_CHECK(c->try_accept(id));

        Json sreq = req;
        sreq["stream"] = true;
        const auto sres = cli.Post("/v1/messages", sreq.dump(), "application/json");
        SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
        const auto events = parse_named_sse(sres->body);
        bool saw_cache = false;
        for (const auto& ev : events) {
            if (ev.event == "message_delta" && ev.data.at("usage").contains("cache_read_input_tokens")) {
                saw_cache = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_cache);

        for (const Json& bad_val : {Json(0), Json(-5), Json(1.5), Json("10")}) {
            Json bad_bt = req;
            bad_bt["thinking"] = {{"type", "enabled"}, {"budget_tokens", bad_val}};
            const auto bres = cli.Post("/v1/messages", bad_bt.dump(), "application/json");
            SEPPIA_TEST_CHECK(bres != nullptr && bres->status == 400);
        }
        Json huge_bt = req;
        huge_bt["thinking"] = {{"type", "enabled"}, {"budget_tokens", 1e30}};
        const auto hres = cli.Post("/v1/messages", huge_bt.dump(), "application/json");
        SEPPIA_TEST_CHECK(hres != nullptr && hres->status == 200);
    }

    {
        FakeConfig tcfg;
        tcfg.model_id = "qwen4-anth-tc";
        tcfg.responder = [&](const Prompt&) {
            return fmt.tokenizer().encode(
                "</think><tool_call>\n<function=f1>\n</function>\n</tool_call>"
                "<tool_call>\n<function=f2>\n</function>\n</tool_call><|im_end|>",
                true);
        };
        TestServer tts(std::move(tcfg), fmt);
        auto& tcli = tts.cli;
        const Json req = {
            {"model", "qwen4-anth-tc"},
            {"max_tokens", 64},
            {"messages", Json::array({{{"role", "user"}, {"content", "call"}}})},
            {"tools", Json::array({{{"name", "f1"}, {"input_schema", {{"type", "object"}}}},
                                   {{"name", "f2"}, {"input_schema", {{"type", "object"}}}}})},
            {"tool_choice", {{"type", "auto"}, {"disable_parallel_tool_use", true}}},
        };
        const auto res = tcli.Post("/v1/messages", req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        int tool_use_count = 0;
        for (const Json& blk : body.at("content")) {
            if (blk.at("type") == "tool_use") ++tool_use_count;
        }
        SEPPIA_TEST_EQ(tool_use_count, 1);
        SEPPIA_TEST_EQ(body.at("stop_reason").get<std::string>(), "tool_use");
    }

}

void test_cors_preflight_with_api_key() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    {
        FakeConfig cfg;
        cfg.model_id = "cors-test";
        serve::ServerOptions opts;
        opts.api_key = "secret-key";
        opts.cors_origin = "*";
        TestServer ts(std::move(cfg), fmt, opts);

        const auto pre = ts.cli.Options("/v1/chat/completions");
        SEPPIA_TEST_CHECK(pre != nullptr);
        SEPPIA_TEST_EQ(pre->status, 204);
        SEPPIA_TEST_EQ(pre->get_header_value("Access-Control-Allow-Origin"), std::string("*"));
        SEPPIA_TEST_CHECK(pre->get_header_value("Access-Control-Allow-Methods").find("OPTIONS") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(pre->get_header_value("Access-Control-Allow-Headers").find("Authorization") !=
                          std::string::npos);

        const auto get =
            ts.cli.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer secret-key"}});
        SEPPIA_TEST_CHECK(get != nullptr && get->status == 200);
        SEPPIA_TEST_EQ(get->get_header_value("Access-Control-Allow-Origin"), std::string("*"));
    }
    {
        FakeConfig cfg;
        cfg.model_id = "cors-off";
        serve::ServerOptions off_opts;
        off_opts.cors_origin = "";
        TestServer ots(std::move(cfg), fmt, off_opts);
        const auto off_pre = ots.cli.Options("/v1/chat/completions");
        SEPPIA_TEST_CHECK(off_pre != nullptr && off_pre->status == 405);
    }
    {
        FakeEngine eng(FakeConfig{});
        for (const std::string& bad :
             {std::string("*\r\nX-Injected: 1"), std::string("https://a\nb"),
              std::string("https://a") + '\0' + "b"}) {
            serve::ServerOptions bad_opts;
            bad_opts.cors_origin = bad;
            SEPPIA_TEST_THROWS((void)serve::Server(eng, fmt, bad_opts), std::invalid_argument);
        }
    }
}


void check_openai_error_envelope(const Json& err, std::string_view expected_type, int expected_code) {
    SEPPIA_TEST_CHECK(err.contains("error") && err.at("error").is_object());
    const Json& e = err.at("error");
    SEPPIA_TEST_CHECK(e.contains("message") && e.at("message").is_string() && !e.at("message").get_ref<const std::string&>().empty());
    SEPPIA_TEST_EQ(e.at("type").get<std::string>(), std::string(expected_type));
    SEPPIA_TEST_CHECK(e.contains("param"));
    SEPPIA_TEST_EQ(e.at("code").get<int>(), expected_code);
}

void test_stop_length_errors_and_response_format() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "qwen4-contract";
    cfg.max_ctx_tokens = 8192;
    cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode("</think>alpha beta END gamma delta epsilon<|im_end|>", true);
    };
    serve::ServerOptions opts;
    opts.api_key = "k-secret";
    TestServer ts(std::move(cfg), fmt, opts);
    const httplib::Headers auth{{"Authorization", "Bearer k-secret"}};

    for (const Json& stop_val : {Json("END"), Json::array({"ZZZ", "END"})}) {
        const Json req = {
            {"model", "qwen4-contract"},
            {"messages", Json::array({{{"role", "user"}, {"content", "go"}}})},
            {"stop", stop_val},
        };
        const auto res = ts.cli.Post("/v1/chat/completions", auth, req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const Json body = Json::parse(res->body);
        SEPPIA_TEST_EQ(body.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
        SEPPIA_TEST_EQ(body.at("choices")[0].at("message").at("content").get<std::string>(), "alpha beta");

        Json sreq = req;
        sreq["stream"] = true;
        const auto sres = ts.cli.Post("/v1/chat/completions", auth, sreq.dump(), "application/json");
        SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(sres->body, saw_done);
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
        const Json req = {
            {"model", "qwen4-contract"},
            {"messages", Json::array({{{"role", "user"}, {"content", "go"}}})},
            {cap_key, 2},
        };
        const auto res = ts.cli.Post("/v1/chat/completions", auth, req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        SEPPIA_TEST_EQ(Json::parse(res->body).at("choices")[0].at("finish_reason").get<std::string>(),
                       "length");

        Json sreq = req;
        sreq["stream"] = true;
        const auto sres = ts.cli.Post("/v1/chat/completions", auth, sreq.dump(), "application/json");
        SEPPIA_TEST_CHECK(sres != nullptr && sres->status == 200);
        bool saw_done = false;
        const auto chunks = parse_openai_sse_chunks(sres->body, saw_done);
        SEPPIA_TEST_CHECK(saw_done && !chunks.empty());
        SEPPIA_TEST_EQ(chunks.back().at("choices")[0].at("finish_reason").get<std::string>(), "length");
    }

    for (const Json& bad : {
             Json{{"model", "qwen4-contract"}, {"messages", Json::array()}},
             Json{{"model", "qwen4-contract"}},
             Json{{"model", "qwen4-contract"}, {"messages", "not-an-array"}},
         }) {
        const auto res = ts.cli.Post("/v1/chat/completions", auth, bad.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
        check_openai_error_envelope(Json::parse(res->body), "invalid_request_error", 400);
    }
    {
        const auto res = ts.cli.Post("/v1/chat/completions", auth, "{not json", "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
        check_openai_error_envelope(Json::parse(res->body), "invalid_request_error", 400);
    }
    {
        const auto g404 = ts.cli.Get("/v1/does-not-exist", auth);
        SEPPIA_TEST_CHECK(g404 != nullptr && g404->status == 404);
        check_openai_error_envelope(Json::parse(g404->body), "not_found_error", 404);

        const auto p404 = ts.cli.Post("/v1/does-not-exist", auth, "{}", "application/json");
        SEPPIA_TEST_CHECK(p404 != nullptr && p404->status == 404);
        check_openai_error_envelope(Json::parse(p404->body), "not_found_error", 404);
    }
    {
        const auto g401 = ts.cli.Get("/v1/models");
        SEPPIA_TEST_CHECK(g401 != nullptr && g401->status == 401);
        check_openai_error_envelope(Json::parse(g401->body), "authentication_error", 401);

        const auto p401 = ts.cli.Post("/v1/chat/completions",
                                      httplib::Headers{{"Authorization", "Bearer wrong"}},
                                      "{}", "application/json");
        SEPPIA_TEST_CHECK(p401 != nullptr && p401->status == 401);
        check_openai_error_envelope(Json::parse(p401->body), "authentication_error", 401);
    }

    const Json base_rf = {
        {"model", "qwen4-contract"},
        {"messages", Json::array({{{"role", "user"}, {"content", "json"}}})},
    };
    {
        Json r = base_rf;
        r["response_format"] = {{"type", "text"}};
        const auto res = ts.cli.Post("/v1/chat/completions", auth, r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        SEPPIA_TEST_CHECK(ts.engine.calls().back().sampling.constraint == nullptr);
    }
    {
        Json r = base_rf;
        r["response_format"] = {{"type", "json_object"}};
        const auto res = ts.cli.Post("/v1/chat/completions", auth, r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        const int32_t think_close = *fmt.tokenizer().token_id("</think>");
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        const int mark = c->checkpoint();
        for (int32_t id : fmt.tokenizer().encode(R"({"k":1}<|im_end|>)", true)) {
            SEPPIA_TEST_CHECK(c->try_accept(id));
        }
        c->rollback_to(mark);
        const auto bad_toks = fmt.tokenizer().encode("plain text", false);
        SEPPIA_TEST_CHECK(!bad_toks.empty() && !c->try_accept(bad_toks[0]));
    }
    {
        Json r = base_rf;
        r["response_format"] = {
            {"type", "json_schema"},
            {"json_schema",
             {{"name", "ans"},
              {"strict", true},
              {"schema",
               {{"type", "object"},
                {"properties", {{"ok", {{"type", "boolean"}}}}},
                {"required", Json::array({"ok"})},
                {"additionalProperties", false}}}}},
        };
        const auto res = ts.cli.Post("/v1/chat/completions", auth, r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 200);
        const auto c = ts.engine.calls().back().sampling.constraint;
        SEPPIA_TEST_CHECK(c != nullptr);
        const int32_t think_close = *fmt.tokenizer().token_id("</think>");
        SEPPIA_TEST_CHECK(c->try_accept(think_close));
        const int mark = c->checkpoint();
        for (int32_t id : fmt.tokenizer().encode(R"({"ok":true}<|im_end|>)", true)) {
            SEPPIA_TEST_CHECK(c->try_accept(id));
        }
        c->rollback_to(mark);
        bool all_ok = true;
        for (int32_t id : fmt.tokenizer().encode(R"({"ok":123}<|im_end|>)", true)) {
            if (!c->try_accept(id)) {
                all_ok = false;
                break;
            }
        }
        SEPPIA_TEST_CHECK(!all_ok);
    }
    for (const Json& bad_rf : {
             Json("json_object"),
             Json{{"type", "xml"}},
             Json{{"type", "json_schema"}, {"json_schema", {{"name", "missing_schema"}}}},
         }) {
        Json r = base_rf;
        r["response_format"] = bad_rf;
        const auto res = ts.cli.Post("/v1/chat/completions", auth, r.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
        const Json err = Json::parse(res->body);
        check_openai_error_envelope(err, "invalid_request_error", 400);
        SEPPIA_TEST_EQ(err.at("error").at("param").get<std::string>(), "response_format");
    }
    {
        FakeConfig off_cfg;
        off_cfg.model_id = "qwen4-so-off";
        serve::ServerOptions off_opts;
        off_opts.structured_outputs = false;
        TestServer ots(std::move(off_cfg), fmt, off_opts);
        for (const Json& rf : {
                 Json{{"type", "json_object"}},
                 Json{{"type", "json_schema"},
                      {"json_schema", {{"name", "x"}, {"schema", {{"type", "object"}}}}}},
             }) {
            Json r = base_rf;
            r["model"] = "qwen4-so-off";
            r["response_format"] = rf;
            const auto res = ots.cli.Post("/v1/chat/completions", r.dump(), "application/json");
            SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
            const Json err = Json::parse(res->body);
            check_openai_error_envelope(err, "invalid_request_error", 400);
            SEPPIA_TEST_EQ(err.at("error").at("param").get<std::string>(), "response_format");
        }
    }
}

void test_chat_completions_timings() {
    {
        GenerateStats st{};
        st.prompt_tokens = 250;
        st.reused_tokens = 200;
        st.generated_tokens = 21;
        st.prefill_s = 0.05;
        st.decode_s = 0.2;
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
        SEPPIA_TEST_CHECK(!t.contains("spec_rounds"));
        SEPPIA_TEST_CHECK(!t.contains("draft_n_accepted"));
    }
    {
        GenerateStats st{};
        st.prompt_tokens = 10;
        st.reused_tokens = 99;
        st.generated_tokens = 1;
        st.prefill_s = 0.0;
        st.decode_s = 0.02;
        st.spec_rounds = 4;
        st.spec_accepted_tokens = 11;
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
        GenerateStats zero{};
        zero.prefill_s = 0.0;
        zero.decode_s = 0.0;
        const serve::Json t = serve::timings_json(zero);
        SEPPIA_TEST_NEAR(t.at("prompt_per_second").get<double>(), 0.0, 1e-9);
        SEPPIA_TEST_NEAR(t.at("predicted_per_second").get<double>(), 0.0, 1e-9);
    }

    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "qwen4-timings";
    cfg.max_ctx_tokens = 8192;
    cfg.token_delay_s = 0.002;
    cfg.responder = [&](const Prompt&) {
        return fmt.tokenizer().encode("</think>one two three four<|im_end|>", true);
    };
    TestServer ts(std::move(cfg), fmt);

    const Json req1 = {
        {"model", "qwen4-timings"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hello"}}})},
    };
    const auto r1 = ts.cli.Post("/v1/chat/completions", req1.dump(), "application/json");
    SEPPIA_TEST_CHECK(r1 != nullptr && r1->status == 200);
    const Json b1 = Json::parse(r1->body);
    SEPPIA_TEST_CHECK(b1.contains("timings") && b1.at("timings").is_object());
    const Json& t1 = b1.at("timings");
    SEPPIA_TEST_EQ(t1.at("cache_n").get<int>(), 0);
    SEPPIA_TEST_EQ(t1.at("prompt_n").get<int>(), b1.at("usage").at("prompt_tokens").get<int>());
    SEPPIA_TEST_EQ(t1.at("predicted_n").get<int>(), b1.at("usage").at("completion_tokens").get<int>());
    SEPPIA_TEST_CHECK(t1.at("prompt_ms").get<double>() >= 0.0);
    SEPPIA_TEST_CHECK(t1.at("predicted_ms").get<double>() > 0.0);
    SEPPIA_TEST_CHECK(t1.at("predicted_per_second").get<double>() > 0.0);
    SEPPIA_TEST_CHECK(!t1.contains("spec_rounds"));

    const Json req_stream_usage = {
        {"model", "qwen4-timings"},
        {"messages",
         Json::array({{{"role", "user"}, {"content", "hello"}},
                      {{"role", "assistant"}, {"content", "one two three four"}},
                      {{"role", "user"}, {"content", "again"}}})},
        {"stream", true},
        {"stream_options", {{"include_usage", true}}},
    };
    const auto rs1 = ts.cli.Post("/v1/chat/completions", req_stream_usage.dump(), "application/json");
    SEPPIA_TEST_CHECK(rs1 != nullptr && rs1->status == 200);
    bool saw_done = false;
    const std::vector<Json> chunks1 = parse_openai_sse_chunks(rs1->body, saw_done);
    SEPPIA_TEST_CHECK(saw_done && chunks1.size() >= 3);
    for (std::size_t i = 0; i + 1 < chunks1.size(); ++i) {
        SEPPIA_TEST_CHECK(!chunks1[i].contains("timings"));
    }
    const Json& last1 = chunks1.back();
    SEPPIA_TEST_CHECK(last1.at("choices").empty());
    SEPPIA_TEST_CHECK(last1.contains("usage") && last1.contains("timings"));
    SEPPIA_TEST_EQ(last1.at("timings").at("cache_n").get<int>() +
                       last1.at("timings").at("prompt_n").get<int>(),
                   last1.at("usage").at("prompt_tokens").get<int>());
    SEPPIA_TEST_EQ(last1.at("timings").at("predicted_n").get<int>(),
                   last1.at("usage").at("completion_tokens").get<int>());
    SEPPIA_TEST_CHECK(last1.at("timings").at("predicted_per_second").get<double>() > 0.0);

    const Json req_stream_plain = {
        {"model", "qwen4-timings"},
        {"messages", Json::array({{{"role", "user"}, {"content", "plain stream"}}})},
        {"stream", true},
    };
    const auto rs2 = ts.cli.Post("/v1/chat/completions", req_stream_plain.dump(), "application/json");
    SEPPIA_TEST_CHECK(rs2 != nullptr && rs2->status == 200);
    const std::vector<Json> chunks2 = parse_openai_sse_chunks(rs2->body, saw_done);
    SEPPIA_TEST_CHECK(saw_done && chunks2.size() >= 2);
    for (std::size_t i = 0; i + 1 < chunks2.size(); ++i) {
        SEPPIA_TEST_CHECK(!chunks2[i].contains("timings"));
    }
    const Json& last2 = chunks2.back();
    SEPPIA_TEST_EQ(last2.at("choices")[0].at("finish_reason").get<std::string>(), "stop");
    SEPPIA_TEST_CHECK(last2.contains("timings") && last2.at("timings").is_object());
    SEPPIA_TEST_CHECK(last2.at("timings").at("prompt_n").get<int>() > 0);
    SEPPIA_TEST_CHECK(last2.at("timings").at("predicted_n").get<int>() > 0);
    SEPPIA_TEST_CHECK(last2.at("timings").at("predicted_per_second").get<double>() > 0.0);
}

void test_anthropic_branch_checkpoint_split() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "qwen4-branch";
    cfg.max_ctx_tokens = 8192;
    cfg.responder = [&](const Prompt&) { return fmt.tokenizer().encode("</think>ok<|im_end|>", true); };
    TestServer ts(std::move(cfg), fmt);

    const Json tools = Json::array({{{"name", "read_file"},
                                     {"description", "Read file"},
                                     {"input_schema",
                                      {{"type", "object"},
                                       {"properties", {{"path", {{"type", "string"}}}}},
                                       {"required", Json::array({"path"})}}}}});
    const Json tool_res = {{"type", "tool_result"}, {"tool_use_id", "toolu_01"}, {"content", "body"}};
    const Json base_msgs = Json::array({
        {{"role", "user"}, {"content", "Summarize notes.txt"}},
        {{"role", "assistant"},
         {"content",
          Json::array({{{"type", "tool_use"},
                        {"id", "toolu_01"},
                        {"name", "read_file"},
                        {"input", {{"path", "notes.txt"}}}}})}},
    });

    Json req_a = {{"model", "qwen4-branch"},
                  {"max_tokens", 8},
                  {"system", "You are a coding agent."},
                  {"tools", tools},
                  {"messages", base_msgs}};
    req_a["messages"].push_back({{"role", "user"}, {"content", Json::array({tool_res})}});

    Json req_s = {{"model", "qwen4-branch"},
                  {"max_tokens", 8},
                  {"system", "You are a coding agent."},
                  {"tools", tools},
                  {"messages", base_msgs}};
    req_s["messages"].push_back(
        {{"role", "user"},
         {"content", Json::array({tool_res, {{"type", "text"}, {"text", "Describe your action."}}})}});

    const auto res_a = ts.cli.Post("/v1/messages", req_a.dump(), "application/json");
    SEPPIA_TEST_CHECK(res_a != nullptr && res_a->status == 200);
    const auto res_s = ts.cli.Post("/v1/messages", req_s.dump(), "application/json");
    SEPPIA_TEST_CHECK(res_s != nullptr && res_s->status == 200);

    const auto calls = ts.engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{2});
    const auto& ca = calls[0];
    const auto& cs = calls[1];
    SEPPIA_TEST_CHECK(ca.checkpoint_split > 0);
    SEPPIA_TEST_CHECK(static_cast<std::size_t>(ca.checkpoint_split) < ca.prompt_ids.size());
    SEPPIA_TEST_CHECK(static_cast<std::size_t>(ca.checkpoint_split) < cs.prompt_ids.size());
    SEPPIA_TEST_CHECK(std::equal(ca.prompt_ids.begin(),
                                 ca.prompt_ids.begin() + static_cast<std::ptrdiff_t>(ca.checkpoint_split),
                                 cs.prompt_ids.begin()));
}

void test_context_length_exceeded_message() {
    const text::ChatFormat fmt = test::make_qwen4_chat_format();
    FakeConfig cfg;
    cfg.model_id = "ctx-err";
    cfg.max_ctx_tokens = 256;
    TestServer ts(std::move(cfg), fmt);
    Json body = {{"model", "ctx-err"},
                 {"messages", Json::array({{{"role", "user"}, {"content", std::string(1200, 'a')}}})}};
    const auto res = ts.cli.Post("/v1/chat/completions", body.dump(), "application/json");
    SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    const Json err = Json::parse(res->body);
    const std::string msg = err.at("error").at("message").get<std::string>();
    SEPPIA_TEST_CHECK(msg.find("maximum context length") != std::string::npos);
    SEPPIA_TEST_CHECK(msg.find("context_length_exceeded") != std::string::npos);
}

}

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
    });
}
