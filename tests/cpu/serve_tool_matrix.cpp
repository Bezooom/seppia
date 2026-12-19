#include "engine/fake.h"
#include "nemochonk_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "serve/http.h"
#include "serve/reactor.h"
#include "serve/router.h"
#include "serve_test_helpers.h"
#include "test_support.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;
using Json = nlohmann::json;

struct CollectedSse {
    bool done = false;
    bool saw_role_assistant = false;
    std::string reasoning;
    std::string content;
    std::string finish_reason;
    std::vector<Json> tool_calls;
};

CollectedSse collect_openai_sse(const std::string& body) {
    CollectedSse out;
    const auto chunks = parse_openai_sse_chunks(body, out.done);
    SEPPIA_TEST_CHECK(out.done);
    SEPPIA_TEST_CHECK(!chunks.empty());
    for (const Json& chunk : chunks) {
        SEPPIA_TEST_EQ(chunk.at("object").get<std::string>(), std::string("chat.completion.chunk"));
        if (chunk.at("choices").empty()) continue;
        const Json& c0 = chunk.at("choices")[0];
        if (!c0.at("finish_reason").is_null()) {
            out.finish_reason = c0.at("finish_reason").get<std::string>();
        }
        const Json& d = c0.at("delta");
        if (d.contains("role") && d.at("role").is_string() &&
            d.at("role").get<std::string>() == "assistant") {
            out.saw_role_assistant = true;
        }
        if (d.contains("reasoning_content") && d.at("reasoning_content").is_string()) {
            out.reasoning += d.at("reasoning_content").get<std::string>();
        }
        if (d.contains("content") && d.at("content").is_string()) {
            out.content += d.at("content").get<std::string>();
        }
        if (!d.contains("tool_calls")) continue;
        for (const Json& tc : d.at("tool_calls")) {
            const std::size_t idx = tc.at("index").get<std::size_t>();
            if (tc.contains("id")) {
                SEPPIA_TEST_EQ(idx, out.tool_calls.size());
                SEPPIA_TEST_EQ(tc.at("type").get<std::string>(), std::string("function"));
                out.tool_calls.push_back(Json{{"id", tc.at("id")},
                                              {"name", tc.at("function").at("name")},
                                              {"arguments", tc.at("function").at("arguments")}});
            } else {
                SEPPIA_TEST_CHECK(idx < out.tool_calls.size());
                SEPPIA_TEST_CHECK(!tc.at("function").contains("name"));
                out.tool_calls[idx]["arguments"] =
                    out.tool_calls[idx]["arguments"].get<std::string>() +
                    tc.at("function").at("arguments").get<std::string>();
            }
        }
    }
    SEPPIA_TEST_CHECK(out.saw_role_assistant);
    return out;
}

struct SyncResponse {
    std::string reasoning;
    std::string content;
    std::string finish_reason;
    std::vector<Json> tool_calls;
};

SyncResponse parse_sync_chat(const Json& body) {
    SEPPIA_TEST_EQ(body.at("object").get<std::string>(), std::string("chat.completion"));
    const Json& c0 = body.at("choices")[0];
    const Json& msg = c0.at("message");
    SyncResponse out;
    out.finish_reason = c0.at("finish_reason").get<std::string>();
    if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
        out.reasoning = msg.at("reasoning_content").get<std::string>();
    }
    if (msg.contains("content") && msg.at("content").is_string()) {
        out.content = msg.at("content").get<std::string>();
    }
    if (msg.contains("tool_calls") && msg.at("tool_calls").is_array()) {
        for (const Json& tc : msg.at("tool_calls")) {
            SEPPIA_TEST_EQ(tc.at("type").get<std::string>(), std::string("function"));
            out.tool_calls.push_back(Json{{"id", tc.at("id")},
                                          {"name", tc.at("function").at("name")},
                                          {"arguments", tc.at("function").at("arguments")}});
        }
    }
    return out;
}

void assert_sync_and_sse_parity(const SyncResponse& sync_res, const CollectedSse& sse_res,
                                bool require_valid_json = true) {
    SEPPIA_TEST_EQ(sync_res.finish_reason, sse_res.finish_reason);
    SEPPIA_TEST_EQ(sync_res.reasoning, sse_res.reasoning);
    SEPPIA_TEST_EQ(sync_res.content, sse_res.content);
    SEPPIA_TEST_EQ(sync_res.tool_calls.size(), sse_res.tool_calls.size());
    for (std::size_t i = 0; i < sync_res.tool_calls.size(); ++i) {
        SEPPIA_TEST_EQ(sync_res.tool_calls[i].at("name").get<std::string>(),
                       sse_res.tool_calls[i].at("name").get<std::string>());
        const std::string& raw_a = sync_res.tool_calls[i].at("arguments").get_ref<const std::string&>();
        const std::string& raw_b = sse_res.tool_calls[i].at("arguments").get_ref<const std::string&>();
        if (require_valid_json) {
            const Json a = Json::parse(raw_a);
            const Json b = Json::parse(raw_b);
            SEPPIA_TEST_CHECK(a.is_object());
            SEPPIA_TEST_EQ(a, b);
        } else {
            SEPPIA_TEST_EQ(raw_a, raw_b);
        }
    }
}

Json tool_schemas() {
    return Json::parse(R"([
        {"type":"function","function":{"name":"write_file","description":"Write file","parameters":{
            "type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}},
        {"type":"function","function":{"name":"read_file","description":"Read file","parameters":{
            "type":"object","properties":{"path":{"type":"string"}}}}}
    ])");
}

std::string prompt_key_from_text(const std::string& rendered) {
    for (const char* tag : {"CASE_CLEAN", "CASE_EMBEDDED", "CASE_TRUNC_EOF", "CASE_TRUNC_STOP",
                            "CASE_NAMELESS", "CASE_MIXED", "CASE_PARALLEL", "CASE_SELF_CORRECT"}) {
        if (rendered.find(tag) != std::string::npos) return tag;
    }
    return "CASE_CLEAN";
}

std::vector<int32_t> mistral_reply_for_case(const text::ChatFormat& fmt, const std::string& key) {
    const auto& tok = fmt.tokenizer();
    const auto enc_special = [&](std::string_view s) { return tok.encode(std::string(s), true); };
    if (key == "CASE_EMBEDDED") {
        std::vector<int32_t> ids;
        auto push_all = [&](const std::vector<int32_t>& v) {
            ids.insert(ids.end(), v.begin(), v.end());
        };
        push_all(enc_special("[THINK]embedding control tags[/THINK]\n[TOOL_CALLS]write_file[ARGS]"));
        push_all(tok.encode(R"({"path":"a.py","content":"x = ')", false));
        ids.push_back(*tok.token_id("[THINK]"));
        push_all(tok.encode(" ", false));
        ids.push_back(*tok.token_id("[TOOL_CALLS]"));
        push_all(tok.encode(" ", false));
        ids.push_back(*tok.token_id("[/THINK]"));
        push_all(tok.encode(" ", false));
        ids.push_back(*tok.token_id("[ARGS]"));
        push_all(tok.encode(R"(' \"quoted\" \\ end \u0022 é中😀"})", false));
        ids.push_back(*tok.token_id("</s>"));
        return ids;
    }
    if (key == "CASE_TRUNC_EOF") {
        return enc_special(
            R"([THINK]editing[/THINK][TOOL_CALLS]write_file[ARGS]{"path":"a.py","content":"def f():\n    return 'cut)");
    }
    if (key == "CASE_TRUNC_STOP") {
        return enc_special(
            R"([TOOL_CALLS]write_file[ARGS]{"path":"a.py","items":[1,2</s>)");
    }
    if (key == "CASE_NAMELESS") {
        return enc_special("[TOOL_CALLS]plain fallback text</s>");
    }
    if (key == "CASE_MIXED") {
        return enc_special(
            R"([TOOL_CALLS]read_file[ARGS]{"path":"ok.py"}[TOOL_CALLS]write_file[ARGS]{"path":"cut.py","content":"partial)");
    }
    if (key == "CASE_PARALLEL") {
        return enc_special(
            R"([TOOL_CALLS]read_file[CALL_ID]cid_1[ARGS]{"path":"a.py"}[TOOL_CALLS]write_file[CALL_ID]cid_2[ARGS]{"path":"b.py","content":"ok"}</s>)");
    }
    if (key == "CASE_SELF_CORRECT") {
        return enc_special(
            R"([THINK]fixing previous malformed JSON[/THINK][TOOL_CALLS]write_file[ARGS]{"path":"fixed.py","content":"print(1)\n"}</s>)");
    }
    return enc_special(
        R"([THINK]clean plan[/THINK]Working.[TOOL_CALLS]read_file[ARGS]{"path":"clean.py"}</s>)");
}

std::vector<int32_t> qwen_reply_for_case(const text::ChatFormat& fmt, const std::string& key) {
    const auto& tok = fmt.tokenizer();
    const auto enc_special = [&](std::string_view s) { return tok.encode(std::string(s), true); };
    if (key == "CASE_EMBEDDED") {
        std::vector<int32_t> ids;
        auto push_all = [&](const std::vector<int32_t>& v) {
            ids.insert(ids.end(), v.begin(), v.end());
        };
        push_all(enc_special("embedding control tags</think>"));
        ids.push_back(*tok.token_id("<tool_call>"));
        push_all(tok.encode(R"({"name":"write_file","arguments":{"path":"a.py","content":"x = ')", false));
        ids.push_back(*tok.token_id("</tool_call>"));
        push_all(tok.encode(" ", false));
        ids.push_back(*tok.token_id("<tool_call>"));
        push_all(tok.encode(" ", false));
        ids.push_back(*tok.token_id("<think>"));
        push_all(tok.encode(R"(' [THINK] [TOOL_CALLS] \"quoted\" \\ end \u0022 é中😀"}})", false));
        ids.push_back(*tok.token_id("</tool_call>"));
        ids.push_back(*tok.token_id("<|im_end|>"));
        return ids;
    }
    if (key == "CASE_TRUNC_EOF") {
        return enc_special(
            R"(editing</think><tool_call>{"name":"write_file","arguments":{"path":"a.py","content":"def f():\n    return 'cut)");
    }
    if (key == "CASE_TRUNC_STOP") {
        return enc_special(
            R"(</think><tool_call>{"name":"write_file","arguments":{"path":"a.py","items":[1,2<|im_end|>)");
    }
    if (key == "CASE_NAMELESS") {
        return enc_special("</think><tool_call>plain fallback text</tool_call><|im_end|>");
    }
    if (key == "CASE_MIXED") {
        return enc_special(
            R"(</think><tool_call>{"name":"read_file","arguments":{"path":"ok.py"}}</tool_call><tool_call>{"name":"write_file","arguments":{"path":"cut.py","content":"partial)");
    }
    if (key == "CASE_PARALLEL") {
        return enc_special(
            R"(</think><tool_call>{"name":"read_file","arguments":{"path":"a.py"}}</tool_call><tool_call>{"name":"write_file","arguments":{"path":"b.py","content":"ok"}}</tool_call><|im_end|>)");
    }
    if (key == "CASE_SELF_CORRECT") {
        return enc_special(
            R"(fixing previous malformed JSON</think><tool_call>{"name":"write_file","arguments":{"path":"fixed.py","content":"print(1)\n"}}</tool_call><|im_end|>)");
    }
    return enc_special(
        R"(clean plan</think>Working.<tool_call>{"name":"read_file","arguments":{"path":"clean.py"}}</tool_call><|im_end|>)");
}

void verify_dialect_http_matrix(const std::string& model_id, const text::ChatFormat& fmt,
                                bool is_mistral) {
    std::mutex mu;
    std::string last_rendered_prompt;

    FakeConfig cfg;
    cfg.model_id = model_id;
    cfg.max_ctx_tokens = 16384;
    cfg.chunk_tokens = 2;
    cfg.responder = [&](const Prompt& prompt) {
        const std::string rendered = fmt.tokenizer().decode(prompt.ids);
        {
            std::lock_guard lk(mu);
            last_rendered_prompt = rendered;
        }
        const std::string key = prompt_key_from_text(rendered);
        return is_mistral ? mistral_reply_for_case(fmt, key) : qwen_reply_for_case(fmt, key);
    };

    serve::ServerOptions opts;
    opts.model_id = model_id;
    opts.max_queue = 32;
    TestServer ts(std::move(cfg), fmt, opts);

    auto run_pair = [&](const Json& req,
                        bool require_valid_json = true) -> std::pair<SyncResponse, CollectedSse> {
        Json s0 = req;
        s0["stream"] = false;
        const SyncResponse sync_res = parse_sync_chat(post_json(ts.cli, "/v1/chat/completions", s0));
        Json s1 = req;
        s1["stream"] = true;
        const CollectedSse sse_res =
            collect_openai_sse(post_raw(ts.cli, "/v1/chat/completions", s1.dump(), 200).body);
        assert_sync_and_sse_parity(sync_res, sse_res, require_valid_json);
        return {sync_res, sse_res};
    };

    {
        const Json req = chat_req(model_id, "CASE_CLEAN", {{"tools", tool_schemas()}});
        const auto [sr, sse] = run_pair(req);
        SEPPIA_TEST_EQ(sr.finish_reason, "tool_calls");
        SEPPIA_TEST_EQ(sr.reasoning, "clean plan");
        SEPPIA_TEST_EQ(sr.content, "Working.");
        SEPPIA_TEST_EQ(sr.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(sr.tool_calls[0].at("name").get<std::string>(), "read_file");
        SEPPIA_TEST_EQ(Json::parse(sr.tool_calls[0].at("arguments").get<std::string>()).at("path").get<std::string>(),
                       "clean.py");
    }

    {
        const Json req = chat_req(model_id, "CASE_EMBEDDED", {{"tools", tool_schemas()}});
        const auto [sr, sse] = run_pair(req);
        SEPPIA_TEST_EQ(sr.finish_reason, "tool_calls");
        SEPPIA_TEST_EQ(sr.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(sr.tool_calls[0].at("name").get<std::string>(), "write_file");
        const Json args = Json::parse(sr.tool_calls[0].at("arguments").get<std::string>());
        const std::string content = args.at("content").get<std::string>();
        SEPPIA_TEST_CHECK(content.find("[THINK]") != std::string::npos);
        SEPPIA_TEST_CHECK(content.find("[TOOL_CALLS]") != std::string::npos);
        SEPPIA_TEST_CHECK(content.find("é中😀") != std::string::npos);
        if (!is_mistral) {
            SEPPIA_TEST_CHECK(content.find("</tool_call>") != std::string::npos);
            SEPPIA_TEST_CHECK(content.find("<tool_call>") != std::string::npos);
            SEPPIA_TEST_CHECK(content.find("<think>") != std::string::npos);
        } else {
            SEPPIA_TEST_CHECK(content.find("[/THINK]") != std::string::npos);
            SEPPIA_TEST_CHECK(content.find("[ARGS]") != std::string::npos);
        }
    }

    {
        const Json req = chat_req(model_id, "CASE_TRUNC_EOF", {{"tools", tool_schemas()}});
        const auto [sr, sse] = run_pair(req, false);
        SEPPIA_TEST_EQ(sr.finish_reason, "length");
        SEPPIA_TEST_EQ(sr.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(sr.tool_calls[0].at("name").get<std::string>(), "write_file");
        const std::string raw_trunc = sr.tool_calls[0].at("arguments").get<std::string>();
        SEPPIA_TEST_CHECK(raw_trunc.find("def f():") != std::string::npos);

        const Json turn2_req = {
            {"model", model_id},
            {"tools", tool_schemas()},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "Fix a.py"}},
                 {{"role", "assistant"},
                  {"content", nullptr},
                  {"tool_calls",
                   Json::array({{{"id", sr.tool_calls[0].at("id")},
                                 {"type", "function"},
                                 {"function", {{"name", "write_file"}, {"arguments", raw_trunc}}}}})}},
                 {{"role", "tool"},
                  {"tool_call_id", sr.tool_calls[0].at("id")},
                  {"content", "Error: Unterminated string in JSON arguments"}},
                 {{"role", "user"}, {"content", "CASE_SELF_CORRECT"}},
             })},
        };
        const auto [t2, t2_sse] = run_pair(turn2_req, true);
        SEPPIA_TEST_EQ(t2.finish_reason, "tool_calls");
        SEPPIA_TEST_EQ(t2.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(t2.tool_calls[0].at("name").get<std::string>(), "write_file");
        SEPPIA_TEST_EQ(Json::parse(t2.tool_calls[0].at("arguments").get<std::string>())
                           .at("path")
                           .get<std::string>(),
                       "fixed.py");
    }

    {
        const Json req = chat_req(model_id, "CASE_TRUNC_STOP", {{"tools", tool_schemas()}});
        const auto [sr, sse] = run_pair(req, false);
        SEPPIA_TEST_EQ(sr.finish_reason, "tool_calls");
        SEPPIA_TEST_EQ(sr.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(sr.tool_calls[0].at("name").get<std::string>(), "write_file");
        SEPPIA_TEST_CHECK(sr.tool_calls[0].at("arguments").get<std::string>().find("items") !=
                          std::string::npos);
    }

    {
        const Json req = chat_req(model_id, "CASE_NAMELESS", {{"tools", tool_schemas()}});
        const auto [sr, sse] = run_pair(req, true);
        SEPPIA_TEST_EQ(sr.finish_reason, "stop");
        SEPPIA_TEST_CHECK(sr.tool_calls.empty());
        SEPPIA_TEST_EQ(sr.content, "plain fallback text");
    }

    {
        const Json req = chat_req(model_id, "CASE_MIXED", {{"tools", tool_schemas()}});
        const auto [sr, sse] = run_pair(req, false);
        SEPPIA_TEST_EQ(sr.finish_reason, "length");
        SEPPIA_TEST_EQ(sr.tool_calls.size(), std::size_t{2});
        SEPPIA_TEST_EQ(sr.tool_calls[0].at("name").get<std::string>(), "read_file");
        SEPPIA_TEST_EQ(sr.tool_calls[1].at("name").get<std::string>(), "write_file");
        SEPPIA_TEST_CHECK(sr.tool_calls[1].at("arguments").get<std::string>().find("partial") !=
                          std::string::npos);
    }

    {
        const Json req =
            chat_req(model_id, "CASE_PARALLEL", {{"tools", tool_schemas()}, {"parallel_tool_calls", true}});
        const auto [sr, sse] = run_pair(req);
        SEPPIA_TEST_EQ(sr.finish_reason, "tool_calls");
        SEPPIA_TEST_EQ(sr.tool_calls.size(), std::size_t{2});

        Json single = req;
        single["parallel_tool_calls"] = false;
        const auto [sr1, sse1] = run_pair(single);
        SEPPIA_TEST_EQ(sr1.finish_reason, "tool_calls");
        SEPPIA_TEST_EQ(sr1.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(sr1.tool_calls[0].at("name").get<std::string>(), "read_file");
    }

    {
        const std::string broken_args =
            R"({"path":"solver.py","content":"def solve():\n    x = '[THINK]'\n)";
        const Json self_correct_req = {
            {"model", model_id},
            {"tools", tool_schemas()},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "Fix solver.py"}},
                 {{"role", "assistant"},
                  {"content", nullptr},
                  {"tool_calls",
                   Json::array({
                       {{"id", "call_trunc"},
                        {"type", "function"},
                        {"function", {{"name", "write_file"}, {"arguments", broken_args}}}},
                       {{"id", "call_arr"},
                        {"type", "function"},
                        {"function", {{"name", "write_file"}, {"arguments", "[1,2]"}}}},
                       {{"id", "call_str"},
                        {"type", "function"},
                        {"function", {{"name", "write_file"}, {"arguments", "\"raw\""}}}},
                       {{"id", "call_num"},
                        {"type", "function"},
                        {"function", {{"name", "write_file"}, {"arguments", "42"}}}},
                   })}},
                 {{"role", "tool"},
                  {"tool_call_id", "call_trunc"},
                  {"content", "Error: malformed JSON arguments"}},
                 {{"role", "user"}, {"content", "CASE_SELF_CORRECT retry"}},
             })},
        };
        const auto [sr, sse] = run_pair(self_correct_req);
        SEPPIA_TEST_EQ(sr.finish_reason, "tool_calls");
        SEPPIA_TEST_EQ(sr.tool_calls.size(), std::size_t{1});
        SEPPIA_TEST_EQ(sr.tool_calls[0].at("name").get<std::string>(), "write_file");
        SEPPIA_TEST_EQ(Json::parse(sr.tool_calls[0].at("arguments").get<std::string>())
                           .at("path")
                           .get<std::string>(),
                       "fixed.py");
        std::lock_guard lk(mu);
        SEPPIA_TEST_CHECK(last_rendered_prompt.find("solver.py") != std::string::npos);
        SEPPIA_TEST_CHECK(last_rendered_prompt.find("[1,2]") != std::string::npos);
    }

    for (const Json& bad_tc : {
             Json("not_an_object"),
             Json{{"id", "c1"}, {"type", "function"}},
             Json{{"id", "c1"}, {"function", "not_object"}},
             Json{{"id", "c1"}, {"function", {{"arguments", "{}"}}}},
             Json{{"id", "c1"}, {"function", {{"name", 99}, {"arguments", "{}"}}}},
         }) {
        const Json bad_req = {
            {"model", model_id},
            {"messages",
             Json::array({
                 {{"role", "assistant"}, {"content", ""}, {"tool_calls", Json::array({bad_tc})}},
                 {{"role", "user"}, {"content", "hi"}},
             })},
        };
        const Json err = post_json(ts.cli, "/v1/chat/completions", bad_req, 400);
        check_openai_error(err, "invalid_request_error", 400, "messages");
    }

    {
        const Json resp_req = {
            {"model", model_id},
            {"tools",
             Json::array({{{"type", "function"},
                           {"name", "write_file"},
                           {"parameters", {{"type", "object"}}}}})},
            {"input",
             Json::array({
                 {{"type", "function_call"},
                  {"call_id", "fc_1"},
                  {"name", "write_file"},
                  {"arguments", R"({"path":"cut.py","content":"unterminated)"}},
                 {{"type", "function_call_output"},
                  {"call_id", "fc_1"},
                  {"output", "JSON decode error"}},
                 {{"role", "user"}, {"content", "CASE_EMBEDDED"}},
             })},
        };
        const Json resp = post_json(ts.cli, "/v1/responses", resp_req, 200);
        SEPPIA_TEST_EQ(resp.at("status").get<std::string>(), "completed");
        bool saw_fc = false;
        for (const Json& item : resp.at("output")) {
            if (item.at("type").get<std::string>() == "function_call") {
                saw_fc = true;
                const Json args = Json::parse(item.at("arguments").get<std::string>());
                SEPPIA_TEST_CHECK(args.is_object());
                SEPPIA_TEST_CHECK(args.at("content").get<std::string>().find("[THINK]") !=
                                  std::string::npos);
            }
        }
        SEPPIA_TEST_CHECK(saw_fc);
    }

    {
        const Json anth_req = {
            {"model", model_id},
            {"max_tokens", 512},
            {"tools",
             Json::array({{{"name", "write_file"},
                           {"input_schema", {{"type", "object"}}}}})},
            {"messages",
             Json::array({
                 {{"role", "user"}, {"content", "CASE_EMBEDDED"}},
             })},
        };
        const Json anth = post_json(ts.cli, "/v1/messages", anth_req, 200);
        SEPPIA_TEST_EQ(anth.at("stop_reason").get<std::string>(), "tool_use");
        bool saw_tool_use = false;
        for (const Json& blk : anth.at("content")) {
            if (blk.at("type").get<std::string>() == "tool_use") {
                saw_tool_use = true;
                SEPPIA_TEST_EQ(blk.at("name").get<std::string>(), "write_file");
                SEPPIA_TEST_CHECK(blk.at("input").at("content").get<std::string>().find("[THINK]") !=
                                  std::string::npos);
            }
        }
        SEPPIA_TEST_CHECK(saw_tool_use);
    }
}

void test_concurrent_tool_server_stress() {
    const text::ChatFormat mistral_fmt = make_nemochonk_chat_format();
    const text::ChatFormat qwen_fmt = make_qwen4_chat_format();

    FakeConfig mcfg;
    mcfg.model_id = "mistral-stress";
    mcfg.max_ctx_tokens = 16384;
    mcfg.chunk_tokens = 2;
    mcfg.token_delay_s = 0.0002;
    mcfg.responder = [&](const Prompt& p) {
        return mistral_reply_for_case(mistral_fmt,
                                      prompt_key_from_text(mistral_fmt.tokenizer().decode(p.ids)));
    };

    FakeConfig qcfg;
    qcfg.model_id = "qwen-stress";
    qcfg.max_ctx_tokens = 16384;
    qcfg.chunk_tokens = 2;
    qcfg.token_delay_s = 0.0002;
    qcfg.responder = [&](const Prompt& p) {
        return qwen_reply_for_case(qwen_fmt,
                                   prompt_key_from_text(qwen_fmt.tokenizer().decode(p.ids)));
    };

    FakeEngine m_eng(std::move(mcfg));
    FakeEngine q_eng(std::move(qcfg));

    serve::ModelSpec ms;
    ms.id = "mistral-stress";
    ms.device_indices = {0};
    ms.max_model_len = 16384;
    serve::ModelSpec qs;
    qs.id = "qwen-stress";
    qs.device_indices = {1};
    qs.max_model_len = 16384;

    serve::RouterOptions ropts;
    ropts.max_loaded_models = 2;
    ropts.max_queue_per_model = 64;
    serve::ModelRouter router({ms, qs}, ropts);
    router.adopt_loaded("mistral-stress", std::make_unique<BorrowedEngine>(m_eng), mistral_fmt);
    router.adopt_loaded("qwen-stress", std::make_unique<BorrowedEngine>(q_eng), qwen_fmt);

    serve::ServerOptions sopts;
    sopts.max_queue = 64;
    sopts.http.max_connections = 128;
    sopts.http.reactor_shards = 2;
    sopts.http.parse_threads = 4;

    serve::Server server(router, sopts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    const int port = server.port();

    {
        httplib::Client warm("127.0.0.1", port);
        warm.set_read_timeout(5, 0);
        const auto h = warm.Get("/health");
        SEPPIA_TEST_CHECK(h != nullptr && h->status == 200);
    }

    constexpr int k_normal_workers = 10;
    constexpr int k_abort_workers = 2;
    constexpr int k_total_workers = k_normal_workers + k_abort_workers;
    constexpr int k_iters = 8;

    std::barrier gate(k_total_workers);
    std::atomic<int> http_500s{0};
    std::atomic<int> unexpected_400s{0};
    std::atomic<int> other_failures{0};
    std::atomic<int> completed_ok{0};
    std::atomic<int> expected_400s{0};
    std::atomic<int> completed_aborts{0};

    const Json schemas = tool_schemas();
    const std::array<const char*, 6> cases = {
        "CASE_CLEAN", "CASE_EMBEDDED", "CASE_TRUNC_EOF",
        "CASE_NAMELESS", "CASE_MIXED", "CASE_PARALLEL",
    };

    std::vector<std::thread> workers;
    workers.reserve(k_total_workers);

    for (int w = 0; w < k_normal_workers; ++w) {
        workers.emplace_back([&, w] {
            httplib::Client cli("127.0.0.1", port);
            cli.set_read_timeout(10, 0);
            gate.arrive_and_wait();
            try {
                for (int i = 0; i < k_iters; ++i) {
                    const bool use_mistral = ((w + i) & 1) == 0;
                    const std::string model = use_mistral ? "mistral-stress" : "qwen-stress";
                    const bool stream = ((w * 3 + i) & 1) != 0;
                    const int mode = (w + i) % 8;

                    if (mode == 7) {
                        const Json bad_req = {
                            {"model", model},
                            {"messages",
                             Json::array({{{"role", "assistant"},
                                           {"content", ""},
                                           {"tool_calls",
                                            Json::array({{{"id", "b1"},
                                                          {"function", {{"arguments", "{}"}}}}})}},
                                          {{"role", "user"}, {"content", "hi"}}})},
                        };
                        const auto res =
                            cli.Post("/v1/chat/completions", bad_req.dump(), "application/json");
                        if (!res) {
                            other_failures.fetch_add(1, std::memory_order_relaxed);
                        } else if (res->status == 400) {
                            expected_400s.fetch_add(1, std::memory_order_relaxed);
                        } else if (res->status >= 500) {
                            http_500s.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            other_failures.fetch_add(1, std::memory_order_relaxed);
                        }
                        continue;
                    }

                    Json req;
                    if (mode == 6) {
                        req = {
                            {"model", model},
                            {"stream", stream},
                            {"tools", schemas},
                            {"messages",
                             Json::array({
                                 {{"role", "user"}, {"content", "Fix bug"}},
                                 {{"role", "assistant"},
                                  {"content", nullptr},
                                  {"tool_calls",
                                   Json::array({{{"id", "tc_bad"},
                                                 {"type", "function"},
                                                 {"function",
                                                  {{"name", "write_file"},
                                                   {"arguments",
                                                    R"({"path":"x.py","content":"cut off)"}}}}})}},
                                 {{"role", "tool"},
                                  {"tool_call_id", "tc_bad"},
                                  {"content", "parse error"}},
                                 {{"role", "user"}, {"content", "CASE_SELF_CORRECT"}},
                             })},
                        };
                    } else {
                        req = chat_req(model, cases[static_cast<std::size_t>(mode)],
                                       {{"stream", stream}, {"tools", schemas}});
                    }

                    const auto res =
                        cli.Post("/v1/chat/completions", req.dump(), "application/json");
                    if (!res) {
                        other_failures.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (res->status >= 500) {
                        http_500s.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (res->status == 400) {
                        unexpected_400s.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (res->status != 200) {
                        other_failures.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }

                    const bool allow_raw_args = (mode == 2 || mode == 4);
                    const auto validate_calls = [&](const std::vector<Json>& tcs) -> bool {
                        for (const Json& tc : tcs) {
                            if (tc.at("name").get<std::string>().empty()) return false;
                            if (!allow_raw_args) {
                                const Json args = Json::parse(tc.at("arguments").get<std::string>());
                                if (!args.is_object()) return false;
                            }
                        }
                        return true;
                    };

                    if (stream) {
                        const CollectedSse sse = collect_openai_sse(res->body);
                        if (!sse.done || sse.finish_reason.empty() || !validate_calls(sse.tool_calls)) {
                            other_failures.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        if (mode == 2 && (sse.tool_calls.size() != 1 ||
                                          sse.tool_calls[0].at("name").get<std::string>() != "write_file")) {
                            other_failures.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        if (mode == 3 && (!sse.tool_calls.empty() || sse.content.empty())) {
                            other_failures.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                    } else {
                        const SyncResponse sr = parse_sync_chat(Json::parse(res->body));
                        if (sr.finish_reason.empty() || !validate_calls(sr.tool_calls)) {
                            other_failures.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        if (mode == 2 && (sr.tool_calls.size() != 1 ||
                                          sr.tool_calls[0].at("name").get<std::string>() != "write_file")) {
                            other_failures.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        if (mode == 3 && (!sr.tool_calls.empty() || sr.content.empty())) {
                            other_failures.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                    }
                    completed_ok.fetch_add(1, std::memory_order_relaxed);
                }
            } catch (const std::exception&) {
                other_failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (int a = 0; a < k_abort_workers; ++a) {
        workers.emplace_back([&, a] {
            gate.arrive_and_wait();
            try {
                for (int i = 0; i < 4; ++i) {
                    const std::string model = ((a + i) & 1) == 0 ? "mistral-stress" : "qwen-stress";
                    const std::string body =
                        chat_req(model, "CASE_EMBEDDED", {{"stream", true}, {"tools", schemas}})
                            .dump();
                    SocketGuard sock(connect_raw(port));
                    std::string raw =
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        "Host: 127.0.0.1\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: " +
                        std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                    send_all(sock.fd, raw);
                    char buf[256];
                    (void)::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
                    sock.close();
                    completed_aborts.fetch_add(1, std::memory_order_relaxed);
                }
            } catch (const std::exception&) {
                other_failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (auto& th : workers) th.join();

    SEPPIA_TEST_EQ(http_500s.load(), 0);
    SEPPIA_TEST_EQ(unexpected_400s.load(), 0);
    SEPPIA_TEST_EQ(other_failures.load(), 0);
    SEPPIA_TEST_CHECK(completed_ok.load() > 0);
    SEPPIA_TEST_CHECK(expected_400s.load() > 0);
    SEPPIA_TEST_EQ(completed_aborts.load(), k_abort_workers * 4);

    httplib::Client probe("127.0.0.1", port);
    probe.set_read_timeout(5, 0);
    const auto health = probe.Get("/health");
    SEPPIA_TEST_CHECK(health != nullptr && health->status == 200);

    server.stop();
}

void test_concurrent_server_stop_teardown() {
    for (int iter = 0; iter < 4; ++iter) {
        std::barrier stop_gate(3);
        std::atomic<bool> work_entered{false};
        serve::AsyncServer* srv_ptr = nullptr;

        serve::AsyncServerOptions opts;
        opts.reactor_shards = 2;
        opts.parse_threads = 2;
        serve::AsyncServer srv(
            opts,
            [](const serve::HttpRequest& req) { return req.path == "/health"; },
            [](const serve::HttpRequest&) {
                serve::HttpResponse res;
                res.body = R"({"status":"ok"})";
                return res;
            },
            [&](serve::HttpRequest, serve::AsyncResponseHandle handle) {
                work_entered.store(true, std::memory_order_release);
                stop_gate.arrive_and_wait();
                (void)srv_ptr->stats();
                serve::HttpResponse res;
                res.body = R"({"ok":true})";
                handle.send(std::move(res));
            });
        srv_ptr = &srv;
        SEPPIA_TEST_CHECK(srv.bind("127.0.0.1", 0));
        const int port = srv.port();

        std::thread runner([&] { srv.run(); });
        {
            httplib::Client probe("127.0.0.1", port);
            probe.set_read_timeout(5, 0);
            for (int tries = 0; tries < 50; ++tries) {
                const auto h = probe.Get("/health");
                if (h != nullptr && h->status == 200) break;
            }
        }
        std::thread inflight([port] {
            httplib::Client cli("127.0.0.1", port);
            cli.set_read_timeout(2, 0);
            (void)cli.Post("/work", "{}", "application/json");
        });
        std::thread stopper1([&] {
            stop_gate.arrive_and_wait();
            srv.stop();
        });
        std::thread stopper2([&] {
            stop_gate.arrive_and_wait();
            srv.stop();
        });
        runner.join();
        stopper1.join();
        stopper2.join();
        inflight.join();
        SEPPIA_TEST_CHECK(work_entered.load(std::memory_order_acquire));
    }
}

}  // namespace

int main() {
    return seppia::test::run("serve_tool_matrix", [] {
        verify_dialect_http_matrix("mistral-http", make_nemochonk_chat_format(), true);
        verify_dialect_http_matrix("qwen4-http", make_qwen4_chat_format(), false);
        test_concurrent_tool_server_stress();
        test_concurrent_server_stop_teardown();
    });
}
