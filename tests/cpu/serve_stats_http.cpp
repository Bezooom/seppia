#include "core/log.h"
#include "engine/fake.h"
#include "serve/auth.h"
#include "serve/protocol.h"
#include "serve/http.h"
#include "text/chat.h"
#include "inkling2_chat_fixture.h"
#include "qwen4_chat_fixture.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

text::ChatFormat make_test_chat_format() { return test::make_inkling2_test_format(); }

text::ChatFormat make_qwen_chat_format() { return test::make_qwen4_chat_format(); }

struct SseResult {
    std::string reasoning;
    std::string content;
    std::string finish;
    Json tool_calls = Json::array();
    bool done = false;
};

SseResult collect_sse(const std::string& body) {
    SseResult r;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::string line = body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") {
            r.done = true;
            break;
        }
        const Json chunk = Json::parse(payload);
        if (chunk.at("choices").empty()) continue;
        const Json& c0 = chunk.at("choices")[0];
        if (!c0.at("finish_reason").is_null()) r.finish = c0.at("finish_reason").get<std::string>();
        const Json& d = c0.at("delta");
        if (d.contains("reasoning_content")) r.reasoning += d["reasoning_content"].get<std::string>();
        if (d.contains("content") && d["content"].is_string()) r.content += d["content"].get<std::string>();
        if (!d.contains("tool_calls")) continue;
        for (const Json& tc : d["tool_calls"]) {
            const std::size_t index = tc.at("index").get<std::size_t>();
            if (tc.contains("id")) {
                SEPPIA_TEST_EQ(index, r.tool_calls.size());
                SEPPIA_TEST_EQ(tc.at("type").get<std::string>(), std::string("function"));
                r.tool_calls.push_back(Json{{"id", tc["id"]},
                                            {"name", tc.at("function").at("name")},
                                            {"arguments", tc.at("function").at("arguments")}});
                continue;
            }
            SEPPIA_TEST_CHECK(index < r.tool_calls.size());
            SEPPIA_TEST_CHECK(!tc.at("function").contains("name"));
            r.tool_calls[index]["arguments"] =
                r.tool_calls[index]["arguments"].get<std::string>() + tc.at("function").at("arguments").get<std::string>();
        }
    }
    return r;
}

void test_http_endpoints_and_completions() {
    const text::ChatFormat fmt = make_test_chat_format();

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-test";
    cfg.initial_stats.model_id = "inkling-2-mini";
    cfg.max_ctx_tokens = 32768;
    cfg.has_vision = false;
    cfg.initial_stats.gpu_name = "NVIDIA GeForce RTX 4090";
    cfg.initial_stats.gpu_cc = 89;
    cfg.initial_stats.gpu_sms = 128;
    cfg.initial_stats.precision_name = "int8+nvfp4+k8v4";
    cfg.initial_stats.dense_summary = "int8";
    cfg.initial_stats.kv_format = kv::Format::k8v4;
    cfg.initial_stats.drafter = draft::Kind::dspark;
    cfg.initial_stats.drafter_min_confidence = 0.8f;
    cfg.responder = [&](const Prompt&) {
        std::string reply;
        reply.append(models::inkling2::k_message_model).append(models::inkling2::k_content_thinking);
        reply.append("step 1").append(models::inkling2::k_end_message);
        reply.append(models::inkling2::k_message_model).append(models::inkling2::k_content_text);
        reply.append("Hello from seppia!").append(models::inkling2::k_end_message).append(models::inkling2::k_end_sampling);
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 2;
    opts.model_id = "Swift-Inkling-2-Mini";
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    SEPPIA_TEST_CHECK(server.port() > 0);
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    {
        const auto res = cli.Get("/");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->get_header_value("Content-Type").find("text/html") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("<title>seppia</title>") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("local inference") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("/v1/stats") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("system-prompt") == std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("x_completion_tokens") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("DECODE SPEED") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("hud-spark") != std::string::npos);
    }

    {
        const auto res = cli.Get("/health");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("status").get<std::string>(), std::string("ok"));
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
        SEPPIA_TEST_EQ(j.at("max_queue").get<int>(), 2);
    }

    {
        const auto res = cli.Get("/v1/models");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), std::string("list"));
        SEPPIA_TEST_EQ(j.at("data").size(), std::size_t{1});
        SEPPIA_TEST_EQ(j.at("data")[0].at("id").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
    }

    {
        const auto res = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
        SEPPIA_TEST_EQ(j.at("gpu").at("name").get<std::string>(), std::string("NVIDIA GeForce RTX 4090"));
        SEPPIA_TEST_EQ(j.at("precision").get<std::string>(), std::string("int8+nvfp4+k8v4"));
        SEPPIA_TEST_EQ(j.at("kv").at("format").get<std::string>(), std::string("k8v4"));
        SEPPIA_TEST_EQ(j.at("kv").at("max_tokens").get<int>(), 32768);
        SEPPIA_TEST_EQ(j.at("drafter").at("kind").get<std::string>(), std::string("dspark"));
        SEPPIA_TEST_EQ(j.at("queue").at("max_queue").get<int>(), 2);
        SEPPIA_TEST_CHECK(!j.at("has_vision").get<bool>());
        const Json& gpu = j.at("gpu");
        SEPPIA_TEST_CHECK(gpu.contains("util_pct") && (gpu["util_pct"].is_null() || gpu["util_pct"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("power_w") && (gpu["power_w"].is_null() || gpu["power_w"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("power_limit_w") &&
                          (gpu["power_limit_w"].is_null() || gpu["power_limit_w"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("temp_c") && (gpu["temp_c"].is_null() || gpu["temp_c"].is_number()));
        const Json& sys = j.at("system");
        SEPPIA_TEST_CHECK(sys.at("cpu_name").is_string());
        SEPPIA_TEST_CHECK(sys.contains("cpu_pct") && (sys["cpu_pct"].is_null() || sys["cpu_pct"].is_number()));
        SEPPIA_TEST_CHECK(sys.at("ram_total_bytes").get<uint64_t>() > 0);
        SEPPIA_TEST_CHECK(sys.at("ram_used_bytes").get<uint64_t>() <= sys.at("ram_total_bytes").get<uint64_t>());
        SEPPIA_TEST_CHECK(sys.at("swap_used_bytes").get<uint64_t>() <= sys.at("swap_total_bytes").get<uint64_t>());
    }

    {
        const Json req_body = {
            {"model", "Swift-Inkling-2-Mini"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"stream", false},
        };
        const auto res = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), std::string("chat.completion"));
        const Json& msg = j.at("choices")[0].at("message");
        SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(), std::string("step 1"));
        SEPPIA_TEST_EQ(msg.at("content").get<std::string>(), std::string("Hello from seppia!"));
        SEPPIA_TEST_EQ(j.at("choices")[0].at("finish_reason").get<std::string>(), std::string("stop"));
        SEPPIA_TEST_CHECK(j.at("usage").at("completion_tokens").get<int>() > 0);

        const auto st_res = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st_res != nullptr);
        const Json sj = Json::parse(st_res->body);
        SEPPIA_TEST_CHECK(sj.at("last_request").at("generated_tokens").get<int>() > 0);
        SEPPIA_TEST_CHECK(sj.at("kv").at("used_tokens").get<int>() > 0);
    }

    {
        const Json req_body = {
            {"model", "Swift-Inkling-2-Mini"},
            {"messages", Json::array({{{"role", "user"}, {"content", "stream please"}}})},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
        };
        const auto res = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->get_header_value("Content-Type").find("text/event-stream") != std::string::npos);

        std::string reasoning;
        std::string content;
        bool saw_done = false;
        bool saw_usage = false;
        int usage_completion_tokens = 0;
        int last_x_completion_tokens = 0;
        int x_token_chunks = 0;
        std::string finish;

        std::size_t pos = 0;
        while (pos < res->body.size()) {
            const std::size_t nl = res->body.find('\n', pos);
            const std::string line = res->body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
            pos = nl == std::string::npos ? res->body.size() : nl + 1;
            if (!line.starts_with("data: ")) continue;
            const std::string payload = line.substr(6);
            if (payload == "[DONE]") {
                saw_done = true;
                break;
            }
            const Json chunk = Json::parse(payload);
            if (chunk.contains("usage") && !chunk["usage"].is_null()) {
                saw_usage = true;
                usage_completion_tokens = chunk["usage"].at("completion_tokens").get<int>();
                SEPPIA_TEST_CHECK(!chunk.contains("x_completion_tokens"));
            }
            if (chunk.at("choices").empty()) continue;
            const Json& c0 = chunk.at("choices")[0];
            if (!c0.at("finish_reason").is_null()) finish = c0.at("finish_reason").get<std::string>();
            const Json& d = c0.at("delta");
            if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) {
                reasoning += d["reasoning_content"].get<std::string>();
            }
            if (d.contains("content") && d["content"].is_string()) {
                content += d["content"].get<std::string>();
            }
            if ((d.contains("reasoning_content") && !d["reasoning_content"].get<std::string>().empty()) || (d.contains("content") && !d["content"].get<std::string>().empty())) {
                SEPPIA_TEST_CHECK(chunk.contains("usage") && chunk["usage"].is_null());
                SEPPIA_TEST_CHECK(chunk.contains("x_completion_tokens"));
                const int xt = chunk.at("x_completion_tokens").get<int>();
                SEPPIA_TEST_CHECK(xt > 0);
                SEPPIA_TEST_CHECK(xt >= last_x_completion_tokens);
                last_x_completion_tokens = xt;
                ++x_token_chunks;
            }
        }
        SEPPIA_TEST_CHECK(saw_done);
        SEPPIA_TEST_CHECK(saw_usage);
        SEPPIA_TEST_CHECK(x_token_chunks > 0);
        SEPPIA_TEST_CHECK(last_x_completion_tokens > x_token_chunks);
        SEPPIA_TEST_EQ(last_x_completion_tokens, usage_completion_tokens);
        SEPPIA_TEST_EQ(reasoning, std::string("step 1"));
        SEPPIA_TEST_EQ(content, std::string("Hello from seppia!"));
        SEPPIA_TEST_EQ(finish, std::string("stop"));
    }

    {
        const auto res = cli.Post("/v1/chat/completions", "{bad json", "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(), std::string("invalid_request_error"));
    }

    server.stop();
}

void test_queue_full_503() {
    const text::ChatFormat fmt = make_test_chat_format();
    std::mutex mu;
    std::condition_variable cv;
    bool started = false;
    bool release = false;

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-busy";
    cfg.responder = [&](const Prompt&) {
        {
            std::unique_lock lk(mu);
            started = true;
            cv.notify_all();
            cv.wait(lk, [&] { return release; });
        }
        std::string reply;
        reply.append(models::inkling2::k_message_model).append(models::inkling2::k_content_text);
        reply.append("ok").append(models::inkling2::k_end_message).append(models::inkling2::k_end_sampling);
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 0;
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    const Json req_body = {
        {"model", "inkling-2-mini-busy"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hold"}}})},
        {"stream", false},
    };
    const std::string payload = req_body.dump();

    std::thread first([&] {
        httplib::Client c1("127.0.0.1", server.port());
        c1.set_read_timeout(5, 0);
        const auto r1 = c1.Post("/v1/chat/completions", payload, "application/json");
        SEPPIA_TEST_CHECK(r1 != nullptr);
        SEPPIA_TEST_EQ(r1->status, 200);
    });

    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return started; });
    }

    httplib::Client c2("127.0.0.1", server.port());
    c2.set_read_timeout(5, 0);
    const auto r2 = c2.Post("/v1/chat/completions", payload, "application/json");
    SEPPIA_TEST_CHECK(r2 != nullptr);
    SEPPIA_TEST_EQ(r2->status, 503);
    SEPPIA_TEST_EQ(r2->get_header_value("Retry-After"), std::string("1"));

    {
        std::lock_guard lk(mu);
        release = true;
    }
    cv.notify_all();
    first.join();
    server.stop();
}

void test_max_images_truncation() {
    const text::ChatFormat fmt = make_test_chat_format();
    constexpr const char* k_png_1x1 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    const Json img_part = {{"type", "image_url"}, {"image_url", {{"url", k_png_1x1}}}};
    const Json body = {
        {"model", "test"},
        {"messages",
         Json::array({{{"role", "user"},
                       {"content", Json::array({{{"type", "text"}, {"text", "describe"}}, img_part, img_part, img_part})}}})},
    };

    serve::ImageOptions img_opts;
    img_opts.enabled = true;
    img_opts.max_images = 2;
    const serve::ChatRequest req = serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    SEPPIA_TEST_EQ(req.images.size(), std::size_t{2});
    const std::string decoded = fmt.tokenizer().decode(req.prompt_ids);
    SEPPIA_TEST_CHECK(decoded.find("[Note: the user attached 3 images, but only up to 2 are supported; "
                                   "the first 2 images were provided and 1 extra were omitted.]") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(decoded.find(models::inkling2::k_image_placeholder) == std::string::npos);

    img_opts.max_images = 0;
    bool rejected_zero = false;
    try {
        (void)serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    } catch (const serve::BadRequest&) {
        rejected_zero = true;
    }
    SEPPIA_TEST_CHECK(rejected_zero);

    img_opts.enabled = false;
    img_opts.max_images = 2;
    bool rejected_disabled = false;
    try {
        (void)serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    } catch (const serve::BadRequest&) {
        rejected_disabled = true;
    }
    SEPPIA_TEST_CHECK(rejected_disabled);
}

void test_adversarial_http_and_sse_boundaries() {
    const text::ChatFormat fmt = make_test_chat_format();
    bool throw_on_generate = false;
    bool emit_deep_tool = false;

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-adv";
    cfg.max_ctx_tokens = 64;
    cfg.responder = [&](const Prompt&) -> std::vector<int32_t> {
        if (throw_on_generate) throw std::runtime_error("synthetic engine failure");
        std::string reply;
        if (emit_deep_tool) {
            const std::string deep = std::string(905, '[') + std::string(905, ']');
            reply.append(models::inkling2::k_message_model)
                .append("fn")
                .append(models::inkling2::k_content_invoke_tool_json)
                .append(deep)
                .append(models::inkling2::k_end_message)
                .append(models::inkling2::k_end_sampling);
        } else {
            reply.append(models::inkling2::k_message_model)
                .append(models::inkling2::k_content_text)
                .append("ok")
                .append(models::inkling2::k_end_message)
                .append(models::inkling2::k_end_sampling);
        }
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_model_len = 4096;
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_EQ(server.max_model_len(), 64);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    {
        const Json null_bools = {
            {"model", "inkling-2-mini-adv"},
            {"stream", nullptr},
            {"enable_thinking", nullptr},
            {"chat_template_kwargs", {{"enable_thinking", nullptr}}},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", null_bools.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                       std::string("ok"));
    }

    {
        const std::string deep = std::string(905, '[') + std::string(905, ']');
        const Json body = {
            {"model", "inkling-2-mini-adv"},
            {"messages",
             Json::array({
                 {{"role", "assistant"},
                  {"content", ""},
                  {"tool_calls",
                   Json::array({{{"id", "c1"},
                                 {"type", "function"},
                                 {"function", {{"name", "fn"}, {"arguments", deep}}}}})}},
                 {{"role", "user"}, {"content", "hi"}},
             })},
        };
        const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("invalid_request_error"));
    }

    {
        const Json oversized = {
            {"model", "inkling-2-mini-adv"},
            {"messages", Json::array({{{"role", "user"}, {"content", std::string(200, 'a')}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", oversized.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("invalid_request_error"));
    }

    {
        throw_on_generate = true;
        const Json stream_req = {
            {"model", "inkling-2-mini-adv"},
            {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->body.find("synthetic engine failure") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("data: [DONE]") != std::string::npos);
        throw_on_generate = false;
    }

    {
        emit_deep_tool = true;
        const Json stream_req = {
            {"model", "inkling-2-mini-adv"},
            {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->body.find("data: [DONE]") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("x_completion_tokens") == std::string::npos);
        emit_deep_tool = false;
    }

    {
        const auto health = cli.Get("/health");
        SEPPIA_TEST_CHECK(health != nullptr);
        SEPPIA_TEST_EQ(health->status, 200);
    }

    {
        log::clear_recent();
        log::info("serve_logs_probe_info");
        log::warn("serve_logs_probe_warn");
        const auto logs_res = cli.Get("/v1/logs");
        SEPPIA_TEST_CHECK(logs_res != nullptr);
        SEPPIA_TEST_EQ(logs_res->status, 200);
        const Json body = Json::parse(logs_res->body);
        SEPPIA_TEST_CHECK(body.contains("logs") && body["logs"].is_array());
        bool saw_info = false;
        bool saw_warn = false;
        for (const auto& entry : body["logs"]) {
            if (entry["msg"] == "serve_logs_probe_info" && entry["level"] == "info") saw_info = true;
            if (entry["msg"] == "serve_logs_probe_warn" && entry["level"] == "warn") saw_warn = true;
        }
        SEPPIA_TEST_CHECK(saw_info);
        SEPPIA_TEST_CHECK(saw_warn);
    }

    server.stop();
}

void check_tool_reply(httplib::Client& cli, const Json& request, const std::string& reasoning,
                      const std::string& content, const std::vector<std::pair<std::string, Json>>& calls) {
    Json body = request;
    body["stream"] = false;
    const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    SEPPIA_TEST_CHECK(res != nullptr);
    SEPPIA_TEST_EQ(res->status, 200);
    const Json j = Json::parse(res->body);
    const Json& choice = j.at("choices")[0];
    const Json& msg = choice.at("message");
    SEPPIA_TEST_EQ(choice.at("finish_reason").get<std::string>(), std::string("tool_calls"));
    if (content.empty()) {
        SEPPIA_TEST_CHECK(msg.at("content").is_null());
    } else {
        SEPPIA_TEST_EQ(msg.at("content").get<std::string>(), content);
    }
    if (!reasoning.empty()) SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(), reasoning);
    const Json& tcs = msg.at("tool_calls");
    SEPPIA_TEST_EQ(tcs.size(), calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        SEPPIA_TEST_EQ(tcs[i].at("type").get<std::string>(), std::string("function"));
        SEPPIA_TEST_CHECK(tcs[i].at("id").get<std::string>().starts_with("call_"));
        SEPPIA_TEST_EQ(tcs[i].at("function").at("name").get<std::string>(), calls[i].first);
        SEPPIA_TEST_EQ(Json::parse(tcs[i].at("function").at("arguments").get<std::string>()), calls[i].second);
    }

    body["stream"] = true;
    const auto sres = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    SEPPIA_TEST_CHECK(sres != nullptr);
    SEPPIA_TEST_EQ(sres->status, 200);
    const SseResult sse = collect_sse(sres->body);
    SEPPIA_TEST_CHECK(sse.done);
    SEPPIA_TEST_EQ(sse.finish, std::string("tool_calls"));
    SEPPIA_TEST_EQ(sse.content, content);
    if (!reasoning.empty()) SEPPIA_TEST_EQ(sse.reasoning, reasoning);
    SEPPIA_TEST_EQ(sse.tool_calls.size(), calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        SEPPIA_TEST_CHECK(sse.tool_calls[i].at("id").get<std::string>().starts_with("call_"));
        SEPPIA_TEST_EQ(sse.tool_calls[i].at("name").get<std::string>(), calls[i].first);
        SEPPIA_TEST_EQ(Json::parse(sse.tool_calls[i].at("arguments").get<std::string>()), calls[i].second);
    }
}

void test_qwen_tool_calls_http() {
    const text::ChatFormat fmt = make_qwen_chat_format();
    std::string rendered;
    FakeConfig cfg;
    cfg.model_id = "qwen4-tools";
    cfg.max_ctx_tokens = 65536;
    cfg.responder = [&](const Prompt& prompt) {
        rendered = fmt.tokenizer().decode(prompt.ids);
        return fmt.tokenizer().encode(
            "\nI will read and list.\n</think>\n\n<tool_call>\n<function=read>\n<parameter=filePath>\n007\n"
            "</parameter>\n<parameter=offset>\n2\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n"
            "<function=bash>\n<parameter=command>\nprintf 'a\\n\\n'\n</parameter>\n</function>\n</tool_call><|im_end|>",
            true);
    };
    FakeEngine engine(std::move(cfg));
    serve::Server server(engine, fmt, serve::ServerOptions{});
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json tools = Json::parse(R"([
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {
          "filePath": {"type": "string"}, "offset": {"type": "integer"}}}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
          "command": {"type": "string"}}}}}])");
    const Json request = {
        {"model", "qwen4-tools"},
        {"tools", tools},
        {"tool_choice", "auto"},
        {"parallel_tool_calls", true},
        {"messages",
         Json::array({{{"role", "user"}, {"content", "inspect"}},
                      {{"role", "assistant"},
                       {"content", nullptr},
                       {"tool_calls",
                        Json::array({{{"id", "call_x"},
                                      {"type", "function"},
                                      {"function", {{"name", "bash"}, {"arguments", R"({"command":"pwd"})"}}}}})}},
                      {{"role", "tool"}, {"tool_call_id", "call_x"}, {"content", "/home"}}})},
    };
    check_tool_reply(cli, request, "I will read and list.", "",
                     {{"read", Json{{"filePath", "007"}, {"offset", 2}}}, {"bash", Json{{"command", "printf 'a\\n\\n'"}}}});
    SEPPIA_TEST_CHECK(rendered.find("<tools>\n{\"function\": {\"name\": \"read\", \"parameters\":") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.find("<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n"
                                    "</tool_call><|im_end|>\n<|im_start|>tool\n/home\n<|im_end|>\n") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.ends_with("<|im_start|>assistant\n<think>"));
    Json no_tools = request;
    no_tools["tool_choice"] = "none";
    no_tools["stream"] = false;
    const auto nres = cli.Post("/v1/chat/completions", no_tools.dump(), "application/json");
    SEPPIA_TEST_CHECK(nres != nullptr && nres->status == 200);
    SEPPIA_TEST_CHECK(rendered.find("<tools>") == std::string::npos);
    server.stop();
}

void test_inkling_tool_calls_http() {
    const text::ChatFormat fmt = make_test_chat_format();
    FakeConfig cfg;
    cfg.model_id = "inkling-tools";
    cfg.responder = [&](const Prompt&) {
        std::string reply;
        reply.append(models::inkling2::k_message_model).append(models::inkling2::k_content_text).append("Checking.").append(models::inkling2::k_end_message);
        reply.append(models::inkling2::k_message_model).append("get_weather").append(models::inkling2::k_content_invoke_tool_json);
        reply.append(R"({"name":"get_weather","args":{"city":"Paris","days":3}})").append(models::inkling2::k_end_message);
        reply.append(models::inkling2::k_message_model).append("get_time").append(models::inkling2::k_content_invoke_tool_json);
        reply.append(R"({"name":"get_time","args":{}})").append(models::inkling2::k_end_message).append(models::inkling2::k_end_sampling);
        return fmt.tokenizer().encode(reply, true);
    };
    FakeEngine engine(std::move(cfg));
    serve::Server server(engine, fmt, serve::ServerOptions{});
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);
    const Json request = {
        {"model", "inkling-tools"},
        {"tools", Json::parse(R"([{"type": "function", "function": {"name": "get_weather", "parameters": {}}}])")},
        {"messages", Json::array({{{"role", "user"}, {"content", "weather?"}}})},
    };
    check_tool_reply(cli, request, "", "Checking.",
                     {{"get_weather", Json{{"city", "Paris"}, {"days", 3}}}, {"get_time", Json::object()}});
    server.stop();
}

void test_response_format_parsing_and_toggle() {
    const text::ChatFormat fmt = seppia::test::make_qwen4_chat_format();
    const Json base = {
        {"model", "qwen4"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
    };

    {
        const serve::ChatRequest r = serve::parse_request(base, fmt, 4096);
        SEPPIA_TEST_CHECK(!r.response_format.is_constrained());
    }
    {
        Json b = base;
        b["response_format"] = nullptr;
        SEPPIA_TEST_CHECK(!serve::parse_request(b, fmt, 4096).response_format.is_constrained());
    }
    {
        Json b = base;
        b["response_format"] = Json{{"type", "text"}};
        SEPPIA_TEST_CHECK(
            !serve::parse_request(b, fmt, 4096, {}, {}, serve::ParseOptions{.structured_outputs = false})
                 .response_format.is_constrained());
    }
    {
        Json b = base;
        b["response_format"] = Json{{"type", "json_object"}};
        const serve::ChatRequest r = serve::parse_request(b, fmt, 4096);
        SEPPIA_TEST_CHECK(r.response_format.kind == text::ResponseFormatKind::json_object);
    }
    {
        Json b = base;
        b["response_format"] = Json{
            {"type", "json_schema"},
            {"json_schema",
             {{"name", "occ"},
              {"schema", {{"type", "object"}, {"properties", {{"k", {{"type", "string"}}}}}}},
              {"strict", true}}},
        };
        const serve::ChatRequest r = serve::parse_request(b, fmt, 4096);
        SEPPIA_TEST_CHECK(r.response_format.kind == text::ResponseFormatKind::json_schema);
        SEPPIA_TEST_CHECK(r.response_format.is_strict);
        SEPPIA_TEST_CHECK(!r.response_format.schema_json.empty());
    }
    {
        Json b = base;
        b["response_format"] = Json{
            {"type", "json_schema"},
            {"json_schema", {{"name", "occ"}, {"schema", {{"type", "object"}}}}},
        };
        const serve::ChatRequest r = serve::parse_request(b, fmt, 4096);
        SEPPIA_TEST_CHECK(!r.response_format.is_strict);
    }

    auto expect_400 = [&](const Json& rf_val, bool enabled, std::string_view substr = {}) {
        Json b = base;
        b["response_format"] = rf_val;
        bool threw = false;
        try {
            (void)serve::parse_request(b, fmt, 4096, {}, {},
                                       serve::ParseOptions{.structured_outputs = enabled});
        } catch (const serve::BadRequest& e) {
            const bool msg_ok = substr.empty() ||
                                std::string_view(e.what()).find(substr) != std::string_view::npos;
            threw = (e.status == 400 && e.param == "response_format" && msg_ok);
        }
        SEPPIA_TEST_CHECK(threw);
    };

    expect_400("json_object", true);
    expect_400(Json{{"type", "xml"}}, true, "xml");
    expect_400(Json{{"type", "json_schema"}}, true);
    expect_400(Json{{"type", "json_schema"}, {"json_schema", {{"name", ""}, {"schema", Json::object()}}}}, true);
    expect_400(Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", "not_obj"}}}}, true);
    expect_400(Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", Json::object()}, {"strict", "yes"}}}}, true);
    expect_400(Json{{"type", "json_object"}}, false);
    expect_400(Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", Json::object()}}}}, false);

    FakeConfig cfg;
    cfg.model_id = "so-off";
    cfg.responder = [&](const Prompt&) { return fmt.tokenizer().encode("ok<|im_end|>", true); };
    FakeEngine engine(std::move(cfg));
    serve::ServerOptions off_opts{};
    off_opts.structured_outputs = false;
    serve::Server server(engine, fmt, off_opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);
    Json disabled_req = base;
    disabled_req["response_format"] = Json{{"type", "json_object"}};
    const auto res = cli.Post("/v1/chat/completions", disabled_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    const Json err = Json::parse(res->body);
    SEPPIA_TEST_EQ(err["error"]["param"].get<std::string>(), "response_format");
    server.stop();
}

using test::NamedSseEvent;
using test::parse_named_sse;

void test_anthropic_messages_and_openai_responses() {
    const text::ChatFormat fmt = make_qwen_chat_format();
    FakeConfig cfg;
    cfg.model_id = "qwen4-test";
    cfg.max_ctx_tokens = 65536;
    cfg.responder = [&](const Prompt& p) {
        const std::string rendered = fmt.tokenizer().decode(p.ids);
        if (rendered.find("show thinking") != std::string::npos) {
            return fmt.tokenizer().encode("step one</think>\n\nfinal answer<|im_end|>", true);
        }
        if (rendered.find("get_weather") != std::string::npos) {
            return fmt.tokenizer().encode(
                "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nHangzhou\n</parameter>\n</function>\n</tool_call><|im_end|>",
                true);
        }
        return fmt.tokenizer().encode("</think>\n\nhello from seppia<|im_end|>", true);
    };
    FakeEngine engine(std::move(cfg));
    serve::Server server(engine, fmt, {});
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json count_req = {
        {"model", "qwen4-test"},
        {"system", "You are helpful."},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
    };
    const auto ct_res = cli.Post("/v1/messages/count_tokens", count_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(ct_res != nullptr && ct_res->status == 200);
    SEPPIA_TEST_CHECK(Json::parse(ct_res->body).at("input_tokens").get<int>() > 0);

    const Json anth_req = {
        {"model", "qwen4-test"},
        {"max_tokens", 128},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})},
    };
    const auto m_res = cli.Post("/v1/messages", anth_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(m_res != nullptr && m_res->status == 200);
    const Json m_body = Json::parse(m_res->body);
    SEPPIA_TEST_EQ(m_body.at("type").get<std::string>(), "message");
    SEPPIA_TEST_EQ(m_body.at("stop_reason").get<std::string>(), "end_turn");
    SEPPIA_TEST_EQ(m_body.at("content").at(0).at("text").get<std::string>(), "hello from seppia");

    const Json anth_tool_req = {
        {"model", "qwen4-test"},
        {"max_tokens", 128},
        {"stream", true},
        {"system", Json::array({Json{{"type", "text"}, {"text", "Use tools when asked. "}}})},
        {"tools", Json::array({Json{
                      {"name", "get_weather"},
                      {"description", "Get weather"},
                      {"input_schema", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}},
                  }})},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "Check weather in Hangzhou please"}}})},
    };
    const auto ms_res = cli.Post("/v1/messages", anth_tool_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(ms_res != nullptr && ms_res->status == 200);
    const std::vector<NamedSseEvent> ms_events = parse_named_sse(ms_res->body);
    SEPPIA_TEST_CHECK(!ms_events.empty());
    SEPPIA_TEST_EQ(ms_events.front().event, "message_start");
    SEPPIA_TEST_EQ(ms_events.back().event, "message_stop");
    bool saw_tool_use_block = false;
    for (const NamedSseEvent& ev : ms_events) {
        if (ev.event == "content_block_start" && ev.data.at("content_block").at("type") == "tool_use") {
            saw_tool_use_block = true;
        }
    }
    SEPPIA_TEST_CHECK(saw_tool_use_block);

    const Json resp_req = {
        {"model", "qwen4-test"},
        {"instructions", "Be concise."},
        {"input", "hi"},
        {"max_output_tokens", 128},
    };
    const auto r_res = cli.Post("/v1/responses", resp_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(r_res != nullptr && r_res->status == 200);
    const Json r_body = Json::parse(r_res->body);
    SEPPIA_TEST_EQ(r_body.at("object").get<std::string>(), "response");
    SEPPIA_TEST_EQ(r_body.at("status").get<std::string>(), "completed");
    SEPPIA_TEST_EQ(r_body.at("output").at(0).at("content").at(0).at("text").get<std::string>(),
                   "hello from seppia");

    Json resp_stream_req = resp_req;
    resp_stream_req["stream"] = true;
    const auto rs_res = cli.Post("/v1/responses", resp_stream_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(rs_res != nullptr && rs_res->status == 200);
    SEPPIA_TEST_CHECK(rs_res->body.find("event: response.created") != std::string::npos);
    SEPPIA_TEST_CHECK(rs_res->body.find("event: response.output_text.delta") != std::string::npos);
    SEPPIA_TEST_CHECK(rs_res->body.find("event: response.completed") != std::string::npos);

    const Json resp_tool_req = {
        {"model", "qwen4-test"},
        {"instructions", "Use tools."},
        {"tools", Json::array({Json{
                      {"type", "function"},
                      {"name", "get_weather"},
                      {"description", "Get weather"},
                      {"parameters", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}},
                  }})},
        {"input", Json::array({
                      Json{{"type", "message"}, {"role", "user"}, {"content", "Weather?"}},
                      Json{{"type", "message"}, {"role", "assistant"}, {"content", "Checking."}},
                      Json{{"type", "function_call"}, {"call_id", "call_0"}, {"name", "get_weather"}, {"arguments", "{\"city\":\"Beijing\"}"}},
                      Json{{"type", "function_call_output"}, {"call_id", "call_0"}, {"output", "20C"}},
                      Json{{"type", "message"}, {"role", "user"}, {"content", "And Hangzhou?"}},
                  })},
        {"stream", true},
        {"max_output_tokens", 128},
    };
    const auto rts_res = cli.Post("/v1/responses", resp_tool_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(rts_res != nullptr && rts_res->status == 200);
    SEPPIA_TEST_CHECK(rts_res->body.find("event: response.function_call_arguments.delta") != std::string::npos);
    SEPPIA_TEST_CHECK(rts_res->body.find("\"sequence_number\":0") != std::string::npos);
    SEPPIA_TEST_CHECK(rts_res->body.find("event: response.completed") != std::string::npos);

    const Json anth_multi = serve::anthropic_to_chat_body(Json{
        {"max_tokens", 64},
        {"messages", Json::array({
                         Json{{"role", "user"}, {"content", "run ls"}},
                         Json{{"role", "assistant"},
                              {"content", Json::array({
                                              Json{{"type", "thinking"}, {"thinking", "check dir"}},
                                              Json{{"type", "tool_use"},
                                                   {"id", "tu_1"},
                                                   {"name", "bash"},
                                                   {"input", {{"command", "ls"}}}},
                                          })}},
                         Json{{"role", "user"},
                              {"content", Json::array({Json{{"type", "tool_result"},
                                                            {"tool_use_id", "tu_1"},
                                                            {"is_error", true},
                                                            {"content", "permission denied"}}})}},
                     })},
    });
    SEPPIA_TEST_EQ(anth_multi.at("messages").at(1).at("reasoning_content").get<std::string>(), "check dir");
    SEPPIA_TEST_EQ(anth_multi.at("messages").at(2).at("role").get<std::string>(), "tool");
    SEPPIA_TEST_CHECK(anth_multi.at("messages").at(2).at("content").get<std::string>().find("[Tool Error]") !=
                      std::string::npos);

    const Json resp_merged = serve::responses_to_chat_body(resp_tool_req);
    SEPPIA_TEST_EQ(resp_merged.at("messages").at(2).at("role").get<std::string>(), "assistant");
    SEPPIA_TEST_EQ(resp_merged.at("messages").at(2).at("content").get<std::string>(), "Checking.");
    SEPPIA_TEST_EQ(resp_merged.at("messages").at(2).at("tool_calls").size(), std::size_t{1});

    const auto bad_m = cli.Post("/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})", "application/json");
    SEPPIA_TEST_CHECK(bad_m != nullptr && bad_m->status == 400);
    const Json bad_m_json = Json::parse(bad_m->body);
    SEPPIA_TEST_EQ(bad_m_json.at("type").get<std::string>(), "error");
    SEPPIA_TEST_EQ(bad_m_json.at("error").at("type").get<std::string>(), "invalid_request_error");

    const auto bad_r = cli.Post("/v1/responses", R"({"instructions":"hi"})", "application/json");
    SEPPIA_TEST_CHECK(bad_r != nullptr && bad_r->status == 400);
    const auto bad_tool = cli.Post("/v1/responses",
                                   R"({"input":"hi","tools":[{"type":"unknown_tool"}]})",
                                   "application/json");
    SEPPIA_TEST_CHECK(bad_tool != nullptr && bad_tool->status == 400);

    const Json codex_tools_ok = serve::responses_to_chat_body(Json{
        {"input", "hi"},
        {"tools", Json::array({
                      Json{{"type", "function"}, {"name", "exec_command"}, {"parameters", {{"type", "object"}}}},
                      Json{{"type", "namespace"}, {"name", "multi_agent_v1"}, {"tools", Json::array()}},
                      Json{{"type", "web_search"}, {"external_web_access", true}},
                  })},
    });
    SEPPIA_TEST_EQ(codex_tools_ok.at("tools").size(), std::size_t{1});
    SEPPIA_TEST_EQ(codex_tools_ok.at("tools").at(0).at("function").at("name").get<std::string>(), "exec_command");
    const auto bad_prev = cli.Post("/v1/responses",
                                   R"({"input":"hi","previous_response_id":"resp_1"})",
                                   "application/json");
    SEPPIA_TEST_CHECK(bad_prev != nullptr && bad_prev->status == 400);
    const auto bad_json_m = cli.Post("/v1/messages", "{not-json", "application/json");
    SEPPIA_TEST_CHECK(bad_json_m != nullptr && bad_json_m->status == 400);
    SEPPIA_TEST_EQ(Json::parse(bad_json_m->body).at("type").get<std::string>(), "error");

    Json trunc_req = resp_req;
    trunc_req["max_output_tokens"] = 1;
    const auto trunc_res = cli.Post("/v1/responses", trunc_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(trunc_res != nullptr && trunc_res->status == 200);
    const Json trunc_body = Json::parse(trunc_res->body);
    SEPPIA_TEST_EQ(trunc_body.at("status").get<std::string>(), "incomplete");
    SEPPIA_TEST_EQ(trunc_body.at("incomplete_details").at("reason").get<std::string>(), "max_output_tokens");

    trunc_req["stream"] = true;
    const auto trunc_s_res = cli.Post("/v1/responses", trunc_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(trunc_s_res != nullptr && trunc_s_res->status == 200);
    const std::vector<NamedSseEvent> trunc_events = parse_named_sse(trunc_s_res->body);
    SEPPIA_TEST_CHECK(!trunc_events.empty());
    SEPPIA_TEST_EQ(trunc_events.back().event, "response.incomplete");
    SEPPIA_TEST_EQ(trunc_events.back().data.at("response").at("status").get<std::string>(), "incomplete");
    SEPPIA_TEST_EQ(
        trunc_events.back().data.at("response").at("incomplete_details").at("reason").get<std::string>(),
        "max_output_tokens");
    for (std::size_t i = 0; i < trunc_events.size(); ++i) {
        SEPPIA_TEST_EQ(trunc_events[i].data.at("sequence_number").get<std::size_t>(), i);
    }

    const Json anth_think_req = {
        {"model", "qwen4-test"},
        {"max_tokens", 128},
        {"messages", Json::array({Json{{"role", "user"}, {"content", "show thinking"}}})},
    };
    const auto mt_res = cli.Post("/v1/messages", anth_think_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(mt_res != nullptr && mt_res->status == 200);
    const Json mt_body = Json::parse(mt_res->body);
    SEPPIA_TEST_EQ(mt_body.at("content").at(0).at("type").get<std::string>(), "thinking");
    SEPPIA_TEST_EQ(mt_body.at("content").at(0).at("thinking").get<std::string>(), "step one");
    SEPPIA_TEST_EQ(mt_body.at("content").at(0).at("signature").get<std::string>(), "");
    SEPPIA_TEST_EQ(mt_body.at("content").at(1).at("type").get<std::string>(), "text");
    SEPPIA_TEST_EQ(mt_body.at("content").at(1).at("text").get<std::string>(), "final answer");

    Json anth_think_stream = anth_think_req;
    anth_think_stream["stream"] = true;
    const auto mts_res = cli.Post("/v1/messages", anth_think_stream.dump(), "application/json");
    SEPPIA_TEST_CHECK(mts_res != nullptr && mts_res->status == 200);
    const std::vector<NamedSseEvent> mts_events = parse_named_sse(mts_res->body);
    bool saw_thinking_delta = false;
    bool saw_text_delta = false;
    for (const NamedSseEvent& ev : mts_events) {
        if (ev.event == "content_block_delta") {
            const std::string dtype = ev.data.at("delta").at("type").get<std::string>();
            if (dtype == "thinking_delta") saw_thinking_delta = true;
            if (dtype == "text_delta") saw_text_delta = true;
        }
    }
    SEPPIA_TEST_CHECK(saw_thinking_delta && saw_text_delta);

    const Json resp_think_req = {
        {"model", "qwen4-test"},
        {"input", "show thinking"},
        {"max_output_tokens", 128},
    };
    const auto rt_res = cli.Post("/v1/responses", resp_think_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(rt_res != nullptr && rt_res->status == 200);
    const Json rt_body = Json::parse(rt_res->body);
    SEPPIA_TEST_EQ(rt_body.at("output").at(0).at("type").get<std::string>(), "reasoning");
    SEPPIA_TEST_CHECK(rt_body.at("output").at(0).at("id").get<std::string>().ends_with("_0"));
    SEPPIA_TEST_EQ(rt_body.at("output").at(1).at("type").get<std::string>(), "message");
    SEPPIA_TEST_CHECK(rt_body.at("output").at(1).at("id").get<std::string>().ends_with("_1"));

    Json anth_stop_req = anth_req;
    anth_stop_req["stop_sequences"] = Json::array({"from"});
    const auto mstop_res = cli.Post("/v1/messages", anth_stop_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(mstop_res != nullptr && mstop_res->status == 200);
    const Json mstop_body = Json::parse(mstop_res->body);
    SEPPIA_TEST_EQ(mstop_body.at("stop_reason").get<std::string>(), "stop_sequence");
    SEPPIA_TEST_EQ(mstop_body.at("stop_sequence").get<std::string>(), "from");
    SEPPIA_TEST_EQ(mstop_body.at("content").at(0).at("text").get<std::string>(), "hello");

    anth_stop_req["stream"] = true;
    const auto mstops_res = cli.Post("/v1/messages", anth_stop_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(mstops_res != nullptr && mstops_res->status == 200);
    const std::vector<NamedSseEvent> mstops_events = parse_named_sse(mstops_res->body);
    bool saw_stop_seq_delta = false;
    for (const NamedSseEvent& ev : mstops_events) {
        if (ev.event == "message_delta") {
            SEPPIA_TEST_EQ(ev.data.at("delta").at("stop_reason").get<std::string>(), "stop_sequence");
            SEPPIA_TEST_EQ(ev.data.at("delta").at("stop_sequence").get<std::string>(), "from");
            saw_stop_seq_delta = true;
        }
    }
    SEPPIA_TEST_CHECK(saw_stop_seq_delta);

    const auto bad_doc = cli.Post(
        "/v1/messages",
        R"({"model":"qwen4-test","max_tokens":16,"messages":[{"role":"user","content":[{"type":"document","source":{}}]}]})",
        "application/json");
    SEPPIA_TEST_CHECK(bad_doc != nullptr && bad_doc->status == 400);

    const auto bad_file = cli.Post(
        "/v1/responses",
        R"({"model":"qwen4-test","input":[{"role":"user","content":[{"type":"input_file","file_id":"f1"}]}]})",
        "application/json");
    SEPPIA_TEST_CHECK(bad_file != nullptr && bad_file->status == 400);

    const auto bad_schema = cli.Post(
        "/v1/responses",
        R"({"model":"qwen4-test","input":"hi","text":{"format":{"type":"json_schema","name":"x"}}})",
        "application/json");
    SEPPIA_TEST_CHECK(bad_schema != nullptr && bad_schema->status == 400);

    const Json resp_img_tool = serve::responses_to_chat_body(Json{
        {"input", Json::array({
                      Json{{"type", "function_call"}, {"call_id", "c1"}, {"name", "snap"}, {"arguments", "{}"}},
                      Json{{"type", "function_call_output"},
                           {"call_id", "c1"},
                           {"output", Json::array({Json{{"type", "input_image"},
                                                        {"image_url", "https://example.com/a.png"}}})}},
                  })},
    });
    SEPPIA_TEST_EQ(resp_img_tool.at("messages").at(1).at("role").get<std::string>(), "tool");
    SEPPIA_TEST_EQ(resp_img_tool.at("messages").at(2).at("role").get<std::string>(), "user");
    SEPPIA_TEST_EQ(resp_img_tool.at("messages").at(2).at("content").at(0).at("type").get<std::string>(),
                   "input_image");

    const auto bad_resp_item = cli.Post(
        "/v1/responses",
        R"({"model":"qwen4-test","input":[{"type":"unknown_item","foo":"bar"}]})",
        "application/json");
    SEPPIA_TEST_CHECK(bad_resp_item != nullptr && bad_resp_item->status == 400);

    const auto bad_anth_asst = cli.Post(
        "/v1/messages",
        R"({"model":"qwen4-test","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"unknown_block"}]}]})",
        "application/json");
    SEPPIA_TEST_CHECK(bad_anth_asst != nullptr && bad_anth_asst->status == 400);

    const auto bad_tool_out_num = cli.Post(
        "/v1/responses",
        R"({"model":"qwen4-test","input":[{"type":"function_call_output","call_id":"c1","output":123}]})",
        "application/json");
    SEPPIA_TEST_CHECK(bad_tool_out_num != nullptr && bad_tool_out_num->status == 400);

    const Json anth_ordered = serve::anthropic_to_chat_body(Json{
        {"max_tokens", 32},
        {"messages",
         Json::array({Json{{"role", "user"},
                           {"content", Json::array({
                                           Json{{"type", "text"}, {"text", "before"}},
                                           Json{{"type", "tool_result"},
                                                {"tool_use_id", "tu_1"},
                                                {"content",
                                                 Json::array({
                                                     Json{{"type", "text"}, {"text", "ok"}},
                                                     Json{{"type", "image"},
                                                          {"source", {{"type", "base64"}}}},
                                                 })}},
                                           Json{{"type", "text"}, {"text", "after"}},
                                       })}}})},
    });
    SEPPIA_TEST_EQ(anth_ordered.at("messages").size(), std::size_t{4});
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(0).at("role").get<std::string>(), "user");
    SEPPIA_TEST_EQ(
        anth_ordered.at("messages").at(0).at("content").at(0).at("text").get<std::string>(),
        "before");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(1).at("role").get<std::string>(), "tool");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(1).at("content").get<std::string>(), "ok");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(2).at("role").get<std::string>(), "user");
    SEPPIA_TEST_EQ(
        anth_ordered.at("messages").at(2).at("content").at(0).at("type").get<std::string>(),
        "image");
    SEPPIA_TEST_EQ(anth_ordered.at("messages").at(3).at("role").get<std::string>(), "user");
    SEPPIA_TEST_EQ(
        anth_ordered.at("messages").at(3).at("content").at(0).at("text").get<std::string>(),
        "after");

    struct BufferSink final : serve::SseSink {
        std::string buf;
        void write(std::string_view payload) override { buf.append(payload); }
    };
    {
        BufferSink sink;
        auto w = serve::make_anthropic_sse_writer(sink, "j1", "qwen4-test", 5);
        w->finish("stop", std::nullopt, 0);
        const std::vector<NamedSseEvent> evs = parse_named_sse(sink.buf);
        SEPPIA_TEST_EQ(evs.size(), std::size_t{5});
        SEPPIA_TEST_EQ(evs.at(1).event, "content_block_start");
        SEPPIA_TEST_EQ(evs.at(1).data.at("content_block").at("type").get<std::string>(), "text");
        SEPPIA_TEST_EQ(evs.at(2).event, "content_block_stop");
    }
    {
        BufferSink sink;
        auto w = serve::make_anthropic_sse_writer(sink, "j2", "qwen4-test", 5);
        w->write_delta(text::Delta{.content = "partial"}, 1);
        w->fail("boom", 1);
        const std::vector<NamedSseEvent> evs = parse_named_sse(sink.buf);
        SEPPIA_TEST_CHECK(evs.size() >= std::size_t{4});
        SEPPIA_TEST_EQ(evs.at(evs.size() - 2).event, "content_block_stop");
        SEPPIA_TEST_EQ(evs.back().event, "error");
    }
    {
        BufferSink sink;
        auto w = serve::make_responses_sse_writer(sink, "j3", 1000, "qwen4-test", 7);
        w->write_delta(text::Delta{.content = "partial"}, 1);
        w->fail("boom", 3);
        const std::vector<NamedSseEvent> evs = parse_named_sse(sink.buf);
        SEPPIA_TEST_EQ(evs.back().event, "response.failed");
        SEPPIA_TEST_EQ(
            evs.back().data.at("response").at("usage").at("output_tokens").get<int>(), 3);
    }

    server.stop();
}

void test_cached_tokens_usage() {
    text::Completion done{};
    done.content = "ok";
    done.finish_reason = "stop";
    const Json neg = serve::completion_json("id-1", 1, "m", done, 20, 3, -5);
    SEPPIA_TEST_EQ(neg["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>(), 0);
    const Json mid = serve::completion_json("id-2", 1, "m", done, 20, 3, 12);
    SEPPIA_TEST_EQ(mid["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>(), 12);
    const Json hi = serve::usage_chunk_json("id-3", 1, "m", 20, 3, 999);
    SEPPIA_TEST_EQ(hi["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>(), 20);
    const Json proto = serve::protocol_completion_json(
        serve::ApiProtocol::chat_completions, "id-4", 1, "m", done, 20, 3, 12);
    SEPPIA_TEST_EQ(proto["usage"]["prompt_tokens_details"]["cached_tokens"].get<int>(), 12);
    struct Sink final : serve::SseSink {
        std::string buf;
        void write(std::string_view s) override { buf.append(s); }
    } sink;
    auto w = serve::make_sse_writer(serve::ApiProtocol::chat_completions, sink, "id-5", 1, "m", 20,
                                    true);
    w->finish(std::string("stop"), std::nullopt, 3, 12);
    SEPPIA_TEST_CHECK(sink.buf.find("\"cached_tokens\":12") != std::string::npos);
}

void test_api_key_auth() {
    SEPPIA_TEST_CHECK(serve::keys_match("s3cret", "s3cret"));
    SEPPIA_TEST_CHECK(!serve::keys_match("s3cret", "s3creT"));
    SEPPIA_TEST_CHECK(!serve::keys_match("s3cre", "s3cret"));
    SEPPIA_TEST_CHECK(!serve::keys_match("s3crett", "s3cret"));
    SEPPIA_TEST_CHECK(!serve::keys_match("", "s3cret"));
    SEPPIA_TEST_CHECK(!serve::keys_match("s3cret", ""));
    SEPPIA_TEST_CHECK(serve::keys_match("", ""));
    SEPPIA_TEST_CHECK(!serve::keys_match("aaaaaaab", "aaaaaaaa"));
    SEPPIA_TEST_CHECK(!serve::keys_match("baaaaaaa", "aaaaaaaa"));

    SEPPIA_TEST_EQ(serve::presented_key("from-x", "Bearer from-auth"), std::string("from-x"));
    SEPPIA_TEST_EQ(serve::presented_key("", "Bearer tok"), std::string("tok"));
    SEPPIA_TEST_EQ(serve::presented_key("", "bearer tok"), std::string("tok"));
    SEPPIA_TEST_EQ(serve::presented_key("", "BEARER tok"), std::string("tok"));
    SEPPIA_TEST_EQ(serve::presented_key("", "BeArEr tok"), std::string("tok"));
    SEPPIA_TEST_EQ(serve::presented_key("  spaced  ", ""), std::string("spaced"));
    SEPPIA_TEST_EQ(serve::presented_key("", "Bearer   tok  "), std::string("tok"));
    SEPPIA_TEST_EQ(serve::presented_key("", ""), std::string(""));
    SEPPIA_TEST_EQ(serve::presented_key("   ", ""), std::string(""));
    SEPPIA_TEST_EQ(serve::presented_key("", "Bearer"), std::string(""));
    SEPPIA_TEST_EQ(serve::presented_key("", "Bearer "), std::string(""));
    SEPPIA_TEST_EQ(serve::presented_key("", "Basic dXNlcjpwYXNz"), std::string(""));
    SEPPIA_TEST_EQ(serve::presented_key("", "tok"), std::string(""));
    SEPPIA_TEST_EQ(serve::presented_key("", "Bearer a.b-c_d"), std::string("a.b-c_d"));

    for (const char* p : {"/v1/models", "/v1/chat/completions", "/v1/stats", "/v1/logs",
                          "/v1/models/qwen4-35b-a3b"}) {
        SEPPIA_TEST_CHECK(serve::route_needs_key(p));
    }
    for (const char* p : {"/", "/index.html", "/health", "/v1", "/v10/models", "/api/v1/models", ""}) {
        SEPPIA_TEST_CHECK(!serve::route_needs_key(p));
    }

    const text::ChatFormat fmt = make_test_chat_format();
    const std::string key = "s3cret-key";

    const auto make_cfg = [] {
        FakeConfig cfg;
        cfg.model_id = "auth-test";
        cfg.max_ctx_tokens = 4096;
        cfg.responder = [](const Prompt&) { return std::vector<int32_t>{}; };
        return cfg;
    };

    {
        test::TestServer open_ts(make_cfg(), fmt);
        const auto res = open_ts.cli.Get("/v1/models");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
    }

    serve::ServerOptions opts;
    opts.api_key = key;
    test::TestServer ts(make_cfg(), fmt, std::move(opts));
    auto& cli = ts.cli;

    {
        const auto res = cli.Get("/v1/models");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 401);
        SEPPIA_TEST_EQ(res->get_header_value("WWW-Authenticate"), std::string("Bearer"));
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("authentication_error"));
        SEPPIA_TEST_EQ(j.at("error").at("code").get<int>(), 401);
    }

    for (const char* bad : {"wrong", "", "s3cret-ke", "s3cret-keyy"}) {
        const auto res = cli.Get("/v1/models", httplib::Headers{{"x-api-key", bad}});
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 401);
    }

    for (const std::string scheme : {"Bearer ", "bearer ", "BEARER ", "BeArEr "}) {
        const auto res = cli.Get("/v1/models", httplib::Headers{{"Authorization", scheme + key}});
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
    }

    {
        const auto res = cli.Get("/v1/models", httplib::Headers{{"x-api-key", key}});
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
    }
    {
        const auto res = cli.Get("/v1/stats", httplib::Headers{{"Authorization", "Bearer " + key}});
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
    }

    for (const char* path : {"/", "/health"}) {
        const auto res = cli.Get(path);
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
    }

    for (const char* path : {"/v1/messages", "/v1/messages/count_tokens"}) {
        const auto res = cli.Post(path, "{}", "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 401);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("type").get<std::string>(), std::string("error"));
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("authentication_error"));

        const auto allowed = cli.Post(path, httplib::Headers{{"x-api-key", key}}, "{}", "application/json");
        SEPPIA_TEST_CHECK(allowed != nullptr);
        SEPPIA_TEST_CHECK(allowed->status != 401);
    }

    {
        const auto res = cli.Post("/v1/chat/completions", "{}", "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 401);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("authentication_error"));
    }
}

}  // namespace

int main() {
    return seppia::test::run("serve_stats_http", [] {
        test_http_endpoints_and_completions();
        test_queue_full_503();
        test_max_images_truncation();
        test_adversarial_http_and_sse_boundaries();
        test_qwen_tool_calls_http();
        test_inkling_tool_calls_http();
        test_response_format_parsing_and_toggle();
        test_anthropic_messages_and_openai_responses();
        test_cached_tokens_usage();
        test_api_key_auth();
    });
}
