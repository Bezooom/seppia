#pragma once

#include "engine/fake.h"
#include "serve/http.h"
#include "serve/router.h"
#include "test_support.h"
#include "text/chat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::test {

struct NamedSseEvent {
    std::string event;
    nlohmann::json data;
};

inline std::vector<NamedSseEvent> parse_named_sse(const std::string& body) {
    std::vector<NamedSseEvent> out;
    std::string cur_event;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        std::string line =
            body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.starts_with("event: ")) {
            cur_event = line.substr(7);
        } else if (line.starts_with("data: ")) {
            out.push_back(NamedSseEvent{cur_event, nlohmann::json::parse(line.substr(6))});
        }
    }
    return out;
}

inline std::vector<nlohmann::json> parse_openai_sse_chunks(const std::string& body, bool& saw_done) {
    std::vector<nlohmann::json> chunks;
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
        chunks.push_back(nlohmann::json::parse(payload));
    }
    return chunks;
}

inline nlohmann::json collect_stream_logprobs(const std::string& body) {
    bool saw_done = false;
    nlohmann::json out = nlohmann::json::array();
    for (const auto& chunk : parse_openai_sse_chunks(body, saw_done)) {
        if (!chunk.contains("choices") || chunk.at("choices").empty()) continue;
        const auto& lp = chunk.at("choices")[0].at("logprobs");
        if (lp.is_object() && lp.contains("content")) {
            for (const auto& entry : lp.at("content")) out.push_back(entry);
        }
    }
    SEPPIA_TEST_CHECK(saw_done);
    return out;
}

inline httplib::Response post_raw(httplib::Client& cli, const std::string& path,
                                  const std::string& raw, int expected_status,
                                  const httplib::Headers& hdrs = {}) {
    const auto res = hdrs.empty() ? cli.Post(path, raw, "application/json")
                                  : cli.Post(path, hdrs, raw, "application/json");
    SEPPIA_TEST_CHECK(res != nullptr);
    SEPPIA_TEST_EQ(res->status, expected_status);
    return *res;
}

inline nlohmann::json post_json(httplib::Client& cli, const std::string& path,
                                const nlohmann::json& req, int expected_status = 200,
                                const httplib::Headers& hdrs = {}) {
    return nlohmann::json::parse(post_raw(cli, path, req.dump(), expected_status, hdrs).body);
}

inline httplib::Response get_raw(httplib::Client& cli, const std::string& path,
                                 int expected_status = 200, const httplib::Headers& hdrs = {}) {
    const auto res = hdrs.empty() ? cli.Get(path) : cli.Get(path, hdrs);
    SEPPIA_TEST_CHECK(res != nullptr);
    SEPPIA_TEST_EQ(res->status, expected_status);
    return *res;
}

inline nlohmann::json get_json(httplib::Client& cli, const std::string& path,
                               int expected_status = 200, const httplib::Headers& hdrs = {}) {
    return nlohmann::json::parse(get_raw(cli, path, expected_status, hdrs).body);
}

inline nlohmann::json chat_req(std::string_view model, std::string_view user_content,
                               const nlohmann::json& extra = nlohmann::json::object()) {
    nlohmann::json j = {
        {"model", std::string(model)},
        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", std::string(user_content)}}})},
    };
    for (const auto& [k, v] : extra.items()) j[k] = v;
    return j;
}

inline void check_openai_error(const nlohmann::json& err, std::string_view expected_type,
                               int expected_code, std::string_view expected_param = {}) {
    SEPPIA_TEST_CHECK(err.contains("error") && err.at("error").is_object());
    const auto& e = err.at("error");
    SEPPIA_TEST_CHECK(e.contains("message") && e.at("message").is_string() &&
                      !e.at("message").get_ref<const std::string&>().empty());
    SEPPIA_TEST_EQ(e.at("type").get<std::string>(), std::string(expected_type));
    SEPPIA_TEST_CHECK(e.contains("param"));
    if (expected_code > 0) SEPPIA_TEST_EQ(e.at("code").get<int>(), expected_code);
    if (!expected_param.empty()) {
        SEPPIA_TEST_EQ(e.at("param").get<std::string>(), std::string(expected_param));
    }
}

inline FakeConfig make_reply_cfg(std::string model_id, const text::ChatFormat& fmt,
                                 std::string reply_text, int max_ctx = 8192) {
    FakeConfig cfg;
    cfg.model_id = std::move(model_id);
    cfg.max_ctx_tokens = max_ctx;
    cfg.responder = [&fmt, reply = std::move(reply_text)](const Prompt&) {
        return fmt.tokenizer().encode(reply, true);
    };
    return cfg;
}

class BorrowedEngine final : public Engine {
  public:
    explicit BorrowedEngine(Engine& inner) : inner_(inner) {}

    std::string_view model_id() const noexcept override { return inner_.model_id(); }
    int max_ctx_tokens() const noexcept override { return inner_.max_ctx_tokens(); }
    bool has_vision() const noexcept override { return inner_.has_vision(); }
    bool supports_logprobs() const noexcept override { return inner_.supports_logprobs(); }
    bool supports_prompt_logprobs() const noexcept override {
        return inner_.supports_prompt_logprobs();
    }
    bool supports_batched_submit() const noexcept override {
        return inner_.supports_batched_submit();
    }
    image::GridSpec vision_grid() const noexcept override { return inner_.vision_grid(); }
    std::span<const int> device_indices() const noexcept override {
        return inner_.device_indices();
    }
    std::size_t resident_vram_bytes() const noexcept override {
        return inner_.resident_vram_bytes();
    }
    bool sleep_to_ram(std::size_t ram_floor_bytes) override {
        return inner_.sleep_to_ram(ram_floor_bytes);
    }
    bool wake_from_ram() override { return inner_.wake_from_ram(); }
    bool is_parked() const noexcept override { return inner_.is_parked(); }
    void clear_caches(tier::TierMask mask = tier::TierMask::all) override {
        inner_.clear_caches(mask);
    }
    int max_batch() const noexcept override { return inner_.max_batch(); }
    bool set_max_batch_limit(int n) noexcept override { return inner_.set_max_batch_limit(n); }
    LiveStats live_stats() const override { return inner_.live_stats(); }

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel = {},
        const std::function<void(int reused_tokens, int cache_created_tokens)>& on_prefill = {},
        const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs = {},
        const std::function<void(int done, int total)>& on_prefill_progress = {}) override {
        return inner_.generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel,
                               on_prefill, on_token_logprobs, on_prefill_progress);
    }

  private:
    Engine& inner_;
};

inline std::unique_ptr<serve::ModelRouter> make_single_model_router(
    Engine& engine, const text::ChatFormat& fmt, const serve::ServerOptions& opts = {}) {
    serve::ModelSpec spec;
    spec.id = !opts.model_id.empty() ? opts.model_id : std::string(engine.model_id());
    const auto devs = engine.device_indices();
    spec.device_indices.assign(devs.begin(), devs.end());
    spec.max_model_len = opts.max_model_len > 0 ? opts.max_model_len : engine.max_ctx_tokens();
    spec.sampling_defaults = opts.sampling;
    serve::RouterOptions ropts;
    ropts.max_loaded_models = 1;
    ropts.max_queue_per_model = std::max(0, opts.max_queue);
    auto router = std::make_unique<serve::ModelRouter>(std::vector<serve::ModelSpec>{spec}, ropts);
    router->adopt_loaded(spec.id, std::make_unique<BorrowedEngine>(engine), fmt);
    return router;
}

struct TestServer {
    FakeEngine engine;
    std::unique_ptr<serve::ModelRouter> router;
    serve::Server server;
    httplib::Client cli;

    TestServer(FakeConfig cfg, const text::ChatFormat& fmt, serve::ServerOptions opts = {})
        : engine(std::move(cfg)),
          router(make_single_model_router(engine, fmt, opts)),
          server(*router, std::move(opts)),
          cli("127.0.0.1", bind_port()) {
        server.start();
        cli.set_read_timeout(5, 0);
    }

    ~TestServer() { server.stop(); }

  private:
    int bind_port() {
        SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
        return server.port();
    }
};

struct SocketGuard {
    socket_t fd = INVALID_SOCKET;
    ~SocketGuard() noexcept { close(); }
    void close() noexcept {
        if (fd != INVALID_SOCKET) {
            httplib::detail::close_socket(fd);
            fd = INVALID_SOCKET;
        }
    }
    SocketGuard() = default;
    explicit SocketGuard(socket_t s) noexcept : fd(s) {}
    SocketGuard(const SocketGuard&) = delete;
    SocketGuard& operator=(const SocketGuard&) = delete;
    SocketGuard(SocketGuard&& o) noexcept : fd(std::exchange(o.fd, INVALID_SOCKET)) {}
    SocketGuard& operator=(SocketGuard&& o) noexcept {
        if (this != &o) {
            close();
            fd = std::exchange(o.fd, INVALID_SOCKET);
        }
        return *this;
    }
};

inline socket_t connect_raw(int port) {
    httplib::Error err = httplib::Error::Success;
    const socket_t fd = httplib::detail::create_client_socket(
        "127.0.0.1", "", port, AF_INET, false, false, nullptr, 5, 0, 5, 0, 5, 0, "", err);
    SEPPIA_TEST_CHECK(fd != INVALID_SOCKET);
    return fd;
}

inline void send_all(socket_t fd, std::string_view data) {
    std::size_t off = 0;
    while (off < data.size()) {
        const auto n = ::send(fd, data.data() + off, static_cast<int>(data.size() - off), 0);
        if (n <= 0) break;
        off += static_cast<std::size_t>(n);
    }
}

inline void raw_send_and_close(int port, std::string_view raw) {
    const socket_t fd = connect_raw(port);
    send_all(fd, raw);
    httplib::detail::drain_and_close_socket(fd);
}

}  // namespace seppia::test
