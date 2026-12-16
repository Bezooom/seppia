#include "core/os.h"
#include "engine/fake.h"
#include "serve/http.h"
#include "inkling2_chat_fixture.h"
#include "serve_test_helpers.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <future>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

std::string raw_send_and_drain(int port, std::string_view raw) {
    test::SocketGuard sock(test::connect_raw(port));
    test::send_all(sock.fd, raw);
    std::string resp;
    char buf[1024];
    for (;;) {
        const auto n = ::recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    return resp;
}

socket_t open_sse_post_and_read_first_chunk(int port, std::string_view path,
                                            std::string_view json_body) {
    const socket_t fd = test::connect_raw(port);
    std::string req;
    req.reserve(256 + json_body.size());
    req += "POST ";
    req += path;
    req += " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: ";
    req += std::to_string(json_body.size());
    req += "\r\nConnection: close\r\n\r\n";
    req += json_body;
    test::send_all(fd, req);

    std::string buf;
    char tmp[512];
    while (buf.find("data: ") == std::string::npos) {
        const auto n = ::recv(fd, tmp, static_cast<int>(sizeof(tmp)), 0);
        if (n <= 0) {
            httplib::detail::close_socket(fd);
            seppia::test::fail_at(__FILE__, __LINE__,
                                  "SSE stream closed before first data frame: " + buf);
        }
        buf.append(tmp, static_cast<std::size_t>(n));
    }
    SEPPIA_TEST_CHECK(buf.find("200 OK") != std::string::npos);
    SEPPIA_TEST_CHECK(buf.find("text/event-stream") != std::string::npos);
    return fd;
}

class ControlledEngine final : public Engine {
  public:
    using GenerateFn = std::function<GenerateStats(
        const Prompt&, int, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>&, CancelToken)>;

    explicit ControlledEngine(GenerateFn fn, std::string id = "torture-model")
        : fn_(std::move(fn)), id_(std::move(id)) {}

    std::string_view model_id() const noexcept override { return id_; }
    int max_ctx_tokens() const noexcept override { return 16384; }
    bool has_vision() const noexcept override { return false; }
    LiveStats live_stats() const override {
        LiveStats st{};
        st.model_id = id_;
        st.max_ctx_tokens = 16384;
        return st;
    }

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
        const std::function<void(int, int)>& on_prefill,
        const std::function<void(std::span<const TokenLogprob>)>&,
        const std::function<void(int, int)>&) override {
        if (on_prefill) on_prefill(0, 0);
        return fn_(prompt, max_new_tokens, sampling, stop_ids, on_tokens, cancel);
    }

  private:
    GenerateFn fn_;
    std::string id_;
};

std::vector<int32_t> make_reply_tokens(const text::ChatFormat& fmt, std::string_view text) {
    std::string reply;
    reply.append(models::inkling2::k_message_model)
        .append(models::inkling2::k_content_text)
        .append(text)
        .append(models::inkling2::k_end_message)
        .append(models::inkling2::k_end_sampling);
    return fmt.tokenizer().encode(reply, true);
}

void test_torture_malformed_http_and_smuggling() {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    FakeConfig cfg;
    cfg.model_id = "torture-malformed";
    cfg.responder = [&](const Prompt&) { return make_reply_tokens(fmt, "healthy"); };

    serve::ServerOptions opts;
    opts.max_queue = 4;
    opts.model_id = "torture-malformed";
    test::TestServer ts(std::move(cfg), fmt, opts);

    const std::vector<std::string> raw_cases = {
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nZZZ\r\n{}\r\n0\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{}",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nBadHeaderNoColon\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        "GARBAGE NOT HTTP\r\n\r\n",
    };
    for (const std::string& raw : raw_cases) {
        test::raw_send_and_close(ts.server.port(), raw);
    }
    {
        test::SocketGuard trunc(test::connect_raw(ts.server.port()));
        test::send_all(trunc.fd,
                       "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999\r\n\r\n{");
    }

    {
        const std::string resp = raw_send_and_drain(
            ts.server.port(),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n");
        SEPPIA_TEST_CHECK(resp.find("411") != std::string::npos);
    }

    for (const char* bad_json : {"{bad", "[]", "123", R"({"messages":"not-an-array"})"}) {
        const auto res = ts.cli.Post("/v1/chat/completions", bad_json, "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
    }

    const auto health = ts.cli.Get("/health");
    SEPPIA_TEST_CHECK(health != nullptr);
    SEPPIA_TEST_EQ(health->status, 200);

    const Json ok_req = {
        {"model", "torture-malformed"},
        {"messages", Json::array({{{"role", "user"}, {"content", "ping"}}})},
        {"stream", false},
    };
    const auto res = ts.cli.Post("/v1/chat/completions", ok_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(res != nullptr);
    SEPPIA_TEST_EQ(res->status, 200);
    SEPPIA_TEST_EQ(Json::parse(res->body).at("choices")[0].at("message").at("content").get<std::string>(),
                   std::string("healthy"));
}

void test_torture_abrupt_sse_disconnects() {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    std::string chunk_text(models::inkling2::k_message_model);
    chunk_text.append(models::inkling2::k_content_text).append("tok ");
    const std::vector<int32_t> chunk_tokens = fmt.tokenizer().encode(chunk_text, true);
    const std::vector<int32_t> pad_token = fmt.tokenizer().encode("x", false);
    SEPPIA_TEST_CHECK(!pad_token.empty());

    std::atomic<int> cancelled_count{0};
    std::mutex mu;
    std::condition_variable cv;
    bool allow_finish = false;

    ControlledEngine engine([&](const Prompt& prompt, int max_new_tokens, const Sampling&,
                                std::span<const int32_t>,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                CancelToken cancel) -> GenerateStats {
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        if (!on_tokens(chunk_tokens)) {
            st.finish = FinishReason::cancelled;
            cancelled_count.fetch_add(1, std::memory_order_acq_rel);
            cv.notify_all();
            return st;
        }
        st.generated_tokens = static_cast<int>(chunk_tokens.size());
        while (!cancel.is_requested()) {
            std::unique_lock lk(mu);
            cv.wait_for(lk, std::chrono::milliseconds(5),
                        [&] { return allow_finish || cancel.is_requested(); });
            if (allow_finish) break;
            if (!cancel.is_requested() && st.generated_tokens < max_new_tokens) {
                if (!on_tokens(std::span<const int32_t>(pad_token.data(), 1))) break;
                ++st.generated_tokens;
            }
        }
        if (cancel.is_requested()) {
            st.finish = FinishReason::cancelled;
            cancelled_count.fetch_add(1, std::memory_order_acq_rel);
            cv.notify_all();
        } else {
            st.finish = FinishReason::length;
        }
        return st;
    });

    serve::ServerOptions opts;
    opts.max_queue = 16;
    opts.model_id = "torture-sse";
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    const std::string body = Json{
        {"model", "torture-sse"},
        {"messages", Json::array({{{"role", "user"}, {"content", "stream forever"}}})},
        {"max_tokens", 2048},
        {"stream", true},
    }.dump();

    for (int wave = 0; wave < 2; ++wave) {
        constexpr int k_wave = 6;
        std::barrier wave_gate(k_wave);
        std::vector<std::thread> clients;
        std::atomic<bool> wave_ok{true};
        clients.reserve(k_wave);
        for (int i = 0; i < k_wave; ++i) {
            clients.emplace_back([&] {
                try {
                    const socket_t fd = open_sse_post_and_read_first_chunk(
                        server.port(), "/v1/chat/completions", body);
                    wave_gate.arrive_and_wait();
                    httplib::detail::close_socket(fd);
                } catch (...) {
                    wave_ok.store(false, std::memory_order_relaxed);
                    wave_gate.arrive_and_wait();
                }
            });
        }
        for (auto& th : clients) th.join();
        SEPPIA_TEST_CHECK(wave_ok.load(std::memory_order_acquire));
    }

    {
        std::unique_lock lk(mu);
        const bool observed = cv.wait_for(lk, std::chrono::seconds(5), [&] {
            return cancelled_count.load(std::memory_order_acquire) >= 1;
        });
        SEPPIA_TEST_CHECK(observed);
    }

    httplib::Client probe("127.0.0.1", server.port());
    probe.set_read_timeout(5, 0);
    const auto health = probe.Get("/health");
    SEPPIA_TEST_CHECK(health != nullptr);
    SEPPIA_TEST_EQ(health->status, 200);

    {
        std::lock_guard lk(mu);
        allow_finish = true;
    }
    cv.notify_all();
    server.stop();
}

void test_torture_stop_with_active_sse_and_queued_jobs() {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    std::string first_text(models::inkling2::k_message_model);
    first_text.append(models::inkling2::k_content_text).append("go");
    const std::vector<int32_t> first_tokens = fmt.tokenizer().encode(first_text, true);

    std::mutex mu;
    std::condition_variable cv;
    int started_jobs = 0;
    bool active_cancelled = false;

    ControlledEngine engine([&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                CancelToken cancel) -> GenerateStats {
        {
            std::lock_guard lk(mu);
            ++started_jobs;
        }
        cv.notify_all();
        (void)on_tokens(first_tokens);
        while (!cancel.is_requested()) {
            std::unique_lock lk(mu);
            cv.wait_for(lk, std::chrono::milliseconds(5), [&] { return cancel.is_requested(); });
        }
        {
            std::lock_guard lk(mu);
            active_cancelled = true;
        }
        cv.notify_all();
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        st.generated_tokens = static_cast<int>(first_tokens.size());
        st.finish = FinishReason::cancelled;
        return st;
    });

    serve::ServerOptions opts;
    opts.max_queue = 4;
    opts.model_id = "torture-stop";
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    const std::string stream_body = Json{
        {"model", "torture-stop"},
        {"messages", Json::array({{{"role", "user"}, {"content", "active"}}})},
        {"max_tokens", 512},
        {"stream", true},
    }.dump();

    const socket_t sse_fd =
        open_sse_post_and_read_first_chunk(server.port(), "/v1/chat/completions", stream_body);

    std::promise<bool> sse_closed;
    auto sse_fut = sse_closed.get_future();
    std::thread sse_reader([&] {
        char buf[512];
        while (::recv(sse_fd, buf, static_cast<int>(sizeof(buf)), 0) > 0) {}
        httplib::detail::close_socket(sse_fd);
        sse_closed.set_value(true);
    });

    constexpr int k_queued = 3;
    std::vector<std::thread> queued_clients;
    std::atomic<int> queued_done{0};
    queued_clients.reserve(k_queued);
    for (int i = 0; i < k_queued; ++i) {
        queued_clients.emplace_back([&, i] {
            httplib::Client c("127.0.0.1", server.port());
            c.set_read_timeout(5, 0);
            const Json req = {
                {"model", "torture-stop"},
                {"messages", Json::array({{{"role", "user"}, {"content", "q" + std::to_string(i)}}})},
                {"stream", false},
            };
            (void)c.Post("/v1/chat/completions", req.dump(), "application/json");
            queued_done.fetch_add(1, std::memory_order_acq_rel);
        });
    }

    httplib::Client probe("127.0.0.1", server.port());
    probe.set_read_timeout(5, 0);
    const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    int waiting_seen = 0;
    while (std::chrono::steady_clock::now() < wait_deadline) {
        const auto h = probe.Get("/health");
        if (h && h->status == 200) {
            const Json hj = Json::parse(h->body);
            waiting_seen = hj.at("waiting").get<int>();
            if (waiting_seen == k_queued) break;
        }
        std::this_thread::yield();
    }
    const auto t0 = std::chrono::steady_clock::now();
    server.stop();
    const auto stop_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    const auto sse_status = sse_fut.wait_for(std::chrono::seconds(5));
    sse_reader.join();
    for (auto& th : queued_clients) th.join();

    SEPPIA_TEST_EQ(waiting_seen, k_queued);
    SEPPIA_TEST_CHECK(stop_ms < 5000);
    SEPPIA_TEST_CHECK(sse_status == std::future_status::ready);

    SEPPIA_TEST_EQ(queued_done.load(std::memory_order_acquire), k_queued);
    {
        std::lock_guard lk(mu);
        SEPPIA_TEST_CHECK(active_cancelled);
        SEPPIA_TEST_EQ(started_jobs, 1);
    }
}

void test_torture_concurrent_backpressure_and_mixed_endpoints() {
    const text::ChatFormat fmt = test::make_inkling2_test_format();
    const std::vector<int32_t> ok_reply = make_reply_tokens(fmt, "done");

    std::mutex mu;
    std::condition_variable cv;
    bool first_entered = false;
    bool release_first = false;
    std::atomic<int> call_num{0};

    ControlledEngine engine([&](const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
                                const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                CancelToken cancel) -> GenerateStats {
        const int idx = call_num.fetch_add(1, std::memory_order_acq_rel);
        if (idx == 0) {
            std::unique_lock lk(mu);
            first_entered = true;
            cv.notify_all();
            cv.wait(lk, [&] { return release_first || cancel.is_requested(); });
        }
        (void)on_tokens(ok_reply);
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        st.generated_tokens = static_cast<int>(ok_reply.size());
        st.finish = cancel.is_requested() ? FinishReason::cancelled : FinishReason::stop;
        return st;
    });

    serve::ServerOptions opts;
    opts.max_queue = 2;
    opts.model_id = "torture-bp";
    auto router = test::make_single_model_router(engine, fmt, opts);
    serve::Server server(*router, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    std::promise<int> holder_status;
    auto holder_fut = holder_status.get_future();
    std::thread holder([&] {
        httplib::Client c("127.0.0.1", server.port());
        c.set_read_timeout(5, 0);
        const Json req = {
            {"model", "torture-bp"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hold"}}})},
            {"stream", false},
        };
        const auto r = c.Post("/v1/chat/completions", req.dump(), "application/json");
        holder_status.set_value(r ? r->status : 0);
    });
    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return first_entered; });
    }

    constexpr int k_post_threads = 6;
    constexpr int k_read_threads = 4;
    constexpr int k_total = k_post_threads + k_read_threads;
    std::barrier gate(k_total + 1);
    std::atomic<int> ok_200{0};
    std::atomic<int> busy_503{0};
    std::atomic<int> read_ok{0};
    std::atomic<int> unexpected{0};

    std::vector<std::thread> threads;
    threads.reserve(k_total);
    for (int i = 0; i < k_post_threads; ++i) {
        threads.emplace_back([&, i] {
            httplib::Client c("127.0.0.1", server.port());
            c.set_read_timeout(5, 0);
            gate.arrive_and_wait();
            httplib::Result r;
            if (i % 3 == 0) {
                const Json req = {
                    {"model", "torture-bp"},
                    {"messages", Json::array({{{"role", "user"}, {"content", "c" + std::to_string(i)}}})},
                    {"stream", (i % 2 == 0)},
                };
                r = c.Post("/v1/chat/completions", req.dump(), "application/json");
            } else if (i % 3 == 1) {
                const Json req = {
                    {"model", "torture-bp"},
                    {"max_tokens", 32},
                    {"messages", Json::array({{{"role", "user"}, {"content", "a" + std::to_string(i)}}})},
                };
                r = c.Post("/v1/messages", req.dump(), "application/json");
            } else {
                const Json req = {
                    {"model", "torture-bp"},
                    {"input", "r" + std::to_string(i)},
                };
                r = c.Post("/v1/responses", req.dump(), "application/json");
            }
            if (!r) {
                unexpected.fetch_add(1, std::memory_order_acq_rel);
            } else if (r->status == 200) {
                ok_200.fetch_add(1, std::memory_order_acq_rel);
            } else if (r->status == 503 && r->get_header_value("Retry-After") == "1") {
                busy_503.fetch_add(1, std::memory_order_acq_rel);
            } else {
                unexpected.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    }
    for (int i = 0; i < k_read_threads; ++i) {
        threads.emplace_back([&, i] {
            static constexpr const char* k_paths[4] = {"/health", "/v1/stats", "/v1/models",
                                                       "/v1/logs"};
            httplib::Client c("127.0.0.1", server.port());
            c.set_read_timeout(5, 0);
            gate.arrive_and_wait();
            for (int iter = 0; iter < 5; ++iter) {
                const auto r = c.Get(k_paths[(i + iter) & 3]);
                if (r && r->status == 200) {
                    read_ok.fetch_add(1, std::memory_order_acq_rel);
                } else {
                    unexpected.fetch_add(1, std::memory_order_acq_rel);
                }
            }
        });
    }

    gate.arrive_and_wait();
    const auto bp_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (busy_503.load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < bp_deadline) {
        std::this_thread::yield();
    }
    {
        std::lock_guard lk(mu);
        release_first = true;
    }
    cv.notify_all();

    for (auto& th : threads) th.join();
    SEPPIA_TEST_EQ(holder_fut.get(), 200);
    holder.join();
    server.stop();

    SEPPIA_TEST_EQ(unexpected.load(std::memory_order_acquire), 0);
    SEPPIA_TEST_EQ(read_ok.load(std::memory_order_acquire), k_read_threads * 5);
    SEPPIA_TEST_CHECK(busy_503.load(std::memory_order_acquire) >= 1);
    SEPPIA_TEST_EQ(ok_200.load(std::memory_order_acquire) + busy_503.load(std::memory_order_acquire),
                   k_post_threads);
}

void test_configure_socket_sets_tcp_nodelay() {
    test::SocketGuard sock(::socket(AF_INET, SOCK_STREAM, 0));
    SEPPIA_TEST_CHECK(sock.fd != INVALID_SOCKET);

    int nodelay = 1;
    socklen_t len = static_cast<socklen_t>(sizeof(nodelay));
    SEPPIA_TEST_EQ(::getsockopt(sock.fd, IPPROTO_TCP, TCP_NODELAY,
                                reinterpret_cast<char*>(&nodelay), &len),
                   0);
    SEPPIA_TEST_EQ(nodelay, 0);

    os::set_tcp_options(static_cast<os::SocketHandle>(sock.fd));

    nodelay = 0;
    len = static_cast<socklen_t>(sizeof(nodelay));
    SEPPIA_TEST_EQ(::getsockopt(sock.fd, IPPROTO_TCP, TCP_NODELAY,
                                reinterpret_cast<char*>(&nodelay), &len),
                   0);
    SEPPIA_TEST_CHECK(nodelay != 0);
}

}  // namespace

int main() {
    return seppia::test::run("serve_http_torture", [] {
        test_torture_malformed_http_and_smuggling();
        test_torture_abrupt_sse_disconnects();
        test_torture_stop_with_active_sse_and_queued_jobs();
        test_torture_concurrent_backpressure_and_mixed_endpoints();
        test_configure_socket_sets_tcp_nodelay();
    });
}
