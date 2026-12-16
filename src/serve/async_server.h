#pragma once

#include "core/os.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {

struct AsyncServerOptions {
    int max_connections = 1024;
    std::size_t max_header_bytes = 65536;
    std::size_t max_body_bytes = std::size_t{32} << 20;
    int read_timeout_ms = 30000;
    int write_stall_timeout_ms = 30000;
    int keep_alive_timeout_ms = 15000;
    int heartbeat_interval_ms = 5000;
    std::size_t write_ring_bytes = 12288;
    int parse_threads = 0;
    int reactor_shards = 1;
};

struct ServerStats {
    int active_connections = 0;
    int worker_thread_count = 0;
    std::size_t conn_bytes_allocated = 0;
};

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    std::string version;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    bool keep_alive = true;
    bool has_content_length = false;
    bool has_transfer_encoding = false;

    std::string_view header(std::string_view name) const noexcept;
    bool has_header(std::string_view name) const noexcept;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    bool close_connection = false;

    void set_header(std::string name, std::string value);
};

struct SseStreamHandler {
    std::vector<std::pair<std::string, std::string>> headers;
    std::function<bool(std::string& out)> pump;
    std::function<void()> on_disconnect;
};

struct ConnState {
    enum class Phase : uint8_t {
        reading_headers,
        reading_body,
        waiting_dispatch,
        writing_response,
        streaming_sse,
    };

    uint64_t id = 0;
    os::SocketHandle fd = os::k_invalid_socket;
    Phase phase = Phase::reading_headers;
    bool keep_alive = true;
    bool close_after_write = false;
    bool chunked_body = false;
    bool sse_finished = false;
    bool sse_end_framed = false;
    bool want_write = false;
    std::size_t expected_body_bytes = 0;
    std::size_t chunk_parse_pos = 0;
    std::size_t write_offset = 0;
    std::chrono::steady_clock::time_point phase_started_at{};
    std::chrono::steady_clock::time_point last_write_at{};
    std::string read_buf;
    std::string decoded_body;
    std::string write_buf;
    HttpRequest pending_req;
    SseStreamHandler sse;
    std::function<void()> disconnect_cb;
    std::shared_ptr<std::atomic<bool>> closed_flag;
};

static_assert(sizeof(ConnState) <= 4096);

struct HttpHeadParseResult {
    enum class Status : uint8_t {
        incomplete,
        ok,
        error,
    };

    Status status = Status::incomplete;
    int http_error = 400;
    std::string error_message;
    std::size_t body_offset = 0;
    bool chunked = false;
    uint64_t content_length = 0;
    HttpRequest request;
};

HttpHeadParseResult parse_http_request_head(std::string_view raw, std::size_t max_header_bytes,
                                            std::size_t max_body_bytes);

class AsyncResponseHandle {
  public:
    struct Inbox;

    AsyncResponseHandle() = default;
    AsyncResponseHandle(std::weak_ptr<Inbox> inbox, uint64_t conn_id,
                        std::shared_ptr<std::atomic<bool>> closed) noexcept;

    void send(HttpResponse response) const;
    void start_sse(SseStreamHandler handler) const;
    void wake_sse() const noexcept;
    bool is_closed() const noexcept;
    void set_disconnect_callback(std::function<void()> cb) const;

  private:
    std::weak_ptr<Inbox> inbox_;
    uint64_t conn_id_ = 0;
    std::shared_ptr<std::atomic<bool>> closed_;
};

using FastRoutePredicate = std::function<bool(const HttpRequest&)>;
using FastRequestHandler = std::function<HttpResponse(const HttpRequest&)>;
using AsyncRequestHandler = std::function<void(HttpRequest, AsyncResponseHandle)>;

class AsyncServer {
  public:
    AsyncServer(AsyncServerOptions options, FastRoutePredicate is_fast,
                FastRequestHandler fast_handler, AsyncRequestHandler async_handler);
    ~AsyncServer() noexcept;

    AsyncServer(const AsyncServer&) = delete;
    AsyncServer& operator=(const AsyncServer&) = delete;

    bool bind(std::string_view host, int port);
    int port() const noexcept;
    bool is_running() const noexcept;
    void start();
    void run();
    void stop() noexcept;

    void set_max_connections(int max_connections) noexcept;
    int max_connections() const noexcept;
    ServerStats stats() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::serve
