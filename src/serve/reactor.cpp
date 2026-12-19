#include "serve/reactor.h"

#include "core/log.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr std::string_view k_heartbeat_comment = ": keep-alive\n\n";

const char* http_reason_phrase(int status) noexcept {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

bool valid_header_name(std::string_view name) noexcept {
    if (name.empty()) return false;
    for (unsigned char c : name) {
        if (c <= 0x20 || c >= 0x7F || c == ':') return false;
    }
    return true;
}

bool has_ctl_in_header_value(std::string_view val) noexcept {
    for (unsigned char c : val) {
        if (c == '\r' || c == '\n' || c == '\0') return true;
    }
    return false;
}

std::string format_http_response(const HttpResponse& res, bool keep_alive) {
    const bool close_conn = res.close_connection || !keep_alive;
    std::string out;
    out.reserve(256 + res.body.size());
    out += "HTTP/1.1 ";
    out += std::to_string(res.status);
    out += ' ';
    out += http_reason_phrase(res.status);
    out += "\r\n";

    bool has_ct = false;
    bool has_cl = false;
    bool has_conn = false;
    for (const auto& [k, v] : res.headers) {
        if (parse::iequals_ascii(k, "Content-Type")) has_ct = true;
        if (parse::iequals_ascii(k, "Content-Length")) has_cl = true;
        if (parse::iequals_ascii(k, "Connection")) has_conn = true;
        out += k;
        out += ": ";
        out += v;
        out += "\r\n";
    }
    if (!has_ct && res.status != 204 && !res.content_type.empty()) {
        out += "Content-Type: ";
        out += res.content_type;
        out += "\r\n";
    }
    if (!has_cl && res.status != 204) {
        out += "Content-Length: ";
        out += std::to_string(res.body.size());
        out += "\r\n";
    }
    if (!has_conn) {
        out += close_conn ? "Connection: close\r\n" : "Connection: keep-alive\r\n";
    }
    out += "\r\n";
    if (res.status != 204) out += res.body;
    return out;
}

std::string format_sse_head(const std::vector<std::pair<std::string, std::string>>& headers) {
    std::string out;
    out.reserve(320);
    out += "HTTP/1.1 200 OK\r\n";
    out += "Content-Type: text/event-stream\r\n";
    out += "Cache-Control: no-cache\r\n";
    out += "Transfer-Encoding: chunked\r\n";
    out += "Connection: keep-alive\r\n";
    for (const auto& [k, v] : headers) {
        if (parse::iequals_ascii(k, "Content-Type") ||
            parse::iequals_ascii(k, "Transfer-Encoding") ||
            parse::iequals_ascii(k, "Content-Length") ||
            parse::iequals_ascii(k, "Cache-Control") ||
            parse::iequals_ascii(k, "Connection")) {
            continue;
        }
        out += k;
        out += ": ";
        out += v;
        out += "\r\n";
    }
    out += "\r\n";
    return out;
}

void append_chunked_bytes(std::string& dst, std::string_view payload) {
    if (payload.empty()) return;
    char hdr[32];
    const int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    if (n > 0) dst.append(hdr, static_cast<std::size_t>(n));
    dst.append(payload.data(), payload.size());
    dst.append("\r\n");
}

enum class ChunkDecodeStatus : uint8_t {
    need_more,
    done,
    bad_request,
    too_large,
};

ChunkDecodeStatus decode_chunked_incremental(ConnState& c, std::size_t max_body_bytes) {
    std::size_t pos = c.chunk_parse_pos;
    const std::string& buf = c.read_buf;
    for (;;) {
        const std::size_t line_end = buf.find("\r\n", pos);
        if (line_end == std::string::npos) {
            if (buf.size() - pos > 1024) return ChunkDecodeStatus::bad_request;
            c.chunk_parse_pos = pos;
            return ChunkDecodeStatus::need_more;
        }
        std::string_view size_line(buf.data() + pos, line_end - pos);
        if (const std::size_t semi = size_line.find(';'); semi != std::string_view::npos) {
            size_line = size_line.substr(0, semi);
        }
        size_line = parse::trim_ascii(size_line);
        if (size_line.empty()) return ChunkDecodeStatus::bad_request;
        uint64_t chunk_len = 0;
        const auto [ptr, ec] =
            std::from_chars(size_line.data(), size_line.data() + size_line.size(), chunk_len, 16);
        if (ec != std::errc{} || ptr != size_line.data() + size_line.size()) {
            return ChunkDecodeStatus::bad_request;
        }
        const std::size_t data_start = line_end + 2;
        if (chunk_len == 0) {
            if (buf.size() < data_start + 2) {
                c.chunk_parse_pos = pos;
                return ChunkDecodeStatus::need_more;
            }
            if (buf[data_start] == '\r' && buf[data_start + 1] == '\n') {
                c.read_buf.erase(0, data_start + 2);
                c.chunk_parse_pos = 0;
                return ChunkDecodeStatus::done;
            }
            const std::size_t trailer_end = buf.find("\r\n\r\n", data_start);
            if (trailer_end == std::string::npos) {
                if (buf.size() - data_start > 8192) return ChunkDecodeStatus::bad_request;
                c.chunk_parse_pos = pos;
                return ChunkDecodeStatus::need_more;
            }
            c.read_buf.erase(0, trailer_end + 4);
            c.chunk_parse_pos = 0;
            return ChunkDecodeStatus::done;
        }
        if (chunk_len > max_body_bytes || c.decoded_body.size() > max_body_bytes - chunk_len) {
            return ChunkDecodeStatus::too_large;
        }
        const std::size_t need_end = data_start + static_cast<std::size_t>(chunk_len) + 2;
        if (buf.size() < need_end) {
            c.chunk_parse_pos = pos;
            return ChunkDecodeStatus::need_more;
        }
        if (buf[data_start + static_cast<std::size_t>(chunk_len)] != '\r' ||
            buf[data_start + static_cast<std::size_t>(chunk_len) + 1] != '\n') {
            return ChunkDecodeStatus::bad_request;
        }
        c.decoded_body.append(buf.data() + data_start, static_cast<std::size_t>(chunk_len));
        pos = need_end;
    }
}

std::size_t conn_memory_bytes(const ConnState& c) noexcept {
    return sizeof(ConnState) + c.read_buf.capacity() + c.decoded_body.capacity() +
           c.write_buf.capacity();
}

}  // namespace

std::string_view HttpRequest::header(std::string_view name) const noexcept {
    for (const auto& [k, v] : headers) {
        if (parse::iequals_ascii(k, name)) return v;
    }
    return {};
}

bool HttpRequest::has_header(std::string_view name) const noexcept {
    for (const auto& [k, v] : headers) {
        if (parse::iequals_ascii(k, name)) return true;
    }
    return false;
}

void HttpResponse::set_header(std::string name, std::string value) {
    for (auto& [k, v] : headers) {
        if (parse::iequals_ascii(k, name)) {
            v = std::move(value);
            return;
        }
    }
    headers.emplace_back(std::move(name), std::move(value));
}

HttpHeadParseResult parse_http_request_head(std::string_view raw, std::size_t max_header_bytes,
                                            std::size_t max_body_bytes) {
    HttpHeadParseResult res{};
    const std::size_t head_end = raw.find("\r\n\r\n");
    if (head_end == std::string_view::npos) {
        if (raw.size() > max_header_bytes) {
            res.status = HttpHeadParseResult::Status::error;
            res.http_error = 431;
            res.error_message = "request headers exceed maximum size";
        }
        return res;
    }
    if (head_end + 4 > max_header_bytes) {
        res.status = HttpHeadParseResult::Status::error;
        res.http_error = 431;
        res.error_message = "request headers exceed maximum size";
        return res;
    }
    res.body_offset = head_end + 4;

    const std::string_view head = raw.substr(0, head_end);
    const std::size_t first_crlf = head.find("\r\n");
    const std::string_view req_line =
        first_crlf == std::string_view::npos ? head : head.substr(0, first_crlf);
    const std::size_t sp1 = req_line.find(' ');
    const std::size_t sp2 = sp1 == std::string_view::npos ? sp1 : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 ||
        sp2 == sp1 + 1) {
        res.status = HttpHeadParseResult::Status::error;
        res.http_error = 400;
        res.error_message = "malformed HTTP request line";
        return res;
    }
    res.request.method = std::string(req_line.substr(0, sp1));
    res.request.target = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    res.request.version = std::string(req_line.substr(sp2 + 1));
    if (res.request.version != "HTTP/1.1" && res.request.version != "HTTP/1.0") {
        res.status = HttpHeadParseResult::Status::error;
        res.http_error = 400;
        res.error_message = "unsupported HTTP version";
        return res;
    }
    if (res.request.target.empty() || res.request.target[0] != '/') {
        res.status = HttpHeadParseResult::Status::error;
        res.http_error = 400;
        res.error_message = "invalid request target";
        return res;
    }
    const std::size_t qpos = res.request.target.find('?');
    res.request.path = qpos == std::string::npos ? res.request.target
                                                 : res.request.target.substr(0, qpos);
    if (qpos != std::string::npos) res.request.query = res.request.target.substr(qpos + 1);
    while (res.request.path.size() > 1 && res.request.path.back() == '/') {
        res.request.path.pop_back();
    }

    res.request.keep_alive = (res.request.version == "HTTP/1.1");
    std::optional<uint64_t> parsed_cl;
    bool has_te = false;

    if (first_crlf != std::string_view::npos) {
        std::size_t pos = first_crlf + 2;
        while (pos < head.size()) {
            const std::size_t next = head.find("\r\n", pos);
            const std::string_view line =
                next == std::string_view::npos ? head.substr(pos) : head.substr(pos, next - pos);
            const std::size_t colon = line.find(':');
            if (colon == std::string_view::npos) {
                res.status = HttpHeadParseResult::Status::error;
                res.http_error = 400;
                res.error_message = "malformed HTTP header line";
                return res;
            }
            const std::string_view key = line.substr(0, colon);
            const std::string_view val = parse::trim_ascii(line.substr(colon + 1));
            if (!valid_header_name(key) || has_ctl_in_header_value(val)) {
                res.status = HttpHeadParseResult::Status::error;
                res.http_error = 400;
                res.error_message = "invalid HTTP header";
                return res;
            }
            if (parse::iequals_ascii(key, "Content-Length")) {
                if (val.empty() || val[0] < '0' || val[0] > '9') {
                    res.status = HttpHeadParseResult::Status::error;
                    res.http_error = 400;
                    res.error_message = "invalid Content-Length header";
                    return res;
                }
                uint64_t cl = 0;
                const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), cl, 10);
                if (ec == std::errc::result_out_of_range) {
                    res.status = HttpHeadParseResult::Status::error;
                    res.http_error = 413;
                    res.error_message = "Content-Length exceeds maximum payload size";
                    return res;
                }
                if (ec != std::errc{} || ptr != val.data() + val.size()) {
                    res.status = HttpHeadParseResult::Status::error;
                    res.http_error = 400;
                    res.error_message = "invalid Content-Length header";
                    return res;
                }
                if (parsed_cl.has_value() && *parsed_cl != cl) {
                    res.status = HttpHeadParseResult::Status::error;
                    res.http_error = 400;
                    res.error_message = "conflicting duplicate Content-Length headers";
                    return res;
                }
                parsed_cl = cl;
                res.request.has_content_length = true;
            } else if (parse::iequals_ascii(key, "Transfer-Encoding")) {
                has_te = true;
                res.request.has_transfer_encoding = true;
                const std::string low = parse::ascii_lower(val);
                if (low != "chunked") {
                    res.status = HttpHeadParseResult::Status::error;
                    res.http_error = 400;
                    res.error_message = "unsupported Transfer-Encoding";
                    return res;
                }
                res.chunked = true;
            } else if (parse::iequals_ascii(key, "Connection")) {
                const std::string low = parse::ascii_lower(val);
                if (low.find("close") != std::string::npos) res.request.keep_alive = false;
                else if (low.find("keep-alive") != std::string::npos) res.request.keep_alive = true;
            }
            res.request.headers.emplace_back(std::string(key), std::string(val));
            if (next == std::string_view::npos) break;
            pos = next + 2;
        }
    }

    if (has_te && parsed_cl.has_value()) {
        res.status = HttpHeadParseResult::Status::error;
        res.http_error = 400;
        res.error_message = "Transfer-Encoding and Content-Length must not both be present";
        return res;
    }
    if (parsed_cl.has_value()) {
        if (*parsed_cl > max_body_bytes) {
            res.status = HttpHeadParseResult::Status::error;
            res.http_error = 413;
            res.error_message = "request payload exceeds maximum body size";
            return res;
        }
        res.content_length = *parsed_cl;
    } else if (!has_te && (res.request.method == "POST" || res.request.method == "PUT" ||
                           res.request.method == "PATCH")) {
        res.status = HttpHeadParseResult::Status::error;
        res.http_error = 411;
        res.error_message = "Content-Length required";
        return res;
    }

    res.status = HttpHeadParseResult::Status::ok;
    return res;
}

struct AsyncResponseHandle::Inbox {
    enum class Kind : uint8_t {
        response,
        start_sse,
        wake_sse,
        set_disconnect,
        adopt_conn,
    };

    struct Item {
        Kind kind = Kind::wake_sse;
        uint64_t conn_id = 0;
        HttpResponse response;
        SseStreamHandler sse;
        std::function<void()> disconnect_cb;
        os::SocketHandle new_fd = os::k_invalid_socket;
    };

    os::NetReactor reactor;
    std::mutex mu;
    std::deque<Item> queue;

    void push(Item item) {
        {
            std::lock_guard lk(mu);
            queue.push_back(std::move(item));
        }
        reactor.wake();
    }

    void wake_conn(uint64_t conn_id) noexcept {
        try {
            Item item;
            item.kind = Kind::wake_sse;
            item.conn_id = conn_id;
            push(std::move(item));
        } catch (...) {
            reactor.wake();
        }
    }
};

AsyncResponseHandle::AsyncResponseHandle(std::weak_ptr<Inbox> inbox, uint64_t conn_id,
                                         std::shared_ptr<std::atomic<bool>> closed) noexcept
    : inbox_(std::move(inbox)), conn_id_(conn_id), closed_(std::move(closed)) {}

void AsyncResponseHandle::send(HttpResponse response) const {
    if (auto in = inbox_.lock()) {
        Inbox::Item item;
        item.kind = Inbox::Kind::response;
        item.conn_id = conn_id_;
        item.response = std::move(response);
        in->push(std::move(item));
    }
}

void AsyncResponseHandle::start_sse(SseStreamHandler handler) const {
    if (auto in = inbox_.lock()) {
        Inbox::Item item;
        item.kind = Inbox::Kind::start_sse;
        item.conn_id = conn_id_;
        item.sse = std::move(handler);
        in->push(std::move(item));
    }
}

void AsyncResponseHandle::wake_sse() const noexcept {
    if (auto in = inbox_.lock()) in->wake_conn(conn_id_);
}

bool AsyncResponseHandle::is_closed() const noexcept {
    return closed_ == nullptr || closed_->load(std::memory_order_acquire);
}

void AsyncResponseHandle::set_disconnect_callback(std::function<void()> cb) const {
    if (is_closed()) {
        if (cb) cb();
        return;
    }
    if (auto in = inbox_.lock()) {
        Inbox::Item item;
        item.kind = Inbox::Kind::set_disconnect;
        item.conn_id = conn_id_;
        item.disconnect_cb = std::move(cb);
        in->push(std::move(item));
    }
}

namespace {

class ParsePool {
  public:
    explicit ParsePool(int num_threads) {
        const int n = std::max(1, num_threads);
        threads_.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            threads_.emplace_back([this] { worker(); });
        }
    }

    ~ParsePool() noexcept { stop(); }

    void submit(std::function<void()> fn) {
        {
            std::lock_guard lk(mu_);
            if (stopping_) return;
            tasks_.push_back(std::move(fn));
        }
        cv_.notify_one();
    }

    void stop() noexcept {
        {
            std::lock_guard lk(mu_);
            if (stopping_) return;
            stopping_ = true;
            tasks_.clear();
        }
        cv_.notify_all();
        for (std::thread& t : threads_) {
            if (t.joinable()) t.join();
        }
        threads_.clear();
    }

    int thread_count() const noexcept { return static_cast<int>(threads_.size()); }

  private:
    void worker() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock lk(mu_);
                cv_.wait(lk, [&] { return stopping_ || !tasks_.empty(); });
                if (stopping_) return;
                fn = std::move(tasks_.front());
                tasks_.pop_front();
            }
            try {
                if (fn) fn();
            } catch (const std::exception& e) {
                log::error(std::string("async_server parse worker error: ") + e.what());
            } catch (...) {
                log::error("async_server parse worker error: unknown exception");
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> tasks_;
    bool stopping_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace

struct AsyncServer::Impl {
    static constexpr uint64_t k_listen_tag = 0;
    static constexpr int k_max_reactor_shards = 4;

    struct Shard {
        std::shared_ptr<AsyncResponseHandle::Inbox> inbox =
            std::make_shared<AsyncResponseHandle::Inbox>();
        std::unordered_map<uint64_t, std::unique_ptr<ConnState>> conns;
        std::thread thread;
        std::atomic<int> active_conns{0};
        std::atomic<std::size_t> conn_bytes{0};
    };

    AsyncServerOptions opts;
    FastRoutePredicate is_fast;
    FastRequestHandler fast_handler;
    AsyncRequestHandler async_handler;

    os::SocketHandle listen_fd = os::k_invalid_socket;
    int bound_port = 0;
    std::atomic<bool> running{false};
    std::atomic<bool> stop_requested{false};
    std::atomic<uint64_t> next_conn_id{1};
    std::atomic<int> total_conns{0};
    std::atomic<int> max_connections_limit{1024};
    mutable std::mutex life_mu;
    std::condition_variable stop_cv;
    bool stopping = false;
    std::vector<std::unique_ptr<Shard>> shards;
    std::unique_ptr<ParsePool> parse_pool;

    Impl(AsyncServerOptions options, FastRoutePredicate fast_pred, FastRequestHandler fast_fn,
         AsyncRequestHandler async_fn)
        : opts(options),
          is_fast(std::move(fast_pred)),
          fast_handler(std::move(fast_fn)),
          async_handler(std::move(async_fn)) {
        if (opts.max_connections < 1) opts.max_connections = 1;
        max_connections_limit.store(opts.max_connections, std::memory_order_release);
        if (opts.parse_threads <= 0) {
            const unsigned int cores = std::max(1U, std::thread::hardware_concurrency());
            opts.parse_threads = static_cast<int>(std::min<unsigned int>(8U, cores));
        }
        opts.reactor_shards = std::clamp(opts.reactor_shards, 1, k_max_reactor_shards);
    }

    ~Impl() noexcept { stop(); }

    bool bind(std::string_view host, int port) {
        std::unique_lock lk(life_mu);
        stop_cv.wait(lk, [&] { return !stopping; });
        if (listen_fd != os::k_invalid_socket) {
            os::close_socket(listen_fd);
            listen_fd = os::k_invalid_socket;
        }
        bound_port = 0;
        listen_fd = os::listen_tcp(host, port, std::max(128, opts.max_connections), bound_port);
        return listen_fd != os::k_invalid_socket;
    }

    void update_conn_interest(Shard& shard, ConnState& c, bool want_write) {
        if (c.want_write == want_write) return;
        c.want_write = want_write;
        const os::NetEventMask mask = want_write
                                          ? (os::NetEventMask::readable | os::NetEventMask::writable)
                                          : os::NetEventMask::readable;
        (void)shard.inbox->reactor.modify(c.fd, c.id, mask);
    }

    void close_conn(Shard& shard, uint64_t conn_id) {
        const auto it = shard.conns.find(conn_id);
        if (it == shard.conns.end()) return;
        std::unique_ptr<ConnState> c = std::move(it->second);
        shard.conns.erase(it);
        shard.inbox->reactor.remove(c->fd);
        os::close_socket(c->fd);
        c->fd = os::k_invalid_socket;
        if (c->closed_flag) c->closed_flag->store(true, std::memory_order_release);
        total_conns.fetch_sub(1, std::memory_order_relaxed);
        shard.active_conns.store(static_cast<int>(shard.conns.size()), std::memory_order_relaxed);

        std::function<void()> disc = std::move(c->sse.on_disconnect);
        std::function<void()> extra_disc = std::move(c->disconnect_cb);
        c->sse.pump = nullptr;
        if (disc) {
            try {
                disc();
            } catch (...) {
            }
        }
        if (extra_disc) {
            try {
                extra_disc();
            } catch (...) {
            }
        }
    }

    void begin_write_response(Shard& shard, ConnState& c, const HttpResponse& res) {
        c.close_after_write = res.close_connection || !c.keep_alive;
        c.write_buf = format_http_response(res, c.keep_alive);
        c.write_offset = 0;
        c.phase = ConnState::Phase::writing_response;
        const auto now = SteadyClock::now();
        c.phase_started_at = now;
        c.last_write_at = now;
        flush_writes(shard, c);
    }

    void send_error_and_close(Shard& shard, ConnState& c, int status, std::string_view msg) {
        HttpResponse res;
        res.status = status;
        res.close_connection = true;
        res.body = std::string("{\"error\":{\"message\":\"") + std::string(msg) +
                   "\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":" +
                   std::to_string(status) + "}}";
        begin_write_response(shard, c, res);
    }

    bool flush_writes(Shard& shard, ConnState& c) {
        while (c.write_offset < c.write_buf.size()) {
            bool would_block = false;
            const std::span<const std::byte> rem(
                reinterpret_cast<const std::byte*>(c.write_buf.data() + c.write_offset),
                c.write_buf.size() - c.write_offset);
            const int64_t n = os::send_nonblock(c.fd, rem, would_block);
            if (n > 0) {
                c.write_offset += static_cast<std::size_t>(n);
                c.last_write_at = SteadyClock::now();
                continue;
            }
            if (would_block) {
                update_conn_interest(shard, c, true);
                return true;
            }
            close_conn(shard, c.id);
            return false;
        }
        c.write_buf.clear();
        if (c.write_buf.capacity() > std::max<std::size_t>(opts.write_ring_bytes * 2, 32768)) {
            c.write_buf.shrink_to_fit();
        }
        c.write_offset = 0;
        update_conn_interest(shard, c, false);

        if (c.phase == ConnState::Phase::writing_response) {
            if (c.close_after_write) {
                close_conn(shard, c.id);
                return false;
            }
            c.phase = ConnState::Phase::reading_headers;
            c.phase_started_at = SteadyClock::now();
            if (!c.read_buf.empty()) process_read_buffer(shard, c);
            return true;
        }
        if (c.phase == ConnState::Phase::streaming_sse && c.sse_end_framed) {
            close_conn(shard, c.id);
            return false;
        }
        return true;
    }

    void pump_sse(Shard& shard, ConnState& c) {
        if (c.phase != ConnState::Phase::streaming_sse) return;
        if (!c.sse_finished && c.sse.pump) {
            while (!c.sse_finished &&
                   (c.write_buf.size() - c.write_offset) < opts.write_ring_bytes) {
                std::string chunk;
                bool more = false;
                try {
                    more = c.sse.pump(chunk);
                } catch (const std::exception& e) {
                    log::error(std::string("sse pump error: ") + e.what());
                    more = false;
                } catch (...) {
                    more = false;
                }
                if (!chunk.empty()) append_chunked_bytes(c.write_buf, chunk);
                if (!more) {
                    c.sse_finished = true;
                    break;
                }
                if (chunk.empty()) break;
            }
        }
        if (c.sse_finished && !c.sse_end_framed) {
            c.write_buf.append("0\r\n\r\n");
            c.sse_end_framed = true;
        }
        (void)flush_writes(shard, c);
    }

    void dispatch_request(Shard& shard, ConnState& c, HttpRequest req) {
        c.keep_alive = req.keep_alive;
        if (c.read_buf.empty() && c.read_buf.capacity() > 8192) c.read_buf.shrink_to_fit();
        c.decoded_body.clear();
        c.decoded_body.shrink_to_fit();

        if (is_fast && is_fast(req)) {
            HttpResponse res;
            try {
                res = fast_handler(req);
            } catch (const std::exception& e) {
                res.status = 500;
                res.body = std::string("{\"error\":{\"message\":\"") + e.what() +
                           "\",\"type\":\"server_error\",\"param\":null,\"code\":500}}";
            }
            begin_write_response(shard, c, res);
            return;
        }

        c.phase = ConnState::Phase::waiting_dispatch;
        c.phase_started_at = SteadyClock::now();
        AsyncResponseHandle handle(shard.inbox, c.id, c.closed_flag);
        parse_pool->submit([this, req = std::move(req), handle = std::move(handle)]() mutable {
            if (handle.is_closed()) return;
            async_handler(std::move(req), std::move(handle));
        });
    }

    void process_read_buffer(Shard& shard, ConnState& c) {
        const uint64_t cid = c.id;
        for (;;) {
            if (!shard.conns.contains(cid)) return;
            if (c.phase == ConnState::Phase::reading_headers) {
                HttpHeadParseResult parsed =
                    parse_http_request_head(c.read_buf, opts.max_header_bytes, opts.max_body_bytes);
                if (parsed.status == HttpHeadParseResult::Status::incomplete) return;
                if (parsed.status == HttpHeadParseResult::Status::error) {
                    send_error_and_close(shard, c, parsed.http_error, parsed.error_message);
                    return;
                }
                c.read_buf.erase(0, parsed.body_offset);
                c.pending_req = std::move(parsed.request);
                c.chunked_body = parsed.chunked;
                c.expected_body_bytes = static_cast<std::size_t>(parsed.content_length);
                c.chunk_parse_pos = 0;
                c.decoded_body.clear();
                c.phase = ConnState::Phase::reading_body;
                c.phase_started_at = SteadyClock::now();
            }
            if (c.phase == ConnState::Phase::reading_body) {
                if (c.chunked_body) {
                    const ChunkDecodeStatus st = decode_chunked_incremental(c, opts.max_body_bytes);
                    if (st == ChunkDecodeStatus::need_more) return;
                    if (st == ChunkDecodeStatus::bad_request) {
                        send_error_and_close(shard, c, 400, "malformed chunked request body");
                        return;
                    }
                    if (st == ChunkDecodeStatus::too_large) {
                        send_error_and_close(shard, c, 413, "request payload exceeds maximum body size");
                        return;
                    }
                    HttpRequest req = std::move(c.pending_req);
                    req.body = std::move(c.decoded_body);
                    c.decoded_body.clear();
                    dispatch_request(shard, c, std::move(req));
                    return;
                }
                if (c.read_buf.size() < c.expected_body_bytes) return;
                HttpRequest req = std::move(c.pending_req);
                if (c.expected_body_bytes > 0) {
                    if (c.read_buf.size() == c.expected_body_bytes) {
                        req.body = std::move(c.read_buf);
                        c.read_buf.clear();
                    } else {
                        req.body.assign(c.read_buf.data(), c.expected_body_bytes);
                        c.read_buf.erase(0, c.expected_body_bytes);
                    }
                }
                dispatch_request(shard, c, std::move(req));
                return;
            }
            return;
        }
    }

    void handle_readable(Shard& shard, ConnState& c) {
        const uint64_t cid = c.id;
        std::array<std::byte, 8192> buf{};
        for (;;) {
            bool would_block = false;
            const int64_t n = os::recv_nonblock(c.fd, buf, would_block);
            if (n > 0) {
                if (c.phase == ConnState::Phase::reading_headers ||
                    c.phase == ConnState::Phase::reading_body) {
                    c.read_buf.append(reinterpret_cast<const char*>(buf.data()),
                                      static_cast<std::size_t>(n));
                    process_read_buffer(shard, c);
                    if (!shard.conns.contains(cid)) return;
                    if (c.phase != ConnState::Phase::reading_headers &&
                        c.phase != ConnState::Phase::reading_body) {
                        return;
                    }
                }
                continue;
            }
            if (n == 0) {
                close_conn(shard, cid);
                return;
            }
            if (would_block) return;
            close_conn(shard, cid);
            return;
        }
    }

    void adopt_connection(Shard& shard, os::SocketHandle fd) {
        const uint64_t cid = next_conn_id.fetch_add(1, std::memory_order_relaxed);
        auto c = std::make_unique<ConnState>();
        c->id = cid;
        c->fd = fd;
        c->phase = ConnState::Phase::reading_headers;
        const auto now = SteadyClock::now();
        c->phase_started_at = now;
        c->last_write_at = now;
        c->closed_flag = std::make_shared<std::atomic<bool>>(false);
        if (!shard.inbox->reactor.add(fd, cid, os::NetEventMask::readable)) {
            os::close_socket(fd);
            total_conns.fetch_sub(1, std::memory_order_relaxed);
            return;
        }
        shard.conns.emplace(cid, std::move(c));
        shard.active_conns.store(static_cast<int>(shard.conns.size()), std::memory_order_relaxed);
    }

    void accept_pending(Shard& shard0) {
        for (;;) {
            const os::SocketHandle fd = os::accept_nonblock(listen_fd);
            if (fd == os::k_invalid_socket) break;
            const int cur = total_conns.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (cur > max_connections_limit.load(std::memory_order_acquire)) {
                total_conns.fetch_sub(1, std::memory_order_acq_rel);
                static constexpr std::string_view k_503 =
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                    "Connection: close\r\nContent-Length: 82\r\n\r\n"
                    "{\"error\":{\"message\":\"max connections reached\",\"type\":\"server_busy\",\"code\":503}}";
                bool wb = false;
                (void)os::send_nonblock(
                    fd,
                    std::span<const std::byte>(reinterpret_cast<const std::byte*>(k_503.data()),
                                               k_503.size()),
                    wb);
                os::close_socket(fd);
                continue;
            }
            os::set_tcp_options(fd);
            if (shards.size() == 1) {
                adopt_connection(shard0, fd);
            } else {
                const std::size_t idx =
                    static_cast<std::size_t>(cur) % shards.size();
                if (idx == 0) {
                    adopt_connection(shard0, fd);
                } else {
                    AsyncResponseHandle::Inbox::Item item;
                    item.kind = AsyncResponseHandle::Inbox::Kind::adopt_conn;
                    item.new_fd = fd;
                    shards[idx]->inbox->push(std::move(item));
                }
            }
        }
    }

    void drain_inbox(Shard& shard) {
        std::deque<AsyncResponseHandle::Inbox::Item> items;
        {
            std::lock_guard lk(shard.inbox->mu);
            items.swap(shard.inbox->queue);
        }
        for (auto& item : items) {
            if (item.kind == AsyncResponseHandle::Inbox::Kind::adopt_conn) {
                adopt_connection(shard, item.new_fd);
                continue;
            }
            const auto it = shard.conns.find(item.conn_id);
            if (it == shard.conns.end()) {
                if (item.kind == AsyncResponseHandle::Inbox::Kind::start_sse &&
                    item.sse.on_disconnect) {
                    try {
                        item.sse.on_disconnect();
                    } catch (...) {
                    }
                } else if (item.kind == AsyncResponseHandle::Inbox::Kind::set_disconnect &&
                           item.disconnect_cb) {
                    try {
                        item.disconnect_cb();
                    } catch (...) {
                    }
                }
                continue;
            }
            ConnState& c = *it->second;
            if (item.kind == AsyncResponseHandle::Inbox::Kind::response) {
                c.disconnect_cb = nullptr;
                begin_write_response(shard, c, item.response);
            } else if (item.kind == AsyncResponseHandle::Inbox::Kind::start_sse) {
                c.disconnect_cb = nullptr;
                c.read_buf.clear();
                c.read_buf.shrink_to_fit();
                c.decoded_body.clear();
                c.decoded_body.shrink_to_fit();
                c.pending_req = HttpRequest{};
                c.sse = std::move(item.sse);
                c.sse_finished = false;
                c.sse_end_framed = false;
                c.phase = ConnState::Phase::streaming_sse;
                const auto now = SteadyClock::now();
                c.phase_started_at = now;
                c.last_write_at = now;
                c.write_buf = format_sse_head(c.sse.headers);
                c.write_offset = 0;
                pump_sse(shard, c);
            } else if (item.kind == AsyncResponseHandle::Inbox::Kind::wake_sse) {
                pump_sse(shard, c);
            } else if (item.kind == AsyncResponseHandle::Inbox::Kind::set_disconnect) {
                c.disconnect_cb = std::move(item.disconnect_cb);
            }
        }
    }

    void sweep_timers(Shard& shard) {
        const auto now = SteadyClock::now();
        std::vector<uint64_t> to_close;
        std::vector<uint64_t> to_timeout_408;
        std::vector<uint64_t> to_heartbeat;
        std::size_t mem_total = 0;
        for (auto& [cid, ptr] : shard.conns) {
            ConnState& c = *ptr;
            mem_total += conn_memory_bytes(c);
            const auto phase_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - c.phase_started_at)
                    .count();
            const auto write_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - c.last_write_at)
                    .count();
            if (c.phase == ConnState::Phase::reading_headers) {
                const int limit = c.read_buf.empty() ? opts.keep_alive_timeout_ms : opts.read_timeout_ms;
                if (limit > 0 && phase_ms >= limit) {
                    if (!c.read_buf.empty()) to_timeout_408.push_back(cid);
                    else to_close.push_back(cid);
                }
            } else if (c.phase == ConnState::Phase::reading_body) {
                if (opts.read_timeout_ms > 0 && phase_ms >= opts.read_timeout_ms) {
                    to_timeout_408.push_back(cid);
                }
            } else if (c.phase == ConnState::Phase::writing_response) {
                if (opts.write_stall_timeout_ms > 0 && write_ms >= opts.write_stall_timeout_ms) {
                    to_close.push_back(cid);
                }
            } else if (c.phase == ConnState::Phase::streaming_sse) {
                if (c.write_offset < c.write_buf.size()) {
                    if (opts.write_stall_timeout_ms > 0 && write_ms >= opts.write_stall_timeout_ms) {
                        to_close.push_back(cid);
                    }
                } else if (!c.sse_finished && opts.heartbeat_interval_ms > 0 &&
                           write_ms >= opts.heartbeat_interval_ms) {
                    to_heartbeat.push_back(cid);
                }
            }
        }
        for (uint64_t cid : to_heartbeat) {
            const auto it = shard.conns.find(cid);
            if (it == shard.conns.end()) continue;
            ConnState& c = *it->second;
            append_chunked_bytes(c.write_buf, k_heartbeat_comment);
            c.last_write_at = now;
            (void)flush_writes(shard, c);
        }
        for (uint64_t cid : to_timeout_408) {
            const auto it = shard.conns.find(cid);
            if (it == shard.conns.end()) continue;
            send_error_and_close(shard, *it->second, 408, "request timeout");
        }
        for (uint64_t cid : to_close) close_conn(shard, cid);
        shard.active_conns.store(static_cast<int>(shard.conns.size()), std::memory_order_relaxed);
        shard.conn_bytes.store(mem_total, std::memory_order_relaxed);
    }

    void shard_loop(std::size_t shard_idx) {
        Shard& shard = *shards[shard_idx];
        std::array<os::NetEvent, 128> events{};
        auto last_sweep = SteadyClock::now();
        try {
            while (!stop_requested.load(std::memory_order_acquire)) {
                const int n = shard.inbox->reactor.wait(events, 25);
                if (stop_requested.load(std::memory_order_acquire)) break;
                for (int i = 0; i < n; ++i) {
                    const os::NetEvent& ev = events[static_cast<std::size_t>(i)];
                    if (shard_idx == 0 && ev.tag == k_listen_tag) {
                        accept_pending(shard);
                        continue;
                    }
                    const auto it = shard.conns.find(ev.tag);
                    if (it == shard.conns.end()) continue;
                    ConnState& c = *it->second;
                    if (os::has_mask(ev.mask, os::NetEventMask::error) ||
                        os::has_mask(ev.mask, os::NetEventMask::hangup)) {
                        if (os::has_mask(ev.mask, os::NetEventMask::readable) &&
                            (c.phase == ConnState::Phase::reading_headers ||
                             c.phase == ConnState::Phase::reading_body)) {
                            handle_readable(shard, c);
                            if (!shard.conns.contains(ev.tag)) continue;
                        }
                        if (c.phase == ConnState::Phase::streaming_sse ||
                            c.phase == ConnState::Phase::waiting_dispatch ||
                            os::has_mask(ev.mask, os::NetEventMask::error)) {
                            close_conn(shard, ev.tag);
                            continue;
                        }
                    }
                    if (os::has_mask(ev.mask, os::NetEventMask::readable)) {
                        handle_readable(shard, c);
                        if (!shard.conns.contains(ev.tag)) continue;
                    }
                    if (os::has_mask(ev.mask, os::NetEventMask::writable)) {
                        if (!flush_writes(shard, c)) continue;
                        if (c.phase == ConnState::Phase::streaming_sse && !c.sse_finished) {
                            pump_sse(shard, c);
                        }
                    }
                }
                drain_inbox(shard);
                const auto now = SteadyClock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sweep).count() >=
                    25) {
                    last_sweep = now;
                    sweep_timers(shard);
                }
            }
        } catch (const std::exception& e) {
            log::error(std::string("async_server reactor error: ") + e.what());
        } catch (...) {
            log::error("async_server reactor error: unknown exception");
        }

        std::vector<uint64_t> remaining;
        remaining.reserve(shard.conns.size());
        for (const auto& [cid, _] : shard.conns) remaining.push_back(cid);
        for (uint64_t cid : remaining) close_conn(shard, cid);
        drain_inbox(shard);
        shard.active_conns.store(0, std::memory_order_relaxed);
        shard.conn_bytes.store(0, std::memory_order_relaxed);
    }

    void start() {
        std::unique_lock lk(life_mu);
        stop_cv.wait(lk, [&] { return !stopping; });
        if (running.load(std::memory_order_acquire)) return;
        if (listen_fd == os::k_invalid_socket) {
            throw std::logic_error("AsyncServer::start: bind() must succeed before start()");
        }
        stop_requested.store(false, std::memory_order_release);
        parse_pool = std::make_unique<ParsePool>(opts.parse_threads);
        shards.clear();
        shards.reserve(static_cast<std::size_t>(opts.reactor_shards));
        for (int i = 0; i < opts.reactor_shards; ++i) {
            shards.push_back(std::make_unique<Shard>());
        }
        if (!shards[0]->inbox->reactor.add(listen_fd, k_listen_tag, os::NetEventMask::readable)) {
            throw std::runtime_error("AsyncServer::start: failed to register listen socket");
        }
        running.store(true, std::memory_order_release);
        for (std::size_t i = 0; i < shards.size(); ++i) {
            shards[i]->thread = std::thread([this, i] { shard_loop(i); });
        }
    }

    void stop() noexcept {
        std::unique_ptr<ParsePool> pool;
        std::vector<std::unique_ptr<Shard>> local_shards;
        std::array<std::thread, k_max_reactor_shards> join_threads{};
        std::size_t join_count = 0;
        os::SocketHandle lfd = os::k_invalid_socket;
        {
            std::unique_lock lk(life_mu);
            if (stopping) {
                stop_cv.wait(lk, [&] { return !stopping; });
                return;
            }
            stopping = true;
            stop_requested.store(true, std::memory_order_release);
            running.store(false, std::memory_order_release);
            for (auto& s : shards) {
                if (s && s->inbox) s->inbox->reactor.wake();
                if (s && s->thread.joinable() && join_count < join_threads.size()) {
                    join_threads[join_count++] = std::move(s->thread);
                }
            }
        }
        for (std::size_t i = 0; i < join_count; ++i) join_threads[i].join();
        {
            std::lock_guard lk(life_mu);
            local_shards = std::move(shards);
            pool = std::move(parse_pool);
            lfd = std::exchange(listen_fd, os::k_invalid_socket);
        }
        if (pool) pool->stop();
        if (lfd != os::k_invalid_socket) os::close_socket(lfd);
        total_conns.store(0, std::memory_order_relaxed);
        pool.reset();
        local_shards.clear();
        {
            std::lock_guard lk(life_mu);
            stopping = false;
            stop_cv.notify_all();
        }
    }

    ServerStats stats() const noexcept {
        std::lock_guard lk(life_mu);
        ServerStats st{};
        st.active_connections = total_conns.load(std::memory_order_relaxed);
        int workers = 0;
        std::size_t bytes = 0;
        for (const auto& s : shards) {
            if (!s) continue;
            ++workers;
            bytes += s->conn_bytes.load(std::memory_order_relaxed);
        }
        if (parse_pool) workers += parse_pool->thread_count();
        st.worker_thread_count = workers;
        st.conn_bytes_allocated = bytes;
        return st;
    }

    void wait_until_stopped() {
        std::unique_lock lk(life_mu);
        stop_cv.wait(lk, [&] { return !running.load(std::memory_order_acquire) && !stopping; });
    }
};

AsyncServer::AsyncServer(AsyncServerOptions options, FastRoutePredicate is_fast,
                         FastRequestHandler fast_handler, AsyncRequestHandler async_handler)
    : impl_(std::make_unique<Impl>(options, std::move(is_fast), std::move(fast_handler),
                                   std::move(async_handler))) {}

AsyncServer::~AsyncServer() noexcept = default;

bool AsyncServer::bind(std::string_view host, int port) { return impl_->bind(host, port); }

int AsyncServer::port() const noexcept { return impl_->bound_port; }

bool AsyncServer::is_running() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

void AsyncServer::start() { impl_->start(); }

void AsyncServer::run() {
    start();
    impl_->wait_until_stopped();
}

void AsyncServer::stop() noexcept { impl_->stop(); }

void AsyncServer::set_max_connections(int max_connections) noexcept {
    impl_->max_connections_limit.store(std::max(1, max_connections), std::memory_order_release);
}

int AsyncServer::max_connections() const noexcept {
    return impl_->max_connections_limit.load(std::memory_order_acquire);
}

ServerStats AsyncServer::stats() const noexcept { return impl_->stats(); }

}  // namespace seppia::serve
