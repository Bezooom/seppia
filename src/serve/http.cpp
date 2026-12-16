#include "serve/http.h"

#include "core/log.h"
#include "core/parse.h"
#include "serve/async_server.h"
#include "serve/auth.h"
#include "serve/protocol.h"
#include "serve/web_ui.h"

#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

bool is_admin_only_path(std::string_view path) noexcept {
    return path == "/" || path == "/index.html" || path == "/v1/stats" || path == "/v1/logs" ||
           path == "/metrics" || path == "/sleep" || path == "/wake" ||
           path == "/v1/models/load" || path == "/v1/models/unload" || path == "/v1/cache/clear";
}

bool is_public_only_path(std::string_view path) noexcept {
    return path == "/livez" || path == "/readyz" || path == "/ready" || path == "/health" ||
           path == "/v1/models" ||
           (path.starts_with("/v1/models/") && path != "/v1/models/load" &&
            path != "/v1/models/unload") ||
           path == "/v1/chat/completions" || path == "/v1/completions" ||
           path == "/v1/messages" || path == "/v1/messages/count_tokens" ||
           path == "/v1/responses";
}

ApiProtocol protocol_for_path(std::string_view path) noexcept {
    if (path == "/v1/messages" || path == "/v1/messages/count_tokens") {
        return ApiProtocol::anthropic_messages;
    }
    if (path == "/v1/responses") return ApiProtocol::openai_responses;
    if (path == "/v1/completions") return ApiProtocol::legacy_completions;
    return ApiProtocol::chat_completions;
}

bool hosts_collide(std::string_view a, std::string_view b) noexcept {
    const std::string la = parse::ascii_lower(parse::trim_ascii(a));
    const std::string lb = parse::ascii_lower(parse::trim_ascii(b));
    return la == lb || la == "0.0.0.0" || lb == "0.0.0.0" || la == "::" || lb == "::";
}

std::string parse_optional_model_arg(std::string_view body) {
    if (parse::trim_ascii(body).empty()) return {};
    const Json j = Json::parse(body);
    if (!j.is_object()) throw BadRequest("request body must be a JSON object");
    if (const Json* m = find_non_null(j, "model")) {
        if (!m->is_string()) throw BadRequest("'model' must be a string", "model");
        return m->get<std::string>();
    }
    return {};
}

}  // namespace

struct Server::Impl {
    ModelRouter& router;
    Metrics metrics;
    const std::string api_key;
    const std::string cors_origin;
    const std::string admin_host;
    const int configured_admin_port;
    const bool has_admin_listener;
    const AsyncServerOptions http_opts;
    ChatService chat;
    std::atomic<ServerPhase> phase;
    std::unique_ptr<AsyncServer> public_server;
    std::unique_ptr<AsyncServer> admin_server;
    std::string bound_public_host;
    std::mutex stop_mu;

    Impl(ModelRouter& router_in, ServerOptions options)
        : router(router_in),
          api_key(options.api_key),
          cors_origin(options.cors_origin),
          admin_host(options.admin_host.empty() ? std::string("127.0.0.1") : options.admin_host),
          configured_admin_port(options.admin_port),
          has_admin_listener(options.admin_port > 0 || options.separate_admin_listener),
          http_opts(options.http),
          chat(router, metrics, options),
          phase(options.initially_ready ? ServerPhase::ready : ServerPhase::loading) {
        if (cors_origin.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
            throw std::invalid_argument("cors_origin must not contain CR, LF, or NUL");
        }
        if (configured_admin_port < 0 || configured_admin_port > 65535) {
            throw std::invalid_argument("admin_port must be in [0, 65535]");
        }

        auto make_server = [&](bool is_admin_listener) {
            return std::make_unique<AsyncServer>(
                http_opts,
                [this, is_admin_listener](const HttpRequest& req) {
                    return is_fast_route(req, is_admin_listener);
                },
                [this, is_admin_listener](const HttpRequest& req) {
                    return handle_fast(req, is_admin_listener);
                },
                [this, is_admin_listener](HttpRequest req, AsyncResponseHandle handle) {
                    handle_async(std::move(req), std::move(handle), is_admin_listener);
                });
        };

        public_server = make_server(false);
        if (has_admin_listener) admin_server = make_server(true);
    }

    ~Impl() noexcept { begin_drain(0.0); }

    bool route_allowed(std::string_view path, bool is_admin_listener) const noexcept {
        if (!has_admin_listener) return true;
        if (is_admin_listener) return is_admin_only_path(path);
        return is_public_only_path(path);
    }

    bool is_fast_route(const HttpRequest& req, bool is_admin_listener) const noexcept {
        if (req.method == "OPTIONS") return true;
        if (req.method != "GET") return false;
        if (!route_allowed(req.path, is_admin_listener)) return true;
        return req.path == "/livez" || req.path == "/readyz" || req.path == "/ready" ||
               req.path == "/health" || req.path == "/metrics" || req.path == "/v1/models" ||
               req.path.starts_with("/v1/models/") || req.path == "/" ||
               req.path == "/index.html" || req.path == "/v1/stats" || req.path == "/v1/logs";
    }

    std::vector<std::pair<std::string, std::string>> base_headers(const std::string& req_id) const {
        std::vector<std::pair<std::string, std::string>> hdrs;
        hdrs.emplace_back("X-Request-Id", req_id);
        if (!cors_origin.empty()) hdrs.emplace_back("Access-Control-Allow-Origin", cors_origin);
        return hdrs;
    }

    bool prepare_request(const HttpRequest& req, std::string& req_id,
                         std::vector<std::pair<std::string, std::string>>& hdrs,
                         HttpResponse& reject_out, std::string& presented_key_out) {
        bool invalid_crlf = false;
        req_id = resolve_request_id(req.header("X-Request-Id"), invalid_crlf);
        if (invalid_crlf) {
            metrics.record_rejection(400, RejectReason::bad_request);
            hdrs.clear();
            if (!cors_origin.empty()) hdrs.emplace_back("Access-Control-Allow-Origin", cors_origin);
            reject_out = make_json_response(
                400, protocol_error_body(protocol_for_path(req.path), 400,
                                         "invalid X-Request-Id header", "X-Request-Id"),
                hdrs);
            return false;
        }
        hdrs = base_headers(req_id);
        presented_key_out =
            std::string(presented_key(req.header("x-api-key"), req.header("Authorization")));
        if (req.method == "OPTIONS") return true;
        if (!api_key.empty() && route_needs_key(req.path)) {
            if (!keys_match(presented_key_out, api_key)) {
                metrics.record_rejection(401, RejectReason::unauthorized);
                hdrs.emplace_back("WWW-Authenticate", "Bearer");
                reject_out = make_json_response(
                    401,
                    protocol_error_body(protocol_for_path(req.path), 401,
                                        "missing or invalid API key"),
                    hdrs);
                return false;
            }
        }
        return true;
    }

    HttpResponse handle_options(std::vector<std::pair<std::string, std::string>> hdrs) const {
        HttpResponse res;
        res.headers = std::move(hdrs);
        if (cors_origin.empty()) {
            res.status = 405;
            res.body = dump(error_body(405, "CORS preflight disabled"));
            return res;
        }
        res.status = 204;
        res.set_header("Access-Control-Allow-Origin", cors_origin);
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers",
                       "Authorization, Content-Type, X-API-Key, X-Request-Id, "
                       "X-Seppia-Cache-Namespace, anthropic-version");
        res.set_header("Access-Control-Max-Age", "86400");
        return res;
    }

    HttpResponse handle_fast(const HttpRequest& req, bool is_admin_listener) {
        const std::string_view p = req.path;
        if (req.method != "OPTIONS" && !route_allowed(p, is_admin_listener)) {
            metrics.record_rejection(404, RejectReason::not_found);
            return make_json_response(404, error_body(404, "no route for GET " + req.path), {});
        }
        std::string req_id;
        std::string presented;
        std::vector<std::pair<std::string, std::string>> hdrs;
        HttpResponse reject;
        if (!prepare_request(req, req_id, hdrs, reject, presented)) return reject;
        if (req.method == "OPTIONS") return handle_options(std::move(hdrs));

        const ServerPhase cur_phase = phase.load(std::memory_order_acquire);
        const bool is_draining = (cur_phase == ServerPhase::draining || cur_phase == ServerPhase::stopped);
        const int ready_models = router.ready_count();
        const bool is_ready = (cur_phase == ServerPhase::ready && ready_models > 0);

        if (p == "/livez") {
            return make_json_response(200, Json{{"status", "ok"}, {"alive", true}}, std::move(hdrs));
        }
        if (p == "/ready" || p == "/readyz") {
            if (!is_ready) hdrs.emplace_back("Retry-After", "2");
            const char* st = is_ready ? "ok" : (is_draining ? "draining" : "loading");
            return make_json_response(
                is_ready ? 200 : 503,
                Json{{"status", st}, {"ready", is_ready}, {"models_ready", ready_models}},
                std::move(hdrs));
        }
        if (p == "/health") {
            return make_json_response(200, chat.health_json(is_ready, is_draining), std::move(hdrs));
        }
        if (p == "/metrics") {
            HttpResponse res;
            res.status = 200;
            res.content_type = "text/plain; version=0.0.4; charset=utf-8";
            res.headers = std::move(hdrs);
            res.body = metrics.render_prometheus(&router);
            return res;
        }
        if (p == "/" || p == "/index.html") {
            HttpResponse res;
            res.status = 200;
            res.content_type = "text/html; charset=utf-8";
            res.headers = std::move(hdrs);
            res.set_header("Cache-Control", "no-cache");
            res.body.assign(k_web_ui_html.data(), k_web_ui_html.size());
            return res;
        }
        if (p == "/v1/models") {
            return make_json_response(200, chat.models_list_json(), std::move(hdrs));
        }
        if (p.starts_with("/v1/models/")) {
            const std::string_view mid = p.substr(11);
            if (auto card = chat.model_card_by_id(mid)) {
                return make_json_response(200, *card, std::move(hdrs));
            }
            metrics.record_rejection(404, RejectReason::unknown_model);
            return make_json_response(
                404, error_body(404, "model not found: " + std::string(mid), "model"),
                std::move(hdrs));
        }
        if (p == "/v1/stats") {
            return make_json_response(200, chat.live_stats_json(), std::move(hdrs));
        }
        if (p == "/v1/logs") {
            Json arr = Json::array();
            if (!chat.is_zdr()) {
                for (const log::Entry& e : log::recent(200)) {
                    arr.push_back(Json{
                        {"seq", e.seq},
                        {"time", e.time},
                        {"level", e.level},
                        {"msg", e.message},
                    });
                }
            }
            return make_json_response(200, Json{{"logs", std::move(arr)}}, std::move(hdrs));
        }
        metrics.record_rejection(404, RejectReason::not_found);
        return make_json_response(404, error_body(404, "no route for GET " + req.path),
                                  std::move(hdrs));
    }

    void handle_admin_post(const HttpRequest& req, AsyncResponseHandle handle,
                           std::vector<std::pair<std::string, std::string>> hdrs) {
        try {
            std::string target = parse_optional_model_arg(req.body);
            if (target.empty() && req.path != "/v1/cache/clear") {
                target = router.default_model_id();
            }
            RouterResult r{};
            if (req.path == "/sleep") r = router.sleep(target);
            else if (req.path == "/wake" || req.path == "/v1/models/load") r = router.load(target);
            else if (req.path == "/v1/models/unload") r = router.unload(target);
            else if (req.path == "/v1/cache/clear") r = router.clear_caches(target);
            if (!r.ok()) {
                const int code = (r.error == RouterError::unknown_model) ? 404
                                 : (r.error == RouterError::unsupported) ? 400
                                 : (r.error == RouterError::busy)        ? 503
                                                                         : 500;
                handle.send(make_json_response(code, error_body(code, r.detail), std::move(hdrs)));
                return;
            }
            handle.send(make_json_response(
                200, Json{{"status", "ok"}, {"model", target.empty() ? "all" : target}},
                std::move(hdrs)));
        } catch (const BadRequest& e) {
            handle.send(make_json_response(e.status, error_body(e.status, e.what(), e.param),
                                           std::move(hdrs)));
        } catch (const std::exception& e) {
            handle.send(make_json_response(400, error_body(400, e.what()), std::move(hdrs)));
        }
    }

    void handle_async(HttpRequest req, AsyncResponseHandle handle, bool is_admin_listener) {
        const std::string_view p = req.path;
        if (!route_allowed(p, is_admin_listener)) {
            metrics.record_rejection(404, RejectReason::not_found);
            handle.send(make_json_response(
                404, error_body(404, "no route for " + req.method + " " + req.path), {}));
            return;
        }
        std::string req_id;
        std::string presented;
        std::vector<std::pair<std::string, std::string>> hdrs;
        HttpResponse reject;
        if (!prepare_request(req, req_id, hdrs, reject, presented)) {
            handle.send(std::move(reject));
            return;
        }
        if (req.method != "POST") {
            metrics.record_rejection(404, RejectReason::not_found);
            handle.send(make_json_response(
                404, error_body(404, "no route for " + req.method + " " + req.path),
                std::move(hdrs)));
            return;
        }

        if (p == "/sleep" || p == "/wake" || p == "/v1/models/load" ||
            p == "/v1/models/unload" || p == "/v1/cache/clear") {
            handle_admin_post(req, std::move(handle), std::move(hdrs));
            return;
        }

        const ServerPhase cur_phase = phase.load(std::memory_order_acquire);
        if (cur_phase == ServerPhase::draining || cur_phase == ServerPhase::stopped) {
            metrics.record_rejection(503, RejectReason::draining);
            hdrs.emplace_back("Retry-After", "2");
            handle.send(make_json_response(
                503,
                protocol_error_body(protocol_for_path(p), 503, "server is draining"),
                std::move(hdrs)));
            return;
        }
        if (cur_phase == ServerPhase::loading) {
            metrics.record_rejection(503, RejectReason::server_busy);
            hdrs.emplace_back("Retry-After", "2");
            handle.send(make_json_response(
                503,
                protocol_error_body(protocol_for_path(p), 503, "server is loading models"),
                std::move(hdrs)));
            return;
        }

        if (p == "/v1/chat/completions") {
            chat.handle_protocol(std::move(req), std::move(handle), ApiProtocol::chat_completions,
                                 std::move(req_id), std::move(hdrs), presented);
        } else if (p == "/v1/completions") {
            chat.handle_protocol(std::move(req), std::move(handle), ApiProtocol::legacy_completions,
                                 std::move(req_id), std::move(hdrs), presented);
        } else if (p == "/v1/messages") {
            chat.handle_protocol(std::move(req), std::move(handle), ApiProtocol::anthropic_messages,
                                 std::move(req_id), std::move(hdrs), presented);
        } else if (p == "/v1/messages/count_tokens") {
            chat.handle_count_tokens(std::move(req), std::move(handle), std::move(hdrs));
        } else if (p == "/v1/responses") {
            chat.handle_protocol(std::move(req), std::move(handle), ApiProtocol::openai_responses,
                                 std::move(req_id), std::move(hdrs), presented);
        } else {
            metrics.record_rejection(404, RejectReason::not_found);
            handle.send(make_json_response(404, error_body(404, "no route for POST " + req.path),
                                           std::move(hdrs)));
        }
    }

    bool bind(const std::string& host, int port) {
        if (configured_admin_port > 0 && port > 0 && configured_admin_port == port &&
            hosts_collide(host, admin_host)) {
            throw std::invalid_argument("--admin-port must not collide with --port on the same host");
        }
        bound_public_host = host;
        if (!public_server->bind(host, port)) return false;
        if (admin_server) {
            if (!admin_server->bind(admin_host, configured_admin_port)) {
                public_server->stop();
                return false;
            }
        }
        return true;
    }

    void begin_drain(double timeout_s) noexcept {
        std::lock_guard lk(stop_mu);
        if (phase.load(std::memory_order_acquire) == ServerPhase::stopped) return;
        phase.store(ServerPhase::draining, std::memory_order_release);
        router.begin_drain();
        if (timeout_s > 0.0) chat.wait_drained(timeout_s);
        chat.close();
        if (admin_server) admin_server->stop();
        if (public_server) public_server->stop();
        router.close();
        phase.store(ServerPhase::stopped, std::memory_order_release);
    }
};

Server::Server(ModelRouter& router, ServerOptions options)
    : impl_(std::make_unique<Impl>(router, std::move(options))) {}

Server::~Server() noexcept = default;

bool Server::bind(const std::string& host, int port) { return impl_->bind(host, port); }

int Server::port() const noexcept { return impl_->public_server ? impl_->public_server->port() : 0; }

int Server::admin_port() const noexcept {
    return impl_->admin_server ? impl_->admin_server->port() : 0;
}

bool Server::listen() {
    if (impl_->admin_server) impl_->admin_server->start();
    impl_->public_server->run();
    return true;
}

void Server::start() {
    if (impl_->admin_server) impl_->admin_server->start();
    impl_->public_server->start();
}

void Server::set_ready(bool ready) noexcept {
    const ServerPhase cur = impl_->phase.load(std::memory_order_acquire);
    if (cur == ServerPhase::draining || cur == ServerPhase::stopped) return;
    impl_->phase.store(ready ? ServerPhase::ready : ServerPhase::loading,
                       std::memory_order_release);
}

void Server::begin_drain(double timeout_s) noexcept { impl_->begin_drain(timeout_s); }

void Server::stop() noexcept { impl_->begin_drain(0.0); }

ServerPhase Server::phase() const noexcept {
    return impl_->phase.load(std::memory_order_acquire);
}

ServerStats Server::stats() const noexcept {
    return impl_->public_server ? impl_->public_server->stats() : ServerStats{};
}

Metrics& Server::metrics() noexcept { return impl_->metrics; }

const std::string& Server::model_id() const noexcept { return impl_->chat.model_id(); }

int Server::max_model_len() const noexcept { return impl_->chat.max_model_len(); }

}  // namespace seppia::serve
