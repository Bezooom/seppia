#include "serve/http.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "serve/admin_ui.h"
#include "serve/async_server.h"
#include "serve/auth.h"
#include "serve/i18n.h"
#include "serve/protocol.h"
#include "serve/telemetry.h"
#include "serve/trace.h"
#include "serve/web_ui.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

bool is_mode_b_admin_path(std::string_view path) noexcept {
    return path == "/admin" || path == "/hud" || path == "/v1/stats" ||
           path == "/v1/stats/history" || path == "/v1/logs" || path == "/v1/models" ||
           path == "/metrics" || path == "/admin/events" || path == "/admin/requests" ||
           (path.starts_with("/admin/requests/") && path.ends_with("/cancel")) ||
           path == "/admin/drain" || path == "/admin/resume" || path == "/admin/cache/flush" ||
           path == "/admin/cache/park" ||
           path == "/admin/models/load" || path == "/admin/models/unload" ||
           path == "/admin/models/sleep" || path == "/admin/models/wake" ||
           path == "/admin/lora/load" || path == "/admin/lora/unload" || path == "/admin/limits";
}

bool is_mode_b_public_path(std::string_view path) noexcept {
    return path == "/livez" || path == "/readyz" || path == "/ready" || path == "/health" ||
           path == "/" || path == "/index.html" || path == "/v1/stats" || path == "/v1/models" ||
           (path.starts_with("/v1/models/") && path != "/v1/models/load" &&
            path != "/v1/models/unload") ||
           path == "/v1/chat/completions" || path == "/v1/completions" ||
           path == "/v1/messages" || path == "/v1/messages/count_tokens" ||
           path == "/v1/responses";
}

bool is_mode_a_public_path(std::string_view path) noexcept {
    return is_mode_b_public_path(path) || path == "/hud" || path == "/v1/stats/history" ||
           path == "/v1/logs" || path == "/metrics";
}

bool admin_path_needs_key(std::string_view path) noexcept {
    return path != "/admin" && path != "/hud";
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

int parse_sse_limit(std::string_view query) noexcept {
    const std::string_view raw = extract_query_param(query, "n");
    if (raw.empty()) return 0;
    int val = 0;
    const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), val, 10);
    if (ec != std::errc{} || ptr != raw.data() + raw.size() || val <= 0) return 0;
    return std::min(val, 10000);
}

std::filesystem::path canonicalize_lora_dir(const std::filesystem::path& p) {
    if (p.empty()) return {};
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::canonical(p, ec);
    if (ec || !std::filesystem::is_directory(canon, ec)) {
        throw std::invalid_argument("--lora-dir does not exist or is not a directory");
    }
    return canon;
}

HistorySample collect_history_sample(const ModelRouter& router) {
    HistorySample hs{};
    hs.ts_utc = os::utc_time_iso8601_ms();
    hs.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
                   .count();
    const std::vector<ModelSnapshot> snaps = router.list();
    std::vector<int> devs;
    for (const ModelSnapshot& s : snaps) {
        if (s.state == ModelState::ready) {
            hs.running += s.queue.running;
            hs.waiting += s.queue.waiting;
        }
        for (int d : s.device_indices) {
            if (std::find(devs.begin(), devs.end(), d) == devs.end()) devs.push_back(d);
        }
        if (s.state == ModelState::ready && s.live.has_value()) {
            const LiveStats& l = *s.live;
            hs.kv_used_tokens = l.used_ctx_tokens;
            hs.kv_max_tokens = l.max_ctx_tokens;
            hs.batch_size = std::max(hs.batch_size, l.batch_size_current);
            if (l.max_ctx_tokens > 0) {
                hs.kv_l1_ratio = std::clamp(static_cast<double>(l.used_ctx_tokens) /
                                                static_cast<double>(l.max_ctx_tokens),
                                            0.0, 1.0);
            }
            if (l.parking.host.has_value() && l.parking.host->budget_bytes > 0) {
                hs.kv_l2_ratio = std::clamp(static_cast<double>(l.parking.host->used_bytes) /
                                                static_cast<double>(l.parking.host->budget_bytes),
                                            0.0, 1.0);
            }
            if (l.parking.disk.has_value() && l.parking.disk->budget_bytes > 0) {
                hs.kv_l3_ratio = std::clamp(static_cast<double>(l.parking.disk->used_bytes) /
                                                static_cast<double>(l.parking.disk->budget_bytes),
                                            0.0, 1.0);
            }
            const GenerateStats& lr = l.last_request;
            if (lr.decode_s > 0.0 && lr.generated_tokens > 1) {
                hs.decode_tok_s = static_cast<double>(lr.generated_tokens - 1) / lr.decode_s;
            }
            const int pref = std::max(0, lr.prompt_tokens - lr.reused_tokens);
            if (lr.prefill_s > 0.0 && pref > 0) {
                hs.prefill_tok_s = static_cast<double>(pref) / lr.prefill_s;
            }
            if (lr.spec_rounds > 0) {
                hs.spec_accept_rate = static_cast<double>(lr.spec_accepted_tokens) /
                                      static_cast<double>(lr.spec_rounds);
            }
        }
    }
    std::sort(devs.begin(), devs.end());
    const telemetry::Snapshot sys_snap = telemetry::sample(devs.empty() ? 0 : devs[0]);
    hs.ram_used_bytes = sys_snap.system.ram_used_bytes;
    hs.ram_total_bytes = sys_snap.system.ram_total_bytes;
    hs.cpu_pct = sys_snap.system.cpu_pct;

    if (devs.empty()) devs.push_back(0);
    for (int d : devs) {
        const telemetry::GpuMetrics gm = (d == devs[0]) ? sys_snap.gpu : telemetry::sample_gpu(d);
        hs.gpus.push_back(GpuHistorySample{
            .device_index = d,
            .vram_used_bytes = gm.vram_used_bytes,
            .vram_total_bytes = gm.vram_total_bytes,
            .util_pct = gm.util_pct,
            .mem_util_pct = gm.mem_util_pct,
            .temp_c = gm.temp_c,
            .power_w = gm.power_w,
            .throttle_mask = gm.throttle_reasons_mask,
        });
    }
    return hs;
}

}  // namespace

struct Server::Impl {
    ModelRouter& router;
    Metrics metrics;
    std::shared_ptr<StatsHistory> stats_history;
    RateLimiter rate_limiter;
    const std::string api_key;
    const std::string admin_api_key;
    const std::string cors_origin;
    const std::string admin_host;
    const std::string default_lang;
    const int configured_admin_port;
    const bool has_admin_listener;
    const bool zdr;
    const int stats_interval_ms;
    const AsyncServerOptions http_opts;
    std::atomic<ServerPhase> phase;
    std::mutex drain_mu;
    std::condition_variable drain_cv;
    uint64_t drain_epoch = 0;
    ChatService chat;
    std::unique_ptr<Admin> admin;
    std::unique_ptr<AsyncServer> public_server;
    std::unique_ptr<AsyncServer> admin_server;
    std::string bound_public_host;
    std::mutex stop_mu;

    Impl(ModelRouter& router_in, ServerOptions options)
        : router(router_in),
          stats_history(std::make_shared<StatsHistory>(options.stats_history_capacity,
                                                       options.stats_history_interval_ms)),
          rate_limiter(options.rpm_limit, options.tpm_limit),
          api_key(options.api_key),
          admin_api_key(options.admin_api_key),
          cors_origin(options.cors_origin),
          admin_host(options.admin_host.empty() ? std::string("127.0.0.1") : options.admin_host),
          default_lang(options.default_lang.empty() ? std::string("en") : options.default_lang),
          configured_admin_port(options.admin_port),
          has_admin_listener(options.admin_port > 0 || options.separate_admin_listener),
          zdr(options.zdr),
          stats_interval_ms(options.stats_history_interval_ms),
          http_opts(options.http),
          phase(options.initially_ready ? ServerPhase::ready : ServerPhase::loading),
          chat(router, metrics, options, stats_history.get(), &rate_limiter,
               [this] { notify_drain_waiters(); }) {
        if (cors_origin.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
            throw std::invalid_argument("cors_origin must not contain CR, LF, or NUL");
        }
        if (configured_admin_port < 0 || configured_admin_port > 65535) {
            throw std::invalid_argument("admin_port must be in [0, 65535]");
        }
        const std::filesystem::path canon_lora = canonicalize_lora_dir(options.lora_dir);

        AdminDeps adeps{};
        adeps.router = &router;
        adeps.metrics = &metrics;
        adeps.rate_limiter = &rate_limiter;
        adeps.get_phase = [this] { return phase.load(std::memory_order_acquire); };
        adeps.enter_drain = [this] { return enter_drain(); };
        adeps.resume_from_drain = [this] { return resume_from_drain(); };
        adeps.wait_drain = [this](uint64_t ep, double t) { return wait_drain(ep, t); };
        adeps.in_flight_count = [this] { return chat.active_requests(); };
        adeps.set_max_connections = [this](int n) {
            if (public_server) public_server->set_max_connections(n);
        };
        adeps.protocol_for_job = [this](std::string_view id) { return chat.protocol_for_job(id); };
        adeps.canonical_lora_dir = canon_lora;
        adeps.initial_limits = RuntimeLimits{
            .max_queue = router.max_queue(),
            .max_batch = std::max(1, router.active_max_batch()),
            .max_connections = std::max(1, http_opts.max_connections),
            .rpm_limit = std::max(0, options.rpm_limit),
            .tpm_limit = std::max(0, options.tpm_limit),
        };
        adeps.zdr = zdr;
        admin = std::make_unique<Admin>(std::move(adeps));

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

    ~Impl() noexcept { shutdown_drain(0.0); }

    void notify_drain_waiters() noexcept {
        std::lock_guard lk(drain_mu);
        drain_cv.notify_all();
    }

    uint64_t enter_drain() noexcept {
        std::lock_guard lk(drain_mu);
        const ServerPhase cur = phase.load(std::memory_order_acquire);
        if (cur == ServerPhase::ready) {
            phase.store(ServerPhase::draining, std::memory_order_release);
            metrics.set_draining(true);
            ++drain_epoch;
            drain_cv.notify_all();
        }
        return drain_epoch;
    }

    bool resume_from_drain() noexcept {
        std::lock_guard lk(drain_mu);
        const ServerPhase cur = phase.load(std::memory_order_acquire);
        if (cur != ServerPhase::draining) return false;
        phase.store(ServerPhase::ready, std::memory_order_release);
        metrics.set_draining(false);
        ++drain_epoch;
        drain_cv.notify_all();
        return true;
    }

    bool wait_drain(uint64_t expected_epoch, double timeout_s) noexcept {
        if (timeout_s <= 0.0) return chat.active_requests() > 0;
        std::unique_lock lk(drain_mu);
        const auto deadline =
            Clock::now() + std::chrono::duration_cast<Clock::duration>(
                               std::chrono::duration<double>(timeout_s));
        drain_cv.wait_until(lk, deadline, [&] {
            return chat.active_requests() <= 0 || drain_epoch != expected_epoch ||
                   phase.load(std::memory_order_acquire) == ServerPhase::stopped;
        });
        return chat.active_requests() > 0 && drain_epoch == expected_epoch &&
               phase.load(std::memory_order_acquire) == ServerPhase::draining;
    }

    bool route_allowed(std::string_view path, bool is_admin_listener) const noexcept {
        if (!has_admin_listener) return is_mode_a_public_path(path);
        return is_admin_listener ? is_mode_b_admin_path(path) : is_mode_b_public_path(path);
    }

    bool is_fast_route(const HttpRequest& req, bool is_admin_listener) const noexcept {
        if (req.method == "OPTIONS") return true;
        if (req.method != "GET") return false;
        if (req.path == "/admin/events") return false;
        if (!route_allowed(req.path, is_admin_listener)) return true;
        return req.path == "/livez" || req.path == "/readyz" || req.path == "/ready" ||
               req.path == "/health" || req.path == "/metrics" || req.path == "/v1/models" ||
               req.path.starts_with("/v1/models/") || req.path == "/" ||
               req.path == "/index.html" || req.path == "/hud" || req.path == "/admin" ||
               req.path == "/v1/stats" || req.path == "/v1/stats/history" ||
               req.path == "/v1/logs" || req.path == "/admin/requests" ||
               req.path == "/admin/limits";
    }

    std::vector<std::pair<std::string, std::string>> base_headers(
        const std::string& req_id, const TraceContext& trace, bool is_admin_listener) const {
        std::vector<std::pair<std::string, std::string>> hdrs;
        hdrs.emplace_back("X-Request-Id", req_id);
        hdrs.emplace_back("traceparent", format_traceparent(trace));
        if (is_admin_listener) {
            hdrs.emplace_back("X-Frame-Options", "DENY");
            hdrs.emplace_back("Content-Security-Policy", "frame-ancestors 'none'");
        } else if (!cors_origin.empty()) {
            hdrs.emplace_back("Access-Control-Allow-Origin", cors_origin);
        }
        return hdrs;
    }

    bool prepare_request(const HttpRequest& req, bool is_admin_listener, std::string& req_id,
                         TraceContext& trace,
                         std::vector<std::pair<std::string, std::string>>& hdrs,
                         HttpResponse& reject_out, std::string& presented_key_out) {
        trace = parse_or_create_traceparent(req.header("traceparent"));
        bool invalid_crlf = false;
        req_id = resolve_request_id(req.header("X-Request-Id"), invalid_crlf);
        if (invalid_crlf) {
            metrics.record_rejection(400, RejectReason::bad_request);
            hdrs.clear();
            if (is_admin_listener) {
                hdrs.emplace_back("X-Frame-Options", "DENY");
                hdrs.emplace_back("Content-Security-Policy", "frame-ancestors 'none'");
            } else if (!cors_origin.empty()) {
                hdrs.emplace_back("Access-Control-Allow-Origin", cors_origin);
            }
            reject_out = make_json_response(
                400, protocol_error_body(protocol_for_path(req.path), 400,
                                         "invalid X-Request-Id header", "X-Request-Id"),
                hdrs);
            return false;
        }
        hdrs = base_headers(req_id, trace, is_admin_listener);

        if (is_admin_listener) {
            if (req.method == "OPTIONS") {
                metrics.record_rejection(403, RejectReason::forbidden);
                reject_out = make_json_response(403, error_body(403, "admin CORS disabled"), hdrs);
                return false;
            }
            if (!is_same_origin_or_absent(req.header("Origin"), req.header("Host"))) {
                metrics.record_rejection(403, RejectReason::forbidden);
                reject_out = make_json_response(403, error_body(403, "cross-origin request blocked"),
                                                hdrs);
                return false;
            }
            if (has_forbidden_query_key(req.query)) {
                metrics.record_rejection(401, RejectReason::unauthorized);
                hdrs.emplace_back("WWW-Authenticate", "Bearer");
                reject_out = make_json_response(
                    401, error_body(401, "API keys in query string are forbidden"), hdrs);
                return false;
            }
            presented_key_out = std::string(presented_admin_key(
                req.header("X-Admin-Key"), req.header("X-API-Key"), req.header("Authorization")));
            if (!admin_api_key.empty() && admin_path_needs_key(req.path) &&
                !keys_match(presented_key_out, admin_api_key)) {
                metrics.record_rejection(401, RejectReason::unauthorized);
                hdrs.emplace_back("WWW-Authenticate", "Bearer");
                reject_out =
                    make_json_response(401, error_body(401, "missing or invalid admin API key"),
                                       hdrs);
                return false;
            }
            return true;
        }

        presented_key_out =
            std::string(presented_key(req.header("x-api-key"), req.header("Authorization")));
        if (req.method == "OPTIONS") return true;
        if (!api_key.empty() && public_route_needs_key(req.path) &&
            !keys_match(presented_key_out, api_key)) {
            metrics.record_rejection(401, RejectReason::unauthorized);
            hdrs.emplace_back("WWW-Authenticate", "Bearer");
            reject_out = make_json_response(
                401,
                protocol_error_body(protocol_for_path(req.path), 401, "missing or invalid API key"),
                hdrs);
            return false;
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
                       "X-Seppia-Cache-Namespace, anthropic-version, traceparent");
        res.set_header("Access-Control-Max-Age", "86400");
        return res;
    }

    HttpResponse serve_html(const HttpRequest& req, std::string_view tmpl, bool read_only,
                            std::vector<std::pair<std::string, std::string>> hdrs) const {
        const std::string_view q_lang = extract_query_param(req.query, "lang");
        const std::string_view matched_query = match_locale(q_lang);
        const std::string_view loc = resolve_locale(q_lang, req.header("Cookie"),
                                                    req.header("Accept-Language"), default_lang);
        HttpResponse res;
        res.status = 200;
        res.content_type = "text/html; charset=utf-8";
        res.headers = std::move(hdrs);
        res.set_header("Cache-Control", "no-cache");
        if (!matched_query.empty()) {
            res.set_header("Set-Cookie",
                           "seppia_lang=" + std::string(matched_query) + "; Path=/; SameSite=Lax");
        }
        res.body = render_localized_html(tmpl, loc, read_only);
        return res;
    }

    HttpResponse handle_fast(const HttpRequest& req, bool is_admin_listener) {
        const std::string_view p = req.path;
        if (req.method != "OPTIONS" && !route_allowed(p, is_admin_listener)) {
            metrics.record_rejection(404, RejectReason::not_found);
            std::vector<std::pair<std::string, std::string>> h;
            if (is_admin_listener) {
                h.emplace_back("X-Frame-Options", "DENY");
                h.emplace_back("Content-Security-Policy", "frame-ancestors 'none'");
            }
            return make_json_response(404, error_body(404, "no route for GET " + req.path),
                                      std::move(h));
        }
        std::string req_id;
        std::string presented;
        TraceContext trace{};
        std::vector<std::pair<std::string, std::string>> hdrs;
        HttpResponse reject;
        if (!prepare_request(req, is_admin_listener, req_id, trace, hdrs, reject, presented)) {
            return reject;
        }
        if (req.method == "OPTIONS") return handle_options(std::move(hdrs));

        const ServerPhase cur_phase = phase.load(std::memory_order_acquire);
        const bool is_draining =
            (cur_phase == ServerPhase::draining || cur_phase == ServerPhase::stopped);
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
            return serve_html(req, k_web_ui_html, false, std::move(hdrs));
        }
        if (p == "/hud") {
            return serve_html(req, k_admin_ui_html, !is_admin_listener, std::move(hdrs));
        }
        if (p == "/admin") {
            return serve_html(req, k_admin_ui_html, false, std::move(hdrs));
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
        if (p == "/v1/stats/history") {
            return make_json_response(200, stats_history->history_json(&metrics), std::move(hdrs));
        }
        if (p == "/v1/logs") {
            Json arr = Json::array();
            if (!zdr) {
                for (const log::Entry& e : log::recent(200)) {
                    arr.push_back(Json{
                        {"seq", e.seq},
                        {"time", e.time},
                        {"ts_utc", e.ts_utc},
                        {"level", e.level},
                        {"msg", e.message},
                        {"request_id", e.request_id},
                        {"trace_id", e.trace_id},
                        {"span_id", e.span_id},
                        {"model", e.model},
                    });
                }
            }
            return make_json_response(200, Json{{"logs", std::move(arr)}}, std::move(hdrs));
        }
        if (is_admin_listener && (p == "/admin/requests" || p == "/admin/limits")) {
            return admin->handle(req, std::move(hdrs));
        }
        metrics.record_rejection(404, RejectReason::not_found);
        return make_json_response(404, error_body(404, "no route for GET " + req.path),
                                  std::move(hdrs));
    }

    void handle_async(HttpRequest req, AsyncResponseHandle handle, bool is_admin_listener) {
        const std::string_view p = req.path;
        if (!route_allowed(p, is_admin_listener)) {
            metrics.record_rejection(404, RejectReason::not_found);
            std::vector<std::pair<std::string, std::string>> h;
            if (is_admin_listener) {
                h.emplace_back("X-Frame-Options", "DENY");
                h.emplace_back("Content-Security-Policy", "frame-ancestors 'none'");
            }
            handle.send(make_json_response(
                404, error_body(404, "no route for " + req.method + " " + req.path), std::move(h)));
            return;
        }
        std::string req_id;
        std::string presented;
        TraceContext trace{};
        std::vector<std::pair<std::string, std::string>> hdrs;
        HttpResponse reject;
        if (!prepare_request(req, is_admin_listener, req_id, trace, hdrs, reject, presented)) {
            handle.send(std::move(reject));
            return;
        }

        if (is_admin_listener) {
            if (req.method == "GET" && p == "/admin/events") {
                const int max_ev = parse_sse_limit(req.query);
                if (!stats_history->attach_sse(handle, std::move(hdrs), max_ev)) {
                    metrics.record_rejection(503, RejectReason::server_busy);
                    handle.send(make_json_response(
                        503, error_body(503, "max admin SSE subscribers reached")));
                }
                return;
            }
            handle.send(admin->handle(req, std::move(hdrs)));
            return;
        }

        if (req.method != "POST") {
            metrics.record_rejection(404, RejectReason::not_found);
            handle.send(make_json_response(
                404, error_body(404, "no route for " + req.method + " " + req.path),
                std::move(hdrs)));
            return;
        }

        const ServerPhase cur_phase = phase.load(std::memory_order_acquire);
        if (cur_phase == ServerPhase::draining || cur_phase == ServerPhase::stopped) {
            metrics.record_rejection(503, RejectReason::draining);
            hdrs.emplace_back("Retry-After", "2");
            handle.send(make_json_response(
                503, protocol_error_body(protocol_for_path(p), 503, "server is draining"),
                std::move(hdrs)));
            return;
        }
        if (cur_phase == ServerPhase::loading) {
            metrics.record_rejection(503, RejectReason::server_busy);
            hdrs.emplace_back("Retry-After", "2");
            handle.send(make_json_response(
                503, protocol_error_body(protocol_for_path(p), 503, "server is loading models"),
                std::move(hdrs)));
            return;
        }

        if (p == "/v1/chat/completions") {
            chat.handle_protocol(std::move(req), std::move(handle), ApiProtocol::chat_completions,
                                 std::move(req_id), trace, std::move(hdrs), presented);
        } else if (p == "/v1/completions") {
            chat.handle_protocol(std::move(req), std::move(handle), ApiProtocol::legacy_completions,
                                 std::move(req_id), trace, std::move(hdrs), presented);
        } else if (p == "/v1/messages") {
            chat.handle_protocol(std::move(req), std::move(handle), ApiProtocol::anthropic_messages,
                                 std::move(req_id), trace, std::move(hdrs), presented);
        } else if (p == "/v1/messages/count_tokens") {
            chat.handle_count_tokens(std::move(req), std::move(handle), std::move(hdrs));
        } else if (p == "/v1/responses") {
            chat.handle_protocol(std::move(req), std::move(handle), ApiProtocol::openai_responses,
                                 std::move(req_id), trace, std::move(hdrs), presented);
        } else {
            metrics.record_rejection(404, RejectReason::not_found);
            handle.send(make_json_response(404, error_body(404, "no route for POST " + req.path),
                                           std::move(hdrs)));
        }
    }

    void start_background_telemetry() {
        if (!zdr) {
            std::weak_ptr<StatsHistory> weak = stats_history;
            log::set_entry_sink([weak](const log::Entry& e) {
                if (auto sh = weak.lock()) sh->record_log(e);
            });
        }
        if (stats_history->capacity() > 0) {
            stats_history->start_sampler([this] { return collect_history_sample(router); },
                                         stats_interval_ms);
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

    void shutdown_drain(double timeout_s) noexcept {
        std::lock_guard lk(stop_mu);
        if (phase.load(std::memory_order_acquire) == ServerPhase::stopped) return;
        {
            std::lock_guard dlk(drain_mu);
            phase.store(ServerPhase::draining, std::memory_order_release);
            metrics.set_draining(true);
            ++drain_epoch;
            drain_cv.notify_all();
        }
        router.begin_drain();
        if (timeout_s > 0.0) chat.wait_drained(timeout_s);
        stats_history->stop_sampler();
        log::set_entry_sink(nullptr);
        stats_history->close_all_sse();
        {
            std::lock_guard dlk(drain_mu);
            phase.store(ServerPhase::stopped, std::memory_order_release);
            ++drain_epoch;
            drain_cv.notify_all();
        }
        chat.close();
        if (admin_server) admin_server->stop();
        if (public_server) public_server->stop();
        router.close();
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
    impl_->start_background_telemetry();
    if (impl_->admin_server) impl_->admin_server->start();
    impl_->public_server->run();
    return true;
}

void Server::start() {
    impl_->start_background_telemetry();
    if (impl_->admin_server) impl_->admin_server->start();
    impl_->public_server->start();
}

void Server::set_ready(bool ready) noexcept {
    std::lock_guard dlk(impl_->drain_mu);
    const ServerPhase cur = impl_->phase.load(std::memory_order_acquire);
    if (cur == ServerPhase::draining || cur == ServerPhase::stopped) return;
    impl_->phase.store(ready ? ServerPhase::ready : ServerPhase::loading,
                       std::memory_order_release);
}

void Server::begin_drain(double timeout_s) noexcept { impl_->shutdown_drain(timeout_s); }

void Server::stop() noexcept { impl_->shutdown_drain(0.0); }

ServerPhase Server::phase() const noexcept {
    return impl_->phase.load(std::memory_order_acquire);
}

ServerStats Server::stats() const noexcept {
    return impl_->public_server ? impl_->public_server->stats() : ServerStats{};
}

Metrics& Server::metrics() noexcept { return impl_->metrics; }

StatsHistory& Server::stats_history() noexcept { return *impl_->stats_history; }

RateLimiter& Server::rate_limiter() noexcept { return impl_->rate_limiter; }

const std::string& Server::model_id() const noexcept { return impl_->chat.model_id(); }

int Server::max_model_len() const noexcept { return impl_->chat.max_model_len(); }

}  // namespace seppia::serve
