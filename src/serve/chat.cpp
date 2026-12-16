#include "serve/chat.h"

#include "core/log.h"
#include "core/parse.h"
#include "core/os.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr auto k_sync_poll_interval = std::chrono::milliseconds(20);
constexpr uint64_t k_sip_k0 = 0x7365707069613234ULL;
constexpr uint64_t k_sip_k1 = 0x7072656669786873ULL;
constexpr std::size_t k_prefix_hash_max_tokens = 256;
constexpr std::size_t k_max_cache_ns_bytes = 128;

uint64_t rotl64(uint64_t x, int b) noexcept { return (x << b) | (x >> (64 - b)); }

void sip_round(uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3) noexcept {
    v0 += v1;
    v1 = rotl64(v1, 13);
    v1 ^= v0;
    v0 = rotl64(v0, 32);
    v2 += v3;
    v3 = rotl64(v3, 16);
    v3 ^= v2;
    v0 += v3;
    v3 = rotl64(v3, 21);
    v3 ^= v0;
    v2 += v1;
    v1 = rotl64(v1, 17);
    v1 ^= v2;
    v2 = rotl64(v2, 32);
}

uint64_t load_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
    return v;
}

double elapsed_s(Clock::duration d) noexcept { return std::chrono::duration<double>(d).count(); }

std::string random_req_id() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[24];
    std::snprintf(buf, sizeof(buf), "req_%016llx", static_cast<unsigned long long>(rng()));
    return std::string(buf, 20);
}

struct StringSseSink final : SseSink {
    std::string* target = nullptr;
    void write(std::string_view payload) override {
        if (target) target->append(payload.data(), payload.size());
    }
};

void send_protocol_error(const AsyncResponseHandle& handle, ApiProtocol protocol, int status,
                         std::string_view message,
                         std::vector<std::pair<std::string, std::string>> headers,
                         const std::optional<std::string>& param = std::nullopt,
                         bool close_conn = false) {
    HttpResponse res =
        make_json_response(status, protocol_error_body(protocol, status, message, param),
                           std::move(headers));
    res.close_connection = close_conn;
    handle.send(std::move(res));
}

bool parse_json_object(std::string_view body_str, Json& out, std::string& err) {
    try {
        out = Json::parse(body_str);
    } catch (const Json::parse_error& e) {
        err = std::string("invalid JSON body: ") + e.what();
        return false;
    }
    if (!out.is_object()) {
        err = "request body must be a JSON object";
        return false;
    }
    return true;
}

std::optional<std::string> extract_model_field(const Json& body, std::string& err) {
    const Json* m = find_non_null(body, "model");
    if (m == nullptr) return std::nullopt;
    if (!m->is_string()) {
        err = "'model' must be a string";
        return std::nullopt;
    }
    return m->get<std::string>();
}

void log_completion(const Job& job, int output_tokens, const std::optional<std::string>& finish,
                    const std::optional<Clock::time_point>& first_token_at, bool zdr) {
    if (zdr) return;
    const Clock::time_point now = Clock::now();
    const double queued_s = elapsed_s(job.started_at().value_or(now) - job.submitted_at);
    const double ttft_s =
        first_token_at.has_value() ? elapsed_s(*first_token_at - job.submitted_at) : 0.0;
    const double tok_s =
        (first_token_at.has_value() && output_tokens > 1)
            ? static_cast<double>(output_tokens - 1) /
                  std::max(elapsed_s(now - *first_token_at), 1e-9)
            : 0.0;
    const std::string fin = finish.value_or("none");
    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "id=%s prompt=%zu completion=%d finish=%s queued_s=%.3f ttft_s=%.3f tok_s=%.1f",
                  job.id.c_str(), job.prompt_ids.size(), output_tokens, fin.c_str(), queued_s,
                  ttft_s, tok_s);
    log::emit("chat", fields);
}

int router_error_http_status(RouterError err) noexcept {
    switch (err) {
        case RouterError::none: return 200;
        case RouterError::unknown_model: return 404;
        case RouterError::queue_full:
        case RouterError::queue_timeout:
        case RouterError::server_draining:
        case RouterError::busy: return 503;
        case RouterError::unsupported: return 400;
        case RouterError::load_failed: return 500;
    }
    return 500;
}

RejectReason router_error_reject_reason(RouterError err) noexcept {
    switch (err) {
        case RouterError::unknown_model: return RejectReason::unknown_model;
        case RouterError::server_draining: return RejectReason::draining;
        case RouterError::queue_full:
        case RouterError::queue_timeout:
        case RouterError::busy: return RejectReason::server_busy;
        case RouterError::unsupported: return RejectReason::bad_request;
        default: return RejectReason::internal_error;
    }
}

}  // namespace

struct ChatService::ActiveGuard {
    ChatService* svc = nullptr;
    explicit ActiveGuard(ChatService* s) noexcept : svc(s) {
        if (svc) svc->active_requests_.fetch_add(1, std::memory_order_acq_rel);
    }
    ~ActiveGuard() noexcept {
        if (!svc) return;
        const int rem = svc->active_requests_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (rem <= 0) {
            std::lock_guard lk(svc->drain_mu_);
            svc->drain_cv_.notify_all();
        }
    }
    ActiveGuard(const ActiveGuard&) = delete;
    ActiveGuard& operator=(const ActiveGuard&) = delete;
};

struct ChatService::SwapPool {
    explicit SwapPool(int num_threads) {
        const int n = std::max(1, num_threads);
        threads.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            threads.emplace_back([this] { worker(); });
        }
    }

    ~SwapPool() noexcept { stop(); }

    void submit(std::function<void()> fn) {
        {
            std::lock_guard lk(mu);
            if (stopping) return;
            tasks.push_back(std::move(fn));
        }
        cv.notify_one();
    }

    void stop() noexcept {
        {
            std::lock_guard lk(mu);
            if (stopping) return;
            stopping = true;
            tasks.clear();
        }
        cv.notify_all();
        for (std::thread& t : threads) {
            if (t.joinable()) t.join();
        }
        threads.clear();
    }

    void worker() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return stopping || !tasks.empty(); });
                if (stopping) return;
                fn = std::move(tasks.front());
                tasks.pop_front();
            }
            try {
                if (fn) fn();
            } catch (const std::exception& e) {
                log::error(std::string("swap worker error: ") + e.what());
            } catch (...) {
                log::error("swap worker error: unknown exception");
            }
        }
    }

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::function<void()>> tasks;
    bool stopping = false;
    std::vector<std::thread> threads;
};

uint64_t siphash24(uint64_t k0, uint64_t k1, std::span<const uint8_t> data) noexcept {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    const std::size_t nblocks = data.size() / 8;
    for (std::size_t i = 0; i < nblocks; ++i) {
        const uint64_t m = load_le64(data.data() + i * 8);
        v3 ^= m;
        sip_round(v0, v1, v2, v3);
        sip_round(v0, v1, v2, v3);
        v0 ^= m;
    }

    uint64_t b = static_cast<uint64_t>(data.size()) << 56;
    const uint8_t* tail = data.data() + nblocks * 8;
    const std::size_t rem = data.size() & 7;
    for (std::size_t i = 0; i < rem; ++i) {
        b |= static_cast<uint64_t>(tail[i]) << (i * 8);
    }
    v3 ^= b;
    sip_round(v0, v1, v2, v3);
    sip_round(v0, v1, v2, v3);
    v0 ^= b;
    v2 ^= 0xff;
    for (int i = 0; i < 4; ++i) sip_round(v0, v1, v2, v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

uint64_t derive_tenant_ns(std::string_view cache_ns_header,
                          std::string_view presented_api_key) noexcept {
    std::string_view raw = parse::trim_ascii(cache_ns_header);
    if (raw.size() > k_max_cache_ns_bytes) raw = raw.substr(0, k_max_cache_ns_bytes);
    if (!raw.empty()) {
        return siphash24(
            k_sip_k0, k_sip_k1,
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()));
    }
    const std::string_view key = parse::trim_ascii(presented_api_key);
    if (!key.empty()) {
        return siphash24(
            k_sip_k1, k_sip_k0,
            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(key.data()), key.size()));
    }
    return 0;
}

std::string compute_prefix_hash_hex(std::string_view model_id, uint64_t tenant_ns,
                                    std::span<const int32_t> prompt_ids) {
    const std::size_t n = std::min(prompt_ids.size(), k_prefix_hash_max_tokens);
    std::vector<uint8_t> buf;
    buf.reserve(model_id.size() + 1 + 8 + n * 4);
    buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(model_id.data()),
               reinterpret_cast<const uint8_t*>(model_id.data() + model_id.size()));
    buf.push_back(0);
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((tenant_ns >> (i * 8)) & 0xFF));
    for (std::size_t i = 0; i < n; ++i) {
        const uint32_t tok = static_cast<uint32_t>(prompt_ids[i]);
        for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((tok >> (b * 8)) & 0xFF));
    }
    return os::hex_u64(siphash24(k_sip_k0, k_sip_k1, buf));
}

std::string resolve_request_id(std::string_view incoming, bool& invalid_crlf) {
    invalid_crlf = false;
    if (incoming.empty()) return random_req_id();
    for (unsigned char c : incoming) {
        if (c == '\r' || c == '\n') {
            invalid_crlf = true;
            return {};
        }
    }
    if (incoming.size() > 128) return random_req_id();
    for (unsigned char c : incoming) {
        if (c < 0x21 || c > 0x7E) return random_req_id();
    }
    return std::string(incoming);
}

int effective_thinking_budget(int max_new_tokens, std::optional<int> explicit_budget,
                              int reserve_tokens) noexcept {
    if (max_new_tokens <= 0) return 0;
    if (explicit_budget.has_value()) {
        return (*explicit_budget > 0 && *explicit_budget < max_new_tokens) ? *explicit_budget : 0;
    }
    if (reserve_tokens > 0 && max_new_tokens >= 2) {
        const int min_res = std::min(64, max_new_tokens / 2);
        const int eff_reserve = std::min(reserve_tokens, std::max(min_res, max_new_tokens / 3));
        return max_new_tokens - eff_reserve;
    }
    return 0;
}

HttpResponse make_json_response(int status, const Json& body,
                                std::vector<std::pair<std::string, std::string>> headers) {
    HttpResponse res;
    res.status = status;
    res.content_type = "application/json";
    res.headers = std::move(headers);
    res.body = dump(body);
    return res;
}

ChatService::ChatService(ModelRouter& router, Metrics& metrics, ServerOptions options)
    : router_(router),
      metrics_(metrics),
      default_model_id_(options.model_id.empty() ? router.default_model_id()
                                                 : std::move(options.model_id)),
      max_model_len_override_(options.max_model_len),
      sampling_defaults_(std::move(options.sampling)),
      image_options_(options.images),
      structured_outputs_(options.structured_outputs),
      thinking_answer_reserve_tokens_(options.thinking_answer_reserve_tokens),
      thinking_loop_ngram_tokens_(options.thinking_loop_ngram_tokens),
      thinking_close_note_(std::move(options.thinking_close_note)),
      thinking_loop_note_(std::move(options.thinking_loop_note)),
      zdr_(options.zdr),
      swap_pool_(std::make_unique<SwapPool>(4)) {
    if (thinking_answer_reserve_tokens_ < 0) {
        throw std::invalid_argument("thinking_answer_reserve_tokens must be >= 0");
    }
    if (thinking_loop_ngram_tokens_ != 0 &&
        (thinking_loop_ngram_tokens_ < text::k_min_thinking_loop_ngram_tokens ||
         thinking_loop_ngram_tokens_ > text::k_max_thinking_loop_ngram_tokens)) {
        throw std::invalid_argument("thinking_loop_ngram_tokens must be 0 or in [8, 128]");
    }
    for (const ModelSnapshot& snap : router_.list()) metrics_.register_model(snap.id);
}

ChatService::~ChatService() { close(); }

void ChatService::close() noexcept {
    if (swap_pool_) swap_pool_->stop();
}

void ChatService::wait_drained(double timeout_s) noexcept {
    if (timeout_s <= 0.0) return;
    std::unique_lock lk(drain_mu_);
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                             std::chrono::duration<double>(timeout_s));
    drain_cv_.wait_until(lk, deadline, [&] {
        return active_requests_.load(std::memory_order_acquire) <= 0;
    });
}

int ChatService::max_model_len() const noexcept {
    const auto snap = router_.find(default_model_id_);
    if (snap.has_value() && snap->max_model_len > 0) return snap->max_model_len;
    return max_model_len_override_;
}

Json ChatService::model_card(const ModelSnapshot& snap) const {
    return Json{
        {"id", snap.id},
        {"object", "model"},
        {"created", snap.created},
        {"owned_by", "seppia"},
        {"state", std::string(name_of(snap.state))},
        {"max_model_len", snap.max_model_len},
        {"input_modalities",
         (image_options_.enabled && snap.has_vision) ? Json::array({"text", "image"})
                                                     : Json::array({"text"})},
    };
}

Json ChatService::models_list_json() const {
    Json arr = Json::array();
    for (const ModelSnapshot& snap : router_.list()) arr.push_back(model_card(snap));
    return Json{{"object", "list"}, {"data", std::move(arr)}};
}

std::optional<Json> ChatService::model_card_by_id(std::string_view id) const {
    const auto snap = router_.find(id);
    if (!snap.has_value()) return std::nullopt;
    return model_card(*snap);
}

Json ChatService::health_json(bool is_ready, bool is_draining) const {
    int waiting = 0;
    int running = 0;
    int max_queue = 0;
    const auto snaps = router_.list();
    for (const ModelSnapshot& s : snaps) {
        if (s.state == ModelState::ready) {
            waiting += s.queue.waiting;
            running += s.queue.running;
            max_queue = std::max(max_queue, s.queue.max_queue);
        }
    }
    return Json{
        {"status", is_draining ? "draining" : (is_ready ? "ok" : "loading")},
        {"ok", true},
        {"ready", is_ready && !is_draining},
        {"model", default_model_id_},
        {"waiting", waiting},
        {"running", running},
        {"max_queue", max_queue},
    };
}

Json ChatService::live_stats_json() const {
    const auto snaps = router_.list();
    for (const ModelSnapshot& s : snaps) {
        if (s.state == ModelState::ready && s.live.has_value()) {
            LiveStats live = *s.live;
            if (!s.id.empty()) live.model_id = s.id;
            if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = s.max_model_len;
            return stats_json(live, s.queue);
        }
    }
    return stats_json(LiveStats{.model_id = default_model_id_}, SchedulerStats{});
}

void ChatService::handle_count_tokens(
    HttpRequest req, AsyncResponseHandle handle,
    std::vector<std::pair<std::string, std::string>> base_headers) {
    Json body;
    std::string parse_err;
    if (!parse_json_object(req.body, body, parse_err)) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, 400, parse_err,
                            std::move(base_headers));
        return;
    }
    req.body.clear();
    req.body.shrink_to_fit();

    std::string model_err;
    std::optional<std::string> requested = extract_model_field(body, model_err);
    if (!model_err.empty()) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, 400, model_err,
                            std::move(base_headers), "model");
        return;
    }
    std::string target_model;
    if (requested.has_value()) {
        target_model = *requested;
    } else if (router_.catalog_size() == 1) {
        target_model = router_.default_model_id();
    } else {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, 400,
                            "'model' is required when serving multiple models",
                            std::move(base_headers), "model");
        return;
    }
    if (!router_.has_model(target_model)) {
        metrics_.record_rejection(404, RejectReason::unknown_model);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, 404,
                            "model not found: " + target_model, std::move(base_headers), "model");
        return;
    }

    auto active_guard = std::make_shared<ActiveGuard>(this);
    auto run = [this, body = std::move(body), target_model = std::move(target_model),
                handle = std::move(handle), base_headers = std::move(base_headers),
                active_guard = std::move(active_guard)]() mutable {
        auto acq = router_.acquire(target_model);
        if (!acq.status.ok()) {
            const int code = router_error_http_status(acq.status.error);
            metrics_.record_rejection(code, router_error_reject_reason(acq.status.error));
            send_protocol_error(handle, ApiProtocol::anthropic_messages, code, acq.status.detail,
                                std::move(base_headers));
            return;
        }
        try {
            const Json chat_body = anthropic_to_chat_body(body, false);
            ImageOptions img_opts = image_options_;
            img_opts.enabled = img_opts.enabled && acq.lease->engine->has_vision();
            const ParseOptions opts{.structured_outputs = structured_outputs_, .check_room = false};
            const ChatRequest parsed = parse_request(
                chat_body, acq.lease->fmt, acq.lease->max_model_len, sampling_defaults_, img_opts,
                opts);
            handle.send(make_json_response(
                200, Json{{"input_tokens", static_cast<int>(parsed.prompt_ids.size())}},
                std::move(base_headers)));
        } catch (const BadRequest& e) {
            metrics_.record_rejection(e.status, RejectReason::bad_request);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, e.status, e.what(),
                                std::move(base_headers), e.param);
        } catch (const text::ChatError& e) {
            metrics_.record_rejection(400, RejectReason::bad_request);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 400, e.what(),
                                std::move(base_headers), e.param);
        } catch (const std::exception& e) {
            metrics_.record_rejection(500, RejectReason::internal_error);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 500,
                                std::string("internal error: ") + e.what(),
                                std::move(base_headers));
        }
    };
    if (router_.is_ready(target_model)) {
        run();
    } else {
        swap_pool_->submit(std::move(run));
    }
}

void ChatService::handle_protocol(HttpRequest req, AsyncResponseHandle handle, ApiProtocol protocol,
                                  std::string req_id,
                                  std::vector<std::pair<std::string, std::string>> base_headers,
                                  std::string_view presented_api_key) {
    Json body;
    std::string parse_err;
    if (!parse_json_object(req.body, body, parse_err)) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400, parse_err, std::move(base_headers));
        return;
    }
    req.body.clear();
    req.body.shrink_to_fit();

    std::string model_err;
    std::optional<std::string> requested = extract_model_field(body, model_err);
    if (!model_err.empty()) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400, model_err, std::move(base_headers), "model");
        return;
    }
    std::string target_model;
    if (requested.has_value() && !requested->empty()) {
        target_model = *requested;
    } else if (router_.catalog_size() == 1) {
        target_model = router_.default_model_id();
    } else {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400,
                            "'model' is required when serving multiple models",
                            std::move(base_headers), "model");
        return;
    }

    if (!router_.has_model(target_model)) {
        if (router_.catalog_size() == 1) {
            target_model = router_.default_model_id();
        } else {
            metrics_.record_rejection(404, RejectReason::unknown_model);
            send_protocol_error(handle, protocol, 404, "model not found: " + target_model,
                                std::move(base_headers), "model");
            return;
        }
    }

    auto active_guard = std::make_shared<ActiveGuard>(this);
    if (router_.is_ready(target_model)) {
        execute_protocol(std::move(req), std::move(handle), protocol, std::move(req_id),
                         std::move(base_headers), presented_api_key, std::move(body),
                         std::move(target_model), std::move(active_guard));
    } else {
        std::string api_key_copy(presented_api_key);
        swap_pool_->submit([this, req = std::move(req), handle = std::move(handle), protocol,
                            req_id = std::move(req_id), base_headers = std::move(base_headers),
                            api_key_copy = std::move(api_key_copy), body = std::move(body),
                            target_model = std::move(target_model),
                            active_guard = std::move(active_guard)]() mutable {
            if (handle.is_closed()) return;
            execute_protocol(std::move(req), std::move(handle), protocol, std::move(req_id),
                             std::move(base_headers), api_key_copy, std::move(body),
                             std::move(target_model), std::move(active_guard));
        });
    }
}

void ChatService::execute_protocol(HttpRequest req, AsyncResponseHandle handle,
                                   ApiProtocol protocol, std::string req_id,
                                   std::vector<std::pair<std::string, std::string>> base_headers,
                                   std::string_view presented_api_key, Json body,
                                   std::string target_model,
                                   std::shared_ptr<ActiveGuard> active_guard) {
    auto cancel_flag = std::make_shared<std::atomic<bool>>(false);
    handle.set_disconnect_callback([cancel_flag] {
        cancel_flag->store(true, std::memory_order_release);
    });
    AcquireResult acq = router_.acquire(target_model, CancelToken{cancel_flag.get()});
    if (!acq.status.ok()) {
        if (handle.is_closed()) return;
        const int code = router_error_http_status(acq.status.error);
        metrics_.record_rejection(code, router_error_reject_reason(acq.status.error));
        if (code == 503) base_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, protocol, code, acq.status.detail, std::move(base_headers));
        return;
    }

    const uint64_t tenant_ns =
        derive_tenant_ns(req.header("X-Seppia-Cache-Namespace"), presented_api_key);

    ChatRequest parsed;
    try {
        if (protocol == ApiProtocol::legacy_completions) {
            parsed = parse_completions_request(body, acq.lease->fmt, acq.lease->max_model_len,
                                               sampling_defaults_,
                                               acq.lease->engine->supports_prompt_logprobs());
        } else {
            CacheBreakpointPlan cache_plan{};
            const bool needs_translation = protocol == ApiProtocol::anthropic_messages ||
                                           protocol == ApiProtocol::openai_responses;
            const Json translated =
                protocol == ApiProtocol::anthropic_messages
                    ? anthropic_to_chat_body(body, true, &cache_plan)
                : protocol == ApiProtocol::openai_responses ? responses_to_chat_body(body)
                                                            : Json();
            const Json& chat_body = needs_translation ? translated : body;
            ImageOptions img_opts = image_options_;
            img_opts.enabled = img_opts.enabled && acq.lease->engine->has_vision();
            const ParseOptions opts{
                .structured_outputs = structured_outputs_,
                .check_room = true,
                .cache_plan = cache_plan.count > 0 ? &cache_plan : nullptr,
            };
            parsed = parse_request(chat_body, acq.lease->fmt, acq.lease->max_model_len,
                                   sampling_defaults_, img_opts, opts);

            std::shared_ptr<TokenConstraint> inner_constraint;
            if (parsed.response_format.is_constrained()) {
                inner_constraint = acq.lease->grammar.create_constraint(parsed.response_format,
                                                                        parsed.prefill_ids);
            } else if (parsed.tool_choice.is_constrained()) {
                inner_constraint = acq.lease->grammar.create_tool_constraint(
                    parsed.tool_choice, parsed.tools, parsed.parallel_tool_calls,
                    parsed.enable_thinking, parsed.prefill_ids);
            }
            const int budget_tokens = effective_thinking_budget(
                parsed.max_new_tokens, parsed.thinking_budget_tokens,
                thinking_answer_reserve_tokens_);
            if (parsed.enable_thinking && (budget_tokens > 0 || thinking_loop_ngram_tokens_ > 0)) {
                const text::ThinkingGuardOptions guard_opts{
                    .budget_tokens = budget_tokens,
                    .loop_ngram_tokens = thinking_loop_ngram_tokens_,
                    .max_new_tokens = parsed.max_new_tokens,
                    .close_note = thinking_close_note_,
                    .loop_note = thinking_loop_note_,
                };
                parsed.sampling.constraint = acq.lease->grammar.wrap_thinking_guard(
                    guard_opts, parsed.prefill_ids, std::move(inner_constraint));
            } else {
                parsed.sampling.constraint = std::move(inner_constraint);
            }
        }
    } catch (const BadRequest& e) {
        metrics_.record_rejection(e.status, RejectReason::bad_request);
        send_protocol_error(handle, protocol, e.status, e.what(), std::move(base_headers), e.param);
        return;
    } catch (const text::ChatError& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400, e.what(), std::move(base_headers), e.param);
        return;
    } catch (const text::GrammarError& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        const char* param = parsed.tool_choice.is_constrained() ? "tool_choice" : "response_format";
        send_protocol_error(handle, protocol, 400, e.what(), std::move(base_headers), param);
        return;
    } catch (const std::exception& e) {
        metrics_.record_rejection(500, RejectReason::internal_error);
        log::error(std::string("completions error: ") + e.what());
        send_protocol_error(handle, protocol, 500, std::string("internal error: ") + e.what(),
                            std::move(base_headers));
        return;
    }

    if (parsed.want_logprobs && !acq.lease->engine->supports_logprobs()) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400, "'logprobs' is not supported by this model",
                            std::move(base_headers), "logprobs");
        return;
    }

    const std::string prefix_hash =
        compute_prefix_hash_hex(acq.lease->model_id, tenant_ns, parsed.prompt_ids);
    base_headers.emplace_back("X-Seppia-Prefix-Hash", prefix_hash);

    complete_with_lease(std::move(acq.lease), std::move(parsed), protocol, std::move(handle),
                        std::move(req_id), prefix_hash, tenant_ns, std::move(base_headers),
                        std::move(active_guard));
}

void ChatService::complete_with_lease(
    ModelLease lease, ChatRequest request, ApiProtocol protocol, AsyncResponseHandle handle,
    std::string req_id, std::string prefix_hash, uint64_t tenant_ns,
    std::vector<std::pair<std::string, std::string>> base_headers,
    std::shared_ptr<ActiveGuard> active_guard) {
    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.parallel_tool_calls = request.parallel_tool_calls;
    stream_opts.tools = std::move(request.tools);
    text::StreamParser parser =
        request.is_legacy_completions
            ? lease->fmt.parser({}, std::move(stream_opts))
            : lease->fmt.parser(request.prefill_ids, std::move(stream_opts));

    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images),
                                     request.checkpoint_splits, request.checkpoint_split_count,
                                     tenant_ns, std::move(req_id), std::move(prefix_hash));

    if (!request.stream) {
        if (!lease->scheduler->submit(job)) {
            metrics_.record_rejection(503, RejectReason::server_busy);
            base_headers.emplace_back("Retry-After", "1");
            send_protocol_error(handle, protocol, 503, "server busy: request queue is full",
                                std::move(base_headers));
            return;
        }
        handle.set_disconnect_callback([job, sched = lease->scheduler.get()] {
            job->cancel();
            if (sched) sched->withdraw(job);
        });

        std::vector<TokenLogprob> lp_rows;
        std::optional<Clock::time_point> first_token_at;
        std::optional<Clock::time_point> last_token_at;
        std::optional<std::string> failure;
        std::vector<text::Delta> deltas;

        for (;;) {
            if (handle.is_closed()) {
                lease->scheduler->withdraw(job);
                return;
            }
            JobBatch batch = job->take(k_sync_poll_interval);
            if (batch.empty()) continue;
            std::size_t lp_idx = 0;
            deltas.clear();
            for (const int32_t tok : batch.tokens) {
                const bool have_lp =
                    lp_idx < batch.logprobs.size() && batch.logprobs[lp_idx].token_id == tok;
                if (parser.finished()) {
                    if (have_lp) ++lp_idx;
                    continue;
                }
                const auto now = Clock::now();
                if (!first_token_at.has_value()) {
                    first_token_at = now;
                    metrics_.observe_ttft(elapsed_s(now - job->submitted_at));
                } else if (last_token_at.has_value()) {
                    metrics_.observe_itl(elapsed_s(now - *last_token_at));
                }
                last_token_at = now;
                const int before = parser.num_tokens();
                parser.feed(tok, deltas);
                if (have_lp && parser.num_tokens() > before) {
                    lp_rows.push_back(std::move(batch.logprobs[lp_idx]));
                }
                if (have_lp) ++lp_idx;
                if (parser.finished()) job->cancel();
            }
            if (batch.failure.has_value()) failure = std::move(batch.failure);
            if (parser.finished() || batch.end) parser.finish(deltas);
            if (parser.finish_reason().has_value()) break;
        }

        if (handle.is_closed()) {
            lease->scheduler->withdraw(job);
            return;
        }
        log_completion(*job, parser.num_tokens(), parser.finish_reason(), first_token_at, zdr_);
        if (failure.has_value()) {
            metrics_.record_rejection(500, RejectReason::internal_error);
            send_protocol_error(handle, protocol, 500, *failure, std::move(base_headers));
            return;
        }
        const GenerateStats stats = job->wait_stats();
        metrics_.observe_queue_wait(stats.queue_wait_s);
        const text::Completion result = parser.result();
        const int input_tokens = static_cast<int>(job->prompt_ids.size());
        const int output_tokens = parser.num_tokens();
        metrics_.record_tokens(lease->model_id, input_tokens, stats.reused_tokens, output_tokens);
        const int created_tok = request.has_explicit_cache_control ? stats.cache_created_tokens : 0;
        const Json body_json = protocol_completion_json(
            protocol, job->id, static_cast<int64_t>(std::time(nullptr)), lease->model_id, result,
            input_tokens, output_tokens, stats.reused_tokens, stats,
            request.want_logprobs ? &lp_rows : nullptr, &lease->fmt.tokenizer(), created_tok,
            request.echo_prefix, request.suffix);
        handle.send(make_json_response(200, body_json, std::move(base_headers)));
        return;
    }

    struct AsyncSseSession {
        ModelLease lease;
        std::shared_ptr<ActiveGuard> active_guard;
        ChatService* svc = nullptr;
        std::shared_ptr<Job> job;
        text::StreamParser parser;
        StringSseSink sink;
        std::unique_ptr<SseWriter> writer;
        std::vector<TokenLogprob> lp_rows;
        std::vector<text::Delta> deltas;
        std::optional<Clock::time_point> first_token_at;
        std::optional<Clock::time_point> last_token_at;
        std::optional<std::string> failure;
        bool want_logprobs = false;
        bool has_explicit_cache_control = false;
        bool prefill_notified = false;
        bool finished = false;
        std::string initial_frames;

        AsyncSseSession(ModelLease lease_in, std::shared_ptr<ActiveGuard> guard_in,
                        ChatService* svc_in, std::shared_ptr<Job> job_in,
                        text::StreamParser parser_in)
            : lease(std::move(lease_in)),
              active_guard(std::move(guard_in)),
              svc(svc_in),
              job(std::move(job_in)),
              parser(std::move(parser_in)) {}
    };

    auto session = std::make_shared<AsyncSseSession>(std::move(lease), std::move(active_guard),
                                                     this, job, std::move(parser));
    session->want_logprobs = request.want_logprobs;
    session->has_explicit_cache_control = request.has_explicit_cache_control;
    session->sink.target = &session->initial_frames;
    const int input_tokens = static_cast<int>(session->job->prompt_ids.size());
    session->writer = make_sse_writer(
        protocol, session->sink, session->job->id, static_cast<int64_t>(std::time(nullptr)),
        session->lease->model_id, input_tokens, request.include_usage,
        session->want_logprobs ? &session->lease->fmt.tokenizer() : nullptr,
        request.echo_prefix, request.suffix);
    session->sink.target = nullptr;

    session->job->set_wake_callback([handle] { handle.wake_sse(); });
    if (!session->lease->scheduler->submit(session->job)) {
        metrics_.record_rejection(503, RejectReason::server_busy);
        base_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, protocol, 503, "server busy: request queue is full",
                            std::move(base_headers));
        return;
    }

    SseStreamHandler sse;
    sse.headers = std::move(base_headers);
    sse.pump = [session](std::string& out) -> bool {
        if (session->finished) return false;
        session->sink.target = &out;
        if (!session->initial_frames.empty()) {
            out.append(session->initial_frames);
            session->initial_frames.clear();
            session->initial_frames.shrink_to_fit();
        }
        if (!session->prefill_notified && session->job->prefill_done()) {
            session->prefill_notified = true;
            const int created =
                session->has_explicit_cache_control ? session->job->cache_created_tokens() : 0;
            session->writer->on_prefill_ready(session->job->reused_tokens(), created);
        }

        JobBatch batch = session->job->try_take();
        if (!batch.empty()) {
            std::size_t lp_idx = 0;
            session->deltas.clear();
            for (const int32_t tok : batch.tokens) {
                const bool have_lp =
                    lp_idx < batch.logprobs.size() && batch.logprobs[lp_idx].token_id == tok;
                if (session->parser.finished()) {
                    if (have_lp) ++lp_idx;
                    continue;
                }
                const auto now = Clock::now();
                if (!session->first_token_at.has_value()) {
                    session->first_token_at = now;
                    session->svc->metrics_.observe_ttft(elapsed_s(now - session->job->submitted_at));
                } else if (session->last_token_at.has_value()) {
                    session->svc->metrics_.observe_itl(elapsed_s(now - *session->last_token_at));
                }
                session->last_token_at = now;
                const int before = session->parser.num_tokens();
                session->parser.feed(tok, session->deltas);
                if (have_lp && session->parser.num_tokens() > before) {
                    session->lp_rows.push_back(std::move(batch.logprobs[lp_idx]));
                }
                if (have_lp) ++lp_idx;
                if (session->parser.finished()) session->job->cancel();
            }
            if (batch.failure.has_value()) session->failure = std::move(batch.failure);
            if (session->parser.finished() || batch.end) session->parser.finish(session->deltas);

            if (!session->deltas.empty()) {
                const int created =
                    session->has_explicit_cache_control ? session->job->cache_created_tokens() : 0;
                session->writer->set_cache_usage(session->job->reused_tokens(), created);
                if (!session->lp_rows.empty()) {
                    session->writer->push_logprobs(session->lp_rows);
                    session->lp_rows.clear();
                }
                const int n = session->parser.num_tokens();
                for (const text::Delta& delta : text::merge_deltas(session->deltas)) {
                    session->writer->write_delta(delta, n);
                }
            }
        }

        if (session->parser.finish_reason().has_value()) {
            session->finished = true;
            log_completion(*session->job, session->parser.num_tokens(),
                           session->parser.finish_reason(), session->first_token_at,
                           session->svc->zdr_);
            if (session->failure.has_value()) {
                session->svc->metrics_.record_rejection(500, RejectReason::internal_error);
                session->writer->fail(*session->failure, session->parser.num_tokens());
            } else {
                if (!session->lp_rows.empty()) {
                    session->writer->push_logprobs(session->lp_rows);
                    session->lp_rows.clear();
                }
                const GenerateStats stats = session->job->wait_stats();
                session->svc->metrics_.observe_queue_wait(stats.queue_wait_s);
                const int in_tok = static_cast<int>(session->job->prompt_ids.size());
                const int out_tok = session->parser.num_tokens();
                session->svc->metrics_.record_tokens(session->lease->model_id, in_tok,
                                                     stats.reused_tokens, out_tok);
                const int created =
                    session->has_explicit_cache_control ? stats.cache_created_tokens : 0;
                session->writer->finish(session->parser.finish_reason(),
                                        session->parser.stop_sequence(), out_tok,
                                        stats.reused_tokens, session->parser.reasoning_tokens(),
                                        stats, created);
            }
            session->sink.target = nullptr;
            return false;
        }
        session->sink.target = nullptr;
        return true;
    };
    sse.on_disconnect = [session] {
        session->job->cancel();
        if (session->lease && session->lease->scheduler) {
            session->lease->scheduler->withdraw(session->job);
        }
        if (!session->finished && !session->svc->zdr_) {
            char fields[192];
            std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                          session->job->id.c_str(), session->parser.num_tokens());
            log::emit("cancel", fields);
        }
    };
    handle.start_sse(std::move(sse));
}

}  // namespace seppia::serve
