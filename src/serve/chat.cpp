#include "serve/chat.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr auto k_sync_poll_interval = std::chrono::milliseconds(20);

double elapsed_s(Clock::duration d) noexcept { return std::chrono::duration<double>(d).count(); }

ImageOptions effective_image_options(const ImageOptions& base, const Engine& engine) {
    ImageOptions opts = base;
    opts.enabled = opts.enabled && engine.has_vision();
    if (!opts.enabled) return opts;
    const image::GridSpec grid = engine.vision_grid();
    opts.limits.grid = grid;
    opts.limits.tile_px = grid.tile_px;
    const int chunk_cap = engine.live_stats().prefill_chunk_tokens;
    if (chunk_cap > 0) {
        opts.limits.max_tokens = std::min(opts.limits.max_tokens, chunk_cap);
    }
    return opts;
}

void feed_job_batch(JobBatch& batch, Job& job, text::StreamParser& parser, Metrics& metrics,
                    std::optional<Clock::time_point>& first_token_at,
                    std::optional<Clock::time_point>& last_token_at,
                    std::vector<TokenLogprob>& lp_rows, std::vector<text::Delta>& deltas,
                    std::optional<std::string>& failure, int& failure_status) {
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
            metrics.observe_ttft(elapsed_s(now - job.submitted_at));
        } else if (last_token_at.has_value()) {
            metrics.observe_itl(elapsed_s(now - *last_token_at));
        }
        last_token_at = now;
        const int before = parser.num_tokens();
        parser.feed(tok, deltas);
        if (have_lp && parser.num_tokens() > before) {
            lp_rows.push_back(std::move(batch.logprobs[lp_idx]));
        }
        if (have_lp) ++lp_idx;
        if (parser.finished()) job.cancel(CancelReason::stop_sequence);
    }
    if (batch.failure.has_value()) {
        failure = std::move(batch.failure);
        failure_status = batch.failure_status;
    }
    if (parser.finished() || batch.end) parser.finish(deltas);
}

std::string_view protocol_name(ApiProtocol p) noexcept {
    switch (p) {
        case ApiProtocol::chat_completions: return "chat_completions";
        case ApiProtocol::legacy_completions: return "completions";
        case ApiProtocol::anthropic_messages: return "anthropic_messages";
        case ApiProtocol::openai_responses: return "openai_responses";
    }
    return "chat_completions";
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
    HttpResponse res = make_json_response(
        status, protocol_error_body(protocol, status, message, param), std::move(headers));
    res.close_connection = close_conn;
    handle.send(std::move(res));
}

void send_cancelled_error(const AsyncResponseHandle& handle,
                          std::vector<std::pair<std::string, std::string>> headers) {
    const Json body{
        {"error",
         {{"message", "request cancelled by admin"},
          {"type", "server_error"},
          {"param", nullptr},
          {"code", "request_cancelled"}}},
    };
    handle.send(make_json_response(503, body, std::move(headers)));
}

bool parse_json_object(std::string_view body_str, bool zdr, Json& out, std::string& err) {
    try {
        out = Json::parse(body_str);
    } catch (const Json::parse_error& e) {
        err = zdr ? std::string("invalid JSON body")
                  : (std::string("invalid JSON body: ") + e.what());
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

struct RouterErrMap {
    int status;
    RejectReason reason;
};

RouterErrMap map_router_err(RouterError err) noexcept {
    switch (err) {
        case RouterError::none: return {200, RejectReason::internal_error};
        case RouterError::unknown_model: return {404, RejectReason::unknown_model};
        case RouterError::server_draining: return {503, RejectReason::draining};
        case RouterError::queue_full:
        case RouterError::queue_timeout:
        case RouterError::busy: return {503, RejectReason::server_busy};
        case RouterError::unsupported: return {400, RejectReason::bad_request};
        case RouterError::load_failed: return {500, RejectReason::internal_error};
    }
    return {500, RejectReason::internal_error};
}

bool resolve_target_model(const ModelRouter& router, const Json& body, bool allow_fallback_single,
                          std::string& target_out, int& status_out, RejectReason& reason_out,
                          std::string& err_out) {
    std::string model_err;
    const std::optional<std::string> requested = extract_model_field(body, model_err);
    if (!model_err.empty()) {
        status_out = 400;
        reason_out = RejectReason::bad_request;
        err_out = std::move(model_err);
        return false;
    }
    if (requested.has_value() && !requested->empty()) {
        target_out = *requested;
    } else if (router.catalog_size() == 1) {
        target_out = router.default_model_id();
    } else {
        status_out = 400;
        reason_out = RejectReason::bad_request;
        err_out = "'model' is required when serving multiple models";
        return false;
    }
    if (!router.has_model(target_out)) {
        if (allow_fallback_single && router.catalog_size() == 1) {
            target_out = router.default_model_id();
        } else {
            status_out = 404;
            reason_out = RejectReason::unknown_model;
            err_out = "model not found: " + target_out;
            return false;
        }
    }
    return true;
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
            {
                std::lock_guard lk(svc->drain_mu_);
                svc->drain_cv_.notify_all();
            }
            if (svc->on_idle_) {
                try {
                    svc->on_idle_();
                } catch (...) {
                }
            }
        }
    }
    ActiveGuard(const ActiveGuard&) = delete;
    ActiveGuard& operator=(const ActiveGuard&) = delete;
};

struct ChatService::SwapPool {
    explicit SwapPool(int num_threads) {
        const int n = std::max(1, num_threads);
        threads.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) threads.emplace_back([this] { worker(); });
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

ChatService::ChatService(ModelRouter& router, Metrics& metrics, ServerOptions options,
                         StatsHistory* stats_history, RateLimiter* rate_limiter,
                         std::function<void()> on_idle)
        : router_(router), metrics_(metrics), stats_history_(stats_history),
          rate_limiter_(rate_limiter), on_idle_(std::move(on_idle)),
          default_model_id_(options.model_id.empty() ? router.default_model_id()
                                                     : std::move(options.model_id)),
          max_model_len_override_(options.max_model_len),
          sampling_defaults_(std::move(options.sampling)), image_options_(options.images),
          structured_outputs_(options.structured_outputs),
          default_effort_(normalize_default_effort(options.default_effort)),
          thinking_max_tokens_(options.thinking_max_tokens),
          thinking_answer_reserve_tokens_(options.thinking_answer_reserve_tokens),
          thinking_loop_ngram_tokens_(options.thinking_loop_ngram_tokens),
          thinking_close_note_(std::move(options.thinking_close_note)),
          thinking_loop_note_(std::move(options.thinking_loop_note)), zdr_(options.zdr),
          cache_isolation_(options.cache_isolation), swap_pool_(std::make_unique<SwapPool>(4)) {
    if (thinking_max_tokens_ < 0) {
        throw std::invalid_argument("thinking_max_tokens must be >= 0");
    }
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

void ChatService::register_job_protocol(const std::string& job_id, ApiProtocol protocol) {
    std::lock_guard lk(job_proto_mu_);
    job_protocols_[job_id] = std::string(protocol_name(protocol));
}

void ChatService::unregister_job_protocol(const std::string& job_id) {
    std::lock_guard lk(job_proto_mu_);
    job_protocols_.erase(job_id);
}

std::string ChatService::protocol_for_job(std::string_view job_id) const {
    std::lock_guard lk(job_proto_mu_);
    const auto it = job_protocols_.find(std::string(job_id));
    return it == job_protocols_.end() ? std::string() : it->second;
}

void ChatService::record_completed(const Job& job, std::string_view model_id, ApiProtocol protocol,
                                   const GenerateStats& stats, int output_tokens,
                                   const std::optional<Clock::time_point>& first_token_at,
                                   const std::optional<std::string>& finish_str) {
    const double e2e_s = std::max(0.0, elapsed_s(Clock::now() - job.submitted_at));
    metrics_.observe_queue_wait(stats.queue_wait_s);
    metrics_.observe_e2e(e2e_s);
    if (output_tokens > 1 && stats.decode_s > 0.0) {
        metrics_.observe_tpot(stats.decode_s / static_cast<double>(output_tokens - 1));
    }
    const int in_tok = static_cast<int>(job.prompt_ids.size());
    metrics_.record_tokens(model_id, in_tok, stats.reused_tokens, output_tokens, stats.reuse,
                           stats.reuse_location);
    metrics_.record_request(model_id, protocol, stats.finish);
    if (stats.finish == FinishReason::cancelled) {
        metrics_.record_cancellation(model_id, job.cancel_reason());
    }
    const double spec_rate =
        stats.spec_rounds > 0
            ? static_cast<double>(stats.spec_accepted_tokens) / static_cast<double>(stats.spec_rounds)
            : 0.0;
    if (stats.spec_rounds > 0) {
        metrics_.record_spec(model_id, stats.spec_rounds, stats.spec_accepted_tokens, spec_rate);
    }
    if (rate_limiter_ && output_tokens > 0) rate_limiter_->charge_completion(output_tokens);

    if (stats_history_) {
        const double ttft_s = first_token_at.has_value()
                                  ? std::max(0.0, elapsed_s(*first_token_at - job.submitted_at))
                                  : stats.ttft_s;
        stats_history_->record_request(build_request_record(
            job, model_id, protocol_name(protocol), stats, output_tokens, e2e_s, ttft_s, spec_rate,
            finish_str));
    }
}

namespace {

Json sampling_defaults_json(const Sampling& s) {
    Json sd{
        {"temperature", s.temperature},
        {"top_p", s.top_p},
        {"min_p", s.min_p},
        {"presence_penalty", s.presence_penalty},
        {"frequency_penalty", s.frequency_penalty},
        {"repeat_penalty", s.repeat_penalty},
    };
    if (s.top_k.has_value()) {
        sd["top_k"] = *s.top_k;
    } else {
        sd["top_k"] = nullptr;
    }
    return sd;
}

}  // namespace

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
        {"sampling_defaults", sampling_defaults_json(snap.sampling_defaults)},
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
    for (const ModelSnapshot& s : router_.list()) {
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
    Json out;
    bool found = false;
    for (const ModelSnapshot& s : router_.list()) {
        if (s.state == ModelState::ready && s.live.has_value()) {
            LiveStats live = *s.live;
            if (!s.id.empty()) live.model_id = s.id;
            if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = s.max_model_len;
            out = stats_json(live, s.queue);
            out["sampling_defaults"] = sampling_defaults_json(s.sampling_defaults);
            found = true;
            break;
        }
    }
    if (!found) {
        out = stats_json(LiveStats{.model_id = default_model_id_}, SchedulerStats{});
        out["sampling_defaults"] = sampling_defaults_json(sampling_defaults_);
    }
    return out;
}

void ChatService::handle_count_tokens(
    HttpRequest req, AsyncResponseHandle handle,
    std::vector<std::pair<std::string, std::string>> base_headers) {
    Json body;
    std::string parse_err;
    if (!parse_json_object(req.body, zdr_, body, parse_err)) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, 400, parse_err,
                            std::move(base_headers));
        return;
    }
    req.body.clear();
    req.body.shrink_to_fit();

    std::string target_model;
    int status = 0;
    RejectReason rreason = RejectReason::bad_request;
    std::string merr;
    if (!resolve_target_model(router_, body, false, target_model, status, rreason, merr)) {
        metrics_.record_rejection(status, rreason);
        send_protocol_error(handle, ApiProtocol::anthropic_messages, status, merr,
                            std::move(base_headers), "model");
        return;
    }

    auto active_guard = std::make_shared<ActiveGuard>(this);
    auto run = [this, body = std::move(body), target_model = std::move(target_model),
                handle = std::move(handle), base_headers = std::move(base_headers),
                active_guard = std::move(active_guard)]() mutable {
        auto acq = router_.acquire(target_model);
        if (!acq.status.ok()) {
            const auto rm = map_router_err(acq.status.error);
            metrics_.record_rejection(rm.status, rm.reason);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, rm.status,
                                acq.status.detail, std::move(base_headers));
            return;
        }
        try {
            const Json chat_body = anthropic_to_chat_body(body, false);
            const ImageOptions img_opts = effective_image_options(image_options_, *acq.lease->engine);
            const ParseOptions opts{
                .structured_outputs = structured_outputs_,
                .check_room = false,
                .default_effort = default_effort_,
            };
            const ChatRequest parsed = parse_request(
                chat_body, acq.lease->fmt, acq.lease->max_model_len, acq.lease->sampling_defaults, img_opts,
                opts);
            handle.send(make_json_response(
                200, Json{{"input_tokens", static_cast<int>(parsed.prompt_ids.size())}},
                std::move(base_headers)));
        } catch (const BadRequest& e) {
            metrics_.record_rejection(e.status, RejectReason::bad_request);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, e.status,
                                zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                                std::move(base_headers), e.param);
        } catch (const text::ChatError& e) {
            metrics_.record_rejection(400, RejectReason::bad_request);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 400,
                                zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                                std::move(base_headers), e.param);
        } catch (const std::invalid_argument& e) {
            metrics_.record_rejection(400, RejectReason::bad_request);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 400,
                                zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                                std::move(base_headers));
        } catch (const std::exception& e) {
            metrics_.record_rejection(500, RejectReason::internal_error);
            send_protocol_error(handle, ApiProtocol::anthropic_messages, 500,
                                zdr_ ? std::string("internal error")
                                     : (std::string("internal error: ") + e.what()),
                                std::move(base_headers));
        }
    };
    if (router_.is_ready(target_model)) run();
    else swap_pool_->submit(std::move(run));
}

void ChatService::handle_protocol(HttpRequest req, AsyncResponseHandle handle, ApiProtocol protocol,
                                  std::string req_id, TraceContext trace,
                                  std::vector<std::pair<std::string, std::string>> base_headers,
                                  std::string_view presented_api_key) {
    Json body;
    std::string parse_err;
    if (!parse_json_object(req.body, zdr_, body, parse_err)) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        if (!zdr_) log::warn("chat bad JSON: " + parse_err);
        send_protocol_error(handle, protocol, 400, parse_err, std::move(base_headers));
        return;
    }
    req.body.clear();
    req.body.shrink_to_fit();

    std::string target_model;
    int status = 0;
    RejectReason rreason = RejectReason::bad_request;
    std::string merr;
    if (!resolve_target_model(router_, body, true, target_model, status, rreason, merr)) {
        metrics_.record_rejection(status, rreason);
        send_protocol_error(handle, protocol, status, merr, std::move(base_headers), "model");
        return;
    }

    auto active_guard = std::make_shared<ActiveGuard>(this);
    if (router_.is_ready(target_model)) {
        execute_protocol(std::move(req), std::move(handle), protocol, std::move(req_id), trace,
                         std::move(base_headers), presented_api_key, std::move(body),
                         std::move(target_model), std::move(active_guard));
    } else {
        std::string api_key_copy(presented_api_key);
        swap_pool_->submit([this, req = std::move(req), handle = std::move(handle), protocol,
                            req_id = std::move(req_id), trace,
                            base_headers = std::move(base_headers),
                            api_key_copy = std::move(api_key_copy), body = std::move(body),
                            target_model = std::move(target_model),
                            active_guard = std::move(active_guard)]() mutable {
            if (handle.is_closed()) return;
            execute_protocol(std::move(req), std::move(handle), protocol, std::move(req_id), trace,
                             std::move(base_headers), api_key_copy, std::move(body),
                             std::move(target_model), std::move(active_guard));
        });
    }
}

bool ChatService::parse_protocol_request(
    const ModelLease& lease, ApiProtocol protocol, const Json& body, AsyncResponseHandle& handle,
    std::vector<std::pair<std::string, std::string>>& base_headers, ChatRequest& parsed) {
    try {
        if (protocol == ApiProtocol::legacy_completions) {
            parsed = parse_completions_request(body, lease->fmt, lease->max_model_len,
                                               lease->sampling_defaults,
                                               lease->engine->supports_prompt_logprobs());
            return true;
        }
        CacheBreakpointPlan cache_plan{};
        const bool needs_xlate = protocol == ApiProtocol::anthropic_messages ||
                                 protocol == ApiProtocol::openai_responses;
        const Json translated =
            protocol == ApiProtocol::anthropic_messages
                ? anthropic_to_chat_body(body, true, &cache_plan)
            : protocol == ApiProtocol::openai_responses ? responses_to_chat_body(body)
                                                        : Json();
        const Json& chat_body = needs_xlate ? translated : body;
        const ImageOptions img_opts = effective_image_options(image_options_, *lease->engine);
        const ParseOptions opts{
            .structured_outputs = structured_outputs_,
            .check_room = true,
            .cache_plan = cache_plan.count > 0 ? &cache_plan : nullptr,
            .default_effort = default_effort_,
        };
        parsed = parse_request(chat_body, lease->fmt, lease->max_model_len, lease->sampling_defaults,
                               img_opts, opts);

        std::shared_ptr<TokenConstraint> inner;
        if (parsed.response_format.is_constrained()) {
            inner = lease->grammar.create_constraint(parsed.response_format, parsed.prefill_ids);
        } else if (parsed.tool_choice.is_constrained()) {
            inner = lease->grammar.create_tool_constraint(
                parsed.tool_choice, parsed.tools, parsed.parallel_tool_calls,
                parsed.enable_thinking, parsed.prefill_ids);
        }
        const bool has_tools = parsed.tools.is_array() && !parsed.tools.empty();
        const int budget = effective_thinking_budget(
            parsed.max_new_tokens, parsed.thinking_budget_tokens,
            thinking_answer_reserve_tokens_, has_tools, thinking_max_tokens_);
        if (parsed.enable_thinking && (budget > 0 || thinking_loop_ngram_tokens_ > 0)) {
            const text::ThinkingGuardOptions guard{
                .budget_tokens = budget,
                .loop_ngram_tokens = thinking_loop_ngram_tokens_,
                .max_new_tokens = parsed.max_new_tokens,
                .close_note = thinking_close_note_,
                .loop_note = thinking_loop_note_,
            };
            parsed.sampling.constraint =
                lease->grammar.wrap_thinking_guard(guard, parsed.prefill_ids, std::move(inner));
        } else {
            parsed.sampling.constraint = std::move(inner);
        }
        return true;
    } catch (const BadRequest& e) {
        metrics_.record_rejection(e.status, RejectReason::bad_request);
        send_protocol_error(handle, protocol, e.status,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers), e.param);
    } catch (const text::ChatError& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers), e.param);
    } catch (const text::GrammarError& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        const char* param = parsed.tool_choice.is_constrained() ? "tool_choice" : "response_format";
        send_protocol_error(handle, protocol, 400,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers), param);
    } catch (const std::invalid_argument& e) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400,
                            zdr_ ? log::sanitize_error_for_log(e.what()) : std::string(e.what()),
                            std::move(base_headers));
    } catch (const std::exception& e) {
        metrics_.record_rejection(500, RejectReason::internal_error);
        log::error(std::string("completions error: ") + e.what());
        send_protocol_error(handle, protocol, 500,
                            zdr_ ? std::string("internal error")
                                 : (std::string("internal error: ") + e.what()),
                            std::move(base_headers));
    }
    return false;
}

void ChatService::execute_protocol(HttpRequest req, AsyncResponseHandle handle,
                                   ApiProtocol protocol, std::string req_id, TraceContext trace,
                                   std::vector<std::pair<std::string, std::string>> base_headers,
                                   std::string_view presented_api_key, Json body,
                                   std::string target_model,
                                   std::shared_ptr<ActiveGuard> active_guard) {
    log::ScopedContext lctx(
        log::LogContext{req_id, trace_id_hex(trace), span_id_hex(trace), target_model});

    auto cancel_reason = std::make_shared<std::atomic<uint8_t>>(0);
    handle.set_disconnect_callback([cancel_reason] {
        uint8_t expected = 0;
        cancel_reason->compare_exchange_strong(
            expected, static_cast<uint8_t>(CancelReason::client_disconnect),
            std::memory_order_acq_rel, std::memory_order_acquire);
    });
    AcquireResult acq = router_.acquire(target_model, CancelToken{cancel_reason.get()});
    if (!acq.status.ok()) {
        if (handle.is_closed()) return;
        const auto rm = map_router_err(acq.status.error);
        metrics_.record_rejection(rm.status, rm.reason);
        if (rm.status == 503) base_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, protocol, rm.status, acq.status.detail,
                            std::move(base_headers));
        return;
    }

    const uint64_t tenant_ns = derive_tenant_ns(req.header("X-Seppia-Cache-Namespace"),
                                                presented_api_key, cache_isolation_);
    ChatRequest parsed;
    if (!parse_protocol_request(acq.lease, protocol, body, handle, base_headers, parsed)) return;

    if (parsed.want_logprobs && !acq.lease->engine->supports_logprobs()) {
        metrics_.record_rejection(400, RejectReason::bad_request);
        send_protocol_error(handle, protocol, 400, "'logprobs' is not supported by this model",
                            std::move(base_headers), "logprobs");
        return;
    }
    if (rate_limiter_) {
        const AdmitResult adm = rate_limiter_->try_admit(static_cast<int>(parsed.prompt_ids.size()));
        if (!adm.allowed) {
            metrics_.record_rejection(429, RejectReason::rate_limit);
            base_headers.emplace_back("Retry-After", std::to_string(adm.retry_after_s));
            send_protocol_error(handle, protocol, 429, "rate limit exceeded",
                                std::move(base_headers));
            return;
        }
    }

    const std::string prefix_hash =
        compute_prefix_hash_hex(acq.lease->model_id, tenant_ns, parsed.prompt_ids);
    base_headers.emplace_back("X-Seppia-Prefix-Hash", prefix_hash);
    complete_with_lease(std::move(acq.lease), std::move(parsed), protocol, std::move(handle),
                        std::move(req_id), trace, prefix_hash, tenant_ns, std::move(base_headers),
                        std::move(active_guard));
}

void ChatService::complete_sync(ModelLease lease, std::shared_ptr<Job> job,
                                text::StreamParser parser, const ChatRequest& request,
                                ApiProtocol protocol, AsyncResponseHandle handle,
                                std::vector<std::pair<std::string, std::string>> base_headers) {
    struct ProtoCleanup {
        ChatService* svc;
        std::string id;
        ~ProtoCleanup() noexcept { svc->unregister_job_protocol(id); }
    } cleanup{this, job->id};

    if (!lease->scheduler->submit(job)) {
        metrics_.record_rejection(503, RejectReason::server_busy);
        base_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, protocol, 503, "server busy: request queue is full",
                            std::move(base_headers));
        return;
    }
    const SchedulerStats qst = lease->scheduler->stats();
    metrics_.set_running(lease->model_id, qst.running);
    metrics_.set_waiting(lease->model_id, qst.waiting);

    handle.set_disconnect_callback([job, sched = lease->scheduler.get()] {
        job->cancel(CancelReason::client_disconnect);
        if (sched) sched->withdraw(job, CancelReason::client_disconnect);
    });

    std::vector<TokenLogprob> lp_rows;
    std::optional<Clock::time_point> first_token_at;
    std::optional<Clock::time_point> last_token_at;
    std::optional<std::string> failure;
    int failure_status = 500;
    std::vector<text::Delta> deltas;

    for (;;) {
        if (handle.is_closed()) {
            lease->scheduler->withdraw(job, CancelReason::client_disconnect);
            record_completed(*job, lease->model_id, protocol, job->wait_stats(),
                             parser.num_tokens(), first_token_at, "cancelled");
            return;
        }
        JobBatch batch = job->take(k_sync_poll_interval);
        if (batch.empty()) continue;
        feed_job_batch(batch, *job, parser, metrics_, first_token_at, last_token_at, lp_rows,
                       deltas, failure, failure_status);
        if (parser.finish_reason().has_value()) break;
    }
    if (handle.is_closed()) {
        lease->scheduler->withdraw(job, CancelReason::client_disconnect);
        record_completed(*job, lease->model_id, protocol, job->wait_stats(), parser.num_tokens(),
                         first_token_at, "cancelled");
        return;
    }

    const GenerateStats stats = job->wait_stats();
    const int output_tokens = parser.num_tokens();
    log::ScopedContext lctx(
        log::LogContext{job->request_id, job->trace_id, job->span_id, lease->model_id});
    log_completion(*job, output_tokens, parser.finish_reason(), first_token_at, zdr_);

    if (job->cancel_reason() == CancelReason::admin_cancel) {
        GenerateStats cstats = stats;
        cstats.finish = FinishReason::cancelled;
        record_completed(*job, lease->model_id, protocol, cstats, output_tokens, first_token_at,
                         "cancelled");
        send_cancelled_error(handle, std::move(base_headers));
        return;
    }
    if (failure.has_value()) {
        const int status = (failure_status == 400) ? 400 : 500;
        const RejectReason reason =
            status == 400 ? RejectReason::bad_request : RejectReason::internal_error;
        metrics_.record_rejection(status, reason);
        send_protocol_error(handle, protocol, status,
                            zdr_ ? log::sanitize_error_for_log(*failure) : *failure,
                            std::move(base_headers));
        return;
    }
    record_completed(*job, lease->model_id, protocol, stats, output_tokens, first_token_at,
                     parser.finish_reason());
    const text::Completion result = parser.result();
    const int input_tokens = static_cast<int>(job->prompt_ids.size());
    const int created_tok = request.has_explicit_cache_control ? stats.cache_created_tokens : 0;
    const Json body_json = protocol_completion_json(
        protocol, job->id, static_cast<int64_t>(std::time(nullptr)), lease->model_id, result,
        input_tokens, output_tokens, stats.reused_tokens, stats,
        request.want_logprobs ? &lp_rows : nullptr, &lease->fmt.tokenizer(), created_tok,
        request.echo_prefix, request.suffix);
    handle.send(make_json_response(200, body_json, std::move(base_headers)));
}

struct ChatService::SseSession {
    ModelLease lease;
    std::shared_ptr<ActiveGuard> active_guard;
    ChatService* svc = nullptr;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    std::shared_ptr<Job> job;
    text::StreamParser parser;
    StringSseSink sink;
    std::unique_ptr<SseWriter> writer;
    std::vector<TokenLogprob> lp_rows;
    std::vector<text::Delta> deltas;
    std::optional<Clock::time_point> first_token_at;
    std::optional<Clock::time_point> last_token_at;
    std::optional<std::string> failure;
    int failure_status = 500;
    bool want_logprobs = false;
    bool has_explicit_cache_control = false;
    bool prefill_notified = false;
    bool finished = false;
    bool recorded = false;
    std::string initial_frames;

    SseSession(ModelLease l, std::shared_ptr<ActiveGuard> g, ChatService* s, ApiProtocol p,
               std::shared_ptr<Job> j, text::StreamParser tp)
        : lease(std::move(l)), active_guard(std::move(g)), svc(s), protocol(p),
          job(std::move(j)), parser(std::move(tp)) {}
    ~SseSession() noexcept {
        if (svc && job) svc->unregister_job_protocol(job->id);
    }

    bool finish_stream() {
        finished = true;
        log::ScopedContext lctx(
            log::LogContext{job->request_id, job->trace_id, job->span_id, lease->model_id});
        log_completion(*job, parser.num_tokens(), parser.finish_reason(), first_token_at,
                       svc->zdr_);
        const GenerateStats stats = job->wait_stats();
        const int out_tok = parser.num_tokens();
        if (job->cancel_reason() == CancelReason::admin_cancel) {
            GenerateStats cstats = stats;
            cstats.finish = FinishReason::cancelled;
            svc->record_completed(*job, lease->model_id, protocol, cstats, out_tok,
                                  first_token_at, "cancelled");
            recorded = true;
            writer->fail("request cancelled by admin", out_tok);
        } else if (failure.has_value()) {
            const int status = (failure_status == 400) ? 400 : 500;
            const RejectReason reason =
                status == 400 ? RejectReason::bad_request : RejectReason::internal_error;
            svc->metrics_.record_rejection(status, reason);
            writer->fail(svc->zdr_ ? log::sanitize_error_for_log(*failure) : *failure, out_tok);
            recorded = true;
        } else {
            if (!lp_rows.empty()) {
                writer->push_logprobs(lp_rows);
                lp_rows.clear();
            }
            svc->record_completed(*job, lease->model_id, protocol, stats, out_tok,
                                  first_token_at, parser.finish_reason());
            recorded = true;
            const int created = has_explicit_cache_control ? stats.cache_created_tokens : 0;
            writer->finish(parser.finish_reason(), parser.stop_sequence(), out_tok,
                           stats.reused_tokens, parser.reasoning_tokens(), stats, created);
        }
        sink.target = nullptr;
        return false;
    }

    bool pump(std::string& out) {
        if (finished) return false;
        sink.target = &out;
        if (!initial_frames.empty()) {
            out.append(initial_frames);
            initial_frames.clear();
            initial_frames.shrink_to_fit();
        }
        if (!prefill_notified && job->prefill_done()) {
            prefill_notified = true;
            const int created = has_explicit_cache_control ? job->cache_created_tokens() : 0;
            writer->on_prefill_ready(job->reused_tokens(), created);
        }
        if (JobBatch batch = job->try_take(); !batch.empty()) {
            feed_job_batch(batch, *job, parser, svc->metrics_, first_token_at, last_token_at,
                           lp_rows, deltas, failure, failure_status);
            if (!deltas.empty()) {
                const int created = has_explicit_cache_control ? job->cache_created_tokens() : 0;
                writer->set_cache_usage(job->reused_tokens(), created);
                if (!lp_rows.empty()) {
                    writer->push_logprobs(lp_rows);
                    lp_rows.clear();
                }
                const int n = parser.num_tokens();
                for (const text::Delta& delta : text::merge_deltas(deltas)) {
                    writer->write_delta(delta, n);
                }
            }
        }
        if (parser.finish_reason().has_value()) return finish_stream();
        sink.target = nullptr;
        return true;
    }

    void on_disconnect() {
        job->cancel(CancelReason::client_disconnect);
        if (lease && lease->scheduler) {
            lease->scheduler->withdraw(job, CancelReason::client_disconnect);
        }
        if (!recorded) {
            recorded = true;
            GenerateStats cstats{};
            if (auto st = job->try_stats()) {
                cstats = *st;
            } else {
                cstats.prompt_tokens = static_cast<int>(job->prompt_ids.size());
                cstats.reused_tokens = job->reused_tokens();
                cstats.cache_created_tokens = job->cache_created_tokens();
            }
            cstats.finish = FinishReason::cancelled;
            svc->record_completed(*job, lease->model_id, protocol, cstats, parser.num_tokens(),
                                  first_token_at, "cancelled");
        }
        if (!finished && !svc->zdr_) {
            log::ScopedContext lctx(
                log::LogContext{job->request_id, job->trace_id, job->span_id, lease->model_id});
            char fields[192];
            std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                          job->id.c_str(), parser.num_tokens());
            log::emit("cancel", fields);
        }
    }
};

void ChatService::complete_sse(ModelLease lease, std::shared_ptr<Job> job,
                               text::StreamParser parser, const ChatRequest& request,
                               ApiProtocol protocol, AsyncResponseHandle handle,
                               std::vector<std::pair<std::string, std::string>> base_headers,
                               std::shared_ptr<ActiveGuard> active_guard) {
    auto session = std::make_shared<SseSession>(std::move(lease), std::move(active_guard), this,
                                                protocol, job, std::move(parser));
    session->want_logprobs = request.want_logprobs;
    session->has_explicit_cache_control = request.has_explicit_cache_control;
    session->sink.target = &session->initial_frames;
    session->writer = make_sse_writer(
        protocol, session->sink, session->job->id, static_cast<int64_t>(std::time(nullptr)),
        session->lease->model_id, static_cast<int>(session->job->prompt_ids.size()),
        request.include_usage,
        session->want_logprobs ? &session->lease->fmt.tokenizer() : nullptr, request.echo_prefix,
        request.suffix);
    session->sink.target = nullptr;

    session->job->set_wake_callback([handle] { handle.wake_sse(); });
    if (!session->lease->scheduler->submit(session->job)) {
        metrics_.record_rejection(503, RejectReason::server_busy);
        base_headers.emplace_back("Retry-After", "1");
        send_protocol_error(handle, protocol, 503, "server busy: request queue is full",
                            std::move(base_headers));
        return;
    }
    const SchedulerStats qst = session->lease->scheduler->stats();
    metrics_.set_running(session->lease->model_id, qst.running);
    metrics_.set_waiting(session->lease->model_id, qst.waiting);

    SseStreamHandler sse;
    sse.headers = std::move(base_headers);
    sse.pump = [session](std::string& out) { return session->pump(out); };
    sse.on_disconnect = [session] { session->on_disconnect(); };
    handle.start_sse(std::move(sse));
}

void ChatService::complete_with_lease(
    ModelLease lease, ChatRequest request, ApiProtocol protocol, AsyncResponseHandle handle,
    std::string req_id, TraceContext trace, std::string prefix_hash, uint64_t tenant_ns,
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

    JobSpec spec{
        .prompt_ids = std::move(request.prompt_ids),
        .images = std::move(request.images),
        .checkpoint_splits = request.checkpoint_splits,
        .checkpoint_split_count = request.checkpoint_split_count,
        .tenant_ns = tenant_ns,
        .max_new_tokens = request.max_new_tokens,
        .sampling = request.sampling,
        .request_id = std::move(req_id),
        .prefix_hash_hex = std::move(prefix_hash),
        .trace_id = trace_id_hex(trace),
        .span_id = span_id_hex(trace),
        .model_id = lease->model_id,
    };
    auto job = std::make_shared<Job>(std::move(spec));
    register_job_protocol(job->id, protocol);

    if (!request.stream) {
        complete_sync(std::move(lease), std::move(job), std::move(parser), request, protocol,
                      std::move(handle), std::move(base_headers));
        return;
    }
    complete_sse(std::move(lease), std::move(job), std::move(parser), request, protocol,
                 std::move(handle), std::move(base_headers), std::move(active_guard));
}

}  // namespace seppia::serve
