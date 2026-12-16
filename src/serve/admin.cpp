#include "serve/admin.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "serve/chat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>

namespace seppia::serve {
namespace {

constexpr std::size_t k_max_safetensors_hdr_bytes = std::size_t{64} << 20;

int64_t steady_now_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool is_path_within(const std::filesystem::path& base, const std::filesystem::path& target) {
    auto bit = base.begin();
    auto tit = target.begin();
    for (; bit != base.end(); ++bit, ++tit) {
        if (tit == target.end() || *bit != *tit) return false;
    }
    return true;
}

bool has_safetensors_ext(const std::filesystem::path& p) {
    return parse::iequals_ascii(os::path_utf8(p.extension()), ".safetensors");
}

bool validate_safetensors_header(const std::filesystem::path& path, std::string& err_out) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize < 10) {
        err_out = "invalid safetensors file: file too small";
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        err_out = "cannot open safetensors file";
        return false;
    }
    uint8_t len_raw[8]{};
    in.read(reinterpret_cast<char*>(len_raw), 8);
    if (in.gcount() != 8) {
        err_out = "invalid safetensors file: truncated length prefix";
        return false;
    }
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= static_cast<uint64_t>(len_raw[i]) << (i * 8);
    if (hdr_len == 0 || hdr_len > k_max_safetensors_hdr_bytes || 8 + hdr_len > fsize) {
        err_out = "invalid safetensors file: invalid header length";
        return false;
    }
    std::string hdr(static_cast<std::size_t>(hdr_len), '\0');
    in.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (static_cast<uint64_t>(in.gcount()) != hdr_len) {
        err_out = "invalid safetensors file: truncated header";
        return false;
    }
    try {
        const auto parsed = nlohmann::json::parse(hdr);
        if (!parsed.is_object()) {
            err_out = "invalid safetensors file: header is not a JSON object";
            return false;
        }
    } catch (...) {
        err_out = "invalid safetensors file: malformed JSON header";
        return false;
    }
    return true;
}

bool parse_json_body(std::string_view raw, bool allow_empty, Json& out, std::string& err,
                     bool zdr) {
    if (parse::trim_ascii(raw).empty()) {
        if (!allow_empty) {
            err = "request body must be a JSON object";
            return false;
        }
        out = Json::object();
        return true;
    }
    try {
        out = Json::parse(raw);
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

bool parse_strict_int(const Json& obj, const char* key, int lo, int hi, int& dst,
                      std::string& err) {
    const auto it = obj.find(key);
    if (it == obj.end()) return true;
    if (!it->is_number_integer() || it->is_boolean()) {
        err = std::string("'") + key + "' must be an integer";
        return false;
    }
    const int64_t v = it->get<int64_t>();
    if (v < lo || v > hi) {
        err = std::string("'") + key + "' out of range [" + std::to_string(lo) + ", " +
              std::to_string(hi) + "]";
        return false;
    }
    dst = static_cast<int>(v);
    return true;
}

Json limits_to_json(const RuntimeLimits& l) {
    return Json{
        {"max_queue", l.max_queue},
        {"max_batch", l.max_batch},
        {"max_connections", l.max_connections},
        {"rpm_limit", l.rpm_limit},
        {"tpm_limit", l.tpm_limit},
    };
}

int map_router_status(RouterError err) noexcept {
    switch (err) {
        case RouterError::none: return 200;
        case RouterError::unknown_model: return 404;
        case RouterError::unsupported: return 400;
        case RouterError::busy: return 409;
        case RouterError::queue_full:
        case RouterError::queue_timeout:
        case RouterError::server_draining: return 503;
        case RouterError::load_failed: return 500;
    }
    return 500;
}

}  // namespace

RateLimiter::RateLimiter(int rpm_limit, int tpm_limit, ClockFn clock_fn)
    : clock_fn_(std::move(clock_fn)),
      rpm_limit_(std::max(0, rpm_limit)),
      tpm_limit_(std::max(0, tpm_limit)),
      rpm_tokens_(static_cast<double>(rpm_limit_)),
      tpm_tokens_(static_cast<double>(tpm_limit_)) {}

int64_t RateLimiter::now_ms_locked() const {
    return clock_fn_ ? clock_fn_() : steady_now_ms();
}

void RateLimiter::refill_locked(int64_t now_ms) noexcept {
    if (!initialized_) {
        last_ms_ = now_ms;
        initialized_ = true;
        return;
    }
    if (now_ms <= last_ms_) return;
    const double dt_ms = static_cast<double>(now_ms - last_ms_);
    last_ms_ = now_ms;
    if (rpm_limit_ > 0) {
        const double cap = static_cast<double>(rpm_limit_);
        rpm_tokens_ = std::min(cap, rpm_tokens_ + dt_ms * (cap / 60000.0));
    }
    if (tpm_limit_ > 0) {
        const double cap = static_cast<double>(tpm_limit_);
        tpm_tokens_ = std::min(cap, tpm_tokens_ + dt_ms * (cap / 60000.0));
    }
}

void RateLimiter::set_limits(int rpm_limit, int tpm_limit) noexcept {
    std::lock_guard lk(rate_mu_);
    rpm_limit_ = std::max(0, rpm_limit);
    tpm_limit_ = std::max(0, tpm_limit);
    rpm_tokens_ = static_cast<double>(rpm_limit_);
    tpm_tokens_ = static_cast<double>(tpm_limit_);
    initialized_ = false;
}

void RateLimiter::set_clock(ClockFn clock_fn) {
    std::lock_guard lk(rate_mu_);
    clock_fn_ = std::move(clock_fn);
    initialized_ = false;
}

AdmitResult RateLimiter::try_admit(int prompt_tokens) {
    std::lock_guard lk(rate_mu_);
    if (rpm_limit_ == 0 && tpm_limit_ == 0) return {true, 0};
    refill_locked(now_ms_locked());

    const double need_tok = static_cast<double>(std::max(0, prompt_tokens));
    int retry_s = 0;
    if (rpm_limit_ > 0 && rpm_tokens_ < 1.0) {
        const double deficit = 1.0 - rpm_tokens_;
        const double rate_s = static_cast<double>(rpm_limit_) / 60.0;
        retry_s = std::max(retry_s, static_cast<int>(std::ceil(deficit / std::max(rate_s, 1e-9))));
    }
    if (tpm_limit_ > 0 && tpm_tokens_ < need_tok) {
        const double deficit = need_tok - tpm_tokens_;
        const double rate_s = static_cast<double>(tpm_limit_) / 60.0;
        retry_s = std::max(retry_s, static_cast<int>(std::ceil(deficit / std::max(rate_s, 1e-9))));
    }
    if (retry_s > 0) return {false, std::max(1, retry_s)};

    if (rpm_limit_ > 0) rpm_tokens_ = std::max(0.0, rpm_tokens_ - 1.0);
    if (tpm_limit_ > 0) tpm_tokens_ = std::max(0.0, tpm_tokens_ - need_tok);
    return {true, 0};
}

void RateLimiter::charge_completion(int completion_tokens) noexcept {
    if (completion_tokens <= 0) return;
    std::lock_guard lk(rate_mu_);
    if (tpm_limit_ <= 0) return;
    refill_locked(now_ms_locked());
    tpm_tokens_ = std::max(0.0, tpm_tokens_ - static_cast<double>(completion_tokens));
}

int RateLimiter::rpm_limit() const noexcept {
    std::lock_guard lk(rate_mu_);
    return rpm_limit_;
}

int RateLimiter::tpm_limit() const noexcept {
    std::lock_guard lk(rate_mu_);
    return tpm_limit_;
}

bool resolve_lora_path(const std::filesystem::path& canonical_lora_dir, std::string_view req_path,
                       std::filesystem::path& resolved_out, int& http_status_out,
                       std::string& err_out) {
    if (canonical_lora_dir.empty()) {
        http_status_out = 403;
        err_out = "LoRA admin loading is disabled (configure --lora-dir)";
        return false;
    }
    if (req_path.empty() || req_path.find('\0') != std::string_view::npos) {
        http_status_out = 400;
        err_out = "'path' must be a non-empty relative path";
        return false;
    }
    if (req_path.front() == '/' || req_path.front() == '\\' ||
        (req_path.size() >= 2 && req_path[1] == ':')) {
        http_status_out = 403;
        err_out = "absolute or drive-prefixed LoRA paths are forbidden";
        return false;
    }
    const std::filesystem::path rel = os::path_from_utf8(req_path);
    if (rel.is_absolute() || rel.has_root_directory() || rel.has_root_name()) {
        http_status_out = 403;
        err_out = "absolute or rooted LoRA paths are forbidden";
        return false;
    }
    const std::filesystem::path candidate = canonical_lora_dir / rel;
    std::error_code ec;
    const std::filesystem::path weak = std::filesystem::weakly_canonical(candidate, ec);
    if (ec || !is_path_within(canonical_lora_dir, weak)) {
        http_status_out = 403;
        err_out = "LoRA path escapes --lora-dir jail";
        return false;
    }
    const std::filesystem::path canon = std::filesystem::canonical(candidate, ec);
    if (ec) {
        http_status_out = 404;
        err_out = "LoRA path not found";
        return false;
    }
    if (!is_path_within(canonical_lora_dir, canon)) {
        http_status_out = 403;
        err_out = "LoRA path escapes --lora-dir jail";
        return false;
    }
    if (std::filesystem::is_regular_file(canon, ec)) {
        if (!has_safetensors_ext(canon)) {
            http_status_out = 400;
            err_out = "LoRA file must have .safetensors extension";
            return false;
        }
        if (!validate_safetensors_header(canon, err_out)) {
            http_status_out = 400;
            return false;
        }
        resolved_out = canon;
        return true;
    }
    if (std::filesystem::is_directory(canon, ec)) {
        const std::filesystem::path adapter_file = canon / "adapter_model.safetensors";
        const std::filesystem::path adapter_canon = std::filesystem::canonical(adapter_file, ec);
        if (ec) {
            http_status_out = 400;
            err_out = "PEFT directory missing adapter_model.safetensors";
            return false;
        }
        if (!is_path_within(canonical_lora_dir, adapter_canon) ||
            !std::filesystem::is_regular_file(adapter_canon, ec)) {
            http_status_out = 403;
            err_out = "PEFT adapter_model.safetensors escapes --lora-dir jail";
            return false;
        }
        if (!validate_safetensors_header(adapter_canon, err_out)) {
            http_status_out = 400;
            return false;
        }
        resolved_out = adapter_canon;
        return true;
    }
    http_status_out = 400;
    err_out = "LoRA path must be a .safetensors file or PEFT directory";
    return false;
}

Admin::Admin(AdminDeps deps) : deps_(std::move(deps)), limits_(deps_.initial_limits) {
    if (deps_.metrics) {
        deps_.metrics->set_runtime_limits(RuntimeLimitMetrics{
            limits_.max_queue,
            limits_.max_batch,
            limits_.max_connections,
            limits_.rpm_limit,
            limits_.tpm_limit,
        });
    }
}

RuntimeLimits Admin::limits() const {
    std::lock_guard lk(limits_mu_);
    return limits_;
}

HttpResponse Admin::fail(int status, std::string_view msg,
                         std::vector<std::pair<std::string, std::string>> hdrs, RejectReason reason,
                         const std::optional<std::string>& param) {
    if (deps_.metrics) deps_.metrics->record_rejection(status, reason);
    return make_json_response(status, error_body(status, msg, param), std::move(hdrs));
}

HttpResponse Admin::handle(const HttpRequest& req,
                           std::vector<std::pair<std::string, std::string>> hdrs) {
    if (req.body.size() > k_admin_max_body_bytes) {
        return fail(413, "admin request body exceeds 64 KiB limit", std::move(hdrs),
                    RejectReason::payload_too_large);
    }
    const std::string_view p = req.path;
    if (req.method == "GET") {
        if (p == "/admin/requests") return handle_requests_list(std::move(hdrs));
        if (p == "/admin/limits") return handle_get_limits(std::move(hdrs));
        return fail(404, "no admin route for GET " + req.path, std::move(hdrs),
                    RejectReason::not_found);
    }
    if (req.method == "PATCH") {
        if (p == "/admin/limits") return handle_patch_limits(req, std::move(hdrs));
        return fail(404, "no admin route for PATCH " + req.path, std::move(hdrs),
                    RejectReason::not_found);
    }
    if (req.method == "POST") {
        if (p == "/admin/drain") return handle_drain(req, std::move(hdrs));
        if (p == "/admin/resume") return handle_resume(std::move(hdrs));
        if (p == "/admin/cache/flush") return handle_cache_flush(req, std::move(hdrs));
        if (p == "/admin/cache/park") return handle_cache_park(req, std::move(hdrs));
        if (p == "/admin/models/load" || p == "/admin/models/unload" ||
            p == "/admin/models/sleep" || p == "/admin/models/wake") {
            return handle_model_op(req, std::move(hdrs));
        }
        if (p == "/admin/lora/load") return handle_lora_load(req, std::move(hdrs));
        if (p == "/admin/lora/unload") return handle_lora_unload(req, std::move(hdrs));
        static constexpr std::string_view k_req_pfx = "/admin/requests/";
        static constexpr std::string_view k_cancel_sfx = "/cancel";
        if (p.starts_with(k_req_pfx) && p.ends_with(k_cancel_sfx) &&
            p.size() > k_req_pfx.size() + k_cancel_sfx.size()) {
            const std::string_view id =
                p.substr(k_req_pfx.size(), p.size() - k_req_pfx.size() - k_cancel_sfx.size());
            return handle_request_cancel(id, std::move(hdrs));
        }
        return fail(404, "no admin route for POST " + req.path, std::move(hdrs),
                    RejectReason::not_found);
    }
    return fail(405, "method not allowed", std::move(hdrs), RejectReason::bad_request);
}

HttpResponse Admin::handle_drain(const HttpRequest& req,
                                 std::vector<std::pair<std::string, std::string>> hdrs) {
    Json body;
    std::string err;
    if (!parse_json_body(req.body, true, body, err, deps_.zdr)) {
        return fail(400, err, std::move(hdrs));
    }
    bool wait = false;
    double timeout_s = 30.0;
    if (const Json* w = find_non_null(body, "wait")) {
        if (!w->is_boolean()) return fail(400, "'wait' must be a boolean", std::move(hdrs));
        wait = w->get<bool>();
    }
    if (const Json* t = find_non_null(body, "timeout_s")) {
        if (!t->is_number() || t->is_boolean()) {
            return fail(400, "'timeout_s' must be a number", std::move(hdrs));
        }
        timeout_s = t->get<double>();
        if (!std::isfinite(timeout_s) || timeout_s < 0.0 || timeout_s > 300.0) {
            return fail(400, "'timeout_s' must be in [0, 300]", std::move(hdrs));
        }
    }
    const uint64_t epoch = deps_.enter_drain ? deps_.enter_drain() : 0;
    bool timed_out = false;
    if (wait && deps_.wait_drain) timed_out = deps_.wait_drain(epoch, timeout_s);
    const ServerPhase cur = deps_.get_phase ? deps_.get_phase() : ServerPhase::draining;
    const int inflight = deps_.in_flight_count ? deps_.in_flight_count() : 0;
    return make_json_response(
        200,
        Json{{"status", "ok"},
             {"phase", std::string(name_of(cur))},
             {"in_flight", inflight},
             {"timed_out", timed_out}},
        std::move(hdrs));
}

HttpResponse Admin::handle_resume(std::vector<std::pair<std::string, std::string>> hdrs) {
    if (!deps_.resume_from_drain || !deps_.resume_from_drain()) {
        return fail(409, "cannot resume server in current phase", std::move(hdrs),
                    RejectReason::conflict);
    }
    const ServerPhase cur = deps_.get_phase ? deps_.get_phase() : ServerPhase::ready;
    return make_json_response(200, Json{{"status", "ok"}, {"phase", std::string(name_of(cur))}},
                              std::move(hdrs));
}

HttpResponse Admin::handle_cache_flush(const HttpRequest& req,
                                       std::vector<std::pair<std::string, std::string>> hdrs) {
    Json body;
    std::string err;
    if (!parse_json_body(req.body, true, body, err, deps_.zdr)) {
        return fail(400, err, std::move(hdrs));
    }
    std::string model;
    if (const Json* m = find_non_null(body, "model")) {
        if (!m->is_string()) return fail(400, "'model' must be a string", std::move(hdrs));
        model = m->get<std::string>();
    }
    std::string tier_str = "all";
    if (const Json* t = find_non_null(body, "tier")) {
        if (!t->is_string()) return fail(400, "'tier' must be a string", std::move(hdrs));
        tier_str = parse::ascii_lower(parse::trim_ascii(t->get<std::string>()));
    }
    const auto mask = tier::parse_tier_mask(tier_str);
    if (!mask.has_value()) {
        return fail(400, "invalid tier (expected all, l1, l2, or l3)", std::move(hdrs),
                    RejectReason::bad_request, "tier");
    }
    const RouterResult r = deps_.router->clear_caches(model, *mask);
    if (!r.ok()) {
        const int code = map_router_status(r.error);
        const RejectReason rr =
            code == 404 ? RejectReason::unknown_model : RejectReason::internal_error;
        return fail(code, r.detail, std::move(hdrs), rr);
    }
    return make_json_response(
        200,
        Json{{"status", "ok"},
             {"model", model.empty() ? "all" : model},
             {"tier", tier_str}},
        std::move(hdrs));
}

HttpResponse Admin::handle_cache_park(const HttpRequest& req,
                                      std::vector<std::pair<std::string, std::string>> hdrs) {
    Json body;
    std::string err;
    if (!parse_json_body(req.body, true, body, err, deps_.zdr)) {
        return fail(400, err, std::move(hdrs));
    }
    std::string model;
    if (const Json* m = find_non_null(body, "model")) {
        if (!m->is_string()) return fail(400, "'model' must be a string", std::move(hdrs));
        model = m->get<std::string>();
    }
    std::size_t parked = 0;
    const RouterResult r = deps_.router->force_park_caches(model, &parked);
    if (!r.ok()) {
        const int code = map_router_status(r.error);
        const RejectReason rr =
            code == 404 ? RejectReason::unknown_model : RejectReason::internal_error;
        return fail(code, r.detail, std::move(hdrs), rr);
    }
    return make_json_response(
        200,
        Json{{"status", "ok"},
             {"model", model.empty() ? "all" : model},
             {"parked", parked}},
        std::move(hdrs));
}

HttpResponse Admin::handle_model_op(const HttpRequest& req,
                                    std::vector<std::pair<std::string, std::string>> hdrs) {
    Json body;
    std::string err;
    if (!parse_json_body(req.body, true, body, err, deps_.zdr)) {
        return fail(400, err, std::move(hdrs));
    }
    std::string target;
    if (const Json* m = find_non_null(body, "model")) {
        if (!m->is_string()) return fail(400, "'model' must be a string", std::move(hdrs));
        target = m->get<std::string>();
    }
    if (target.empty()) target = deps_.router->default_model_id();

    RouterResult r{};
    if (req.path == "/admin/models/load") r = deps_.router->load(target);
    else if (req.path == "/admin/models/unload") r = deps_.router->unload(target);
    else if (req.path == "/admin/models/sleep") r = deps_.router->sleep(target);
    else if (req.path == "/admin/models/wake") r = deps_.router->wake(target);
    if (!r.ok()) {
        const int code = map_router_status(r.error);
        const RejectReason rr = code == 404   ? RejectReason::unknown_model
                                : code == 409 ? RejectReason::conflict
                                : code == 400 ? RejectReason::bad_request
                                              : RejectReason::internal_error;
        return fail(code, r.detail, std::move(hdrs), rr);
    }
    const auto snap = deps_.router->find(target);
    const std::string st = snap.has_value() ? std::string(name_of(snap->state)) : "unknown";
    return make_json_response(
        200, Json{{"status", "ok"}, {"model", target}, {"state", st}}, std::move(hdrs));
}

HttpResponse Admin::handle_lora_load(const HttpRequest& req,
                                     std::vector<std::pair<std::string, std::string>> hdrs) {
    if (deps_.canonical_lora_dir.empty()) {
        return fail(403, "LoRA admin loading is disabled (configure --lora-dir)", std::move(hdrs),
                    RejectReason::forbidden);
    }
    Json body;
    std::string err;
    if (!parse_json_body(req.body, false, body, err, deps_.zdr)) {
        return fail(400, err, std::move(hdrs));
    }
    std::string model;
    if (const Json* m = find_non_null(body, "model")) {
        if (!m->is_string()) return fail(400, "'model' must be a string", std::move(hdrs));
        model = m->get<std::string>();
    }
    if (model.empty()) model = deps_.router->default_model_id();
    if (!deps_.router->has_model(model)) {
        return fail(404, "unknown model '" + model + "'", std::move(hdrs),
                    RejectReason::unknown_model);
    }

    const Json* id_f = find_non_null(body, "adapter_id");
    const Json* path_f = find_non_null(body, "path");
    if (!id_f || !id_f->is_string() || id_f->get<std::string>().empty()) {
        return fail(400, "'adapter_id' must be a non-empty string", std::move(hdrs));
    }
    if (!path_f || !path_f->is_string()) {
        return fail(400, "'path' must be a string", std::move(hdrs));
    }
    double strength = 1.0;
    if (const Json* sf = find_non_null(body, "strength")) {
        if (!sf->is_number() || sf->is_boolean()) {
            return fail(400, "'strength' must be a finite number", std::move(hdrs));
        }
        strength = sf->get<double>();
    }
    if (!std::isfinite(strength) || strength < -10.0 || strength > 10.0) {
        return fail(400, "'strength' must be finite and in [-10, 10]", std::move(hdrs));
    }

    std::filesystem::path resolved;
    int path_status = 400;
    if (!resolve_lora_path(deps_.canonical_lora_dir, path_f->get<std::string>(), resolved,
                           path_status, err)) {
        const RejectReason rr = path_status == 403   ? RejectReason::forbidden
                                : path_status == 404 ? RejectReason::not_found
                                                     : RejectReason::bad_request;
        return fail(path_status, err, std::move(hdrs), rr);
    }
    if (!validate_safetensors_header(resolved, err)) {
        return fail(400, err, std::move(hdrs));
    }

    const std::string adapter_id = id_f->get<std::string>();
    std::vector<LoraAdapterSpec> loras = deps_.router->configured_loras(model);
    for (const LoraAdapterSpec& existing : loras) {
        if (existing.id == adapter_id) {
            return fail(409, "duplicate adapter_id '" + adapter_id + "'", std::move(hdrs),
                        RejectReason::conflict);
        }
    }
    loras.push_back(LoraAdapterSpec{
        .id = adapter_id,
        .path = resolved,
        .strength = static_cast<float>(strength),
        .mode = LoraMode::folded,
    });
    const RouterResult r = deps_.router->reload_with_loras(model, std::move(loras));
    if (!r.ok()) {
        return fail(map_router_status(r.error), r.detail, std::move(hdrs),
                    RejectReason::internal_error);
    }
    return make_json_response(
        200, Json{{"status", "ok"}, {"model", model}, {"adapter_id", adapter_id}},
        std::move(hdrs));
}

HttpResponse Admin::handle_lora_unload(const HttpRequest& req,
                                       std::vector<std::pair<std::string, std::string>> hdrs) {
    if (deps_.canonical_lora_dir.empty()) {
        return fail(403, "LoRA admin unloading is disabled (configure --lora-dir)", std::move(hdrs),
                    RejectReason::forbidden);
    }
    Json body;
    std::string err;
    if (!parse_json_body(req.body, false, body, err, deps_.zdr)) {
        return fail(400, err, std::move(hdrs));
    }
    std::string model;
    if (const Json* m = find_non_null(body, "model")) {
        if (!m->is_string()) return fail(400, "'model' must be a string", std::move(hdrs));
        model = m->get<std::string>();
    }
    if (model.empty()) model = deps_.router->default_model_id();
    if (!deps_.router->has_model(model)) {
        return fail(404, "unknown model '" + model + "'", std::move(hdrs),
                    RejectReason::unknown_model);
    }
    const Json* id_f = find_non_null(body, "adapter_id");
    if (!id_f || !id_f->is_string() || id_f->get<std::string>().empty()) {
        return fail(400, "'adapter_id' must be a non-empty string", std::move(hdrs));
    }
    const std::string adapter_id = id_f->get<std::string>();
    std::vector<LoraAdapterSpec> loras = deps_.router->configured_loras(model);
    const std::size_t before = loras.size();
    loras.erase(std::remove_if(loras.begin(), loras.end(),
                               [&](const LoraAdapterSpec& l) { return l.id == adapter_id; }),
                loras.end());
    if (loras.size() == before) {
        return fail(404, "unknown adapter_id '" + adapter_id + "'", std::move(hdrs),
                    RejectReason::not_found);
    }
    const RouterResult r = deps_.router->reload_with_loras(model, std::move(loras));
    if (!r.ok()) {
        return fail(map_router_status(r.error), r.detail, std::move(hdrs),
                    RejectReason::internal_error);
    }
    return make_json_response(
        200, Json{{"status", "ok"}, {"model", model}, {"adapter_id", adapter_id}},
        std::move(hdrs));
}

HttpResponse Admin::handle_requests_list(std::vector<std::pair<std::string, std::string>> hdrs) {
    Json arr = Json::array();
    for (const JobSnapshot& s : deps_.router->in_flight_requests()) {
        const std::string proto =
            deps_.protocol_for_job ? deps_.protocol_for_job(s.job_id) : std::string();
        arr.push_back(Json{
            {"job_id", s.job_id},
            {"request_id", s.request_id},
            {"trace_id", s.trace_id},
            {"model", s.model_id},
            {"protocol", proto},
            {"phase", s.phase},
            {"prompt_tokens", s.prompt_tokens},
            {"reused_tokens", s.reused_tokens},
            {"prefill_done", s.prefill_done},
            {"prefill_total", s.prefill_total},
            {"generated_tokens", s.generated_tokens},
            {"elapsed_s", s.elapsed_s},
            {"queue_wait_s", s.queue_wait_s},
            {"tok_s", s.tok_s},
            {"cancel_requested", s.cancel_requested},
        });
    }
    return make_json_response(200, Json{{"requests", std::move(arr)}}, std::move(hdrs));
}

HttpResponse Admin::handle_request_cancel(std::string_view id,
                                          std::vector<std::pair<std::string, std::string>> hdrs) {
    if (!deps_.router->cancel_request(id, CancelReason::admin_cancel)) {
        return fail(404, "request not found: " + std::string(id), std::move(hdrs),
                    RejectReason::not_found);
    }
    return make_json_response(200, Json{{"status", "cancelled"}, {"id", std::string(id)}},
                              std::move(hdrs));
}

HttpResponse Admin::handle_get_limits(std::vector<std::pair<std::string, std::string>> hdrs) {
    std::lock_guard lk(limits_mu_);
    return make_json_response(200, limits_to_json(limits_), std::move(hdrs));
}

HttpResponse Admin::handle_patch_limits(const HttpRequest& req,
                                        std::vector<std::pair<std::string, std::string>> hdrs) {
    Json body;
    std::string err;
    if (!parse_json_body(req.body, false, body, err, deps_.zdr)) {
        return fail(400, err, std::move(hdrs));
    }
    static const std::unordered_set<std::string> k_allowed = {
        "max_queue", "max_batch", "max_connections", "rpm_limit", "tpm_limit",
    };
    for (const auto& [k, _] : body.items()) {
        if (!k_allowed.contains(k)) {
            return fail(400, "unknown limit field: " + k, std::move(hdrs),
                        RejectReason::bad_request, k);
        }
    }

    std::lock_guard lk(limits_mu_);
    RuntimeLimits cand = limits_;
    const int max_supported_batch = deps_.router->active_max_batch();
    if (!parse_strict_int(body, "max_queue", 0, 4096, cand.max_queue, err) ||
        !parse_strict_int(body, "max_connections", 1, 65536, cand.max_connections, err) ||
        !parse_strict_int(body, "rpm_limit", 0, 10000000, cand.rpm_limit, err) ||
        !parse_strict_int(body, "tpm_limit", 0, 1000000000, cand.tpm_limit, err)) {
        return fail(400, err, std::move(hdrs));
    }
    if (body.contains("max_batch")) {
        if (!parse_strict_int(body, "max_batch", 1, max_supported_batch, cand.max_batch, err)) {
            return fail(400, err, std::move(hdrs), RejectReason::bad_request, "max_batch");
        }
        if (!deps_.router->set_max_batch_limit(cand.max_batch)) {
            return fail(400, "engine rejected requested max_batch", std::move(hdrs),
                        RejectReason::bad_request, "max_batch");
        }
    }
    if (cand.max_queue != limits_.max_queue) deps_.router->set_max_queue(cand.max_queue);
    if (cand.max_connections != limits_.max_connections && deps_.set_max_connections) {
        deps_.set_max_connections(cand.max_connections);
    }
    if ((cand.rpm_limit != limits_.rpm_limit || cand.tpm_limit != limits_.tpm_limit) &&
        deps_.rate_limiter) {
        deps_.rate_limiter->set_limits(cand.rpm_limit, cand.tpm_limit);
    }
    limits_ = cand;
    if (deps_.metrics) {
        deps_.metrics->set_runtime_limits(RuntimeLimitMetrics{
            limits_.max_queue,
            limits_.max_batch,
            limits_.max_connections,
            limits_.rpm_limit,
            limits_.tpm_limit,
        });
    }
    return make_json_response(200, limits_to_json(limits_), std::move(hdrs));
}

}  // namespace seppia::serve
