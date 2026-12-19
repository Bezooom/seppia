#include "cli/args.h"

#include "core/os.h"
#include "core/parse.h"
#include "serve/auth.h"
#include "serve/i18n.h"
#include "serve/protocol.h"
#include "text/grammar.h"

#include <cctype>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::cli {
namespace {

bool one_of(std::string_view value, std::initializer_list<std::string_view> choices) {
    const std::string lower = parse::ascii_lower(value);
    for (std::string_view c : choices) {
        if (lower == c) return true;
    }
    return false;
}

bool is_signed_int_token(std::string_view value) {
    if (value.empty()) return false;
    std::size_t i = 0;
    if (value[0] == '+' || value[0] == '-') {
        if (value.size() == 1) return false;
        i = 1;
    }
    for (; i < value.size(); ++i) {
        if (value[i] < '0' || value[i] > '9') return false;
    }
    return true;
}

void check_range(double v, double lo, double hi, const char* msg) {
    if (!std::isfinite(v) || v < lo || v > hi) throw std::invalid_argument(msg);
}

void add_admin_and_obs_flags(ArgParser& ap, ServeFlags& f) {
    ap.option("--admin-api-key", "KEY", "require this key on /admin/* routes (Header-only)",
              &f.admin_api_key);
    ap.option("--admin-api-key-file", "PATH", "read admin key from file (out of process list)",
              &f.admin_api_key_file);
    ap.exclusive({"--admin-api-key", "--admin-api-key-file"});
    ap.advanced_flag("--unsafe-admin-no-auth",
                     "explicitly allow non-loopback --admin-host with no admin key",
                     &f.unsafe_admin_no_auth);
    ap.option("--stats-history", "N", "rolling telemetry history samples [0..4096] (default: 240)",
              &f.stats_history);
    ap.option("--lora-dir", "DIR", "jailed base directory for dynamic /admin/lora/load adapters",
              &f.lora_dir);
    ap.option("--log-format", "FMT", "stderr log format: text or json (default: text)",
              &f.log_format, {"text", "json"});
    ap.option("--lang", "LOCALE", "UI/HUD locale: auto, en, zh-CN, zh-TW, ja, ko, fr, de, es",
              &f.lang);
    ap.option("--rpm-limit", "N", "global requests-per-minute cap (default: 0 = unlimited)",
              &f.rpm_limit);
    ap.option("--tpm-limit", "N", "global prompt tokens-per-minute cap (default: 0 = unlimited)",
              &f.tpm_limit);
}

void check_admin_and_obs_flags(const ArgParser& ap, const ServeFlags& f) {
    if (f.stats_history < 0 || f.stats_history > 4096) {
        throw std::invalid_argument("--stats-history must be in [0, 4096]");
    }
    if (f.rpm_limit < 0) throw std::invalid_argument("--rpm-limit must be >= 0");
    if (f.tpm_limit < 0) throw std::invalid_argument("--tpm-limit must be >= 0");
    const std::string lf = parse::ascii_lower(parse::trim_ascii(f.log_format));
    if (lf != "text" && lf != "json") {
        throw std::invalid_argument("--log-format must be 'text' or 'json'");
    }
    const std::string_view lang_sv = parse::trim_ascii(f.lang);
    if (!lang_sv.empty() && parse::ascii_lower(lang_sv) != "auto") {
        if (serve::match_locale(lang_sv).empty()) {
            throw std::invalid_argument("unsupported --lang locale: " + std::string(lang_sv));
        }
    }
    if (ap.given("--admin-api-key") && parse::trim_ascii(f.admin_api_key).empty()) {
        throw std::invalid_argument("--admin-api-key must not be empty");
    }
    if (f.admin_api_key.find_first_of("\r\n") != std::string::npos) {
        throw std::invalid_argument("--admin-api-key must not contain CR or LF");
    }
    if (!f.lora_dir.empty()) {
        std::error_code ec;
        const std::filesystem::path p = os::path_from_utf8(f.lora_dir);
        if (!std::filesystem::exists(p, ec) || !std::filesystem::is_directory(p, ec)) {
            throw std::invalid_argument("--lora-dir must be an existing directory: " + f.lora_dir);
        }
    }
}

}  // namespace

void add_flags(ArgParser& ap, ServeFlags& f) {
    add_engine_flags(ap, f.engine);
    ap.section("serve options");
    ap.option("--host", "ADDR", "address to bind (default: 127.0.0.1)", &f.host);
    ap.option("--port", "PORT", "port to listen on (default: 8003)", &f.port);
    ap.option("--listen", "HOST:PORT", "combined host:port or [ipv6]:port listen address", &f.listen);
    ap.exclusive({"--listen", "--host"});
    ap.exclusive({"--listen", "--port"});
    ap.option("--admin-host", "ADDR", "address for isolated admin/HUD/metrics listener (default: 127.0.0.1)",
              &f.admin_host);
    ap.option("--admin-port", "PORT", "isolated port for admin/HUD/metrics routes (default: 0 = shared)",
              &f.admin_port);
    ap.option("--api-key", "KEY", "require this key on protected API/admin routes (default: no auth)",
              &f.api_key);
    ap.option("--api-key-file", "PATH", "read the key from a file, keeping it out of the process list",
              &f.api_key_file);
    ap.exclusive({"--api-key", "--api-key-file"});
    add_admin_and_obs_flags(ap, f);
    ap.option("--model", "ID=PATH[:cards=0]", "repeatable multi-model catalog entry", &f.models);
    ap.option("--models-config", "JSON", "JSON catalog file describing multiple models", &f.models_config);
    ap.option("--models-preset", "INI",
              "llama.cpp-style INI preset: one [section] per model, [*] for shared options "
              "(env: SEPPIA_MODELS_PRESET)",
              &f.models_preset);
    ap.option("--max-loaded-models", "N", "maximum simultaneously loaded models (default: 1)",
              &f.max_loaded_models);
    ap.option("--model-cache", "SIZE|off",
              "Linux VMM RAM parking budget for evicted models (unit required, default: off)",
              &f.model_cache);
    ap.option("--queue-timeout-s", "S", "max wait seconds for queued model swap (default: 60)",
              &f.queue_timeout_s);
    ap.option("--drain-timeout-s", "S", "graceful shutdown drain timeout in seconds (default: 30)",
              &f.drain_timeout_s);
    ap.advanced_option("--max-connections", "N", "maximum concurrent TCP connections (default: 1024)",
                       &f.max_connections);
    ap.advanced_option("--max-queue", "N", "waiting requests allowed behind active job (default: 64)",
                       &f.max_queue);
    ap.flag("--zdr", "zero data retention: disable request logging and KV disk cache", &f.zdr);
    ap.advanced_option("--max-model-len", "N", "override API context limit", &f.max_model_len);
    ap.option("--model-id", "NAME", "model name reported by API", &f.model_id);
    ap.option("--log-level", "LEVEL", "TRACE, DEBUG, INFO, WARN, ERROR, OFF (default: INFO)", &f.log_level);
    ap.advanced_toggle("--banner", "on|off", "startup banner and load progress HUD (default: on)",
                       &f.banner, "on", is_toggle_token);
    ap.alias("--no-banner", "--banner", "off");
    ap.flag("--hud", "live console panel instead of per-request log lines", &f.hud);
    ap.option("--cors-origin", "ORIGIN", "CORS Access-Control-Allow-Origin (default: *, 'off' to disable)",
              &f.cors_origin);
    ap.option("--temperature", "F", "default sampling temperature [0, 2]", &f.temperature);
    ap.option("--top-p", "F", "default nucleus sampling top_p (0, 1]", &f.top_p);
    ap.option("--top-k", "N", "default top_k (0 = off)", &f.top_k);
    ap.option("--min-p", "F", "default min_p [0, 1] (0 = off)", &f.min_p);
    ap.option("--presence-penalty", "F", "default presence_penalty [-2, 2]", &f.presence_penalty);
    ap.option("--frequency-penalty", "F", "default frequency_penalty [-2, 2]", &f.frequency_penalty);
    ap.option("--repeat-penalty", "F", "default repeat_penalty (> 0, 1 = off)", &f.repeat_penalty);
    ap.option("--repeat-last-n", "N", "default repeat_last_n (-1 = prompt+gen, 0 = all gen, >0 = window)",
              &f.repeat_last_n);
    ap.toggle("--structured-outputs", "on|off",
              "enforce response_format JSON schemas via XGrammar (default: on)",
              &f.structured_outputs_opt, "on", is_toggle_token);
    ap.alias("--no-structured-outputs", "--structured-outputs", "off");
    ap.option("--default-effort", "LEVEL",
              "default reasoning_effort when omitted by request: none/off, minimal, low, medium, "
              "high, xhigh, max",
              &f.default_effort);
    ap.option("--thinking-max-tokens", "N",
              "hard cap on thinking tokens when request omits thinking_budget_tokens "
              "(default: 0 = off)",
              &f.thinking_max_tokens);
    ap.option("--thinking-answer-reserve", "N",
              "tokens reserved for final answer when thinking is enabled (default: 512, 0 = off)",
              &f.thinking_answer_reserve_tokens);
    ap.toggle("--thinking-loop-guard", "off|on|N",
              "force-close thinking on repeated N-gram [8, 128] (default: on = 32, off/0 disables)",
              &f.thinking_loop_guard_opt, "on", [](std::string_view v) {
                  return one_of(v, {"off", "on", "true", "false"}) || is_signed_int_token(v);
              });
    ap.alias("--no-thinking-loop-guard", "--thinking-loop-guard", "off");
    ap.option("--thinking-close-note", "TEXT",
              "text inserted before </think> on thinking budget close (\"\" for raw </think>)",
              &f.thinking_close_note);
    ap.option("--thinking-loop-note", "TEXT",
              "text inserted before </think> on thinking loop close (\"\" for raw </think>)",
              &f.thinking_loop_note);
    ap.advanced_option("--image-max-tokens", "N", "max tokens (40x40 tiles) per single image (default: 4096)",
                       &f.image_max_tokens);
    ap.advanced_option("--max-images", "N", "max images per request; extras omitted with a note (default: 16)",
                       &f.max_images);
    ap.advanced_option("--max-image-tokens", "N",
                       "max total image tokens across all images in a request (default: 32768)",
                       &f.max_image_tokens);
}

void check_flags(const ArgParser& ap, const ServeFlags& f, int max_single_image_tokens) {
    if (f.image_max_tokens < 1 || f.image_max_tokens > max_single_image_tokens || f.max_images < 0 ||
        f.max_image_tokens < 0) {
        throw std::invalid_argument("invalid image limits");
    }
    if (f.max_model_len < 0) throw std::invalid_argument("--max-model-len must be >= 0");
    if (f.cors_origin.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
        throw std::invalid_argument("--cors-origin must not contain CR, LF, or NUL");
    }
    if (ap.given("--temperature")) check_range(f.temperature, 0.0, 2.0, "--temperature must be in [0, 2]");
    if (ap.given("--top-p") && !(f.top_p > 0.0 && f.top_p <= 1.0)) {
        throw std::invalid_argument("--top-p must be in (0, 1]");
    }
    if (ap.given("--top-k") && f.top_k < 0) throw std::invalid_argument("--top-k must be >= 0 (0 = off)");
    if (ap.given("--min-p")) check_range(f.min_p, 0.0, 1.0, "--min-p must be in [0, 1]");
    if (ap.given("--presence-penalty")) {
        check_range(f.presence_penalty, -2.0, 2.0, "--presence-penalty must be in [-2, 2]");
    }
    if (ap.given("--frequency-penalty")) {
        check_range(f.frequency_penalty, -2.0, 2.0, "--frequency-penalty must be in [-2, 2]");
    }
    if (ap.given("--repeat-penalty") && !(f.repeat_penalty > 0.0 && std::isfinite(f.repeat_penalty))) {
        throw std::invalid_argument("--repeat-penalty must be > 0");
    }
    if (ap.given("--repeat-last-n") && f.repeat_last_n < -1) {
        throw std::invalid_argument("--repeat-last-n must be >= -1");
    }
    if (f.max_queue < 0 || f.port < 0 || f.port > 65535) {
        throw std::invalid_argument("invalid --port or --max-queue");
    }
    if (f.admin_port < 0 || f.admin_port > 65535) {
        throw std::invalid_argument("--admin-port must be in [0, 65535]");
    }
    if (!f.listen.empty()) (void)parse_listen_addr(f.listen);
    if (f.max_connections < 1) throw std::invalid_argument("--max-connections must be >= 1");
    if (f.max_loaded_models < 1) throw std::invalid_argument("--max-loaded-models must be >= 1");
    if (!(f.queue_timeout_s > 0.0) || !std::isfinite(f.queue_timeout_s)) {
        throw std::invalid_argument("--queue-timeout-s must be > 0");
    }
    if (f.drain_timeout_s < 0.0 || !std::isfinite(f.drain_timeout_s)) {
        throw std::invalid_argument("--drain-timeout-s must be >= 0");
    }
    if (!f.engine.model.empty() && (!f.models.empty() || !f.models_config.empty())) {
        throw std::invalid_argument("positional MODEL cannot be combined with --model or --models-config");
    }
    if (!f.model_cache.empty()) (void)parse_model_cache_bytes(f.model_cache);
    (void)parse_toggle_bool("--structured-outputs", f.structured_outputs_opt);
    (void)parse_toggle_bool("--banner", f.banner);
    if (ap.given("--default-effort") && parse::trim_ascii(f.default_effort).empty()) {
        throw std::invalid_argument("--default-effort must not be empty");
    }
    (void)serve::normalize_default_effort(f.default_effort);
    if (f.thinking_max_tokens < 0) {
        throw std::invalid_argument("--thinking-max-tokens must be >= 0");
    }
    if (f.thinking_answer_reserve_tokens < 0) {
        throw std::invalid_argument("--thinking-answer-reserve must be >= 0");
    }
    (void)parse_thinking_loop_guard(f.thinking_loop_guard_opt);
    check_admin_and_obs_flags(ap, f);
}

std::pair<std::string, int> parse_listen_addr(std::string_view addr) {
    const std::string_view trimmed = parse::trim_ascii(addr);
    if (trimmed.empty()) throw std::invalid_argument("--listen requires <host:port>");
    std::string host;
    std::string_view port_sv;
    if (trimmed.front() == '[') {
        const std::size_t close = trimmed.find(']');
        if (close == std::string_view::npos || close + 2 > trimmed.size() ||
            trimmed[close + 1] != ':') {
            throw std::invalid_argument("--listen IPv6 address must be [host]:port");
        }
        host = std::string(trimmed.substr(1, close - 1));
        port_sv = trimmed.substr(close + 2);
    } else {
        const std::size_t colon = trimmed.rfind(':');
        if (colon == std::string_view::npos) {
            throw std::invalid_argument("--listen requires <host:port>");
        }
        host = std::string(trimmed.substr(0, colon));
        port_sv = trimmed.substr(colon + 1);
    }
    if (host.empty()) host = "0.0.0.0";
    const int port = parse::number<int>("--listen", trimmed, port_sv);
    if (port < 0 || port > 65535) throw std::invalid_argument("--listen port must be in 0..65535");
    return {std::move(host), port};
}

std::size_t parse_model_cache_bytes(std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail("--model-cache", spec, "empty model cache budget");
    if (lower == "off" || lower == "none" || lower == "0") return 0;
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail("--model-cache", spec,
                    "explicit unit suffix required (e.g. 512M, 4G, 16GiB, or off)");
    }
    return parse::bytes("--model-cache", spec);
}

int parse_thinking_loop_guard(std::string_view value) {
    const std::string_view trimmed = parse::trim_ascii(value);
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower == "off" || lower == "false") return 0;
    if (lower == "on" || lower == "true") return text::k_default_thinking_loop_ngram_tokens;
    const int n = parse::number<int>("--thinking-loop-guard", value, trimmed);
    if (n == 0) return 0;
    if (n < text::k_min_thinking_loop_ngram_tokens || n > text::k_max_thinking_loop_ngram_tokens) {
        throw std::invalid_argument("--thinking-loop-guard must be 'off', 'on', 0, or in [8, 128]");
    }
    return n;
}

}  // namespace seppia::cli
