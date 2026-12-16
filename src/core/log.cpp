#include "core/log.h"

#include "core/check.h"
#include "core/os.h"
#include "core/parse.h"

#include <nlohmann/json.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>

namespace seppia::log {
namespace {

constexpr std::size_t k_ring_capacity = 512;

thread_local const LogContext* t_current_ctx = nullptr;

struct RingState {
    std::mutex mu;
    std::deque<Entry> entries;
    uint64_t next_seq = 1;
};

RingState& ring_state() {
    static RingState st;
    return st;
}

struct SinkState {
    std::mutex mu;
    Sink sink;
    EntrySink entry_sink;
    std::atomic<bool> echo{true};
    std::atomic<uint8_t> fmt{static_cast<uint8_t>(Format::text)};
    std::atomic<bool> zdr{false};
};

SinkState& sink_state() {
    static SinkState st;
    return st;
}

std::mutex& stderr_mutex() {
    static std::mutex mu;
    return mu;
}

bool is_token_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9') ||
           c == '-' || c == '_' || c == '.' || c == '+' || c == '/' || c == '=';
}

bool match_icase_at(std::string_view s, std::size_t pos, std::string_view pat) noexcept {
    if (pos + pat.size() > s.size()) return false;
    return parse::iequals_ascii(s.substr(pos, pat.size()), pat);
}

std::size_t skip_spaces(std::string_view s, std::size_t pos) noexcept {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
    return pos;
}

std::string redact_secrets(std::string_view msg) {
    std::string out;
    out.reserve(msg.size());
    std::size_t i = 0;
    while (i < msg.size()) {
        if (match_icase_at(msg, i, "[json.exception.")) {
            const std::size_t close = msg.find(']', i);
            if (close != std::string_view::npos) {
                out.append(msg.data() + i, close - i + 1);
                out += " (redacted)";
            } else {
                out += "[json.exception] (redacted)";
            }
            return out;
        }
        if (match_icase_at(msg, i, "bearer") && i + 6 < msg.size() &&
            (msg[i + 6] == ' ' || msg[i + 6] == '\t')) {
            out.append(msg.data() + i, 6);
            out += " [REDACTED]";
            i = skip_spaces(msg, i + 6);
            while (i < msg.size() && is_token_char(msg[i])) ++i;
            continue;
        }
        if (i + 3 < msg.size() && msg[i] == 's' && msg[i + 1] == 'k' &&
            (msg[i + 2] == '-' || msg[i + 2] == '_') && is_token_char(msg[i + 3]) &&
            (i == 0 || !is_token_char(msg[i - 1]))) {
            out += "[REDACTED]";
            i += 3;
            while (i < msg.size() && is_token_char(msg[i])) ++i;
            continue;
        }
        static constexpr std::array<std::string_view, 4> k_hdrs = {
            "x-api-key",
            "x-admin-key",
            "authorization",
            "cookie",
        };
        bool matched_hdr = false;
        for (const std::string_view hdr : k_hdrs) {
            if (!match_icase_at(msg, i, hdr)) continue;
            const std::size_t sep = skip_spaces(msg, i + hdr.size());
            if (sep >= msg.size() || (msg[sep] != ':' && msg[sep] != '=')) continue;
            out.append(msg.data() + i, sep - i + 1);
            out += " [REDACTED]";
            i = skip_spaces(msg, sep + 1);
            const bool is_cookie = (hdr == "cookie");
            while (i < msg.size() && msg[i] != '\r' && msg[i] != '\n' &&
                   (is_cookie || (msg[i] != ' ' && msg[i] != ',' && msg[i] != ';' &&
                                  msg[i] != '"' && msg[i] != '\''))) {
                ++i;
            }
            matched_hdr = true;
            break;
        }
        if (matched_hdr) continue;
        out.push_back(msg[i++]);
    }
    return out;
}

Entry make_entry(std::string_view level, std::string_view message) {
    const std::string cleaned = is_zdr() ? redact_secrets(message) : std::string(message);
    Entry entry;
    entry.time = os::local_time_hms_ms();
    entry.ts_utc = os::utc_time_iso8601_ms();
    entry.level = std::string(level);
    entry.message = cleaned;
    if (const LogContext* ctx = t_current_ctx) {
        entry.request_id = std::string(ctx->request_id);
        entry.trace_id = std::string(ctx->trace_id);
        entry.span_id = std::string(ctx->span_id);
        entry.model = std::string(ctx->model);
    }
    {
        auto& st = ring_state();
        std::lock_guard lock(st.mu);
        entry.seq = st.next_seq++;
        if (st.entries.size() >= k_ring_capacity) st.entries.pop_front();
        st.entries.push_back(entry);
    }
    EntrySink esink;
    {
        auto& sst = sink_state();
        std::lock_guard lk(sst.mu);
        esink = sst.entry_sink;
    }
    if (esink) {
        try {
            esink(entry);
        } catch (...) {
        }
    }
    return entry;
}

void write_json_stderr(const Entry& entry) {
    nlohmann::ordered_json j{
        {"ts", entry.ts_utc},
        {"level", entry.level},
        {"msg", entry.message},
    };
    if (!entry.request_id.empty()) j["request_id"] = entry.request_id;
    if (!entry.trace_id.empty()) j["trace_id"] = entry.trace_id;
    if (!entry.span_id.empty()) j["span_id"] = entry.span_id;
    if (!entry.model.empty()) j["model"] = entry.model;
    std::string line = j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    line += '\n';
    std::lock_guard lk(stderr_mutex());
    std::fwrite(line.data(), 1, line.size(), stderr);
    std::fflush(stderr);
}

spdlog::level::level_enum to_spdlog(Level level) noexcept {
    switch (level) {
        case Level::trace: return spdlog::level::trace;
        case Level::debug: return spdlog::level::debug;
        case Level::info:  return spdlog::level::info;
        case Level::warn:  return spdlog::level::warn;
        case Level::error: return spdlog::level::err;
        case Level::off:   return spdlog::level::off;
    }
    SEPPIA_UNREACHABLE();
}

}  // namespace

ScopedContext::ScopedContext(LogContext ctx)
    : request_id_(ctx.request_id),
      trace_id_(ctx.trace_id),
      span_id_(ctx.span_id),
      model_(ctx.model),
      ctx_{request_id_, trace_id_, span_id_, model_},
      prev_(t_current_ctx) {
    t_current_ctx = &ctx_;
}

ScopedContext::~ScopedContext() noexcept { t_current_ctx = prev_; }

const LogContext* current_context() noexcept { return t_current_ctx; }

void init(Level level) {
    static std::once_flag once;
    std::call_once(once, [] {
        auto logger = spdlog::stderr_color_mt("seppia");
        logger->set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
        spdlog::set_default_logger(std::move(logger));
    });
    set_level(level);
}

void set_format(Format fmt) noexcept {
    sink_state().fmt.store(static_cast<uint8_t>(fmt), std::memory_order_release);
}

Format format() noexcept {
    return static_cast<Format>(sink_state().fmt.load(std::memory_order_acquire));
}

void set_zdr(bool enabled) noexcept {
    sink_state().zdr.store(enabled, std::memory_order_release);
}

bool is_zdr() noexcept { return sink_state().zdr.load(std::memory_order_acquire); }

void set_level(Level level) { spdlog::set_level(to_spdlog(level)); }

void set_sink(Sink sink) {
    auto& st = sink_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.sink = std::move(sink);
}

void set_entry_sink(EntrySink sink) {
    auto& st = sink_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.entry_sink = std::move(sink);
}

void set_console_echo(bool enabled) { sink_state().echo.store(enabled, std::memory_order_release); }

std::string sanitize_error_for_log(std::string_view msg) { return redact_secrets(msg); }

void emit(std::string_view word, std::string_view fields) {
    std::string line(word);
    if (!fields.empty()) {
        line += ' ';
        line += fields;
    }
    const Entry entry = make_entry("info", line);

    Sink legacy_sink;
    bool echo = true;
    {
        auto& st = sink_state();
        std::lock_guard<std::mutex> lk(st.mu);
        legacy_sink = st.sink;
        echo = st.echo.load(std::memory_order_acquire);
    }
    if (legacy_sink) {
        try {
            legacy_sink(word, fields);
        } catch (...) {
        }
    }
    if (!echo) return;

    if (format() == Format::json) {
        write_json_stderr(entry);
        return;
    }
    std::string out = entry.message;
    out += '\n';
    std::lock_guard lk(stderr_mutex());
    std::fwrite(out.data(), 1, out.size(), stderr);
}

void progress(std::string_view word, std::string_view fields) {
    Sink legacy_sink;
    {
        auto& st = sink_state();
        std::lock_guard<std::mutex> lk(st.mu);
        legacy_sink = st.sink;
    }
    if (legacy_sink) {
        try {
            legacy_sink(word, fields);
        } catch (...) {
        }
    }
}

void info(std::string_view msg) {
    const Entry entry = make_entry("info", msg);
    if (!sink_state().echo.load(std::memory_order_acquire)) return;
    if (format() == Format::json) {
        write_json_stderr(entry);
        return;
    }
    spdlog::info("{}", entry.message);
}

void warn(std::string_view msg) {
    const Entry entry = make_entry("warn", msg);
    if (!sink_state().echo.load(std::memory_order_acquire)) return;
    if (format() == Format::json) {
        write_json_stderr(entry);
        return;
    }
    spdlog::warn("{}", entry.message);
}

void error(std::string_view msg) {
    const Entry entry = make_entry("error", msg);
    if (!sink_state().echo.load(std::memory_order_acquire)) return;
    if (format() == Format::json) {
        write_json_stderr(entry);
        return;
    }
    spdlog::error("{}", entry.message);
}

void record(std::string_view level, std::string_view msg) { (void)make_entry(level, msg); }

std::vector<Entry> recent(std::size_t max_entries) {
    auto& st = ring_state();
    std::lock_guard lock(st.mu);
    const std::size_t count = std::min(max_entries, st.entries.size());
    const std::size_t start = st.entries.size() - count;
    return std::vector<Entry>(st.entries.begin() + static_cast<std::ptrdiff_t>(start),
                              st.entries.end());
}

void clear_recent() {
    auto& st = ring_state();
    std::lock_guard lock(st.mu);
    st.entries.clear();
}

}  // namespace seppia::log
