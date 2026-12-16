#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::log {

enum class Level : uint8_t {
    trace,
    debug,
    info,
    warn,
    error,
    off,
};

enum class Format : uint8_t {
    text,
    json,
};

struct LogContext {
    std::string_view request_id;
    std::string_view trace_id;
    std::string_view span_id;
    std::string_view model;
};

static_assert(!std::is_polymorphic_v<LogContext>);

class ScopedContext {
  public:
    explicit ScopedContext(LogContext ctx);
    ~ScopedContext() noexcept;

    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;
    ScopedContext(ScopedContext&&) = delete;
    ScopedContext& operator=(ScopedContext&&) = delete;

  private:
    std::string request_id_;
    std::string trace_id_;
    std::string span_id_;
    std::string model_;
    LogContext ctx_{};
    const LogContext* prev_ = nullptr;
};

const LogContext* current_context() noexcept;

struct Entry {
    uint64_t seq = 0;
    std::string time;
    std::string level;
    std::string message;
    std::string ts_utc;
    std::string request_id;
    std::string trace_id;
    std::string span_id;
    std::string model;
};

using Sink = std::function<void(std::string_view word, std::string_view fields)>;
using EntrySink = std::function<void(const Entry&)>;

void init(Level level = Level::info);
void set_format(Format fmt) noexcept;
Format format() noexcept;
void set_zdr(bool enabled) noexcept;
bool is_zdr() noexcept;
void set_sink(Sink sink);
void set_entry_sink(EntrySink sink);

std::string sanitize_error_for_log(std::string_view msg);

void progress(std::string_view word, std::string_view fields);
void set_console_echo(bool enabled);
void set_level(Level level);
void emit(std::string_view word, std::string_view fields = {});
void info(std::string_view msg);
void warn(std::string_view msg);
void error(std::string_view msg);
void record(std::string_view level, std::string_view msg);

std::vector<Entry> recent(std::size_t max_entries = 200);
void clear_recent();

}  // namespace seppia::log
