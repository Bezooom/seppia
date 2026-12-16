#include "core/perf.h"

#include "core/log.h"

#include <atomic>
#include <cstdio>
#include <format>
#include <mutex>
#include <string>

namespace seppia::perf {
namespace {

constexpr double k_gib_bytes = 1024.0 * 1024.0 * 1024.0;

void write_stderr(std::string_view line) {
    std::string out(line);
    out += '\n';
    std::fwrite(out.data(), 1, out.size(), stderr);
}

struct PerfSinkState {
    std::mutex mu;
    Sink sink;
    std::atomic<bool> echo{true};
};

PerfSinkState& active_sink() {
    static PerfSinkState st;
    return st;
}

}

std::string Gate::format() const {
    if (!seen.load(std::memory_order_acquire)) return "N/A";
    if (!off.load(std::memory_order_acquire)) return "ON";
    return std::format("OFF({})", reason_str());
}

std::string GraphStats::format() const {
    if (!seen.load(std::memory_order_acquire)) return "N/A";
    const int reps = replays.load(std::memory_order_relaxed);
    const bool is_off = off.load(std::memory_order_acquire);
    if (reps > 0) {
        if (is_off) return std::format("ON(replays={},partial={})", reps, reason_str());
        return std::format("ON(replays={})", reps);
    }
    if (is_off) return std::format("OFF({})", reason_str());
    return "ON";
}

State& state() {
    static State s;
    return s;
}

void State::reset() {
    decode_graph.reset();
    spec_graph.reset();
    l2_hints.reset();
    prefill_gemm_pin.reset();
    sliding_l2_split.reset();
    moe_mma.reset();
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
    engine_notes.clear();
}

void State::reset_request() {
    decode_graph.reset_request();
    spec_graph.reset_request();
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
}

void State::note(const char* tag, const char* reason) {
    std::lock_guard<std::mutex> lk(notes_mu);
    auto& entry = notes[tag ? tag : "unknown"];
    ++entry.first;
    if (entry.second.empty() && reason && *reason) entry.second = reason;
}

void State::note_engine(const char* tag, const char* reason) {
    std::lock_guard<std::mutex> lk(notes_mu);
    auto& entry = engine_notes[tag ? tag : "unknown"];
    ++entry.first;
    if (entry.second.empty() && reason && *reason) entry.second = reason;
}

void set_sink(Sink sink) {
    auto& st = active_sink();
    std::lock_guard<std::mutex> lk(st.mu);
    st.sink = std::move(sink);
}

void set_console_echo(bool enabled) { active_sink().echo.store(enabled, std::memory_order_release); }

std::string State::format_summary(const Summary& s) const {
    const double accept = s.spec_rounds > 0
                              ? static_cast<double>(s.spec_accepted_tokens) /
                                    static_cast<double>(s.spec_rounds)
                              : 0.0;
    const double total_s = s.prefill_s + s.decode_s;
    std::string line = std::format(
        "[seppia:perf] decode_graph={} spec_graph={} l2_hints={} prefill_gemm_pin={} "
        "sliding_l2_split={} moe_mma={} kv_format={} reuse={} reused={} prefilled={} "
        "generated={} accept={:.2f}/rnd prefill={:.3f}s decode={:.3f}s ttft={:.3f}s total={:.3f}s",
        decode_graph.format(), spec_graph.format(), l2_hints.format(), prefill_gemm_pin.format(),
        sliding_l2_split.format(), moe_mma.format(), s.kv_format, s.reuse_mode, s.reused_tokens,
        s.prompt_tokens - s.reused_tokens, s.generated_tokens, accept, s.prefill_s, s.decode_s,
        s.ttft_s, total_s);
    if (s.vram_total_bytes > 0) {
        line += std::format(" vram={:.2f}/{:.2f}GiB",
                            static_cast<double>(s.vram_used_bytes) / k_gib_bytes,
                            static_cast<double>(s.vram_total_bytes) / k_gib_bytes);
    }
    return line;
}

std::string State::format_warnings() const {
    std::string warns;
    auto add_warn = [&](std::string_view item) {
        if (!warns.empty()) warns += "; ";
        warns += item;
    };
    const std::pair<const char*, const Gate*> gates[] = {
        {"decode_graph", &decode_graph},
        {"spec_graph", &spec_graph},
        {"l2_hints", &l2_hints},
        {"prefill_gemm_pin", &prefill_gemm_pin},
        {"sliding_l2_split", &sliding_l2_split},
        {"moe_mma", &moe_mma},
    };
    for (const auto& [name, g] : gates) {
        if (g->warn_off.load(std::memory_order_acquire)) {
            add_warn(std::format("{}=OFF({})", name, g->reason_str()));
        }
    }
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        for (const auto& [tag, info] : engine_notes) {
            add_warn(std::format("{}(x{}: {})", tag, info.first,
                                 info.second.empty() ? std::string_view("fallback")
                                                     : std::string_view(info.second)));
        }
        for (const auto& [tag, info] : notes) {
            add_warn(std::format("{}(x{}: {})", tag, info.first,
                                 info.second.empty() ? std::string_view("fallback")
                                                     : std::string_view(info.second)));
        }
    }
    return warns;
}

void State::emit(const Summary& s) const {
    bool echo = true;
    {
        auto& sink_st = active_sink();
        std::lock_guard<std::mutex> lk(sink_st.mu);
        if (sink_st.sink) sink_st.sink(s);
        echo = sink_st.echo.load(std::memory_order_acquire);
    }
    const std::string warns = format_warnings();
    if (echo) {
        write_stderr(format_summary(s));
        if (!warns.empty()) {
            const std::string warn_line = "[seppia:perf:warn] " + warns;
            write_stderr(warn_line);
            log::record("warn", warn_line);
        }
    } else if (!warns.empty()) {
        log::warn("[seppia:perf:warn] " + warns);
    }
}

}
