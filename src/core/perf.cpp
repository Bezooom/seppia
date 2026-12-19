#include "core/perf.h"

#include "core/log.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::perf {
namespace {

constexpr double k_gib_bytes = 1024.0 * 1024.0 * 1024.0;

thread_local RequestScope* t_current_scope = nullptr;

void write_stderr(std::string_view line) {
    std::string out(line);
    out += '\n';
    std::fwrite(out.data(), 1, out.size(), stderr);
}

struct PerfSinkState {
    std::mutex mu;
    Sink sink;
    std::atomic<bool> echo{true};
    std::atomic<bool> strict_fastpath{false};
};

PerfSinkState& active_sink() {
    static PerfSinkState st;
    return st;
}

std::string format_scoped_graph(bool seen, int replays, bool is_off,
                                const std::string& reason, const GraphStats* fallback) {
    if (!seen) return fallback ? fallback->format() : std::string("N/A");
    const std::string& r = reason.empty() ? std::string("unknown") : reason;
    if (replays > 0) {
        if (is_off) return std::format("ON(replays={},partial={})", replays, r);
        return std::format("ON(replays={})", replays);
    }
    if (is_off) return std::format("OFF({})", r);
    return "ON";
}

std::string format_scoped_graph(const ScopedGraph& sg, const GraphStats* fallback) {
    return format_scoped_graph(sg.seen, sg.replays, sg.off, sg.off_reason, fallback);
}

struct ScopedGraphRefs {
    int* captures = nullptr;
    int* replays = nullptr;
    bool* seen = nullptr;
    bool* off = nullptr;
    bool* warn_off = nullptr;
    std::string* off_reason = nullptr;
    GraphStats* engine_slot = nullptr;

    explicit operator bool() const noexcept { return seen != nullptr; }
};

ScopedGraphRefs resolve_scoped_graph(const GraphStats* self, RequestScope& sc) noexcept {
    const State& st = state();
    auto bind_scoped = [](ScopedGraph& sg, GraphStats* ep_slot) noexcept {
        return ScopedGraphRefs{&sg.captures, &sg.replays, &sg.seen, &sg.off,
                               &sg.warn_off, &sg.off_reason, ep_slot};
    };
    if (self == &st.decode_graph) {
        return ScopedGraphRefs{&sc.decode_captures, &sc.decode_replays, &sc.decode_seen,
                               &sc.decode_off, &sc.decode_warn_off, &sc.decode_off_reason,
                               sc.engine_perf ? &sc.engine_perf->decode_graph : nullptr};
    }
    if (self == &st.spec_graph) {
        return ScopedGraphRefs{&sc.spec_captures, &sc.spec_replays, &sc.spec_seen,
                               &sc.spec_off, &sc.spec_warn_off, &sc.spec_off_reason,
                               sc.engine_perf ? &sc.engine_perf->spec_graph : nullptr};
    }
    if (self == &st.mega_graph) {
        return bind_scoped(sc.mega_graph, sc.engine_perf ? &sc.engine_perf->mega_graph : nullptr);
    }
    if (self == &st.wide_suffix) {
        return bind_scoped(sc.wide_suffix, sc.engine_perf ? &sc.engine_perf->wide_suffix : nullptr);
    }
    if (self == &st.batch_tree) {
        return bind_scoped(sc.batch_tree, sc.engine_perf ? &sc.engine_perf->batch_tree : nullptr);
    }
    return {};
}

void record_fast_path(GraphStats& slot, bool active, std::string_view off_reason, bool is_warn) {
    if (active) {
        slot.record_replay();
    } else {
        slot.record_off(off_reason, is_warn);
    }
}

std::string format_summary_line(const Summary& s, std::string_view decode_str,
                                std::string_view spec_str, std::string_view mega_str,
                                std::string_view wide_suffix_str, std::string_view batch_tree_str,
                                const Gate& l2, const Gate& l2_persist, const Gate& prefill_pin,
                                const Gate& sliding_l2, const Gate& moe) {
    const double accept = s.spec_rounds > 0
                              ? static_cast<double>(s.spec_accepted_tokens) /
                                    static_cast<double>(s.spec_rounds)
                              : 0.0;
    const double total_s = s.prefill_s + s.decode_s;
    const int safe_prompt = std::max(0, s.prompt_tokens);
    const int safe_reused = std::clamp(s.reused_tokens, 0, safe_prompt);
    std::string line = std::format(
        "[seppia:perf] decode_graph={} spec_graph={} mega_graph={} wide_suffix={} batch_tree={} "
        "l2_hints={} l2_persist={} prefill_gemm_pin={} sliding_l2_split={} moe_mma={} kv_format={} "
        "reuse={} reused={} prefilled={} generated={} accept={:.2f}/rnd prefill={:.3f}s "
        "decode={:.3f}s ttft={:.3f}s total={:.3f}s",
        decode_str, spec_str, mega_str, wide_suffix_str, batch_tree_str, l2.format(),
        l2_persist.format(), prefill_pin.format(), sliding_l2.format(), moe.format(), s.kv_format,
        s.reuse_mode, safe_reused, safe_prompt - safe_reused, s.generated_tokens, accept,
        s.prefill_s, s.decode_s, s.ttft_s, total_s);
    if (s.vram_total_bytes > 0) {
        line += std::format(" vram={:.2f}/{:.2f}GiB",
                            static_cast<double>(s.vram_used_bytes) / k_gib_bytes,
                            static_cast<double>(s.vram_total_bytes) / k_gib_bytes);
    }
    if (s.has_spill) {
        line += std::format(" spill_mode={} spill_hit={:.1f}% cpu_misses={} promotions={} m_cross={}",
                            s.spill_mode, s.spill_hit_pct, s.spill_cpu_misses, s.spill_promotions,
                            s.spill_crossover_tokens);
    }
    return line;
}

void emit_formatted(const Summary& s, const std::string& summary_line, const std::string& warns) {
    Sink cb;
    bool echo = true;
    {
        auto& sink_st = active_sink();
        std::lock_guard<std::mutex> lk(sink_st.mu);
        cb = sink_st.sink;
        echo = sink_st.echo.load(std::memory_order_acquire);
    }
    if (cb) cb(s);
    if (log::format() == log::Format::json) {
        if (echo) log::emit("perf", summary_line);
        if (!warns.empty()) log::warn("[seppia:perf:warn] " + warns);
    } else if (echo) {
        write_stderr(summary_line);
        if (!warns.empty()) {
            const std::string warn_line = "[seppia:perf:warn] " + warns;
            write_stderr(warn_line);
            log::record("warn", warn_line);
        }
    } else if (!warns.empty()) {
        log::warn("[seppia:perf:warn] " + warns);
    }
    if (!warns.empty() && active_sink().strict_fastpath.load(std::memory_order_acquire)) {
        throw std::runtime_error("seppia: strict_fastpath violated: " + warns);
    }
}

void add_capped_count(std::unordered_map<std::string, uint64_t>& counts, std::string_view tag,
                      uint64_t delta) {
    if (delta == 0) return;
    const std::string key = tag.empty() ? std::string("unknown") : std::string(tag);
    if (const auto it = counts.find(key); it != counts.end()) {
        it->second += delta;
        return;
    }
    if (counts.size() >= k_max_perf_note_tags) {
        counts["other"] += delta;
        return;
    }
    counts.emplace(key, delta);
}

}  // namespace

RequestScope::RequestScope(EnginePerf* engine_perf_in, bool forward_notes_to_engine_in) noexcept
    : engine_perf(engine_perf_in),
      forward_notes_to_engine(forward_notes_to_engine_in),
      prev_(t_current_scope) {
    t_current_scope = this;
}

RequestScope::~RequestScope() noexcept { t_current_scope = prev_; }

RequestScope* RequestScope::current() noexcept { return t_current_scope; }

void RequestScope::record_note(const char* tag, const char* reason, std::size_t delta,
                               bool already_counted) {
    if (delta == 0) return;
    const std::string_view key = (tag && *tag) ? std::string_view(tag) : std::string_view("unknown");
    for (int i = 0; i < note_count; ++i) {
        if (notes[static_cast<std::size_t>(i)].tag == key) {
            notes[static_cast<std::size_t>(i)].count += delta;
            if (!already_counted) notes[static_cast<std::size_t>(i)].already_counted = false;
            if (notes[static_cast<std::size_t>(i)].reason.empty() && reason && *reason) {
                notes[static_cast<std::size_t>(i)].reason = reason;
            }
            return;
        }
    }
    if (note_count >= k_max_notes) {
        if (already_counted) dropped_counted_notes += static_cast<int>(delta);
        else dropped_notes += static_cast<int>(delta);
        return;
    }
    NoteEntry& entry = notes[static_cast<std::size_t>(note_count++)];
    entry.tag = std::string(key);
    entry.count = delta;
    entry.reason = (reason && *reason) ? std::string(reason) : std::string();
    entry.already_counted = already_counted;
}

void Gate::hit(bool active, std::string_view off_reason, bool is_warn) {
    if (RequestScope* sc = t_current_scope; sc != nullptr && sc->engine_perf != nullptr) {
        State& st = state();
        if (this == &st.l2_hints) {
            sc->engine_perf->l2_hints.hit_direct(active, off_reason, is_warn);
            return;
        }
        if (this == &st.l2_persist) {
            sc->engine_perf->l2_persist.hit_direct(active, off_reason, is_warn);
            return;
        }
        if (this == &st.prefill_gemm_pin) {
            sc->engine_perf->prefill_gemm_pin.hit_direct(active, off_reason, is_warn);
            return;
        }
        if (this == &st.sliding_l2_split) {
            sc->engine_perf->sliding_l2_split.hit_direct(active, off_reason, is_warn);
            return;
        }
        if (this == &st.moe_mma) {
            sc->engine_perf->moe_mma.hit_direct(active, off_reason, is_warn);
            return;
        }
    }
    hit_direct(active, off_reason, is_warn);
}

std::string Gate::format() const {
    if (!seen.load(std::memory_order_acquire)) return "N/A";
    if (!off.load(std::memory_order_acquire)) return "ON";
    return std::format("OFF({})", reason_str());
}

void GraphStats::record_capture() noexcept {
    if (RequestScope* sc = t_current_scope; sc != nullptr) {
        if (const ScopedGraphRefs ref = resolve_scoped_graph(this, *sc)) {
            ++(*ref.captures);
            *ref.seen = true;
            if (ref.engine_slot != nullptr) {
                ref.engine_slot->captures.fetch_add(1, std::memory_order_relaxed);
                ref.engine_slot->seen.store(true, std::memory_order_release);
            }
            return;
        }
    }
    captures.fetch_add(1, std::memory_order_relaxed);
    if (!seen.load(std::memory_order_relaxed)) seen.store(true, std::memory_order_release);
}

void GraphStats::record_replay() noexcept {
    if (RequestScope* sc = t_current_scope; sc != nullptr) {
        if (const ScopedGraphRefs ref = resolve_scoped_graph(this, *sc)) {
            ++(*ref.replays);
            *ref.seen = true;
            if (ref.engine_slot != nullptr) {
                ref.engine_slot->replays.fetch_add(1, std::memory_order_relaxed);
                ref.engine_slot->seen.store(true, std::memory_order_release);
            }
            return;
        }
    }
    replays.fetch_add(1, std::memory_order_relaxed);
    if (!seen.load(std::memory_order_relaxed)) seen.store(true, std::memory_order_release);
}

void GraphStats::record_off(std::string_view off_reason, bool is_warn) {
    if (RequestScope* sc = t_current_scope; sc != nullptr) {
        if (const ScopedGraphRefs ref = resolve_scoped_graph(this, *sc)) {
            *ref.seen = true;
            if (!(*ref.off) || (is_warn && !(*ref.warn_off))) {
                *ref.off = true;
                if (is_warn) *ref.warn_off = true;
                *ref.off_reason =
                    off_reason.empty() ? std::string("unknown") : std::string(off_reason);
            }
            if (ref.engine_slot != nullptr) {
                ref.engine_slot->hit_direct(false, off_reason, is_warn);
            }
            return;
        }
    }
    hit_direct(false, off_reason, is_warn);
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

void EnginePerf::record_fallback(std::string_view tag, uint64_t delta) {
    std::lock_guard<std::mutex> lk(fallback_mu);
    add_capped_count(fallback_counts, tag, delta);
}

void EnginePerf::record_worker_note(const char* tag, const char* reason) {
    const std::string_view key =
        (tag && *tag) ? std::string_view(tag) : std::string_view("unknown");
    std::lock_guard<std::mutex> lk(fallback_mu);
    add_capped_count(fallback_counts, key, 1);
    for (NoteEntry& e : pending_worker_notes) {
        if (e.tag == key) {
            ++e.count;
            if (e.reason.empty() && reason && *reason) e.reason = reason;
            return;
        }
    }
    if (pending_worker_notes.size() >= k_max_perf_note_tags) {
        ++dropped_worker_notes;
        return;
    }
    NoteEntry entry{};
    entry.tag = std::string(key);
    entry.count = 1;
    entry.reason = (reason && *reason) ? std::string(reason) : std::string();
    entry.already_counted = true;
    pending_worker_notes.push_back(std::move(entry));
}

void EnginePerf::drain_worker_notes(RequestScope& dst) {
    std::vector<NoteEntry> drained;
    int dropped = 0;
    {
        std::lock_guard<std::mutex> lk(fallback_mu);
        if (pending_worker_notes.empty() && dropped_worker_notes == 0) return;
        drained.swap(pending_worker_notes);
        dropped = dropped_worker_notes;
        dropped_worker_notes = 0;
    }
    for (const NoteEntry& e : drained) {
        dst.record_note(e.tag.c_str(), e.reason.c_str(), e.count, true);
    }
    dst.dropped_counted_notes += dropped;
}

std::vector<std::pair<std::string, uint64_t>> EnginePerf::snapshot_fallbacks() const {
    std::vector<std::pair<std::string, uint64_t>> out;
    {
        std::lock_guard<std::mutex> lk(fallback_mu);
        out.reserve(fallback_counts.size());
        for (const auto& [tag, count] : fallback_counts) out.emplace_back(tag, count);
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return out;
}

State& state() {
    static State s;
    return s;
}

void State::reset() {
    decode_graph.reset();
    spec_graph.reset();
    mega_graph.reset();
    wide_suffix.reset();
    batch_tree.reset();
    l2_hints.reset();
    l2_persist.reset();
    prefill_gemm_pin.reset();
    sliding_l2_split.reset();
    moe_mma.reset();
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
}

void State::reset_request() {
    decode_graph.reset_request();
    spec_graph.reset_request();
    mega_graph.reset_request();
    wide_suffix.reset_request();
    batch_tree.reset_request();
    std::lock_guard<std::mutex> lk(notes_mu);
    std::erase_if(notes, [](const auto& kv) { return !kv.second.persist; });
}

void State::record_mega_graph(bool active, std::string_view off_reason, bool is_warn) {
    record_fast_path(mega_graph, active, off_reason, is_warn);
}

void State::record_wide_suffix(bool active, std::string_view off_reason, bool is_warn) {
    record_fast_path(wide_suffix, active, off_reason, is_warn);
}

void State::record_batch_tree(bool active, std::string_view off_reason, bool is_warn) {
    record_fast_path(batch_tree, active, off_reason, is_warn);
}

void State::note(const char* tag, const char* reason) {
    if (RequestScope* sc = t_current_scope; sc != nullptr) {
        if (sc->forward_notes_to_engine && sc->engine_perf != nullptr) {
            sc->engine_perf->record_worker_note(tag, reason);
            return;
        }
        sc->record_note(tag, reason);
        return;
    }
    std::lock_guard<std::mutex> lk(notes_mu);
    const std::string key = (tag && *tag) ? std::string(tag) : std::string("unknown");
    auto it = notes.find(key);
    if (it == notes.end() && notes.size() >= k_max_perf_note_tags) {
        auto& other = notes["other"];
        ++other.count;
        if (other.reason.empty()) other.reason = "fallback tag cap reached";
        return;
    }
    auto& entry = notes[key];
    ++entry.count;
    if (entry.reason.empty() && reason && *reason) entry.reason = reason;
}

void State::note_engine(const char* tag, const char* reason) {
    std::lock_guard<std::mutex> lk(notes_mu);
    const std::string key = (tag && *tag) ? std::string(tag) : std::string("unknown");
    auto it = notes.find(key);
    if (it == notes.end() && notes.size() >= k_max_perf_note_tags) {
        auto& other = notes["other"];
        ++other.count;
        if (other.reason.empty()) other.reason = "fallback tag cap reached";
        other.persist = true;
        return;
    }
    auto& entry = notes[key];
    ++entry.count;
    if (entry.reason.empty() && reason && *reason) entry.reason = reason;
    entry.persist = true;
}

std::vector<std::pair<std::string, uint64_t>> State::snapshot_notes() const {
    std::vector<std::pair<std::string, uint64_t>> out;
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        out.reserve(notes.size());
        for (const auto& [tag, info] : notes) out.emplace_back(tag, static_cast<uint64_t>(info.count));
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return out;
}

std::size_t State::engine_note_count(std::string_view tag) const {
    std::lock_guard<std::mutex> lk(notes_mu);
    const auto it = notes.find(std::string(tag));
    return (it != notes.end() && it->second.persist) ? it->second.count : 0;
}

void set_sink(Sink sink) {
    auto& st = active_sink();
    std::lock_guard<std::mutex> lk(st.mu);
    st.sink = std::move(sink);
}

void set_console_echo(bool enabled) {
    active_sink().echo.store(enabled, std::memory_order_release);
}

void set_strict_fastpath(bool enabled) noexcept {
    active_sink().strict_fastpath.store(enabled, std::memory_order_release);
}

bool strict_fastpath() noexcept {
    return active_sink().strict_fastpath.load(std::memory_order_acquire);
}

std::string State::format_summary(const Summary& s) const {
    return format_summary_line(s, decode_graph.format(), spec_graph.format(), mega_graph.format(),
                               wide_suffix.format(), batch_tree.format(), l2_hints, l2_persist,
                               prefill_gemm_pin, sliding_l2_split, moe_mma);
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
        {"mega_graph", &mega_graph},
        {"wide_suffix", &wide_suffix},
        {"batch_tree", &batch_tree},
        {"l2_hints", &l2_hints},
        {"l2_persist", &l2_persist},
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
        std::vector<const std::pair<const std::string, NoteEntry>*> entries;
        entries.reserve(notes.size());
        for (const auto& kv : notes) {
            entries.push_back(&kv);
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto* a, const auto* b) { return a->first < b->first; });
        for (const auto* kv : entries) {
            const NoteEntry& info = kv->second;
            add_warn(std::format("{}(x{}: {})", kv->first, info.count,
                                 info.reason.empty() ? std::string_view("fallback")
                                                     : std::string_view(info.reason)));
        }
    }
    return warns;
}

void State::emit(const Summary& s) const {
    emit_formatted(s, format_summary(s), format_warnings());
}

std::string format_summary(const RequestScope& scope, const Summary& s) {
    const EnginePerf* ep = scope.engine_perf;
    const State& g = state();
    const std::string dec_str = format_scoped_graph(
        scope.decode_seen, scope.decode_replays, scope.decode_off, scope.decode_off_reason,
        ep ? &ep->decode_graph : &g.decode_graph);
    const std::string spec_str = format_scoped_graph(
        scope.spec_seen, scope.spec_replays, scope.spec_off, scope.spec_off_reason,
        ep ? &ep->spec_graph : &g.spec_graph);
    const std::string mega_str =
        format_scoped_graph(scope.mega_graph, ep ? &ep->mega_graph : &g.mega_graph);
    const std::string wide_str =
        format_scoped_graph(scope.wide_suffix, ep ? &ep->wide_suffix : &g.wide_suffix);
    const std::string batch_str =
        format_scoped_graph(scope.batch_tree, ep ? &ep->batch_tree : &g.batch_tree);
    return format_summary_line(s, dec_str, spec_str, mega_str, wide_str, batch_str,
                               ep ? ep->l2_hints : g.l2_hints,
                               ep ? ep->l2_persist : g.l2_persist,
                               ep ? ep->prefill_gemm_pin : g.prefill_gemm_pin,
                               ep ? ep->sliding_l2_split : g.sliding_l2_split,
                               ep ? ep->moe_mma : g.moe_mma);
}

std::string format_warnings(const RequestScope& scope) {
    std::string warns;
    auto add_warn = [&](std::string_view item) {
        if (!warns.empty()) warns += "; ";
        warns += item;
    };
    if (scope.decode_warn_off) {
        add_warn(std::format("decode_graph=OFF({})",
                             scope.decode_off_reason.empty() ? std::string("unknown")
                                                             : scope.decode_off_reason));
    }
    if (scope.spec_warn_off) {
        add_warn(std::format("spec_graph=OFF({})",
                             scope.spec_off_reason.empty() ? std::string("unknown")
                                                           : scope.spec_off_reason));
    }
    const std::pair<const char*, const ScopedGraph*> scoped_graphs[] = {
        {"mega_graph", &scope.mega_graph},
        {"wide_suffix", &scope.wide_suffix},
        {"batch_tree", &scope.batch_tree},
    };
    for (const auto& [name, sg] : scoped_graphs) {
        if (sg->warn_off) {
            add_warn(std::format("{}=OFF({})", name,
                                 sg->off_reason.empty() ? std::string("unknown") : sg->off_reason));
        }
    }
    if (scope.engine_perf != nullptr) {
        const std::pair<const char*, const Gate*> gates[] = {
            {"l2_hints", &scope.engine_perf->l2_hints},
            {"l2_persist", &scope.engine_perf->l2_persist},
            {"prefill_gemm_pin", &scope.engine_perf->prefill_gemm_pin},
            {"sliding_l2_split", &scope.engine_perf->sliding_l2_split},
            {"moe_mma", &scope.engine_perf->moe_mma},
        };
        for (const auto& [name, g] : gates) {
            if (g->warn_off.load(std::memory_order_acquire)) {
                add_warn(std::format("{}=OFF({})", name, g->reason_str()));
            }
        }
    }
    {
        const State& g = state();
        std::lock_guard<std::mutex> lk(g.notes_mu);
        std::vector<const std::pair<const std::string, NoteEntry>*> entries;
        entries.reserve(g.notes.size());
        for (const auto& kv : g.notes) {
            if (kv.second.persist) entries.push_back(&kv);
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto* a, const auto* b) { return a->first < b->first; });
        for (const auto* kv : entries) {
            const NoteEntry& info = kv->second;
            add_warn(std::format("{}(x{}: {})", kv->first, info.count,
                                 info.reason.empty() ? std::string_view("fallback")
                                                     : std::string_view(info.reason)));
        }
    }
    for (int i = 0; i < scope.note_count; ++i) {
        const NoteEntry& e = scope.notes[static_cast<std::size_t>(i)];
        add_warn(std::format("{}(x{}: {})", e.tag, e.count,
                             e.reason.empty() ? std::string_view("fallback")
                                              : std::string_view(e.reason)));
    }
    const int total_dropped = scope.dropped_notes + scope.dropped_counted_notes;
    if (total_dropped > 0) {
        add_warn(std::format("notes_dropped(x{})", total_dropped));
    }
    return warns;
}

void emit(const RequestScope& scope, const Summary& s) {
    if (scope.engine_perf != nullptr) {
        for (int i = 0; i < scope.note_count; ++i) {
            const NoteEntry& e = scope.notes[static_cast<std::size_t>(i)];
            if (!e.already_counted) {
                scope.engine_perf->record_fallback(e.tag, static_cast<uint64_t>(e.count));
            }
        }
        if (scope.dropped_notes > 0) {
            scope.engine_perf->record_fallback("other", static_cast<uint64_t>(scope.dropped_notes));
        }
    } else {
        State& g = state();
        std::lock_guard<std::mutex> lk(g.notes_mu);
        for (int i = 0; i < scope.note_count; ++i) {
            const NoteEntry& e = scope.notes[static_cast<std::size_t>(i)];
            const std::string& key =
                (!g.notes.contains(e.tag) && g.notes.size() >= k_max_perf_note_tags)
                    ? std::string("other")
                    : e.tag;
            auto& dst = g.notes[key];
            dst.count += e.count;
            if (dst.reason.empty() && !e.reason.empty()) dst.reason = e.reason;
        }
        if (scope.dropped_notes > 0) {
            auto& dst = g.notes["other"];
            dst.count += static_cast<std::size_t>(scope.dropped_notes);
        }
    }
    emit_formatted(s, format_summary(scope, s), format_warnings(scope));
}

}  // namespace seppia::perf
