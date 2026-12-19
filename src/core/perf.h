#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define SEPPIA_HAS_NVTX 1
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace seppia::perf {

struct Gate {
    std::atomic<bool> seen{false};
    std::atomic<bool> off{false};
    std::atomic<bool> warn_off{false};
    mutable std::mutex reason_mu;
    std::string reason;

    Gate() noexcept = default;
    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(reason_mu);
        seen.store(false, std::memory_order_relaxed);
        off.store(false, std::memory_order_relaxed);
        warn_off.store(false, std::memory_order_relaxed);
        reason.clear();
    }

    void hit(bool active, std::string_view off_reason = {}, bool is_warn = true);

    void hit(bool active, const char* off_reason, bool is_warn = true) {
        hit(active, off_reason ? std::string_view(off_reason) : std::string_view{}, is_warn);
    }

    void hit_direct(bool active, std::string_view off_reason = {}, bool is_warn = true) {
        if (!seen.load(std::memory_order_relaxed)) seen.store(true, std::memory_order_release);
        if (active) return;
        std::lock_guard<std::mutex> lk(reason_mu);
        const bool was_off = off.load(std::memory_order_acquire);
        const bool was_warn = warn_off.load(std::memory_order_acquire);
        if (!was_off || (is_warn && !was_warn)) {
            reason = off_reason.empty() ? std::string("unknown") : std::string(off_reason);
            if (is_warn) warn_off.store(true, std::memory_order_release);
            off.store(true, std::memory_order_release);
        }
    }

    std::string reason_str() const {
        std::lock_guard<std::mutex> lk(reason_mu);
        return reason.empty() ? std::string("unknown") : reason;
    }

    std::string format() const;
};

struct GraphStats : Gate {
    std::atomic<int> captures{0};
    std::atomic<int> replays{0};

    void reset() noexcept {
        Gate::reset();
        captures.store(0, std::memory_order_relaxed);
        replays.store(0, std::memory_order_relaxed);
    }

    void reset_request() noexcept {
        captures.store(0, std::memory_order_relaxed);
        replays.store(0, std::memory_order_relaxed);
        if (warn_off.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(reason_mu);
            if (warn_off.load(std::memory_order_relaxed)) {
                warn_off.store(false, std::memory_order_release);
                off.store(false, std::memory_order_release);
                reason.clear();
            }
        }
    }

    void record_capture() noexcept;
    void record_replay() noexcept;
    void record_off(std::string_view off_reason, bool is_warn = false);

    void record_off(const char* off_reason, bool is_warn = false) {
        record_off(off_reason ? std::string_view(off_reason) : std::string_view{}, is_warn);
    }

    std::string format() const;
};

inline constexpr std::size_t k_max_perf_note_tags = 64;

struct NoteEntry {
    std::string tag;
    std::size_t count = 0;
    std::string reason;
    bool persist = false;
    bool already_counted = false;
};

class RequestScope;

struct EnginePerf {
    GraphStats decode_graph;
    GraphStats spec_graph;
    GraphStats mega_graph;
    GraphStats wide_suffix;
    GraphStats batch_tree;
    Gate l2_hints;
    Gate l2_persist;
    Gate prefill_gemm_pin;
    Gate sliding_l2_split;
    Gate moe_mma;
    mutable std::mutex fallback_mu;
    std::unordered_map<std::string, uint64_t> fallback_counts;
    std::vector<NoteEntry> pending_worker_notes;
    int dropped_worker_notes = 0;

    void record_fallback(std::string_view tag, uint64_t delta = 1);
    void record_worker_note(const char* tag, const char* reason);
    void drain_worker_notes(RequestScope& dst);
    std::vector<std::pair<std::string, uint64_t>> snapshot_fallbacks() const;
};

struct ScopedGraph {
    int captures = 0;
    int replays = 0;
    bool seen = false;
    bool off = false;
    bool warn_off = false;
    std::string off_reason;
};

static_assert(!std::is_polymorphic_v<Gate>);
static_assert(!std::is_polymorphic_v<GraphStats>);
static_assert(!std::is_polymorphic_v<EnginePerf>);
static_assert(!std::is_polymorphic_v<ScopedGraph>);

class RequestScope {
  public:
    static constexpr int k_max_notes = 16;

    explicit RequestScope(EnginePerf* engine_perf_in = nullptr,
                          bool forward_notes_to_engine_in = false) noexcept;
    ~RequestScope() noexcept;

    RequestScope(const RequestScope&) = delete;
    RequestScope& operator=(const RequestScope&) = delete;
    RequestScope(RequestScope&&) = delete;
    RequestScope& operator=(RequestScope&&) = delete;

    static RequestScope* current() noexcept;

    void record_note(const char* tag, const char* reason, std::size_t delta = 1,
                     bool already_counted = false);

    EnginePerf* engine_perf = nullptr;
    bool forward_notes_to_engine = false;
    std::array<NoteEntry, k_max_notes> notes{};
    int note_count = 0;
    int dropped_notes = 0;
    int dropped_counted_notes = 0;
    int decode_captures = 0;
    int decode_replays = 0;
    bool decode_seen = false;
    bool decode_off = false;
    bool decode_warn_off = false;
    std::string decode_off_reason;
    int spec_captures = 0;
    int spec_replays = 0;
    bool spec_seen = false;
    bool spec_off = false;
    bool spec_warn_off = false;
    std::string spec_off_reason;
    ScopedGraph mega_graph;
    ScopedGraph wide_suffix;
    ScopedGraph batch_tree;

  private:
    RequestScope* prev_ = nullptr;
};

using Sink = std::function<void(const struct Summary&)>;

void set_sink(Sink sink);
void set_console_echo(bool enabled);
void set_strict_fastpath(bool enabled) noexcept;
bool strict_fastpath() noexcept;

struct Summary {
    std::string_view kv_format = "unknown";
    std::string_view reuse_mode = "none";
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int generated_tokens = 0;
    int spec_rounds = 0;
    int spec_accepted_tokens = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double ttft_s = 0.0;
    std::size_t vram_used_bytes = 0;
    std::size_t vram_total_bytes = 0;
    bool has_spill = false;
    std::string_view spill_mode = "gpu";
    double spill_hit_pct = 0.0;
    uint64_t spill_cpu_misses = 0;
    uint64_t spill_promotions = 0;
    int spill_crossover_tokens = 0;
};

struct State {
    GraphStats decode_graph;
    GraphStats spec_graph;
    GraphStats mega_graph;
    GraphStats wide_suffix;
    GraphStats batch_tree;
    Gate l2_hints;
    Gate l2_persist;
    Gate prefill_gemm_pin;
    Gate sliding_l2_split;
    Gate moe_mma;
    mutable std::mutex notes_mu;
    std::unordered_map<std::string, NoteEntry> notes;

    void reset();
    void reset_request();
    void record_mega_graph(bool active, std::string_view off_reason = {}, bool is_warn = false);
    void record_mega_graph(bool active, const char* off_reason, bool is_warn = false) {
        record_mega_graph(active, off_reason ? std::string_view(off_reason) : std::string_view{},
                          is_warn);
    }
    void record_wide_suffix(bool active, std::string_view off_reason = {}, bool is_warn = false);
    void record_wide_suffix(bool active, const char* off_reason, bool is_warn = false) {
        record_wide_suffix(active, off_reason ? std::string_view(off_reason) : std::string_view{},
                           is_warn);
    }
    void record_batch_tree(bool active, std::string_view off_reason = {}, bool is_warn = false);
    void record_batch_tree(bool active, const char* off_reason, bool is_warn = false) {
        record_batch_tree(active, off_reason ? std::string_view(off_reason) : std::string_view{},
                          is_warn);
    }
    void note(const char* tag, const char* reason);
    void note_engine(const char* tag, const char* reason);
    std::size_t engine_note_count(std::string_view tag) const;
    std::vector<std::pair<std::string, uint64_t>> snapshot_notes() const;
    std::string format_summary(const Summary& summary) const;
    std::string format_warnings() const;
    void emit(const Summary& summary) const;
};

State& state();

std::string format_summary(const RequestScope& scope, const Summary& summary);
std::string format_warnings(const RequestScope& scope);
void emit(const RequestScope& scope, const Summary& summary);

struct Range {
#ifdef SEPPIA_HAS_NVTX
    explicit Range(const char* name) noexcept { nvtxRangePushA(name); }
    ~Range() noexcept { nvtxRangePop(); }
#else
    explicit Range(const char*) noexcept {}
#endif
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
};

}  // namespace seppia::perf
