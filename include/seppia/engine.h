#pragma once

#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/tier.h"
#include "seppia/types.h"
#include "seppia/weights_policy.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::image {

enum class ResizePolicy : uint8_t {
    area_u8 = 0,
    max_side_deferred_f32 = 1,
};

enum class AlphaBg : uint8_t {
    checkerboard = 0,
    white = 1,
};

struct GridDims {
    int rows = 0;
    int cols = 0;
    int tokens = 0;
    constexpr bool operator==(const GridDims&) const noexcept = default;
};

constexpr int round_half_even_pos(double x) noexcept {
    if (!(x > 0.0)) return 0;
    const auto lo = static_cast<int64_t>(x);
    const double frac = x - static_cast<double>(lo);
    int64_t out = lo;
    if (frac > 0.5) {
        out = lo + 1;
    } else if (frac == 0.5 && ((lo & 1) != 0)) {
        out = lo + 1;
    }
    return static_cast<int>(out);
}

struct GridSpec {
    int tile_px = 40;
    int row_extra_tokens = 0;
    int image_extra_tokens = 0;
    int min_pixels = 0;
    int max_tokens = 4096;
    int max_side_px = 0;
    ResizePolicy resize_policy = ResizePolicy::area_u8;
    AlphaBg alpha_bg = AlphaBg::checkerboard;

    constexpr GridDims dims(int height_px, int width_px) const noexcept {
        if (height_px <= 0 || width_px <= 0) return {};
        const int step = tile_px > 0 ? tile_px : 40;
        int h = height_px;
        int w = width_px;
        if (max_side_px > 0) {
            const int longest = h > w ? h : w;
            if (longest > max_side_px) {
                const double ratio = static_cast<double>(longest) / static_cast<double>(max_side_px);
                h = round_half_even_pos(static_cast<double>(h) / ratio);
                w = round_half_even_pos(static_cast<double>(w) / ratio);
                if (h < 1) h = 1;
                if (w < 1) w = 1;
            }
        }
        const int rows = (h + step - 1) / step;
        const int cols = (w + step - 1) / step;
        return GridDims{rows, cols, rows * (cols + row_extra_tokens) + image_extra_tokens};
    }

    constexpr int tokens(int height_px, int width_px) const noexcept {
        return dims(height_px, width_px).tokens;
    }

    constexpr bool operator==(const GridSpec&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<GridDims>);
static_assert(!std::is_polymorphic_v<GridDims>);
static_assert(std::is_trivially_copyable_v<GridSpec>);
static_assert(!std::is_polymorphic_v<GridSpec>);

}  // namespace seppia::image

namespace seppia {

enum class CancelReason : uint8_t {
    none = 0,
    stop_sequence,
    client_disconnect,
    admin_cancel,
    timeout,
    shutdown,
};

inline constexpr auto k_cancel_reason_names =
    seppia_to_array<std::pair<std::string_view, CancelReason>>({
        {"none", CancelReason::none},
        {"stop_sequence", CancelReason::stop_sequence},
        {"client_disconnect", CancelReason::client_disconnect},
        {"admin", CancelReason::admin_cancel},
        {"timeout", CancelReason::timeout},
        {"shutdown", CancelReason::shutdown},
    });

constexpr std::string_view name_of(CancelReason r) noexcept {
    return lookup_name(k_cancel_reason_names, r);
}

struct CancelToken {
    const std::atomic<uint8_t>* reason = nullptr;

    bool is_requested() const noexcept {
        return reason != nullptr && reason->load(std::memory_order_acquire) != 0;
    }

    CancelReason cancel_reason() const noexcept {
        if (reason == nullptr) return CancelReason::none;
        return static_cast<CancelReason>(reason->load(std::memory_order_acquire));
    }

    bool is_stop_sequence() const noexcept {
        return cancel_reason() == CancelReason::stop_sequence;
    }
};

static_assert(!std::is_polymorphic_v<CancelToken>);

class TokenConstraint {
  public:
    virtual ~TokenConstraint() = default;

    virtual bool is_active() const noexcept = 0;
    virtual bool may_activate_mid_round() const noexcept { return false; }
    virtual bool may_activate_within(int /*tokens*/) const noexcept {
        return may_activate_mid_round();
    }
    virtual int remaining_before_forced_close() const noexcept { return -1; }
    virtual std::span<const int32_t> pending_forced_tokens() const noexcept { return {}; }
    virtual bool fill_bitmask(uint32_t* dst_words, int word_count) = 0;
    virtual bool try_accept(int32_t token) = 0;
    virtual void accept(int32_t token) = 0;
    virtual int checkpoint() const = 0;
    virtual void rollback_to(int mark) = 0;
    virtual void commit() {}
};

inline constexpr int k_max_logit_bias = 1024;

struct Sampling {
    float temperature = 1.0f;
    // Split phase sampling: start at `temperature` and switch to `phase_temperature` once
    // `phase_trigger_token` (the reasoning close token) is generated.
    float phase_temperature = -1.0f;
    int32_t phase_trigger_token = -1;
    bool phase_active = false;
    // Server default split temperatures (CLI / model config): <0 means not configured.
    // The runtime phase switch above is initialized from these when a request omits temperature.
    float thinking_temperature = -1.0f;
    float answer_temperature = -1.0f;
    float top_p = 1.0f;
    std::optional<int> top_k;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 0;
    std::vector<std::pair<int32_t, float>> logit_bias;
    std::optional<uint64_t> seed;
    // Per-token log-probabilities; `top` holds at most logprobs_top_k
    // alternatives sorted by descending log-probability (empty when 0).
    bool logprobs = false;
    int logprobs_top_k = 0;
    std::span<const int32_t> forced;
    std::shared_ptr<TokenConstraint> constraint;

    bool has_penalties() const noexcept {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repeat_penalty != 1.0f;
    }

    bool has_logit_modifiers() const noexcept {
        return has_penalties() || !logit_bias.empty();
    }
};

struct PromptImage {
    int token_pos = 0;
    int height_px = 0;
    int width_px = 0;
    std::shared_ptr<const std::vector<uint8_t>> rgb;
};

struct Prompt {
    std::span<const int32_t> ids;
    std::span<const PromptImage> images;
    std::array<int, 4> checkpoint_splits{0, 0, 0, 0};
    int checkpoint_split_count = 0;
    uint64_t tenant_ns = 0;
};

enum class ReuseMode : uint8_t {
    none,
    extend,
    checkpoint,
    parked,
};

inline constexpr auto k_reuse_names = seppia_to_array<std::pair<std::string_view, ReuseMode>>({
    {"none", ReuseMode::none},
    {"extend", ReuseMode::extend},
    {"checkpoint", ReuseMode::checkpoint},
    {"parked", ReuseMode::parked},
});

constexpr std::string_view name_of(ReuseMode m) noexcept { return lookup_name(k_reuse_names, m); }

enum class FinishReason : uint8_t {
    stop,
    length,
    ctx_limit,
    cancelled,
};

inline constexpr auto k_finish_names = seppia_to_array<std::pair<std::string_view, FinishReason>>({
    {"stop", FinishReason::stop},
    {"length", FinishReason::length},
    {"ctx_limit", FinishReason::ctx_limit},
    {"cancelled", FinishReason::cancelled},
});

constexpr std::string_view name_of(FinishReason r) noexcept { return lookup_name(k_finish_names, r); }

struct GenerateStats {
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int cache_created_tokens = 0;
    int generated_tokens = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double ttft_s = 0.0;
    double queue_wait_s = 0.0;
    int spec_rounds = 0;
    int spec_accepted_tokens = 0;
    ReuseMode reuse = ReuseMode::none;
    tier::Location reuse_location = tier::Location::host_ram;
    FinishReason finish = FinishReason::stop;
};

// Per-token log-probability captured during decode; `top` is empty when
// logprobs_top_k is 0 and otherwise sorted by descending log-probability.
struct TokenLogprob {
    struct Alt {
        int32_t token_id = 0;
        float logprob = 0.0f;
    };
    int32_t token_id = 0;
    float logprob = 0.0f;
    std::vector<Alt> top;
};

struct WarmStats {
    int prefix_tokens = 0;
    int reused_tokens = 0;
    ReuseMode reuse = ReuseMode::none;
    double prefill_s = 0.0;
    bool parked = false;
    tier::Fingerprint fingerprint{};
    tier::Stats parking{};
};

enum class LoraMode : uint8_t {
    folded,
    dynamic,
};

inline constexpr auto k_lora_mode_names = seppia_to_array<std::pair<std::string_view, LoraMode>>({
    {"folded", LoraMode::folded},
    {"dynamic", LoraMode::dynamic},
});

constexpr std::string_view name_of(LoraMode m) noexcept {
    return lookup_name(k_lora_mode_names, m);
}

struct LoraAdapterSpec {
    std::string id;
    std::filesystem::path path;
    float strength = 1.0f;
    LoraMode mode = LoraMode::folded;
};

struct LoraAdapterInfo {
    std::string id;
    std::string path_utf8;
    float strength = 1.0f;
    LoraMode mode = LoraMode::folded;
};

struct PerfGates {
    std::string decode_graph;
    std::string spec_graph;
    std::string mega_graph;
    std::string wide_suffix;
    std::string batch_tree;
    std::string l2_hints;
    std::string l2_persist;
    std::string prefill_gemm_pin;
    std::string sliding_l2_split;
    std::string moe_mma;
    std::vector<std::pair<std::string, uint64_t>> fallback_notes;
};

struct SpillStats {
    bool is_active = false;
    SpillMode mode = SpillMode::gpu;
    double hit_pct = 0.0;
    uint64_t cpu_misses = 0;
    uint64_t promotions = 0;
    int crossover_tokens = 0;
    float miss_frac_ema = 0.0f;
};

static_assert(!std::is_polymorphic_v<LoraAdapterSpec>);
static_assert(!std::is_polymorphic_v<LoraAdapterInfo>);
static_assert(!std::is_polymorphic_v<PerfGates>);
static_assert(std::is_trivially_copyable_v<SpillStats>);
static_assert(!std::is_polymorphic_v<SpillStats>);

struct LiveStats {
    std::string model_id;
    std::string gpu_name;
    int gpu_cc = 0;
    int gpu_sms = 0;
    std::size_t vram_used_bytes = 0;
    std::size_t vram_total_bytes = 0;
    double ready_s = 0.0;
    std::string precision_name;
    std::string dense_summary;
    kv::Format kv_format = kv::Format::int8;
    std::size_t kv_bytes = 0;
    std::size_t kv_vmm_committed_bytes = 0;
    std::size_t kv_vmm_reserved_bytes = 0;
    int max_ctx_tokens = 0;
    int used_ctx_tokens = 0;
    int prefill_chunk_tokens = 0;
    int active_slots = 0;
    int max_slots = 1;
    draft::Kind drafter = draft::Kind::none;
    std::string drafter_label;
    float drafter_min_confidence = 0.0f;
    std::size_t drafter_workspace_bytes = 0;
    edit::Kind edit_kind = edit::Kind::none;
    bool has_vision = false;
    int batch_size_current = 0;
    int batch_size_max = 1;
    uint64_t preemptions = 0;
    PerfGates perf_gates{};
    SpillStats spill{};
    std::vector<LoraAdapterInfo> active_loras;
    tier::Stats parking{};
    GenerateStats last_request{};
};

struct Options {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    std::optional<std::size_t> ple_cache_bytes;
    std::vector<LoraAdapterSpec> loras;
    int device_index = 0;
    bool use_cuda_graphs = true;
    bool strict_fastpath = false;
    bool use_pruned_unembed = true;
    bool kv_grow = true;
    bool allow_prompt_skip = true;
    int max_batch_slots = 0;
    tier::CacheIsolation cache_isolation = tier::CacheIsolation::global;
    int itl_target_ms = 0;
    bool use_multi_slot_spec = true;
    std::size_t vram_budget_bytes = 0;
    std::optional<std::size_t> vram_reserve_bytes;
    std::optional<std::size_t> moe_host_bytes;
    SpillMode spill_mode = SpillMode::auto_pick;
    bool lm_head_q6 = false;
    std::vector<int> peer_gpu_ids;
    std::vector<std::pair<int, std::size_t>> plan_reclaim_bytes;
    std::optional<int> kv_pool_tokens;
    int kv_pool_floor_tokens = 0;
    gpu::Preset preset = gpu::Preset::auto_pick;
    gpu::Overrides overrides{};
    weights::LayerOverrides weight_overrides{};
    draft::Settings drafter{};
    tier::Settings tier{};
    edit::Settings edit{};
    std::vector<std::filesystem::path> extra_weights;
    bool verify_pack = false;
};

class Engine {
  public:
    virtual ~Engine() = default;

    virtual std::string_view model_id() const noexcept = 0;
    virtual int max_ctx_tokens() const noexcept = 0;
    virtual bool has_vision() const noexcept = 0;
    virtual bool supports_logprobs() const noexcept { return false; }
    virtual bool supports_prompt_logprobs() const noexcept { return false; }
    virtual bool supports_batched_submit() const noexcept { return max_batch_slots() > 1; }
    virtual int max_batch_slots() const noexcept { return 1; }
    virtual image::GridSpec vision_grid() const noexcept { return image::GridSpec{}; }
    virtual int vision_tile_px() const noexcept { return vision_grid().tile_px; }
    virtual std::span<const int> device_indices() const noexcept {
        return std::span<const int>(&device_index_, 1);
    }
    virtual std::size_t resident_vram_bytes() const noexcept { return 0; }
    virtual bool sleep_to_ram(std::size_t /*ram_floor_bytes*/) { return false; }
    virtual bool wake_from_ram() { return false; }
    virtual bool is_parked() const noexcept { return false; }
    virtual void clear_caches(tier::TierMask /*mask*/ = tier::TierMask::all) {}
    virtual std::size_t flush_kv_to_disk() { return 0; }
    virtual int max_batch() const noexcept { return 1; }
    virtual bool set_max_batch_limit(int max_batch) noexcept { return max_batch == 1; }
    virtual LiveStats live_stats() const = 0;

    virtual GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens,
        CancelToken cancel = {},
        const std::function<void(int reused_tokens, int cache_created_tokens)>& on_prefill = {},
        const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs = {},
        const std::function<void(int done, int total)>& on_prefill_progress = {}) = 0;

    virtual WarmStats warm_prefix(std::span<const int32_t> prefix) {
        const GenerateStats g = generate(Prompt{prefix, {}}, 0, Sampling{}, {}, {});
        WarmStats out;
        out.prefix_tokens = g.prompt_tokens;
        out.reused_tokens = g.reused_tokens;
        out.reuse = g.reuse;
        out.prefill_s = g.prefill_s;
        out.parking = live_stats().parking;
        return out;
    }

  protected:
    int device_index_ = 0;
};

std::unique_ptr<Engine> open_engine(const Options& options);
std::optional<std::filesystem::path> find_dflash2(const std::filesystem::path& model_path);

}  // namespace seppia
