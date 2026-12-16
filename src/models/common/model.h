#pragma once

#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

enum class ArchFamily : uint8_t {
    unknown = 0,
    inkling2,
    qwen3,
    qwen4,
    llama,
    gemma,
    deepseek,
};

inline constexpr auto k_arch_family_names = std::to_array<std::pair<std::string_view, ArchFamily>>({
    {"unknown", ArchFamily::unknown},
    {"inkling2", ArchFamily::inkling2},
    {"qwen3", ArchFamily::qwen3},
    {"qwen4", ArchFamily::qwen4},
    {"llama", ArchFamily::llama},
    {"gemma", ArchFamily::gemma},
    {"deepseek", ArchFamily::deepseek},
});

constexpr std::string_view name_of(ArchFamily family) noexcept {
    return lookup_name(k_arch_family_names, family);
}

struct DetectedModel {
    ArchFamily family = ArchFamily::unknown;
    std::string arch_name;
    ModelConfig config{};
};

struct RuntimeConfig {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    std::optional<std::size_t> ple_cache_bytes;
    std::vector<std::pair<std::filesystem::path, float>> loras;
    bool vision_disabled = false;
    gpu::VisionMode vision_mode = gpu::VisionMode::resident;
    ModelConfig model = ModelConfig::inkling2_mini();
    gpu::Facts facts{};
    gpu::Profile profile{};
    weights::Policy policy{};
    int max_ctx_tokens = 65536;
    int cap_ctx_tokens = 65536;
    bool use_cuda_graphs = true;
    bool use_pruned_unembed = true;
    bool kv_grow = true;
    bool allow_prompt_skip = true;
    bool enable_spec = false;
    std::size_t vram_budget_bytes = 0;
    std::optional<std::size_t> moe_host_bytes;
};

struct PrefillRequest {
    std::span<const int32_t> tokens;
    std::span<const PromptImage> images;
    int start_pos = 0;
    bool record_taps = false;
    CancelToken cancel{};
};

struct PrefillResult {
    const float* last_logits_dev = nullptr;
    int processed_tokens = 0;
    bool cancelled = false;
};

struct SpecStats {
    int generated_tokens = 0;
    int rounds = 0;
    int accepted_tokens = 0;
    FinishReason finish = FinishReason::stop;
    bool drafter_synced = true;
};

class ModelRuntime {
  public:
    virtual ~ModelRuntime() = default;

    virtual const ModelConfig& config() const noexcept = 0;
    virtual const gpu::Facts& facts() const noexcept = 0;
    virtual const gpu::Paths& paths() const noexcept = 0;
    virtual Stream stream() const noexcept = 0;
    virtual const edit::Plan& edit_plan() const noexcept = 0;
    virtual const weights::Policy& resolved_policy() const noexcept = 0;
    virtual uint64_t model_hash() const noexcept = 0;
    virtual std::string_view family_name() const noexcept = 0;
    virtual std::string_view default_model_id() const noexcept { return "inkling-2-mini"; }
    virtual draft::Kind default_drafter_kind() const noexcept { return draft::Kind::none; }
    virtual int vocab_size() const noexcept = 0;
    virtual int max_ctx_tokens() const noexcept = 0;
    virtual kv::Format kv_format() const noexcept = 0;
    virtual std::size_t kv_bytes_for(int ctx_tokens) const noexcept {
        return kv::total_bytes(kv_format(), ctx_tokens, config());
    }
    virtual int fit_ctx_tokens(std::size_t free_vram_bytes, std::size_t margin_bytes,
                               int cap_tokens) const noexcept {
        return gpu::fit_ctx(free_vram_bytes, margin_bytes, kv_format(), cap_tokens, config());
    }
    virtual bool has_vision() const noexcept = 0;
    virtual image::GridSpec vision_grid() const noexcept { return image::GridSpec{}; }
    virtual int vision_tile_px() const noexcept { return vision_grid().tile_px; }
    virtual bool has_drafter() const noexcept = 0;
    virtual bool has_native_mtp() const noexcept { return false; }
    virtual bool has_width(int m) const noexcept = 0;
    virtual std::span<const int> verify_widths() const noexcept = 0;

    virtual draft::SharedWeights shared_drafter_weights() const noexcept = 0;
    virtual std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind, const draft::Settings&, int) {
        return nullptr;
    }
    virtual void bind_drafter(draft::Drafter* drafter) = 0;
    virtual std::size_t finalize_reserve_bytes() const noexcept { return 0; }
    virtual void finalize_ctx_and_graphs(int fitted_ctx_tokens) = 0;
    virtual void reset_state() = 0;

    virtual void set_inputs(std::span<const int32_t> tokens, int position) = 0;
    virtual const float* run_step(int m) = 0;
    virtual const float* run_step_eager(int m) = 0;
    virtual void run_greedy_step1() = 0;
    virtual const float* decode_logits(int32_t token, int position) = 0;

    virtual PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) = 0;
    virtual bool supports_logprobs() const noexcept { return false; }

    virtual SpecStats run_plain_decode(const float* first_logits_dev, int start_pos,
                                       int max_new_tokens, const Sampling& sampling,
                                       std::span<const int32_t> stop_ids,
                                       const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                       CancelToken cancel,
                                       std::span<const int32_t> prompt_ids = {},
                                       const std::function<void(std::span<const TokenLogprob>)>&
                                           on_token_logprobs = {}) = 0;
    virtual SpecStats run_spec_decode(const float* first_logits_dev, int start_pos,
                                      int max_new_tokens, const Sampling& sampling,
                                      std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel,
                                      std::span<const int32_t> prompt_ids = {}) = 0;

    virtual std::size_t checkpoint_bytes() const noexcept = 0;
    virtual std::size_t full_rows_bytes(int tokens) const noexcept = 0;
    virtual void save_device_checkpoint() = 0;
    virtual void save_drafter_checkpoint(draft::Drafter& drafter) {
        drafter.save_checkpoint(stream());
    }
    virtual void sync_draft_checkpoint() {}
    virtual void restore_device_checkpoint() = 0;
    virtual std::vector<int32_t> checkpoint_metadata() const { return {}; }
    virtual bool can_adopt_device_checkpoint(std::span<const int32_t> metadata,
                                             std::span<const int32_t> tokens) const {
        (void)metadata;
        (void)tokens;
        return true;
    }
    virtual bool adopt_device_checkpoint(std::span<const int32_t> metadata,
                                         std::span<const int32_t> tokens) {
        (void)metadata;
        (void)tokens;
        return true;
    }
    virtual std::vector<ConstDeviceSpan> park_read_spans(int tokens) const = 0;
    virtual std::vector<DeviceSpan> park_write_spans(int tokens) = 0;
    virtual const float* checkpoint_logits_dev() const noexcept = 0;

    virtual void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const = 0;

    virtual bool sleep_to_ram(std::size_t /*ram_floor_bytes*/) { return false; }
    virtual bool wake_from_ram() { return false; }
    virtual void clear_caches() {}
};

inline uint64_t resolve_seed(std::optional<uint64_t> seed) {
    if (seed.has_value()) return *seed;
    thread_local std::mt19937_64 rng([] {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd()};
        return std::mt19937_64(seq);
    }());
    return rng();
}

}
