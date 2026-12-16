#pragma once

#include "seppia/engine.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia {

struct FakeConfig {
    std::string model_id = "inkling-2-mini-fake";
    int max_ctx_tokens = 65536;
    int max_batch_slots = 1;
    int device_index = 0;
    bool has_vision = true;
    image::GridSpec vision_grid{};
    bool supports_prompt_logprobs = false;
    bool supports_ram_park = false;
    int max_batch = 1;
    std::size_t resident_vram_bytes = 0;
    double prefill_delay_s = 0.0;
    double token_delay_s = 0.0;
    int chunk_tokens = 1;
    std::vector<int32_t> default_tokens = {101, 102, 103, 104};
    std::function<std::vector<int32_t>(const Prompt&)> responder;
    std::function<TokenLogprob(int32_t token, int top_k)> logprob_fn;
    std::function<void()> on_prefill_start;
    std::function<void()> on_start;
    LiveStats initial_stats{};
};

class FakeEngine final : public Engine {
  public:
    struct Call {
        std::vector<int32_t> prompt_ids;
        int max_new_tokens = 0;
        Sampling sampling{};
        int image_count = 0;
        int image_tokens = 0;
        std::array<int, 4> checkpoint_splits{0, 0, 0, 0};
        int checkpoint_split_count = 0;
        uint64_t tenant_ns = 0;
        int yielded_tokens = 0;
        FinishReason finish = FinishReason::stop;
        bool cancelled = false;
        bool done = false;
    };

    explicit FakeEngine(FakeConfig config = {});

    std::string_view model_id() const noexcept override { return config_.model_id; }
    int max_ctx_tokens() const noexcept override { return config_.max_ctx_tokens; }
    int max_batch_slots() const noexcept override {
        return config_.max_batch_slots > 1 ? config_.max_batch_slots : 1;
    }
    bool has_vision() const noexcept override { return config_.has_vision; }
    image::GridSpec vision_grid() const noexcept override { return config_.vision_grid; }
    bool supports_logprobs() const noexcept override { return supports_logprobs_; }
    bool supports_prompt_logprobs() const noexcept override {
        return config_.supports_prompt_logprobs;
    }
    std::size_t resident_vram_bytes() const noexcept override;
    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;
    bool is_parked() const noexcept override;
    void clear_caches(tier::TierMask mask = tier::TierMask::all) override;
    int max_batch() const noexcept override;
    bool set_max_batch_limit(int max_batch) noexcept override;
    LiveStats live_stats() const override;

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens,
        CancelToken cancel = {},
        const std::function<void(int reused_tokens, int cache_created_tokens)>& on_prefill = {},
        const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs = {},
        const std::function<void(int done, int total)>& on_prefill_progress = {}) override;

    void set_supports_logprobs(bool v) noexcept { supports_logprobs_ = v; }

    std::vector<Call> calls() const;
    int sleep_count() const noexcept;
    int wake_count() const noexcept;
    int clear_cache_count() const noexcept;
    tier::TierMask last_clear_mask() const noexcept;

  private:
    static bool sleep_cancellable(double delay_s, CancelToken cancel);
    int image_tile_tokens(const PromptImage& img) const noexcept;

    FakeConfig config_;
    bool supports_logprobs_ = true;
    mutable std::mutex mu_;
    LiveStats stats_;
    std::vector<int32_t> last_seq_;
    uint64_t last_tenant_ns_ = 0;
    std::vector<int32_t> last_ckpt_seq_;
    uint64_t last_ckpt_tenant_ns_ = 0;
    bool parked_ = false;
    int sleep_count_ = 0;
    int wake_count_ = 0;
    int clear_cache_count_ = 0;
    tier::TierMask last_clear_mask_ = tier::TierMask::none;
    int max_batch_limit_ = 1;
    std::vector<Call> calls_;
};

}  // namespace seppia
