#pragma once

#include "models/common/batch.h"
#include "seppia/draft.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <type_traits>

namespace seppia::draft {

inline constexpr int k_spec_min_draft_tokens = 2;
inline constexpr int k_batch_max_verify_rows = 48;
inline constexpr int k_offloaded_max_verify_rows = 32;

constexpr int offloaded_slot_block_size(int active_slots) noexcept {
    return active_slots >= 9 ? 3
         : active_slots >= 5 ? 4
         : active_slots == 4 ? 5
         : active_slots == 3 ? 6
                             : 7;
}

constexpr int batch_tree_nodes(int active_slots, int verify_row_cap, int max_draft_tokens,
                               bool has_offloaded_experts = false) noexcept {
    if (active_slots < 2 || active_slots > kernels::k_max_batch_tree_slots ||
        max_draft_tokens < 3) {
        return 0;
    }
    const int eff_cap = (verify_row_cap > 0) ? std::min(verify_row_cap, 32) : 32;
    int nodes = eff_cap / active_slots;
    if (has_offloaded_experts) {
        const int off_cap = active_slots >= 5 ? 4 : (active_slots == 4 ? 5 : 6);
        if (nodes > off_cap) nodes = off_cap;
    }
    const int max_nodes = std::min(kernels::k_max_tree_nodes, max_draft_tokens + 1);
    if (nodes > max_nodes) nodes = max_nodes;
    return nodes >= 4 ? nodes : 0;
}

constexpr int effective_verify_row_cap(int active_slots, int max_verify_rows,
                                       bool has_offloaded_experts) noexcept {
    if (active_slots <= 0 || max_verify_rows <= active_slots) {
        return std::max(0, active_slots);
    }
    int capped_rows = std::min(max_verify_rows, models::k_max_spec_verify_rows);
    if (active_slots > 1) {
        capped_rows = std::min(capped_rows, k_batch_max_verify_rows);
    }
    if (has_offloaded_experts && active_slots > 1) {
        const int offloaded_cap =
            std::min(k_offloaded_max_verify_rows,
                     active_slots * offloaded_slot_block_size(active_slots));
        capped_rows = std::min(capped_rows, offloaded_cap);
    }
    return models::floor_verify_bucket_rows(capped_rows);
}

struct SlotDraftCandidate {
    int32_t slot_id = -1;
    int32_t max_allowed_drafts = 0;
    int32_t proposed_count = 0;
    bool has_neural = false;
    bool has_suffix = false;
    const float* step_probs = nullptr;
};
static_assert(std::is_trivially_copyable_v<SlotDraftCandidate>);
static_assert(!std::is_polymorphic_v<SlotDraftCandidate>);

struct BatchWindowPlan {
    std::array<int32_t, models::k_max_active_slots> chosen_drafts{};
    int total_rows = 0;
    int verify_bucket_rows = 0;
    bool use_spec = false;
};
static_assert(std::is_trivially_copyable_v<BatchWindowPlan>);
static_assert(!std::is_polymorphic_v<BatchWindowPlan>);

class DraftPolicy {
  public:
    static constexpr int k_max_rows = 64;
    static constexpr int k_chance_bins = 9;
    static constexpr int k_evict_tree_rows = 5;
    static constexpr int k_full_tree_rows = 8;
    static constexpr int k_cascade_bucket_rows = 16;
    static constexpr int k_min_batch_tree_nodes = 4;
    static constexpr int k_max_batch_tree_nodes = 8;
    static constexpr int k_batch_tree_slots = k_max_batch_tree_nodes - k_min_batch_tree_nodes + 1;

    explicit DraftPolicy(bool has_offloaded_experts = false) noexcept;

    void configure(bool has_offloaded_experts) noexcept;
    void reset() noexcept;

    double cost_ms(int rows) const noexcept;
    double chance_rate(float prob) const noexcept;
    bool is_unmeasured(int rows) const noexcept;
    bool is_configured() const noexcept { return is_configured_; }

    int choose_solo_tree_rows(float exp_tokens_5, float exp_tokens_8,
                              bool deterministic = false) const noexcept;
    int choose_batch_tree_nodes(int active_slots, int max_nodes,
                                bool deterministic = false) const noexcept;
    bool should_try_solo_cascade(float depth7_prob, float exp_tokens_8,
                                 bool deterministic = false) const noexcept;
    bool should_commit_solo_cascade(float exp_tokens_8, float exp_tokens_cascade,
                                    int cascade_bucket_rows,
                                    bool deterministic = false) const noexcept;

    void observe_cost(int rows, double round_ms) noexcept;
    void observe_chances(std::span<const float> step_probs, int accepted_drafts) noexcept;
    void observe_batch_tree_accept(int tree_nodes, double mean_accepted_drafts_per_slot) noexcept;
    void observe_spill_miss_rate(float miss_frac_ema) noexcept;
    float spill_miss_rate() const noexcept { return spill_miss_rate_; }

  private:
    static int chance_bin(float prob) noexcept;
    bool is_recent(int rows) const noexcept;
    double scaled_prior_shape(int rows) const noexcept;
    double base_cost(int rows) const noexcept;
    double base_cost_from(int rows, bool recent_only) const noexcept;

    bool has_offloaded_experts_ = false;
    bool is_configured_ = false;
    double scale_ms_ = 0.0;
    float spill_miss_rate_ = 0.0f;
    int64_t round_count_ = 0;
    std::array<double, k_max_rows + 1> prior_shape_{};
    std::array<double, k_max_rows + 1> base_cost_{};
    std::array<double, k_max_rows + 1> base_samples_{};
    std::array<int64_t, k_max_rows + 1> seen_round_{};
    std::array<double, k_chance_bins> chance_ok_{};
    std::array<double, k_chance_bins> chance_trials_{};
    std::array<double, k_batch_tree_slots> tree_accept_ema_{};
    std::array<double, k_batch_tree_slots> tree_accept_samples_{};
};
static_assert(std::is_trivially_copyable_v<DraftPolicy>);
static_assert(!std::is_polymorphic_v<DraftPolicy>);

BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots, int max_verify_rows,
                                  bool has_offloaded_experts = false, float min_cum_prob = 0.15f,
                                  int max_slots = models::k_max_active_slots,
                                  const DraftPolicy* policy = nullptr) noexcept;

inline constexpr int k_spec_min_warm_rounds = 8;
inline constexpr int k_spec_default_plain_probe_rounds = 4;
inline constexpr int k_spec_default_confirm_rounds = 4;
inline constexpr int k_spec_default_paused_retry_rounds = 64;
inline constexpr int k_spec_default_low_accept_streak = 4;

enum class SpecGateMode : uint8_t {
    active = 0,
    plain_probe = 1,
    confirming = 2,
    paused = 3,
};

struct SpecPolicyConfig {
    int min_warm_rounds = k_spec_min_warm_rounds;
    int plain_probe_rounds = k_spec_default_plain_probe_rounds;
    int confirm_spec_rounds = k_spec_default_confirm_rounds;
    int paused_retry_rounds = k_spec_default_paused_retry_rounds;
    int min_low_accept_streak = k_spec_default_low_accept_streak;
    double min_accept_tokens = 0.15;
    double plain_lead_margin = 1.05;
    double plain_far_margin = 1.20;
    float min_confidence = 0.0f;
    float min_cum_confidence = 0.0f;
    float spill_min_miss_rate = 0.05f;
    float spill_max_miss_rate = 0.45f;
    bool adaptive_depth_enabled = false;
};
static_assert(std::is_trivially_copyable_v<SpecPolicyConfig>);
static_assert(!std::is_polymorphic_v<SpecPolicyConfig>);

class SpecPolicy {
  public:
    SpecPolicy() noexcept = default;
    explicit SpecPolicy(SpecPolicyConfig cfg) noexcept;

    void configure(SpecPolicyConfig cfg) noexcept;
    const SpecPolicyConfig& config() const noexcept { return cfg_; }

    void reset_request() noexcept;
    void renew_lone_request(double anchor_plain_tok_s = 0.0) noexcept;

    void observe_spill_miss_rate(float miss_frac_ema) noexcept;
    float spill_miss_rate() const noexcept { return spill_miss_rate_; }

    void observe_spec_round(int proposed_draft_tokens, int accepted_draft_tokens,
                            double round_ms = 0.0) noexcept;
    void observe_plain_round(int emitted_tokens = 1, double round_ms = 0.0) noexcept;

    SpecGateMode mode() const noexcept { return mode_; }
    bool is_paused() const noexcept { return mode_ == SpecGateMode::paused; }
    bool is_probing_plain() const noexcept { return mode_ == SpecGateMode::plain_probe; }
    bool is_confirming() const noexcept { return mode_ == SpecGateMode::confirming; }
    bool is_warming() const noexcept {
        return mode_ == SpecGateMode::active && spec_rounds_ < cfg_.min_warm_rounds;
    }
    bool should_speculate() const noexcept {
        return mode_ == SpecGateMode::active || mode_ == SpecGateMode::confirming;
    }

    int spec_rounds() const noexcept { return spec_rounds_; }
    int paused_rounds() const noexcept { return paused_rounds_; }
    int low_accept_streak() const noexcept { return low_accept_streak_; }
    double accept_ema_tokens() const noexcept { return accept_ema_tokens_; }
    double spec_tok_s() const noexcept { return spec_tok_s_; }
    double plain_tok_s() const noexcept { return plain_tok_s_; }

    bool has_confidence_early_stop() const noexcept {
        return cfg_.min_confidence > 0.0f || cfg_.min_cum_confidence > 0.0f;
    }
    bool should_early_stop(float step_prob, float cumulative_prob) const noexcept;
    int trim_draft_by_confidence(std::span<const float> step_probs,
                                 int max_draft_tokens) const noexcept;

    int choose_draft_depth(int max_draft_tokens, bool max_tokens_explicit = false) const noexcept;

  private:
    void clear_request_state() noexcept;
    void evaluate_active_gate() noexcept;
    void finish_confirm_window() noexcept;
    void finish_plain_probe() noexcept;

    SpecPolicyConfig cfg_{};
    SpecGateMode mode_ = SpecGateMode::active;
    int spec_rounds_ = 0;
    int low_accept_streak_ = 0;
    int probe_rounds_ = 0;
    int confirm_rounds_ = 0;
    int paused_rounds_ = 0;
    int rounds_since_probe_ = 0;
    double accept_ema_tokens_ = 1.0;
    double spec_tok_s_ = 0.0;
    double plain_tok_s_ = 0.0;
    double probe_tokens_ = 0.0;
    double probe_ms_ = 0.0;
    double confirm_tokens_ = 0.0;
    double confirm_ms_ = 0.0;
    float spill_miss_rate_ = 0.0f;
};
static_assert(std::is_trivially_copyable_v<SpecPolicy>);
static_assert(!std::is_polymorphic_v<SpecPolicy>);

class BatchSpecGate {
  public:
    BatchSpecGate() noexcept = default;
    explicit BatchSpecGate(SpecPolicyConfig cfg) noexcept;

    void configure(SpecPolicyConfig cfg) noexcept;
    const SpecPolicyConfig& config() const noexcept { return cfg_; }

    void reset_all() noexcept;
    void bind_slot(int32_t slot_id, uint64_t request_id) noexcept;
    void release_slot(int32_t slot_id) noexcept;

    SpecPolicy& lone(int32_t slot_id, uint64_t request_id) noexcept;
    SpecPolicy& slot(int32_t slot_id, uint64_t request_id) noexcept;
    const SpecPolicy& slot_policy(int32_t slot_id) const noexcept;

    void observe_spill_miss_rate(float miss_frac_ema) noexcept;
    float spill_miss_rate() const noexcept { return spill_miss_rate_; }
    double lone_plain_anchor_tok_s() const noexcept { return lone_plain_anchor_tok_s_; }
    uint64_t lone_request_id() const noexcept { return lone_req_id_; }

  private:
    static std::size_t slot_index(int32_t slot_id) noexcept;
    void capture_lone_anchor(int32_t slot_id) noexcept;

    SpecPolicyConfig cfg_{};
    std::array<SpecPolicy, models::k_max_active_slots> slots_{};
    std::array<uint64_t, models::k_max_active_slots> slot_req_ids_{};
    uint64_t lone_req_id_ = 0;
    int32_t lone_slot_id_ = -1;
    double lone_plain_anchor_tok_s_ = 0.0;
    float spill_miss_rate_ = 0.0f;
};
static_assert(std::is_trivially_copyable_v<BatchSpecGate>);
static_assert(!std::is_polymorphic_v<BatchSpecGate>);

}  // namespace seppia::draft
