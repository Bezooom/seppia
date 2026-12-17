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

  private:
    static int chance_bin(float prob) noexcept;
    bool is_recent(int rows) const noexcept;
    double base_cost(int rows) const noexcept;
    double base_cost_from(int rows, bool recent_only) const noexcept;

    bool has_offloaded_experts_ = false;
    bool is_configured_ = false;
    double scale_ms_ = 0.0;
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

}  // namespace seppia::draft
