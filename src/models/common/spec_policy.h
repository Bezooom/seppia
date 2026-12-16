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
inline constexpr int k_batch_max_verify_rows = 32;
inline constexpr int k_offloaded_max_verify_rows = 32;

constexpr int offloaded_slot_block_size(int active_slots) noexcept {
    return active_slots >= 9 ? 3
         : active_slots >= 5 ? 4
         : active_slots == 4 ? 5
         : active_slots == 3 ? 6
                             : 7;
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

BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots, int max_verify_rows,
                                  bool has_offloaded_experts = false, float min_cum_prob = 0.15f,
                                  int max_slots = models::k_max_active_slots) noexcept;

}  // namespace seppia::draft
