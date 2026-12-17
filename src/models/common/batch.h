#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "seppia/engine.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models {

using SlotInput = kernels::SlotInput;
using SlotError = kernels::SlotError;
using SlotSampling = kernels::head::SlotSampling;

inline constexpr int k_max_active_slots = kernels::k_max_active_slots;
inline constexpr int k_max_spec_verify_rows = kernels::k_max_spec_verify_rows;

inline constexpr std::array<int, 7> k_slot_buckets = {1, 2, 4, 8, 16, 32, 64};
inline constexpr std::array<int, 16> k_verify_bucket_rows = {
    1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};

constexpr int pick_slot_bucket(int active_slots, int max_slots = k_max_active_slots) noexcept {
    if (max_slots <= 1) return 1;
    const int clamped_active = active_slots < max_slots ? active_slots : max_slots;
    if (clamped_active <= 1) return 1;
    for (int bucket : k_slot_buckets) {
        if (clamped_active <= bucket) return bucket < max_slots ? bucket : max_slots;
    }
    return k_slot_buckets.back() < max_slots ? k_slot_buckets.back() : max_slots;
}

constexpr int pick_verify_bucket_rows(int total_rows) noexcept {
    if (total_rows <= 0) return 0;
    for (int rows : k_verify_bucket_rows) {
        if (total_rows <= rows) return rows;
    }
    return k_verify_bucket_rows.back();
}

constexpr int floor_verify_bucket_rows(int cap_rows) noexcept {
    int best_rows = 0;
    for (int rows : k_verify_bucket_rows) {
        if (rows <= cap_rows) best_rows = rows;
    }
    return best_rows;
}

constexpr int slot_bucket_index(int bucket_slots) noexcept {
    for (std::size_t i = 0; i < k_slot_buckets.size(); ++i) {
        if (bucket_slots <= k_slot_buckets[i]) return static_cast<int>(i);
    }
    return static_cast<int>(k_slot_buckets.size() - 1);
}

enum class BranchMode : uint8_t {
    any_page = 0,
    checkpointed = 1,
};

enum class SlotKind : uint8_t {
    active = 0,
    checkpoint = 1,
};

struct SlotRef {
    int32_t id = -1;
    SlotKind kind = SlotKind::active;

    constexpr bool operator==(const SlotRef&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<SlotRef>);
static_assert(!std::is_polymorphic_v<SlotRef>);

struct BatchSpec {
    BranchMode branch_mode = BranchMode::any_page;
    int page_tokens = 16;
    int min_prefix_align_tokens = 16;
    int max_slots = 1;
    int recommended_max_slots = 1;
    int max_kv_pages = 0;
    int mapped_kv_pages = 0;
    int checkpoint_slots = 0;
    std::size_t kv_page_bytes = 0;
    std::size_t slot_state_bytes = 0;
    std::size_t checkpoint_bytes = 0;
    int max_neural_spec_slots = 0;
    int max_suffix_spec_slots = 0;
    int max_spec_verify_rows = 0;
    std::size_t spec_verify_row_bytes = 0;
    int packed_prefill_cap_tokens = 0;
    bool has_offloaded_experts = false;
    bool supports_device_drafts = false;
    bool supports_batch_trees = false;

    constexpr bool supports_batching() const noexcept { return max_slots > 1; }
    constexpr bool supports_packed_prefill() const noexcept {
        return packed_prefill_cap_tokens > 0;
    }
    constexpr bool supports_spec_verify() const noexcept {
        return max_spec_verify_rows > 0 && (max_neural_spec_slots > 0 || max_suffix_spec_slots > 0);
    }
};
static_assert(std::is_trivially_copyable_v<BatchSpec>);
static_assert(!std::is_polymorphic_v<BatchSpec>);

struct PoolConfig {
    int max_slots = 1;
    int reserved_kv_pages = 0;
    int initial_kv_pages = 0;
    int checkpoint_slots = 0;
    int max_spec_verify_rows = 0;
};
static_assert(std::is_trivially_copyable_v<PoolConfig>);
static_assert(!std::is_polymorphic_v<PoolConfig>);

struct SlotSampleResult {
    int32_t token_id = -1;
    SlotError error = SlotError::none;
    std::optional<TokenLogprob> logprob;
};

struct PageKey {
    uint64_t chain_hash = 0;
    std::array<uint64_t, 4> image_digest{};
    bool has_image = false;
    uint64_t tenant_ns = 0;
    std::vector<int32_t> tokens;

    bool operator==(const PageKey&) const noexcept = default;
};

struct DeviceDraftSource {
    const int32_t* tokens_dev = nullptr;
    const kernels::TreeSpec* slot_trees_dev = nullptr;
    int stride_tokens = 0;
    bool use_trees = false;
    std::array<int8_t, k_max_active_slots> slot_src_idx{};
};
static_assert(std::is_trivially_copyable_v<DeviceDraftSource>);
static_assert(!std::is_polymorphic_v<DeviceDraftSource>);

struct BatchRequest {
    int bucket_slots = 1;
    int verify_bucket_rows = 0;
    int active_slots = 0;
    int total_rows = 0;
    std::span<const SlotInput> slots{};
    std::span<const SlotSampling> sampling{};
    std::span<const int32_t> draft_token_ids{};
    std::span<const kernels::TreeSpec> slot_trees{};
    DeviceDraftSource dev_drafts{};
    const uint32_t* bitmasks_host = nullptr;
    int bitmask_stride_words = 0;
    bool record_taps = false;
    bool allow_graph = true;

    constexpr bool is_spec_verify() const noexcept { return verify_bucket_rows > 0; }
    constexpr bool has_batch_trees() const noexcept {
        return !slot_trees.empty() || (dev_drafts.use_trees && dev_drafts.slot_trees_dev != nullptr);
    }
};

struct BatchResult {
    std::span<const int32_t> sampled_tokens{};
    std::span<const int32_t> slot_accepted_tokens{};
    std::span<const SlotError> slot_errors{};
    std::span<const kernels::SlotTreeCommit> slot_tree_commits{};
    std::span<const TokenLogprob> logprobs{};
    const uint16_t* verified_taps_bf16_dev = nullptr;
    int tap_row_stride_elems = 0;
    const float* logits_dev = nullptr;
    int64_t logits_row_stride_elems = 0;
    bool was_graph_capture = false;
};

}  // namespace seppia::models
