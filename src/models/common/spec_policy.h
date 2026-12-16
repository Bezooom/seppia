#pragma once

#include "models/common/batch.h"
#include "seppia/draft.h"

#include <array>
#include <cstdint>
#include <span>
#include <type_traits>

namespace seppia::draft {

inline constexpr int k_cost_buckets = static_cast<int>(models::k_slot_buckets.size());
inline constexpr int k_plain_warmup_rounds = 4;
inline constexpr int k_spec_warmup_rounds = 8;
inline constexpr int k_reprobe_interval_rounds = 128;
inline constexpr int k_reprobe_rounds = 4;
inline constexpr int k_baseline_refresh_rounds = 300;
inline constexpr float k_spec_shutoff_ratio = 0.98f;
inline constexpr int k_cost_window_samples = 16;

class CostLearner {
  public:
    void reset() noexcept;

    void record_step(int bucket_idx, Source source, double step_ms, int active_slots,
                     int total_accepted_tokens, bool was_graph_capture) noexcept;

    bool needs_plain_calibration(int bucket_idx) const noexcept;
    bool is_enabled(int bucket_idx, Source source) const noexcept;
    bool is_reprobing(int bucket_idx, Source source) const noexcept;
    double plain_metric(int bucket_idx) const noexcept;
    double spec_metric(int bucket_idx, Source source) const noexcept;

  private:
    struct Ring {
        std::array<double, k_cost_window_samples> samples{};
        int count = 0;
        int head = 0;

        void push(double v) noexcept;
        void clear() noexcept {
            count = 0;
            head = 0;
        }
        double trimmed_mean() const noexcept;
    };

    struct SourceState {
        Ring ring{};
        int measured_rounds = 0;
        int rounds_since_baseline = 0;
        int plain_rounds_while_off = 0;
        int reprobe_remaining = 0;
        bool disabled = false;
        bool shutoff_noted = false;
    };

    struct BucketState {
        Ring plain_ring{};
        int plain_warmup_remaining = k_plain_warmup_rounds;
        std::array<SourceState, 2> sources{};
    };

    static constexpr int source_index(Source s) noexcept {
        return s == Source::neural ? 0 : (s == Source::suffix ? 1 : -1);
    }

    std::array<BucketState, k_cost_buckets> buckets_{};
};

struct SlotPlanInput {
    int32_t slot_id = -1;
    int32_t seq_tokens = 0;
    int32_t rem_tokens = 0;
    int32_t rem_ctx_tokens = 0;
    int32_t neural_synced_pos = -1;
    int32_t max_draft_tokens = 0;
    float expected_accept = 1.0f;
    bool has_logprobs = false;
    bool has_constraint = false;
};
static_assert(std::is_trivially_copyable_v<SlotPlanInput>);
static_assert(!std::is_polymorphic_v<SlotPlanInput>);

struct Plan {
    Source source = Source::none;
    int bucket_slots = 1;
    int verify_bucket_rows = 0;
    int active_slots = 0;
    int total_rows = 0;
    bool wants_neural_reanchor = false;
    std::array<int32_t, models::k_max_active_slots> draft_tokens{};
};
static_assert(std::is_trivially_copyable_v<Plan>);
static_assert(!std::is_polymorphic_v<Plan>);

class Planner {
  public:
    static Plan build(const models::BatchSpec& spec, const SlotCaps& caps,
                      const CostLearner& learner, std::span<const SlotPlanInput> slots,
                      bool allow_multi_slot_spec = true) noexcept;
};

}  // namespace seppia::draft
