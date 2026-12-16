#include "models/common/spec_policy.h"

#include "core/perf.h"

#include <algorithm>
#include <cmath>

namespace seppia::draft {

void CostLearner::Ring::push(double v) noexcept {
    samples[static_cast<std::size_t>(head)] = v;
    head = (head + 1) % k_cost_window_samples;
    if (count < k_cost_window_samples) ++count;
}

double CostLearner::Ring::trimmed_mean() const noexcept {
    if (count <= 0) return 0.0;
    std::array<double, k_cost_window_samples> sorted{};
    for (int i = 0; i < count; ++i) sorted[static_cast<std::size_t>(i)] = samples[static_cast<std::size_t>(i)];
    std::sort(sorted.begin(), sorted.begin() + count);
    const int trim = count >= 8 ? count / 8 : (count >= 4 ? 1 : 0);
    double sum = 0.0;
    const int n = count - 2 * trim;
    for (int i = trim; i < count - trim; ++i) sum += sorted[static_cast<std::size_t>(i)];
    return n > 0 ? (sum / static_cast<double>(n)) : sorted[0];
}

void CostLearner::reset() noexcept { buckets_ = {}; }

void CostLearner::record_step(int bucket_idx, Source source, double step_ms, int active_slots,
                              int total_accepted_tokens, bool was_graph_capture) noexcept {
    if (bucket_idx <= 0 || bucket_idx >= k_cost_buckets) return;
    if (active_slots <= 1) return;
    if (was_graph_capture) return;
    if (!std::isfinite(step_ms) || step_ms <= 0.0 || active_slots <= 0 || total_accepted_tokens <= 0) {
        return;
    }

    const double metric =
        (step_ms * static_cast<double>(active_slots)) / static_cast<double>(total_accepted_tokens);
    if (!std::isfinite(metric) || metric <= 0.0) return;

    BucketState& b = buckets_[static_cast<std::size_t>(bucket_idx)];
    if (source == Source::none) {
        b.plain_ring.push(metric);
        if (b.plain_warmup_remaining > 0) --b.plain_warmup_remaining;
        for (SourceState& ss : b.sources) {
            if (!ss.disabled) continue;
            ++ss.plain_rounds_while_off;
            if (ss.plain_rounds_while_off >= k_reprobe_interval_rounds) {
                ss.plain_rounds_while_off = 0;
                ss.reprobe_remaining = k_reprobe_rounds;
                ss.ring.clear();
                ss.measured_rounds = 0;
            }
        }
        return;
    }

    const int si = source_index(source);
    if (si < 0) return;
    SourceState& ss = b.sources[static_cast<std::size_t>(si)];
    ss.ring.push(metric);
    ++ss.measured_rounds;

    const double plain = b.plain_ring.trimmed_mean();
    const double spec = ss.ring.trimmed_mean();

    if (ss.reprobe_remaining > 0) {
        --ss.reprobe_remaining;
        if (ss.reprobe_remaining == 0) {
            if (plain > 0.0 && spec < plain * static_cast<double>(k_spec_shutoff_ratio)) {
                ss.disabled = false;
                ss.rounds_since_baseline = 0;
            } else {
                ss.disabled = true;
                ss.plain_rounds_while_off = 0;
            }
        }
        return;
    }

    if (ss.disabled) return;
    ++ss.rounds_since_baseline;
    if (ss.rounds_since_baseline >= k_baseline_refresh_rounds) {
        ss.rounds_since_baseline = 0;
        b.plain_warmup_remaining = k_plain_warmup_rounds;
    }

    if (b.plain_warmup_remaining == 0 && b.plain_ring.count >= k_plain_warmup_rounds &&
        ss.measured_rounds >= k_spec_warmup_rounds && plain > 0.0 &&
        spec >= plain * static_cast<double>(k_spec_shutoff_ratio)) {
        ss.disabled = true;
        ss.plain_rounds_while_off = 0;
        if (!ss.shutoff_noted) {
            ss.shutoff_noted = true;
            perf::state().note_engine(
                "cost_learner_shutoff",
                "batched speculation slower than 0.98x plain decode; auto-disabled");
        }
    }
}

bool CostLearner::needs_plain_calibration(int bucket_idx) const noexcept {
    if (bucket_idx <= 0 || bucket_idx >= k_cost_buckets) return false;
    return buckets_[static_cast<std::size_t>(bucket_idx)].plain_warmup_remaining > 0;
}

bool CostLearner::is_enabled(int bucket_idx, Source source) const noexcept {
    if (bucket_idx < 0 || bucket_idx >= k_cost_buckets) return false;
    const int si = source_index(source);
    if (si < 0) return false;
    if (bucket_idx == 0) return true;
    const SourceState& ss = buckets_[static_cast<std::size_t>(bucket_idx)].sources[static_cast<std::size_t>(si)];
    return !ss.disabled || ss.reprobe_remaining > 0;
}

bool CostLearner::is_reprobing(int bucket_idx, Source source) const noexcept {
    if (bucket_idx < 0 || bucket_idx >= k_cost_buckets) return false;
    const int si = source_index(source);
    if (si < 0) return false;
    return buckets_[static_cast<std::size_t>(bucket_idx)].sources[static_cast<std::size_t>(si)].reprobe_remaining > 0;
}

double CostLearner::plain_metric(int bucket_idx) const noexcept {
    if (bucket_idx < 0 || bucket_idx >= k_cost_buckets) return 0.0;
    return buckets_[static_cast<std::size_t>(bucket_idx)].plain_ring.trimmed_mean();
}

double CostLearner::spec_metric(int bucket_idx, Source source) const noexcept {
    if (bucket_idx < 0 || bucket_idx >= k_cost_buckets) return 0.0;
    const int si = source_index(source);
    if (si < 0) return 0.0;
    return buckets_[static_cast<std::size_t>(bucket_idx)].sources[static_cast<std::size_t>(si)].ring.trimmed_mean();
}

Plan Planner::build(const models::BatchSpec& spec, const SlotCaps& caps,
                    const CostLearner& learner, std::span<const SlotPlanInput> slots,
                    bool allow_multi_slot_spec) noexcept {
    Plan out{};
    const int active = std::min(static_cast<int>(slots.size()), models::k_max_active_slots);
    out.active_slots = active;
    out.bucket_slots = models::pick_slot_bucket(active);
    out.total_rows = active;
    if (active <= 0 || !allow_multi_slot_spec || !spec.supports_spec_verify()) return out;

    const int bucket_idx = models::slot_bucket_index(out.bucket_slots);
    int max_verify_bucket = 0;
    for (int b : models::k_verify_bucket_rows) {
        if (b <= spec.max_spec_verify_rows) max_verify_bucket = b;
    }
    const int extra_budget = std::max(0, max_verify_bucket - active);
    if (extra_budget <= 0) return out;

    const int max_neural = std::min(spec.max_neural_spec_slots, caps.max_neural_slots);
    const int max_suffix = std::min(spec.max_suffix_spec_slots, caps.max_suffix_slots);

    const bool neural_eligible_batch = active <= max_neural && learner.is_enabled(bucket_idx, Source::neural);
    const bool suffix_eligible_batch = active <= max_suffix && learner.is_enabled(bucket_idx, Source::suffix);

    if (learner.needs_plain_calibration(bucket_idx)) {
        out.wants_neural_reanchor = neural_eligible_batch;
        return out;
    }

    auto is_slot_eligible = [](const SlotPlanInput& s) noexcept {
        return s.slot_id >= 0 && !s.has_logprobs && !s.has_constraint && s.rem_tokens > 1 &&
               s.rem_ctx_tokens > 1 && s.max_draft_tokens > 0;
    };

    Source chosen = Source::none;
    if (neural_eligible_batch) {
        bool any_synced = false;
        bool any_unsynced = false;
        for (int i = 0; i < active; ++i) {
            if (!is_slot_eligible(slots[static_cast<std::size_t>(i)])) continue;
            if (slots[static_cast<std::size_t>(i)].neural_synced_pos ==
                slots[static_cast<std::size_t>(i)].seq_tokens) {
                any_synced = true;
            } else {
                any_unsynced = true;
            }
        }
        if (any_synced) {
            chosen = Source::neural;
            out.wants_neural_reanchor = any_unsynced;
        } else if (any_unsynced) {
            out.wants_neural_reanchor = true;
            if (suffix_eligible_batch) chosen = Source::suffix;
        }
    } else if (suffix_eligible_batch) {
        chosen = Source::suffix;
    }

    if (chosen == Source::none) return out;

    std::array<int, models::k_max_active_slots> order{};
    int eligible_n = 0;
    for (int i = 0; i < active; ++i) {
        const SlotPlanInput& s = slots[static_cast<std::size_t>(i)];
        if (!is_slot_eligible(s)) continue;
        if (chosen == Source::neural && s.neural_synced_pos != s.seq_tokens) continue;
        order[static_cast<std::size_t>(eligible_n++)] = i;
    }
    if (eligible_n == 0) return out;

    std::sort(order.begin(), order.begin() + eligible_n, [&](int a, int b) {
        const float ga = slots[static_cast<std::size_t>(a)].expected_accept;
        const float gb = slots[static_cast<std::size_t>(b)].expected_accept;
        if (ga != gb) return ga > gb;
        return a < b;
    });

    const int slot_draft_cap = active >= 8 ? 2 : (active >= 4 ? 3 : (active == 3 ? 4 : 16));
    int rem_extra = extra_budget;
    int assigned_extra = 0;
    for (int k = 0; k < eligible_n && rem_extra > 0; ++k) {
        const int idx = order[static_cast<std::size_t>(k)];
        const SlotPlanInput& s = slots[static_cast<std::size_t>(idx)];
        const int cap =
            std::min({slot_draft_cap, s.max_draft_tokens, s.rem_tokens - 1, s.rem_ctx_tokens - 1, rem_extra});
        if (cap <= 0) continue;
        out.draft_tokens[static_cast<std::size_t>(idx)] = cap;
        rem_extra -= cap;
        assigned_extra += cap;
    }

    if (assigned_extra <= 0) return out;
    out.source = chosen;
    out.total_rows = active + assigned_extra;
    out.verify_bucket_rows = models::pick_verify_bucket_rows(out.total_rows);
    return out;
}

}  // namespace seppia::draft
