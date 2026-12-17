#include "models/common/spec_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace seppia::draft {
namespace {

constexpr int k_max_window_candidates = 512;
constexpr double k_scale_alpha = 0.25;
constexpr double k_cost_alpha = 0.25;
constexpr double k_base_prior_samples = 1.0;
constexpr int k_probe_rounds = 1;
constexpr int64_t k_stale_rounds = 64;
constexpr double k_chance_decay = 0.98;
constexpr double k_chance_prior_trials = 10.0;
constexpr float k_cascade_min_depth7_prob = 0.35f;
constexpr double k_cascade_pass2_cost_frac = 0.05;
constexpr double k_cascade_optimistic_gain = 4.2;
constexpr double k_evict_probe_delta_tokens = 0.15;
constexpr double k_evict_hysteresis = 1.05;
constexpr double k_batch_probe_avg_prob = 0.20;
constexpr double k_tree_accept_prior_weight = 4.0;
constexpr double k_tree_accept_alpha = 0.15;
constexpr double k_tree_probe_samples = 2.0;

constexpr std::array<double, DraftPolicy::k_batch_tree_slots> k_tree_accept_prior = {
    1.50, 1.78, 1.98, 2.08, 2.15};

constexpr std::array<float, DraftPolicy::k_chance_bins - 1> k_chance_edges = {
    0.30f, 0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 0.98f, 0.995f};

struct StepCandidate {
    int16_t slot_index = 0;
    int16_t step_index = 0;
    float joint_prob = 0.0f;
};

void build_prior_shape(bool has_offloaded_experts,
                       std::array<double, DraftPolicy::k_max_rows + 1>& shape) noexcept {
    constexpr double k_unhit_prob = 248.0 / 256.0;
    constexpr double k_one_hit = 1.0 - k_unhit_prob;
    const double expert_slope = has_offloaded_experts ? 0.12 : 0.035;
    const double row_slope = has_offloaded_experts ? 0.020 : 0.008;
    shape[0] = 0.0;
    shape[1] = 1.0;
    double unhit_pow = k_unhit_prob;
    for (int rows = 2; rows <= DraftPolicy::k_max_rows; ++rows) {
        unhit_pow *= k_unhit_prob;
        const double unique_mult = (1.0 - unhit_pow) / k_one_hit;
        const double wide_head_cliff =
            (rows > 32) ? (0.30 * static_cast<double>(rows - 32) / 16.0) : 0.0;
        shape[static_cast<std::size_t>(rows)] =
            1.0 + expert_slope * (unique_mult - 1.0) + row_slope * static_cast<double>(rows - 1) +
            wide_head_cliff;
    }
}

BatchWindowPlan plan_batch_window_online(std::span<const SlotDraftCandidate> slots, int active_slots,
                                         int row_cap, int min_bucket_rows,
                                         const DraftPolicy& policy) noexcept {
    BatchWindowPlan out{};
    out.total_rows = active_slots;

    std::array<StepCandidate, k_max_window_candidates> candidates{};
    int candidate_count = 0;
    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        const SlotDraftCandidate& slot = slots[static_cast<std::size_t>(slot_index)];
        if (slot.slot_id < 0 || slot.max_allowed_drafts <= 0 || slot.proposed_count <= 0 ||
            slot.step_probs == nullptr) {
            continue;
        }
        const int limit_tokens = std::min(slot.max_allowed_drafts, slot.proposed_count);
        float joint_prob = 1.0f;
        for (int step_index = 0; step_index < limit_tokens; ++step_index) {
            joint_prob *= std::clamp(slot.step_probs[step_index], 0.0f, 1.0f);
            if (joint_prob <= 0.0f) break;
            if (candidate_count < k_max_window_candidates) {
                candidates[static_cast<std::size_t>(candidate_count++)] = StepCandidate{
                    static_cast<int16_t>(slot_index), static_cast<int16_t>(step_index), joint_prob};
            }
        }
    }
    if (candidate_count == 0) return out;

    const int floor_steps =
        std::min(active_slots == 4 ? 2 : 3,
                 std::max(1, (row_cap - active_slots) / std::max(1, active_slots)));
    std::sort(candidates.begin(), candidates.begin() + candidate_count,
              [floor_steps](const StepCandidate& lhs, const StepCandidate& rhs) noexcept {
                  const bool lhs_floor = (lhs.step_index < floor_steps);
                  const bool rhs_floor = (rhs.step_index < floor_steps);
                  if (lhs_floor != rhs_floor) return lhs_floor;
                  if (lhs_floor && lhs.step_index != rhs.step_index) {
                      return lhs.step_index < rhs.step_index;
                  }
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  return lhs.slot_index < rhs.slot_index;
              });

    const int max_draft_rows = std::min(candidate_count, row_cap - active_slots);
    if (max_draft_rows <= 0) return out;

    std::array<double, k_max_window_candidates + 1> prefix_exp{};
    prefix_exp[0] = 0.0;
    for (int i = 0; i < max_draft_rows; ++i) {
        prefix_exp[static_cast<std::size_t>(i + 1)] =
            prefix_exp[static_cast<std::size_t>(i)] +
            static_cast<double>(candidates[static_cast<std::size_t>(i)].joint_prob);
    }

    const int max_needed_bucket =
        std::min(row_cap, models::pick_verify_bucket_rows(active_slots + max_draft_rows));
    const double avg_exp_drafts =
        prefix_exp[static_cast<std::size_t>(max_draft_rows)] / static_cast<double>(active_slots);
    const int floor_bucket =
        (active_slots >= 5)
            ? std::min(max_needed_bucket,
                       models::pick_verify_bucket_rows(
                           std::min(row_cap, active_slots * (1 + floor_steps))))
            : ((active_slots == 4 && row_cap >= 20 && avg_exp_drafts >= 0.8)
                   ? std::min(max_needed_bucket, 20)
                   : min_bucket_rows);
    const int min_eval_bucket = std::max(min_bucket_rows, floor_bucket);
    std::array<int, models::k_verify_bucket_rows.size()> eval_buckets{};
    int eval_count = 0;
    for (int bucket_rows : models::k_verify_bucket_rows) {
        if (bucket_rows < min_eval_bucket || bucket_rows > max_needed_bucket) continue;
        eval_buckets[static_cast<std::size_t>(eval_count++)] = bucket_rows;
    }
    if (eval_count == 0) return out;

    int best_idx = -1;
    int best_take = 0;
    double best_rate = static_cast<double>(active_slots) / policy.cost_ms(min_bucket_rows);
    for (int i = 0; i < eval_count; ++i) {
        const int bucket_rows = eval_buckets[static_cast<std::size_t>(i)];
        const int take = std::min(max_draft_rows, bucket_rows - active_slots);
        if (take <= 0) continue;
        const double exp_tokens =
            static_cast<double>(active_slots) + prefix_exp[static_cast<std::size_t>(take)];
        const double rate = exp_tokens / policy.cost_ms(bucket_rows);
        if (rate > best_rate) {
            best_rate = rate;
            best_idx = i;
            best_take = take;
        }
    }

    const int next_idx = best_idx + 1;
    if (next_idx < eval_count) {
        const int next_bucket = eval_buckets[static_cast<std::size_t>(next_idx)];
        const int next_take = std::min(max_draft_rows, next_bucket - active_slots);
        if (next_take > best_take && policy.is_unmeasured(next_bucket)) {
            const double delta_exp = prefix_exp[static_cast<std::size_t>(next_take)] -
                                     prefix_exp[static_cast<std::size_t>(best_take)];
            const double avg_marginal = delta_exp / static_cast<double>(next_take - best_take);
            if (avg_marginal >= k_batch_probe_avg_prob) {
                best_idx = next_idx;
                best_take = next_take;
            }
        }
    }

    if (best_idx < 0 || best_take <= 0) return out;

    for (int i = 0; i < best_take; ++i) {
        const StepCandidate& c = candidates[static_cast<std::size_t>(i)];
        int32_t& chosen = out.chosen_drafts[static_cast<std::size_t>(c.slot_index)];
        if (c.step_index == chosen) {
            chosen = static_cast<int32_t>(c.step_index) + 1;
        }
    }
    int selected_rows = 0;
    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        selected_rows += out.chosen_drafts[static_cast<std::size_t>(slot_index)];
    }
    if (selected_rows <= 0) return out;

    out.total_rows = active_slots + selected_rows;
    out.verify_bucket_rows =
        models::pick_verify_bucket_rows(std::max(out.total_rows, min_bucket_rows));
    out.use_spec = true;
    return out;
}

}  // namespace

DraftPolicy::DraftPolicy(bool has_offloaded_experts) noexcept {
    configure(has_offloaded_experts);
}

void DraftPolicy::configure(bool has_offloaded_experts) noexcept {
    has_offloaded_experts_ = has_offloaded_experts;
    is_configured_ = true;
    build_prior_shape(has_offloaded_experts_, prior_shape_);
    reset();
}

void DraftPolicy::reset() noexcept {
    scale_ms_ = 0.0;
    round_count_ = 0;
    base_cost_.fill(0.0);
    base_samples_.fill(0.0);
    seen_round_.fill(0);
    chance_ok_.fill(0.0);
    chance_trials_.fill(0.0);
    tree_accept_ema_ = k_tree_accept_prior;
    tree_accept_samples_.fill(0.0);
}

int DraftPolicy::chance_bin(float prob) noexcept {
    int bin = 0;
    while (bin < k_chance_bins - 1 && prob >= k_chance_edges[static_cast<std::size_t>(bin)]) {
        ++bin;
    }
    return bin;
}

double DraftPolicy::chance_rate(float prob) const noexcept {
    const int bin = chance_bin(prob);
    const auto bi = static_cast<std::size_t>(bin);
    const double clamped = std::clamp(static_cast<double>(prob), 0.0, 1.0);
    return (chance_ok_[bi] + k_chance_prior_trials * clamped) /
           (chance_trials_[bi] + k_chance_prior_trials);
}

bool DraftPolicy::is_recent(int rows) const noexcept {
    const auto idx = static_cast<std::size_t>(std::clamp(rows, 1, k_max_rows));
    return base_samples_[idx] > 0.0 && (round_count_ - seen_round_[idx]) <= k_stale_rounds;
}

bool DraftPolicy::is_unmeasured(int rows) const noexcept {
    const auto idx = static_cast<std::size_t>(std::clamp(rows, 1, k_max_rows));
    return base_samples_[idx] < (k_base_prior_samples + static_cast<double>(k_probe_rounds)) ||
           !is_recent(rows);
}

double DraftPolicy::base_cost_from(int rows, bool recent_only) const noexcept {
    int lo = 0;
    int hi = 0;
    int below = 0;
    for (int u = 1; u <= k_max_rows; ++u) {
        const auto ui = static_cast<std::size_t>(u);
        if (u == rows || base_samples_[ui] <= 0.0 || (recent_only && !is_recent(u))) continue;
        if (u < rows) {
            below = lo;
            lo = u;
        } else if (hi == 0) {
            hi = u;
        }
    }
    const auto ri = static_cast<std::size_t>(rows);
    if (lo > 0 && hi > 0) {
        const auto li = static_cast<std::size_t>(lo);
        const auto hii = static_cast<std::size_t>(hi);
        return base_cost_[li] + (base_cost_[hii] - base_cost_[li]) *
                                    static_cast<double>(rows - lo) /
                                    static_cast<double>(hi - lo);
    }
    if (lo > 0 && below > 0) {
        const auto li = static_cast<std::size_t>(lo);
        const auto bi = static_cast<std::size_t>(below);
        const double slope =
            std::max(0.0, (base_cost_[li] - base_cost_[bi]) / static_cast<double>(lo - below));
        return base_cost_[li] + slope * static_cast<double>(rows - lo);
    }
    if (lo > 0) {
        const auto li = static_cast<std::size_t>(lo);
        return base_cost_[li] * prior_shape_[ri] / prior_shape_[li];
    }
    if (hi > 0) {
        const auto hii = static_cast<std::size_t>(hi);
        return base_cost_[hii] * prior_shape_[ri] / prior_shape_[hii];
    }
    return -1.0;
}

double DraftPolicy::base_cost(int rows) const noexcept {
    const int clamped = std::clamp(rows, 1, k_max_rows);
    const auto idx = static_cast<std::size_t>(clamped);
    if (is_recent(clamped)) return base_cost_[idx];
    for (const bool recent_only : {true, false}) {
        const double est = base_cost_from(clamped, recent_only);
        if (est > 0.0) return est;
    }
    return prior_shape_[idx];
}

double DraftPolicy::cost_ms(int rows) const noexcept {
    const int clamped = std::clamp(rows, 1, k_max_rows);
    const double scale = scale_ms_ > 0.0 ? scale_ms_ : 1.0;
    return std::max(1e-6, scale * base_cost(clamped));
}

int DraftPolicy::choose_solo_tree_rows(float exp_tokens_5, float exp_tokens_8,
                                       bool deterministic) const noexcept {
    if (exp_tokens_5 <= 0.0f || exp_tokens_8 <= 0.0f) return k_full_tree_rows;
    const double e5 = static_cast<double>(exp_tokens_5);
    const double e8 = std::max(e5, static_cast<double>(exp_tokens_8));
    if (deterministic) {
        const double c5 = prior_shape_[static_cast<std::size_t>(k_evict_tree_rows)];
        const double c8 = prior_shape_[static_cast<std::size_t>(k_full_tree_rows)];
        return (e5 * c8 > e8 * c5 * k_evict_hysteresis) ? k_evict_tree_rows : k_full_tree_rows;
    }
    if (is_unmeasured(k_evict_tree_rows) && (e8 - e5) < k_evict_probe_delta_tokens) {
        return k_evict_tree_rows;
    }
    if (is_unmeasured(k_full_tree_rows) && (e8 - e5) >= k_evict_probe_delta_tokens) {
        return k_full_tree_rows;
    }
    const double c5 = cost_ms(k_evict_tree_rows);
    const double c8 = cost_ms(k_full_tree_rows);
    return (e5 * c8 > e8 * c5 * k_evict_hysteresis) ? k_evict_tree_rows : k_full_tree_rows;
}

int DraftPolicy::choose_batch_tree_nodes(int active_slots, int max_nodes,
                                         bool deterministic) const noexcept {
    const int cap = std::min(max_nodes, k_max_batch_tree_nodes);
    if (active_slots < 2 || cap <= k_min_batch_tree_nodes) return cap;

    std::array<int, 4> cands{};
    std::array<int, 4> buckets{};
    int cand_count = 0;
    for (const int k : {4, 5, 6, 8}) {
        if (k < k_min_batch_tree_nodes || k > cap || active_slots * k > 32) continue;
        const int b = models::pick_verify_bucket_rows(active_slots * k);
        if (cand_count > 0 && buckets[static_cast<std::size_t>(cand_count - 1)] == b) {
            cands[static_cast<std::size_t>(cand_count - 1)] = k;
        } else if (cand_count == 0 || cands[static_cast<std::size_t>(cand_count - 1)] != k) {
            cands[static_cast<std::size_t>(cand_count)] = k;
            buckets[static_cast<std::size_t>(cand_count)] = b;
            ++cand_count;
        }
    }
    if (cand_count <= 1) return cand_count == 1 ? cands[0] : cap;

    if (deterministic) {
        int best_k = cands[static_cast<std::size_t>(cand_count - 1)];
        double best_rate = -1.0;
        for (int i = 0; i < cand_count; ++i) {
            const int k = cands[static_cast<std::size_t>(i)];
            const int b = buckets[static_cast<std::size_t>(i)];
            const double acc =
                k_tree_accept_prior[static_cast<std::size_t>(k - k_min_batch_tree_nodes)];
            const double rate =
                (1.0 + acc) / std::max(1e-6, prior_shape_[static_cast<std::size_t>(b)]);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    int probe_k = 0;
    double min_probe_samples = k_tree_probe_samples;
    for (int i = 0; i < cand_count; ++i) {
        const int k = cands[static_cast<std::size_t>(i)];
        if (k < 5) continue;
        const auto ti = static_cast<std::size_t>(k - k_min_batch_tree_nodes);
        const int b = buckets[static_cast<std::size_t>(i)];
        if (tree_accept_samples_[ti] < min_probe_samples) {
            min_probe_samples = tree_accept_samples_[ti];
            probe_k = k;
        } else if (probe_k == 0 && is_unmeasured(b)) {
            probe_k = k;
        }
    }
    if (probe_k > 0) return probe_k;

    int best_k = cands[static_cast<std::size_t>(cand_count - 1)];
    double best_rate = -1.0;
    double prev_acc = 0.0;
    for (int i = 0; i < cand_count; ++i) {
        const int k = cands[static_cast<std::size_t>(i)];
        const int b = buckets[static_cast<std::size_t>(i)];
        const auto ti = static_cast<std::size_t>(k - k_min_batch_tree_nodes);
        const double acc = std::max(prev_acc, tree_accept_ema_[ti]);
        prev_acc = acc;
        const double rate = (1.0 + acc) / cost_ms(b);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

bool DraftPolicy::should_try_solo_cascade(float depth7_prob, float exp_tokens_8,
                                          bool deterministic) const noexcept {
    if (deterministic || depth7_prob < k_cascade_min_depth7_prob || exp_tokens_8 <= 1.0f) {
        return false;
    }
    if (is_unmeasured(k_cascade_bucket_rows)) return true;
    const double e8 = static_cast<double>(exp_tokens_8);
    const double optimistic_e16 =
        e8 + static_cast<double>(depth7_prob) * k_cascade_optimistic_gain;
    const double c8 = cost_ms(k_full_tree_rows);
    const double c16_total = cost_ms(k_cascade_bucket_rows) + k_cascade_pass2_cost_frac * c8;
    return optimistic_e16 * c8 > e8 * c16_total;
}

bool DraftPolicy::should_commit_solo_cascade(float exp_tokens_8, float exp_tokens_cascade,
                                             int cascade_bucket_rows,
                                             bool deterministic) const noexcept {
    if (exp_tokens_cascade <= exp_tokens_8 + 0.5f) return false;
    const int bucket = std::clamp(cascade_bucket_rows, k_full_tree_rows + 1, k_max_rows);
    if (!deterministic && is_unmeasured(bucket)) return true;
    const double c8 = deterministic ? prior_shape_[static_cast<std::size_t>(k_full_tree_rows)]
                                    : cost_ms(k_full_tree_rows);
    const double cb =
        deterministic ? prior_shape_[static_cast<std::size_t>(bucket)] : cost_ms(bucket);
    return static_cast<double>(exp_tokens_cascade) * c8 >
           static_cast<double>(exp_tokens_8) * cb;
}

void DraftPolicy::observe_cost(int rows, double round_ms) noexcept {
    if (!std::isfinite(round_ms) || round_ms <= 0.0) return;
    const int clamped = std::clamp(rows, 1, k_max_rows);
    const auto idx = static_cast<std::size_t>(clamped);
    ++round_count_;
    if (scale_ms_ <= 0.0) {
        scale_ms_ = round_ms / std::max(1e-6, prior_shape_[idx]);
    }
    if (!is_recent(clamped)) {
        base_cost_[idx] = base_cost(clamped);
        base_samples_[idx] = k_base_prior_samples;
    }
    const double cur_base = std::max(1e-6, base_cost_[idx]);
    scale_ms_ += k_scale_alpha * (round_ms / cur_base - scale_ms_);
    scale_ms_ = std::max(1e-6, scale_ms_);
    const double weight = std::max(k_cost_alpha, 1.0 / (base_samples_[idx] + 1.0));
    base_cost_[idx] = (1.0 - weight) * cur_base + weight * (round_ms / scale_ms_);
    base_samples_[idx] += 1.0;
    seen_round_[idx] = round_count_;
}

void DraftPolicy::observe_chances(std::span<const float> step_probs,
                                  int accepted_drafts) noexcept {
    const int n = static_cast<int>(step_probs.size());
    if (n <= 0) return;
    const int clamped_acc = std::clamp(accepted_drafts, 0, n);
    const int tested = std::min(n, clamped_acc + 1);
    for (int i = 0; i < tested; ++i) {
        const auto bi = static_cast<std::size_t>(chance_bin(step_probs[static_cast<std::size_t>(i)]));
        chance_ok_[bi] = k_chance_decay * chance_ok_[bi] + (i < clamped_acc ? 1.0 : 0.0);
        chance_trials_[bi] = k_chance_decay * chance_trials_[bi] + 1.0;
    }
}

void DraftPolicy::observe_batch_tree_accept(int tree_nodes,
                                            double mean_accepted_drafts_per_slot) noexcept {
    if (tree_nodes < k_min_batch_tree_nodes || tree_nodes > k_max_batch_tree_nodes ||
        !std::isfinite(mean_accepted_drafts_per_slot)) {
        return;
    }
    const auto ti = static_cast<std::size_t>(tree_nodes - k_min_batch_tree_nodes);
    const double clamped =
        std::clamp(mean_accepted_drafts_per_slot, 0.0, static_cast<double>(tree_nodes - 1));
    const double samples = tree_accept_samples_[ti];
    const double weight =
        std::max(k_tree_accept_alpha, 1.0 / (k_tree_accept_prior_weight + samples + 1.0));
    tree_accept_ema_[ti] = (1.0 - weight) * tree_accept_ema_[ti] + weight * clamped;
    tree_accept_samples_[ti] = samples + 1.0;
}

BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots, int max_verify_rows,
                                  bool has_offloaded_experts, float min_cum_prob, int max_slots,
                                  const DraftPolicy* policy) noexcept {
    BatchWindowPlan out{};
    const int active_slots = std::min(static_cast<int>(slots.size()), models::k_max_active_slots);
    out.total_rows = active_slots;
    if (active_slots <= 0) return out;

    const int row_cap =
        effective_verify_row_cap(active_slots, max_verify_rows, has_offloaded_experts);
    const int min_bucket_rows = models::pick_slot_bucket(active_slots, max_slots);
    if (row_cap <= active_slots || min_bucket_rows > row_cap) return out;

    if (policy != nullptr) {
        return plan_batch_window_online(slots, active_slots, row_cap, min_bucket_rows, *policy);
    }

    std::array<StepCandidate, k_max_window_candidates> floor_candidates{};
    std::array<StepCandidate, k_max_window_candidates> bonus_candidates{};
    int floor_count = 0;
    int bonus_count = 0;

    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        const SlotDraftCandidate& slot = slots[static_cast<std::size_t>(slot_index)];
        if (slot.slot_id < 0 || slot.max_allowed_drafts <= 0 || slot.proposed_count <= 0 ||
            slot.step_probs == nullptr) {
            continue;
        }
        const int limit_tokens = std::min(slot.max_allowed_drafts, slot.proposed_count);
        float joint_prob = 1.0f;
        for (int step_index = 0; step_index < limit_tokens; ++step_index) {
            joint_prob *= std::clamp(slot.step_probs[step_index], 0.0f, 1.0f);
            if (joint_prob <= 0.0f) break;
            const StepCandidate candidate{static_cast<int16_t>(slot_index),
                                          static_cast<int16_t>(step_index), joint_prob};
            if (step_index < k_spec_min_draft_tokens) {
                if (floor_count < k_max_window_candidates) {
                    floor_candidates[static_cast<std::size_t>(floor_count++)] = candidate;
                }
            } else if (joint_prob >= min_cum_prob) {
                if (bonus_count < k_max_window_candidates) {
                    bonus_candidates[static_cast<std::size_t>(bonus_count++)] = candidate;
                }
            } else {
                break;
            }
        }
    }
    if (floor_count == 0 && bonus_count == 0) return out;

    std::sort(floor_candidates.begin(), floor_candidates.begin() + floor_count,
              [](const StepCandidate& lhs, const StepCandidate& rhs) noexcept {
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  return lhs.slot_index < rhs.slot_index;
              });
    std::sort(bonus_candidates.begin(), bonus_candidates.begin() + bonus_count,
              [](const StepCandidate& lhs, const StepCandidate& rhs) noexcept {
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  return lhs.slot_index < rhs.slot_index;
              });

    const int max_draft_rows = row_cap - active_slots;
    int selected_draft_rows = 0;
    auto accept_candidate = [&](const StepCandidate& candidate) noexcept {
        if (selected_draft_rows >= max_draft_rows) return;
        int32_t& chosen = out.chosen_drafts[static_cast<std::size_t>(candidate.slot_index)];
        if (candidate.step_index != chosen) return;
        chosen = static_cast<int32_t>(candidate.step_index) + 1;
        ++selected_draft_rows;
    };

    for (int idx = 0; idx < floor_count && selected_draft_rows < max_draft_rows; ++idx) {
        accept_candidate(floor_candidates[static_cast<std::size_t>(idx)]);
    }
    for (int idx = 0; idx < bonus_count && selected_draft_rows < max_draft_rows; ++idx) {
        accept_candidate(bonus_candidates[static_cast<std::size_t>(idx)]);
    }

    if (selected_draft_rows <= 0) return out;

    out.total_rows = active_slots + selected_draft_rows;
    out.verify_bucket_rows =
        models::pick_verify_bucket_rows(std::max(out.total_rows, min_bucket_rows));
    out.use_spec = true;
    return out;
}

}  // namespace seppia::draft
