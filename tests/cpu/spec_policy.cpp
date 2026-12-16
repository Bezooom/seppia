#include "models/common/spec_policy.h"
#include "models/common/suffix.h"
#include "test_support.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::draft;

void test_cost_learner_solo_c1_never_disabled() {
    CostLearner learner;
    const int b1 = models::slot_bucket_index(1);
    SEPPIA_TEST_EQ(b1, 0);
    SEPPIA_TEST_CHECK(!learner.needs_plain_calibration(b1));
    SEPPIA_TEST_CHECK(learner.is_enabled(b1, Source::neural));
    SEPPIA_TEST_CHECK(learner.is_enabled(b1, Source::suffix));

    for (int i = 0; i < k_plain_warmup_rounds; ++i) {
        learner.record_step(b1, Source::none, 2.0, 1, 1, false);
    }
    for (int i = 0; i < k_spec_warmup_rounds * 4; ++i) {
        learner.record_step(b1, Source::neural, 50.0, 1, 1, false);
        learner.record_step(b1, Source::suffix, 50.0, 1, 1, false);
    }
    SEPPIA_TEST_CHECK(!learner.needs_plain_calibration(b1));
    SEPPIA_TEST_CHECK(learner.is_enabled(b1, Source::neural));
    SEPPIA_TEST_CHECK(learner.is_enabled(b1, Source::suffix));
}

void test_cost_learner_warmup_capture_skip_and_shutoff() {
    CostLearner learner;
    const int b = models::slot_bucket_index(4);

    SEPPIA_TEST_CHECK(learner.needs_plain_calibration(b));
    SEPPIA_TEST_CHECK(learner.is_enabled(b, Source::neural));

    learner.record_step(b, Source::none, 50.0, 4, 4, true);
    SEPPIA_TEST_CHECK(learner.needs_plain_calibration(b));

    for (int i = 0; i < k_plain_warmup_rounds; ++i) {
        learner.record_step(b, Source::none, 10.0, 4, 4, false);
    }
    SEPPIA_TEST_CHECK(!learner.needs_plain_calibration(b));
    SEPPIA_TEST_NEAR(learner.plain_metric(b), 10.0, 1e-6);

    learner.record_step(b, Source::neural, std::numeric_limits<double>::quiet_NaN(), 4, 8, false);
    learner.record_step(b, Source::neural, 0.0, 4, 8, false);
    learner.record_step(b, Source::neural, -5.0, 4, 8, false);
    SEPPIA_TEST_CHECK(learner.is_enabled(b, Source::neural));

    for (int i = 0; i < k_spec_warmup_rounds; ++i) {
        learner.record_step(b, Source::neural, 20.0, 4, 6, false);
    }
    SEPPIA_TEST_CHECK(!learner.is_enabled(b, Source::neural));
    SEPPIA_TEST_NEAR(learner.spec_metric(b, Source::neural), 80.0 / 6.0, 1e-6);
    SEPPIA_TEST_CHECK(learner.is_enabled(b, Source::suffix));

    for (int i = 0; i < k_reprobe_interval_rounds - 1; ++i) {
        learner.record_step(b, Source::none, 10.0, 4, 4, false);
    }
    SEPPIA_TEST_CHECK(!learner.is_reprobing(b, Source::neural));
    learner.record_step(b, Source::none, 10.0, 4, 4, false);
    SEPPIA_TEST_CHECK(learner.is_reprobing(b, Source::neural));
    SEPPIA_TEST_CHECK(learner.is_enabled(b, Source::neural));

    for (int i = 0; i < k_reprobe_rounds; ++i) {
        learner.record_step(b, Source::neural, 10.0, 4, 12, false);
    }
    SEPPIA_TEST_CHECK(!learner.is_reprobing(b, Source::neural));
    SEPPIA_TEST_CHECK(learner.is_enabled(b, Source::neural));

    learner.reset();
    SEPPIA_TEST_CHECK(learner.needs_plain_calibration(b));
    SEPPIA_TEST_CHECK(learner.is_enabled(b, Source::neural));
}

void test_cost_learner_baseline_refresh() {
    CostLearner learner;
    const int b = models::slot_bucket_index(8);
    for (int i = 0; i < k_plain_warmup_rounds; ++i) {
        learner.record_step(b, Source::none, 10.0, 8, 8, false);
    }
    SEPPIA_TEST_CHECK(!learner.needs_plain_calibration(b));

    for (int i = 0; i < k_baseline_refresh_rounds; ++i) {
        learner.record_step(b, Source::neural, 10.0, 8, 24, false);
    }
    SEPPIA_TEST_CHECK(learner.needs_plain_calibration(b));
    SEPPIA_TEST_CHECK(learner.is_enabled(b, Source::neural));
}

void test_planner_selection_and_gating() {
    models::BatchSpec spec{};
    spec.max_slots = 64;
    spec.max_neural_spec_slots = 32;
    spec.max_suffix_spec_slots = 64;
    spec.max_spec_verify_rows = 128;

    SlotCaps caps{32, 64, 3};
    CostLearner learner;
    const int b4 = models::slot_bucket_index(4);
    for (int i = 0; i < k_plain_warmup_rounds; ++i) {
        learner.record_step(b4, Source::none, 10.0, 4, 4, false);
    }

    std::vector<SlotPlanInput> slots(4);
    for (int i = 0; i < 4; ++i) {
        slots[static_cast<std::size_t>(i)] = SlotPlanInput{
            .slot_id = i,
            .seq_tokens = 128,
            .rem_tokens = 64,
            .rem_ctx_tokens = 512,
            .neural_synced_pos = 128,
            .max_draft_tokens = 3,
            .expected_accept = 2.0f,
        };
    }

    const Plan p_neural = Planner::build(spec, caps, learner, slots, true);
    SEPPIA_TEST_CHECK(p_neural.source == Source::neural);
    SEPPIA_TEST_EQ(p_neural.bucket_slots, 4);
    SEPPIA_TEST_EQ(p_neural.active_slots, 4);
    SEPPIA_TEST_EQ(p_neural.total_rows, 16);
    SEPPIA_TEST_EQ(p_neural.verify_bucket_rows, 16);
    SEPPIA_TEST_CHECK(!p_neural.wants_neural_reanchor);
    for (int i = 0; i < 4; ++i) SEPPIA_TEST_EQ(p_neural.draft_tokens[static_cast<std::size_t>(i)], 3);

    for (auto& s : slots) s.max_draft_tokens = 7;
    const Plan p_c4_capped = Planner::build(spec, caps, learner, slots, true);
    SEPPIA_TEST_CHECK(p_c4_capped.source == Source::neural);
    SEPPIA_TEST_EQ(p_c4_capped.total_rows, 16);
    SEPPIA_TEST_EQ(p_c4_capped.verify_bucket_rows, 16);
    for (int i = 0; i < 4; ++i) SEPPIA_TEST_EQ(p_c4_capped.draft_tokens[static_cast<std::size_t>(i)], 3);
    for (auto& s : slots) s.max_draft_tokens = 3;

    slots[1].neural_synced_pos = 120;
    const Plan p_reanchor = Planner::build(spec, caps, learner, slots, true);
    SEPPIA_TEST_CHECK(p_reanchor.wants_neural_reanchor);
    slots[1].neural_synced_pos = 128;

    const Plan p_disabled = Planner::build(spec, caps, learner, slots, false);
    SEPPIA_TEST_CHECK(p_disabled.source == Source::none);
    SEPPIA_TEST_EQ(p_disabled.verify_bucket_rows, 0);

    for (auto& s : slots) s.has_logprobs = true;
    const Plan p_lp = Planner::build(spec, caps, learner, slots, true);
    SEPPIA_TEST_CHECK(p_lp.source == Source::none);
    for (auto& s : slots) s.has_logprobs = false;

    for (int i = 0; i < k_spec_warmup_rounds; ++i) {
        learner.record_step(b4, Source::neural, 40.0, 4, 4, false);
    }
    SEPPIA_TEST_CHECK(!learner.is_enabled(b4, Source::neural));
    const Plan p_fallback_suffix = Planner::build(spec, caps, learner, slots, true);
    SEPPIA_TEST_CHECK(p_fallback_suffix.source == Source::suffix);
    SEPPIA_TEST_CHECK(p_fallback_suffix.verify_bucket_rows > 0);

    std::vector<SlotPlanInput> slots_48(48);
    const int b64 = models::slot_bucket_index(64);
    for (int i = 0; i < k_plain_warmup_rounds; ++i) {
        learner.record_step(b64, Source::none, 10.0, 48, 48, false);
    }
    for (int i = 0; i < 48; ++i) {
        slots_48[static_cast<std::size_t>(i)] = SlotPlanInput{
            .slot_id = i,
            .seq_tokens = 64,
            .rem_tokens = 16,
            .rem_ctx_tokens = 512,
            .neural_synced_pos = 64,
            .max_draft_tokens = 3,
        };
    }
    const Plan p_suffix_48 = Planner::build(spec, caps, learner, slots_48, true);
    SEPPIA_TEST_CHECK(p_suffix_48.source == Source::suffix);
    SEPPIA_TEST_EQ(p_suffix_48.bucket_slots, 64);
    SEPPIA_TEST_CHECK(p_suffix_48.total_rows <= spec.max_spec_verify_rows);
    SEPPIA_TEST_CHECK(p_suffix_48.verify_bucket_rows <= spec.max_spec_verify_rows);
}

void test_suffix_slot_pool_64_slots_isolation() {
    SuffixSlotPool pool(k_suffix_placeholder_sentinel);
    const int allocated = pool.init(64, nullptr);
    SEPPIA_TEST_EQ(allocated, 64);
    SEPPIA_TEST_EQ(pool.slot_count(), 64);

    for (int s = 0; s < 64; ++s) {
        const int32_t base = 1000 + s * 100;
        const std::vector<int32_t> pattern = {
            base + 1, base + 2, base + 3, base + 4, base + 5, base + 6,
            base + 7, base + 8, base + 1, base + 2, base + 3, base + 4,
        };
        pool.observe_slot(s, 0, pattern);
    }

    std::vector<ProposeSlot> reqs(64);
    for (int s = 0; s < 64; ++s) {
        reqs[static_cast<std::size_t>(s)] = ProposeSlot{
            .slot_id = s,
            .anchor_token_id = 1000 + s * 100 + 4,
            .token_pos = 12,
            .max_draft_tokens = 3,
            .temperature = 0.0f,
            .rng_seed = 42,
        };
    }

    constexpr int k_stride = 4;
    std::vector<int32_t> out_tokens(64 * k_stride, -1);
    std::vector<float> out_confs(64 * k_stride, 0.0f);
    std::vector<int32_t> out_counts(64, 0);
    pool.propose_slots(reqs, out_tokens, out_confs, out_counts, k_stride);

    for (int s = 0; s < 64; ++s) {
        const int32_t base = 1000 + s * 100;
        SEPPIA_TEST_EQ(out_counts[static_cast<std::size_t>(s)], 3);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(s * k_stride + 0)], base + 5);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(s * k_stride + 1)], base + 6);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(s * k_stride + 2)], base + 7);
    }

    pool.reset_slot(17);
    std::vector<int32_t> single_tok(k_stride, -1);
    std::vector<float> single_conf(k_stride, 0.0f);
    std::vector<int32_t> single_cnt(1, 99);
    const ProposeSlot req17 = reqs[17];
    pool.propose_slots(std::span<const ProposeSlot>(&req17, 1), single_tok, single_conf, single_cnt,
                       k_stride);
    SEPPIA_TEST_EQ(single_cnt[0], 0);
}

}  // namespace

int main() {
    return seppia::test::run("spec_policy", [] {
        test_cost_learner_solo_c1_never_disabled();
        test_cost_learner_warmup_capture_skip_and_shutoff();
        test_cost_learner_baseline_refresh();
        test_planner_selection_and_gating();
        test_suffix_slot_pool_64_slots_isolation();
    });
}
