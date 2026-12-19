#include "models/common/batch.h"
#include "models/common/dflash2.h"
#include "models/common/spec_policy.h"
#include "models/common/suffix.h"
#include "test_support.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::draft;

void test_verify_bucket_coarse_and_pro6000() {
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(1), 1);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(2), 2);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(3), 4);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(4), 4);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(5), 6);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(6), 6);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(7), 8);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(8), 8);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(9), 12);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(12), 12);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(13), 16);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(20), 20);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(24), 24);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(25), 32);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(32), 32);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(33), 48);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(48), 48);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(64), 64);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(80), 80);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(96), 96);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(112), 112);
    SEPPIA_TEST_EQ(models::pick_verify_bucket_rows(128), 128);
    SEPPIA_TEST_EQ(models::floor_verify_bucket_rows(31), 24);
    SEPPIA_TEST_EQ(models::floor_verify_bucket_rows(32), 32);
    SEPPIA_TEST_EQ(models::floor_verify_bucket_rows(20), 20);
}

void test_spec_policy_offloaded_moe_guard() {
    SEPPIA_TEST_EQ(dflash2::batch_block_size(1, 48, 8, false), 8);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(2, 48, 8, false), 8);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(2, 32, 8, true), 7);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(3, 48, 8, false), 8);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(4, 48, 8, false), 7);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(4, 32, 8, true), 5);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(3, 32, 8, true), 6);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(5, 48, 8, false), 6);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(5, 32, 8, true), 4);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(8, 48, 8, false), 6);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(8, 32, 8, true), 4);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(9, 48, 8, false), 4);
    SEPPIA_TEST_EQ(dflash2::batch_block_size(9, 32, 8, true), 3);

    SEPPIA_TEST_EQ(effective_verify_row_cap(1, 128, false), 128);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 32, false), 32);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 32, true), 20);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 128, false), 48);
    SEPPIA_TEST_EQ(effective_verify_row_cap(8, 128, false), 48);
    SEPPIA_TEST_EQ(effective_verify_row_cap(4, 128, true), 20);

    const std::array<float, 7> high_probs = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f, 0.80f};
    std::array<SlotDraftCandidate, 4> resident_slots = {
        SlotDraftCandidate{0, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{1, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{2, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{3, 7, 7, true, false, high_probs.data()},
    };
    const BatchWindowPlan resident_plan = plan_batch_window(resident_slots, 32, false);
    SEPPIA_TEST_CHECK(resident_plan.use_spec);
    for (int slot_idx = 0; slot_idx < 4; ++slot_idx) {
        SEPPIA_TEST_EQ(resident_plan.chosen_drafts[static_cast<std::size_t>(slot_idx)], 7);
    }
    SEPPIA_TEST_EQ(resident_plan.total_rows, 32);
    SEPPIA_TEST_EQ(resident_plan.verify_bucket_rows, 32);

    const BatchWindowPlan offloaded_plan = plan_batch_window(resident_slots, 32, true);
    SEPPIA_TEST_CHECK(offloaded_plan.use_spec);
    SEPPIA_TEST_EQ(offloaded_plan.total_rows, 20);
    SEPPIA_TEST_EQ(offloaded_plan.verify_bucket_rows, 20);
    for (int slot_idx = 0; slot_idx < 4; ++slot_idx) {
        SEPPIA_TEST_EQ(offloaded_plan.chosen_drafts[static_cast<std::size_t>(slot_idx)], 4);
    }

    const std::array<float, 7> med_probs = {0.80f, 0.60f, 0.40f, 0.20f, 0.10f, 0.10f, 0.10f};
    const std::array<float, 7> low_probs = {0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
    std::array<SlotDraftCandidate, 4> mixed_slots = {
        SlotDraftCandidate{0, 7, 7, true, false, high_probs.data()},
        SlotDraftCandidate{1, 7, 7, true, false, med_probs.data()},
        SlotDraftCandidate{2, 7, 7, true, false, low_probs.data()},
        SlotDraftCandidate{3, 0, 7, true, false, high_probs.data()},
    };
    const BatchWindowPlan mixed_plan = plan_batch_window(mixed_slots, 32, false);
    SEPPIA_TEST_CHECK(mixed_plan.use_spec);
    SEPPIA_TEST_EQ(mixed_plan.chosen_drafts[0], 7);
    SEPPIA_TEST_EQ(mixed_plan.chosen_drafts[1], 3);
    SEPPIA_TEST_EQ(mixed_plan.chosen_drafts[2], k_spec_min_draft_tokens);
    SEPPIA_TEST_EQ(mixed_plan.chosen_drafts[3], 0);
    SEPPIA_TEST_EQ(mixed_plan.total_rows, 4 + 7 + 3 + 2);
    SEPPIA_TEST_EQ(mixed_plan.verify_bucket_rows, 16);

    std::array<SlotDraftCandidate, 4> zero_slots = {
        SlotDraftCandidate{0, 0, 7, true, false, high_probs.data()},
        SlotDraftCandidate{1, 7, 0, true, false, high_probs.data()},
        SlotDraftCandidate{2, 7, 7, true, false, nullptr},
        SlotDraftCandidate{-1, 7, 7, true, false, high_probs.data()},
    };
    const BatchWindowPlan empty_plan = plan_batch_window(zero_slots, 32, false);
    SEPPIA_TEST_CHECK(!empty_plan.use_spec);
    SEPPIA_TEST_EQ(empty_plan.total_rows, 4);
    SEPPIA_TEST_EQ(empty_plan.verify_bucket_rows, 0);

    const std::array<float, 1> one_prob = {0.95f};
    std::array<SlotDraftCandidate, 6> partial_slots = {
        SlotDraftCandidate{0, 1, 1, false, true, one_prob.data()},
        SlotDraftCandidate{1, 0, 0, false, false, nullptr},
        SlotDraftCandidate{2, 0, 0, false, false, nullptr},
        SlotDraftCandidate{3, 0, 0, false, false, nullptr},
        SlotDraftCandidate{4, 0, 0, false, false, nullptr},
        SlotDraftCandidate{5, 0, 0, false, false, nullptr},
    };
    const BatchWindowPlan partial_plan = plan_batch_window(partial_slots, 32, false);
    SEPPIA_TEST_CHECK(partial_plan.use_spec);
    SEPPIA_TEST_EQ(partial_plan.total_rows, 7);
    SEPPIA_TEST_EQ(partial_plan.verify_bucket_rows, 8);
}

void test_suffix_slot_pool_64_slots_isolation() {
    SuffixSlotPool pool(k_suffix_placeholder_sentinel);
    const int allocated = pool.init(64, nullptr);
    SEPPIA_TEST_EQ(allocated, 64);
    SEPPIA_TEST_EQ(pool.slot_count(), 64);

    for (int slot_idx = 0; slot_idx < 64; ++slot_idx) {
        const int32_t base = 1000 + slot_idx * 100;
        const std::vector<int32_t> pattern = {
            base + 1, base + 2, base + 3, base + 4, base + 5, base + 6,
            base + 7, base + 8, base + 1, base + 2, base + 3, base + 4,
        };
        pool.observe_slot(slot_idx, 0, pattern);
    }

    std::vector<ProposeSlot> reqs(64);
    for (int slot_idx = 0; slot_idx < 64; ++slot_idx) {
        reqs[static_cast<std::size_t>(slot_idx)] = ProposeSlot{
            .slot_id = slot_idx,
            .anchor_token_id = 1000 + slot_idx * 100 + 4,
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

    for (int slot_idx = 0; slot_idx < 64; ++slot_idx) {
        const int32_t base = 1000 + slot_idx * 100;
        SEPPIA_TEST_EQ(out_counts[static_cast<std::size_t>(slot_idx)], 3);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(slot_idx * k_stride + 0)], base + 5);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(slot_idx * k_stride + 1)], base + 6);
        SEPPIA_TEST_EQ(out_tokens[static_cast<std::size_t>(slot_idx * k_stride + 2)], base + 7);
    }

    pool.reset_slot(17);
    std::vector<int32_t> single_tok(k_stride, -1);
    std::vector<float> single_conf(k_stride, 0.0f);
    std::vector<int32_t> single_cnt(1, 99);
    const ProposeSlot req17 = reqs[17];
    pool.propose_slots(std::span<const ProposeSlot>(&req17, 1), single_tok, single_conf, single_cnt,
                       k_stride);
    SEPPIA_TEST_EQ(single_cnt[0], 0);

    SEPPIA_TEST_EQ(pool.slot(0).size(), std::size_t{12});
    pool.reset_slot(0);
    SEPPIA_TEST_EQ(pool.slot(0).size(), std::size_t{0});
}

void test_slot_bucket_clamps_to_non_power_of_two_max_slots() {
    SEPPIA_TEST_EQ(models::pick_slot_bucket(1, 6), 1);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(2, 6), 2);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(3, 6), 4);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(4, 6), 4);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(5, 6), 6);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(6, 6), 6);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(8, 6), 6);
    SEPPIA_TEST_EQ(models::pick_slot_bucket(6), 8);

    constexpr std::array<float, 6> k_probs = {0.95f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f};
    std::array<draft::SlotDraftCandidate, 6> six_slots{};
    for (int idx = 0; idx < 6; ++idx) {
        six_slots[static_cast<std::size_t>(idx)] =
            SlotDraftCandidate{idx, 5, 5, true, false, k_probs.data()};
    }
    const draft::BatchWindowPlan plan =
        draft::plan_batch_window(six_slots, 32, false, 0.15f, 6);
    SEPPIA_TEST_CHECK(plan.use_spec);
    SEPPIA_TEST_CHECK(plan.verify_bucket_rows >= 6 && plan.verify_bucket_rows <= 32);
    SEPPIA_TEST_EQ(plan.total_rows, 32);

    const draft::BatchWindowPlan tight_plan =
        draft::plan_batch_window(std::span<const draft::SlotDraftCandidate>(six_slots.data(), 5),
                                 6, false, 0.15f, 6);
    SEPPIA_TEST_CHECK(tight_plan.use_spec);
    SEPPIA_TEST_EQ(tight_plan.total_rows, 6);
    SEPPIA_TEST_EQ(tight_plan.verify_bucket_rows, 6);
}

void test_draft_policy_evict_cascade_and_online_knapsack() {
    draft::DraftPolicy policy(false);
    SEPPIA_TEST_CHECK(policy.is_configured());

    for (int i = 0; i < 8; ++i) {
        policy.observe_cost(5, 6.0);
        policy.observe_cost(8, 7.6);
        policy.observe_cost(16, 10.0);
        policy.observe_cost(20, 11.2);
        policy.observe_cost(24, 12.2);
        policy.observe_cost(32, 14.0);
        policy.observe_cost(48, 17.5);
    }
    SEPPIA_TEST_CHECK(policy.cost_ms(5) < policy.cost_ms(8));
    SEPPIA_TEST_CHECK(policy.cost_ms(8) < policy.cost_ms(16));

    SEPPIA_TEST_EQ(policy.choose_solo_tree_rows(2.50f, 2.75f), 5);
    SEPPIA_TEST_EQ(policy.choose_solo_tree_rows(2.50f, 4.20f), 8);

    SEPPIA_TEST_CHECK(!policy.should_try_solo_cascade(0.20f, 4.0f));
    SEPPIA_TEST_CHECK(policy.should_try_solo_cascade(0.55f, 5.2f));
    SEPPIA_TEST_CHECK(!policy.should_try_solo_cascade(0.80f, 5.5f, /*deterministic=*/true));
    SEPPIA_TEST_CHECK(!policy.should_commit_solo_cascade(5.2f, 5.5f, 16));
    SEPPIA_TEST_CHECK(policy.should_commit_solo_cascade(5.2f, 8.2f, 16));

    const std::array<float, 8> hi_probs = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const std::array<float, 8> lo_probs = {0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.35f, 0.35f};
    const std::array<draft::SlotDraftCandidate, 4> mixed = {{
        {0, 6, 6, true, false, hi_probs.data()},
        {1, 6, 6, true, false, hi_probs.data()},
        {2, 6, 6, true, false, lo_probs.data()},
        {3, 6, 6, true, false, lo_probs.data()},
    }};
    const draft::BatchWindowPlan online_plan =
        draft::plan_batch_window(mixed, 48, false, 0.15f, 8, &policy);
    SEPPIA_TEST_CHECK(online_plan.use_spec);
    SEPPIA_TEST_CHECK(online_plan.chosen_drafts[0] > online_plan.chosen_drafts[2]);
    SEPPIA_TEST_CHECK(online_plan.chosen_drafts[1] > online_plan.chosen_drafts[3]);
    SEPPIA_TEST_CHECK(online_plan.total_rows <= online_plan.verify_bucket_rows);
    SEPPIA_TEST_CHECK(online_plan.verify_bucket_rows >= 20);
    SEPPIA_TEST_CHECK(online_plan.verify_bucket_rows <= 48);

    const std::array<float, 6> mid_probs = {0.72f, 0.72f, 0.72f, 0.72f, 0.72f, 0.72f};
    const std::array<draft::SlotDraftCandidate, 4> c4_mid = {{
        {0, 6, 6, true, false, mid_probs.data()},
        {1, 6, 6, true, false, mid_probs.data()},
        {2, 6, 6, true, false, mid_probs.data()},
        {3, 6, 6, true, false, mid_probs.data()},
    }};
    const draft::BatchWindowPlan c4_plan =
        draft::plan_batch_window(c4_mid, 48, false, 0.15f, 8, &policy);
    SEPPIA_TEST_CHECK(c4_plan.use_spec);
    SEPPIA_TEST_CHECK(c4_plan.verify_bucket_rows >= 20);

    const std::array<float, 6> tiny_probs = {0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f};
    const std::array<draft::SlotDraftCandidate, 4> c4_tiny = {{
        {0, 6, 6, true, false, tiny_probs.data()},
        {1, 6, 6, true, false, tiny_probs.data()},
        {2, 6, 6, true, false, tiny_probs.data()},
        {3, 6, 6, true, false, tiny_probs.data()},
    }};
    const draft::BatchWindowPlan c4_tiny_plan =
        draft::plan_batch_window(c4_tiny, 48, false, 0.15f, 8, &policy);
    SEPPIA_TEST_CHECK(c4_tiny_plan.verify_bucket_rows < 20);

    std::array<draft::SlotDraftCandidate, 8> c8_hi{};
    for (int i = 0; i < 8; ++i) {
        c8_hi[static_cast<std::size_t>(i)] = {i, 5, 5, true, false, hi_probs.data()};
    }
    const draft::BatchWindowPlan c8_plan =
        draft::plan_batch_window(c8_hi, 48, false, 0.15f, 8, &policy);
    SEPPIA_TEST_CHECK(c8_plan.use_spec);
    SEPPIA_TEST_CHECK(c8_plan.verify_bucket_rows >= 32);
    SEPPIA_TEST_CHECK(c8_plan.verify_bucket_rows <= 48);
}

void test_draft_policy_batch_tree_nodes() {
    draft::DraftPolicy cold(false);
    SEPPIA_TEST_EQ(cold.choose_batch_tree_nodes(8, 4), 4);
    SEPPIA_TEST_EQ(cold.choose_batch_tree_nodes(8, 4, true), 4);
    const int det_c4 = cold.choose_batch_tree_nodes(4, 8, true);
    SEPPIA_TEST_CHECK(det_c4 >= 4 && det_c4 <= 8);

    std::array<int, 6> probed{};
    for (int i = 0; i < 6; ++i) {
        const int k = cold.choose_batch_tree_nodes(4, 8);
        probed[static_cast<std::size_t>(i)] = k;
        cold.observe_cost(4 * k, 12.0 + 0.1 * static_cast<double>(k));
        cold.observe_batch_tree_accept(k, k == 5 ? 1.78 : (k == 6 ? 1.98 : 2.15));
    }
    SEPPIA_TEST_EQ(probed[0], 5);
    SEPPIA_TEST_EQ(probed[1], 6);
    SEPPIA_TEST_EQ(probed[2], 8);
    SEPPIA_TEST_EQ(probed[3], 5);
    SEPPIA_TEST_EQ(probed[4], 6);
    SEPPIA_TEST_EQ(probed[5], 8);

    draft::DraftPolicy steep(false);
    for (int i = 0; i < 6; ++i) {
        steep.observe_cost(16, 14.5);
        steep.observe_cost(20, 16.0);
        steep.observe_cost(24, 17.8);
        steep.observe_cost(32, 20.0);
        steep.observe_batch_tree_accept(5, 1.78);
        steep.observe_batch_tree_accept(6, 1.98);
        steep.observe_batch_tree_accept(8, 2.15);
    }
    const int steep_pick = steep.choose_batch_tree_nodes(4, 8);
    SEPPIA_TEST_CHECK(steep_pick == 5 || steep_pick == 6);
    SEPPIA_TEST_EQ(steep.choose_batch_tree_nodes(8, 4), 4);

    draft::DraftPolicy flat(false);
    for (int i = 0; i < 6; ++i) {
        flat.observe_cost(16, 12.0);
        flat.observe_cost(20, 12.5);
        flat.observe_cost(24, 12.8);
        flat.observe_cost(32, 13.125);
        flat.observe_batch_tree_accept(5, 1.78);
        flat.observe_batch_tree_accept(6, 1.98);
        flat.observe_batch_tree_accept(8, 2.15);
    }
    SEPPIA_TEST_EQ(flat.choose_batch_tree_nodes(4, 8), 8);
    SEPPIA_TEST_EQ(flat.choose_batch_tree_nodes(8, 4), 4);
    SEPPIA_TEST_EQ(flat.choose_batch_tree_nodes(4, 8, true), det_c4);
}

<<<<<<< HEAD
void test_spec_policy_warm_hysteresis_and_reset() {
    draft::SpecPolicy policy{};
    SEPPIA_TEST_EQ(policy.config().min_warm_rounds, draft::k_spec_min_warm_rounds);
    SEPPIA_TEST_CHECK(policy.should_speculate());
    SEPPIA_TEST_CHECK(!policy.is_paused());
    SEPPIA_TEST_CHECK(!policy.has_confidence_early_stop());

    for (int round = 1; round < draft::k_spec_min_warm_rounds; ++round) {
        policy.observe_spec_round(4, 0, 0.0);
        SEPPIA_TEST_EQ(policy.spec_rounds(), round);
        SEPPIA_TEST_CHECK(policy.should_speculate());
        SEPPIA_TEST_CHECK(!policy.is_paused());
    }

    policy.observe_spec_round(4, 0, 0.0);
    SEPPIA_TEST_EQ(policy.spec_rounds(), draft::k_spec_min_warm_rounds);
    SEPPIA_TEST_CHECK(policy.is_paused());
    SEPPIA_TEST_CHECK(!policy.should_speculate());
    SEPPIA_TEST_EQ(policy.choose_draft_depth(6), 0);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(6, true), 0);

    policy.reset_request();
    SEPPIA_TEST_EQ(policy.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(policy.should_speculate());
    SEPPIA_TEST_CHECK(!policy.is_paused());
    SEPPIA_TEST_EQ(policy.spec_rounds(), 0);
    SEPPIA_TEST_EQ(policy.low_accept_streak(), 0);
    SEPPIA_TEST_NEAR(policy.plain_tok_s(), 0.0, 1e-9);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(6), 6);

    for (int round = 0; round < 5; ++round) {
        policy.observe_spec_round(4, 0, 0.0);
    }
    for (int round = 0; round < 4; ++round) {
        policy.observe_spec_round(4, 3, 0.0);
    }
    SEPPIA_TEST_CHECK(policy.should_speculate());
    SEPPIA_TEST_CHECK(!policy.is_paused());
    SEPPIA_TEST_EQ(policy.low_accept_streak(), 0);

    policy.renew_lone_request(300.0);
    SEPPIA_TEST_NEAR(policy.plain_tok_s(), 300.0, 1e-6);
    for (int round = 1; round < draft::k_spec_min_warm_rounds; ++round) {
        policy.observe_spec_round(4, 0, 20.0);
        SEPPIA_TEST_CHECK(policy.should_speculate());
        SEPPIA_TEST_CHECK(!policy.is_paused());
    }
    policy.observe_spec_round(4, 0, 20.0);
    SEPPIA_TEST_CHECK(policy.is_paused());
}

void test_spec_policy_plain_probe_and_confirming() {
    auto warm_borderline_spec = [](draft::SpecPolicy& policy) {
        for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
            const int accepted = (round % 2 == 0) ? 1 : 0;
            const double round_ms = accepted == 1 ? 20.0 : 10.0;
            policy.observe_spec_round(4, accepted, round_ms);
        }
    };

    draft::SpecPolicy noisy_probe{};
    warm_borderline_spec(noisy_probe);
    SEPPIA_TEST_CHECK(noisy_probe.is_probing_plain());
    SEPPIA_TEST_CHECK(!noisy_probe.should_speculate());

    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        noisy_probe.observe_plain_round(1, 1000.0 / 110.0);
    }
    SEPPIA_TEST_CHECK(noisy_probe.is_confirming());
    SEPPIA_TEST_CHECK(noisy_probe.should_speculate());

    for (int i = 0; i < draft::k_spec_default_confirm_rounds; ++i) {
        noisy_probe.observe_spec_round(4, 1, 2000.0 / 115.0);
    }
    SEPPIA_TEST_EQ(noisy_probe.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(noisy_probe.should_speculate());
    SEPPIA_TEST_CHECK(!noisy_probe.is_paused());

    draft::SpecPolicy confirmed_pause{};
    warm_borderline_spec(confirmed_pause);
    SEPPIA_TEST_CHECK(confirmed_pause.is_probing_plain());
    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        confirmed_pause.observe_plain_round(1, 1000.0 / 110.0);
    }
    SEPPIA_TEST_CHECK(confirmed_pause.is_confirming());
    for (int i = 0; i < draft::k_spec_default_confirm_rounds; ++i) {
        confirmed_pause.observe_spec_round(4, 1, 2000.0 / 98.0);
    }
    SEPPIA_TEST_CHECK(confirmed_pause.is_paused());
    SEPPIA_TEST_CHECK(!confirmed_pause.should_speculate());

    draft::SpecPolicy decisive_pause{};
    warm_borderline_spec(decisive_pause);
    SEPPIA_TEST_CHECK(decisive_pause.is_probing_plain());
    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        decisive_pause.observe_plain_round(1, 1000.0 / 135.0);
    }
    SEPPIA_TEST_CHECK(decisive_pause.is_paused());

    draft::SpecPolicy spec_wins{};
    warm_borderline_spec(spec_wins);
    SEPPIA_TEST_CHECK(spec_wins.is_probing_plain());
    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        spec_wins.observe_plain_round(1, 1000.0 / 85.0);
    }
    SEPPIA_TEST_EQ(spec_wins.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(spec_wins.should_speculate());

    draft::SpecPolicyConfig retry_cfg{};
    retry_cfg.paused_retry_rounds = 6;
    draft::SpecPolicy retry_policy(retry_cfg);
    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        retry_policy.observe_spec_round(4, 0, 15.0);
    }
    SEPPIA_TEST_CHECK(retry_policy.is_paused());
    for (int i = 0; i < 5; ++i) {
        retry_policy.observe_plain_round(1, 10.0);
        SEPPIA_TEST_CHECK(retry_policy.is_paused());
    }
    retry_policy.observe_plain_round(1, 10.0);
    SEPPIA_TEST_EQ(retry_policy.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(retry_policy.should_speculate());
    SEPPIA_TEST_EQ(retry_policy.spec_rounds(), 0);
    SEPPIA_TEST_CHECK(retry_policy.plain_tok_s() > 90.0);

    draft::BatchSpecGate pro6000_gate{};
    draft::SpecPolicy& run1 = pro6000_gate.lone(0, 1);
    for (int round = 1; round < draft::k_spec_min_warm_rounds; ++round) {
        run1.observe_spec_round(3, (round % 4 == 0) ? 2 : 1, 18.66);
        SEPPIA_TEST_CHECK(run1.should_speculate());
        SEPPIA_TEST_CHECK(!run1.is_paused());
    }
    run1.observe_spec_round(3, 1, 18.66);
    SEPPIA_TEST_CHECK(run1.is_probing_plain());
    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        run1.observe_plain_round(1, 5.31);
    }
    SEPPIA_TEST_CHECK(run1.is_paused());
    SEPPIA_TEST_CHECK(!run1.should_speculate());

    pro6000_gate.release_slot(0);
    SEPPIA_TEST_CHECK(pro6000_gate.lone_plain_anchor_tok_s() > 180.0);

    draft::SpecPolicy& run2_code = pro6000_gate.lone(0, 2);
    SEPPIA_TEST_EQ(run2_code.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_EQ(run2_code.spec_rounds(), 0);
    for (int round = 0; round < 12; ++round) {
        run2_code.observe_spec_round(3, 3, 18.66);
    }
    SEPPIA_TEST_EQ(run2_code.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(run2_code.should_speculate());
}

void test_batch_spec_gate_lone_renewal_and_isolation() {
    draft::BatchSpecGate gate{};

    draft::SpecPolicy& req1 = gate.lone(0, 101);
    req1.observe_plain_round(1, 1000.0 / 120.0);
    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        req1.observe_spec_round(4, 0, 12.0);
    }
    SEPPIA_TEST_CHECK(req1.is_paused());
    SEPPIA_TEST_CHECK(!req1.should_speculate());

    draft::SpecPolicy& req1_same = gate.lone(0, 101);
    SEPPIA_TEST_CHECK(req1_same.is_paused());

    gate.release_slot(0);
    SEPPIA_TEST_NEAR(gate.lone_plain_anchor_tok_s(), 120.0, 1e-6);

    draft::SpecPolicy& req2 = gate.lone(0, 102);
    SEPPIA_TEST_EQ(gate.lone_request_id(), uint64_t{102});
    SEPPIA_TEST_EQ(req2.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(req2.should_speculate());
    SEPPIA_TEST_EQ(req2.spec_rounds(), 0);
    SEPPIA_TEST_NEAR(req2.plain_tok_s(), 120.0, 1e-6);

    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        req2.observe_spec_round(4, 3, 20.0);
    }
    SEPPIA_TEST_EQ(req2.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(req2.should_speculate());

    draft::SpecPolicy& slot_a = gate.slot(0, 201);
    draft::SpecPolicy& slot_b = gate.slot(1, 202);
    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        slot_a.observe_spec_round(4, 0, 15.0);
        slot_b.observe_spec_round(4, 3, 15.0);
    }
    SEPPIA_TEST_CHECK(gate.slot_policy(0).is_paused());
    SEPPIA_TEST_CHECK(gate.slot_policy(1).is_probing_plain());
    SEPPIA_TEST_CHECK(!gate.slot_policy(1).is_paused());

    for (int i = 0; i < draft::k_spec_default_plain_probe_rounds; ++i) {
        slot_b.observe_plain_round(1, 1000.0 / 50.0);
    }
    SEPPIA_TEST_EQ(gate.slot_policy(1).mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(gate.slot_policy(1).should_speculate());
    SEPPIA_TEST_CHECK(!gate.slot_policy(1).is_paused());
    gate.release_slot(1);
    SEPPIA_TEST_NEAR(gate.lone_plain_anchor_tok_s(), 120.0, 1e-6);

    draft::SpecPolicy& slot_c = gate.slot(0, 203);
    SEPPIA_TEST_EQ(slot_c.mode(), draft::SpecGateMode::active);
    SEPPIA_TEST_CHECK(slot_c.should_speculate());
    SEPPIA_TEST_EQ(slot_c.spec_rounds(), 0);
}

void test_spec_policy_adaptive_depth_spill_and_confidence() {
    draft::SpecPolicy policy{};
    SEPPIA_TEST_CHECK(!policy.config().adaptive_depth_enabled);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 7);

    policy.observe_spill_miss_rate(0.02f);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 7);
    policy.observe_spill_miss_rate(0.25f);
    const int mid_depth = policy.choose_draft_depth(7);
    SEPPIA_TEST_CHECK(mid_depth >= 1 && mid_depth < 7);
    policy.observe_spill_miss_rate(0.50f);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 1);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7, /*max_tokens_explicit=*/true), 7);
    policy.observe_spill_miss_rate(std::numeric_limits<float>::quiet_NaN());
    SEPPIA_TEST_NEAR(policy.spill_miss_rate(), 0.0f, 1e-6f);
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 7);

    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        policy.observe_spec_round(7, round == 7 ? 1 : 0, 0.0);
    }
    SEPPIA_TEST_CHECK(policy.should_speculate());
    SEPPIA_TEST_EQ(policy.choose_draft_depth(7), 7);

    draft::SpecPolicyConfig adaptive_cfg{};
    adaptive_cfg.adaptive_depth_enabled = true;
    draft::SpecPolicy adaptive_policy(adaptive_cfg);
    for (int round = 0; round < draft::k_spec_min_warm_rounds; ++round) {
        adaptive_policy.observe_spec_round(7, round == 7 ? 1 : 0, 0.0);
    }
    SEPPIA_TEST_CHECK(adaptive_policy.should_speculate());
    const int shrunk = adaptive_policy.choose_draft_depth(7);
    SEPPIA_TEST_CHECK(shrunk >= 1 && shrunk <= 3);

    for (int round = 0; round < 32; ++round) {
        const int cur_depth = adaptive_policy.choose_draft_depth(7);
        adaptive_policy.observe_spec_round(cur_depth, cur_depth, 0.0);
    }
    SEPPIA_TEST_EQ(adaptive_policy.choose_draft_depth(7), 7);

    const std::array<float, 5> probs = {0.90f, 0.70f, 0.20f, 0.95f, 0.95f};
    SEPPIA_TEST_CHECK(!policy.has_confidence_early_stop());
    SEPPIA_TEST_CHECK(!policy.should_early_stop(0.01f, 0.001f));
    SEPPIA_TEST_EQ(policy.trim_draft_by_confidence(probs, 5), 5);

    draft::SpecPolicyConfig step_cut_cfg{};
    step_cut_cfg.min_confidence = 0.25f;
    draft::SpecPolicy step_cut(step_cut_cfg);
    SEPPIA_TEST_CHECK(step_cut.has_confidence_early_stop());
    SEPPIA_TEST_CHECK(!step_cut.should_early_stop(0.25f, 0.25f));
    SEPPIA_TEST_CHECK(step_cut.should_early_stop(0.24f, 0.24f));
    SEPPIA_TEST_CHECK(step_cut.should_early_stop(std::numeric_limits<float>::quiet_NaN(), 0.9f));
    SEPPIA_TEST_EQ(step_cut.trim_draft_by_confidence(probs, 5), 2);
    const std::array<float, 3> low_first = {0.10f, 0.99f, 0.99f};
    SEPPIA_TEST_EQ(step_cut.trim_draft_by_confidence(low_first, 3), 0);

    draft::SpecPolicyConfig cum_cut_cfg{};
    cum_cut_cfg.min_cum_confidence = 0.50f;
    draft::SpecPolicy cum_cut(cum_cut_cfg);
    const std::array<float, 4> decay_probs = {0.80f, 0.70f, 0.70f, 0.90f};
    SEPPIA_TEST_EQ(cum_cut.trim_draft_by_confidence(decay_probs, 4), 2);

    draft::SpecPolicyConfig bad_cfg{};
    bad_cfg.min_warm_rounds = -5;
    bad_cfg.plain_lead_margin = 0.5;
    bad_cfg.plain_far_margin = 0.2;
    bad_cfg.min_confidence = std::numeric_limits<float>::quiet_NaN();
    draft::SpecPolicy sanitized(bad_cfg);
    SEPPIA_TEST_EQ(sanitized.config().min_warm_rounds, 1);
    SEPPIA_TEST_CHECK(sanitized.config().plain_lead_margin >= 1.0);
    SEPPIA_TEST_CHECK(sanitized.config().plain_far_margin >= sanitized.config().plain_lead_margin);
    SEPPIA_TEST_CHECK(!sanitized.has_confidence_early_stop());
}

void test_draft_policy_spill_miss_rate_guard() {
    draft::DraftPolicy p(true);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);
    const double base_ratio = p.cost_ms(8) / p.cost_ms(1);

    p.observe_spill_miss_rate(0.25f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.25f);
    const double mid_ratio = p.cost_ms(8) / p.cost_ms(1);
    SEPPIA_TEST_CHECK(mid_ratio > base_ratio);

    p.observe_spill_miss_rate(0.75f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.75f);
    const double hi_ratio = p.cost_ms(8) / p.cost_ms(1);
    SEPPIA_TEST_CHECK(hi_ratio > mid_ratio);

    p.observe_spill_miss_rate(2.5f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 1.0f);

    p.observe_spill_miss_rate(-0.5f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);

    p.observe_spill_miss_rate(std::numeric_limits<float>::quiet_NaN());
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);

    p.observe_spill_miss_rate(std::numeric_limits<float>::infinity());
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);

    p.observe_spill_miss_rate(0.5f);
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.5f);
    p.reset();
    SEPPIA_TEST_EQ(p.spill_miss_rate(), 0.0f);
    SEPPIA_TEST_CHECK(std::abs((p.cost_ms(8) / p.cost_ms(1)) - base_ratio) < 1e-9);
}

}  // namespace

int main() {
    return seppia::test::run("spec_policy", [] {
        test_verify_bucket_coarse_and_pro6000();
        test_spec_policy_offloaded_moe_guard();
        test_suffix_slot_pool_64_slots_isolation();
        test_slot_bucket_clamps_to_non_power_of_two_max_slots();
        test_draft_policy_evict_cascade_and_online_knapsack();
        test_draft_policy_batch_tree_nodes();
        test_spec_policy_warm_hysteresis_and_reset();
        test_spec_policy_plain_probe_and_confirming();
        test_batch_spec_gate_lone_renewal_and_isolation();
        test_spec_policy_adaptive_depth_spill_and_confidence();
        test_draft_policy_spill_miss_rate_guard();
    });
}
