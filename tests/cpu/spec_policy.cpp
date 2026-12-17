#include "models/common/batch.h"
#include "models/common/dflash2.h"
#include "models/common/spec_policy.h"
#include "models/common/suffix.h"
#include "test_support.h"

#include <array>
#include <cstdint>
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

}  // namespace

int main() {
    return seppia::test::run("spec_policy", [] {
        test_verify_bucket_coarse_and_pro6000();
        test_spec_policy_offloaded_moe_guard();
        test_suffix_slot_pool_64_slots_isolation();
        test_slot_bucket_clamps_to_non_power_of_two_max_slots();
        test_draft_policy_evict_cascade_and_online_knapsack();
        test_draft_policy_batch_tree_nodes();
    });
}
