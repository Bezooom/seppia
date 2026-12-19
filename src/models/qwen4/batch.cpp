#include "models/qwen4/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

StepHeadKind head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == models::HeadPath::pruned_argmax) return StepHeadKind::pruned_argmax;
    if (sk.head_path == models::HeadPath::pruned_topk) return StepHeadKind::pruned_topk;
    if (sk.head_path == models::HeadPath::s8tc_q6k_topk) {
        return sk.pruned_top_k == 1 ? StepHeadKind::pruned_argmax : StepHeadKind::pruned_topk;
    }
    return StepHeadKind::dense_logits;
}

}  // namespace

void Qwen4Runtime::warm_batch_graphs(std::span<const int> slot_buckets,
                                     std::span<const int> verify_row_buckets,
                                     std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !state_->batch_pool_initialized) return;
    const bool use_uva_ple = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (state_->has_ple && !use_uva_ple) return;

    constexpr std::size_t k_graph_warm_min_free_bytes = std::size_t{256} << 20;
    const std::size_t stop_floor_bytes = std::max(vram_floor_bytes, k_graph_warm_min_free_bytes);
    auto has_warm_headroom = [&]() -> bool {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (free_bytes < stop_floor_bytes) {
            perf::state().note("graph_warm_clamped",
                               "qwen4: stopped boot batch graph pre-warm at VRAM floor");
            return false;
        }
        return true;
    };

    struct WarmPair {
        uint8_t rows = 1;
        uint8_t slots = 1;
    };
    std::vector<WarmPair> pairs;
    auto push_pair = [&](int raw_rows, int raw_slots) {
        if (raw_rows <= 0 || raw_slots <= 0) return;
        const uint8_t br = pick_step_row_bucket(raw_rows, cfg_.facts.vram_bytes);
        if (static_cast<int>(br) > state_->batch_logits_rows) return;
        const int bs_i = std::min<int>(
            static_cast<int>(br), models::pick_slot_bucket(raw_slots, state_->max_slots));
        const auto bs = static_cast<uint8_t>(std::max(1, bs_i));
        for (const WarmPair& p : pairs) {
            if (p.rows == br && p.slots == bs) return;
        }
        pairs.push_back(WarmPair{br, bs});
    };

    std::vector<int> unique_slot_buckets;
    for (int s : slot_buckets) {
        if (s <= 0) continue;
        const int sb = models::pick_slot_bucket(s, state_->max_slots);
        if (std::find(unique_slot_buckets.begin(), unique_slot_buckets.end(), sb) ==
            unique_slot_buckets.end()) {
            unique_slot_buckets.push_back(sb);
        }
    }
    if (unique_slot_buckets.empty()) {
        for (int sb : {1, 2, 4, 8}) {
            if (sb <= state_->max_slots) unique_slot_buckets.push_back(sb);
        }
    }
    for (int sb : unique_slot_buckets) push_pair(sb, sb);
    for (int sb : unique_slot_buckets) {
        for (int r : verify_row_buckets) {
            if (r >= sb && r <= sb * 8) push_pair(r, sb);
        }
    }
    if (pairs.empty()) {
        for (uint8_t b : k_step_row_buckets_24g) push_pair(static_cast<int>(b), static_cast<int>(b));
    }

    const bool has_fast_head =
        state_->pruned_unembed.ready ||
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const std::array<StepHeadKind, 3> heads = {
        StepHeadKind::pruned_argmax,
        StepHeadKind::pruned_topk,
        StepHeadKind::dense_logits,
    };

    Stream stream = stream_.get();
    auto warm_key = [&](const StepGraphKey& key) -> bool {
        if (step_graphs_.entries.size() >= k_step_graph_cache_cap) return false;
        if (step_graphs_.contains(key)) return true;
        if (!has_warm_headroom()) return false;
        const auto replay = model::capture_only(step_graphs_, key, stream, [&] {
            nn::Ctx ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                        state_->decode_scratch.capacity_bytes(), stream);
            forward_step(ctx, key, nullptr);
        });
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("graph_warm_capture_failed",
                               replay.error ? replay.error
                                            : "qwen4: boot step graph capture fallback");
        }
        return true;
    };

    if (has_fast_head) {
        const uint8_t solo_flags = current_step_flags(true, false, false);
        for (StepHeadKind hk : {StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            if (!warm_key(StepGraphKey{1, hk, StepKind::linear_decode, solo_flags, 1})) return;
            if (drafter_ != nullptr && state_->gdn_stash_max_rows >= k_max_decode_m) {
                if (drafter_->supports_tree_mode()) {
                    for (const int solo_m : {k_evict_tree_m, k_max_decode_m}) {
                        const uint8_t mega_flags =
                            current_step_flags(true, false, can_overlap_draft_ctx_proj(solo_m));
                        if (!warm_key(StepGraphKey{static_cast<uint8_t>(solo_m), hk,
                                                   StepKind::solo_drafter_mega, mega_flags, 1})) {
                            return;
                        }
                        if (!warm_key(StepGraphKey{static_cast<uint8_t>(solo_m), hk,
                                                   StepKind::solo_verify_only, mega_flags, 1})) {
                            return;
                        }
                    }
                } else {
                    const int max_linear_m =
                        std::clamp(drafter_->max_tokens() + 1, 2, k_max_decode_m);
                    for (int solo_m = 2; solo_m <= max_linear_m; ++solo_m) {
                        const uint8_t verify_flags =
                            current_step_flags(true, false, can_overlap_draft_ctx_proj(solo_m));
                        if (!warm_key(StepGraphKey{static_cast<uint8_t>(solo_m), hk,
                                                   StepKind::solo_verify_only, verify_flags, 1})) {
                            return;
                        }
                    }
                }
                for (const int wide_rows : {draft::DraftPolicy::k_cascade_bucket_rows, 32, 48}) {
                    if (wide_rows > state_->gdn_stash_max_rows) continue;
                    const uint8_t wide_flags =
                        current_step_flags(true, false, can_overlap_draft_ctx_proj(wide_rows));
                    if (!warm_key(StepGraphKey{static_cast<uint8_t>(wide_rows), hk,
                                               StepKind::solo_verify_only, wide_flags, 1})) {
                        return;
                    }
                }
            }
        }
    }
    for (int pf_rows : {8, 16}) {
        if (pf_rows > state_->batch_logits_rows) continue;
        const uint8_t pf_flags =
            current_step_flags(true, false, can_overlap_draft_ctx_proj(pf_rows));
        if (!warm_key(StepGraphKey{static_cast<uint8_t>(pf_rows), StepHeadKind::prefill_last,
                                   StepKind::batch_verify, pf_flags, 1})) {
            return;
        }
    }
    if (has_fast_head && batch_spec().supports_batch_trees) {
        const std::array<WarmPair, 6> tree_pairs = {
            {{16, 2}, {16, 4}, {20, 4}, {24, 4}, {32, 4}, {32, 8}}};
        for (StepHeadKind hk : {StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            for (const WarmPair& tp : tree_pairs) {
                if (static_cast<int>(tp.slots) > state_->max_slots ||
                    static_cast<int>(tp.rows) > state_->batch_logits_rows) {
                    continue;
                }
                const bool want_ctx_proj = can_overlap_draft_ctx_proj(static_cast<int>(tp.rows));
                const uint8_t tflags =
                    current_step_flags(true, false, want_ctx_proj) | k_step_flag_batch_tree;
                if (!warm_key(StepGraphKey{tp.rows, hk, StepKind::batch_verify, tflags, tp.slots})) {
                    return;
                }
            }
        }
    }
    for (StepHeadKind hk : heads) {
        if (hk != StepHeadKind::dense_logits && !has_fast_head) continue;
        for (const WarmPair& p : pairs) {
            if (hk == StepHeadKind::dense_logits && p.rows > p.slots && p.rows > 16) continue;
            const bool want_ctx_proj = can_overlap_draft_ctx_proj(static_cast<int>(p.rows));
            for (bool ctx_proj : {true, false}) {
                if (ctx_proj && !want_ctx_proj) continue;
                if (!ctx_proj && want_ctx_proj && p.rows != p.slots) continue;
                const uint8_t flags = current_step_flags(true, false, ctx_proj);
                if (!warm_key(StepGraphKey{p.rows, hk, StepKind::batch_verify, flags, p.slots})) {
                    return;
                }
            }
        }
    }
}

BatchResult Qwen4Runtime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "qwen4::step_batch: init_batch_pool not called");
    sync_pending_draft_prompt();

    Stream stream = stream_.get();
    const bool use_uva_ple = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    const bool is_solo_linear_t1 =
        (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
         !req.sampling.empty() && req.slots[0].slot_id == 0 && req.slots[0].draft_tokens == 0 &&
         req.slots[0].offset_rows == 0);
    if (is_solo_linear_t1) {
        const SlotInput& slot0 = req.slots[0];
        if (state_->pending_gdn.solo_active || state_->pending_gdn.batch_active) {
            flush_pending_gdn_if_needed(stream);
        }
        wait_step_in_consumed();
        if (slot0.new_page_id >= 0 && slot0.new_logical_page >= 0 &&
            slot0.new_logical_page < state_->max_pages_per_slot) {
            record_host_slot_page(*state_, 0, slot0.new_logical_page, slot0.new_page_id);
            if (state_->dev_block_tables != nullptr) {
                state_->host_batch_tokens_pinned[0] = slot0.new_page_id;
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_block_tables + slot0.new_logical_page,
                                           state_->host_batch_tokens_pinned, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
            }
        }

        StepInDev& in = *state_->step_io.in_host();
        in = {};
        in.tokens[0] = slot0.token_id;
        in.pos[0] = static_cast<int64_t>(slot0.seq_tokens);
        in.pos[1] = static_cast<int64_t>(slot0.seq_tokens) + state_->rope_pos_delta;
        in.active_rows = 1;
        in.active_slots = 1;
        fill_ple_prev_slot0(*state_, *weights_, in.ple_prev);

        const std::array<int32_t, 1> tok_arr{slot0.token_id};
        stage_embed_if_host(tok_arr);
        if (state_->has_ple && !use_uva_ple) {
            stage_ple_from_slot(0, 0, tok_arr);
            state_->ple_ready_event[0].wait(stream);
        }

        BatchRequest effective_req = req;
        effective_req.bucket_slots = 1;
        effective_req.verify_bucket_rows = 0;
        effective_req.total_rows = 1;

        const bool supports_s8tc_q6k =
            kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
        const SamplerGraphKey sk = state_->batch_sampler.select_graph_key(
            effective_req, state_->pruned_unembed.ready, supports_s8tc_q6k);
        const StepHeadKind head_kind = head_kind_from_sampler(sk);
        set_l2_window_suspended(false);
        const bool paged = (slot0_block_table() != nullptr);
        const bool sparse_qsa = wants_sparse_qsa(slot0.seq_tokens + 1);
        const StepGraphKey key{1, head_kind, StepKind::linear_decode,
                               current_step_flags(paged, sparse_qsa, false), 1};
        const bool allow_graph = effective_req.allow_graph && (!state_->has_ple || use_uva_ple);
        if (graphs_enabled_ && !allow_graph) {
            perf::state().note("batch_graph_bypass",
                               !effective_req.allow_graph ? "disabled by request" : "PLE without UVA");
        }
        if (head_kind != StepHeadKind::pruned_argmax) {
            state_->batch_sampler.stage_request(effective_req, stream);
        }

        const model::GraphCaptureResult replay = run_step_graph(key, allow_graph, &effective_req);
        if (state_->has_ple && !use_uva_ple) {
            state_->ple_consumed_event[0].record(stream);
            state_->ple_dev_in_use[0] = true;
        }

        BatchResult result{};
        if (head_kind == StepHeadKind::pruned_argmax) {
            cuda::sync_download(stream);
            state_->step_in_in_flight = false;
            const int32_t tok = (req.sampling[0].forced_token_id >= 0)
                                    ? req.sampling[0].forced_token_id
                                    : state_->step_io.out_host()->argmax_tokens[0];
            const bool valid = (tok >= 0 && tok < model_.vocab_size);
            state_->solo_linear_token = valid ? tok : 0;
            state_->solo_linear_accepted = valid ? 1 : 0;
            state_->solo_linear_error = valid ? SlotError::none : SlotError::invalid_logits;
            result.sampled_tokens = std::span<const int32_t>(&state_->solo_linear_token, 1);
            result.slot_accepted_tokens =
                std::span<const int32_t>(&state_->solo_linear_accepted, 1);
            result.slot_errors = std::span<const SlotError>(&state_->solo_linear_error, 1);
        } else {
            if (head_kind == StepHeadKind::pruned_topk) {
                state_->batch_sampler.emit_sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                                       k_graph_top_k, effective_req, stream);
            } else {
                state_->batch_sampler.emit_apply_and_sample(state_->dev_logits, model_.vocab_size,
                                                            effective_req, stream,
                                                            sk.has_modifiers);
            }
            const float* const logits_for_logprobs =
                (head_kind == StepHeadKind::dense_logits) ? state_->dev_logits : nullptr;
            result = state_->batch_sampler.download_and_commit(effective_req, stream,
                                                               logits_for_logprobs,
                                                               model_.vocab_size);
            state_->step_in_in_flight = false;
        }
        if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(1);
            state_->pending_spill_settle_rows = 0;
        }
        result.was_graph_capture = (replay.status == model::GraphReplay::captured);
        if (req.record_taps) {
            if (wants_raw_hc_ && state_->dev_hc_mid != nullptr) {
                const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
                result.verified_taps_bf16_dev =
                    reinterpret_cast<const uint16_t*>(state_->dev_hc_mid);
                result.tap_row_stride_elems = hc_count * model_.hidden;
            } else if (num_taps_ > 0 && state_->dev_taps != nullptr) {
                result.verified_taps_bf16_dev = state_->dev_taps;
                result.tap_row_stride_elems = num_taps_ * model_.hidden;
            }
        }

        const int accepted_tokens =
            !result.slot_accepted_tokens.empty() ? result.slot_accepted_tokens[0] : 0;
        if (accepted_tokens > 0) {
            if (state_->has_ple) shift_slot_ple_prev(0, tok_arr);
            state_->cur_pos = slot0.seq_tokens + accepted_tokens;
            state_->host_slot_pos[0] = state_->cur_pos;
        }
        return result;
    }

    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const uint8_t bucket_rows = pick_step_row_bucket(req_rows, cfg_.facts.vram_bytes);
    const int exec_rows = static_cast<int>(bucket_rows);
    const int capture_slots = std::min(
        exec_rows, models::pick_slot_bucket(std::max(1, req.active_slots), state_->max_slots));
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= capture_slots &&
                     capture_slots >= 1 && exec_rows <= state_->batch_logits_rows,
                 "qwen4::step_batch: bucket dimensions out of range");

    const bool use_batch_tree = req.has_batch_trees() && batch_spec().supports_batch_trees &&
                                state_->dev_batch_slot_trees != nullptr &&
                                capture_slots <= kernels::k_max_batch_tree_slots;
    BatchRequest effective_req = req;
    effective_req.bucket_slots = capture_slots;
    effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;
    if (state_->pending_gdn.solo_active) {
        flush_pending_gdn_if_needed(stream);
    }
    if (state_->pending_gdn.batch_active) {
        bool can_fold = !(state_->pending_gdn.batch_has_trees && !use_batch_tree);
        for (int pi = 0; can_fold && pi < state_->pending_gdn.batch_bucket_slots; ++pi) {
            const int32_t sid =
                state_->pending_gdn.batch_slots[static_cast<std::size_t>(pi)].slot_id;
            const int32_t acc = state_->pending_gdn.batch_accepted[static_cast<std::size_t>(pi)];
            if (sid < 0 || acc <= 0) continue;
            if (use_batch_tree && acc > kernels::k_max_tree_nodes) {
                can_fold = false;
                break;
            }
            bool found = false;
            for (int bi = 0; bi < req.active_slots; ++bi) {
                if (req.slots[static_cast<std::size_t>(bi)].slot_id == sid) {
                    found = true;
                    break;
                }
            }
            if (!found) can_fold = false;
        }
        if (can_fold && state_->pending_gdn.cur_bank == 1) {
            for (int bi = 0; can_fold && bi < req.active_slots; ++bi) {
                const int32_t sid = req.slots[static_cast<std::size_t>(bi)].slot_id;
                if (sid < 0) continue;
                bool was_present = false;
                for (int pi = 0; pi < state_->pending_gdn.batch_bucket_slots; ++pi) {
                    if (state_->pending_gdn.batch_slots[static_cast<std::size_t>(pi)].slot_id ==
                        sid) {
                        was_present = true;
                        break;
                    }
                }
                if (!was_present) can_fold = false;
            }
        }
        if (!can_fold) {
            flush_pending_gdn_if_needed(stream);
        }
    }

    const int next_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
    wait_step_in_consumed();
    StepInDev& in = *state_->step_io.in_host();
    in = {};
    in.cur_gdn_bank = next_gdn_bank;
    in.active_rows = req.total_rows > 0 ? req.total_rows : exec_rows;
    in.active_slots = req.active_slots;
    if (use_batch_tree && req.dev_drafts.use_trees && req.dev_drafts.slot_trees_dev != nullptr) {
        in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
    } else if (!use_batch_tree && !weights_->embed_on_host && req.dev_drafts.tokens_dev != nullptr &&
               req.dev_drafts.stride_tokens > 0) {
        in.dev_draft_tokens = req.dev_drafts.tokens_dev;
        in.dev_draft_stride = req.dev_drafts.stride_tokens;
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
    } else {
        for (int b = 0; b < k_max_active_slots; ++b) in.draft_src_idx[b] = -1;
    }
    if (state_->pending_gdn.batch_active) {
        for (int pi = 0; pi < state_->pending_gdn.batch_bucket_slots; ++pi) {
            const kernels::SlotInput& ps =
                state_->pending_gdn.batch_slots[static_cast<std::size_t>(pi)];
            const int32_t acc = state_->pending_gdn.batch_accepted[static_cast<std::size_t>(pi)];
            if (ps.slot_id >= 0 && ps.slot_id < k_max_active_slots && acc > 0) {
                in.prev_slot_offsets[ps.slot_id] = ps.offset_rows;
                in.prev_slot_accepted[ps.slot_id] = acc;
                if (state_->pending_gdn.batch_has_trees) {
                    in.prev_slot_commits[ps.slot_id] =
                        state_->pending_gdn.batch_commits[static_cast<std::size_t>(pi)];
                } else {
                    kernels::SlotTreeCommit lin{};
                    lin.count = static_cast<int8_t>(std::min(acc, kernels::k_max_tree_nodes));
                    for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                        lin.path[j] = static_cast<int8_t>(j);
                    }
                    in.prev_slot_commits[ps.slot_id] = lin;
                }
            }
        }
    }

    const std::size_t per_slot_gdn_bytes =
        (static_cast<std::size_t>(state_->gdn_rec_slot_stride) +
         static_cast<std::size_t>(state_->num_gdn) *
             static_cast<std::size_t>(state_->gdn_conv_slot_stride)) *
        sizeof(float);
    const bool suspend_l2 =
        state_->l2_persist_window_bytes > 0 && capture_slots > 1 &&
        static_cast<std::size_t>(capture_slots) * per_slot_gdn_bytes * 10u >
            cfg_.facts.l2_bytes * 9u;
    set_l2_window_suspended(suspend_l2);

    state_->batch_sampler.stage_request(effective_req, stream);

    std::memset(state_->host_batch_tokens_pinned, 0,
                static_cast<std::size_t>(exec_rows) * sizeof(int32_t));
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        if (slot_input.slot_id < 0) continue;
        state_->host_batch_tokens_pinned[slot_input.offset_rows] = slot_input.token_id;
        const int draft_base = slot_input.offset_rows - slot_idx;
        if (use_batch_tree && !req.slot_trees.empty() &&
            slot_idx < static_cast<int>(req.slot_trees.size())) {
            const kernels::TreeSpec& ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
            const int n_nodes = std::min(ts.num_nodes, 1 + slot_input.draft_tokens);
            for (int j = 1; j < n_nodes; ++j) {
                state_->host_batch_tokens_pinned[slot_input.offset_rows + j] = ts.tokens[j];
            }
        } else if (!req.draft_token_ids.empty()) {
            for (int draft_idx = 0; draft_idx < slot_input.draft_tokens; ++draft_idx) {
                if (draft_base + draft_idx < static_cast<int>(req.draft_token_ids.size())) {
                    state_->host_batch_tokens_pinned[slot_input.offset_rows + 1 + draft_idx] =
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + draft_idx)];
                }
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                               static_cast<std::size_t>(exec_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    if (use_batch_tree && (!req.slot_trees.empty() || !req.dev_drafts.use_trees)) {
        for (int slot_idx = 0; slot_idx < capture_slots; ++slot_idx) {
            if (slot_idx < req.active_slots &&
                slot_idx < static_cast<int>(req.slot_trees.size())) {
                kernels::TreeSpec ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
                ts.tokens[0] = req.slots[static_cast<std::size_t>(slot_idx)].token_id;
                state_->host_batch_slot_trees_pinned[slot_idx] = ts;
            } else if (slot_idx < req.active_slots) {
                const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
                kernels::TreeSpec ts = kernels::make_linear_tree_spec(
                    std::min(1 + std::max(0, si.draft_tokens), kernels::k_max_tree_nodes));
                ts.tokens[0] = si.token_id;
                const int draft_base = si.offset_rows - slot_idx;
                for (int j = 1; j < ts.num_nodes; ++j) {
                    if (draft_base + j - 1 < static_cast<int>(req.draft_token_ids.size())) {
                        ts.tokens[j] =
                            req.draft_token_ids[static_cast<std::size_t>(draft_base + j - 1)];
                    }
                }
                state_->host_batch_slot_trees_pinned[slot_idx] = ts;
            } else {
                state_->host_batch_slot_trees_pinned[slot_idx] = kernels::make_linear_tree_spec(1);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_batch_slot_trees, state_->host_batch_slot_trees_pinned,
            static_cast<std::size_t>(capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, stream));
    }

    if (weights_->embed_on_host && state_->dev_batch_embed_stage != nullptr) {
        const std::size_t embed_row_bytes =
            static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
        const auto* embed_base = static_cast<const std::byte*>(weights_->embed.data);
        if (state_->host_batch_embed_stage_pinned != nullptr) {
            auto* stage_dst = reinterpret_cast<std::byte*>(state_->host_batch_embed_stage_pinned);
            for (int row = 0; row < exec_rows; ++row) {
                const int32_t token_id = std::clamp(state_->host_batch_tokens_pinned[row], 0,
                                                    model_.vocab_size - 1);
                std::memcpy(stage_dst + static_cast<std::size_t>(row) * embed_row_bytes,
                            embed_base + static_cast<std::size_t>(token_id) * embed_row_bytes,
                            embed_row_bytes);
            }
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_batch_embed_stage, state_->host_batch_embed_stage_pinned,
                static_cast<std::size_t>(exec_rows) * embed_row_bytes, cudaMemcpyHostToDevice,
                stream));
        } else {
            for (int row = 0; row < exec_rows; ++row) {
                const int32_t token_id = std::clamp(state_->host_batch_tokens_pinned[row], 0,
                                                    model_.vocab_size - 1);
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->dev_batch_embed_stage + static_cast<std::size_t>(row) * model_.hidden,
                    embed_base + static_cast<std::size_t>(token_id) * embed_row_bytes,
                    embed_row_bytes, cudaMemcpyHostToDevice, stream));
            }
        }
    }

    if (use_uva_ple) {
        const int prev_token_count = ple_prev_count(*weights_);
        for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
            const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
            if (slot_input.slot_id < 0) continue;
            int32_t* dst = state_->host_slot_ple_prev_pinned +
                           static_cast<std::size_t>(slot_input.slot_id) * k_max_ple_ngram;
            const auto& src =
                state_->host_slot_ple_prev[static_cast<std::size_t>(slot_input.slot_id)];
            for (int i = 0; i < prev_token_count; ++i) dst[i] = src[static_cast<std::size_t>(i)];
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_slot_ple_prev, state_->host_slot_ple_prev_pinned,
            static_cast<std::size_t>(state_->max_slots) * k_max_ple_ngram * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
    } else if (state_->has_ple) {
        const PleParams& pp = weights_->ple_table.params();
        const int prev_token_count = std::min(k_max_ple_ngram - 1, std::max(0, pp.ngram_size - 1));
        std::vector<int32_t> row_ids(
            static_cast<std::size_t>(exec_rows) * static_cast<std::size_t>(pp.n_heads), 0);
        for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
            const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
            if (slot_input.slot_id < 0) continue;
            const int slot_rows = 1 + slot_input.draft_tokens;
            const auto& prev =
                state_->host_slot_ple_prev[static_cast<std::size_t>(slot_input.slot_id)];
            hash_tokens(
                pp,
                std::span<const int32_t>(state_->host_batch_tokens_pinned + slot_input.offset_rows,
                                         static_cast<std::size_t>(slot_rows)),
                std::span<const int32_t>(prev.data(), static_cast<std::size_t>(prev_token_count)),
                std::span<int32_t>(
                    row_ids.data() + static_cast<std::size_t>(slot_input.offset_rows) * pp.n_heads,
                    static_cast<std::size_t>(slot_rows) * pp.n_heads));
        }
        if (state_->ple_host_in_flight[0]) {
            cuda::sync_stage(state_->ple_host_done[0]);
            state_->ple_host_in_flight[0] = false;
        }
        weights_->ple_table.gather_rows_raw(row_ids, state_->ple_host_ring[0].data());
        state_->ple_dev_raw[0].copy_from_host_async(
            state_->ple_host_ring[0].data(), row_ids.size() * state_->ple_row_bytes, stream);
        state_->ple_active_slot = 0;
    }

    const bool supports_s8tc_q6k =
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, exec_rows, 1);
    const SamplerGraphKey sk = state_->batch_sampler.select_graph_key(
        effective_req, state_->pruned_unembed.ready, supports_s8tc_q6k);
    const StepHeadKind head_kind = head_kind_from_sampler(sk);
    int max_kv_tokens = 0;
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        if (slot_input.slot_id < 0) continue;
        max_kv_tokens =
            std::max(max_kv_tokens, slot_input.seq_tokens + 1 + slot_input.draft_tokens);
    }
    const bool sparse_qsa = wants_sparse_qsa(max_kv_tokens);
    const bool overlap_ctx_proj =
        req.record_taps && can_overlap_draft_ctx_proj(exec_rows);
    uint8_t step_flags = current_step_flags(true, sparse_qsa, overlap_ctx_proj);
    if (use_batch_tree) step_flags |= k_step_flag_batch_tree;
    if (head_kind == StepHeadKind::dense_logits) {
        if (sk.has_modifiers) step_flags |= k_step_flag_has_modifiers;
        if (sk.has_bitmask && effective_req.bitmasks_host != nullptr &&
            effective_req.bitmask_stride_words > 0) {
            step_flags |= k_step_flag_has_bitmask;
        }
    }
    const StepGraphKey key{bucket_rows, head_kind, StepKind::batch_verify, step_flags,
                           static_cast<uint8_t>(capture_slots)};
    const bool allow_graph = effective_req.allow_graph && (!state_->has_ple || use_uva_ple);
    if (graphs_enabled_ && !allow_graph) {
        perf::state().note("batch_graph_bypass",
                           !effective_req.allow_graph ? "disabled by request" : "PLE without UVA");
    }

    const model::GraphCaptureResult replay = run_step_graph(key, allow_graph, &effective_req);
    if (overlap_ctx_proj && drafter_ != nullptr && state_->dev_batch_taps != nullptr) {
        drafter_->note_context_preprojected(state_->dev_batch_taps, exec_rows);
    }

    const float* const logits_for_logprobs =
        (head_kind == StepHeadKind::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult result = state_->batch_sampler.download_and_commit(
        effective_req, stream, logits_for_logprobs, model_.vocab_size);
    state_->step_in_in_flight = false;
    if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
        weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
        state_->pending_spill_settle_rows = 0;
    }
    result.was_graph_capture = (replay.status == model::GraphReplay::captured);
    if (req.record_taps) {
        if (wants_raw_hc_ && exec_rows <= k_max_step_rows && state_->dev_hc_mid != nullptr) {
            const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
            result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_hc_mid);
            result.tap_row_stride_elems = hc_count * model_.hidden;
        } else if (num_taps_ > 0 && state_->dev_batch_taps != nullptr) {
            result.verified_taps_bf16_dev = state_->dev_batch_taps;
            result.tap_row_stride_elems = num_taps_ * model_.hidden;
        }
    }

    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        record_host_slot_page(*state_, slot_input.slot_id, slot_input.new_logical_page,
                              slot_input.new_page_id);
    }

    if (state_->num_gdn > 0) {
        PendingGdnState next_pending{};
        next_pending.cur_bank = next_gdn_bank;
        next_pending.batch_has_trees = use_batch_tree;
        next_pending.batch_bucket_slots = capture_slots;
        next_pending.batch_active_count = req.active_slots;
        next_pending.head_map = first_gdn_head_map(*weights_);
        bool any_accepted = false;
        for (int b = 0; b < capture_slots; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            if (b < req.active_slots) {
                next_pending.batch_slots[bu] = req.slots[bu];
                const int32_t acc =
                    b < static_cast<int>(result.slot_accepted_tokens.size())
                        ? result.slot_accepted_tokens[bu]
                        : 0;
                next_pending.batch_accepted[bu] = acc;
                if (use_batch_tree && b < static_cast<int>(result.slot_tree_commits.size())) {
                    next_pending.batch_commits[bu] = result.slot_tree_commits[bu];
                } else {
                    kernels::SlotTreeCommit lin{};
                    lin.count = static_cast<int8_t>(std::min(acc, kernels::k_max_tree_nodes));
                    for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                        lin.path[j] = static_cast<int8_t>(j);
                    }
                    next_pending.batch_commits[bu] = lin;
                }
                if (next_pending.batch_slots[bu].slot_id >= 0 && acc > 0) any_accepted = true;
            } else {
                next_pending.batch_slots[bu] = SlotInput{};
                next_pending.batch_slots[bu].slot_id = -1;
                next_pending.batch_accepted[bu] = 0;
                next_pending.batch_commits[bu] = kernels::SlotTreeCommit{};
            }
        }
        if (any_accepted) {
            next_pending.batch_active = true;
            state_->pending_gdn = next_pending;
        } else {
            if (next_gdn_bank == 1) {
                const std::size_t conv_b =
                    static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
                for (int b = 0; b < req.active_slots; ++b) {
                    const int32_t sid = req.slots[static_cast<std::size_t>(b)].slot_id;
                    if (sid < 0) continue;
                    const std::size_t off =
                        static_cast<std::size_t>(sid) *
                        static_cast<std::size_t>(state_->gdn_conv_slot_stride);
                    for (int g = 0; g < state_->num_gdn; ++g) {
                        const auto gi = static_cast<std::size_t>(g);
                        CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[0][gi] + off,
                                                   state_->gdn_conv[1][gi] + off, conv_b,
                                                   cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
            state_->pending_gdn = {};
        }
    }

    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot_input = req.slots[static_cast<std::size_t>(slot_idx)];
        const int accepted_tokens =
            slot_idx < static_cast<int>(result.slot_accepted_tokens.size())
                ? result.slot_accepted_tokens[static_cast<std::size_t>(slot_idx)]
                : 0;
        if (slot_input.slot_id < 0 || accepted_tokens <= 0) continue;
        if (state_->has_ple) {
            if (accepted_tokens > 1 &&
                static_cast<std::size_t>(slot_input.offset_rows + accepted_tokens - 1) <=
                    result.sampled_tokens.size()) {
                for (int j = 0; j < accepted_tokens - 1; ++j) {
                    state_->host_batch_tokens_pinned[slot_input.offset_rows + 1 + j] =
                        result.sampled_tokens[static_cast<std::size_t>(slot_input.offset_rows + j)];
                }
            }
            shift_slot_ple_prev(
                slot_input.slot_id,
                std::span<const int32_t>(state_->host_batch_tokens_pinned + slot_input.offset_rows,
                                         static_cast<std::size_t>(accepted_tokens)));
        }
        state_->host_slot_pos[static_cast<std::size_t>(slot_input.slot_id)] =
            slot_input.seq_tokens + accepted_tokens;
    }
    return result;
}

}  // namespace seppia::models::qwen4
