#include "models/qwen35/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/common/tree_spec.h"
#include "models/common/spec_helpers.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

StepHeadKind head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == models::HeadPath::pruned_argmax) return StepHeadKind::pruned_argmax;
    if (sk.head_path == models::HeadPath::pruned_topk) return StepHeadKind::pruned_topk;
    if (sk.head_path == models::HeadPath::s8tc_q6k_topk) {
        return sk.pruned_top_k == 1 ? StepHeadKind::pruned_argmax : StepHeadKind::pruned_topk;
    }
    return StepHeadKind::dense_logits;
}

kernels::gdn::HeadMap first_gdn_head_map(const Weights& w) noexcept {
    for (const LayerWeights& lw : w.layers) {
        if (!lw.full_attn) return lw.gdn.head_map;
    }
    return kernels::gdn::HeadMap::grouped;
}

SlotSampling make_slot_sampling(const Sampling& s, uint64_t seed, uint64_t counter,
                                bool has_modifiers, bool has_bitmask) noexcept {
    SlotSampling out{};
    out.params = to_sampling_params(s);
    out.penalties = kernels::head::PenaltyParams{
        s.presence_penalty,
        s.frequency_penalty,
        s.repeat_penalty,
    };
    out.rng_seed = seed;
    out.rng_counter = counter;
    out.forced_token_id = -1;
    out.logprobs_top_k = 0;
    out.has_bitmask = has_bitmask;
    out.has_modifiers = has_modifiers;
    out.has_gumbel_coupling = (out.params.temperature > 0.0f);
    return out;
}

}  // namespace

void Qwen35Runtime::warm_batch_graphs(std::span<const int> slot_buckets,
                                      std::span<const int> verify_row_buckets,
                                      std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !state_->batch_pool_initialized) return;

    constexpr std::size_t k_min_free_bytes = std::size_t{256} << 20;
    const std::size_t stop_floor = std::max(vram_floor_bytes, k_min_free_bytes);
    auto has_headroom = [&]() -> bool {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (free_bytes < stop_floor) {
            perf::state().note("graph_warm_clamped",
                               "qwen35: stopped boot batch graph pre-warm at VRAM floor");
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
        const uint8_t br = step_row_bucket_for(raw_rows);
        if (static_cast<int>(br) > state_->batch_logits_rows) return;
        const int bs_i = std::min<int>(
            static_cast<int>(br), models::pick_slot_bucket(raw_slots, state_->max_slots));
        const auto bs = static_cast<uint8_t>(std::max(1, bs_i));
        for (const WarmPair& p : pairs) {
            if (p.rows == br && p.slots == bs) return;
        }
        pairs.push_back(WarmPair{br, bs});
    };

    std::vector<int> unique_slots;
    for (int s : slot_buckets) {
        if (s <= 0) continue;
        const int sb = models::pick_slot_bucket(s, state_->max_slots);
        if (std::find(unique_slots.begin(), unique_slots.end(), sb) == unique_slots.end()) {
            unique_slots.push_back(sb);
        }
    }
    if (unique_slots.empty()) {
        for (int sb : {1, 2, 4, 8}) {
            if (sb <= state_->max_slots) unique_slots.push_back(sb);
        }
    }
    for (int sb : unique_slots) push_pair(sb, sb);
    for (int sb : unique_slots) {
        for (int r : verify_row_buckets) {
            if (r >= sb && r <= sb * 8) push_pair(r, sb);
        }
    }

    const bool has_fast_head =
        state_->pruned_unembed.ready ||
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);

    Stream stream = stream_.get();
    auto warm_key = [&](const StepGraphKey& key) -> bool {
        if (step_graphs_.entries.size() >= k_step_graph_cache_cap) return false;
        if (step_graphs_.contains(key)) return true;
        if (!has_headroom()) return false;
        const BatchStepSlots bs{
            .slots_dev = state_->sampler.slot_inputs_dev(),
            .bucket_slots = static_cast<int>(key.bucket_slots),
            .slot_trees_dev = key.batch_tree() ? state_->dev_batch_trees : nullptr,
        };
        const BatchStepSlots* bs_ptr = (key.mode == StepKind::batch_verify) ? &bs : nullptr;
        const auto replay = model::capture_only(step_graphs_, key, stream, [&] {
            nn::Ctx ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                        state_->decode_scratch.capacity_bytes(), stream);
            forward_step(ctx, key, bs_ptr);
        });
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("graph_warm_capture_failed",
                               replay.error ? replay.error
                                            : "qwen35: boot step graph capture fallback");
        }
        return true;
    };

    const uint8_t base_flags = current_step_flags(true, false, false);
    if (has_fast_head) {
        for (StepHeadKind hk : {StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk}) {
            if (!warm_key(StepGraphKey{1, hk, StepKind::linear_decode, base_flags, 1})) return;
        }
    }
    for (StepHeadKind hk :
         {StepHeadKind::pruned_argmax, StepHeadKind::pruned_topk, StepHeadKind::dense_logits}) {
        if (hk != StepHeadKind::dense_logits && !has_fast_head) continue;
        for (const WarmPair& p : pairs) {
            if (hk == StepHeadKind::dense_logits && p.rows > p.slots && p.rows > 16) continue;
            if (!warm_key(StepGraphKey{p.rows, hk, StepKind::batch_verify, base_flags, p.slots})) {
                return;
            }
        }
    }
}

SlotSampleResult Qwen35Runtime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                   const uint32_t* bitmask_host,
                                                   int bitmask_stride_words) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "qwen35::sample_slot_logits: pool not initialized");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen35::sample_slot_logits: slot_id out of range");
    const float* logits =
        state_->dev_batch_logits + static_cast<std::size_t>(slot_id) * model_.vocab_size;
    return state_->sampler.sample_single_logits(slot_id, logits, model_.vocab_size, sampling,
                                                bitmask_host, bitmask_stride_words, stream_.get());
}

BatchResult Qwen35Runtime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "qwen35::step_batch: init_batch_pool not called");

    Stream stream = stream_.get();
    const bool is_solo_linear_t1 =
        (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
         !req.sampling.empty() && req.slots[0].slot_id == 0 && req.slots[0].draft_tokens == 0 &&
         req.slots[0].offset_rows == 0);

    if (is_solo_linear_t1) {
        const SlotInput& slot0 = req.slots[0];
        if (state_->pending_gdn.batch_active) flush_pending_gdn_if_needed(stream);
        wait_step_in_consumed();

        if (slot0.new_page_id >= 0 && slot0.new_logical_page >= 0 &&
            slot0.new_logical_page < state_->max_pages_per_slot) {
            state_->host_block_tables[0][static_cast<std::size_t>(slot0.new_logical_page)] =
                slot0.new_page_id;
            CUDA_CHECK(cudaMemcpyAsync(state_->dev_block_tables + slot0.new_logical_page,
                                       &slot0.new_page_id, sizeof(int32_t), cudaMemcpyHostToDevice,
                                       stream));
        }

        StepInDev in{};
        in.tokens[0] = slot0.token_id;
        in.pos[0] = static_cast<int64_t>(slot0.seq_tokens);
        in.pos[1] = static_cast<int64_t>(slot0.seq_tokens) + state_->rope_pos_delta;
        in.cur_gdn_bank = state_->pending_gdn.cur_bank & 1;
        in.active_rows = 1;
        in.active_slots = 1;
        for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
        stage_step_in(in, stream);

        const std::array<int32_t, 1> tok_arr{slot0.token_id};
        stage_embed_if_host(tok_arr, stream);

        BatchRequest effective_req = req;
        effective_req.bucket_slots = 1;
        effective_req.verify_bucket_rows = 0;
        effective_req.total_rows = 1;

        const bool supports_s8tc =
            kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
        const SamplerGraphKey sk = state_->sampler.select_graph_key(
            effective_req, state_->pruned_unembed.ready, supports_s8tc);
        const StepHeadKind head_kind = head_kind_from_sampler(sk);
        const StepGraphKey key{
            1, head_kind, StepKind::linear_decode,
            current_step_flags(true, sk.has_modifiers, sk.has_bitmask), 1};
        if (head_kind != StepHeadKind::pruned_argmax) {
            state_->sampler.stage_request(effective_req, stream);
        }

        const model::GraphCaptureResult replay =
            run_step_graph(key, effective_req.allow_graph, nullptr,
                           head_kind == StepHeadKind::pruned_argmax ? nullptr : &effective_req);

        BatchResult result{};
        if (head_kind == StepHeadKind::pruned_argmax) {
            if (!state_->step_io.is_mapped) {
                CUDA_CHECK(cudaMemcpyAsync(state_->step_io.out_host(), state_->dev_step_out,
                                           sizeof(StepOutDev), cudaMemcpyDeviceToHost, stream));
            }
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
                state_->sampler.emit_sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                                 k_graph_top_k, effective_req, stream);
            } else {
                state_->sampler.emit_apply_and_sample(state_->dev_batch_logits, model_.vocab_size,
                                                      effective_req, stream, sk.has_modifiers);
            }
            const float* const lp_logits =
                (head_kind == StepHeadKind::dense_logits) ? state_->dev_batch_logits : nullptr;
            result = state_->sampler.download_and_commit(effective_req, stream, lp_logits,
                                                         model_.vocab_size);
            state_->step_in_in_flight = false;
        }
        result.was_graph_capture = (replay.status == model::GraphReplay::captured);
        if (req.record_taps) {
            if (num_taps_ > 0 && state_->dev_taps != nullptr) {
                result.verified_taps_bf16_dev = state_->dev_taps;
                result.tap_row_stride_elems = num_taps_ * model_.hidden;
            } else if (wants_final_h_ && state_->dev_final_h != nullptr) {
                result.verified_taps_bf16_dev =
                    reinterpret_cast<const uint16_t*>(state_->dev_final_h);
                result.tap_row_stride_elems = model_.hidden;
            }
        }
        return result;
    }

    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const uint8_t bucket_rows = step_row_bucket_for(req_rows);
    const int exec_rows = static_cast<int>(bucket_rows);
    const int capture_slots = std::min(
        exec_rows, models::pick_slot_bucket(std::max(1, req.active_slots), state_->max_slots));
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= capture_slots &&
                     capture_slots >= 1 && exec_rows <= state_->batch_logits_rows,
                 "qwen35::step_batch: bucket dimensions out of range");

    const bool use_batch_tree = req.has_batch_trees() && batch_spec().supports_batch_trees &&
                                state_->dev_batch_trees != nullptr &&
                                capture_slots <= kernels::k_max_batch_tree_slots;
    BatchRequest effective_req = req;
    effective_req.bucket_slots = capture_slots;
    effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;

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
        if (!can_fold) flush_pending_gdn_if_needed(stream);
    }

    const int next_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
    wait_step_in_consumed();

    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id >= 0 && si.slot_id < state_->max_slots && si.new_page_id >= 0 &&
            si.new_logical_page >= 0 && si.new_logical_page < state_->max_pages_per_slot) {
            state_->host_block_tables[static_cast<std::size_t>(si.slot_id)]
                                     [static_cast<std::size_t>(si.new_logical_page)] =
                si.new_page_id;
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_block_tables +
                    static_cast<std::size_t>(si.slot_id) * state_->max_pages_per_slot +
                    si.new_logical_page,
                &si.new_page_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }

    StepInDev in{};
    in.cur_gdn_bank = next_gdn_bank;
    in.active_rows = req.total_rows > 0 ? req.total_rows : exec_rows;
    in.active_slots = req.active_slots;
    if (use_batch_tree && req.dev_drafts.use_trees && req.dev_drafts.slot_trees_dev != nullptr) {
        in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
    } else if (!use_batch_tree && !weights_->embed_on_host &&
               req.dev_drafts.tokens_dev != nullptr && req.dev_drafts.stride_tokens > 0) {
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
            const auto piu = static_cast<std::size_t>(pi);
            const kernels::SlotInput& ps = state_->pending_gdn.batch_slots[piu];
            const int32_t acc = state_->pending_gdn.batch_accepted[piu];
            if (ps.slot_id >= 0 && ps.slot_id < k_max_active_slots && acc > 0) {
                in.prev_slot_offsets[ps.slot_id] = ps.offset_rows;
                in.prev_slot_accepted[ps.slot_id] = acc;
                if (state_->pending_gdn.batch_has_trees) {
                    in.prev_slot_commits[ps.slot_id] = state_->pending_gdn.batch_commits[piu];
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

    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
        if (si.slot_id < 0 || si.offset_rows < 0 || si.offset_rows >= exec_rows) continue;
        in.tokens[si.offset_rows] = si.token_id;
        const int draft_base = si.offset_rows - slot_idx;
        if (use_batch_tree && slot_idx < static_cast<int>(req.slot_trees.size())) {
            const kernels::TreeSpec& ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
            const int n_nodes = std::min(ts.num_nodes, 1 + si.draft_tokens);
            for (int j = 1; j < n_nodes && si.offset_rows + j < exec_rows; ++j) {
                in.tokens[si.offset_rows + j] = ts.tokens[j];
            }
        } else if (!req.draft_token_ids.empty()) {
            for (int j = 0; j < si.draft_tokens && si.offset_rows + 1 + j < exec_rows; ++j) {
                if (draft_base + j < static_cast<int>(req.draft_token_ids.size())) {
                    in.tokens[si.offset_rows + 1 + j] =
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + j)];
                }
            }
        }
    }
    stage_step_in(in, stream);

    if (use_batch_tree && (!req.slot_trees.empty() || !req.dev_drafts.use_trees)) {
        for (int s = 0; s < capture_slots; ++s) {
            if (s < req.active_slots && s < static_cast<int>(req.slot_trees.size())) {
                kernels::TreeSpec ts = req.slot_trees[static_cast<std::size_t>(s)];
                ts.tokens[0] = req.slots[static_cast<std::size_t>(s)].token_id;
                state_->host_batch_trees[s] = ts;
            } else if (s < req.active_slots) {
                const SlotInput& si = req.slots[static_cast<std::size_t>(s)];
                kernels::TreeSpec ts = kernels::make_linear_tree_spec(
                    std::min(1 + std::max(0, si.draft_tokens), kernels::k_max_tree_nodes));
                ts.tokens[0] = si.token_id;
                const int draft_base = si.offset_rows - s;
                for (int j = 1; j < ts.num_nodes; ++j) {
                    if (draft_base + j - 1 < static_cast<int>(req.draft_token_ids.size())) {
                        ts.tokens[j] =
                            req.draft_token_ids[static_cast<std::size_t>(draft_base + j - 1)];
                    }
                }
                state_->host_batch_trees[s] = ts;
            } else {
                state_->host_batch_trees[s] = kernels::make_linear_tree_spec(1);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_batch_trees, state_->host_batch_trees,
            static_cast<std::size_t>(capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, stream));
    }

    stage_embed_if_host(
        std::span<const int32_t>(in.tokens, static_cast<std::size_t>(exec_rows)), stream);
    state_->sampler.stage_request(effective_req, stream);

    const bool supports_s8tc =
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, exec_rows, 1);
    const SamplerGraphKey sk = state_->sampler.select_graph_key(
        effective_req, state_->pruned_unembed.ready, supports_s8tc);
    const StepHeadKind head_kind = head_kind_from_sampler(sk);
    uint8_t step_flags = current_step_flags(true, sk.has_modifiers, sk.has_bitmask);
    if (use_batch_tree) step_flags |= k_step_flag_batch_tree;

    const StepGraphKey key{bucket_rows, head_kind, StepKind::batch_verify, step_flags,
                           static_cast<uint8_t>(capture_slots)};
    const BatchStepSlots bs{
        .slots_dev = state_->sampler.slot_inputs_dev(),
        .bucket_slots = capture_slots,
        .slot_trees_dev = use_batch_tree ? state_->dev_batch_trees : nullptr,
    };

    const model::GraphCaptureResult replay =
        run_step_graph(key, effective_req.allow_graph, &bs, &effective_req);

    const float* const lp_logits =
        (head_kind == StepHeadKind::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult result = state_->sampler.download_and_commit(effective_req, stream, lp_logits,
                                                             model_.vocab_size);
    state_->step_in_in_flight = false;
    result.was_graph_capture = (replay.status == model::GraphReplay::captured);
    if (req.record_taps) {
        if (num_taps_ > 0 && state_->dev_taps != nullptr) {
            result.verified_taps_bf16_dev = state_->dev_taps;
            result.tap_row_stride_elems = num_taps_ * model_.hidden;
        } else if (wants_final_h_ && state_->dev_final_h != nullptr) {
            result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_final_h);
            result.tap_row_stride_elems = model_.hidden;
        }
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
            }
        }
        if (any_accepted) {
            next_pending.batch_active = true;
            state_->pending_gdn = next_pending;
        } else {
            if (next_gdn_bank == 1) {
                const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
                for (int b = 0; b < req.active_slots; ++b) {
                    const int32_t sid = req.slots[static_cast<std::size_t>(b)].slot_id;
                    if (sid < 0) continue;
                    const std::size_t off =
                        static_cast<std::size_t>(sid) *
                        static_cast<std::size_t>(state_->gdn_conv_slot_stride_elems);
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
    return result;
}

std::vector<PrefillResult> Qwen35Runtime::prefill_batch(std::span<const PrefillRequest> reqs,
                                                        draft::Drafter* drafter) {
    if (reqs.empty()) return {};
    if (reqs.size() == 1) return {prefill(reqs[0], drafter)};
    ensure_pool_initialized();

    const int eff_cap = batch_spec().packed_prefill_cap_tokens;
    const char* fallback_reason = eff_cap > 0 ? nullptr : "packed prefill pool not ready";
    int total_tokens = 0;
    for (const PrefillRequest& req : reqs) {
        if (fallback_reason != nullptr) break;
        if (!req.images.empty()) {
            fallback_reason = "multimodal request in batch";
        } else if (req.page_ids.empty()) {
            fallback_reason = "unpaged request in batch";
        } else if (req.cancel.is_requested()) {
            fallback_reason = "cancelled request in batch";
        } else if ((total_tokens += static_cast<int>(req.tokens.size())) > eff_cap) {
            fallback_reason = "packed token count exceeds chunk cap";
        }
    }
    if (fallback_reason != nullptr) {
        perf::state().note("packed_prefill_fallback", fallback_reason);
        return ModelRuntime::prefill_batch(reqs, drafter);
    }

    flush_pending_gdn_if_needed(stream_.get());

    std::array<bool, k_max_active_slots> seen{};
    std::vector<int32_t> packed_tokens;
    packed_tokens.reserve(static_cast<std::size_t>(total_tokens));
    std::vector<PrefillSlotSlice> slices;
    slices.reserve(reqs.size());
    std::vector<PrefillResult> results(reqs.size());
    bool any_logits = false;
    bool any_taps = false;

    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const PrefillRequest& req = reqs[i];
        const int n = static_cast<int>(req.tokens.size());
        SEPPIA_CHECK(n > 0 && req.slot_id >= 0 && req.slot_id < state_->max_slots &&
                         !seen[static_cast<std::size_t>(req.slot_id)],
                     "qwen35::prefill_batch: invalid or duplicate slot_id");
        seen[static_cast<std::size_t>(req.slot_id)] = true;
        set_slot_pages(req.slot_id, req.page_ids);
        if (req.start_pos == 0) reset_slot(req.slot_id);
        const int32_t* bt = state_->dev_block_tables +
                            static_cast<std::size_t>(req.slot_id) * state_->max_pages_per_slot;
        slices.push_back(PrefillSlotSlice{
            .slot_id = req.slot_id,
            .offset = static_cast<int>(packed_tokens.size()),
            .tokens = n,
            .start_pos = req.start_pos,
            .block_table = bt,
        });
        packed_tokens.insert(packed_tokens.end(), req.tokens.begin(), req.tokens.end());
        any_logits = any_logits || req.wants_logits;
        any_taps = any_taps || req.record_taps;
        results[i] = PrefillResult{
            .last_logits_dev = req.wants_logits
                                   ? (state_->dev_batch_logits +
                                      static_cast<std::size_t>(req.slot_id) * model_.vocab_size)
                                   : nullptr,
            .processed_tokens = n,
            .cancelled = false,
        };
    }

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    run_prefill_chunk(packed_tokens, slices, nullptr, {}, nullptr, any_logits, any_taps,
                      active_drafter);
    return results;
}

SpecStats Qwen35Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    ensure_pool_initialized();
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);

    struct SpecExitGuard {
        Qwen35Runtime* rt;
        ~SpecExitGuard() noexcept { rt->flush_pending_gdn_if_needed(rt->stream_.get()); }
    } exit_guard{this};

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const bool has_mods = sampling.has_penalties() || !sampling.logit_bias.empty();
    set_slot_modifiers(0, sampling, prompt_ids);
    TokenConstraint* constraint = sampling.constraint.get();
    const uint64_t seed = resolve_seed(sampling.seed);
    uint64_t rng_counter = 0;
    uint64_t draft_seed = seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };

    const int bm_words = state_->sampler.bitmask_words();
    const int bm_stride = state_->sampler.bitmask_stride_words();
    if (constraint != nullptr &&
        state_->host_spec_bitmask.size() <
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(bm_stride)) {
        state_->host_spec_bitmask.assign(
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(bm_stride), 0u);
    }

    const bool mask0 =
        constraint != nullptr && constraint->is_active() &&
        constraint->fill_bitmask(state_->host_spec_bitmask.data(), bm_words);
    const SlotSampling ss0 = make_slot_sampling(sampling, seed, rng_counter++, has_mods, mask0);
    const SlotSampleResult first_res = state_->sampler.sample_single_logits(
        0, first_logits_dev, model_.vocab_size, ss0,
        mask0 ? state_->host_spec_bitmask.data() : nullptr, bm_stride, stream);
    const int32_t anchor0 = first_res.token_id;
    validate_sampled_token(anchor0, model_.vocab_size);
    if (constraint != nullptr) {
        constraint->accept(anchor0);
        constraint->commit();
    }
    ++stats.generated_tokens;

    const bool go_init = !on_tokens || on_tokens(std::span<const int32_t>(&anchor0, 1));
    const bool hit_stop0 = is_stop_token(anchor0, stop_ids);
    const bool hit_len0 = stats.generated_tokens >= max_new_tokens;
    const bool hit_ctx0 = start_pos >= state_->max_ctx;
    const bool hit_cancel0 = !go_init || cancel.is_requested();
    if (hit_stop0 || hit_len0 || hit_ctx0 || hit_cancel0) {
        stats.finish = finish_reason_of(hit_cancel0, hit_stop0, hit_len0, hit_ctx0);
        return stats;
    }

    int32_t anchor = anchor0;
    int pos = start_pos;
    const bool need_taps = drafter.has_taps();
    drafter.set_sampling(sampling.top_k.value_or(0), sampling.top_p);
    draft::Proposal prop =
        drafter.propose(anchor, pos, sampling.temperature, next_draft_seed(), stream);

    std::array<int32_t, k_max_step_rows> committed{};
    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        const int max_verify = std::min({k_max_decode_m, state_->batch_logits_rows,
                                         state_->max_ctx - pos});
        if (hook != nullptr && hook->before_round && !hook->before_round(pos, max_verify)) {
            stats.finish = FinishReason::cancelled;
            break;
        }

        const int remaining_ctx_tokens = state_->max_ctx - pos;
        const int remaining_gen_tokens = max_new_tokens - stats.generated_tokens;
        const int max_k = std::min({prop.max_tokens, max_verify - 1, remaining_ctx_tokens - 1,
                                    remaining_gen_tokens - 1});
        int k_draft =
            max_k > 0 ? download_draft_tokens(prop, max_k, state_->host_draft_count,
                                              state_->host_draft_tokens, stream)
                      : 0;
        if (constraint != nullptr && k_draft > 0 &&
            (constraint->is_active() || constraint->may_activate_within(k_draft))) {
            k_draft = clip_constrained_draft(
                constraint, std::span<const int32_t>(state_->host_draft_tokens,
                                                     static_cast<std::size_t>(k_draft)));
        }

        const int m = k_draft + 1;
        const std::span<const int32_t> draft_span(state_->host_draft_tokens,
                                                  static_cast<std::size_t>(k_draft));
        const bool masked =
            constraint != nullptr &&
            fill_constrained_bitmasks(constraint, draft_span, state_->host_spec_bitmask.data(),
                                      bm_words, bm_stride);

        const SlotInput si{
            .slot_id = 0,
            .token_id = anchor,
            .seq_tokens = pos,
            .new_page_id = -1,
            .new_logical_page = -1,
            .draft_tokens = k_draft,
            .offset_rows = 0,
        };
        const SlotSampling ss = make_slot_sampling(sampling, seed, rng_counter, has_mods, masked);
        const BatchRequest breq{
            .bucket_slots = 1,
            .verify_bucket_rows = k_draft > 0 ? static_cast<int>(step_row_bucket_for(m)) : 0,
            .active_slots = 1,
            .total_rows = m,
            .slots = std::span<const SlotInput>(&si, 1),
            .sampling = std::span<const SlotSampling>(&ss, 1),
            .draft_token_ids = draft_span,
            .bitmasks_host = masked ? state_->host_spec_bitmask.data() : nullptr,
            .bitmask_stride_words = masked ? bm_stride : 0,
            .record_taps = need_taps,
            .allow_graph = graphs_enabled_,
        };
        const BatchResult br = step_batch(breq);

        const int raw_acc =
            !br.slot_accepted_tokens.empty() ? std::clamp(br.slot_accepted_tokens[0], 1, m) : 1;
        rng_counter += static_cast<uint64_t>(raw_acc);
        for (int i = 0; i < raw_acc; ++i) {
            committed[static_cast<std::size_t>(i)] = br.sampled_tokens[static_cast<std::size_t>(i)];
        }
        validate_sampled_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc)),
            model_.vocab_size);

        int emit_n = 0;
        bool hit_stop = false;
        for (int i = 0; i < raw_acc; ++i) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            if (constraint != nullptr) {
                constraint->accept(committed[static_cast<std::size_t>(i)]);
                constraint->commit();
            }
            ++emit_n;
            if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        const int keep_acc = std::max(0, raw_acc - 1);
        stats.rounds += 1;
        stats.accepted_tokens += keep_acc;
        stats.generated_tokens += emit_n;

        const int round_pos = pos;
        pos += raw_acc;
        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        const bool pre_cancel = cancel.is_requested();
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = pos >= state_->max_ctx;
        const uint16_t* const taps_dev = br.verified_taps_bf16_dev;

        if (pre_cancel || hit_stop || hit_len || hit_ctx) {
            flush_pending_gdn_if_needed(stream);
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, taps_dev, round_pos + 1, stream);
            const bool hit_cancel = pre_cancel || (on_tokens && !emit_span.empty() &&
                                                   !on_tokens(emit_span));
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
            break;
        }

        anchor = committed[static_cast<std::size_t>(raw_acc - 1)];
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc)), nullptr,
            taps_dev, round_pos + 1, sampling.temperature, next_draft_seed(), stream);

        if ((on_tokens && !on_tokens(emit_span)) ||
            (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_span))) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }
    return stats;
}

}  // namespace seppia::models::qwen35
