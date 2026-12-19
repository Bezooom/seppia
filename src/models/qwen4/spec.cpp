#include "models/qwen4/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/common/tree_spec.h"
#include "models/common/logprob_capture.h"
#include "models/common/spec_helpers.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <utility>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

BitmaskBuf bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

int32_t sample_token_host(State& st, int vocab_size, Stream stream, const nn::Sampler& sampler,
                          kernels::head::SamplerRng& rng, const kernels::head::Workspace& hws,
                          const float* logits_dev, const LogitModifier& modifier,
                          TokenConstraint* constraint) {
    const float* modified =
        modifier.apply(logits_dev, st.dev_logits, nullptr, 1, vocab_size, stream);
    const float* masked = apply_single_bitmask(bitmask_buf(st), modified, st.dev_logits,
                                               vocab_size, vocab_size, constraint, stream);
    nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(), stream);
    if (sampler.params.temperature <= 0.0f) {
        sampler.argmax(c, {masked, 1, vocab_size}, st.dev_argmax, vocab_size, hws);
    } else {
        sampler.sample(c, {masked, 1, vocab_size}, rng, st.dev_argmax, vocab_size, hws);
    }
    CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    return *st.host_out_token_pinned;
}

std::pair<const int32_t*, const float*> slice_topk_rows(nn::Ctx& c, const State& st, int rows,
                                                        int req_k, Stream s) {
    if (req_k <= 0 || req_k >= k_graph_top_k) {
        return {st.dev_topk_ids, st.dev_topk_vals};
    }
    auto p_ids = c.alloc<int32_t>(rows, req_k);
    auto p_vals = c.alloc<float>(rows, req_k);
    CUDA_CHECK(cudaMemcpy2DAsync(p_ids.data, static_cast<std::size_t>(req_k) * sizeof(int32_t),
                                 st.dev_topk_ids,
                                 static_cast<std::size_t>(k_graph_top_k) * sizeof(int32_t),
                                 static_cast<std::size_t>(req_k) * sizeof(int32_t), rows,
                                 cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpy2DAsync(p_vals.data, static_cast<std::size_t>(req_k) * sizeof(float),
                                 st.dev_topk_vals,
                                 static_cast<std::size_t>(k_graph_top_k) * sizeof(float),
                                 static_cast<std::size_t>(req_k) * sizeof(float), rows,
                                 cudaMemcpyDeviceToDevice, s));
    return {p_ids.data, p_vals.data};
}

}  // namespace

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    wait_step_in_consumed();
    StepInDev& in = *state_->step_io.in_host();
    in = {};
    for (int i = 0; i < m; ++i) {
        const int32_t tok = tokens[static_cast<std::size_t>(i)];
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tok;
        in.tokens[i] = tok;
    }
    in.pos[0] = static_cast<int64_t>(position);
    in.pos[1] = static_cast<int64_t>(position) + state_->rope_pos_delta;
    in.active_rows = m;
    in.active_slots = 1;
    fill_ple_prev_slot0(*state_, *weights_, in.ple_prev);
    state_->cur_pos = position;
}

const float* Qwen4Runtime::run_step(int m) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::run_step: decode width out of range");
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    ensure_kv_capacity(state_->cur_pos + m);

    const std::span<const int32_t> tok_span(state_->last_set_tokens.data(),
                                            static_cast<std::size_t>(m));
    stage_embed_if_host(tok_span);
    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (state_->has_ple && !ple_uva) {
        stage_ple_from_slot(0, 0, tok_span);
        state_->ple_ready_event[0].wait(stream_.get());
    }
    set_l2_window_suspended(false);
    const StepGraphKey key{
        static_cast<uint8_t>(m), StepHeadKind::dense_logits, StepKind::linear_decode,
        current_step_flags(slot0_block_table() != nullptr, wants_sparse_qsa(state_->cur_pos + m)),
        1};
    (void)run_step_graph(key, !state_->has_ple || ple_uva);
    if (state_->has_ple && !ple_uva) {
        state_->ple_consumed_event[0].record(stream_.get());
        state_->ple_dev_in_use[0] = true;
    }
    return state_->dev_logits;
}

const float* Qwen4Runtime::run_step_eager(int m) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::run_step_eager: decode width out of range");
    const bool prev = graphs_enabled_;
    graphs_enabled_ = false;
    struct Restore {
        bool& dst;
        bool val;
        ~Restore() noexcept { dst = val; }
    } restore{graphs_enabled_, prev};
    return run_step(m);
}

void Qwen4Runtime::run_greedy_step1() {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    ensure_kv_capacity(state_->cur_pos + 1);
    const std::span<const int32_t> tok_span(state_->last_set_tokens.data(), 1);
    stage_embed_if_host(tok_span);
    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    if (state_->has_ple && !ple_uva) {
        stage_ple_from_slot(0, 0, tok_span);
        state_->ple_ready_event[0].wait(stream_.get());
    }
    set_l2_window_suspended(false);
    const bool fast_greedy = kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1) ||
                             state_->pruned_unembed.ready;
    const StepGraphKey key{
        1, fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits,
        StepKind::linear_decode,
        current_step_flags(slot0_block_table() != nullptr, wants_sparse_qsa(state_->cur_pos + 1)),
        1};
    (void)run_step_graph(key, !state_->has_ple || ple_uva);
    if (!fast_greedy) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        nn::Sampler sampler{};
        const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                           state_->head_counters, state_->head_counter_bytes};
        sampler.argmax(c, {state_->dev_logits, 1, model_.vocab_size}, state_->dev_argmax,
                       model_.vocab_size, hws);
    }
    if (state_->has_ple && !ple_uva) {
        state_->ple_consumed_event[0].record(stream_.get());
        state_->ple_dev_in_use[0] = true;
    }
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    shift_slot_ple_prev(0, tok);
    state_->cur_pos = position + 1;
    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = state_->cur_pos;
    return logits;
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    SEPPIA_CHECK(sampling.forced.empty() && state_->gdn_stash_max_rows >= k_max_decode_m,
                 "qwen4::run_spec_decode: requires unforced sampling and initialized stash");

    struct SpecExitGuard {
        Qwen4Runtime* rt;
        ~SpecExitGuard() noexcept {
            rt->sync_pending_draft_prompt();
            rt->flush_pending_gdn_if_needed(rt->stream_.get());
        }
    } exit_guard{this};

    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    set_l2_window_suspended(false);
    if (!solo_draft_policy_.is_configured()) {
        solo_draft_policy_.configure(weights_->moe_host_layers > 0);
    }
    state_->cur_pos = start_pos;
    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = start_pos;

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0ULL};
    LogitModifier modifier;
    modifier.begin(state_->penalty_buf, sampling, prompt_ids, stream_.get());
    const kernels::head::VerifyScratch vsc{state_->verify_probs, state_->verify_resid, nullptr,
                                           nullptr};

    TokenConstraint* constraint = sampling.constraint.get();
    int32_t anchor = sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                                       first_logits_dev, modifier, constraint);
    if (constraint != nullptr) {
        constraint->accept(anchor);
        constraint->commit();
    }
    modifier.commit(std::span<const int32_t>(&anchor, 1), stream_.get());
    ++stats.generated_tokens;

    bool go_initial = !on_tokens || on_tokens(std::span<const int32_t>(&anchor, 1));
    sync_pending_draft_prompt();
    const bool hit_stop0 = is_stop_token(anchor, stop_ids);
    const bool hit_len0 = stats.generated_tokens >= max_new_tokens;
    const bool hit_ctx0 = start_pos >= state_->max_ctx;
    const bool hit_cancel0 = !go_initial || cancel.is_requested();
    if (hit_stop0 || hit_len0 || hit_ctx0 || hit_cancel0) {
        stats.finish = finish_reason_of(hit_cancel0, hit_stop0, hit_len0, hit_ctx0);
        return stats;
    }

    int pos = start_pos;
    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
    const uint16_t* const taps_dev =
        wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                      : (drafter.has_taps() ? state_->dev_taps : nullptr);

    const bool need_dflash_taps = drafter.has_taps() && num_taps_ > 0;
    const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
    const bool supports_fast_greedy =
        (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, 1) ||
         state_->pruned_unembed.ready) &&
        !modifier.is_active() && sampler.params.temperature <= 0.0f;
    const bool supports_fast_topk =
        (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, k_graph_top_k) ||
         state_->pruned_unembed.ready) &&
        !modifier.is_active() && sampler.params.temperature > 0.0f && sampler.params.top_k >= 1 &&
        sampler.params.top_k <= k_graph_top_k;
    const bool tree_kv_ok = is_supported_kv_format(state_->kv_fmt);
    const bool tree_ple_ok = !state_->has_ple || ple_uva;
    const bool supports_tree_verify = drafter.supports_tree_mode() && !weights_->embed_on_host &&
                                      tree_ple_ok && tree_kv_ok && !modifier.is_active() &&
                                      (supports_fast_greedy || supports_fast_topk);
    if (drafter.supports_tree_mode() && !supports_tree_verify) {
        const char* reason = weights_->embed_on_host ? "embed_on_host (UVA unavailable)"
                           : !tree_ple_ok            ? "PLE without UVA"
                           : !tree_kv_ok             ? "unsupported KV format"
                           : modifier.is_active()    ? "active logit modifiers"
                                                     : "head path requires dense logits";
        perf::state().note("tree_verify_disabled", reason);
    }

    const float tree_temp = (sampler.params.temperature <= 0.0f) ? 1.25f : 1.60f;
    const TreeModeGuard tree_guard{drafter};
    bool tree_mode_enabled = false;
    auto sync_tree_mode = [&](bool want) noexcept {
        if (want == tree_mode_enabled) return;
        drafter.set_tree_mode(want, want ? tree_temp : 0.0f, 0.95f, 4);
        tree_mode_enabled = want;
    };
    sync_tree_mode(supports_tree_verify && !(constraint != nullptr && constraint->is_active()));

    auto sync_phase_temperature = [&]() noexcept {
        if (sampler.params.temperature == sampling.temperature) return;
        sampler.params.temperature = sampling.temperature;
        drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    };
    sync_phase_temperature();
    drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    bool tree_meta_queued = false;
    auto queue_tree_meta = [&](const draft::Proposal& p) {
        tree_meta_queued = false;
        if (supports_tree_verify && p.tree_meta_dev != nullptr &&
            state_->host_tree_meta_pinned != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_tree_meta_pinned, p.tree_meta_dev,
                                       sizeof(draft::TreeDraftMeta), cudaMemcpyDeviceToHost,
                                       stream_.get()));
            tree_meta_queued = true;
        }
    };
    draft::Proposal prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), stream_.get());
    queue_tree_meta(prop);
    bool have_prev_tree_meta = false;
    draft::TreeDraftMeta prev_tree_meta{};
    float ema_exp_5 = 0.0f;
    float ema_exp_8 = 0.0f;
    float ema_depth7 = 0.0f;
    int high_accept_streak = 0;
    bool has_prev_sync_time = false;
    std::chrono::steady_clock::time_point prev_sync_end{};
    auto harvest_tree_meta_after_sync = [&]() noexcept {
        if (!tree_meta_queued || state_->host_tree_meta_pinned == nullptr) return;
        const draft::TreeDraftMeta meta = *state_->host_tree_meta_pinned;
        tree_meta_queued = false;
        if (meta.exp_tokens_5 <= 0.0f || meta.exp_tokens_8 <= 0.0f) return;
        prev_tree_meta = meta;
        if (!have_prev_tree_meta) {
            ema_exp_5 = meta.exp_tokens_5;
            ema_exp_8 = meta.exp_tokens_8;
            ema_depth7 = meta.depth7_prob;
            have_prev_tree_meta = true;
        } else {
            constexpr float k_meta_alpha = 0.35f;
            ema_exp_5 += k_meta_alpha * (meta.exp_tokens_5 - ema_exp_5);
            ema_exp_8 += k_meta_alpha * (meta.exp_tokens_8 - ema_exp_8);
            ema_depth7 += k_meta_alpha * (meta.depth7_prob - ema_depth7);
        }
    };
    const kernels::gdn::HeadMap gdn_hm = first_gdn_head_map(*weights_);
    const int max_wide_rows =
        kv::is_sealed(state_->kv_fmt) ? k_max_decode_m
                                      : std::min(state_->gdn_stash_max_rows, k_max_step_rows);

    std::array<int32_t, k_max_step_rows + 1> batch_tokens{};
    std::array<int32_t, k_max_step_rows + 1> committed{};

    auto stage_deferred_in = [&](int round_pos, int next_bank, int active_rows) -> StepInDev& {
        wait_step_in_consumed();
        StepInDev& in = *state_->step_io.in_host();
        in = {};
        in.pos[0] = static_cast<int64_t>(round_pos);
        in.pos[1] = static_cast<int64_t>(round_pos) + state_->rope_pos_delta;
        in.cur_gdn_bank = next_bank;
        in.active_rows = active_rows;
        in.active_slots = 1;
        fill_ple_prev_slot0(*state_, *weights_, in.ple_prev);
        if (state_->pending_gdn.solo_active) {
            in.prev_tree_commit = state_->pending_gdn.solo_commit;
        }
        return in;
    };

    while (stats.generated_tokens < max_new_tokens) {
        sync_phase_temperature();
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        if (hook != nullptr && hook->before_round && !hook->before_round(pos, max_wide_rows)) {
            stats.finish = FinishReason::cancelled;
            break;
        }

        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        const int rem_force =
            constraint != nullptr ? constraint->remaining_before_forced_close() : -1;
        const int rem_spec = (rem_force >= 0) ? std::min(rem_gen, rem_force) : rem_gen;
        const int round_pos = pos;
        const std::span<const int32_t> forced_view =
            constraint != nullptr ? constraint->pending_forced_tokens()
                                  : std::span<const int32_t>{};
        if (!forced_view.empty()) {
            const std::vector<int32_t> forced_seq(forced_view.begin(), forced_view.end());
            const int n_force_cap =
                std::min({static_cast<int>(forced_seq.size()), rem_gen, rem_ctx});
            int emit_force = 0;
            bool force_hit_stop = false;
            for (int i = 0; i < n_force_cap; ++i) {
                ++emit_force;
                if (is_stop_token(forced_seq[static_cast<std::size_t>(i)], stop_ids)) {
                    force_hit_stop = true;
                    break;
                }
            }
            const bool force_all_and_continue =
                !force_hit_stop && emit_force == static_cast<int>(forced_seq.size()) &&
                rem_gen > emit_force && rem_ctx > emit_force && !cancel.is_requested();
            if (!force_all_and_continue) {
                for (int i = 0; i < emit_force; ++i) {
                    constraint->accept(forced_seq[static_cast<std::size_t>(i)]);
                    constraint->commit();
                }
                const std::span<const int32_t> fspan(forced_seq.data(),
                                                     static_cast<std::size_t>(emit_force));
                modifier.commit(fspan, stream_.get());
                stats.generated_tokens += emit_force;
                stats.rounds += 1;
                pos = round_pos + emit_force;
                const bool hit_len = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx = pos >= state_->max_ctx;
                const bool hit_cancel =
                    cancel.is_requested() || (on_tokens && !fspan.empty() && !on_tokens(fspan));
                stats.finish = finish_reason_of(hit_cancel, force_hit_stop, hit_len, hit_ctx);
                break;
            }

            if (hook != nullptr && hook->before_round &&
                !hook->before_round(round_pos, emit_force + 1)) {
                stats.finish = FinishReason::cancelled;
                break;
            }
            flush_pending_gdn_if_needed(stream_.get());
            std::vector<int32_t> prefill_toks;
            prefill_toks.reserve(static_cast<std::size_t>(emit_force + 1));
            prefill_toks.push_back(anchor);
            prefill_toks.insert(prefill_toks.end(), forced_seq.begin(),
                                forced_seq.begin() + emit_force);
            std::vector<int32_t> pages_copy;
            if (slot0_block_table() != nullptr && !state_->host_slot_pages.empty()) {
                pages_copy = state_->host_slot_pages[0];
            }
            const PrefillResult pr = prefill(
                PrefillRequest{
                    .tokens = prefill_toks,
                    .start_pos = round_pos,
                    .record_taps = need_dflash_taps,
                    .cancel = cancel,
                    .slot_id = 0,
                    .page_ids = pages_copy,
                    .total_seq_tokens = round_pos + emit_force + 1,
                    .wants_logits = true,
                },
                &drafter);
            set_l2_window_suspended(false);
            if (pr.cancelled) {
                stats.finish = FinishReason::cancelled;
                break;
            }
            for (int i = 0; i < emit_force; ++i) {
                constraint->accept(forced_seq[static_cast<std::size_t>(i)]);
                constraint->commit();
            }
            modifier.commit(std::span<const int32_t>(forced_seq.data(),
                                                     static_cast<std::size_t>(emit_force)),
                            stream_.get());
            const int32_t post_tok =
                sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                                  pr.last_logits_dev, modifier, constraint);
            validate_sampled_token(post_tok, model_.vocab_size);
            constraint->accept(post_tok);
            constraint->commit();
            modifier.commit(std::span<const int32_t>(&post_tok, 1), stream_.get());
            sync_pending_draft_prompt();

            std::vector<int32_t> emitted_forced;
            emitted_forced.reserve(static_cast<std::size_t>(emit_force + 1));
            emitted_forced.insert(emitted_forced.end(), forced_seq.begin(),
                                  forced_seq.begin() + emit_force);
            emitted_forced.push_back(post_tok);
            const std::span<const int32_t> emit_fspan(emitted_forced);

            stats.generated_tokens += emit_force + 1;
            stats.rounds += 1;
            pos = round_pos + emit_force + 1;
            state_->cur_pos = pos;
            if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = pos;

            const bool hit_stop = is_stop_token(post_tok, stop_ids);
            const bool hit_len = stats.generated_tokens >= max_new_tokens;
            const bool hit_ctx = pos >= state_->max_ctx;
            const bool pre_cancel = cancel.is_requested();
            if (pre_cancel || hit_stop || hit_len || hit_ctx) {
                const bool hit_cancel =
                    pre_cancel || (on_tokens && !on_tokens(emit_fspan));
                stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
                break;
            }
            anchor = post_tok;
            sync_tree_mode(supports_tree_verify && !constraint->is_active());
            prop = drafter.propose(anchor, pos, sampler.params.temperature, next_draft_seed(),
                                   stream_.get());
            queue_tree_meta(prop);
            high_accept_streak = 0;
            has_prev_sync_time = false;
            if ((on_tokens && !on_tokens(emit_fspan)) ||
                (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_fspan))) {
                stats.drafter_synced = false;
                stats.finish = FinishReason::cancelled;
                break;
            }
            continue;
        }

        constexpr int k_min_wide_draft_tokens = 15;
        constexpr int k_cascade_bucket = draft::DraftPolicy::k_cascade_bucket_rows;
        const SoloConstraintGate pre_gate = eval_solo_constraint_gate(
            constraint, rem_gen, k_max_decode_m, k_min_wide_draft_tokens, k_cascade_bucket);
        const bool constrain_round = pre_gate.constrain_round;
        const bool use_fast_greedy = !constrain_round && supports_fast_greedy;
        const bool use_fast_topk = !constrain_round && supports_fast_topk;
        const bool round_tree_ok = !constrain_round && supports_tree_verify;
        const bool can_mega_head = use_fast_greedy || use_fast_topk;
        const WideVerifyPolicy wide_policy{
            .max_decode_m = k_max_decode_m,
            .min_wide_draft_tokens = k_min_wide_draft_tokens,
            .max_wide_draft_tokens = std::min(max_wide_rows - 1, k_max_step_rows - 1),
            .allow_sampled = use_fast_topk,
        };
        std::array<int32_t, k_max_step_rows> wide_draft{};
        const bool can_wide = pre_gate.allow_wide && (use_fast_greedy || use_fast_topk) &&
                              !kv::is_sealed(state_->kv_fmt) && max_wide_rows > k_max_decode_m;
        const int wide_k =
            can_wide ? wide_policy.plan(drafter, wide_draft, max_wide_rows, rem_ctx, rem_spec,
                                        sampler.params.temperature, constraint)
                     : 0;
        const bool is_wide = (wide_k >= wide_policy.min_wide_draft_tokens);
        if (is_wide) {
            perf::state().record_wide_suffix(true);
        } else if (!can_wide && rem_gen > wide_policy.min_wide_draft_tokens) {
            const char* const wide_off =
                kv::is_sealed(state_->kv_fmt)
                    ? "sealed_kv"
                    : (max_wide_rows <= k_max_decode_m
                           ? "row_cap"
                           : ((constrain_round || pre_gate.may_activate_wide) ? "constraint"
                                                                              : "sampling_head"));
            perf::state().record_wide_suffix(false, wide_off, false);
        }
        bool is_tree = !is_wide && round_tree_ok && prop.tree_spec_dev != nullptr &&
                       rem_ctx >= k_max_decode_m && (rem_force < 0 || rem_force >= 2);
        bool is_cascade = false;
        int cascade_k = 0;
        const bool greedy_det = (sampler.params.temperature <= 0.0f);
        int tree_m = k_max_decode_m;
        bool tree_spec_staged = false;
        if (is_tree && prop.tree_spec_5_dev != nullptr && have_prev_tree_meta) {
            tree_m = solo_draft_policy_.choose_solo_tree_rows(ema_exp_5, ema_exp_8, greedy_det);
        }
        const bool want_cascade_probe =
            is_tree && pre_gate.allow_cascade && (use_fast_greedy || use_fast_topk) &&
            !kv::is_sealed(state_->kv_fmt) && max_wide_rows >= k_cascade_bucket &&
            rem_ctx >= k_cascade_bucket &&
            prop.tree_meta_dev != nullptr && state_->host_tree_meta_pinned != nullptr &&
            high_accept_streak >= 2 && have_prev_tree_meta &&
            prev_tree_meta.depth7_prob >= 0.45f &&
            solo_draft_policy_.should_try_solo_cascade(ema_depth7, ema_exp_8, greedy_det);
        if (want_cascade_probe) {
            if (!tree_meta_queued) {
                CUDA_CHECK(cudaMemcpyAsync(state_->host_tree_meta_pinned, prop.tree_meta_dev,
                                           sizeof(draft::TreeDraftMeta), cudaMemcpyDeviceToHost,
                                           stream_.get()));
                tree_meta_queued = true;
            }
            cuda::sync_download(stream_.get());
            harvest_tree_meta_after_sync();
            const draft::TreeDraftMeta& meta = prev_tree_meta;
            const int pass1_depth = meta.spine_len - 1;
            const bool can_cascade =
                meta.spine_len >= 6 && meta.spine_len <= k_max_decode_m &&
                solo_draft_policy_.should_try_solo_cascade(meta.depth7_prob, meta.exp_tokens_8,
                                                           greedy_det);
            if (can_cascade) {
                const void* const src_spec =
                    (tree_m == k_evict_tree_m && prop.tree_spec_5_dev != nullptr)
                        ? prop.tree_spec_5_dev
                        : prop.tree_spec_dev;
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_tree_spec, src_spec,
                                           sizeof(kernels::TreeSpec), cudaMemcpyDeviceToDevice,
                                           stream_.get()));
                tree_spec_staged = true;
                std::array<int32_t, k_max_decode_m> pass2_toks{};
                std::array<float, k_max_decode_m> pass2_confs{};
                const int k2 = drafter.cascade_draft_tokens(
                    meta.spine_tokens[pass1_depth], round_pos, pass1_depth,
                    sampler.params.temperature, next_draft_seed(), pass2_toks, pass2_confs,
                    stream_.get());
                const int max_k2 = std::min({k2, k_cascade_bucket - meta.spine_len,
                                             rem_ctx - meta.spine_len, rem_spec - meta.spine_len});
                const int total_draft_k = pass1_depth + max_k2;
                if (max_k2 >= 2 && total_draft_k >= k_max_decode_m) {
                    constexpr float k_cascade_pass2_discount = 0.78f;
                    float cum_p2 = 1.0f;
                    float sum_p2 = 0.0f;
                    for (int i = 0; i < max_k2; ++i) {
                        cum_p2 *= k_cascade_pass2_discount *
                                  std::clamp(pass2_confs[static_cast<std::size_t>(i)], 0.0f, 1.0f);
                        sum_p2 += cum_p2;
                    }
                    const float base_spine_e =
                        meta.exp_spine > 0.0f ? meta.exp_spine : meta.exp_tokens_8;
                    const float exp_cascade = base_spine_e + meta.depth7_prob * sum_p2;
                    if (solo_draft_policy_.should_commit_solo_cascade(
                            meta.exp_tokens_8, exp_cascade, k_cascade_bucket, greedy_det)) {
                        is_tree = false;
                        is_cascade = true;
                        cascade_k = total_draft_k;
                        for (int i = 0; i < pass1_depth; ++i) {
                            wide_draft[static_cast<std::size_t>(i)] =
                                meta.spine_tokens[static_cast<std::size_t>(i + 1)];
                        }
                        for (int i = 0; i < max_k2; ++i) {
                            wide_draft[static_cast<std::size_t>(pass1_depth + i)] =
                                pass2_toks[static_cast<std::size_t>(i)];
                        }
                    }
                }
            }
        }
        const SoloConstraintGate mega_gate =
            (tree_m == k_max_decode_m)
                ? pre_gate
                : eval_solo_constraint_gate(constraint, rem_gen, tree_m, k_min_wide_draft_tokens,
                                            k_cascade_bucket);
        const bool use_mega = is_tree && mega_gate.allow_mega && can_mega_head;
        if (is_tree && !use_mega) {
            if (mega_gate.may_activate_mega) {
                perf::state().record_mega_graph(false, "constraint", false);
            } else if (!can_mega_head) {
                perf::state().record_mega_graph(false, "non_mega_head", false);
            }
        }
        const bool paged_slot0 = (slot0_block_table() != nullptr);

        int accepted = 0;
        int32_t next_tok = 0;
        int wide_proposed = 0;
        bool tree_ctx_preproj = false;
        kernels::TreeCommit round_gdn_commit{};
        int next_gdn_bank = 0;

        if (is_tree) {
            ensure_kv_capacity(round_pos + tree_m);
            next_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
            StepInDev& in = stage_deferred_in(round_pos, next_gdn_bank, tree_m);
            in.solo_args.verify_pos[0] = in.pos[0];
            in.solo_args.verify_pos[1] = in.pos[1];
            in.solo_args.commit_pos0 = static_cast<int64_t>(round_pos);
            in.solo_args.rng_seed = rng.seed;
            in.solo_args.rng_counter = rng.counter;
            in.solo_args.temperature = sampler.params.temperature;
            in.solo_args.top_p = sampler.params.top_p;
            in.solo_args.min_p = sampler.params.min_p;
            in.solo_args.softcap = sampler.params.softcap;
            in.solo_args.top_k = sampler.params.top_k;

            if (!tree_spec_staged) {
                const void* const src_spec =
                    (tree_m == k_evict_tree_m && prop.tree_spec_5_dev != nullptr)
                        ? prop.tree_spec_5_dev
                        : prop.tree_spec_dev;
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_tree_spec, src_spec,
                                           sizeof(kernels::TreeSpec), cudaMemcpyDeviceToDevice,
                                           stream_.get()));
            }
            state_->cur_pos = round_pos;

            tree_ctx_preproj = need_dflash_taps && can_overlap_draft_ctx_proj(tree_m);
            const uint8_t tree_flags = current_step_flags(
                paged_slot0, wants_sparse_qsa(round_pos + tree_m), tree_ctx_preproj);
            const StepGraphKey key{
                static_cast<uint8_t>(tree_m),
                use_fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::pruned_topk,
                use_mega ? StepKind::solo_drafter_mega : StepKind::solo_verify_only,
                tree_flags,
                1,
            };
            const auto verify_t0 = std::chrono::steady_clock::now();
            const model::GraphCaptureResult replay = run_step_graph(key, true);

            if (!use_mega) {
                if (use_fast_greedy) {
                    kernels::head::verify_accept_tree_greedy(
                        state_->step_out_dev->argmax_tokens, state_->dev_tree_spec,
                        &state_->step_out_dev->solo_out.accept, &state_->step_out_dev->tree_commit,
                        state_->step_out_dev->solo_out.emitted, stream_.get());
                } else {
                    nn::Ctx sc = nn::Ctx::over(state_->decode_scratch.data(),
                                               state_->decode_scratch.capacity_bytes(),
                                               stream_.get());
                    const auto [tk_ids, tk_vals] = slice_topk_rows(
                        sc, *state_, tree_m, sampler.params.top_k, stream_.get());
                    kernels::head::verify_accept_tree_topk(
                        tk_ids, tk_vals, sampler.params.top_k, state_->dev_tree_spec,
                        sampler.params, rng.seed, rng.counter,
                        &state_->step_out_dev->solo_out.accept, &state_->step_out_dev->tree_commit,
                        state_->step_out_dev->solo_out.emitted, stream_.get());
                }
                CUDA_CHECK(cudaMemcpyAsync(state_->step_io.out_host(), state_->step_out_dev,
                                           sizeof(StepOutDev), cudaMemcpyDeviceToHost,
                                           stream_.get()));
            }
            cuda::sync_download(stream_.get());
            const auto sync_now = std::chrono::steady_clock::now();
            harvest_tree_meta_after_sync();
            if (replay.status != model::GraphReplay::captured) {
                const double verify_ms =
                    std::chrono::duration<double, std::milli>(sync_now - verify_t0).count();
                double round_ms = verify_ms;
                if (has_prev_sync_time) {
                    const double full_ms =
                        std::chrono::duration<double, std::milli>(sync_now - prev_sync_end).count();
                    if (full_ms >= verify_ms && full_ms <= verify_ms + 20.0) {
                        round_ms = full_ms;
                    }
                }
                solo_draft_policy_.observe_cost(tree_m, round_ms);
            }
            prev_sync_end = sync_now;
            has_prev_sync_time = true;
            state_->step_in_in_flight = false;
            const StepOutDev& out = *state_->step_io.out_host();
            accepted = std::clamp(out.solo_out.accept.accepted, 0, tree_m - 1);
            next_tok = out.solo_out.accept.next;
            if (weights_->spill_moe != nullptr) {
                weights_->spill_moe->settle_accepted(accepted + 1);
                state_->pending_spill_settle_rows = 0;
                solo_draft_policy_.observe_spill_miss_rate(
                    weights_->spill_moe->stats().miss_frac_ema);
            }
            round_gdn_commit = out.tree_commit;
            if (!use_fast_greedy) rng.counter += static_cast<uint64_t>(accepted + 1);
            batch_tokens[0] = anchor;
            for (int i = 0; i < accepted; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] = out.solo_out.emitted[i];
            }
        } else {
            int k_draft = 0;
            if (is_wide) {
                k_draft = wide_k;
                wide_proposed = wide_k;
                std::copy_n(wide_draft.data(), wide_k, state_->host_draft_tokens_pinned);
            } else if (is_cascade) {
                k_draft = cascade_k;
                std::copy_n(wide_draft.data(), cascade_k, state_->host_draft_tokens_pinned);
            } else {
                const int max_k_bound = std::min({k_max_decode_m - 1, rem_ctx - 1, rem_spec - 1});
                const int max_k = std::min(prop.max_tokens, max_k_bound);
                k_draft = (prop.tree_spec_dev != nullptr || max_k <= 0)
                              ? 0
                              : download_draft_tokens(prop, max_k, state_->host_draft_count_pinned,
                                                      state_->host_draft_tokens_pinned,
                                                      stream_.get());
                const bool may_activate_linear =
                    constraint != nullptr && constraint->may_activate_within(k_draft);
                if (constraint != nullptr && (constrain_round || may_activate_linear) &&
                    k_draft > 0) {
                    k_draft = clip_constrained_draft(
                        constraint, std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                             static_cast<std::size_t>(k_draft)));
                }
            }

            if (k_draft == 0) {
                flush_pending_gdn_if_needed(stream_.get());
                int32_t single_tok = 0;
                if (use_fast_greedy || use_fast_topk) {
                    const std::array<int32_t, 1> tok_arr{anchor};
                    set_inputs(tok_arr, round_pos);
                    ensure_kv_capacity(round_pos + 1);
                    stage_embed_if_host(tok_arr);
                    if (state_->has_ple && !ple_uva) {
                        stage_ple_from_slot(0, 0, tok_arr);
                        state_->ple_ready_event[0].wait(stream_.get());
                    }
                    const StepGraphKey key{
                        1,
                        use_fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::pruned_topk,
                        StepKind::linear_decode,
                        current_step_flags(paged_slot0, wants_sparse_qsa(round_pos + 1), false),
                        1,
                    };
                    (void)run_step_graph(key, !state_->has_ple || ple_uva);
                    if (use_fast_greedy) {
                        cuda::sync_download(stream_.get());
                        state_->step_in_in_flight = false;
                        single_tok = state_->step_io.out_host()->argmax_tokens[0];
                    } else {
                        kernels::head::sample_topk(state_->dev_topk_ids, state_->dev_topk_vals, 1,
                                                   sampler.params.top_k, sampler.params, rng,
                                                   state_->dev_argmax, stream_.get());
                        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned,
                                                   state_->dev_argmax, sizeof(int32_t),
                                                   cudaMemcpyDeviceToHost, stream_.get()));
                        cuda::sync_download(stream_.get());
                        state_->step_in_in_flight = false;
                        single_tok = *state_->host_out_token_pinned;
                    }
                    if (state_->has_ple && !ple_uva) {
                        state_->ple_consumed_event[0].record(stream_.get());
                        state_->ple_dev_in_use[0] = true;
                    }
                    shift_slot_ple_prev(0, tok_arr);
                    state_->cur_pos = round_pos + 1;
                    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = state_->cur_pos;
                    pos = round_pos + 1;
                } else {
                    const float* logits = decode_logits(anchor, round_pos);
                    pos = round_pos + 1;
                    single_tok = sample_token_host(*state_, model_.vocab_size, stream_.get(),
                                                   sampler, rng, hws, logits, modifier, constraint);
                }
                validate_sampled_token(single_tok, model_.vocab_size);
                if (constraint != nullptr) {
                    constraint->accept(single_tok);
                    constraint->commit();
                }
                modifier.commit(std::span<const int32_t>(&single_tok, 1), stream_.get());
                ++stats.generated_tokens;
                ++stats.rounds;
                const bool hit_stop = is_stop_token(single_tok, stop_ids);
                const bool hit_len = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx = pos >= state_->max_ctx;
                const bool pre_cancel = cancel.is_requested();
                const std::array<int32_t, 1> verified{single_tok};
                if (pre_cancel || hit_stop || hit_len || hit_ctx) {
                    drafter.finish_round({}, nullptr, taps_dev, round_pos + 1, stream_.get());
                    bool hit_cancel = pre_cancel || (on_tokens && !on_tokens(verified));
                    stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
                    break;
                }
                anchor = single_tok;
                sync_tree_mode(supports_tree_verify &&
                               !(constraint != nullptr && constraint->is_active()));
                prop = drafter.advance(verified, nullptr, taps_dev, round_pos + 1,
                                       sampler.params.temperature, next_draft_seed(),
                                       stream_.get());
                queue_tree_meta(prop);
                high_accept_streak = 0;
                has_prev_sync_time = false;
                if ((on_tokens && !on_tokens(verified)) ||
                    (hook != nullptr && hook->after_round && !hook->after_round(pos, verified))) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                continue;
            }

            const int m = k_draft + 1;
            const uint8_t bucket_rows = pick_solo_verify_rows(m, cfg_.facts.vram_bytes);
            const int exec_rows = static_cast<int>(bucket_rows);
            ensure_kv_capacity(round_pos + exec_rows);

            batch_tokens[0] = anchor;
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    state_->host_draft_tokens_pinned[i];
            }
            for (int i = m; i < exec_rows; ++i) batch_tokens[static_cast<std::size_t>(i)] = 0;

            next_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
            StepInDev& in = stage_deferred_in(round_pos, next_gdn_bank, m);
            for (int i = 0; i < exec_rows; ++i) {
                in.tokens[i] = batch_tokens[static_cast<std::size_t>(i)];
            }
            if (exec_rows <= kernels::k_max_tree_nodes) {
                in.tree_spec = kernels::make_linear_tree_spec(exec_rows);
                for (int i = 0; i < exec_rows; ++i) {
                    in.tree_spec.tokens[i] = batch_tokens[static_cast<std::size_t>(i)];
                }
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_tree_spec, &in.tree_spec,
                                           sizeof(kernels::TreeSpec), cudaMemcpyHostToDevice,
                                           stream_.get()));
            }
            const std::span<const int32_t> tok_span(batch_tokens.data(),
                                                    static_cast<std::size_t>(exec_rows));
            stage_embed_if_host(tok_span);
            if (state_->has_ple && !ple_uva) {
                stage_ple_from_slot(0, 0, tok_span);
                state_->ple_ready_event[0].wait(stream_.get());
            }
            if (m <= k_max_decode_m) {
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_prop_tokens, state_->host_draft_tokens_pinned,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_.get()));
            }

            const StepHeadKind head_kind =
                use_fast_greedy ? StepHeadKind::pruned_argmax
                                : (use_fast_topk ? StepHeadKind::pruned_topk
                                                 : StepHeadKind::dense_logits);
            const bool overlap_ctx_proj =
                need_dflash_taps && can_overlap_draft_ctx_proj(exec_rows);
            const uint8_t step_flags = current_step_flags(
                paged_slot0, wants_sparse_qsa(round_pos + exec_rows), overlap_ctx_proj);
            const auto verify_t0 = std::chrono::steady_clock::now();
            const model::GraphCaptureResult replay = run_step_graph(
                StepGraphKey{bucket_rows, head_kind, StepKind::solo_verify_only, step_flags, 1},
                !state_->has_ple || ple_uva);
            if (overlap_ctx_proj && drafter_ != nullptr && state_->dev_taps != nullptr) {
                drafter_->note_context_preprojected(state_->dev_taps, exec_rows);
            }
            if (state_->has_ple && !ple_uva) {
                state_->ple_consumed_event[0].record(stream_.get());
                state_->ple_dev_in_use[0] = true;
            }

            if (m > k_max_decode_m) {
                if (use_fast_greedy) {
                    cuda::sync_download(stream_.get());
                    state_->step_in_in_flight = false;
                    const StepOutDev& out = *state_->step_io.out_host();
                    accepted = 0;
                    next_tok = out.argmax_tokens[0];
                    (void)match_wide_slice(
                        std::span<const int32_t>(out.argmax_tokens, static_cast<std::size_t>(m)),
                        std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                        0, accepted, next_tok);
                } else {
                    nn::Ctx sc = nn::Ctx::over(state_->decode_scratch.data(),
                                               state_->decode_scratch.capacity_bytes(),
                                               stream_.get());
                    const auto [tk_ids, tk_vals] =
                        slice_topk_rows(sc, *state_, m, sampler.params.top_k, stream_.get());
                    kernels::head::sample_topk(tk_ids, tk_vals, m, sampler.params.top_k,
                                               sampler.params, rng,
                                               state_->step_out_dev->argmax_tokens, stream_.get());
                    CUDA_CHECK(cudaMemcpyAsync(
                        state_->step_io.out_host()->argmax_tokens,
                        state_->step_out_dev->argmax_tokens,
                        static_cast<std::size_t>(m) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                        stream_.get()));
                    cuda::sync_download(stream_.get());
                    state_->step_in_in_flight = false;
                    const StepOutDev& out = *state_->step_io.out_host();
                    accepted = 0;
                    next_tok = out.argmax_tokens[0];
                    (void)match_wide_slice(
                        std::span<const int32_t>(out.argmax_tokens, static_cast<std::size_t>(m)),
                        std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                        0, accepted, next_tok);
                    if (accepted + 1 < m) {
                        rng.counter -= static_cast<uint64_t>(m - (accepted + 1));
                    }
                }
            } else {
                const draft::Proposal clipped =
                    draft::bind_verify_proposal(prop, state_->dev_prop_tokens, k_draft, false);
                if (use_fast_greedy) {
                    kernels::head::verify_accept_greedy(state_->step_out_dev->argmax_tokens, m,
                                                        clipped, state_->dev_accept, stream_.get());
                } else if (use_fast_topk) {
                    nn::Ctx sc = nn::Ctx::over(state_->decode_scratch.data(),
                                               state_->decode_scratch.capacity_bytes(),
                                               stream_.get());
                    const auto [tk_ids, tk_vals] =
                        slice_topk_rows(sc, *state_, m, sampler.params.top_k, stream_.get());
                    kernels::head::verify_accept_topk(tk_ids, tk_vals, m, sampler.params.top_k,
                                                      clipped, sampler.params, rng,
                                                      state_->dev_accept, stream_.get());
                } else {
                    const float* logits =
                        modifier.apply(state_->dev_logits, state_->dev_logits,
                                       state_->dev_prop_tokens, m, model_.vocab_size,
                                       stream_.get());
                    if (constrain_round) {
                        apply_batch_bitmask(
                            bitmask_buf(*state_), state_->dev_logits, model_.vocab_size,
                            model_.vocab_size,
                            std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                     static_cast<std::size_t>(k_draft)),
                            constraint, stream_.get());
                    }
                    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                              state_->decode_scratch.capacity_bytes(),
                                              stream_.get());
                    sampler.verify(c, {logits, m, model_.vocab_size}, clipped, rng,
                                   state_->dev_accept, model_.vocab_size, vsc, hws);
                }
                CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                           sizeof(kernels::head::AcceptResult),
                                           cudaMemcpyDeviceToHost, stream_.get()));
                cuda::sync_download(stream_.get());
                state_->step_in_in_flight = false;
                accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
                next_tok = state_->host_accept_pinned->next;
            }
            if (weights_->spill_moe != nullptr) {
                weights_->spill_moe->settle_accepted(accepted + 1);
                state_->pending_spill_settle_rows = 0;
                solo_draft_policy_.observe_spill_miss_rate(
                    weights_->spill_moe->stats().miss_frac_ema);
            }
            const auto sync_now = std::chrono::steady_clock::now();
            harvest_tree_meta_after_sync();
            if (replay.status != model::GraphReplay::captured) {
                const double verify_ms =
                    std::chrono::duration<double, std::milli>(sync_now - verify_t0).count();
                double round_ms = verify_ms;
                if (has_prev_sync_time) {
                    const double full_ms =
                        std::chrono::duration<double, std::milli>(sync_now - prev_sync_end).count();
                    if (full_ms >= verify_ms && full_ms <= verify_ms + 20.0) {
                        round_ms = full_ms;
                    }
                }
                solo_draft_policy_.observe_cost(exec_rows, round_ms);
            }
            prev_sync_end = sync_now;
            has_prev_sync_time = true;
            round_gdn_commit = {};
            round_gdn_commit.count = accepted + 1;
            for (int i = 0; i < round_gdn_commit.count; ++i) {
                round_gdn_commit.path[i] = static_cast<int16_t>(i);
            }
        }

        for (int i = 0; i < accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = batch_tokens[static_cast<std::size_t>(i + 1)];
        }
        committed[static_cast<std::size_t>(accepted)] = next_tok;
        validate_sampled_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(accepted + 1)),
            model_.vocab_size);

        const int raw_round_len = accepted + 1;
        int round_len = raw_round_len;
        if (constraint != nullptr && !constrain_round) {
            for (int i = 0; i < raw_round_len; ++i) {
                constraint->accept(committed[static_cast<std::size_t>(i)]);
                constraint->commit();
                if (constraint->is_active() && i + 1 < raw_round_len) {
                    round_len = i + 1;
                    break;
                }
            }
        }
        const int keep_round_acc = round_len - 1;
        if (round_len < raw_round_len && sampler.params.temperature > 0.0f && is_tree) {
            rng.counter -= static_cast<uint64_t>(raw_round_len - round_len);
        }

        bool hit_stop = false;
        int emit_n = 0;
        for (int i = 0; i < round_len; ++i) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        stats.rounds += 1;
        stats.accepted_tokens += keep_round_acc;
        stats.generated_tokens += emit_n;

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        const bool pre_cancel = cancel.is_requested();
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
        const bool pre_terminal = pre_cancel || hit_stop || hit_len || hit_ctx;
        const int keep_acc = pre_terminal ? std::max(0, emit_n - 1) : keep_round_acc;

        round_gdn_commit.count = keep_acc + 1;
        state_->pending_gdn = {};
        state_->pending_gdn.solo_active = (state_->num_gdn > 0);
        state_->pending_gdn.cur_bank = next_gdn_bank;
        state_->pending_gdn.solo_commit = round_gdn_commit;
        state_->pending_gdn.head_map = gdn_hm;

        if (!use_mega) {
            if (is_tree) {
                *state_->host_flush_tree_commit_pinned = round_gdn_commit;
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_tree_commit,
                                           state_->host_flush_tree_commit_pinned,
                                           sizeof(kernels::TreeCommit), cudaMemcpyHostToDevice,
                                           stream_.get()));
            }
            commit_solo_non_gdn_deferred(keep_acc + 1, round_pos, is_tree, need_dflash_taps,
                                         stream_.get());
        }

        shift_slot_ple_prev(
            0, std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(keep_acc + 1)));
        pos = round_pos + keep_acc + 1;
        state_->cur_pos = pos;
        if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = pos;

        if (wide_proposed > 0) {
            drafter.on_wide_round(wide_proposed, keep_round_acc);
        }
        high_accept_streak = (keep_round_acc >= 6) ? (high_accept_streak + 1) : 0;

        if (pre_terminal) {
            flush_pending_gdn_if_needed(stream_.get());
            if (tree_ctx_preproj && taps_dev != nullptr) {
                drafter.note_context_preprojected(
                    taps_dev, tree_m,
                    std::span<const int16_t>(round_gdn_commit.path,
                                             static_cast<std::size_t>(keep_acc + 1)));
            }
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, taps_dev, round_pos + 1, stream_.get());
            bool hit_cancel = pre_cancel || (on_tokens && !emit_span.empty() && !on_tokens(emit_span));
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
            break;
        }

        if (constraint != nullptr && constrain_round) {
            for (int i = 0; i < round_len; ++i) {
                constraint->accept(committed[static_cast<std::size_t>(i)]);
                constraint->commit();
            }
        }
        modifier.commit(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            stream_.get());
        anchor = committed[static_cast<std::size_t>(round_len - 1)];
        sync_tree_mode(supports_tree_verify &&
                       !(constraint != nullptr && constraint->is_active()));
        if (tree_ctx_preproj && taps_dev != nullptr) {
            drafter.note_context_preprojected(
                taps_dev, tree_m,
                std::span<const int16_t>(round_gdn_commit.path,
                                         static_cast<std::size_t>(round_len)));
        }
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, taps_dev, round_pos + 1, sampler.params.temperature, next_draft_seed(),
            stream_.get());
        queue_tree_meta(prop);

        if ((on_tokens && !emit_span.empty() && !on_tokens(emit_span)) ||
            (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_span))) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }

    return stats;
}

}  // namespace seppia::models::qwen4
