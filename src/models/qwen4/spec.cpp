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

void fill_ple_prev_in(const State& st, const Weights& w, StepInDev& in) noexcept {
    const int n_prev = std::min(k_max_ple_ngram - 1,
                                std::max(0, w.ple_table.params().ngram_size - 1));
    for (int i = 0; i < k_max_ple_ngram; ++i) in.ple_prev[i] = -1;
    if (st.host_slot_ple_prev.empty()) return;
    const auto& src = st.host_slot_ple_prev[0];
    for (int i = 0; i < n_prev; ++i) {
        in.ple_prev[i] = src[static_cast<std::size_t>(i)];
    }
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
    fill_ple_prev_in(*state_, *weights_, in);
    state_->last_set_m = m;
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
    const StepGraphKey key{static_cast<uint8_t>(m), StepHeadKind::dense_logits,
                           StepKind::linear_decode,
                           current_step_flags(slot0_block_table() != nullptr)};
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
    const bool fast_greedy = kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1) ||
                             state_->pruned_unembed.ready;
    const StepGraphKey key{1, fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits,
                           StepKind::linear_decode,
                           current_step_flags(slot0_block_table() != nullptr)};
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
    const bool tree_kv_ok = state_->kv_fmt == kv::Format::fp8 ||
                            state_->kv_fmt == kv::Format::bf16 || kv::is_sealed(state_->kv_fmt);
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

    drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    draft::Proposal prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), stream_.get());
    const kernels::gdn::HeadMap gdn_hm = first_gdn_head_map(*weights_);
    const int max_wide_rows =
        kv::is_sealed(state_->kv_fmt) ? k_max_decode_m
                                      : std::min(state_->gdn_stash_max_rows, k_max_step_rows);

    std::array<int32_t, k_max_step_rows + 1> batch_tokens{};
    std::array<int32_t, k_max_step_rows + 1> committed{};

    auto stage_deferred_in = [&](int round_pos, int next_bank, int active_rows,
                                 int req_top_k) -> StepInDev& {
        wait_step_in_consumed();
        StepInDev& in = *state_->step_io.in_host();
        in = {};
        in.pos[0] = static_cast<int64_t>(round_pos);
        in.pos[1] = static_cast<int64_t>(round_pos) + state_->rope_pos_delta;
        in.cur_gdn_bank = next_bank;
        in.active_rows = active_rows;
        in.active_slots = 1;
        in.requested_top_k = req_top_k;
        fill_ple_prev_in(*state_, *weights_, in);
        if (state_->pending_gdn.solo_active) {
            in.prev_tree_commit = state_->pending_gdn.solo_commit;
        }
        return in;
    };

    while (stats.generated_tokens < max_new_tokens) {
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
        const int round_pos = pos;
        const bool constrain_round = (constraint != nullptr && constraint->is_active());
        const bool use_fast_greedy = !constrain_round && supports_fast_greedy;
        const bool use_fast_topk = !constrain_round && supports_fast_topk;
        const bool round_tree_ok = !constrain_round && supports_tree_verify;
        const bool can_mega_head =
            use_fast_greedy || (use_fast_topk && sampler.params.top_k == k_graph_top_k);
        const bool is_tree = round_tree_ok && prop.tree_spec_dev != nullptr &&
                             rem_ctx >= k_max_decode_m;
        const bool use_mega = is_tree && can_mega_head && rem_gen >= k_max_decode_m;
        const uint8_t step_flags = current_step_flags(slot0_block_table() != nullptr);

        int accepted = 0;
        int32_t next_tok = 0;
        kernels::TreeCommit round_gdn_commit{};
        int next_gdn_bank = 0;

        if (is_tree) {
            ensure_kv_capacity(round_pos + k_max_decode_m);
            next_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
            StepInDev& in = stage_deferred_in(round_pos, next_gdn_bank, k_max_decode_m,
                                              use_fast_greedy ? 1 : sampler.params.top_k);
            in.solo_args.verify_pos[0] = in.pos[0];
            in.solo_args.verify_pos[1] = in.pos[1];
            in.solo_args.commit_pos0 = static_cast<int64_t>(round_pos);
            in.solo_args.rng_seed = rng.seed;
            in.solo_args.rng_counter = rng.counter;
            in.solo_args.temperature = sampler.params.temperature;
            in.solo_args.top_p = sampler.params.top_p;
            in.solo_args.min_p = sampler.params.min_p;
            in.solo_args.softcap = sampler.params.softcap;

            CUDA_CHECK(cudaMemcpyAsync(state_->dev_tree_spec, prop.tree_spec_dev,
                                       sizeof(kernels::TreeSpec), cudaMemcpyDeviceToDevice,
                                       stream_.get()));
            state_->cur_pos = round_pos;

            const StepGraphKey key{
                static_cast<uint8_t>(k_max_decode_m),
                use_fast_greedy ? StepHeadKind::pruned_argmax : StepHeadKind::pruned_topk,
                use_mega ? StepKind::solo_drafter_mega : StepKind::solo_verify_only,
                step_flags,
            };
            (void)run_step_graph(key, true);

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
                        sc, *state_, k_max_decode_m, sampler.params.top_k, stream_.get());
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
            state_->step_in_in_flight = false;
            const StepOutDev& out = *state_->step_io.out_host();
            accepted = std::clamp(out.solo_out.accept.accepted, 0, k_max_decode_m - 1);
            next_tok = out.solo_out.accept.next;
            round_gdn_commit = out.tree_commit;
            if (!use_fast_greedy) rng.counter += static_cast<uint64_t>(accepted + 1);
            batch_tokens[0] = anchor;
            for (int i = 0; i < accepted; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] = out.solo_out.emitted[i];
            }
        } else {
            const int max_k_bound = std::min({k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
            const int max_k = std::min(prop.max_tokens, max_k_bound);
            int k_draft =
                (prop.tree_spec_dev != nullptr || max_k <= 0)
                    ? 0
                    : download_draft_tokens(prop, max_k, state_->host_draft_count_pinned,
                                            state_->host_draft_tokens_pinned, stream_.get());
            if (constrain_round && k_draft > 0) {
                k_draft = clip_constrained_draft(
                    constraint, std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                         static_cast<std::size_t>(k_draft)));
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
                        step_flags,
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
                if ((on_tokens && !on_tokens(verified)) ||
                    (hook != nullptr && hook->after_round && !hook->after_round(pos, verified))) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                continue;
            }

            const int m = k_draft + 1;
            const uint8_t bucket_rows = pick_step_row_bucket(m, cfg_.facts.vram_bytes);
            const int exec_rows = static_cast<int>(bucket_rows);
            ensure_kv_capacity(round_pos + exec_rows);

            batch_tokens[0] = anchor;
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    state_->host_draft_tokens_pinned[i];
            }
            for (int i = m; i < exec_rows; ++i) batch_tokens[static_cast<std::size_t>(i)] = 0;

            next_gdn_bank = state_->pending_gdn.cur_bank ^ 1;
            StepInDev& in = stage_deferred_in(
                round_pos, next_gdn_bank, m,
                use_fast_greedy ? 1 : (use_fast_topk ? sampler.params.top_k : 0));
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
            CUDA_CHECK(cudaMemcpyAsync(state_->dev_prop_tokens, batch_tokens.data() + 1,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_.get()));

            const StepHeadKind head_kind =
                use_fast_greedy ? StepHeadKind::pruned_argmax
                                : (use_fast_topk ? StepHeadKind::pruned_topk
                                                 : StepHeadKind::dense_logits);
            (void)run_step_graph(
                StepGraphKey{bucket_rows, head_kind, StepKind::solo_verify_only, step_flags},
                !state_->has_ple || ple_uva);
            if (state_->has_ple && !ple_uva) {
                state_->ple_consumed_event[0].record(stream_.get());
                state_->ple_dev_in_use[0] = true;
            }

            const draft::Proposal clipped =
                draft::bind_verify_proposal(prop, state_->dev_prop_tokens, k_draft, false);
            if (use_fast_greedy) {
                kernels::head::verify_accept_greedy(state_->step_out_dev->argmax_tokens, m, clipped,
                                                    state_->dev_accept, stream_.get());
            } else if (use_fast_topk) {
                nn::Ctx sc = nn::Ctx::over(state_->decode_scratch.data(),
                                           state_->decode_scratch.capacity_bytes(), stream_.get());
                const auto [tk_ids, tk_vals] =
                    slice_topk_rows(sc, *state_, m, sampler.params.top_k, stream_.get());
                kernels::head::verify_accept_topk(tk_ids, tk_vals, m, sampler.params.top_k, clipped,
                                                  sampler.params, rng, state_->dev_accept,
                                                  stream_.get());
            } else {
                const float* logits = modifier.apply(state_->dev_logits, state_->dev_logits,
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
                                          state_->decode_scratch.capacity_bytes(), stream_.get());
                sampler.verify(c, {logits, m, model_.vocab_size}, clipped, rng, state_->dev_accept,
                               model_.vocab_size, vsc, hws);
            }
            CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       stream_.get()));
            cuda::sync_download(stream_.get());
            state_->step_in_in_flight = false;
            accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
            next_tok = state_->host_accept_pinned->next;
            round_gdn_commit = {};
            round_gdn_commit.count = accepted + 1;
            for (int i = 0; i < round_gdn_commit.count; ++i) {
                round_gdn_commit.path[i] = static_cast<int8_t>(i);
            }
        }

        for (int i = 0; i < accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = batch_tokens[static_cast<std::size_t>(i + 1)];
        }
        committed[static_cast<std::size_t>(accepted)] = next_tok;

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

        if (pre_terminal) {
            flush_pending_gdn_if_needed(stream_.get());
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
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, taps_dev, round_pos + 1, sampler.params.temperature, next_draft_seed(),
            stream_.get());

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
