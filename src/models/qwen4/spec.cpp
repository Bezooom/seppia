#include "models/qwen4/internal.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/perf.h"
#include "models/common/spec_helpers.h"
#include "models/qwen4/kernels.h"
#include "models/common/logprob_capture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

BitmaskBuf bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

struct SampledToken {
    int32_t token = 0;
    const float* logits = nullptr;
};

SampledToken sample_token_host(State& st, int vocab_size, Stream stream,
                               const nn::Sampler& sampler, kernels::head::SamplerRng& rng,
                               const kernels::head::Workspace& hws, const float* logits_dev,
                               const LogitModifier& modifier, TokenConstraint* constraint) {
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
    return SampledToken{*st.host_out_token_pinned, masked};
}

}

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    for (int i = 0; i < m; ++i) {
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
        state_->host_tokens_pinned[i] = tokens[static_cast<std::size_t>(i)];
    }
    state_->host_pos_pinned[0] = static_cast<int64_t>(position);
    state_->host_pos_pinned[1] = static_cast<int64_t>(position) + state_->rope_pos_delta;
    state_->last_set_m = m;
    state_->cur_pos = position;

    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned, 2 * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream_.get()));
}

const float* Qwen4Runtime::run_step(int m) { return run_decode_impl(m, true, false); }

const float* Qwen4Runtime::run_step_eager(int m) { return run_decode_impl(m, false, false); }

void Qwen4Runtime::run_greedy_step1() {
    if (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1) ||
        state_->pruned_unembed.ready) {
        (void)run_decode_impl(1, true, false, HeadMode::pruned_argmax, 0);
        return;
    }
    const float* logits = run_decode_impl(1, true, false);
    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                              state_->decode_scratch.capacity_bytes(), stream_.get());
    nn::Sampler sampler{};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    sampler.argmax(c, {logits, 1, model_.vocab_size}, state_->dev_argmax, model_.vocab_size, hws);
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    sync_pending_draft_prompt();
    if (position < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->token_history.push_back(token);
    state_->cur_pos = position + 1;
    return logits;
}

Qwen4Runtime::WideVerifyOut Qwen4Runtime::verify_wide_round(
    std::span<const int32_t> batch_tokens, int round_pos, bool need_dflash_taps,
    const nn::Sampler& sampler, kernels::head::SamplerRng& rng,
    const kernels::head::Workspace& hws, const LogitModifier& modifier,
    TokenConstraint* constraint, draft::Drafter& drafter) {
    const int m = static_cast<int>(batch_tokens.size());
    const int k_draft = m - 1;
    const bool is_greedy = sampler.params.temperature <= 0.0f;
    const bool constrain_active = (constraint != nullptr && constraint->is_active());
    const bool use_greedy_wide_head =
        is_greedy && !modifier.is_active() && !constrain_active &&
        (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m, 1) ||
         state_->pruned_unembed.ready);
    const HeadMode wide_head =
        use_greedy_wide_head ? HeadMode::pruned_argmax : HeadMode::full_logits;
    WidePassOut wp = run_wide_layers(batch_tokens, round_pos, need_dflash_taps, wide_head);

    WideVerifyOut out{0, 0, wp.taps_ptr};
    const nn::LmHead lm_head = make_lm_head();
    const std::size_t s8tc_topk_need =
        (!is_greedy && sampler.params.top_k >= 1 &&
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, m, sampler.params.top_k))
            ? (kernels::dense::s8tc_q6k_topk_scratch_bytes(
                   m, weights_->lm_head.cols, model_.vocab_size, sampler.params.top_k) +
               static_cast<std::size_t>(m) * static_cast<std::size_t>(sampler.params.top_k) * 16u +
               1024u)
            : 0u;
    const bool use_s8tc_topk =
        !is_greedy && !modifier.is_active() && !constrain_active && s8tc_topk_need > 0u &&
        s8tc_topk_need <= state_->decode_scratch.capacity_bytes();
    const bool use_pruned_topk =
        !use_s8tc_topk && !is_greedy && !modifier.is_active() && !constrain_active &&
        sampler.params.top_k >= 1 && sampler.params.top_k <= kernels::head::pruned::k_max_top_k &&
        state_->pruned_unembed.ready;
    const bool use_q6k_topk =
        !use_s8tc_topk && !use_pruned_topk && !is_greedy && !modifier.is_active() &&
        !constrain_active && sampler.params.top_k >= 1 &&
        sampler.params.top_k <= kernels::head::pruned::k_max_top_k &&
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, sampler.params.top_k);
    const uint64_t rng_start = rng.counter;
    const int c_mark = constrain_active ? constraint->checkpoint() : 0;
    const bool batch_fast_head =
        use_greedy_wide_head ||
        (!constrain_active && (use_s8tc_topk || use_q6k_topk || use_pruned_topk));
    if (batch_fast_head) {
        if (!use_greedy_wide_head) {
            if (use_s8tc_topk) {
                nn::Ctx lm_ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                               state_->decode_scratch.capacity_bytes(),
                                               stream_.get());
                auto ids_t = lm_ctx.alloc<int32_t>(m, sampler.params.top_k);
                auto vals_t = lm_ctx.alloc<float>(m, sampler.params.top_k);
                auto ws = lm_ctx.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
                    m, weights_->lm_head.cols, model_.vocab_size, sampler.params.top_k));
                kernels::dense::s8tc_q6k_topk(wp.final_h.data, m, weights_->lm_head,
                                              model_.vocab_size, sampler.params.top_k, ids_t.data,
                                              vals_t.data, ws.data, ws.bytes, cfg_.facts,
                                              cfg_.profile.precision.paths, stream_.get());
                kernels::head::SamplerRng batch_rng{rng.seed, rng_start};
                kernels::head::sample_topk(ids_t.data, vals_t.data, m, sampler.params.top_k,
                                           sampler.params, batch_rng, state_->dev_argmax,
                                           stream_.get());
            } else {
                for (int off = 0; off < m; off += k_max_decode_m) {
                    const int slice_m = std::min(k_max_decode_m, m - off);
                    nn::Ctx lm_ctx = nn::Ctx::over(
                        state_->decode_scratch.data(), state_->decode_scratch.capacity_bytes(),
                        stream_.get());
                    const nn::Tensor<const __nv_bfloat16> h_slice{
                        wp.final_h.data + static_cast<std::size_t>(off) * model_.hidden, slice_m,
                        model_.hidden};
                    kernels::head::SamplerRng slice_rng{rng.seed,
                                                        rng_start + static_cast<uint64_t>(off)};
                    if (use_q6k_topk && kernels::dense::supports_s8tc_q6k_topk(
                                            weights_->lm_head, slice_m, sampler.params.top_k)) {
                        auto sc = lm_ctx.scope();
                        auto ws = lm_ctx.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
                            slice_m, weights_->lm_head.cols, model_.vocab_size,
                            sampler.params.top_k));
                        kernels::dense::s8tc_q6k_topk(h_slice.data, slice_m, weights_->lm_head,
                                                      model_.vocab_size, sampler.params.top_k,
                                                      state_->dev_topk_ids, state_->dev_topk_vals,
                                                      ws.data, ws.bytes, cfg_.facts,
                                                      cfg_.profile.precision.paths, stream_.get());
                        kernels::head::sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                                   slice_m, sampler.params.top_k, sampler.params,
                                                   slice_rng, state_->dev_argmax + off,
                                                   stream_.get());
                    } else {
                        kernels::head::pruned::topk(h_slice.data, slice_m, sampler.params.top_k,
                                                    state_->pruned_unembed.weights,
                                                    state_->pruned_unembed.index,
                                                    state_->dev_topk_ids, state_->dev_topk_vals,
                                                    state_->pruned_unembed.ws, stream_.get(),
                                                    nullptr, false);
                        kernels::head::sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                                   slice_m, sampler.params.top_k, sampler.params,
                                                   slice_rng, state_->dev_argmax + off,
                                                   stream_.get());
                    }
                }
            }
        }
        int32_t* const host_res = state_->host_wide_tokens_pinned[1];
        CUDA_CHECK(cudaMemcpyAsync(host_res, state_->dev_argmax,
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_.get()));
        cuda::sync_download(stream_.get());
        (void)match_wide_slice(std::span<const int32_t>(host_res, static_cast<std::size_t>(m)),
                               batch_tokens, 0, out.accepted, out.next_tok);
    } else {
        bool mismatch = false;
        for (int off = 0; off < m && !mismatch; off += k_max_decode_m) {
            const int slice_m = std::min(k_max_decode_m, m - off);
            nn::Ctx lm_ctx = nn::Ctx::over(state_->decode_scratch.data(),
                                           state_->decode_scratch.capacity_bytes(), stream_.get());
            const nn::Tensor<const __nv_bfloat16> h_slice{
                wp.final_h.data + static_cast<std::size_t>(off) * model_.hidden, slice_m,
                model_.hidden};
            kernels::head::SamplerRng slice_rng{rng.seed, rng_start + static_cast<uint64_t>(off)};
            lm_head.forward(lm_ctx, h_slice, {state_->dev_logits, slice_m, model_.vocab_size});
            const float* slice_logits = modifier.apply(state_->dev_logits, state_->dev_logits,
                                                       nullptr, slice_m, model_.vocab_size,
                                                       stream_.get());
            if (constrain_active) {
                const std::span<const int32_t> slice_draft =
                    slice_m > 1 ? batch_tokens.subspan(static_cast<std::size_t>(off + 1),
                                                       static_cast<std::size_t>(slice_m - 1))
                                : std::span<const int32_t>{};
                apply_batch_bitmask(bitmask_buf(*state_), state_->dev_logits, model_.vocab_size,
                                    model_.vocab_size, slice_draft, constraint, stream_.get());
                slice_logits = state_->dev_logits;
            }
            if (is_greedy) {
                sampler.argmax(lm_ctx, {slice_logits, slice_m, model_.vocab_size},
                               state_->dev_argmax, model_.vocab_size, hws);
            } else {
                for (int j = 0; j < slice_m; ++j) {
                    sampler.sample(
                        lm_ctx,
                        {slice_logits + static_cast<std::size_t>(j) * model_.vocab_size, 1,
                         model_.vocab_size},
                        slice_rng, state_->dev_argmax + j, model_.vocab_size, hws);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_tokens_pinned, state_->dev_argmax,
                                       static_cast<std::size_t>(slice_m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            cuda::sync_download(stream_.get());

            mismatch = match_wide_slice(
                std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                         static_cast<std::size_t>(slice_m)),
                batch_tokens, off, out.accepted, out.next_tok);
            if (!mismatch && constrain_active && off + slice_m < m) {
                for (int j = 0; j < slice_m; ++j) {
                    constraint->accept(batch_tokens[static_cast<std::size_t>(off + j + 1)]);
                }
            }
        }
    }
    if (!is_greedy) {
        rng.counter = rng_start + static_cast<uint64_t>(out.accepted + 1);
    }
    if (constrain_active) constraint->rollback_to(c_mark);
    drafter.on_wide_round(k_draft, out.accepted);
    return out;
}

SpecStats Qwen4Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids,
    const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs) {
    sync_pending_draft_prompt();
    SpecStats stats{};
    LogprobCapture capture;
    const bool want_lp = on_token_logprobs && sampling.logprobs;
    std::string lp_err;
    if (want_lp && !capture.init(model_.vocab_size, sampling.logprobs_top_k, 1, 0, &lp_err)) {
        throw std::runtime_error("logprobs capture init failed: " + lp_err);
    }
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

    TokenConstraint* constraint = sampling.constraint.get();
    auto select_token = [&](const float* logits_dev, int gen_idx) -> SampledToken {
        if (static_cast<std::size_t>(gen_idx) < sampling.forced.size()) {
            const int32_t forced_tok = sampling.forced[static_cast<std::size_t>(gen_idx)];
            if (!want_lp) return SampledToken{forced_tok, nullptr};
            const float* modified =
                modifier.apply(logits_dev, state_->dev_logits, nullptr, 1, model_.vocab_size,
                               stream_.get());
            const float* masked = apply_single_bitmask(bitmask_buf(*state_), modified,
                                                       state_->dev_logits, model_.vocab_size,
                                                       model_.vocab_size, constraint,
                                                       stream_.get());
            return SampledToken{forced_tok, masked};
        }
        return sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                                 logits_dev, modifier, constraint);
    };

    const bool raw_fast_greedy =
        (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1) ||
         state_->pruned_unembed.ready) &&
        !modifier.is_active() && sampler.params.temperature <= 0.0f && sampling.forced.empty();
    const bool raw_fast_topk =
        (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, sampler.params.top_k) ||
         state_->pruned_unembed.ready) &&
        !modifier.is_active() && sampler.params.temperature > 0.0f && sampler.params.top_k >= 1 &&
        sampler.params.top_k <= kernels::head::pruned::k_max_top_k && sampling.forced.empty();
    if (want_lp && (raw_fast_greedy || raw_fast_topk)) {
        perf::state().note("logprobs_dense_head",
                           "logprobs requires full-vocab logits; bypassing fast head");
    }
    const bool supports_fast_greedy = !want_lp && raw_fast_greedy;
    const bool supports_fast_topk = !want_lp && raw_fast_topk;

    const float* logits = first_logits_dev;
    int pos = start_pos;
    stats.finish = FinishReason::length;

    int32_t next_tok_pruned = -1;
    bool have_pruned_tok = false;
    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        SampledToken picked;
        if (have_pruned_tok) {
            picked.token = next_tok_pruned;
        } else {
            picked = select_token(logits, step);
        }
        have_pruned_tok = false;
        const int32_t tok = picked.token;
        if (constraint != nullptr) constraint->accept(tok);
        modifier.commit(std::span<const int32_t>(&tok, 1), stream_.get());
        ++stats.generated_tokens;
        ++stats.rounds;

        const bool stop_hit = is_stop_token(tok, stop_ids);
        if (want_lp && !stop_hit) {
            capture.capture(picked.logits, stream_.get());
            const std::array<int32_t, 1> emitted{tok};
            capture.drain(emitted, on_token_logprobs);
        }
        bool keep_going = true;
        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            keep_going = on_tokens(emitted);
        }
        const bool hit_len = step + 1 >= max_new_tokens;
        const bool hit_ctx = pos >= state_->max_ctx;
        const bool hit_cancel = !keep_going || cancel.is_requested();
        if (stop_hit || hit_len || hit_ctx || hit_cancel) {
            stats.finish = finish_reason_of(hit_cancel, stop_hit, hit_len, hit_ctx);
            break;
        }
        const bool constrain_next = (constraint != nullptr && constraint->is_active());
        if (!constrain_next && (supports_fast_greedy || supports_fast_topk)) {
            if (pos < static_cast<int>(state_->token_history.size())) {
                state_->token_history.resize(static_cast<std::size_t>(pos));
            }
            const std::array<int32_t, 1> tok_arr{tok};
            set_inputs(tok_arr, pos);
            if (supports_fast_greedy) {
                (void)run_decode_impl(1, true, false, HeadMode::pruned_argmax, 0);
            } else {
                (void)run_decode_impl(1, true, false, HeadMode::pruned_topk,
                                      sampler.params.top_k);
                kernels::head::sample_topk(state_->dev_topk_ids, state_->dev_topk_vals, 1,
                                           sampler.params.top_k, sampler.params, rng,
                                           state_->dev_argmax, stream_.get());
            }
            state_->token_history.push_back(tok);
            state_->cur_pos = pos + 1;
            CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
            cuda::sync_download(stream_.get());
            next_tok_pruned = *state_->host_out_token_pinned;
            have_pruned_tok = true;
        } else {
            logits = decode_logits(tok, pos);
        }
        ++pos;
    }

    return stats;
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    if (!sampling.forced.empty() || !state_->spec_deferred_ready) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel, prompt_ids);
    }

    struct DraftPromptSyncGuard {
        Qwen4Runtime* rt;
        ~DraftPromptSyncGuard() noexcept { rt->sync_pending_draft_prompt(); }
    } draft_prompt_guard{this};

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
    int32_t anchor =
        sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                          first_logits_dev, modifier, constraint)
            .token;
    if (constraint != nullptr) constraint->accept(anchor);
    modifier.commit(std::span<const int32_t>(&anchor, 1), stream_.get());
    ++stats.generated_tokens;

    bool go_initial = true;
    if (on_tokens) {
        const std::array<int32_t, 1> emitted{anchor};
        go_initial = on_tokens(emitted);
    }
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

    const int wide_chunk_cap = prefill_chunk_cap();
    const bool can_wide_verify = !modifier.has_penalties() && state_->spec_deferred_ready &&
                                 (wide_chunk_cap > k_max_decode_m);
    const bool need_dflash_taps = drafter.has_taps() && num_taps_ > 0;
    const bool supports_fast_greedy =
        (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, 1) ||
         state_->pruned_unembed.ready) &&
        !modifier.is_active() && sampler.params.temperature <= 0.0f;
    const bool supports_fast_topk =
        (kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m,
                                                sampler.params.top_k) ||
         state_->pruned_unembed.ready) &&
        !modifier.is_active() && sampler.params.temperature > 0.0f && sampler.params.top_k >= 1 &&
        sampler.params.top_k <= kernels::head::pruned::k_max_top_k;

    const bool supports_tree_verify =
        drafter.supports_tree_mode() && !weights_->embed_on_host &&
        (!state_->has_ple || weights_->ple_uva_dev_ptr != nullptr) &&
        (state_->kv_fmt == kv::Format::fp8 || state_->kv_fmt == kv::Format::bf16 ||
         kv::is_sealed(state_->kv_fmt)) &&
        !modifier.is_active() && (supports_fast_greedy || supports_fast_topk);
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
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> batch_tokens{};
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> committed{};
    bool tree_commit_pending = false;
    auto flush_pending_tree_commit = [&]() noexcept {
        if (!tree_commit_pending) return;
        state_->join_event.wait(stream_.get());
        tree_commit_pending = false;
    };
    struct PendingTreeCommitGuard {
        State* st;
        Stream main_s;
        bool* pending;
        ~PendingTreeCommitGuard() noexcept {
            if (*pending) {
                st->join_event.wait(main_s);
                *pending = false;
            }
        }
    } pending_commit_guard{state_.get(), stream_.get(), &tree_commit_pending};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        const int round_pos = pos;
        const bool constrain_round = (constraint != nullptr && constraint->is_active());
        const bool use_fast_greedy = !constrain_round && supports_fast_greedy;
        const bool use_fast_topk = !constrain_round && supports_fast_topk;
        const bool round_tree_ok = !constrain_round && supports_tree_verify;

        int wide_raw = 0;
        int wide_k = 0;
        if (can_wide_verify) {
            const WideVerifyPolicy wide_policy{k_max_decode_m, 15, draft::k_suffix_wide_max_tokens,
                                               true};
            wide_k = wide_policy.plan(
                drafter,
                std::span<int32_t>(batch_tokens.data() + 1,
                                   static_cast<std::size_t>(draft::k_suffix_wide_max_tokens)),
                wide_chunk_cap, rem_ctx, rem_gen, sampler.params.temperature,
                constrain_round ? constraint : nullptr, &wide_raw);
        }

        const bool is_wide = wide_k > 0;
        const bool is_tree = !is_wide && round_tree_ok && prop.tree_spec_dev != nullptr &&
                             rem_ctx >= k_max_decode_m;
        int k_draft = 0;
        int accepted = 0;
        int32_t next_tok = 0;
        const uint16_t* round_taps_ptr = taps_dev;
        flush_pending_tree_commit();

        if (is_wide) {
            k_draft = wide_k;
            batch_tokens[0] = anchor;
            WideVerifyOut wv = verify_wide_round(
                std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(k_draft + 1)),
                round_pos, need_dflash_taps, sampler, rng, hws, modifier,
                constrain_round ? constraint : nullptr, drafter);
            accepted = wv.accepted;
            next_tok = wv.next_tok;
            round_taps_ptr = wv.taps_ptr;
        } else if (is_tree) {
            const auto* tree_spec_dev =
                static_cast<const kernels::TreeSpec*>(prop.tree_spec_dev);
            state_->host_pos_pinned[0] = static_cast<int64_t>(round_pos);
            state_->host_pos_pinned[1] = static_cast<int64_t>(round_pos) + state_->rope_pos_delta;
            state_->cur_pos = round_pos;
            CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned,
                                       2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream_.get()));

            if (use_fast_greedy) {
                (void)run_decode_impl(k_max_decode_m, true, true, HeadMode::pruned_argmax, 0,
                                      tree_spec_dev);
                kernels::head::verify_accept_tree_greedy(
                    state_->dev_argmax, tree_spec_dev, state_->dev_accept, state_->dev_tree_commit,
                    state_->dev_emitted, stream_.get());
            } else {
                (void)run_decode_impl(k_max_decode_m, true, true, HeadMode::pruned_topk,
                                      sampler.params.top_k, tree_spec_dev);
                kernels::head::verify_accept_tree_topk(
                    state_->dev_topk_ids, state_->dev_topk_vals, sampler.params.top_k,
                    tree_spec_dev, sampler.params, rng.seed, rng.counter, state_->dev_accept,
                    state_->dev_tree_commit, state_->dev_emitted, stream_.get());
            }
            CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->host_emitted_pinned, state_->dev_emitted,
                                       static_cast<std::size_t>(k_max_decode_m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            cuda::sync_download(stream_.get());

            accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_max_decode_m - 1);
            next_tok = state_->host_accept_pinned->next;
            if (!use_fast_greedy) {
                rng.counter += static_cast<uint64_t>(accepted + 1);
            }
            batch_tokens[0] = anchor;
            for (int i = 0; i < accepted; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] = state_->host_emitted_pinned[i];
            }
        } else {
            const int max_k_bound = std::min({k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
            const bool have_host_suffix = !is_wide && wide_raw >= k_max_decode_m &&
                                          prop.tree_spec_dev == nullptr && max_k_bound > 0;
            const int max_k = have_host_suffix
                                  ? max_k_bound
                                  : std::min(prop.max_tokens, max_k_bound);
            if (have_host_suffix) {
                k_draft = std::min(max_k, wide_raw);
                std::memcpy(state_->host_draft_tokens_pinned, batch_tokens.data() + 1,
                            static_cast<std::size_t>(k_draft) * sizeof(int32_t));
            } else {
                k_draft = (prop.tree_spec_dev != nullptr)
                              ? 0
                              : download_draft_tokens(prop, max_k, state_->host_draft_count_pinned,
                                                      state_->host_draft_tokens_pinned,
                                                      stream_.get());
            }

            if (constrain_round && k_draft > 0) {
                k_draft = clip_constrained_draft(
                    constraint, std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                         static_cast<std::size_t>(k_draft)));
            }

            if (k_draft == 0) {
                int32_t single_tok = 0;
                if (use_fast_greedy || use_fast_topk) {
                    if (round_pos < static_cast<int>(state_->token_history.size())) {
                        state_->token_history.resize(static_cast<std::size_t>(round_pos));
                    }
                    const std::array<int32_t, 1> tok_arr{anchor};
                    set_inputs(tok_arr, round_pos);
                    if (use_fast_greedy) {
                        (void)run_decode_impl(1, true, false, HeadMode::pruned_argmax, 0);
                    } else {
                        (void)run_decode_impl(1, true, false, HeadMode::pruned_topk,
                                              sampler.params.top_k);
                        kernels::head::sample_topk(state_->dev_topk_ids, state_->dev_topk_vals, 1,
                                                   sampler.params.top_k, sampler.params, rng,
                                                   state_->dev_argmax, stream_.get());
                    }
                    state_->token_history.push_back(anchor);
                    state_->cur_pos = round_pos + 1;
                    pos = round_pos + 1;
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost,
                                               stream_.get()));
                    cuda::sync_download(stream_.get());
                    single_tok = *state_->host_out_token_pinned;
                } else {
                    const float* logits = decode_logits(anchor, round_pos);
                    pos = round_pos + 1;
                    single_tok = sample_token_host(*state_, model_.vocab_size, stream_.get(),
                                                   sampler, rng, hws, logits, modifier, constraint)
                                       .token;
                }
                if (constraint != nullptr) constraint->accept(single_tok);
                modifier.commit(std::span<const int32_t>(&single_tok, 1), stream_.get());
                ++stats.generated_tokens;
                ++stats.rounds;
                const bool hit_stop = is_stop_token(single_tok, stop_ids);
                const bool hit_len = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx = pos >= state_->max_ctx;
                const bool pre_cancel = cancel.is_requested();
                if (pre_cancel || hit_stop || hit_len || hit_ctx) {
                    drafter.finish_round({}, nullptr, taps_dev, round_pos + 1, stream_.get());
                    bool hit_cancel = pre_cancel;
                    if (on_tokens) {
                        const std::array<int32_t, 1> emitted{single_tok};
                        if (!on_tokens(emitted)) hit_cancel = true;
                    }
                    stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
                    break;
                }
                const std::array<int32_t, 1> verified{single_tok};
                anchor = single_tok;
                sync_tree_mode(supports_tree_verify &&
                               !(constraint != nullptr && constraint->is_active()));
                prop = drafter.advance(verified, nullptr, taps_dev, round_pos + 1,
                                       sampler.params.temperature, next_draft_seed(),
                                       stream_.get());
                if (on_tokens && !on_tokens(verified)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                continue;
            }

            const int m = k_draft + 1;
            batch_tokens[0] = anchor;
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    state_->host_draft_tokens_pinned[i];
            }

            set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                       round_pos);
            const draft::Proposal clipped =
                draft::bind_verify_proposal(prop, state_->dev_tokens + 1, k_draft, have_host_suffix);

            if (use_fast_greedy) {
                (void)run_decode_impl(m, true, true, HeadMode::pruned_argmax, 0);
                kernels::head::verify_accept_greedy(state_->dev_argmax, m, clipped,
                                                    state_->dev_accept, stream_.get());
            } else if (use_fast_topk) {
                (void)run_decode_impl(m, true, true, HeadMode::pruned_topk, sampler.params.top_k);
                kernels::head::verify_accept_topk(state_->dev_topk_ids, state_->dev_topk_vals, m,
                                                  sampler.params.top_k, clipped, sampler.params,
                                                  rng, state_->dev_accept, stream_.get());
            } else {
                const float* logits = run_decode_impl(m, true, true);
                logits = modifier.apply(logits, state_->dev_logits, state_->dev_tokens + 1, m,
                                        model_.vocab_size, stream_.get());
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

            accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
            next_tok = state_->host_accept_pinned->next;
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
                if (constraint->is_active() && i + 1 < raw_round_len) {
                    round_len = i + 1;
                    break;
                }
            }
        }
        const int keep_round_acc = round_len - 1;
        if (round_len < raw_round_len && sampler.params.temperature > 0.0f &&
            (is_tree || is_wide)) {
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

        if (is_wide) {
            commit_wide_deferred(k_draft + 1, keep_acc + 1, round_pos);
        } else if (is_tree) {
            if (keep_acc < accepted) {
                *state_->host_commit_count_pinned = keep_acc + 1;
                CUDA_CHECK(cudaMemcpyAsync(&state_->dev_tree_commit->count,
                                           state_->host_commit_count_pinned, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_.get()));
            }
            if (!pre_terminal && state_->aux_stream) {
                if (need_dflash_taps && state_->dev_taps != nullptr && keep_acc + 1 > 1) {
                    kernels_q4::compact_rows_u16(state_->dev_taps, num_taps_ * model_.hidden,
                                                 state_->dev_tree_commit, stream_.get());
                }
                state_->fork_event.record(stream_.get());
                state_->fork_event.wait(state_->aux_stream.get());
                commit_decode_tree(keep_acc + 1, round_pos, need_dflash_taps,
                                   state_->aux_stream.get(), true);
                state_->join_event.record(state_->aux_stream.get());
                tree_commit_pending = true;
            } else {
                commit_decode_tree(keep_acc + 1, round_pos, need_dflash_taps);
            }
        } else {
            commit_decode_deferred(keep_acc + 1, nullptr, nullptr, round_pos);
        }
        for (int i = 0; i <= keep_acc; ++i) {
            state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
        }
        pos = round_pos + keep_acc + 1;
        state_->cur_pos = pos;

        if (pre_terminal) {
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, round_taps_ptr, round_pos + 1, stream_.get());
            bool hit_cancel = pre_cancel;
            if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
                hit_cancel = true;
            }
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
            break;
        }

        if (constraint != nullptr && constrain_round) {
            for (int i = 0; i < round_len; ++i) {
                constraint->accept(committed[static_cast<std::size_t>(i)]);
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
            nullptr, round_taps_ptr, round_pos + 1, sampler.params.temperature, next_draft_seed(),
            stream_.get());

        if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }

    return stats;
}

}  // namespace seppia::models::qwen4
