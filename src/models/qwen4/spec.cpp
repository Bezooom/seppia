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
        (void)run_decode_impl(1, true, false, models::HeadPath::pruned_argmax, 0);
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
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    shift_slot_ple_prev(0, tok);
    state_->cur_pos = position + 1;
    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = state_->cur_pos;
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
    const models::HeadPath wide_head =
        use_greedy_wide_head ? models::HeadPath::pruned_argmax : models::HeadPath::dense_logits;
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
            } else if (use_pruned_topk) {
                constexpr int k_strip_rows = kernels::head::pruned::k_max_batch_rows;
                for (int off = 0; off < m; off += k_strip_rows) {
                    const int slice_m = std::min(k_strip_rows, m - off);
                    nn::Ctx lm_ctx = nn::Ctx::over(
                        state_->decode_scratch.data(), state_->decode_scratch.capacity_bytes(),
                        stream_.get());
                    const nn::Tensor<const __nv_bfloat16> h_slice{
                        wp.final_h.data + static_cast<std::size_t>(off) * model_.hidden, slice_m,
                        model_.hidden};
                    kernels::head::SamplerRng slice_rng{rng.seed,
                                                        rng_start + static_cast<uint64_t>(off)};
                    const bool need_wide_ws = slice_m > kernels::head::pruned::k_max_rows;
                    const std::size_t wide_ws_bytes =
                        need_wide_ws
                            ? kernels::head::pruned::workspace_bytes(slice_m, model_.vocab_size)
                            : 0u;
                    const bool can_wide_slice =
                        !need_wide_ws ||
                        (wide_ws_bytes +
                             static_cast<std::size_t>(slice_m) *
                                 static_cast<std::size_t>(sampler.params.top_k) * 8u +
                             1024u <=
                         state_->decode_scratch.capacity_bytes());
                    if (can_wide_slice) {
                        auto ids_t = lm_ctx.alloc<int32_t>(slice_m, sampler.params.top_k);
                        auto vals_t = lm_ctx.alloc<float>(slice_m, sampler.params.top_k);
                        auto wide_ws_buf = need_wide_ws ? lm_ctx.alloc_ws(wide_ws_bytes)
                                                        : nn::Workspace{};
                        const kernels::head::pruned::Workspace pws =
                            need_wide_ws
                                ? kernels::head::pruned::Workspace{wide_ws_buf.data,
                                                                   wide_ws_buf.bytes}
                                : state_->pruned_unembed.ws;
                        kernels::head::pruned::topk(h_slice.data, slice_m, sampler.params.top_k,
                                                    state_->pruned_unembed.weights,
                                                    state_->pruned_unembed.index, ids_t.data,
                                                    vals_t.data, pws, stream_.get(), nullptr,
                                                    false);
                        kernels::head::sample_topk(ids_t.data, vals_t.data, slice_m,
                                                   sampler.params.top_k, sampler.params, slice_rng,
                                                   state_->dev_argmax + off, stream_.get());
                    } else {
                        for (int sub = 0; sub < slice_m; sub += k_max_decode_m) {
                            const int sub_m = std::min(k_max_decode_m, slice_m - sub);
                            kernels::head::SamplerRng sub_rng{
                                rng.seed, rng_start + static_cast<uint64_t>(off + sub)};
                            kernels::head::pruned::topk(
                                h_slice.data + static_cast<std::size_t>(sub) * model_.hidden, sub_m,
                                sampler.params.top_k, state_->pruned_unembed.weights,
                                state_->pruned_unembed.index, state_->dev_topk_ids,
                                state_->dev_topk_vals, state_->pruned_unembed.ws, stream_.get(),
                                nullptr, false);
                            kernels::head::sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                                       sub_m, sampler.params.top_k, sampler.params,
                                                       sub_rng, state_->dev_argmax + off + sub,
                                                       stream_.get());
                        }
                    }
                }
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
                    auto sc = lm_ctx.scope();
                    auto ws = lm_ctx.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
                        slice_m, weights_->lm_head.cols, model_.vocab_size, sampler.params.top_k));
                    kernels::dense::s8tc_q6k_topk(h_slice.data, slice_m, weights_->lm_head,
                                                  model_.vocab_size, sampler.params.top_k,
                                                  state_->dev_topk_ids, state_->dev_topk_vals,
                                                  ws.data, ws.bytes, cfg_.facts,
                                                  cfg_.profile.precision.paths, stream_.get());
                    kernels::head::sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                               slice_m, sampler.params.top_k, sampler.params,
                                               slice_rng, state_->dev_argmax + off, stream_.get());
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

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    SEPPIA_CHECK(sampling.forced.empty() && state_->spec_deferred_ready,
                 "qwen4::run_spec_decode: requires unforced sampling and spec_deferred_ready");

    struct DraftPromptSyncGuard {
        Qwen4Runtime* rt;
        ~DraftPromptSyncGuard() noexcept { rt->sync_pending_draft_prompt(); }
    } draft_prompt_guard{this};

    sync_pending_draft_prompt();
    flush_pending_gdn_commits(stream_.get());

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
    int32_t anchor =
        sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                          first_logits_dev, modifier, constraint)
            .token;
    if (constraint != nullptr) {
        constraint->accept(anchor);
        constraint->commit();
    }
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

    const bool tree_kv_ok = state_->kv_fmt == kv::Format::fp8 ||
                            state_->kv_fmt == kv::Format::bf16 || kv::is_sealed(state_->kv_fmt);
    const bool tree_ple_ok = !state_->has_ple || weights_->ple_uva_dev_ptr != nullptr;
    const bool tree_head_ok = supports_fast_greedy || supports_fast_topk;
    const bool supports_tree_verify = drafter.supports_tree_mode() && !weights_->embed_on_host &&
                                      tree_ple_ok && tree_kv_ok && !modifier.is_active() &&
                                      tree_head_ok;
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
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> batch_tokens{};
    std::array<int32_t, draft::k_suffix_wide_max_tokens + 1> committed{};
    bool tree_commit_pending = false;
    auto flush_pending_tree_commit = [&]() noexcept {
        if (!tree_commit_pending) return;
        state_->join_event.wait(stream_.get());
        tree_commit_pending = false;
    };
    struct MegaCommitFlushGuard {
        State* st;
        Stream main_s;
        bool* pending;
        ~MegaCommitFlushGuard() noexcept {
            if (*pending) {
                st->join_event.wait(main_s);
                *pending = false;
            }
        }
    } mega_commit_guard{state_.get(), stream_.get(), &tree_commit_pending};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        if (hook != nullptr && hook->before_round &&
            !hook->before_round(pos, draft::k_suffix_wide_max_tokens + 1)) {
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
            ensure_kv_capacity(round_pos + k_max_decode_m);
            if (tree_spec_dev != bound_tree_spec_dev_) {
                graphs_.clear(stream_.get());
                solo_mega_graphs_.clear(stream_.get());
                bound_tree_spec_dev_ = tree_spec_dev;
            }
            const bool ple_uva = state_->has_ple && weights_->ple_uva_dev_ptr != nullptr;
            const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
            const int idx_ratio =
                model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
            const int top_blocks = idx_budget / idx_ratio;
            const bool sparse_qsa =
                top_blocks > 0 && ((round_pos + k_max_decode_m) / idx_ratio) > top_blocks;
            const models::HeadPath head_mode =
                use_fast_greedy ? models::HeadPath::pruned_argmax : models::HeadPath::pruned_topk;
            const int pruned_top_k = use_fast_greedy ? 0 : sampler.params.top_k;
            const bool d2h_in_graph = state_->io_pinned.is_pinned();

            kernels_q4::SoloStepArgs& step_args = *state_->host_solo_step_args_pinned;
            step_args = kernels_q4::SoloStepArgs{};
            step_args.verify_pos[0] = static_cast<int64_t>(round_pos);
            step_args.verify_pos[1] = static_cast<int64_t>(round_pos) + state_->rope_pos_delta;
            step_args.commit_pos0 = static_cast<int64_t>(round_pos);
            step_args.rng_seed = rng.seed;
            step_args.rng_counter = rng.counter;
            step_args.temperature = sampler.params.temperature;
            step_args.top_p = sampler.params.top_p;
            step_args.min_p = sampler.params.min_p;
            step_args.softcap = sampler.params.softcap;
            if (ple_uva) {
                const int n_prev = std::min(
                    k_max_ple_ngram - 1, std::max(0, weights_->ple_table.params().ngram_size - 1));
                step_args.ple_prev_count = n_prev;
                for (int i = 0; i < n_prev; ++i) {
                    step_args.ple_prev[i] = state_->host_slot_ple_prev[0][static_cast<std::size_t>(i)];
                }
            }
            state_->cur_pos = round_pos;
            CUDA_CHECK(cudaMemcpyAsync(state_->dev_solo_step_args, state_->host_solo_step_args_pinned,
                                       sizeof(kernels_q4::SoloStepArgs), cudaMemcpyHostToDevice,
                                       stream_.get()));

            const SoloMegaGraphKey mega_key{
                .prev_acc = 0,
                .sparse_qsa = sparse_qsa,
                .head_mode = head_mode,
                .pruned_top_k = pruned_top_k,
                .paged = slot0_block_table() != nullptr,
                .moe_cache_active = weights_->moe_cache_live_slots > 0,
                .drafter_tier = prop.max_tokens,
                .use_uva_ple = ple_uva,
                .need_dflash_taps = need_dflash_taps && state_->dev_taps != nullptr,
                .d2h_in_graph = d2h_in_graph,
                .stochastic = !use_fast_greedy,
            };

            auto emit_solo_mega = [&]() {
                Stream s = stream_.get();
                kernels_q4::apply_solo_step_args(state_->dev_solo_step_args, state_->dev_pos,
                                                 ple_uva ? state_->dev_ple_prev : nullptr,
                                                 ple_uva ? (k_max_ple_ngram - 1) : 0, s);
                nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                          state_->decode_scratch.capacity_bytes(), s);
                emit_decode_full(c, k_max_decode_m, true, sparse_qsa, head_mode, pruned_top_k,
                                 tree_spec_dev);
                if (use_fast_greedy) {
                    kernels::head::verify_accept_tree_greedy(
                        state_->dev_argmax, tree_spec_dev, &state_->dev_solo_step_out->accept,
                        state_->dev_tree_commit, state_->dev_solo_step_out->emitted, s);
                } else {
                    kernels_q4::verify_accept_tree_topk_dev(
                        state_->dev_topk_ids, state_->dev_topk_vals, pruned_top_k, tree_spec_dev,
                        state_->dev_solo_step_args, &state_->dev_solo_step_out->accept,
                        state_->dev_tree_commit, state_->dev_solo_step_out->emitted, s);
                }
                if (mega_key.need_dflash_taps) {
                    kernels_q4::compact_rows_u16(state_->dev_taps, num_taps_ * model_.hidden,
                                                 state_->dev_tree_commit, s);
                }
                if (d2h_in_graph) {
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_solo_step_out_pinned,
                                               state_->dev_solo_step_out,
                                               sizeof(kernels_q4::SoloStepOut),
                                               cudaMemcpyDeviceToHost, s));
                }
            };

            if (graphs_enabled_) {
                const auto replay =
                    model::capture_or_replay(solo_mega_graphs_, mega_key, stream_.get(),
                                             emit_solo_mega);
                if (replay.status == model::GraphReplay::fallback) emit_solo_mega();
                model::record_graph_result(perf::state().spec_graph, replay);
            } else {
                perf::state().spec_graph.hit(false, "disabled by config", false);
                emit_solo_mega();
            }
            if (!d2h_in_graph) {
                CUDA_CHECK(cudaMemcpyAsync(state_->host_solo_step_out_pinned,
                                           state_->dev_solo_step_out,
                                           sizeof(kernels_q4::SoloStepOut), cudaMemcpyDeviceToHost,
                                           stream_.get()));
            }
            cuda::sync_download(stream_.get());

            accepted = std::clamp(state_->host_solo_step_out_pinned->accept.accepted, 0,
                                  k_max_decode_m - 1);
            next_tok = state_->host_solo_step_out_pinned->accept.next;
            if (!use_fast_greedy) {
                rng.counter += static_cast<uint64_t>(accepted + 1);
            }
            batch_tokens[0] = anchor;
            for (int i = 0; i < accepted; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    state_->host_solo_step_out_pinned->emitted[i];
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
                    const std::array<int32_t, 1> tok_arr{anchor};
                    set_inputs(tok_arr, round_pos);
                    if (use_fast_greedy) {
                        (void)run_decode_impl(1, true, false, models::HeadPath::pruned_argmax, 0);
                    } else {
                        (void)run_decode_impl(1, true, false, models::HeadPath::pruned_topk,
                                              sampler.params.top_k);
                        kernels::head::sample_topk(state_->dev_topk_ids, state_->dev_topk_vals, 1,
                                                   sampler.params.top_k, sampler.params, rng,
                                                   state_->dev_argmax, stream_.get());
                    }
                    shift_slot_ple_prev(0, tok_arr);
                    state_->cur_pos = round_pos + 1;
                    if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = state_->cur_pos;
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
                if (hook != nullptr && hook->after_round && !hook->after_round(pos, verified)) {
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
                (void)run_decode_impl(m, true, true, models::HeadPath::pruned_argmax, 0);
                kernels::head::verify_accept_greedy(state_->dev_argmax, m, clipped,
                                                    state_->dev_accept, stream_.get());
            } else if (use_fast_topk) {
                (void)run_decode_impl(m, true, true, models::HeadPath::pruned_topk,
                                      sampler.params.top_k);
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
                constraint->commit();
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
            const SoloCommitGraphKey commit_key{
                .paged = slot0_block_table() != nullptr,
                .has_ple = state_->has_ple && state_->ple_conv_in_stash != nullptr,
                .need_dflash_taps = need_dflash_taps && state_->dev_taps != nullptr,
                .compact_taps = false,
                .has_qsa = state_->num_full > 0,
            };
            auto emit_solo_commit = [&](Stream cs) {
                commit_decode_deferred(0, state_->dev_tree_commit, cs);
                if (state_->num_full > 0) {
                    kernels::attn::GqaCompactKv ckv{};
                    ckv.format = state_->kv_fmt;
                    ckv.pos0 = 0;
                    ckv.pos_dev = &state_->dev_solo_step_args->commit_pos0;
                    ckv.layers = state_->num_full;
                    for (int f = 0; f < state_->num_full; ++f) {
                        ckv.k_cache[f] = state_->kv_k[f];
                        ckv.v_cache[f] = state_->kv_v[f];
                        ckv.k_sink[f] = state_->kv_k_sink[f];
                        ckv.v_sink[f] = state_->kv_v_sink[f];
                        ckv.k_win[f] = state_->kv_k_win[f];
                        ckv.v_win[f] = state_->kv_v_win[f];
                    }
                    ckv.block_table = slot0_block_table();
                    ckv.max_pages = state_->max_pages_per_slot;
                    ckv.shape = kernels::attn::GqaShape{
                        .q_heads = model_.q_heads,
                        .kv_heads = model_.kv_heads,
                        .head_dim = model_.head_dim,
                    };
                    kernels::attn::gqa_compact_kv(ckv, state_->dev_tree_commit, cs);

                    const int idx_kv_heads =
                        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
                    const int idx_hd =
                        model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
                    const int idx_ratio = model_.indexer_compress_ratio > 0
                                              ? model_.indexer_compress_ratio
                                              : k_idx_compress;
                    const int rotary_dim = model_.effective_rotary_dim();
                    const int full_iv =
                        model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
                    if (state_->dev_qsa_k_idx_ptrs != nullptr) {
                        kernels_q4::compact_batch_rows_u16(state_->dev_qsa_k_idx_ptrs,
                                                           state_->num_full, idx_kv_heads * idx_hd,
                                                           state_->dev_tree_commit, cs);
                    }
                    kernels::attn::QsaIndexAppendBatch batch{};
                    batch.layers = state_->num_full;
                    batch.norm_eps = model_.rms_norm_eps;
                    batch.rotary_dim = rotary_dim;
                    batch.rope_theta = model_.rope_theta;
                    batch.head_dim = idx_hd;
                    batch.compress_ratio = idx_ratio;
                    batch.tokens = k_max_decode_m;
                    batch.pos0 = 0;
                    batch.pos_dev = &state_->dev_solo_step_args->commit_pos0;
                    batch.tokens_dev = &state_->dev_tree_commit->count;
                    batch.block_table = slot0_block_table();
                    batch.max_pages = state_->max_pages_per_slot;
                    for (int il = 0; il < model_.num_layers; ++il) {
                        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
                        if (!lw.full_attn) continue;
                        const int f = full_attn_index(il, full_iv);
                        batch.k_raw[f] = state_->qsa_k_idx_stash[static_cast<std::size_t>(f)];
                        batch.k_norm_weight[f] = lw.qsa.idx_k_norm;
                        batch.k_raw_tail[f] = state_->qsa_k_tail[f];
                        batch.k_pool_fp8[f] = state_->qsa_k_pool[f];
                    }
                    kernels::attn::qsa_index_append_batch(batch, cs);
                }
            };
            if (!pre_terminal && state_->aux_stream) {
                Stream aux_s = state_->aux_stream.get();
                state_->fork_event.record(stream_.get());
                state_->fork_event.wait(aux_s);
                if (graphs_enabled_) {
                    const auto crep = model::capture_or_replay(
                        solo_commit_graphs_, commit_key, aux_s, [&] { emit_solo_commit(aux_s); });
                    if (crep.status == model::GraphReplay::fallback) emit_solo_commit(aux_s);
                } else {
                    emit_solo_commit(aux_s);
                }
                state_->join_event.record(aux_s);
                tree_commit_pending = true;
            } else {
                emit_solo_commit(stream_.get());
            }
        } else {
            commit_decode_deferred(keep_acc + 1, nullptr, nullptr, round_pos);
        }
        shift_slot_ple_prev(
            0, std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(keep_acc + 1)));
        pos = round_pos + keep_acc + 1;
        state_->cur_pos = pos;
        if (!state_->host_slot_pos.empty()) state_->host_slot_pos[0] = pos;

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
            nullptr, round_taps_ptr, round_pos + 1, sampler.params.temperature, next_draft_seed(),
            stream_.get());

        if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }

    return stats;
}

}  // namespace seppia::models::qwen4
