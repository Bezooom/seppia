#include "models/nemochonk/internal.h"
#include "models/nemochonk/mtp.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/spec_helpers.h"
#include "models/common/spec_policy.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

BitmaskBuf bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

int32_t sample_one_from_logits(State& st, int vocab_size, Stream stream,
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
    return *st.host_out_token_pinned;
}

}  // namespace

std::unique_ptr<draft::Drafter> NemochonkRuntime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (kind == draft::Kind::dspark || kind == draft::Kind::dflash2) {
        throw std::invalid_argument(
            "nemochonk: --drafter " + std::string(draft::name_of(kind)) +
            " is unsupported (use mtp, suffix, hybrid, or none)");
    }
    const bool has_mtp_src =
        weights_->has_embedded_mtp ||
        (settings.weights_path.has_value() && !settings.weights_path->empty());
    if (kind == draft::Kind::mtp) {
        SEPPIA_CHECK(has_mtp_src,
                     "nemochonk: --drafter mtp requires embedded MTP weights or --drafter-path");
        return std::make_unique<MtpDrafter>(*this, settings, max_ctx_tokens);
    }
    if (kind == draft::Kind::hybrid) {
        if (!has_mtp_src) return nullptr;
        return std::make_unique<MtpHybridDrafter>(*this, settings, max_ctx_tokens);
    }
    return nullptr;
}

void NemochonkRuntime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    mtp_drafter_ = nullptr;
    if (auto* mtp = dynamic_cast<MtpDrafter*>(drafter)) {
        mtp_drafter_ = mtp;
    } else if (auto* hyb = dynamic_cast<MtpHybridDrafter*>(drafter)) {
        mtp_drafter_ = &hyb->mtp();
    }
    if (state_ != nullptr) {
        state_->prefill_chunk_cap = 0;
        measure_and_alloc_decode_scratch();
    }
}

SpecStats NemochonkRuntime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    Stream s = stream_.get();
    State& st = *state_;
    const int vocab = model_.vocab_size;

    const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                       st.head_counters, st.head_counter_bytes};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    nn::Sampler sampler{to_sampling_params(sampling)};
    LogitModifier modifier;
    modifier.begin(st.penalty_buf, sampling, prompt_ids, s);
    TokenConstraint* constraint = sampling.constraint.get();

    const int32_t first_tok =
        sample_one_from_logits(st, vocab, s, sampler, rng, hws, first_logits_dev, modifier,
                               constraint);
    validate_sampled_token(first_tok, vocab);
    if (constraint != nullptr) {
        (void)constraint->try_accept(first_tok);
    }
    modifier.commit(std::span<const int32_t>(&first_tok, 1), s);
    stats.generated_tokens = 1;

    if (!on_tokens(std::span<const int32_t>(&first_tok, 1))) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }
    if (is_stop_token(first_tok, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }

    int pos = start_pos;
    int32_t anchor = first_tok;
    std::array<int32_t, k_max_decode_m> batch_toks{};
    std::array<int32_t, k_max_decode_m> draft_host{};
    int32_t host_count_tmp = 0;
    draft::SpecPolicy* const spec_policy = hook != nullptr ? hook->spec_policy : nullptr;
    auto clock_now = [&]() {
        return (hook != nullptr && hook->clock) ? hook->clock() : std::chrono::steady_clock::now();
    };
    bool drafter_in_sync = true;

    while (stats.generated_tokens < max_new_tokens && pos < st.max_ctx) {
        if (cancel.is_requested()) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        const int rem_ctx = st.max_ctx - pos;
        const int max_verify = std::min({k_max_decode_m, rem_gen, rem_ctx});
        if (max_verify <= 0) break;

        if (hook != nullptr && hook->before_round && !hook->before_round(pos, max_verify)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }

        const bool policy_allows_spec =
            (spec_policy == nullptr) || spec_policy->should_speculate();
        int max_draft = policy_allows_spec ? std::min(max_verify - 1, drafter.max_tokens()) : 0;
        if (max_draft > 0 && spec_policy != nullptr) {
            const bool explicit_depth =
                (mtp_drafter_ != nullptr) && mtp_drafter_->max_tokens_explicit();
            max_draft = spec_policy->choose_draft_depth(max_draft, explicit_depth);
        }
        if (max_draft > 0 && mtp_drafter_ != nullptr) {
            const int target_depth =
                adaptive_mtp_depth(max_draft, pos, mtp_drafter_->max_tokens_explicit());
            mtp_drafter_->set_active_steps(target_depth);
            max_draft = std::min(max_draft, target_depth);
        }

        const uint64_t captures_before = step_graph_captures_;
        const auto round_t0 = clock_now();

        int k_draft = 0;
        draft::Proposal prop{};
        if (max_draft > 0) {
            prop = drafter.propose(anchor, pos, sampling.temperature, rng.seed + rng.counter, s);
            k_draft = download_draft_tokens(prop, max_draft, &host_count_tmp, draft_host.data(), s);
            if (constraint != nullptr && constraint->is_active() && k_draft > 0) {
                k_draft = clip_constrained_draft(
                    constraint,
                    std::span<const int32_t>(draft_host.data(), static_cast<std::size_t>(k_draft)));
            }
        }

        const int m = 1 + k_draft;
        batch_toks[0] = anchor;
        for (int i = 0; i < k_draft; ++i) {
            batch_toks[static_cast<std::size_t>(1 + i)] = draft_host[static_cast<std::size_t>(i)];
        }

        flush_pending_gdp_if_needed(s);
        ensure_mapped_ctx(pos + m, s);
        set_inputs(std::span<const int32_t>(batch_toks.data(), static_cast<std::size_t>(m)), pos);
        if (weights_->embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(st.decode_scratch.data(),
                                       st.decode_scratch.capacity_bytes(), s);
            nn::Embedding{weights_->embed, nullptr, &paths(), model_.rms_norm_eps}.forward_host(
                ec, std::span<const int32_t>(batch_toks.data(), static_cast<std::size_t>(m)),
                nn::Tensor<__nv_bfloat16>{st.dev_embed_stage, m, model_.hidden});
        }
        stage_step_in(s);

        const int32_t* const bt =
            (st.batch_pool_initialized && !st.host_slot_pages.empty() && !st.host_slot_pages[0].empty())
                ? st.dev_block_tables
                : nullptr;
        const bool sparse = (pos + m > model_.indexer_budget);
        const bool defer_gdp = (m > 1);
        const bool fast_greedy_verify =
            (sampling.temperature <= 0.0f) && !modifier.is_active() &&
            (constraint == nullptr || !constraint->is_active()) && st.pruned_unembed.ready &&
            m <= kernels::head::pruned::k_max_rows;

        StepGraphKey key{};
        key.bucket_rows = static_cast<uint8_t>(m);
        key.bucket_slots = 1;
        key.head_kind = fast_greedy_verify ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits;
        key.step_kind = m > 1 ? StepKind::wide_verify : StepKind::linear_decode;
        key.flags = (bt != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
                    (sparse ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0}) |
                    (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0}) |
                    (defer_gdp ? static_cast<uint16_t>(k_step_defer_gdp) : uint16_t{0});

        run_or_replay_step(key, [&](nn::Ctx& c) {
            emit_step_body(c, key, m, pos, st.step_in_dev->pos, st.step_in_dev->tokens,
                           weights_->embed_on_host ? st.dev_embed_stage : nullptr, nullptr, 1,
                           false, defer_gdp, bt, bt != nullptr ? st.max_pages_per_slot : 0,
                           st.dev_logits, st.dev_y_final, 0);
        });

        int accepted_drafts = 0;
        int32_t bonus_tok = 0;
        if (fast_greedy_verify) {
            if (k_draft == 0) {
                CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                bonus_tok = *st.host_out_token_pinned;
            } else {
                std::copy_n(draft_host.data(), k_draft, st.host_batch_tokens_pinned);
                CUDA_CHECK(cudaMemcpyAsync(st.dev_prop_tokens, st.host_batch_tokens_pinned,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
                draft::Proposal ver_prop{};
                ver_prop.tokens_dev = st.dev_prop_tokens;
                ver_prop.max_tokens = k_draft;
                ver_prop.host_count = k_draft;
                kernels::head::verify_accept_greedy(st.dev_argmax, m, ver_prop, st.dev_accept, s);
                CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                           sizeof(kernels::head::AcceptResult),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                accepted_drafts = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
                bonus_tok = st.host_accept_pinned->next;
            }
        } else if (k_draft == 0) {
            bonus_tok = sample_one_from_logits(st, vocab, s, sampler, rng, hws, st.dev_logits,
                                               modifier, constraint);
        } else {
            if (k_draft > 0) {
                std::copy_n(draft_host.data(), k_draft, st.host_batch_tokens_pinned);
                CUDA_CHECK(cudaMemcpyAsync(st.dev_prop_tokens, st.host_batch_tokens_pinned,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
            }
            const float* mod_logits = modifier.apply(st.dev_logits, st.dev_logits,
                                                     st.dev_prop_tokens, m, vocab, s);
            if (constraint != nullptr && constraint->is_active()) {
                apply_batch_bitmask(
                    bitmask_buf(st), const_cast<float*>(mod_logits), vocab, vocab,
                    std::span<const int32_t>(draft_host.data(), static_cast<std::size_t>(k_draft)),
                    constraint, s);
            }
            draft::Proposal ver_prop{};
            ver_prop.tokens_dev = st.dev_prop_tokens;
            ver_prop.max_tokens = k_draft;
            ver_prop.host_count = k_draft;
            const kernels::head::VerifyScratch vsc{st.verify_probs, st.verify_resid, nullptr,
                                                   nullptr};
            nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(),
                                      s);
            sampler.verify(c, {mod_logits, m, vocab}, ver_prop, rng, st.dev_accept, vocab, vsc,
                           hws);
            CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       s));
            cuda::sync_download(s);
            accepted_drafts = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
            bonus_tok = st.host_accept_pinned->next;
        }

        validate_sampled_token(bonus_tok, vocab);
        const int committed = accepted_drafts + 1;
        if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(committed);
            state_->pending_spill_settle_rows = 0;
            if (spec_policy != nullptr) {
                spec_policy->observe_spill_miss_rate(weights_->spill_moe->stats().miss_frac_ema);
            }
        }

        if (defer_gdp) {
            kernels::TreeCommit tc{};
            tc.count = static_cast<int8_t>(std::min(committed, kernels::k_max_tree_nodes));
            for (int j = 0; j < static_cast<int>(tc.count); ++j) {
                tc.path[j] = static_cast<int8_t>(j);
            }
            st.pending_gdp.solo_active = true;
            st.pending_gdp.solo_commit = tc;
            flush_pending_gdp_if_needed(s);
        }

        std::array<int32_t, k_max_decode_m> emitted{};
        for (int i = 0; i < accepted_drafts; ++i) {
            emitted[static_cast<std::size_t>(i)] = draft_host[static_cast<std::size_t>(i)];
        }
        emitted[static_cast<std::size_t>(accepted_drafts)] = bonus_tok;

        int kept = 0;
        bool hit_stop = false;
        for (int i = 0; i < committed; ++i) {
            const int32_t tok = emitted[static_cast<std::size_t>(i)];
            if (constraint != nullptr) (void)constraint->try_accept(tok);
            ++kept;
            if (is_stop_token(tok, stop_ids)) {
                hit_stop = true;
                break;
            }
            if (stats.generated_tokens + kept >= max_new_tokens) break;
        }

        const std::span<const int32_t> kept_span(emitted.data(), static_cast<std::size_t>(kept));
        modifier.commit(kept_span, s);

        const auto round_t1 = clock_now();
        const bool was_graph_capture = (step_graph_captures_ != captures_before);
        const double raw_round_ms =
            std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
        constexpr double k_min_gate_timing_ms = 0.05;
        const double round_ms =
            (!was_graph_capture && raw_round_ms >= k_min_gate_timing_ms) ? raw_round_ms : 0.0;

        if (spec_policy != nullptr) {
            if (k_draft > 0) {
                spec_policy->observe_spec_round(k_draft, accepted_drafts, round_ms);
            } else if (!(was_graph_capture && spec_policy->is_probing_plain())) {
                spec_policy->observe_plain_round(committed, round_ms);
            }
        }

        const bool next_wants_spec = (spec_policy == nullptr) || spec_policy->should_speculate();
        if (next_wants_spec) {
            const std::span<const int32_t> verified_span(batch_toks.data(),
                                                         static_cast<std::size_t>(committed));
            if (!drafter_in_sync && mtp_drafter_ != nullptr) {
                mtp_drafter_->sync_last_hidden(reinterpret_cast<const uint16_t*>(st.dev_y_final),
                                               pos, batch_toks[0], s);
            } else {
                drafter.finish_round(verified_span, nullptr,
                                     reinterpret_cast<const uint16_t*>(st.dev_y_final), pos, s);
            }
            drafter_in_sync = true;
        } else {
            drafter_in_sync = false;
        }
        stats.drafter_synced = drafter_in_sync && (kept == committed);

        pos += committed;
        st.cur_pos = pos;
        if (!st.host_slot_pos.empty()) st.host_slot_pos[0] = pos;
        anchor = emitted[static_cast<std::size_t>(kept - 1)];

        if (k_draft > 0) {
            ++stats.rounds;
            stats.accepted_tokens += accepted_drafts;
        }
        stats.generated_tokens += kept;

        if (!on_tokens(kept_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (hook != nullptr && hook->after_round && !hook->after_round(pos, kept_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (hit_stop) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (stats.generated_tokens >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= st.max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
    }

    return stats;
}

}  // namespace seppia::models::nemochonk
