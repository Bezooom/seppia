#include "engine/loop.h"

#include "core/math.h"
#include "engine/grammar_async.h"
#include "models/common/spec_helpers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace seppia::engine {
namespace {

bool is_stop_id(int32_t token_id, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t stop_id : stop_ids) {
        if (token_id == stop_id) return true;
    }
    return false;
}

double expected_accept_sum(const float* probs, int token_count) noexcept {
    if (probs == nullptr || token_count <= 0) return 0.0;
    double expected_tokens = 0.0;
    double joint_prob = 1.0;
    for (int i = 0; i < token_count; ++i) {
        joint_prob *= static_cast<double>(std::clamp(probs[i], 0.0f, 1.0f));
        expected_tokens += joint_prob;
    }
    return expected_tokens;
}

bool is_strong_suffix_cover(int suffix_count, int max_allowed_drafts,
                            const float* suffix_confs) noexcept {
    if (suffix_count <= 0 || max_allowed_drafts <= 0 || suffix_confs == nullptr) return false;
    const int strong_min_tokens = std::min(max_allowed_drafts, 4);
    return suffix_count >= strong_min_tokens && suffix_confs[0] >= 0.85f;
}

bool bitmask_allows_single_token(const GrammarBitmaskView& view, int word_count) noexcept {
    if (!view.has_mask || view.words == nullptr || word_count <= 0) return false;
    int bits = 0;
    for (int w = 0; w < word_count; ++w) {
        bits += std::popcount(view.words[w]);
        if (bits > 1) return false;
    }
    return bits == 1;
}

}  // namespace

void Loop::BatchDraftProposals::assign_slot(int decode_index, const int32_t* src_tokens,
                                            const float* src_confs, int token_count,
                                            bool from_neural, bool from_suffix) noexcept {
    const auto idx = static_cast<std::size_t>(decode_index);
    counts[idx] = token_count;
    has_neural[idx] = from_neural && (token_count > 0);
    has_suffix[idx] = from_suffix && (token_count > 0);
    if (token_count > 0) {
        const auto dst_offset = static_cast<std::size_t>(decode_index * stride_tokens);
        std::copy_n(src_tokens, token_count, tokens.data() + dst_offset);
        std::copy_n(src_confs, token_count, confidences.data() + dst_offset);
    }
}

GrammarAsyncWorker& Loop::ensure_grammar_worker() {
    const int bounded_slots = std::clamp(batch_spec_.max_slots, 1, k_grammar_async_max_slots);
    if (grammar_worker_ == nullptr || grammar_worker_->max_slots() < bounded_slots) {
        grammar_worker_ = std::make_unique<GrammarAsyncWorker>(bounded_slots);
    }
    return *grammar_worker_;
}

void Loop::discard_pending_batch_draft() noexcept {
    pending_batch_draft_ = {};
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_all();
}

void Loop::invalidate_pending_batch_draft_slot(int32_t slot_id) noexcept {
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(slot_id);
    if (!pending_batch_draft_.handle.pending || slot_id < 0) return;
    for (int idx = 0; idx < pending_batch_draft_.slot_count; ++idx) {
        if (pending_batch_draft_.slot_ids[static_cast<std::size_t>(idx)] == slot_id) {
            pending_batch_draft_.slot_ids[static_cast<std::size_t>(idx)] = -1;
        }
    }
}

void Loop::release_idle_slot0() noexcept {
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(0);
    if (!idle_slot0_.active) return;
    idle_slot0_ = {};
    try {
        kv_pool_.release_slot(0);
    } catch (...) {
    }
    reset_slot_and_drafter(0);
}

bool Loop::try_admit_idle_slot0(const std::shared_ptr<Request>& req,
                                std::vector<int32_t>& full_tokens) {
    if (!idle_slot0_.active) return false;
    if (!active_.empty() || cfg_.cache_isolation == tier::CacheIsolation::off) {
        release_idle_slot0();
        return false;
    }
    const uint64_t effective_tenant_ns =
        cfg_.cache_isolation == tier::CacheIsolation::tenant ? req->tenant_ns : 0ULL;
    const std::size_t cached_tokens = idle_slot0_.tokens.size();
    bool matches = (effective_tenant_ns == idle_slot0_.tenant_ns) &&
                   (full_tokens.size() > cached_tokens) &&
                   std::equal(idle_slot0_.tokens.begin(), idle_slot0_.tokens.end(),
                              full_tokens.begin());
    if (matches && (!idle_slot0_.image_digests.empty() || !req->image_digests.empty())) {
        std::size_t prefix_image_count = 0;
        for (const auto& image : req->image_digests) {
            if (image.start_token >= static_cast<int>(cached_tokens)) break;
            if (image.start_token + image.token_count > static_cast<int>(cached_tokens) ||
                prefix_image_count >= idle_slot0_.image_digests.size() ||
                !(idle_slot0_.image_digests[prefix_image_count++] == image)) {
                matches = false;
                break;
            }
        }
        if (prefix_image_count != idle_slot0_.image_digests.size()) matches = false;
    }
    if (!matches) {
        release_idle_slot0();
        return false;
    }

    const int start_pos_tokens = static_cast<int>(cached_tokens);
    const int page_tokens = kv_pool_.config().page_tokens;
    const bool drafter_synced = idle_slot0_.drafter_synced;
    idle_slot0_ = {};
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(0);

    kv_pool_.rebind_slot_request(0, req->id);
    sync_slot_pages(0);
    if (drafter_ != nullptr) {
        if (drafter_synced) drafter_->retain_slot_prefix(0, start_pos_tokens, runtime_.stream());
        else drafter_->reset_slot(0, runtime_.stream());
    }

    const std::vector<int32_t> penalty_history =
        plan::resume_penalties(req->prompt_ids, req->committed_gen, req->sampling.repeat_last_n);
    runtime_.set_slot_modifiers(0, req->sampling, penalty_history);

    auto active_req = std::make_unique<ActiveReq>();
    active_req->req = req;
    active_req->slot_id = 0;
    active_req->all_tokens = std::move(full_tokens);
    active_req->target_prefill_tokens = static_cast<int>(active_req->all_tokens.size());
    active_req->prefill_pos = start_pos_tokens;
    active_req->seq_tokens = start_pos_tokens;
    active_req->kv_synced_tokens = start_pos_tokens;
    active_req->highest_saved_split = (start_pos_tokens / page_tokens) * page_tokens;
    active_req->neural_synced_pos = drafter_synced ? start_pos_tokens : -1;
    active_req->suffix_synced_pos = start_pos_tokens;
    active_req->is_prefilling = true;

    if (!req->billing_frozen) {
        req->stats.reused_tokens = start_pos_tokens;
        req->stats.reuse = ReuseMode::extend;
        req->billing_frozen = true;
    }
    if (drafter_ != nullptr && !drafter_synced && start_pos_tokens > 0) {
        drafter_->observe_slot(
            0, 0,
            std::span<const int32_t>(active_req->all_tokens.data(),
                                     static_cast<std::size_t>(start_pos_tokens)),
            nullptr, runtime_.stream());
    }
    active_.push_back(std::move(active_req));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_relaxed);
    return true;
}

bool Loop::step_solo_spec(ActiveReq& active_req) {
    discard_pending_batch_draft();
    active_req.solo_spec_tried = true;
    const int page_tokens = kv_pool_.config().page_tokens;
    int budget_tokens =
        active_req.req->max_new_tokens - static_cast<int>(active_req.req->committed_gen.size());
    if (!active_req.req->forced_owned.empty()) {
        budget_tokens = std::min(budget_tokens,
                                 static_cast<int>(active_req.req->forced_owned.size()) -
                                     static_cast<int>(active_req.req->committed_gen.size()));
    }
    const int remaining_ctx_tokens = runtime_.max_ctx_tokens() - active_req.seq_tokens;
    if (budget_tokens > remaining_ctx_tokens) {
        active_req.hit_ctx_cap = true;
        budget_tokens = std::max(0, remaining_ctx_tokens);
    }
    if (budget_tokens <= 0) return false;

    constexpr int k_solo_page_chunk = 16;
    int current_pages = static_cast<int>(kv_pool_.slot_pages(active_req.slot_id).size());
    int last_sealed_pages = active_req.seq_tokens / page_tokens;
    const bool is_sealed_kv = kv::is_sealed(runtime_.kv_format());

    bool handoff_to_batch = false;
    bool callback_cancelled = false;
    bool hit_oom_ctx = false;
    models::SpecRoundHook hook{};
    hook.before_round = [&](int pos_tokens, int max_verify_tokens) -> bool {
        const int needed_pages =
            math::ceil_div(pos_tokens + std::max(1, max_verify_tokens), page_tokens);
        if (needed_pages > current_pages) {
            const int exact_extra_pages = needed_pages - current_pages;
            const int chunk_extra_pages = std::max(exact_extra_pages, k_solo_page_chunk);
            KvStepReserveRequest reserve_req{active_req.slot_id, chunk_extra_pages};
            std::vector<KvStepAllocation> allocs;
            if (!ensure_pages_for_step(std::span<const KvStepReserveRequest>(&reserve_req, 1),
                                       allocs)) {
                reserve_req.extra_pages = exact_extra_pages;
                allocs.clear();
                if (!ensure_pages_for_step(std::span<const KvStepReserveRequest>(&reserve_req, 1),
                                           allocs)) {
                    hit_oom_ctx = true;
                    return false;
                }
            }
            current_pages += static_cast<int>(allocs.size());
            sync_slot_pages(active_req.slot_id);
            if (!runtime_.supports_paged_solo_spec() &&
                !is_identity_pages(kv_pool_.slot_pages(active_req.slot_id))) {
                handoff_to_batch = true;
                return false;
            }
        }
        if (is_sealed_kv) ensure_sealkv_private_page(active_req);
        return true;
    };
    hook.after_round = [&](int new_pos_tokens, std::span<const int32_t> committed) -> bool {
        if (!committed.empty()) {
            active_req.seq_tokens = static_cast<int>(active_req.all_tokens.size());
            used_ctx_tokens_.store(new_pos_tokens, std::memory_order_relaxed);
            const int full_pages = std::max(0, active_req.seq_tokens - 1) / page_tokens;
            if (full_pages >= last_sealed_pages + k_solo_page_chunk) {
                seal_and_sync(active_req);
                last_sealed_pages = full_pages;
            }
        }
        if (waiting_count_.load(std::memory_order_acquire) > 0) {
            handoff_to_batch = true;
            return false;
        }
        return true;
    };

    auto on_tokens_chunk = [&](std::span<const int32_t> chunk) -> bool {
        if (!chunk.empty() && !active_req.req->saw_first_token) {
            const auto first_token_at = now();
            active_req.req->stats.ttft_s =
                std::chrono::duration<double>(first_token_at - active_req.req->submitted_at).count();
            active_req.req->stats.prefill_s = active_req.req->stats.ttft_s;
            active_req.req->decode_t0 = first_token_at;
            active_req.req->saw_first_token = true;
        }
        active_req.req->committed_gen.insert(active_req.req->committed_gen.end(), chunk.begin(),
                                             chunk.end());
        active_req.all_tokens.insert(active_req.all_tokens.end(), chunk.begin(), chunk.end());
        active_req.seq_tokens = static_cast<int>(active_req.all_tokens.size());
        active_req.req->rng_counter += chunk.size();
        const bool keep = active_req.req->on_tokens ? active_req.req->on_tokens(chunk) : true;
        if (!keep) callback_cancelled = true;
        return keep;
    };

    const models::SpecStats spec_stats = runtime_.run_spec_decode(
        active_req.first_logits_dev, active_req.seq_tokens, budget_tokens, active_req.req->sampling,
        active_req.req->stop_ids, *drafter_, on_tokens_chunk, active_req.req->cancel,
        active_req.req->prompt_ids, &hook);

    active_req.req->stats.spec_rounds += spec_stats.rounds;
    active_req.req->stats.spec_accepted_tokens += spec_stats.accepted_tokens;
    active_req.req->stats.generated_tokens = static_cast<int>(active_req.req->committed_gen.size());
    active_req.kv_synced_tokens = std::max(0, active_req.seq_tokens - 1);
    active_req.neural_synced_pos = spec_stats.drafter_synced ? active_req.seq_tokens : -1;

    const int final_pages = static_cast<int>(kv_pool_.slot_pages(active_req.slot_id).size());
    const int keep_pages = math::ceil_div(std::max(1, active_req.seq_tokens), page_tokens);
    if (keep_pages < final_pages) {
        kv_pool_.trim_tail_pages(active_req.slot_id, keep_pages);
        sync_slot_pages_trimmed(active_req.slot_id, final_pages);
    }

    if (handoff_to_batch && !callback_cancelled && !active_req.req->cancel.is_requested() &&
        static_cast<int>(active_req.req->committed_gen.size()) < active_req.req->max_new_tokens &&
        spec_stats.finish != FinishReason::stop) {
        seal_and_sync(active_req);
        return true;
    }

    const FinishReason reason =
        hit_oom_ctx
            ? FinishReason::ctx_limit
            : ((active_req.hit_ctx_cap && spec_stats.finish == FinishReason::length)
                   ? FinishReason::ctx_limit
                   : spec_stats.finish);
    finish_active(0, reason, reason != FinishReason::cancelled);
    return true;
}

bool Loop::commit_tokens_state_only(ActiveReq& active_req, std::span<const int32_t> tokens,
                                    std::span<const TokenLogprob> logprobs,
                                    std::vector<int32_t>& out_tokens,
                                    std::vector<TokenLogprob>& out_logprobs,
                                    FinishReason& out_reason) {
    out_tokens.clear();
    out_logprobs.clear();
    if (tokens.empty()) return true;
    out_tokens.reserve(tokens.size());
    bool keep_going = true;
    out_reason = FinishReason::length;

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (active_req.req->cancel.is_requested()) {
            out_reason = FinishReason::cancelled;
            keep_going = false;
            break;
        }
        const int32_t token_id = tokens[i];
        if (active_req.req->sampling.constraint != nullptr) {
            TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
            const int mark = constraint->checkpoint();
            if (constraint->try_accept(token_id)) {
                constraint->commit();
            } else {
                constraint->rollback_to(mark);
                if (i > 0) break;
            }
        }
        out_tokens.push_back(token_id);
        if (i < logprobs.size()) out_logprobs.push_back(logprobs[i]);
        active_req.req->committed_gen.push_back(token_id);
        active_req.all_tokens.push_back(token_id);
        ++active_req.seq_tokens;

        if (is_stop_id(token_id, active_req.req->stop_ids)) {
            out_reason = FinishReason::stop;
            keep_going = false;
            break;
        }
        if (static_cast<int>(active_req.req->committed_gen.size()) >=
                active_req.req->max_new_tokens ||
            (!active_req.req->forced_owned.empty() &&
             active_req.req->committed_gen.size() >= active_req.req->forced_owned.size())) {
            out_reason = active_req.hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
            keep_going = false;
            break;
        }
        if (active_req.seq_tokens >= runtime_.max_ctx_tokens()) {
            out_reason = FinishReason::ctx_limit;
            keep_going = false;
            break;
        }
    }

    if (!out_tokens.empty() && !active_req.req->saw_first_token) {
        const auto first_token_at = now();
        active_req.req->stats.ttft_s =
            std::chrono::duration<double>(first_token_at - active_req.req->submitted_at).count();
        active_req.req->stats.prefill_s = active_req.req->stats.ttft_s;
        active_req.req->decode_t0 = first_token_at;
        active_req.req->saw_first_token = true;
    }
    return keep_going;
}

bool Loop::commit_tokens(ActiveReq& active_req, std::span<const int32_t> tokens,
                         std::span<const TokenLogprob> logprobs, FinishReason& out_reason) {
    if (tokens.empty()) return true;
    std::vector<int32_t> valid_tokens;
    std::vector<TokenLogprob> valid_logprobs;
    bool keep_going = commit_tokens_state_only(active_req, tokens, logprobs, valid_tokens,
                                               valid_logprobs, out_reason);
    if (!valid_tokens.empty()) {
        if (!valid_logprobs.empty() && active_req.req->on_token_logprobs) {
            active_req.req->on_token_logprobs(valid_logprobs);
        }
        if (active_req.req->on_tokens && !active_req.req->on_tokens(valid_tokens)) {
            out_reason = FinishReason::cancelled;
            keep_going = false;
        }
    }
    if (keep_going) {
        const int bitmask_words = kernels::head::bitmask_words(runtime_.vocab_size());
        const int bitmask_stride_words = kernels::head::bitmask_stride_words(runtime_.vocab_size());
        if (active_req.req->sampling.constraint != nullptr &&
            active_req.req->sampling.constraint->is_active() && bitmask_words > 0) {
            ensure_grammar_worker().prefetch(active_req.slot_id, active_req.req->id,
                                             active_req.seq_tokens,
                                             active_req.req->sampling.constraint, bitmask_words,
                                             bitmask_stride_words);
        }
    } else if (grammar_worker_ != nullptr) {
        grammar_worker_->cancel_slot(active_req.slot_id);
    }
    return keep_going;
}

draft::ProposeSlot Loop::make_propose_slot(const ActiveReq& active_req,
                                           int max_draft_tokens) noexcept {
    return draft::ProposeSlot{
        .slot_id = active_req.slot_id,
        .anchor_token_id = active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back(),
        .token_pos = active_req.seq_tokens - 1,
        .max_draft_tokens = max_draft_tokens,
        .temperature = active_req.req->sampling.temperature,
        .top_k = active_req.req->sampling.top_k.value_or(0),
        .top_p = active_req.req->sampling.top_p,
        .min_p = active_req.req->sampling.min_p,
        .softcap = 0.0f,
        .rng_seed = active_req.req->resolved_seed,
        .rng_counter = active_req.req->rng_counter,
        .has_gumbel_coupling = (active_req.req->sampling.temperature > 0.0f),
    };
}

int Loop::max_slot_draft_tokens(const ActiveReq& active_req, int active_decode_count,
                                int max_verify_rows, int drafter_max_tokens) const noexcept {
    if (max_verify_rows <= active_decode_count || active_req.req->sampling.logprobs) return 0;
    int remaining_gen_tokens =
        active_req.req->max_new_tokens - static_cast<int>(active_req.req->committed_gen.size());
    if (!active_req.req->forced_owned.empty()) {
        remaining_gen_tokens = std::min(
            remaining_gen_tokens, static_cast<int>(active_req.req->forced_owned.size()) -
                                      static_cast<int>(active_req.req->committed_gen.size()));
    }
    const int remaining_ctx_tokens = runtime_.max_ctx_tokens() - active_req.seq_tokens;
    const int cap_tokens = std::min({drafter_max_tokens, remaining_gen_tokens - 1,
                                     remaining_ctx_tokens - 1,
                                     max_verify_rows - active_decode_count});
    return std::max(0, cap_tokens);
}

int Loop::reap_pending_batch_draft(std::span<const std::size_t> decode_indices,
                                   std::span<const bool> neural_eligible,
                                   std::span<const int> max_allowed_drafts, bool allow_spec,
                                   BatchDraftProposals& proposals) {
    if (!pending_batch_draft_.handle.pending) return 0;
    const PendingBatchDraft pending = pending_batch_draft_;
    pending_batch_draft_ = {};
    if (drafter_ == nullptr || pending.slot_count <= 0 || pending.slot_stride_tokens <= 0) return 0;

    std::vector<int32_t> pending_tokens(
        static_cast<std::size_t>(pending.slot_count * pending.slot_stride_tokens), 0);
    std::vector<float> pending_confs(
        static_cast<std::size_t>(pending.slot_count * pending.slot_stride_tokens), 0.0f);
    std::vector<int32_t> pending_counts(static_cast<std::size_t>(pending.slot_count), 0);
    drafter_->propose_slots_end(pending.handle, pending_tokens, pending_confs, pending_counts,
                                pending.slot_stride_tokens, runtime_.stream());
    if (!allow_spec) return 0;

    int matched_slots = 0;
    const int active_decode_count = static_cast<int>(decode_indices.size());
    for (int pending_index = 0; pending_index < pending.slot_count; ++pending_index) {
        const auto pidx = static_cast<std::size_t>(pending_index);
        const int32_t slot_id = pending.slot_ids[pidx];
        if (slot_id < 0) continue;
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (!neural_eligible[didx]) continue;
            const ActiveReq& active_req = *active_[decode_indices[didx]];
            const int32_t anchor_token =
                active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back();
            if (active_req.slot_id != slot_id || anchor_token != pending.anchor_tokens[pidx] ||
                active_req.seq_tokens != pending.seq_tokens[pidx]) {
                continue;
            }
            const int draft_count = std::clamp(
                pending_counts[pidx], 0,
                std::min({max_allowed_drafts[didx], pending.slot_stride_tokens,
                          proposals.stride_tokens}));
            const auto src_offset = static_cast<std::size_t>(pending_index * pending.slot_stride_tokens);
            proposals.assign_slot(decode_index, pending_tokens.data() + src_offset,
                                  pending_confs.data() + src_offset, draft_count, true, false);
            ++matched_slots;
            break;
        }
    }
    return matched_slots;
}

void Loop::collect_batch_proposals(std::span<const std::size_t> decode_indices,
                                   std::span<const bool> neural_eligible,
                                   std::span<const bool> suffix_eligible,
                                   std::span<const int> max_allowed_drafts, bool fetch_neural,
                                   bool fetch_suffix, int verify_row_cap,
                                   BatchDraftProposals& proposals) {
    const int active_decode_count = static_cast<int>(decode_indices.size());
    const int stride_tokens = proposals.stride_tokens;

    std::array<bool, models::k_max_active_slots> suffix_strong_cover{};
    std::vector<int32_t> suffix_tokens;
    std::vector<float> suffix_confs;
    std::vector<int32_t> suffix_counts;
    std::vector<int> suffix_decode_indices;
    if (fetch_suffix) {
        std::vector<draft::ProposeSlot> suffix_slots;
        suffix_slots.reserve(static_cast<std::size_t>(active_decode_count));
        suffix_decode_indices.reserve(static_cast<std::size_t>(active_decode_count));
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (!suffix_eligible[didx]) continue;
            suffix_slots.push_back(
                make_propose_slot(*active_[decode_indices[didx]], max_allowed_drafts[didx]));
            suffix_decode_indices.push_back(decode_index);
        }
        if (!suffix_slots.empty()) {
            suffix_tokens.assign(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0);
            suffix_confs.assign(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0.0f);
            suffix_counts.assign(suffix_slots.size(), 0);
            drafter_->propose_slots(draft::Source::suffix, suffix_slots, suffix_tokens,
                                    suffix_confs, suffix_counts, stride_tokens, runtime_.stream());
            for (std::size_t i = 0; i < suffix_slots.size(); ++i) {
                const int decode_index = suffix_decode_indices[i];
                const auto didx = static_cast<std::size_t>(decode_index);
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int suffix_draft_count =
                    std::clamp(suffix_counts[i], 0, suffix_slots[i].max_draft_tokens);
                TokenConstraint* const constraint =
                    active_[decode_indices[didx]]->req->sampling.constraint.get();
                if (constraint != nullptr && suffix_draft_count > 0) {
                    suffix_draft_count = models::clip_constrained_draft(
                        constraint, std::span<const int32_t>(suffix_tokens.data() + src_offset,
                                                             static_cast<std::size_t>(
                                                                 suffix_draft_count)));
                }
                suffix_counts[i] = suffix_draft_count;
                if (suffix_draft_count <= 0) continue;
                const float* suffix_conf_ptr = suffix_confs.data() + src_offset;
                if (is_strong_suffix_cover(suffix_draft_count, max_allowed_drafts[didx],
                                           suffix_conf_ptr)) {
                    suffix_strong_cover[didx] = true;
                }
                if (proposals.has_neural[didx]) {
                    const bool adopt_suffix =
                        expected_accept_sum(suffix_conf_ptr, suffix_draft_count) >
                        expected_accept_sum(
                            proposals.confidences.data() +
                                static_cast<std::size_t>(decode_index * stride_tokens),
                            proposals.counts[didx]) +
                            0.5;
                    if (adopt_suffix) {
                        proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset,
                                              suffix_conf_ptr, suffix_draft_count, false, true);
                    }
                } else if (suffix_strong_cover[didx] || !fetch_neural || !neural_eligible[didx]) {
                    proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset,
                                          suffix_conf_ptr, suffix_draft_count, false, true);
                }
            }
        }
    }

    if (fetch_neural) {
        std::vector<draft::ProposeSlot> neural_slots;
        std::vector<int> neural_decode_indices;
        neural_slots.reserve(static_cast<std::size_t>(active_decode_count));
        neural_decode_indices.reserve(static_cast<std::size_t>(active_decode_count));
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (!neural_eligible[didx] || proposals.has_neural[didx] || suffix_strong_cover[didx]) {
                continue;
            }
            neural_slots.push_back(
                make_propose_slot(*active_[decode_indices[didx]], max_allowed_drafts[didx]));
            neural_decode_indices.push_back(decode_index);
        }
        if (!neural_slots.empty()) {
            std::vector<int32_t> neural_tokens(
                neural_slots.size() * static_cast<std::size_t>(stride_tokens), 0);
            std::vector<float> neural_confs(
                neural_slots.size() * static_cast<std::size_t>(stride_tokens), 0.0f);
            std::vector<int32_t> neural_counts(neural_slots.size(), 0);
            const draft::BatchProposeHandle handle = drafter_->propose_slots_begin(
                draft::Source::neural, neural_slots, verify_row_cap, runtime_.stream());
            if (handle.pending) {
                drafter_->propose_slots_end(handle, neural_tokens, neural_confs, neural_counts,
                                            stride_tokens, runtime_.stream());
            } else {
                drafter_->propose_slots(draft::Source::neural, neural_slots, neural_tokens,
                                        neural_confs, neural_counts, stride_tokens,
                                        runtime_.stream());
            }
            for (std::size_t i = 0; i < neural_slots.size(); ++i) {
                const int decode_index = neural_decode_indices[i];
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int draft_count =
                    std::clamp(neural_counts[i], 0, neural_slots[i].max_draft_tokens);
                TokenConstraint* const constraint =
                    active_[decode_indices[static_cast<std::size_t>(decode_index)]]
                        ->req->sampling.constraint.get();
                if (constraint != nullptr && draft_count > 0) {
                    draft_count = models::clip_constrained_draft(
                        constraint, std::span<const int32_t>(neural_tokens.data() + src_offset,
                                                             static_cast<std::size_t>(draft_count)));
                }
                proposals.assign_slot(decode_index, neural_tokens.data() + src_offset,
                                      neural_confs.data() + src_offset, draft_count, true, false);
            }
        }
    }

    if (!suffix_decode_indices.empty()) {
        for (std::size_t i = 0; i < suffix_decode_indices.size(); ++i) {
            const int decode_index = suffix_decode_indices[i];
            const auto didx = static_cast<std::size_t>(decode_index);
            const int suffix_draft_count = suffix_counts[i];
            if (suffix_draft_count <= 0 || proposals.has_suffix[didx]) continue;
            const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
            const float* suffix_conf_ptr = suffix_confs.data() + src_offset;
            const bool adopt_suffix =
                !proposals.has_neural[didx] ||
                (expected_accept_sum(suffix_conf_ptr, suffix_draft_count) >
                 expected_accept_sum(
                     proposals.confidences.data() +
                         static_cast<std::size_t>(decode_index * stride_tokens),
                     proposals.counts[didx]) +
                     0.5);
            if (adopt_suffix) {
                proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset,
                                      suffix_conf_ptr, suffix_draft_count, false, true);
            }
        }
    }
}

void Loop::commit_batch_results(std::span<const std::size_t> decode_indices,
                                std::span<const models::SlotInput> slot_inputs,
                                const models::BatchResult& batch_result, bool used_spec,
                                bool record_taps, int max_neural_slots, int max_suffix_slots,
                                int max_verify_rows, int drafter_max_tokens, int stride_tokens) {
    struct PendingSlotEmit {
        std::size_t active_index = 0;
        int32_t slot_id = -1;
        std::vector<int32_t> tokens;
        std::vector<TokenLogprob> logprobs;
        FinishReason reason = FinishReason::length;
        bool keep_going = true;
        bool grammar_rejected = false;
        std::exception_ptr error;
    };

    const int page_tokens = kv_pool_.config().page_tokens;
    const int bitmask_words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int bitmask_stride_words = kernels::head::bitmask_stride_words(runtime_.vocab_size());
    const int active_decode_count = static_cast<int>(decode_indices.size());
    std::vector<PendingSlotEmit> emits(static_cast<std::size_t>(active_decode_count));
    std::vector<draft::ObserveSlot> observed_slots;
    std::vector<std::size_t> surviving_active_indices;
    observed_slots.reserve(static_cast<std::size_t>(active_decode_count));
    surviving_active_indices.reserve(static_cast<std::size_t>(active_decode_count));

    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const std::size_t active_index = decode_indices[didx];
        ActiveReq& active_req = *active_[active_index];
        PendingSlotEmit& emit = emits[didx];
        emit.active_index = active_index;
        emit.slot_id = active_req.slot_id;

        const models::SlotError slot_error =
            didx < batch_result.slot_errors.size() ? batch_result.slot_errors[didx]
                                                   : models::SlotError::none;
        if (slot_error == models::SlotError::invalid_logits) {
            emit.keep_going = false;
            emit.error = std::make_exception_ptr(std::runtime_error("invalid_logits"));
            emit.reason = FinishReason::stop;
            continue;
        }
        const int row_offset = slot_inputs[didx].offset_rows;
        const int raw_accepted_tokens =
            didx < batch_result.slot_accepted_tokens.size()
                ? batch_result.slot_accepted_tokens[didx]
                : 1;
        const int accepted_tokens =
            std::clamp(raw_accepted_tokens, 0, 1 + slot_inputs[didx].draft_tokens);

        const int start_pos_tokens = active_req.seq_tokens;
        std::span<const int32_t> token_slice{};
        if (accepted_tokens > 0 &&
            static_cast<std::size_t>(row_offset + accepted_tokens) <=
                batch_result.sampled_tokens.size()) {
            token_slice = batch_result.sampled_tokens.subspan(
                static_cast<std::size_t>(row_offset), static_cast<std::size_t>(accepted_tokens));
        }
        std::span<const TokenLogprob> logprob_slice{};
        if (active_req.req->sampling.logprobs && didx < batch_result.logprobs.size()) {
            logprob_slice = batch_result.logprobs.subspan(didx, 1);
        }

        try {
            emit.keep_going = commit_tokens_state_only(active_req, token_slice, logprob_slice,
                                                       emit.tokens, emit.logprobs, emit.reason);
        } catch (...) {
            emit.keep_going = false;
            emit.error = std::current_exception();
            emit.reason = FinishReason::stop;
            continue;
        }
        const int committed_tokens = active_req.seq_tokens - start_pos_tokens;
        emit.grammar_rejected =
            emit.keep_going && (committed_tokens < static_cast<int>(token_slice.size()));
        if (used_spec && slot_inputs[didx].draft_tokens > 0) {
            ++active_req.req->stats.spec_rounds;
            const int effective_accepted =
                emit.grammar_rejected ? committed_tokens : accepted_tokens;
            active_req.req->stats.spec_accepted_tokens += std::max(0, effective_accepted - 1);
        }
        active_req.req->rng_counter += static_cast<uint64_t>(committed_tokens);
        active_req.kv_synced_tokens =
            (!emit.grammar_rejected && committed_tokens == accepted_tokens)
                ? std::max(0, active_req.seq_tokens - 1)
                : -1;

        const int after_pages = static_cast<int>(kv_pool_.slot_pages(active_req.slot_id).size());
        const int keep_pages = math::ceil_div(std::max(1, active_req.seq_tokens), page_tokens);
        if (keep_pages < after_pages) {
            kv_pool_.trim_tail_pages(active_req.slot_id, keep_pages);
            sync_slot_pages_trimmed(active_req.slot_id, after_pages);
        }
        if (emit.grammar_rejected) {
            active_req.neural_synced_pos = -1;
            continue;
        }
        if (drafter_ != nullptr && committed_tokens > 0 &&
            (emit.keep_going || committed_tokens == accepted_tokens)) {
            observed_slots.push_back(draft::ObserveSlot{
                active_req.slot_id, start_pos_tokens, row_offset, committed_tokens});
            active_req.suffix_synced_pos = active_req.seq_tokens;
            if (record_taps) active_req.neural_synced_pos = active_req.seq_tokens;
        }
        if (emit.keep_going) {
            seal_and_sync(active_req);
            surviving_active_indices.push_back(active_index);
        }
    }

    if (drafter_ != nullptr && !observed_slots.empty()) {
        drafter_->observe_slots(observed_slots, batch_result.sampled_tokens,
                                batch_result.verified_taps_bf16_dev,
                                batch_result.tap_row_stride_elems, runtime_.stream());
    }

    launch_next_batch_draft(surviving_active_indices, max_neural_slots, max_suffix_slots,
                            max_verify_rows, drafter_max_tokens, stride_tokens);

    if (bitmask_words > 0) {
        for (std::size_t active_index : surviving_active_indices) {
            ActiveReq& active_req = *active_[active_index];
            if (active_req.req->sampling.constraint != nullptr &&
                active_req.req->sampling.constraint->is_active()) {
                ensure_grammar_worker().prefetch(active_req.slot_id, active_req.req->id,
                                                 active_req.seq_tokens,
                                                 active_req.req->sampling.constraint, bitmask_words,
                                                 bitmask_stride_words);
            }
        }
    }

    std::vector<std::tuple<std::size_t, std::exception_ptr, FinishReason>> removals;
    std::vector<ActiveReq*> resync_targets;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        PendingSlotEmit& emit = emits[static_cast<std::size_t>(decode_index)];
        ActiveReq& active_req = *active_[emit.active_index];
        if (!emit.error && !emit.tokens.empty()) {
            try {
                if (!emit.logprobs.empty() && active_req.req->on_token_logprobs) {
                    active_req.req->on_token_logprobs(emit.logprobs);
                }
                if (active_req.req->on_tokens && !active_req.req->on_tokens(emit.tokens)) {
                    emit.reason = FinishReason::cancelled;
                    emit.keep_going = false;
                }
            } catch (...) {
                emit.error = std::current_exception();
                emit.reason = FinishReason::stop;
                emit.keep_going = false;
            }
        }
        if (!emit.keep_going) {
            invalidate_pending_batch_draft_slot(emit.slot_id);
            removals.emplace_back(emit.active_index, emit.error, emit.reason);
        } else if (emit.grammar_rejected) {
            resync_targets.push_back(&active_req);
        }
    }

    std::sort(removals.begin(), removals.end(),
              [](const auto& lhs, const auto& rhs) { return std::get<0>(lhs) > std::get<0>(rhs); });
    for (const auto& [active_index, err_ptr, reason] : removals) {
        if (active_index >= active_.size()) continue;
        if (err_ptr) fail_active(active_index, err_ptr);
        else finish_active(active_index, reason, reason != FinishReason::cancelled);
    }

    for (ActiveReq* target : resync_targets) {
        const int32_t old_slot_id = target->slot_id;
        invalidate_pending_batch_draft_slot(old_slot_id);
        kv_pool_.release_slot(old_slot_id);
        reset_slot_and_drafter(old_slot_id);

        const std::shared_ptr<Request>& req = target->req;
        const KvMatchResult match =
            kv_pool_.match_prefix(target->all_tokens, req->image_digests, req->tenant_ns);
        const bool use_l1_match =
            !match.page_ids.empty() && match.reused_tokens > 0 &&
            match.reused_tokens < static_cast<int>(target->all_tokens.size());
        const KvMatchResult admit_match = use_l1_match ? match : KvMatchResult{};
        const int32_t new_slot_id =
            kv_pool_.admit_slot(req->id, admit_match, 1, req->tenant_ns, old_slot_id);
        if (new_slot_id < 0) {
            req->is_resumed = true;
            {
                std::lock_guard lock(mu_);
                waiting_.push_front(req);
                waiting_count_.store(static_cast<int>(waiting_.size()), std::memory_order_release);
            }
            for (std::size_t idx = 0; idx < active_.size(); ++idx) {
                if (active_[idx].get() == target) {
                    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
                    active_request_count_.store(static_cast<int>(active_.size()),
                                                std::memory_order_relaxed);
                    break;
                }
            }
            continue;
        }

        if (new_slot_id != old_slot_id) invalidate_pending_batch_draft_slot(new_slot_id);
        const int start_pos_tokens = use_l1_match ? match.reused_tokens : 0;
        if (use_l1_match && match.checkpoint_slot >= 0) {
            runtime_.copy_slot(models::SlotRef{new_slot_id, models::SlotKind::active},
                               models::SlotRef{match.checkpoint_slot, models::SlotKind::checkpoint});
        } else if (start_pos_tokens == 0) {
            runtime_.reset_slot(new_slot_id);
        }
        sync_slot_pages(new_slot_id);
        if (drafter_ != nullptr) {
            drafter_->reset_slot(new_slot_id, runtime_.stream());
            if (start_pos_tokens > 0) {
                drafter_->observe_slot(
                    new_slot_id, 0,
                    std::span<const int32_t>(target->all_tokens.data(),
                                             static_cast<std::size_t>(start_pos_tokens)),
                    nullptr, runtime_.stream());
            }
        }
        const std::vector<int32_t> penalty_history =
            plan::resume_penalties(req->prompt_ids, req->committed_gen, req->sampling.repeat_last_n);
        runtime_.set_slot_modifiers(new_slot_id, req->sampling, penalty_history);

        target->slot_id = new_slot_id;
        target->target_prefill_tokens = static_cast<int>(target->all_tokens.size());
        target->prefill_pos = start_pos_tokens;
        target->seq_tokens = start_pos_tokens;
        target->kv_synced_tokens = start_pos_tokens;
        target->neural_synced_pos = -1;
        target->suffix_synced_pos = start_pos_tokens;
        target->is_prefilling = true;
        target->first_logits_dev = nullptr;
    }
}

void Loop::launch_next_batch_draft(std::span<const std::size_t> surviving_active_indices,
                                   int max_neural_slots, int max_suffix_slots, int max_verify_rows,
                                   int drafter_max_tokens, int stride_tokens) {
    if (!cfg_.use_multi_slot_spec || drafter_ == nullptr || drafter_max_tokens <= 0 ||
        max_neural_slots <= 0 || surviving_active_indices.empty()) {
        return;
    }
    const int surviving_decode_count = static_cast<int>(surviving_active_indices.size());
    const int eff_verify_cap = draft::effective_verify_row_cap(
        surviving_decode_count, max_verify_rows, batch_spec_.has_offloaded_experts);
    if (eff_verify_cap <= surviving_decode_count) return;

    std::array<bool, models::k_max_active_slots> suffix_strong_cover{};
    if (max_suffix_slots > 0) {
        std::vector<draft::ProposeSlot> suffix_slots;
        std::vector<int> suffix_positions;
        suffix_slots.reserve(static_cast<std::size_t>(surviving_decode_count));
        suffix_positions.reserve(static_cast<std::size_t>(surviving_decode_count));
        for (int pos = 0; pos < surviving_decode_count; ++pos) {
            const ActiveReq& active_req = *active_[surviving_active_indices[static_cast<std::size_t>(pos)]];
            if (active_req.slot_id < 0 || active_req.slot_id >= max_suffix_slots) continue;
            const int cap_tokens = max_slot_draft_tokens(
                active_req, surviving_decode_count, eff_verify_cap, drafter_max_tokens);
            if (cap_tokens <= 0) continue;
            suffix_slots.push_back(make_propose_slot(active_req, cap_tokens));
            suffix_positions.push_back(pos);
        }
        if (!suffix_slots.empty()) {
            std::vector<int32_t> suffix_tokens(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0);
            std::vector<float> suffix_confs(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0.0f);
            std::vector<int32_t> suffix_counts(suffix_slots.size(), 0);
            drafter_->propose_slots(draft::Source::suffix, suffix_slots, suffix_tokens,
                                    suffix_confs, suffix_counts, stride_tokens, runtime_.stream());
            for (std::size_t i = 0; i < suffix_slots.size(); ++i) {
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int count = std::clamp(suffix_counts[i], 0, suffix_slots[i].max_draft_tokens);
                TokenConstraint* const constraint =
                    active_[surviving_active_indices[static_cast<std::size_t>(suffix_positions[i])]]
                        ->req->sampling.constraint.get();
                if (constraint != nullptr && count > 0) {
                    count = models::clip_constrained_draft(
                        constraint, std::span<const int32_t>(suffix_tokens.data() + src_offset,
                                                             static_cast<std::size_t>(count)));
                }
                const float* conf_ptr = suffix_confs.data() + src_offset;
                if (is_strong_suffix_cover(count, suffix_slots[i].max_draft_tokens, conf_ptr)) {
                    suffix_strong_cover[static_cast<std::size_t>(suffix_positions[i])] = true;
                }
            }
        }
    }

    std::vector<draft::ProposeSlot> next_slots;
    next_slots.reserve(static_cast<std::size_t>(surviving_decode_count));
    PendingBatchDraft next_pending{};
    next_pending.slot_stride_tokens = stride_tokens;
    for (int pos = 0; pos < surviving_decode_count; ++pos) {
        if (suffix_strong_cover[static_cast<std::size_t>(pos)]) continue;
        const ActiveReq& active_req = *active_[surviving_active_indices[static_cast<std::size_t>(pos)]];
        if (active_req.slot_id < 0 || active_req.slot_id >= max_neural_slots ||
            active_req.neural_synced_pos != active_req.seq_tokens) {
            continue;
        }
        const int cap_tokens = max_slot_draft_tokens(
            active_req, surviving_decode_count, eff_verify_cap, drafter_max_tokens);
        if (cap_tokens <= 0) continue;
        next_slots.push_back(make_propose_slot(active_req, cap_tokens));
        const auto pending_index = static_cast<std::size_t>(next_pending.slot_count++);
        next_pending.slot_ids[pending_index] = active_req.slot_id;
        next_pending.anchor_tokens[pending_index] =
            active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back();
        next_pending.seq_tokens[pending_index] = active_req.seq_tokens;
    }
    if (!next_slots.empty()) {
        next_pending.handle = drafter_->propose_slots_begin(
            draft::Source::neural, next_slots, eff_verify_cap, runtime_.stream());
        if (next_pending.handle.pending) pending_batch_draft_ = next_pending;
    }
}

void Loop::step_batched_decode() {
    std::vector<std::size_t> decode_indices;
    decode_indices.reserve(active_.size());
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (!active_[i]->is_prefilling) decode_indices.push_back(i);
    }
    if (decode_indices.empty()) {
        discard_pending_batch_draft();
        return;
    }

    const int active_decode_count = static_cast<int>(decode_indices.size());
    const int bucket_slots = models::pick_slot_bucket(active_decode_count, batch_spec_.max_slots);
    const int page_tokens = kv_pool_.config().page_tokens;
    const draft::SlotCaps slot_caps = drafter_ ? drafter_->slot_caps() : draft::SlotCaps{};
    const int drafter_max_tokens = drafter_ ? drafter_->max_tokens() : 0;
    const int max_verify_rows = models::floor_verify_bucket_rows(batch_spec_.max_spec_verify_rows);
    const int eff_verify_cap = draft::effective_verify_row_cap(
        active_decode_count, max_verify_rows, batch_spec_.has_offloaded_experts);
    const int max_neural_slots =
        std::min(batch_spec_.max_neural_spec_slots, slot_caps.max_neural_slots);
    const int max_suffix_slots =
        std::min(batch_spec_.max_suffix_spec_slots, slot_caps.max_suffix_slots);
    const bool allow_spec = cfg_.use_multi_slot_spec && drafter_ != nullptr &&
                            drafter_max_tokens > 0 && eff_verify_cap > active_decode_count;

    std::array<int, models::k_max_active_slots> max_allowed_drafts{};
    std::array<bool, models::k_max_active_slots> neural_eligible{};
    std::array<bool, models::k_max_active_slots> suffix_eligible{};
    bool any_neural_eligible = false;
    bool any_suffix_eligible = false;
    bool wants_reanchor = false;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const ActiveReq& active_req = *active_[decode_indices[didx]];
        const int cap_tokens =
            allow_spec ? max_slot_draft_tokens(active_req, active_decode_count, max_verify_rows,
                                               drafter_max_tokens)
                       : 0;
        max_allowed_drafts[didx] = cap_tokens;
        if (cap_tokens > 0 && active_req.slot_id >= 0 && active_req.slot_id < max_neural_slots) {
            if (active_req.neural_synced_pos == active_req.seq_tokens) {
                neural_eligible[didx] = true;
                any_neural_eligible = true;
            } else {
                wants_reanchor = true;
            }
        }
        if (cap_tokens > 0 && active_req.slot_id >= 0 && active_req.slot_id < max_suffix_slots) {
            suffix_eligible[didx] = true;
            any_suffix_eligible = true;
        }
    }

    const int stride_tokens = std::max(1, drafter_max_tokens);
    BatchDraftProposals proposals{};
    proposals.stride_tokens = stride_tokens;
    if (allow_spec) {
        proposals.tokens.assign(static_cast<std::size_t>(active_decode_count * stride_tokens), 0);
        proposals.confidences.assign(static_cast<std::size_t>(active_decode_count * stride_tokens),
                                     0.0f);
    }

    const int bitmask_words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int bitmask_stride_words = kernels::head::bitmask_stride_words(runtime_.vocab_size());

    std::array<GrammarBitmaskView, models::k_max_active_slots> acquired_bitmasks{};
    std::vector<std::tuple<std::size_t, int32_t, std::exception_ptr>> acquire_errors;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const std::size_t active_index = decode_indices[didx];
        const ActiveReq& active_req = *active_[active_index];
        TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
        if (constraint == nullptr) continue;
        if (constraint->is_active() && bitmask_words > 0) {
            try {
                acquired_bitmasks[didx] = ensure_grammar_worker().acquire(
                    active_req.slot_id, active_req.req->id, active_req.seq_tokens, constraint,
                    bitmask_words, bitmask_stride_words);
            } catch (...) {
                acquire_errors.emplace_back(active_index, active_req.slot_id,
                                            std::current_exception());
            }
        } else if (grammar_worker_ != nullptr) {
            grammar_worker_->cancel_slot(active_req.slot_id);
        }
    }
    if (!acquire_errors.empty()) {
        std::sort(acquire_errors.begin(), acquire_errors.end(),
                  [](const auto& lhs, const auto& rhs) {
                      return std::get<0>(lhs) > std::get<0>(rhs);
                  });
        for (const auto& [active_index, slot_id, err_ptr] : acquire_errors) {
            invalidate_pending_batch_draft_slot(slot_id);
            if (active_index < active_.size()) fail_active(active_index, err_ptr);
        }
        return;
    }

    any_neural_eligible = false;
    any_suffix_eligible = false;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        if (bitmask_allows_single_token(acquired_bitmasks[didx], bitmask_words)) {
            max_allowed_drafts[didx] = 0;
            neural_eligible[didx] = false;
            suffix_eligible[didx] = false;
        }
        any_neural_eligible = any_neural_eligible || neural_eligible[didx];
        any_suffix_eligible = any_suffix_eligible || suffix_eligible[didx];
    }

    const int matched_pending = reap_pending_batch_draft(
        decode_indices, neural_eligible, max_allowed_drafts, allow_spec, proposals);

    if (allow_spec) {
        (void)matched_pending;
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (proposals.counts[didx] <= 0) continue;
            TokenConstraint* const constraint =
                active_[decode_indices[didx]]->req->sampling.constraint.get();
            if (constraint == nullptr) continue;
            const std::size_t slot_offset = static_cast<std::size_t>(decode_index * stride_tokens);
            const int clipped_tokens = models::clip_constrained_draft(
                constraint, std::span<const int32_t>(proposals.tokens.data() + slot_offset,
                                                     static_cast<std::size_t>(proposals.counts[didx])));
            proposals.counts[didx] = clipped_tokens;
            if (clipped_tokens == 0) {
                proposals.has_neural[didx] = false;
                proposals.has_suffix[didx] = false;
            }
        }
        collect_batch_proposals(decode_indices, neural_eligible, suffix_eligible,
                                max_allowed_drafts, any_neural_eligible, any_suffix_eligible,
                                eff_verify_cap, proposals);
    }

    std::array<draft::SlotDraftCandidate, models::k_max_active_slots> candidates{};
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const ActiveReq& active_req = *active_[decode_indices[didx]];
        const int draft_count = proposals.counts[didx];
        candidates[didx] = draft::SlotDraftCandidate{
            .slot_id = active_req.slot_id,
            .max_allowed_drafts = max_allowed_drafts[didx],
            .proposed_count = draft_count,
            .has_neural = proposals.has_neural[didx],
            .has_suffix = proposals.has_suffix[didx],
            .step_probs = (allow_spec && draft_count > 0)
                              ? (proposals.confidences.data() +
                                 static_cast<std::size_t>(decode_index * stride_tokens))
                              : nullptr,
        };
    }

    const draft::BatchWindowPlan window_plan =
        allow_spec ? draft::plan_batch_window(
                         std::span<const draft::SlotDraftCandidate>(
                             candidates.data(), static_cast<std::size_t>(active_decode_count)),
                         max_verify_rows, batch_spec_.has_offloaded_experts, 0.15f,
                         batch_spec_.max_slots)
                   : draft::BatchWindowPlan{.total_rows = active_decode_count};

    std::array<int32_t, models::k_max_active_slots> chosen_draft_counts{};
    std::vector<int32_t> draft_tokens_flat;
    if (window_plan.use_spec) {
        draft_tokens_flat.reserve(
            static_cast<std::size_t>(std::max(0, window_plan.total_rows - active_decode_count)));
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const int draft_count =
                std::clamp(window_plan.chosen_drafts[didx], 0, proposals.counts[didx]);
            chosen_draft_counts[didx] = draft_count;
            if (draft_count > 0) {
                const int32_t* slot_tokens =
                    proposals.tokens.data() + static_cast<std::size_t>(decode_index * stride_tokens);
                draft_tokens_flat.insert(draft_tokens_flat.end(), slot_tokens,
                                         slot_tokens + draft_count);
            }
        }
    }

    std::vector<KvStepReserveRequest> reserve_reqs;
    reserve_reqs.reserve(static_cast<std::size_t>(active_decode_count));
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const ActiveReq& active_req = *active_[decode_indices[didx]];
        const int current_pages = static_cast<int>(kv_pool_.slot_pages(active_req.slot_id).size());
        const int start_pos_tokens = std::max(0, active_req.seq_tokens - 1);
        const int needed_pages =
            math::ceil_div(start_pos_tokens + 1 + chosen_draft_counts[didx], page_tokens);
        reserve_reqs.push_back(
            KvStepReserveRequest{active_req.slot_id, std::max(0, needed_pages - current_pages)});
    }
    std::vector<KvStepAllocation> allocs;
    if (!ensure_pages_for_step(reserve_reqs, allocs)) {
        if (active_.size() == 1) finish_active(0, FinishReason::ctx_limit, true);
        else preempt_one_victim();
        return;
    }

    std::array<int, models::k_max_active_slots> new_pages_per_slot{};
    std::array<int32_t, models::k_max_active_slots> single_new_page_id{};
    std::array<int32_t, models::k_max_active_slots> single_new_logical_page{};
    single_new_page_id.fill(-1);
    single_new_logical_page.fill(-1);
    for (const KvStepAllocation& alloc : allocs) {
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (active_[decode_indices[didx]]->slot_id == alloc.slot_id) {
                ++new_pages_per_slot[didx];
                single_new_page_id[didx] = alloc.page_id;
                single_new_logical_page[didx] = alloc.logical_page_idx;
                break;
            }
        }
    }

    std::array<models::SlotInput, models::k_max_active_slots> slot_inputs{};
    std::array<models::SlotSampling, models::k_max_active_slots> slot_sampling{};
    const uint32_t* bitmasks_host_ptr = nullptr;
    bool any_bitmask = false;

    int row_cursor = 0;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        ActiveReq& active_req = *active_[decode_indices[didx]];
        ensure_sealkv_private_page(active_req);
        if (new_pages_per_slot[didx] >= 2) {
            sync_slot_pages(active_req.slot_id);
            single_new_page_id[didx] = -1;
            single_new_logical_page[didx] = -1;
        }
        const int draft_tokens = chosen_draft_counts[didx];
        slot_inputs[didx] = models::SlotInput{
            .slot_id = active_req.slot_id,
            .token_id = active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back(),
            .seq_tokens = std::max(0, active_req.seq_tokens - 1),
            .new_page_id = single_new_page_id[didx],
            .new_logical_page = single_new_logical_page[didx],
            .draft_tokens = draft_tokens,
            .offset_rows = row_cursor,
        };
        row_cursor += 1 + draft_tokens;

        models::SlotSampling sampling_cfg = build_slot_sampling(active_req, window_plan.use_spec);
        const GrammarBitmaskView& mask_view = acquired_bitmasks[didx];
        if (sampling_cfg.has_bitmask && mask_view.has_mask && mask_view.words != nullptr &&
            bitmask_words > 0) {
            if (active_decode_count == 1 && mask_view.stride_words == bitmask_stride_words) {
                bitmasks_host_ptr = mask_view.words;
                any_bitmask = true;
            } else {
                if (!any_bitmask) {
                    const std::size_t required_words =
                        static_cast<std::size_t>(active_decode_count) *
                        static_cast<std::size_t>(bitmask_stride_words);
                    if (packed_grammar_bitmasks_.size() < required_words) {
                        packed_grammar_bitmasks_.resize(required_words, 0xFFFFFFFFu);
                    }
                    std::fill_n(packed_grammar_bitmasks_.data(), required_words, 0xFFFFFFFFu);
                    bitmasks_host_ptr = packed_grammar_bitmasks_.data();
                    any_bitmask = true;
                }
                std::copy_n(mask_view.words, bitmask_words,
                            packed_grammar_bitmasks_.data() +
                                didx * static_cast<std::size_t>(bitmask_stride_words));
            }
        } else {
            sampling_cfg.has_bitmask = false;
        }
        slot_sampling[didx] = sampling_cfg;
    }

    const int verify_bucket_rows =
        window_plan.use_spec
            ? std::min(models::pick_verify_bucket_rows(std::max(row_cursor, bucket_slots)),
                       max_verify_rows)
            : 0;
    const bool record_taps = drafter_ != nullptr && drafter_->has_taps() &&
                             (any_neural_eligible || wants_reanchor);

    const models::BatchResult batch_result = runtime_.step_batch(models::BatchRequest{
        .bucket_slots = bucket_slots,
        .verify_bucket_rows = verify_bucket_rows,
        .active_slots = active_decode_count,
        .total_rows = row_cursor,
        .slots = std::span<const models::SlotInput>(slot_inputs.data(),
                                                    static_cast<std::size_t>(bucket_slots)),
        .sampling = std::span<const models::SlotSampling>(slot_sampling.data(),
                                                          static_cast<std::size_t>(bucket_slots)),
        .draft_token_ids = draft_tokens_flat,
        .bitmasks_host = any_bitmask ? bitmasks_host_ptr : nullptr,
        .bitmask_stride_words = any_bitmask ? bitmask_stride_words : 0,
        .record_taps = record_taps,
        .allow_graph = true,
    });

    commit_batch_results(decode_indices, slot_inputs, batch_result, window_plan.use_spec,
                         record_taps, max_neural_slots, max_suffix_slots, max_verify_rows,
                         drafter_max_tokens, stride_tokens);
}

}  // namespace seppia::engine
