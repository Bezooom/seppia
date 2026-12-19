#include "models/nemochonk/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/head_policy.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace seppia::models::nemochonk {
namespace {

constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;

StepHeadKind head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == models::HeadPath::pruned_argmax) return StepHeadKind::pruned_argmax;
    if (sk.head_path == models::HeadPath::pruned_topk) return StepHeadKind::pruned_topk;
    return StepHeadKind::dense_logits;
}

void record_slot_new_page(State& st, int slot_id, int logical_page, int phys_page) {
    if (slot_id < 0 || slot_id >= st.max_slots || logical_page < 0 ||
        logical_page >= st.max_pages_per_slot || phys_page < 0) {
        return;
    }
    auto& pages = st.host_slot_pages[static_cast<std::size_t>(slot_id)];
    if (static_cast<int>(pages.size()) <= logical_page) {
        pages.resize(static_cast<std::size_t>(logical_page + 1), 0);
    }
    pages[static_cast<std::size_t>(logical_page)] = phys_page;
}

}  // namespace

SlotSampleResult NemochonkRuntime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                      const uint32_t* bitmask_host,
                                                      int bitmask_stride_words) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::sample_slot_logits: init_batch_pool not called");
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "nemochonk::sample_slot_logits: invalid slot_id");
    const float* logits_dev =
        (slot_id > 0 && state_->dev_batch_logits != nullptr)
            ? (state_->dev_batch_logits +
               static_cast<int64_t>(slot_id) * static_cast<int64_t>(model_.vocab_size))
            : state_->dev_logits;
    return state_->batch_sampler.sample_single_logits(
        slot_id, logits_dev, model_.vocab_size, sampling, bitmask_host, bitmask_stride_words,
        stream_.get());
}

BatchResult NemochonkRuntime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::step_batch: init_batch_pool not called");
    Stream stream = stream_.get();
    flush_pending_gdp_if_needed(stream);

    if (req.active_slots <= 0) {
        return BatchResult{};
    }

    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const uint8_t bucket_rows = pick_step_row_bucket(req_rows);
    const int exec_rows = static_cast<int>(bucket_rows);
    const int capture_slots = std::min(
        exec_rows, models::pick_slot_bucket(std::max(1, req.active_slots), state_->max_slots));
    SEPPIA_CHECK(req.active_slots <= capture_slots && capture_slots >= 1 &&
                     exec_rows <= state_->batch_logits_rows,
                 "nemochonk::step_batch: bucket dimensions out of range");

    bool any_sparse = false;
    bool any_draft = false;
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0) continue;
        if (si.new_page_id >= 0 && si.new_logical_page >= 0) {
            record_slot_new_page(*state_, si.slot_id, si.new_logical_page, si.new_page_id);
        }
        const int next_len = si.seq_tokens + 1 + std::max(0, si.draft_tokens);
        if (next_len > model_.indexer_budget) any_sparse = true;
        if (si.draft_tokens > 0) any_draft = true;
    }

    BatchRequest effective_req = req;
    effective_req.bucket_slots = capture_slots;
    effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;
    effective_req.total_rows = exec_rows;

    const bool has_pruned =
        state_->pruned_unembed.ready && exec_rows <= kernels::head::pruned::k_max_batch_rows;
    const SamplerGraphKey sk =
        state_->batch_sampler.select_graph_key(effective_req, has_pruned, false);
    const StepHeadKind head_kind = head_kind_from_sampler(sk);

    std::array<SlotSampling, k_max_active_slots> softcapped_sampling{};
    BatchRequest stage_req = effective_req;
    const float softcap = weights_->arch.softmax_tanh_gating;
    if (head_kind == StepHeadKind::pruned_topk && softcap > 0.0f &&
        effective_req.active_slots > 0) {
        for (int b = 0; b < effective_req.active_slots; ++b) {
            SlotSampling ss = effective_req.sampling[static_cast<std::size_t>(b)];
            if (ss.params.softcap <= 0.0f) ss.params.softcap = softcap;
            softcapped_sampling[static_cast<std::size_t>(b)] = ss;
        }
        stage_req.sampling = std::span<const SlotSampling>(
            softcapped_sampling.data(), static_cast<std::size_t>(effective_req.active_slots));
    }

    state_->batch_sampler.stage_request(stage_req, stream);
    kernels::attn::patch_block_tables(state_->dev_block_tables, state_->max_pages_per_slot,
                                      state_->batch_sampler.slot_inputs_dev(), capture_slots,
                                      stream);

    int32_t* const host_toks = state_->host_batch_tokens_pinned;
    std::fill_n(host_toks, exec_rows, 0);
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
        if (si.slot_id < 0 || si.offset_rows < 0 || si.offset_rows >= exec_rows) continue;
        host_toks[si.offset_rows] = si.token_id;
        const int draft_base = si.offset_rows - slot_idx;
        if (!req.draft_token_ids.empty()) {
            for (int d = 0; d < si.draft_tokens; ++d) {
                const int r = si.offset_rows + 1 + d;
                if (r < exec_rows && draft_base + d >= 0 &&
                    draft_base + d < static_cast<int>(req.draft_token_ids.size())) {
                    host_toks[r] = req.draft_token_ids[static_cast<std::size_t>(draft_base + d)];
                }
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, host_toks,
                               static_cast<std::size_t>(exec_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
        emb.forward_host(c, std::span<const int32_t>(host_toks, static_cast<std::size_t>(exec_rows)),
                         nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, exec_rows, model_.hidden});
    }

    const bool defer_gdp = any_draft;
    StepGraphKey key{};
    key.bucket_rows = bucket_rows;
    key.bucket_slots = static_cast<uint8_t>(capture_slots);
    key.head_kind = head_kind;
    key.step_kind = StepKind::batch_decode;
    key.flags = static_cast<uint16_t>(k_step_paged_kv) |
                (any_sparse ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0}) |
                (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0}) |
                (sk.has_modifiers ? static_cast<uint16_t>(k_step_has_modifiers) : uint16_t{0}) |
                (sk.has_bitmask ? static_cast<uint16_t>(k_step_has_bitmask) : uint16_t{0}) |
                (defer_gdp ? static_cast<uint16_t>(k_step_defer_gdp) : uint16_t{0});

    const bool prev_graphs = graphs_enabled_;
    if (!req.allow_graph) {
        if (graphs_enabled_) {
            perf::state().note("batch_graph_bypass", "nemochonk: disabled by batch request");
        }
        graphs_enabled_ = false;
    }
    struct RestoreGraphs {
        bool& dst;
        bool val;
        ~RestoreGraphs() noexcept { dst = val; }
    } restore_graphs{graphs_enabled_, prev_graphs};

    std::optional<cuda::L2PersistSuspendGuard> l2_suspend;
    if (capture_slots > 1) {
        l2_suspend.emplace(stream);
    }

    const bool had_graph = step_graphs_.contains(key);
    run_or_replay_step(key, [&](nn::Ctx& c) {
        emit_step_body(c, key, exec_rows, 0, nullptr, state_->dev_batch_tokens,
                       weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                       state_->batch_sampler.slot_inputs_dev(), capture_slots, false, defer_gdp,
                       state_->dev_block_tables, state_->max_pages_per_slot,
                       state_->dev_batch_logits, state_->dev_y_final, 0);
    });
    const bool was_capture = graphs_enabled_ && !had_graph && step_graphs_.contains(key);

    if (head_kind == StepHeadKind::pruned_argmax) {
        state_->batch_sampler.emit_sample_argmax(state_->dev_argmax, effective_req, stream);
    } else if (head_kind == StepHeadKind::pruned_topk) {
        state_->batch_sampler.emit_sample_topk(state_->dev_topk_ids, state_->dev_topk_vals,
                                               k_graph_top_k, effective_req, stream);
    } else {
        state_->batch_sampler.emit_apply_and_sample(state_->dev_batch_logits, model_.vocab_size,
                                                    effective_req, stream, sk.has_modifiers);
    }

    if (kv::is_sealed(state_->kv_fmt) && state_->num_dsa > 0) {
        kernels::attn::GqaSealStepSlots seal{
            .format = state_->kv_fmt,
            .layers = state_->num_dsa,
            .slots_dev = state_->batch_sampler.slot_inputs_dev(),
            .slot_accepted_dev = state_->batch_sampler.slot_accepted_tokens_dev(),
            .bucket_slots = capture_slots,
            .block_tables = state_->dev_block_tables,
            .max_pages_per_slot = state_->max_pages_per_slot,
            .k_page_stride_bytes = state_->kv_k_page_stride,
            .v_page_stride_bytes = state_->kv_v_page_stride,
            .aux_page_stride_bytes = state_->kv_aux_page_stride,
            .win_slot_stride_bytes = state_->win_slot_stride,
            .shape = kernels::attn::GqaShape{model_.q_heads, model_.kv_heads, model_.head_dim},
        };
        std::copy_n(state_->kv_k, state_->num_dsa, seal.k_cache);
        std::copy_n(state_->kv_v, state_->num_dsa, seal.v_cache);
        std::copy_n(state_->kv_aux, state_->num_dsa, seal.aux_cache);
        std::copy_n(state_->kv_k_win, state_->num_dsa, seal.k_win_base);
        std::copy_n(state_->kv_v_win, state_->num_dsa, seal.v_win_base);
        kernels::attn::gqa_seal_step_slots(seal, stream);
    }

    const float* const logits_for_logprobs =
        (head_kind == StepHeadKind::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult res = state_->batch_sampler.download_and_commit(
        effective_req, stream, logits_for_logprobs, model_.vocab_size);
    if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
        int total_acc = 0;
        for (int i = 0; i < req.active_slots; ++i) {
            if (i < static_cast<int>(res.slot_accepted_tokens.size())) {
                total_acc += std::max<int>(0, res.slot_accepted_tokens[static_cast<std::size_t>(i)]);
            }
        }
        weights_->spill_moe->settle_accepted(
            total_acc > 0 ? total_acc : state_->pending_spill_settle_rows);
        state_->pending_spill_settle_rows = 0;
    }
    res.was_graph_capture = was_capture;
    if (req.record_taps && state_->dev_y_final != nullptr) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_y_final);
        res.tap_row_stride_elems = model_.hidden;
    }

    if (defer_gdp) {
        state_->pending_gdp.batch_active = true;
        state_->pending_gdp.batch_bucket_slots = capture_slots;
        for (int i = 0; i < capture_slots; ++i) {
            if (i < req.active_slots) {
                state_->pending_gdp.batch_slots[static_cast<std::size_t>(i)] =
                    req.slots[static_cast<std::size_t>(i)];
                const int32_t acc =
                    i < static_cast<int>(res.slot_accepted_tokens.size())
                        ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                        : 0;
                state_->pending_gdp.batch_accepted[static_cast<std::size_t>(i)] = acc;
                kernels::SlotTreeCommit lin{};
                lin.count = static_cast<int8_t>(std::clamp(acc, 0, kernels::k_max_tree_nodes));
                for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                    lin.path[j] = static_cast<int8_t>(j);
                }
                state_->pending_gdp.batch_commits[static_cast<std::size_t>(i)] = lin;
            } else {
                state_->pending_gdp.batch_slots[static_cast<std::size_t>(i)] = {};
                state_->pending_gdp.batch_accepted[static_cast<std::size_t>(i)] = 0;
                state_->pending_gdp.batch_commits[static_cast<std::size_t>(i)] = {};
            }
        }
    }

    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0 || si.slot_id >= state_->max_slots) continue;
        const int32_t acc =
            i < static_cast<int>(res.slot_accepted_tokens.size())
                ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                : 0;
        if (acc > 0) {
            state_->host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
            if (si.slot_id == 0) state_->cur_pos = si.seq_tokens + acc;
        }
    }
    return res;
}

}  // namespace seppia::models::nemochonk
