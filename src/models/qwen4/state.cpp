#include "models/qwen4/internal.h"
#include "models/qwen4/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "models/common/weight_helpers.h"
#include "models/qwen4/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

struct PageBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    std::size_t pool = 0;

    std::size_t sum() const noexcept { return k + v + aux + pool; }
};

PageBytes single_layer_page_bytes(kv::Format fmt, const ModelConfig& model) noexcept {
    const int ratio =
        model.indexer_compress_ratio > 0 ? model.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const int blocks_per_page = kernels::attn::k_kv_page_tokens / ratio;
    return {
        kv::k_bytes(fmt, kernels::attn::k_kv_page_tokens, model),
        kv::v_bytes(fmt, kernels::attn::k_kv_page_tokens, model),
        kv::aux_bytes(fmt, kernels::attn::k_kv_page_tokens, model),
        static_cast<std::size_t>(blocks_per_page) * static_cast<std::size_t>(idx_hd),
    };
}


int resolve_phys_slot(const State& st, SlotRef ref) {
    if (ref.kind == SlotKind::active) {
        SEPPIA_CHECK(ref.id >= 0 && ref.id < st.max_slots, "qwen4: active slot out of range");
        return ref.id;
    }
    SEPPIA_CHECK(ref.id >= 0 && ref.id < st.checkpoint_slots,
                 "qwen4: checkpoint slot out of range");
    return st.max_slots + ref.id;
}

void* byte_offset(void* base, int slot, int64_t stride) noexcept {
    if (base == nullptr) return nullptr;
    return static_cast<std::byte*>(base) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

const void* byte_offset_const(const void* base, int slot, int64_t stride) noexcept {
    if (base == nullptr) return nullptr;
    return static_cast<const std::byte*>(base) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}


}  // namespace

std::size_t Qwen4Runtime::kv_page_bytes_total() const noexcept {
    const PageBytes pb = single_layer_page_bytes(state_->kv_fmt, model_);
    return static_cast<std::size_t>(state_->num_full) * pb.sum();
}

std::size_t Qwen4Runtime::measure_slot_state_bytes() const noexcept {
    const std::size_t gdn_b =
        static_cast<std::size_t>(state_->num_gdn) *
        (math::align_up(gdn_conv_layer_elems(model_), std::size_t{64}) +
         math::align_up(gdn_rec_layer_elems(model_), std::size_t{64})) *
        sizeof(float);
    const std::size_t ple_b =
        state_->has_ple
            ? math::align_up(ple_conv_state_bytes(model_) / sizeof(float), std::size_t{64}) *
                  sizeof(float)
            : 0;
    const bool sealed = kv::is_sealed(state_->kv_fmt);
    const std::size_t seal_b =
        sealed ? static_cast<std::size_t>(state_->num_full) * 2u *
                     (math::align_up(kv::seal_sink_visit_bytes(model_), k_align) +
                      math::align_up(kv::seal_win_visit_bytes(model_), k_align))
               : 0;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(state_->num_full) *
        math::align_up(static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd),
                       std::size_t{64}) *
        sizeof(float);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->max_pages_per_slot)) * sizeof(int32_t);
    return gdn_b + ple_b + seal_b + tail_b + bt_b +
           models::Sampler::per_slot_state_bytes(model_.vocab_size);
}

std::size_t Qwen4Runtime::measure_spec_verify_row_bytes() const noexcept {
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;

    const std::size_t gdn_row =
        2u * static_cast<std::size_t>(state_->num_gdn) *
        static_cast<std::size_t>(2 * qkv_dim + 2 * v_heads) * sizeof(__nv_bfloat16);
    const std::size_t ple_row =
        state_->has_ple ? static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16) : 0;
    const std::size_t qsa_row =
        static_cast<std::size_t>(state_->num_full) *
        static_cast<std::size_t>(idx_kv_heads * idx_hd) * sizeof(__nv_bfloat16);
    const std::size_t seal_row =
        kv::is_sealed(state_->kv_fmt)
            ? static_cast<std::size_t>(state_->num_full) * 2u *
                  static_cast<std::size_t>(model_.kv_heads * model_.head_dim) * sizeof(uint16_t)
            : 0;
    const std::size_t logits_row = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    const std::size_t taps_row =
        num_taps_ > 0 ? static_cast<std::size_t>(num_taps_ * model_.hidden) * sizeof(uint16_t) : 0;
    return gdn_row + ple_row + qsa_row + seal_row + logits_row + taps_row +
           models::Sampler::per_verify_row_bytes(model_.vocab_size);
}

BatchSpec Qwen4Runtime::batch_spec() const noexcept {
    BatchSpec s{};
    const bool has_rec = state_->num_gdn > 0 || state_->has_ple;
    s.branch_mode = has_rec ? BranchMode::checkpointed : BranchMode::any_page;
    s.page_tokens = kernels::attn::k_kv_page_tokens;
    s.min_prefix_align_tokens = kernels::attn::k_kv_page_tokens;
    s.max_slots = state_->batch_pool_initialized ? state_->max_slots : k_max_active_slots;
    s.recommended_max_slots = 32;
    s.max_kv_pages = state_->max_kv_pages;
    s.mapped_kv_pages = state_->mapped_kv_pages;
    s.checkpoint_slots = state_->batch_pool_initialized
                             ? state_->checkpoint_slots
                             : (has_rec ? k_max_checkpoint_slots : 0);
    s.kv_page_bytes = kv_page_bytes_total();
    s.slot_state_bytes = measure_slot_state_bytes();
    const std::size_t sampler_slot_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->max_pages_per_slot)) * sizeof(int32_t);
    s.checkpoint_bytes =
        s.slot_state_bytes > (sampler_slot_b + bt_b) ? (s.slot_state_bytes - sampler_slot_b - bt_b) : 0;
    s.max_neural_spec_slots = 32;
    s.max_suffix_spec_slots = k_max_active_slots;
    s.max_spec_verify_rows =
        state_->batch_pool_initialized ? state_->fitted_spec_verify_rows : k_max_spec_verify_rows;
    s.spec_verify_row_bytes = measure_spec_verify_row_bytes();
    if (state_ != nullptr && state_->batch_pool_initialized && state_->max_slots >= 2 &&
        state_->dev_block_tables != nullptr && state_->dev_batch_logits != nullptr &&
        state_->host_prefill_tokens_pinned[0] != nullptr) {
        s.packed_prefill_cap_tokens = std::min(prefill_chunk_cap(), state_->prefill_tok_ring_cap);
    }
    s.has_offloaded_experts = (weights_ != nullptr && weights_->moe_host_layers > 0);
    return s;
}

void Qwen4Runtime::populate_batch_gdn_commit_descs() {
    if (state_->num_gdn <= 0 || state_->dev_batch_gdn_commit_descs[0] == nullptr ||
        state_->batch_gdn_qkv_stash[0].empty()) {
        return;
    }
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int full_iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int max_rows = std::max(state_->max_slots, state_->fitted_spec_verify_rows);
    std::vector<kernels::gdn::CommitLayerDesc> descs;
    descs.reserve(static_cast<std::size_t>(state_->num_gdn));
    for (int p = 0; p < 2; ++p) {
        const auto pu = static_cast<std::size_t>(p);
        descs.clear();
        for (int il = 0; il < model_.num_layers; ++il) {
            const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
            if (lw.full_attn) continue;
            const auto gi = static_cast<std::size_t>(gdn_index(il, full_iv));
            const bool merged_ba = (lw.gdn.ba.data != nullptr) ||
                                   (lw.gdn.qkv_z.data != nullptr && lw.gdn.qkv_z_has_ba);
            kernels::gdn::CommitLayerDesc d{};
            d.qkv_conv = state_->batch_gdn_qkv_stash[pu][gi];
            d.conv_in = state_->batch_gdn_conv_in_stash[pu][gi];
            d.b = state_->batch_gdn_ba_stash[pu][gi];
            d.a = merged_ba
                      ? (state_->batch_gdn_ba_stash[pu][gi] + v_heads)
                      : (state_->batch_gdn_ba_stash[pu][gi] +
                         static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(v_heads));
            d.a_log = lw.gdn.a_log;
            d.dt_bias = lw.gdn.dt_bias;
            d.conv_state = state_->gdn_conv[gi];
            d.rec_state = state_->gdn_rec[gi];
            d.qkv_stride = qkv_dim;
            d.ba_stride = merged_ba ? (2 * v_heads) : v_heads;
            d.a_is_neg_exp = lw.gdn.a_is_neg_exp;
            d.conv_slot_stride_elems = state_->gdn_conv_slot_stride;
            d.rec_slot_stride_elems = state_->gdn_rec_slot_stride;
            descs.push_back(d);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_gdn_commit_descs[pu], descs.data(),
                                   descs.size() * sizeof(kernels::gdn::CommitLayerDesc),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
    cuda::sync_setup(stream_.get());
}

void Qwen4Runtime::flush_pending_gdn_commits(Stream stream) {
    if (!state_ || !state_->pending_batch_gdn.active) return;
    const PendingBatchGdnCommit pending = state_->pending_batch_gdn;
    state_->pending_batch_gdn.active = false;
    if (state_->num_gdn <= 0 || pending.bucket_slots <= 0 ||
        state_->dev_batch_gdn_commit_descs[pending.parity] == nullptr ||
        state_->dev_flush_gdn_slots == nullptr || state_->dev_flush_gdn_accepted == nullptr) {
        return;
    }
    Stream s = stream != nullptr ? stream : stream_.get();
    const auto n_slots = static_cast<std::size_t>(pending.bucket_slots);
    std::memcpy(state_->host_flush_gdn_slots_pinned, pending.slots.data(),
                n_slots * sizeof(kernels::SlotInput));
    std::memcpy(state_->host_flush_gdn_accepted_pinned, pending.accepted.data(),
                n_slots * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_slots, state_->host_flush_gdn_slots_pinned,
                               n_slots * sizeof(kernels::SlotInput), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_accepted,
                               state_->host_flush_gdn_accepted_pinned,
                               n_slots * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    const bool l2_persist_on =
        cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
    const kernels::gdn::Shape shape =
        make_gdn_shape(model_, state_->gdn_rec.size(), cfg_.facts.l2_bytes, pending.head_map,
                       std::max(1, pending.active_count), l2_persist_on);
    kernels::gdn::commit_all_layers_slots(shape, state_->dev_batch_gdn_commit_descs[pending.parity],
                                          state_->num_gdn, state_->dev_flush_gdn_slots,
                                          state_->dev_flush_gdn_accepted, pending.bucket_slots, s);
}

void Qwen4Runtime::allocate_batch_state(const PoolConfig& cfg) {
    (void)cfg;
    const int slots = std::max(1, state_->max_slots);
    const int total_slots = slots + std::max(0, state_->checkpoint_slots);
    const int max_rows = std::max(slots, state_->fitted_spec_verify_rows);
    const int pages_per_slot = std::max(1, state_->max_pages_per_slot);
    state_->batch_logits_rows = max_rows;

    {
        Bump b = Bump::measure();
        const std::size_t o_bt = model::bump_offset(
            b, static_cast<std::size_t>(slots) * static_cast<std::size_t>(pages_per_slot) *
                   sizeof(int32_t),
            k_align);
        const std::size_t o_ple_prev = model::bump_offset(
            b, static_cast<std::size_t>(slots) * static_cast<std::size_t>(k_max_ple_ngram) *
                   sizeof(int32_t),
            k_align);
        const std::size_t o_toks =
            model::bump_offset(b, static_cast<std::size_t>(max_rows) * sizeof(int32_t), k_align);
        const std::size_t o_emb =
            weights_->embed_on_host
                ? model::bump_offset(b, static_cast<std::size_t>(max_rows) *
                                            static_cast<std::size_t>(model_.hidden) *
                                            sizeof(__nv_bfloat16),
                                     k_align)
                : 0;
        const std::size_t o_logits = model::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(model_.vocab_size) *
                   sizeof(float),
            k_align);
        const int gdn_vh = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
        const std::size_t gcnt_b =
            static_cast<std::size_t>(slots) * static_cast<std::size_t>(gdn_vh) * sizeof(int32_t);
        const std::size_t o_gcnt = model::bump_offset(b, gcnt_b, k_align);
        const std::size_t taps_b =
            num_taps_ > 0 ? static_cast<std::size_t>(max_rows) *
                                static_cast<std::size_t>(num_taps_) *
                                static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                          : 0;
        const std::size_t o_taps = taps_b > 0 ? model::bump_offset(b, taps_b, k_align) : 0;
        const std::size_t prev_gdn_b = static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t);
        const std::size_t flush_slots_b =
            static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotInput);
        const std::size_t o_prev_off = model::bump_offset(b, prev_gdn_b, k_align);
        const std::size_t o_prev_acc = model::bump_offset(b, prev_gdn_b, k_align);
        const std::size_t o_flush_slots = model::bump_offset(b, flush_slots_b, k_align);
        const std::size_t o_flush_acc = model::bump_offset(b, prev_gdn_b, k_align);

        state_->slot_meta_arena.resize(b.used_bytes(k_align));
        state_->dev_block_tables = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_bt));
        state_->dev_slot_ple_prev =
            reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_ple_prev));
        state_->dev_batch_tokens = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_toks));
        state_->dev_batch_embed_stage =
            weights_->embed_on_host
                ? reinterpret_cast<__nv_bfloat16*>(state_->slot_meta_arena.at(o_emb))
                : nullptr;
        state_->dev_batch_logits = reinterpret_cast<float*>(state_->slot_meta_arena.at(o_logits));
        state_->batch_gdn_norm_counters =
            reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_gcnt));
        state_->dev_batch_taps =
            taps_b > 0 ? reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_taps)) : nullptr;
        state_->dev_prev_gdn_offsets =
            reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_prev_off));
        state_->dev_prev_gdn_accepted =
            reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_prev_acc));
        state_->dev_flush_gdn_slots =
            reinterpret_cast<kernels::SlotInput*>(state_->slot_meta_arena.at(o_flush_slots));
        state_->dev_flush_gdn_accepted =
            reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_flush_acc));
        CUDA_CHECK(cudaMemsetAsync(state_->dev_block_tables, 0,
                                   static_cast<std::size_t>(slots) *
                                       static_cast<std::size_t>(pages_per_slot) * sizeof(int32_t),
                                   stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(state_->batch_gdn_norm_counters, 0, gcnt_b, stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(state_->dev_prev_gdn_offsets, 0, prev_gdn_b, stream_.get()));
        CUDA_CHECK(cudaMemsetAsync(state_->dev_prev_gdn_accepted, 0, prev_gdn_b, stream_.get()));
    }

    {
        int ring_cap = std::clamp(cfg_.profile.prefill_chunk_tokens, 1, k_max_prefill_chunk_tokens);
        if (state_->max_ctx > 0) ring_cap = std::min(ring_cap, state_->max_ctx);
        if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
            ring_cap = std::min(ring_cap, state_->ple_max_stage_tokens);
        }
        state_->prefill_tok_ring_cap = ring_cap;

        for (std::size_t i = 0; i < state_->prefill_tok_done.size(); ++i) {
            if (state_->prefill_tok_in_flight[i]) {
                cuda::sync_stage(state_->prefill_tok_done[i]);
                state_->prefill_tok_in_flight[i] = false;
            }
        }
        state_->prefill_tok_ring_slot = 0;

        Bump hb = Bump::measure();
        const std::size_t ho_toks =
            model::bump_offset(hb, static_cast<std::size_t>(max_rows) * sizeof(int32_t), k_align);
        const std::size_t ho_ple = model::bump_offset(
            hb, static_cast<std::size_t>(slots) * static_cast<std::size_t>(k_max_ple_ngram) *
                    sizeof(int32_t),
            k_align);
        const std::size_t ho_emb =
            weights_->embed_on_host
                ? model::bump_offset(hb, static_cast<std::size_t>(max_rows) *
                                             static_cast<std::size_t>(model_.hidden) *
                                             sizeof(__nv_bfloat16),
                                     k_align)
                : 0;
        const std::size_t prev_gdn_b = static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t);
        const std::size_t flush_slots_b =
            static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotInput);
        const std::size_t ho_prev_off = model::bump_offset(hb, prev_gdn_b, k_align);
        const std::size_t ho_prev_acc = model::bump_offset(hb, prev_gdn_b, k_align);
        const std::size_t ho_flush_slots = model::bump_offset(hb, flush_slots_b, k_align);
        const std::size_t ho_flush_acc = model::bump_offset(hb, prev_gdn_b, k_align);
        const std::size_t prefill_tok_bytes = static_cast<std::size_t>(ring_cap) * sizeof(int32_t);
        const std::size_t prefill_ple_bytes = static_cast<std::size_t>(slots) *
                                              static_cast<std::size_t>(k_max_ple_ngram) *
                                              sizeof(int32_t);
        const std::size_t ho_prefill_tok0 = model::bump_offset(hb, prefill_tok_bytes, k_align);
        const std::size_t ho_prefill_tok1 = model::bump_offset(hb, prefill_tok_bytes, k_align);
        const std::size_t ho_prefill_ple0 = model::bump_offset(hb, prefill_ple_bytes, k_align);
        const std::size_t ho_prefill_ple1 = model::bump_offset(hb, prefill_ple_bytes, k_align);
        const std::size_t hbytes = hb.used_bytes(k_align);
        auto pinned = cuda::try_pin(hbytes);
        if (!pinned) {
            perf::state().note("unpinned_host",
                               "qwen4: batch_io_pinned fell back to pageable host RAM");
        }
        state_->batch_io_pinned =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hbytes);
        auto* hbase = static_cast<std::byte*>(state_->batch_io_pinned.data());
        state_->host_batch_tokens_pinned = reinterpret_cast<int32_t*>(hbase + ho_toks);
        state_->host_slot_ple_prev_pinned = reinterpret_cast<int32_t*>(hbase + ho_ple);
        state_->host_batch_embed_stage_pinned =
            weights_->embed_on_host ? reinterpret_cast<__nv_bfloat16*>(hbase + ho_emb) : nullptr;
        state_->host_prev_gdn_offsets_pinned = reinterpret_cast<int32_t*>(hbase + ho_prev_off);
        state_->host_prev_gdn_accepted_pinned = reinterpret_cast<int32_t*>(hbase + ho_prev_acc);
        state_->host_flush_gdn_slots_pinned =
            reinterpret_cast<kernels::SlotInput*>(hbase + ho_flush_slots);
        state_->host_flush_gdn_accepted_pinned = reinterpret_cast<int32_t*>(hbase + ho_flush_acc);
        state_->host_prefill_tokens_pinned[0] = reinterpret_cast<int32_t*>(hbase + ho_prefill_tok0);
        state_->host_prefill_tokens_pinned[1] = reinterpret_cast<int32_t*>(hbase + ho_prefill_tok1);
        state_->host_prefill_ple_prev_pinned[0] =
            reinterpret_cast<int32_t*>(hbase + ho_prefill_ple0);
        state_->host_prefill_ple_prev_pinned[1] =
            reinterpret_cast<int32_t*>(hbase + ho_prefill_ple1);
    }

    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;
    const int idx_kv_heads =
        model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const bool sealed = kv::is_sealed(state_->kv_fmt);

    {
        Bump sb = Bump::measure();
        std::array<std::vector<std::size_t>, 2> qkv_off{};
        std::array<std::vector<std::size_t>, 2> cin_off{};
        std::array<std::vector<std::size_t>, 2> ba_off{};
        const std::size_t qkv_b = static_cast<std::size_t>(max_rows) *
                                  static_cast<std::size_t>(qkv_dim) * sizeof(__nv_bfloat16);
        const std::size_t ba_b = static_cast<std::size_t>(max_rows) *
                                 static_cast<std::size_t>(2 * v_heads) * sizeof(__nv_bfloat16);
        for (int p = 0; p < 2; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            qkv_off[pu].resize(static_cast<std::size_t>(state_->num_gdn));
            cin_off[pu].resize(static_cast<std::size_t>(state_->num_gdn));
            ba_off[pu].resize(static_cast<std::size_t>(state_->num_gdn));
            for (int g = 0; g < state_->num_gdn; ++g) {
                const auto gi = static_cast<std::size_t>(g);
                qkv_off[pu][gi] = model::bump_offset(sb, qkv_b, k_align);
                cin_off[pu][gi] = model::bump_offset(sb, qkv_b, k_align);
                ba_off[pu][gi] = model::bump_offset(sb, ba_b, k_align);
            }
        }
        const std::size_t ple_b =
            state_->has_ple ? static_cast<std::size_t>(max_rows) *
                                  static_cast<std::size_t>(hc_dim) * sizeof(__nv_bfloat16)
                            : 0;
        const std::size_t ple_off = ple_b > 0 ? model::bump_offset(sb, ple_b, k_align) : 0;
        std::array<std::size_t, kv::k_max_full_visits> qsa_off{};
        std::array<std::size_t, kv::k_max_full_visits> seal_off{};
        const std::size_t qsa_b = static_cast<std::size_t>(max_rows) *
                                  static_cast<std::size_t>(idx_kv_heads * idx_hd) *
                                  sizeof(__nv_bfloat16);
        const std::size_t seal_b =
            sealed ? static_cast<std::size_t>(max_rows) * 2u *
                         static_cast<std::size_t>(model_.kv_heads * model_.head_dim) *
                         sizeof(uint16_t)
                   : 0;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            qsa_off[fi] = model::bump_offset(sb, qsa_b, k_align);
            if (seal_b > 0) seal_off[fi] = model::bump_offset(sb, seal_b, k_align);
        }
        const std::size_t desc_b =
            static_cast<std::size_t>(state_->num_gdn) * sizeof(kernels::gdn::CommitLayerDesc);
        std::array<std::size_t, 2> desc_off{};
        for (int p = 0; p < 2; ++p) {
            desc_off[static_cast<std::size_t>(p)] =
                desc_b > 0 ? model::bump_offset(sb, desc_b, k_align) : 0;
        }

        state_->batch_spec_arena.resize(sb.used_bytes(k_align));
        for (int p = 0; p < 2; ++p) {
            const auto pu = static_cast<std::size_t>(p);
            state_->batch_gdn_qkv_stash[pu].resize(static_cast<std::size_t>(state_->num_gdn));
            state_->batch_gdn_conv_in_stash[pu].resize(static_cast<std::size_t>(state_->num_gdn));
            state_->batch_gdn_ba_stash[pu].resize(static_cast<std::size_t>(state_->num_gdn));
            for (int g = 0; g < state_->num_gdn; ++g) {
                const auto gi = static_cast<std::size_t>(g);
                state_->batch_gdn_qkv_stash[pu][gi] = reinterpret_cast<__nv_bfloat16*>(
                    state_->batch_spec_arena.at(qkv_off[pu][gi]));
                state_->batch_gdn_conv_in_stash[pu][gi] = reinterpret_cast<__nv_bfloat16*>(
                    state_->batch_spec_arena.at(cin_off[pu][gi]));
                state_->batch_gdn_ba_stash[pu][gi] = reinterpret_cast<__nv_bfloat16*>(
                    state_->batch_spec_arena.at(ba_off[pu][gi]));
            }
            state_->dev_batch_gdn_commit_descs[pu] =
                desc_b > 0 ? reinterpret_cast<kernels::gdn::CommitLayerDesc*>(
                                 state_->batch_spec_arena.at(desc_off[pu]))
                           : nullptr;
        }
        state_->batch_ple_conv_in_stash =
            ple_b > 0 ? reinterpret_cast<__nv_bfloat16*>(state_->batch_spec_arena.at(ple_off))
                      : nullptr;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->batch_qsa_k_idx_stash[fi] =
                reinterpret_cast<__nv_bfloat16*>(state_->batch_spec_arena.at(qsa_off[fi]));
            state_->batch_seal_kv_stash[fi] =
                seal_b > 0 ? state_->batch_spec_arena.at(seal_off[fi]) : nullptr;
        }
        state_->batch_gdn_stash_parity = 0;
        state_->pending_batch_gdn = {};
        populate_batch_gdn_commit_descs();
    }

    state_->host_slot_pages.assign(static_cast<std::size_t>(slots), {});
    state_->host_slot_ple_prev.assign(static_cast<std::size_t>(total_slots), {});
    for (auto& p : state_->host_slot_ple_prev) p.fill(-1);
    state_->host_slot_pos.assign(static_cast<std::size_t>(total_slots), 0);

    state_->batch_sampler.init(model_.vocab_size, slots, max_rows, 0.0f,
                               std::min(max_rows, 32), kernels::head::pruned::k_max_top_k);
}

void Qwen4Runtime::init_batch_pool(const PoolConfig& cfg) {
    SEPPIA_CHECK(cfg.max_slots >= 1 && cfg.max_slots <= k_max_active_slots,
                 "qwen4::init_batch_pool: max_slots out of range");
    SEPPIA_CHECK(cfg.reserved_kv_pages >= 1, "qwen4::init_batch_pool: reserved_kv_pages < 1");
    clear_all_graphs();
    state_->max_slots = cfg.max_slots;
    state_->checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
    state_->max_kv_pages = cfg.reserved_kv_pages;
    state_->max_pages_per_slot = cfg.reserved_kv_pages;
    state_->fitted_spec_verify_rows =
        std::clamp(cfg.max_spec_verify_rows, 0, k_max_spec_verify_rows);

    const int total_ctx = cfg.reserved_kv_pages * kernels::attn::k_kv_page_tokens;
    const int init_ctx =
        cfg.initial_kv_pages > 0
            ? std::min(total_ctx, cfg.initial_kv_pages * kernels::attn::k_kv_page_tokens)
            : 0;
    allocate_state(total_ctx, init_ctx);
    allocate_batch_state(cfg);
    allocate_scratch();
    init_pruned_unembed();
    resize_mtp_drafter_ctx(drafter_, total_ctx);
    kernels::dense::q8_1_prewarm_scratch(stream_.get());
    state_->mapped_kv_pages = state_->mapped_ctx / kernels::attn::k_kv_page_tokens;
    state_->batch_pool_initialized = true;
}

int Qwen4Runtime::grow_kv_pages(int target_pages) {
    const int clamped = std::clamp(target_pages, 1, std::max(1, state_->max_kv_pages));
    const int target_tokens = clamped * kernels::attn::k_kv_page_tokens;
    if (target_tokens > state_->mapped_ctx) {
        grow_kv_mapped(target_tokens);
    }
    state_->mapped_kv_pages = state_->mapped_ctx / kernels::attn::k_kv_page_tokens;
    return state_->mapped_kv_pages;
}

int Qwen4Runtime::shrink_kv_pages(int target_pages) {
    const int min_pages = std::max(1, state_->init_mapped_ctx / kernels::attn::k_kv_page_tokens);
    const int clamped = std::clamp(target_pages, min_pages, std::max(1, state_->max_kv_pages));
    const int target_tokens = clamped * kernels::attn::k_kv_page_tokens;
    if (target_tokens < state_->mapped_ctx) {
        shrink_kv_mapped(target_tokens);
    }
    state_->mapped_kv_pages = state_->mapped_ctx / kernels::attn::k_kv_page_tokens;
    return state_->mapped_kv_pages;
}

void Qwen4Runtime::reset_slot(int32_t slot_id) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots, "qwen4::reset_slot: invalid slot");
    sync_pending_batch_commit();
    Stream s = stream_.get();
    flush_pending_gdn_commits(s);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        CUDA_CHECK(cudaMemsetAsync(
            state_->gdn_conv[gi] + static_cast<std::size_t>(slot_id) *
                                       static_cast<std::size_t>(state_->gdn_conv_slot_stride),
            0, static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float), s));
    }
    if (state_->gdn_rec_base != nullptr && state_->gdn_rec_slot_stride > 0) {
        CUDA_CHECK(cudaMemsetAsync(
            state_->gdn_rec_base + static_cast<std::size_t>(slot_id) *
                                       static_cast<std::size_t>(state_->gdn_rec_slot_stride),
            0, static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float), s));
    }
    if (state_->has_ple && state_->ple_conv != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(
            state_->ple_conv + static_cast<std::size_t>(slot_id) *
                                   static_cast<std::size_t>(state_->ple_conv_slot_stride),
            0, static_cast<std::size_t>(state_->ple_conv_slot_stride) * sizeof(float), s));
    }
    for (int f = 0; f < state_->num_full; ++f) {
        if (state_->qsa_k_tail[f] != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(
                state_->qsa_k_tail[f] +
                    static_cast<std::size_t>(slot_id) *
                        static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                0, static_cast<std::size_t>(state_->qsa_tail_slot_stride) * sizeof(float), s));
        }
        if (state_->kv_k_sink[f] != nullptr && state_->sink_slot_stride > 0) {
            CUDA_CHECK(cudaMemsetAsync(byte_offset(state_->kv_k_sink[f], slot_id,
                                                   state_->sink_slot_stride),
                                       0, static_cast<std::size_t>(state_->sink_slot_stride), s));
            CUDA_CHECK(cudaMemsetAsync(byte_offset(state_->kv_v_sink[f], slot_id,
                                                   state_->sink_slot_stride),
                                       0, static_cast<std::size_t>(state_->sink_slot_stride), s));
        }
        if (state_->kv_k_win[f] != nullptr && state_->win_slot_stride > 0) {
            CUDA_CHECK(cudaMemsetAsync(byte_offset(state_->kv_k_win[f], slot_id,
                                                   state_->win_slot_stride),
                                       0, static_cast<std::size_t>(state_->win_slot_stride), s));
            CUDA_CHECK(cudaMemsetAsync(byte_offset(state_->kv_v_win[f], slot_id,
                                                   state_->win_slot_stride),
                                       0, static_cast<std::size_t>(state_->win_slot_stride), s));
        }
    }
    if (state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.reset_slot(slot_id, s);
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_pages.size()) {
        state_->host_slot_pages[static_cast<std::size_t>(slot_id)].clear();
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_ple_prev.size()) {
        state_->host_slot_ple_prev[static_cast<std::size_t>(slot_id)].fill(-1);
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_pos.size()) {
        state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = 0;
    }
}

void Qwen4Runtime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen4::set_slot_pages: slot_id out of range");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= state_->max_pages_per_slot,
                 "qwen4::set_slot_pages: page_ids exceeds max_pages_per_slot");
    state_->host_slot_pages[static_cast<std::size_t>(slot_id)].assign(page_ids.begin(),
                                                                      page_ids.end());
    if (!page_ids.empty() && state_->dev_block_tables != nullptr) {
        int32_t* const dst = state_->dev_block_tables +
                             static_cast<std::size_t>(slot_id) *
                                 static_cast<std::size_t>(state_->max_pages_per_slot);
        CUDA_CHECK(cudaMemcpyAsync(dst, page_ids.data(), page_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
}

void Qwen4Runtime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                      std::span<const int32_t> history_tokens) {
    if (!state_->batch_sampler.is_initialized()) return;
    state_->batch_sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void Qwen4Runtime::copy_slot(SlotRef dst_ref, SlotRef src_ref) {
    const int dst = resolve_phys_slot(*state_, dst_ref);
    const int src = resolve_phys_slot(*state_, src_ref);
    if (dst == src) return;
    sync_pending_batch_commit();
    Stream s = stream_.get();
    flush_pending_gdn_commits(s);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const std::size_t conv_b =
            static_cast<std::size_t>(state_->gdn_conv_slot_stride) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->gdn_conv[gi] + static_cast<std::size_t>(dst) *
                                       static_cast<std::size_t>(state_->gdn_conv_slot_stride),
            state_->gdn_conv[gi] + static_cast<std::size_t>(src) *
                                       static_cast<std::size_t>(state_->gdn_conv_slot_stride),
            conv_b, cudaMemcpyDeviceToDevice, s));
    }
    if (state_->gdn_rec_base != nullptr && state_->gdn_rec_slot_stride > 0) {
        const std::size_t rec_b =
            static_cast<std::size_t>(state_->gdn_rec_slot_stride) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->gdn_rec_base + static_cast<std::size_t>(dst) *
                                       static_cast<std::size_t>(state_->gdn_rec_slot_stride),
            state_->gdn_rec_base + static_cast<std::size_t>(src) *
                                       static_cast<std::size_t>(state_->gdn_rec_slot_stride),
            rec_b, cudaMemcpyDeviceToDevice, s));
    }
    if (state_->has_ple && state_->ple_conv != nullptr) {
        const std::size_t ple_b =
            static_cast<std::size_t>(state_->ple_conv_slot_stride) * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->ple_conv + static_cast<std::size_t>(dst) *
                                   static_cast<std::size_t>(state_->ple_conv_slot_stride),
            state_->ple_conv + static_cast<std::size_t>(src) *
                                   static_cast<std::size_t>(state_->ple_conv_slot_stride),
            ple_b, cudaMemcpyDeviceToDevice, s));
    }
    for (int f = 0; f < state_->num_full; ++f) {
        if (state_->qsa_k_tail[f] != nullptr) {
            const std::size_t tail_b =
                static_cast<std::size_t>(state_->qsa_tail_slot_stride) * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(
                state_->qsa_k_tail[f] +
                    static_cast<std::size_t>(dst) *
                        static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                state_->qsa_k_tail[f] +
                    static_cast<std::size_t>(src) *
                        static_cast<std::size_t>(state_->qsa_tail_slot_stride),
                tail_b, cudaMemcpyDeviceToDevice, s));
        }
        if (state_->kv_k_sink[f] != nullptr && state_->sink_slot_stride > 0) {
            const auto sb = static_cast<std::size_t>(state_->sink_slot_stride);
            CUDA_CHECK(cudaMemcpyAsync(byte_offset(state_->kv_k_sink[f], dst, state_->sink_slot_stride),
                                       byte_offset_const(state_->kv_k_sink[f], src,
                                                         state_->sink_slot_stride),
                                       sb, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(byte_offset(state_->kv_v_sink[f], dst, state_->sink_slot_stride),
                                       byte_offset_const(state_->kv_v_sink[f], src,
                                                         state_->sink_slot_stride),
                                       sb, cudaMemcpyDeviceToDevice, s));
        }
        if (state_->kv_k_win[f] != nullptr && state_->win_slot_stride > 0) {
            const auto wb = static_cast<std::size_t>(state_->win_slot_stride);
            CUDA_CHECK(cudaMemcpyAsync(byte_offset(state_->kv_k_win[f], dst, state_->win_slot_stride),
                                       byte_offset_const(state_->kv_k_win[f], src,
                                                         state_->win_slot_stride),
                                       wb, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(byte_offset(state_->kv_v_win[f], dst, state_->win_slot_stride),
                                       byte_offset_const(state_->kv_v_win[f], src,
                                                         state_->win_slot_stride),
                                       wb, cudaMemcpyDeviceToDevice, s));
        }
    }
    state_->host_slot_ple_prev[static_cast<std::size_t>(dst)] =
        state_->host_slot_ple_prev[static_cast<std::size_t>(src)];
    state_->host_slot_pos[static_cast<std::size_t>(dst)] =
        state_->host_slot_pos[static_cast<std::size_t>(src)];
    if (dst_ref.kind == SlotKind::active && src_ref.kind == SlotKind::active &&
        state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.copy_slot(dst_ref.id, src_ref.id, s);
    }
}

SlotSampleResult Qwen4Runtime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                  const uint32_t* bitmask_host,
                                                  int bitmask_stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen4::sample_slot_logits: slot_id out of range");
    sync_pending_draft_prompt();
    const float* logits_ptr =
        (state_->dev_batch_logits != nullptr && slot_id < state_->batch_logits_rows)
            ? (state_->dev_batch_logits +
               static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(model_.vocab_size))
            : state_->dev_logits;
    return state_->batch_sampler.sample_single_logits(slot_id, logits_ptr, model_.vocab_size,
                                                      sampling, bitmask_host, bitmask_stride_words,
                                                      stream_.get());
}

namespace {

std::vector<cuda::DeviceSegment> build_qwen4_pack_segments(const State& st, const ModelConfig& model,
                                                           std::span<const int32_t> page_ids,
                                                           std::optional<SlotRef> state_slot) {
    const PageBytes pb = single_layer_page_bytes(st.kv_fmt, model);
    std::vector<cuda::DeviceSegment> segs;
    segs.reserve(page_ids.size() * static_cast<std::size_t>(st.num_full) * 4u + 64u);
    for (int32_t pid : page_ids) {
        SEPPIA_CHECK(pid >= 0 && pid < st.mapped_kv_pages, "qwen4::pack_pages: page_id out of range");
        for (int f = 0; f < st.num_full; ++f) {
            if (pb.k > 0) {
                segs.push_back(
                    {static_cast<std::byte*>(st.kv_k[f]) + static_cast<std::size_t>(pid) * pb.k,
                     pb.k});
            }
            if (pb.v > 0) {
                segs.push_back(
                    {static_cast<std::byte*>(st.kv_v[f]) + static_cast<std::size_t>(pid) * pb.v,
                     pb.v});
            }
            if (pb.aux > 0 && st.kv_aux[f] != nullptr) {
                segs.push_back(
                    {static_cast<std::byte*>(st.kv_aux[f]) + static_cast<std::size_t>(pid) * pb.aux,
                     pb.aux});
            }
            if (pb.pool > 0) {
                segs.push_back(
                    {st.qsa_k_pool[f] + static_cast<std::size_t>(pid) * pb.pool, pb.pool});
            }
        }
    }
    if (state_slot.has_value()) {
        const int slot = resolve_phys_slot(st, *state_slot);
        for (int g = 0; g < st.num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            const std::size_t cb = static_cast<std::size_t>(st.gdn_conv_slot_stride) * sizeof(float);
            segs.push_back({st.gdn_conv[gi] + static_cast<std::size_t>(slot) *
                                                  static_cast<std::size_t>(st.gdn_conv_slot_stride),
                            cb});
        }
        if (st.gdn_rec_base != nullptr && st.gdn_rec_slot_stride > 0) {
            const std::size_t rb = static_cast<std::size_t>(st.gdn_rec_slot_stride) * sizeof(float);
            segs.push_back({st.gdn_rec_base + static_cast<std::size_t>(slot) *
                                                  static_cast<std::size_t>(st.gdn_rec_slot_stride),
                            rb});
        }
        if (st.has_ple && st.ple_conv != nullptr) {
            const std::size_t plb =
                static_cast<std::size_t>(st.ple_conv_slot_stride) * sizeof(float);
            segs.push_back({st.ple_conv + static_cast<std::size_t>(slot) *
                                              static_cast<std::size_t>(st.ple_conv_slot_stride),
                            plb});
        }
        for (int f = 0; f < st.num_full; ++f) {
            const std::size_t tb =
                static_cast<std::size_t>(st.qsa_tail_slot_stride) * sizeof(float);
            segs.push_back({st.qsa_k_tail[f] + static_cast<std::size_t>(slot) *
                                                   static_cast<std::size_t>(st.qsa_tail_slot_stride),
                            tb});
            if (st.sink_slot_stride > 0 && st.kv_k_sink[f] != nullptr) {
                const auto sb = static_cast<std::size_t>(st.sink_slot_stride);
                segs.push_back({byte_offset(st.kv_k_sink[f], slot, st.sink_slot_stride), sb});
                segs.push_back({byte_offset(st.kv_v_sink[f], slot, st.sink_slot_stride), sb});
            }
            if (st.win_slot_stride > 0 && st.kv_k_win[f] != nullptr) {
                const auto wb = static_cast<std::size_t>(st.win_slot_stride);
                segs.push_back({byte_offset(st.kv_k_win[f], slot, st.win_slot_stride), wb});
                segs.push_back({byte_offset(st.kv_v_win[f], slot, st.win_slot_stride), wb});
            }
        }
    }
    return segs;
}

}  // namespace

std::size_t Qwen4Runtime::pack_pages(std::span<const int32_t> page_ids,
                                     std::optional<SlotRef> state_slot, void* dst_dev,
                                     std::size_t dst_cap_bytes, std::size_t byte_offset,
                                     Stream aux_stream) {
    const std::vector<cuda::DeviceSegment> segs =
        build_qwen4_pack_segments(*state_, model_, page_ids, state_slot);
    const std::size_t total = cuda::total_segment_bytes(segs);
    if (dst_dev == nullptr || dst_cap_bytes == 0) return total;
    Stream s = aux_stream != nullptr ? aux_stream : stream_.get();
    if (state_slot.has_value()) {
        sync_pending_batch_commit();
        flush_pending_gdn_commits(s);
    }
    return cuda::pack_segments_window(state_->park_dma, segs, dst_dev, dst_cap_bytes, byte_offset,
                                      s);
}

void Qwen4Runtime::unpack_pages(std::span<const int32_t> page_ids,
                                std::optional<SlotRef> state_slot, const void* src_dev,
                                std::size_t src_bytes, std::size_t byte_offset, Stream aux_stream) {
    const std::vector<cuda::DeviceSegment> segs =
        build_qwen4_pack_segments(*state_, model_, page_ids, state_slot);
    Stream s = aux_stream != nullptr ? aux_stream : stream_.get();
    if (state_slot.has_value()) {
        sync_pending_batch_commit();
        flush_pending_gdn_commits(s);
    }
    cuda::unpack_segments_window(state_->park_dma, segs, src_dev, src_bytes, byte_offset, s);
}


}  // namespace seppia::models::qwen4
