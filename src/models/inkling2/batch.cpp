#include "models/inkling2/internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "models/common/weight_helpers.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace dense = kernels::dense;

constexpr std::size_t k_align = 256;
constexpr int k_page_tokens = 16;
constexpr float k_batch_logit_softcap = 30.0f;

int resolve_phys_slot(const State& st, SlotRef ref) {
    if (ref.kind == SlotKind::active) {
        SEPPIA_CHECK(ref.id >= 0 && ref.id < st.max_slots, "inkling2: active slot out of range");
        return ref.id;
    }
    SEPPIA_CHECK(ref.id >= 0 && ref.id < st.checkpoint_slots,
                 "inkling2: checkpoint slot out of range");
    return st.max_slots + ref.id;
}

std::size_t single_layer_page_bytes(kv::Format fmt) noexcept {
    return kv::k_bytes(fmt, k_page_tokens) + kv::v_bytes(fmt, k_page_tokens) +
           kv::aux_bytes(fmt, k_page_tokens);
}

StepHeadKind head_kind_from_sampler(const models::SamplerGraphKey& sk) noexcept {
    switch (sk.head_path) {
        case models::HeadPath::pruned_argmax: return StepHeadKind::pruned_argmax;
        case models::HeadPath::pruned_topk: return StepHeadKind::pruned_topk;
        case models::HeadPath::s8tc_q6k_topk: return StepHeadKind::s8tc_q6k_topk;
        case models::HeadPath::dense_logits: return StepHeadKind::dense_logits;
    }
    return StepHeadKind::dense_logits;
}

std::vector<cuda::DeviceSegment> build_inkling2_pack_segments(const State& st,
                                                              std::span<const int32_t> page_ids,
                                                              std::optional<SlotRef> state_slot) {
    const std::size_t kp = static_cast<std::size_t>(st.k_page_stride_bytes);
    const std::size_t vp = static_cast<std::size_t>(st.v_page_stride_bytes);
    const std::size_t ap = static_cast<std::size_t>(st.aux_page_stride_bytes);
    std::vector<cuda::DeviceSegment> segs;
    segs.reserve(page_ids.size() * static_cast<std::size_t>(k_full_visits) * 3u + 16u);
    for (int32_t pid : page_ids) {
        SEPPIA_CHECK(pid >= 0 && pid < st.mapped_kv_pages,
                     "inkling2::pack_pages: page_id out of range");
        for (int f = 0; f < k_full_visits; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            segs.push_back(
                {static_cast<std::byte*>(st.k_full[fi]) + static_cast<std::size_t>(pid) * kp, kp});
            segs.push_back(
                {static_cast<std::byte*>(st.v_full[fi]) + static_cast<std::size_t>(pid) * vp, vp});
            if (ap > 0 && st.aux_full[fi] != nullptr) {
                segs.push_back(
                    {static_cast<std::byte*>(st.aux_full[fi]) + static_cast<std::size_t>(pid) * ap,
                     ap});
            }
        }
    }
    if (state_slot.has_value()) {
        const int slot = resolve_phys_slot(st, *state_slot);
        auto push_part = [&](void* ptr, std::size_t bytes) {
            if (bytes > 0 && ptr != nullptr) segs.push_back({ptr, bytes});
        };
        push_part(st.k_ring_at(0, slot),
                  static_cast<std::size_t>(st.ring_slot_stride_elems) * sizeof(uint16_t));
        push_part(st.v_ring_at(0, slot),
                  static_cast<std::size_t>(st.ring_slot_stride_elems) * sizeof(uint16_t));
        push_part(st.ring_pos_at(0, slot),
                  static_cast<std::size_t>(st.ring_pos_slot_stride_elems) * sizeof(int64_t));
        push_part(st.conv_k_at(0, slot),
                  static_cast<std::size_t>(st.conv_kv_slot_stride_elems) * sizeof(float));
        push_part(st.conv_v_at(0, slot),
                  static_cast<std::size_t>(st.conv_kv_slot_stride_elems) * sizeof(float));
        push_part(st.conv_attn_at(0, slot),
                  static_cast<std::size_t>(st.conv_h_slot_stride_elems) * sizeof(float));
        push_part(st.conv_mlp_at(0, slot),
                  static_cast<std::size_t>(st.conv_h_slot_stride_elems) * sizeof(float));
        if (st.k_sink_full != nullptr) {
            const std::size_t sb =
                static_cast<std::size_t>(st.seal_sink_slot_stride_elems) * sizeof(uint16_t);
            const std::size_t wb =
                static_cast<std::size_t>(st.seal_win_slot_stride_elems) * sizeof(uint16_t);
            push_part(st.k_sink_at(0, slot), sb);
            push_part(st.v_sink_at(0, slot), sb);
            push_part(st.k_win_at(0, slot), wb);
            push_part(st.v_win_at(0, slot), wb);
        }
    }
    return segs;
}

}  // namespace

BatchSpec Inkling2Runtime::batch_spec() const noexcept {
    BatchSpec s{};
    s.branch_mode = BranchMode::checkpointed;
    s.page_tokens = k_page_tokens;
    s.min_prefix_align_tokens = k_page_tokens;
    s.max_slots = state_->batch_pool_initialized ? state_->max_slots : k_max_active_slots;
    s.recommended_max_slots = 16;
    s.max_kv_pages = state_->max_kv_pages;
    s.mapped_kv_pages = state_->mapped_kv_pages;
    s.checkpoint_slots =
        state_->batch_pool_initialized ? state_->checkpoint_slots : k_max_checkpoint_slots;
    s.kv_page_bytes = static_cast<std::size_t>(k_full_visits) *
                      single_layer_page_bytes(state_->kv_format);
    const std::size_t rec_b = state_->per_slot_recurrent_bytes();
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->max_pages_per_slot)) * sizeof(int32_t);
    s.checkpoint_bytes = rec_b;
    s.slot_state_bytes = rec_b + bt_b + models::Sampler::per_slot_state_bytes(k_vocab_unpadded);
    s.max_neural_spec_slots = 8;
    s.max_suffix_spec_slots = k_max_active_slots;
    s.max_spec_verify_rows =
        state_->batch_pool_initialized ? state_->fitted_spec_verify_rows : 64;
    const std::size_t kv_stash_row =
        static_cast<std::size_t>(k_visits) * 2u * static_cast<std::size_t>(k_kv_dim) *
        sizeof(uint16_t);
    const std::size_t conv_kv_row =
        static_cast<std::size_t>(k_visits) * 2u * static_cast<std::size_t>(k_kv_dim) *
        sizeof(float);
    const std::size_t conv_h_row =
        static_cast<std::size_t>(k_visits) * 2u * static_cast<std::size_t>(k_hidden) *
        sizeof(uint16_t);
    s.spec_verify_row_bytes =
        static_cast<std::size_t>(k_logits_stride) * sizeof(float) +
        static_cast<std::size_t>(k_num_taps) * static_cast<std::size_t>(k_hidden) *
            sizeof(uint16_t) +
        kv_stash_row + conv_kv_row + conv_h_row +
        models::Sampler::per_verify_row_bytes(k_vocab_unpadded);
    return s;
}

void Inkling2Runtime::allocate_batch_state(const PoolConfig& cfg) {
    (void)cfg;
    const int slots = std::max(1, state_->max_slots);
    const int total_slots = slots + std::max(0, state_->checkpoint_slots);
    const int max_rows = std::max(slots, state_->fitted_spec_verify_rows);
    const int pages_per_slot = std::max(1, state_->max_pages_per_slot);
    state_->batch_logits_rows = max_rows;

    const std::size_t batch_scratch_b = std::max(measure_batch_scratch_bytes(max_rows),
                                                 std::size_t{4096});
    state_->batch_scratch_arena.resize(batch_scratch_b);

    {
        Bump b = Bump::measure();
        const std::size_t o_bt = model::bump_offset(
            b, static_cast<std::size_t>(slots) * static_cast<std::size_t>(pages_per_slot) *
                   sizeof(int32_t),
            k_align);
        const std::size_t o_toks =
            model::bump_offset(b, static_cast<std::size_t>(max_rows) * sizeof(int64_t), k_align);
        const std::size_t o_pos = model::bump_offset(b, sizeof(int64_t), k_align);
        const std::size_t o_solo_xf =
            model::bump_offset(b, static_cast<std::size_t>(k_hidden) * sizeof(uint16_t), k_align);
        const std::size_t o_logits = model::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_logits_stride) *
                   sizeof(float),
            k_align);
        const std::size_t o_taps = model::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_num_taps) *
                   static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
            k_align);
        const std::size_t ptr_set_bytes = count_block_ptrs_per_set() * sizeof(const float*);
        const std::size_t o_ptrs = model::bump_offset(b, ptr_set_bytes, k_align);
        const std::size_t o_solo_ptrs = model::bump_offset(b, ptr_set_bytes, k_align);

        state_->slot_meta_arena.resize(b.used_bytes(k_align));
        state_->dev_block_tables = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_bt));
        state_->dev_batch_tokens = reinterpret_cast<int64_t*>(state_->slot_meta_arena.at(o_toks));
        state_->dev_batch_pos = reinterpret_cast<int64_t*>(state_->slot_meta_arena.at(o_pos));
        state_->dev_batch_solo_xf =
            reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_solo_xf));
        state_->dev_batch_logits = reinterpret_cast<float*>(state_->slot_meta_arena.at(o_logits));
        state_->dev_batch_taps = reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_taps));
        state_->batch_block_ptr_pool_dev =
            reinterpret_cast<const float**>(state_->slot_meta_arena.at(o_ptrs));
        state_->batch_solo_block_ptr_pool_dev =
            reinterpret_cast<const float**>(state_->slot_meta_arena.at(o_solo_ptrs));
        CUDA_CHECK(cudaMemsetAsync(state_->dev_block_tables, 0,
                                   static_cast<std::size_t>(slots) *
                                       static_cast<std::size_t>(pages_per_slot) * sizeof(int32_t),
                                   stream_.get()));
    }

    {
        std::vector<const float*> host_ptrs;
        host_ptrs.reserve(count_block_ptrs_per_set());
        nn::Ctx c = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                  state_->batch_scratch_arena.capacity_bytes(), nullptr);
        const ResidualBlocks rb = alloc_residual_blocks(c, max_rows);
        fill_block_tables(host_ptrs, state_->batch_block_ptr_pool_dev, rb, state_->batch_tables);
        CUDA_CHECK(cudaMemcpyAsync(state_->batch_block_ptr_pool_dev, host_ptrs.data(),
                                   host_ptrs.size() * sizeof(const float*), cudaMemcpyHostToDevice,
                                   stream_.get()));

        host_ptrs.clear();
        nn::Ctx cs = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                   state_->batch_scratch_arena.capacity_bytes(), nullptr);
        const ResidualBlocks rb_solo = alloc_residual_blocks(cs, 1);
        fill_block_tables(host_ptrs, state_->batch_solo_block_ptr_pool_dev, rb_solo,
                          state_->batch_solo_tables);
        CUDA_CHECK(cudaMemcpyAsync(state_->batch_solo_block_ptr_pool_dev, host_ptrs.data(),
                                   host_ptrs.size() * sizeof(const float*), cudaMemcpyHostToDevice,
                                   stream_.get()));
        cuda::sync_setup(stream_.get());
    }

    {
        const std::size_t hbytes = math::align_up(
            static_cast<std::size_t>(max_rows + 1) * sizeof(int64_t), k_align);
        auto pinned = cuda::try_pin(hbytes);
        state_->batch_io_pinned =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hbytes);
        state_->host_batch_tokens_pinned =
            reinterpret_cast<int64_t*>(state_->batch_io_pinned.data());
    }

    if (state_->fitted_spec_verify_rows > 0) {
        Bump sb = Bump::measure();
        const std::size_t full_kv_b =
            static_cast<std::size_t>(k_full_visits) * static_cast<std::size_t>(max_rows) * 2u *
            static_cast<std::size_t>(k_kv_dim) * sizeof(uint16_t);
        const std::size_t sliding_kv_b =
            static_cast<std::size_t>(k_sliding_visits) * static_cast<std::size_t>(max_rows) * 2u *
            static_cast<std::size_t>(k_kv_dim) * sizeof(uint16_t);
        const std::size_t conv_kv_b =
            static_cast<std::size_t>(k_visits) * static_cast<std::size_t>(max_rows) *
            static_cast<std::size_t>(k_kv_dim) * sizeof(float);
        const std::size_t o_full_kv = model::bump_offset(sb, full_kv_b, k_align);
        const std::size_t o_sliding_kv = model::bump_offset(sb, sliding_kv_b, k_align);
        const std::size_t o_conv_k = model::bump_offset(sb, conv_kv_b, k_align);
        const std::size_t o_conv_v = model::bump_offset(sb, conv_kv_b, k_align);
        std::vector<std::size_t> ca_off(k_visits);
        std::vector<std::size_t> cm_off(k_visits);
        const std::size_t conv_b =
            static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_hidden) *
            sizeof(uint16_t);
        for (int v = 0; v < k_visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            ca_off[vu] = model::bump_offset(sb, conv_b, k_align);
            cm_off[vu] = model::bump_offset(sb, conv_b, k_align);
        }
        state_->batch_spec_arena.resize(sb.used_bytes(k_align));
        state_->batch_stash_max_rows = max_rows;
        state_->batch_full_kv_stash = state_->batch_spec_arena.at(o_full_kv);
        state_->batch_sliding_kv_stash = state_->batch_spec_arena.at(o_sliding_kv);
        state_->batch_conv_k_stash =
            reinterpret_cast<float*>(state_->batch_spec_arena.at(o_conv_k));
        state_->batch_conv_v_stash =
            reinterpret_cast<float*>(state_->batch_spec_arena.at(o_conv_v));
        state_->batch_conv_attn_stash.resize(k_visits);
        state_->batch_conv_mlp_stash.resize(k_visits);
        for (int v = 0; v < k_visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            state_->batch_conv_attn_stash[vu] =
                reinterpret_cast<uint16_t*>(state_->batch_spec_arena.at(ca_off[vu]));
            state_->batch_conv_mlp_stash[vu] =
                reinterpret_cast<uint16_t*>(state_->batch_spec_arena.at(cm_off[vu]));
        }
    } else {
        state_->batch_stash_max_rows = 0;
        state_->batch_full_kv_stash = nullptr;
        state_->batch_sliding_kv_stash = nullptr;
        state_->batch_conv_k_stash = nullptr;
        state_->batch_conv_v_stash = nullptr;
        state_->batch_conv_attn_stash.clear();
        state_->batch_conv_mlp_stash.clear();
    }

    state_->host_slot_pages.assign(static_cast<std::size_t>(slots), {});
    state_->host_slot_pos.assign(static_cast<std::size_t>(total_slots), 0);
    state_->batch_sampler.init(k_vocab_unpadded, slots, max_rows, 0.0f, std::min(max_rows, 32),
                               kernels::head::pruned::k_max_top_k);
}

void Inkling2Runtime::init_batch_pool(const PoolConfig& cfg) {
    SEPPIA_CHECK(cfg.max_slots >= 1 && cfg.max_slots <= k_max_active_slots,
                 "inkling2::init_batch_pool: max_slots out of range");
    SEPPIA_CHECK(cfg.reserved_kv_pages >= 1, "inkling2::init_batch_pool: reserved_kv_pages < 1");

    state_->max_slots = cfg.max_slots;
    state_->checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
    state_->max_kv_pages = cfg.reserved_kv_pages;
    state_->max_pages_per_slot = cfg.reserved_kv_pages;
    state_->fitted_spec_verify_rows = std::clamp(cfg.max_spec_verify_rows, 0, 64);

    const int total_slots = state_->max_slots + state_->checkpoint_slots;
    if (total_slots > 1) {
        state_->reallocate_fixed(total_slots, stream_.get());
    }
    const int init_pages =
        cfg.initial_kv_pages > 0 ? std::min(cfg.reserved_kv_pages, cfg.initial_kv_pages)
                                 : cfg.reserved_kv_pages;
    const int fitted_ctx = std::min(cfg_.cap_ctx_tokens, init_pages * k_page_tokens);
    finalize_single_stream_graphs(fitted_ctx);
    allocate_batch_state(cfg);
    state_->mapped_kv_pages = state_->max_ctx_tokens / k_page_tokens;
    state_->batch_pool_initialized = true;
}

int Inkling2Runtime::grow_kv_pages(int target_pages) {
    const int clamped = std::clamp(target_pages, 1, std::max(1, state_->max_kv_pages));
    const int target_tokens = std::min(cfg_.cap_ctx_tokens, clamped * k_page_tokens);
    if (target_tokens > state_->max_ctx_tokens) {
        state_->map_ctx(target_tokens, stream_.get());
        cfg_.max_ctx_tokens = state_->max_ctx_tokens;
    }
    state_->mapped_kv_pages = state_->max_ctx_tokens / k_page_tokens;
    return state_->mapped_kv_pages;
}

int Inkling2Runtime::shrink_kv_pages(int target_pages) {
    const int clamped = std::clamp(target_pages, 1, std::max(1, state_->max_kv_pages));
    const int target_tokens = std::min(cfg_.cap_ctx_tokens, clamped * k_page_tokens);
    if (target_tokens < state_->max_ctx_tokens) {
        state_->shrink_ctx(target_tokens, stream_.get());
        cfg_.max_ctx_tokens = state_->max_ctx_tokens;
    }
    state_->mapped_kv_pages = state_->max_ctx_tokens / k_page_tokens;
    return state_->mapped_kv_pages;
}

void Inkling2Runtime::reset_slot(int32_t slot_id) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots, "inkling2::reset_slot: invalid slot");
    state_->reset_slot_state(slot_id, stream_.get());
    if (state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.reset_slot(slot_id, stream_.get());
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_pages.size()) {
        state_->host_slot_pages[static_cast<std::size_t>(slot_id)].clear();
    }
    if (static_cast<std::size_t>(slot_id) < state_->host_slot_pos.size()) {
        state_->host_slot_pos[static_cast<std::size_t>(slot_id)] = 0;
    }
}

void Inkling2Runtime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "inkling2::set_slot_pages: slot_id out of range");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= state_->max_pages_per_slot,
                 "inkling2::set_slot_pages: exceeds max_pages_per_slot");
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

void Inkling2Runtime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                         std::span<const int32_t> history_tokens) {
    if (!state_->batch_sampler.is_initialized()) return;
    state_->batch_sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void Inkling2Runtime::copy_slot(SlotRef dst_ref, SlotRef src_ref) {
    const int dst = resolve_phys_slot(*state_, dst_ref);
    const int src = resolve_phys_slot(*state_, src_ref);
    if (dst == src) return;
    Stream s = stream_.get();
    const std::size_t ring_b =
        static_cast<std::size_t>(state_->ring_slot_stride_elems) * sizeof(uint16_t);
    const std::size_t pos_b =
        static_cast<std::size_t>(state_->ring_pos_slot_stride_elems) * sizeof(int64_t);
    const std::size_t ckv_b =
        static_cast<std::size_t>(state_->conv_kv_slot_stride_elems) * sizeof(float);
    const std::size_t ch_b =
        static_cast<std::size_t>(state_->conv_h_slot_stride_elems) * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(state_->k_ring_at(0, dst), state_->k_ring_at(0, src), ring_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->v_ring_at(0, dst), state_->v_ring_at(0, src), ring_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->ring_pos_at(0, dst), state_->ring_pos_at(0, src), pos_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_k_at(0, dst), state_->conv_k_at(0, src), ckv_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_v_at(0, dst), state_->conv_v_at(0, src), ckv_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_attn_at(0, dst), state_->conv_attn_at(0, src), ch_b,
                               cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(state_->conv_mlp_at(0, dst), state_->conv_mlp_at(0, src), ch_b,
                               cudaMemcpyDeviceToDevice, s));
    if (state_->k_sink_full != nullptr) {
        const std::size_t sb =
            static_cast<std::size_t>(state_->seal_sink_slot_stride_elems) * sizeof(uint16_t);
        const std::size_t wb =
            static_cast<std::size_t>(state_->seal_win_slot_stride_elems) * sizeof(uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(state_->k_sink_at(0, dst), state_->k_sink_at(0, src), sb,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->v_sink_at(0, dst), state_->v_sink_at(0, src), sb,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->k_win_at(0, dst), state_->k_win_at(0, src), wb,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->v_win_at(0, dst), state_->v_win_at(0, src), wb,
                                   cudaMemcpyDeviceToDevice, s));
    }
    state_->host_slot_pos[static_cast<std::size_t>(dst)] =
        state_->host_slot_pos[static_cast<std::size_t>(src)];
    if (dst_ref.kind == SlotKind::active && src_ref.kind == SlotKind::active &&
        state_->batch_sampler.is_initialized()) {
        state_->batch_sampler.copy_slot(dst_ref.id, src_ref.id, s);
    }
}

SlotSampleResult Inkling2Runtime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                                     const uint32_t* bitmask_host,
                                                     int bitmask_stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "inkling2::sample_slot_logits: slot_id out of range");
    const float* logits_ptr =
        (state_->dev_batch_logits != nullptr && slot_id < state_->batch_logits_rows)
            ? (state_->dev_batch_logits +
               static_cast<std::size_t>(slot_id) * static_cast<std::size_t>(k_logits_stride))
            : scratch_->last_logits_dev;
    return state_->batch_sampler.sample_single_logits(slot_id, logits_ptr, k_logits_stride,
                                                      sampling, bitmask_host, bitmask_stride_words,
                                                      stream_.get());
}

std::size_t Inkling2Runtime::pack_pages(std::span<const int32_t> page_ids,
                                        std::optional<SlotRef> state_slot, void* dst_dev,
                                        std::size_t dst_cap_bytes, std::size_t byte_offset,
                                        Stream aux_stream) {
    const std::vector<cuda::DeviceSegment> segs =
        build_inkling2_pack_segments(*state_, page_ids, state_slot);
    const std::size_t total = cuda::total_segment_bytes(segs);
    if (dst_dev == nullptr || dst_cap_bytes == 0) return total;
    Stream s = aux_stream != nullptr ? aux_stream : stream_.get();
    return cuda::pack_segments_window(park_dma_, segs, dst_dev, dst_cap_bytes, byte_offset, s);
}

void Inkling2Runtime::unpack_pages(std::span<const int32_t> page_ids,
                                   std::optional<SlotRef> state_slot, const void* src_dev,
                                   std::size_t src_bytes, std::size_t byte_offset,
                                   Stream aux_stream) {
    const std::vector<cuda::DeviceSegment> segs =
        build_inkling2_pack_segments(*state_, page_ids, state_slot);
    Stream s = aux_stream != nullptr ? aux_stream : stream_.get();
    cuda::unpack_segments_window(park_dma_, segs, src_dev, src_bytes, byte_offset, s);
}

std::size_t Inkling2Runtime::measure_batch_scratch_bytes(int max_rows) {
    if (max_rows <= 0) return 4096;
    auto measure_one = [&](StepKind kind, StepHeadKind head_kind, int top_k, bool is_spec,
                           int rows) {
        nn::Ctx m = nn::Ctx::measure();
        BatchRequest dummy{};
        dummy.bucket_slots = (kind == StepKind::batch_solo) ? 1 : std::min(rows, state_->max_slots);
        dummy.verify_bucket_rows = is_spec ? rows : 0;
        dummy.active_slots = dummy.bucket_slots;
        dummy.total_rows = rows;
        StepGraphKey key{};
        key.kind = kind;
        key.head = head_kind;
        key.kv_format = state_->kv_format;
        key.bucket_slots = dummy.bucket_slots;
        key.rows = rows;
        key.top_k = top_k;
        key.solo_slot_id = (kind == StepKind::batch_solo) ? 0 : -1;
        key.record_taps = true;
        key.is_spec = is_spec;
        forward_step(m, key, &dummy);
        return m.total_bytes();
    };
    std::size_t peak = 4096;
    const int max_top_k = kernels::head::pruned::k_max_top_k;
    for (const auto& [hk, tk] : std::array<std::pair<StepHeadKind, int>, 4>{
             {{StepHeadKind::dense_logits, 0},
              {StepHeadKind::pruned_argmax, 1},
              {StepHeadKind::pruned_topk, max_top_k},
              {StepHeadKind::s8tc_q6k_topk, max_top_k}}}) {
        if (hk == StepHeadKind::s8tc_q6k_topk &&
            !dense::supports_s8tc_q6k_topk(weights_->unembed, max_rows, max_top_k)) {
            continue;
        }
        peak = std::max(peak, measure_one(StepKind::batch_solo, hk, tk, false, 1));
        peak = std::max(peak, measure_one(StepKind::batch_multi, hk, tk, false,
                                          std::min(max_rows, state_->max_slots)));
        if (max_rows > state_->max_slots) {
            peak = std::max(peak, measure_one(StepKind::batch_multi, hk, tk, true, max_rows));
        }
    }
    return peak;
}

BatchResult Inkling2Runtime::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "inkling2::step_batch: init_batch_pool not called");
    const int B = req.bucket_slots;
    const int R = req.verify_bucket_rows > 0 ? req.verify_bucket_rows : B;
    SEPPIA_CHECK(B >= 1 && B <= state_->max_slots && R >= B && R <= state_->batch_logits_rows,
                 "inkling2::step_batch: bucket dimensions out of range");

    Stream s = stream_.get();
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= B,
                 "inkling2::step_batch: active_slots out of range");

    const bool is_solo_c1 =
        (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
         !req.sampling.empty() && req.slots[0].slot_id >= 0 &&
         req.slots[0].slot_id < state_->max_slots && req.slots[0].draft_tokens == 0 &&
         req.slots[0].offset_rows == 0);

    BatchRequest effective_req = req;
    int exec_b = B;
    int exec_r = R;
    if (is_solo_c1) {
        effective_req.bucket_slots = 1;
        effective_req.verify_bucket_rows = 0;
        effective_req.total_rows = 1;
        exec_b = 1;
        exec_r = 1;
    }

    const bool supports_s8tc_q6k = dense::supports_s8tc_q6k_topk(weights_->unembed, exec_r, 1);
    const models::SamplerGraphKey sk = state_->batch_sampler.select_graph_key(
        effective_req, pruned_unembed_.ready, supports_s8tc_q6k);
    const StepGraphKey key{
        .kind = is_solo_c1 ? StepKind::batch_solo : StepKind::batch_multi,
        .head = head_kind_from_sampler(sk),
        .kv_format = state_->kv_format,
        .bucket_slots = exec_b,
        .rows = exec_r,
        .top_k = static_cast<int>(sk.pruned_top_k),
        .solo_slot_id = is_solo_c1 ? req.slots[0].slot_id : -1,
        .max_ctx_tokens = state_->max_ctx_tokens,
        .history = false,
        .record_taps = effective_req.record_taps,
        .has_modifiers = sk.has_modifiers,
        .has_bitmask = sk.has_bitmask,
        .is_spec = effective_req.is_spec_verify(),
        .pruned_ws = pruned_unembed_.ready ? pruned_unembed_.ws.scratch : nullptr,
    };

    const bool needs_sampler_softcap =
        sk.head_path == models::HeadPath::pruned_topk ||
        (sk.head_path == models::HeadPath::s8tc_q6k_topk && sk.pruned_top_k > 1);
    std::array<SlotSampling, k_max_active_slots> softcapped_sampling{};
    BatchRequest stage_req = effective_req;
    if (needs_sampler_softcap && effective_req.active_slots > 0) {
        for (int b = 0; b < effective_req.active_slots; ++b) {
            SlotSampling ss = effective_req.sampling[static_cast<std::size_t>(b)];
            if (ss.params.softcap <= 0.0f) ss.params.softcap = k_batch_logit_softcap;
            softcapped_sampling[static_cast<std::size_t>(b)] = ss;
        }
        stage_req.sampling = std::span<const SlotSampling>(
            softcapped_sampling.data(), static_cast<std::size_t>(effective_req.active_slots));
    }
    state_->batch_sampler.stage_request(stage_req, s);

    if (is_solo_c1) {
        state_->host_batch_tokens_pinned[0] = static_cast<int64_t>(req.slots[0].token_id);
        state_->host_batch_tokens_pinned[1] = static_cast<int64_t>(req.slots[0].seq_tokens);
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, &state_->host_batch_tokens_pinned[0],
                                   sizeof(int64_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_pos, &state_->host_batch_tokens_pinned[1],
                                   sizeof(int64_t), cudaMemcpyHostToDevice, s));
    } else {
        std::memset(state_->host_batch_tokens_pinned, 0,
                    static_cast<std::size_t>(exec_r) * sizeof(int64_t));
        for (int b = 0; b < req.active_slots; ++b) {
            const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            if (si.slot_id < 0) continue;
            state_->host_batch_tokens_pinned[si.offset_rows] = static_cast<int64_t>(si.token_id);
            const int draft_base = si.offset_rows - b;
            for (int j = 0; j < si.draft_tokens; ++j) {
                state_->host_batch_tokens_pinned[si.offset_rows + 1 + j] =
                    static_cast<int64_t>(
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + j)]);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                                   static_cast<std::size_t>(exec_r) * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, s));
    }

    perf::GraphStats& gate =
        effective_req.is_spec_verify() ? perf::state().spec_graph : perf::state().decode_graph;
    const model::GraphCaptureResult replay =
        run_step_graph(key, effective_req.allow_graph, &effective_req, nullptr, &gate);

    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        if (si.slot_id >= 0 && si.new_page_id >= 0 && si.new_logical_page >= 0 &&
            si.new_logical_page < state_->max_pages_per_slot) {
            auto& pages = state_->host_slot_pages[static_cast<std::size_t>(si.slot_id)];
            if (static_cast<int>(pages.size()) <= si.new_logical_page) {
                pages.resize(static_cast<std::size_t>(si.new_logical_page + 1), -1);
            }
            pages[static_cast<std::size_t>(si.new_logical_page)] = si.new_page_id;
        }
    }

    const float* const logits_for_logprobs =
        (sk.head_path == models::HeadPath::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult res = state_->batch_sampler.download_and_commit(
        effective_req, s, logits_for_logprobs, k_logits_stride);
    res.was_graph_capture = (replay.status == model::GraphReplay::captured);
    if (key.record_taps && state_->dev_batch_taps != nullptr) {
        res.verified_taps_bf16_dev = state_->dev_batch_taps;
        res.tap_row_stride_elems = k_num_taps * k_hidden;
    }
    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        const int acc = b < static_cast<int>(res.slot_accepted_tokens.size())
                            ? res.slot_accepted_tokens[static_cast<std::size_t>(b)]
                            : 0;
        if (si.slot_id >= 0 && acc > 0) {
            state_->host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
        }
    }
    return res;
}

}  // namespace seppia::models::inkling2
