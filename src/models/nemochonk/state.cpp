#include "models/nemochonk/state.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "models/common/weight_helpers.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

void grow_and_zero_heap(cuda::Heap& heap, void* base, std::size_t target_bytes,
                        std::size_t chunk_bytes, Stream stream,
                        cuda::VmmReservoir* reservoir = nullptr) {
    if (heap.is_fallback() || target_bytes <= heap.mapped_bytes()) return;
    const std::size_t prev = heap.mapped_bytes();
    cuda::vmm_grow_elastic(heap, target_bytes, reservoir, chunk_bytes);
    if (heap.mapped_bytes() > prev) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(base) + prev, 0,
                                   heap.mapped_bytes() - prev, stream));
    }
}

}  // namespace

bool Weights::set_moe_cache_slots(int target_slots, Stream stream,
                                  cuda::VmmReservoir* reservoir) {
    if (moe_cache_planes.empty() || moe_cache_max_slots <= 0) return false;
    target_slots = std::clamp(target_slots, moe_cache_floor_slots, moe_cache_max_slots);
    if (target_slots == moe_cache_live_slots) return false;

    auto any_active = [&]() noexcept {
        for (const LayerWeights& lw : layers) {
            if (lw.moe.cache.active()) return true;
        }
        return false;
    };
    const bool was_active = any_active();

    if (target_slots < moe_cache_live_slots) {
        for (LayerWeights& lw : layers) {
            if (lw.moe.cache.is_backed()) {
                const int lt = std::min(target_slots, lw.moe.cache.slots);
                kernels::moe::cache::resize(lw.moe.cache, lt, static_cast<cudaStream_t>(stream));
            }
        }
        cuda::sync_setup(stream);
        for (MoeCachePlane& mp : moe_cache_planes) {
            const int pt = mp.max_slots > 0 ? std::min(target_slots, mp.max_slots) : target_slots;
            const std::size_t keep_slots = static_cast<std::size_t>(mp.fetch_scratch_slots + pt);
            (void)cuda::vmm_shrink_elastic(mp.heap, keep_slots * mp.stride_bytes, nullptr,
                                           reservoir);
        }
        moe_cache_live_slots = target_slots;
    } else {
        std::size_t grown = 0;
        try {
            for (; grown < moe_cache_planes.size(); ++grown) {
                MoeCachePlane& mp = moe_cache_planes[grown];
                const int pt =
                    mp.max_slots > 0 ? std::min(target_slots, mp.max_slots) : target_slots;
                const std::size_t total_slots =
                    static_cast<std::size_t>(mp.fetch_scratch_slots + pt);
                cuda::vmm_grow_elastic(mp.heap, total_slots * mp.stride_bytes, reservoir,
                                       mp.chunk_bytes);
            }
        } catch (...) {
            for (std::size_t i = 0; i < grown; ++i) {
                MoeCachePlane& mp = moe_cache_planes[i];
                const int prev_pt = mp.max_slots > 0
                                        ? std::min(moe_cache_live_slots, mp.max_slots)
                                        : moe_cache_live_slots;
                const std::size_t prev_slots =
                    static_cast<std::size_t>(mp.fetch_scratch_slots + prev_pt);
                mp.heap.shrink(prev_slots * mp.stride_bytes);
            }
            return false;
        }
        for (LayerWeights& lw : layers) {
            if (lw.moe.cache.is_backed()) {
                const int lt = std::min(target_slots, lw.moe.cache.slots);
                kernels::moe::cache::resize(lw.moe.cache, lt, static_cast<cudaStream_t>(stream));
            }
        }
        moe_cache_live_slots = target_slots;
    }
    return was_active != any_active();
}

std::size_t slot_gdp_bytes(const ArchConfig& arch) noexcept {
    return gdp_state_bytes(arch.schedule.num_gdp, arch.base.gdn_k_heads, arch.base.gdn_head_dim,
                           arch.gdp_v_head_dim, arch.base.gdn_conv_k, arch.num_householder);
}

void clear_slot_gdp_state(State& st, const ArchConfig& arch, int slot_id, Stream stream) {
    if (st.num_gdp <= 0 || slot_id < 0) return;
    const std::size_t conv_bytes =
        gdp_conv_layer_elems(arch.base.gdn_k_heads, arch.base.gdn_head_dim, arch.gdp_v_head_dim,
                             arch.base.gdn_conv_k, arch.num_householder) *
        sizeof(float);
    const std::size_t rec_bytes =
        gdp_rec_layer_elems(arch.base.gdn_k_heads, arch.base.gdn_head_dim, arch.gdp_v_head_dim) *
        sizeof(float);
    for (int g = 0; g < st.num_gdp; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        float* cptr = st.gdp_conv[gi] + static_cast<int64_t>(slot_id) * st.gdp_conv_slot_stride;
        CUDA_CHECK(cudaMemsetAsync(cptr, 0, conv_bytes, stream));
        float* rptr = st.gdp_rec[gi] + static_cast<int64_t>(slot_id) * st.gdp_rec_slot_stride;
        CUDA_CHECK(cudaMemsetAsync(rptr, 0, rec_bytes, stream));
    }
}

void copy_slot_gdp_state(State& st, const ArchConfig& arch, int dst_slot, int src_slot,
                         Stream stream) {
    if (st.num_gdp <= 0 || dst_slot < 0 || src_slot < 0 || dst_slot == src_slot) return;
    const std::size_t conv_bytes =
        gdp_conv_layer_elems(arch.base.gdn_k_heads, arch.base.gdn_head_dim, arch.gdp_v_head_dim,
                             arch.base.gdn_conv_k, arch.num_householder) *
        sizeof(float);
    const std::size_t rec_bytes =
        gdp_rec_layer_elems(arch.base.gdn_k_heads, arch.base.gdn_head_dim, arch.gdp_v_head_dim) *
        sizeof(float);
    for (int g = 0; g < st.num_gdp; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const float* csrc =
            st.gdp_conv[gi] + static_cast<int64_t>(src_slot) * st.gdp_conv_slot_stride;
        float* cdst = st.gdp_conv[gi] + static_cast<int64_t>(dst_slot) * st.gdp_conv_slot_stride;
        CUDA_CHECK(cudaMemcpyAsync(cdst, csrc, conv_bytes, cudaMemcpyDeviceToDevice, stream));
        const float* rsrc =
            st.gdp_rec[gi] + static_cast<int64_t>(src_slot) * st.gdp_rec_slot_stride;
        float* rdst = st.gdp_rec[gi] + static_cast<int64_t>(dst_slot) * st.gdp_rec_slot_stride;
        CUDA_CHECK(cudaMemcpyAsync(rdst, rsrc, rec_bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void NemochonkRuntime::flush_pending_gdp_if_needed(Stream s) {
    State& st = *state_;
    if (!st.pending_gdp.solo_active && !st.pending_gdp.batch_active) return;
    const ArchConfig& arch = weights_->arch;
    const kernels_nc::GdpShape gshape{
        .heads = model_.gdn_k_heads,
        .qk_dim = model_.gdn_head_dim,
        .v_dim = arch.gdp_v_head_dim,
        .num_updates = arch.num_householder,
        .conv_k = model_.gdn_conv_k,
        .rms_eps = model_.rms_norm_eps,
        .decay_min = arch.gdp_decay_min,
    };
    if (st.pending_gdp.solo_active) {
        CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_tree_commit, &st.pending_gdp.solo_commit,
                                   sizeof(kernels::TreeCommit), cudaMemcpyHostToDevice, s));
        kernels_nc::gdp_commit_all_layers(st.dev_gdp_commit_descs, st.num_gdp,
                                          st.dev_flush_tree_commit, gshape, s);
        st.pending_gdp.solo_active = false;
    }
    if (st.pending_gdp.batch_active) {
        const int bs = st.pending_gdp.batch_bucket_slots;
        CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_slots, st.pending_gdp.batch_slots.data(),
                                   static_cast<std::size_t>(bs) * sizeof(kernels::SlotInput),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_accepted, st.pending_gdp.batch_accepted.data(),
                                   static_cast<std::size_t>(bs) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_commits, st.pending_gdp.batch_commits.data(),
                                   static_cast<std::size_t>(bs) * sizeof(kernels::SlotTreeCommit),
                                   cudaMemcpyHostToDevice, s));
        kernels_nc::gdp_commit_slots_all_layers(st.dev_gdp_commit_descs, st.num_gdp,
                                                st.dev_flush_slots, st.dev_flush_accepted,
                                                st.dev_flush_commits, bs, gshape, s);
        st.pending_gdp.batch_active = false;
    }
}

void NemochonkRuntime::allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                                           int initial_kv_pages, int checkpoint_slots,
                                           int max_verify_rows) {
    State& st = *state_;
    const ArchConfig& arch = weights_->arch;
    const kv::Format fmt = require_kv_format(cfg_.profile.precision.kv);
    const int pt = kernels::attn::k_kv_page_tokens;

    st.kv_fmt = fmt;
    st.num_dsa = arch.schedule.num_dsa;
    st.num_gdp = arch.schedule.num_gdp;
    st.max_slots = std::max(1, max_slots);
    st.checkpoint_slots = std::max(0, checkpoint_slots);
    const int total_slots = st.max_slots + st.checkpoint_slots;

    const int res_pages = std::max(1, reserved_kv_pages);
    const int init_pages = std::clamp(initial_kv_pages > 0 ? initial_kv_pages : res_pages, 1, res_pages);
    st.max_kv_pages = res_pages;
    st.mapped_kv_pages = init_pages;
    st.max_ctx = std::max(max_ctx_tokens, res_pages * pt);
    st.mapped_ctx = init_pages * pt;
    st.init_mapped_ctx = st.mapped_ctx;
    st.max_pages_per_slot = math::ceil_div(st.max_ctx, pt);
    st.kv_grow_active = cfg_.kv_grow && cuda::vmm_supported() && (init_pages < res_pages);

    const KvLayerBytes page_b = single_layer_kv_bytes(fmt, pt, model_);
    st.kv_k_page_stride = static_cast<int64_t>(page_b.k);
    st.kv_v_page_stride = static_cast<int64_t>(page_b.v);
    st.kv_aux_page_stride = static_cast<int64_t>(page_b.aux);

    const std::size_t res_k_bytes = static_cast<std::size_t>(res_pages) * page_b.k;
    const std::size_t res_v_bytes = static_cast<std::size_t>(res_pages) * page_b.v;
    const std::size_t res_aux_bytes = static_cast<std::size_t>(res_pages) * page_b.aux;
    const std::size_t res_idx_bytes = static_cast<std::size_t>(res_pages) * page_b.pool;

    const std::size_t init_k_bytes = static_cast<std::size_t>(init_pages) * page_b.k;
    const std::size_t init_v_bytes = static_cast<std::size_t>(init_pages) * page_b.v;
    const std::size_t init_aux_bytes = static_cast<std::size_t>(init_pages) * page_b.aux;
    const std::size_t init_idx_bytes = static_cast<std::size_t>(init_pages) * page_b.pool;

    auto init_heap = [&](cuda::Heap& h, std::size_t res_b, std::size_t init_b) -> void* {
        if (res_b == 0) return nullptr;
        h = cuda::vmm_supported() ? cuda::Heap{} : cuda::Heap::make_fallback();
        if (!h.is_fallback()) {
            h.reserve(res_b);
            const std::size_t chunk = std::max<std::size_t>(h.granularity_bytes(), std::size_t{2} << 20);
            h.grow(init_b, chunk);
            CUDA_CHECK(cudaMemsetAsync(h.base(), 0, h.mapped_bytes(), stream_.get()));
            return h.base();
        }
        void* p = h.alloc(res_b, k_align);
        CUDA_CHECK(cudaMemsetAsync(p, 0, res_b, stream_.get()));
        return p;
    };

    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        st.kv_k[fi] = init_heap(st.kv_k_heaps[fi], res_k_bytes, init_k_bytes);
        st.kv_v[fi] = init_heap(st.kv_v_heaps[fi], res_v_bytes, init_v_bytes);
        st.kv_aux[fi] = init_heap(st.kv_aux_heaps[fi], res_aux_bytes, init_aux_bytes);
        st.idx_k_pool[fi] =
            static_cast<uint8_t*>(init_heap(st.idx_pool_heaps[fi], res_idx_bytes, init_idx_bytes));
    }

    if (kv::is_sealed(fmt) && st.num_dsa > 0) {
        const std::size_t sink_b = kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim);
        const std::size_t win_b = kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim);
        st.sink_slot_stride = static_cast<int64_t>(math::align_up(sink_b, k_align));
        st.win_slot_stride = static_cast<int64_t>(math::align_up(win_b, k_align));
        const std::size_t total_fixed =
            static_cast<std::size_t>(st.num_dsa) * 2u *
            (static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.sink_slot_stride) +
             static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.win_slot_stride));
        st.kv_fixed_arena = cuda::Arena(total_fixed);
        CUDA_CHECK(cudaMemsetAsync(st.kv_fixed_arena.data(), 0, total_fixed, stream_.get()));
        auto* p = static_cast<std::byte*>(st.kv_fixed_arena.data());
        for (int f = 0; f < st.num_dsa; ++f) {
            const std::size_t sb =
                static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.sink_slot_stride);
            const std::size_t wb =
                static_cast<std::size_t>(total_slots) * static_cast<std::size_t>(st.win_slot_stride);
            st.kv_k_sink[f] = p; p += sb;
            st.kv_v_sink[f] = p; p += sb;
            st.kv_k_win[f] = p; p += wb;
            st.kv_v_win[f] = p; p += wb;
        }
    }

    if (st.num_gdp > 0) {
        cuda::clear_l2_access_window(stream_.get());
        st.l2_persist.reset();
        st.gdp_rec_slot0_base = nullptr;
        st.gdp_rec_slot0_bytes = 0;

        const std::size_t conv_elems =
            gdp_conv_layer_elems(model_.gdn_k_heads, model_.gdn_head_dim, arch.gdp_v_head_dim,
                                 model_.gdn_conv_k, arch.num_householder);
        const std::size_t rec_elems =
            gdp_rec_layer_elems(model_.gdn_k_heads, model_.gdn_head_dim, arch.gdp_v_head_dim);
        const std::size_t rec_layer_stride =
            math::align_up(rec_elems * sizeof(float), k_align) / sizeof(float);
        st.gdp_conv_slot_stride =
            static_cast<int64_t>(math::align_up(conv_elems * sizeof(float), k_align) / sizeof(float));
        st.gdp_rec_slot_stride =
            static_cast<int64_t>(static_cast<std::size_t>(st.num_gdp) * rec_layer_stride);

        const std::size_t conv_layer_bytes =
            static_cast<std::size_t>(total_slots) *
            static_cast<std::size_t>(st.gdp_conv_slot_stride) * sizeof(float);
        const std::size_t rec_slot_bytes =
            static_cast<std::size_t>(st.gdp_rec_slot_stride) * sizeof(float);
        const std::size_t gdp_total =
            static_cast<std::size_t>(total_slots) * rec_slot_bytes +
            static_cast<std::size_t>(st.num_gdp) * conv_layer_bytes;
        st.gdp_arena = cuda::Arena(gdp_total);
        CUDA_CHECK(cudaMemsetAsync(st.gdp_arena.data(), 0, gdp_total, stream_.get()));

        st.gdp_rec.resize(static_cast<std::size_t>(st.num_gdp));
        st.gdp_conv.resize(static_cast<std::size_t>(st.num_gdp));
        auto* p = static_cast<std::byte*>(st.gdp_arena.data());
        st.gdp_rec_slot0_base = p;
        st.gdp_rec_slot0_bytes = rec_slot_bytes;
        for (int g = 0; g < st.num_gdp; ++g) {
            st.gdp_rec[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(p) + static_cast<std::size_t>(g) * rec_layer_stride;
        }
        p += static_cast<std::size_t>(total_slots) * rec_slot_bytes;
        for (int g = 0; g < st.num_gdp; ++g) {
            st.gdp_conv[static_cast<std::size_t>(g)] = reinterpret_cast<float*>(p);
            p += conv_layer_bytes;
        }

        const std::size_t per_slot_gdp_bytes =
            rec_slot_bytes + static_cast<std::size_t>(st.num_gdp) *
                                 static_cast<std::size_t>(st.gdp_conv_slot_stride) * sizeof(float);
        if (cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state &&
            st.gdp_rec_slot0_base != nullptr && st.gdp_rec_slot0_bytes > 0 &&
            cfg_.facts.persisting_l2_max_bytes > 0 &&
            per_slot_gdp_bytes * 10u <= cfg_.facts.l2_bytes * 9u) {
            const std::size_t max_win = cfg_.facts.access_policy_max_window_bytes > 0
                                            ? cfg_.facts.access_policy_max_window_bytes
                                            : st.gdp_rec_slot0_bytes;
            const std::size_t win_bytes = std::min(st.gdp_rec_slot0_bytes, max_win);
            const std::size_t part_bytes =
                std::min(win_bytes, cfg_.facts.persisting_l2_max_bytes);
            if (part_bytes > 0 && win_bytes > 0) {
                st.l2_persist = cuda::L2PersistPartition(part_bytes);
                const float hit_ratio =
                    std::min(1.0f, static_cast<float>(part_bytes) / static_cast<float>(win_bytes));
                const cuda::L2WindowSpec spec{
                    .base_ptr = st.gdp_rec_slot0_base,
                    .num_bytes = win_bytes,
                    .hit_ratio = hit_ratio,
                    .hit_prop = cudaAccessPropertyPersisting,
                    .miss_prop = cudaAccessPropertyStreaming,
                };
                if (cuda::apply_l2_access_window(stream_.get(), spec)) {
                    perf::state().l2_persist.hit(true);
                } else {
                    st.l2_persist.reset();
                    perf::state().l2_persist.hit(false, "apply_failed", true);
                }
            }
        } else if (cfg_.profile.precision.paths.l2_persist != gpu::L2PersistMode::active_state) {
            perf::state().l2_persist.hit(false, "disabled by profile", false);
        } else if (per_slot_gdp_bytes * 10u > cfg_.facts.l2_bytes * 9u) {
            perf::state().l2_persist.hit(false, "state exceeds L2", false);
        } else {
            perf::state().l2_persist.hit(false, "unavailable", false);
        }

        st.gdp_stash_max_rows = k_max_step_rows;
        const int ch = gdp_channels(model_.gdn_k_heads, model_.gdn_head_dim, arch.gdp_v_head_dim,
                                    arch.num_householder);
        const std::size_t cin_b = math::align_up(
            static_cast<std::size_t>(st.gdp_stash_max_rows) * ch * sizeof(uint16_t), k_align);
        const std::size_t a_b = math::align_up(
            static_cast<std::size_t>(st.gdp_stash_max_rows) * model_.gdn_k_heads * sizeof(uint16_t),
            k_align);
        const std::size_t b_b = math::align_up(
            static_cast<std::size_t>(st.gdp_stash_max_rows) * arch.num_householder *
                model_.gdn_k_heads * sizeof(uint16_t),
            k_align);
        const std::size_t desc_b = math::align_up(
            static_cast<std::size_t>(st.num_gdp) * sizeof(kernels_nc::GdpCommitLayerDesc), k_align);
        const std::size_t stash_total =
            static_cast<std::size_t>(st.num_gdp) * (cin_b + a_b + b_b) + desc_b +
            math::align_up(sizeof(kernels::TreeCommit), k_align) +
            math::align_up(k_max_active_slots * sizeof(kernels::SlotInput), k_align) +
            math::align_up(k_max_active_slots * sizeof(int32_t), k_align) +
            math::align_up(k_max_active_slots * sizeof(kernels::SlotTreeCommit), k_align);
        st.gdp_stash_arena = cuda::Arena(stash_total);
        CUDA_CHECK(cudaMemsetAsync(st.gdp_stash_arena.data(), 0, stash_total, stream_.get()));

        auto* sp = static_cast<std::byte*>(st.gdp_stash_arena.data());
        st.gdp_conv_in_stash.resize(static_cast<std::size_t>(st.num_gdp));
        st.gdp_a_stash.resize(static_cast<std::size_t>(st.num_gdp));
        st.gdp_b_stash.resize(static_cast<std::size_t>(st.num_gdp));
        for (int g = 0; g < st.num_gdp; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            st.gdp_conv_in_stash[gi] = reinterpret_cast<__nv_bfloat16*>(sp); sp += cin_b;
            st.gdp_a_stash[gi] = reinterpret_cast<__nv_bfloat16*>(sp); sp += a_b;
            st.gdp_b_stash[gi] = reinterpret_cast<__nv_bfloat16*>(sp); sp += b_b;
        }
        st.dev_gdp_commit_descs = reinterpret_cast<kernels_nc::GdpCommitLayerDesc*>(sp);
        sp += desc_b;
        st.dev_flush_tree_commit = reinterpret_cast<kernels::TreeCommit*>(sp);
        sp += math::align_up(sizeof(kernels::TreeCommit), k_align);
        st.dev_flush_slots = reinterpret_cast<kernels::SlotInput*>(sp);
        sp += math::align_up(k_max_active_slots * sizeof(kernels::SlotInput), k_align);
        st.dev_flush_accepted = reinterpret_cast<int32_t*>(sp);
        sp += math::align_up(k_max_active_slots * sizeof(int32_t), k_align);
        st.dev_flush_commits = reinterpret_cast<kernels::SlotTreeCommit*>(sp);

        std::vector<kernels_nc::GdpCommitLayerDesc> h_descs(
            static_cast<std::size_t>(st.num_gdp));
        for (const LayerWeights& lw : weights_->layers) {
            if (lw.mixer != MixerKind::gdp) continue;
            const auto gi = static_cast<std::size_t>(lw.gdp_index);
            h_descs[gi] = kernels_nc::GdpCommitLayerDesc{
                .a_stash = st.gdp_a_stash[gi],
                .b_stash = st.gdp_b_stash[gi],
                .conv_in_stash = st.gdp_conv_in_stash[gi],
                .conv_w = lw.gdp.conv_w,
                .neg_exp_a = lw.gdp.neg_exp_a,
                .dt_bias = lw.gdp.dt_bias,
                .conv_state = st.gdp_conv[gi],
                .rec_state = st.gdp_rec[gi],
                .conv_slot_stride_elems = st.gdp_conv_slot_stride,
                .rec_slot_stride_elems = st.gdp_rec_slot_stride,
                .a_stride = model_.gdn_k_heads,
                .b_stride = arch.num_householder * model_.gdn_k_heads,
            };
        }
        CUDA_CHECK(cudaMemcpyAsync(st.dev_gdp_commit_descs, h_descs.data(),
                                   h_descs.size() * sizeof(kernels_nc::GdpCommitLayerDesc),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }

    {
        st.host_slot_pages.assign(static_cast<std::size_t>(st.max_slots), {});
        st.host_slot_pos.assign(static_cast<std::size_t>(st.max_slots), 0);
        st.prev_chunk_last_pos.assign(static_cast<std::size_t>(st.max_slots), -1);

        Bump mb;
        const std::size_t bt_off = model::bump_offset(
            mb, static_cast<std::size_t>(st.max_slots) *
                    static_cast<std::size_t>(st.max_pages_per_slot) * sizeof(int32_t));
        const std::size_t btok_off = model::bump_offset(mb, k_max_step_rows * sizeof(int32_t));
        const std::size_t bsl_off =
            model::bump_offset(mb, k_max_active_slots * sizeof(kernels::SlotInput));
        const int bl_rows =
            st.max_slots > 1
                ? std::clamp(std::max({st.max_slots, max_verify_rows, k_max_decode_m}),
                             k_max_decode_m, k_max_step_rows)
                : k_max_decode_m;
        const std::size_t blog_off = model::bump_offset(
            mb, static_cast<std::size_t>(bl_rows) * static_cast<std::size_t>(model_.vocab_size) *
                    sizeof(float));
        st.slot_meta_arena = cuda::Arena(mb.offset);
        CUDA_CHECK(cudaMemsetAsync(st.slot_meta_arena.data(), 0, mb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(st.slot_meta_arena.data());
        st.dev_block_tables = reinterpret_cast<int32_t*>(base + bt_off);
        st.dev_batch_tokens = reinterpret_cast<int32_t*>(base + btok_off);
        st.dev_batch_slots = reinterpret_cast<kernels::SlotInput*>(base + bsl_off);
        st.dev_batch_logits = reinterpret_cast<float*>(base + blog_off);
        st.batch_logits_rows = bl_rows;
    }

    {
        const int v = model_.vocab_size;
        st.bitmask_words = math::ceil_div(v, 32);
        st.bitmask_stride_words = math::align_up(st.bitmask_words, 8);
        const auto head_ws = kernels::head::workspace_bytes(k_max_step_rows);
        st.head_scratch_bytes = std::max<std::size_t>(head_ws.scratch_bytes, 4096);
        st.head_counter_bytes = std::max<std::size_t>(head_ws.counter_bytes, 256);

        kernels::moe::Shape mshape{
            .hidden = arch.moe_latent_dim,
            .inter = arch.moe_inter_size,
            .experts = model_.experts,
            .top_k = model_.top_k,
            .act = kernels::moe::MoeAct::squared_relu_tanh,
            .act_clamp = arch.act_clamp,
        };
        const int moe_prefill_cap =
            weights_->moe_host_layers > 0 ? (cfg_.profile.prefill_chunk_tokens * 4)
                                          : cfg_.profile.prefill_chunk_tokens;
        const auto moe_ws = kernels::moe::workspace_bytes(
            nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths), k_max_step_rows,
            std::max(moe_prefill_cap, k_max_step_rows), mshape);
        st.moe_scratch_bytes = std::max<std::size_t>(moe_ws.scratch_bytes, 4096);
        st.moe_counter_bytes = std::max<std::size_t>(moe_ws.counter_bytes, 256);
        const auto rws = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths,
            std::max({k_max_decode_m, k_spill_max_decode_rows, k_max_step_rows}), model_.experts);
        st.router_scratch_bytes = std::max<std::size_t>(rws.scratch_bytes, 4096);
        st.router_counter_bytes = std::max<std::size_t>(rws.counter_bytes, 256);

        Bump fb;
        const std::size_t in_off = model::bump_offset(fb, sizeof(StepInDev));
        const std::size_t emb_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t yf_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t prev_h_off =
            model::bump_offset(fb, static_cast<std::size_t>(st.max_slots) * model_.hidden *
                                       sizeof(uint16_t));
        const std::size_t log_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) * v * sizeof(float));
        const std::size_t arg_off = model::bump_offset(fb, k_max_step_rows * sizeof(int32_t));
        const std::size_t topk_id_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       kernels::head::pruned::k_max_top_k * sizeof(int32_t));
        const std::size_t topk_val_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_step_rows) *
                                       kernels::head::pruned::k_max_top_k * sizeof(float));
        const std::size_t acc_off = model::bump_offset(fb, sizeof(kernels::head::AcceptResult));
        const std::size_t hws_off = model::bump_offset(fb, st.head_scratch_bytes);
        const std::size_t hcnt_off = model::bump_offset(fb, st.head_counter_bytes);
        const std::size_t vprob_off =
            model::bump_offset(fb, static_cast<std::size_t>(k_max_decode_m) * v * sizeof(float));
        const std::size_t vres_off =
            model::bump_offset(fb, static_cast<std::size_t>(v) * sizeof(float));
        const std::size_t prop_off = model::bump_offset(fb, k_max_decode_m * sizeof(int32_t));
        const std::size_t bm_off = model::bump_offset(
            fb, static_cast<std::size_t>(k_max_decode_m) * st.bitmask_stride_words * sizeof(uint32_t));
        const std::size_t pen_off = model::bump_offset(fb, penalty_dev_bytes(v));
        const std::size_t mws_off = model::bump_offset(fb, st.moe_scratch_bytes);
        const std::size_t mcnt_off = model::bump_offset(fb, st.moe_counter_bytes);
        const std::size_t rws_off = model::bump_offset(fb, st.router_scratch_bytes);
        const std::size_t rcnt_off = model::bump_offset(fb, st.router_counter_bytes);

        st.fixed_io_arena = cuda::Arena(fb.offset);
        CUDA_CHECK(cudaMemsetAsync(st.fixed_io_arena.data(), 0, fb.offset, stream_.get()));
        auto* base = static_cast<std::byte*>(st.fixed_io_arena.data());
        st.step_in_dev = reinterpret_cast<StepInDev*>(base + in_off);
        st.dev_embed_stage = reinterpret_cast<__nv_bfloat16*>(base + emb_off);
        st.dev_y_final = reinterpret_cast<__nv_bfloat16*>(base + yf_off);
        st.prev_chunk_last_h = reinterpret_cast<__nv_bfloat16*>(base + prev_h_off);
        st.dev_logits = reinterpret_cast<float*>(base + log_off);
        st.dev_argmax = reinterpret_cast<int32_t*>(base + arg_off);
        st.dev_topk_ids = reinterpret_cast<int32_t*>(base + topk_id_off);
        st.dev_topk_vals = reinterpret_cast<float*>(base + topk_val_off);
        st.dev_accept = reinterpret_cast<kernels::head::AcceptResult*>(base + acc_off);
        st.head_scratch = base + hws_off;
        st.head_counters = reinterpret_cast<uint32_t*>(base + hcnt_off);
        st.verify_probs = reinterpret_cast<float*>(base + vprob_off);
        st.verify_resid = reinterpret_cast<float*>(base + vres_off);
        st.dev_prop_tokens = reinterpret_cast<int32_t*>(base + prop_off);
        st.dev_bitmask = reinterpret_cast<uint32_t*>(base + bm_off);
        bind_penalty_dev(base + pen_off, v, st.penalty_buf);
        st.moe_scratch = base + mws_off;
        st.moe_counters = reinterpret_cast<uint32_t*>(base + mcnt_off);
        st.router_scratch = base + rws_off;
        st.router_counters = reinterpret_cast<uint32_t*>(base + rcnt_off);

        st.step_io.allocate(false);

        const std::size_t pinned_bytes =
            math::align_up(sizeof(int32_t) * k_max_step_rows, k_align) +
            math::align_up(sizeof(int32_t) * k_max_step_rows, k_align) +
            math::align_up(sizeof(int32_t) * 2u, k_align) +
            math::align_up(sizeof(kernels::head::AcceptResult), k_align) +
            math::align_up(static_cast<std::size_t>(k_max_decode_m) * st.bitmask_stride_words *
                               sizeof(uint32_t),
                           k_align) +
            penalty_host_bytes();
        auto pinned_opt = cuda::try_pin(pinned_bytes);
        SEPPIA_CHECK(pinned_opt.has_value(),
                     "nemochonk::allocate_state_core: failed to pin host IO buffer");
        st.io_pinned = std::move(*pinned_opt);
        auto* hp = static_cast<std::byte*>(st.io_pinned.data());
        st.host_out_token_pinned = reinterpret_cast<int32_t*>(hp);
        hp += math::align_up(sizeof(int32_t) * k_max_step_rows, k_align);
        st.host_batch_tokens_pinned = reinterpret_cast<int32_t*>(hp);
        hp += math::align_up(sizeof(int32_t) * k_max_step_rows, k_align);
        st.host_special_ids_pinned = reinterpret_cast<int32_t*>(hp);
        hp += math::align_up(sizeof(int32_t) * 2u, k_align);
        st.host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(hp);
        hp += math::align_up(sizeof(kernels::head::AcceptResult), k_align);
        st.host_bitmask_pinned = reinterpret_cast<uint32_t*>(hp);
        hp += math::align_up(static_cast<std::size_t>(k_max_decode_m) * st.bitmask_stride_words *
                                 sizeof(uint32_t),
                             k_align);
        bind_penalty_host(hp, st.penalty_buf);
    }

    st.batch_sampler.init(model_.vocab_size, st.max_slots, st.batch_logits_rows, 0.0f,
                          kernels::head::pruned::k_max_batch_rows,
                          kernels::head::pruned::k_max_top_k);
    if (cfg_.use_pruned_unembed && model::PrunedHead::supports(weights_->lm_head)) {
        (void)st.pruned_unembed.init(weights_->lm_head, model_.vocab_size, cfg_.facts,
                                     stream_.get(), std::size_t{64} << 20,
                                     "nemochonk: pruned unembed skipped (low VRAM)",
                                     cfg_.vram_floor_bytes);
    }

    if (weights_->moe_host_layers > 0 && weights_->spill_moe == nullptr &&
        st.prefetch_stream_.get() == nullptr) {
        st.prefetch_stream_ = cuda::OwnedStream::create(true);
        st.ev_pre_moe_ready_ = cuda::Event::create();
        st.ev_prefetch_done_ = cuda::Event::create();
    }

    cuda::sync_setup(stream_.get());
    measure_and_alloc_decode_scratch();
}

void NemochonkRuntime::ensure_mapped_ctx(int needed_tokens, Stream s) {
    State& st = *state_;
    if (needed_tokens <= st.mapped_ctx) return;
    SEPPIA_CHECK(needed_tokens <= st.max_ctx, "nemochonk: sequence exceeds max_ctx_tokens");
    const int pt = kernels::attn::k_kv_page_tokens;
    const int target_pages = std::min(st.max_kv_pages, math::ceil_div(needed_tokens, pt));
    (void)grow_kv_pages(target_pages);
    (void)s;
}

BatchSpec NemochonkRuntime::batch_spec() const noexcept {
    const State& st = *state_;
    const ArchConfig& arch = weights_->arch;
    const int pt = kernels::attn::k_kv_page_tokens;
    const std::size_t page_b =
        static_cast<std::size_t>(st.num_dsa) * single_layer_kv_bytes(st.kv_fmt, pt, model_).sum();
    const std::size_t ckpt_b = slot_gdp_bytes(arch);
    const std::size_t sampler_slot_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, st.max_pages_per_slot)) * sizeof(int32_t);
    const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    const std::size_t slot_b = ckpt_b + sampler_slot_b + bt_b + logits_b;
    const int reported_max_slots = st.batch_pool_initialized ? st.max_slots : 32;
    const int reported_ckpt_slots = st.batch_pool_initialized ? st.checkpoint_slots : 16;
    const int max_verify_cap =
        weights_->spill_moe != nullptr ? k_spill_max_decode_rows : k_max_step_rows;
    const int reported_verify_rows =
        st.batch_pool_initialized ? std::min(st.batch_logits_rows, max_verify_cap) : max_verify_cap;
    return BatchSpec{
        .branch_mode = st.num_gdp > 0 ? BranchMode::checkpointed : BranchMode::any_page,
        .page_tokens = pt,
        .min_prefix_align_tokens = pt,
        .max_slots = reported_max_slots,
        .recommended_max_slots = std::min(reported_max_slots, 32),
        .max_kv_pages = st.max_kv_pages,
        .mapped_kv_pages = st.mapped_kv_pages,
        .checkpoint_slots = reported_ckpt_slots,
        .kv_page_bytes = page_b,
        .slot_state_bytes = slot_b,
        .checkpoint_bytes = ckpt_b,
        .max_neural_spec_slots = 0,
        .max_suffix_spec_slots = reported_max_slots,
        .max_spec_verify_rows = reported_verify_rows,
        .spec_verify_row_bytes = models::Sampler::per_verify_row_bytes(model_.vocab_size),
        .packed_prefill_cap_tokens = 0,
        .has_offloaded_experts = weights_->moe_host_layers > 0,
    };
}

void NemochonkRuntime::init_batch_pool(const PoolConfig& cfg) {
    flush_pending_gdp_if_needed(stream_.get());
    invalidate_step_graphs();
    const int pt = kernels::attn::k_kv_page_tokens;
    const int res_pages = std::max(1, cfg.reserved_kv_pages);
    const int init_pages = cfg.initial_kv_pages > 0 ? cfg.initial_kv_pages : res_pages;
    allocate_state_core(res_pages * pt, std::max(1, cfg.max_slots), res_pages, init_pages,
                        cfg.checkpoint_slots, cfg.max_spec_verify_rows);
    state_->batch_pool_initialized = true;
}

int NemochonkRuntime::grow_kv_pages(int target_pages) {
    State& st = *state_;
    target_pages = std::clamp(target_pages, 1, st.max_kv_pages);
    if (target_pages <= st.mapped_kv_pages) return st.mapped_kv_pages;
    const KvLayerBytes page_b =
        single_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    const std::size_t target_k = static_cast<std::size_t>(target_pages) * page_b.k;
    const std::size_t target_v = static_cast<std::size_t>(target_pages) * page_b.v;
    const std::size_t target_aux = static_cast<std::size_t>(target_pages) * page_b.aux;
    const std::size_t target_idx = static_cast<std::size_t>(target_pages) * page_b.pool;
    if (weights_->spill_moe != nullptr) {
        std::size_t need_bytes = 0;
        auto rem = [](const cuda::Heap& h, std::size_t t) noexcept -> std::size_t {
            return (!h.is_fallback() && t > h.mapped_bytes()) ? (t - h.mapped_bytes()) : 0u;
        };
        for (int f = 0; f < st.num_dsa; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            need_bytes += rem(st.kv_k_heaps[fi], target_k) + rem(st.kv_v_heaps[fi], target_v) +
                          rem(st.kv_aux_heaps[fi], target_aux) +
                          rem(st.idx_pool_heaps[fi], target_idx);
        }
        const std::size_t avail = st.kv_reservoir.cached_bytes();
        if (need_bytes > avail) {
            const std::size_t deficit = need_bytes - avail;
            (void)weights_->spill_moe->set_kv_lend_bytes(
                weights_->spill_moe->lent_bytes() + deficit, stream_.get());
        }
    }
    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const std::size_t chunk = std::max<std::size_t>(
            st.kv_k_heaps[fi].granularity_bytes(), std::size_t{2} << 20);
        grow_and_zero_heap(st.kv_k_heaps[fi], st.kv_k[fi], target_k, chunk, stream_.get(),
                           &st.kv_reservoir);
        grow_and_zero_heap(st.kv_v_heaps[fi], st.kv_v[fi], target_v, chunk, stream_.get(),
                           &st.kv_reservoir);
        grow_and_zero_heap(st.kv_aux_heaps[fi], st.kv_aux[fi], target_aux, chunk, stream_.get(),
                           &st.kv_reservoir);
        grow_and_zero_heap(st.idx_pool_heaps[fi], st.idx_k_pool[fi], target_idx, chunk,
                           stream_.get(), &st.kv_reservoir);
    }
    st.mapped_kv_pages = target_pages;
    st.mapped_ctx = target_pages * kernels::attn::k_kv_page_tokens;
    return st.mapped_kv_pages;
}

int NemochonkRuntime::shrink_kv_pages(int target_pages) {
    State& st = *state_;
    flush_pending_gdp_if_needed(stream_.get());
    target_pages = std::clamp(target_pages, 1, st.max_kv_pages);
    if (target_pages >= st.mapped_kv_pages) return st.mapped_kv_pages;
    cuda::sync_setup(stream_.get());
    const KvLayerBytes page_b =
        single_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (!st.kv_k_heaps[fi].is_fallback()) {
            (void)cuda::vmm_shrink_elastic(st.kv_k_heaps[fi],
                                           static_cast<std::size_t>(target_pages) * page_b.k,
                                           nullptr, &st.kv_reservoir);
            (void)cuda::vmm_shrink_elastic(st.kv_v_heaps[fi],
                                           static_cast<std::size_t>(target_pages) * page_b.v,
                                           nullptr, &st.kv_reservoir);
            if (page_b.aux > 0) {
                (void)cuda::vmm_shrink_elastic(st.kv_aux_heaps[fi],
                                               static_cast<std::size_t>(target_pages) * page_b.aux,
                                               nullptr, &st.kv_reservoir);
            }
            (void)cuda::vmm_shrink_elastic(st.idx_pool_heaps[fi],
                                           static_cast<std::size_t>(target_pages) * page_b.pool,
                                           nullptr, &st.kv_reservoir);
        }
    }
    st.mapped_kv_pages = target_pages;
    st.mapped_ctx = target_pages * kernels::attn::k_kv_page_tokens;

    if (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0) {
        (void)weights_->spill_moe->set_kv_lend_bytes(0, stream_.get());
    } else if (weights_->moe_cache_live_slots < weights_->moe_cache_max_slots &&
               st.kv_reservoir.cached_bytes() > 0 && weights_->moe_cache_slot_bytes > 0) {
        if (st.prefetch_stream_.get() != nullptr) {
            cuda::sync_setup(st.prefetch_stream_.get());
        }
        const int add_slots = static_cast<int>(st.kv_reservoir.cached_bytes() /
                                               (weights_->moe_cache_slot_bytes *
                                                std::max<std::size_t>(1, weights_->moe_cache_planes.size() / 2)));
        if (add_slots > 0) {
            if (weights_->set_moe_cache_slots(weights_->moe_cache_live_slots + add_slots,
                                              stream_.get(), &st.kv_reservoir)) {
                invalidate_step_graphs();
            }
        }
    }
    return st.mapped_kv_pages;
}

void NemochonkRuntime::reset_state() {
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->recover(stream_.get());
    }
    reset_slot(0);
    state_->cur_pos = 0;
}

void NemochonkRuntime::reset_slot(int32_t slot_id) {
    State& st = *state_;
    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    if (slot_id < 0 || slot_id >= st.max_slots + st.checkpoint_slots) return;
    clear_slot_gdp_state(st, weights_->arch, slot_id, s);
    if (kv::is_sealed(st.kv_fmt) && st.num_dsa > 0) {
        const std::size_t sink_b =
            kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim);
        const std::size_t win_b =
            kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim);
        const int64_t so = static_cast<int64_t>(slot_id) * st.sink_slot_stride;
        const int64_t wo = static_cast<int64_t>(slot_id) * st.win_slot_stride;
        for (int f = 0; f < st.num_dsa; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (st.kv_k_sink[fi] != nullptr && sink_b > 0) {
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.kv_k_sink[fi]) + so, 0,
                                           sink_b, s));
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.kv_v_sink[fi]) + so, 0,
                                           sink_b, s));
            }
            if (st.kv_k_win[fi] != nullptr && win_b > 0) {
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.kv_k_win[fi]) + wo, 0,
                                           win_b, s));
                CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(st.kv_v_win[fi]) + wo, 0,
                                           win_b, s));
            }
        }
    }
    if (slot_id < st.max_slots) {
        st.host_slot_pages[static_cast<std::size_t>(slot_id)].clear();
        st.host_slot_pos[static_cast<std::size_t>(slot_id)] = 0;
        st.prev_chunk_last_pos[static_cast<std::size_t>(slot_id)] = -1;
    }
}

void NemochonkRuntime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    State& st = *state_;
    SEPPIA_CHECK(slot_id >= 0 && slot_id < st.max_slots,
                 "nemochonk::set_slot_pages: slot_id out of range");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= st.max_pages_per_slot,
                 "nemochonk::set_slot_pages: page_ids exceeds max_pages_per_slot");
    st.host_slot_pages[static_cast<std::size_t>(slot_id)].assign(page_ids.begin(), page_ids.end());
    if (!page_ids.empty()) {
        int32_t* dst = st.dev_block_tables +
                       static_cast<int64_t>(slot_id) * st.max_pages_per_slot;
        CUDA_CHECK(cudaMemcpyAsync(dst, page_ids.data(), page_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
}

void NemochonkRuntime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                          std::span<const int32_t> history_tokens) {
    state_->batch_sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void NemochonkRuntime::copy_slot(SlotRef dst, SlotRef src) {
    State& st = *state_;
    Stream s = stream_.get();
    flush_pending_gdp_if_needed(s);
    const int dst_id = dst.kind == SlotKind::checkpoint ? (st.max_slots + dst.id) : dst.id;
    const int src_id = src.kind == SlotKind::checkpoint ? (st.max_slots + src.id) : src.id;
    copy_slot_gdp_state(st, weights_->arch, dst_id, src_id, s);
    if (kv::is_sealed(st.kv_fmt) && st.num_dsa > 0 && dst_id != src_id) {
        const std::size_t sink_b =
            kernels::attn::gqa_seal_sink_bytes(model_.kv_heads, model_.head_dim);
        const std::size_t win_b =
            kernels::attn::gqa_seal_win_bytes(model_.kv_heads, model_.head_dim);
        const int64_t ds = static_cast<int64_t>(dst_id) * st.sink_slot_stride;
        const int64_t ss = static_cast<int64_t>(src_id) * st.sink_slot_stride;
        const int64_t dw = static_cast<int64_t>(dst_id) * st.win_slot_stride;
        const int64_t sw = static_cast<int64_t>(src_id) * st.win_slot_stride;
        for (int f = 0; f < st.num_dsa; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (st.kv_k_sink[fi] != nullptr && sink_b > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_k_sink[fi]) + ds,
                                           static_cast<const std::byte*>(st.kv_k_sink[fi]) + ss,
                                           sink_b, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_v_sink[fi]) + ds,
                                           static_cast<const std::byte*>(st.kv_v_sink[fi]) + ss,
                                           sink_b, cudaMemcpyDeviceToDevice, s));
            }
            if (st.kv_k_win[fi] != nullptr && win_b > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_k_win[fi]) + dw,
                                           static_cast<const std::byte*>(st.kv_k_win[fi]) + sw,
                                           win_b, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_v_win[fi]) + dw,
                                           static_cast<const std::byte*>(st.kv_v_win[fi]) + sw,
                                           win_b, cudaMemcpyDeviceToDevice, s));
            }
        }
    }
    if (dst.kind != SlotKind::checkpoint && dst.id >= 0 && dst.id < st.max_slots) {
        st.prev_chunk_last_pos[static_cast<std::size_t>(dst.id)] = -1;
    }
}

void NemochonkRuntime::copy_kv_pages(std::span<const int32_t> dst_pages,
                                     std::span<const int32_t> src_pages) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "nemochonk::copy_kv_pages: size mismatch");
    if (dst_pages.empty()) return;
    State& st = *state_;
    const KvLayerBytes pb =
        single_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    Stream s = stream_.get();
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        SEPPIA_CHECK(dst_pid >= 0 && dst_pid < st.mapped_kv_pages && src_pid >= 0 &&
                         src_pid < st.mapped_kv_pages,
                     "nemochonk::copy_kv_pages: page_id out of range");
        if (dst_pid == src_pid) continue;
        const auto du = static_cast<std::size_t>(dst_pid);
        const auto su = static_cast<std::size_t>(src_pid);
        for (int f = 0; f < st.num_dsa; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (pb.k > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_k[fi]) + du * pb.k,
                                           static_cast<const std::byte*>(st.kv_k[fi]) + su * pb.k,
                                           pb.k, cudaMemcpyDeviceToDevice, s));
            }
            if (pb.v > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_v[fi]) + du * pb.v,
                                           static_cast<const std::byte*>(st.kv_v[fi]) + su * pb.v,
                                           pb.v, cudaMemcpyDeviceToDevice, s));
            }
            if (pb.aux > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.kv_aux[fi]) + du * pb.aux,
                                           static_cast<const std::byte*>(st.kv_aux[fi]) + su * pb.aux,
                                           pb.aux, cudaMemcpyDeviceToDevice, s));
            }
            if (pb.pool > 0) {
                CUDA_CHECK(cudaMemcpyAsync(st.idx_k_pool[fi] + du * pb.pool,
                                           st.idx_k_pool[fi] + su * pb.pool, pb.pool,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    }
}

std::vector<cuda::DeviceSegment> build_nemochonk_pack_segments(
    const State& st, const ModelConfig& model, const ArchConfig& arch,
    std::span<const int32_t> page_ids, std::optional<SlotRef> state_slot) {
    std::vector<cuda::DeviceSegment> segs;
    const KvLayerBytes pb =
        single_layer_kv_bytes(st.kv_fmt, kernels::attn::k_kv_page_tokens, model);
    segs.reserve(page_ids.size() * static_cast<std::size_t>(st.num_dsa) * 4u +
                 (state_slot.has_value() ? static_cast<std::size_t>(st.num_gdp) * 2u : 0u));
    for (int32_t pid : page_ids) {
        SEPPIA_CHECK(pid >= 0 && pid < st.mapped_kv_pages,
                     "nemochonk::pack_pages: page_id out of range");
        for (int f = 0; f < st.num_dsa; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (pb.k > 0) {
                segs.push_back({static_cast<std::byte*>(st.kv_k[fi]) +
                                    static_cast<std::size_t>(pid) * pb.k,
                                pb.k});
            }
            if (pb.v > 0) {
                segs.push_back({static_cast<std::byte*>(st.kv_v[fi]) +
                                    static_cast<std::size_t>(pid) * pb.v,
                                pb.v});
            }
            if (pb.aux > 0) {
                segs.push_back({static_cast<std::byte*>(st.kv_aux[fi]) +
                                    static_cast<std::size_t>(pid) * pb.aux,
                                pb.aux});
            }
            if (pb.pool > 0) {
                segs.push_back({st.idx_k_pool[fi] + static_cast<std::size_t>(pid) * pb.pool,
                                pb.pool});
            }
        }
    }
    if (state_slot.has_value()) {
        const int sid = state_slot->kind == SlotKind::checkpoint ? (st.max_slots + state_slot->id)
                                                                 : state_slot->id;
        if (kv::is_sealed(st.kv_fmt) && st.num_dsa > 0) {
            const std::size_t sink_b =
                kernels::attn::gqa_seal_sink_bytes(model.kv_heads, model.head_dim);
            const std::size_t win_b =
                kernels::attn::gqa_seal_win_bytes(model.kv_heads, model.head_dim);
            const int64_t so = static_cast<int64_t>(sid) * st.sink_slot_stride;
            const int64_t wo = static_cast<int64_t>(sid) * st.win_slot_stride;
            for (int f = 0; f < st.num_dsa; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                if (st.kv_k_sink[fi] != nullptr && sink_b > 0) {
                    segs.push_back({static_cast<std::byte*>(st.kv_k_sink[fi]) + so, sink_b});
                    segs.push_back({static_cast<std::byte*>(st.kv_v_sink[fi]) + so, sink_b});
                }
                if (st.kv_k_win[fi] != nullptr && win_b > 0) {
                    segs.push_back({static_cast<std::byte*>(st.kv_k_win[fi]) + wo, win_b});
                    segs.push_back({static_cast<std::byte*>(st.kv_v_win[fi]) + wo, win_b});
                }
            }
        }
        if (st.num_gdp > 0) {
            const std::size_t conv_b =
                gdp_conv_layer_elems(model.gdn_k_heads, model.gdn_head_dim, arch.gdp_v_head_dim,
                                     model.gdn_conv_k, arch.num_householder) *
                sizeof(float);
            const std::size_t rec_b =
                gdp_rec_layer_elems(model.gdn_k_heads, model.gdn_head_dim, arch.gdp_v_head_dim) *
                sizeof(float);
            for (int g = 0; g < st.num_gdp; ++g) {
                const auto gi = static_cast<std::size_t>(g);
                segs.push_back({st.gdp_conv[gi] + static_cast<int64_t>(sid) * st.gdp_conv_slot_stride,
                                conv_b});
                segs.push_back({st.gdp_rec[gi] + static_cast<int64_t>(sid) * st.gdp_rec_slot_stride,
                                rec_b});
            }
        }
    }
    return segs;
}

std::size_t NemochonkRuntime::pack_pages(std::span<const int32_t> page_ids,
                                         std::optional<SlotRef> state_slot, void* dst_dev,
                                         std::size_t dst_cap_bytes, std::size_t byte_offset,
                                         Stream aux_stream) {
    State& st = *state_;
    const std::vector<cuda::DeviceSegment> segs =
        build_nemochonk_pack_segments(st, model_, weights_->arch, page_ids, state_slot);
    const std::size_t total = cuda::total_segment_bytes(segs);
    if (dst_dev == nullptr || dst_cap_bytes == 0) return total;
    Stream s = aux_stream != nullptr ? aux_stream : stream_.get();
    if (state_slot.has_value()) {
        flush_pending_gdp_if_needed(stream_.get());
        if (aux_stream != nullptr && aux_stream != stream_.get()) {
            cuda::sync_setup(stream_.get());
        }
    }
    return cuda::pack_segments_window(st.park_dma, segs, dst_dev, dst_cap_bytes, byte_offset, s);
}

void NemochonkRuntime::unpack_pages(std::span<const int32_t> page_ids,
                                    std::optional<SlotRef> state_slot, const void* src_dev,
                                    std::size_t src_bytes, std::size_t byte_offset,
                                    Stream aux_stream) {
    State& st = *state_;
    const std::vector<cuda::DeviceSegment> segs =
        build_nemochonk_pack_segments(st, model_, weights_->arch, page_ids, state_slot);
    Stream s = aux_stream != nullptr ? aux_stream : stream_.get();
    if (state_slot.has_value()) {
        flush_pending_gdp_if_needed(stream_.get());
        if (aux_stream != nullptr && aux_stream != stream_.get()) {
            cuda::sync_setup(stream_.get());
        }
    }
    cuda::unpack_segments_window(st.park_dma, segs, src_dev, src_bytes, byte_offset, s);
    if (state_slot.has_value() && state_slot->kind != SlotKind::checkpoint &&
        state_slot->id >= 0 && state_slot->id < st.max_slots) {
        st.prev_chunk_last_pos[static_cast<std::size_t>(state_slot->id)] = -1;
    }
}

bool NemochonkRuntime::sleep_to_ram(std::size_t ram_floor_bytes) {
    flush_pending_gdp_if_needed(stream_.get());
    invalidate_step_graphs();
    if (!weights_->heap.can_park_to_host()) return false;
    return weights_->heap.park_to_host(stream_.get(), ram_floor_bytes);
}

bool NemochonkRuntime::wake_from_ram() {
    if (!weights_->heap.is_parked()) return true;
    return weights_->heap.restore_from_host(stream_.get());
}

void NemochonkRuntime::clear_caches() {
    invalidate_step_graphs();
}

KvMemoryStats NemochonkRuntime::kv_memory_stats() const noexcept {
    const State& st = *state_;
    std::size_t committed = 0;
    std::size_t reserved = 0;
    for (int f = 0; f < st.num_dsa; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        committed += st.kv_k_heaps[fi].mapped_bytes() + st.kv_v_heaps[fi].mapped_bytes() +
                     st.kv_aux_heaps[fi].mapped_bytes() + st.idx_pool_heaps[fi].mapped_bytes();
        reserved += st.kv_k_heaps[fi].reserved_bytes() + st.kv_v_heaps[fi].reserved_bytes() +
                    st.kv_aux_heaps[fi].reserved_bytes() + st.idx_pool_heaps[fi].reserved_bytes();
    }
    return KvMemoryStats{committed, reserved};
}

}  // namespace seppia::models::nemochonk
