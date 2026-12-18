#include "models/inkling2/internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "models/common/weight_helpers.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace attn = kernels::attn;
namespace blas = kernels::blas;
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

weights::Dense slice_gate_w(const weights::Dense& w, int gate_idx, int rows) {
    weights::Dense sub = w;
    sub.rows = rows;
    const std::size_t elem_b = (w.format == weights::DenseFormat::bf16) ? sizeof(uint16_t) : 1u;
    sub.data = static_cast<const std::byte*>(w.data) +
               static_cast<std::size_t>(gate_idx) * static_cast<std::size_t>(rows) *
                   static_cast<std::size_t>(w.cols) * elem_b;
    if (w.scales != nullptr) {
        sub.scales = static_cast<const float*>(w.scales) +
                     static_cast<std::size_t>(gate_idx) * static_cast<std::size_t>(rows);
    }
    return sub;
}

void run_batch_gates(nn::Ctx& c, const dense::GateRows& rows, int num_gates, int r_tokens,
                     const weights::Dense& down, const weights::Dense& forget,
                     const weights::Dense& gain, const float* norm_w, uint16_t* out,
                     const nn::Workspace& blas_ws, const gpu::Paths& paths, int sms) {
    auto g_sc = c.scope();
    auto gin = c.alloc<uint16_t>(num_gates * r_tokens, 2 * k_hidden);
    auto g16 = c.alloc<uint16_t>(r_tokens, k_gate_rank);
    auto fpre = c.alloc<float>(r_tokens, k_hidden);
    auto gpre = c.alloc<float>(r_tokens, k_hidden);
    const bool need_dq = (down.format != weights::DenseFormat::bf16 ||
                          forget.format != weights::DenseFormat::bf16 ||
                          gain.format != weights::DenseFormat::bf16);
    auto w_tmp = need_dq ? c.alloc<uint16_t>(k_gate_rank, 2 * k_hidden) : nn::Tensor<uint16_t>{};
    if (c.is_measuring()) return;
    const std::size_t slab = static_cast<std::size_t>(r_tokens) * k_hidden;
    dense::gate_inputs(rows, num_gates, r_tokens, gin.data, c.stream);
    auto resolve = [&](const weights::Dense& w, int g, int part_rows) -> const void* {
        const weights::Dense sub = slice_gate_w(w, g, part_rows);
        if (sub.format == weights::DenseFormat::bf16) return sub.data;
        dense::dequant_rows(sub, w_tmp.data, c.stream);
        return w_tmp.data;
    };
    for (int g = 0; g < num_gates; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        blas::bf16_gemm(gin.data + gu * r_tokens * 2 * k_hidden, 2 * k_hidden,
                        resolve(down, g, k_gate_rank), 2 * k_hidden, g16.data, k_gate_rank, false,
                        r_tokens, k_gate_rank, 2 * k_hidden, blas_ws.data, blas_ws.bytes, c.stream,
                        paths.prefill_gemm, sms);
        blas::bf16_gemm(g16.data, k_gate_rank, resolve(forget, g, k_hidden), k_gate_rank,
                        fpre.data, k_hidden, true, r_tokens, k_hidden, k_gate_rank, blas_ws.data,
                        blas_ws.bytes, c.stream, paths.prefill_gemm, sms);
        blas::bf16_gemm(g16.data, k_gate_rank, resolve(gain, g, k_hidden), k_gate_rank, gpre.data,
                        k_hidden, true, r_tokens, k_hidden, k_gate_rank, blas_ws.data,
                        blas_ws.bytes, c.stream, paths.prefill_gemm, sms);
        dense::gate_apply(rows.h[g], rows.msg[g], fpre.data, gpre.data, norm_w + gu * k_hidden,
                          r_tokens, out + gu * slab, c.stream);
    }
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
    const std::size_t seal_row =
        kv::is_sealed(state_->kv_format)
            ? static_cast<std::size_t>(k_full_visits) * 2u * static_cast<std::size_t>(k_kv_dim) *
                  sizeof(uint16_t)
            : 0u;
    const std::size_t conv_row =
        static_cast<std::size_t>(k_visits) * 2u * static_cast<std::size_t>(k_hidden) *
        sizeof(uint16_t);
    s.spec_verify_row_bytes =
        static_cast<std::size_t>(k_logits_stride) * sizeof(float) +
        static_cast<std::size_t>(k_num_taps) * static_cast<std::size_t>(k_hidden) *
            sizeof(uint16_t) +
        seal_row + conv_row + models::Sampler::per_verify_row_bytes(k_vocab_unpadded);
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
        const std::size_t o_logits = model::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_logits_stride) *
                   sizeof(float),
            k_align);
        const std::size_t o_taps = model::bump_offset(
            b, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(k_num_taps) *
                   static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
            k_align);
        const std::size_t o_ptrs = model::bump_offset(
            b, count_block_ptrs_per_set() * sizeof(const float*), k_align);

        state_->slot_meta_arena.resize(b.used_bytes(k_align));
        state_->dev_block_tables = reinterpret_cast<int32_t*>(state_->slot_meta_arena.at(o_bt));
        state_->dev_batch_tokens = reinterpret_cast<int64_t*>(state_->slot_meta_arena.at(o_toks));
        state_->dev_batch_logits = reinterpret_cast<float*>(state_->slot_meta_arena.at(o_logits));
        state_->dev_batch_taps = reinterpret_cast<uint16_t*>(state_->slot_meta_arena.at(o_taps));
        state_->batch_block_ptr_pool_dev =
            reinterpret_cast<const float**>(state_->slot_meta_arena.at(o_ptrs));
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
        cuda::sync_setup(stream_.get());
    }

    {
        const std::size_t hbytes =
            math::align_up(static_cast<std::size_t>(max_rows) * sizeof(int64_t), k_align);
        auto pinned = cuda::try_pin(hbytes);
        state_->batch_io_pinned =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hbytes);
        state_->host_batch_tokens_pinned =
            reinterpret_cast<int64_t*>(state_->batch_io_pinned.data());
    }

    {
        const bool sealed = kv::is_sealed(state_->kv_format);
        Bump sb = Bump::measure();
        std::array<std::size_t, k_full_visits> seal_off{};
        const std::size_t seal_b =
            sealed ? static_cast<std::size_t>(max_rows) * 2u * static_cast<std::size_t>(k_kv_dim) *
                         sizeof(uint16_t)
                   : 0u;
        for (int f = 0; f < k_full_visits; ++f) {
            if (seal_b > 0) seal_off[static_cast<std::size_t>(f)] =
                model::bump_offset(sb, seal_b, k_align);
        }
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
        for (int f = 0; f < k_full_visits; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->batch_seal_kv_stash[fi] =
                seal_b > 0 ? state_->batch_spec_arena.at(seal_off[fi]) : nullptr;
        }
        state_->batch_conv_attn_stash.resize(k_visits);
        state_->batch_conv_mlp_stash.resize(k_visits);
        for (int v = 0; v < k_visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            state_->batch_conv_attn_stash[vu] =
                reinterpret_cast<uint16_t*>(state_->batch_spec_arena.at(ca_off[vu]));
            state_->batch_conv_mlp_stash[vu] =
                reinterpret_cast<uint16_t*>(state_->batch_spec_arena.at(cm_off[vu]));
        }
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

void Inkling2Runtime::copy_kv_pages(std::span<const int32_t> dst_pages,
                                    std::span<const int32_t> src_pages) {
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "inkling2::copy_kv_pages: size mismatch");
    if (dst_pages.empty()) return;
    const auto kp = static_cast<std::size_t>(state_->k_page_stride_bytes);
    const auto vp = static_cast<std::size_t>(state_->v_page_stride_bytes);
    const auto ap = static_cast<std::size_t>(state_->aux_page_stride_bytes);
    Stream s = stream_.get();
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        SEPPIA_CHECK(dst_pid >= 0 && dst_pid < state_->mapped_kv_pages && src_pid >= 0 &&
                         src_pid < state_->mapped_kv_pages,
                     "inkling2::copy_kv_pages: page_id out of range");
        if (dst_pid == src_pid) continue;
        const auto du = static_cast<std::size_t>(dst_pid);
        const auto su = static_cast<std::size_t>(src_pid);
        for (int f = 0; f < k_full_visits; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (kp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->k_full[fi]) + du * kp,
                                           static_cast<const std::byte*>(state_->k_full[fi]) + su * kp,
                                           kp, cudaMemcpyDeviceToDevice, s));
            }
            if (vp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->v_full[fi]) + du * vp,
                                           static_cast<const std::byte*>(state_->v_full[fi]) + su * vp,
                                           vp, cudaMemcpyDeviceToDevice, s));
            }
            if (ap > 0 && state_->aux_full[fi] != nullptr) {
                CUDA_CHECK(
                    cudaMemcpyAsync(static_cast<std::byte*>(state_->aux_full[fi]) + du * ap,
                                    static_cast<const std::byte*>(state_->aux_full[fi]) + su * ap,
                                    ap, cudaMemcpyDeviceToDevice, s));
            }
        }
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

namespace {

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
    auto measure_one = [&](models::HeadPath head_path, uint16_t top_k, bool is_spec) {
        nn::Ctx m = nn::Ctx::measure();
        BatchRequest dummy{};
        dummy.bucket_slots = std::min(max_rows, state_->max_slots);
        dummy.verify_bucket_rows = is_spec ? max_rows : 0;
        dummy.active_slots = dummy.bucket_slots;
        dummy.total_rows = is_spec ? max_rows : dummy.bucket_slots;
        BatchGraphKey key{};
        key.sampler.head_path = head_path;
        key.sampler.pruned_top_k = top_k;
        key.bucket_slots = dummy.bucket_slots;
        key.verify_bucket_rows = dummy.verify_bucket_rows;
        key.record_taps = true;
        key.kv_format = state_->kv_format;
        emit_batch_full(m, dummy, key);
        return m.total_bytes();
    };
    std::size_t peak = 4096;
    const bool has_spec = max_rows > state_->max_slots;
    for (bool is_spec : {false, true}) {
        if (is_spec && !has_spec) continue;
        peak = std::max(peak, measure_one(models::HeadPath::dense_logits, 0, is_spec));
        peak = std::max(peak, measure_one(models::HeadPath::pruned_argmax, 1, is_spec));
        peak = std::max(
            peak, measure_one(models::HeadPath::pruned_topk,
                              static_cast<uint16_t>(kernels::head::pruned::k_max_top_k), is_spec));
        if (dense::supports_s8tc_q6k_topk(weights_->unembed, max_rows,
                                          kernels::head::pruned::k_max_top_k)) {
            peak = std::max(
                peak,
                measure_one(models::HeadPath::s8tc_q6k_topk,
                            static_cast<uint16_t>(kernels::head::pruned::k_max_top_k), is_spec));
        }
    }
    return peak;
}

void Inkling2Runtime::emit_batch_full(nn::Ctx& c, const BatchRequest& req,
                                      const BatchGraphKey& key) {
    const int B = key.bucket_slots;
    const int R = key.verify_bucket_rows > 0 ? key.verify_bucket_rows : key.bucket_slots;
    const bool is_spec = key.verify_bucket_rows > 0;
    const int max_rows = std::max(state_->max_slots, state_->fitted_spec_verify_rows);
    const SlotInput* const slots_dev = state_->batch_sampler.slot_inputs_dev();
    const BlockTables* const bt = c.is_measuring() ? nullptr : &state_->batch_tables;
    const gpu::Paths& paths = cfg_.profile.precision.paths;
    gpu::Paths no_pdl_paths = paths;
    no_pdl_paths.pdl = gpu::PdlMode::off;
    const bool sealed = kv::is_sealed(state_->kv_format);

    if (!c.is_measuring()) {
        attn::patch_block_tables(state_->dev_block_tables, state_->max_pages_per_slot, slots_dev, B,
                                 c.stream);
    }

    const ResidualBlocks rb = alloc_residual_blocks(c, std::max(R, max_rows));
    auto part = c.alloc<float>(R, k_hidden);
    auto y = c.alloc<float>(R, k_hidden);
    auto y2 = c.alloc<float>(R, k_hidden);
    auto blas_ws = c.alloc_ws(blas::k_default_workspace_bytes);

    if (!c.is_measuring()) {
        dense::embed(state_->dev_batch_tokens, R, weights_->embed, weights_->embed_norm, rb.b0,
                     no_pdl_paths, c.stream);
    }

    int prev_v = -1;
    int tap = 0;

    for (int v = 0; v < k_visits; ++v) {
        auto vsc = c.scope();
        const auto vu = static_cast<std::size_t>(v);
        const int l = k_visit_plan[vu].layer;
        const int p = k_visit_plan[vu].pass;
        const Layer& layer = weights_->layers[static_cast<std::size_t>(l)];
        const bool msgs = layer.loop && p > 0;
        const bool boundary = (l % k_block_layers == 0);
        auto [hid, base, write] = visit_inputs(rb, part.data, y2.data, v, l, p);
        const edit::Visit prev_mlp_edit = prev_v >= 0 ? edit_.mlp_at(prev_v) : edit::Visit{};
        auto msgs_buf = msgs ? c.alloc<float>(4 * R, k_hidden) : nn::Tensor<float>{};

        {
            auto asc = c.scope();
            const std::size_t slab = static_cast<std::size_t>(R) * k_hidden;
            const float* attn_q = l > 0 ? layer.attn_query : nullptr;
            const int attn_nq = l > 0 ? layer.attn_query_count : 1;
            float* partial_out = hid != base ? hid : nullptr;
            const int r_rows = proj_rows(layer.full);
            const bool single = !layer.full && !msgs;
            auto proj_f32 = c.alloc<float>(R, r_rows);
            {
                auto psc = c.scope();
                auto xin = c.alloc<uint16_t>((single ? 1 : 3) * R, k_hidden);
                if (msgs) {
                    auto mixf = c.alloc<float>(3 * R, k_hidden);
                    if (!c.is_measuring()) {
                        const int i = l - k_loop_start;
                        const auto pm1 = static_cast<std::size_t>(p - 1);
                        const float* src_base = i == 0 ? part.data : rb.e[pm1];
                        const float* src_write = i == 0 ? y2.data : nullptr;
                        dense::Mix msg_mix = make_mix_args(
                            R, bt->msg_blocks_dev[pm1], 1, src_base, src_write, prev_mlp_edit,
                            i == 0 ? rb.e[pm1] : nullptr,
                            weights_->message_queries + static_cast<std::size_t>(i) * 4 * k_hidden,
                            4, nullptr, nullptr, msgs_buf.data);
                        if (i == 0) write = nullptr;
                        dense::Mix attn_mix = make_mix_args(
                            R, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                            prev_mlp_edit, partial_out, attn_q, attn_nq, nullptr, nullptr,
                            mixf.data);
                        dense::mix_pair(attn_mix, msg_mix, no_pdl_paths, c.stream);
                    }
                    dense::GateRows grows{};
                    grows.h[0] = mixf.data;
                    grows.h[1] = layer.full ? (mixf.data + slab) : mixf.data;
                    grows.h[2] = layer.full ? (mixf.data + 2 * slab) : mixf.data;
                    grows.msg[0] = msgs_buf.data;
                    grows.msg[1] = msgs_buf.data + slab;
                    grows.msg[2] = msgs_buf.data + 2 * slab;
                    run_batch_gates(c, grows, 3, R, layer.qkv_gate_down, layer.qkv_gate_forget,
                                    layer.qkv_gate_gain, layer.attn_norm3, xin.data, blas_ws, paths,
                                    cfg_.facts.sms);
                } else if (!c.is_measuring()) {
                    dense::Mix ap = make_mix_args(
                        R, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                        prev_mlp_edit, partial_out, attn_q, attn_nq, layer.attn_norm3, xin.data,
                        nullptr);
                    dense::block_residual_prefill(ap, c.stream);
                }

                if (tap < 3 && v == k_tap_visits[static_cast<std::size_t>(tap)]) {
                    if (key.record_taps && !c.is_measuring() && state_->dev_batch_taps != nullptr) {
                        dense::store_tap(
                            hid, R, state_->dev_batch_taps + static_cast<std::size_t>(tap) * k_hidden,
                            static_cast<int64_t>(k_num_taps) * k_hidden, c.stream);
                    }
                    ++tap;
                }

                if (R <= dense::k_max_decode_m) {
                    if (!c.is_measuring()) {
                        const int* segs = layer.full
                                              ? seg_full_
                                              : (single ? seg_sliding_single_ : seg_sliding_multi_);
                        dense::proj(xin.data, R, layer.wproj, segs, num_segs(layer.full),
                                    proj_f32.data, cfg_.facts, no_pdl_paths, c.stream);
                    }
                } else {
                    auto proj_bf16 = c.alloc<uint16_t>(R, r_rows);
                    constexpr DensePart k_wproj_parts[5] = {
                        {k_seg_begin[seg_index(Seg::q)], k_seg_begin[seg_index(Seg::k)], 0},
                        {k_seg_begin[seg_index(Seg::k)], k_seg_begin[seg_index(Seg::v)], 1},
                        {k_seg_begin[seg_index(Seg::v)], k_seg_begin[seg_index(Seg::k_dyn)], 2},
                        {k_seg_begin[seg_index(Seg::k_dyn)], k_seg_begin[seg_index(Seg::v_dyn)], 1},
                        {k_seg_begin[seg_index(Seg::v_dyn)], k_seg_begin[k_num_segs], 2},
                    };
                    const DensePart single_part{0, r_rows, 0};
                    const int n_parts = single ? 1 : (layer.full ? 5 : 3);
                    run_dense_prefill(c, layer.wproj, xin.data, single ? 1 : 3, proj_bf16.data,
                                      r_rows, R, single ? &single_part : k_wproj_parts, n_parts,
                                      !single, blas_ws.data, blas_ws.bytes);
                    if (!c.is_measuring()) {
                        dense::cast_bf16_to_f32(
                            proj_bf16.data, static_cast<std::size_t>(R) * r_rows, proj_f32.data,
                            c.stream);
                    }
                }
            }

            auto attn_out = c.alloc<uint16_t>(R, k_q_heads * k_head_dim);
            if (!c.is_measuring()) {
                attn::DecodePaged dp{};
                dp.proj = proj_f32.data;
                dp.slots_dev = slots_dev;
                dp.bucket_slots = B;
                dp.max_rows = R;
                dp.q_scale = layer.q_scale;
                dp.r_scale = layer.r_scale;
                dp.rel_proj = layer.rel_proj;
                dp.k_conv = layer.full ? layer.k_static : layer.k_conv;
                dp.v_conv = layer.full ? layer.v_static : layer.v_conv;
                dp.conv_k_state_base = state_->conv_k_at(v, 0);
                dp.conv_v_state_base = state_->conv_v_at(v, 0);
                dp.conv_slot_stride_elems = state_->conv_kv_slot_stride_elems;
                dp.block_tables = state_->dev_block_tables;
                dp.max_pages_per_slot = state_->max_pages_per_slot;
                dp.read_only_verify = is_spec;
                dp.out = attn_out.data;
                if (layer.full) {
                    const int fi = k_full_index[vu];
                    const auto fiu = static_cast<std::size_t>(fi);
                    dp.k_cache = state_->k_full[fiu];
                    dp.v_cache = state_->v_full[fiu];
                    dp.aux_cache = state_->aux_full[fiu];
                    dp.k_page_stride_bytes = state_->k_page_stride_bytes;
                    dp.v_page_stride_bytes = state_->v_page_stride_bytes;
                    dp.aux_page_stride_bytes = state_->aux_page_stride_bytes;
                    dp.k_sink_base = state_->k_sink_at(fi, 0);
                    dp.v_sink_base = state_->v_sink_at(fi, 0);
                    dp.sink_slot_stride_bytes =
                        state_->seal_sink_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
                    dp.k_win_base = state_->k_win_at(fi, 0);
                    dp.v_win_base = state_->v_win_at(fi, 0);
                    dp.win_slot_stride_bytes =
                        state_->seal_win_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
                    dp.seal_kv_stash =
                        (is_spec && sealed) ? state_->batch_seal_kv_stash[fiu] : nullptr;
                    dp.format = state_->kv_format;
                    dp.window = 0;
                    dp.log_scaling = true;
                } else {
                    const int ri = k_ring_index[vu];
                    dp.k_cache = state_->k_ring_at(ri, 0);
                    dp.v_cache = state_->v_ring_at(ri, 0);
                    dp.ring_slot_stride_bytes =
                        state_->ring_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
                    dp.kpos_base = state_->ring_pos_at(ri, 0);
                    dp.format = kv::Format::bf16;
                    dp.window = k_window;
                    dp.log_scaling = false;
                }
                attn::decode_paged(dp, cfg_.facts, no_pdl_paths, c.stream);
            }

            uint16_t* const attn_stash_ptr =
                vu < state_->batch_conv_attn_stash.size() ? state_->batch_conv_attn_stash[vu]
                                                          : nullptr;
            nn::Tensor<uint16_t> wo_out =
                is_spec ? nn::Tensor<uint16_t>{attn_stash_ptr, R, k_hidden}
                        : c.alloc<uint16_t>(R, k_hidden);
            const DensePart wo_part{0, k_hidden, 0};
            run_dense_prefill(c, layer.wo, attn_out.data, 1, wo_out.data, k_hidden, R, &wo_part, 1,
                              false, blas_ws.data, blas_ws.bytes);
            if (!c.is_measuring()) {
                dense::static_conv_slots(wo_out.data, k_hidden, k_hidden, layer.attn_conv,
                                         state_->conv_attn_at(v, 0),
                                         state_->conv_h_slot_stride_elems, slots_dev, B, !is_spec,
                                         y.data, c.stream);
            }
        }

        {
            auto msc = c.scope();
            const std::size_t slab = static_cast<std::size_t>(R) * k_hidden;
            auto xm = c.alloc<__nv_bfloat16>(R, k_hidden);
            const float* mbase = boundary ? nullptr : hid;
            if (msgs) {
                auto mixm = c.alloc<float>(R, k_hidden);
                if (!c.is_measuring()) {
                    dense::Mix mp = make_mix_args(
                        R, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y.data,
                        edit_.attn_at(v), part.data, layer.mlp_query, 1, nullptr, nullptr,
                        mixm.data);
                    dense::block_residual_prefill(mp, c.stream);
                }
                dense::GateRows grows{};
                grows.h[0] = mixm.data;
                grows.msg[0] = msgs_buf.data + 3 * slab;
                run_batch_gates(c, grows, 1, R, layer.mlp1_gate_down, layer.mlp1_gate_forget,
                                layer.mlp1_gate_gain, layer.mlp_norm,
                                reinterpret_cast<uint16_t*>(xm.data), blas_ws, paths,
                                cfg_.facts.sms);
            } else if (!c.is_measuring()) {
                dense::Mix mp = make_mix_args(
                    R, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y.data, edit_.attn_at(v),
                    part.data, layer.mlp_query, 1, layer.mlp_norm, xm.data, nullptr);
                dense::block_residual_prefill(mp, c.stream);
            }

            auto router_logits = c.alloc<float>(R, k_experts);
            uint16_t* const mlp_stash_ptr =
                vu < state_->batch_conv_mlp_stash.size() ? state_->batch_conv_mlp_stash[vu]
                                                         : nullptr;
            nn::Tensor<__nv_bfloat16> moe_sum =
                is_spec ? nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(mlp_stash_ptr),
                                                    R, k_hidden}
                        : c.alloc<__nv_bfloat16>(R, k_hidden);
            if (!c.is_measuring()) {
                blas::bf16_gemm(xm.data, k_hidden, layer.router_bf16, k_hidden, router_logits.data,
                                k_experts, true, R, k_experts, k_hidden, blas_ws.data,
                                blas_ws.bytes, c.stream, paths.prefill_gemm, cfg_.facts.sms);
            }
            nn::MoE moe_layer{};
            moe_layer.experts = layer.experts;
            moe_layer.lora = layer.experts_lora.empty() ? nullptr : &layer.experts_lora;
            moe_layer.router_w = reinterpret_cast<const __nv_bfloat16*>(layer.router_bf16);
            moe_layer.router_bias = layer.router_bias;
            moe_layer.facts = &cfg_.facts;
            moe_layer.paths = &no_pdl_paths;
            moe_layer.prefill(c, xm, router_logits.data, moe_sum);
            if (!c.is_measuring()) {
                dense::static_conv_slots(reinterpret_cast<const uint16_t*>(moe_sum.data), k_hidden,
                                         k_hidden, layer.mlp_conv, state_->conv_mlp_at(v, 0),
                                         state_->conv_h_slot_stride_elems, slots_dev, B, !is_spec,
                                         y2.data, c.stream);
            }
        }
        prev_v = v;
    }

    auto xf = c.alloc<uint16_t>(R, k_hidden);
    if (!c.is_measuring()) {
        dense::Mix fp = make_mix_args(R, bt->final_blocks_dev, 4, part.data, y2.data,
                                      edit_.mlp_at(prev_v), nullptr, weights_->final_query, 1,
                                      weights_->final_norm, xf.data, nullptr);
        dense::block_residual_prefill(fp, c.stream);
        if (key.record_taps && state_->dev_batch_taps != nullptr) {
            CUDA_CHECK(cudaMemcpy2DAsync(
                state_->dev_batch_taps + static_cast<std::size_t>(k_num_taps - 1) * k_hidden,
                static_cast<std::size_t>(k_num_taps) * k_hidden * sizeof(uint16_t), xf.data,
                static_cast<std::size_t>(k_hidden) * sizeof(uint16_t),
                static_cast<std::size_t>(k_hidden) * sizeof(uint16_t), static_cast<std::size_t>(R),
                cudaMemcpyDeviceToDevice, c.stream));
        }
    }

    const models::HeadPath head_path = key.sampler.head_path;
    const int requested_top_k = static_cast<int>(key.sampler.pruned_top_k);
    if (head_path == models::HeadPath::pruned_argmax) {
        auto head_scope = c.scope();
        auto argmax_ids = c.alloc<int32_t>(R, 1);
        if (!c.is_measuring()) {
            constexpr int k_strip_rows = kernels::head::pruned::k_max_rows;
            for (int row = 0; row < R; row += k_strip_rows) {
                const int chunk_rows = std::min(k_strip_rows, R - row);
                kernels::head::pruned::argmax(
                    xf.data + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_hidden),
                    chunk_rows, pruned_unembed_.weights, pruned_unembed_.index,
                    argmax_ids.data + row, pruned_unembed_.ws, c.stream, nullptr,
                    k_batch_logit_softcap);
            }
            state_->batch_sampler.emit_sample_argmax(argmax_ids.data, req, c.stream);
        }
    } else if (head_path == models::HeadPath::pruned_topk) {
        auto head_scope = c.scope();
        auto topk_ids = c.alloc<int32_t>(R, requested_top_k);
        auto topk_vals = c.alloc<float>(R, requested_top_k);
        if (!c.is_measuring()) {
            constexpr int k_strip_rows = kernels::head::pruned::k_max_rows;
            for (int row = 0; row < R; row += k_strip_rows) {
                const int chunk_rows = std::min(k_strip_rows, R - row);
                const std::size_t topk_offset =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(requested_top_k);
                kernels::head::pruned::topk(
                    xf.data + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_hidden),
                    chunk_rows, requested_top_k, pruned_unembed_.weights, pruned_unembed_.index,
                    topk_ids.data + topk_offset, topk_vals.data + topk_offset, pruned_unembed_.ws,
                    c.stream, nullptr, true);
            }
            state_->batch_sampler.emit_sample_topk(topk_ids.data, topk_vals.data, requested_top_k,
                                                   req, c.stream);
        }
    } else if (head_path == models::HeadPath::s8tc_q6k_topk) {
        auto head_scope = c.scope();
        auto topk_ws = c.alloc_ws(dense::s8tc_q6k_topk_scratch_bytes(
            R, weights_->unembed.cols, k_vocab_unpadded, requested_top_k));
        if (requested_top_k == 1) {
            auto argmax_ids = c.alloc<int32_t>(R, 1);
            if (!c.is_measuring()) {
                dense::s8tc_q6k_topk(xf.data, R, weights_->unembed, k_vocab_unpadded, 1,
                                     argmax_ids.data, nullptr, topk_ws.data, topk_ws.bytes,
                                     cfg_.facts, no_pdl_paths, c.stream);
                state_->batch_sampler.emit_sample_argmax(argmax_ids.data, req, c.stream);
            }
        } else {
            auto topk_ids = c.alloc<int32_t>(R, requested_top_k);
            auto topk_vals = c.alloc<float>(R, requested_top_k);
            if (!c.is_measuring()) {
                dense::s8tc_q6k_topk(xf.data, R, weights_->unembed, k_vocab_unpadded,
                                     requested_top_k, topk_ids.data, topk_vals.data, topk_ws.data,
                                     topk_ws.bytes, cfg_.facts, no_pdl_paths, c.stream);
                state_->batch_sampler.emit_sample_topk(topk_ids.data, topk_vals.data,
                                                       requested_top_k, req, c.stream);
            }
        }
    } else if (!c.is_measuring()) {
        for (int row = 0; row < R; row += dense::k_max_decode_m) {
            const int chunk_rows = std::min(dense::k_max_decode_m, R - row);
            dense::head(xf.data + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_hidden),
                        chunk_rows, weights_->unembed,
                        state_->dev_batch_logits +
                            static_cast<std::size_t>(row) *
                                static_cast<std::size_t>(k_logits_stride),
                        cfg_.facts, no_pdl_paths, c.stream);
        }
        state_->batch_sampler.emit_apply_and_sample(state_->dev_batch_logits, k_logits_stride, req,
                                                    c.stream, key.sampler.has_modifiers);
    }

    if (c.is_measuring()) return;

    const int32_t* const accepted_dev = state_->batch_sampler.slot_accepted_tokens_dev();
    if (is_spec) {
        for (int v = 0; v < k_visits; ++v) {
            const auto vu = static_cast<std::size_t>(v);
            dense::conv_state_commit_slots(state_->batch_conv_attn_stash[vu], k_hidden, k_hidden,
                                           state_->conv_attn_at(v, 0),
                                           state_->conv_h_slot_stride_elems, slots_dev,
                                           accepted_dev, B, c.stream);
            dense::conv_state_commit_slots(state_->batch_conv_mlp_stash[vu], k_hidden, k_hidden,
                                           state_->conv_mlp_at(v, 0),
                                           state_->conv_h_slot_stride_elems, slots_dev,
                                           accepted_dev, B, c.stream);
        }
    }
    if (sealed) {
        if (is_spec) {
            attn::SealCommitSlots sc{};
            sc.full_visits = k_full_visits;
            sc.slots_dev = slots_dev;
            sc.slot_accepted_dev = accepted_dev;
            sc.bucket_slots = B;
            sc.sink_slot_stride_bytes =
                state_->seal_sink_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
            sc.win_slot_stride_bytes =
                state_->seal_win_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
            for (int f = 0; f < k_full_visits; ++f) {
                sc.seal_kv_stash[f] = state_->batch_seal_kv_stash[static_cast<std::size_t>(f)];
                sc.k_sink_base[f] = state_->k_sink_at(f, 0);
                sc.v_sink_base[f] = state_->v_sink_at(f, 0);
                sc.k_win_base[f] = state_->k_win_at(f, 0);
                sc.v_win_base[f] = state_->v_win_at(f, 0);
            }
            attn::seal_commit_slots(sc, c.stream);
        }
        attn::SealStepSlots ss{};
        ss.format = state_->kv_format;
        ss.full_visits = k_full_visits;
        ss.slots_dev = slots_dev;
        ss.slot_accepted_dev = accepted_dev;
        ss.bucket_slots = B;
        ss.block_tables = state_->dev_block_tables;
        ss.max_pages_per_slot = state_->max_pages_per_slot;
        ss.k_page_stride_bytes = state_->k_page_stride_bytes;
        ss.v_page_stride_bytes = state_->v_page_stride_bytes;
        ss.aux_page_stride_bytes = state_->aux_page_stride_bytes;
        ss.win_slot_stride_bytes =
            state_->seal_win_slot_stride_elems * static_cast<int64_t>(sizeof(uint16_t));
        for (int f = 0; f < k_full_visits; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            ss.k_cache[f] = state_->k_full[fi];
            ss.v_cache[f] = state_->v_full[fi];
            ss.aux_cache[f] = state_->aux_full[fi];
            ss.k_win_base[f] = state_->k_win_at(f, 0);
            ss.v_win_base[f] = state_->v_win_at(f, 0);
        }
        attn::seal_step_slots(ss, c.stream);
    }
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

    const bool supports_s8tc_q6k = dense::supports_s8tc_q6k_topk(weights_->unembed, R, 1);
    BatchGraphKey key{};
    key.sampler =
        state_->batch_sampler.select_graph_key(req, pruned_unembed_.ready, supports_s8tc_q6k);
    key.bucket_slots = B;
    key.verify_bucket_rows = req.verify_bucket_rows;
    key.record_taps = req.record_taps;
    key.kv_format = state_->kv_format;

    const bool needs_sampler_softcap =
        key.sampler.head_path == models::HeadPath::pruned_topk ||
        (key.sampler.head_path == models::HeadPath::s8tc_q6k_topk &&
         key.sampler.pruned_top_k > 1);
    std::array<SlotSampling, k_max_active_slots> softcapped_sampling{};
    BatchRequest stage_req = req;
    if (needs_sampler_softcap && req.active_slots > 0) {
        for (int b = 0; b < req.active_slots; ++b) {
            SlotSampling ss = req.sampling[static_cast<std::size_t>(b)];
            if (ss.params.softcap <= 0.0f) ss.params.softcap = k_batch_logit_softcap;
            softcapped_sampling[static_cast<std::size_t>(b)] = ss;
        }
        stage_req.sampling = std::span<const SlotSampling>(
            softcapped_sampling.data(), static_cast<std::size_t>(req.active_slots));
    }
    state_->batch_sampler.stage_request(stage_req, s);

    std::memset(state_->host_batch_tokens_pinned, 0, static_cast<std::size_t>(R) * sizeof(int64_t));
    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        if (si.slot_id < 0) continue;
        state_->host_batch_tokens_pinned[si.offset_rows] = static_cast<int64_t>(si.token_id);
        const int draft_base = si.offset_rows - b;
        for (int j = 0; j < si.draft_tokens; ++j) {
            state_->host_batch_tokens_pinned[si.offset_rows + 1 + j] =
                static_cast<int64_t>(req.draft_token_ids[static_cast<std::size_t>(draft_base + j)]);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, state_->host_batch_tokens_pinned,
                               static_cast<std::size_t>(R) * sizeof(int64_t),
                               cudaMemcpyHostToDevice, s));

    bool was_capture = false;
    const bool use_graph = req.allow_graph && cfg_.use_cuda_graphs;
    if (use_graph) {
        const auto r = model::capture_or_replay(batch_graphs_, key, s, [&] {
            nn::Ctx c = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                      state_->batch_scratch_arena.capacity_bytes(), s);
            emit_batch_full(c, req, key);
        });
        was_capture = (r.status == model::GraphReplay::captured);
        if (r.status == model::GraphReplay::fallback) {
            nn::Ctx c = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                      state_->batch_scratch_arena.capacity_bytes(), s);
            emit_batch_full(c, req, key);
        }
        model::record_graph_result(
            req.is_spec_verify() ? perf::state().spec_graph : perf::state().decode_graph, r);
    } else {
        if (!cfg_.use_cuda_graphs) {
            (req.is_spec_verify() ? perf::state().spec_graph : perf::state().decode_graph)
                .hit(false, "disabled by config", false);
        }
        nn::Ctx c = nn::Ctx::over(state_->batch_scratch_arena.data(),
                                  state_->batch_scratch_arena.capacity_bytes(), s);
        emit_batch_full(c, req, key);
    }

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
        (key.sampler.head_path == models::HeadPath::dense_logits) ? state_->dev_batch_logits
                                                                  : nullptr;
    BatchResult res =
        state_->batch_sampler.download_and_commit(req, s, logits_for_logprobs, k_logits_stride);
    res.was_graph_capture = was_capture;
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
