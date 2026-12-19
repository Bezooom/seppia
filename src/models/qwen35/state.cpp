#include "models/qwen35/internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/nvfp4_decode.h"
#include "models/common/weight_helpers.h"
#include "nn/moe.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

int resolve_phys_slot(const State& st, SlotRef ref) {
    if (ref.kind == SlotKind::active) {
        SEPPIA_CHECK(ref.id >= 0 && ref.id < st.max_slots, "qwen35: active slot out of range");
        return ref.id;
    }
    SEPPIA_CHECK(ref.id >= 0 && ref.id < st.checkpoint_slots,
                 "qwen35: checkpoint slot out of range");
    return st.max_slots + ref.id;
}

void* byte_off(void* base, int slot, int64_t stride) noexcept {
    if (base == nullptr) return nullptr;
    return static_cast<std::byte*>(base) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

const void* byte_off_const(const void* base, int slot, int64_t stride) noexcept {
    if (base == nullptr) return nullptr;
    return static_cast<const std::byte*>(base) +
           static_cast<std::size_t>(slot) * static_cast<std::size_t>(stride);
}

void grow_and_zero_heap(cuda::Heap& heap, void* base, std::size_t target_bytes,
                        std::size_t chunk_bytes, Stream stream, cuda::VmmReservoir* reservoir) {
    const std::size_t prev = heap.mapped_bytes();
    cuda::vmm_grow_elastic(heap, target_bytes, reservoir, chunk_bytes);
    if (heap.mapped_bytes() > prev) {
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(base) + prev, 0,
                                   heap.mapped_bytes() - prev, stream));
    }
}

void drain_prefill_tok_ring(State& st) {
    for (std::size_t i = 0; i < st.ev_prefill_tok_done.size(); ++i) {
        if (st.prefill_tok_in_flight[i] && st.ev_prefill_tok_done[i]) {
            cuda::sync_stage(st.ev_prefill_tok_done[i]);
            st.prefill_tok_in_flight[i] = false;
        }
    }
    st.prefill_tok_ring_slot = 0;
}

}  // namespace

std::size_t Qwen35Runtime::kv_page_bytes_total() const noexcept {
    const KvPlaneBytes pb = layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    return static_cast<std::size_t>(state_->num_full) * pb.total();
}

std::size_t Qwen35Runtime::measure_slot_state_bytes() const noexcept {
    const std::size_t gdn_b =
        static_cast<std::size_t>(state_->num_gdn) *
        (2u * math::align_up(gdn_conv_elems(model_), std::size_t{64}) +
         math::align_up(gdn_rec_elems(model_), std::size_t{64})) *
        sizeof(float);
    const bool sealed = kv::is_sealed(state_->kv_fmt);
    const std::size_t seal_b =
        sealed ? static_cast<std::size_t>(state_->num_full) * 2u *
                     (math::align_up(kv::seal_sink_visit_bytes(model_), k_align) +
                      math::align_up(kv::seal_win_visit_bytes(model_), k_align))
               : 0;
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->max_pages_per_slot)) * sizeof(int32_t);
    return gdn_b + seal_b + bt_b + models::Sampler::per_slot_state_bytes(model_.vocab_size);
}

std::size_t Qwen35Runtime::measure_spec_verify_row_bytes() const noexcept {
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const std::size_t gdn_row =
        2u * static_cast<std::size_t>(state_->num_gdn) *
        static_cast<std::size_t>(2 * qkv_dim + 2 * v_heads) * sizeof(__nv_bfloat16);
    const std::size_t seal_row =
        kv::is_sealed(state_->kv_fmt)
            ? static_cast<std::size_t>(state_->num_full) * 2u *
                  static_cast<std::size_t>(model_.kv_heads * model_.head_dim) * sizeof(uint16_t)
            : 0;
    const std::size_t logits_row = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
    const std::size_t taps_row =
        num_taps_ > 0 ? static_cast<std::size_t>(num_taps_ * model_.hidden) * sizeof(uint16_t) : 0;
    return gdn_row + seal_row + logits_row + taps_row +
           models::Sampler::per_verify_row_bytes(model_.vocab_size);
}

BatchSpec Qwen35Runtime::batch_spec() const noexcept {
    BatchSpec s{};
    const bool has_rec = state_->num_gdn > 0;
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
    const std::size_t sampler_b = models::Sampler::per_slot_state_bytes(model_.vocab_size);
    const std::size_t bt_b =
        static_cast<std::size_t>(std::max(1, state_->max_pages_per_slot)) * sizeof(int32_t);
    s.checkpoint_bytes =
        s.slot_state_bytes > (sampler_b + bt_b) ? (s.slot_state_bytes - sampler_b - bt_b) : 0;
    s.max_neural_spec_slots = 32;
    s.max_suffix_spec_slots = k_max_active_slots;
    s.max_spec_verify_rows =
        state_->batch_pool_initialized ? state_->fitted_spec_verify_rows : k_max_spec_verify_rows;
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        s.max_slots = std::min(s.max_slots, k_spill_max_decode_rows);
        s.max_suffix_spec_slots = std::min(s.max_suffix_spec_slots, k_spill_max_decode_rows);
        s.max_spec_verify_rows = std::min(s.max_spec_verify_rows, k_spill_max_decode_rows);
    }
    s.spec_verify_row_bytes = measure_spec_verify_row_bytes();
    if (state_ != nullptr && state_->batch_pool_initialized && state_->max_slots >= 2 &&
        state_->dev_block_tables != nullptr && state_->dev_batch_logits != nullptr &&
        state_->host_prefill_tokens[0] != nullptr && state_->host_prefill_tokens[1] != nullptr) {
        s.packed_prefill_cap_tokens = std::min(prefill_chunk_cap(), state_->prefill_tok_cap);
    }
    s.has_offloaded_experts = (weights_ != nullptr && weights_->moe_host_layers > 0);
    s.supports_device_drafts = (weights_ != nullptr && !weights_->embed_on_host);
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int gdn_ck = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k;
    s.supports_batch_trees =
        s.supports_device_drafts && (state_->num_gdn == 0 || (gdn_hd == 128 && gdn_ck == 4));
    return s;
}

std::size_t Qwen35Runtime::finalize_reserve_bytes() const noexcept {
    std::size_t total = 0;
    if (cfg_.use_pruned_unembed && !state_->pruned_unembed.ready && weights_ != nullptr &&
        kernels::head::pruned::supports_weights(weights_->lm_head)) {
        total += state_->pruned_unembed.reserve_bytes(weights_->lm_head, model_.vocab_size);
    }
    if (!state_->batch_pool_initialized) {
        const int hidden = std::max(1, model_.hidden);
        const int min_chunk = std::min(prefill_chunk_cap(), 512);
        const std::size_t decode_est = std::max<std::size_t>(
            std::size_t{160} << 20, static_cast<std::size_t>(hidden) * 16384u);
        const std::size_t prefill_est =
            std::max<std::size_t>(std::size_t{192} << 20,
                                  static_cast<std::size_t>(min_chunk) * static_cast<std::size_t>(hidden) * 64u);
        const std::size_t vmm_round_est =
            static_cast<std::size_t>(std::max(0, state_->num_full)) * 3u * (std::size_t{2} << 20);
        const std::size_t fixed_misc = std::size_t{128} << 20;
        total += decode_est + prefill_est + vmm_round_est + fixed_misc;
    }
    return total;
}

void Qwen35Runtime::allocate_gdn_stash(int max_rows) {
    max_rows = std::max(max_rows, k_max_decode_m);
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const bool sealed = kv::is_sealed(state_->kv_fmt);

    Bump sb = Bump::measure();
    std::array<std::vector<std::size_t>, 2> qkv_off{};
    std::array<std::vector<std::size_t>, 2> cin_off{};
    std::array<std::vector<std::size_t>, 2> a_off{};
    std::array<std::vector<std::size_t>, 2> b_off{};
    const std::size_t qkv_b =
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(qkv_dim) *
        sizeof(__nv_bfloat16);
    const std::size_t ab_b =
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(v_heads) *
        sizeof(__nv_bfloat16);
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        qkv_off[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        cin_off[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        a_off[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        b_off[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            qkv_off[bu][gi] = model::bump_offset(sb, qkv_b, k_align);
            cin_off[bu][gi] = model::bump_offset(sb, qkv_b, k_align);
            a_off[bu][gi] = model::bump_offset(sb, ab_b, k_align);
            b_off[bu][gi] = model::bump_offset(sb, ab_b, k_align);
        }
    }
    const std::size_t desc_b =
        static_cast<std::size_t>(std::max(1, state_->num_gdn)) *
        sizeof(kernels::gdn::CommitLayerDesc);
    const std::size_t desc_off0 = model::bump_offset(sb, desc_b, k_align);
    const std::size_t desc_off1 = model::bump_offset(sb, desc_b, k_align);

    state_->gdn_stash_arena = cuda::Arena(sb.used_bytes(k_align));
    auto* base = static_cast<std::byte*>(state_->gdn_stash_arena.data());
    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        state_->gdn_qkv_conv_stash[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_conv_in_stash[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_a_stash[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_b_stash[bu].resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            state_->gdn_qkv_conv_stash[bu][gi] =
                reinterpret_cast<__nv_bfloat16*>(base + qkv_off[bu][gi]);
            state_->gdn_conv_in_stash[bu][gi] =
                reinterpret_cast<__nv_bfloat16*>(base + cin_off[bu][gi]);
            state_->gdn_a_stash[bu][gi] = reinterpret_cast<__nv_bfloat16*>(base + a_off[bu][gi]);
            state_->gdn_b_stash[bu][gi] = reinterpret_cast<__nv_bfloat16*>(base + b_off[bu][gi]);
        }
    }
    state_->dev_gdn_commit_descs[0] =
        reinterpret_cast<kernels::gdn::CommitLayerDesc*>(base + desc_off0);
    state_->dev_gdn_commit_descs[1] =
        reinterpret_cast<kernels::gdn::CommitLayerDesc*>(base + desc_off1);
    state_->gdn_stash_max_rows = max_rows;

    state_->seal_kv_stash.assign(static_cast<std::size_t>(state_->num_full), nullptr);
    if (sealed && state_->num_full > 0) {
        const std::size_t row_b =
            2u * static_cast<std::size_t>(model_.kv_heads) *
            static_cast<std::size_t>(model_.head_dim) * sizeof(uint16_t);
        const std::size_t layer_b = math::align_up(static_cast<std::size_t>(max_rows) * row_b, k_align);
        state_->seal_stash_arena =
            cuda::Arena(static_cast<std::size_t>(state_->num_full) * layer_b);
        auto* sbase = static_cast<std::byte*>(state_->seal_stash_arena.data());
        for (int f = 0; f < state_->num_full; ++f) {
            state_->seal_kv_stash[static_cast<std::size_t>(f)] =
                sbase + static_cast<std::size_t>(f) * layer_b;
        }
    } else {
        state_->seal_stash_arena = cuda::Arena{};
    }
    upload_gdn_commit_descs(stream_.get());
}

void Qwen35Runtime::upload_gdn_commit_descs(Stream stream) {
    if (state_->num_gdn <= 0 || state_->dev_gdn_commit_descs[0] == nullptr) return;
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = (2 * k_heads + v_heads) * gdn_hd;
    const int full_iv = effective_full_interval(model_);

    for (int bank = 0; bank < 2; ++bank) {
        const auto bu = static_cast<std::size_t>(bank);
        std::vector<kernels::gdn::CommitLayerDesc> descs(static_cast<std::size_t>(state_->num_gdn));
        for (int il = 0; il < model_.num_layers; ++il) {
            if (is_full_layer(il, full_iv)) continue;
            const int g = gdn_layer_slot(il, full_iv);
            const auto gi = static_cast<std::size_t>(g);
            const GdnWeights& gw = weights_->layers[static_cast<std::size_t>(il)].gdn;
            descs[gi] = kernels::gdn::CommitLayerDesc{
                .qkv_conv = state_->gdn_qkv_conv_stash[bu][gi],
                .conv_in = state_->gdn_conv_in_stash[bu][gi],
                .a = state_->gdn_a_stash[bu][gi],
                .b = state_->gdn_b_stash[bu][gi],
                .a_log = gw.a_log,
                .dt_bias = gw.dt_bias,
                .conv_state = state_->gdn_conv[bu][gi],
                .rec_state = state_->gdn_rec[gi],
                .qkv_stride = qkv_dim,
                .ba_stride = v_heads,
                .a_is_neg_exp = gw.a_is_neg_exp,
                .conv_slot_stride_elems = state_->gdn_conv_slot_stride_elems,
                .rec_slot_stride_elems = state_->gdn_rec_slot_stride_elems,
            };
            state_->pending_gdn.head_map = gw.head_map;
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_gdn_commit_descs[bu], descs.data(),
                                   descs.size() * sizeof(kernels::gdn::CommitLayerDesc),
                                   cudaMemcpyHostToDevice, stream));
    }
    cuda::sync_setup(stream);
}

void Qwen35Runtime::flush_pending_gdn_if_needed(Stream stream) {
    PendingGdnState& pg = state_->pending_gdn;
    if ((!pg.solo_active && !pg.batch_active) || state_->num_gdn <= 0) {
        pg.solo_active = false;
        pg.batch_active = false;
        pg.batch_has_trees = false;
        return;
    }
    const int bank = pg.cur_bank & 1;
    const auto bu = static_cast<std::size_t>(bank);
    if (pg.solo_active && state_->dev_gdn_commit_descs[bu] != nullptr &&
        state_->dev_flush_tree_commit != nullptr && state_->host_flush_tree_commit != nullptr) {
        if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
            cuda::sync_stage(state_->ev_flush_gdn_h2d_done);
            state_->flush_gdn_h2d_in_flight = false;
        }
        *state_->host_flush_tree_commit = pg.solo_commit;
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_tree_commit, state_->host_flush_tree_commit,
                                   sizeof(kernels::TreeCommit), cudaMemcpyHostToDevice, stream));
        if (state_->ev_flush_gdn_h2d_done) {
            state_->ev_flush_gdn_h2d_done.record(stream);
            state_->flush_gdn_h2d_in_flight = true;
        }
        const bool l2_persist_on =
            cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
        const auto shape = make_gdn_shape(model_, static_cast<std::size_t>(state_->num_gdn),
                                          cfg_.facts.l2_bytes, pg.head_map, 1, l2_persist_on);
        kernels::gdn::commit_all_layers(shape, state_->dev_gdn_commit_descs[bu], state_->num_gdn,
                                        state_->dev_flush_tree_commit, 0, stream);
        if (bank == 1) {
            const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
            for (int g = 0; g < state_->num_gdn; ++g) {
                const auto gi = static_cast<std::size_t>(g);
                CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[0][gi], state_->gdn_conv[1][gi], conv_b,
                                           cudaMemcpyDeviceToDevice, stream));
            }
        }
    } else if (pg.batch_active && pg.batch_bucket_slots > 0 &&
               state_->dev_gdn_commit_descs[bu] != nullptr &&
               state_->dev_flush_gdn_slots != nullptr &&
               state_->dev_flush_gdn_accepted != nullptr) {
        if (state_->flush_gdn_h2d_in_flight && state_->ev_flush_gdn_h2d_done) {
            cuda::sync_stage(state_->ev_flush_gdn_h2d_done);
            state_->flush_gdn_h2d_in_flight = false;
        }
        const auto n_slots = static_cast<std::size_t>(pg.batch_bucket_slots);
        std::memcpy(state_->host_flush_gdn_slots, pg.batch_slots.data(),
                    n_slots * sizeof(kernels::SlotInput));
        std::memcpy(state_->host_flush_gdn_accepted, pg.batch_accepted.data(),
                    n_slots * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_slots, state_->host_flush_gdn_slots,
                                   n_slots * sizeof(kernels::SlotInput), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_accepted, state_->host_flush_gdn_accepted,
                                   n_slots * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const kernels::SlotTreeCommit* flush_commits_dev = nullptr;
        if (pg.batch_has_trees && state_->dev_flush_gdn_commits != nullptr &&
            state_->host_flush_gdn_commits != nullptr) {
            std::memcpy(state_->host_flush_gdn_commits, pg.batch_commits.data(),
                        n_slots * sizeof(kernels::SlotTreeCommit));
            CUDA_CHECK(cudaMemcpyAsync(state_->dev_flush_gdn_commits,
                                       state_->host_flush_gdn_commits,
                                       n_slots * sizeof(kernels::SlotTreeCommit),
                                       cudaMemcpyHostToDevice, stream));
            flush_commits_dev = state_->dev_flush_gdn_commits;
        }
        if (state_->ev_flush_gdn_h2d_done) {
            state_->ev_flush_gdn_h2d_done.record(stream);
            state_->flush_gdn_h2d_in_flight = true;
        }
        const bool l2_persist_on =
            cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state;
        const auto shape = make_gdn_shape(model_, static_cast<std::size_t>(state_->num_gdn),
                                          cfg_.facts.l2_bytes, pg.head_map,
                                          std::max(1, pg.batch_active_count), l2_persist_on);
        kernels::gdn::commit_all_layers_slots(
            shape, state_->dev_gdn_commit_descs[bu], state_->num_gdn, state_->dev_flush_gdn_slots,
            state_->dev_flush_gdn_accepted, pg.batch_bucket_slots, stream, flush_commits_dev);
        if (bank == 1) {
            const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
            for (int b = 0; b < pg.batch_bucket_slots; ++b) {
                const int32_t slot_id = pg.batch_slots[static_cast<std::size_t>(b)].slot_id;
                if (slot_id < 0) continue;
                const std::size_t off =
                    static_cast<std::size_t>(slot_id) *
                    static_cast<std::size_t>(state_->gdn_conv_slot_stride_elems);
                for (int g = 0; g < state_->num_gdn; ++g) {
                    const auto gi = static_cast<std::size_t>(g);
                    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_conv[0][gi] + off,
                                               state_->gdn_conv[1][gi] + off, conv_b,
                                               cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }
    if (state_->dev_step_in != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(state_->dev_step_in->prev_slot_accepted, 0,
                                   sizeof(state_->dev_step_in->prev_slot_accepted), stream));
        CUDA_CHECK(cudaMemsetAsync(state_->dev_step_in->prev_slot_commits, 0,
                                   sizeof(state_->dev_step_in->prev_slot_commits), stream));
        CUDA_CHECK(cudaMemsetAsync(&state_->dev_step_in->prev_tree_commit, 0,
                                   sizeof(state_->dev_step_in->prev_tree_commit), stream));
        CUDA_CHECK(cudaMemsetAsync(&state_->dev_step_in->cur_gdn_bank, 0, sizeof(int32_t), stream));
    }
    pg = {};
}

void Qwen35Runtime::init_batch_pool(const PoolConfig& cfg) {
    SEPPIA_CHECK(cfg.max_slots >= 1 && cfg.max_slots <= k_max_active_slots,
                 "qwen35::init_batch_pool: max_slots out of range");
    SEPPIA_CHECK(cfg.reserved_kv_pages >= 1,
                 "qwen35::init_batch_pool: reserved_kv_pages must be >= 1");

    clear_all_graphs();
    Stream stream = stream_.get();
    state_->pending_gdn = {};

    const int page_tokens = kernels::attn::k_kv_page_tokens;
    const int reserved_pages = std::max(1, cfg.reserved_kv_pages);
    const int initial_pages =
        std::clamp(cfg.initial_kv_pages > 0 ? cfg.initial_kv_pages : reserved_pages, 1,
                   reserved_pages);
    const int max_ctx = reserved_pages * page_tokens;

    state_->max_slots = cfg.max_slots;
    state_->checkpoint_slots = std::clamp(cfg.checkpoint_slots, 0, k_max_checkpoint_slots);
    state_->total_slots = state_->max_slots + state_->checkpoint_slots;
    state_->max_kv_pages = reserved_pages;
    state_->mapped_kv_pages = initial_pages;
    state_->max_pages_per_slot = reserved_pages;
    state_->max_ctx = max_ctx;
    state_->kv_vmm = cfg_.kv_grow && cuda::vmm_supported();

    const KvPlaneBytes page_b = layer_kv_bytes(state_->kv_fmt, page_tokens, model_);
    state_->k_page_stride_bytes = static_cast<int64_t>(page_b.k);
    state_->v_page_stride_bytes = static_cast<int64_t>(page_b.v);
    state_->aux_page_stride_bytes = static_cast<int64_t>(page_b.aux);

    const std::size_t res_k = static_cast<std::size_t>(reserved_pages) * page_b.k;
    const std::size_t res_v = static_cast<std::size_t>(reserved_pages) * page_b.v;
    const std::size_t res_a = static_cast<std::size_t>(reserved_pages) * page_b.aux;
    const std::size_t init_k = static_cast<std::size_t>(initial_pages) * page_b.k;
    const std::size_t init_v = static_cast<std::size_t>(initial_pages) * page_b.v;
    const std::size_t init_a = static_cast<std::size_t>(initial_pages) * page_b.aux;

    const auto nf = static_cast<std::size_t>(state_->num_full);
    state_->k_cache.assign(nf, nullptr);
    state_->v_cache.assign(nf, nullptr);
    state_->aux_cache.assign(nf, nullptr);
    state_->k_heaps.clear();
    state_->v_heaps.clear();
    state_->aux_heaps.clear();
    state_->kv_arena = cuda::Arena{};

    if (state_->kv_vmm && nf > 0) {
        state_->k_heaps.resize(nf);
        state_->v_heaps.resize(nf);
        if (res_a > 0) state_->aux_heaps.resize(nf);
        const std::size_t k_chunk = std::max(page_b.k * 64u, std::size_t{2} << 20);
        const std::size_t v_chunk = std::max(page_b.v * 64u, std::size_t{2} << 20);
        const std::size_t a_chunk = std::max(page_b.aux * 64u, std::size_t{2} << 20);
        for (std::size_t f = 0; f < nf; ++f) {
            state_->k_heaps[f].reserve(res_k);
            state_->k_cache[f] = state_->k_heaps[f].base();
            grow_and_zero_heap(state_->k_heaps[f], state_->k_cache[f], init_k, k_chunk, stream,
                               &state_->vmm_reservoir);
            state_->v_heaps[f].reserve(res_v);
            state_->v_cache[f] = state_->v_heaps[f].base();
            grow_and_zero_heap(state_->v_heaps[f], state_->v_cache[f], init_v, v_chunk, stream,
                               &state_->vmm_reservoir);
            if (res_a > 0) {
                state_->aux_heaps[f].reserve(res_a);
                state_->aux_cache[f] = state_->aux_heaps[f].base();
                grow_and_zero_heap(state_->aux_heaps[f], state_->aux_cache[f], init_a, a_chunk,
                                   stream, &state_->vmm_reservoir);
            }
        }
    } else if (nf > 0) {
        state_->mapped_kv_pages = reserved_pages;
        Bump kb = Bump::measure();
        std::vector<std::size_t> k_off(nf), v_off(nf), a_off(nf, 0);
        for (std::size_t f = 0; f < nf; ++f) {
            k_off[f] = model::bump_offset(kb, res_k, k_align);
            v_off[f] = model::bump_offset(kb, res_v, k_align);
            if (res_a > 0) a_off[f] = model::bump_offset(kb, res_a, k_align);
        }
        state_->kv_arena = cuda::Arena(kb.used_bytes(k_align));
        CUDA_CHECK(cudaMemsetAsync(state_->kv_arena.data(), 0,
                                   state_->kv_arena.capacity_bytes(), stream));
        auto* base = static_cast<std::byte*>(state_->kv_arena.data());
        for (std::size_t f = 0; f < nf; ++f) {
            state_->k_cache[f] = base + k_off[f];
            state_->v_cache[f] = base + v_off[f];
            if (res_a > 0) state_->aux_cache[f] = base + a_off[f];
        }
    }

    const bool sealed = kv::is_sealed(state_->kv_fmt);
    state_->k_sink.assign(nf, nullptr);
    state_->v_sink.assign(nf, nullptr);
    state_->k_win.assign(nf, nullptr);
    state_->v_win.assign(nf, nullptr);
    if (sealed && nf > 0) {
        const std::size_t sink_b = math::align_up(kv::seal_sink_visit_bytes(model_), k_align);
        const std::size_t win_b = math::align_up(kv::seal_win_visit_bytes(model_), k_align);
        state_->sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
        state_->win_slot_stride_bytes = static_cast<int64_t>(win_b);
        const std::size_t slots_u = static_cast<std::size_t>(state_->total_slots);
        Bump sb = Bump::measure();
        std::vector<std::size_t> ks_off(nf), vs_off(nf), kw_off(nf), vw_off(nf);
        for (std::size_t f = 0; f < nf; ++f) {
            ks_off[f] = model::bump_offset(sb, slots_u * sink_b, k_align);
            vs_off[f] = model::bump_offset(sb, slots_u * sink_b, k_align);
            kw_off[f] = model::bump_offset(sb, slots_u * win_b, k_align);
            vw_off[f] = model::bump_offset(sb, slots_u * win_b, k_align);
        }
        state_->seal_arena = cuda::Arena(sb.used_bytes(k_align));
        CUDA_CHECK(cudaMemsetAsync(state_->seal_arena.data(), 0,
                                   state_->seal_arena.capacity_bytes(), stream));
        auto* base = static_cast<std::byte*>(state_->seal_arena.data());
        for (std::size_t f = 0; f < nf; ++f) {
            state_->k_sink[f] = base + ks_off[f];
            state_->v_sink[f] = base + vs_off[f];
            state_->k_win[f] = base + kw_off[f];
            state_->v_win[f] = base + vw_off[f];
        }
    } else {
        state_->seal_arena = cuda::Arena{};
        state_->sink_slot_stride_bytes = 0;
        state_->win_slot_stride_bytes = 0;
    }

    const auto ng = static_cast<std::size_t>(state_->num_gdn);
    const std::size_t conv_stride = math::align_up(gdn_conv_elems(model_), std::size_t{64});
    const std::size_t rec_layer_stride = math::align_up(gdn_rec_elems(model_), std::size_t{64});
    state_->gdn_conv_slot_stride_elems = static_cast<int64_t>(conv_stride);
    state_->gdn_rec_layer_stride_elems = static_cast<int64_t>(rec_layer_stride);
    state_->gdn_rec_slot_stride_elems = static_cast<int64_t>(ng * rec_layer_stride);
    state_->gdn_rec_base = nullptr;
    cuda::clear_l2_access_window(stream);
    if (state_->aux_stream) cuda::clear_l2_access_window(state_->aux_stream.get());
    state_->l2_persist_partition.reset();
    state_->l2_persist_spec = {};
    state_->l2_persist_window_bytes = 0;
    state_->l2_window_suspended = false;
    if (ng > 0) {
        const std::size_t slots_u = static_cast<std::size_t>(state_->total_slots);
        Bump gb = Bump::measure();
        std::array<std::vector<std::size_t>, 2> c_off{};
        for (int bank = 0; bank < 2; ++bank) {
            c_off[static_cast<std::size_t>(bank)].resize(ng);
            for (std::size_t g = 0; g < ng; ++g) {
                c_off[static_cast<std::size_t>(bank)][g] =
                    model::bump_offset(gb, slots_u * conv_stride * sizeof(float), k_align);
            }
        }
        const std::size_t rec_total_b =
            slots_u * static_cast<std::size_t>(state_->gdn_rec_slot_stride_elems) * sizeof(float);
        const std::size_t rec_base_off =
            rec_total_b > 0 ? model::bump_offset(gb, rec_total_b, k_align) : 0;
        state_->gdn_arena = cuda::Arena(gb.used_bytes(k_align));
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_arena.data(), 0,
                                   state_->gdn_arena.capacity_bytes(), stream));
        auto* base = static_cast<std::byte*>(state_->gdn_arena.data());
        for (int bank = 0; bank < 2; ++bank) {
            const auto bu = static_cast<std::size_t>(bank);
            state_->gdn_conv[bu].resize(ng);
            for (std::size_t g = 0; g < ng; ++g) {
                state_->gdn_conv[bu][g] = reinterpret_cast<float*>(base + c_off[bu][g]);
            }
        }
        state_->gdn_rec_base =
            rec_total_b > 0 ? reinterpret_cast<float*>(base + rec_base_off) : nullptr;
        state_->gdn_rec.resize(ng);
        for (std::size_t g = 0; g < ng; ++g) {
            state_->gdn_rec[g] =
                state_->gdn_rec_base +
                g * static_cast<std::size_t>(state_->gdn_rec_layer_stride_elems);
        }

        const std::size_t per_slot_rec_bytes =
            static_cast<std::size_t>(state_->gdn_rec_slot_stride_elems) * sizeof(float);
        const std::size_t per_slot_gdn_bytes =
            per_slot_rec_bytes +
            ng * static_cast<std::size_t>(state_->gdn_conv_slot_stride_elems) * sizeof(float);
        if (cfg_.profile.precision.paths.l2_persist == gpu::L2PersistMode::active_state &&
            state_->gdn_rec_base != nullptr && per_slot_rec_bytes > 0 &&
            cfg_.facts.persisting_l2_max_bytes > 0 &&
            per_slot_gdn_bytes * 10u <= cfg_.facts.l2_bytes * 9u) {
            const std::size_t max_win = cfg_.facts.access_policy_max_window_bytes > 0
                                            ? cfg_.facts.access_policy_max_window_bytes
                                            : per_slot_rec_bytes;
            const std::size_t win_bytes = std::min(per_slot_rec_bytes, max_win);
            const std::size_t part_bytes = std::min(win_bytes, cfg_.facts.persisting_l2_max_bytes);
            if (part_bytes > 0 && win_bytes > 0) {
                state_->l2_persist_partition = cuda::L2PersistPartition(part_bytes);
                const float hit_ratio =
                    std::min(1.0f, static_cast<float>(part_bytes) / static_cast<float>(win_bytes));
                const cuda::L2WindowSpec spec{
                    .base_ptr = state_->gdn_rec_base,
                    .num_bytes = win_bytes,
                    .hit_ratio = hit_ratio,
                    .hit_prop = cudaAccessPropertyPersisting,
                    .miss_prop = cudaAccessPropertyStreaming,
                };
                if (cuda::apply_l2_access_window(stream, spec)) {
                    if (state_->aux_stream) {
                        (void)cuda::apply_l2_access_window(state_->aux_stream.get(), spec);
                    }
                    state_->l2_persist_spec = spec;
                    state_->l2_persist_window_bytes = win_bytes;
                    state_->l2_window_suspended = false;
                    perf::state().l2_persist.hit(true);
                } else {
                    state_->l2_persist_partition.reset();
                    perf::state().l2_persist.hit(false, "apply_failed", true);
                }
            }
        } else if (cfg_.profile.precision.paths.l2_persist != gpu::L2PersistMode::active_state) {
            perf::state().l2_persist.hit(false, "disabled by profile", false);
        } else if (per_slot_gdn_bytes * 10u > cfg_.facts.l2_bytes * 9u) {
            perf::state().l2_persist.hit(false, "state exceeds L2", false);
        } else {
            perf::state().l2_persist.hit(false, "unavailable", false);
        }
    }

    const int max_verify_rows = std::clamp(
        std::max({cfg.max_spec_verify_rows, cfg.max_slots, k_max_decode_m}), k_max_decode_m,
        k_max_step_rows);
    state_->fitted_spec_verify_rows = max_verify_rows;
    state_->batch_logits_rows = static_cast<int>(step_row_bucket_for(max_verify_rows));

    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const kernels::moe::Shape mshape = nn::moe_shape(model_);
    const auto router_ws = kernels::dense::workspace_bytes(
        cfg_.facts, cfg_.profile.precision.paths, kernels::dense::k_max_batch_decode_m,
        mshape.experts);
    kernels::moe::WorkspaceBytes moe_ws = kernels::moe::workspace_bytes(
        nn::moe_policy(cfg_.facts, cfg_.profile.precision.paths),
        std::max(state_->batch_logits_rows, kernels::moe::k_s8tc_max_decode_m), 0, mshape);
    moe_ws.scratch_bytes = std::max(
        moe_ws.scratch_bytes,
        kernels::moe::nvfp4_bf16tc_scratch_bytes(kernels::moe::k_nvfp4_max_decode_m, mshape));
    Bump fb = Bump::measure();
    const std::size_t off_in = model::bump_offset(fb, sizeof(StepInDev), k_align);
    const std::size_t off_out = model::bump_offset(fb, sizeof(StepOutDev), k_align);
    const std::size_t off_logits =
        model::bump_offset(fb, static_cast<std::size_t>(state_->batch_logits_rows) *
                                   static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                           k_align);
    const std::size_t off_final_h =
        model::bump_offset(fb, static_cast<std::size_t>(state_->batch_logits_rows) *
                                   static_cast<std::size_t>(model_.hidden) * sizeof(__nv_bfloat16),
                           k_align);
    const std::size_t emb_stage_bytes =
        weights_->embed_on_host ? (static_cast<std::size_t>(state_->batch_logits_rows) *
                                   static_cast<std::size_t>(model_.hidden) * sizeof(__nv_bfloat16))
                                : 0u;
    const std::size_t off_emb_stage =
        emb_stage_bytes > 0 ? model::bump_offset(fb, emb_stage_bytes, k_align) : 0u;
    const std::size_t off_bt = model::bump_offset(
        fb, static_cast<std::size_t>(state_->max_slots) *
                static_cast<std::size_t>(state_->max_pages_per_slot) * sizeof(int32_t),
        k_align);
    const std::size_t off_slots = model::bump_offset(
        fb, static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotInput), k_align);
    const std::size_t off_trees = model::bump_offset(
        fb, static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::TreeSpec), k_align);
    const std::size_t off_tree_spec = model::bump_offset(fb, sizeof(kernels::TreeSpec), k_align);
    const std::size_t off_flush_tree_commit =
        model::bump_offset(fb, sizeof(kernels::TreeCommit), k_align);
    const std::size_t off_flush_slots = model::bump_offset(
        fb, static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotInput), k_align);
    const std::size_t off_flush_acc = model::bump_offset(
        fb, static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t), k_align);
    const std::size_t off_flush_commits = model::bump_offset(
        fb, static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotTreeCommit), k_align);
    const std::size_t off_gdn_cnt = model::bump_offset(
        fb, static_cast<std::size_t>(state_->batch_logits_rows) * static_cast<std::size_t>(v_heads) *
                sizeof(int32_t),
        k_align);
    const std::size_t off_r_ws = model::bump_offset(fb, router_ws.scratch_bytes, k_align);
    const std::size_t off_r_cnt = model::bump_offset(fb, router_ws.counter_bytes, k_align);
    const std::size_t off_m_ws = model::bump_offset(fb, moe_ws.scratch_bytes, k_align);
    const std::size_t off_m_cnt = model::bump_offset(fb, moe_ws.counter_bytes, k_align);
    const std::size_t off_topk_ids = model::bump_offset(
        fb, static_cast<std::size_t>(state_->batch_logits_rows) * k_graph_top_k * sizeof(int32_t),
        k_align);
    const std::size_t off_topk_vals = model::bump_offset(
        fb, static_cast<std::size_t>(state_->batch_logits_rows) * k_graph_top_k * sizeof(float),
        k_align);

    state_->fixed_arena = cuda::Arena(fb.used_bytes(k_align));
    CUDA_CHECK(cudaMemsetAsync(state_->fixed_arena.data(), 0,
                               state_->fixed_arena.capacity_bytes(), stream));
    auto* fbase = static_cast<std::byte*>(state_->fixed_arena.data());
    state_->dev_step_in = reinterpret_cast<StepInDev*>(fbase + off_in);
    state_->dev_step_out = reinterpret_cast<StepOutDev*>(fbase + off_out);
    state_->dev_batch_logits = reinterpret_cast<float*>(fbase + off_logits);
    state_->dev_final_h = reinterpret_cast<__nv_bfloat16*>(fbase + off_final_h);
    state_->dev_embed_stage =
        emb_stage_bytes > 0 ? reinterpret_cast<__nv_bfloat16*>(fbase + off_emb_stage) : nullptr;
    state_->dev_block_tables = reinterpret_cast<int32_t*>(fbase + off_bt);
    state_->dev_batch_slots = reinterpret_cast<kernels::SlotInput*>(fbase + off_slots);
    state_->dev_batch_trees = reinterpret_cast<kernels::TreeSpec*>(fbase + off_trees);
    state_->dev_tree_spec = reinterpret_cast<kernels::TreeSpec*>(fbase + off_tree_spec);
    state_->dev_flush_tree_commit =
        reinterpret_cast<kernels::TreeCommit*>(fbase + off_flush_tree_commit);
    state_->dev_flush_gdn_slots = reinterpret_cast<kernels::SlotInput*>(fbase + off_flush_slots);
    state_->dev_flush_gdn_accepted = reinterpret_cast<int32_t*>(fbase + off_flush_acc);
    state_->dev_flush_gdn_commits =
        reinterpret_cast<kernels::SlotTreeCommit*>(fbase + off_flush_commits);
    state_->dev_gdn_head_counters = reinterpret_cast<int32_t*>(fbase + off_gdn_cnt);
    state_->router_scratch = router_ws.scratch_bytes > 0 ? (fbase + off_r_ws) : nullptr;
    state_->router_scratch_bytes = router_ws.scratch_bytes;
    state_->router_counters =
        router_ws.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(fbase + off_r_cnt) : nullptr;
    state_->router_counter_bytes = router_ws.counter_bytes;
    state_->moe_scratch = moe_ws.scratch_bytes > 0 ? (fbase + off_m_ws) : nullptr;
    state_->moe_scratch_bytes = moe_ws.scratch_bytes;
    state_->moe_counters =
        moe_ws.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(fbase + off_m_cnt) : nullptr;
    state_->moe_counter_bytes = moe_ws.counter_bytes;
    state_->dev_topk_ids = reinterpret_cast<int32_t*>(fbase + off_topk_ids);
    state_->dev_topk_vals = reinterpret_cast<float*>(fbase + off_topk_vals);

    state_->step_io.allocate();

    drain_prefill_tok_ring(*state_);
    state_->host_prefill_tokens = {nullptr, nullptr};
    state_->prefill_tok_cap = 0;
    state_->rope_pos_delta.fill(0);

    const int tok_cap = k_max_prefill_chunk_tokens;
    const std::size_t slot_bytes =
        math::align_up(static_cast<std::size_t>(tok_cap) * sizeof(int32_t), k_align);
    if (auto p = cuda::try_pin(2u * slot_bytes, cuda::k_default_pin_headroom_bytes)) {
        state_->prefill_tok_pinned = std::move(*p);
        auto* tok_base = state_->prefill_tok_pinned.data();
        state_->host_prefill_tokens[0] = reinterpret_cast<int32_t*>(tok_base);
        state_->host_prefill_tokens[1] = reinterpret_cast<int32_t*>(tok_base + slot_bytes);
        state_->prefill_tok_cap = tok_cap;
    } else {
        state_->prefill_tok_pinned.reset();
        perf::state().note("unpinned_host", "qwen35: prefill token staging fell back to pageable");
    }

    const std::size_t sp_draft_b =
        math::align_up(sizeof(int32_t) * (1u + static_cast<std::size_t>(k_max_step_rows)), k_align);
    const std::size_t sp_trees_b = math::align_up(
        static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::TreeSpec), k_align);
    const std::size_t sp_fslots_b = math::align_up(
        static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotInput), k_align);
    const std::size_t sp_facc_b =
        math::align_up(static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t), k_align);
    const std::size_t sp_fcommits_b = math::align_up(
        static_cast<std::size_t>(k_max_active_slots) * sizeof(kernels::SlotTreeCommit), k_align);
    const std::size_t sp_ftree_b = math::align_up(sizeof(kernels::TreeCommit), k_align);
    const std::size_t sp_tmeta_b = math::align_up(sizeof(draft::TreeDraftMeta), k_align);
    const std::size_t sp_page_upd_b =
        math::align_up(static_cast<std::size_t>(k_max_active_slots) * sizeof(int32_t), k_align);
    const std::size_t spec_io_bytes = sp_draft_b + sp_trees_b + sp_fslots_b + sp_facc_b +
                                      sp_fcommits_b + sp_ftree_b + sp_tmeta_b + sp_page_upd_b;
    if (auto sp = cuda::try_pin(spec_io_bytes, cuda::k_default_pin_headroom_bytes)) {
        state_->spec_io_pinned = std::move(*sp);
    } else {
        perf::state().note("unpinned_host", "qwen35: spec IO staging fell back to pageable");
        state_->spec_io_pinned = cuda::PinnedHost::unpinned(spec_io_bytes);
    }
    auto* sp_base = state_->spec_io_pinned.data();
    state_->host_draft_count = reinterpret_cast<int32_t*>(sp_base);
    state_->host_draft_tokens = state_->host_draft_count + 1;
    state_->host_batch_trees = reinterpret_cast<kernels::TreeSpec*>(sp_base + sp_draft_b);
    state_->host_flush_gdn_slots =
        reinterpret_cast<kernels::SlotInput*>(sp_base + sp_draft_b + sp_trees_b);
    state_->host_flush_gdn_accepted =
        reinterpret_cast<int32_t*>(sp_base + sp_draft_b + sp_trees_b + sp_fslots_b);
    state_->host_flush_gdn_commits = reinterpret_cast<kernels::SlotTreeCommit*>(
        sp_base + sp_draft_b + sp_trees_b + sp_fslots_b + sp_facc_b);
    state_->host_flush_tree_commit = reinterpret_cast<kernels::TreeCommit*>(
        sp_base + sp_draft_b + sp_trees_b + sp_fslots_b + sp_facc_b + sp_fcommits_b);
    state_->host_tree_meta = reinterpret_cast<draft::TreeDraftMeta*>(
        sp_base + sp_draft_b + sp_trees_b + sp_fslots_b + sp_facc_b + sp_fcommits_b + sp_ftree_b);
    state_->host_page_updates = reinterpret_cast<int32_t*>(
        sp_base + sp_draft_b + sp_trees_b + sp_fslots_b + sp_facc_b + sp_fcommits_b + sp_ftree_b +
        sp_tmeta_b);

    state_->host_block_tables.assign(static_cast<std::size_t>(state_->max_slots),
                                     std::vector<int32_t>(static_cast<std::size_t>(reserved_pages)));
    for (int s = 0; s < state_->max_slots; ++s) {
        auto& bt = state_->host_block_tables[static_cast<std::size_t>(s)];
        for (int p = 0; p < reserved_pages; ++p) bt[static_cast<std::size_t>(p)] = p;
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_block_tables + static_cast<std::size_t>(s) * reserved_pages, bt.data(),
            bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    allocate_gdn_stash(state_->batch_logits_rows);

    if (cfg_.use_pruned_unembed && !state_->pruned_unembed.ready) {
        state_->pruned_unembed.init(weights_->lm_head, model_.vocab_size, cfg_.facts, stream,
                                    std::size_t{256} << 20,
                                    "qwen35: pruned unembed skipped (VRAM headroom)",
                                    cfg_.vram_floor_bytes);
    }
    state_->sampler.init(model_.vocab_size, state_->max_slots, state_->batch_logits_rows, 0.0f,
                         kernels::head::pruned::k_max_batch_rows, k_graph_top_k);

    ensure_cvec_uploaded();
    if (num_taps_ > 0) ensure_taps_capacity(state_->batch_logits_rows, num_taps_);
    state_->batch_pool_initialized = true;
    ensure_decode_scratch();
    cuda::sync_setup(stream);
}

int Qwen35Runtime::grow_kv_pages(int target_pages) {
    if (!state_->batch_pool_initialized || !state_->kv_vmm) return state_->mapped_kv_pages;
    target_pages = std::clamp(target_pages, state_->mapped_kv_pages, state_->max_kv_pages);
    if (target_pages <= state_->mapped_kv_pages) return state_->mapped_kv_pages;

    Stream stream = stream_.get();
    const KvPlaneBytes page_b =
        layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    const std::size_t k_chunk = std::max(page_b.k * 64u, std::size_t{2} << 20);
    const std::size_t v_chunk = std::max(page_b.v * 64u, std::size_t{2} << 20);
    const std::size_t a_chunk = std::max(page_b.aux * 64u, std::size_t{2} << 20);
    const std::size_t need_k = static_cast<std::size_t>(target_pages) * page_b.k;
    const std::size_t need_v = static_cast<std::size_t>(target_pages) * page_b.v;
    const std::size_t need_a = static_cast<std::size_t>(target_pages) * page_b.aux;

    const auto nf = static_cast<std::size_t>(state_->num_full);
    if (weights_->spill_moe != nullptr && target_pages > state_->mapped_kv_pages) {
        const std::size_t delta_pages = static_cast<std::size_t>(target_pages - state_->mapped_kv_pages);
        const std::size_t need_bytes = nf * delta_pages * (page_b.k + page_b.v + page_b.aux);
        const std::size_t usable_vram = vram::usable_bytes_above_floor(-1, cfg_.vram_floor_bytes);
        constexpr std::size_t k_headroom = std::size_t{256} << 20;
        if (usable_vram < need_bytes + k_headroom) {
            const std::size_t deficit = (need_bytes + k_headroom) - usable_vram;
            (void)weights_->spill_moe->set_kv_lend_bytes(
                weights_->spill_moe->lent_bytes() + deficit, stream);
        }
    }
    try {
        for (std::size_t f = 0; f < nf; ++f) {
            grow_and_zero_heap(state_->k_heaps[f], state_->k_cache[f], need_k, k_chunk, stream,
                               &state_->vmm_reservoir);
            grow_and_zero_heap(state_->v_heaps[f], state_->v_cache[f], need_v, v_chunk, stream,
                               &state_->vmm_reservoir);
            if (!state_->aux_heaps.empty()) {
                grow_and_zero_heap(state_->aux_heaps[f], state_->aux_cache[f], need_a, a_chunk,
                                   stream, &state_->vmm_reservoir);
            }
        }
        state_->mapped_kv_pages = target_pages;
    } catch (...) {
        const std::size_t keep_k = static_cast<std::size_t>(state_->mapped_kv_pages) * page_b.k;
        const std::size_t keep_v = static_cast<std::size_t>(state_->mapped_kv_pages) * page_b.v;
        const std::size_t keep_a = static_cast<std::size_t>(state_->mapped_kv_pages) * page_b.aux;
        for (std::size_t f = 0; f < nf; ++f) {
            (void)cuda::vmm_shrink_elastic(state_->k_heaps[f], keep_k, nullptr,
                                           &state_->vmm_reservoir);
            (void)cuda::vmm_shrink_elastic(state_->v_heaps[f], keep_v, nullptr,
                                           &state_->vmm_reservoir);
            if (!state_->aux_heaps.empty()) {
                (void)cuda::vmm_shrink_elastic(state_->aux_heaps[f], keep_a, nullptr,
                                               &state_->vmm_reservoir);
            }
        }
    }
    return state_->mapped_kv_pages;
}

int Qwen35Runtime::shrink_kv_pages(int target_pages) {
    if (!state_->batch_pool_initialized || !state_->kv_vmm) return state_->mapped_kv_pages;
    target_pages = std::clamp(target_pages, 1, state_->mapped_kv_pages);
    if (target_pages >= state_->mapped_kv_pages) return state_->mapped_kv_pages;

    Stream stream = stream_.get();
    cuda::sync_setup(stream);
    const KvPlaneBytes page_b =
        layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    const std::size_t keep_k = static_cast<std::size_t>(target_pages) * page_b.k;
    const std::size_t keep_v = static_cast<std::size_t>(target_pages) * page_b.v;
    const std::size_t keep_a = static_cast<std::size_t>(target_pages) * page_b.aux;
    const auto nf = static_cast<std::size_t>(state_->num_full);
    for (std::size_t f = 0; f < nf; ++f) {
        (void)cuda::vmm_shrink_elastic(state_->k_heaps[f], keep_k, nullptr,
                                       &state_->vmm_reservoir);
        (void)cuda::vmm_shrink_elastic(state_->v_heaps[f], keep_v, nullptr,
                                       &state_->vmm_reservoir);
        if (!state_->aux_heaps.empty()) {
            (void)cuda::vmm_shrink_elastic(state_->aux_heaps[f], keep_a, nullptr,
                                           &state_->vmm_reservoir);
        }
    }
    state_->mapped_kv_pages = target_pages;
    if (weights_->spill_moe != nullptr && weights_->spill_moe->lent_bytes() > 0) {
        (void)weights_->spill_moe->set_kv_lend_bytes(0, stream);
    }
    return state_->mapped_kv_pages;
}

void Qwen35Runtime::reset_state() {
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);
    if (weights_ != nullptr && weights_->spill_moe != nullptr) {
        if (state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(state_->pending_spill_settle_rows);
            state_->pending_spill_settle_rows = 0;
        }
        weights_->spill_moe->recover(stream);
    }
    if (state_->gdn_arena.capacity_bytes() > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->gdn_arena.data(), 0,
                                   state_->gdn_arena.capacity_bytes(), stream));
    }
    if (state_->seal_arena.capacity_bytes() > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->seal_arena.data(), 0,
                                   state_->seal_arena.capacity_bytes(), stream));
    }
    drain_prefill_tok_ring(*state_);
    state_->rope_pos_delta.fill(0);
    state_->pending_gdn = {};
    for (int s = 0; s < state_->max_slots; ++s) state_->sampler.reset_slot(s, stream);
}

void Qwen35Runtime::reset_slot(int32_t slot_id) {
    if (!state_->batch_pool_initialized) {
        reset_state();
        return;
    }
    SEPPIA_CHECK(slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen35::reset_slot: slot_id out of range");
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);
    const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
    const std::size_t rec_b = gdn_rec_elems(model_) * sizeof(float);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        for (int bank = 0; bank < 2; ++bank) {
            float* cp = state_->gdn_conv[static_cast<std::size_t>(bank)][gi] +
                        static_cast<std::size_t>(slot_id) * state_->gdn_conv_slot_stride_elems;
            CUDA_CHECK(cudaMemsetAsync(cp, 0, conv_b, stream));
        }
        float* rp = state_->gdn_rec[gi] +
                    static_cast<std::size_t>(slot_id) * state_->gdn_rec_slot_stride_elems;
        CUDA_CHECK(cudaMemsetAsync(rp, 0, rec_b, stream));
    }
    if (kv::is_sealed(state_->kv_fmt)) {
        const std::size_t sink_b = kv::seal_sink_visit_bytes(model_);
        const std::size_t win_b = kv::seal_win_visit_bytes(model_);
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            CUDA_CHECK(cudaMemsetAsync(
                byte_off(state_->k_sink[fi], slot_id, state_->sink_slot_stride_bytes), 0, sink_b,
                stream));
            CUDA_CHECK(cudaMemsetAsync(
                byte_off(state_->v_sink[fi], slot_id, state_->sink_slot_stride_bytes), 0, sink_b,
                stream));
            CUDA_CHECK(cudaMemsetAsync(
                byte_off(state_->k_win[fi], slot_id, state_->win_slot_stride_bytes), 0, win_b,
                stream));
            CUDA_CHECK(cudaMemsetAsync(
                byte_off(state_->v_win[fi], slot_id, state_->win_slot_stride_bytes), 0, win_b,
                stream));
        }
    }
    state_->rope_pos_delta[static_cast<std::size_t>(slot_id)] = 0;
    state_->sampler.reset_slot(slot_id, stream);
}

void Qwen35Runtime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    SEPPIA_CHECK(state_->batch_pool_initialized && slot_id >= 0 && slot_id < state_->max_slots,
                 "qwen35::set_slot_pages: invalid slot");
    SEPPIA_CHECK(static_cast<int>(page_ids.size()) <= state_->max_pages_per_slot,
                 "qwen35::set_slot_pages: page_ids exceed max_pages_per_slot");
    auto& bt = state_->host_block_tables[static_cast<std::size_t>(slot_id)];
    std::copy(page_ids.begin(), page_ids.end(), bt.begin());
    if (!page_ids.empty()) {
        int32_t* dst = state_->dev_block_tables +
                       static_cast<std::size_t>(slot_id) * state_->max_pages_per_slot;
        CUDA_CHECK(cudaMemcpyAsync(dst, bt.data(), page_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_.get()));
    }
}

void Qwen35Runtime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                       std::span<const int32_t> history_tokens) {
    if (!state_->batch_pool_initialized) return;
    state_->sampler.set_slot_modifiers(slot_id, sampling, history_tokens, stream_.get());
}

void Qwen35Runtime::copy_slot(SlotRef dst, SlotRef src) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "qwen35::copy_slot: pool not initialized");
    const int d_phys = resolve_phys_slot(*state_, dst);
    const int s_phys = resolve_phys_slot(*state_, src);
    if (d_phys == s_phys) return;

    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);
    const int bank = state_->pending_gdn.cur_bank & 1;
    const auto bu = static_cast<std::size_t>(bank);
    const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
    const std::size_t rec_b = gdn_rec_elems(model_) * sizeof(float);

    std::vector<cuda::DmaCopy> ops;
    ops.reserve(static_cast<std::size_t>(state_->num_gdn) * 3u +
                static_cast<std::size_t>(state_->num_full) * 4u);
    for (int g = 0; g < state_->num_gdn; ++g) {
        const auto gi = static_cast<std::size_t>(g);
        const float* sc = state_->gdn_conv[bu][gi] +
                          static_cast<std::size_t>(s_phys) * state_->gdn_conv_slot_stride_elems;
        for (int b = 0; b < 2; ++b) {
            float* dc = state_->gdn_conv[static_cast<std::size_t>(b)][gi] +
                        static_cast<std::size_t>(d_phys) * state_->gdn_conv_slot_stride_elems;
            ops.push_back(cuda::DmaCopy{dc, sc, conv_b});
        }
        const float* sr = state_->gdn_rec[gi] +
                          static_cast<std::size_t>(s_phys) * state_->gdn_rec_slot_stride_elems;
        float* dr = state_->gdn_rec[gi] +
                    static_cast<std::size_t>(d_phys) * state_->gdn_rec_slot_stride_elems;
        ops.push_back(cuda::DmaCopy{dr, sr, rec_b});
    }
    if (kv::is_sealed(state_->kv_fmt)) {
        const std::size_t sink_b = kv::seal_sink_visit_bytes(model_);
        const std::size_t win_b = kv::seal_win_visit_bytes(model_);
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            ops.push_back(cuda::DmaCopy{
                byte_off(state_->k_sink[fi], d_phys, state_->sink_slot_stride_bytes),
                byte_off_const(state_->k_sink[fi], s_phys, state_->sink_slot_stride_bytes),
                sink_b});
            ops.push_back(cuda::DmaCopy{
                byte_off(state_->v_sink[fi], d_phys, state_->sink_slot_stride_bytes),
                byte_off_const(state_->v_sink[fi], s_phys, state_->sink_slot_stride_bytes),
                sink_b});
            ops.push_back(cuda::DmaCopy{
                byte_off(state_->k_win[fi], d_phys, state_->win_slot_stride_bytes),
                byte_off_const(state_->k_win[fi], s_phys, state_->win_slot_stride_bytes), win_b});
            ops.push_back(cuda::DmaCopy{
                byte_off(state_->v_win[fi], d_phys, state_->win_slot_stride_bytes),
                byte_off_const(state_->v_win[fi], s_phys, state_->win_slot_stride_bytes), win_b});
        }
    }
    state_->rope_pos_delta[static_cast<std::size_t>(d_phys)] =
        state_->rope_pos_delta[static_cast<std::size_t>(s_phys)];
    state_->dma_batch.copy_async(ops, stream);
}

void Qwen35Runtime::copy_kv_pages(std::span<const int32_t> dst_pages,
                                  std::span<const int32_t> src_pages) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "qwen35::copy_kv_pages: pool not initialized");
    SEPPIA_CHECK(dst_pages.size() == src_pages.size(), "qwen35::copy_kv_pages: size mismatch");
    if (dst_pages.empty() || state_->num_full <= 0) return;
    const KvPlaneBytes pb =
        layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    Stream s = stream_.get();
    for (std::size_t i = 0; i < dst_pages.size(); ++i) {
        const int32_t dst_pid = dst_pages[i];
        const int32_t src_pid = src_pages[i];
        SEPPIA_CHECK(dst_pid >= 0 && dst_pid < state_->mapped_kv_pages && src_pid >= 0 &&
                         src_pid < state_->mapped_kv_pages,
                     "qwen35::copy_kv_pages: page_id out of range");
        if (dst_pid == src_pid) continue;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (pb.k > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    byte_off(state_->k_cache[fi], dst_pid, state_->k_page_stride_bytes),
                    byte_off_const(state_->k_cache[fi], src_pid, state_->k_page_stride_bytes), pb.k,
                    cudaMemcpyDeviceToDevice, s));
            }
            if (pb.v > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    byte_off(state_->v_cache[fi], dst_pid, state_->v_page_stride_bytes),
                    byte_off_const(state_->v_cache[fi], src_pid, state_->v_page_stride_bytes), pb.v,
                    cudaMemcpyDeviceToDevice, s));
            }
            if (pb.aux > 0 && state_->aux_cache[fi] != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(
                    byte_off(state_->aux_cache[fi], dst_pid, state_->aux_page_stride_bytes),
                    byte_off_const(state_->aux_cache[fi], src_pid, state_->aux_page_stride_bytes),
                    pb.aux, cudaMemcpyDeviceToDevice, s));
            }
        }
    }
}

std::size_t Qwen35Runtime::pack_pages(std::span<const int32_t> page_ids,
                                      std::optional<SlotRef> state_slot, void* dst_dev,
                                      std::size_t dst_cap_bytes, std::size_t byte_offset,
                                      Stream aux_stream) {
    SEPPIA_CHECK(state_->batch_pool_initialized, "qwen35::pack_pages: pool not initialized");
    const bool measure_only = (dst_dev == nullptr || dst_cap_bytes == 0);
    Stream stream = aux_stream != nullptr ? aux_stream : stream_.get();
    if (!measure_only) {
        flush_pending_gdn_if_needed(stream_.get());
        if (aux_stream != nullptr && aux_stream != stream_.get()) {
            CUDA_CHECK(cudaEventRecord(state_->fork_event.get(), stream_.get()));
            CUDA_CHECK(cudaStreamWaitEvent(aux_stream, state_->fork_event.get(), 0));
        }
    }

    auto* out = static_cast<std::byte*>(dst_dev);
    std::vector<cuda::DmaCopy> ops;
    std::size_t cursor = 0;
    std::size_t wrote = 0;
    auto emit_copy = [&](const void* src_ptr, std::size_t len) {
        if (len == 0) return;
        const std::size_t end = cursor + len;
        if (!measure_only && end > byte_offset && cursor < byte_offset + dst_cap_bytes) {
            const std::size_t lo = std::max(cursor, byte_offset);
            const std::size_t hi = std::min(end, byte_offset + dst_cap_bytes);
            const std::size_t chunk = hi - lo;
            ops.push_back(cuda::DmaCopy{out + (lo - byte_offset),
                                        static_cast<const std::byte*>(src_ptr) + (lo - cursor),
                                        chunk});
            wrote += chunk;
        }
        cursor = end;
    };
    const KvPlaneBytes pb =
        layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    for (int32_t pid : page_ids) {
        SEPPIA_CHECK(pid >= 0 && pid < state_->mapped_kv_pages,
                     "qwen35::pack_pages: page_id out of range");
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            emit_copy(byte_off_const(state_->k_cache[fi], pid, state_->k_page_stride_bytes), pb.k);
            emit_copy(byte_off_const(state_->v_cache[fi], pid, state_->v_page_stride_bytes), pb.v);
            if (pb.aux > 0) {
                emit_copy(byte_off_const(state_->aux_cache[fi], pid, state_->aux_page_stride_bytes),
                          pb.aux);
            }
        }
    }
    if (state_slot.has_value()) {
        const int phys = resolve_phys_slot(*state_, *state_slot);
        const int bank = state_->pending_gdn.cur_bank & 1;
        const auto bu = static_cast<std::size_t>(bank);
        const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_elems(model_) * sizeof(float);
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            emit_copy(state_->gdn_conv[bu][gi] +
                          static_cast<std::size_t>(phys) * state_->gdn_conv_slot_stride_elems,
                      conv_b);
            emit_copy(state_->gdn_rec[gi] +
                          static_cast<std::size_t>(phys) * state_->gdn_rec_slot_stride_elems,
                      rec_b);
        }
        if (kv::is_sealed(state_->kv_fmt)) {
            const std::size_t sink_b = kv::seal_sink_visit_bytes(model_);
            const std::size_t win_b = kv::seal_win_visit_bytes(model_);
            for (int f = 0; f < state_->num_full; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                emit_copy(byte_off_const(state_->k_sink[fi], phys, state_->sink_slot_stride_bytes),
                          sink_b);
                emit_copy(byte_off_const(state_->v_sink[fi], phys, state_->sink_slot_stride_bytes),
                          sink_b);
                emit_copy(byte_off_const(state_->k_win[fi], phys, state_->win_slot_stride_bytes),
                          win_b);
                emit_copy(byte_off_const(state_->v_win[fi], phys, state_->win_slot_stride_bytes),
                          win_b);
            }
        }
    }
    if (!measure_only && !ops.empty()) state_->dma_batch.copy_async(ops, stream);
    return measure_only ? cursor : wrote;
}

void Qwen35Runtime::unpack_pages(std::span<const int32_t> page_ids,
                                 std::optional<SlotRef> state_slot, const void* src_dev,
                                 std::size_t src_bytes, std::size_t byte_offset,
                                 Stream aux_stream) {
    SEPPIA_CHECK(state_->batch_pool_initialized && src_dev != nullptr,
                 "qwen35::unpack_pages: invalid state or source");
    Stream stream = aux_stream != nullptr ? aux_stream : stream_.get();
    flush_pending_gdn_if_needed(stream_.get());

    const auto* in = static_cast<const std::byte*>(src_dev);
    std::vector<cuda::DmaCopy> ops;
    std::size_t cursor = 0;
    auto emit_copy = [&](void* dst_ptr, std::size_t len) {
        if (len == 0) return;
        const std::size_t end = cursor + len;
        if (end > byte_offset && cursor < byte_offset + src_bytes) {
            const std::size_t lo = std::max(cursor, byte_offset);
            const std::size_t hi = std::min(end, byte_offset + src_bytes);
            const std::size_t chunk = hi - lo;
            ops.push_back(cuda::DmaCopy{static_cast<std::byte*>(dst_ptr) + (lo - cursor),
                                        in + (lo - byte_offset), chunk});
        }
        cursor = end;
    };
    const KvPlaneBytes pb =
        layer_kv_bytes(state_->kv_fmt, kernels::attn::k_kv_page_tokens, model_);
    for (int32_t pid : page_ids) {
        SEPPIA_CHECK(pid >= 0 && pid < state_->mapped_kv_pages,
                     "qwen35::unpack_pages: page_id out of range");
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            emit_copy(byte_off(state_->k_cache[fi], pid, state_->k_page_stride_bytes), pb.k);
            emit_copy(byte_off(state_->v_cache[fi], pid, state_->v_page_stride_bytes), pb.v);
            if (pb.aux > 0) {
                emit_copy(byte_off(state_->aux_cache[fi], pid, state_->aux_page_stride_bytes),
                          pb.aux);
            }
        }
    }
    if (state_slot.has_value()) {
        const int phys = resolve_phys_slot(*state_, *state_slot);
        const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_elems(model_) * sizeof(float);
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            const std::size_t saved = cursor;
            emit_copy(state_->gdn_conv[0][gi] +
                          static_cast<std::size_t>(phys) * state_->gdn_conv_slot_stride_elems,
                      conv_b);
            cursor = saved;
            emit_copy(state_->gdn_conv[1][gi] +
                          static_cast<std::size_t>(phys) * state_->gdn_conv_slot_stride_elems,
                      conv_b);
            emit_copy(state_->gdn_rec[gi] +
                          static_cast<std::size_t>(phys) * state_->gdn_rec_slot_stride_elems,
                      rec_b);
        }
        if (kv::is_sealed(state_->kv_fmt)) {
            const std::size_t sink_b = kv::seal_sink_visit_bytes(model_);
            const std::size_t win_b = kv::seal_win_visit_bytes(model_);
            for (int f = 0; f < state_->num_full; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                emit_copy(byte_off(state_->k_sink[fi], phys, state_->sink_slot_stride_bytes),
                          sink_b);
                emit_copy(byte_off(state_->v_sink[fi], phys, state_->sink_slot_stride_bytes),
                          sink_b);
                emit_copy(byte_off(state_->k_win[fi], phys, state_->win_slot_stride_bytes), win_b);
                emit_copy(byte_off(state_->v_win[fi], phys, state_->win_slot_stride_bytes), win_b);
            }
        }
    }
    if (!ops.empty()) state_->dma_batch.copy_async(ops, stream);
    if (aux_stream != nullptr && aux_stream != stream_.get()) {
        CUDA_CHECK(cudaEventRecord(state_->join_event.get(), aux_stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream_.get(), state_->join_event.get(), 0));
    }
}

bool Qwen35Runtime::sleep_to_ram(std::size_t) {
    flush_pending_gdn_if_needed(stream_.get());
    return false;
}

bool Qwen35Runtime::wake_from_ram() { return false; }

KvMemoryStats Qwen35Runtime::kv_memory_stats() const noexcept {
    KvMemoryStats st{};
    if (!state_->batch_pool_initialized) return st;
    if (state_->kv_vmm) {
        for (const auto& h : state_->k_heaps) {
            st.committed_bytes += h.mapped_bytes();
            st.reserved_bytes += h.reserved_bytes();
        }
        for (const auto& h : state_->v_heaps) {
            st.committed_bytes += h.mapped_bytes();
            st.reserved_bytes += h.reserved_bytes();
        }
        for (const auto& h : state_->aux_heaps) {
            st.committed_bytes += h.mapped_bytes();
            st.reserved_bytes += h.reserved_bytes();
        }
    } else {
        st.committed_bytes = state_->kv_arena.capacity_bytes();
        st.reserved_bytes = state_->kv_arena.capacity_bytes();
    }
    return st;
}

}  // namespace seppia::models::qwen35
