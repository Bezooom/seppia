#pragma once

#include "core/arena.h"
#include "core/graph.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/stream.h"
#include "core/check.h"
#include "kernels/control/control.h"
#include "kernels/head/head.h"
#include "models/common/batch.h"
#include "models/common/sampler.h"
#include "models/common/spec_helpers.h"
#include "models/inkling2/arch.h"
#include "nn/ctx.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace seppia::models::inkling2 {

inline constexpr int k_max_checkpoint_slots = 16;

struct MappedControlBlock {
    int32_t chain_tokens[2]{};
    int32_t selected_width = 0;
    kernels::control::VerifyRecord verify_record{};
    int32_t verified_tokens[8]{};
    int32_t forced_window[8]{};
};

struct BlockTables {
    std::array<const float* const*, k_visits> attn_blocks_dev{};
    std::array<int, k_visits> attn_nblocks{};
    std::array<const float* const*, k_visits> mlp_blocks_dev{};
    std::array<int, k_visits> mlp_nblocks{};
    std::array<const float* const*, k_loop_passes> msg_blocks_dev{};
    const float* const* final_blocks_dev = nullptr;
};

struct ResidualBlocks {
    float* b0 = nullptr;
    float* b1 = nullptr;
    std::array<float*, k_loop_passes> b2{};
    std::array<float*, k_loop_passes> e{};
    float* hid = nullptr;
};

struct VisitInputs {
    float* hid = nullptr;
    const float* base = nullptr;
    const float* write = nullptr;
};

inline ResidualBlocks alloc_residual_blocks(nn::Ctx& c, int rows) {
    ResidualBlocks rb{};
    rb.b0 = c.alloc<float>(rows, k_hidden).data;
    rb.b1 = c.alloc<float>(rows, k_hidden).data;
    for (int p = 0; p < k_loop_passes; ++p) {
        rb.b2[static_cast<std::size_t>(p)] = c.alloc<float>(rows, k_hidden).data;
        rb.e[static_cast<std::size_t>(p)] = c.alloc<float>(rows, k_hidden).data;
    }
    rb.hid = c.alloc<float>(rows, k_hidden).data;
    return rb;
}

inline VisitInputs visit_inputs(const ResidualBlocks& rb, float* part, float* y2, int v, int l,
                                int p) noexcept {
    if (v == 0) return {rb.b0, rb.b0, nullptr};
    if (l == k_loop_start && p > 0) return {rb.b1, rb.b1, nullptr};
    float* hid = l == 6    ? rb.b1
                 : l == 12 ? rb.b2[static_cast<std::size_t>(p)]
                 : l == 18 ? rb.e[2]
                           : rb.hid;
    return {hid, part, y2};
}

inline kernels::control::Widths pack_verify_widths(std::span<const int> widths) {
    SEPPIA_CHECK(widths.size() <= kernels::control::k_max_verify_widths,
                 "inkling2: too many verify widths");
    kernels::control::Widths w{};
    w.n = static_cast<int>(widths.size());
    for (int i = 0; i < w.n; ++i) w.w[i] = widths[static_cast<std::size_t>(i)];
    return w;
}

struct DecodeOut {
    int m = 0;
    bool has_history = false;
    uint16_t* xf = nullptr;
    float* logits = nullptr;
    uint16_t* taps = nullptr;
    float* hist_attn = nullptr;
    float* hist_mlp = nullptr;
    float* hist_k = nullptr;
    float* hist_v = nullptr;
};

struct State {
    int max_ctx_tokens = 0;
    int cap_ctx_tokens = 0;
    kv::Format kv_format = kv::Format::int8;
    int length = 0;

    uint16_t* k_ring = nullptr;
    uint16_t* v_ring = nullptr;
    int64_t* ring_pos = nullptr;
    float* conv_k = nullptr;
    float* conv_v = nullptr;
    float* conv_attn = nullptr;
    float* conv_mlp = nullptr;

    std::array<void*, k_full_visits> k_full{};
    std::array<void*, k_full_visits> v_full{};
    std::array<void*, k_full_visits> aux_full{};
    uint16_t* k_sink_full = nullptr;
    uint16_t* v_sink_full = nullptr;
    uint16_t* k_win_full = nullptr;
    uint16_t* v_win_full = nullptr;

    cuda::Heap fixed_heap;
    std::array<cuda::Heap, k_full_visits> k_heaps{};
    std::array<cuda::Heap, k_full_visits> v_heaps{};
    std::array<cuda::Heap, k_full_visits> aux_heaps{};

    int max_slots = 1;
    int checkpoint_slots = 0;
    int max_kv_pages = 0;
    int mapped_kv_pages = 0;
    int max_pages_per_slot = 0;
    int fitted_spec_verify_rows = 0;
    bool batch_pool_initialized = false;

    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    int64_t ring_slot_stride_elems =
        static_cast<int64_t>(k_sliding_visits) * k_window * k_kv_dim;
    int64_t ring_pos_slot_stride_elems =
        static_cast<int64_t>(k_sliding_visits) * k_window;
    int64_t conv_kv_slot_stride_elems =
        static_cast<int64_t>(k_visits) * (k_conv_k - 1) * k_kv_dim;
    int64_t conv_h_slot_stride_elems =
        static_cast<int64_t>(k_visits) * (k_conv_k - 1) * k_hidden;
    int64_t seal_sink_slot_stride_elems =
        static_cast<int64_t>(k_full_visits) * k_kv_heads * kv::k_seal_sink_tokens * k_head_dim;
    int64_t seal_win_slot_stride_elems =
        static_cast<int64_t>(k_full_visits) * k_kv_heads * kv::k_seal_ring_tokens * k_head_dim;

    cuda::Arena slot_meta_arena;
    cuda::PinnedHost batch_io_pinned;
    int64_t* host_batch_tokens_pinned = nullptr;
    int32_t* dev_block_tables = nullptr;
    int64_t* dev_batch_tokens = nullptr;
    float* dev_batch_logits = nullptr;
    uint16_t* dev_batch_taps = nullptr;
    const float** batch_block_ptr_pool_dev = nullptr;
    BlockTables batch_tables{};
    int batch_logits_rows = 0;
    cuda::Arena batch_scratch_arena;
    cuda::Arena batch_spec_arena;
    std::array<void*, k_full_visits> batch_seal_kv_stash{};
    std::vector<uint16_t*> batch_conv_attn_stash;
    std::vector<uint16_t*> batch_conv_mlp_stash;
    std::vector<std::vector<int32_t>> host_slot_pages;
    std::vector<int> host_slot_pos;
    models::Sampler batch_sampler;

    static uint16_t* seal_at(uint16_t* base, int fi, int tokens) noexcept {
        return base ? base + static_cast<std::size_t>(fi) * k_kv_heads * tokens * k_head_dim
                    : nullptr;
    }
    uint16_t* k_sink_at(int fi, int slot = 0) const noexcept {
        return k_sink_full
                   ? seal_at(k_sink_full + static_cast<std::size_t>(slot) *
                                               static_cast<std::size_t>(seal_sink_slot_stride_elems),
                             fi, kv::k_seal_sink_tokens)
                   : nullptr;
    }
    uint16_t* v_sink_at(int fi, int slot = 0) const noexcept {
        return v_sink_full
                   ? seal_at(v_sink_full + static_cast<std::size_t>(slot) *
                                               static_cast<std::size_t>(seal_sink_slot_stride_elems),
                             fi, kv::k_seal_sink_tokens)
                   : nullptr;
    }
    uint16_t* k_win_at(int fi, int slot = 0) const noexcept {
        return k_win_full
                   ? seal_at(k_win_full + static_cast<std::size_t>(slot) *
                                              static_cast<std::size_t>(seal_win_slot_stride_elems),
                             fi, kv::k_seal_ring_tokens)
                   : nullptr;
    }
    uint16_t* v_win_at(int fi, int slot = 0) const noexcept {
        return v_win_full
                   ? seal_at(v_win_full + static_cast<std::size_t>(slot) *
                                              static_cast<std::size_t>(seal_win_slot_stride_elems),
                             fi, kv::k_seal_ring_tokens)
                   : nullptr;
    }
    uint16_t* k_ring_at(int ring, int slot = 0) const noexcept {
        return k_ring + static_cast<std::size_t>(slot) *
                            static_cast<std::size_t>(ring_slot_stride_elems) +
               static_cast<std::size_t>(ring) * k_window * k_kv_dim;
    }
    uint16_t* v_ring_at(int ring, int slot = 0) const noexcept {
        return v_ring + static_cast<std::size_t>(slot) *
                            static_cast<std::size_t>(ring_slot_stride_elems) +
               static_cast<std::size_t>(ring) * k_window * k_kv_dim;
    }
    int64_t* ring_pos_at(int ring, int slot = 0) const noexcept {
        return ring_pos + static_cast<std::size_t>(slot) *
                              static_cast<std::size_t>(ring_pos_slot_stride_elems) +
               static_cast<std::size_t>(ring) * k_window;
    }
    float* conv_k_at(int visit, int slot = 0) const noexcept {
        return conv_k + static_cast<std::size_t>(slot) *
                            static_cast<std::size_t>(conv_kv_slot_stride_elems) +
               static_cast<std::size_t>(visit) * (k_conv_k - 1) * k_kv_dim;
    }
    float* conv_v_at(int visit, int slot = 0) const noexcept {
        return conv_v + static_cast<std::size_t>(slot) *
                            static_cast<std::size_t>(conv_kv_slot_stride_elems) +
               static_cast<std::size_t>(visit) * (k_conv_k - 1) * k_kv_dim;
    }
    float* conv_attn_at(int visit, int slot = 0) const noexcept {
        return conv_attn + static_cast<std::size_t>(slot) *
                               static_cast<std::size_t>(conv_h_slot_stride_elems) +
               static_cast<std::size_t>(visit) * (k_conv_k - 1) * k_hidden;
    }
    float* conv_mlp_at(int visit, int slot = 0) const noexcept {
        return conv_mlp + static_cast<std::size_t>(slot) *
                              static_cast<std::size_t>(conv_h_slot_stride_elems) +
               static_cast<std::size_t>(visit) * (k_conv_k - 1) * k_hidden;
    }

    kernels::control::StatePtrs control_ptrs() const noexcept;
    kv::CacheView kv_cache_view() const noexcept;
    void reallocate_fixed(int total_slots, Stream stream);
    void map_ctx(int fitted_ctx_tokens, Stream stream);
    void shrink_ctx(int target_tokens, Stream stream);
    std::size_t per_slot_recurrent_bytes() const noexcept;
    void compact_tree(int pos0, int m, const uint8_t* path, int path_len,
                      const kernels::control::VerifyBackup& backup,
                      const float* const hist[4], Stream stream);
    static std::unique_ptr<State> create(int cap_ctx_tokens, kv::Format kv_format, Stream stream);
    void reset(Stream stream);
    void reset_slot_state(int slot, Stream stream);
};

struct ScratchArena {
    static constexpr std::size_t k_align_bytes = 256;

    cuda::Arena arena;
    cuda::PinnedHost token_stage_host;
    cuda::Event token_stage_done;
    bool token_stage_busy = false;
    bool enable_spec = false;
    int max_prefill_chunk = 0;

    uint32_t* counters_base = nullptr;
    std::size_t counters_total_bytes = 0;
    uint32_t* attn_counters = nullptr;
    std::size_t attn_counter_bytes = 0;
    uint32_t* dense_counters = nullptr;
    std::size_t dense_counter_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    uint32_t* head_counters = nullptr;
    std::size_t head_counter_bytes = 0;

    int64_t* pos_dev = nullptr;
    int64_t* token_dev = nullptr;
    int32_t* sampled_dev = nullptr;
    int32_t* verify_width_dev = nullptr;
    kernels::head::AcceptResult* accept_result_dev = nullptr;
    std::array<kernels::control::StepUndo, 2> undo{};
    kernels::control::VerifyBackup backup{};
    float* last_logits_dev = nullptr;
    const float** block_ptr_pool_dev = nullptr;
    uint32_t* bitmask_dev = nullptr;
    cuda::PinnedHost bitmask_host;
    int32_t* bitmask_draft_count_host = nullptr;
    int32_t* bitmask_draft_tokens_host = nullptr;
    uint32_t* bitmask_rows_host = nullptr;
    int bitmask_words = 0;
    int bitmask_stride_words = 0;
    PenaltyBuf penalty_buf{};

    std::array<DecodeOut, k_decode_widths.size()> decode_out{};
    std::array<BlockTables, k_decode_widths.size()> decode_tables{};
    std::array<bool, k_decode_widths.size()> width_enabled{};
    BlockTables prefill_tables{};

    void* prefill_base = nullptr;
    std::size_t prefill_bytes = 0;
    void* decode_base = nullptr;
    std::size_t decode_bytes = 0;

    cuda::Graph greedy_accept_graph;
    bool greedy_accept_forced = false;
    bool has_greedy_accept_graph = false;

    ~ScratchArena() noexcept {
        if (token_stage_busy) cuda::drain_teardown(token_stage_done);
    }

    static std::unique_ptr<ScratchArena> create(const gpu::Facts& facts, const gpu::Profile& profile,
                                                const State& state, bool enable_spec,
                                                std::size_t prefill_scratch_bytes,
                                                std::size_t decode_scratch_bytes, Stream stream);

    void reset_counters(Stream stream);
    void assert_invariants() const;

    const DecodeOut& out(int m) const;
    const BlockTables& tables(int m) const;
};

std::size_t count_block_ptrs_per_set() noexcept;
void fill_block_tables(std::vector<const float*>& host_pool, const float** dev_pool_base,
                       const ResidualBlocks& rb, BlockTables& out);

}
