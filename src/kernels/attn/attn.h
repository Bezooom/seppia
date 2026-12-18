#pragma once

#include "kernels/common/slot_input.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_max_splits = 32;
inline constexpr int k_gqa = 3;
inline constexpr int k_window = 1024;
inline constexpr int k_rel_dim = 16;
inline constexpr int k_rel_extent = 1024;
inline constexpr int k_proj_cols_sliding = 8600;
inline constexpr int k_proj_cols_full = 8664;
inline constexpr int k_prefill_key_tile = 64;
inline constexpr int k_prefill_max_tiles = 64;
inline constexpr int k_prefill_block_rows = 128;

struct Shape {
    int q_heads = 24;
    int kv_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int hidden = 2304;
    int num_visits = 48;
    int full_visits = 8;

    constexpr int gqa() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
    constexpr bool is_supported_geom() const noexcept {
        return q_heads == 24 && kv_heads == 8 && head_dim == 128 && d_rel == 16 &&
               rel_extent == 1024 && hidden == 2304 && num_visits == 48 && full_visits == 8;
    }

    static constexpr Shape from(const ModelConfig& cfg) noexcept {
        return Shape{
            .q_heads = cfg.q_heads,
            .kv_heads = cfg.kv_heads,
            .head_dim = cfg.head_dim,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .hidden = cfg.hidden,
            .num_visits = cfg.effective_visits(),
            .full_visits = cfg.effective_full_visits(),
        };
    }
};
static_assert(std::is_trivially_copyable_v<Shape>);

struct WorkspaceBytes {
    std::size_t scratch_bytes = 0;
    std::size_t counter_bytes = 0;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    uint32_t* counters = nullptr;
    std::size_t counter_bytes = 0;
};

WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths,
                               int max_m, int max_ctx_tokens, kv::Format format,
                               const Shape& shape = {});

struct Decode {
    const float* proj = nullptr;
    int m = 1;
    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* rel_proj = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    float* conv_k_state = nullptr;
    float* conv_v_state = nullptr;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    kv::Format format = kv::Format::bf16;
    int64_t cache_rows = 0;
    int64_t* kpos = nullptr;
    const int64_t* pos = nullptr;
    int window = 0;
    bool log_scaling = false;
    const uint8_t* tree_mask = nullptr;
    const int8_t* pos_delta = nullptr;
    Workspace workspace{};
    void* out = nullptr;
    Shape shape{};
};

void decode(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct SealStep {
    kv::Format format = kv::Format::seal4;
    const int64_t* pos = nullptr;
    int m = 1;
    int full_visits = 8;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    const void* k_win[kv::k_max_full_visits]{};
    const void* v_win[kv::k_max_full_visits]{};
    Shape shape{};
};

void seal_step(const SealStep& args, Stream stream);

struct CompactKv {
    kv::Format format = kv::Format::bf16;
    int window = 0;
    int64_t pos0 = 0;
    const int64_t* pos = nullptr;
    int m = 0;
    int path_len = 0;
    uint8_t path[k_max_decode_m]{};
    int num_rings = 1;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    int64_t* kpos = nullptr;
    const void* backup_k = nullptr;
    const void* backup_v = nullptr;
    const int64_t* backup_pos = nullptr;
    Shape shape{};
};

void compact_kv(const CompactKv& args, Stream stream);

struct CompactConv {
    float* conv[4]{};
    const float* backup[4]{};
    const float* hist[4]{};
    int m = 0;
    int path_len = 0;
    uint8_t path[k_max_decode_m]{};
    Shape shape{};
};

void compact_conv(const CompactConv& args, Stream stream);

struct PackKv {
    kv::Format format = kv::Format::int8;
    const void* k = nullptr;
    const void* v = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    Shape shape{};
};

void pack_kv(const PackKv& args, Stream stream);

void pack_kv(const kv::CacheView& cache, int full_visit_idx, const void* k_bf16,
             const void* v_bf16, int tokens, int64_t pos0, Stream stream);

struct Prefill {
    const void* q = nullptr;
    const void* k = nullptr;
    const void* v = nullptr;
    const void* aux = nullptr;
    const void* k_sink = nullptr;
    const void* v_sink = nullptr;
    const void* k_win = nullptr;
    const void* v_win = nullptr;
    const float* rel_proj = nullptr;
    kv::Format format = kv::Format::bf16;
    const int* kpos = nullptr;
    const void* bounds = nullptr;
    int kv_len = 0;
    int tokens = 0;
    int pos0 = 0;
    int window = 0;
    const void* rel = nullptr;
    const void* proj = nullptr;
    int proj_ld = 0;
    void* out = nullptr;
    Shape shape{};
};

void prefill(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct Prep {
    const void* proj = nullptr;
    int proj_ld = 0;
    int tokens = 0;
    int pos0 = 0;
    bool full = false;
    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    const float* conv_k_state = nullptr;
    const float* conv_v_state = nullptr;
    void* q_out = nullptr;
    void* rel_out = nullptr;
    void* k_out = nullptr;
    void* v_out = nullptr;
    bool out_fp8 = false;
    Shape shape{};
};

void prep(const Prep& args, Stream stream);

void rel_logits(const void* rel_bf16, const float* rel_proj, int tokens, void* out_bf16,
                Stream stream);

void ring_gather(const void* k_ring_bf16, const void* v_ring_bf16, const int64_t* ring_pos,
                 int pos0, int tokens, void* k_rows_bf16, void* v_rows_bf16, int* kpos,
                 int kpos_rows, Stream stream);

void ring_update(const void* k_rows_bf16, const void* v_rows_bf16, int pos0, int tokens,
                 void* k_ring_bf16, void* v_ring_bf16, int64_t* ring_pos, Stream stream);

void key_tile_bounds(const int* kpos, int kv_len, void* bounds_int4, Stream stream);

struct DecodePaged {
    const float* proj = nullptr;
    const SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    int max_rows = 0;
    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* rel_proj = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    float* conv_k_state_base = nullptr;
    float* conv_v_state_base = nullptr;
    int64_t conv_slot_stride_elems = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    int64_t ring_slot_stride_bytes = 0;
    void* k_sink_base = nullptr;
    void* v_sink_base = nullptr;
    int64_t sink_slot_stride_bytes = 0;
    void* k_win_base = nullptr;
    void* v_win_base = nullptr;
    int64_t win_slot_stride_bytes = 0;
    void* kv_stash = nullptr;
    float* conv_k_stash = nullptr;
    float* conv_v_stash = nullptr;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    kv::Format format = kv::Format::bf16;
    int64_t* kpos_base = nullptr;
    int window = 0;
    bool log_scaling = false;
    bool read_only_verify = false;
    void* out = nullptr;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<DecodePaged>);
static_assert(!std::is_polymorphic_v<DecodePaged>);

void decode_paged(const DecodePaged& args, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream);

struct CommitConvKvSlots {
    int num_visits = 48;
    int max_rows = 0;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const float* conv_k_stash_base = nullptr;
    const float* conv_v_stash_base = nullptr;
    float* conv_k_state_base = nullptr;
    float* conv_v_state_base = nullptr;
    int64_t conv_slot_stride_elems = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<CommitConvKvSlots>);
static_assert(!std::is_polymorphic_v<CommitConvKvSlots>);

void commit_conv_kv_slots(const CommitConvKvSlots& args, Stream stream);

struct CommitSlidingSlots {
    int num_rings = 40;
    int max_rows = 0;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const void* kv_stash_base = nullptr;
    void* k_ring_base = nullptr;
    void* v_ring_base = nullptr;
    int64_t* kpos_base = nullptr;
    int64_t ring_slot_stride_bytes = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<CommitSlidingSlots>);
static_assert(!std::is_polymorphic_v<CommitSlidingSlots>);

void commit_sliding_slots(const CommitSlidingSlots& args, Stream stream);

struct CommitFullKvSlots {
    kv::Format format = kv::Format::bf16;
    int full_visits = 8;
    int max_rows = 0;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    const void* kv_stash_base = nullptr;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    void* k_sink_base[kv::k_max_full_visits]{};
    void* v_sink_base[kv::k_max_full_visits]{};
    int64_t sink_slot_stride_bytes = 0;
    void* k_win_base[kv::k_max_full_visits]{};
    void* v_win_base[kv::k_max_full_visits]{};
    int64_t win_slot_stride_bytes = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<CommitFullKvSlots>);
static_assert(!std::is_polymorphic_v<CommitFullKvSlots>);

void commit_full_kv_slots(const CommitFullKvSlots& args, Stream stream);

struct PackKvPaged {
    kv::Format format = kv::Format::int8;
    const void* k = nullptr;
    const void* v = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<PackKvPaged>);
static_assert(!std::is_polymorphic_v<PackKvPaged>);

void pack_kv_paged(const PackKvPaged& args, Stream stream);

struct SealCommitSlots {
    int full_visits = 8;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const void* seal_kv_stash[kv::k_max_full_visits]{};
    void* k_sink_base[kv::k_max_full_visits]{};
    void* v_sink_base[kv::k_max_full_visits]{};
    int64_t sink_slot_stride_bytes = 0;
    void* k_win_base[kv::k_max_full_visits]{};
    void* v_win_base[kv::k_max_full_visits]{};
    int64_t win_slot_stride_bytes = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<SealCommitSlots>);
static_assert(!std::is_polymorphic_v<SealCommitSlots>);

void seal_commit_slots(const SealCommitSlots& args, Stream stream);

struct SealStepSlots {
    kv::Format format = kv::Format::seal4;
    int full_visits = 8;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    int bucket_slots = 0;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    const void* k_win_base[kv::k_max_full_visits]{};
    const void* v_win_base[kv::k_max_full_visits]{};
    int64_t win_slot_stride_bytes = 0;
    Shape shape{};
};
static_assert(std::is_trivially_copyable_v<SealStepSlots>);
static_assert(!std::is_polymorphic_v<SealStepSlots>);

void seal_step_slots(const SealStepSlots& args, Stream stream);

}  // namespace seppia::kernels::attn
