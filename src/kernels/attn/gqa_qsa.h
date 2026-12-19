#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "seppia/kv.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn {

inline constexpr int k_gqa_max_m = 8;
inline constexpr int k_gqa_max_seal_step_m = 128;
inline constexpr int k_gqa_head_dim = 256;
inline constexpr int k_gqa_i8_group = 32;
inline constexpr int k_gqa_i8_groups = k_gqa_head_dim / k_gqa_i8_group;
inline constexpr std::size_t k_gqa_i8_aux_token_bytes =
    static_cast<std::size_t>(2 * k_gqa_i8_groups) * sizeof(uint16_t);
inline constexpr std::size_t k_gqa_fp8_aux_token_bytes = 2 * sizeof(float);
inline constexpr int k_gqa_seal_halves = 2;
inline constexpr int k_gqa_max_splits = 128;
inline constexpr int k_qsa_head_dim = 128;
inline constexpr int k_qsa_compress_ratio = 4;
inline constexpr int k_qsa_max_top_blocks = 2048;
inline constexpr int k_qsa_grouped_max_top_blocks = 512;

struct GqaShape {
    int q_heads = 16;
    int kv_heads = 2;
    int head_dim = k_gqa_head_dim;

    constexpr int gqa() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
};
static_assert(std::is_trivially_copyable_v<GqaShape>);
static_assert(!std::is_polymorphic_v<GqaShape>);

constexpr int gqa_seal_k_bits(kv::Format fmt) noexcept {
    switch (fmt) {
        case kv::Format::seal4:
        case kv::Format::seal42: return 4;
        case kv::Format::seal3:  return 3;
        case kv::Format::seal2:  return 2;
        default:                 return 0;
    }
}

constexpr int gqa_seal_v_bits(kv::Format fmt) noexcept {
    switch (fmt) {
        case kv::Format::seal4:  return 4;
        case kv::Format::seal3:  return 3;
        case kv::Format::seal42:
        case kv::Format::seal2:  return 2;
        default:                 return 0;
    }
}

constexpr std::size_t gqa_seal_k_block_bytes(kv::Format fmt, int head_dim = k_gqa_head_dim) noexcept {
    const int b = gqa_seal_k_bits(fmt);
    if (b <= 0 || head_dim <= 0 || (head_dim % 128) != 0) return 0;
    return static_cast<std::size_t>(head_dim / 128) * static_cast<std::size_t>(b * 256 + 32);
}

constexpr std::size_t gqa_seal_v_block_bytes(kv::Format fmt, int head_dim = k_gqa_head_dim) noexcept {
    const int b = gqa_seal_v_bits(fmt);
    if (b <= 0 || head_dim <= 0 || (head_dim % 128) != 0) return 0;
    return static_cast<std::size_t>(head_dim / 128) * static_cast<std::size_t>(b * 256 + 32);
}

constexpr std::size_t gqa_seal_aux_block_bytes(int head_dim = k_gqa_head_dim) noexcept {
    if (head_dim <= 0 || (head_dim % 128) != 0) return 0;
    return static_cast<std::size_t>(head_dim / 128) * std::size_t{144};
}

constexpr std::size_t gqa_seal_sink_bytes(int kv_heads, int head_dim = k_gqa_head_dim) noexcept {
    return static_cast<std::size_t>(kv_heads) * kv::k_seal_sink_tokens *
           static_cast<std::size_t>(head_dim) * sizeof(uint16_t);
}

constexpr std::size_t gqa_seal_win_bytes(int kv_heads, int head_dim = k_gqa_head_dim) noexcept {
    return static_cast<std::size_t>(kv_heads) * kv::k_seal_ring_tokens *
           static_cast<std::size_t>(head_dim) * sizeof(uint16_t);
}

constexpr std::size_t gqa_i8_aux_token_bytes(int head_dim = k_gqa_head_dim) noexcept {
    if (head_dim <= 0 || (head_dim % k_gqa_i8_group) != 0) return 0;
    return static_cast<std::size_t>(2 * (head_dim / k_gqa_i8_group)) * sizeof(uint16_t);
}

constexpr std::size_t gqa_fp8_aux_token_bytes() noexcept { return k_gqa_fp8_aux_token_bytes; }

constexpr bool gqa_supports_kv_format(kv::Format fmt) noexcept {
    switch (fmt) {
        case kv::Format::bf16:
        case kv::Format::fp8:
        case kv::Format::int8:
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            return true;
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            return false;
    }
    return false;
}

constexpr std::size_t gqa_k_bytes(kv::Format fmt, int tokens, int kv_heads,
                                  int head_dim = k_gqa_head_dim) noexcept {
    if (tokens <= 0 || kv_heads <= 0 || head_dim <= 0) return 0;
    switch (fmt) {
        case kv::Format::bf16:
            return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(kv_heads) *
                   static_cast<std::size_t>(head_dim) * sizeof(uint16_t);
        case kv::Format::fp8:
        case kv::Format::int8:
            return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(kv_heads) *
                   static_cast<std::size_t>(head_dim);
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            return kv::blocks(fmt, tokens) * static_cast<std::size_t>(kv_heads) *
                   gqa_seal_k_block_bytes(fmt, head_dim);
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            return 0;
    }
    return 0;
}

constexpr std::size_t gqa_v_bytes(kv::Format fmt, int tokens, int kv_heads,
                                  int head_dim = k_gqa_head_dim) noexcept {
    if (tokens <= 0 || kv_heads <= 0 || head_dim <= 0) return 0;
    switch (fmt) {
        case kv::Format::bf16:
            return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(kv_heads) *
                   static_cast<std::size_t>(head_dim) * sizeof(uint16_t);
        case kv::Format::fp8:
        case kv::Format::int8:
            return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(kv_heads) *
                   static_cast<std::size_t>(head_dim);
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            return kv::blocks(fmt, tokens) * static_cast<std::size_t>(kv_heads) *
                   gqa_seal_v_block_bytes(fmt, head_dim);
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            return 0;
    }
    return 0;
}

constexpr std::size_t gqa_aux_bytes(kv::Format fmt, int tokens, int kv_heads,
                                    int head_dim = k_gqa_head_dim) noexcept {
    if (tokens <= 0 || kv_heads <= 0 || head_dim <= 0) return 0;
    switch (fmt) {
        case kv::Format::bf16:
            return 0;
        case kv::Format::fp8:
            return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(kv_heads) *
                   k_gqa_fp8_aux_token_bytes;
        case kv::Format::int8:
            return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(kv_heads) *
                   gqa_i8_aux_token_bytes(head_dim);
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            return kv::blocks(fmt, tokens) * static_cast<std::size_t>(kv_heads) *
                   gqa_seal_aux_block_bytes(head_dim);
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            return 0;
    }
    return 0;
}

constexpr std::size_t gqa_visit_bytes(kv::Format fmt, int tokens, int kv_heads,
                                      int head_dim = k_gqa_head_dim) noexcept {
    return gqa_k_bytes(fmt, tokens, kv_heads, head_dim) +
           gqa_v_bytes(fmt, tokens, kv_heads, head_dim) +
           gqa_aux_bytes(fmt, tokens, kv_heads, head_dim);
}

struct GqaPackKv {
    kv::Format format = kv::Format::bf16;
    const void* k = nullptr;
    const void* v = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaPackKv>);
static_assert(!std::is_polymorphic_v<GqaPackKv>);

void gqa_pack_kv(const GqaPackKv& args, Stream stream);

struct GqaSealStep {
    kv::Format format = kv::Format::seal2;
    const int64_t* pos = nullptr;
    int m = 1;
    int layers = 1;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    const void* k_win[kv::k_max_full_visits]{};
    const void* v_win[kv::k_max_full_visits]{};
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaSealStep>);
static_assert(!std::is_polymorphic_v<GqaSealStep>);

void gqa_seal_step(const GqaSealStep& args, Stream stream);

struct QsaIndexAppend {
    const void* k_raw = nullptr;
    const float* k_norm_weight = nullptr;
    float norm_eps = 1e-6f;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int tokens = 0;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    float* k_raw_tail = nullptr;
    uint8_t* k_pool_fp8 = nullptr;
    bool save_tail = true;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    const float* k_norm_bias = nullptr;
};
static_assert(std::is_trivially_copyable_v<QsaIndexAppend>);
static_assert(!std::is_polymorphic_v<QsaIndexAppend>);

struct QsaIndexAppendBatch {
    int layers = 0;
    const void* k_raw[kv::k_max_full_visits]{};
    const float* k_norm_weight[kv::k_max_full_visits]{};
    float* k_raw_tail[kv::k_max_full_visits]{};
    uint8_t* k_pool_fp8[kv::k_max_full_visits]{};
    float norm_eps = 1e-6f;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int tokens = 0;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    const int32_t* tokens_dev = nullptr;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    const float* k_norm_bias[kv::k_max_full_visits]{};
};
static_assert(std::is_trivially_copyable_v<QsaIndexAppendBatch>);
static_assert(!std::is_polymorphic_v<QsaIndexAppendBatch>);

void qsa_index_append(const QsaIndexAppend& args, Stream stream);
void qsa_index_append_batch(const QsaIndexAppendBatch& args, Stream stream);
void gqa_pack_and_index_append(const GqaPackKv& pack, const QsaIndexAppend& append, Stream stream);

struct QsaIndexSelect {
    const void* q_idx = nullptr;
    const uint8_t* k_pool_fp8 = nullptr;
    int m = 1;
    int q_heads = 4;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    int max_blocks = 0;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    int32_t* selected_blocks = nullptr;
    int32_t* selected_counts = nullptr;
    bool tree_mode = false;
    bool sort_output = true;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    const uint16_t* q_weights_bf16 = nullptr;
    float score_scale = 0.0f;
};
static_assert(std::is_trivially_copyable_v<QsaIndexSelect>);
static_assert(!std::is_polymorphic_v<QsaIndexSelect>);

inline constexpr int k_qsa_u16_min_m = 64;
inline constexpr int k_qsa_u16_max_q_heads = 4;
inline constexpr int k_qsa_u16_max_top_blocks = 512;

constexpr std::size_t qsa_prefill_u16_row_bytes(int max_blocks) noexcept {
    if (max_blocks <= 0) return 0;
    return static_cast<std::size_t>((max_blocks + 7) & ~7) * sizeof(uint16_t);
}

std::size_t qsa_index_select_scratch_bytes(int max_m, int max_blocks) noexcept;
void qsa_index_select(const QsaIndexSelect& args, Stream stream);

struct GqaDecode {
    const void* q = nullptr;
    const void* gate = nullptr;
    int gate_head_stride = 0;
    int gate_row_stride = 0;
    int m = 1;
    kv::Format format = kv::Format::bf16;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const void* aux_cache = nullptr;
    const void* k_sink = nullptr;
    const void* v_sink = nullptr;
    const void* k_win = nullptr;
    const void* v_win = nullptr;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    int max_ctx_tokens = 0;
    const int32_t* selected_blocks = nullptr;
    int top_blocks = 0;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    float scale = 0.0f;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    void* out = nullptr;
    int32_t* q8_qs = nullptr;
    float* q8_ds = nullptr;
    const uint8_t* tree_attn_mask = nullptr;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    GqaShape shape{};
    int sms = 0;
};
static_assert(std::is_trivially_copyable_v<GqaDecode>);
static_assert(!std::is_polymorphic_v<GqaDecode>);

std::size_t gqa_decode_scratch_bytes(int max_m, const GqaShape& shape = {}) noexcept;
bool gqa_decode(const GqaDecode& args, Stream stream);

struct GqaCompactKv {
    kv::Format format = kv::Format::fp8;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    int layers = 0;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    void* k_sink[kv::k_max_full_visits]{};
    void* v_sink[kv::k_max_full_visits]{};
    void* k_win[kv::k_max_full_visits]{};
    void* v_win[kv::k_max_full_visits]{};
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaCompactKv>);
static_assert(!std::is_polymorphic_v<GqaCompactKv>);

void gqa_compact_kv(const GqaCompactKv& args, const TreeCommit* commit_dev, Stream stream);

struct GqaSealWinCopy {
    int64_t begin_pos = 0;
    int64_t end_pos = 0;
    const int64_t* pos_dev = nullptr;
    const int32_t* offset_dev = nullptr;
    const int32_t* tokens_dev = nullptr;
    int32_t total_tokens = 0;
    int layers = 0;
    void* backup_base = nullptr;
    void* k_win[kv::k_max_full_visits]{};
    void* v_win[kv::k_max_full_visits]{};
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaSealWinCopy>);
static_assert(!std::is_polymorphic_v<GqaSealWinCopy>);

void gqa_backup_seal_win(const GqaSealWinCopy& args, Stream stream);
void gqa_restore_seal_win(const GqaSealWinCopy& args, Stream stream);

struct GqaPrefill {
    const void* q = nullptr;
    const void* gate = nullptr;
    int gate_head_stride = 0;
    int gate_row_stride = 0;
    kv::Format format = kv::Format::bf16;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const void* aux_cache = nullptr;
    const void* k_sink = nullptr;
    const void* v_sink = nullptr;
    const void* k_win = nullptr;
    const void* v_win = nullptr;
    int tokens = 0;
    int pos0 = 0;
    const int64_t* pos_dev = nullptr;
    int kv_len = 0;
    const int32_t* selected_blocks = nullptr;
    int top_blocks = 0;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    float scale = 0.0f;
    void* out = nullptr;
    GqaShape shape{};
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    int cc = 0;
};
static_assert(std::is_trivially_copyable_v<GqaPrefill>);
static_assert(!std::is_polymorphic_v<GqaPrefill>);

inline constexpr int k_gqa_prefill_unpack_max_kv = 16384;
inline constexpr int k_gqa_i8tc_max_bm_blocks = 32256;

constexpr bool can_group_sparse_u8_i8(const GqaPrefill& args, int kv_len) noexcept {
    return args.compress_ratio >= 1 && args.compress_ratio <= 16 &&
           (16 % args.compress_ratio) == 0 && args.top_blocks > 0 &&
           args.top_blocks <= k_qsa_max_top_blocks && args.selected_blocks != nullptr &&
           args.pos_dev == nullptr && args.shape.head_dim == 256 && kv_len > 0 &&
           ((kv_len + args.compress_ratio - 1) / args.compress_ratio) <= k_gqa_i8tc_max_bm_blocks;
}

std::size_t gqa_prefill_scratch_bytes(kv::Format format, int kv_len,
                                      const GqaShape& shape = {}) noexcept;
void gqa_prefill(const GqaPrefill& args, Stream stream);

inline constexpr int k_kv_page_tokens = 16;

void patch_block_tables(int32_t* block_tables_dev, int max_pages_per_slot,
                        const SlotInput* slots_dev, int bucket_slots, Stream stream);

struct GqaPackKvPaged {
    kv::Format format = kv::Format::bf16;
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
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaPackKvPaged>);
static_assert(!std::is_polymorphic_v<GqaPackKvPaged>);

void gqa_pack_kv_paged(const GqaPackKvPaged& args, Stream stream);

struct GqaPackKvSlots {
    kv::Format format = kv::Format::bf16;
    const void* k = nullptr;
    const void* v = nullptr;
    const SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    int max_rows = 0;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    void* k_sink_base = nullptr;
    void* v_sink_base = nullptr;
    int64_t sink_slot_stride_bytes = 0;
    void* k_win_base = nullptr;
    void* v_win_base = nullptr;
    int64_t win_slot_stride_bytes = 0;
    void* seal_kv_stash = nullptr;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaPackKvSlots>);
static_assert(!std::is_polymorphic_v<GqaPackKvSlots>);

void gqa_pack_kv_slots(const GqaPackKvSlots& args, Stream stream);

struct GqaSealCommitSlots {
    int layers = 0;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    const SlotTreeCommit* slot_commits_dev = nullptr;
    int bucket_slots = 0;
    const void* seal_kv_stash[kv::k_max_full_visits]{};
    void* k_sink_base[kv::k_max_full_visits]{};
    void* v_sink_base[kv::k_max_full_visits]{};
    int64_t sink_slot_stride_bytes = 0;
    void* k_win_base[kv::k_max_full_visits]{};
    void* v_win_base[kv::k_max_full_visits]{};
    int64_t win_slot_stride_bytes = 0;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaSealCommitSlots>);
static_assert(!std::is_polymorphic_v<GqaSealCommitSlots>);

void gqa_seal_commit_slots(const GqaSealCommitSlots& args, Stream stream);

struct GqaCompactKvSlots {
    kv::Format format = kv::Format::fp8;
    int layers = 0;
    const SlotInput* slots_dev = nullptr;
    const SlotTreeCommit* slot_commits_dev = nullptr;
    int bucket_slots = 0;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaCompactKvSlots>);
static_assert(!std::is_polymorphic_v<GqaCompactKvSlots>);

void gqa_compact_kv_slots(const GqaCompactKvSlots& args, Stream stream);

struct GqaSealStepSlots {
    kv::Format format = kv::Format::seal4;
    int layers = 0;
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
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaSealStepSlots>);
static_assert(!std::is_polymorphic_v<GqaSealStepSlots>);

void gqa_seal_step_slots(const GqaSealStepSlots& args, Stream stream);

struct GqaDecodePaged {
    const void* q = nullptr;
    const void* gate = nullptr;
    int gate_head_stride = 0;
    int gate_row_stride = 0;
    kv::Format format = kv::Format::bf16;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const void* aux_cache = nullptr;
    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    const void* k_sink_base = nullptr;
    const void* v_sink_base = nullptr;
    int64_t sink_slot_stride_bytes = 0;
    const void* k_win_base = nullptr;
    const void* v_win_base = nullptr;
    int64_t win_slot_stride_bytes = 0;
    const void* seal_kv_stash = nullptr;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    const SlotInput* slots_dev = nullptr;
    const TreeSpec* slot_trees = nullptr;
    int bucket_slots = 0;
    int max_rows = 0;
    const int32_t* selected_blocks = nullptr;
    int top_blocks = 0;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    bool read_only_verify = false;
    float scale = 0.0f;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    void* out = nullptr;
    int32_t* q8_qs = nullptr;
    float* q8_ds = nullptr;
    GqaShape shape{};
    int sms = 0;
};
static_assert(std::is_trivially_copyable_v<GqaDecodePaged>);
static_assert(!std::is_polymorphic_v<GqaDecodePaged>);

std::size_t gqa_decode_paged_scratch_bytes(int max_rows, const GqaShape& shape = {}) noexcept;
bool gqa_decode_paged(const GqaDecodePaged& args, Stream stream);

struct QsaIndexAppendPaged {
    const void* k_raw = nullptr;
    const float* k_norm_weight = nullptr;
    float norm_eps = 1e-6f;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int tokens = 0;
    int64_t pos0 = 0;
    const int32_t* block_table = nullptr;
    int max_pages = 0;
    float* k_raw_tail = nullptr;
    uint8_t* k_pool_fp8 = nullptr;
    bool save_tail = true;
    const float* k_norm_bias = nullptr;
};
static_assert(std::is_trivially_copyable_v<QsaIndexAppendPaged>);
static_assert(!std::is_polymorphic_v<QsaIndexAppendPaged>);

void qsa_index_append_paged(const QsaIndexAppendPaged& args, Stream stream);

struct QsaIndexAppendSlots {
    int layers = 0;
    const void* k_raw[kv::k_max_full_visits]{};
    const float* k_norm_weight[kv::k_max_full_visits]{};
    float* k_raw_tail_base[kv::k_max_full_visits]{};
    int64_t tail_slot_stride_elems = 0;
    uint8_t* k_pool_fp8[kv::k_max_full_visits]{};
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    const SlotInput* slots_dev = nullptr;
    const int32_t* slot_accepted_dev = nullptr;
    const SlotTreeCommit* slot_commits_dev = nullptr;
    int bucket_slots = 0;
    float norm_eps = 1e-6f;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    const float* k_norm_bias[kv::k_max_full_visits]{};
};
static_assert(std::is_trivially_copyable_v<QsaIndexAppendSlots>);
static_assert(!std::is_polymorphic_v<QsaIndexAppendSlots>);

void qsa_index_append_slots(const QsaIndexAppendSlots& args, Stream stream);

struct QsaIndexSelectSlots {
    const void* q_idx = nullptr;
    const uint8_t* k_pool_fp8 = nullptr;
    const int32_t* block_tables = nullptr;
    int max_pages_per_slot = 0;
    const SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    int max_rows = 0;
    int q_heads = 4;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    int max_blocks = 0;
    bool read_only_verify = false;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    int32_t* selected_blocks = nullptr;
    int32_t* selected_counts = nullptr;
    bool sort_output = true;
    const uint16_t* q_weights_bf16 = nullptr;
    float score_scale = 0.0f;
};
static_assert(std::is_trivially_copyable_v<QsaIndexSelectSlots>);
static_assert(!std::is_polymorphic_v<QsaIndexSelectSlots>);

std::size_t qsa_index_select_slots_scratch_bytes(int max_rows, int max_blocks) noexcept;
void qsa_index_select_slots(const QsaIndexSelectSlots& args, Stream stream);

}  // namespace seppia::kernels::attn
