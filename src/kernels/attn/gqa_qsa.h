#pragma once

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
inline constexpr int k_gqa_seal_halves = 2;
inline constexpr int k_gqa_max_splits = 128;
inline constexpr int k_qsa_head_dim = 128;
inline constexpr int k_qsa_compress_ratio = 4;
inline constexpr int k_qsa_max_top_blocks = 512;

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
    bool use_pdl = false;
};
static_assert(std::is_trivially_copyable_v<QsaIndexSelect>);
static_assert(!std::is_polymorphic_v<QsaIndexSelect>);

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
    const uint8_t* tree_attn_mask = nullptr;
    GqaShape shape{};
    int sms = 0;
    bool use_pdl = false;
};
static_assert(std::is_trivially_copyable_v<GqaDecode>);
static_assert(!std::is_polymorphic_v<GqaDecode>);

std::size_t gqa_decode_scratch_bytes(int max_m, const GqaShape& shape = {}) noexcept;
void gqa_decode(const GqaDecode& args, Stream stream);

struct GqaCompactKv {
    kv::Format format = kv::Format::fp8;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    int layers = 0;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* k_sink[kv::k_max_full_visits]{};
    void* v_sink[kv::k_max_full_visits]{};
    void* k_win[kv::k_max_full_visits]{};
    void* v_win[kv::k_max_full_visits]{};
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaCompactKv>);
static_assert(!std::is_polymorphic_v<GqaCompactKv>);

void gqa_compact_kv(const GqaCompactKv& args, const TreeCommit* commit_dev, Stream stream);

struct GqaRestoreSealWin {
    int64_t begin_pos = 0;
    int64_t end_pos = 0;
    int layers = 0;
    const void* backup_base = nullptr;
    void* k_win[kv::k_max_full_visits]{};
    void* v_win[kv::k_max_full_visits]{};
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaRestoreSealWin>);
static_assert(!std::is_polymorphic_v<GqaRestoreSealWin>);

void gqa_restore_seal_win(const GqaRestoreSealWin& args, Stream stream);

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
};
static_assert(std::is_trivially_copyable_v<GqaPrefill>);
static_assert(!std::is_polymorphic_v<GqaPrefill>);

inline constexpr int k_gqa_prefill_unpack_max_kv = 16384;

std::size_t gqa_prefill_scratch_bytes(kv::Format format, int kv_len,
                                      const GqaShape& shape = {}) noexcept;
void gqa_prefill(const GqaPrefill& args, Stream stream);

}  // namespace seppia::kernels::attn
