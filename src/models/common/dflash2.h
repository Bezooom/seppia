#pragma once

#include "core/check.h"
#include "kernels/common/tree_spec.h"
#include "seppia/draft.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#ifdef SEPPIA_HAS_CUDA
#include "core/graph.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/stream.h"
#include "models/common/graph.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include <cuda_bf16.h>
#endif

namespace seppia::dflash2 {

inline constexpr int k_max_block_size = 16;
inline constexpr int k_max_batch_draft_slots = 16;
inline constexpr int k_max_batch_draft_rows = 64;
inline constexpr int k_max_batch_draft_graphs = 64;
inline constexpr int k_max_batch_layers = 16;
inline constexpr float k_draft_temp_scale = 0.80f;
inline constexpr int k_max_top_k = 32;
inline constexpr int k_max_selector_rank = 1024;
inline constexpr int k_max_conv_taps = 4;
inline constexpr int k_ctx_chunk_rows = 256;
inline constexpr int k_topk_chunks = 32;
inline constexpr int k_q6k_topk_max_blocks = 512;
inline constexpr std::size_t k_q4_tile_bytes = 288;
inline constexpr int k_q4_topk_max_blocks = 256;
inline constexpr int k_q4_max_top_k = 16;
inline constexpr int k_shortlist_tier0 = 98304;
inline constexpr int k_shortlist_hot_slots = 512;
inline constexpr int k_max_shortlist_tiers = 4;
inline constexpr std::size_t k_compact_q4_vram_headroom_bytes = std::size_t{256} << 20;
inline constexpr int k_exl3_shortlist_hot_strips = 64;
inline constexpr int k_exl3_shortlist_tail_strips = 4;
inline constexpr int k_exl3_shortlist_tier0_strips = 324;
inline constexpr int k_exl3_shortlist_tier1_strips = 640;
inline constexpr int k_exl3_shortlist_tier2_strips = 1152;
static_assert((k_exl3_shortlist_hot_strips & (k_exl3_shortlist_hot_strips - 1)) == 0,
              "k_exl3_shortlist_hot_strips must be a power of two");
static_assert(k_exl3_shortlist_hot_strips <= k_shortlist_hot_slots,
              "k_exl3_shortlist_hot_strips must fit inside hot_ring_");

constexpr int q6k_topk_blocks(int valid_vocab) noexcept {
    if (valid_vocab <= 0) return 0;
    const int tiles = (valid_vocab + 7) / 8;
    return tiles < k_q6k_topk_max_blocks ? tiles : k_q6k_topk_max_blocks;
}

constexpr std::size_t q4_lm_head_bytes(int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 0;
    return static_cast<std::size_t>((rows + 15) / 16) * static_cast<std::size_t>(cols / 32) *
           k_q4_tile_bytes;
}

constexpr int q4_topk_blocks(int prefix_vocab) noexcept {
    if (prefix_vocab <= 0) return 0;
    const int tiles = (prefix_vocab + 15) / 16;
    return tiles < k_q4_topk_max_blocks ? tiles : k_q4_topk_max_blocks;
}

constexpr int q4_hot_tail_blocks(int hot_count) noexcept {
    if (hot_count <= 0) return 0;
    const int blocks = (hot_count + 3) / 4;
    return blocks < 128 ? blocks : 128;
}

struct ShortlistTierPlan {
    std::array<int, k_max_shortlist_tiers> vocabs{};
    int count = 0;
};

constexpr ShortlistTierPlan plan_shortlist_tiers(int valid_vocab, int selector_top_k) noexcept {
    ShortlistTierPlan plan{};
    if (valid_vocab <= 0) return plan;
    constexpr int k_min_margin = 4096;
    constexpr int k_min_step = 8192;
    constexpr int k_align = 4096;
    const bool can_prune = (valid_vocab > k_shortlist_tier0 + k_min_margin) &&
                           (k_shortlist_tier0 > k_shortlist_hot_slots + selector_top_k);
    if (!can_prune) {
        plan.vocabs[0] = valid_vocab;
        plan.count = 1;
        return plan;
    }
    auto push_tier = [&](int v) {
        if (plan.count >= k_max_shortlist_tiers - 1) return;
        if (v <= k_shortlist_hot_slots + selector_top_k) return;
        if (v > valid_vocab - k_min_margin) return;
        if (plan.count > 0 &&
            v < plan.vocabs[static_cast<std::size_t>(plan.count - 1)] + k_min_step) {
            return;
        }
        plan.vocabs[static_cast<std::size_t>(plan.count++)] = v;
    };
    const int t0 = k_shortlist_tier0;
    const int t1 = t0 * 2;
    push_tier(t0);
    push_tier(t1);
    const int prev = plan.vocabs[static_cast<std::size_t>(plan.count - 1)];
    const int mid = ((prev + valid_vocab) / 2) & ~(k_align - 1);
    push_tier(mid);
    plan.vocabs[static_cast<std::size_t>(plan.count++)] = valid_vocab;
    return plan;
}

constexpr bool should_build_compact_q4(std::size_t avail_vram_bytes,
                                       std::size_t vram_reserve_bytes,
                                       std::size_t compact_q4_bytes) noexcept {
    if (compact_q4_bytes == 0) return false;
    std::size_t rem = avail_vram_bytes;
    for (const std::size_t need :
         {vram_reserve_bytes, compact_q4_bytes, k_compact_q4_vram_headroom_bytes}) {
        if (rem < need) return false;
        rem -= need;
    }
    return true;
}

constexpr int bucket_batch_slots(int active_slots, int max_slots) noexcept {
    if (active_slots <= 0 || max_slots <= 0) return 0;
    int b = 1;
    if (active_slots <= 1) b = 1;
    else if (active_slots <= 2) b = 2;
    else if (active_slots <= 4) b = 4;
    else if (active_slots <= 8) b = 8;
    else b = k_max_batch_draft_slots;
    if (b > max_slots) b = max_slots;
    return b < active_slots ? active_slots : b;
}

constexpr int batch_block_size(int active_slots, int verify_row_cap, int max_block,
                               bool has_offloaded_experts = false) noexcept {
    if (active_slots <= 1) return max_block;
    const int eff_cap_rows = (verify_row_cap > 0) ? verify_row_cap : 48;
    int want = eff_cap_rows / active_slots;
    const int slot_cap = active_slots >= 9 ? (has_offloaded_experts ? 3 : 4)
                       : active_slots >= 5 ? (has_offloaded_experts ? 4 : 6)
                       : active_slots == 4 ? (has_offloaded_experts ? 5 : 7)
                       : active_slots == 3 ? (has_offloaded_experts ? 6 : 8)
                                           : (has_offloaded_experts ? 7 : 8);
    if (want > slot_cap) want = slot_cap;
    const int row_cap = k_max_batch_draft_rows / active_slots;
    if (want > row_cap) want = row_cap;
    if (want < 2) want = 2;
    return want < max_block ? want : max_block;
}

enum class SoftcapMode : uint8_t {
    before_correction = 0,
    after_correction = 1,
};

struct Config {
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int num_attention_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int valid_vocab_size = 0;
    int num_target_layers = 0;
    int sliding_window = 0;
    bool use_sliding_window = false;
    bool is_causal = false;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;

    int block_size = 8;
    int32_t mask_token_id = 0;
    int conv_kernel_size = 0;
    int conv_group_size = 0;
    int selector_rank = 0;
    int selector_top_k = 16;
    float final_logit_softcapping = 0.0f;
    float output_multiplier = 1.0f;
    SoftcapMode softcap_mode = SoftcapMode::before_correction;
    bool shift_label = false;
    std::vector<int> target_layer_ids;

    int num_taps() const noexcept { return static_cast<int>(target_layer_ids.size()); }
    int num_draft_tokens() const noexcept { return block_size > 1 ? block_size - 1 : 0; }
    int q_dim() const noexcept { return num_attention_heads * head_dim; }
    int kv_dim() const noexcept { return num_kv_heads * head_dim; }
    int conv_num_groups() const noexcept {
        return conv_group_size > 0 ? hidden_size / conv_group_size : 0;
    }
    int conv_proj_out() const noexcept { return 2 * conv_kernel_size * conv_num_groups(); }
    int effective_ring_slots(int max_ctx_tokens) const noexcept;
    void validate() const;
};

inline void validate_shared_weights(const Config& cfg, const draft::SharedWeights& shared) {
    SEPPIA_CHECK(shared.embed.data != nullptr && shared.unembed.data != nullptr,
                 "dflash2: missing shared target weights");
    SEPPIA_CHECK(shared.embed.cols == cfg.hidden_size && shared.unembed.cols == cfg.hidden_size,
                 "dflash2: shared target hidden_size mismatch");
    SEPPIA_CHECK(cfg.mask_token_id < shared.embed.rows,
                 "dflash2: mask_token_id exceeds target embedding rows");
    SEPPIA_CHECK(shared.unembed.rows <= cfg.vocab_size,
                 "dflash2: target unembed rows exceed drafter vocab_size");
}

inline constexpr std::size_t k_codebook_vram_headroom_bytes = std::size_t{512} << 20;

struct CodebookLayout {
    std::size_t pred_data_off_bytes = 0;
    std::size_t pred_scale_off_bytes = 0;
    std::size_t succ_data_off_bytes = 0;
    std::size_t succ_scale_off_bytes = 0;
    std::size_t scale_bytes = 0;
    std::size_t total_bytes = 0;
};

CodebookLayout plan_codebook_layout(int rows, int cols, weights::DenseFormat fmt);

constexpr bool should_use_host_codebooks(std::optional<bool> explicit_pref,
                                         std::size_t avail_vram_bytes,
                                         std::size_t vram_reserve_bytes,
                                         std::size_t dflash_base_vram_bytes,
                                         std::size_t codebook_bytes) noexcept {
    if (explicit_pref.has_value()) return *explicit_pref;
    std::size_t rem = avail_vram_bytes;
    for (const std::size_t need :
         {vram_reserve_bytes, dflash_base_vram_bytes, codebook_bytes,
          k_codebook_vram_headroom_bytes}) {
        if (rem < need) return true;
        rem -= need;
    }
    return false;
}

Config parse_config_json(std::string_view json_text);
Config load_config(const std::filesystem::path& checkpoint_dir);
std::optional<std::filesystem::path> resolve_checkpoint_dir(const std::filesystem::path& path);
bool is_dflash2_checkpoint(const std::filesystem::path& path);
std::optional<std::filesystem::path> discover_checkpoint(const std::filesystem::path& model_path);
bool wants_hybrid_dflash2(draft::Kind kind, const draft::Settings& settings,
                          const std::filesystem::path& model_path);

#ifdef SEPPIA_HAS_CUDA

struct LayerWeights {
    nn::RmsNorm<__nv_bfloat16> input_norm{};
    nn::RmsNorm<__nv_bfloat16> post_attn_norm{};
    nn::RmsNorm<__nv_bfloat16> q_norm{};
    nn::RmsNorm<__nv_bfloat16> k_norm{};
    nn::Linear qkv_proj{};
    nn::Linear kv_proj{};
    nn::Linear o_proj{};
    nn::Mlp mlp{};
    nn::Linear attn_conv_proj{};
    nn::Linear mlp_conv_proj{};
    const __nv_bfloat16* attn_conv_base = nullptr;
    const __nv_bfloat16* mlp_conv_base = nullptr;
    __nv_bfloat16* k_ring = nullptr;
    __nv_bfloat16* v_ring = nullptr;
};

static_assert(std::is_trivially_copyable_v<LayerWeights>);
static_assert(!std::is_polymorphic_v<LayerWeights>);

struct SuffixHint {
    int32_t match_len;
    int32_t count;
    int32_t tokens[seppia::kernels::k_max_tree_nodes - 1];
};

static_assert(std::is_trivially_copyable_v<SuffixHint>);
static_assert(!std::is_polymorphic_v<SuffixHint>);

struct DeviceParams {
    int32_t block_ids[k_max_block_size];
    int64_t prefix_len;
    int64_t rope_pos_offset;
    int64_t commit_start_pos;
    float temperature;
    int32_t top_k;
    float top_p;
    uint64_t seed;
    int32_t draft_tokens[k_max_block_size];
    float draft_confidences[k_max_block_size];
    int32_t sparse_ids[k_max_block_size * k_max_top_k];
    float sparse_probs[k_max_block_size * k_max_top_k];
    int32_t draft_count;
    seppia::kernels::TreeSpec tree_spec;
    seppia::kernels::TreeSpec tree_spec_5;
    draft::TreeDraftMeta tree_meta;
    SuffixHint suffix_hint;
    float tree_temp;
    float tree_depth_decay;
    int32_t tree_max_width;
};

static_assert(std::is_trivially_copyable_v<DeviceParams>);
static_assert(!std::is_polymorphic_v<DeviceParams>);

struct BatchCommitSegment {
    int32_t slot_id = -1;
    int32_t row_offset = 0;
    int32_t row_count = 0;
    int64_t start_pos = 0;
    uint8_t has_tree_path = 0;
    int8_t tree_path[seppia::kernels::k_max_tree_nodes]{};
};

static_assert(std::is_trivially_copyable_v<BatchCommitSegment>);
static_assert(!std::is_polymorphic_v<BatchCommitSegment>);

struct BatchCommitRings {
    __nv_bfloat16* k_rings[k_max_batch_draft_slots];
    __nv_bfloat16* v_rings[k_max_batch_draft_slots];
    BatchCommitSegment segments[k_max_batch_draft_slots];
    int32_t segment_count;
};

static_assert(std::is_trivially_copyable_v<BatchCommitRings>);
static_assert(!std::is_polymorphic_v<BatchCommitRings>);

struct BatchDeviceInputs {
    int32_t block_ids[k_max_batch_draft_rows];
    int64_t prefix_lens[k_max_batch_draft_slots];
    int32_t anchor_tokens[k_max_batch_draft_slots];
    float temperatures[k_max_batch_draft_slots];
    uint64_t rng_seeds[k_max_batch_draft_slots];
    uint64_t rng_counters[k_max_batch_draft_slots];
    uint8_t has_gumbel[k_max_batch_draft_slots];
    const __nv_bfloat16* k_rings[k_max_batch_layers][k_max_batch_draft_slots];
    const __nv_bfloat16* v_rings[k_max_batch_layers][k_max_batch_draft_slots];
    int32_t num_slots;
    int32_t block_size;
};

static_assert(std::is_trivially_copyable_v<BatchDeviceInputs>);
static_assert(!std::is_polymorphic_v<BatchDeviceInputs>);

struct BatchDeviceOutputs {
    int32_t draft_tokens[k_max_batch_draft_slots * k_max_block_size];
    float draft_confidences[k_max_batch_draft_slots * k_max_block_size];
    int32_t draft_counts[k_max_batch_draft_slots];
    seppia::kernels::TreeSpec slot_trees[seppia::kernels::k_max_batch_tree_slots];
};

static_assert(std::is_trivially_copyable_v<BatchDeviceOutputs>);
static_assert(!std::is_polymorphic_v<BatchDeviceOutputs>);

struct BatchDeviceParams {
    BatchDeviceInputs in;
    BatchDeviceOutputs out;
    BatchCommitRings commit_rings[k_max_batch_layers];
};

static_assert(std::is_trivially_copyable_v<BatchDeviceParams>);
static_assert(!std::is_polymorphic_v<BatchDeviceParams>);

struct BatchGraphKey {
    int num_slots = 0;
    int block_size = 0;
    int tier_idx = 0;
    bool tree_mode = false;
    bool operator==(const BatchGraphKey&) const noexcept = default;
};

struct BatchCommitGraphKey {
    int rows = 0;
    bool include_proj = false;
    bool operator==(const BatchCommitGraphKey&) const noexcept = default;
};

namespace kernels {

void set_params(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                int32_t mask_token_id, int block_size, int64_t prefix_len, float temperature,
                Stream stream, int32_t top_k = 0, float top_p = 1.0f, uint64_t seed = 0ULL,
                float tree_temp = 0.0f, float tree_depth_decay = 0.95f, int32_t tree_max_width = 4,
                SuffixHint suffix_hint = {}, int64_t rope_pos_offset = 0, int32_t vocab_size = 0);

void set_commit_pos(DeviceParams* params_dev, int64_t commit_start_pos, Stream stream);

void set_advance_params(DeviceParams* params_dev, int32_t anchor_token,
                        const int32_t* anchor_dev, int32_t mask_token_id, int block_size,
                        int64_t commit_start_pos, int64_t prefix_len, float temperature,
                        Stream stream, int32_t top_k = 0, float top_p = 1.0f,
                        uint64_t seed = 0ULL, float tree_temp = 0.0f,
                        float tree_depth_decay = 0.95f, int32_t tree_max_width = 4,
                        SuffixHint suffix_hint = {}, int64_t rope_pos_offset = 0,
                        int32_t vocab_size = 0);

bool supports_int4_gemv(const weights::Dense& w, int m) noexcept;

bool supports_int4_gemv_swiglu(const weights::Dense& w, int m) noexcept;

void quantize_int4_g128(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                        uint16_t* out_scales_f16, Stream stream);

void quantize_int4_g32(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                       uint16_t* out_scales_f16, Stream stream);

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                    bool add_to_out, Stream stream);

void int4_gemv_swiglu_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, Stream stream);

bool supports_q6k_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept;

void q6k_lm_head_topk(const __nv_bfloat16* x, int m, int k, const weights::Dense& w,
                      int valid_vocab, int top_k, int32_t* q8_qs_ws, float* q8_d_ws,
                      float* stage_vals, int32_t* stage_ids, Stream stream);

bool supports_compact_q4_head(const weights::Dense& w) noexcept;

bool supports_q4_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept;

void repack_to_q4_tiles(const weights::Dense& w, int max_rows, void* dst_q4_tiles, Stream stream);

void prewarm_topk_attributes();

void q4_lm_head_topk(const __nv_bfloat16* x, int m, int k, const void* q4_tiles, int prefix_vocab,
                     const weights::Dense& hot_w, int total_vocab, int top_k, int32_t* q8_qs_ws,
                     float* q8_d_ws, float* stage_vals, int32_t* stage_ids, Stream stream);

void grouped_conv_add_norm(const __nv_bfloat16* x, const __nv_bfloat16* delta,
                           const __nv_bfloat16* base, const __nv_bfloat16* norm_w,
                           __nv_bfloat16* residual, __nv_bfloat16* h_out, int tokens, int hidden,
                           int block_size, int taps, int group_size, int delta_row_stride,
                           int delta_side_offset, float rms_norm_eps, Stream stream);

void fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                         __nv_bfloat16* v, int block_size, int q_heads, int kv_heads, int head_dim,
                         float rms_norm_eps, float rope_theta, const int64_t* prefix_lens_dev,
                         int64_t prefix_len, Stream stream, int num_slots = 1,
                         const int64_t* rope_offset_dev = nullptr);

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, int tokens,
                              int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                              const int64_t* start_pos_dev, int64_t start_pos, int ring_slots,
                              Stream stream);

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              const BatchCommitRings& rings, int total_rows, int kv_heads,
                              int head_dim, float rms_norm_eps, float rope_theta, int ring_slots,
                              Stream stream);

void fused_kv_norm_rope_store_dev(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                                  const BatchCommitRings* rings_dev, int total_rows, int kv_heads,
                                  int head_dim, float rms_norm_eps, float rope_theta,
                                  int ring_slots, Stream stream);

void gather_pred_rows_bf16(const __nv_bfloat16* h, __nv_bfloat16* out, int num_slots,
                           int block_size, int hidden, bool shift_label, Stream stream);

void override_draft_tokens(DeviceParams* params_dev, const int32_t* host_tokens, int count,
                           Stream stream);

void grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* base,
                  __nv_bfloat16* out, int tokens, int hidden, int block_size, int taps,
                  int group_size, int delta_row_stride, int delta_side_offset, bool add_to_out,
                  Stream stream);

std::size_t block_attention_scratch_bytes(int block_size, int q_heads, int kv_heads,
                                        int head_dim, int num_slots = 1) noexcept;

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, bool is_causal, Stream stream,
                     float* split_scratch = nullptr, std::size_t split_scratch_bytes = 0);

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* const* k_rings_dev,
                     const __nv_bfloat16* const* v_rings_dev, __nv_bfloat16* out, int num_slots,
                     int block_size, int q_heads, int kv_heads, int head_dim,
                     const int64_t* prefix_lens_dev, int ring_slots, int sliding_window,
                     bool is_causal, Stream stream, float* split_scratch = nullptr,
                     std::size_t split_scratch_bytes = 0);

void topk_merge(const float* stage_vals, const int32_t* stage_ids, int rows, int num_chunks,
                int top_k, float output_multiplier, float pre_softcap, int32_t* cand_ids_out,
                float* unary_logits_out, Stream stream, const int32_t* row_map = nullptr);

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream, const int32_t* row_map = nullptr);

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   const int32_t* anchor_dev, int32_t anchor_token, const float* temperature_dev,
                   float temperature, int slots, int top_k, int rank, float post_softcap,
                   int32_t* draft_tokens_out, int32_t* draft_count_out,
                   float* draft_confidences_out, float conf_threshold, Stream stream,
                   const int32_t* top_k_dev = nullptr, const float* top_p_dev = nullptr,
                   const uint64_t* seed_dev = nullptr, int32_t* sparse_ids_out = nullptr,
                   float* sparse_probs_out = nullptr, float step_cost_ratio = 0.0f,
                   float c0_ratio = 0.0f);

void selector_tree(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   DeviceParams* params_dev, int slots, int top_k, int rank, float post_softcap,
                   Stream stream);

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   BatchDeviceParams* params_dev, int num_slots, int draft_slots_per_req, int top_k,
                   int rank, float post_softcap, Stream stream);

void selector_tree_slots(const int32_t* cand_ids, const float* unary_logits,
                         const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                         const weights::Dense& succ_codebook, BatchDeviceParams* params_dev,
                         int num_slots, int draft_slots_per_req, int top_k, int rank,
                         float post_softcap, Stream stream);

}

std::size_t measure_draft_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                        const weights::Dense& unembed, int valid_vocab = 0,
                                        bool with_strip_map = false, int map_strips = 0,
                                        int batch_num_slots = 0, int batch_block_size = 0,
                                        bool with_compact_q4 = false);

std::size_t measure_commit_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                         int max_chunk_rows = k_ctx_chunk_rows);

class DFlash2 final : public draft::Drafter {
  public:
    DFlash2(const draft::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
            const std::filesystem::path& model_path, const draft::SharedWeights& shared_weights,
            int max_ctx_tokens, Stream stream);
    ~DFlash2() noexcept override;

    DFlash2(const DFlash2&) = delete;
    DFlash2& operator=(const DFlash2&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override {
        return cfg_.target_layer_ids;
    }
    int last_tap_layer() const noexcept override;
    bool supports_bg_context_proj(int rows) const noexcept override;
    void emit_graph_context_proj(const uint16_t* taps_dev, int rows, Stream bg_stream) override;
    void note_context_preprojected(const uint16_t* taps_dev, int rows,
                                   std::span<const int16_t> row_indices = {}) noexcept override;
    bool emit_graph_draft_step(const draft::GraphStepIo& io, Stream stream) override;
    int max_tokens() const noexcept override { return max_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override;

    void reset(Stream stream) override;
    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override;
    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override;
    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override;

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override;
    std::vector<DeviceSpan> checkpoint_write_spans() override;
    std::span<const int32_t> context_tokens() const noexcept override;
    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override;
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    const Config& config() const noexcept { return cfg_; }
    std::size_t kv_ring_bytes() const noexcept { return kv_ring_bytes_; }
    std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }
    bool codebooks_on_host() const noexcept { return codebooks_on_host_; }
    std::size_t codebook_bytes() const noexcept { return codebook_bytes_; }
    std::size_t heap_bytes() const noexcept { return heap_.used_bytes(); }
    std::size_t workspace_bytes() const noexcept override { return heap_.used_bytes(); }
    int length() const noexcept { return length_; }
    int compact_q4_vocab() const noexcept { return compact_q4_vocab_; }
    int num_shortlist_tiers() const noexcept { return num_tiers_; }

    void commit_taps_only(const uint16_t* taps_bf16_dev, int rows, int start_pos, Stream stream);
    draft::Proposal override_proposal(std::span<const int32_t> tokens, Stream stream);
    void set_sampling(int32_t top_k, float top_p) noexcept override;
    bool supports_tree_mode() const noexcept override {
        return cfg_.block_size == seppia::kernels::k_max_tree_nodes && max_tokens_ == 7 &&
               cfg_.selector_top_k <= 16;
    }
    void set_tree_mode(bool enabled, float tree_temp, float depth_decay,
                       int max_width) noexcept override;
    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override;
    int cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset, float temperature,
                             uint64_t seed, std::span<int32_t> out_tokens,
                             std::span<float> out_confs, Stream stream) override;

    draft::SlotCaps slot_caps() const noexcept override;
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override;
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override;
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override;
    void observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override;
    void observe_slots(std::span<const draft::ObserveSlot> slots,
                       std::span<const int32_t> accepted_token_ids,
                       const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                       Stream stream) override;
    draft::BatchProposeHandle propose_slots_begin(draft::Source source,
                                                  std::span<const draft::ProposeSlot> slots,
                                                  int verify_row_cap, Stream stream) override;
    void propose_slots_end(const draft::BatchProposeHandle& handle, std::span<int32_t> out_tokens,
                           std::span<float> out_confs, std::span<int32_t> out_counts,
                           int slot_stride_tokens, Stream stream) override;
    void consume_pending_device_draft(const draft::BatchProposeHandle& handle,
                                      Stream stream) override;

  private:
    struct ShortlistTier {
        int vocab = 0;
        int hot_offset = 0;
        int32_t* row_map_dev = nullptr;
        uint32_t synced_gen = 0;
        int prefix_strips = 0;
        int map_strips = 0;
        int32_t* strip_map_dev = nullptr;
    };

    void init_shortlist(Stream stream);
    void observe_tokens(std::span<const int32_t> tokens) noexcept;
    void sync_active_shortlist(Stream stream);
    void run_draft_pass(nn::Ctx& c, int tier_idx, bool tree_mode = false, int num_slots = 0,
                        int block_size = 0) const;
    void run_commit_proj(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows) const;
    void run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                    const int64_t* start_pos_dev, int64_t start_pos) const;
    void run_commit(nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int total_rows,
                    const BatchCommitSegment* segments, int segment_count) const;
    void reset_staged_embed_anchors(Stream stream);
    std::byte* slot_ring_base(int32_t slot_id) const noexcept;
    __nv_bfloat16* slot_layer_k_ring(int32_t slot_id, int layer) const noexcept;
    __nv_bfloat16* slot_layer_v_ring(int32_t slot_id, int layer) const noexcept;
    draft::Proposal make_proposal(bool stochastic) const noexcept;
    void launch_draft(int32_t anchor_token, const int32_t* anchor_dev, int token_pos,
                      float temperature, uint64_t seed, Stream stream);
    void ensure_graph(Stream stream);
    void ensure_tree_graph(Stream stream);

    Config cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    bool use_cuda_graphs_ = true;
    weights::DenseFormat weight_format_ = weights::DenseFormat::bf16;
    float min_confidence_ = 0.0f;
    float step_cost_ratio_ = 0.0f;
    float c0_ratio_ = 0.0f;
    int ring_slots_ = 0;
    int max_tokens_ = 0;
    int valid_vocab_ = 0;
    int vocab_override_ = 0;
    int length_ = 0;
    int checkpoint_length_ = 0;
    bool has_checkpoint_ = false;
    int32_t sampling_top_k_ = 0;
    float sampling_top_p_ = 1.0f;
    uint64_t fingerprint_hash_ = 0;
    Stream last_stream_ = nullptr;

    cuda::Heap heap_;
    cuda::PinnedHost codebooks_host_{};
    bool codebooks_on_host_ = false;
    std::size_t codebook_bytes_ = 0;
    draft::SharedWeights shared_{};
    nn::Linear fc_{};
    nn::RmsNorm<__nv_bfloat16> hidden_norm_{};
    nn::RmsNorm<__nv_bfloat16> final_norm_{};
    nn::Linear selector_proj_{};
    weights::Dense pred_codebook_{};
    weights::Dense succ_codebook_{};
    std::vector<LayerWeights> layers_;

    std::byte* kv_ring_base_ = nullptr;
    std::size_t kv_ring_bytes_ = 0;
    std::byte* checkpoint_buf_ = nullptr;
    void* scratch_base_ = nullptr;
    std::size_t scratch_bytes_ = 0;
    DeviceParams* params_dev_ = nullptr;
    __nv_bfloat16* embed_stage_dev_ = nullptr;
    __nv_bfloat16* commit_taps_stage_dev_ = nullptr;
    __nv_bfloat16* ctx_kv_proj_dev_ = nullptr;
    int ctx_kv_proj_layer_stride_elems_ = 0;
    int ctx_kv_proj_max_rows_ = 0;
    const uint16_t* preprojected_taps_dev_ = nullptr;
    int preprojected_rows_ = 0;
    bool embed_on_host_ = false;

    std::array<ShortlistTier, k_max_shortlist_tiers> tiers_{};
    int num_tiers_ = 0;
    int active_tier_ = 0;
    bool exl3_strip_mode_ = false;
    int total_strips_ = 0;
    int pinned_tail_begin_ = 0;
    int pinned_tail_count_ = 0;
    int shortlist_pin_phase_ = 0;
    int32_t* shortlist_map_dev_ = nullptr;
    cuda::PinnedHost shortlist_hot_pinned_{};
    std::vector<uint8_t> hot_mask_;
    std::array<std::array<int32_t, k_shortlist_hot_slots>, k_max_shortlist_tiers - 1> hot_ring_{};
    std::array<int, k_max_shortlist_tiers - 1> hot_cursor_{};
    std::array<uint32_t, k_max_shortlist_tiers - 1> hot_gen_{};
    int obs_count_ = 0;
    int win_pos_ = 0;
    std::array<uint32_t, k_max_shortlist_tiers - 1> miss_mask_{};

    struct ShortlistState {
        int active_tier = 0;
        int obs_count = 0;
        int win_pos = 0;
        std::array<uint32_t, k_max_shortlist_tiers - 1> miss_mask{};
        std::array<int, k_max_shortlist_tiers - 1> hot_cursor{};
        std::array<std::array<int32_t, k_shortlist_hot_slots>, k_max_shortlist_tiers - 1> hot_ring{};
    };

    void rebuild_hot_mask() noexcept;
    bool parse_checkpoint_meta(std::span<const int32_t> ctx_tokens, int& out_length,
                               ShortlistState& out_state) const noexcept;

    ShortlistState ckpt_shortlist_{};
    std::vector<int32_t> ckpt_ctx_meta_;

    std::array<cuda::Graph, k_max_shortlist_tiers> draft_graphs_{};
    std::array<cuda::Graph, k_max_shortlist_tiers> draft_tree_graphs_{};
    std::array<cuda::Graph, k_max_block_size> commit_graphs_{};
    bool graph_ready_ = false;
    bool tree_graph_ready_ = false;

    bool tree_mode_ = false;
    float tree_temp_ = 0.0f;
    float tree_depth_decay_ = 0.95f;
    int32_t tree_max_width_ = 4;
    SuffixHint suffix_hint_{};

    cuda::DeviceBuffer compact_q4_buf_;
    int compact_q4_vocab_ = 0;
    std::size_t vram_reserve_bytes_ = 0;

    int slot_count_ = 1;
    bool slots_initialized_ = false;
    std::vector<cuda::DeviceBuffer> extra_kv_rings_;
    BatchDeviceParams* batch_params_dev_ = nullptr;
    cuda::PinnedHost batch_io_pinned_{};
    cuda::PinnedHost cascade_io_pinned_{};
    cuda::PinnedHost batch_embed_host_stage_{};
    cuda::Event batch_draft_done_{};
    model::GraphCache<BatchGraphKey, std::monostate, k_max_batch_draft_graphs> batch_draft_graphs_;
    model::GraphCache<BatchCommitGraphKey, std::monostate, 24> batch_commit_graphs_;
    std::array<int, k_max_batch_draft_slots> batch_request_indices_{};
    std::array<int, k_max_batch_draft_slots> batch_max_draft_tokens_{};
    int batch_pending_slots_ = 0;
    int staged_embed_block_tokens_ = 0;
    int staged_embed_slot_count_ = 0;
    std::array<int16_t, k_max_block_size> preprojected_row_indices_{};
    int preprojected_row_index_count_ = 0;
};

std::unique_ptr<draft::Drafter> make_dflash2(const draft::Settings& settings,
                                             const gpu::Facts& facts, bool use_cuda_graphs,
                                             const std::filesystem::path& model_path,
                                             const draft::SharedWeights& shared_weights,
                                             int max_ctx_tokens, Stream stream);

std::unique_ptr<draft::Drafter> make_hybrid_dflash2(const draft::Settings& settings,
                                                    const gpu::Facts& facts, bool use_cuda_graphs,
                                                    const std::filesystem::path& model_path,
                                                    const draft::SharedWeights& shared_weights,
                                                    int max_ctx_tokens, Stream stream);

#endif

}
