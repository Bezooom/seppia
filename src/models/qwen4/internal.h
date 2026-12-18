#pragma once

#include "core/arena.h"
#include "core/dma_batch.h"
#include "core/heap.h"
#include "core/l2_window.h"
#include "core/memory.h"
#include "core/perf.h"
#include "core/stream.h"
#include "core/vmm.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/graph.h"
#include "models/common/model.h"
#include "models/common/pruned_head.h"
#include "models/common/spec_helpers.h"
#include "models/common/spec_policy.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/kernels.h"
#include "models/qwen4/ple.h"
#include "models/common/qwen_vision.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::qwen4 {

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_kv_grow_step_tokens = 8192;
inline constexpr int k_max_checkpoint_slots = 32;
inline constexpr int k_max_prefill_chunk_tokens = 16384;
inline constexpr int k_lm_head_strip_rows = 8;
inline constexpr int k_max_step_rows = 64;
inline constexpr int k_evict_tree_m = draft::DraftPolicy::k_evict_tree_rows;
inline constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;
inline constexpr int k_step_graph_cache_cap = 160;
inline constexpr std::array<uint8_t, 9> k_step_row_buckets_24g = {1, 4, 8, 16, 20, 24, 32, 48, 64};
inline constexpr std::array<uint8_t, 9> k_step_row_buckets_48g = {1, 4, 8, 16, 20, 24, 32, 48, 64};

constexpr uint8_t pick_step_row_bucket(int rows, std::size_t vram_bytes) noexcept {
    (void)vram_bytes;
    if (rows <= 1) return 1;
    if (rows <= 4) return 4;
    if (rows <= 8) return 8;
    if (rows <= 16) return 16;
    if (rows <= 20) return 20;
    if (rows <= 24) return 24;
    if (rows <= 32) return 32;
    if (rows <= 48) return 48;
    return 64;
}

constexpr uint8_t pick_solo_verify_rows(int rows, std::size_t vram_bytes) noexcept {
    if (rows <= k_max_decode_m) {
        return static_cast<uint8_t>(rows > 1 ? rows : 1);
    }
    return pick_step_row_bucket(rows, vram_bytes);
}

enum class StepHeadKind : uint8_t {
    pruned_argmax = 0,
    pruned_topk = 1,
    dense_logits = 2,
    prefill_last = 3,
};

enum class StepKind : uint8_t {
    linear_decode = 0,
    solo_verify_only = 1,
    solo_drafter_mega = 2,
    batch_verify = 3,
};

inline constexpr uint8_t k_step_flag_paged = 1u << 0;
inline constexpr uint8_t k_step_flag_cvec_steer = 1u << 1;
inline constexpr uint8_t k_step_flag_has_modifiers = 1u << 2;
inline constexpr uint8_t k_step_flag_has_bitmask = 1u << 3;
inline constexpr uint8_t k_step_flag_sparse_qsa = 1u << 4;
inline constexpr uint8_t k_step_flag_draft_ctx_proj = 1u << 5;
inline constexpr uint8_t k_step_flag_batch_tree = 1u << 6;

struct StepGraphKey {
    uint8_t bucket_rows = 1;
    StepHeadKind head_kind = StepHeadKind::dense_logits;
    StepKind mode = StepKind::linear_decode;
    uint8_t flags = 0;
    uint8_t bucket_slots = 1;

    constexpr bool paged() const noexcept { return (flags & k_step_flag_paged) != 0u; }
    constexpr bool has_cvec_steer() const noexcept {
        return (flags & k_step_flag_cvec_steer) != 0u;
    }
    constexpr bool has_modifiers() const noexcept {
        return (flags & k_step_flag_has_modifiers) != 0u;
    }
    constexpr bool has_bitmask() const noexcept {
        return (flags & k_step_flag_has_bitmask) != 0u;
    }
    constexpr bool sparse_qsa() const noexcept {
        return (flags & k_step_flag_sparse_qsa) != 0u;
    }
    constexpr bool draft_ctx_proj() const noexcept {
        return (flags & k_step_flag_draft_ctx_proj) != 0u;
    }
    constexpr bool batch_tree() const noexcept { return (flags & k_step_flag_batch_tree) != 0u; }
    constexpr bool operator==(const StepGraphKey&) const noexcept = default;
};

struct StepInDev {
    int32_t tokens[k_max_step_rows]{};
    int64_t pos[2]{};
    int32_t ple_prev[k_max_ple_ngram]{};
    int32_t cur_gdn_bank = 0;
    int32_t active_rows = 1;
    int32_t active_slots = 1;
    kernels::TreeSpec tree_spec{};
    kernels::TreeCommit prev_tree_commit{};
    kernels_q4::SoloStepArgs solo_args{};
    int32_t prev_slot_offsets[k_max_active_slots]{};
    int32_t prev_slot_accepted[k_max_active_slots]{};
    kernels::SlotTreeCommit prev_slot_commits[k_max_active_slots]{};
    const int32_t* dev_draft_tokens = nullptr;
    const kernels::TreeSpec* dev_draft_slot_trees = nullptr;
    int32_t dev_draft_stride = 0;
    int8_t draft_src_idx[k_max_active_slots]{};
};
static_assert(std::is_trivially_copyable_v<StepInDev>);
static_assert(!std::is_polymorphic_v<StepInDev>);

struct StepOutDev {
    kernels_q4::SoloStepOut solo_out{};
    kernels::TreeCommit tree_commit{};
    int32_t argmax_tokens[k_max_step_rows]{};
};
static_assert(std::is_trivially_copyable_v<StepOutDev>);
static_assert(!std::is_polymorphic_v<StepOutDev>);

struct StepIoHostBlock {
    StepInDev in{};
    StepOutDev out{};
};
static_assert(std::is_trivially_copyable_v<StepIoHostBlock>);
static_assert(!std::is_polymorphic_v<StepIoHostBlock>);

struct StepIoBuffer {
    cuda::MappedHost mapped;
    std::vector<std::byte> pageable;
    StepIoHostBlock* host_block = nullptr;
    StepIoHostBlock* mapped_dev_block = nullptr;
    bool is_mapped = false;

    void allocate(bool force_fallback = false) {
        mapped.reset();
        pageable.clear();
        host_block = nullptr;
        mapped_dev_block = nullptr;
        is_mapped = false;
        if (!force_fallback) {
            if (auto m = cuda::try_map(sizeof(StepIoHostBlock))) {
                mapped = std::move(*m);
                host_block = static_cast<StepIoHostBlock*>(mapped.data());
                mapped_dev_block = static_cast<StepIoHostBlock*>(mapped.device_ptr());
                *host_block = {};
                is_mapped = (host_block != nullptr && mapped_dev_block != nullptr);
                if (is_mapped) return;
                mapped.reset();
                host_block = nullptr;
                mapped_dev_block = nullptr;
            }
        }
        perf::state().note("mapped_io_fallback",
                           "qwen4: StepIn/StepOut fell back to pageable host memory");
        pageable.assign(sizeof(StepIoHostBlock), std::byte{0});
        host_block = reinterpret_cast<StepIoHostBlock*>(pageable.data());
    }

    StepInDev* in_host() noexcept { return host_block ? &host_block->in : nullptr; }
    StepOutDev* out_host() noexcept { return host_block ? &host_block->out : nullptr; }
    const StepInDev* in_mapped_dev() const noexcept {
        return mapped_dev_block ? &mapped_dev_block->in : nullptr;
    }
    StepOutDev* out_mapped_dev() noexcept {
        return mapped_dev_block ? &mapped_dev_block->out : nullptr;
    }
};

class Qwen4L2SuspendGuard {
  public:
    Qwen4L2SuspendGuard(Stream main_stream, Stream aux_stream, Stream bg_stream) noexcept
        : main_aux_(main_stream, aux_stream), bg_(bg_stream, nullptr) {}

  private:
    cuda::L2PersistSuspendGuard main_aux_;
    cuda::L2PersistSuspendGuard bg_;
};

struct PrefillSlotSlice {
    int32_t slot_id = 0;
    int offset = 0;
    int tokens = 0;
    int start_pos = 0;
    const int32_t* block_table = nullptr;
};
static_assert(std::is_trivially_copyable_v<PrefillSlotSlice>);
static_assert(!std::is_polymorphic_v<PrefillSlotSlice>);

struct BatchStepSlots {
    const kernels::SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    const kernels::TreeSpec* slot_trees_dev = nullptr;
};

struct HcPrefillCache {
    float* rs = nullptr;
    void* xq = nullptr;
    float* xs = nullptr;
    float* inj[2] = {nullptr, nullptr};
    __nv_bfloat16* xn_bf16 = nullptr;
    int inj_slot = 0;
    int m_pad = 0;
    bool enabled = false;
    bool valid = false;
};
static_assert(std::is_trivially_copyable_v<HcPrefillCache>);
static_assert(!std::is_polymorphic_v<HcPrefillCache>);

inline int eff_hc_count(const ModelConfig& m) noexcept {
    return m.hc_count > 0 ? m.hc_count : k_hc_count;
}

inline int eff_hc_lowrank(const ModelConfig& m) noexcept {
    return m.hc_lowrank > 0 ? m.hc_lowrank : k_hc_lowrank;
}

inline int eff_full_interval(const ModelConfig& m) noexcept {
    return m.full_attn_interval > 0 ? m.full_attn_interval : k_full_interval;
}

struct PendingGdnState {
    bool solo_active = false;
    bool batch_active = false;
    bool batch_has_trees = false;
    int32_t cur_bank = 0;
    kernels::TreeCommit solo_commit{};
    int batch_bucket_slots = 0;
    int batch_active_count = 0;
    std::array<kernels::SlotInput, k_max_active_slots> batch_slots{};
    std::array<int32_t, k_max_active_slots> batch_accepted{};
    std::array<kernels::SlotTreeCommit, k_max_active_slots> batch_commits{};
    kernels::gdn::HeadMap head_map = kernels::gdn::HeadMap::grouped;
};

struct MoeCachePlane {
    cuda::Heap heap;
    std::size_t stride_bytes = 0;
    std::size_t chunk_bytes = 0;
    int fetch_scratch_slots = 0;
};

struct HcWeights {
    const float* norm = nullptr;
    weights::Dense down{};
    weights::Dense up{};
    weights::Dense inject{};
    weights::Dense down_inject{};

    bool has_merged_down_inject() const noexcept { return down_inject.data != nullptr; }
    bool has_inject() const noexcept { return down_inject.data != nullptr || inject.data != nullptr; }
};

inline bool hc_down_is_dp4a(const HcWeights& hc, int tokens) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_batch_decode_m) return false;
    const weights::Dense& w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    return kernels::dense::can_prepare_q8_1(w, tokens);
}

inline bool any_dp4a_weight(int tokens, std::initializer_list<const weights::Dense*> ws) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_batch_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && w->data != nullptr && kernels::dense::can_prepare_q8_1(*w, tokens)) {
            return true;
        }
    }
    return false;
}

inline kernels::gdn::Shape make_gdn_shape(const ModelConfig& model, std::size_t num_gdn_layers,
                                          std::size_t l2_bytes, kernels::gdn::HeadMap head_map,
                                          int active_slots = 1,
                                          bool l2_persist_enabled = true) noexcept {
    kernels::gdn::Shape shape{
        .k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads,
        .v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads,
        .head_dim = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim,
        .conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model.rms_norm_eps,
        .head_map = head_map,
    };
    const std::size_t slots_u = static_cast<std::size_t>(active_slots > 1 ? active_slots : 1);
    const std::size_t per_slot_gdn_state_bytes =
        num_gdn_layers * (shape.recurrent_state_elems() + shape.conv_state_elems()) * sizeof(float);
    shape.persist_state_l2 = l2_persist_enabled && l2_bytes > 0 &&
                             slots_u * per_slot_gdn_state_bytes * 10u <= l2_bytes * 9u;
    return shape;
}

struct GdnWeights {
    weights::Dense qkv{};
    weights::Dense z{};
    weights::Dense qkv_z{};
    weights::Dense b{};
    weights::Dense a{};
    weights::Dense ba{};
    const float* conv_w = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const float* norm_w = nullptr;
    weights::Dense out{};
    bool qkv_z_has_ba = false;
    bool a_is_neg_exp = false;
    kernels::gdn::HeadMap head_map = kernels::gdn::HeadMap::grouped;
};

inline std::optional<weights::Dense> slice_dense_rows(const weights::Dense& w, int row_off,
                                                      int row_cnt) noexcept {
    if (w.data == nullptr || w.row_map != nullptr || w.strip_map != nullptr || row_off < 0 ||
        row_cnt <= 0 || row_off > w.rows - row_cnt) {
        return std::nullopt;
    }
    weights::Dense out = w;
    out.rows = row_cnt;
    const auto* base = static_cast<const uint8_t*>(w.data);
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        if ((row_off % 16) != 0 || (row_cnt % 16) != 0 || w.scales != nullptr ||
            w.zeros != nullptr ||
            kernels::dense::s8tc_matrix_bytes(w.format, row_cnt, w.cols) == 0) {
            return std::nullopt;
        }
        const std::size_t off_bytes =
            kernels::dense::s8tc_matrix_bytes(w.format, row_off, w.cols);
        if (off_bytes == 0 && row_off > 0) return std::nullopt;
        out.data = base + off_bytes;
        return out;
    }
    if (w.layout != weights::DenseLayout::row_major || w.group_elems != 0) return std::nullopt;
    if (w.format == weights::DenseFormat::bf16) {
        if (w.scales != nullptr || w.zeros != nullptr) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.cols) *
                              sizeof(uint16_t);
        return out;
    }
    if (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8) {
        if (w.scales == nullptr || w.zeros != nullptr) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.cols);
        out.scales = static_cast<const float*>(w.scales) + static_cast<std::size_t>(row_off);
        return out;
    }
    if (w.format == weights::DenseFormat::mxfp8 && w.scales != nullptr && (w.cols % 32) == 0) {
        if (w.zeros != nullptr) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.cols);
        out.scales = static_cast<const uint8_t*>(w.scales) +
                     static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.cols / 32);
        if (w.swizzled_scales != nullptr && (row_off % 128) == 0 && (out.rows % 128) == 0) {
            const std::size_t k_sf_tiles = static_cast<std::size_t>(((w.cols / 32) + 3) / 4);
            out.swizzled_scales = static_cast<const uint8_t*>(w.swizzled_scales) +
                                  static_cast<std::size_t>(row_off / 128) * k_sf_tiles * 512u;
        } else {
            out.swizzled_scales = nullptr;
        }
        return out;
    }
    if (w.format == weights::DenseFormat::q8_0 && w.scales != nullptr && (w.cols % 32) == 0) {
        if (w.zeros != nullptr) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.cols);
        out.scales = static_cast<const uint16_t*>(w.scales) +
                     static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.cols / 32);
        return out;
    }
    if (w.scales == nullptr && w.zeros == nullptr) {
        std::size_t row_bytes = 0;
        switch (w.format) {
            case weights::DenseFormat::q8_0:
                if ((w.cols % 32) != 0) return std::nullopt;
                row_bytes = static_cast<std::size_t>(w.cols / 32) * 34u;
                break;
            case weights::DenseFormat::q2_k:
                if ((w.cols % 256) != 0) return std::nullopt;
                row_bytes = static_cast<std::size_t>(w.cols / 256) * 84u;
                break;
            case weights::DenseFormat::q3_k:
                if ((w.cols % 256) != 0) return std::nullopt;
                row_bytes = static_cast<std::size_t>(w.cols / 256) * 110u;
                break;
            case weights::DenseFormat::q4_k:
                if ((w.cols % 256) != 0) return std::nullopt;
                row_bytes = static_cast<std::size_t>(w.cols / 256) * 144u;
                break;
            case weights::DenseFormat::q5_k:
                if ((w.cols % 256) != 0) return std::nullopt;
                row_bytes = static_cast<std::size_t>(w.cols / 256) * 176u;
                break;
            case weights::DenseFormat::q6_k:
                if ((w.cols % 256) != 0) return std::nullopt;
                row_bytes = static_cast<std::size_t>(w.cols / 256) * 210u;
                break;
            case weights::DenseFormat::iq4_xs:
                if ((w.cols % 256) != 0) return std::nullopt;
                row_bytes = static_cast<std::size_t>(w.cols / 256) * 136u;
                break;
            case weights::DenseFormat::iq4_nl:
                if ((w.cols % 32) != 0) return std::nullopt;
                row_bytes = static_cast<std::size_t>(w.cols / 32) * 18u;
                break;
            default:
                return std::nullopt;
        }
        out.data = base + static_cast<std::size_t>(row_off) * row_bytes;
        return out;
    }
    return std::nullopt;
}

struct QsaWeights {
    weights::Dense q{};
    weights::Dense k{};
    weights::Dense v{};
    weights::Dense qkv{};
    weights::Dense o{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    weights::Dense idx_q{};
    weights::Dense idx_k{};
    weights::Dense idx_qk{};
    const float* idx_q_norm = nullptr;
    const float* idx_k_norm = nullptr;
};

struct PleWeights {
    weights::Dense key{};
    weights::Dense value{};
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const float* conv_w = nullptr;

    bool valid() const noexcept { return key.data != nullptr && value.data != nullptr; }
};

struct MoeWeights {
    const __nv_bfloat16* router_w = nullptr;
    weights::Expert experts{};
    kernels::moe::cache::Table cache{};
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Dense shared_gate_inp{};
};

struct LayerWeights {
    int idx = 0;
    bool full_attn = false;
    bool has_ple = false;
    HcWeights hc_attn{};
    HcWeights hc_mlp{};
    GdnWeights gdn{};
    QsaWeights qsa{};
    PleWeights ple{};
    MoeWeights moe{};
};

struct Weights {
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    std::vector<cuda::PinnedHost> moe_pinned;
    std::vector<MoeCachePlane> moe_cache_planes;
    int moe_cache_max_slots = 0;
    int moe_cache_live_slots = 0;
    int moe_cache_floor_slots = 0;
    std::size_t moe_cache_slot_bytes = 0;
    int moe_host_layers = 0;
    std::size_t moe_host_bytes = 0;

    bool set_moe_cache_slots(int target_slots, Stream stream,
                             cuda::VmmReservoir* reservoir = nullptr);
    weights::Dense embed{};
    bool embed_on_host = false;

    HcWeights hc_head{};
    weights::Dense lm_head{};
    std::vector<LayerWeights> layers;

    cuda::PinnedHost ple_uva_pinned;
    const void* ple_uva_dev_ptr = nullptr;
    kernels_q4::PleDeviceParams ple_dev_params{};
    PleHostTable ple_table;
    bool has_ple_table = false;
    bool has_mtp_tensors = false;

    weights::Policy resolved_policy{};
    uint64_t hash = 0;
    bool exl3_lru_disabled = false;
    bool exl3_mtp_disabled = false;
};

inline kernels::gdn::HeadMap first_gdn_head_map(const Weights& w) noexcept {
    for (const LayerWeights& lw : w.layers) {
        if (!lw.full_attn) return lw.gdn.head_map;
    }
    return kernels::gdn::HeadMap::grouped;
}

struct State {
    kv::Format kv_fmt = kv::Format::int8;
    int max_ctx = 0;
    int mapped_ctx = 0;
    int init_mapped_ctx = 0;
    int max_qsa_blocks = 0;
    int num_full = 0;
    int num_gdn = 0;
    bool has_ple = false;
    bool kv_grow_active = false;

    cuda::Arena kv_fixed_arena;
    cuda::VmmReservoir kv_reservoir;
    cuda::DmaBatch park_dma;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_k_heaps;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_v_heaps;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_aux_heaps;
    void* kv_k[kv::k_max_full_visits]{};
    void* kv_v[kv::k_max_full_visits]{};
    void* kv_aux[kv::k_max_full_visits]{};
    void* kv_k_sink[kv::k_max_full_visits]{};
    void* kv_v_sink[kv::k_max_full_visits]{};
    void* kv_k_win[kv::k_max_full_visits]{};
    void* kv_v_win[kv::k_max_full_visits]{};

    cuda::Arena qsa_tail_arena;
    std::array<cuda::Heap, kv::k_max_full_visits> qsa_pool_heaps;
    float* qsa_k_tail[kv::k_max_full_visits]{};
    uint8_t* qsa_k_pool[kv::k_max_full_visits]{};

    cuda::Arena gdn_arena;
    std::array<std::vector<float*>, 2> gdn_conv{};
    std::vector<float*> gdn_rec;
    float* gdn_rec_base = nullptr;
    int64_t gdn_rec_layer_stride = 0;
    cuda::L2PersistPartition l2_persist_partition;
    cuda::L2WindowSpec l2_persist_spec{};
    std::size_t l2_persist_window_bytes = 0;
    bool l2_window_suspended = false;

    cuda::Arena ple_state_arena;
    float* ple_conv = nullptr;

    cuda::Arena gdn_stash_arena;
    int gdn_stash_max_rows = 0;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_qkv_stash{};
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_conv_in_stash{};
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_a_stash{};
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_b_stash{};
    std::array<kernels::gdn::CommitLayerDesc*, 2> dev_gdn_commit_descs{};
    __nv_bfloat16* ple_conv_in_stash = nullptr;
    std::array<__nv_bfloat16*, kv::k_max_full_visits> qsa_k_idx_stash{};
    std::array<void*, kv::k_max_full_visits> seal_kv_stash{};
    uint16_t** dev_qsa_k_idx_ptrs = nullptr;
    kernels::TreeCommit* dev_flush_tree_commit = nullptr;
    kernels::SlotInput* dev_flush_gdn_slots = nullptr;
    int32_t* dev_flush_gdn_accepted = nullptr;
    kernels::SlotTreeCommit* dev_flush_gdn_commits = nullptr;
    PendingGdnState pending_gdn{};

    int max_slots = 1;
    int max_kv_pages = 0;
    int mapped_kv_pages = 0;
    int max_pages_per_slot = 0;
    int fitted_spec_verify_rows = 0;
    int checkpoint_slots = 0;
    bool batch_pool_initialized = false;
    int64_t kv_k_page_stride = 0;
    int64_t kv_v_page_stride = 0;
    int64_t kv_aux_page_stride = 0;
    int64_t sink_slot_stride = 0;
    int64_t win_slot_stride = 0;
    int64_t qsa_tail_slot_stride = 0;
    int64_t gdn_conv_slot_stride = 0;
    int64_t gdn_rec_slot_stride = 0;
    int64_t ple_conv_slot_stride = 0;

    cuda::Arena slot_meta_arena;
    cuda::PinnedHost batch_io_pinned;
    int32_t* host_batch_tokens_pinned = nullptr;
    int32_t* host_slot_ple_prev_pinned = nullptr;
    __nv_bfloat16* host_batch_embed_stage_pinned = nullptr;
    kernels::SlotInput* host_flush_gdn_slots_pinned = nullptr;
    int32_t* host_flush_gdn_accepted_pinned = nullptr;
    kernels::SlotTreeCommit* host_flush_gdn_commits_pinned = nullptr;
    kernels::TreeSpec* host_batch_slot_trees_pinned = nullptr;
    kernels::TreeCommit* host_flush_tree_commit_pinned = nullptr;
    int prefill_tok_ring_cap = 0;
    std::array<int32_t*, 2> host_prefill_tokens_pinned = {nullptr, nullptr};
    std::array<int32_t*, 2> host_prefill_ple_prev_pinned = {nullptr, nullptr};
    std::array<cuda::Event, 2> prefill_tok_done;
    std::array<bool, 2> prefill_tok_in_flight = {false, false};
    int prefill_tok_ring_slot = 0;
    int32_t* dev_block_tables = nullptr;
    int32_t* dev_slot_ple_prev = nullptr;
    int32_t* dev_batch_tokens = nullptr;
    kernels::TreeSpec* dev_batch_slot_trees = nullptr;
    __nv_bfloat16* dev_batch_embed_stage = nullptr;
    float* dev_batch_logits = nullptr;
    uint16_t* dev_batch_taps = nullptr;
    int batch_logits_rows = 0;

    std::vector<std::vector<int32_t>> host_slot_pages;
    std::vector<std::array<int32_t, k_max_ple_ngram - 1>> host_slot_ple_prev{1, {-1, -1}};
    std::vector<int> host_slot_pos{1, 0};
    models::Sampler batch_sampler;

    cuda::Arena fixed_io_arena;
    StepInDev* step_in_dev = nullptr;
    StepOutDev* step_out_dev = nullptr;
    kernels::TreeSpec* dev_tree_spec = nullptr;
    StepIoBuffer step_io;
    bool step_in_in_flight = false;
    __nv_bfloat16* dev_embed_stage = nullptr;
    __nv_bfloat16* dev_hc_mid = nullptr;
    float* dev_logits = nullptr;
    int32_t* dev_argmax = nullptr;
    int32_t* dev_topk_ids = nullptr;
    float* dev_topk_vals = nullptr;
    kernels::head::AcceptResult* dev_accept = nullptr;
    void* head_scratch = nullptr;
    std::size_t head_scratch_bytes = 0;
    uint32_t* head_counters = nullptr;
    std::size_t head_counter_bytes = 0;
    float* verify_probs = nullptr;
    float* verify_resid = nullptr;
    int32_t* dev_prop_tokens = nullptr;
    uint32_t* dev_bitmask = nullptr;
    int bitmask_words = 0;
    int bitmask_stride_words = 0;
    PenaltyBuf penalty_buf{};
    uint16_t* dev_taps = nullptr;
    void* moe_scratch = nullptr;
    std::size_t moe_scratch_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    void* router_scratch = nullptr;
    std::size_t router_scratch_bytes = 0;
    uint32_t* router_counters = nullptr;
    std::size_t router_counter_bytes = 0;
    int32_t* gdn_norm_counters = nullptr;
    std::size_t gdn_norm_counter_bytes = 0;

    cuda::Arena decode_scratch;
    cuda::Arena prefill_scratch;
    int prefill_chunk_cap = 0;

    cuda::OwnedStream aux_stream;
    cuda::Event fork_event;
    cuda::Event join_event;
    cuda::OwnedStream draft_bg_stream;
    cuda::Event draft_fork_event;
    cuda::Event draft_join_event;
    cuda::Event ev_in_consumed;
    cuda::Event ev_flush_gdn_h2d_done;
    bool flush_gdn_h2d_in_flight = false;
    cuda::Event prefill_draft_event;
    bool prefill_draft_pending = false;

    cuda::OwnedStream ple_copy_stream;
    std::array<cuda::Event, 2> ple_ready_event;
    std::array<cuda::Event, 2> ple_consumed_event;
    std::array<cuda::Event, 2> ple_host_done;
    std::array<bool, 2> ple_host_in_flight = {false, false};
    std::array<bool, 2> ple_dev_in_use = {false, false};
    std::array<cuda::PinnedHost, 2> ple_host_ring;
    std::array<cuda::DeviceBuffer, 2> ple_dev_raw;
    int ple_ring_slot = 0;
    int ple_active_slot = 0;
    int ple_device_id = 0;
    int ple_max_stage_tokens = 0;
    std::size_t ple_row_bytes = 0;
    PlePrefetchWorker ple_prefetch;

    cuda::PinnedHost io_pinned;
    draft::TreeDraftMeta* host_tree_meta_pinned = nullptr;
    int32_t* host_ple_prev_ring = nullptr;
    int ple_prev_ring_slot = 0;
    int32_t* host_out_token_pinned = nullptr;
    kernels::head::AcceptResult* host_accept_pinned = nullptr;
    int32_t* host_draft_count_pinned = nullptr;
    int32_t* host_draft_tokens_pinned = nullptr;
    uint32_t* host_bitmask_pinned = nullptr;

    model::PrunedHead pruned_unembed;

    int cur_pos = 0;
    int64_t rope_pos_delta = 0;
    std::array<int32_t, k_max_step_rows> last_set_tokens{};
    int32_t solo_linear_token = 0;
    int32_t solo_linear_accepted = 0;
    SlotError solo_linear_error = SlotError::none;
};

inline int ple_prev_count(const Weights& w) noexcept {
    return std::min(k_max_ple_ngram - 1, std::max(0, w.ple_table.params().ngram_size - 1));
}

inline void fill_ple_prev_slot0(const State& st, const Weights& w, int32_t* dst) noexcept {
    for (int i = 0; i < k_max_ple_ngram; ++i) dst[i] = -1;
    if (!st.has_ple || st.host_slot_ple_prev.empty()) return;
    const int n_prev = ple_prev_count(w);
    const auto& src = st.host_slot_ple_prev[0];
    for (int i = 0; i < n_prev; ++i) dst[i] = src[static_cast<std::size_t>(i)];
}

inline void record_host_slot_page(State& st, int slot_id, int logical_page, int page_id) {
    if (slot_id < 0 || page_id < 0 || logical_page < 0 || logical_page >= st.max_pages_per_slot) {
        return;
    }
    auto& pages = st.host_slot_pages[static_cast<std::size_t>(slot_id)];
    if (static_cast<int>(pages.size()) <= logical_page) {
        pages.resize(static_cast<std::size_t>(logical_page + 1), -1);
    }
    pages[static_cast<std::size_t>(logical_page)] = page_id;
}

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

class Qwen4Runtime final : public ModelRuntime {
  public:
    Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Qwen4Runtime() noexcept override;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "qwen4"; }
    std::string_view default_model_id() const noexcept override { return "qwen4-35b-a3b"; }
    draft::Kind default_drafter_kind() const noexcept override {
        return has_native_mtp() ? draft::Kind::mtp : draft::Kind::none;
    }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return state_->kv_fmt; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override {
        return kv_cache_bytes(state_->kv_fmt, ctx_tokens, model_);
    }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    image::GridSpec vision_grid() const noexcept override {
        return image::GridSpec{.tile_px = qwen_vk::k_tile_px};
    }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override;
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    std::size_t finalize_reserve_bytes() const noexcept override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    bool sleep_to_ram(std::size_t /*ram_floor_bytes*/) override {
        flush_pending_gdn_if_needed(stream_.get());
        return false;
    }

    BatchSpec batch_spec() const noexcept override;
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages) override;
    int shrink_kv_pages(int target_pages) override;
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    void copy_slot(SlotRef dst, SlotRef src) override;
    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override;
    SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    BatchResult step_batch(const BatchRequest& req) override;
    std::size_t pack_pages(std::span<const int32_t> page_ids, std::optional<SlotRef> state_slot,
                           void* dst_dev, std::size_t dst_cap_bytes,
                           std::size_t byte_offset = 0, Stream aux_stream = nullptr) override;
    void unpack_pages(std::span<const int32_t> page_ids, std::optional<SlotRef> state_slot,
                      const void* src_dev, std::size_t src_bytes, std::size_t byte_offset = 0,
                      Stream aux_stream = nullptr) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    std::vector<PrefillResult> prefill_batch(std::span<const PrefillRequest> reqs,
                                             draft::Drafter* drafter = nullptr) override;
    bool supports_logprobs() const noexcept override { return true; }
    bool supports_paged_solo_spec() const noexcept override { return true; }

    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel,
                              std::span<const int32_t> prompt_ids = {},
                              const SpecRoundHook* hook = nullptr) override;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;
    KvMemoryStats kv_memory_stats() const noexcept override {
        KvMemoryStats out{};
        if (!state_) return out;
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            out.committed_bytes += state_->kv_k_heaps[fi].mapped_bytes() +
                                   state_->kv_v_heaps[fi].mapped_bytes() +
                                   state_->kv_aux_heaps[fi].mapped_bytes() +
                                   state_->qsa_pool_heaps[fi].mapped_bytes();
            out.reserved_bytes += state_->kv_k_heaps[fi].reserved_bytes() +
                                  state_->kv_v_heaps[fi].reserved_bytes() +
                                  state_->kv_aux_heaps[fi].reserved_bytes() +
                                  state_->qsa_pool_heaps[fi].reserved_bytes();
        }
        return out;
    }

  private:
    friend class MtpDrafter;

    nn::Linear make_linear(const weights::Dense& w) const noexcept;
    nn::LmHead make_lm_head() const noexcept;
    struct QuantAct {
        void* data = nullptr;
        const float* scales = nullptr;
        const uint8_t* swizzled_scales = nullptr;
        std::size_t ws_bytes = 0;
        int rows = 0;
        int m_pad = 0;
        int cols = 0;
        bool is_fp8 = false;
        bool is_mxfp8 = false;
        bool is_q8_small = false;
        bool has_sum = false;
        bool active = false;
        bool source_valid = true;
        bool valid() const noexcept { return active; }
    };

    int prefill_chunk_cap() const noexcept;
    QuantAct prepare_prefill_act(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                                 std::initializer_list<const weights::Dense*> ws) const;
    void run_linear_bf16(nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x,
                         nn::Tensor<__nv_bfloat16> out,
                         const QuantAct* prefill_act = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                              nn::Tensor<const __nv_bfloat16> x,
                                              const QuantAct* prefill_act = nullptr) const;
    void run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                  nn::Tensor<const __nv_bfloat16> x,
                                  nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                  const QuantAct* prefill_act = nullptr, int q8_slot = 0) const;
    nn::Tensor<__nv_bfloat16> run_linear_bf16_prepared(
        nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
        const QuantAct* prefill_act = nullptr, int q8_slot = 0) const;
    const float* next_layer_norm_w(int layer_idx, int end_layer, bool fuse_head_norm,
                                   int tokens = 0) const noexcept;
    bool next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                int tokens) const noexcept;

    void allocate_state(int ctx_tokens, int initial_ctx_tokens = 0);
    void allocate_gdn_stash(int max_rows);
    void populate_gdn_commit_descs();
    void allocate_scratch();
    void clear_all_graphs() noexcept { step_graphs_.clear(stream_.get()); }
    bool can_use_pruned_unembed() const noexcept;
    std::size_t pruned_unembed_reserve_bytes() const noexcept;
    void init_pruned_unembed();
    void ensure_kv_capacity(int needed_tokens);
    void set_kv_mapped_tokens(int target_tokens);
    void grow_kv_mapped(int target_tokens);
    void shrink_kv_mapped(int target_tokens);
    void stage_ple_from_slot(int slot, int slot_id, std::span<const int32_t> tokens);
    void submit_ple_prefetch_rows(int slot, std::vector<int32_t> row_ids);
    void submit_ple_prefetch(int slot, std::span<const int32_t> tokens,
                             std::span<const int32_t> prev_tokens);
    struct PrefillImageSpan {
        int begin = 0;
        int end = 0;
        const void* emb_dev = nullptr;
    };
    struct PrefillSlice {
        PrefillSlotSlice kv{};
        std::span<const int32_t> raw_tokens{};
        std::span<const int32_t> safe_tokens{};
        bool record_taps = false;
        bool wants_logits = false;
        float* logits_out = nullptr;
    };
    void upload_prefill_tokens_ring(std::span<const PrefillSlice> slices, bool use_safe_tokens,
                                    int32_t* dev_tokens_dst, bool upload_ple_prev,
                                    cudaStream_t stream);
    void emit_prefill_logits(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> hc_state,
                             nn::Tensor<const __nv_bfloat16> final_h_all,
                             std::span<PrefillSlice> slices) const;
    void run_prefill_chunk(std::span<PrefillSlice> slices, bool packed_slices, int total_tokens,
                           bool use_ple_async, bool ple_uva, int chunk_ple_slot,
                           const std::function<void()>& on_ple_consumed, const int32_t* mrope_host,
                           std::span<const PrefillImageSpan> image_spans, bool reuse_tap_final_h,
                           draft::Drafter* active_drafter, bool async_solo_draft, bool paged_solo);
    void emit_attn_out(nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> in,
                       nn::Tensor<__nv_bfloat16> out, bool in_q8_ready,
                       const kernels_q4::HcWriteSpec* hc_write,
                       const QuantAct* prefill_act = nullptr) const;
    void shift_slot_ple_prev(int slot_id, std::span<const int32_t> tokens) noexcept;
    void stage_embed_if_host(std::span<const int32_t> tokens);
    void wait_step_in_consumed() noexcept;

    HcPrefillCache init_hc_prefill_cache(nn::Ctx& c, int tokens) const;
    void emit_hc_read_prefill(nn::Ctx& c, kernels_q4::HcReadPrefillArgs ra,
                              HcPrefillCache& hc_cache, const HcWeights* next_hc,
                              bool need_next_inject, bool flip_inj_slot,
                              float* explicit_inj_out = nullptr) const;
    const HcWeights* next_layer_hc(int layer_idx, int end_layer) const noexcept;

    nn::Tensor<__nv_bfloat16> run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                         nn::Tensor<const __nv_bfloat16> hc_state,
                                         nn::Tensor<const __nv_bfloat16> pre_normed,
                                         float* inject_out, bool xn_q8_ready, bool emit_x_q8,
                                         uint16_t* taps, int num_taps, int tap_slot,
                                         bool& x_q8_ready,
                                         HcPrefillCache* hc_cache = nullptr) const;

    struct DeferredStash {
        bool use_banks = false;
        __nv_bfloat16* ple_conv_in = nullptr;
        __nv_bfloat16* const* qsa_k_idx = nullptr;
        const kernels::TreeSpec* tree_spec = nullptr;
    };

    void run_ple_layer(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<__nv_bfloat16> hc_state,
                       int tokens, const DeferredStash* deferred, const int32_t* ple_tokens_dev,
                       int slot_id = 0, std::span<const PrefillSlotSlice> prefill_slices = {},
                       const BatchStepSlots* batch_slots = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_gdn_layer(
        nn::Ctx& c, const LayerWeights& lw, int gdn_idx, nn::Tensor<const __nv_bfloat16> x,
        bool x_q8_ready, bool is_prefill, const DeferredStash* deferred, int slot_id = 0,
        std::span<const PrefillSlotSlice> prefill_slices = {},
        const BatchStepSlots* batch_slots = nullptr,
        const kernels_q4::HcWriteSpec* hc_write = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_qsa_layer(
        nn::Ctx& c, const LayerWeights& lw, int full_idx, nn::Tensor<const __nv_bfloat16> x,
        bool x_q8_ready, int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
        bool is_prefill, bool sparse_qsa, const DeferredStash* deferred = nullptr, int slot_id = 0,
        const int32_t* block_table = nullptr,
        std::span<const PrefillSlotSlice> prefill_slices = {},
        const BatchStepSlots* batch_slots = nullptr,
        const kernels_q4::HcWriteSpec* hc_write = nullptr) const;
    void run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                             bool x_q8_ready, nn::Tensor<__nv_bfloat16> hc_state,
                             const float* inject_w, const float* next_norm_w,
                             nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                             bool& next_hc_q8_ready, bool is_prefill,
                             const float* cvec_dir = nullptr, bool mask_inactive_rows = false,
                             HcPrefillCache* hc_cache = nullptr,
                             const HcWeights* next_hc = nullptr) const;
    void run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                   nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid, bool& hc_q8_valid,
                   const float* next_norm_w, bool want_next_hc_q8, int pos0,
                   const int64_t* pos_dev, const int32_t* mrope_thw, bool is_prefill,
                   bool sparse_qsa, const DeferredStash* deferred, uint16_t* taps_out,
                   const int32_t* ple_tokens_dev = nullptr, int slot_id = 0,
                   const int32_t* block_table = nullptr,
                   std::span<const PrefillSlotSlice> prefill_slices = {},
                   const BatchStepSlots* batch_slots = nullptr,
                   HcPrefillCache* hc_cache = nullptr,
                   const HcWeights* next_hc = nullptr) const;

    void forward_step(nn::Ctx& c, const StepGraphKey& key,
                      const BatchRequest* batch_req = nullptr) const;
    model::GraphCaptureResult run_step_graph(const StepGraphKey& key, bool allow_graph,
                                             const BatchRequest* batch_req = nullptr);
    void flush_pending_gdn_if_needed(Stream stream = nullptr);
    void commit_solo_non_gdn_deferred(int keep_tokens, int round_pos, bool compact_tree,
                                      bool need_dflash_taps, Stream s);
    std::size_t measure_decode_scratch_bytes(int max_batch_rows) const;
    std::size_t measure_prefill_scratch_bytes(int m_chunk) const;
    std::size_t measure_slot_state_bytes() const noexcept;
    std::size_t measure_spec_verify_row_bytes() const noexcept;
    std::size_t kv_page_bytes_total() const noexcept;
    void allocate_batch_state(const PoolConfig& cfg);
    void seal_step_all_layers(int m, const int32_t* block_table, cudaStream_t stream) const;
    const int32_t* slot0_block_table() const noexcept;
    bool wants_sparse_qsa(int max_kv_tokens) const noexcept;
    bool can_overlap_draft_ctx_proj(int rows) const noexcept;
    uint8_t current_step_flags(bool paged, bool sparse_qsa = false,
                               bool draft_ctx_proj = false) const noexcept;
    void set_l2_window_suspended(bool suspend) noexcept;
    void sync_pending_draft_prompt() noexcept override;

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    edit::Plan edit_plan_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<qwen_vision::VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool wants_raw_hc_ = false;
    model::GraphCache<StepGraphKey, std::monostate, k_step_graph_cache_cap> step_graphs_;
    draft::DraftPolicy solo_draft_policy_{};
    std::vector<int> verify_widths_;
    bool graphs_enabled_ = true;
};

}  // namespace seppia::models::qwen4
