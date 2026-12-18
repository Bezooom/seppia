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
#include "models/common/hybrid_ops.h"
#include "models/common/model.h"
#include "models/common/pruned_head.h"
#include "models/common/qwen_vision.h"
#include "models/common/sampler.h"
#include "models/common/spec_helpers.h"
#include "models/common/spec_policy.h"
#include "models/qwen35/arch.h"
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
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::qwen35 {

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_kv_grow_step_tokens = 8192;
inline constexpr int k_max_checkpoint_slots = 32;
inline constexpr int k_max_prefill_chunk_tokens = 16384;
inline constexpr int k_max_step_rows = 64;
inline constexpr int k_evict_tree_m = draft::DraftPolicy::k_evict_tree_rows;
inline constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;
inline constexpr int k_step_graph_cache_cap = 160;
inline constexpr std::array<uint8_t, 9> k_step_row_buckets = {1, 4, 8, 16, 20, 24, 32, 48, 64};

constexpr uint8_t step_row_bucket_for(int rows) noexcept {
    if (rows <= 1) return 1;
    if (rows <= k_max_decode_m) return static_cast<uint8_t>(rows);
    if (rows <= 16) return 16;
    if (rows <= 20) return 20;
    if (rows <= 24) return 24;
    if (rows <= 32) return 32;
    if (rows <= 48) return 48;
    return 64;
}

enum class StepHeadKind : uint8_t {
    pruned_argmax = 0,
    pruned_topk = 1,
    dense_logits = 2,
    prefill_last = 3,
};

enum class StepKind : uint8_t {
    linear_decode = 0,
    batch_verify = 1,
    solo_verify_only = 2,
    solo_drafter_mega = 3,
};

inline constexpr uint8_t k_step_flag_paged = 1u << 0;
inline constexpr uint8_t k_step_flag_cvec_steer = 1u << 1;
inline constexpr uint8_t k_step_flag_has_modifiers = 1u << 2;
inline constexpr uint8_t k_step_flag_has_bitmask = 1u << 3;
inline constexpr uint8_t k_step_flag_batch_tree = 1u << 4;
inline constexpr uint8_t k_step_flag_draft_ctx_proj = 1u << 5;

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
    constexpr bool batch_tree() const noexcept { return (flags & k_step_flag_batch_tree) != 0u; }
    constexpr bool draft_ctx_proj() const noexcept {
        return (flags & k_step_flag_draft_ctx_proj) != 0u;
    }
    constexpr bool operator==(const StepGraphKey&) const noexcept = default;
};

struct StepInDev {
    int32_t tokens[k_max_step_rows]{};
    int64_t pos[2]{};
    int32_t cur_gdn_bank = 0;
    int32_t active_rows = 1;
    int32_t active_slots = 1;
    int32_t prev_slot_offsets[k_max_active_slots]{};
    int32_t prev_slot_accepted[k_max_active_slots]{};
    kernels::SlotTreeCommit prev_slot_commits[k_max_active_slots]{};
    kernels::TreeCommit prev_tree_commit{};
    hybrid_ops::SoloStepArgs solo_args{};
    const int32_t* dev_draft_tokens = nullptr;
    const kernels::TreeSpec* dev_draft_slot_trees = nullptr;
    int32_t dev_draft_stride = 0;
    int8_t draft_src_idx[k_max_active_slots]{};
};
static_assert(std::is_trivially_copyable_v<StepInDev>);
static_assert(!std::is_polymorphic_v<StepInDev>);

struct StepOutDev {
    int32_t argmax_tokens[k_max_step_rows]{};
    hybrid_ops::SoloStepOut solo_out{};
    kernels::TreeCommit tree_commit{};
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

    void allocate() {
        mapped.reset();
        pageable.clear();
        host_block = nullptr;
        mapped_dev_block = nullptr;
        is_mapped = false;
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
        perf::state().note("mapped_io_fallback",
                           "qwen35: StepIn/StepOut fell back to pageable host memory");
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

struct FullAttnWeights {
    weights::Dense qkv{};
    weights::Dense q{};
    weights::Dense k{};
    weights::Dense v{};
    weights::Dense o{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;

    bool has_fused_qkv() const noexcept { return qkv.data != nullptr; }
};

struct MoeWeights {
    const __nv_bfloat16* router_w = nullptr;
    weights::Expert experts{};
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Dense shared_gate_inp{};
    kernels::moe::cache::Table cache{};
    cuda::Arena cache_meta;
};

struct LayerWeights {
    int idx = 0;
    bool full_attn = false;
    const float* input_norm = nullptr;
    const float* post_norm = nullptr;
    GdnWeights gdn{};
    FullAttnWeights attn{};
    MoeWeights moe{};
};

struct Weights {
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    std::vector<std::byte> embed_host_fallback;
    bool embed_on_host = false;
    std::vector<cuda::PinnedHost> moe_pinned;
    std::vector<MoeCachePlane> moe_cache_planes;
    int moe_cache_max_slots = 0;
    int moe_cache_floor_slots = 0;
    int moe_cache_live_slots = 0;
    int moe_host_layers = 0;
    std::size_t moe_host_bytes = 0;
    weights::Dense embed{};
    const float* final_norm = nullptr;
    weights::Dense lm_head{};
    std::vector<LayerWeights> layers;
    weights::Policy resolved_policy{};
    bool has_mtp_tensors = false;
    uint64_t hash = 0;

    bool set_moe_cache_slots(int target_slots, Stream stream,
                             cuda::VmmReservoir* reservoir = nullptr);
};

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
        .gate_act = kernels::gdn::GateAct::silu,
    };
    const std::size_t slots_u = static_cast<std::size_t>(active_slots > 1 ? active_slots : 1);
    const std::size_t per_slot_bytes =
        num_gdn_layers * (shape.recurrent_state_elems() + shape.conv_state_elems()) * sizeof(float);
    shape.persist_state_l2 = l2_persist_enabled && l2_bytes > 0 &&
                             slots_u * per_slot_bytes * 10u <= l2_bytes * 9u;
    return shape;
}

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
        if ((row_off % 16) != 0 || (row_cnt % 16) != 0) return std::nullopt;
        const std::size_t tile_b = kernels::dense::s8tc_tile_bytes(w.format);
        if (tile_b == 0 || (w.cols % 32) != 0) return std::nullopt;
        const std::size_t row_tile_bytes = static_cast<std::size_t>(w.cols / 32) * tile_b;
        out.data = base + static_cast<std::size_t>(row_off / 16) * row_tile_bytes;
        return out;
    }
    if (w.format == weights::DenseFormat::bf16) {
        out.data = base + static_cast<std::size_t>(row_off) * w.cols * sizeof(uint16_t);
        return out;
    }
    if (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8) {
        if (w.zeros != nullptr || w.group_elems != 0) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * w.cols;
        if (w.scales != nullptr) {
            out.scales = static_cast<const float*>(w.scales) + row_off;
        }
        return out;
    }
    if (w.format == weights::DenseFormat::mxfp8) {
        if ((w.cols % 32) != 0 || w.swizzled_scales != nullptr) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * w.cols;
        if (w.scales != nullptr) {
            out.scales = static_cast<const uint8_t*>(w.scales) +
                         static_cast<std::size_t>(row_off) * (w.cols / 32);
        }
        return out;
    }
    if (w.format == weights::DenseFormat::q8_0 && w.scales != nullptr) {
        if ((w.cols % 32) != 0) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * w.cols;
        out.scales = static_cast<const uint16_t*>(w.scales) +
                     static_cast<std::size_t>(row_off) * (w.cols / 32);
        return out;
    }
    return std::nullopt;
}

inline int effective_full_interval(const ModelConfig& m) noexcept {
    return m.full_attn_interval > 0 ? m.full_attn_interval : k_full_interval;
}

struct State {
    kv::Format kv_fmt = kv::Format::int8;
    int max_ctx = 0;
    int num_full = 0;
    int num_gdn = 0;
    bool kv_vmm = false;
    bool kv_paged = false;
    bool batch_pool_initialized = false;

    int max_slots = 1;
    int checkpoint_slots = 0;
    int total_slots = 1;
    int max_kv_pages = 0;
    int mapped_kv_pages = 0;
    int max_pages_per_slot = 0;
    int fitted_spec_verify_rows = 0;
    int batch_logits_rows = 0;

    int64_t k_page_stride_bytes = 0;
    int64_t v_page_stride_bytes = 0;
    int64_t aux_page_stride_bytes = 0;
    int64_t sink_slot_stride_bytes = 0;
    int64_t win_slot_stride_bytes = 0;
    int64_t gdn_conv_slot_stride_elems = 0;
    int64_t gdn_rec_layer_stride_elems = 0;
    int64_t gdn_rec_slot_stride_elems = 0;

    std::vector<cuda::Heap> k_heaps;
    std::vector<cuda::Heap> v_heaps;
    std::vector<cuda::Heap> aux_heaps;
    std::vector<void*> k_cache;
    std::vector<void*> v_cache;
    std::vector<void*> aux_cache;
    cuda::Arena kv_arena;

    cuda::Arena seal_arena;
    std::vector<void*> k_sink;
    std::vector<void*> v_sink;
    std::vector<void*> k_win;
    std::vector<void*> v_win;
    cuda::Arena seal_stash_arena;
    std::vector<void*> seal_kv_stash;

    cuda::Arena gdn_arena;
    std::array<std::vector<float*>, 2> gdn_conv;
    float* gdn_rec_base = nullptr;
    std::vector<float*> gdn_rec;

    cuda::Arena gdn_stash_arena;
    int gdn_stash_max_rows = 0;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_qkv_conv_stash;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_conv_in_stash;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_a_stash;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_b_stash;
    std::array<kernels::gdn::CommitLayerDesc*, 2> dev_gdn_commit_descs{nullptr, nullptr};
    PendingGdnState pending_gdn{};

    cuda::Arena fixed_arena;
    StepInDev* dev_step_in = nullptr;
    StepOutDev* dev_step_out = nullptr;
    float* dev_logits = nullptr;
    float* dev_batch_logits = nullptr;
    __nv_bfloat16* dev_final_h = nullptr;
    __nv_bfloat16* dev_embed_stage = nullptr;
    int32_t* dev_block_tables = nullptr;
    kernels::SlotInput* dev_batch_slots = nullptr;
    kernels::TreeSpec* dev_batch_trees = nullptr;
    kernels::TreeSpec* dev_tree_spec = nullptr;
    kernels::TreeCommit* dev_flush_tree_commit = nullptr;
    kernels::SlotInput* dev_flush_gdn_slots = nullptr;
    int32_t* dev_flush_gdn_accepted = nullptr;
    kernels::SlotTreeCommit* dev_flush_gdn_commits = nullptr;
    int32_t* dev_gdn_head_counters = nullptr;
    void* router_scratch = nullptr;
    std::size_t router_scratch_bytes = 0;
    uint32_t* router_counters = nullptr;
    std::size_t router_counter_bytes = 0;
    void* moe_scratch = nullptr;
    std::size_t moe_scratch_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    int32_t* dev_topk_ids = nullptr;
    float* dev_topk_vals = nullptr;
    cuda::Arena taps_arena;
    uint16_t* dev_taps = nullptr;
    int taps_capacity_rows = 0;
    int taps_capacity_slots = 0;
    cuda::Arena mrope_arena;

    cuda::Arena cvec_arena;
    std::vector<const float*> cvec_dirs;
    bool has_cvec_steer = false;

    StepIoBuffer step_io{};
    cuda::PinnedHost prefill_tok_pinned;
    int32_t* host_prefill_tokens = nullptr;
    int prefill_tok_cap = 0;
    cuda::PinnedHost prefill_embed_pinned;
    std::size_t prefill_embed_cap_bytes = 0;
    cuda::PinnedHost spec_io_pinned;
    int32_t* host_draft_count = nullptr;
    int32_t* host_draft_tokens = nullptr;
    kernels::TreeSpec* host_batch_trees = nullptr;
    kernels::SlotInput* host_flush_gdn_slots = nullptr;
    int32_t* host_flush_gdn_accepted = nullptr;
    kernels::SlotTreeCommit* host_flush_gdn_commits = nullptr;
    kernels::TreeCommit* host_flush_tree_commit = nullptr;
    draft::TreeDraftMeta* host_tree_meta = nullptr;
    int32_t* host_page_updates = nullptr;
    std::vector<uint32_t> host_spec_bitmask;
    std::vector<std::vector<int32_t>> host_block_tables;
    int64_t rope_pos_delta = 0;
    int32_t solo_linear_token = 0;
    int32_t solo_linear_accepted = 0;
    SlotError solo_linear_error = SlotError::none;

    cuda::Arena decode_scratch;
    cuda::Arena prefill_scratch;
    std::size_t prefill_scratch_cap_bytes = 0;

    model::PrunedHead pruned_unembed{};
    models::Sampler sampler;

    cuda::OwnedStream aux_stream;
    cuda::Event fork_event;
    cuda::Event join_event;
    cuda::OwnedStream draft_bg_stream;
    cuda::Event draft_fork_event;
    cuda::Event draft_join_event;
    cuda::Event ev_in_consumed;
    cuda::Event ev_flush_gdn_h2d_done;
    bool step_in_in_flight = false;
    bool flush_gdn_h2d_in_flight = false;

    cuda::DmaBatch dma_batch;
    cuda::VmmReservoir vmm_reservoir;
    cuda::L2PersistPartition l2_persist_partition;
    cuda::L2WindowSpec l2_persist_spec{};
    std::size_t l2_persist_window_bytes = 0;
    bool l2_window_suspended = false;
};

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

class Qwen35Runtime final : public ModelRuntime {
  public:
    Qwen35Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Qwen35Runtime() noexcept override;

    Qwen35Runtime(const Qwen35Runtime&) = delete;
    Qwen35Runtime& operator=(const Qwen35Runtime&) = delete;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "qwen35"; }
    std::string_view default_model_id() const noexcept override { return "qwen3.6-35b-a3b"; }
    draft::Kind default_drafter_kind() const noexcept override {
        return has_native_mtp() ? draft::Kind::hybrid : draft::Kind::none;
    }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int logits_row_stride() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return state_->kv_fmt; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override {
        return total_kv_bytes(state_->kv_fmt, ctx_tokens, model_);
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
    std::unique_ptr<draft::Drafter> make_native_drafter(draft::Kind kind,
                                                        const draft::Settings& settings,
                                                        int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    BatchSpec batch_spec() const noexcept override;
    std::size_t finalize_reserve_bytes() const noexcept override;
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages) override;
    int shrink_kv_pages(int target_pages) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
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
                           void* dst_dev, std::size_t dst_cap_bytes, std::size_t byte_offset = 0,
                           Stream aux_stream = nullptr) override;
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
                              CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                              const SpecRoundHook* hook = nullptr) override;
    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;
    bool sleep_to_ram(std::size_t ram_floor_bytes) override;
    bool wake_from_ram() override;
    void clear_caches() override;
    KvMemoryStats kv_memory_stats() const noexcept override;

    const Weights& weights() const noexcept { return *weights_; }
    const RuntimeConfig& runtime_config() const noexcept { return cfg_; }
    const State& runtime_state() const noexcept { return *state_; }
    const __nv_bfloat16* final_hidden_dev() const noexcept { return state_->dev_final_h; }

    void run_dense_proj(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const weights::Dense& w,
                        nn::Tensor<__nv_bfloat16> out, bool x_q8_ready = false,
                        int q8_slot = 0) const;
    void run_moe_block(nn::Ctx& c, const MoeWeights& mw, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> h, const float* next_norm_w,
                       nn::Tensor<__nv_bfloat16> next_norm_out, bool is_prefill,
                       const int32_t* active_rows_dev, bool want_next_q8, bool& next_q8_ready,
                       const float* cvec_dir = nullptr) const;

  private:
    std::size_t kv_page_bytes_total() const noexcept;
    std::size_t measure_slot_state_bytes() const noexcept;
    std::size_t measure_spec_verify_row_bytes() const noexcept;
    int prefill_chunk_cap() const noexcept;
    bool can_overlap_draft_ctx_proj(int rows) const noexcept;
    uint8_t current_step_flags(bool paged, bool has_mods = false, bool has_mask = false,
                               bool draft_ctx_proj = false) const noexcept;
    void clear_all_graphs() noexcept;
    void set_l2_window_suspended(bool suspend) noexcept;
    void allocate_gdn_stash(int max_rows);
    void upload_gdn_commit_descs(Stream stream);
    void ensure_decode_scratch();
    void ensure_prefill_scratch(int chunk_tokens, int max_kv_len);
    void ensure_taps_capacity(int rows, int slots);
    void ensure_cvec_uploaded();
    void ensure_pool_initialized();
    void wait_step_in_consumed();
    void stage_embed_if_host(std::span<const int32_t> tokens, Stream stream);
    void flush_pending_gdn_if_needed(Stream stream);
    void seal_step_all_layers(int m, const int32_t* block_table, Stream stream) const;
    void stage_step_in(const StepInDev& in, Stream stream);
    model::GraphCaptureResult run_step_graph(const StepGraphKey& key, bool allow_graph,
                                             const BatchStepSlots* bs,
                                             const BatchRequest* sample_req);
    void run_linear_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_idx,
                          nn::Tensor<const __nv_bfloat16> x_norm, nn::Tensor<__nv_bfloat16> h,
                          nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                          const BatchStepSlots* bs, bool is_solo_deferred,
                          const kernels::TreeSpec* solo_tree_spec, bool x_q8_ready,
                          bool& post_q8_ready,
                          std::span<const PrefillSlotSlice> pf_slices = {}) const;
    void run_full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_idx,
                             nn::Tensor<const __nv_bfloat16> x_norm, nn::Tensor<__nv_bfloat16> h,
                             nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                             int64_t pos0, const int64_t* pos_dev, int kv_len,
                             const int32_t* block_table, const BatchStepSlots* bs,
                             const kernels::TreeSpec* solo_tree_spec,
                             const int32_t* mrope_thw_dev, bool x_q8_ready, bool& post_q8_ready,
                             std::span<const PrefillSlotSlice> pf_slices = {}) const;
    void forward_step(nn::Ctx& c, const StepGraphKey& key, const BatchStepSlots* bs);
    void run_prefill_chunk(std::span<const int32_t> tokens, std::span<const PrefillSlotSlice> slices,
                           const uint16_t* vision_embeds_dev,
                           std::span<const int32_t> vision_dst_rows,
                           const int32_t* mrope_thw_dev, bool wants_logits, bool record_taps,
                           draft::Drafter* active_drafter = nullptr);

    RuntimeConfig cfg_;
    ModelConfig model_;
    edit::Plan edit_plan_;
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<qwen_vision::VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    std::vector<int> verify_widths_;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool wants_final_h_ = false;
    bool graphs_enabled_ = true;
    int last_input_pos_ = 0;
    int last_input_m_ = 1;
    std::array<int32_t, k_max_step_rows> last_input_tokens_{};
    draft::DraftPolicy solo_draft_policy_{};
    model::GraphCache<StepGraphKey, std::monostate, k_step_graph_cache_cap> step_graphs_;
};

}  // namespace seppia::models::qwen35
