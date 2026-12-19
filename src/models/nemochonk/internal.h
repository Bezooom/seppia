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
#include "models/common/spill_moe.h"
#include "models/common/registry.h"
#include "models/common/sampler.h"
#include "models/common/spec_helpers.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/vision.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::nemochonk {

class MtpDrafter;

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_kv_grow_step_tokens = 8192;
inline constexpr int k_max_step_rows = 64;
inline constexpr int k_step_graph_cache_cap = 160;
inline constexpr int k_dsa_select_subchunk = 64;

constexpr uint8_t pick_step_row_bucket(int rows) noexcept {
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

enum class StepHeadKind : uint8_t {
    pruned_argmax = 0,
    pruned_topk = 1,
    dense_logits = 2,
    prefill_last = 3,
    none = 4,
};

enum class StepKind : uint8_t {
    linear_decode = 0,
    wide_verify = 1,
    batch_decode = 2,
    mtp_propose = 3,
};

enum StepFlags : uint16_t {
    k_step_paged_kv = 1u << 0,
    k_step_sparse_dsa = 1u << 1,
    k_step_mtp_sparse = 1u << 2,
    k_step_has_edit = 1u << 3,
    k_step_has_modifiers = 1u << 4,
    k_step_has_bitmask = 1u << 5,
    k_step_defer_gdp = 1u << 6,
    k_step_mtp_q4_head = 1u << 7,
    k_step_mtp_early_stop = 1u << 8,
};

constexpr uint8_t pick_dsa_horizon_bucket(int needed_tokens, int max_ctx) noexcept {
    const int capped = needed_tokens < max_ctx ? needed_tokens : max_ctx;
    int lim = 4096;
    uint8_t b = 0;
    while (lim < capped && b < 10) {
        lim <<= 1;
        ++b;
    }
    return b;
}

constexpr int dsa_horizon_from_bucket(uint8_t bucket, int max_ctx) noexcept {
    const int lim = 4096 << (bucket < 10 ? bucket : 10);
    return lim < max_ctx ? lim : max_ctx;
}

struct StepGraphKey {
    uint8_t bucket_rows = 0;
    uint8_t bucket_slots = 0;
    StepHeadKind head_kind = StepHeadKind::dense_logits;
    StepKind step_kind = StepKind::linear_decode;
    uint16_t flags = 0;
    uint8_t mtp_steps = 0;
    uint8_t dsa_horizon_bucket = 0;

    constexpr bool operator==(const StepGraphKey&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<StepGraphKey>);
static_assert(!std::is_polymorphic_v<StepGraphKey>);

struct StepInDev {
    int32_t tokens[k_max_step_rows]{};
    int64_t pos[2]{};
    int32_t active_rows = 1;
    int32_t active_slots = 1;
};
static_assert(std::is_trivially_copyable_v<StepInDev>);
static_assert(!std::is_polymorphic_v<StepInDev>);

struct StepOutDev {
    int32_t argmax_tokens[k_max_step_rows]{};
    int32_t mtp_draft_tokens[k_max_decode_m]{};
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
                           "nemochonk: StepIn/StepOut fell back to pageable host memory");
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

struct ProjSlice {
    int run_idx = 0;
    int row_offset_in_run = 0;
    int rows = 0;
    int global_row_offset = 0;
};

struct StackedProjGroup {
    std::vector<weights::Dense> runs;
    std::vector<int> run_global_row_offset;
    std::vector<ProjSlice> slices;
    int total_rows = 0;

    bool empty() const noexcept { return runs.empty(); }

    bool any_run_uses_q8(int rows) const noexcept;
    bool any_run_needs_sum(int rows) const noexcept;

    void forward(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const gpu::Facts& facts,
                 const gpu::Paths& paths, std::span<__nv_bfloat16*> out_slices,
                 int contiguous_prefix_slices = 0,
                 const kernels::dense::Q8Scratch* q8_in = nullptr) const;
};

struct WideResWeights {
    const float* read = nullptr;
    const float* write = nullptr;
    const float* mix = nullptr;
};

struct GdpWeights {
    StackedProjGroup in_proj;
    weights::Dense wo{};
    const float* conv_w = nullptr;
    const float* neg_exp_a = nullptr;
    const float* dt_bias = nullptr;
    const float* o_norm = nullptr;
    bool v_needs_runtime_reorder = false;
};

struct DsaWeights {
    StackedProjGroup in_proj;
    weights::Dense wo{};
    weights::Dense idx_wq_b{};
    const float* idx_q_norm_w = nullptr;
    const float* idx_q_norm_b = nullptr;
    const float* idx_k_norm_w = nullptr;
    const float* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    weights::Dense w1{};
    weights::Dense w2{};
};

struct LatentMoeWeights {
    const __nv_bfloat16* router_w = nullptr;
    const float* router_bias = nullptr;
    weights::Dense latent_down{};
    weights::Dense latent_up{};
    const float* routed_norm = nullptr;
    weights::Expert experts{};
    kernels::moe::cache::Table cache{};
    int spill_index = -1;
    weights::Dense shared_w1{};
    weights::Dense shared_w2{};
};

struct LayerWeights {
    int block_idx = 0;
    MixerKind mixer = MixerKind::gdp;
    FfnKind ffn = FfnKind::none;
    int gdp_index = -1;
    int dsa_index = -1;
    int moe_index = -1;

    WideResWeights hc_attn{};
    WideResWeights hc_ffn{};
    const float* hc_moe_read = nullptr;

    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_pre_exp_norm = nullptr;

    GdpWeights gdp{};
    DsaWeights dsa{};
    DenseFfnWeights dense_ffn{};
    LatentMoeWeights moe{};
};

struct MoeCachePlane {
    cuda::Heap heap;
    std::size_t stride_bytes = 0;
    std::size_t chunk_bytes = 0;
    int fetch_scratch_slots = 0;
    int max_slots = 0;
};

struct Weights {
    ArchConfig arch{};
    cuda::Heap heap;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    EmbedResidency embed_residency = EmbedResidency::vram;
    std::vector<cuda::PinnedHost> moe_pinned;
    std::vector<MoeCachePlane> moe_cache_planes;
    std::unique_ptr<SpillMoe> spill_moe;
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
    weights::Dense lm_head{};
    const float* output_norm = nullptr;
    const float* hc_head_read = nullptr;
    std::vector<LayerWeights> layers;

    bool has_embedded_mtp = false;
    bool qat_mxfp8_active = false;
    weights::Policy resolved_policy{};
    uint64_t hash = 0;
};

struct PendingGdpState {
    bool solo_active = false;
    bool batch_active = false;
    kernels::TreeCommit solo_commit{};
    int batch_bucket_slots = 0;
    std::array<kernels::SlotInput, k_max_active_slots> batch_slots{};
    std::array<int32_t, k_max_active_slots> batch_accepted{};
    std::array<kernels::SlotTreeCommit, k_max_active_slots> batch_commits{};
};

struct PrefetchJoinGuard {
    Stream main_stream = nullptr;
    cudaEvent_t done_event = nullptr;
    bool armed = false;

    void join() noexcept {
        if (!armed) return;
        armed = false;
        if (main_stream != nullptr && done_event != nullptr) {
            const cudaError_t err =
                cudaStreamWaitEvent(static_cast<cudaStream_t>(main_stream), done_event, 0);
            if (err != cudaSuccess) (void)cudaGetLastError();
        }
    }

    ~PrefetchJoinGuard() noexcept { join(); }

    PrefetchJoinGuard() = default;
    PrefetchJoinGuard(Stream s, cudaEvent_t ev) noexcept
        : main_stream(s), done_event(ev), armed(s != nullptr && ev != nullptr) {}
    PrefetchJoinGuard(const PrefetchJoinGuard&) = delete;
    PrefetchJoinGuard& operator=(const PrefetchJoinGuard&) = delete;
};

struct State {
    kv::Format kv_fmt = kv::Format::fp8;
    int max_ctx = 0;
    int mapped_ctx = 0;
    int init_mapped_ctx = 0;
    int num_dsa = 0;
    int num_gdp = 0;
    bool kv_grow_active = false;

    cuda::Arena kv_fixed_arena;
    cuda::VmmReservoir kv_reservoir;
    cuda::DmaBatch park_dma;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_k_heaps;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_v_heaps;
    std::array<cuda::Heap, kv::k_max_full_visits> kv_aux_heaps;
    std::array<cuda::Heap, kv::k_max_full_visits> idx_pool_heaps;
    void* kv_k[kv::k_max_full_visits]{};
    void* kv_v[kv::k_max_full_visits]{};
    void* kv_aux[kv::k_max_full_visits]{};
    void* kv_k_sink[kv::k_max_full_visits]{};
    void* kv_v_sink[kv::k_max_full_visits]{};
    void* kv_k_win[kv::k_max_full_visits]{};
    void* kv_v_win[kv::k_max_full_visits]{};
    uint8_t* idx_k_pool[kv::k_max_full_visits]{};

    cuda::Arena gdp_arena;
    std::vector<float*> gdp_conv;
    std::vector<float*> gdp_rec;
    int64_t gdp_conv_slot_stride = 0;
    int64_t gdp_rec_slot_stride = 0;
    cuda::L2PersistPartition l2_persist;
    void* gdp_rec_slot0_base = nullptr;
    std::size_t gdp_rec_slot0_bytes = 0;

    cuda::Arena gdp_stash_arena;
    int gdp_stash_max_rows = 0;
    std::vector<__nv_bfloat16*> gdp_conv_in_stash;
    std::vector<__nv_bfloat16*> gdp_a_stash;
    std::vector<__nv_bfloat16*> gdp_b_stash;
    kernels_nc::GdpCommitLayerDesc* dev_gdp_commit_descs = nullptr;
    kernels::TreeCommit* dev_flush_tree_commit = nullptr;
    kernels::SlotInput* dev_flush_slots = nullptr;
    int32_t* dev_flush_accepted = nullptr;
    kernels::SlotTreeCommit* dev_flush_commits = nullptr;
    PendingGdpState pending_gdp{};

    cuda::OwnedStream prefetch_stream_;
    cuda::Event ev_pre_moe_ready_;
    cuda::Event ev_prefetch_done_;

    int max_slots = 1;
    int max_kv_pages = 0;
    int mapped_kv_pages = 0;
    int max_pages_per_slot = 0;
    int checkpoint_slots = 0;
    bool batch_pool_initialized = false;
    int64_t kv_k_page_stride = 0;
    int64_t kv_v_page_stride = 0;
    int64_t kv_aux_page_stride = 0;
    int64_t sink_slot_stride = 0;
    int64_t win_slot_stride = 0;

    cuda::Arena slot_meta_arena;
    int32_t* dev_block_tables = nullptr;
    int32_t* dev_batch_tokens = nullptr;
    kernels::SlotInput* dev_batch_slots = nullptr;
    float* dev_batch_logits = nullptr;
    int batch_logits_rows = 0;
    std::vector<std::vector<int32_t>> host_slot_pages;
    std::vector<int> host_slot_pos{1, 0};
    models::Sampler batch_sampler;

    cuda::Arena fixed_io_arena;
    StepInDev* step_in_dev = nullptr;
    StepIoBuffer step_io;
    __nv_bfloat16* dev_embed_stage = nullptr;
    __nv_bfloat16* dev_y_final = nullptr;
    __nv_bfloat16* prev_chunk_last_h = nullptr;
    std::vector<int> prev_chunk_last_pos{1, -1};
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
    void* moe_scratch = nullptr;
    std::size_t moe_scratch_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    void* router_scratch = nullptr;
    std::size_t router_scratch_bytes = 0;
    uint32_t* router_counters = nullptr;
    std::size_t router_counter_bytes = 0;

    cuda::Arena decode_scratch;
    cuda::Arena prefill_scratch;
    cuda::Arena prefill_io_arena;
    cuda::Arena prefill_pass_arena;
    int32_t* prefill_tok_dev = nullptr;
    __nv_bfloat16* prefill_emb_dev = nullptr;
    __nv_bfloat16* prefill_y_dev = nullptr;
    __nv_bfloat16* vision_break_emb_dev = nullptr;
    __nv_bfloat16* vision_end_emb_dev = nullptr;
    int32_t* vision_special_tok_dev = nullptr;
    int prefill_chunk_cap = 0;

    cuda::PinnedHost io_pinned;
    int32_t* host_out_token_pinned = nullptr;
    int32_t* host_batch_tokens_pinned = nullptr;
    int32_t* host_special_ids_pinned = nullptr;
    kernels::head::AcceptResult* host_accept_pinned = nullptr;
    uint32_t* host_bitmask_pinned = nullptr;

    model::PrunedHead pruned_unembed;

    SpillMoe::PrefillGuard* active_spill_prefill = nullptr;
    int pending_spill_settle_rows = 0;

    int cur_pos = 0;
    std::array<int32_t, k_max_step_rows> last_set_tokens{};
};

using LayerDumpCallback =
    std::function<void(int block_idx, std::string_view tag, const void* dev_ptr, std::size_t bytes,
                       bool is_f32)>;

class NemochonkRuntime final : public ModelRuntime {
  public:
    NemochonkRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~NemochonkRuntime() noexcept override;

    const ModelConfig& config() const noexcept override { return model_; }
    const ArchConfig& arch() const noexcept { return weights_->arch; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "nemochonk"; }
    std::string_view default_model_id() const noexcept override {
        return model_.hidden >= 5000 ? "nemochonk-flash-422b-a24b" : "nemochonk-nano-95b-a7b";
    }
    draft::Kind default_drafter_kind() const noexcept override {
        return has_native_mtp() ? draft::Kind::mtp : draft::Kind::none;
    }
    draft::Kind drafter_kind_for_path(const std::filesystem::path& path) const override;
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return state_->kv_fmt; }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override;
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    image::GridSpec vision_grid() const noexcept override {
        return vision_grid_spec(weights_->arch.vision);
    }
    bool supports_sliced_vision() const noexcept override { return true; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override { return weights_->has_embedded_mtp; }
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(draft::Kind kind,
                                                        const draft::Settings& settings,
                                                        int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    std::size_t finalize_reserve_bytes() const noexcept override;

    BatchSpec batch_spec() const noexcept override;
    void init_batch_pool(const PoolConfig& cfg) override;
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
    SpillStats spill_stats() const noexcept override;

    void set_layer_dump_callback(LayerDumpCallback cb) { layer_dump_cb_ = std::move(cb); }

    Weights& weights_mut() noexcept { return *weights_; }
    const Weights& weights() const noexcept { return *weights_; }
    State& state_mut() noexcept { return *state_; }
    const State& state() const noexcept { return *state_; }
    const RuntimeConfig& runtime_cfg() const noexcept { return cfg_; }
    bool graphs_enabled() const noexcept { return graphs_enabled_; }

    void flush_pending_gdp_if_needed(Stream s);
    void invalidate_step_graphs() noexcept { step_graphs_.clear(); }

    void emit_step_body(nn::Ctx& c, const StepGraphKey& key, int rows, int pos0,
                        const int64_t* pos_dev, const int32_t* tok_dev,
                        const __nv_bfloat16* embed_override, const kernels::SlotInput* slots_dev,
                        int bucket_slots, bool is_prefill, bool defer_gdp,
                        const int32_t* block_table, int max_pages, float* logits_out,
                        __nv_bfloat16* y_final_out, int slot_id = 0);

    void run_or_replay_step(const StepGraphKey& key, const std::function<void(nn::Ctx&)>& emit);

    void stage_step_in(Stream s);

    void run_latent_moe_exec(nn::Ctx& c, const LatentMoeWeights& moe_w,
                             nn::Tensor<const __nv_bfloat16> x_shared,
                             nn::Tensor<const __nv_bfloat16> x_routed,
                             nn::Tensor<__nv_bfloat16> shared_out,
                             nn::Tensor<__nv_bfloat16> routed_out, int rows, bool is_prefill,
                             const int32_t* pre_idx_remapped = nullptr,
                             const float* pre_wts = nullptr,
                             PrefetchJoinGuard* prefetch_guard = nullptr,
                             const kernels::dense::Q8Scratch* x_shared_q8 = nullptr,
                             const int32_t* pre_idx_raw = nullptr,
                             const __nv_bfloat16* pre_x_lat = nullptr,
                             const void* next_dense_weight = nullptr,
                             std::size_t next_dense_bytes = 0);

  private:
    void allocate_state_core(int max_ctx_tokens, int max_slots, int reserved_kv_pages,
                             int initial_kv_pages, int checkpoint_slots,
                             int max_verify_rows = 0);
    void ensure_mapped_ctx(int needed_tokens, Stream s);
    std::size_t measure_prefill_scratch_bytes(int target) const;
    void ensure_prefill_scratch(int chunk_tokens);
    void measure_and_alloc_decode_scratch();
    void embed_tokens_to_bf16(nn::Ctx& c, const int32_t* tok_dev,
                              std::span<const int32_t> host_tokens, int rows,
                              nn::Tensor<__nv_bfloat16> out);
    void emit_transformer_block(nn::Ctx& c, int block_idx, nn::Tensor<float> streams,
                                nn::Tensor<__nv_bfloat16> x_mixer,
                                nn::Tensor<__nv_bfloat16> mixer_out,
                                nn::Tensor<__nv_bfloat16> x_ffn,
                                nn::Tensor<__nv_bfloat16> x_moe_pre,
                                nn::Tensor<__nv_bfloat16> ffn_out,
                                nn::Tensor<__nv_bfloat16> moe_routed_out, int rows, int pos0,
                                const int64_t* pos_dev, bool is_prefill, bool defer_gdp,
                                bool sparse_dsa, const int32_t* block_table, int max_pages,
                                const kernels::SlotInput* slots_dev, int bucket_slots, int slot_id,
                                bool pre_loaded_x = false,
                                const kernels::dense::Q8Scratch* x_q8_buf = nullptr,
                                const LayerWeights* next_lw = nullptr,
                                nn::Tensor<__nv_bfloat16> final_y_out = {});
    void run_gdp_block(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> out, int rows, bool is_prefill, bool defer_gdp,
                       const kernels::SlotInput* slots_dev, int bucket_slots, int slot_id,
                       const kernels::dense::Q8Scratch* x_q8 = nullptr);
    void run_dsa_block(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                       nn::Tensor<__nv_bfloat16> out, int rows, int pos0, const int64_t* pos_dev,
                       bool is_prefill, bool sparse_dsa, const int32_t* block_table, int max_pages,
                       const kernels::SlotInput* slots_dev, int bucket_slots, int slot_id,
                       const kernels::dense::Q8Scratch* x_q8 = nullptr);
    void maybe_dump(int block_idx, std::string_view tag, const void* dev_ptr, std::size_t bytes,
                    bool is_f32, Stream s) const;

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    edit::Plan edit_plan_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    MtpDrafter* mtp_drafter_ = nullptr;
    bool graphs_enabled_ = true;
    std::array<int, 8> verify_widths_{1, 2, 3, 4, 5, 6, 7, 8};
    model::GraphCache<StepGraphKey, std::monostate, k_step_graph_cache_cap> step_graphs_;
    uint64_t step_graph_captures_ = 0;
    LayerDumpCallback layer_dump_cb_;
};

}  // namespace seppia::models::nemochonk
