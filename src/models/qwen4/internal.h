#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/graph.h"
#include "models/common/pruned_head.h"
#include "models/common/model.h"
#include "models/common/spec_helpers.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/kernels.h"
#include "models/qwen4/vision.h"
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
#include <condition_variable>
#include <exception>
#include <cstddef>
#include <initializer_list>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <variant>
#include <vector>

namespace seppia::models::qwen4 {

inline constexpr int k_kv_grow_init_tokens = 16384;
inline constexpr int k_kv_grow_step_tokens = 8192;
inline constexpr std::array<int, 4> k_wide_buckets = {16, 32, 64, 128};

constexpr int wide_bucket_index(int n) noexcept {
    for (std::size_t i = 0; i < k_wide_buckets.size(); ++i) {
        if (k_wide_buckets[i] == n) return static_cast<int>(i);
    }
    return -1;
}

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
    if (w.format == weights::DenseFormat::q8_0 && w.scales != nullptr && (w.cols % 32) == 0) {
        if (w.zeros != nullptr) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.cols);
        out.scales = static_cast<const uint16_t*>(w.scales) +
                     static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.cols / 32);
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

    bool set_moe_cache_slots(int target_slots, Stream stream);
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

enum class HeadMode : uint8_t {
    full_logits = 0,
    pruned_argmax = 1,
    pruned_topk = 2,
};

struct GraphKey {
    int m = 1;
    bool snapshots = false;
    bool sparse_qsa = false;
    HeadMode head_mode = HeadMode::full_logits;
    int pruned_top_k = 0;
    bool tree_mode = false;
    bool operator==(const GraphKey&) const noexcept = default;
};

struct WideGraphKey {
    int n = 16;
    bool sparse_qsa = false;
    bool record_taps = false;
    HeadMode head_mode = HeadMode::full_logits;
    bool operator==(const WideGraphKey&) const noexcept = default;
};

struct WideGraphPayload {
    __nv_bfloat16* final_h = nullptr;
};

struct WideCommitGraphKey {
    int n = 16;
    bool operator==(const WideCommitGraphKey&) const noexcept = default;
};

struct WideCommitArgs {
    int64_t pos0 = 0;
    int32_t keep_tokens = 0;
    int32_t pad = 0;
};
static_assert(sizeof(WideCommitArgs) == 16);
static_assert(std::is_trivially_copyable_v<WideCommitArgs>);
static_assert(!std::is_polymorphic_v<WideCommitArgs>);

struct State {
    kv::Format kv_fmt = kv::Format::fp8;
    int max_ctx = 0;
    int mapped_ctx = 0;
    int init_mapped_ctx = 0;
    int max_qsa_blocks = 0;
    int num_full = 0;
    int num_gdn = 0;
    bool has_ple = false;
    bool kv_grow_active = false;

    cuda::Arena kv_fixed_arena;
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
    std::vector<float*> gdn_conv;
    std::vector<float*> gdn_rec;

    cuda::Arena ple_state_arena;
    float* ple_conv = nullptr;

    cuda::Arena spec_stash_arena;
    std::vector<__nv_bfloat16*> gdn_qkv_stash;
    std::vector<__nv_bfloat16*> gdn_conv_in_stash;
    std::vector<__nv_bfloat16*> gdn_ba_stash;
    __nv_bfloat16* ple_conv_in_stash = nullptr;
    kernels::gdn::CommitLayerDesc* dev_gdn_commit_descs = nullptr;
    std::array<kernels::gdn::CommitLayerDesc*, k_wide_buckets.size()> dev_wide_commit_descs{};
    WideCommitArgs* dev_wide_commit_args = nullptr;
    kernels::TreeSpec* dev_tree_spec = nullptr;
    kernels::TreeCommit* dev_tree_commit = nullptr;
    std::array<__nv_bfloat16*, kv::k_max_full_visits> qsa_k_idx_stash{};
    uint16_t** dev_qsa_k_idx_ptrs = nullptr;
    int32_t* dev_emitted = nullptr;
    bool spec_deferred_ready = false;

    cuda::Arena checkpoint_arena;
    void* ckpt_gdn = nullptr;
    void* ckpt_ple = nullptr;
    void* ckpt_qsa_tail = nullptr;
    float* ckpt_logits = nullptr;
    void* ckpt_kv_k_win[kv::k_max_full_visits]{};
    void* ckpt_kv_v_win[kv::k_max_full_visits]{};
    std::size_t ckpt_kv_win_bytes = 0;
    std::size_t ckpt_bytes = 0;

    cuda::Arena fixed_io_arena;
    int32_t* dev_tokens = nullptr;
    int64_t* dev_pos = nullptr;
    int32_t* dev_ple_prev = nullptr;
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
    int32_t* host_tokens_pinned = nullptr;
    int64_t* host_pos_pinned = nullptr;
    int32_t* host_ple_prev_ring = nullptr;
    int ple_prev_ring_slot = 0;
    int32_t* host_out_token_pinned = nullptr;
    kernels::head::AcceptResult* host_accept_pinned = nullptr;
    int32_t* host_draft_count_pinned = nullptr;
    int32_t* host_draft_tokens_pinned = nullptr;
    int32_t* host_emitted_pinned = nullptr;
    int32_t* host_commit_count_pinned = nullptr;
    int32_t* host_wide_tokens_pinned[2] = {nullptr, nullptr};
    WideCommitArgs* host_wide_commit_args_pinned = nullptr;
    uint32_t* host_bitmask_pinned = nullptr;

    model::PrunedHead pruned_unembed;

    std::vector<int32_t> token_history;
    std::vector<int32_t> ckpt_token_history;
    int cur_pos = 0;
    int ckpt_pos = 0;
    int64_t rope_pos_delta = 0;
    int64_t ckpt_rope_pos_delta = 0;
    int last_set_m = 1;
    std::array<int32_t, k_max_decode_m> last_set_tokens{};
};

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
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return state_->kv_fmt; }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    int vision_tile_px() const noexcept override { return vk::k_tile_px; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override;
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    std::size_t finalize_reserve_bytes() const noexcept override;
    void finalize_ctx_and_graphs(int fitted_ctx_tokens) override;
    void reset_state() override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    bool supports_logprobs() const noexcept override { return true; }

    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel,
                               std::span<const int32_t> prompt_ids = {},
                               const std::function<void(std::span<const TokenLogprob>)>&
                                   on_token_logprobs = {}) override;
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel,
                              std::span<const int32_t> prompt_ids = {}) override;

    std::size_t checkpoint_bytes() const noexcept override { return state_->ckpt_bytes; }
    std::size_t full_rows_bytes(int tokens) const noexcept override;
    void save_device_checkpoint() override;
    void save_drafter_checkpoint(draft::Drafter& drafter) override;
    void sync_draft_checkpoint() override { sync_pending_draft_prompt(); }
    void restore_device_checkpoint() override;
    std::vector<int32_t> checkpoint_metadata() const override;
    bool can_adopt_device_checkpoint(std::span<const int32_t> metadata,
                                     std::span<const int32_t> tokens) const override;
    bool adopt_device_checkpoint(std::span<const int32_t> metadata,
                                 std::span<const int32_t> tokens) override;
    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const override;
    std::vector<DeviceSpan> park_write_spans(int tokens) override;
    const float* checkpoint_logits_dev() const noexcept override { return state_->ckpt_logits; }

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
        std::size_t ws_bytes = 0;
        int rows = 0;
        int m_pad = 0;
        int cols = 0;
        bool is_fp8 = false;
        bool is_q8_small = false;
        bool has_sum = false;
        bool active = false;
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
    const float* next_layer_norm_w(int layer_idx, int end_layer,
                                   bool fuse_head_norm) const noexcept;
    bool next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                int tokens) const noexcept;

    void allocate_state(int ctx_tokens);
    void allocate_scratch();
    void populate_wide_commit_descs();
    void clear_all_graphs() noexcept {
        graphs_.clear();
        wide_graphs_.clear();
        wide_commit_graphs_.clear();
    }
    bool can_use_pruned_unembed() const noexcept;
    void init_pruned_unembed();
    void ensure_kv_capacity(int needed_tokens);
    void set_kv_mapped_tokens(int target_tokens);
    void grow_kv_mapped(int target_tokens);
    void shrink_kv_mapped(int target_tokens);
    void stage_ple_sync_slot(int slot, std::span<const int32_t> tokens,
                             std::span<const int32_t> prev_tokens);
    void stage_ple_from_history(int slot, std::span<const int32_t> tokens);
    void submit_ple_prefetch(int slot, std::span<const int32_t> tokens,
                             std::span<const int32_t> prev_tokens);
    void upload_ple_prev_from_history();
    void stage_embed_if_host(std::span<const int32_t> tokens);

    nn::Tensor<__nv_bfloat16> run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                         nn::Tensor<const __nv_bfloat16> hc_state,
                                         nn::Tensor<const __nv_bfloat16> pre_normed,
                                         float* inject_out, bool xn_q8_ready, bool emit_x_q8,
                                         uint16_t* taps, int num_taps, int tap_slot,
                                         bool& x_q8_ready) const;
    struct DeferredStash {
        __nv_bfloat16* const* gdn_qkv = nullptr;
        __nv_bfloat16* const* gdn_conv_in = nullptr;
        __nv_bfloat16* const* gdn_ba = nullptr;
        int gdn_ba_split_stride = 0;
        __nv_bfloat16* ple_conv_in = nullptr;
        __nv_bfloat16* const* qsa_k_idx = nullptr;
        const kernels::TreeSpec* tree_spec = nullptr;
    };

    void run_ple_layer(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<__nv_bfloat16> hc_state,
                       int tokens, const DeferredStash* deferred,
                       const int32_t* ple_tokens_dev = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_gdn_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_idx,
                                            nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                            bool is_prefill, const DeferredStash* deferred) const;
    nn::Tensor<__nv_bfloat16> run_qsa_layer(nn::Ctx& c, const LayerWeights& lw, int full_idx,
                                            nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                            int pos0, const int64_t* pos_dev,
                                            const int32_t* mrope_thw, bool is_prefill,
                                            bool sparse_qsa,
                                            const DeferredStash* deferred = nullptr) const;
    void run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw, nn::Tensor<const __nv_bfloat16> x,
                             bool x_q8_ready, nn::Tensor<__nv_bfloat16> hc_state,
                             const float* inject_w, const float* next_norm_w,
                             nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                             bool& next_hc_q8_ready, bool is_prefill,
                             const float* cvec_dir = nullptr) const;
    void run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                   nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid, bool& hc_q8_valid,
                   const float* next_norm_w, bool want_next_hc_q8, int pos0,
                   const int64_t* pos_dev, const int32_t* mrope_thw, bool is_prefill,
                   bool sparse_qsa, const DeferredStash* deferred, uint16_t* taps_out,
                   const int32_t* ple_tokens_dev = nullptr) const;

    struct WideDeferredStash {
        void* seal_win_bak = nullptr;
        std::vector<__nv_bfloat16*> gdn_qkv;
        std::vector<__nv_bfloat16*> gdn_conv_in;
        std::vector<__nv_bfloat16*> gdn_ba;
        __nv_bfloat16* ple_conv_in = nullptr;
        std::array<__nv_bfloat16*, kv::k_max_full_visits> qsa_k_idx{};
    };

    struct WidePassOut {
        nn::Tensor<__nv_bfloat16> final_h{};
        const uint16_t* taps_ptr = nullptr;
    };

    struct WideVerifyOut {
        int accepted = 0;
        int32_t next_tok = 0;
        const uint16_t* taps_ptr = nullptr;
    };

    WideDeferredStash layout_wide_stash(nn::Ctx& c, int n) const;
    void emit_wide_greedy_head(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> final_h) const;
    void emit_decode_full(nn::Ctx& c, int m, bool deferred_commit, bool sparse_qsa = true,
                          HeadMode head_mode = HeadMode::full_logits, int pruned_top_k = 0,
                          const kernels::TreeSpec* tree_spec_dev = nullptr) const;
    const float* run_decode_impl(int m, bool allow_graph, bool deferred_commit,
                                 HeadMode head_mode = HeadMode::full_logits, int pruned_top_k = 0,
                                 const kernels::TreeSpec* tree_spec_dev = nullptr);
    WidePassOut run_wide_layers(std::span<const int32_t> tokens, int pos0, bool record_taps,
                                HeadMode head_mode);
    WideVerifyOut verify_wide_round(std::span<const int32_t> batch_tokens, int round_pos,
                                    bool need_dflash_taps, const nn::Sampler& sampler,
                                    kernels::head::SamplerRng& rng,
                                    const kernels::head::Workspace& hws,
                                    const LogitModifier& modifier, TokenConstraint* constraint,
                                    draft::Drafter& drafter);
    void commit_qsa_deferred(int keep_tokens, int round_pos, bool compact_tree, Stream s);
    void commit_decode_deferred(int linear_count, const kernels::TreeCommit* commit_dev = nullptr,
                                Stream commit_stream = nullptr, int round_pos = -1);
    void commit_decode_tree(int keep_tokens, int round_pos, bool need_dflash_taps,
                            Stream commit_stream = nullptr, bool taps_already_compacted = false);
    void commit_wide_deferred(int total_tokens, int keep_tokens, int round_pos);
    void seal_step_all_layers(int m, cudaStream_t stream) const;
    void sync_pending_draft_prompt() noexcept;

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    edit::Plan edit_plan_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    const kernels::TreeSpec* bound_tree_spec_dev_ = nullptr;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool wants_raw_hc_ = false;
    model::GraphCache<GraphKey, std::monostate, 64> graphs_;
    model::GraphCache<WideGraphKey, WideGraphPayload, 32> wide_graphs_;
    model::GraphCache<WideCommitGraphKey, std::monostate, 16> wide_commit_graphs_;
    std::vector<int> verify_widths_;
    bool graphs_enabled_ = true;
};

}  // namespace seppia::models::qwen4
