#pragma once

#include "core/dma_batch.h"
#include "core/graph.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/attn.h"
#include "kernels/blas/blas.h"
#include "kernels/control/control.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/moe.h"
#include "models/common/graph.h"
#include "models/common/model.h"
#include "models/common/pruned_head.h"
#include "models/common/spec_helpers.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/dspark.h"
#include "models/inkling2/state.h"
#include "models/inkling2/vision.h"
#include "models/inkling2/load.h"
#include "nn/ctx.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::inkling2 {

struct ChunkImageSpan {
    const PromptImage* img = nullptr;
    int local_row = 0;
    int token_count = 0;
};

struct DensePart {
    int begin;
    int end;
    int input;
};

struct TreeSpecRuntime {
    cuda::Graph verify_graph;
    cuda::Graph accept_graph;
    cuda::MappedHost record_host;
    cuda::DeviceBuffer dev_buf;
    bool verify_ready = false;
    bool accept_ready = false;
    const void* bound_prop = nullptr;

    int32_t* branch_dev() const noexcept { return static_cast<int32_t*>(dev_buf.data()); }
    int32_t* argmax_dev() const noexcept { return static_cast<int32_t*>(dev_buf.data()) + 4; }
    void* record_host_ptr() noexcept { return record_host.data(); }
    void* record_dev_ptr() const noexcept { return record_host.device_ptr(); }
    void reset_graphs() noexcept {
        verify_graph.reset();
        accept_graph.reset();
        verify_ready = false;
        accept_ready = false;
        bound_prop = nullptr;
    }
};

struct BatchGraphKey {
    models::SamplerGraphKey sampler{};
    int bucket_slots = 1;
    int verify_bucket_rows = 0;
    bool record_taps = false;
    kv::Format kv_format = kv::Format::int8;
    constexpr bool operator==(const BatchGraphKey&) const noexcept = default;
};

struct TopkGraphKey {
    int top_k = 0;
    bool use_pruned = false;
    bool operator==(const TopkGraphKey&) const noexcept = default;
};

struct TopkGraphPayload {
    int32_t* ids_dev = nullptr;
    float* vals_dev = nullptr;
};

struct DFlashTreeGraphKey {
    const void* tree_spec_dev = nullptr;
    const void* pruned_ws = nullptr;
    int top_k = 0;
    int max_ctx_tokens = 0;
    kv::Format kv_format = kv::Format::int8;
    bool is_greedy = true;
    bool record_taps = false;
    bool operator==(const DFlashTreeGraphKey&) const noexcept = default;
};

struct DFlashTreeOut {
    kernels::head::AcceptResult accept;
    kernels::TreeCommit commit;
    int32_t emitted[kernels::k_max_tree_nodes];
};

struct DFlashTreeRuntime {
    cuda::DeviceBuffer dev_buf;
    cuda::PinnedHost host_buf;
    int32_t* argmax_dev = nullptr;
    int32_t* topk_ids_dev = nullptr;
    float* topk_vals_dev = nullptr;
    DFlashTreeOut* out_dev = nullptr;
    DFlashTreeOut* out_host = nullptr;
    cuda::Event fork_event;
    cuda::Event join_event;
    model::GraphCache<DFlashTreeGraphKey, std::monostate, 8> graphs;
    bool ready = false;
    bool host_pinned = false;
    bool warmed = false;
    kv::Format warmed_kv = kv::Format::bf16;
};

struct WideVerifyRuntime {
    cuda::DeviceBuffer dev_buf;
    cuda::PinnedHost host_buf;
    int max_tokens = 0;
    bool initialized = false;
    bool is_sealed = false;
    BlockTables tables{};
    const float** block_ptr_pool_dev = nullptr;
    void* scratch_base = nullptr;
    std::size_t scratch_bytes = 0;
    uint16_t* xf_dev = nullptr;
    uint16_t* taps_dev = nullptr;
    uint16_t* hist_k_base = nullptr;
    uint16_t* hist_v_base = nullptr;
    uint16_t* hist_attn_base = nullptr;
    uint16_t* hist_mlp_base = nullptr;
    uint16_t* ring_k_base = nullptr;
    uint16_t* ring_v_base = nullptr;
    uint16_t* full_k_base = nullptr;
    uint16_t* full_v_base = nullptr;
    uint16_t* seal_win_k_base = nullptr;
    uint16_t* seal_win_v_base = nullptr;
    int32_t* argmax_dev = nullptr;
    int32_t* topk_ids_dev = nullptr;
    float* topk_vals_dev = nullptr;
    int32_t* results_host = nullptr;

    uint16_t* hist_k(int v) const noexcept {
        return hist_k_base + static_cast<std::size_t>(v) * max_tokens * k_kv_dim;
    }
    uint16_t* hist_v(int v) const noexcept {
        return hist_v_base + static_cast<std::size_t>(v) * max_tokens * k_kv_dim;
    }
    uint16_t* hist_attn(int v) const noexcept {
        return hist_attn_base + static_cast<std::size_t>(v) * max_tokens * k_hidden;
    }
    uint16_t* hist_mlp(int v) const noexcept {
        return hist_mlp_base + static_cast<std::size_t>(v) * max_tokens * k_hidden;
    }
    uint16_t* ring_k(int ri) const noexcept {
        return ring_k_base + static_cast<std::size_t>(ri) * max_tokens * k_kv_dim;
    }
    uint16_t* ring_v(int ri) const noexcept {
        return ring_v_base + static_cast<std::size_t>(ri) * max_tokens * k_kv_dim;
    }
    uint16_t* full_k(int fi) const noexcept {
        return full_k_base + static_cast<std::size_t>(fi) * max_tokens * k_kv_dim;
    }
    uint16_t* full_v(int fi) const noexcept {
        return full_v_base + static_cast<std::size_t>(fi) * max_tokens * k_kv_dim;
    }
};

inline kernels::dense::Mix make_mix_args(int m, const float* const* blocks, int nblocks,
                                         const float* base, const float* write,
                                         const edit::Visit& visit, float* partial_out,
                                         const float* queries, int q_count, const float* norm_w,
                                         void* out_bf16, float* out_f32) noexcept {
    kernels::dense::Mix p{};
    p.blocks = nblocks > 0 ? blocks : nullptr;
    p.nblocks = nblocks;
    p.base = base;
    p.write = write;
    p.visit = write != nullptr ? visit : edit::Visit{};
    p.partial_out = partial_out;
    p.queries = queries;
    p.queries_count = q_count;
    p.norm_w = norm_w;
    p.out_bf16 = out_bf16;
    p.out_f32 = out_f32;
    p.m = m;
    return p;
}

inline void hist_ptrs_for(const DecodeOut& out, const float* (&ptrs)[4]) noexcept {
    ptrs[0] = out.hist_k;
    ptrs[1] = out.hist_v;
    ptrs[2] = out.hist_attn;
    ptrs[3] = out.hist_mlp;
}

inline uint32_t* measure_counter_sentinel() noexcept {
    static uint32_t dummy = 0;
    return &dummy;
}

class Inkling2Runtime final : public ModelRuntime {
  public:
    Inkling2Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Inkling2Runtime() override;

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return resolved_policy_; }
    uint64_t model_hash() const noexcept override { return model_hash_; }
    std::string_view family_name() const noexcept override { return "inkling2"; }
    std::string_view default_model_id() const noexcept override { return "inkling-2-mini"; }
    draft::Kind default_drafter_kind() const noexcept override { return draft::Kind::dspark; }
    int vocab_size() const noexcept override { return k_vocab_unpadded; }
    int logits_row_stride() const noexcept override { return k_logits_stride; }
    int max_ctx_tokens() const noexcept override { return cfg_.max_ctx_tokens; }
    kv::Format kv_format() const noexcept override { return state_->kv_format; }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    image::GridSpec vision_grid() const noexcept override { return image::GridSpec{.tile_px = 40}; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override;
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) override;
    kernels::head::pruned::Handle pruned_unembed() const noexcept;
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

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter) override;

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
        for (int i = 0; i < k_full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            out.committed_bytes += state_->k_heaps[idx].mapped_bytes() +
                                   state_->v_heaps[idx].mapped_bytes();
            out.reserved_bytes += state_->k_heaps[idx].reserved_bytes() +
                                  state_->v_heaps[idx].reserved_bytes();
        }
        return out;
    }

  private:
    void init_segments();
    bool can_use_pruned_unembed() const noexcept;
    void emit_topk_head1(nn::Ctx& c, int top_k, bool use_pruned, int32_t*& ids_out,
                         float*& vals_out);
    void run_topk_step1(int top_k, bool use_pruned, const kernels::head::SamplingParams& params,
                        kernels::head::SamplerRng& rng);
    void sample_one_row(const float* logits_dev, const kernels::head::SamplingParams& params,
                        kernels::head::SamplerRng& rng, int32_t* out_dev, Stream s);
    void argmax_logits(const float* logits_dev, int rows, int32_t* out_dev, Stream s);
    int32_t sample_host_token(const float* logits_dev, const kernels::head::SamplingParams& sp,
                              kernels::head::SamplerRng& rng, MappedControlBlock* host_blk,
                              MappedControlBlock* dev_blk, cuda::Event& done, Stream s);
    void verify_logits(const float* logits_dev, int m, const draft::Proposal& prop,
                       const kernels::head::SamplingParams& sp, kernels::head::SamplerRng& rng,
                       const int32_t* forced_target_dev, kernels::head::AcceptResult* out_dev,
                       Stream s);

    void run_dense_prefill(nn::Ctx& c, const weights::Dense& w, const uint16_t* x_bf16, int x_slots,
                           uint16_t* y_bf16, int ldy, int m, const DensePart* parts, int nparts,
                           bool multi_wproj_scale, void* blas_ws, std::size_t blas_ws_bytes);
    void prefill_gates(nn::Ctx& c, const kernels::dense::GateRows& rows, int num_gates, int t_len,
                       const uint16_t* down, const uint16_t* forget, const uint16_t* gain,
                       const float* norm_w, uint16_t* out, const nn::Workspace& blas_ws);
    void prefill_embed_chunk(nn::Ctx& c, int t_len, const ResidualBlocks& rb,
                             const std::vector<ChunkImageSpan>& chunk_imgs,
                             std::span<const int32_t> chunk_tokens, const gpu::Paths& no_pdl_paths);
    void prefill_visit_attn(nn::Ctx& c, int v, int l, int p, int t_len, int pos0, int kpos_rows,
                            const Layer& layer, const ResidualBlocks& rb, const BlockTables* bt,
                            const float* part, const float* y2, float* hid, const float* base,
                            const float* write, const edit::Visit& prev_mlp_edit, bool msgs,
                            bool record_taps, int& tap, uint16_t* taps, float* msgs_buf,
                            float* y, const nn::Workspace& blas_ws, const gpu::Paths& paths,
                            const gpu::Paths& no_pdl_paths, const WideVerifyRuntime* wide,
                            int slot_id = 0, const int32_t* block_table = nullptr);
    void prefill_visit_moe(nn::Ctx& c, int v, int t_len, const Layer& layer, const BlockTables* bt,
                           const float* hid, bool boundary, bool msgs, const float* msgs_buf,
                           const float* y, float* part, float* y2, const nn::Workspace& blas_ws,
                           const gpu::Paths& paths, const WideVerifyRuntime* wide, int slot_id = 0);
    void run_chunk_pass(nn::Ctx& c, int max_chunk, int t_len, int pos0, bool record_taps,
                        const std::vector<ChunkImageSpan>& chunk_imgs,
                        std::span<const int32_t> chunk_tokens, const BlockTables* bt,
                        const WideVerifyRuntime* wide, uint16_t*& taps_io, uint16_t*& xf_io,
                        int slot_id = 0, const int32_t* block_table = nullptr);
    void prefill_chunk(nn::Ctx& c, int max_chunk, int t_len, int pos0, bool record_taps,
                       const std::vector<ChunkImageSpan>& chunk_imgs,
                       std::span<const int32_t> chunk_tokens, draft::Drafter* drafter,
                       bool emit_last_logits, int slot_id = 0,
                       const int32_t* block_table = nullptr, float* logits_dst = nullptr);
    std::size_t measure_prefill_scratch(int max_chunk);
    void finalize_single_stream_graphs(int fitted_ctx_tokens);
    void allocate_batch_state(const PoolConfig& cfg);
    void emit_batch_full(nn::Ctx& c, const BatchRequest& req, const BatchGraphKey& key);
    std::size_t measure_batch_scratch_bytes(int max_rows);

    void decode_visit_attn(nn::Ctx& c, int v, int l, int p, int m, const Layer& layer,
                           const ResidualBlocks& rb, const DecodeOut* out, const BlockTables* bt,
                           const float* part, const float* y2, float* hid, const float* base,
                           const float* write, const edit::Visit& prev_mlp_edit, bool msgs,
                           bool history, bool record_taps, int& tap, const int64_t* pos_dev,
                           const uint8_t* tree_mask_dev, const int8_t* pos_delta_dev,
                           const kernels::dense::WorkspaceBytes& dense_wb, float* msgs_buf,
                           float* proj_out, float* y);
    void decode_visit_moe(nn::Ctx& c, int v, int m, int r_rows, const Layer& layer,
                          const DecodeOut* out, const BlockTables* bt, const float* hid,
                          bool boundary, bool msgs, bool history, const uint8_t* tree_mask_dev,
                          const kernels::dense::WorkspaceBytes& dense_wb, const float* msgs_buf,
                          const float* proj_out, const float* y, float* part, float* y2);
    void decode_pass(nn::Ctx& c, int m, const DecodeOut* out, const BlockTables* bt,
                     const int64_t* pos_dev, bool history, bool record_taps,
                     const uint8_t* tree_mask_dev, const int8_t* pos_delta_dev, bool emit_logits);
    void run_decode(int m, const int64_t* pos_dev, bool history, bool record_taps, Stream s,
                    const uint8_t* tree_mask_dev = nullptr, const int8_t* pos_delta_dev = nullptr,
                    bool emit_logits = true);
    std::size_t measure_decode_scratch(int max_m);

    void emit_greedy_verify_branch(Stream cs, int m, const draft::Proposal& branch_prop,
                                   int32_t* argmax_dst, bool is_forced,
                                   MappedControlBlock* dev_blk);
    void prepare_spec_graphs(bool use_greedy_switch, bool use_tree_spec, bool use_device_overlap,
                             bool forced, const kernels::control::Widths& widths,
                             const draft::Proposal& fixed_prop, draft::Drafter& drafter,
                             MappedControlBlock* dev_blk, Stream s);

    void ensure_dflash_tree(Stream s);
    void verify_dflash_tree_round(const kernels::TreeSpec* tree_spec_dev, bool is_greedy,
                                  bool record_taps, const kernels::head::SamplingParams& sp,
                                  kernels::head::SamplerRng& rng, Stream s, int& acc_out,
                                  std::span<int32_t> round_tokens,
                                  std::array<uint8_t, 8>& round_path);

    bool ensure_wide_verify(Stream s);
    std::size_t measure_wide_scratch(int max_t);
    void verify_wide_round(std::span<const int32_t> batch_tokens, int pos0, bool record_taps,
                           bool is_greedy, bool use_pruned_topk,
                           const kernels::head::SamplingParams& sp, kernels::head::SamplerRng& rng,
                           const LogitModifier& modifier, TokenConstraint* constraint,
                           draft::Drafter& drafter, Stream s, int& acc_out, int32_t& next_tok_out);
    void commit_wide_state(int pos0, int t_len, int commit_len, Stream s);
    int finish_linear_verify(int m, MappedControlBlock* host_blk, MappedControlBlock* dev_blk,
                             std::span<int32_t> round_tokens, Stream s);
    void verify_constrained_round(int32_t anchor, int pos, int rem_ctx, const draft::Proposal& prop,
                                  const kernels::head::SamplingParams& sp,
                                  kernels::head::SamplerRng& rng, const LogitModifier& modifier,
                                  TokenConstraint* constraint, MappedControlBlock* host_blk,
                                  MappedControlBlock* dev_blk, Stream s, int& m_out, int& acc_out,
                                  std::span<int32_t> round_tokens);
    void verify_linear_round(int rem_ctx, bool can_switch, bool greedy, bool forced,
                             bool has_modifiers, bool use_pruned_topk, int generated_tokens,
                             const Sampling& sampling, const kernels::control::Widths& widths,
                             const draft::Proposal& prop, const kernels::head::SamplingParams& sp,
                             const kernels::head::SamplingParams& sp_topk,
                             kernels::head::SamplerRng& rng, const LogitModifier& modifier,
                             MappedControlBlock* host_blk, MappedControlBlock* dev_blk, Stream s,
                             int& m_out, int& acc_out, std::span<int32_t> round_tokens);
    void commit_round_state(int pos, int m, int acc, int commit_len, bool is_wide,
                            bool round_is_tree, bool round_is_dflash_tree, bool allow_async_tree,
                            uint16_t* taps_m, const std::array<uint8_t, 8>& round_path,
                            bool& tree_commit_pending, Stream s);

    RuntimeConfig cfg_;
    weights::Policy resolved_policy_;
    uint64_t model_hash_ = 0;
    cuda::OwnedStream stream_;
    cuda::OwnedStream capture_stream_;
    std::unique_ptr<Weights> weights_;
    edit::Plan edit_;
    std::unique_ptr<State> state_;
    std::unique_ptr<ScratchArena> scratch_;
    std::unique_ptr<VisionEncoder> vision_;
    cuda::DmaBatch park_dma_;
    draft::Drafter* drafter_ = nullptr;
    model::PrunedHead pruned_unembed_{};

    cuda::DeviceBuffer segments_buf_;
    const int* seg_sliding_single_ = nullptr;
    const int* seg_sliding_multi_ = nullptr;
    const int* seg_full_ = nullptr;
    TreeSpecRuntime tree_spec_{};

    cuda::MappedHost chain_host_;
    std::array<cuda::Event, 2> chain_done_;
    std::array<cuda::Graph, k_decode_widths.size()> step_graphs_;
    cuda::Graph greedy_step1_graph_;
    model::GraphCache<TopkGraphKey, TopkGraphPayload, 8> topk_step1_graphs_;
    model::GraphCache<BatchGraphKey, std::monostate, 64> batch_graphs_;
    cuda::Graph verify_switch_graph_;
    bool has_verify_switch_ = false;
    std::array<bool, k_decode_widths.size()> width_enabled_{true, false, false, false, false};
    std::array<bool, k_decode_widths.size()> step_has_history_{false, true, true, true, true};
    std::vector<int> verify_widths_;
    DFlashTreeRuntime dflash_tree_{};
    WideVerifyRuntime wide_{};
};

}  // namespace seppia::models::inkling2
