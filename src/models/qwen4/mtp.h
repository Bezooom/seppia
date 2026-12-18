#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/memory.h"
#include "models/common/graph.h"
#include "models/common/spec_helpers.h"
#include "models/common/suffix.h"
#include "models/common/mtp_window.h"
#include "models/qwen4/internal.h"
#include "seppia/draft.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::models::qwen4 {

inline constexpr int k_default_mtp_steps = 2;
inline constexpr int k_max_mtp_steps = k_max_decode_m - 1;
inline constexpr int k_mtp_kv_chunk = 128;
inline constexpr int k_mtp_max_ctx_tokens = 32768;
inline constexpr int k_mtp_sparse_k = kernels::head::k_max_sparse_topk;
inline constexpr int k_default_mtp_vocab = 65536;
inline constexpr int k_mtp_vocab_tier1 = 98304;
inline constexpr int k_mtp_vocab_tier2 = 151648;
inline constexpr int k_mtp_vocab_min = 1024;
static_assert(k_mtp_max_batch_slots == draft::k_max_handle_slots);

struct MtpWeights {
    cuda::Heap heap;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    weights::Dense eh_proj{};
    weights::Dense fc_embedding{};
    weights::Dense fc_hidden{};
    LayerWeights layer{};
    HcWeights hc_head{};
    uint64_t hash = 0;

    bool has_fused_eh() const noexcept { return eh_proj.data != nullptr; }
};

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream);

struct MtpStepStage {
    int32_t kv_toks[k_max_decode_m] = {};
    int32_t anchor_tok = 0;
    int32_t top_k = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint64_t seed = 0;
    int64_t kv_pos[2] = {};
    int64_t step_pos[k_max_mtp_steps * 2] = {};
};

static_assert(std::is_trivially_copyable_v<MtpStepStage>);

inline constexpr int k_mtp_max_neural_slots = 32;

struct MtpBatchDeviceInputs {
    int32_t active_slots = 0;
    int32_t exec_slots = 0;
    int32_t steps = 0;
    int32_t anchor_tokens[k_mtp_max_batch_slots]{};
    int32_t pending_hc_slots[k_mtp_max_batch_slots]{};
    int64_t slot_rope_pos_offset[k_mtp_max_neural_slots]{};
    int32_t top_k[k_mtp_max_batch_slots]{};
    float temperature[k_mtp_max_batch_slots]{};
    float top_p[k_mtp_max_batch_slots]{};
    uint64_t seed[k_mtp_max_batch_slots]{};
    kernels::SlotInput step_slots[k_max_mtp_steps][k_mtp_max_batch_slots]{};
};

struct MtpBatchDeviceOutputs {
    int32_t draft_tokens[k_mtp_max_batch_slots * k_max_mtp_steps]{};
    int32_t draft_counts[k_mtp_max_batch_slots]{};
};

struct MtpBatchParams {
    MtpBatchDeviceInputs in{};
    MtpBatchDeviceOutputs out{};
};

static_assert(std::is_trivially_copyable_v<MtpBatchParams>);
static_assert(!std::is_polymorphic_v<MtpBatchParams>);

class MtpDrafter final : public draft::Drafter {
  public:
    MtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings, int max_ctx_tokens);
    ~MtpDrafter() noexcept override;

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    std::string_view display_name() const noexcept override { return "Qwen4 MTP drafter"; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return {}; }
    int max_tokens() const noexcept override { return max_steps_; }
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

    int max_ctx() const noexcept { return max_ctx_tokens_; }
    std::size_t workspace_bytes() const noexcept override {
        return kv_arena_.capacity_bytes() + fixed_arena_.capacity_bytes() +
               scratch_arena_.capacity_bytes();
    }
    bool has_pending_hc(int abs_pos) const noexcept {
        return abs_pos >= 0 && slot0_pending_hc_pos() == abs_pos;
    }
    bool in_window(int abs_pos) const noexcept { return slot0_window().contains(abs_pos); }
    void resize_ctx(int fitted_ctx_tokens);
    void commit_pending_kv(int32_t token, int abs_pos, Stream stream);
    void commit_verified_kv(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                            int abs_pos0, Stream stream);
    int32_t propose_d1(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                       float* out_conf, Stream stream);
    int32_t advance_d1(std::span<const int32_t> verified_tokens,
                       const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                       float temperature, uint64_t seed, float* out_conf, Stream stream);
    draft::Proposal continue_after_d1(int abs_pos0, bool stochastic, float initial_conf,
                                      Stream stream);
    draft::Proposal override_proposal(std::span<const int32_t> tokens, Stream stream);
    draft::Proposal append_suffix_slots(int existing_count, std::span<const int32_t> suffix_tokens,
                                        bool stochastic, Stream stream);
    void set_sampling(int32_t top_k, float top_p) noexcept override;

    draft::SlotCaps slot_caps() const noexcept override;
    void init_slots(int neural_slots, int suffix_slots, Stream stream) override;
    void warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                    std::size_t vram_floor_bytes = 0) override;
    void reset_slot(int32_t slot_id, Stream stream) override;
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
    void propose_slots(draft::Source source, std::span<const draft::ProposeSlot> slots,
                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                       std::span<int32_t> out_counts, int slot_stride_tokens,
                       Stream stream) override;

  private:
    struct SlotState {
        MtpWindow window{};
        int pending_hc_pos = -1;
    };

    int hc_dim() const noexcept;
    int32_t image_token_id() const noexcept;
    MtpWindow& slot0_window() noexcept { return slot_states_[0].window; }
    const MtpWindow& slot0_window() const noexcept { return slot_states_[0].window; }
    int& slot0_pending_hc_pos() noexcept { return slot_states_[0].pending_hc_pos; }
    int slot0_pending_hc_pos() const noexcept { return slot_states_[0].pending_hc_pos; }
    int slot_base_page(int32_t slot_id) const noexcept;
    void* slot_kv_k(int32_t slot_id) const noexcept;
    void* slot_kv_v(int32_t slot_id) const noexcept;
    void* slot_kv_aux(int32_t slot_id) const noexcept;
    __nv_bfloat16* slot_pending_hc(int32_t slot_id) const noexcept;

    void drain_batch_in_flight(bool teardown = false) noexcept;
    void allocate_kv_pool(int slot0_ctx, int slot_count, Stream stream);
    void allocate_fixed_buffers();
    void allocate_scratch();
    void observe_tokens(std::span<const int32_t> tokens) noexcept;
    int active_draft_vocab() const noexcept;
    void stage_single_host_embed(int32_t token, Stream stream);
    void stage_step_inputs(int32_t anchor_token, std::span<const int32_t> kv_tokens, int kv_pos0,
                           int chain_pos0, int steps, float temperature, uint64_t seed,
                           Stream stream);
    void emit_input_proj(nn::Ctx& c, int tokens, const int32_t* tok_dev,
                         std::span<const int32_t> host_tokens, const __nv_bfloat16* host_emb_dev,
                         nn::Tensor<const __nv_bfloat16> hc_in,
                         nn::Tensor<__nv_bfloat16> hc_out) const;
    void emit_kv_only_slot(nn::Ctx& c, int32_t slot_id, int tokens, const int32_t* tok_dev,
                           std::span<const int32_t> host_tokens,
                           nn::Tensor<const __nv_bfloat16> hc_in, int pos0, int rope_pos0,
                           const int64_t* pos_dev = nullptr) const;
    void emit_kv_only_slots(nn::Ctx& c, int total_rows, int bucket_slots, const int32_t* tok_dev,
                            nn::Tensor<const __nv_bfloat16> hc_in,
                            const kernels::SlotInput* slots_dev,
                            const int64_t* rope_off_dev) const;
    void emit_head(nn::Ctx& c, int rows, int step_idx, nn::Tensor<const __nv_bfloat16> final_h,
                   int draft_vocab, bool stochastic, bool batched) const;
    void emit_step(nn::Ctx& c, int rows, int step_idx, const int32_t* tok_dev,
                   const __nv_bfloat16* host_emb_dev, nn::Tensor<const __nv_bfloat16> hc_in,
                   const int64_t* solo_pos_dev, const kernels::SlotInput* batch_slots_dev,
                   const int64_t* batch_rope_off_dev, int draft_vocab, bool stochastic) const;
    void emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, int draft_vocab,
                            bool stochastic) const;
    int run_adaptive_tail(int steps, int draft_vocab, bool stochastic, float initial_conf,
                          bool have_initial_conf, Stream stream);
    int32_t run_d1_step(int32_t anchor_token, std::span<const int32_t> kv_tokens, int kv_pos0,
                        int chain_pos0, int steps, nn::Tensor<const __nv_bfloat16> first_hc_in,
                        const __nv_bfloat16* kv_hc_rows, MtpGraphMode mode, const void* taps_key,
                        float temperature, uint64_t seed, float* out_conf, Stream stream);
    void emit_chain(nn::Ctx& c, int start_step, int end_step,
                    nn::Tensor<const __nv_bfloat16> first_hc_in, int draft_vocab,
                    bool stochastic) const;
    draft::Proposal make_proposal(int produced, bool stochastic, int draft_vocab) const noexcept;
    draft::Proposal run_chain(int32_t anchor_token, int abs_pos0,
                              nn::Tensor<const __nv_bfloat16> first_hc_in, float temperature,
                              uint64_t seed, Stream stream);
    void run_kv_pairs_slot(int32_t slot_id, std::span<const int32_t> tokens,
                           const __nv_bfloat16* hc_rows_dev, int abs_pos0, Stream stream);
    void commit_verified_kv_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                 const uint16_t* taps_bf16_dev, int abs_pos0, Stream stream);
    void finish_round_slot(int32_t slot_id, std::span<const int32_t> accepted_tokens,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream);
    void note_prompt_slot(int32_t slot_id, std::span<const int32_t> tokens,
                          const uint16_t* taps_bf16_dev, int start_token_pos, Stream stream);

    Qwen4Runtime& rt_;
    std::unique_ptr<MtpWeights> weights_;
    kv::Format kv_fmt_ = kv::Format::fp8;
    float tau_ = 0.0f;
    int max_ctx_tokens_ = 0;
    int max_steps_ = k_default_mtp_steps;
    int vocab_override_ = 0;
    bool graphs_enabled_ = true;
    uint64_t fingerprint_hash_ = 0;

    uint64_t obs_total_ = 0;
    uint64_t obs_gt_t0_ = 0;
    uint64_t obs_gt_t1_ = 0;
    uint64_t obs_gt_t2_ = 0;

    cuda::Arena kv_arena_;
    void* kv_k_ = nullptr;
    void* kv_v_ = nullptr;
    void* kv_aux_ = nullptr;
    std::size_t kv_k_bytes_ = 0;
    std::size_t kv_v_bytes_ = 0;
    std::size_t kv_aux_bytes_ = 0;
    int64_t kv_k_page_stride_ = 0;
    int64_t kv_v_page_stride_ = 0;
    int64_t kv_aux_page_stride_ = 0;
    int slot0_pages_ = 0;
    int extra_slot_pages_ = 0;
    int max_pages_per_slot_ = 0;
    __nv_bfloat16* dev_slot_pending_hc_ = nullptr;
    int32_t* dev_slot_block_tables_ = nullptr;

    cuda::Arena fixed_arena_;
    __nv_bfloat16* dev_hc_cur_ = nullptr;
    __nv_bfloat16* dev_pending_hc_ = nullptr;
    __nv_bfloat16* dev_ckpt_hc_ = nullptr;
    __nv_bfloat16* dev_embed_stage_ = nullptr;
    int32_t* dev_tok_in_ = nullptr;
    int32_t* dev_draft_tokens_ = nullptr;
    int32_t* dev_override_tokens_ = nullptr;
    int32_t* dev_sparse_ids_ = nullptr;
    float* dev_sparse_probs_ = nullptr;
    MtpStepStage* dev_step_stage_ = nullptr;
    MtpBatchParams* batch_params_dev_ = nullptr;
    int32_t* dev_batch_step_toks_ = nullptr;

    int32_t sampling_top_k_ = 0;
    float sampling_top_p_ = 1.0f;

    cuda::Arena scratch_arena_;

    cuda::PinnedHost io_pinned_;
    cuda::PinnedHost batch_params_pinned_;
    cuda::Event tok_stage_done_;
    cuda::Event batch_h2d_done_;
    cuda::Event batch_draft_done_;
    bool tok_stage_in_flight_ = false;
    bool batch_h2d_in_flight_ = false;
    bool batch_draft_in_flight_ = false;
    int32_t* host_tok_stage_ = nullptr;
    MtpStepStage* host_step_stage_ = nullptr;
    int32_t* host_override_stage_ = nullptr;
    int32_t* host_step_tok_ = nullptr;
    int32_t* host_sparse_ids_stage_ = nullptr;
    float* host_sparse_probs_stage_ = nullptr;

    model::GraphCache<MtpGraphKey, std::monostate, 64> draft_graphs_;

    int ckpt_hc_pos_ = -1;
    int ckpt_pos_base_ = 0;
    int32_t last_d1_tok_ = 0;
    bool has_checkpoint_ = false;
    std::vector<int32_t> ckpt_ctx_meta_;

    int slot_count_ = 1;
    bool slots_initialized_ = false;
    int slot_max_ctx_ = 0;
    int batch_pending_slots_ = 0;
    std::array<int, k_mtp_max_batch_slots> batch_request_indices_{};
    std::array<int, k_mtp_max_batch_slots> batch_max_draft_tokens_{};
    std::vector<SlotState> slot_states_;
};

class HybridMtpDrafter final : public models::SuffixHybridMixin<MtpDrafter> {
  public:
    HybridMtpDrafter(Qwen4Runtime& rt, const draft::Settings& settings, int max_ctx_tokens,
                     draft::Kind kind = draft::Kind::hybrid);
    ~HybridMtpDrafter() noexcept override = default;

    HybridMtpDrafter(const HybridMtpDrafter&) = delete;
    HybridMtpDrafter& operator=(const HybridMtpDrafter&) = delete;

    draft::Kind kind() const noexcept override { return kind_; }
    std::string_view display_name() const noexcept override {
        return kind_ == draft::Kind::mtp ? "Qwen4 MTP drafter" : "Qwen4 MTP + Suffix drafter";
    }
    int max_tokens() const noexcept override {
        return std::max(inner_.max_tokens(), suffix_max_tokens_);
    }

    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override;
    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override;

    void resize_ctx(int fitted_ctx_tokens) { inner_.resize_ctx(fitted_ctx_tokens); }
    void set_sampling(int32_t top_k, float top_p) noexcept override {
        inner_.set_sampling(top_k, top_p);
    }

  private:
    draft::Kind kind_ = draft::Kind::hybrid;
    int suffix_max_tokens_ = draft::k_suffix_max_tokens;
    bool stop_d1_enabled_ = true;
};

std::unique_ptr<draft::Drafter> make_mtp_drafter(Qwen4Runtime& rt, draft::Kind kind,
                                                 const draft::Settings& settings,
                                                 int max_ctx_tokens);

void resize_mtp_drafter_ctx(draft::Drafter* drafter, int fitted_ctx_tokens);

}  // namespace seppia::models::qwen4
