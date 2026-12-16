#pragma once

#include "core/arena.h"
#include "core/graph.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/mla.h"
#include "models/common/pruned_head.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/load.h"
#include "models/deepseek/state.h"
#include "seppia/draft.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::deepseek {

inline constexpr int k_dspark_block_size = 5;
inline constexpr int k_dspark_max_draft = 4;
inline constexpr int k_dspark_markov_rank = 256;
inline constexpr int k_dspark_conf_in_dim = k_hidden_dim + k_dspark_markov_rank;
inline constexpr int k_dspark_sparse_k = 64;
inline constexpr int k_dspark_tap_ring_rows = 8;

struct DSparkWeights {
    int num_layers = k_mtp_layers;
    int hidden = k_hidden_dim;
    int vocab = k_vocab_size;
    int experts = k_mtp_experts;
    int active_experts = k_mtp_experts;
    int top_k = k_mtp_top_k;
    int head_dim = k_head_dim;
    int q_heads = k_q_heads;
    int q_lora_rank = k_q_lora_rank;
    int o_lora_rank = k_o_lora_rank;
    int o_groups = k_o_groups;
    int markov_rank = k_dspark_markov_rank;
    int hc_count = k_hc_count;
    float rms_eps = k_rms_norm_eps;
    float swiglu_limit = k_swiglu_limit;
    float routed_scaling_factor = k_routed_scaling_factor;

    weights::Dense main_proj{};
    const float* main_norm = nullptr;
    const float* final_norm = nullptr;
    weights::Dense markov_w1{};
    weights::Dense markov_w2{};
    const __nv_bfloat16* conf_proj = nullptr;

    std::vector<LayerWeights> layers;
    std::vector<int32_t> active_expert_ids;
    std::vector<cuda::DeviceBuffer> gpu_bufs;
    uint64_t profile_hash = 0;
    uint64_t weights_hash = 0;
};

struct DSparkStepMeta {
    int32_t anchor_token = 0;
    int32_t pos = 0;
    int32_t n_out = k_dspark_max_draft;
    int32_t ring_slots = k_window_ring_slots;
    float temperature = 0.0f;
    uint64_t seed = 0;
};
static_assert(std::is_trivially_copyable_v<DSparkStepMeta>);

namespace dk {

void fill_block_tokens(const int32_t* anchor_dev, int32_t noise_token, int block_size,
                       int32_t* out_tokens_dev, Stream stream);

void add_main_hidden_bf16(__nv_bfloat16* embed_bf16, const __nv_bfloat16* main_h_bf16, int count,
                          Stream stream);

void markov_adjust_logits(float* logits_f32, const int32_t* prev_tok_dev,
                          const __nv_bfloat16* w1_bf16, const __nv_bfloat16* w2_bf16, int vocab,
                          int rank, __nv_bfloat16* out_feat_bf16, Stream stream);

void eval_conf_pre_norm(const __nv_bfloat16* hcout_pre_norm_bf16,
                        const __nv_bfloat16* markov_feat_bf16, const __nv_bfloat16* conf_w_bf16,
                        int hidden, int markov_dim, int n_out, float* out_conf_f32, Stream stream);

void sample_sparse_gumbel(const float* logits_f32, int vocab, int row_idx, int k_sparse,
                          float temperature, uint64_t seed, int pos, int32_t* out_tok_dev,
                          int32_t* out_sparse_ids_dev, float* out_sparse_probs_dev, Stream stream);

void copy_tap_rows_to_ring(const __nv_bfloat16* src_taps, __nv_bfloat16* ring_buf, int start_slot,
                           int n_rows, int row_elems, int ring_slots, Stream stream);

void copy_ring_to_linear(const __nv_bfloat16* ring_buf, __nv_bfloat16* dst_buf, int start_slot,
                         int n_rows, int row_elems, int ring_slots, Stream stream);

void remap_expert_indices(const int32_t* local_idx, const int32_t* active_map, int count,
                          int32_t* global_idx, Stream stream);

}  // namespace dk

std::vector<int32_t> load_expert_profile(const std::filesystem::path& path, int max_experts,
                                         int max_active, uint64_t& out_hash);

std::unique_ptr<DSparkWeights> load_dspark_weights(const std::filesystem::path& weights_path,
                                                   const ModelConfig& cfg,
                                                   const draft::Settings& settings,
                                                   const gpu::Facts& facts, Stream stream);

class DeepSeekDSpark final : public draft::Drafter {
  public:
    DeepSeekDSpark(std::unique_ptr<DSparkWeights> weights, const draft::SharedWeights& shared,
                   const draft::Settings& settings, const gpu::Facts& facts,
                   const gpu::Paths& paths, bool use_cuda_graphs, Stream stream);
    ~DeepSeekDSpark() noexcept override;

    DeepSeekDSpark(const DeepSeekDSpark&) = delete;
    DeepSeekDSpark& operator=(const DeepSeekDSpark&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::dspark; }
    std::string_view display_name() const noexcept override { return "deepseek-dspark"; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return tap_layers_; }
    int max_tokens() const noexcept override { return max_draft_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_; }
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
    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override;

    void stage_taps(const __nv_bfloat16* taps_bf16_dev, int n_rows, int base_pos, Stream stream);
    void commit_taps(int pos0, int n_acc, Stream stream);
    void forget_from(int pos) noexcept;

    bool uses_mapped_meta() const noexcept { return static_cast<bool>(mapped_meta_); }
    const DSparkWeights& weights() const noexcept { return *weights_; }

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override;
    std::vector<DeviceSpan> checkpoint_write_spans() override;
    std::span<const int32_t> context_tokens() const noexcept override { return ctx_tokens_; }
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

  private:
    void init_meta_storage();
    void upload_step_meta(const DSparkStepMeta& meta, Stream stream);
    void run_block_body(int pos_base, int n_out, const __nv_bfloat16* anchor_tap_bf16,
                        Stream stream);
    void run_block_head(int pos_base, int n_out, float temperature, uint64_t seed, Stream stream);

    std::unique_ptr<DSparkWeights> weights_;
    draft::SharedWeights shared_{};
    draft::Settings settings_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    bool use_cuda_graphs_ = true;
    int max_draft_tokens_ = k_dspark_max_draft;
    int ring_slots_ = k_window_ring_slots;
    uint64_t fingerprint_ = 0;
    std::array<int, 3> tap_layers_ = k_default_tap_layers;

    Stream main_stream_ = nullptr;
    cuda::OwnedStream side_stream_;
    cuda::Event fork_ev_;
    cuda::Event join_ev_;
    cuda::Event commit_done_ev_;
    bool commit_ev_recorded_ = false;

    std::vector<cuda::DeviceBuffer> window_rings_;
    cuda::DeviceBuffer tap_ring_dev_;
    cuda::DeviceBuffer tap_committed_dev_;
    int staged_base_pos_ = 0;
    int staged_rows_ = 0;
    int committed_pos_ = 0;

    cuda::MappedHost mapped_meta_;
    cuda::PinnedHost pinned_meta_;
    DSparkStepMeta pageable_meta_{};
    cuda::DeviceBuffer meta_dev_;
    bool noted_unmapped_meta_ = false;

    cuda::Arena scratch_;
    cuda::DeviceBuffer hcout_pre_norm_dev_;
    cuda::DeviceBuffer hcout_post_norm_dev_;
    cuda::DeviceBuffer logits_dev_;
    cuda::DeviceBuffer prop_tokens_dev_;
    cuda::DeviceBuffer prop_conf_dev_;
    cuda::DeviceBuffer prop_count_dev_;
    cuda::DeviceBuffer sparse_ids_dev_;
    cuda::DeviceBuffer sparse_probs_dev_;
    cuda::DeviceBuffer markov_feat_dev_;
    GraphCache graphs_;

    std::vector<int32_t> ctx_tokens_;
    std::vector<std::vector<std::byte>> ckpt_rings_;
    int ckpt_committed_pos_ = 0;
};

}  // namespace seppia::models::deepseek
