#pragma once

#include "core/graph.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/stream.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "models/inkling2/arch.h"
#include "seppia/draft.h"
#include "seppia/gpu_facts.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace seppia::draft {

class DeviceDrafter : public Drafter {
  public:
    bool supports_device_overlap() const noexcept override { return true; }
    virtual const kernels::draft::TreeProposal* tree_proposal_dev() const noexcept = 0;
    const void* native_tree_proposal_dev() const noexcept override { return tree_proposal_dev(); }
};

class Dspark final : public DeviceDrafter {
  public:
    static constexpr int k_hidden = models::inkling2::k_hidden;
    static constexpr int k_block = kernels::draft::k_block_tokens;
    static constexpr int k_gamma = kernels::draft::k_gamma;
    static constexpr int k_draft_ctx = 65536;
    static constexpr int k_shortlist_rows = 24576;
    static constexpr int k_context_rows = 5120;
    static constexpr int k_logits_stride_elems = models::inkling2::k_vocab_padded;
    static constexpr int k_tree_min_pos = 16384;

    Dspark(const Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
           const std::filesystem::path& model_path, const SharedWeights& shared_weights,
           int max_ctx_tokens, Stream stream, bool emit_linear_tree = false);
    ~Dspark() noexcept override;

    Dspark(const Dspark&) = delete;
    Dspark& operator=(const Dspark&) = delete;

    Kind kind() const noexcept override { return Kind::dspark; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return max_tokens_; }
    std::size_t workspace_bytes() const noexcept override { return heap_.used_bytes(); }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    Proposal proposal_buffers() const noexcept override;

    void reset(Stream stream) override;
    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                     Stream stream) override;
    Proposal advance(std::span<const int32_t> verified_tokens, const int32_t* verified_tokens_dev,
                     const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                     float temperature, uint64_t seed, Stream stream) override;
    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override;

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override;
    std::vector<DeviceSpan> checkpoint_write_spans() override;
    std::span<const int32_t> context_tokens() const noexcept override;
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    const kernels::draft::TreeProposal* tree_proposal_dev() const noexcept override { return tree_prop_; }
    bool native_tree_enabled_at(int pos) const noexcept override {
        return max_tokens_ >= k_gamma && (tree_opt_in_ || pos >= k_tree_min_pos);
    }
    bool has_round_binding(const RoundBinding& in) const noexcept override;
    void bind_round(const RoundBinding& in, Stream stream) override;
    Proposal advance_device(int round_start_pos, Stream stream) override;
    void finish_overlapped(std::span<const int32_t> tokens, int committed_rows, Stream stream) override;

    kernels::draft::TreeProposal* mutable_tree_proposal_dev() noexcept { return tree_prop_; }
    int length() const noexcept { return length_; }
    bool pdl_enabled() const noexcept { return enable_pdl_; }

  private:
    struct Layer {
        const uint16_t* in_norm = nullptr;
        const uint16_t* post_norm = nullptr;
        const uint16_t* ctx_norm = nullptr;
        const uint16_t* q_norm = nullptr;
        const uint16_t* k_norm = nullptr;
        const uint16_t* k_norm_ctx = nullptr;
        weights::Dense qkv{};
        weights::Dense gate_up{};
        weights::Dense wo{};
        weights::Dense w_down{};
        kernels::draft::Int4Matrix qkv_i4{};
        kernels::draft::Int4Matrix gate_up_i4{};
        kernels::draft::Int4Matrix wo_i4{};
        kernels::draft::Int4Matrix w_down_i4{};
        const uint16_t* wkv_ctx = nullptr;
        void* k_ctx = nullptr;
        void* v_ctx = nullptr;
        int32_t* ctx_pos = nullptr;
    };

    void load_weights(const std::filesystem::path& weights_file, Stream stream);
    void init_scratch_and_shortlist(const std::optional<std::filesystem::path>& shortlist_path,
                                    Stream stream);
    void capture_graphs(Stream stream);
    void ensure_seed(uint64_t seed, Stream stream);
    void commit_taps(const uint16_t* taps_bf16_dev, int rows, int start_pos, Stream stream);
    void project_wkv_all(Stream stream);
    void run_small_commit(Stream stream);
    void run_draft(int bucket, bool tree_mode, Stream stream);
    void launch_draft(int pos, float temperature, Stream stream);
    void run_advance(int bucket, Stream stream);
    void run_layers(int bucket, bool tree_mode, Stream stream);
    std::byte* acquire_note_stage();
    void note_tokens(std::span<const int32_t> tokens, Stream stream);
    void upload_w1_and_map(std::span<const int32_t> ids, int row, int new_total_rows, Stream stream);
    void fold_shortlist_rows(int dst_row, int count, Stream stream);
    void set_context_rows(int rows, Stream stream);
    void mark_global_written(int begin_pos, int end_pos) noexcept;
    int bucket_index_for(int pos) const noexcept;
    std::size_t checkpoint_total_bytes() const noexcept;
    void transfer_checkpoint(bool save, bool transfer_global, int token_len, Stream stream);
    Proposal make_proposal() const noexcept;
    float effective_min_confidence() const noexcept;

    gpu::Facts facts_{};
    gpu::Paths paths_{};
    bool use_cuda_graphs_ = false;
    bool enable_pdl_ = false;
    bool compact_vram_ = false;
    bool use_int4_ = false;
    bool emit_linear_tree_ = false;
    int markov_grid_ctas_ = 0;
    int ctx_ = 0;
    int vocab_ = 0;
    int inter_ = 0;
    int max_tokens_ = k_gamma;
    int length_ = 0;
    uint64_t fingerprint_hash_ = 0;
    uint64_t active_seed_ = 0;
    bool has_seed_ = false;
    bool min_confidence_explicit_ = false;

    SharedWeights shared_{};
    cuda::Heap heap_;
    cuda::MappedHost w1_host_;
    std::optional<cuda::MappedHost> checkpoint_host_;

    std::array<Layer, kernels::draft::k_layers> layers_{};
    const uint16_t* alpha_ = nullptr;
    const uint16_t* final_norm_ = nullptr;
    const uint16_t* mask_embed_ = nullptr;
    const uint16_t* f_norm_ = nullptr;
    const uint16_t* rnn_w_ = nullptr;
    const uint16_t* rnn_b_ = nullptr;
    const uint16_t* hw_ = nullptr;
    const uint16_t* hb_ = nullptr;
    uint16_t* w1_rows_ = nullptr;
    void* fold_w_ = nullptr;
    float* fold_s_ = nullptr;
    uint16_t* fold_b_ = nullptr;
    weights::Dense short_head_{};
    kernels::draft::Int4Matrix short_i4_{};
    weights::Dense wkv_all_{};
    kernels::draft::Int4Matrix wkv_all_i4_{};
    kernels::draft::CtxLayers ctx_layers_{};

    int32_t* short_map_ = nullptr;
    int32_t* tok_to_row_ = nullptr;
    int short_k_ = 0;
    int short_extra_count_ = 0;
    std::vector<uint8_t> short_in_;
    std::vector<int32_t> short_extra_;
    std::vector<int32_t> checkpoint_extra_;
    std::vector<int32_t> add_scratch_;

    std::optional<cuda::PinnedHost> note_stage_pinned_;
    std::vector<std::byte> note_stage_fallback_;
    cuda::Event note_done_;
    bool note_inflight_ = false;
    Stream last_stream_ = nullptr;

    kernels::draft::Params* params_ = nullptr;
    uint16_t* res_ = nullptr;
    uint16_t* xn_ = nullptr;
    uint16_t* q_ = nullptr;
    uint16_t* attn_o_ = nullptr;
    uint16_t* act_ = nullptr;
    uint16_t* f_rnn_ = nullptr;
    uint16_t* state_ = nullptr;
    uint16_t* latent_ = nullptr;
    float* qkv_out_ = nullptr;
    float* gu_out_ = nullptr;
    float* delta_ = nullptr;
    float* base_ = nullptr;
    float* attn_ws_ = nullptr;
    float* cand_val_ = nullptr;
    float* cand_logits_ = nullptr;
    float* part_ = nullptr;
    void* topk_ws_ = nullptr;
    uint32_t* markov_bar_ = nullptr;
    int32_t* cand_idx_ = nullptr;
    int32_t* cand_row_ = nullptr;
    int32_t* prev_cand_ = nullptr;
    uint64_t* picks_ = nullptr;
    float* draft_logits_ = nullptr;
    float* conf_ = nullptr;
    float* qstats_ = nullptr;
    int32_t* tokens_ = nullptr;
    int* seg_qkv_ = nullptr;
    int* seg_gate_up_ = nullptr;
    int* seg_short_ = nullptr;
    int* seg_kv_ = nullptr;

    uint16_t* warm_taps_ = nullptr;
    uint16_t* commit_xin_ = nullptr;
    float* commit_kv_ = nullptr;
    uint16_t* ctx_c_ = nullptr;
    uint16_t* ctx_kv_ = nullptr;
    void* blas_ws_ = nullptr;
    uint16_t* wkv_tmp_ = nullptr;

    std::byte* checkpoint_buf_ = nullptr;
    int checkpoint_length_ = 0;
    bool has_checkpoint_ = false;
    bool checkpoint_clobbered_ = false;

    float min_confidence_ = 0.8f;
    kernels::draft::RoundInputs round_{};
    bool round_bound_ = false;
    struct BucketGraphs {
        int bucket = 0;
        cuda::Graph draft;
        cuda::Graph draft_tree;
        cuda::Graph advance;
    };
    std::vector<BucketGraphs> bucket_graphs_;
    bool tree_opt_in_ = false;
    kernels::draft::TreeProposal* tree_prop_ = nullptr;
    void* tree_ws_ = nullptr;
    cuda::Graph commit_graph_;
};

std::unique_ptr<Drafter> make_inkling2_drafter(Kind kind, const Settings& settings,
                                               const gpu::Facts& facts, bool use_cuda_graphs,
                                               const std::filesystem::path& model_path,
                                               const SharedWeights& shared_weights,
                                               int max_ctx_tokens, Stream stream);

}  // namespace seppia::draft
