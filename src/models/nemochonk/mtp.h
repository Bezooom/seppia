#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/memory.h"
#include "models/common/spec_helpers.h"
#include "models/nemochonk/internal.h"
#include "seppia/draft.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::nemochonk {

bool is_nemochonk_mtp_checkpoint(const std::filesystem::path& path);

struct MtpWeights {
    cuda::Heap heap;
    MtpConfig cfg{};
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    weights::Dense eh_proj{};
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_pre_exp_norm = nullptr;
    const float* out_norm = nullptr;
    DsaWeights dsa{};
    bool has_indexer = false;
    DenseFfnWeights dense_ffn{};
    LatentMoeWeights moe{};
    uint64_t hash = 0;
};

std::unique_ptr<MtpWeights> load_mtp_weights(const NemochonkRuntime& rt,
                                             const draft::Settings& settings, Stream stream);

class MtpDrafter final : public draft::Drafter {
  public:
    MtpDrafter(NemochonkRuntime& rt, const draft::Settings& settings, int max_ctx_tokens);
    ~MtpDrafter() noexcept override;

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    std::string_view display_name() const noexcept override { return "NemoChonk MTP drafter"; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return {}; }
    int max_tokens() const noexcept override { return max_steps_; }
    std::size_t workspace_bytes() const noexcept override {
        return kv_total_bytes_ + draft_head_q4_bytes_;
    }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override;

    void reset(Stream stream) override;
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override;
    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                      const uint16_t* taps_bf16_dev, Stream stream) override;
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
    std::span<const int32_t> context_tokens() const noexcept override { return ctx_tokens_; }
    bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept override;
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    void set_active_steps(int steps) noexcept;
    int active_steps() const noexcept { return active_steps_; }
    bool max_tokens_explicit() const noexcept { return max_tokens_explicit_; }
    int kv_pos() const noexcept { return kv_pos_; }
    void sync_last_hidden(const uint16_t* h_dev, int token_pos, int32_t token_id, Stream stream);

    void emit_single_step(nn::Ctx& c, const int32_t* tok_dev, const __nv_bfloat16* h_in_dev,
                          int rows, int pos0, const int64_t* pos_dev, bool is_prefill,
                          bool sparse_dsa, __nv_bfloat16* h_out_dev, float* logits_out,
                          int32_t* argmax_out, bool use_pruned_argmax,
                          const weights::Dense* lm_head_override = nullptr,
                          int dsa_horizon_blocks = 0);

  private:
    void alloc_kv_and_buffers(int max_ctx_tokens, Stream stream);
    void ensure_prompt_tok_cap(int tokens);
    const weights::Dense& ensure_draft_lm_head(Stream stream);
    void feed_pairs(const int32_t* tok_dev, const __nv_bfloat16* h_dev, int count, int start_kv_pos,
                    bool is_prefill, Stream stream);
    void run_propose_chain(int32_t anchor_token, int base_kv_pos, int steps, float temperature,
                           uint64_t seed, Stream stream);

    NemochonkRuntime& rt_;
    std::unique_ptr<MtpWeights> weights_;
    int max_ctx_ = 0;
    int max_steps_ = k_mtp_default_depth;
    int active_steps_ = k_mtp_default_depth;
    bool max_tokens_explicit_ = false;
    float min_confidence_ = 0.0f;
    bool min_confidence_explicit_ = false;
    int kv_pos_ = 0;
    int ckpt_kv_pos_ = 0;
    kv::Format kv_fmt_ = kv::Format::fp8;
    std::size_t kv_total_bytes_ = 0;
    std::size_t draft_head_q4_bytes_ = 0;
    uint64_t fingerprint_hash_ = 0;

    cuda::Arena kv_arena_;
    void* kv_k_ = nullptr;
    void* kv_v_ = nullptr;
    void* kv_aux_ = nullptr;
    uint8_t* idx_k_pool_ = nullptr;

    cuda::Arena draft_head_q4_arena_;
    weights::Dense draft_lm_head_{};
    bool draft_head_q4_attempted_ = false;

    cuda::Arena ckpt_kv_arena_;
    cuda::Arena io_arena_;
    cuda::Arena prompt_tok_arena_;
    int32_t* dev_prompt_toks_ = nullptr;
    int prompt_tok_cap_ = 0;
    cuda::PinnedHost host_io_pinned_;
    int32_t* host_step_tok_ = nullptr;
    int32_t* host_prop_count_ = nullptr;
    int64_t* host_step_pos_ = nullptr;
    float* host_step_prob_ = nullptr;
    int32_t* dev_prop_tokens_ = nullptr;
    int32_t* dev_prop_count_ = nullptr;
    float* dev_step_prob_ = nullptr;
    __nv_bfloat16* dev_last_h_ = nullptr;
    __nv_bfloat16* dev_ckpt_last_h_ = nullptr;
    __nv_bfloat16* dev_step_h_[2]{};
    int32_t* dev_step_tok_ = nullptr;
    int64_t* dev_step_pos_ = nullptr;
    float* dev_logits_ = nullptr;

    std::vector<int32_t> ctx_tokens_;
    std::vector<int32_t> ckpt_tokens_;
    bool has_last_h_ = false;
    bool ckpt_has_last_h_ = false;
};

class MtpHybridDrafter final : public SuffixHybridMixin<MtpDrafter> {
  public:
    MtpHybridDrafter(NemochonkRuntime& rt, const draft::Settings& settings, int max_ctx_tokens)
        : SuffixHybridMixin<MtpDrafter>("nemochonk_mtp_hybrid", settings, max_ctx_tokens, 0, rt,
                                        settings, max_ctx_tokens) {}

    std::string_view display_name() const noexcept override {
        return "NemoChonk MTP+Suffix hybrid drafter";
    }

    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override {
        if (auto sm = strong_suffix_match(temperature); sm.has_value()) {
            inner_.set_suffix_hint(sm->match_len,
                                   std::span<const int32_t>(
                                       sm->tokens, static_cast<std::size_t>(std::max(0, sm->count))));
        }
        return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override {
        if (!verified_tokens.empty()) {
            solo_suffix().append(first_verified_pos, verified_tokens);
        }
        return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                              first_verified_pos, temperature, seed, stream);
    }

    MtpDrafter& mtp() noexcept { return inner_; }
    const MtpDrafter& mtp() const noexcept { return inner_; }
};

}  // namespace seppia::models::nemochonk
