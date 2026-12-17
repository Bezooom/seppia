#pragma once

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/memory.h"
#include "kernels/head/head.h"
#include "models/common/batch.h"
#include "models/common/head_policy.h"
#include "seppia/engine.h"
#include "seppia/types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace seppia::models {

inline constexpr int k_penalty_chunk_tokens = 1024;
inline constexpr std::size_t k_penalty_align_bytes = 256;

struct PenaltyBuf {
    uint32_t* counts_dev = nullptr;
    int32_t* tokens_dev = nullptr;
    int32_t* bias_ids_dev = nullptr;
    float* bias_vals_dev = nullptr;
    int32_t* tokens_host = nullptr;
    int32_t* bias_ids_host = nullptr;
    float* bias_vals_host = nullptr;
    int vocab = 0;
};

constexpr std::size_t penalty_dev_bytes(int vocab) noexcept {
    if (vocab <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(vocab) * sizeof(uint32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float),
                          k_penalty_align_bytes);
}

constexpr std::size_t penalty_host_bytes() noexcept {
    return math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                          k_penalty_align_bytes) +
           math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(float),
                          k_penalty_align_bytes);
}

inline void bind_penalty_dev(void* base, int vocab, PenaltyBuf& out) noexcept {
    auto* p = static_cast<std::byte*>(base);
    out.vocab = vocab;
    out.counts_dev = reinterpret_cast<uint32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(vocab) * sizeof(uint32_t), k_penalty_align_bytes);
    out.tokens_dev = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_ids_dev = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_vals_dev = reinterpret_cast<float*>(p);
}

inline void bind_penalty_host(void* base, PenaltyBuf& out) noexcept {
    auto* p = static_cast<std::byte*>(base);
    out.tokens_host = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_penalty_chunk_tokens) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_ids_host = reinterpret_cast<int32_t*>(p);
    p += math::align_up(static_cast<std::size_t>(k_max_logit_bias) * sizeof(int32_t),
                        k_penalty_align_bytes);
    out.bias_vals_host = reinterpret_cast<float*>(p);
}

class LogitModifier {
  public:
    void begin(const PenaltyBuf& buf, const Sampling& sampling,
               std::span<const int32_t> prompt_ids, Stream stream);
    bool is_active() const noexcept { return has_penalties_ || num_biases_ > 0; }
    bool has_penalties() const noexcept { return has_penalties_; }
    const float* apply(const float* logits_dev, float* dst_logits_dev,
                       const int32_t* draft_tokens_dev, int rows, int64_t logits_stride_elems,
                       Stream stream) const;
    void commit(std::span<const int32_t> tokens, Stream stream);

  private:
    PenaltyBuf buf_{};
    kernels::head::PenaltyParams params_{};
    bool has_penalties_ = false;
    int repeat_last_n_ = 0;
    int tokens_host_pos_ = 0;
    int num_biases_ = 0;
    std::vector<int32_t> ring_;
    std::size_t ring_head_ = 0;
};

struct BitmaskBuf {
    uint32_t* host_words = nullptr;
    uint32_t* dev_words = nullptr;
    int words = 0;
    int stride_words = 0;
};

bool fill_constrained_bitmasks(TokenConstraint* constraint, std::span<const int32_t> draft_tokens,
                               uint32_t* host_dst, int words, int stride_words);

const float* apply_single_bitmask(const BitmaskBuf& bm, const float* logits_dev,
                                  float* dst_logits_dev, int vocab, int64_t logits_stride_elems,
                                  TokenConstraint* constraint, Stream stream);

void apply_batch_bitmask(const BitmaskBuf& bm, float* logits_dev, int vocab,
                         int64_t logits_stride_elems, std::span<const int32_t> draft_tokens,
                         TokenConstraint* constraint, Stream stream);

struct SamplerGraphKey {
    HeadPath head_path = HeadPath::dense_logits;
    uint16_t pruned_top_k = 0;
    bool has_bitmask = false;
    bool has_modifiers = false;
    bool has_logprobs = false;
    bool has_gumbel = false;

    constexpr bool operator==(const SamplerGraphKey&) const noexcept = default;
};

class Sampler {
  public:
    Sampler() = default;
    ~Sampler() = default;

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    static std::size_t per_slot_state_bytes(int vocab_size) noexcept;
    static std::size_t per_verify_row_bytes(int vocab_size) noexcept;

    void init(int vocab_size, int max_slots, int max_rows, float default_softcap = 0.0f,
              int pruned_max_m = 8, int pruned_max_k = 64);

    bool is_initialized() const noexcept { return vocab_size_ > 0 && max_slots_ > 0; }
    bool using_pinned_staging() const noexcept { return host_pinned_.data() != nullptr; }
    int vocab_size() const noexcept { return vocab_size_; }
    int max_slots() const noexcept { return max_slots_; }
    int max_rows() const noexcept { return max_rows_; }
    int bitmask_words() const noexcept { return bitmask_words_; }
    int bitmask_stride_words() const noexcept { return bitmask_stride_words_; }

    const SlotInput* slot_inputs_dev() const noexcept { return dev_slot_inputs_; }
    const SlotSampling* slot_sampling_dev() const noexcept { return dev_slot_sampling_; }
    const int32_t* draft_token_ids_dev() const noexcept { return dev_draft_token_ids_; }
    int32_t* sampled_tokens_dev() const noexcept { return dev_sampled_tokens_; }
    int32_t* slot_accepted_tokens_dev() const noexcept { return dev_slot_accepted_tokens_; }
    SlotError* slot_errors_dev() const noexcept { return dev_slot_errors_; }
    kernels::SlotTreeCommit* slot_tree_commits_dev() const noexcept {
        return dev_slot_tree_commits_;
    }

    void reset_slot(int slot_id, Stream stream);
    void copy_slot(int dst_slot, int src_slot, Stream stream);
    void set_slot_modifiers(int slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_ids, Stream stream);
    bool slot_has_modifiers(int slot_id) const noexcept;

    SamplerGraphKey select_graph_key(const BatchRequest& req, bool has_pruned,
                                     bool has_s8tc_q6k) const noexcept;

    void stage_request(const BatchRequest& req, Stream stream);
    void stage_prefill_slot(int32_t slot_id, int start_pos, int token_count, Stream stream);
    int32_t* draft_token_ids_dev_mut() const noexcept { return dev_draft_token_ids_; }

    void emit_apply_and_sample(float* logits_dev, int64_t logits_stride_elems,
                               const BatchRequest& req, Stream stream, bool has_modifiers = true,
                               const kernels::TreeSpec* slot_trees_dev = nullptr);

    void emit_sample_argmax(const int32_t* argmax_dev, const BatchRequest& req, Stream stream,
                            const kernels::TreeSpec* slot_trees_dev = nullptr);

    void emit_sample_topk(const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                          const BatchRequest& req, Stream stream,
                          const kernels::TreeSpec* slot_trees_dev = nullptr);

    BatchResult download_and_commit(const BatchRequest& req, Stream stream,
                                    const float* logits_dev = nullptr,
                                    int64_t logits_stride_elems = 0);

    SlotSampleResult sample_single_logits(int slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, const SlotSampling& sampling,
                                          const uint32_t* bitmask_host, int bitmask_stride_words,
                                          Stream stream);

  private:
    struct SlotPenalty {
        bool active = false;
        bool has_penalties = false;
        int repeat_last_n = 0;
        int num_biases = 0;
        kernels::head::PenaltyParams params{};
        std::vector<int32_t> ring;
        std::size_t ring_head = 0;
    };

    void commit_slot_tokens(int slot_id, std::span<const int32_t> tokens, Stream stream);
    uint32_t* slot_counts_dev(int slot_id) noexcept {
        return dev_penalty_counts_ + static_cast<std::size_t>(slot_id) *
                                         static_cast<std::size_t>(vocab_size_);
    }

    int vocab_size_ = 0;
    int max_slots_ = 0;
    int max_rows_ = 0;
    float default_softcap_ = 0.0f;
    int pruned_max_m_ = 8;
    int pruned_max_k_ = 64;
    int bitmask_words_ = 0;
    int bitmask_stride_words_ = 0;

    cuda::Arena dev_arena_;
    cuda::PinnedHost host_pinned_;
    std::vector<std::byte> host_pageable_;
    std::byte* host_base_ = nullptr;

    SlotInput* dev_slot_inputs_ = nullptr;
    SlotSampling* dev_slot_sampling_ = nullptr;
    kernels::head::SlotModifierDesc* dev_slot_modifiers_ = nullptr;
    int32_t* dev_draft_token_ids_ = nullptr;
    int32_t* dev_sampled_tokens_ = nullptr;
    int32_t* dev_slot_accepted_tokens_ = nullptr;
    SlotError* dev_slot_errors_ = nullptr;
    kernels::SlotTreeCommit* dev_slot_tree_commits_ = nullptr;
    uint32_t* dev_bitmasks_ = nullptr;
    uint32_t* dev_penalty_counts_ = nullptr;
    int32_t* dev_penalty_tokens_ = nullptr;
    int32_t* dev_bias_ids_ = nullptr;
    float* dev_bias_vals_ = nullptr;
    float* dev_single_logits_scratch_ = nullptr;
    kernels::head::Workspace head_ws_{};

    SlotInput* host_slot_inputs_ = nullptr;
    SlotSampling* host_slot_sampling_ = nullptr;
    kernels::head::SlotModifierDesc* host_slot_modifiers_ = nullptr;
    int32_t* host_draft_token_ids_ = nullptr;
    int32_t* host_sampled_tokens_ = nullptr;
    int32_t* host_slot_accepted_tokens_ = nullptr;
    SlotError* host_slot_errors_ = nullptr;
    kernels::SlotTreeCommit* host_slot_tree_commits_ = nullptr;
    uint32_t* host_bitmasks_ = nullptr;
    int32_t* host_penalty_tokens_ = nullptr;
    int32_t* host_bias_ids_ = nullptr;
    float* host_bias_vals_ = nullptr;

    std::vector<SlotPenalty> slot_penalties_;
    std::vector<TokenLogprob> host_logprobs_;
    std::vector<float> host_logprob_row_;
};

}  // namespace seppia::models
