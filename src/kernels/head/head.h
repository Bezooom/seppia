#pragma once

#include "core/math.h"
#include "kernels/common/tree_spec.h"
#include "seppia/draft.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head {

inline constexpr int k_fast_parts = 256;
inline constexpr int k_fast_max_rows = 8;
inline constexpr int k_residual_span = 1024;
inline constexpr int k_max_residual_blocks = 512;
inline constexpr int k_max_sparse_topk = 32;
inline constexpr std::size_t k_workspace_align_bytes = 256;

struct WorkspaceBytes {
    std::size_t scratch_bytes = 0;
    std::size_t counter_bytes = 0;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    uint32_t* counters = nullptr;
    std::size_t counter_bytes = 0;
};

struct SamplerRng {
    uint64_t seed = 0;
    uint64_t counter = 0;
};

struct SamplingParams {
    float temperature = 1.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float softcap = 0.0f;
    float min_p = 0.0f;
};

struct PenaltyParams {
    float presence = 0.0f;
    float frequency = 0.0f;
    float repeat = 1.0f;
};

struct AcceptResult {
    int32_t accepted = 0;
    int32_t next = 0;
};

struct VerifyScratch {
    float* probs_f32 = nullptr;
    float* resid_f32 = nullptr;
    const float* draft_qstats_f32 = nullptr;
    const int32_t* forced_target_dev = nullptr;
};

static_assert(std::is_trivially_copyable_v<WorkspaceBytes>);
static_assert(std::is_trivially_copyable_v<Workspace>);
static_assert(std::is_trivially_copyable_v<SamplerRng>);
static_assert(std::is_trivially_copyable_v<SamplingParams>);
static_assert(std::is_trivially_copyable_v<PenaltyParams>);
static_assert(std::is_trivially_copyable_v<AcceptResult>);
static_assert(std::is_trivially_copyable_v<VerifyScratch>);

struct alignas(256) SelectPartials {
    float v[k_fast_max_rows][k_fast_parts];
    int32_t i[k_fast_max_rows][k_fast_parts];
};

struct alignas(256) SoftmaxPartials {
    float m[k_fast_max_rows][k_fast_parts];
    float s[k_fast_max_rows][k_fast_parts];
    float zmax[k_fast_max_rows];
    float sum[k_fast_max_rows];
};

struct alignas(256) TruncState {
    uint32_t hist[k_fast_max_rows][256];
    unsigned long long mass[k_fast_max_rows][256];
    uint32_t prefix[k_fast_max_rows];
    int32_t remaining[k_fast_max_rows];
    unsigned long long above[k_fast_max_rows];
    uint32_t kth[k_fast_max_rows];
    uint32_t min_thr[k_fast_max_rows];
    uint32_t thr[k_fast_max_rows];
    int32_t nocut[k_fast_max_rows];
    float zmax[k_fast_max_rows];
    float sum[k_fast_max_rows];
    float kept[k_fast_max_rows];
    float m[k_fast_max_rows][k_fast_parts];
    float s[k_fast_max_rows][k_fast_parts];
};

struct alignas(256) VerifyInternal {
    int32_t target_argmax[k_fast_max_rows];
    float uniforms[k_fast_max_rows];
    float qstats[k_fast_max_rows * 2];
    float residual_ws[k_max_residual_blocks];
};

constexpr WorkspaceBytes workspace_bytes(int max_m) noexcept {
    if (max_m <= 0) return WorkspaceBytes{0, 0};
    const std::size_t scratch =
        math::align_up(sizeof(SelectPartials), k_workspace_align_bytes) +
        math::align_up(sizeof(SoftmaxPartials), k_workspace_align_bytes) +
        math::align_up(sizeof(TruncState), k_workspace_align_bytes) +
        math::align_up(sizeof(VerifyInternal), k_workspace_align_bytes);
    const std::size_t counters =
        math::align_up(static_cast<std::size_t>(3 * k_fast_max_rows) * sizeof(uint32_t),
                       k_workspace_align_bytes);
    return WorkspaceBytes{scratch, counters};
}

constexpr std::size_t verify_probs_bytes(int max_m, int vocab) noexcept {
    if (max_m <= 0 || vocab <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(max_m) * static_cast<std::size_t>(vocab) *
                              sizeof(float),
                          k_workspace_align_bytes);
}

constexpr std::size_t verify_resid_bytes(int vocab) noexcept {
    if (vocab <= 0) return 0;
    return math::align_up(static_cast<std::size_t>(vocab) * sizeof(float), k_workspace_align_bytes);
}

void argmax(const float* logits, int rows, int vocab, int64_t logits_stride_elems, int32_t* out,
            const Workspace& ws, Stream stream);

void sampling_probs(const float* logits, int rows, int vocab, int64_t logits_stride_elems,
                    const SamplingParams& params, float* probs, const Workspace& ws, Stream stream);

void sample(const float* logits, int rows, int vocab, int64_t logits_stride_elems,
            const SamplingParams& params, SamplerRng& rng, int32_t* out, const Workspace& ws,
            Stream stream);

void uniform(int n, SamplerRng& rng, float* out, Stream stream);

void verify_accept(const float* target_logits, int m, int vocab, int64_t target_stride_elems,
                   const ::seppia::draft::Proposal& proposal, const SamplingParams& params, SamplerRng& rng,
                   const VerifyScratch& scratch, AcceptResult* out, const Workspace& ws,
                   Stream stream);

constexpr int bitmask_words(int vocab) noexcept {
    return vocab > 0 ? math::ceil_div(vocab, 32) : 0;
}

constexpr int bitmask_stride_words(int vocab) noexcept {
    if (vocab <= 0) return 0;
    const std::size_t bytes =
        math::align_up(static_cast<std::size_t>(bitmask_words(vocab)) * sizeof(uint32_t),
                       k_workspace_align_bytes);
    return static_cast<int>(bytes / sizeof(uint32_t));
}

void apply_bitmask(float* logits, const uint32_t* bitmask, int rows, int vocab,
                   int64_t logits_stride_elems, int bitmask_stride_words, Stream stream);

void apply_penalties(float* logits, const uint32_t* counts, const int32_t* draft_tokens, int rows,
                     int vocab, int64_t logits_stride_elems, const PenaltyParams& params,
                     Stream stream);

void apply_logit_bias(float* logits, const int32_t* bias_ids, const float* bias_vals,
                      int num_biases, int rows, int vocab, int64_t logits_stride_elems,
                      Stream stream);

void update_token_counts(uint32_t* counts, const int32_t* tokens, int count_tokens, int delta,
                         int vocab, Stream stream);

void verify_accept_greedy(const int32_t* target_argmax, int m, const ::seppia::draft::Proposal& proposal,
                          AcceptResult* out, Stream stream);

void sample_sparse_topk(const int32_t* cand_ids_dev, const float* cand_logits_dev, int k_elems,
                        const float* temp_dev, const int32_t* top_k_dev, const float* top_p_dev,
                        const uint64_t* seed_dev, int step_idx, int32_t* out_token_dev,
                        int32_t* sparse_ids_out_dev, float* sparse_probs_out_dev, Stream stream,
                        float* top_prob_out_dev = nullptr);

inline constexpr int k_max_pruned_topk = 64;

void sample_topk(const int32_t* topk_ids, const float* topk_vals, int rows, int top_k,
                 const SamplingParams& params, SamplerRng& rng, int32_t* out, Stream stream);

void verify_accept_topk(const int32_t* topk_ids, const float* topk_vals, int m, int top_k,
                        const ::seppia::draft::Proposal& proposal, const SamplingParams& params,
                        SamplerRng& rng, AcceptResult* out, Stream stream);

void verify_accept_tree_greedy(const int32_t* target_argmax, const TreeSpec* tree_spec,
                               AcceptResult* accept_out, TreeCommit* commit_out,
                               int32_t* emitted_out, Stream stream);

void verify_accept_tree_topk(const int32_t* topk_ids, const float* topk_vals, int top_k,
                             const TreeSpec* tree_spec, const SamplingParams& params,
                             uint64_t rng_seed, uint64_t rng_counter, AcceptResult* accept_out,
                             TreeCommit* commit_out, int32_t* emitted_out, Stream stream);

}  // namespace seppia::kernels::head
