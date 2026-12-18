#pragma once

#include "core/math.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "seppia/draft.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head {

inline constexpr int k_fast_parts = 256;
inline constexpr int k_fast_max_rows = 8;
inline constexpr int k_max_batch_decode_m = 32;
inline constexpr int k_max_rows = k_max_spec_verify_rows;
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

struct SlotSampling {
    SamplingParams params{};
    PenaltyParams penalties{};
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    int32_t forced_token_id = -1;
    int32_t logprobs_top_k = 0;
    bool has_bitmask = false;
    bool has_modifiers = false;
    bool has_gumbel_coupling = false;
    bool want_logprobs = false;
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
static_assert(std::is_trivially_copyable_v<SlotSampling>);
static_assert(!std::is_polymorphic_v<SlotSampling>);
static_assert(std::is_trivially_copyable_v<AcceptResult>);
static_assert(std::is_trivially_copyable_v<VerifyScratch>);

struct SelectPartialsView {
    float* v = nullptr;
    int32_t* i = nullptr;
};

struct SoftmaxPartialsView {
    float* m = nullptr;
    float* s = nullptr;
    float* zmax = nullptr;
    float* sum = nullptr;
};

struct TruncStateView {
    unsigned long long* mass = nullptr;
    unsigned long long* above = nullptr;
    uint32_t* hist = nullptr;
    uint32_t* prefix = nullptr;
    int32_t* remaining = nullptr;
    uint32_t* kth = nullptr;
    uint32_t* min_thr = nullptr;
    uint32_t* thr = nullptr;
    int32_t* nocut = nullptr;
    float* zmax = nullptr;
    float* sum = nullptr;
    float* kept = nullptr;
    float* m = nullptr;
    float* s = nullptr;
};

struct VerifyInternalView {
    int32_t* target_argmax = nullptr;
    float* uniforms = nullptr;
    float* qstats = nullptr;
    float* residual_ws = nullptr;
};

struct BoundWorkspace {
    SelectPartialsView sel{};
    SoftmaxPartialsView sm{};
    TruncStateView tr{};
    VerifyInternalView vi{};
    uint32_t* counters = nullptr;
};

constexpr std::size_t select_partials_bytes(int rows) noexcept {
    if (rows <= 0) return 0;
    const std::size_t r = static_cast<std::size_t>(rows);
    return math::align_up(r * static_cast<std::size_t>(k_fast_parts) *
                              (sizeof(float) + sizeof(int32_t)),
                          k_workspace_align_bytes);
}

constexpr std::size_t softmax_partials_bytes(int rows) noexcept {
    if (rows <= 0) return 0;
    const std::size_t r = static_cast<std::size_t>(rows);
    return math::align_up(r * (2 * static_cast<std::size_t>(k_fast_parts) + 2) * sizeof(float),
                          k_workspace_align_bytes);
}

constexpr std::size_t trunc_state_bytes(int rows) noexcept {
    if (rows <= 0) return 0;
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t u64_bytes = r * (256 + 1) * sizeof(unsigned long long);
    const std::size_t u32_bytes =
        r * (256 + 2 * static_cast<std::size_t>(k_fast_parts) + 9) * sizeof(uint32_t);
    return math::align_up(u64_bytes + u32_bytes, k_workspace_align_bytes);
}

constexpr std::size_t verify_internal_bytes(int rows) noexcept {
    if (rows <= 0) return 0;
    const std::size_t r = static_cast<std::size_t>(rows);
    return math::align_up(
        r * (sizeof(int32_t) + 3 * sizeof(float)) +
            static_cast<std::size_t>(k_max_residual_blocks) * sizeof(float),
        k_workspace_align_bytes);
}

constexpr WorkspaceBytes workspace_bytes(int max_rows) noexcept {
    if (max_rows <= 0) return WorkspaceBytes{0, 0};
    const int r = max_rows > k_max_rows ? k_max_rows : max_rows;
    const std::size_t scratch = select_partials_bytes(r) + softmax_partials_bytes(r) +
                                trunc_state_bytes(r) + verify_internal_bytes(r);
    const std::size_t counters = math::align_up(
        static_cast<std::size_t>(3 * r) * sizeof(uint32_t), k_workspace_align_bytes);
    return WorkspaceBytes{scratch, counters};
}

inline BoundWorkspace bind_workspace(const Workspace& ws, int rows) noexcept {
    BoundWorkspace out{};
    if (rows <= 0 || ws.scratch == nullptr) return out;
    const std::size_t r = static_cast<std::size_t>(rows);
    auto* base = static_cast<std::byte*>(ws.scratch);

    auto* sel_base = base;
    out.sel.v = reinterpret_cast<float*>(sel_base);
    out.sel.i = reinterpret_cast<int32_t*>(out.sel.v + r * k_fast_parts);
    base += select_partials_bytes(rows);

    auto* sm_base = base;
    out.sm.m = reinterpret_cast<float*>(sm_base);
    out.sm.s = out.sm.m + r * k_fast_parts;
    out.sm.zmax = out.sm.s + r * k_fast_parts;
    out.sm.sum = out.sm.zmax + r;
    base += softmax_partials_bytes(rows);

    auto* tr_base = base;
    out.tr.mass = reinterpret_cast<unsigned long long*>(tr_base);
    out.tr.above = out.tr.mass + r * 256;
    out.tr.hist = reinterpret_cast<uint32_t*>(out.tr.above + r);
    out.tr.prefix = out.tr.hist + r * 256;
    out.tr.remaining = reinterpret_cast<int32_t*>(out.tr.prefix + r);
    out.tr.kth = reinterpret_cast<uint32_t*>(out.tr.remaining + r);
    out.tr.min_thr = out.tr.kth + r;
    out.tr.thr = out.tr.min_thr + r;
    out.tr.nocut = reinterpret_cast<int32_t*>(out.tr.thr + r);
    out.tr.zmax = reinterpret_cast<float*>(out.tr.nocut + r);
    out.tr.sum = out.tr.zmax + r;
    out.tr.kept = out.tr.sum + r;
    out.tr.m = out.tr.kept + r;
    out.tr.s = out.tr.m + r * k_fast_parts;
    base += trunc_state_bytes(rows);

    auto* vi_base = base;
    out.vi.target_argmax = reinterpret_cast<int32_t*>(vi_base);
    out.vi.uniforms = reinterpret_cast<float*>(out.vi.target_argmax + r);
    out.vi.qstats = out.vi.uniforms + r;
    out.vi.residual_ws = out.vi.qstats + r * 2;
    out.counters = ws.counters;
    return out;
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

struct SlotModifierDesc {
    const uint32_t* counts_dev = nullptr;
    const int32_t* bias_ids_dev = nullptr;
    const float* bias_vals_dev = nullptr;
    PenaltyParams penalties{};
    int32_t num_biases = 0;
    bool has_penalties = false;
};
static_assert(std::is_trivially_copyable_v<SlotModifierDesc>);
static_assert(!std::is_polymorphic_v<SlotModifierDesc>);

void apply_slot_modifiers_slots(float* logits_dev, int bucket_slots, int vocab,
                                int64_t logits_stride_elems, const SlotInput* slots_dev,
                                const SlotModifierDesc* modifiers_dev,
                                const int32_t* draft_tokens_dev, Stream stream);

void verify_coupled_argmax_slots(const int32_t* target_argmax_dev, int bucket_slots, int vocab,
                                 const SlotInput* slots_dev, const SlotSampling* sampling_dev,
                                 const int32_t* draft_tokens_dev, int32_t* out_tokens_dev,
                                 int32_t* out_accepted_dev, SlotError* out_errors_dev,
                                 Stream stream, const TreeSpec* slot_trees_dev = nullptr,
                                 SlotTreeCommit* out_commits_dev = nullptr);

void verify_coupled_topk_slots(const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                               int bucket_slots, int vocab, const SlotInput* slots_dev,
                               const SlotSampling* sampling_dev, const int32_t* draft_tokens_dev,
                               int32_t* out_tokens_dev, int32_t* out_accepted_dev,
                               SlotError* out_errors_dev, Stream stream,
                               const TreeSpec* slot_trees_dev = nullptr,
                               SlotTreeCommit* out_commits_dev = nullptr);

void sample_slots(const float* logits_dev, int bucket_slots, int vocab, int64_t logits_stride_elems,
                  const SlotInput* slots_dev, const SlotSampling* sampling_dev,
                  const uint32_t* bitmasks_dev, int bitmask_stride_words,
                  int32_t* out_tokens_dev, int32_t* out_accepted_dev, SlotError* out_errors_dev,
                  const Workspace& ws, Stream stream);

void verify_coupled(const float* logits_dev, int bucket_slots, int total_rows, int vocab,
                    int64_t logits_stride_elems, const SlotInput* slots_dev,
                    const SlotSampling* sampling_dev, const int32_t* draft_tokens_dev,
                    const uint32_t* bitmasks_dev, int bitmask_stride_words,
                    int32_t* out_tokens_dev, int32_t* out_accepted_dev, SlotError* out_errors_dev,
                    const Workspace& ws, Stream stream, const TreeSpec* slot_trees_dev = nullptr,
                    SlotTreeCommit* out_commits_dev = nullptr);

}  // namespace seppia::kernels::head
