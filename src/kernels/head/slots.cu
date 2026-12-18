#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/head/head_device.cuh"

#include <climits>
#include <cstdint>

namespace seppia::kernels::head {
namespace {

using namespace detail;

struct SlotSingleSelect {
    uint32_t hist[256];
    unsigned long long mass[256];
    uint32_t prefix;
    int nocut;
    int has_bad;
};

__device__ __forceinline__ bool bitmask_allows(const uint32_t* bm_row, int v) {
    if (bm_row == nullptr) return true;
    return ((bm_row[v >> 5] >> (v & 31)) & 1u) != 0u;
}

__device__ uint32_t slot_kth_key(const float* row, const uint32_t* bm_row, int vocab,
                                 float softcap, float inv_softcap, float inv_t, int k,
                                 SlotSingleSelect& s) {
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    int remaining = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += k_block) s.hist[b] = 0u;
        __syncthreads();
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const float x = bitmask_allows(bm_row, v) ? row[v] : -CUDART_INF_F;
            const uint32_t key = float_order_key(transform_logit(x, softcap, inv_softcap, inv_t));
            if ((key & mask) == prefix) atomicAdd(&s.hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            for (; b > 0; --b) {
                if (static_cast<int>(s.hist[b]) >= remaining) break;
                remaining -= static_cast<int>(s.hist[b]);
            }
            s.prefix = prefix | (static_cast<uint32_t>(b) << shift);
        }
        __syncthreads();
        prefix = s.prefix;
        mask |= 0xFFu << shift;
    }
    return prefix;
}

__device__ uint32_t slot_top_p_key(const float* row, const uint32_t* bm_row, int vocab,
                                   float softcap, float inv_softcap, float inv_t, uint32_t kth,
                                   float zmax, float inv_sum, unsigned long long limit,
                                   SlotSingleSelect& s) {
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    unsigned long long above = 0ULL;
    if (threadIdx.x == 0) s.nocut = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += k_block) s.mass[b] = 0ULL;
        __syncthreads();
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const float x = bitmask_allows(bm_row, v) ? row[v] : -CUDART_INF_F;
            const float z = transform_logit(x, softcap, inv_softcap, inv_t);
            const uint32_t key = float_order_key(z);
            if (key >= kth && (key & mask) == prefix) {
                const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
                if (q != 0ULL) atomicAdd(&s.mass[(key >> shift) & 255u], q);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            bool hit = false;
            for (; b >= 0; --b) {
                if (above + s.mass[b] > limit) {
                    hit = true;
                    break;
                }
                above += s.mass[b];
            }
            if (!hit) {
                s.nocut = 1;
                b = 0;
            }
            s.prefix = prefix | (static_cast<uint32_t>(b) << shift);
        }
        __syncthreads();
        if (s.nocut != 0) return kth;
        prefix = s.prefix;
        mask |= 0xFFu << shift;
    }
    return prefix;
}

__device__ void sample_one_row_device(const float* __restrict__ row, const uint32_t* __restrict__ bm_row,
                                      int vocab, const SlotSampling& ss, int step_offset,
                                      int32_t& out_tok, SlotError& out_err, Reduce& red,
                                      SlotSingleSelect& sel) {
    if (step_offset == 0 && ss.forced_token_id >= 0) {
        if (threadIdx.x == 0) {
            out_tok = ss.forced_token_id;
            out_err = SlotError::none;
        }
        return;
    }

    if (threadIdx.x == 0) sel.has_bad = 0;
    __syncthreads();

    const bool greedy = (ss.params.temperature <= 0.0f || ss.params.top_k == 1);
    const float softcap = ss.params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    const float inv_t = greedy ? 1.0f : (1.0f / ss.params.temperature);

    int local_bad = 0;
    float mx = -CUDART_INF_F;
    int best_i = INT_MAX;
    for (int v = threadIdx.x; v < vocab; v += k_block) {
        if (!bitmask_allows(bm_row, v)) continue;
        const float x = row[v];
        if (isnan(x) || (isinf(x) && x > 0.0f)) {
            local_bad = 1;
            continue;
        }
        const float z = transform_logit(x, softcap, inv_softcap, inv_t);
        if (z > -CUDART_INF_F) {
            update_best(z, v, mx, best_i);
        }
    }
    if (local_bad != 0) atomicExch(&sel.has_bad, 1);
    __syncthreads();
    if (sel.has_bad != 0) {
        if (threadIdx.x == 0) {
            out_tok = -1;
            out_err = SlotError::invalid_logits;
        }
        return;
    }

    if (greedy) {
        const int best = block_argmax(mx, best_i, red);
        if (threadIdx.x == 0) {
            if (best == INT_MAX) {
                out_tok = -1;
                out_err = SlotError::invalid_logits;
            } else {
                out_tok = best;
                out_err = SlotError::none;
            }
        }
        return;
    }

    const float zmax = block_max(mx, red);
    if (!(zmax > -CUDART_INF_F) || !isfinite(zmax)) {
        if (threadIdx.x == 0) {
            out_tok = -1;
            out_err = SlotError::invalid_logits;
        }
        return;
    }

    const int top_k = ss.params.top_k;
    const uint32_t kth =
        (top_k > 0 && top_k < vocab)
            ? slot_kth_key(row, bm_row, vocab, softcap, inv_softcap, inv_t, top_k, sel)
            : 0u;
    const uint32_t min_thr = min_p_order_key(zmax, ss.params.min_p);
    uint32_t thr = max(kth, min_thr);

    if (ss.params.top_p < 1.0f) {
        float s = 0.0f;
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            if (!bitmask_allows(bm_row, v)) continue;
            const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
            if (z > -CUDART_INF_F && float_order_key(z) >= kth) s += expf(z - zmax);
        }
        const float sum = block_sum(s, red);
        if (sum > 0.0f && isfinite(sum)) {
            const unsigned long long limit =
                static_cast<unsigned long long>(static_cast<double>(ss.params.top_p) * k_mass_one);
            const uint32_t p_thr = slot_top_p_key(row, bm_row, vocab, softcap, inv_softcap, inv_t,
                                                  kth, zmax, 1.0f / sum, limit, sel);
            if (sel.nocut == 0) thr = max(p_thr, min_thr);
        }
    }

    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    const unsigned long long seed = static_cast<unsigned long long>(ss.rng_seed);
    const unsigned long long counter =
        static_cast<unsigned long long>(ss.rng_counter) + static_cast<unsigned long long>(step_offset);
    for (int v = threadIdx.x; v < vocab; v += k_block) {
        if (!bitmask_allows(bm_row, v)) continue;
        const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
        if (z == -CUDART_INF_F) continue;
        if (float_order_key(z) < thr) continue;
        const float score = __fadd_rn(z, gumbel(seed, counter, 0u, static_cast<uint32_t>(v)));
        update_best(score, v, bv, bi);
    }
    const int best = block_argmax(bv, bi, red);
    if (threadIdx.x == 0) {
        if (best == INT_MAX) {
            out_tok = -1;
            out_err = SlotError::invalid_logits;
        } else {
            out_tok = best;
            out_err = SlotError::none;
        }
    }
}

__device__ __forceinline__ bool is_1pass_slot(const SlotInput& si, const SlotSampling& ss) {
    if (si.slot_id < 0 || ss.forced_token_id >= 0) return true;
    if (ss.params.temperature <= 0.0f || ss.params.top_k == 1) return true;
    return ss.params.top_k == 0 && ss.params.top_p >= 1.0f && ss.params.min_p <= 0.0f;
}

__global__ void __launch_bounds__(k_fast)
sample_slots_fast_kernel(const float* __restrict__ logits, int vocab, int64_t stride, int parts,
                         const SlotInput* __restrict__ slots,
                         const SlotSampling* __restrict__ sampling,
                         const uint32_t* __restrict__ bitmasks, int bitmask_stride_words,
                         SelectPartialsView part, uint32_t* __restrict__ done_counters,
                         int32_t* __restrict__ out_tokens, int32_t* __restrict__ out_accepted,
                         SlotError* __restrict__ out_errors) {
    __shared__ FastReduce red;
    __shared__ int s_bad;

    const int p = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const SlotInput si = slots[b];
    const SlotSampling ss = sampling[b];
    const bool active_1pass = (si.slot_id >= 0) && is_1pass_slot(si, ss);

    float* const pv = part.v + static_cast<std::size_t>(b) * k_fast_parts;
    int32_t* const pi = part.i + static_cast<std::size_t>(b) * k_fast_parts;

    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();

    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    if (active_1pass && ss.forced_token_id < 0) {
        const uint32_t* const bm_row =
            (ss.has_bitmask && bitmasks != nullptr && bitmask_stride_words > 0)
                ? (bitmasks + static_cast<int64_t>(b) * bitmask_stride_words)
                : nullptr;
        const float* const row = logits + static_cast<int64_t>(si.offset_rows) * stride;
        const bool greedy = (ss.params.temperature <= 0.0f || ss.params.top_k == 1);
        const float softcap = ss.params.softcap;
        const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
        const float inv_t = greedy ? 1.0f : (1.0f / ss.params.temperature);
        const unsigned long long seed = static_cast<unsigned long long>(ss.rng_seed);
        const unsigned long long counter = static_cast<unsigned long long>(ss.rng_counter);

        const int chunk = (vocab + parts - 1) / parts;
        const int v0 = p * chunk;
        const int v1 = min(vocab, v0 + chunk);
        int local_bad = 0;
        for (int v = v0 + static_cast<int>(threadIdx.x); v < v1; v += k_fast) {
            if (!bitmask_allows(bm_row, v)) continue;
            const float x = row[v];
            if (isnan(x) || (isinf(x) && x > 0.0f)) {
                local_bad = 1;
                continue;
            }
            const float z = transform_logit(x, softcap, inv_softcap, inv_t);
            if (z > -CUDART_INF_F) {
                const float score =
                    greedy ? z : __fadd_rn(z, gumbel(seed, counter, 0u, static_cast<uint32_t>(v)));
                update_best(score, v, bv, bi);
            }
        }
        if (local_bad != 0) atomicExch(&s_bad, 1);
        __syncthreads();
        fast_argmax(bv, bi, red);
    }

    if (threadIdx.x == 0) {
        if (active_1pass && ss.forced_token_id < 0) {
            pv[p] = (s_bad != 0) ? CUDART_NAN_F : bv;
            pi[p] = (s_bad != 0) ? -1 : bi;
        }
    }
    __threadfence();

    if (!finish_nparts(done_counters + b, parts, red)) return;

    if (threadIdx.x == 0) {
        if (si.slot_id < 0) {
            out_accepted[b] = 0;
            out_errors[b] = SlotError::none;
            return;
        }
        if (!active_1pass) return;
        if (ss.forced_token_id >= 0) {
            out_errors[b] = SlotError::none;
            out_accepted[b] = 1;
            out_tokens[si.offset_rows] = ss.forced_token_id;
            return;
        }
        bool any_bad = false;
        float best_v = -CUDART_INF_F;
        int best_i = INT_MAX;
        for (int k = 0; k < parts; ++k) {
            const float v = pv[k];
            const int idx = pi[k];
            if (idx < 0 || isnan(v)) {
                any_bad = true;
                break;
            }
            update_best(v, idx, best_v, best_i);
        }
        if (any_bad || best_i == INT_MAX) {
            out_errors[b] = SlotError::invalid_logits;
            out_accepted[b] = 0;
            out_tokens[si.offset_rows] = -1;
        } else {
            out_errors[b] = SlotError::none;
            out_accepted[b] = 1;
            out_tokens[si.offset_rows] = best_i;
        }
    }
}

__global__ void __launch_bounds__(k_block)
sample_slots_kernel(const float* __restrict__ logits, int vocab, int64_t stride,
                    const SlotInput* __restrict__ slots, const SlotSampling* __restrict__ sampling,
                    const uint32_t* __restrict__ bitmasks, int bitmask_stride_words,
                    int32_t* __restrict__ out_tokens, int32_t* __restrict__ out_accepted,
                    SlotError* __restrict__ out_errors, bool skip_1pass) {
    __shared__ Reduce red;
    __shared__ SlotSingleSelect sel;
    const int b = static_cast<int>(blockIdx.x);
    const SlotInput si = slots[b];
    if (si.slot_id < 0) {
        if (!skip_1pass && threadIdx.x == 0) {
            out_accepted[b] = 0;
            out_errors[b] = SlotError::none;
        }
        return;
    }
    const SlotSampling ss = sampling[b];
    if (skip_1pass && is_1pass_slot(si, ss)) return;
    const uint32_t* bm_row = (ss.has_bitmask && bitmasks != nullptr && bitmask_stride_words > 0)
                                 ? (bitmasks + static_cast<int64_t>(b) * bitmask_stride_words)
                                 : nullptr;
    const float* row = logits + static_cast<int64_t>(si.offset_rows) * stride;
    int32_t tok = -1;
    SlotError err = SlotError::none;
    sample_one_row_device(row, bm_row, vocab, ss, 0, tok, err, red, sel);
    if (threadIdx.x == 0) {
        out_errors[b] = err;
        if (err != SlotError::none) {
            out_accepted[b] = 0;
            out_tokens[si.offset_rows] = -1;
        } else {
            out_accepted[b] = 1;
            out_tokens[si.offset_rows] = tok;
        }
    }
}

__global__ void __launch_bounds__(k_block)
verify_coupled_rows_kernel(const float* __restrict__ logits, int bucket_slots, int vocab,
                           int64_t stride, const SlotInput* __restrict__ slots,
                           const SlotSampling* __restrict__ sampling,
                           const uint32_t* __restrict__ bitmasks, int bitmask_stride_words,
                           const TreeSpec* __restrict__ slot_trees,
                           int32_t* __restrict__ row_tokens, uint8_t* __restrict__ row_errors) {
    __shared__ Reduce red;
    __shared__ SlotSingleSelect sel;
    const int r = static_cast<int>(blockIdx.x);

    int owner = -1;
    int step_off = 0;
    for (int b = 0; b < bucket_slots; ++b) {
        const SlotInput si = slots[b];
        if (si.slot_id < 0) continue;
        const int r0 = si.offset_rows;
        const int r1 = r0 + 1 + si.draft_tokens;
        if (r >= r0 && r < r1) {
            owner = b;
            const int dt = r - r0;
            step_off = (slot_trees != nullptr && dt < k_max_tree_nodes)
                           ? static_cast<int>(slot_trees[b].depth[dt])
                           : dt;
            break;
        }
    }
    if (owner < 0) {
        if (threadIdx.x == 0) {
            row_tokens[r] = -1;
            row_errors[r] = static_cast<uint8_t>(SlotError::none);
        }
        return;
    }

    const SlotSampling ss = sampling[owner];
    const uint32_t* bm_row =
        (step_off == 0 && ss.has_bitmask && bitmasks != nullptr && bitmask_stride_words > 0)
            ? (bitmasks + static_cast<int64_t>(owner) * bitmask_stride_words)
            : nullptr;
    const float* row = logits + static_cast<int64_t>(r) * stride;
    int32_t tok = -1;
    SlotError err = SlotError::none;
    sample_one_row_device(row, bm_row, vocab, ss, step_off, tok, err, red, sel);
    if (threadIdx.x == 0) {
        row_tokens[r] = tok;
        row_errors[r] = static_cast<uint8_t>(err);
    }
}

template <bool FromArgmax>
__global__ void __launch_bounds__(64)
verify_coupled_commit_kernel(int bucket_slots, int vocab, const SlotInput* __restrict__ slots,
                             const SlotSampling* __restrict__ sampling,
                             const int32_t* __restrict__ draft_tokens,
                             const TreeSpec* __restrict__ slot_trees,
                             const int32_t* __restrict__ row_tokens,
                             const uint8_t* __restrict__ row_errors,
                             int32_t* __restrict__ out_tokens,
                             int32_t* __restrict__ out_accepted,
                             SlotError* __restrict__ out_errors,
                             SlotTreeCommit* __restrict__ out_commits) {
    const int b = static_cast<int>(threadIdx.x);
    if (b >= bucket_slots) return;
    const SlotInput si = slots[b];
    if (si.slot_id < 0) {
        out_accepted[b] = 0;
        out_errors[b] = SlotError::none;
        if (out_commits != nullptr) out_commits[b] = SlotTreeCommit{};
        return;
    }

    const int r0 = si.offset_rows;
    const int draft_count = si.draft_tokens > 0 ? si.draft_tokens : 0;
    const int draft_base = r0 - b;
    const int32_t forced_id = FromArgmax ? sampling[b].forced_token_id : -1;

    if (slot_trees != nullptr) {
        const TreeSpec& ts = slot_trees[b];
        const int n_nodes = max(1, min(ts.num_nodes, min(1 + draft_count, k_max_tree_nodes)));
        uint64_t path_u64 = 0ULL;
        out_errors[b] = SlotError::none;
        int cur = 0;
        int emitted = 0;
        while (cur >= 0 && cur < n_nodes && emitted < n_nodes) {
            if constexpr (!FromArgmax) {
                if (row_errors[r0 + cur] != 0u) {
                    out_errors[b] = SlotError::invalid_logits;
                    out_accepted[b] = 0;
                    out_tokens[r0] = -1;
                    if (out_commits != nullptr) out_commits[b] = SlotTreeCommit{};
                    return;
                }
            }
            const int32_t target_id =
                (FromArgmax && emitted == 0 && forced_id >= 0) ? forced_id : row_tokens[r0 + cur];
            if constexpr (FromArgmax) {
                if (target_id < 0 || target_id >= vocab) {
                    out_errors[b] = SlotError::invalid_logits;
                    out_accepted[b] = 0;
                    out_tokens[r0] = -1;
                    if (out_commits != nullptr) out_commits[b] = SlotTreeCommit{};
                    return;
                }
            }
            path_u64 |= (static_cast<uint64_t>(static_cast<uint8_t>(cur)) << (emitted * 8));
            out_tokens[r0 + emitted] = target_id;
            ++emitted;
            int next_c = -1;
            uint32_t cm = static_cast<uint32_t>(ts.child_mask[cur]);
            while (cm != 0u) {
                const int c = __ffs(static_cast<int>(cm)) - 1;
                cm &= (cm - 1u);
                if (c > cur && c < n_nodes && ts.tokens[c] == target_id) {
                    next_c = c;
                    break;
                }
            }
            if (next_c < 0) break;
            cur = next_c;
        }
        out_accepted[b] = emitted;
        if (out_commits != nullptr) {
            out_commits[b].count = static_cast<int8_t>(emitted);
#pragma unroll
            for (int j = 0; j < k_max_tree_nodes; ++j) {
                out_commits[b].path[j] = static_cast<int8_t>((path_u64 >> (j * 8)) & 0xFFu);
            }
        }
        return;
    }

    if constexpr (!FromArgmax) {
        for (int j = 0; j <= draft_count; ++j) {
            if (row_errors[r0 + j] != 0u) {
                out_errors[b] = SlotError::invalid_logits;
                out_accepted[b] = 0;
                out_tokens[r0] = -1;
                if (out_commits != nullptr) out_commits[b] = SlotTreeCommit{};
                return;
            }
        }
    }

    out_errors[b] = SlotError::none;
    int emitted = 0;
    for (int j = 0; j <= draft_count; ++j) {
        const int32_t target_id =
            (FromArgmax && j == 0 && forced_id >= 0) ? forced_id : row_tokens[r0 + j];
        if constexpr (FromArgmax) {
            if (target_id < 0 || target_id >= vocab) {
                out_errors[b] = SlotError::invalid_logits;
                out_accepted[b] = 0;
                out_tokens[r0] = -1;
                if (out_commits != nullptr) out_commits[b] = SlotTreeCommit{};
                return;
            }
        }
        out_tokens[r0 + j] = target_id;
        emitted = j + 1;
        if (j < draft_count) {
            const int32_t draft_id =
                draft_tokens != nullptr ? draft_tokens[draft_base + j] : -1;
            if (draft_id < 0 || draft_id >= vocab || draft_id != target_id) break;
        }
    }
    out_accepted[b] = emitted;
    if (out_commits != nullptr) {
        const int cnt = min(emitted, k_max_tree_nodes);
        out_commits[b].count = static_cast<int8_t>(cnt);
#pragma unroll
        for (int j = 0; j < k_max_tree_nodes; ++j) {
            out_commits[b].path[j] = (j < cnt) ? static_cast<int8_t>(j) : int8_t{0};
        }
    }
}

__device__ __forceinline__ float penalize_logit_slot(float z, int count, float presence,
                                                     float frequency, float repeat) {
    if (repeat != 1.0f) {
        z = z > 0.0f ? (z / repeat) : (z * repeat);
    }
    if (frequency != 0.0f) z -= frequency * static_cast<float>(count);
    if (presence != 0.0f) z -= presence;
    return z;
}

__global__ void __launch_bounds__(256)
apply_penalties_slots_kernel(float* __restrict__ logits, int vocab, int64_t stride,
                             const SlotInput* __restrict__ slots,
                             const SlotModifierDesc* __restrict__ mods,
                             const int32_t* __restrict__ draft_tokens) {
    const int b = static_cast<int>(blockIdx.y);
    const SlotInput si = slots[b];
    if (si.slot_id < 0) return;
    const SlotModifierDesc md = mods[b];
    if (!md.has_penalties || md.counts_dev == nullptr) return;
    const int v = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (v >= vocab) return;

    const int rows = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    int c = static_cast<int>(md.counts_dev[v]);
    float* base = logits + static_cast<int64_t>(si.offset_rows) * stride + v;
    if (rows == 1) {
        if (c > 0) {
            *base = penalize_logit_slot(*base, c, md.penalties.presence, md.penalties.frequency,
                                        md.penalties.repeat);
        }
        return;
    }

    const int32_t* dptr =
        (draft_tokens != nullptr && si.draft_tokens > 0) ? (draft_tokens + (si.offset_rows - b)) : nullptr;
    bool any_match = false;
    if (dptr != nullptr) {
        for (int j = 0; j < rows - 1; ++j) {
            if (__ldg(dptr + j) == v) {
                any_match = true;
                break;
            }
        }
    }
    if (c == 0 && !any_match) return;
    for (int r = 0; r < rows; ++r) {
        if (r > 0 && dptr != nullptr && __ldg(dptr + (r - 1)) == v) ++c;
        if (c > 0) {
            float* cell = base + static_cast<int64_t>(r) * stride;
            *cell = penalize_logit_slot(*cell, c, md.penalties.presence, md.penalties.frequency,
                                        md.penalties.repeat);
        }
    }
}

__global__ void __launch_bounds__(128)
apply_logit_bias_slots_kernel(float* __restrict__ logits, int vocab, int64_t stride,
                              const SlotInput* __restrict__ slots,
                              const SlotModifierDesc* __restrict__ mods) {
    const int b = static_cast<int>(blockIdx.y);
    const SlotInput si = slots[b];
    if (si.slot_id < 0) return;
    const SlotModifierDesc md = mods[b];
    const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (idx >= md.num_biases || md.bias_ids_dev == nullptr || md.bias_vals_dev == nullptr) return;
    const int32_t tok = md.bias_ids_dev[idx];
    if (tok < 0 || tok >= vocab) return;
    const float bias = md.bias_vals_dev[idx];
    if (bias == 0.0f) return;
    const int rows = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    for (int r = 0; r < rows; ++r) {
        atomicAdd(logits + static_cast<int64_t>(si.offset_rows + r) * stride + tok, bias);
    }
}

__global__ void __launch_bounds__(32)
verify_coupled_topk_slots_kernel(const int32_t* __restrict__ topk_ids,
                                 const float* __restrict__ topk_vals, int top_k, int vocab,
                                 const SlotInput* __restrict__ slots,
                                 const SlotSampling* __restrict__ sampling,
                                 const int32_t* __restrict__ draft_tokens,
                                 const TreeSpec* __restrict__ slot_trees,
                                 int32_t* __restrict__ out_tokens,
                                 int32_t* __restrict__ out_accepted,
                                 SlotError* __restrict__ out_errors,
                                 SlotTreeCommit* __restrict__ out_commits) {
    __shared__ float sm_z[k_max_pruned_topk];
    __shared__ float sm_w[k_max_pruned_topk];
    __shared__ int sm_cut;

    const int b = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const SlotInput si = slots[b];
    if (si.slot_id < 0) {
        if (lane == 0) {
            out_accepted[b] = 0;
            out_errors[b] = SlotError::none;
            if (out_commits != nullptr) out_commits[b] = SlotTreeCommit{};
        }
        return;
    }

    const SlotSampling ss = sampling[b];
    const int r0 = si.offset_rows;
    const int d_cnt = si.draft_tokens > 0 ? si.draft_tokens : 0;
    const int draft_base = r0 - b;
    const bool use_tree = (slot_trees != nullptr);
    const int n_nodes =
        use_tree ? max(1, min(slot_trees[b].num_nodes, min(1 + d_cnt, k_max_tree_nodes)))
                 : (1 + d_cnt);
    const bool greedy = (ss.params.temperature <= 0.0f || ss.params.top_k == 1);
    const float softcap = ss.params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    const float inv_t = greedy ? 1.0f : (1.0f / ss.params.temperature);
    const int eff_k =
        (ss.params.top_k > 0 && ss.params.top_k < top_k) ? ss.params.top_k : top_k;
    const unsigned long long seed = static_cast<unsigned long long>(ss.rng_seed);

    int emitted = 0;
    int cur = 0;
    uint64_t path_u64 = 0ULL;
    SlotError final_err = SlotError::none;

    for (int j = 0; j < n_nodes; ++j) {
        int32_t tgt = -1;
        SlotError row_err = SlotError::none;

        if (j == 0 && ss.forced_token_id >= 0) {
            tgt = ss.forced_token_id;
        } else {
            const std::size_t row_off =
                static_cast<std::size_t>(r0 + cur) * static_cast<std::size_t>(top_k);
            const int c0 = lane;
            const int c1 = lane + 32;
            const bool v0 = (c0 < eff_k);
            const bool v1 = (c1 < eff_k);
            const int32_t id0 = v0 ? topk_ids[row_off + c0] : INT_MAX;
            const int32_t id1 = v1 ? topk_ids[row_off + c1] : INT_MAX;
            const float x0 = v0 ? topk_vals[row_off + c0] : -CUDART_INF_F;
            const float x1 = v1 ? topk_vals[row_off + c1] : -CUDART_INF_F;
            const bool bad = (v0 && (isnan(x0) || (isinf(x0) && x0 > 0.0f))) ||
                             (v1 && (isnan(x1) || (isinf(x1) && x1 > 0.0f)));
            if (__any_sync(0xFFFFFFFFu, bad)) {
                row_err = SlotError::invalid_logits;
            } else if (greedy) {
                float bv = -CUDART_INF_F;
                int bi = INT_MAX;
                if (v0) {
                    const float z0 = transform_logit(x0, softcap, inv_softcap, 1.0f);
                    if (z0 > -CUDART_INF_F) update_best(z0, id0, bv, bi);
                }
                if (v1) {
                    const float z1 = transform_logit(x1, softcap, inv_softcap, 1.0f);
                    if (z1 > -CUDART_INF_F) update_best(z1, id1, bv, bi);
                }
                warp_argmax(bv, bi);
                tgt = (bi == INT_MAX) ? -1 : bi;
                if (tgt < 0 || tgt >= vocab) row_err = SlotError::invalid_logits;
            } else {
                const float z0 = v0 ? transform_logit(x0, softcap, inv_softcap, inv_t) : -CUDART_INF_F;
                const float z1 = v1 ? transform_logit(x1, softcap, inv_softcap, inv_t) : -CUDART_INF_F;
                float zmax = fmaxf(z0, z1);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    zmax = fmaxf(zmax, __shfl_xor_sync(0xFFFFFFFFu, zmax, off));
                }
                if (!(zmax > -CUDART_INF_F) || !isfinite(zmax)) {
                    row_err = SlotError::invalid_logits;
                } else {
                    const uint32_t min_thr = min_p_order_key(zmax, ss.params.min_p);
                    uint32_t thr = min_thr;
                    if (ss.params.top_p < 1.0f) {
                        const float w0 = (v0 && z0 > -CUDART_INF_F) ? expf(z0 - zmax) : 0.0f;
                        const float w1 = (v1 && z1 > -CUDART_INF_F) ? expf(z1 - zmax) : 0.0f;
                        float sum = w0 + w1;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                        }
                        if (v0) {
                            sm_z[c0] = z0;
                            sm_w[c0] = w0;
                        }
                        if (v1) {
                            sm_z[c1] = z1;
                            sm_w[c1] = w1;
                        }
                        __syncwarp();
                        if (lane == 0) {
                            int cut = eff_k - 1;
                            if (sum > 0.0f && isfinite(sum)) {
                                const float inv_sum = 1.0f / sum;
                                float cum = 0.0f;
                                for (int i = 0; i < eff_k; ++i) {
                                    cum += sm_w[i] * inv_sum;
                                    if (cum >= ss.params.top_p) {
                                        cut = i;
                                        break;
                                    }
                                }
                            }
                            sm_cut = cut;
                        }
                        __syncwarp();
                        const uint32_t p_thr = float_order_key(sm_z[sm_cut]);
                        if (p_thr > thr) thr = p_thr;
                    }

                    const unsigned long long counter =
                        static_cast<unsigned long long>(ss.rng_counter) +
                        static_cast<unsigned long long>(j);
                    float bv = -CUDART_INF_F;
                    int bi = INT_MAX;
                    if (v0 && z0 > -CUDART_INF_F && float_order_key(z0) >= thr) {
                        const float sc =
                            __fadd_rn(z0, gumbel(seed, counter, 0u, static_cast<uint32_t>(id0)));
                        update_best(sc, id0, bv, bi);
                    }
                    if (v1 && z1 > -CUDART_INF_F && float_order_key(z1) >= thr) {
                        const float sc =
                            __fadd_rn(z1, gumbel(seed, counter, 0u, static_cast<uint32_t>(id1)));
                        update_best(sc, id1, bv, bi);
                    }
                    warp_argmax(bv, bi);
                    tgt = (bi == INT_MAX) ? -1 : bi;
                    if (tgt < 0 || tgt >= vocab) row_err = SlotError::invalid_logits;
                }
            }
        }

        if (row_err != SlotError::none) {
            final_err = row_err;
            break;
        }

        int next_cur = -1;
        if (lane == 0) {
            out_tokens[r0 + j] = tgt;
            if (j < k_max_tree_nodes) {
                path_u64 |= (static_cast<uint64_t>(static_cast<uint8_t>(cur)) << (j * 8));
            }
            emitted = j + 1;
            if (use_tree) {
                uint32_t cm = static_cast<uint32_t>(slot_trees[b].child_mask[cur]);
                while (cm != 0u) {
                    const int c = __ffs(static_cast<int>(cm)) - 1;
                    cm &= (cm - 1u);
                    if (c > cur && c < n_nodes && slot_trees[b].tokens[c] == tgt) {
                        next_cur = c;
                        break;
                    }
                }
            } else if (j < d_cnt) {
                const int32_t draft_id =
                    draft_tokens != nullptr ? draft_tokens[draft_base + j] : -1;
                if (draft_id >= 0 && draft_id < vocab && draft_id == tgt) {
                    next_cur = j + 1;
                }
            }
        }
        next_cur = __shfl_sync(0xFFFFFFFFu, next_cur, 0);
        if (next_cur < 0) break;
        cur = next_cur;
    }

    if (lane == 0) {
        out_errors[b] = final_err;
        if (final_err != SlotError::none) {
            out_accepted[b] = 0;
            out_tokens[r0] = -1;
            if (out_commits != nullptr) out_commits[b] = SlotTreeCommit{};
        } else {
            out_accepted[b] = emitted;
            if (out_commits != nullptr) {
                out_commits[b].count = static_cast<int8_t>(min(emitted, k_max_tree_nodes));
#pragma unroll
                for (int j = 0; j < k_max_tree_nodes; ++j) {
                    out_commits[b].path[j] = static_cast<int8_t>((path_u64 >> (j * 8)) & 0xFFu);
                }
            }
        }
    }
}

}  // namespace

void apply_slot_modifiers_slots(float* logits_dev, int bucket_slots, int vocab,
                                int64_t logits_stride_elems, const SlotInput* slots_dev,
                                const SlotModifierDesc* modifiers_dev,
                                const int32_t* draft_tokens_dev, Stream stream) {
    SEPPIA_CHECK(bucket_slots >= 1 && bucket_slots <= k_max_active_slots,
                 "head::apply_slot_modifiers_slots: bucket_slots out of range");
    SEPPIA_CHECK(vocab > 0 && logits_stride_elems >= vocab,
                 "head::apply_slot_modifiers_slots: invalid vocab or stride");
    SEPPIA_CHECK(logits_dev != nullptr && slots_dev != nullptr && modifiers_dev != nullptr,
                 "head::apply_slot_modifiers_slots: null pointer");
    const dim3 pgrid(static_cast<unsigned>(math::ceil_div(vocab, 256)),
                     static_cast<unsigned>(bucket_slots));
    apply_penalties_slots_kernel<<<pgrid, 256, 0, stream>>>(logits_dev, vocab, logits_stride_elems,
                                                            slots_dev, modifiers_dev,
                                                            draft_tokens_dev);
    CUDA_CHECK(cudaGetLastError());
    constexpr int k_max_slot_logit_bias = 1024;
    const dim3 bgrid(static_cast<unsigned>(math::ceil_div(k_max_slot_logit_bias, 128)),
                     static_cast<unsigned>(bucket_slots));
    apply_logit_bias_slots_kernel<<<bgrid, 128, 0, stream>>>(logits_dev, vocab, logits_stride_elems,
                                                             slots_dev, modifiers_dev);
    CUDA_CHECK(cudaGetLastError());
}

void verify_coupled_argmax_slots(const int32_t* target_argmax_dev, int bucket_slots, int vocab,
                                 const SlotInput* slots_dev, const SlotSampling* sampling_dev,
                                 const int32_t* draft_tokens_dev, int32_t* out_tokens_dev,
                                 int32_t* out_accepted_dev, SlotError* out_errors_dev,
                                 Stream stream, const TreeSpec* slot_trees_dev,
                                 SlotTreeCommit* out_commits_dev) {
    SEPPIA_CHECK(bucket_slots >= 1 && bucket_slots <= k_max_active_slots && vocab > 0,
                 "head::verify_coupled_argmax_slots: invalid dimensions");
    SEPPIA_CHECK(target_argmax_dev != nullptr && slots_dev != nullptr && sampling_dev != nullptr &&
                     out_tokens_dev != nullptr && out_accepted_dev != nullptr &&
                     out_errors_dev != nullptr,
                 "head::verify_coupled_argmax_slots: null pointer");
    verify_coupled_commit_kernel<true><<<1, 64, 0, stream>>>(
        bucket_slots, vocab, slots_dev, sampling_dev, draft_tokens_dev, slot_trees_dev,
        target_argmax_dev, nullptr, out_tokens_dev, out_accepted_dev, out_errors_dev,
        out_commits_dev);
    CUDA_CHECK(cudaGetLastError());
}

void verify_coupled_topk_slots(const int32_t* topk_ids_dev, const float* topk_vals_dev, int top_k,
                               int bucket_slots, int vocab, const SlotInput* slots_dev,
                               const SlotSampling* sampling_dev, const int32_t* draft_tokens_dev,
                               int32_t* out_tokens_dev, int32_t* out_accepted_dev,
                               SlotError* out_errors_dev, Stream stream,
                               const TreeSpec* slot_trees_dev, SlotTreeCommit* out_commits_dev) {
    SEPPIA_CHECK(bucket_slots >= 1 && bucket_slots <= k_max_active_slots && vocab > 0 &&
                     top_k >= 1 && top_k <= k_max_pruned_topk,
                 "head::verify_coupled_topk_slots: invalid dimensions");
    SEPPIA_CHECK(topk_ids_dev != nullptr && topk_vals_dev != nullptr && slots_dev != nullptr &&
                     sampling_dev != nullptr && out_tokens_dev != nullptr &&
                     out_accepted_dev != nullptr && out_errors_dev != nullptr,
                 "head::verify_coupled_topk_slots: null pointer");
    verify_coupled_topk_slots_kernel<<<static_cast<unsigned>(bucket_slots), 32, 0, stream>>>(
        topk_ids_dev, topk_vals_dev, top_k, vocab, slots_dev, sampling_dev, draft_tokens_dev,
        slot_trees_dev, out_tokens_dev, out_accepted_dev, out_errors_dev, out_commits_dev);
    CUDA_CHECK(cudaGetLastError());
}

void sample_slots(const float* logits_dev, int bucket_slots, int vocab, int64_t logits_stride_elems,
                  const SlotInput* slots_dev, const SlotSampling* sampling_dev,
                  const uint32_t* bitmasks_dev, int bitmask_stride_words, int32_t* out_tokens_dev,
                  int32_t* out_accepted_dev, SlotError* out_errors_dev, const Workspace& ws,
                  Stream stream) {
    SEPPIA_CHECK(bucket_slots >= 1 && bucket_slots <= k_max_active_slots,
                 "head::sample_slots: bucket_slots out of range");
    SEPPIA_CHECK(vocab > 0 && logits_stride_elems >= vocab,
                 "head::sample_slots: invalid vocab or stride");
    SEPPIA_CHECK(logits_dev != nullptr && slots_dev != nullptr && sampling_dev != nullptr &&
                     out_tokens_dev != nullptr && out_accepted_dev != nullptr &&
                     out_errors_dev != nullptr,
                 "head::sample_slots: null pointer");
    const WorkspaceView wv = bind_workspace_view(ws, bucket_slots);
    const bool use_fast = (vocab >= 65536 && bucket_slots >= 1);
    if (use_fast) {
        const int parts =
            std::min(k_fast_parts, std::max(1, 256 / bucket_slots));
        const dim3 fgrid(static_cast<unsigned>(parts), static_cast<unsigned>(bucket_slots));
        sample_slots_fast_kernel<<<fgrid, k_fast, 0, stream>>>(
            logits_dev, vocab, logits_stride_elems, parts, slots_dev, sampling_dev, bitmasks_dev,
            bitmask_stride_words, wv.select, wv.select_done, out_tokens_dev, out_accepted_dev,
            out_errors_dev);
        CUDA_CHECK(cudaGetLastError());
    }
    sample_slots_kernel<<<static_cast<unsigned>(bucket_slots), k_block, 0, stream>>>(
        logits_dev, vocab, logits_stride_elems, slots_dev, sampling_dev, bitmasks_dev,
        bitmask_stride_words, out_tokens_dev, out_accepted_dev, out_errors_dev, use_fast);
    CUDA_CHECK(cudaGetLastError());
}

void verify_coupled(const float* logits_dev, int bucket_slots, int total_rows, int vocab,
                    int64_t logits_stride_elems, const SlotInput* slots_dev,
                    const SlotSampling* sampling_dev, const int32_t* draft_tokens_dev,
                    const uint32_t* bitmasks_dev, int bitmask_stride_words, int32_t* out_tokens_dev,
                    int32_t* out_accepted_dev, SlotError* out_errors_dev, const Workspace& ws,
                    Stream stream, const TreeSpec* slot_trees_dev,
                    SlotTreeCommit* out_commits_dev) {
    SEPPIA_CHECK(bucket_slots >= 1 && bucket_slots <= k_max_active_slots,
                 "head::verify_coupled: bucket_slots out of range");
    SEPPIA_CHECK(total_rows >= 1 && total_rows <= k_max_spec_verify_rows,
                 "head::verify_coupled: total_rows out of range");
    SEPPIA_CHECK(vocab > 0 && logits_stride_elems >= vocab,
                 "head::verify_coupled: invalid vocab or stride");
    SEPPIA_CHECK(logits_dev != nullptr && slots_dev != nullptr && sampling_dev != nullptr &&
                     out_tokens_dev != nullptr && out_accepted_dev != nullptr &&
                     out_errors_dev != nullptr,
                 "head::verify_coupled: null pointer");

    const WorkspaceView wv = bind_workspace_view(ws, total_rows);
    int32_t* row_tokens = wv.verify.target_argmax;
    auto* row_errors = reinterpret_cast<uint8_t*>(wv.verify.uniforms);

    verify_coupled_rows_kernel<<<static_cast<unsigned>(total_rows), k_block, 0, stream>>>(
        logits_dev, bucket_slots, vocab, logits_stride_elems, slots_dev, sampling_dev, bitmasks_dev,
        bitmask_stride_words, slot_trees_dev, row_tokens, row_errors);
    CUDA_CHECK(cudaGetLastError());

    verify_coupled_commit_kernel<false><<<1, 64, 0, stream>>>(
        bucket_slots, vocab, slots_dev, nullptr, draft_tokens_dev, slot_trees_dev, row_tokens,
        row_errors, out_tokens_dev, out_accepted_dev, out_errors_dev, out_commits_dev);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
