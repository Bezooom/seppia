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

__device__ __forceinline__ unsigned long long slot_fixed_mass(float p) {
    return static_cast<unsigned long long>(static_cast<double>(p) * k_mass_one);
}

__device__ __forceinline__ uint32_t slot_min_p_key(float zmax, float min_p) {
    if (min_p <= 0.0f) return 0u;
    const float min_z = min_p >= 1.0f ? zmax : fminf(zmax + logf(min_p), zmax);
    return float_order_key(min_z);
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
                const unsigned long long q = slot_fixed_mass(expf(z - zmax) * inv_sum);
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
    const uint32_t min_thr = slot_min_p_key(zmax, ss.params.min_p);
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

__global__ void __launch_bounds__(k_block)
sample_slots_kernel(const float* __restrict__ logits, int vocab, int64_t stride,
                    const SlotInput* __restrict__ slots, const SlotSampling* __restrict__ sampling,
                    const uint32_t* __restrict__ bitmasks, int bitmask_stride_words,
                    int32_t* __restrict__ out_tokens, int32_t* __restrict__ out_accepted,
                    SlotError* __restrict__ out_errors) {
    __shared__ Reduce red;
    __shared__ SlotSingleSelect sel;
    const int b = static_cast<int>(blockIdx.x);
    const SlotInput si = slots[b];
    if (si.slot_id < 0) {
        if (threadIdx.x == 0) {
            out_accepted[b] = 0;
            out_errors[b] = SlotError::none;
        }
        return;
    }
    const SlotSampling ss = sampling[b];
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
            step_off = r - r0;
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

__global__ void __launch_bounds__(64)
verify_coupled_commit_kernel(int bucket_slots, int vocab, const SlotInput* __restrict__ slots,
                             const int32_t* __restrict__ draft_tokens,
                             const int32_t* __restrict__ row_tokens,
                             const uint8_t* __restrict__ row_errors,
                             int32_t* __restrict__ out_tokens,
                             int32_t* __restrict__ out_accepted,
                             SlotError* __restrict__ out_errors) {
    const int b = static_cast<int>(threadIdx.x);
    if (b >= bucket_slots) return;
    const SlotInput si = slots[b];
    if (si.slot_id < 0) {
        out_accepted[b] = 0;
        out_errors[b] = SlotError::none;
        return;
    }

    const int r0 = si.offset_rows;
    const int d_cnt = si.draft_tokens > 0 ? si.draft_tokens : 0;
    const int draft_base = r0 - b;

    for (int j = 0; j <= d_cnt; ++j) {
        if (row_errors[r0 + j] != 0u) {
            out_errors[b] = SlotError::invalid_logits;
            out_accepted[b] = 0;
            out_tokens[r0] = -1;
            return;
        }
    }

    out_errors[b] = SlotError::none;
    int emitted = 0;
    for (int j = 0; j <= d_cnt; ++j) {
        const int32_t tgt = row_tokens[r0 + j];
        out_tokens[r0 + j] = tgt;
        emitted = j + 1;
        if (j < d_cnt) {
            const int32_t draft_id =
                draft_tokens != nullptr ? draft_tokens[draft_base + j] : -1;
            if (draft_id < 0 || draft_id >= vocab || draft_id != tgt) break;
        }
    }
    out_accepted[b] = emitted;
}

}  // namespace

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
    (void)bind_workspace_view(ws, bucket_slots);
    sample_slots_kernel<<<static_cast<unsigned>(bucket_slots), k_block, 0, stream>>>(
        logits_dev, vocab, logits_stride_elems, slots_dev, sampling_dev, bitmasks_dev,
        bitmask_stride_words, out_tokens_dev, out_accepted_dev, out_errors_dev);
    CUDA_CHECK(cudaGetLastError());
}

void verify_coupled(const float* logits_dev, int bucket_slots, int total_rows, int vocab,
                    int64_t logits_stride_elems, const SlotInput* slots_dev,
                    const SlotSampling* sampling_dev, const int32_t* draft_tokens_dev,
                    const uint32_t* bitmasks_dev, int bitmask_stride_words, int32_t* out_tokens_dev,
                    int32_t* out_accepted_dev, SlotError* out_errors_dev, const Workspace& ws,
                    Stream stream) {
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
        bitmask_stride_words, row_tokens, row_errors);
    CUDA_CHECK(cudaGetLastError());

    verify_coupled_commit_kernel<<<1, 64, 0, stream>>>(
        bucket_slots, vocab, slots_dev, draft_tokens_dev, row_tokens, row_errors, out_tokens_dev,
        out_accepted_dev, out_errors_dev);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
