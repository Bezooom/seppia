#include "kernels/attn/sparse_indexer.h"
#include "kernels/attn/mla_common.cuh"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::sparse_indexer {
namespace {

using mla::detail::YarnCoeff;
using mla::detail::ceil_ue8m0_exp;
using mla::detail::dequant_e2m1_nibble;
using mla::detail::k_mxfp4_amax_floor;
using mla::detail::make_yarn_coeff;
using mla::detail::paged_row_offset;
using mla::detail::pair_inv_freq;
using mla::detail::quant_e2m1_nibble;
using mla::detail::ue8m0_to_f32;

constexpr int k_keys_per_warp = 8;

__global__ void __launch_bounds__(64)
pack_k_mxfp4_kernel(const __nv_bfloat16* __restrict__ k_unrot, int count, int dst_offset,
                    const int32_t* __restrict__ dst_offset_dev, int compress_ratio,
                    uint8_t* __restrict__ cache_out, const int32_t* __restrict__ block_table,
                    int page_tokens, YarnCoeff yc, mla::LatentKvFormat kv_format) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= count) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int base = (dst_offset_dev != nullptr) ? __ldg(dst_offset_dev) : dst_offset;
    const int dst_row_idx = base + row;
    const int64_t pos = static_cast<int64_t>(dst_row_idx) * static_cast<int64_t>(compress_ratio);

    const __nv_bfloat16* src = k_unrot + static_cast<std::size_t>(row) * k_indexer_head_dim;
    float v0 = __bfloat162float(src[tid * 2]);
    float v1 = __bfloat162float(src[tid * 2 + 1]);

    if (tid >= (k_indexer_head_dim - k_indexer_rope_dim) / 2) {
        const int pair = tid - (k_indexer_head_dim - k_indexer_rope_dim) / 2;
        const float inv_freq = pair_inv_freq(pair, yc);
        float s = 0.0f;
        float c = 0.0f;
        sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
        const float ce = c * yc.attn_scale;
        const float se = s * yc.attn_scale;
        const float r0 = fmaf(v0, ce, -v1 * se);
        const float r1 = fmaf(v0, se, v1 * ce);
        v0 = r0;
        v1 = r1;
    }

    const std::size_t rbytes = (kv_format == mla::LatentKvFormat::fp16)
                                   ? static_cast<std::size_t>(k_indexer_row_fp16_bytes)
                                   : static_cast<std::size_t>(k_indexer_row_mxfp4_bytes);
    uint8_t* dst = cache_out + paged_row_offset(dst_row_idx, rbytes, block_table, page_tokens);
    if (kv_format == mla::LatentKvFormat::fp16) {
        auto* dst_h2 = reinterpret_cast<__half2*>(dst);
        dst_h2[tid] = __floats2half2_rn(v0, v1);
        return;
    }

    const int blk = tid >> 4;
    const int sub = tid & 15;
    const uint32_t gmask = 0xFFFFu << ((tid & 31) & ~15);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    amax = fmaxf(amax, k_mxfp4_amax_floor);

    const uint8_t exp_b = ceil_ue8m0_exp(amax * (1.0f / 6.0f));
    const float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254u - exp_b));
    const uint8_t q0 = quant_e2m1_nibble(v0 * inv_sc);
    const uint8_t q1 = quant_e2m1_nibble(v1 * inv_sc);
    dst[blk * 16 + sub] = static_cast<uint8_t>(q0 | (q1 << 4));
    if (sub == 0) {
        dst[64 + blk] = exp_b;
    }
    if (tid < 12) {
        dst[68 + tid] = 0u;
    }
}

__device__ __forceinline__ uint32_t safe_score_key(float s) {
    if (isnan(s)) return 0u;
    return float_order_key(s + 0.0f);
}

template <bool Masked, mla::LatentKvFormat KvFmt>
__global__ void __launch_bounds__(256)
score_rows_tiled_kernel(const __nv_bfloat16* __restrict__ iq, const float* __restrict__ iw,
                        const uint8_t* __restrict__ ik_cache, const int32_t* __restrict__ block_table,
                        int tokens, int heads, int compress_len,
                        const int32_t* __restrict__ compress_len_dev, int pos_base,
                        const int32_t* __restrict__ pos_dev, int compress_ratio, int top_k,
                        int page_tokens, int scratch_stride, float weight_scale,
                        int candidate_block_size, const uint8_t* __restrict__ candidate_block_mask,
                        int candidate_mask_stride, float* __restrict__ scores_out) {
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= tokens) return;
    const int clen = (compress_len_dev != nullptr) ? __ldg(compress_len_dev) : compress_len;
    if (clen <= top_k || clen <= 0) return;

    const int pos = (pos_dev != nullptr) ? __ldg(pos_dev + tok) : (pos_base + tok);
    const int valid_len = min(clen, (pos + 1) / compress_ratio);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (static_cast<int>(blockIdx.x) * 8 + warp) * k_keys_per_warp;
    if (row_base >= clen) return;

    float* out_row = scores_out + static_cast<std::size_t>(tok) * scratch_stride;
    if (row_base >= valid_len) {
        if (lane < k_keys_per_warp && row_base + lane < clen) {
            out_row[row_base + lane] = -CUDART_INF_F;
        }
        return;
    }

    uint8_t active_mask = 0u;
#pragma unroll
    for (int k = 0; k < k_keys_per_warp; ++k) {
        const int r = row_base + k;
        if (r < valid_len) {
            bool keep = true;
            if constexpr (Masked) {
                const int blk = r / candidate_block_size;
                if (blk < candidate_mask_stride) {
                    keep = (__ldg(candidate_block_mask +
                                  static_cast<std::size_t>(tok) * candidate_mask_stride + blk) != 0u);
                }
            }
            if (keep) active_mask |= static_cast<uint8_t>(1u << k);
        }
    }

    if (active_mask == 0u) {
        if (lane < k_keys_per_warp && row_base + lane < clen) {
            out_row[row_base + lane] = -CUDART_INF_F;
        }
        return;
    }

    constexpr std::size_t k_rbytes = (KvFmt == mla::LatentKvFormat::fp16)
                                         ? static_cast<std::size_t>(k_indexer_row_fp16_bytes)
                                         : static_cast<std::size_t>(k_indexer_row_mxfp4_bytes);
    float kv0[k_keys_per_warp];
    float kv1[k_keys_per_warp];
    float kv2[k_keys_per_warp];
    float kv3[k_keys_per_warp];
    float total[k_keys_per_warp];

#pragma unroll
    for (int k = 0; k < k_keys_per_warp; ++k) {
        total[k] = 0.0f;
        if ((active_mask & (1u << k)) != 0u) {
            const int r = row_base + k;
            const uint8_t* kptr = ik_cache + paged_row_offset(r, k_rbytes, block_table, page_tokens);
            if constexpr (KvFmt == mla::LatentKvFormat::fp16) {
                const auto* kh = reinterpret_cast<const __half2*>(kptr);
                const float2 a = __half22float2(__ldg(kh + lane * 2));
                const float2 b = __half22float2(__ldg(kh + lane * 2 + 1));
                kv0[k] = a.x;
                kv1[k] = a.y;
                kv2[k] = b.x;
                kv3[k] = b.y;
            } else {
                const int blk = lane >> 3;
                const float sc = ue8m0_to_f32(__ldg(kptr + 64 + blk));
                const uint8_t b0 = __ldg(kptr + lane * 2);
                const uint8_t b1 = __ldg(kptr + lane * 2 + 1);
                kv0[k] = dequant_e2m1_nibble(b0 & 0xFu) * sc;
                kv1[k] = dequant_e2m1_nibble(b0 >> 4) * sc;
                kv2[k] = dequant_e2m1_nibble(b1 & 0xFu) * sc;
                kv3[k] = dequant_e2m1_nibble(b1 >> 4) * sc;
            }
        } else {
            kv0[k] = 0.0f;
            kv1[k] = 0.0f;
            kv2[k] = 0.0f;
            kv3[k] = 0.0f;
        }
    }

    const __nv_bfloat16* qbase = iq + static_cast<std::size_t>(tok) * heads * k_indexer_head_dim;
    const float* wbase = iw + static_cast<std::size_t>(tok) * heads;

    for (int h = 0; h < heads; ++h) {
        const __nv_bfloat16* qh = qbase + static_cast<std::size_t>(h) * k_indexer_head_dim;
        const float q0 = __bfloat162float(__ldg(qh + lane * 4 + 0));
        const float q1 = __bfloat162float(__ldg(qh + lane * 4 + 1));
        const float q2 = __bfloat162float(__ldg(qh + lane * 4 + 2));
        const float q3 = __bfloat162float(__ldg(qh + lane * 4 + 3));
        const float wh = __ldg(wbase + h) * weight_scale;

#pragma unroll
        for (int k = 0; k < k_keys_per_warp; ++k) {
            float dot = fmaf(q0, kv0[k], fmaf(q1, kv1[k], fmaf(q2, kv2[k], q3 * kv3[k])));
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                total[k] = fmaf(fmaxf(dot, 0.0f), wh, total[k]);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < k_keys_per_warp; ++k) {
            const int r = row_base + k;
            if (r < clen) {
                out_row[r] = ((active_mask & (1u << k)) != 0u) ? total[k] : -CUDART_INF_F;
            }
        }
    }
}

__device__ __forceinline__ int block_sum_i32_256(int v, int (&sm)[8]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    int tot = (lane < 8) ? sm[lane] : 0;
    __syncthreads();
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
    return __shfl_sync(0xFFFFFFFFu, tot, 0);
}

__device__ __forceinline__ void block_sort_asc_i32(int32_t* arr, int n) {
    const int tid = static_cast<int>(threadIdx.x);
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    for (int i = n + tid; i < p2; i += 256) arr[i] = 0x7FFFFFFF;
    __syncthreads();
    for (int k = 2; k <= p2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p2; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int32_t a = arr[i];
                    const int32_t b = arr[ixj];
                    if ((asc && a > b) || (!asc && a < b)) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint32_t block_max_key(const float* __restrict__ srow, int b, int bsz,
                                                  int valid_len, int newest_blk) {
    if (b == newest_blk) return 0xFFFFFFFFu;
    const int r0 = b * bsz;
    const int r1 = min(r0 + bsz, valid_len);
    uint32_t best = 0u;
    for (int r = r0; r < r1; ++r) {
        const uint32_t k = safe_score_key(__ldg(srow + r));
        if (k > best) best = k;
    }
    return best;
}

__device__ __forceinline__ void emit_candidate_block_mask(
    const float* __restrict__ srow, int valid_len, int bsz, int candidate_topk_blocks,
    uint8_t* __restrict__ mask_row, int mask_stride, int (&sm_sum)[8], int& s_out_cnt) {
    if (mask_row == nullptr || mask_stride <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_blocks = (valid_len > 0 && bsz > 0) ? ((valid_len + bsz - 1) / bsz) : 0;
    const int lim = min(n_blocks, mask_stride);

    for (int b = lim + tid; b < mask_stride; b += 256) mask_row[b] = 0u;
    if (lim <= 0) return;
    if (lim <= candidate_topk_blocks) {
        for (int b = tid; b < lim; b += 256) mask_row[b] = 1u;
        __syncthreads();
        return;
    }

    const int newest_blk = (valid_len - 1) / bsz;
    uint32_t lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t mid = lo | (1u << bit);
        int local_ge = 0;
        for (int b = tid; b < lim; b += 256) {
            if (block_max_key(srow, b, bsz, valid_len, newest_blk) >= mid) ++local_ge;
        }
        if (block_sum_i32_256(local_ge, sm_sum) >= candidate_topk_blocks) {
            lo = mid;
        }
    }
    const uint32_t thresh = lo;

    if (tid == 0) s_out_cnt = 0;
    __syncthreads();
    for (int b = tid; b < lim; b += 256) {
        const bool gt = (block_max_key(srow, b, bsz, valid_len, newest_blk) > thresh);
        mask_row[b] = gt ? 1u : 0u;
        if (gt) atomicAdd(&s_out_cnt, 1);
    }
    __syncthreads();

    int have = s_out_cnt;
    if (have < candidate_topk_blocks) {
        int rem = candidate_topk_blocks - have;
        for (int base = 0; base < lim && rem > 0; base += 256) {
            const int b = base + tid;
            const bool eq =
                (b < lim) && (block_max_key(srow, b, bsz, valid_len, newest_blk) == thresh);
            const uint32_t warp_m = __ballot_sync(0xFFFFFFFFu, eq);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            if (lane == 0) sm_sum[warp] = __popc(warp_m);
            __syncthreads();
            int warp_off = 0;
            for (int w = 0; w < warp; ++w) warp_off += sm_sum[w];
            const int rank = warp_off + __popc(warp_m & ((1u << lane) - 1u));
            if (eq && rank < rem) {
                mask_row[b] = 1u;
            }
            int chunk_eq = 0;
            for (int w = 0; w < 8; ++w) chunk_eq += sm_sum[w];
            const int take = min(rem, chunk_eq);
            have += take;
            rem -= take;
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256)
select_topk_radix_kernel(const float* __restrict__ scores, int tokens, int compress_len,
                         const int32_t* __restrict__ compress_len_dev, int pos_base,
                         const int32_t* __restrict__ pos_dev, int compress_ratio, int top_k,
                         int scratch_stride, int candidate_block_size, int candidate_topk_blocks,
                         IndexMode mode, int32_t* __restrict__ out_indices,
                         uint8_t* __restrict__ out_candidate_block_mask,
                         int candidate_mask_stride) {
    __shared__ int sm_sum[8];
    __shared__ int s_out_cnt;
    __shared__ int32_t s_sel[512];
    __shared__ int32_t s_blks[512];

    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int clen = (compress_len_dev != nullptr) ? __ldg(compress_len_dev) : compress_len;
    const int pos = (pos_dev != nullptr) ? __ldg(pos_dev + tok) : (pos_base + tok);
    const int valid_len = (clen > 0) ? min(clen, (pos + 1) / compress_ratio) : 0;
    int32_t* dst = out_indices + static_cast<std::size_t>(tok) * top_k;
    uint8_t* mask_row =
        (out_candidate_block_mask != nullptr && candidate_mask_stride > 0)
            ? (out_candidate_block_mask + static_cast<std::size_t>(tok) * candidate_mask_stride)
            : nullptr;

    if (valid_len <= 0) {
        for (int i = tid; i < top_k; i += 256) dst[i] = -1;
        if (mask_row != nullptr) {
            for (int b = tid; b < candidate_mask_stride; b += 256) mask_row[b] = 0u;
        }
        return;
    }

    if (clen <= top_k || valid_len <= top_k) {
        for (int i = tid; i < top_k; i += 256) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        if (mask_row != nullptr) {
            const int bsz = max(1, candidate_block_size);
            const int n_blocks = (valid_len + bsz - 1) / bsz;
            for (int b = tid; b < candidate_mask_stride; b += 256) {
                mask_row[b] = (b < n_blocks) ? 1u : 0u;
            }
        }
        return;
    }

    const float* srow = scores + static_cast<std::size_t>(tok) * scratch_stride;
    if (mask_row != nullptr) {
        emit_candidate_block_mask(srow, valid_len, max(1, candidate_block_size),
                                  max(1, candidate_topk_blocks), mask_row, candidate_mask_stride,
                                  sm_sum, s_out_cnt);
    }

    const bool block_mode = (mode == IndexMode::level2 && candidate_block_size > 1);

    if (!block_mode) {
        uint32_t lo = 0u;
        for (int bit = 31; bit >= 0; --bit) {
            const uint32_t mid = lo | (1u << bit);
            int local_ge = 0;
            for (int j = tid; j < valid_len; j += 256) {
                if (safe_score_key(__ldg(srow + j)) >= mid) ++local_ge;
            }
            const int cnt_ge = block_sum_i32_256(local_ge, sm_sum);
            if (cnt_ge >= top_k) {
                lo = mid;
            }
        }
        const uint32_t thresh = lo;

        if (tid == 0) s_out_cnt = 0;
        __syncthreads();

        for (int j = tid; j < valid_len; j += 256) {
            if (safe_score_key(__ldg(srow + j)) > thresh) {
                const int slot = atomicAdd(&s_out_cnt, 1);
                if (slot < top_k) s_sel[slot] = j;
            }
        }
        __syncthreads();

        int have = min(s_out_cnt, top_k);
        if (have < top_k) {
            int rem = top_k - have;
            for (int base = 0; base < valid_len && rem > 0; base += 256) {
                const int j = base + tid;
                const bool eq = (j < valid_len) && (safe_score_key(__ldg(srow + j)) == thresh);
                const uint32_t warp_m = __ballot_sync(0xFFFFFFFFu, eq);
                const int warp = tid >> 5;
                const int lane = tid & 31;
                if (lane == 0) sm_sum[warp] = __popc(warp_m);
                __syncthreads();
                int warp_off = 0;
                for (int w = 0; w < warp; ++w) warp_off += sm_sum[w];
                const int rank = warp_off + __popc(warp_m & ((1u << lane) - 1u));
                if (eq && rank < rem) {
                    s_sel[have + rank] = j;
                }
                int chunk_eq = 0;
                for (int w = 0; w < 8; ++w) chunk_eq += sm_sum[w];
                const int take = min(rem, chunk_eq);
                have += take;
                rem -= take;
                __syncthreads();
            }
        }

        block_sort_asc_i32(s_sel, have);
        for (int i = tid; i < top_k; i += 256) {
            dst[i] = (i < have) ? s_sel[i] : -1;
        }
        return;
    }

    const int bsz = candidate_block_size;
    const int n_blocks = (valid_len + bsz - 1) / bsz;
    const int newest_blk = (valid_len - 1) / bsz;
    const int tail_rows = valid_len - newest_blk * bsz;
    const bool partial_tail = (tail_rows > 0 && tail_rows < bsz);
    const int base_blocks = min(candidate_topk_blocks, max(1, (top_k + bsz - 1) / bsz));
    const int max_blocks = min(n_blocks, min(512, base_blocks + (partial_tail ? 1 : 0)));

    uint32_t lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t mid = lo | (1u << bit);
        int local_ge = 0;
        for (int b = tid; b < n_blocks; b += 256) {
            if (block_max_key(srow, b, bsz, valid_len, newest_blk) >= mid) ++local_ge;
        }
        if (block_sum_i32_256(local_ge, sm_sum) >= max_blocks) {
            lo = mid;
        }
    }
    const uint32_t thresh = lo;

    if (tid == 0) s_out_cnt = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 256) {
        if (block_max_key(srow, b, bsz, valid_len, newest_blk) > thresh) {
            const int slot = atomicAdd(&s_out_cnt, 1);
            if (slot < max_blocks) s_blks[slot] = b;
        }
    }
    __syncthreads();

    int have_b = min(s_out_cnt, max_blocks);
    if (have_b < max_blocks) {
        int rem = max_blocks - have_b;
        for (int base = 0; base < n_blocks && rem > 0; base += 256) {
            const int b = base + tid;
            const bool eq =
                (b < n_blocks) && (block_max_key(srow, b, bsz, valid_len, newest_blk) == thresh);
            const uint32_t warp_m = __ballot_sync(0xFFFFFFFFu, eq);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            if (lane == 0) sm_sum[warp] = __popc(warp_m);
            __syncthreads();
            int warp_off = 0;
            for (int w = 0; w < warp; ++w) warp_off += sm_sum[w];
            const int rank = warp_off + __popc(warp_m & ((1u << lane) - 1u));
            if (eq && rank < rem) {
                s_blks[have_b + rank] = b;
            }
            int chunk_eq = 0;
            for (int w = 0; w < 8; ++w) chunk_eq += sm_sum[w];
            const int take = min(rem, chunk_eq);
            have_b += take;
            rem -= take;
            __syncthreads();
        }
    }

    if (tid == 0) {
        int out_n = 0;
        const int nr0 = newest_blk * bsz;
        for (int r = nr0; r < valid_len && out_n < top_k; ++r) {
            s_sel[out_n++] = r;
        }
        for (int bi = 0; bi < have_b && out_n < top_k; ++bi) {
            const int blk = s_blks[bi];
            if (blk == newest_blk) continue;
            const int r0 = blk * bsz;
            const int r1 = min(r0 + bsz, valid_len);
            for (int r = r0; r < r1 && out_n < top_k; ++r) {
                s_sel[out_n++] = r;
            }
        }
        s_out_cnt = out_n;
    }
    __syncthreads();

    const int out_n = s_out_cnt;
    block_sort_asc_i32(s_sel, out_n);
    for (int i = tid; i < top_k; i += 256) {
        dst[i] = (i < out_n) ? s_sel[i] : -1;
    }
}

}  // namespace

void pack_k_mxfp4(const PackKArgs& args, Stream stream) {
    SEPPIA_CHECK(args.count >= 0, "sparse_indexer::pack_k_mxfp4: negative count");
    if (args.count == 0) return;
    SEPPIA_CHECK(args.k_unrot_bf16 != nullptr && args.cache_out != nullptr,
                 "sparse_indexer::pack_k_mxfp4: null pointer");
    SEPPIA_CHECK(args.compress_ratio >= 1, "sparse_indexer::pack_k_mxfp4: invalid compress_ratio");
    SEPPIA_CHECK(args.block_table == nullptr || args.page_tokens > 0,
                 "sparse_indexer::pack_k_mxfp4: invalid page_tokens");
    const YarnCoeff yc = make_yarn_coeff(args.rope);
    pack_k_mxfp4_kernel<<<static_cast<unsigned>(args.count), 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args.k_unrot_bf16), args.count, args.dst_offset,
        args.dst_offset_dev, args.compress_ratio, static_cast<uint8_t*>(args.cache_out),
        args.block_table, args.page_tokens, yc, args.kv_format);
    CUDA_CHECK(cudaGetLastError());
}

void score_and_select(const SelectArgs& args, Stream stream) {
    SEPPIA_CHECK(args.tokens >= 0, "sparse_indexer::score_and_select: negative tokens");
    if (args.tokens == 0) return;
    SEPPIA_CHECK(args.out_indices != nullptr, "sparse_indexer::score_and_select: null out_indices");
    SEPPIA_CHECK(args.top_k > 0 && args.top_k <= 512,
                 "sparse_indexer::score_and_select: top_k must be in 1..512");
    SEPPIA_CHECK(args.compress_ratio >= 1, "sparse_indexer::score_and_select: invalid ratio");
    SEPPIA_CHECK(args.head_dim == k_indexer_head_dim,
                 "sparse_indexer::score_and_select: head_dim must be 128");

    const int stride = args.scratch_stride > 0 ? args.scratch_stride : args.compress_len;
    const bool need_score =
        (args.compress_len_dev != nullptr) || (args.compress_len > args.top_k);
    if (need_score && args.compress_len > 0) {
        SEPPIA_CHECK(args.iq_bf16 != nullptr && args.iw_f32 != nullptr &&
                         args.ik_cache != nullptr && args.scratch_scores != nullptr,
                     "sparse_indexer::score_and_select: null scoring buffer");
        SEPPIA_CHECK(stride >= args.compress_len,
                     "sparse_indexer::score_and_select: scratch_stride < compress_len");
        constexpr int k_rows_per_cta = 8 * k_keys_per_warp;
        const dim3 grid(
            static_cast<unsigned>((args.compress_len + k_rows_per_cta - 1) / k_rows_per_cta),
            static_cast<unsigned>(args.tokens));
        const bool masked = (args.candidate_block_mask != nullptr &&
                             args.candidate_mask_stride > 0 && args.candidate_block_size > 0);
        const int bsz = std::max(1, args.candidate_block_size);
        if (masked) {
            if (args.kv_format == mla::LatentKvFormat::fp16) {
                score_rows_tiled_kernel<true, mla::LatentKvFormat::fp16><<<grid, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(args.iq_bf16), args.iw_f32,
                    static_cast<const uint8_t*>(args.ik_cache), args.block_table, args.tokens,
                    args.heads, args.compress_len, args.compress_len_dev, args.pos_base,
                    args.pos_dev, args.compress_ratio, args.top_k, args.page_tokens, stride,
                    args.weight_scale, bsz, args.candidate_block_mask, args.candidate_mask_stride,
                    args.scratch_scores);
            } else {
                score_rows_tiled_kernel<true, mla::LatentKvFormat::fp8_fp4>
                    <<<grid, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(args.iq_bf16), args.iw_f32,
                        static_cast<const uint8_t*>(args.ik_cache), args.block_table, args.tokens,
                        args.heads, args.compress_len, args.compress_len_dev, args.pos_base,
                        args.pos_dev, args.compress_ratio, args.top_k, args.page_tokens, stride,
                        args.weight_scale, bsz, args.candidate_block_mask,
                        args.candidate_mask_stride, args.scratch_scores);
            }
        } else {
            if (args.kv_format == mla::LatentKvFormat::fp16) {
                score_rows_tiled_kernel<false, mla::LatentKvFormat::fp16><<<grid, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(args.iq_bf16), args.iw_f32,
                    static_cast<const uint8_t*>(args.ik_cache), args.block_table, args.tokens,
                    args.heads, args.compress_len, args.compress_len_dev, args.pos_base,
                    args.pos_dev, args.compress_ratio, args.top_k, args.page_tokens, stride,
                    args.weight_scale, bsz, nullptr, 0, args.scratch_scores);
            } else {
                score_rows_tiled_kernel<false, mla::LatentKvFormat::fp8_fp4>
                    <<<grid, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(args.iq_bf16), args.iw_f32,
                        static_cast<const uint8_t*>(args.ik_cache), args.block_table, args.tokens,
                        args.heads, args.compress_len, args.compress_len_dev, args.pos_base,
                        args.pos_dev, args.compress_ratio, args.top_k, args.page_tokens, stride,
                        args.weight_scale, bsz, nullptr, 0, args.scratch_scores);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }

    select_topk_radix_kernel<<<static_cast<unsigned>(args.tokens), 256, 0, stream>>>(
        args.scratch_scores, args.tokens, args.compress_len, args.compress_len_dev, args.pos_base,
        args.pos_dev, args.compress_ratio, args.top_k, stride, args.candidate_block_size,
        args.candidate_topk_blocks, args.mode, args.out_indices, args.out_candidate_block_mask,
        args.candidate_mask_stride);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::sparse_indexer
