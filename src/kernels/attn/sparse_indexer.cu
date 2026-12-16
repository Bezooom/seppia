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

__global__ void __launch_bounds__(256)
score_rows_kernel(const __nv_bfloat16* __restrict__ iq, const float* __restrict__ iw,
                  const uint8_t* __restrict__ ik_cache, const int32_t* __restrict__ block_table,
                  int tokens, int heads, int compress_len, const int32_t* __restrict__ compress_len_dev,
                  int pos_base, const int32_t* __restrict__ pos_dev, int compress_ratio, int top_k,
                  int page_tokens, int scratch_stride, float weight_scale,
                  mla::LatentKvFormat kv_format, float* __restrict__ scores_out) {
    const int tok = static_cast<int>(blockIdx.y);
    if (tok >= tokens) return;
    const int clen = (compress_len_dev != nullptr) ? __ldg(compress_len_dev) : compress_len;
    if (clen <= top_k || clen <= 0) return;

    const int pos = (pos_dev != nullptr) ? __ldg(pos_dev + tok) : (pos_base + tok);
    const int valid_len = min(clen, (pos + 1) / compress_ratio);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= clen) return;

    float* out_row = scores_out + static_cast<std::size_t>(tok) * scratch_stride;
    if (row >= valid_len) {
        if (lane == 0) out_row[row] = -CUDART_INF_F;
        return;
    }

    const std::size_t rbytes = (kv_format == mla::LatentKvFormat::fp16)
                                   ? static_cast<std::size_t>(k_indexer_row_fp16_bytes)
                                   : static_cast<std::size_t>(k_indexer_row_mxfp4_bytes);
    const uint8_t* kptr = ik_cache + paged_row_offset(row, rbytes, block_table, page_tokens);
    float kv[4];
    if (kv_format == mla::LatentKvFormat::fp16) {
        const auto* kh = reinterpret_cast<const __half2*>(kptr);
        const float2 a = __half22float2(__ldg(kh + lane * 2));
        const float2 b = __half22float2(__ldg(kh + lane * 2 + 1));
        kv[0] = a.x;
        kv[1] = a.y;
        kv[2] = b.x;
        kv[3] = b.y;
    } else {
        const int blk = lane >> 3;
        const float sc = ue8m0_to_f32(__ldg(kptr + 64 + blk));
        const uint8_t b0 = __ldg(kptr + lane * 2);
        const uint8_t b1 = __ldg(kptr + lane * 2 + 1);
        kv[0] = dequant_e2m1_nibble(b0 & 0xFu) * sc;
        kv[1] = dequant_e2m1_nibble(b0 >> 4) * sc;
        kv[2] = dequant_e2m1_nibble(b1 & 0xFu) * sc;
        kv[3] = dequant_e2m1_nibble(b1 >> 4) * sc;
    }

    const __nv_bfloat16* qbase =
        iq + static_cast<std::size_t>(tok) * heads * k_indexer_head_dim;
    const float* wbase = iw + static_cast<std::size_t>(tok) * heads;

    float total = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const __nv_bfloat16* qh = qbase + static_cast<std::size_t>(h) * k_indexer_head_dim;
        float dot = __bfloat162float(qh[lane * 4 + 0]) * kv[0] +
                    __bfloat162float(qh[lane * 4 + 1]) * kv[1] +
                    __bfloat162float(qh[lane * 4 + 2]) * kv[2] +
                    __bfloat162float(qh[lane * 4 + 3]) * kv[3];
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            total = fmaf(fmaxf(dot, 0.0f), __ldg(wbase + h) * weight_scale, total);
        }
    }
    if (lane == 0) {
        out_row[row] = total;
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

__global__ void __launch_bounds__(256)
select_topk_radix_kernel(const float* __restrict__ scores, int tokens, int compress_len,
                         const int32_t* __restrict__ compress_len_dev, int pos_base,
                         const int32_t* __restrict__ pos_dev, int compress_ratio, int top_k,
                         int scratch_stride, int candidate_block_size, int candidate_topk_blocks,
                         IndexMode mode, int32_t* __restrict__ out_indices) {
    __shared__ int sm_sum[8];
    __shared__ int s_out_cnt;
    __shared__ int32_t s_sel[512];
    __shared__ int32_t s_blks[256];

    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int clen = (compress_len_dev != nullptr) ? __ldg(compress_len_dev) : compress_len;
    const int pos = (pos_dev != nullptr) ? __ldg(pos_dev + tok) : (pos_base + tok);
    const int valid_len =
        (clen > 0) ? min(clen, (pos + 1) / compress_ratio) : 0;
    int32_t* dst = out_indices + static_cast<std::size_t>(tok) * top_k;

    if (valid_len <= 0) {
        for (int i = tid; i < top_k; i += 256) dst[i] = -1;
        return;
    }

    if (clen <= top_k || valid_len <= top_k) {
        for (int i = tid; i < top_k; i += 256) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const float* srow = scores + static_cast<std::size_t>(tok) * scratch_stride;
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
    const int max_blocks = min(n_blocks, min(256, base_blocks + (partial_tail ? 1 : 0)));

    auto block_key = [&](int b) -> uint32_t {
        if (b == newest_blk) return 0xFFFFFFFFu;
        const int r0 = b * bsz;
        const int r1 = min(r0 + bsz, valid_len);
        uint32_t best = 0u;
        for (int r = r0; r < r1; ++r) {
            const uint32_t k = safe_score_key(__ldg(srow + r));
            if (k > best) best = k;
        }
        return best;
    };

    uint32_t lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t mid = lo | (1u << bit);
        int local_ge = 0;
        for (int b = tid; b < n_blocks; b += 256) {
            if (block_key(b) >= mid) ++local_ge;
        }
        if (block_sum_i32_256(local_ge, sm_sum) >= max_blocks) {
            lo = mid;
        }
    }
    const uint32_t thresh = lo;

    if (tid == 0) s_out_cnt = 0;
    __syncthreads();
    for (int b = tid; b < n_blocks; b += 256) {
        if (block_key(b) > thresh) {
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
            const bool eq = (b < n_blocks) && (block_key(b) == thresh);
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
        const dim3 grid(static_cast<unsigned>((args.compress_len + 7) / 8),
                        static_cast<unsigned>(args.tokens));
        score_rows_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args.iq_bf16), args.iw_f32,
            static_cast<const uint8_t*>(args.ik_cache), args.block_table, args.tokens, args.heads,
            args.compress_len, args.compress_len_dev, args.pos_base, args.pos_dev,
            args.compress_ratio, args.top_k, args.page_tokens, stride, args.weight_scale,
            args.kv_format, args.scratch_scores);
        CUDA_CHECK(cudaGetLastError());
    }

    select_topk_radix_kernel<<<static_cast<unsigned>(args.tokens), 256, 0, stream>>>(
        args.scratch_scores, args.tokens, args.compress_len, args.compress_len_dev, args.pos_base,
        args.pos_dev, args.compress_ratio, args.top_k, stride, args.candidate_block_size,
        args.candidate_topk_blocks, args.mode, args.out_indices);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::sparse_indexer
