#pragma once

#include "kernels/attn/common.cuh"
#include "kernels/attn/gqa_qsa.h"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_max_qsa_heads = 16;

inline constexpr int k_topk_hist_bins = 4096;
inline constexpr int k_topk_par_hist_bins = 4096;
inline constexpr int k_topk_par_eq_cap = 4096;
inline constexpr int k_topk_smem_eq_cap = 1024;
inline constexpr uint32_t k_ordered_zero_bin = 0x800u;
inline constexpr int k_topk_multi_max_m = 16;
inline constexpr int k_fused_topk_nt = 512;
inline constexpr int k_fused_topk_nw = k_fused_topk_nt / 32;
inline constexpr int k_par_max_parts = 128;
inline constexpr int k_fused_part_min_blocks = 16384;

struct alignas(64) ParRowAux {
    uint32_t g_hist[k_topk_par_hist_bins];
    uint32_t hist_done;
    uint32_t thresh_bin;
    uint32_t eq_total;
    uint32_t gt_count;
    uint32_t eq_count;
    uint32_t emit_done;
    uint32_t single_cta_done;
    uint32_t pad_[9];
    uint64_t g_gt[k_qsa_max_top_blocks];
    uint64_t g_eq[k_topk_par_eq_cap];
};

inline constexpr std::size_t k_fused_aux_bytes_per_row =
    (sizeof(ParRowAux) + 127u) & ~std::size_t{127};

static_assert(k_topk_par_hist_bins % k_fused_topk_nt == 0);
static_assert(k_qsa_max_top_blocks <= 2048);
static_assert(k_fused_topk_nw >= 10);
static_assert(k_topk_hist_bins % k_fused_topk_nt == 0);

__device__ __forceinline__ void zero_par_row_aux(char* aux_base, int mi, int tid, int nt) {
    if (aux_base == nullptr) return;
    auto* const row = reinterpret_cast<ParRowAux*>(
        aux_base + static_cast<std::size_t>(mi) * k_fused_aux_bytes_per_row);
    for (int i = tid; i < k_topk_par_hist_bins; i += nt) row->g_hist[i] = 0u;
    if (tid == 0) {
        row->hist_done = 0u;
        row->thresh_bin = 0u;
        row->eq_total = 0u;
        row->gt_count = 0u;
        row->eq_count = 0u;
        row->emit_done = 0u;
        row->single_cta_done = 0u;
    }
}

__device__ __forceinline__ uint32_t ordered_radix_key(float val) {
    if (isnan(val)) return 0u;
    const uint32_t bits = __float_as_uint(val + 0.0f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t ordered_bin12(float val) {
    return ordered_radix_key(val) >> 20;
}

__device__ __forceinline__ uint64_t pack_score_block(uint32_t key, int b) {
    return (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
}

__device__ __forceinline__ int32_t unpack_block(uint64_t item) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(item));
}

template <bool k_global>
__device__ __forceinline__ uint64_t load_item_u64(const uint64_t* items, uint32_t idx) {
    return k_global ? __ldcg(items + idx) : items[idx];
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), mask);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint32_t warp_suffix_sum_u32(uint32_t x, int lane) {
    uint32_t s = x;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t hi = __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane + off < 32) s += hi;
    }
    return s;
}

template <bool k_global_cg = false>
__device__ __forceinline__ void warp_emit_u64(bool pred, uint64_t item, uint32_t* counter,
                                              uint64_t* dst, uint32_t cap, int lane) {
    const uint32_t bal = __ballot_sync(0xFFFFFFFFu, pred);
    if (bal == 0u) return;
    const int leader = __ffs(bal) - 1;
    uint32_t pos = 0u;
    if (lane == leader) pos = atomicAdd(counter, static_cast<uint32_t>(__popc(bal)));
    pos = __shfl_sync(0xFFFFFFFFu, pos, leader);
    if (pred) {
        const uint32_t slot = pos + static_cast<uint32_t>(__popc(bal & ((1u << lane) - 1u)));
        if (slot < cap) {
            if constexpr (k_global_cg) __stcg(dst + slot, item);
            else dst[slot] = item;
        }
    }
}

__device__ __forceinline__ void radix_select_bin_256(const uint32_t* hist, uint32_t* warp_buf,
                                                     uint32_t* meta, int max_bin, uint32_t prefix,
                                                     uint32_t mask, int shift, uint32_t bmask,
                                                     int tid, int warp, int lane) {
    uint32_t c = 0u;
    uint32_t s = 0u;
    if (warp < 8) {
        c = (tid <= max_bin) ? hist[tid] : 0u;
        s = warp_suffix_sum_u32(c, lane);
        if (lane == 0) warp_buf[warp] = s;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t rem = meta[2];
        uint32_t acc = 0u;
        uint32_t win_w = 8u;
        for (int w = 7; w >= 0; --w) {
            const uint32_t wc = warp_buf[w];
            if (acc + wc >= rem) {
                win_w = static_cast<uint32_t>(w);
                break;
            }
            acc += wc;
        }
        warp_buf[8] = win_w;
        warp_buf[9] = acc;
        if (win_w == 8u) {
            meta[0] = prefix;
            meta[1] = mask | (bmask << shift);
            meta[2] = (rem > acc) ? (rem - acc) : 0u;
        }
    }
    __syncthreads();
    if (warp == static_cast<int>(warp_buf[8])) {
        const uint32_t rem = meta[2];
        const uint32_t acc_w = warp_buf[9];
        const uint32_t s_above = s - c;
        __syncwarp();
        if (acc_w + s_above < rem && acc_w + s >= rem) {
            meta[0] = prefix | (static_cast<uint32_t>(tid) << shift);
            meta[1] = mask | (bmask << shift);
            meta[2] = rem - (acc_w + s_above);
        }
    }
    __syncthreads();
}

template <class T, bool Asc>
__device__ __forceinline__ void bitonic_sort_2048(T* items, int pad_k, int tid) {
    constexpr T k_pad = Asc ? ~T{0} : T{0};
    auto shfl_xor_val = [](T v, int stride) -> T {
        if constexpr (sizeof(T) == 8) {
            return shfl_xor_u64(v, stride);
        } else {
            return __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        }
    };

    if (pad_k < 32) {
        for (int size = 2; size <= pad_k; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                if (tid < pad_k) {
                    const int j = tid ^ stride;
                    if (j > tid) {
                        const T a = items[tid];
                        const T b = items[j];
                        const bool want_asc = Asc ? ((tid & size) == 0) : ((tid & size) != 0);
                        if ((want_asc && a > b) || (!want_asc && a < b)) {
                            items[tid] = b;
                            items[j] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    for (int base = 0; base < pad_k; base += k_fused_topk_nt) {
        const int idx = base + tid;
        T val = (idx < pad_k) ? items[idx] : k_pad;
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            const bool want_asc = Asc ? ((idx & size) == 0) : ((idx & size) != 0);
#pragma unroll
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const T other = shfl_xor_val(val, stride);
                const bool want_min = want_asc ^ ((idx & stride) != 0);
                val = want_min ? (val < other ? val : other) : (val > other ? val : other);
            }
        }
        if (idx < pad_k) items[idx] = val;
    }
    __syncthreads();

    for (int size = 64; size <= pad_k; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            for (int i = tid; i < pad_k; i += k_fused_topk_nt) {
                const int j = i ^ stride;
                if (j > i) {
                    const T a = items[i];
                    const T b = items[j];
                    const bool want_asc = Asc ? ((i & size) == 0) : ((i & size) != 0);
                    if ((want_asc && a > b) || (!want_asc && a < b)) {
                        items[i] = b;
                        items[j] = a;
                    }
                }
            }
            __syncthreads();
        }
        for (int base = 0; base < pad_k; base += k_fused_topk_nt) {
            const int idx = base + tid;
            const bool want_asc = Asc ? ((idx & size) == 0) : ((idx & size) != 0);
            T val = (idx < pad_k) ? items[idx] : k_pad;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
                const T other = shfl_xor_val(val, stride);
                const bool want_min = want_asc ^ ((idx & stride) != 0);
                val = want_min ? (val < other ? val : other) : (val > other ? val : other);
            }
            if (idx < pad_k) items[idx] = val;
        }
        __syncthreads();
    }
}

template <int BinsPerThread>
__device__ __forceinline__ void find_hist_thresh_512(const uint32_t* hist, uint32_t* warp_buf,
                                                     uint32_t* meta, int k, int tid, int warp,
                                                     int lane) {
    static_assert(BinsPerThread == 1 || BinsPerThread == 4 || BinsPerThread == 8);
    const int base = tid * BinsPerThread;
    uint32_t hs[BinsPerThread];
    uint32_t g = 0u;
#pragma unroll
    for (int e = 0; e < BinsPerThread; ++e) {
        hs[e] = hist[base + e];
        g += hs[e];
    }
    const uint32_t wsuf = warp_suffix_sum_u32(g, lane);
    if (lane == 0) warp_buf[warp] = wsuf;
    __syncthreads();

    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = 0u;
        meta[3] = 0u;
        meta[4] = 0u;
        uint32_t acc = 0u;
        uint32_t win_w = static_cast<uint32_t>(k_fused_topk_nw);
        for (int w = k_fused_topk_nw - 1; w >= 0; --w) {
            const uint32_t wc = warp_buf[w];
            if (acc + wc >= static_cast<uint32_t>(k)) {
                win_w = static_cast<uint32_t>(w);
                break;
            }
            acc += wc;
        }
        meta[5] = win_w;
        meta[6] = acc;
    }
    __syncthreads();

    if (warp == static_cast<int>(meta[5])) {
        const uint32_t acc_w = meta[6];
        const uint32_t s_above = wsuf - g;
        if (acc_w + s_above < static_cast<uint32_t>(k) &&
            acc_w + wsuf >= static_cast<uint32_t>(k)) {
            uint32_t acc = acc_w + s_above;
            uint32_t tb = static_cast<uint32_t>(base);
            uint32_t eq_cnt = hs[0];
            if constexpr (BinsPerThread > 1) {
#pragma unroll
                for (int e = BinsPerThread - 1; e >= 0; --e) {
                    if (acc + hs[e] >= static_cast<uint32_t>(k)) {
                        tb = static_cast<uint32_t>(base + e);
                        eq_cnt = hs[e];
                        break;
                    }
                    acc += hs[e];
                }
            }
            meta[0] = tb;
            meta[1] = acc;
            meta[2] = eq_cnt;
            meta[3] = 0u;
            meta[4] = 0u;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void radix_select_slice_512(
    const float* __restrict__ score_row, int lo, int hi, int k, uint32_t* hist, uint64_t* top_items,
    uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
    // SMEM WAR barrier: drain caller meta[] reads before thread 0 overwrites meta[0..3].
    __syncthreads();
    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = static_cast<uint32_t>(k);
        meta[3] = 0u;
        meta[7] = 0u;
    }
    __syncthreads();

    const bool aligned4 = (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u;
    const int lo4 = aligned4 ? ((lo + 3) & ~3) : hi;
    const int hi4 = aligned4 ? (hi & ~3) : hi;
    const int head_end = (lo4 < hi) ? lo4 : hi;

    for (int pass = 0; pass < 3; ++pass) {
        if (meta[7] != 0u) break;
        const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const uint32_t bmask = (pass == 2) ? 0x3FFu : 0x7FFu;

#pragma unroll
        for (int e = 0; e < 4; ++e) {
            hist[tid + e * k_fused_topk_nt] = 0u;
        }
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        const uint32_t want = meta[2];

        auto count_val = [&](float val) {
            const uint32_t key = ordered_radix_key(val);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & bmask], 1u);
        };
        for (int b = lo + tid; b < head_end; b += k_fused_topk_nt) {
            count_val(__ldg(score_row + b));
        }
        if (hi4 > lo4) {
            const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
            const int vec_iters = (hi4 - lo4) >> 2;
            for (int i = tid; i < vec_iters; i += k_fused_topk_nt) {
                const float4 v = __ldg(row4 + i);
                count_val(v.x);
                count_val(v.y);
                count_val(v.z);
                count_val(v.w);
            }
            for (int b = hi4 + tid; b < hi; b += k_fused_topk_nt) {
                count_val(__ldg(score_row + b));
            }
        }
        __syncthreads();

        find_hist_thresh_512<4>(hist, warp_buf, meta, static_cast<int>(want), tid, warp, lane);
        if (tid == 0) {
            const uint32_t tb = meta[0];
            const uint32_t above = meta[1];
            const uint32_t eq_cnt = meta[2];
            const uint32_t new_prefix = prefix | (tb << shift);
            const uint32_t new_mask = mask | (bmask << shift);
            const uint32_t rem = (want > above) ? (want - above) : 0u;
            meta[0] = new_prefix;
            meta[1] = new_mask;
            meta[2] = rem;
            meta[3] = 0u;
            meta[7] = (eq_cnt == rem && rem > 0u) ? 1u : 0u;
        }
        __syncthreads();
    }

    const uint32_t thresh = meta[0];
    const uint32_t tmask = meta[1];
    for (int base = lo; base < hi; base += k_fused_topk_nt) {
        const int b = base + tid;
        const bool valid = (b < hi);
        const uint32_t key = valid ? ordered_radix_key(__ldg(score_row + b)) : 0u;
        const bool is_gt = valid && ((key & tmask) > thresh);
        warp_emit_u64(is_gt, pack_score_block(key, b), &meta[3], top_items,
                      static_cast<uint32_t>(k), lane);
    }
    __syncthreads();

    const uint32_t n_gt = meta[3] < static_cast<uint32_t>(k) ? meta[3] : static_cast<uint32_t>(k);
    const uint32_t need_eq = static_cast<uint32_t>(k) - n_gt;
    uint32_t eq_done = 0u;
    for (int base = lo; base < hi && eq_done < need_eq; base += k_fused_topk_nt) {
        const int b = base + tid;
        const uint32_t key = (b < hi) ? ordered_radix_key(__ldg(score_row + b)) : 0u;
        const bool is_eq = (b < hi) && ((key & tmask) == thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t lane_rank = static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        if (lane == 0) warp_buf[warp] = static_cast<uint32_t>(__popc(ballot));
        __syncthreads();

        uint32_t w_off = 0u;
        uint32_t chunk_total = 0u;
#pragma unroll
        for (int w = 0; w < k_fused_topk_nw; ++w) {
            const uint32_t wc = warp_buf[w];
            if (w < warp) w_off += wc;
            chunk_total += wc;
        }
        const uint32_t eq_rank = eq_done + w_off + lane_rank;
        if (is_eq && eq_rank < need_eq) top_items[n_gt + eq_rank] = pack_score_block(key, b);
        eq_done += chunk_total;
        __syncthreads();
    }
}

template <bool k_global, bool k_narrow_bin>
__device__ __forceinline__ void radix_select_u64_512(
    const uint64_t* items, uint32_t n_items, uint32_t tb, uint32_t n_gt, int k, uint32_t* hist,
    uint64_t* top_items, uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
    // SMEM WAR barrier: drain caller meta[] reads before thread 0 overwrites meta[0..3].
    __syncthreads();
    if constexpr (k_narrow_bin) {
        if (n_gt >= static_cast<uint32_t>(k)) return;
        const uint32_t need = static_cast<uint32_t>(k) - n_gt;
        if (n_items <= need) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
                top_items[n_gt + i] = load_item_u64<k_global>(items, i);
            }
            __syncthreads();
            return;
        }
        if (tid == 0) {
            meta[0] = tb << 20;
            meta[1] = 0xFFF00000u;
            meta[2] = need;
            meta[3] = n_gt;
        }
    } else {
        if (tid == 0) {
            meta[0] = 0u;
            meta[1] = 0u;
            meta[2] = static_cast<uint32_t>(k) - n_gt;
            meta[3] = n_gt;
        }
    }
    __syncthreads();

    constexpr int k_passes = k_narrow_bin ? 3 : 4;
    constexpr int k_shifts[4] = {k_narrow_bin ? 12 : 24, k_narrow_bin ? 4 : 16,
                                 k_narrow_bin ? 0 : 8, 0};
    constexpr uint32_t k_masks[4] = {0xFFu, 0xFFu, k_narrow_bin ? 0x0Fu : 0xFFu, 0xFFu};
    constexpr int k_max_bins[4] = {255, 255, k_narrow_bin ? 15 : 255, 255};

    for (int pass = 0; pass < k_passes; ++pass) {
        const int shift = k_shifts[pass];
        const uint32_t bmask = k_masks[pass];
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
            const uint64_t it = load_item_u64<k_global>(items, i);
            if (!k_global || it != 0ULL) {
                const uint32_t hi = static_cast<uint32_t>(it >> 32);
                if ((hi & mask) == prefix) atomicAdd(&hist[(hi >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        radix_select_bin_256(hist, warp_buf, meta, k_max_bins[pass], prefix, mask, shift, bmask,
                             tid, warp, lane);
    }

    const uint32_t thresh_hi = meta[0];
    for (uint32_t base = 0u; base < n_items; base += k_fused_topk_nt) {
        const uint32_t i = base + static_cast<uint32_t>(tid);
        const uint64_t it = (i < n_items) ? load_item_u64<k_global>(items, i) : 0ULL;
        const bool is_gt = (it != 0ULL) && (static_cast<uint32_t>(it >> 32) > thresh_hi);
        warp_emit_u64(is_gt, it, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    }
    __syncthreads();

    const uint32_t filled = meta[3];
    if (filled >= static_cast<uint32_t>(k)) return;

    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = static_cast<uint32_t>(k) - filled;
    }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
            const uint64_t it = load_item_u64<k_global>(items, i);
            if ((!k_global || it != 0ULL) && static_cast<uint32_t>(it >> 32) == thresh_hi) {
                const uint32_t lo = static_cast<uint32_t>(it);
                if ((lo & mask) == prefix) atomicAdd(&hist[(lo >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        radix_select_bin_256(hist, warp_buf, meta, 255, prefix, mask, shift, 0xFFu, tid, warp,
                             lane);
    }

    const uint32_t thresh_lo = meta[0];
    for (uint32_t base = 0u; base < n_items; base += k_fused_topk_nt) {
        const uint32_t i = base + static_cast<uint32_t>(tid);
        const uint64_t it = (i < n_items) ? load_item_u64<k_global>(items, i) : 0ULL;
        const bool take = (it != 0ULL) && (static_cast<uint32_t>(it >> 32) == thresh_hi) &&
                          (static_cast<uint32_t>(it) >= thresh_lo);
        warp_emit_u64(take, it, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    }
    __syncthreads();
}

__device__ __forceinline__ void finish_cand_eq_512(uint64_t* cand_eq, uint64_t* top_items,
                                                   uint32_t* hist, uint32_t* warp_buf,
                                                   uint32_t* meta, int k, int tid, int warp,
                                                   int lane) {
    const uint32_t n_gt = meta[3] < static_cast<uint32_t>(k) ? meta[3] : static_cast<uint32_t>(k);
    const uint32_t n_eq = meta[4] < static_cast<uint32_t>(k_topk_smem_eq_cap)
                              ? meta[4]
                              : static_cast<uint32_t>(k_topk_smem_eq_cap);
    const uint32_t need = static_cast<uint32_t>(k) - n_gt;
    if (need == 0u) return;
    if (n_eq <= need) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_fused_topk_nt) {
            top_items[n_gt + i] = cand_eq[i];
        }
        __syncthreads();
        return;
    }
    if (n_eq <= static_cast<uint32_t>(k_topk_smem_eq_cap)) {
        int pad_eq = 1;
        while (pad_eq < static_cast<int>(n_eq)) pad_eq <<= 1;
        for (int i = tid; i < pad_eq; i += k_fused_topk_nt) {
            if (i >= static_cast<int>(n_eq)) cand_eq[i] = 0ULL;
        }
        __syncthreads();
        bitonic_sort_2048<uint64_t, false>(cand_eq, pad_eq, tid);
        for (uint32_t i = static_cast<uint32_t>(tid); i < need; i += k_fused_topk_nt) {
            top_items[n_gt + i] = cand_eq[i];
        }
        __syncthreads();
        return;
    }
    radix_select_u64_512<false, false>(cand_eq, n_eq, 0u, n_gt, k, hist, top_items, warp_buf, meta,
                                       tid, warp, lane);
}

__device__ __forceinline__ void emit_bin_cand_512(bool valid, uint32_t bin, uint32_t tb,
                                                  uint64_t item, uint32_t* meta,
                                                  uint64_t* top_items, uint64_t* cand_eq, int k,
                                                  int lane) {
    warp_emit_u64(valid && (bin > tb), item, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    warp_emit_u64(valid && (bin == tb), item, &meta[4], cand_eq,
                  static_cast<uint32_t>(k_topk_smem_eq_cap), lane);
}

__device__ __forceinline__ void select_slice_unsorted_512(
    const float* __restrict__ score_row, int lo, int hi, int k, uint32_t* hist, uint64_t* top_items,
    uint64_t* cand_eq, uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
#pragma unroll
    for (int i = 0; i < k_topk_hist_bins / k_fused_topk_nt; ++i) {
        hist[tid + i * k_fused_topk_nt] = 0u;
    }
    __syncthreads();

    const bool aligned4 = (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u;
    const int lo4 = aligned4 ? ((lo + 3) & ~3) : hi;
    const int hi4 = aligned4 ? (hi & ~3) : hi;
    const int head_end = (lo4 < hi) ? lo4 : hi;

    uint32_t zero_cnt = 0u;
    auto hist_add = [&](float val) {
        const uint32_t bin = ordered_bin12(val);
        if (bin != k_ordered_zero_bin) atomicAdd(&hist[bin], 1u);
        else ++zero_cnt;
    };
    for (int b = lo + tid; b < head_end; b += k_fused_topk_nt) {
        hist_add(__ldg(score_row + b));
    }
    if (hi4 > lo4) {
        const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
        const int vec_iters = (hi4 - lo4) >> 2;
        for (int i = tid; i < vec_iters; i += k_fused_topk_nt) {
            const float4 v = __ldg(row4 + i);
            hist_add(v.x);
            hist_add(v.y);
            hist_add(v.z);
            hist_add(v.w);
        }
        for (int b = hi4 + tid; b < hi; b += k_fused_topk_nt) {
            hist_add(__ldg(score_row + b));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt != 0u) atomicAdd(&hist[k_ordered_zero_bin], zero_cnt);
    __syncthreads();

    find_hist_thresh_512<8>(hist, warp_buf, meta, k, tid, warp, lane);
    const uint32_t tb = meta[0];
    if (meta[2] > static_cast<uint32_t>(k_topk_smem_eq_cap)) {
        radix_select_slice_512(score_row, lo, hi, k, hist, top_items, warp_buf, meta, tid, warp,
                               lane);
        return;
    }

    auto emit_val = [&](float val, int b, bool valid) {
        const uint32_t key = valid ? ordered_radix_key(val) : 0u;
        const uint32_t bin = key >> 20;
        emit_bin_cand_512(valid, bin, tb, pack_score_block(key, b), meta, top_items, cand_eq, k,
                          lane);
    };

    for (int base = lo; base < head_end; base += k_fused_topk_nt) {
        const int b = base + tid;
        const bool valid = (b < head_end);
        emit_val(valid ? __ldg(score_row + b) : 0.0f, b, valid);
    }
    if (hi4 > lo4) {
        const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
        const int vec_iters = (hi4 - lo4) >> 2;
        for (int base = 0; base < vec_iters; base += k_fused_topk_nt) {
            const int i = base + tid;
            const bool valid = (i < vec_iters);
            const float4 v = valid ? __ldg(row4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int b0 = lo4 + (i << 2);
            emit_val(v.x, b0, valid);
            emit_val(v.y, b0 + 1, valid);
            emit_val(v.z, b0 + 2, valid);
            emit_val(v.w, b0 + 3, valid);
        }
        for (int base = hi4; base < hi; base += k_fused_topk_nt) {
            const int b = base + tid;
            const bool valid = (b < hi);
            emit_val(valid ? __ldg(score_row + b) : 0.0f, b, valid);
        }
    }
    __syncthreads();
    finish_cand_eq_512(cand_eq, top_items, hist, warp_buf, meta, k, tid, warp, lane);
}

__device__ __forceinline__ void finalize_topk_out_512(uint64_t* top_items, uint32_t* blk_scratch,
                                                      int32_t* out_row, int k, int top_blocks,
                                                      bool sort_output, int tid) {
    int pad_k = 1;
    while (pad_k < k) pad_k <<= 1;
    if (sort_output) {
        for (int i = tid; i < pad_k; i += k_fused_topk_nt) {
            if (i >= k) top_items[i] = 0ULL;
        }
        __syncthreads();
        bitonic_sort_2048<uint64_t, false>(top_items, pad_k, tid);
        for (int i = tid; i < top_blocks; i += k_fused_topk_nt) {
            out_row[i] = (i < k) ? unpack_block(top_items[i]) : -1;
        }
        return;
    }
    for (int i = tid; i < pad_k; i += k_fused_topk_nt) {
        blk_scratch[i] =
            (i < k) ? static_cast<uint32_t>(unpack_block(top_items[i])) : 0xFFFFFFFFu;
    }
    __syncthreads();
    bitonic_sort_2048<uint32_t, true>(blk_scratch, pad_k, tid);
    for (int i = tid; i < top_blocks; i += k_fused_topk_nt) {
        out_row[i] = (i < k) ? static_cast<int32_t>(blk_scratch[i]) : -1;
    }
}

__device__ __forceinline__ int par_eff_parts(int n_blocks, int parts) {
    return (n_blocks <= 4096 || parts <= 1) ? 1 : min(parts, max(2, n_blocks / 512));
}

__device__ __forceinline__ void select_single_cta_512(
    const float* __restrict__ score_row, int n_blocks, int k, int top_blocks, bool sort_output,
    int32_t* __restrict__ out_row, uint32_t* hist, uint64_t* top_items, uint64_t* cand_eq,
    uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
    if (k <= 0) {
        for (int i = tid; i < top_blocks; i += k_fused_topk_nt) out_row[i] = -1;
        return;
    }
    if (n_blocks <= top_blocks) {
        if (!sort_output) {
            for (int i = tid; i < top_blocks; i += k_fused_topk_nt) {
                out_row[i] = (i < k) ? i : -1;
            }
            return;
        }
        int pad_k = 1;
        while (pad_k < k) pad_k <<= 1;
        for (int i = tid; i < pad_k; i += k_fused_topk_nt) {
            top_items[i] = (i < n_blocks)
                               ? pack_score_block(ordered_radix_key(__ldg(score_row + i)), i)
                               : 0ULL;
        }
        __syncthreads();
        bitonic_sort_2048<uint64_t, false>(top_items, pad_k, tid);
        for (int i = tid; i < top_blocks; i += k_fused_topk_nt) {
            out_row[i] = (i < k) ? unpack_block(top_items[i]) : -1;
        }
        return;
    }
    select_slice_unsorted_512(score_row, 0, n_blocks, k, hist, top_items, cand_eq, warp_buf, meta,
                              tid, warp, lane);
    finalize_topk_out_512(top_items, hist, out_row, k, top_blocks, sort_output, tid);
    __syncthreads();
}

void launch_qsa_score_blocks(const QsaIndexSelect& args, int max_blocks, int grid_blocks, int sms,
                             float* scores, char* fused_aux_base, cudaStream_t stream);
#ifdef SEPPIA_HAS_SM120A
void launch_qsa_prefill_u16_120a(const QsaIndexSelect& args, int max_blocks, int grid_blocks,
                                 int top_blocks, int bpp_shift, int bpp_mask, cudaStream_t stream);
#endif

}  // namespace seppia::kernels::attn::detail
