#include "kernels/attn/qsa_prefill_u16.cuh"
#include "kernels/attn/qsa_radix.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

#ifdef SEPPIA_HAS_SM120A
int cached_device_cc() {
    static std::array<std::atomic<int>, k_max_cuda_devices> cache{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= static_cast<int>(cache.size())) {
        (void)cudaGetLastError();
        return 80;
    }
    int cc = cache[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (cc > 0) return cc;
    int major = 8;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        major = 8;
        minor = 0;
    }
    cc = major * 10 + minor;
    cache[static_cast<std::size_t>(dev)].store(cc, std::memory_order_relaxed);
    return cc;
}
#endif

int cached_device_sms() {
    static std::array<std::atomic<int>, k_max_cuda_devices> cache{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= static_cast<int>(cache.size())) {
        (void)cudaGetLastError();
        return 128;
    }
    int sms = cache[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (sms > 0) return sms;
    int queried = 0;
    if (cudaDeviceGetAttribute(&queried, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        queried <= 0) {
        (void)cudaGetLastError();
        queried = 128;
    }
    cache[static_cast<std::size_t>(dev)].store(queried, std::memory_order_relaxed);
    return queried;
}

__global__ void __launch_bounds__(k_fused_topk_nt, 2)
qsa_select_hist_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                       int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                       char* __restrict__ aux_base, int32_t* __restrict__ selected_blocks,
                       int32_t* __restrict__ selected_counts, bool tree_mode, bool sort_output) {
    __shared__ alignas(16) uint32_t hist[k_topk_par_hist_bins];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint64_t cand_eq[k_topk_smem_eq_cap];
    __shared__ uint32_t warp_buf[k_fused_topk_nw];
    __shared__ uint32_t meta[8];

    const int p = static_cast<int>(blockIdx.x);
    const int parts = static_cast<int>(gridDim.x);
    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;

    const int eff_parts = par_eff_parts(n_blocks, parts);
    if (p >= eff_parts) return;

    auto* const row = reinterpret_cast<ParRowAux*>(
        aux_base + static_cast<std::size_t>(mi) * k_fused_aux_bytes_per_row);
    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;

    if (eff_parts == 1) {
        if (tid == 0) {
            row->single_cta_done = 1u;
            if (selected_counts != nullptr) selected_counts[mi] = k;
        }
        select_single_cta_512(score_row, n_blocks, k, top_blocks, sort_output, out_row, hist,
                              top_items, cand_eq, warp_buf, meta, tid, warp, lane);
        return;
    }

#pragma unroll
    for (int i = 0; i < k_topk_par_hist_bins / k_fused_topk_nt; ++i) {
        hist[tid + i * k_fused_topk_nt] = 0u;
    }
    __syncthreads();

    const int chunk = (n_blocks + eff_parts - 1) / eff_parts;
    const int lo = p * chunk;
    const int hi = (lo + chunk < n_blocks) ? (lo + chunk) : n_blocks;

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

#pragma unroll
    for (int i = 0; i < k_topk_par_hist_bins / k_fused_topk_nt; ++i) {
        const int idx = tid + i * k_fused_topk_nt;
        const uint32_t c = hist[idx];
        if (c != 0u) atomicAdd(&row->g_hist[idx], c);
    }
    __syncthreads();

    if (tid == 0) {
        // GPU-scope acq_rel orders all g_hist atomicAdds before the final CTA reads g_hist.
        const uint32_t done = atomic_add_acq_rel(&row->hist_done, 1u);
        meta[7] = (done + 1u == static_cast<uint32_t>(eff_parts)) ? 1u : 0u;
    }
    __syncthreads();
    if (meta[7] == 0u) return;

    const auto* const g_hist4 = reinterpret_cast<const uint4*>(row->g_hist);
    auto* const s_hist4 = reinterpret_cast<uint4*>(hist);
#pragma unroll
    for (int i = 0; i < (k_topk_par_hist_bins / 4) / k_fused_topk_nt; ++i) {
        const int idx4 = tid + i * k_fused_topk_nt;
        s_hist4[idx4] = __ldcg(g_hist4 + idx4);
    }
    __syncthreads();

    find_hist_thresh_512<8>(hist, warp_buf, meta, k, tid, warp, lane);
    if (tid == 0) {
        row->thresh_bin = meta[0];
        row->eq_total = meta[2];
        row->single_cta_done = 0u;
    }
}

__global__ void __launch_bounds__(k_fused_topk_nt, 2)
qsa_select_emit_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                       int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                       char* __restrict__ aux_base, int32_t* __restrict__ selected_blocks,
                       int32_t* __restrict__ selected_counts, bool tree_mode, bool sort_output) {
    __shared__ uint32_t hist[k_topk_hist_bins];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint64_t cand_eq[k_topk_smem_eq_cap];
    __shared__ uint32_t warp_buf[k_fused_topk_nw];
    __shared__ uint32_t meta[8];

    const int p = static_cast<int>(blockIdx.x);
    const int parts = static_cast<int>(gridDim.x);
    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto* const row = reinterpret_cast<ParRowAux*>(
        aux_base + static_cast<std::size_t>(mi) * k_fused_aux_bytes_per_row);
    if (row->single_cta_done != 0u) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
    const int eff_parts = par_eff_parts(n_blocks, parts);
    if (p >= eff_parts) return;

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;

    const uint32_t tb = row->thresh_bin;
    if (row->eq_total > static_cast<uint32_t>(k_topk_par_eq_cap)) {
        if (p != 0) return;
        if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;
        select_slice_unsorted_512(score_row, 0, n_blocks, k, hist, top_items, cand_eq, warp_buf,
                                  meta, tid, warp, lane);
        finalize_topk_out_512(top_items, hist, out_row, k, top_blocks, sort_output, tid);
        __syncthreads();
        return;
    }

    const int chunk = (n_blocks + eff_parts - 1) / eff_parts;
    const int lo = p * chunk;
    const int hi = (lo + chunk < n_blocks) ? (lo + chunk) : n_blocks;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u;
    const int lo4 = aligned4 ? ((lo + 3) & ~3) : hi;
    const int hi4 = aligned4 ? (hi & ~3) : hi;
    const int head_end = (lo4 < hi) ? lo4 : hi;

    auto emit_val = [&](float val, int b, bool valid) {
        const uint32_t key = valid ? ordered_radix_key(val) : 0u;
        const uint32_t bin = key >> 20;
        const uint64_t item = valid ? pack_score_block(key, b) : 0ULL;
        warp_emit_u64<true>(valid && (bin > tb), item, &row->gt_count, row->g_gt,
                            static_cast<uint32_t>(k), lane);
        warp_emit_u64<true>(valid && (bin == tb), item, &row->eq_count, row->g_eq,
                            static_cast<uint32_t>(k_topk_par_eq_cap), lane);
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

    if (tid == 0) {
        // GPU-scope acq_rel orders all __stcg writes to g_gt/g_eq before the final CTA reads them.
        const uint32_t done = atomic_add_acq_rel(&row->emit_done, 1u);
        meta[7] = (done + 1u == static_cast<uint32_t>(eff_parts)) ? 1u : 0u;
    }
    __syncthreads();
    if (meta[7] == 0u) return;

    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;
    const uint32_t raw_gt = __ldcg(&row->gt_count);
    const uint32_t raw_eq = __ldcg(&row->eq_count);
    const uint32_t n_gt = raw_gt < static_cast<uint32_t>(k) ? raw_gt : static_cast<uint32_t>(k);
    const uint32_t n_eq = raw_eq < static_cast<uint32_t>(k_topk_par_eq_cap)
                              ? raw_eq
                              : static_cast<uint32_t>(k_topk_par_eq_cap);
    for (uint32_t i = static_cast<uint32_t>(tid); i < n_gt; i += k_fused_topk_nt) {
        top_items[i] = __ldcg(row->g_gt + i);
    }
    __syncthreads();

    const uint32_t need = static_cast<uint32_t>(k) - n_gt;
    if (need > 0u) {
        if (n_eq <= need) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_fused_topk_nt) {
                top_items[n_gt + i] = __ldcg(row->g_eq + i);
            }
            __syncthreads();
        } else if (n_eq <= static_cast<uint32_t>(k_topk_smem_eq_cap)) {
            int pad_eq = 1;
            while (pad_eq < static_cast<int>(n_eq)) pad_eq <<= 1;
            for (int i = tid; i < pad_eq; i += k_fused_topk_nt) {
                cand_eq[i] = (i < static_cast<int>(n_eq)) ? __ldcg(row->g_eq + i) : 0ULL;
            }
            __syncthreads();
            bitonic_sort_2048<uint64_t, false>(cand_eq, pad_eq, tid);
            for (uint32_t i = static_cast<uint32_t>(tid); i < need; i += k_fused_topk_nt) {
                top_items[n_gt + i] = cand_eq[i];
            }
            __syncthreads();
        } else {
            radix_select_u64_512<true, false>(row->g_eq, n_eq, 0u, n_gt, k, hist, top_items,
                                              warp_buf, meta, tid, warp, lane);
        }
    }

    finalize_topk_out_512(top_items, hist, out_row, k, top_blocks, sort_output, tid);
    __syncthreads();
}

__global__ void __launch_bounds__(k_fused_topk_nt, 2)
qsa_select_single_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                         int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                         int32_t* __restrict__ selected_blocks,
                         int32_t* __restrict__ selected_counts, bool tree_mode, bool sort_output) {
    __shared__ uint32_t hist[k_topk_hist_bins];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint64_t cand_eq[k_topk_smem_eq_cap];
    __shared__ uint32_t warp_buf[k_fused_topk_nw];
    __shared__ uint32_t meta[8];

    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;

    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;
    select_single_cta_512(scores + static_cast<std::size_t>(mi) * max_blocks, n_blocks, k,
                          top_blocks, sort_output,
                          selected_blocks + static_cast<std::size_t>(mi) * top_blocks, hist,
                          top_items, cand_eq, warp_buf, meta, tid, warp, lane);
}

__device__ __forceinline__ int qsa_find_slot_for_row(const SlotInput* __restrict__ slots,
                                                     int bucket_slots, int row_idx) {
    for (int b = 0; b < bucket_slots; ++b) {
        const SlotInput s = slots[b];
        if (s.slot_id >= 0 && row_idx >= s.offset_rows &&
            row_idx <= s.offset_rows + s.draft_tokens) {
            return b;
        }
    }
    return -1;
}

constexpr int k_slot_score_mqs = 8;

__global__ void __launch_bounds__(256, 2)
qsa_score_slots_paged_kernel(const uint16_t* __restrict__ q_idx,
                             const uint8_t* __restrict__ k_pool_fp8,
                             const uint16_t* __restrict__ q_weights_bf16, float eff_scale,
                             const int32_t* __restrict__ block_tables, int max_pages_per_slot,
                             const SlotInput* __restrict__ slots_dev, int bucket_slots,
                             int q_heads, int compress_ratio, int max_blocks,
                             bool read_only_verify, float* __restrict__ scores,
                             uint32_t zero_opaque) {
    __shared__ uint16_t s_q[k_slot_score_mqs][k_max_qsa_heads][k_qsa_head_dim];
    __shared__ float s_w[k_slot_score_mqs][k_max_qsa_heads];
    static_assert(sizeof(s_q) + sizeof(s_w) <= 40960u, "qsa_score_slots_paged SMEM > 40 KiB");

    const int b_slot = static_cast<int>(blockIdx.y);
    if (b_slot >= bucket_slots) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    const SlotInput slot = slots_dev[b_slot];
    if (slot.slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    const int n_rows = 1 + slot.draft_tokens;
    const int max_n_vis =
        (read_only_verify ? slot.seq_tokens : (slot.seq_tokens + n_rows)) / compress_ratio;
    const int max_slot_blocks = max_n_vis < max_blocks ? max_n_vis : max_blocks;
    const int blocks_per_cta = 8 * 4;
    const int b_first = static_cast<int>(blockIdx.x) * blocks_per_cta;
    if (b_first >= max_slot_blocks) {
        pdl_launch_dependents();
        return;
    }

    const bool has_weights = (q_weights_bf16 != nullptr);
    const int32_t* const bt =
        block_tables + static_cast<int64_t>(slot.slot_id) * max_pages_per_slot;
    const int blocks_per_page = k_kv_page_tokens / compress_ratio;
    const int grid_stride = static_cast<int>(gridDim.x) * blocks_per_cta;

    for (int q0 = 0; q0 < n_rows; q0 += k_slot_score_mqs) {
        const int n_sub = (n_rows - q0 < k_slot_score_mqs) ? (n_rows - q0) : k_slot_score_mqs;
        for (int idx = tid; idx < n_sub * q_heads; idx += 256) {
            const int rq = idx / q_heads;
            const int h = idx - rq * q_heads;
            const int row_idx = slot.offset_rows + q0 + rq;
            s_w[rq][h] = has_weights
                             ? __bfloat162float(__ushort_as_bfloat16(pdl_load_gpu_relaxed_u16(
                                   q_weights_bf16 + static_cast<int64_t>(row_idx) * q_heads + h)))
                             : 1.0f;
        }
        const int total_q_vecs = n_sub * q_heads * 32;
        for (int idx = tid; idx < total_q_vecs; idx += 256) {
            const int l = idx & 31;
            const int rh = idx >> 5;
            const int rq = rh / q_heads;
            const int h = rh - rq * q_heads;
            const int row_idx = slot.offset_rows + q0 + rq;
            const uint2 v = pdl_load_gpu_relaxed_u2(
                q_idx + (static_cast<int64_t>(row_idx) * q_heads + h) * k_qsa_head_dim + 4 * l);
            *reinterpret_cast<uint2*>(&s_q[rq][h][4 * l]) = v;
        }
        __syncthreads();

        const int sub_max_vis =
            (read_only_verify ? slot.seq_tokens : (slot.seq_tokens + q0 + n_sub)) / compress_ratio;
        const int sub_blocks = sub_max_vis < max_blocks ? sub_max_vis : max_blocks;

        for (int b_base = b_first; b_base < sub_blocks; b_base += grid_stride) {
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int b = b_base + step * 8 + warp;
                if (b >= sub_blocks) break;
                const int lp = b / blocks_per_page;
                const int phys_page = (lp >= 0 && lp < max_pages_per_slot) ? bt[lp] : 0;
                const int64_t phys_b =
                    static_cast<int64_t>(phys_page) * blocks_per_page + (b % blocks_per_page);
                const uint32_t pk = pdl_load_gpu_relaxed_u32(
                    reinterpret_cast<const uint32_t*>(k_pool_fp8 + phys_b * k_qsa_head_dim +
                                                      4 * lane));
                float k4[4];
                fp8x::unpack_e4m3x4(pk, k4);

                for (int rq = 0; rq < n_sub; ++rq) {
                    const int n_vis_r =
                        (read_only_verify ? slot.seq_tokens
                                          : (slot.seq_tokens + q0 + rq + 1)) /
                        compress_ratio;
                    if (b >= n_vis_r) continue;
                    float total = 0.0f;
                    for (int h = 0; h < q_heads; ++h) {
                        const uint2 raw = *reinterpret_cast<const uint2*>(&s_q[rq][h][4 * lane]);
                        const float2 lo = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                        const float2 hi = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                        const float d = warp_reduce_sum(
                            fmaf(lo.x, k4[0], fmaf(lo.y, k4[1], fmaf(hi.x, k4[2], hi.y * k4[3]))));
                        total = fmaf(s_w[rq][h], fmaxf(d, 0.0f), total);
                    }
                    if (lane == 0) {
                        const float sc = total * eff_scale;
                        const int row_idx = slot.offset_rows + q0 + rq;
                        scores[static_cast<int64_t>(row_idx) * max_blocks + b] =
                            has_weights ? (sc + 0.0f) : (fmaxf(sc, 0.0f) + 0.0f);
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(k_fused_topk_nt, 2)
qsa_select_slots_kernel(const float* __restrict__ scores, const SlotInput* __restrict__ slots_dev,
                        int bucket_slots, int compress_ratio, int top_blocks, int max_blocks,
                        bool read_only_verify, int32_t* __restrict__ selected_blocks,
                        int32_t* __restrict__ selected_counts, bool sort_output,
                        uint32_t zero_opaque) {
    __shared__ uint32_t hist[k_topk_hist_bins];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint64_t cand_eq[k_topk_smem_eq_cap];
    __shared__ uint32_t warp_buf[k_fused_topk_nw];
    __shared__ uint32_t meta[8];
    __shared__ int s_meta[4];

    const int row_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const int b = qsa_find_slot_for_row(slots_dev, bucket_slots, row_idx);
        if (b >= 0) {
            const SlotInput s = slots_dev[b];
            s_meta[0] = s.slot_id;
            s_meta[1] = s.seq_tokens;
            s_meta[2] = row_idx - s.offset_rows;
        } else {
            s_meta[0] = -1;
            s_meta[1] = 0;
            s_meta[2] = 0;
        }
    }
    __syncthreads();

    if (s_meta[0] < 0) {
        if (tid == 0 && selected_counts != nullptr) selected_counts[row_idx] = 0;
        pdl_launch_dependents();
        return;
    }

    const int n_vis = (read_only_verify ? s_meta[1] : (s_meta[1] + s_meta[2] + 1)) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? n_vis : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;

    if (tid == 0 && selected_counts != nullptr) selected_counts[row_idx] = k;
    select_single_cta_512(scores + static_cast<int64_t>(row_idx) * max_blocks, n_blocks, k,
                          top_blocks, sort_output,
                          selected_blocks + static_cast<int64_t>(row_idx) * top_blocks, hist,
                          top_items, cand_eq, warp_buf, meta, tid, warp, lane);
    pdl_launch_dependents();
}

}  // namespace

std::size_t qsa_index_select_scratch_bytes(int max_m, int max_blocks) noexcept {
    if (max_m <= 0 || max_blocks <= 0) return 0;
    const std::size_t score_b =
        static_cast<std::size_t>(max_m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    if (max_blocks <= k_fused_part_min_blocks) return score_b;
    const std::size_t aligned_score_b = (score_b + 127u) & ~std::size_t{127};
    const int aux_rows = std::min(max_m, k_topk_multi_max_m);
    return aligned_score_b + static_cast<std::size_t>(aux_rows) * k_fused_aux_bytes_per_row;
}

void qsa_index_select(const QsaIndexSelect& args, Stream stream) {
    SEPPIA_CHECK(args.m >= 1, "qsa_index_select: invalid m");
    SEPPIA_CHECK(args.q_heads >= 1 && args.q_heads <= k_max_qsa_heads,
                 "qsa_index_select: invalid q_heads");
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_select: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.budget_tokens >= args.compress_ratio,
                 "qsa_index_select: invalid compress_ratio or budget_tokens");
    const int top_blocks = args.budget_tokens / args.compress_ratio;
    SEPPIA_CHECK(top_blocks >= 1 && top_blocks <= k_qsa_max_top_blocks,
                 "qsa_index_select: top_blocks exceeds limit");
    SEPPIA_CHECK(args.q_idx != nullptr && args.k_pool_fp8 != nullptr &&
                     args.selected_blocks != nullptr,
                 "qsa_index_select: null pointer");

    const int max_blocks =
        args.max_blocks > 0
            ? args.max_blocks
            : static_cast<int>((args.pos0 + args.m) / args.compress_ratio);
    auto s = static_cast<cudaStream_t>(stream);
    const int sms = cached_device_sms();
    const int grid_blocks =
        args.pos_dev != nullptr
            ? max_blocks
            : std::min<int>(max_blocks,
                            static_cast<int>((args.pos0 + args.m) / args.compress_ratio));

    const int key_stride_u16 = (max_blocks + 7) & ~7;
    const std::size_t u16_bytes = static_cast<std::size_t>(args.m) *
                                  static_cast<std::size_t>(key_stride_u16) * sizeof(uint16_t);
    const bool use_prefill_u16 =
        (!args.sort_output && !args.tree_mode && args.m >= qsa_u16::k_u16_min_m &&
         args.q_heads <= qsa_u16::k_u16_max_q_heads &&
         top_blocks <= qsa_u16::k_u16_max_top_blocks && args.q_weights_bf16 == nullptr &&
         args.score_scale <= 0.0f && max_blocks > 0 && args.scratch != nullptr &&
         args.scratch_bytes >= u16_bytes);
    if (use_prefill_u16) {
        int bpp_shift = 0;
        int bpp_mask = 0;
        if (args.block_table != nullptr) {
            const int bpp = k_kv_page_tokens / args.compress_ratio;
            SEPPIA_CHECK(args.max_pages > 0 && (k_kv_page_tokens % args.compress_ratio) == 0 &&
                             bpp > 0 && (bpp & (bpp - 1)) == 0,
                         "qsa_index_select: invalid paged block_table config");
            while ((1 << bpp_shift) < bpp) ++bpp_shift;
            bpp_mask = bpp - 1;
        }
#ifdef SEPPIA_HAS_SM120A
        if (cached_device_cc() >= 120) {
            launch_qsa_prefill_u16_120a(args, max_blocks, grid_blocks, top_blocks, bpp_shift,
                                        bpp_mask, s);
            return;
        }
#endif
        qsa_u16::launch_qsa_prefill_u16_impl(args, max_blocks, grid_blocks, top_blocks, bpp_shift,
                                             bpp_mask, s);
        return;
    }

    const std::size_t score_bytes =
        static_cast<std::size_t>(args.m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    const std::size_t need = qsa_index_select_scratch_bytes(args.m, max_blocks);
    SEPPIA_CHECK(max_blocks == 0 || (args.scratch != nullptr && args.scratch_bytes >= score_bytes),
                 "qsa_index_select: insufficient scratch");

    auto* const scores = static_cast<float*>(args.scratch);

    const bool has_fused_aux =
        (args.m <= k_topk_multi_max_m && grid_blocks > k_fused_part_min_blocks &&
         args.scratch_bytes >= need);
    const std::size_t aux_off = (score_bytes + 127u) & ~std::size_t{127};
    char* const fused_aux_base =
        has_fused_aux ? (static_cast<char*>(args.scratch) + aux_off) : nullptr;

    if (grid_blocks > 0) {
        launch_qsa_score_blocks(args, max_blocks, grid_blocks, sms, scores, fused_aux_base, s);
    }

    if (has_fused_aux) {
        const int target_parts = std::clamp(sms / 2, 16, k_par_max_parts);
        const int parts = std::clamp(grid_blocks / 512, 2, target_parts);
        const dim3 pgrid(static_cast<unsigned>(parts), static_cast<unsigned>(args.m));
        qsa_select_hist_kernel<<<pgrid, k_fused_topk_nt, 0, s>>>(
            scores, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks,
            fused_aux_base, args.selected_blocks, args.selected_counts, args.tree_mode,
            args.sort_output);
        CUDA_CHECK(cudaGetLastError());
        qsa_select_emit_kernel<<<pgrid, k_fused_topk_nt, 0, s>>>(
            scores, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks,
            fused_aux_base, args.selected_blocks, args.selected_counts, args.tree_mode,
            args.sort_output);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 fgrid(1u, static_cast<unsigned>(args.m));
    qsa_select_single_kernel<<<fgrid, k_fused_topk_nt, 0, s>>>(
        scores, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks,
        args.selected_blocks, args.selected_counts, args.tree_mode, args.sort_output);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_index_select_slots_scratch_bytes(int max_rows, int max_blocks) noexcept {
    if (max_rows <= 0 || max_blocks <= 0) return 0;
    return math::align_up(
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(max_blocks) * sizeof(float),
        std::size_t{256});
}

void qsa_index_select_slots(const QsaIndexSelectSlots& args, Stream stream) {
    SEPPIA_CHECK(args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots &&
                     args.max_rows >= 0 && args.max_rows <= k_max_spec_verify_rows,
                 "qsa_index_select_slots: invalid dimensions");
    if (args.bucket_slots == 0 || args.max_rows == 0 || args.max_blocks <= 0) return;
    SEPPIA_CHECK(args.q_idx && args.k_pool_fp8 && args.block_tables && args.max_pages_per_slot > 0 &&
                     args.slots_dev && args.selected_blocks && args.scratch &&
                     args.q_heads >= 1 && args.q_heads <= k_max_qsa_heads &&
                     args.head_dim == k_qsa_head_dim && args.compress_ratio >= 1 &&
                     (k_kv_page_tokens % args.compress_ratio) == 0,
                 "qsa_index_select_slots: invalid arguments");
    const int top_blocks = args.budget_tokens / args.compress_ratio;
    SEPPIA_CHECK(top_blocks >= 1 && top_blocks <= k_qsa_max_top_blocks,
                 "qsa_index_select_slots: invalid top_blocks");
    const std::size_t need = qsa_index_select_slots_scratch_bytes(args.max_rows, args.max_blocks);
    SEPPIA_CHECK(args.scratch_bytes >= need, "qsa_index_select_slots: insufficient scratch");

    auto s = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_device_enabled();
    const int x_ctas = std::clamp(math::ceil_div(args.max_blocks, 32), 1, 128);
    const dim3 sgrid(static_cast<unsigned>(x_ctas), static_cast<unsigned>(args.bucket_slots));
    const float eff_scale = (args.score_scale > 0.0f) ? args.score_scale : k_rsqrt_d;
    CUDA_CHECK(pdl_launch(qsa_score_slots_paged_kernel, sgrid, dim3(256), 0, s, use_pdl,
                          static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8,
                          args.q_weights_bf16, eff_scale, args.block_tables,
                          args.max_pages_per_slot, args.slots_dev, args.bucket_slots, args.q_heads,
                          args.compress_ratio, args.max_blocks, args.read_only_verify,
                          static_cast<float*>(args.scratch), 0u));

    const dim3 fgrid(1u, static_cast<unsigned>(args.max_rows));
    CUDA_CHECK(pdl_launch(qsa_select_slots_kernel, fgrid, dim3(k_fused_topk_nt), 0, s, use_pdl,
                          static_cast<const float*>(args.scratch), args.slots_dev,
                          args.bucket_slots, args.compress_ratio, top_blocks, args.max_blocks,
                          args.read_only_verify, args.selected_blocks, args.selected_counts,
                          args.sort_output, 0u));
}

}  // namespace seppia::kernels::attn
