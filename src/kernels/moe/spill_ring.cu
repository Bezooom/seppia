#include "kernels/moe/spill_ring.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/moe/cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

constexpr int k_ring_threads = 256;
constexpr int k_merge_threads = 256;
constexpr int k_warm_ctas = 64;
constexpr int k_max_ring_rows = 32;

__device__ __forceinline__ uint32_t bell_load_acquire_sys(const uint32_t* ptr) {
    uint32_t val = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void bell_store_release_sys(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void sys_store_relaxed_i32(int32_t* ptr, int32_t val) {
    asm volatile("st.relaxed.sys.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void sys_store_relaxed_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void sys_store_relaxed_f32(float* ptr, float val) {
    asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float sys_load_relaxed_f32(const float* ptr) {
    float val = 0.0f;
    asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t gpu_load_acquire_u32(const uint32_t* ptr) {
    uint32_t val = 0u;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void gpu_store_release_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void gpu_spin_pause() {
    asm volatile("nanosleep.u32 64;" ::: "memory");
}

__device__ __forceinline__ void prefetch_l2_line(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
}

__device__ __forceinline__ uint32_t warp_reduce_or(uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v |= __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ bool is_off_card(int32_t e, int experts,
                                            const int32_t* __restrict__ slot_table) {
    return e >= 0 && (experts <= 0 || e < experts) && slot_table[e] < 0;
}

__global__ void __launch_bounds__(k_ring_threads)
moe_ring_kernel(SpillRingArgs args, uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);

    __shared__ uint32_t sh_off_row_mask;
    __shared__ uint32_t sh_ticket;
    __shared__ uint32_t sh_abort;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int total_pairs = args.rows * args.top_k;

    if (tid == 0) {
        sh_off_row_mask = 0u;
        sh_ticket = 0u;
        sh_abort = 0u;
    }
    __syncthreads();

    uint32_t local_row_mask = 0u;
    for (int i = tid; i < total_pairs; i += k_ring_threads) {
        const int32_t e = pdl_load_dep_i32(args.ids_dev + i);
        const bool valid_e = (e >= 0 && e < args.experts);
        const int32_t slot = valid_e ? args.slot_table_dev[e] : -1;
        if (args.log_dst_dev != nullptr) args.log_dst_dev[i] = e;
        args.remapped_ids_dev[i] = slot;
        if (valid_e && slot < 0) {
            local_row_mask |= (1u << static_cast<unsigned>(i / args.top_k));
        }
    }
    const uint32_t warp_mask = warp_reduce_or(local_row_mask);
    if (lane == 0 && warp_mask != 0u) atomicOr(&sh_off_row_mask, warp_mask);
    __syncthreads();

    const uint32_t off_mask = sh_off_row_mask;
    if (off_mask == 0u) {
        pdl_launch_dependents();
        return;
    }

    if (tid == 0) {
        // Monotonic 30-bit seq_dev prevents stale merge_state_dev race on abort and wraparound.
        uint32_t next_seq = (*args.seq_dev + 1u) & 0x3FFFFFFFu;
        if (next_seq == 0u) next_seq = 1u;
        *args.seq_dev = next_seq;
        sh_ticket = next_seq;
        sh_abort = (bell_load_acquire_sys(&args.bell_dev->abort) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    if (sh_abort != 0u) {
        pdl_launch_dependents();
        return;
    }

    for (int i = tid; i < total_pairs; i += k_ring_threads) {
        const int32_t e = pdl_load_dep_i32(args.ids_dev + i);
        const bool valid_e = (e >= 0 && e < args.experts);
        const int32_t slot = valid_e ? args.slot_table_dev[e] : -1;
        sys_store_relaxed_i32(args.ids_host_dev + i, (valid_e && slot < 0) ? e : -1);
    }

    for (int r = 0; r < args.rows; ++r) {
        if (((off_mask >> static_cast<unsigned>(r)) & 1u) == 0u) continue;
        const uint16_t* src = args.x_bf16_dev + static_cast<std::size_t>(r) * args.hidden;
        float* dst = args.x_host_dev + static_cast<std::size_t>(r) * args.hidden;
        for (int ch = tid; ch < args.hidden; ch += k_ring_threads) {
            sys_store_relaxed_f32(dst + ch, bf16_bits_to_f32(pdl_load_gpu_relaxed_u16(src + ch)));
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t meta = (static_cast<uint32_t>(args.rows) << 16) |
                              ((static_cast<uint32_t>(args.layer) & 0xFFu) << 8) | 1u;
        sys_store_relaxed_u32(&args.bell_dev->meta, meta);
        __threadfence_system();
        bell_store_release_sys(&args.bell_dev->ring_ticket, sh_ticket);
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ bool layer_has_any_miss(const SpillMergeArgs& args, int tid, int lane,
                                                   uint32_t& sh_any_miss) {
    if (tid == 0) sh_any_miss = 0u;
    __syncthreads();
    const int total_pairs = args.rows * args.top_k;
    uint32_t local_miss = 0u;
    for (int i = tid; i < total_pairs; i += k_merge_threads) {
        const int32_t e = pdl_load_dep_i32(args.ids_dev + i);
        if (is_off_card(e, args.experts, args.slot_table_dev)) local_miss = 1u;
    }
    const uint32_t warp_miss = __ballot_sync(0xFFFFFFFFu, local_miss != 0u);
    if (lane == 0 && warp_miss != 0u) atomicOr(&sh_any_miss, 1u);
    __syncthreads();
    return sh_any_miss != 0u;
}

__global__ void __launch_bounds__(k_merge_threads)
moe_merge_kernel(SpillMergeArgs args, int warm_ctas, int ch_tiles, std::size_t safe_prefetch_bytes,
                 uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);

    __shared__ uint32_t sh_any_miss;
    __shared__ uint32_t sh_abort;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);

    if (bid < warm_ctas) {
        if (!layer_has_any_miss(args, tid, lane, sh_any_miss)) {
            pdl_launch_dependents();
            return;
        }
        const auto* base = static_cast<const uint8_t*>(args.prefetch_ptr);
        const std::size_t stride_lines = static_cast<std::size_t>(warm_ctas) * k_merge_threads;
        for (std::size_t line = static_cast<std::size_t>(bid) * k_merge_threads + tid;
             (line + 1u) * 128u <= safe_prefetch_bytes; line += stride_lines) {
            prefetch_l2_line(base + line * 128u);
        }
        pdl_launch_dependents();
        return;
    }

    const int merge_block = bid - warm_ctas;

    bool need_merge = false;
    int target_row = 0;
    int target_pair = 0;
    if (args.is_per_slot_output) {
        target_pair = merge_block / ch_tiles;
        const int32_t e = pdl_load_dep_i32(args.ids_dev + target_pair);
        need_merge = is_off_card(e, args.experts, args.slot_table_dev);
    } else {
        target_row = merge_block / ch_tiles;
        for (int k = 0; k < args.top_k; ++k) {
            const int32_t e = pdl_load_dep_i32(args.ids_dev + target_row * args.top_k + k);
            if (is_off_card(e, args.experts, args.slot_table_dev)) {
                need_merge = true;
                break;
            }
        }
    }

    if (!need_merge) {
        pdl_launch_dependents();
        return;
    }

    if (tid == 0) {
        const uint32_t expected = *args.seq_dev;
        uint32_t aborted = 0u;
        if (expected == 0u) {
            aborted = 1u;
        } else {
            const uint32_t claim_val = (expected << 2) | 1u;
            bool is_poller = false;
            for (;;) {
                const uint32_t state = gpu_load_acquire_u32(args.merge_state_dev);
                if ((state >> 2) == expected) {
                    if ((state & 2u) != 0u) {
                        aborted = state & 1u;
                        break;
                    }
                    gpu_spin_pause();
                    continue;
                }
                // First resident merge CTA wins election to poll PCIe (avoids fixed-CTA deadlock).
                if (atomicCAS(args.merge_state_dev, state, claim_val) == state) {
                    is_poller = true;
                    break;
                }
            }
            if (is_poller) {
                if (bell_load_acquire_sys(&args.bell_dev->abort) != 0u) {
                    aborted = 1u;
                } else {
                    while (bell_load_acquire_sys(&args.bell_dev->done_ticket) != expected) {
                        if (bell_load_acquire_sys(&args.bell_dev->abort) != 0u) {
                            aborted = 1u;
                            break;
                        }
                        gpu_spin_pause();
                    }
                }
                gpu_store_release_u32(args.merge_state_dev, (expected << 2) | 2u | aborted);
            }
        }
        sh_abort = aborted;
    }
    __syncthreads();
    if (sh_abort != 0u) {
        pdl_launch_dependents();
        return;
    }

    const int ch = (merge_block % ch_tiles) * k_merge_threads + tid;
    if (ch < args.hidden) {
        if (args.is_per_slot_output) {
            const float val = sys_load_relaxed_f32(
                args.out_host_dev + static_cast<std::size_t>(target_pair) * args.hidden + ch);
            const float w = pdl_load_dep_f32(args.wts_dev + target_pair);
            args.out_f32_dev[static_cast<std::size_t>(target_pair) * args.hidden + ch] = w * val;
        } else {
            float add = 0.0f;
            for (int k = 0; k < args.top_k; ++k) {
                const int p = target_row * args.top_k + k;
                const int32_t e = pdl_load_dep_i32(args.ids_dev + p);
                if (is_off_card(e, args.experts, args.slot_table_dev)) {
                    const float val = sys_load_relaxed_f32(
                        args.out_host_dev + static_cast<std::size_t>(p) * args.hidden + ch);
                    add = fmaf(pdl_load_dep_f32(args.wts_dev + p), val, add);
                }
            }
            args.out_f32_dev[static_cast<std::size_t>(target_row) * args.hidden + ch] += add;
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ int split_block_rank(bool flag, int* warp_base, int& total) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const unsigned ballot = __ballot_sync(0xFFFFFFFFu, flag);
    if (lane == 0) warp_base[warp] = __popc(ballot);
    __syncthreads();
    if (warp == 0) {
        const int v = lane < warps ? warp_base[lane] : 0;
        int incl = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xFFFFFFFFu, incl, o);
            if (lane >= o) incl += u;
        }
        if (lane < warps) warp_base[lane] = incl - v;
        if (lane == 31) warp_base[32] = incl;
    }
    __syncthreads();
    total = warp_base[32];
    const int rank = warp_base[warp] + __popc(ballot & ((1u << lane) - 1u));
    __syncthreads();
    return rank;
}

struct SplitSlotMapSmem {
    int32_t slot_of[cache::k_max_experts];
    int32_t miss_slot_of[cache::k_max_experts];
    int warp_base[33];
};

__global__ void __launch_bounds__(cache::k_max_experts)
split_tiles_by_slot_map_kernel(const int32_t* __restrict__ slot_table_dev,
                               const int32_t* __restrict__ miss_slot_map_dev, int experts,
                               const TileDesc* __restrict__ in_tiles,
                               const int32_t* __restrict__ in_tiles_n,
                               TileDesc* __restrict__ hit_tiles, int32_t* __restrict__ hit_n,
                               TileDesc* __restrict__ miss_tiles, int32_t* __restrict__ miss_n) {
    __shared__ SplitSlotMapSmem sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int tiles = *in_tiles_n;

    if (tid < experts) {
        sh.slot_of[tid] = slot_table_dev[tid];
        sh.miss_slot_of[tid] = (miss_slot_map_dev != nullptr) ? miss_slot_map_dev[tid] : -1;
    }
    __syncthreads();

    int hit_base = 0;
    int miss_base = 0;
    for (int i0 = 0; i0 < tiles; i0 += stride) {
        const int i = i0 + tid;
        TileDesc td{};
        int slot = -1;
        int m_slot = -1;
        bool is_hit = false;
        bool is_miss = false;
        if (i < tiles) {
            td = in_tiles[i];
            if (td.expert >= 0 && td.expert < experts) {
                slot = sh.slot_of[td.expert];
                if (slot >= 0) {
                    is_hit = true;
                } else {
                    m_slot = sh.miss_slot_of[td.expert];
                    is_miss = (miss_slot_map_dev == nullptr || m_slot >= 0);
                }
            }
        }
        int h_cnt = 0;
        const int h_pos = split_block_rank(is_hit, sh.warp_base, h_cnt);
        if (is_hit) {
            TileDesc htd = td;
            htd.expert = slot;
            hit_tiles[hit_base + h_pos] = htd;
        }
        hit_base += h_cnt;

        int m_cnt = 0;
        const int m_pos = split_block_rank(is_miss, sh.warp_base, m_cnt);
        if (is_miss) {
            TileDesc mtd = td;
            if (miss_slot_map_dev != nullptr) mtd.expert = m_slot;
            miss_tiles[miss_base + m_pos] = mtd;
        }
        miss_base += m_cnt;
    }
    if (tid == 0) {
        *hit_n = hit_base;
        *miss_n = miss_base;
    }
}

}  // namespace

void launch_spill_ring(const SpillRingArgs& args, Stream stream, bool enable_pdl) {
    if (args.rows == 0) return;
    SEPPIA_CHECK(args.rows > 0 && args.rows <= k_max_ring_rows,
                 "moe::launch_spill_ring: rows out of range [1, 32]");
    SEPPIA_CHECK(args.top_k > 0 && args.hidden > 0 && args.experts > 0,
                 "moe::launch_spill_ring: invalid shape");
    SEPPIA_CHECK(args.slot_table_dev != nullptr && args.ids_dev != nullptr &&
                     args.remapped_ids_dev != nullptr && args.x_bf16_dev != nullptr &&
                     args.seq_dev != nullptr && args.bell_dev != nullptr &&
                     args.ids_host_dev != nullptr && args.x_host_dev != nullptr,
                 "moe::launch_spill_ring: null pointer");
    const uint32_t zero_opaque = 0u;
    CUDA_CHECK(pdl_launch(moe_ring_kernel, dim3(1), dim3(k_ring_threads), 0, stream, enable_pdl,
                          args, zero_opaque));
}

void launch_spill_merge(const SpillMergeArgs& args, Stream stream, bool enable_pdl) {
    if (args.rows == 0) return;
    SEPPIA_CHECK(args.rows > 0 && args.rows <= k_max_ring_rows,
                 "moe::launch_spill_merge: rows out of range [1, 32]");
    SEPPIA_CHECK(args.top_k > 0 && args.hidden > 0, "moe::launch_spill_merge: invalid shape");
    SEPPIA_CHECK(args.slot_table_dev != nullptr && args.ids_dev != nullptr &&
                     args.wts_dev != nullptr && args.seq_dev != nullptr &&
                     args.merge_state_dev != nullptr && args.bell_dev != nullptr &&
                     args.out_host_dev != nullptr && args.out_f32_dev != nullptr,
                 "moe::launch_spill_merge: null pointer");
    const std::size_t safe_prefetch_bytes = args.prefetch_bytes & ~std::size_t{127};
    const int warm_ctas =
        (args.prefetch_ptr != nullptr && safe_prefetch_bytes >= 128u) ? k_warm_ctas : 0;
    const int ch_tiles = math::ceil_div(args.hidden, k_merge_threads);
    const int merge_units = args.is_per_slot_output ? (args.rows * args.top_k) : args.rows;
    const int merge_ctas = merge_units * ch_tiles;
    const uint32_t zero_opaque = 0u;
    CUDA_CHECK(pdl_launch(moe_merge_kernel, dim3(static_cast<unsigned>(warm_ctas + merge_ctas)),
                          dim3(k_merge_threads), 0, stream, enable_pdl, args, warm_ctas, ch_tiles,
                          safe_prefetch_bytes, zero_opaque));
}

namespace cache {

void split_tiles_by_slot_map(const int32_t* slot_table_dev, const int32_t* miss_slot_map_dev,
                             int experts, const RouteWork& work, TileDesc* hit_tiles,
                             int32_t* hit_n, TileDesc* miss_tiles, int32_t* miss_n,
                             cudaStream_t stream) {
    SEPPIA_CHECK(experts > 0 && experts <= k_max_experts,
                 "moe::cache::split_tiles_by_slot_map: experts out of range");
    SEPPIA_CHECK(slot_table_dev != nullptr && work.tiles != nullptr && work.tiles_n != nullptr &&
                     hit_tiles != nullptr && hit_n != nullptr && miss_tiles != nullptr &&
                     miss_n != nullptr,
                 "moe::cache::split_tiles_by_slot_map: null pointer");
    const unsigned threads = static_cast<unsigned>(math::align_up(experts, 32));
    split_tiles_by_slot_map_kernel<<<1, threads, 0, stream>>>(
        slot_table_dev, miss_slot_map_dev, experts, work.tiles, work.tiles_n, hit_tiles, hit_n,
        miss_tiles, miss_n);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cache

}  // namespace seppia::kernels::moe
