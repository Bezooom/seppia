#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/decode_formats.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::detail {

static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * sizeof(BlockIQ4_XS));
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * sizeof(BlockQ4_K));
static_assert(sizeof(MoeS8tcTileQ2_K) == 16u * sizeof(BlockQ2_K));
static_assert(sizeof(MoeS8tcTileQ3_K) == 16u * sizeof(BlockQ3_K));

inline constexpr int k_s8tc_m1_max_slots = 64;
inline constexpr int k_s8tc_max_slots = 512;

__device__ __forceinline__ int dp4a_u4(uint4 a, uint4 b) {
    int dp = __dp4a(static_cast<int32_t>(a.x), static_cast<int32_t>(b.x), 0);
    dp = __dp4a(static_cast<int32_t>(a.y), static_cast<int32_t>(b.y), dp);
    dp = __dp4a(static_cast<int32_t>(a.z), static_cast<int32_t>(b.z), dp);
    return __dp4a(static_cast<int32_t>(a.w), static_cast<int32_t>(b.w), dp);
}

struct alignas(16) S8tcWorklist {
    int32_t n_active;
    int32_t pad[3];
    int32_t uexp[k_s8tc_max_slots];
    int32_t exp_start[k_s8tc_max_slots];
    int32_t exp_cnt[k_s8tc_max_slots];
    int32_t sorted_tok[k_s8tc_max_slots];
    int32_t sorted_slot[k_s8tc_max_slots];
};
static_assert(sizeof(S8tcWorklist) <= k_s8tc_wl_bytes);

struct S8tcScratch {
    S8tcWorklist* wl = nullptr;
    uint32_t* inter_qs = nullptr;
    float2* inter_ds = nullptr;
    uint32_t* sh_inter_qs = nullptr;
    float2* sh_inter_ds = nullptr;
    uint32_t* x_qs = nullptr;
    float2* x_ds = nullptr;
    float* part_f32 = nullptr;
};

inline S8tcScratch bind_s8tc_scratch(const Workspace& ws, int m, const Shape& shape,
                                     int shared_inter = 0) {
    SEPPIA_CHECK(m >= 1 && m <= k_s8tc_max_decode_m, "moe::s8tc: m must be in 1..64");
    const std::size_t need = s8tc_decode_scratch_bytes(m, shape, shared_inter);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need,
                 "moe::s8tc: insufficient workspace scratch");
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    const std::size_t inter_blks = nslots * static_cast<std::size_t>(shape.inter >> 5);
    const std::size_t inter_qs_bytes = math::align_up(inter_blks * 32u, k_workspace_align_bytes);
    const std::size_t inter_ds_bytes = math::align_up(inter_blks * 8u, k_workspace_align_bytes);
    const std::size_t x_blks =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.hidden >> 5);
    const std::size_t x_qs_bytes = math::align_up(x_blks * 32u, k_workspace_align_bytes);

    auto* base = static_cast<uint8_t*>(ws.scratch);
    S8tcScratch s{};
    s.wl = reinterpret_cast<S8tcWorklist*>(base);
    std::size_t off = math::align_up(k_s8tc_wl_bytes, k_workspace_align_bytes);
    s.inter_qs = reinterpret_cast<uint32_t*>(base + off);
    off += inter_qs_bytes;
    s.inter_ds = reinterpret_cast<float2*>(base + off);
    off += inter_ds_bytes;
    if (shared_inter > 0) {
        const std::size_t sh_blks =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(shared_inter >> 5);
        const std::size_t sh_qs_bytes = math::align_up(sh_blks * 32u, k_workspace_align_bytes);
        const std::size_t sh_ds_bytes = math::align_up(sh_blks * 8u, k_workspace_align_bytes);
        s.sh_inter_qs = reinterpret_cast<uint32_t*>(base + off);
        off += sh_qs_bytes;
        s.sh_inter_ds = reinterpret_cast<float2*>(base + off);
        off += sh_ds_bytes;
    }
    s.x_qs = reinterpret_cast<uint32_t*>(base + off);
    s.x_ds = reinterpret_cast<float2*>(base + off + x_qs_bytes);
    s.part_f32 = reinterpret_cast<float*>(base + off);
    return s;
}

template <bool k_neg_s = false>
__device__ __forceinline__ void quantize_block32_q8(const uint16_t* __restrict__ src_blk, int t,
                                                    uint32_t gmask, uint32_t* dst_qs8,
                                                    float2* dst_ds) {
    const uint4 v = pdl_load_gpu_relaxed_u4(src_blk + t * 8);
    __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
    vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                             __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
    const float2 fm = __bfloat1622float2(vm);
    float amax = fmaxf(fm.x, fm.y);
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax >= 1e-30f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    const uint32_t q0 = f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d);
    const uint32_t q1 = f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d);
    int sq = __dp4a(static_cast<int32_t>(q0), 0x01010101,
                    __dp4a(static_cast<int32_t>(q1), 0x01010101, 0));
    sq += __shfl_xor_sync(gmask, sq, 2);
    sq += __shfl_xor_sync(gmask, sq, 1);
    const float s = d * static_cast<float>(sq);
    dst_qs8[t * 2] = q0;
    dst_qs8[t * 2 + 1] = q1;
    if (t == 0) *dst_ds = make_float2(d, k_neg_s ? -s : s);
}

__device__ __forceinline__ void build_s8tc_worklist_warp0(
    const int32_t* __restrict__ idx, int nslots, int top_k, int* s_uexp, uint64_t* s_umask,
    int* s_nuniq, S8tcWorklist* wl_global, int* s_sorted_slot, int* s_nvalid = nullptr) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    compact_unique_any_experts_warp0(idx, nullptr, nslots, s_uexp, s_umask, nullptr, s_nuniq);
    __syncwarp();
    const int uc = *s_nuniq;
    const int cnt_lo = (lane < uc) ? __popcll(s_umask[lane]) : 0;
    const int cnt_hi = (lane + 32 < uc) ? __popcll(s_umask[lane + 32]) : 0;

    int scan_lo = cnt_lo;
    int scan_hi = cnt_hi;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int a = __shfl_up_sync(0xFFFFFFFFu, scan_lo, off);
        if (lane >= off) scan_lo += a;
        if (uc > 32) {
            const int b = __shfl_up_sync(0xFFFFFFFFu, scan_hi, off);
            if (lane >= off) scan_hi += b;
        }
    }
    const int total_lo = __shfl_sync(0xFFFFFFFFu, scan_lo, 31);
    const int total_hi = (uc > 32) ? __shfl_sync(0xFFFFFFFFu, scan_hi, 31) : 0;
    const int start_lo = scan_lo - cnt_lo;
    const int start_hi = total_lo + scan_hi - cnt_hi;

    auto scatter_u = [&](int u, int start, int cnt) {
        if (u >= uc) return;
        if (wl_global != nullptr) {
            wl_global->uexp[u] = s_uexp[u];
            wl_global->exp_start[u] = start;
            wl_global->exp_cnt[u] = cnt;
        }
        uint64_t rem = s_umask[u];
        int p = start;
        while (rem != 0ull) {
            const int sl = __ffsll(static_cast<long long>(rem)) - 1;
            rem &= rem - 1ull;
            if (wl_global != nullptr) {
                wl_global->sorted_tok[p] = sl / top_k;
                wl_global->sorted_slot[p] = sl;
            }
            if (s_sorted_slot != nullptr) s_sorted_slot[p] = sl;
            ++p;
        }
    };
    scatter_u(lane, start_lo, cnt_lo);
    if (uc > 32) scatter_u(lane + 32, start_hi, cnt_hi);
    if (lane == 0) {
        if (wl_global != nullptr) wl_global->n_active = uc;
        if (s_nvalid != nullptr) *s_nvalid = total_lo + total_hi;
    }
}

__device__ __forceinline__ void build_s8tc_worklist_cta256(
    const int32_t* __restrict__ idx, int nslots, int top_k, int* s_e, int* s_rep_cnt,
    int* s_start, S8tcWorklist* wl_global) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int s0 = tid;
    const int s1 = tid + 256;
    const int e0 = (s0 < nslots) ? pdl_load_gpu_relaxed_i32(idx + s0) : -1;
    const int e1 = (s1 < nslots) ? pdl_load_gpu_relaxed_i32(idx + s1) : -1;
    s_e[s0] = e0;
    s_e[s1] = e1;
    s_rep_cnt[s0] = 0;
    s_rep_cnt[s1] = 0;
    const bool all_lt_256 = (__syncthreads_and(e0 < 256 && e1 < 256) != 0);

    if (all_lt_256) {
        const int rank0 = (s0 < nslots && e0 >= 0) ? atomicAdd(&s_rep_cnt[e0], 1) : -1;
        const int rank1 = (s1 < nslots && e1 >= 0) ? atomicAdd(&s_rep_cnt[e1], 1) : -1;
        __syncthreads();

        const int c = s_rep_cnt[tid];
        const int nz = (c > 0) ? 1 : 0;
        int sc_nz = nz;
        int sc_c = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int pn = __shfl_up_sync(0xFFFFFFFFu, sc_nz, off);
            const int pc = __shfl_up_sync(0xFFFFFFFFu, sc_c, off);
            if (lane >= off) {
                sc_nz += pn;
                sc_c += pc;
            }
        }
        __shared__ int s_warp_nz[8];
        __shared__ int s_warp_c[8];
        if (lane == 31) {
            s_warp_nz[wid] = sc_nz;
            s_warp_c[wid] = sc_c;
        }
        __syncthreads();

        if (wid == 0 && lane < 8) {
            int wn = s_warp_nz[lane];
            int wc = s_warp_c[lane];
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int pn = __shfl_up_sync(0xFFu, wn, off);
                const int pc = __shfl_up_sync(0xFFu, wc, off);
                if (lane >= off) {
                    wn += pn;
                    wc += pc;
                }
            }
            s_warp_nz[lane] = wn;
            s_warp_c[lane] = wc;
        }
        __syncthreads();

        const int base_u = (wid > 0 ? s_warp_nz[wid - 1] : 0) + sc_nz - nz;
        const int base_pos = (wid > 0 ? s_warp_c[wid - 1] : 0) + sc_c - c;
        s_start[tid] = base_pos;
        if (c > 0) {
            wl_global->uexp[base_u] = tid;
            wl_global->exp_start[base_u] = base_pos;
            wl_global->exp_cnt[base_u] = c;
        }
        if (tid == 255) wl_global->n_active = s_warp_nz[7];
        __syncthreads();

        if (rank0 >= 0) {
            const int p = s_start[e0] + rank0;
            wl_global->sorted_tok[p] = s0 / top_k;
            wl_global->sorted_slot[p] = s0;
        }
        if (rank1 >= 0) {
            const int p = s_start[e1] + rank1;
            wl_global->sorted_tok[p] = s1 / top_k;
            wl_global->sorted_slot[p] = s1;
        }
        return;
    }

    int is_rep[2] = {0, 0};
    const int slots[2] = {s0, s1};
    const int exps[2] = {e0, e1};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int s = slots[k];
        const int e = exps[k];
        int my_cnt = 0;
        if (s < nslots && e >= 0) {
            bool first = true;
            for (int j = 0; j < s; ++j) {
                if (s_e[j] == e) {
                    first = false;
                    break;
                }
            }
            if (first) {
                is_rep[k] = 1;
                my_cnt = 1;
                for (int j = s + 1; j < nslots; ++j) {
                    if (s_e[j] == e) ++my_cnt;
                }
            }
        }
        s_rep_cnt[s] = is_rep[k] ? my_cnt : 0;
    }
    __syncthreads();

    if (tid == 0) {
        int u = 0;
        int pos = 0;
        for (int i = 0; i < nslots; ++i) {
            const int c = s_rep_cnt[i];
            if (c > 0) {
                wl_global->uexp[u] = s_e[i];
                wl_global->exp_start[u] = pos;
                wl_global->exp_cnt[u] = c;
                s_start[i] = pos;
                pos += c;
                ++u;
            } else {
                s_start[i] = -1;
            }
        }
        wl_global->n_active = u;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (is_rep[k]) {
            const int s = slots[k];
            const int e = exps[k];
            int p = s_start[s];
            for (int j = s; j < nslots; ++j) {
                if (s_e[j] == e) {
                    wl_global->sorted_tok[p] = j / top_k;
                    wl_global->sorted_slot[p] = j;
                    ++p;
                }
            }
        }
    }
}

template <ExpertFormat k_fmt, bool k_m1, int BT, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_sub_q4_iq4(
    int blk, uint32_t qx, uint32_t qy,
    const std::conditional_t<k_fmt == ExpertFormat::iq4_xs, uint2, uint4>& h0,
    const std::conditional_t<k_fmt == ExpertFormat::iq4_xs, uint2, uint4>& h1, float2 dm0, float2 dm1,
    uint32_t sh0, uint32_t sh1, int sub, LoadBFn&& load_b, LoadDsFn&& load_ds,
    float (&acc)[BT][4]) {
    uint32_t a_op[4];
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        a_op[0] = iq4_lo_to_s8x4(qx);
        a_op[1] = iq4_lo_to_s8x4(qy);
        a_op[2] = iq4_hi_to_s8x4(qx);
        a_op[3] = iq4_hi_to_s8x4(qy);
    } else {
        a_op[0] = qx & 0x0F0F0F0Fu;
        a_op[1] = qy & 0x0F0F0F0Fu;
        a_op[2] = (qx >> 4) & 0x0F0F0F0Fu;
        a_op[3] = (qy >> 4) & 0x0F0F0F0Fu;
    }

    float d0 = 0.0f;
    float mn0 = 0.0f;
    float d1 = 0.0f;
    float mn1 = 0.0f;
    if constexpr (BT > 1) {
        if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            d0 = decode_iq4xs_subblock(h0.y, sh0, dm0.x, sub);
            d1 = decode_iq4xs_subblock(h1.y, sh1, dm1.x, sub);
        } else {
            decode_q4k_subblock(h0, sub, dm0, d0, mn0);
            decode_q4k_subblock(h1, sub, dm1, d1, mn1);
        }
    }
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        load_b(bt, blk, b0, b1);
        int32_t d_int[4];
        mma_m16n8k32_s8_z(d_int, a_op, b0, b1);
        float2 xd0{};
        float2 xd1{};
        load_ds(bt, blk, xd0, xd1);
        if constexpr (BT == 1) {
            if constexpr (k_fmt == ExpertFormat::iq4_xs) {
                d0 = decode_iq4xs_subblock(h0.y, sh0, dm0.x, sub);
                d1 = decode_iq4xs_subblock(h1.y, sh1, dm1.x, sub);
            } else {
                decode_q4k_subblock(h0, sub, dm0, d0, mn0);
                decode_q4k_subblock(h1, sub, dm1, d1, mn1);
            }
        }
        if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            acc[bt][0] = fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), acc[bt][0]);
            acc[bt][2] = fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), acc[bt][2]);
            if constexpr (!k_m1) {
                acc[bt][1] = fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), acc[bt][1]);
                acc[bt][3] = fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), acc[bt][3]);
            }
        } else {
            acc[bt][0] =
                fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), fmaf(-mn0, xd0.y, acc[bt][0]));
            acc[bt][2] =
                fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), fmaf(-mn1, xd0.y, acc[bt][2]));
            if constexpr (!k_m1) {
                acc[bt][1] =
                    fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), fmaf(-mn0, xd1.y, acc[bt][1]));
                acc[bt][3] =
                    fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), fmaf(-mn1, xd1.y, acc[bt][3]));
            }
        }
    }
}

template <ExpertFormat k_fmt, bool k_m1, int BT, l2::Evict E, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_tile_sb_bt(const uint8_t* __restrict__ tile_ptr, int sb,
                                                    int lane, int gid, LoadBFn&& load_b,
                                                    LoadDsFn&& load_ds, float (&acc)[BT][4]) {
    static_assert(BT == 1 || BT == 2);
    const uint64_t pol = l2::policy<E>();
    if constexpr (k_fmt == ExpertFormat::q2_k) {
        const auto* tile = reinterpret_cast<const MoeS8tcTileQ2_K*>(tile_ptr);
        const uint32_t dm0_raw = __ldg(&tile->dm[gid]);
        const uint32_t dm1_raw = __ldg(&tile->dm[gid + 8]);
        const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&dm0_raw));
        const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&dm1_raw));
        const auto* sc0_u32 = reinterpret_cast<const uint32_t*>(&tile->sc[gid]);
        const auto* sc1_u32 = reinterpret_cast<const uint32_t*>(&tile->sc[gid + 8]);
        const int gth = lane & 3;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint4 qv = l2::ld_stream<E>(&tile->qs[n][lane], pol);
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int sub = n * 4 + j;
                const int shift = 2 * j;
                const uint32_t a_lo[4] = {(qv.x >> shift) & 0x03030303u,
                                          (qv.y >> shift) & 0x03030303u, 0u, 0u};
                const uint32_t a_hi[4] = {0u, 0u, (qv.z >> shift) & 0x03030303u,
                                          (qv.w >> shift) & 0x03030303u};
                const int blk = sb * 8 + sub;
                const uint32_t w0 = __ldg(sc0_u32 + (sub >> 1));
                const uint32_t w1 = __ldg(sc1_u32 + (sub >> 1));
                const int bsh = (sub & 1) * 16;
                const uint32_t b0_lo = (w0 >> bsh) & 0xFFu;
                const uint32_t b0_hi = (w0 >> (bsh + 8)) & 0xFFu;
                const uint32_t b1_lo = (w1 >> bsh) & 0xFFu;
                const uint32_t b1_hi = (w1 >> (bsh + 8)) & 0xFFu;
                const float dl0_r0 = dm0.x * static_cast<float>(b0_lo & 0x0Fu);
                const float ml0_r0 = dm0.y * static_cast<float>(b0_lo >> 4);
                const float dl1_r0 = dm0.x * static_cast<float>(b0_hi & 0x0Fu);
                const float ml1_r0 = dm0.y * static_cast<float>(b0_hi >> 4);
                const float dl0_r1 = dm1.x * static_cast<float>(b1_lo & 0x0Fu);
                const float ml0_r1 = dm1.y * static_cast<float>(b1_lo >> 4);
                const float dl1_r1 = dm1.x * static_cast<float>(b1_hi & 0x0Fu);
                const float ml1_r1 = dm1.y * static_cast<float>(b1_hi >> 4);
                const int t0_lane = k_m1 ? 0 : (2 * gth) * 4;

#pragma unroll
                for (int bt = 0; bt < BT; ++bt) {
                    uint32_t b0 = 0u;
                    uint32_t b1 = 0u;
                    load_b(bt, blk, b0, b1);

                    int32_t d_lo[4];
                    int32_t d_hi[4];
                    mma_m16n8k32_s8_z(d_lo, a_lo, b0, 0u);
                    mma_m16n8k32_s8_z(d_hi, a_hi, 0u, b1);

                    int s0 = __dp4a(static_cast<int32_t>(b0), 0x01010101, 0);
                    int s1 = __dp4a(static_cast<int32_t>(b1), 0x01010101, 0);
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
                    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
                    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
                    const float sum_lo0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, s0, t0_lane));
                    const float sum_hi0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, s1, t0_lane));

                    float2 xd0{};
                    float2 xd1{};
                    load_ds(bt, blk, xd0, xd1);

                    const float v00 = fmaf(dl0_r0, static_cast<float>(d_lo[0]),
                                           fmaf(-ml0_r0, sum_lo0,
                                                fmaf(dl1_r0, static_cast<float>(d_hi[0]),
                                                     -ml1_r0 * sum_hi0)));
                    const float v20 = fmaf(dl0_r1, static_cast<float>(d_lo[2]),
                                           fmaf(-ml0_r1, sum_lo0,
                                                fmaf(dl1_r1, static_cast<float>(d_hi[2]),
                                                     -ml1_r1 * sum_hi0)));
                    acc[bt][0] = fmaf(xd0.x, v00, acc[bt][0]);
                    acc[bt][2] = fmaf(xd0.x, v20, acc[bt][2]);
                    if constexpr (!k_m1) {
                        const int t1_lane = (2 * gth + 1) * 4;
                        const float sum_lo1 =
                            static_cast<float>(__shfl_sync(0xFFFFFFFFu, s0, t1_lane));
                        const float sum_hi1 =
                            static_cast<float>(__shfl_sync(0xFFFFFFFFu, s1, t1_lane));
                        const float v01 = fmaf(dl0_r0, static_cast<float>(d_lo[1]),
                                               fmaf(-ml0_r0, sum_lo1,
                                                    fmaf(dl1_r0, static_cast<float>(d_hi[1]),
                                                         -ml1_r0 * sum_hi1)));
                        const float v21 = fmaf(dl0_r1, static_cast<float>(d_lo[3]),
                                               fmaf(-ml0_r1, sum_lo1,
                                                    fmaf(dl1_r1, static_cast<float>(d_hi[3]),
                                                         -ml1_r1 * sum_hi1)));
                        acc[bt][1] = fmaf(xd1.x, v01, acc[bt][1]);
                        acc[bt][3] = fmaf(xd1.x, v21, acc[bt][3]);
                    }
                }
            }
        }
        return;
    } else if constexpr (k_fmt == ExpertFormat::q3_k) {
        const auto* tile = reinterpret_cast<const MoeS8tcTileQ3_K*>(tile_ptr);
        const float d_r0 = quant_f16_to_f32(__ldg(&tile->d[gid]));
        const float d_r1 = quant_f16_to_f32(__ldg(&tile->d[gid + 8]));
        const uint32_t r0_s0 = __ldg(&tile->sc[gid][0]);
        const uint32_t r0_s1 = __ldg(&tile->sc[gid][1]);
        const uint32_t r0_s2 = __ldg(&tile->sc[gid][2]);
        const uint32_t r1_s0 = __ldg(&tile->sc[gid + 8][0]);
        const uint32_t r1_s1 = __ldg(&tile->sc[gid + 8][1]);
        const uint32_t r1_s2 = __ldg(&tile->sc[gid + 8][2]);
        const uint4 hm = l2::ld_stream<E>(&tile->hm[lane], pol);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint4 qv = l2::ld_stream<E>(&tile->qs[n][lane], pol);
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int sub = n * 4 + j;
                const int shift = 2 * j;
                auto dec_q3 = [&](uint32_t qw, uint32_t hw) -> uint32_t {
                    const uint32_t lo = (qw >> shift) & 0x03030303u;
                    const uint32_t hi =
                        ((sub <= 2) ? (hw << (2 - sub)) : (hw >> (sub - 2))) & 0x04040404u;
                    return ((lo | hi) + 0x7C7C7C7Cu) ^ 0x80808080u;
                };
                const uint32_t a_lo[4] = {dec_q3(qv.x, hm.x), dec_q3(qv.y, hm.y), 0u, 0u};
                const uint32_t a_hi[4] = {0u, 0u, dec_q3(qv.z, hm.z), dec_q3(qv.w, hm.w)};
                const int blk = sb * 8 + sub;
                float dl0_r0 = 0.0f, dl1_r0 = 0.0f, dl0_r1 = 0.0f, dl1_r1 = 0.0f;
                decode_q3k_subblock_scales(r0_s0, r0_s1, r0_s2, d_r0, sub, dl0_r0, dl1_r0);
                decode_q3k_subblock_scales(r1_s0, r1_s1, r1_s2, d_r1, sub, dl0_r1, dl1_r1);

#pragma unroll
                for (int bt = 0; bt < BT; ++bt) {
                    uint32_t b0 = 0u;
                    uint32_t b1 = 0u;
                    load_b(bt, blk, b0, b1);

                    int32_t d_lo[4];
                    int32_t d_hi[4];
                    mma_m16n8k32_s8_z(d_lo, a_lo, b0, 0u);
                    mma_m16n8k32_s8_z(d_hi, a_hi, 0u, b1);

                    float2 xd0{};
                    float2 xd1{};
                    load_ds(bt, blk, xd0, xd1);

                    acc[bt][0] = fmaf(xd0.x,
                                      fmaf(dl0_r0, static_cast<float>(d_lo[0]),
                                           dl1_r0 * static_cast<float>(d_hi[0])),
                                      acc[bt][0]);
                    acc[bt][2] = fmaf(xd0.x,
                                      fmaf(dl0_r1, static_cast<float>(d_lo[2]),
                                           dl1_r1 * static_cast<float>(d_hi[2])),
                                      acc[bt][2]);
                    if constexpr (!k_m1) {
                        acc[bt][1] = fmaf(xd1.x,
                                          fmaf(dl0_r0, static_cast<float>(d_lo[1]),
                                               dl1_r0 * static_cast<float>(d_hi[1])),
                                          acc[bt][1]);
                        acc[bt][3] = fmaf(xd1.x,
                                          fmaf(dl0_r1, static_cast<float>(d_lo[3]),
                                               dl1_r1 * static_cast<float>(d_hi[3])),
                                          acc[bt][3]);
                    }
                }
            }
        }
        return;
    } else {
        const auto* tile = reinterpret_cast<const MoeS8tcTile<k_fmt>*>(tile_ptr);
        using HdrU = std::conditional_t<k_fmt == ExpertFormat::iq4_xs, uint2, uint4>;
        const HdrU h0 = __ldg(reinterpret_cast<const HdrU*>(&tile->hdr[gid]));
        const HdrU h1 = __ldg(reinterpret_cast<const HdrU*>(&tile->hdr[gid + 8]));
        float2 dm0{};
        float2 dm1{};
        uint32_t sh0 = 0u;
        uint32_t sh1 = 0u;
        if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            dm0.x = quant_f16_to_f32(static_cast<uint16_t>(h0.x & 0xFFFFu));
            dm1.x = quant_f16_to_f32(static_cast<uint16_t>(h1.x & 0xFFFFu));
            sh0 = h0.x >> 16;
            sh1 = h1.x >> 16;
        } else {
            dm0 = __half22float2(*reinterpret_cast<const __half2*>(&h0.x));
            dm1 = __half22float2(*reinterpret_cast<const __half2*>(&h1.x));
        }
        uint4 ql = l2::ld_stream<E>(&tile->ql[0][lane], pol);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 cur = ql;
            if (g + 1 < 4) ql = l2::ld_stream<E>(&tile->ql[g + 1][lane], pol);
            s8tc_mma_sub_q4_iq4<k_fmt, k_m1, BT>(sb * 8 + 2 * g, cur.x, cur.y, h0, h1, dm0, dm1,
                                                 sh0, sh1, 2 * g, load_b, load_ds, acc);
            s8tc_mma_sub_q4_iq4<k_fmt, k_m1, BT>(sb * 8 + 2 * g + 1, cur.z, cur.w, h0, h1, dm0, dm1,
                                                 sh0, sh1, 2 * g + 1, load_b, load_ds, acc);
        }
    }
}

template <ExpertFormat k_fmt, bool k_m1, l2::Evict E, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_tile_sb(const uint8_t* __restrict__ tile_ptr, int sb,
                                                 int lane, int gid, LoadBFn&& load_b,
                                                 LoadDsFn&& load_ds, float (&acc)[4]) {
    float acc1[1][4] = {{acc[0], acc[1], acc[2], acc[3]}};
    auto lb = [&](int, int blk, uint32_t& b0, uint32_t& b1) { load_b(blk, b0, b1); };
    auto ld = [&](int, int blk, float2& xd0, float2& xd1) { load_ds(blk, xd0, xd1); };
    s8tc_mma_tile_sb_bt<k_fmt, k_m1, 1, E>(tile_ptr, sb, lane, gid, lb, ld, acc1);
    acc[0] = acc1[0][0];
    acc[1] = acc1[0][1];
    acc[2] = acc1[0][2];
    acc[3] = acc1[0][3];
}

template <ExpertFormat k_fmt, bool k_m1, l2::Evict E, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_strip(const uint8_t* __restrict__ w_strip, int sb_start,
                                               int sb_step, int n_sb, int lane, int gid,
                                               LoadBFn&& load_b, LoadDsFn&& load_ds,
                                               float (&acc)[4]) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    for (int sb = sb_start; sb < n_sb; sb += sb_step) {
        s8tc_mma_tile_sb<k_fmt, k_m1, E>(w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb,
                                         lane, gid, load_b, load_ds, acc);
    }
}

void up_s8tc_fused_emit_q8(const S8tcScratch& s, const uint16_t* x_bf16, const int32_t* idx, int m,
                           const Expert& expert, const LaunchPolicy& policy, const Shape& shape,
                           const float2* delta_gu, const uint32_t* x_qs, const float2* x_ds,
                           bool has_x_q8, cudaStream_t stream);

void up_s8tc_shared_emit_q8(const S8tcScratch& s, const uint16_t* x_bf16, const int32_t* idx, int m,
                            const Expert& expert, const SharedExpert& shared,
                            const LaunchPolicy& policy, const Shape& shape, const float2* delta_gu,
                            const uint32_t* x_qs, const float2* x_ds, bool has_x_q8,
                            cudaStream_t stream);

}  // namespace seppia::kernels::moe::detail
