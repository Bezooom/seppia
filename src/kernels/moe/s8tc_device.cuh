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

inline constexpr int k_s8tc_max_slots = 64;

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
    uint32_t* x_qs = nullptr;
    float2* x_ds = nullptr;
    float* part_f32 = nullptr;
};

inline S8tcScratch bind_s8tc_scratch(const Workspace& ws, int m, const Shape& shape) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "moe::s8tc: m must be in 1..8");
    const std::size_t need = s8tc_decode_scratch_bytes(m, shape);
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
    s.x_qs = reinterpret_cast<uint32_t*>(base + off);
    s.x_ds = reinterpret_cast<float2*>(base + off + x_qs_bytes);
    s.part_f32 = reinterpret_cast<float*>(base + off);
    return s;
}

template <bool k_neg_s = false>
__device__ __forceinline__ void quantize_block32_q8(const uint16_t* __restrict__ src_blk, int t,
                                                    uint32_t gmask, uint32_t* dst_qs8,
                                                    float2* dst_ds) {
    const uint4 v = load_ro_u4(src_blk + t * 8);
    __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
    vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                             __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
    const float2 fm = __bfloat1622float2(vm);
    float amax = fmaxf(fm.x, fm.y);
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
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
    int* s_nuniq, S8tcWorklist* wl_global, int* s_sorted_slot) {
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
    if (lane == 0 && wl_global != nullptr) wl_global->n_active = uc;
}

template <ExpertFormat k_fmt, bool k_m1, l2::Evict E, class LoadBFn, class LoadDsFn>
__device__ __forceinline__ void s8tc_mma_tile_sb(const uint8_t* __restrict__ tile_ptr, int sb,
                                                 int lane, int gid, LoadBFn&& load_b,
                                                 LoadDsFn&& load_ds, float (&acc)[4]) {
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
    const uint64_t pol = l2::policy<E>();
    auto run_sub = [&](int sub, uint32_t qx, uint32_t qy) {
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
        const int blk = sb * 8 + sub;
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        load_b(blk, b0, b1);
        int32_t d_int[4];
        mma_m16n8k32_s8_z(d_int, a_op, b0, b1);
        float2 xd0{};
        float2 xd1{};
        load_ds(blk, xd0, xd1);
        if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            const float d0 = decode_iq4xs_subblock(h0.y, sh0, dm0.x, sub);
            const float d1 = decode_iq4xs_subblock(h1.y, sh1, dm1.x, sub);
            acc[0] = fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), acc[0]);
            acc[2] = fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), acc[2]);
            if constexpr (!k_m1) {
                acc[1] = fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), acc[1]);
                acc[3] = fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), acc[3]);
            }
        } else {
            float d0 = 0.0f;
            float mn0 = 0.0f;
            float d1 = 0.0f;
            float mn1 = 0.0f;
            decode_q4k_subblock(h0, sub, dm0, d0, mn0);
            decode_q4k_subblock(h1, sub, dm1, d1, mn1);
            acc[0] = fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), fmaf(-mn0, xd0.y, acc[0]));
            acc[2] = fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), fmaf(-mn1, xd0.y, acc[2]));
            if constexpr (!k_m1) {
                acc[1] = fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), fmaf(-mn0, xd1.y, acc[1]));
                acc[3] = fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), fmaf(-mn1, xd1.y, acc[3]));
            }
        }
    };
    uint4 ql = l2::ld_stream<E>(&tile->ql[0][lane], pol);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 cur = ql;
        if (g + 1 < 4) ql = l2::ld_stream<E>(&tile->ql[g + 1][lane], pol);
        run_sub(2 * g, cur.x, cur.y);
        run_sub(2 * g + 1, cur.z, cur.w);
    }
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

}  // namespace seppia::kernels::moe::detail
