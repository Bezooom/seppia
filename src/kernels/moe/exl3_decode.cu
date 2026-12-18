#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/exl3_device.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/moe/common.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using detail::exl3_swiglu;
using exl3::k_had_scale;
using exl3::smem_decode_mcg;
using exl3::store_f32x4;
using exl3::tile_words;

constexpr int k_exl3_moe_max_m = 16;
constexpr int k_exl3_moe_max_topk = 16;
constexpr int k_exl3_moe_max_counters = 2048;
constexpr int k_exl3_dec_m = 16;

struct Exl3V2Layout {
    int sk_up = 1;
    int num_counters = 0;
    std::size_t uids_bytes = 0;
    std::size_t ucnt_bytes = 0;
    std::size_t mem_bytes = 0;
    std::size_t cnt_bytes = 0;
    std::size_t xh0_bytes = 0;
    std::size_t xh1_bytes = 0;
    std::size_t z_bytes = 0;
    std::size_t total_bytes = 0;
};

struct Exl3V2Scratch {
    int* uids = nullptr;
    int* ucount = nullptr;
    int* members = nullptr;
    int* counters = nullptr;
    __half* xh0 = nullptr;
    __half* xh1 = nullptr;
    float* z = nullptr;
};

int select_sk_up(int m, int p_count, int hidden, int inter) noexcept {
    const int n_nb_up = inter >> 7;
    const int kt_up = hidden >> 4;
    int sk = (m == 1) ? 8 : ((m <= 3) ? 2 : 1);
    while (sk > 1 && ((kt_up % (2 * sk)) != 0 || p_count * n_nb_up > k_exl3_moe_max_counters)) {
        sk >>= 1;
    }
    return sk;
}

Exl3V2Layout plan_v2_layout(int m, const Shape& shape) noexcept {
    Exl3V2Layout l{};
    const int p_count = m * shape.top_k;
    const auto p_u = static_cast<std::size_t>(p_count);
    const auto m_u = static_cast<std::size_t>(m);
    const auto h_u = static_cast<std::size_t>(shape.hidden);
    const auto i_u = static_cast<std::size_t>(shape.inter);
    l.sk_up = select_sk_up(m, p_count, shape.hidden, shape.inter);
    l.num_counters = (l.sk_up > 1) ? (p_count * (shape.inter >> 7)) : 0;
    l.uids_bytes = math::align_up(p_u * sizeof(int), std::size_t{256});
    l.ucnt_bytes = std::size_t{256};
    l.mem_bytes = math::align_up(p_u * k_exl3_dec_m * sizeof(int), std::size_t{256});
    l.cnt_bytes = (l.num_counters > 0)
                      ? math::align_up(static_cast<std::size_t>(l.num_counters) * sizeof(int),
                                       std::size_t{256})
                      : std::size_t{0};
    l.xh0_bytes = math::align_up(m_u * h_u * sizeof(__half), std::size_t{256});
    l.xh1_bytes = math::align_up(p_u * i_u * sizeof(__half), std::size_t{256});
    const std::size_t z_up_bytes =
        (l.sk_up > 1) ? (p_u * 2u * static_cast<std::size_t>(l.sk_up) * i_u * sizeof(float))
                      : std::size_t{0};
    const std::size_t z_dn_bytes = p_u * h_u * sizeof(float);
    l.z_bytes = math::align_up(std::max(z_up_bytes, z_dn_bytes), std::size_t{256});
    l.total_bytes = l.uids_bytes + l.ucnt_bytes + l.mem_bytes + l.cnt_bytes + l.xh0_bytes +
                    l.xh1_bytes + l.z_bytes;
    return l;
}

Exl3V2Scratch bind_v2_scratch(void* ws, std::size_t ws_bytes, const Exl3V2Layout& l) {
    SEPPIA_CHECK(ws != nullptr && ws_bytes >= l.total_bytes,
                 "moe::exl3_up_down_slots: workspace smaller than exl3_v2_scratch_bytes");
    auto* base = static_cast<std::byte*>(ws);
    std::size_t off = 0;
    Exl3V2Scratch sc{};
    sc.uids = reinterpret_cast<int*>(base + off);
    off += l.uids_bytes;
    sc.ucount = reinterpret_cast<int*>(base + off);
    off += l.ucnt_bytes;
    sc.members = reinterpret_cast<int*>(base + off);
    off += l.mem_bytes;
    sc.counters = (l.cnt_bytes > 0) ? reinterpret_cast<int*>(base + off) : nullptr;
    off += l.cnt_bytes;
    sc.xh0 = reinterpret_cast<__half*>(base + off);
    off += l.xh0_bytes;
    sc.xh1 = reinterpret_cast<__half*>(base + off);
    off += l.xh1_bytes;
    sc.z = reinterpret_cast<float*>(base + off);
    return sc;
}

constexpr int k_exl3_v2_max_slots = 128;
constexpr int k_exl3_v2_max_experts = 512;

template <int MaskWords, int ChunkCap>
__global__ void __launch_bounds__(256)
exl3_moe_group_rot_kernel(const int32_t* __restrict__ pick, int p_count, int experts,
                          int* __restrict__ uids, int* __restrict__ ucount,
                          int* __restrict__ members, const __nv_bfloat16* __restrict__ x,
                          const __half* __restrict__ w13_suh, __half* __restrict__ xh0, int m,
                          int hidden, int rot_ctas_per_row, int* __restrict__ counters,
                          int num_counters) {
    static_assert(MaskWords == 1 || MaskWords == 2 || MaskWords == 4);
    static_assert(ChunkCap == 8 || ChunkCap == k_exl3_dec_m);
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0) {
        __shared__ uint32_t emask[k_exl3_v2_max_experts][MaskWords];
        __shared__ int warp_tot[8];

#pragma unroll
        for (int w = 0; w < MaskWords; ++w) {
            emask[tid][w] = 0u;
            emask[tid + 256][w] = 0u;
        }
        __syncthreads();

        if (tid < p_count) {
            const int e = pick[tid];
            if (e >= 0 && e < experts) {
                if constexpr (MaskWords == 1) {
                    atomicOr(&emask[e][0], 1u << tid);
                } else {
                    atomicOr(&emask[e][tid >> 5], 1u << (tid & 31));
                }
            }
        }
        __syncthreads();

        uint32_t words0[MaskWords];
        uint32_t words1[MaskWords];
        int cnt0 = 0;
        int cnt1 = 0;
#pragma unroll
        for (int w = 0; w < MaskWords; ++w) {
            const uint32_t m0 = (tid < experts) ? emask[tid][w] : 0u;
            const uint32_t m1 = (tid + 256 < experts) ? emask[tid + 256][w] : 0u;
            words0[w] = m0;
            words1[w] = m1;
            cnt0 += __popc(m0);
            cnt1 += __popc(m1);
        }
        const int used0 =
            (ChunkCap == 8) ? ((cnt0 + 7) >> 3) : ((cnt0 + k_exl3_dec_m - 1) >> 4);
        const int used1 =
            (ChunkCap == 8) ? ((cnt1 + 7) >> 3) : ((cnt1 + k_exl3_dec_m - 1) >> 4);
        const int used_chunks = used0 + used1;

        const int lane = tid & 31;
        const int warp = tid >> 5;
        int inc = used_chunks;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) warp_tot[warp] = inc;
        __syncthreads();
        if (warp == 0) {
            const int v = lane < 8 ? warp_tot[lane] : 0;
            int s = v;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int q = __shfl_up_sync(0xFFFFFFFFu, s, o);
                if (lane >= o) s += q;
            }
            if (lane < 8) warp_tot[lane] = s - v;
            if (lane == 7) ucount[0] = s;
        }
        __syncthreads();

        auto emit_expert = [&](int exp_id, const uint32_t (&words)[MaskWords], int place) {
            int chunk_pos = 0;
            uids[place] = exp_id;
#pragma unroll
            for (int w = 0; w < MaskWords; ++w) {
                uint32_t mw = words[w];
                while (mw != 0u) {
                    const int bit = __ffs(static_cast<int>(mw)) - 1;
                    mw &= (mw - 1u);
                    if (chunk_pos == ChunkCap) {
                        ++place;
                        uids[place] = exp_id;
                        chunk_pos = 0;
                    }
                    members[place * k_exl3_dec_m + chunk_pos++] = w * 32 + bit;
                }
            }
            for (; chunk_pos < ChunkCap; ++chunk_pos) {
                members[place * k_exl3_dec_m + chunk_pos] = -1;
            }
        };

        const int base = warp_tot[warp] + inc - used_chunks;
        if (cnt0 > 0) emit_expert(tid, words0, base);
        if (cnt1 > 0) emit_expert(tid + 256, words1, base + used0);
        for (int i = tid; i < num_counters; i += 256) counters[i] = 0;
        return;
    }

    const int r_idx = static_cast<int>(blockIdx.x) - 1;
    const int row = r_idx / rot_ctas_per_row;
    const int cta_in_row = r_idx - row * rot_ctas_per_row;
    const int blk = cta_in_row * 8 + (tid >> 5);
    const int lane = tid & 31;
    if (row >= m || blk * 128 >= hidden) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load_bf16x4(x + static_cast<std::size_t>(row) * hidden + k, v);
    load_f16x4(w13_suh + k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= k_had_scale;
    store_f16x4(xh0 + static_cast<std::size_t>(row) * hidden + k, v);
}

template <int ChunkCap>
void launch_group_rot(const int32_t* idx, int p_count, int experts, const Exl3V2Scratch& sc,
                      const __nv_bfloat16* x_ptr, const __half* w13_suh, int m, int hidden,
                      int rot_ctas_per_row, int num_counters, unsigned grid, cudaStream_t stream) {
    if (p_count <= 32) {
        exl3_moe_group_rot_kernel<1, ChunkCap><<<grid, 256, 0, stream>>>(
            idx, p_count, experts, sc.uids, sc.ucount, sc.members, x_ptr, w13_suh, sc.xh0, m, hidden,
            rot_ctas_per_row, sc.counters, num_counters);
    } else if (p_count <= 64) {
        exl3_moe_group_rot_kernel<2, ChunkCap><<<grid, 256, 0, stream>>>(
            idx, p_count, experts, sc.uids, sc.ucount, sc.members, x_ptr, w13_suh, sc.xh0, m, hidden,
            rot_ctas_per_row, sc.counters, num_counters);
    } else {
        exl3_moe_group_rot_kernel<4, ChunkCap><<<grid, 256, 0, stream>>>(
            idx, p_count, experts, sc.uids, sc.ucount, sc.members, x_ptr, w13_suh, sc.xh0, m, hidden,
            rot_ctas_per_row, sc.counters, num_counters);
    }
    CUDA_CHECK(cudaGetLastError());
}

struct MoeV2GateUpArgs {
    const uint32_t* w13;
    const __half* w13_svh;
    const __half* w2_suh;
    const __half* xh0;
    __half* xh1;
    __nv_bfloat16* out_bf16;
    float* z;
    int* counters;
    const int* uids;
    const int* ucount;
    const int* members;
    int p_count;
    int top_k;
    int hidden;
    int inter;
    int sk;
    float act_clamp;
};

template <bool Nongated, bool Softcap>
__device__ __forceinline__ void k2_finish_slot(float (&gv)[4], float (&uv)[4], int lane, int e,
                                               int slot, int col, const MoeV2GateUpArgs& a) {
    fwht128(gv, lane);
    float act[4];
    if constexpr (Nongated) {
        (void)uv;
        float sg[4];
        load_f16x4(a.w13_svh + static_cast<std::size_t>(e) * a.inter + col, sg);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            act[j] = detail::squared_relu_tanh_act(gv[j] * k_had_scale * sg[j], a.act_clamp);
        }
    } else {
        fwht128(uv, lane);
        float sg[4], su[4];
        load_f16x4(a.w13_svh + (static_cast<std::size_t>(e) * 2u + 0u) * a.inter + col, sg);
        load_f16x4(a.w13_svh + (static_cast<std::size_t>(e) * 2u + 1u) * a.inter + col, su);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = gv[j] * k_had_scale * sg[j];
            const float u = uv[j] * k_had_scale * su[j];
            act[j] = exl3_swiglu<Softcap>(g, u);
        }
    }
    // Preserve exact BF16 intermediate rounding between gate/up activation and down projection.
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(act[0], act[1]);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(act[2], act[3]);
    if (a.out_bf16 != nullptr) {
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b01);
        u.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(a.out_bf16 + static_cast<std::size_t>(slot) * a.inter + col) = u;
    }
    const float2 f01 = __bfloat1622float2(b01);
    const float2 f23 = __bfloat1622float2(b23);
    float r2[4] = {f01.x, f01.y, f23.x, f23.y};
    float s2[4];
    load_f16x4(a.w2_suh + static_cast<std::size_t>(e) * a.inter + col, s2);
#pragma unroll
    for (int j = 0; j < 4; ++j) r2[j] *= s2[j];
    fwht128(r2, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) r2[j] *= k_had_scale;
    store_f16x4(a.xh1 + static_cast<std::size_t>(slot) * a.inter + col, r2);
}

template <int K, bool Nongated, bool Softcap, l2::Evict Ev, bool MaxM8>
__global__ void __launch_bounds__(256, MaxM8 ? 3 : 2)
exl3_moe_dec_gateup_fused_kernel(MoeV2GateUpArgs a) {
    static_assert(K == 2 || K == 3 || K == 4);
    static_assert(!(Nongated && Softcap));
    constexpr int k_rm = MaxM8 ? 8 : k_exl3_dec_m;
    constexpr int k_tw = tile_words<K>();
    constexpr int k_half_u32 = 2 * 8 * k_tw;
    constexpr int k_half_u4 = k_half_u32 / 4;
    constexpr int k_ring_u32 = Nongated ? k_half_u32 : (2 * k_half_u32);
    constexpr int k_red_halves = Nongated ? 1 : 2;
    union K2Smem {
        uint32_t ring[3][k_ring_u32];
        float red[k_red_halves][8][128];
    };
    __shared__ __align__(16) K2Smem sm;
    __shared__ int rows_sh[k_rm];
    __shared__ int sm_last;

    const int ucnt = a.ucount[0];
    if (ucnt <= 0) return;

    const int n_nb = a.inter >> 7;
    const int sk = a.sk;
    const int total = ucnt * n_nb * sk;
    const int tid = static_cast<int>(threadIdx.x);
    const int wn = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ktiles = a.hidden >> 4;
    const int n_steps = (ktiles >> 1) / sk;
    const std::size_t nb_stride = static_cast<std::size_t>(ktiles) * (8u * k_tw);
    const std::size_t mat_words = static_cast<std::size_t>(n_nb) * nb_stride;
    const uint64_t pol = l2::policy<Ev>();
    const bool load_up = !Nongated && (tid >= 128);
    const int load_lane = tid & 127;
    const bool do_load = Nongated ? (tid < k_half_u4) : (load_lane < k_half_u4);
    const int load_u32 = load_lane * 4;
    const int dst_u32 = (load_up ? k_half_u32 : 0) + load_u32;

    for (int wid = static_cast<int>(blockIdx.x); wid < total; wid += static_cast<int>(gridDim.x)) {
        const int split = wid % sk;
        const int unb = wid / sk;
        const int nb = unb % n_nb;
        const int u = unb / n_nb;

        if (tid < k_rm) rows_sh[tid] = a.members[u * k_exl3_dec_m + tid];
        __syncthreads();
        if (rows_sh[0] < 0) {
            __syncthreads();
            continue;
        }

        const int e = a.uids[u];
        const int kt0 = split * (n_steps * 2);
        const std::size_t e_off = static_cast<std::size_t>(e) * (Nongated ? 1u : 2u) * mat_words +
                                  static_cast<std::size_t>(nb) * nb_stride +
                                  static_cast<std::size_t>(kt0) * (8u * k_tw);
        const uint32_t* load_base = a.w13 + e_off + (load_up ? mat_words : std::size_t{0}) + load_u32;

        const int r0 = rows_sh[g];
        const __half* p0 =
            (r0 < 0) ? nullptr
                     : (a.xh0 + static_cast<std::size_t>(r0 / a.top_k) * a.hidden + kt0 * 16 + 2 * t);
        const __half* p1 = nullptr;
        if constexpr (!MaxM8) {
            const int r1 = rows_sh[g + 8];
            p1 = (r1 < 0) ? nullptr
                          : (a.xh0 + static_cast<std::size_t>(r1 / a.top_k) * a.hidden + kt0 * 16 +
                             2 * t);
        }

        float acc_g[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc_u[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll
        for (int st = 0; st < 2; ++st) {
            if (st < n_steps && do_load) {
                l2::cp_async16<Ev>(sm.ring[st] + dst_u32,
                                   load_base + static_cast<std::size_t>(st) * k_half_u32, pol);
            }
            cp_async_commit();
        }

#pragma unroll 1
        for (int i = 0; i < n_steps; ++i) {
            cp_async_wait<1>();
            __syncthreads();
            const int s_cur = i % 3;
            const int nxt = i + 2;
            if (nxt < n_steps && do_load) {
                l2::cp_async16<Ev>(sm.ring[nxt % 3] + dst_u32,
                                   load_base + static_cast<std::size_t>(nxt) * k_half_u32, pol);
            }
            cp_async_commit();

            const uint32_t* st_ptr = sm.ring[s_cur];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int koff = (i * 2 + kk) * 16;
                uint32_t xv[4];
                xv[0] = p0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + koff)) : 0u;
                xv[2] = p0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + koff + 8)) : 0u;
                if constexpr (MaxM8) {
                    xv[1] = 0u;
                    xv[3] = 0u;
                } else {
                    xv[1] = p1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 + koff)) : 0u;
                    xv[3] = p1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 + koff + 8)) : 0u;
                }

                uint32_t b0[2], b1[2];
                const int t_off = (kk * 8 + wn) * k_tw;
                smem_decode_mcg<K>(st_ptr + t_off, lane, b0, b1);
                mma_m16n8k16_f16(acc_g[0], xv, b0);
                mma_m16n8k16_f16(acc_g[1], xv, b1);
                if constexpr (!Nongated) {
                    smem_decode_mcg<K>(st_ptr + k_half_u32 + t_off, lane, b0, b1);
                    mma_m16n8k16_f16(acc_u[0], xv, b0);
                    mma_m16n8k16_f16(acc_u[1], xv, b1);
                }
            }
        }
        cp_async_wait<0>();
        __syncthreads();

        const int col = nb * 128 + 4 * lane;
        int rlo_lim = 8;
        if constexpr (!MaxM8) { if (rows_sh[8] >= 0) rlo_lim = k_rm; }
#pragma unroll
        for (int rlo = 0; rlo < k_rm; rlo += 8) {
            if constexpr (!MaxM8) {
                if (rlo >= rlo_lim) break;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int sc = wn * 16 + h * 8 + 2 * t;
                *reinterpret_cast<float2*>(&sm.red[0][g][sc]) =
                    (rlo != 0) ? make_float2(acc_g[h][2], acc_g[h][3])
                               : make_float2(acc_g[h][0], acc_g[h][1]);
                if constexpr (!Nongated) {
                    *reinterpret_cast<float2*>(&sm.red[1][g][sc]) =
                        (rlo != 0) ? make_float2(acc_u[h][2], acc_u[h][3])
                                   : make_float2(acc_u[h][0], acc_u[h][1]);
                }
            }
            __syncthreads();

            const int slot = rows_sh[rlo + wn];
            if (slot >= 0) {
                const float4 fg = *reinterpret_cast<const float4*>(&sm.red[0][wn][4 * lane]);
                float4 fu = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (!Nongated) {
                    fu = *reinterpret_cast<const float4*>(&sm.red[1][wn][4 * lane]);
                }
                if (sk == 1) {
                    float gv[4] = {fg.x, fg.y, fg.z, fg.w};
                    float uv[4] = {fu.x, fu.y, fu.z, fu.w};
                    k2_finish_slot<Nongated, Softcap>(gv, uv, lane, e, slot, col, a);
                } else {
                    *reinterpret_cast<float4*>(
                        a.z + (static_cast<std::size_t>(split) * a.p_count + slot) * a.inter + col) =
                        fg;
                    if constexpr (!Nongated) {
                        *reinterpret_cast<float4*>(
                            a.z +
                            (static_cast<std::size_t>(sk + split) * a.p_count + slot) * a.inter +
                            col) = fu;
                    }
                }
            }
            __syncthreads();
        }

        if (sk > 1) {
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                sm_last = (atomicAdd(a.counters + unb, 1) == sk - 1) ? 1 : 0;
            }
            __syncthreads();
            if (sm_last != 0) {
                __threadfence();
                for (int r = wn; r < rlo_lim; r += 8) {
                    const int slot = rows_sh[r];
                    if (slot < 0) continue;
                    float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float uv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int s = 0; s < sk; ++s) {
                        const float4 fg = __ldcg(reinterpret_cast<const float4*>(
                            a.z + (static_cast<std::size_t>(s) * a.p_count + slot) * a.inter + col));
                        gv[0] += fg.x;
                        gv[1] += fg.y;
                        gv[2] += fg.z;
                        gv[3] += fg.w;
                        if constexpr (!Nongated) {
                            const float4 fu = __ldcg(reinterpret_cast<const float4*>(
                                a.z +
                                (static_cast<std::size_t>(sk + s) * a.p_count + slot) * a.inter +
                                col));
                            uv[0] += fu.x;
                            uv[1] += fu.y;
                            uv[2] += fu.z;
                            uv[3] += fu.w;
                        }
                    }
                    k2_finish_slot<Nongated, Softcap>(gv, uv, lane, e, slot, col, a);
                }
                __syncthreads();
                if (tid == 0) a.counters[unb] = 0;
            }
            __syncthreads();
        }
    }
}

struct MoeV2DownArgs {
    const uint32_t* w2;
    const __half* w2_svh;
    const __half* xh1;
    const float* wts;
    float* z;
    const int* uids;
    const int* ucount;
    const int* members;
    int p_count;
    int hidden;
    int inter;
};

template <int K, l2::Evict Ev, bool MaxM8>
__global__ void __launch_bounds__(128, 4)
exl3_moe_dec_down_fused_kernel(MoeV2DownArgs a) {
    static_assert(K == 2 || K == 3 || K == 4);
    constexpr int k_rm = MaxM8 ? 8 : k_exl3_dec_m;
    constexpr int k_tw = tile_words<K>();
    constexpr int k_stage_u32 = 2 * 8 * k_tw;
    constexpr int k_stage_u4 = k_stage_u32 / 4;
    union K3Smem {
        uint32_t ring[3][k_stage_u32];
        float red[8][128];
    };
    __shared__ __align__(16) K3Smem sm;
    __shared__ int rows_sh[k_rm];

    const int ucnt = a.ucount[0];
    if (ucnt <= 0) return;

    const int n_nb = a.hidden >> 7;
    const int total = ucnt * n_nb;
    const int tid = static_cast<int>(threadIdx.x);
    const int wn = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ktiles = a.inter >> 4;
    const int n_steps = ktiles >> 1;
    const std::size_t nb_stride = static_cast<std::size_t>(ktiles) * (8u * k_tw);
    const std::size_t mat_words = static_cast<std::size_t>(n_nb) * nb_stride;
    const uint64_t pol = l2::policy<Ev>();
    const bool do_load = (tid < k_stage_u4);

    for (int wid = static_cast<int>(blockIdx.x); wid < total; wid += static_cast<int>(gridDim.x)) {
        const int nb = wid % n_nb;
        const int u = wid / n_nb;

        if (tid < k_rm) rows_sh[tid] = a.members[u * k_exl3_dec_m + tid];
        __syncthreads();
        if (rows_sh[0] < 0) {
            __syncthreads();
            continue;
        }

        const int e = a.uids[u];
        const uint32_t* load_base = a.w2 + static_cast<std::size_t>(e) * mat_words +
                                    static_cast<std::size_t>(nb) * nb_stride + tid * 4;

        const int r0 = rows_sh[g];
        const __half* p0 =
            (r0 < 0) ? nullptr : (a.xh1 + static_cast<std::size_t>(r0) * a.inter + 2 * t);
        const __half* p1 = nullptr;
        if constexpr (!MaxM8) {
            const int r1 = rows_sh[g + 8];
            p1 = (r1 < 0) ? nullptr
                          : (a.xh1 + static_cast<std::size_t>(r1) * a.inter + 2 * t);
        }

        float acc[2][2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[j][h][c] = 0.0f;

#pragma unroll
        for (int st = 0; st < 2; ++st) {
            if (st < n_steps && do_load) {
                l2::cp_async16<Ev>(sm.ring[st] + tid * 4,
                                   load_base + static_cast<std::size_t>(st) * k_stage_u32, pol);
            }
            cp_async_commit();
        }

#pragma unroll 1
        for (int i = 0; i < n_steps; ++i) {
            cp_async_wait<1>();
            __syncthreads();
            const int s_cur = i % 3;
            const int nxt = i + 2;
            if (nxt < n_steps && do_load) {
                l2::cp_async16<Ev>(sm.ring[nxt % 3] + tid * 4,
                                   load_base + static_cast<std::size_t>(nxt) * k_stage_u32, pol);
            }
            cp_async_commit();

            const uint32_t* st_ptr = sm.ring[s_cur];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int koff = (i * 2 + kk) * 16;
                uint32_t xv[4];
                xv[0] = p0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + koff)) : 0u;
                xv[2] = p0 ? __ldg(reinterpret_cast<const uint32_t*>(p0 + koff + 8)) : 0u;
                if constexpr (MaxM8) {
                    xv[1] = 0u;
                    xv[3] = 0u;
                } else {
                    xv[1] = p1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 + koff)) : 0u;
                    xv[3] = p1 ? __ldg(reinterpret_cast<const uint32_t*>(p1 + koff + 8)) : 0u;
                }

#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t b0[2], b1[2];
                    smem_decode_mcg<K>(st_ptr + (kk * 8 + wn * 2 + j) * k_tw, lane, b0, b1);
                    mma_m16n8k16_f16(acc[j][0], xv, b0);
                    mma_m16n8k16_f16(acc[j][1], xv, b1);
                }
            }
        }
        cp_async_wait<0>();
        __syncthreads();

        const int col = nb * 128 + 4 * lane;
        float sv[4];
        load_f16x4(a.w2_svh + static_cast<std::size_t>(e) * a.hidden + col, sv);
        int rlo_lim = 8;
        if constexpr (!MaxM8) { if (rows_sh[8] >= 0) rlo_lim = k_rm; }
#pragma unroll
        for (int rlo = 0; rlo < k_rm; rlo += 8) {
            if constexpr (!MaxM8) {
                if (rlo >= rlo_lim) break;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int sc = (wn * 2 + j) * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&sm.red[g][sc]) =
                        (rlo != 0) ? make_float2(acc[j][h][2], acc[j][h][3])
                                   : make_float2(acc[j][h][0], acc[j][h][1]);
                }
            }
            __syncthreads();

            for (int r = wn; r < 8; r += 4) {
                const int slot = rows_sh[rlo + r];
                if (slot < 0) continue;
                const float4 f = *reinterpret_cast<const float4*>(&sm.red[r][4 * lane]);
                float v[4] = {f.x, f.y, f.z, f.w};
                fwht128(v, lane);
                const float wk = a.wts[slot] * k_had_scale;
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * sv[j] * wk;
                store_f32x4(a.z + static_cast<std::size_t>(slot) * a.hidden + col, v);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256)
exl3_reduce_slots_f32_kernel(const float* __restrict__ slot_partials, int m, int top_k, int hidden,
                             float* __restrict__ out_f32) {
    const int vec_cols = hidden >> 2;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= m * vec_cols) return;
    const int row = idx / vec_cols;
    const int col4 = idx - row * vec_cols;
    const auto* src = reinterpret_cast<const float4*>(slot_partials);
    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) *
                                 static_cast<std::size_t>(vec_cols) +
                             static_cast<std::size_t>(col4);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const float4 v = __ldg(src + base + static_cast<std::size_t>(k) * vec_cols);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    reinterpret_cast<float4*>(out_f32)[idx] = sum;
}

template <int K>
void launch_exl3_gateup(bool nongated, bool max_m8, bool softcap, bool use_l2, unsigned k2_grid,
                        const MoeV2GateUpArgs& k2_args, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_tag) {
        constexpr l2::Evict Ev = decltype(ev_tag)::value;
        if (nongated) {
            if (max_m8) {
                exl3_moe_dec_gateup_fused_kernel<K, true, false, Ev, true>
                    <<<k2_grid, 256, 0, stream>>>(k2_args);
            } else {
                exl3_moe_dec_gateup_fused_kernel<K, true, false, Ev, false>
                    <<<k2_grid, 256, 0, stream>>>(k2_args);
            }
        } else if (max_m8) {
            if (softcap) {
                exl3_moe_dec_gateup_fused_kernel<K, false, true, Ev, true>
                    <<<k2_grid, 256, 0, stream>>>(k2_args);
            } else {
                exl3_moe_dec_gateup_fused_kernel<K, false, false, Ev, true>
                    <<<k2_grid, 256, 0, stream>>>(k2_args);
            }
        } else if (softcap) {
            exl3_moe_dec_gateup_fused_kernel<K, false, true, Ev, false>
                <<<k2_grid, 256, 0, stream>>>(k2_args);
        } else {
            exl3_moe_dec_gateup_fused_kernel<K, false, false, Ev, false>
                <<<k2_grid, 256, 0, stream>>>(k2_args);
        }
    });
}

template <int K>
void launch_exl3_down(bool max_m8, bool use_l2, unsigned k3_grid, const MoeV2DownArgs& k3_args,
                      cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_tag) {
        constexpr l2::Evict Ev = decltype(ev_tag)::value;
        if (max_m8) {
            exl3_moe_dec_down_fused_kernel<K, Ev, true><<<k3_grid, 128, 0, stream>>>(k3_args);
        } else {
            exl3_moe_dec_down_fused_kernel<K, Ev, false><<<k3_grid, 128, 0, stream>>>(k3_args);
        }
    });
}

}  // namespace

bool exl3_supports_v2(const Expert& expert, int m, const Shape& shape) noexcept {
    if (!exl3_prefill_v2_supported(expert, shape)) return false;
    if (m < 1 || m > k_exl3_moe_max_m) return false;
    if (shape.top_k < 1 || shape.top_k > k_exl3_moe_max_topk) return false;
    if (m * shape.top_k > k_exl3_v2_max_slots) return false;
    return shape.experts >= 1 && shape.experts <= k_exl3_v2_max_experts;
}

std::size_t exl3_v2_scratch_bytes(int m, const Shape& shape) noexcept {
    if (m <= 0 || shape.top_k <= 0 || shape.hidden <= 0 || shape.inter <= 0 ||
        (shape.hidden % 128) != 0 || (shape.inter % 128) != 0) {
        return 0;
    }
    return plan_v2_layout(m, shape).total_bytes;
}

const float* exl3_up_down_slots(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                                const Expert& expert, void* ws, std::size_t ws_bytes,
                                const LaunchPolicy& policy, cudaStream_t stream,
                                const Shape& shape, uint16_t* opt_act_bf16) {
    SEPPIA_CHECK(exl3_supports_v2(expert, m, shape),
                 "moe::exl3_up_down_slots: expert or shape does not satisfy V2 requirements");
    SEPPIA_CHECK(x_bf16 != nullptr && idx != nullptr && wts != nullptr &&
                     expert.w13 != nullptr && expert.w13_scale != nullptr &&
                     expert.w13_svh != nullptr && expert.w2 != nullptr &&
                     expert.w2_scale != nullptr && expert.w2_svh != nullptr,
                 "moe::exl3_up_down_slots: null pointer");

    const int p_count = m * shape.top_k;
    const int n_nb_up = shape.inter >> 7;
    const int n_nb_dn = shape.hidden >> 7;
    const Exl3V2Layout lay = plan_v2_layout(m, shape);
    const Exl3V2Scratch sc = bind_v2_scratch(ws, ws_bytes, lay);

    const bool max_m8 = (m <= 8);
    const int rot_ctas_per_row = ((shape.hidden >> 7) + 7) / 8;
    const unsigned k1_grid = static_cast<unsigned>(1 + m * rot_ctas_per_row);
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const auto* w13_suh = static_cast<const __half*>(expert.w13_scale);
    if (max_m8) {
        launch_group_rot<8>(idx, p_count, shape.experts, sc, x_ptr, w13_suh, m, shape.hidden,
                            rot_ctas_per_row, lay.num_counters, k1_grid, stream);
    } else {
        launch_group_rot<k_exl3_dec_m>(idx, p_count, shape.experts, sc, x_ptr, w13_suh, m,
                                       shape.hidden, rot_ctas_per_row, lay.num_counters, k1_grid,
                                       stream);
    }

    const int max_grid = std::max(1, (policy.sms > 0 ? policy.sms : 128) * 4);
    const bool use_l2 = policy.l2_evict_first;

    const MoeV2GateUpArgs k2_args{
        static_cast<const uint32_t*>(expert.w13),
        static_cast<const __half*>(expert.w13_svh),
        static_cast<const __half*>(expert.w2_scale),
        sc.xh0,
        sc.xh1,
        reinterpret_cast<__nv_bfloat16*>(opt_act_bf16),
        sc.z,
        sc.counters,
        sc.uids,
        sc.ucount,
        sc.members,
        p_count,
        shape.top_k,
        shape.hidden,
        shape.inter,
        lay.sk_up,
        shape.act_clamp,
    };
    const unsigned k2_grid =
        static_cast<unsigned>(std::min(p_count * n_nb_up * lay.sk_up, max_grid));
    const bool nongated = (expert.gate_up == GateUpLayout::nongated);
    detail::dispatch_exl3_moe_bits(expert.exl3_w13_bits, [&](auto k_tag) {
        launch_exl3_gateup<decltype(k_tag)::value>(nongated, max_m8, shape.softcap_act, use_l2,
                                                   k2_grid, k2_args, stream);
    });
    CUDA_CHECK(cudaGetLastError());

    const MoeV2DownArgs k3_args{
        static_cast<const uint32_t*>(expert.w2),
        static_cast<const __half*>(expert.w2_svh),
        sc.xh1,
        wts,
        sc.z,
        sc.uids,
        sc.ucount,
        sc.members,
        p_count,
        shape.hidden,
        shape.inter,
    };
    const unsigned k3_grid = static_cast<unsigned>(std::min(p_count * n_nb_dn, max_grid));
    detail::dispatch_exl3_moe_bits(expert.exl3_w2_bits, [&](auto k_tag) {
        launch_exl3_down<decltype(k_tag)::value>(max_m8, use_l2, k3_grid, k3_args, stream);
    });
    CUDA_CHECK(cudaGetLastError());
    return sc.z;
}

void exl3_reduce_slots_f32(const float* slot_partials, int m, int top_k, int hidden,
                           float* out_f32, cudaStream_t stream) {
    SEPPIA_CHECK(m >= 0 && top_k > 0 && hidden > 0 && (hidden % 4) == 0,
                 "moe::exl3_reduce_slots_f32: invalid shape");
    if (m == 0) return;
    SEPPIA_CHECK(slot_partials != nullptr && out_f32 != nullptr,
                 "moe::exl3_reduce_slots_f32: null pointer");
    const int total = m * (hidden >> 2);
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    exl3_reduce_slots_f32_kernel<<<grid, 256, 0, stream>>>(slot_partials, m, top_k, hidden,
                                                           out_f32);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
