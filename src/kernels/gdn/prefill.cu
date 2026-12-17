#include "kernels/common/mma.cuh"
#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda_check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_head_dim = 128;
constexpr int k_chunk = 32;
constexpr int k_chunk16 = 16;
constexpr int k_v_tile = 32;
constexpr int k_scan16_v_tile = 16;
constexpr int k_threads = 128;
constexpr int k_scan16_threads = 64;
constexpr int k_kp = k_head_dim + 8;
constexpr int k_pp = k_chunk + 8;
constexpr int k_k_exp = 14;
constexpr int k_q_exp = 17;

struct alignas(16) ChunkWy16 {
    uint4 t_frag[2][32];
    uint4 p_frag[2][32];
    float beta[k_chunk16];
    float exp_cg[k_chunk16];
    float exp_dec[k_chunk16];
    float k_post[k_chunk16];
    float q_post[k_chunk16];
    float chunk_decay;
    float pad[3];
};

static_assert((sizeof(ChunkWy16) & 15u) == 0u);

struct alignas(16) PrepWy16Smem {
    uint16_t k_f16[k_chunk16 * k_head_dim];
    uint16_t q_f16[k_chunk16 * k_head_dim];
    float raw_kk[k_chunk16][k_chunk16 + 1];
    float raw_qk[k_chunk16][k_chunk16 + 1];
    float t_mat[2][k_chunk16][k_chunk16 + 1];
    float p_mat[2][k_chunk16][k_chunk16 + 1];
    float k_post[k_chunk16];
    float q_post[k_chunk16];
};

static_assert(sizeof(PrepWy16Smem) <= 32 * 1024);

struct alignas(16) ScanWy16Smem {
    uint16_t k[2][k_chunk16 * k_head_dim];
    uint16_t q[2][k_chunk16 * k_head_dim];
    __nv_bfloat16 v[2][k_chunk16][k_scan16_v_tile];
    uint4 t_frag[2][2][32];
    uint4 p_frag[2][2][32];
    float beta[2][k_chunk16];
    float exp_cg[2][k_chunk16];
    float exp_dec[2][k_chunk16];
    float k_post[2][k_chunk16];
    float q_post[2][k_chunk16];
    float chunk_decay[2];
};

// Keeps 4 CTAs/SM resident within the 100 KB SMEM budget on sm_86/sm_89/sm_120.
static_assert(sizeof(ScanWy16Smem) * 4 <= 100 * 1024);

struct alignas(16) PrefillSmem {
    uint16_t k_hi[k_chunk][k_kp];
    uint16_t k_lo[k_chunk][k_kp];
    float v[k_chunk][k_v_tile + 1];
    union {
        struct {
            float a_mat[k_chunk][k_chunk + 1];
            float p_mat[k_chunk][k_chunk + 1];
        } gram;
        struct {
            uint16_t hi[k_v_tile][k_pp];
            uint16_t lo[k_v_tile][k_pp];
        } dd;
    } g;
    float cg[k_chunk];
    float beta[k_chunk];
    float exp_cg[k_chunk];
    float exp_dec[k_chunk];
    float inv_st;
    float inv_sp;
    float inv_sdd[2];
    union {
        struct {
            uint16_t hi[k_chunk][k_kp];
            uint16_t lo[k_chunk][k_kp];
        } q;
        struct {
            float x_red[k_v_tile][k_chunk];
            float qs_red[k_v_tile][k_chunk];
            uint16_t t_hi[k_chunk][k_pp];
            uint16_t t_lo[k_chunk][k_pp];
            uint16_t p_hi[k_chunk][k_pp];
            uint16_t p_lo[k_chunk][k_pp];
        } p2;
    } u;
};

static_assert(sizeof(PrefillSmem) <= 48 * 1024);

__device__ __forceinline__ uint32_t f32_to_tf32_bits(float x) {
    uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ int float_exp_clamped(float x) {
    if (!(x > 0.0f)) return 0;
    const int e = static_cast<int>((__float_as_uint(x) >> 23) & 0xFFu) - 127;
    return max(-110, min(106, e));
}

__device__ __forceinline__ void mma_m16n8k8_tf32(float (&d)[4], uint32_t a0, uint32_t a1,
                                                 uint32_t a2, uint32_t a3, uint32_t b0,
                                                 uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int fp16_scale_exp(float amax) {
    if (!(amax > 1e-30f)) return 0;
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    return max(-110, min(110, 14 - e));
}

__device__ __forceinline__ float pow2_f32(int e) {
    return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

__device__ __forceinline__ void split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    const float2 r = __half22float2(h);
    const __half2 l = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

// 3-pass split FP16 (lo*hi + hi*lo + hi*hi) gives 22-bit mantissa precision on FP16 Tensor Cores.
__device__ __forceinline__ void mma3_f16(float (&c)[4], const uint32_t (&ah)[4],
                                         const uint32_t (&al)[4], uint32_t bh0, uint32_t bh1,
                                         uint32_t bl0, uint32_t bl1) {
    mma_m16n8k16_f16(c, al, bh0, bh1);
    mma_m16n8k16_f16(c, ah, bl0, bl1);
    mma_m16n8k16_f16(c, ah, bh0, bh1);
}

template <class StateT>
__device__ __forceinline__ float2 load_state_pair(const StateT* p) {
    if constexpr (std::is_same_v<StateT, __half>) {
        return __half22float2(*reinterpret_cast<const __half2*>(p));
    } else {
        return *reinterpret_cast<const float2*>(p);
    }
}

template <class StateT>
__device__ __forceinline__ void store_state_pair(StateT* p, float x, float y) {
    if constexpr (std::is_same_v<StateT, __half>) {
        *reinterpret_cast<__half2*>(p) = __floats2half2_rn(x, y);
    } else {
        *reinterpret_cast<float2*>(p) = make_float2(x, y);
    }
}

__device__ __forceinline__ uint4 pack_f32x8_to_f16x8(const float (&v)[8], float sc) {
    const __half2 h0 = __floats2half2_rn(v[0] * sc, v[1] * sc);
    const __half2 h1 = __floats2half2_rn(v[2] * sc, v[3] * sc);
    const __half2 h2 = __floats2half2_rn(v[4] * sc, v[5] * sc);
    const __half2 h3 = __floats2half2_rn(v[6] * sc, v[7] * sc);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2),
                      *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ void pack_reg16x8_tf32_b(const float (&y)[4], int gid, int tig,
                                                    uint32_t& b0_k0, uint32_t& b1_k0,
                                                    uint32_t& b0_k1, uint32_t& b1_k1) {
    const int s0 = (tig << 2) | (gid >> 1);
    const int s1 = ((tig + 4) << 2) | (gid >> 1);
    const bool odd = (gid & 1) != 0;
    const float y0e = __shfl_sync(0xFFFFFFFFu, y[0], s0);
    const float y0o = __shfl_sync(0xFFFFFFFFu, y[1], s0);
    const float y1e = __shfl_sync(0xFFFFFFFFu, y[0], s1);
    const float y1o = __shfl_sync(0xFFFFFFFFu, y[1], s1);
    const float y2e = __shfl_sync(0xFFFFFFFFu, y[2], s0);
    const float y2o = __shfl_sync(0xFFFFFFFFu, y[3], s0);
    const float y3e = __shfl_sync(0xFFFFFFFFu, y[2], s1);
    const float y3o = __shfl_sync(0xFFFFFFFFu, y[3], s1);
    b0_k0 = f32_to_tf32_bits(odd ? y0o : y0e);
    b1_k0 = f32_to_tf32_bits(odd ? y1o : y1e);
    b0_k1 = f32_to_tf32_bits(odd ? y2o : y2e);
    b1_k1 = f32_to_tf32_bits(odd ? y3o : y3e);
}

__device__ __forceinline__ void load_bf16x8_f32(const __nv_bfloat16* p, float (&v)[8]) {
    const uint2 u0 = *reinterpret_cast<const uint2*>(p);
    const uint2 u1 = *reinterpret_cast<const uint2*>(p + 4);
    v[0] = bf16_lo_to_f32(u0.x);
    v[1] = bf16_hi_to_f32(u0.x);
    v[2] = bf16_lo_to_f32(u0.y);
    v[3] = bf16_hi_to_f32(u0.y);
    v[4] = bf16_lo_to_f32(u1.x);
    v[5] = bf16_hi_to_f32(u1.x);
    v[6] = bf16_lo_to_f32(u1.y);
    v[7] = bf16_hi_to_f32(u1.y);
}

__device__ __forceinline__ void load_norm_bf16_to_f16(
    uint16_t* smem_buf, uint16_t* g_dst, float* post_dst, const __nv_bfloat16* __restrict__ src,
    int stride, int hk, int chunk_start, int valid, float eps, float extra_scale, int hw, int hl) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int r = hw + rep * 8;
        uint4 out4 = zero4;
        float post = 0.0f;
        if (r < valid) {
            const __nv_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                       static_cast<std::size_t>(hk) * k_head_dim + hl * 8;
            float v[8];
            load_bf16x8_f32(row, v);
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
            const float inv = rsqrtf(half_warp_reduce_sum(ss) + eps);
            const int e_pow = float_exp_clamped(inv) + 4;
            out4 = pack_f32x8_to_f16x8(v, pow2_f32(e_pow));
            post = inv * extra_scale * pow2_f32(-e_pow);
        }
        if (hl == 0) post_dst[r] = post;
        *reinterpret_cast<uint4*>(smem_buf + swizzle_chunk<16>(r, hl)) = out4;
        *reinterpret_cast<uint4*>(g_dst + r * k_head_dim + hl * 8) = out4;
    }
}

template <bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 4)
prefill_prep_wy16_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                         int q_stride, int k_stride, const float* __restrict__ g,
                         const float* __restrict__ beta, ChunkWy16* __restrict__ wy_buf,
                         uint16_t* __restrict__ k_f16_buf, uint16_t* __restrict__ q_f16_buf,
                         int k_heads, int v_heads, int v_per_k, int tokens, int num_chunks,
                         float eps) {
    const int hk = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    const int chunk_start = c * k_chunk16;
    const int rem = tokens - chunk_start;
    const int valid = rem < k_chunk16 ? rem : k_chunk16;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ PrepWy16Smem smem;

    const std::size_t kq_off =
        (static_cast<std::size_t>(hk) * num_chunks + c) * (k_chunk16 * k_head_dim);
    uint16_t* const g_k_dst = k_f16_buf + kq_off;
    uint16_t* const g_q_dst = q_f16_buf + kq_off;

    load_norm_bf16_to_f16(smem.k_f16, g_k_dst, smem.k_post, k, k_stride, hk, chunk_start, valid,
                          eps, 1.0f, hw, hl);
    load_norm_bf16_to_f16(smem.q_f16, g_q_dst, smem.q_post, q, q_stride, hk, chunk_start, valid,
                          eps, inv_sqrt_d, hw, hl);
    __syncthreads();

    if (wid < 2) {
        const int a_row_ld = lane & 15;
        const int a_c2 = lane >> 4;
        const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
        const int b_c_ld = (lane >> 3) & 1;
        const uint16_t* const a_src = (wid == 0) ? smem.k_f16 : smem.q_f16;
        const float* const a_post = (wid == 0) ? smem.k_post : smem.q_post;
        float c0[4] = {};
        float c1[4] = {};
#pragma unroll
        for (int kk = 0; kk < k_head_dim / 16; ++kk) {
            uint32_t a[4], b[4];
            ldmatrix_x4(a, a_src + swizzle_chunk<16>(a_row_ld, 2 * kk + a_c2));
            ldmatrix_x4(b, smem.k_f16 + swizzle_chunk<16>(b_row_ld, 2 * kk + b_c_ld));
            mma_m16n8k16_f16(c0, a, b[0], b[1]);
            mma_m16n8k16_f16(c1, a, b[2], b[3]);
        }
        const float* cs[2] = {c0, c1};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                const int t = gid + 8 * (q_i >> 1);
                const int i = 8 * nt + 2 * tig + (q_i & 1);
                const float sc = a_post[t] * smem.k_post[i];
                if (wid == 0) {
                    if (i < t) smem.raw_kk[t][i] = cs[nt][q_i] * sc;
                } else if (i <= t) {
                    smem.raw_qk[t][i] = cs[nt][q_i] * sc;
                }
            }
        }
    }
    __syncthreads();

    const int hp = wid >> 1;
    const int is_p = wid & 1;
    for (int pk = 0; pk < v_per_k; pk += 2) {
        if (pk + hp >= v_per_k) break;
        const int h = k_tiled_heads ? ((pk + hp) * k_heads + hk) : (hk * v_per_k + pk + hp);
        float g_val = 0.0f;
        float b_val = 0.0f;
        if (lane < valid) {
            const std::size_t gh = static_cast<std::size_t>(chunk_start + lane) * v_heads + h;
            g_val = g[gh];
            b_val = beta[gh];
        }
        float cg = g_val;
#pragma unroll
        for (int off = 1; off < k_chunk16; off <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
            if (lane >= off && lane < k_chunk16) cg += prev;
        }
        const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
        ChunkWy16& dst = wy_buf[static_cast<std::size_t>(h) * num_chunks + c];

        if (is_p == 0) {
            if (lane < k_chunk16) {
                dst.beta[lane] = b_val;
                dst.exp_cg[lane] = expf(cg);
                dst.exp_dec[lane] = lane < valid ? expf(g_end - cg) : 0.0f;
                dst.k_post[lane] = smem.k_post[lane];
                dst.q_post[lane] = smem.q_post[lane];
            }
            if (lane == 0) dst.chunk_decay = expf(g_end);

            float tv[k_chunk16];
            tv[0] = (lane == 0) ? 1.0f : 0.0f;
#pragma unroll
            for (int t = 1; t < k_chunk16; ++t) {
                const float cg_t = __shfl_sync(0xFFFFFFFFu, cg, t);
                const float b_t = __shfl_sync(0xFFFFFFFFu, b_val, t);
                const float a_lane =
                    (lane < t) ? (b_t * expf(cg_t - cg) * smem.raw_kk[t][lane]) : 0.0f;
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < t; ++j) {
                    acc = fmaf(-__shfl_sync(0xFFFFFFFFu, a_lane, j), tv[j], acc);
                }
                tv[t] = (lane < t) ? acc : ((lane == t) ? 1.0f : 0.0f);
            }
            if (lane < k_chunk16) {
#pragma unroll
                for (int t = 0; t < k_chunk16; ++t) smem.t_mat[hp][t][lane] = tv[t];
            }
            __syncwarp();
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int k0 = kk * 8 + tig;
                dst.t_frag[kk][lane] = make_uint4(
                    f32_to_tf32_bits(smem.t_mat[hp][gid][k0]),
                    f32_to_tf32_bits(smem.t_mat[hp][gid + 8][k0]),
                    f32_to_tf32_bits(smem.t_mat[hp][gid][k0 + 4]),
                    f32_to_tf32_bits(smem.t_mat[hp][gid + 8][k0 + 4]));
            }
        } else {
#pragma unroll
            for (int t = 0; t < k_chunk16; ++t) {
                const float cg_t = __shfl_sync(0xFFFFFFFFu, cg, t);
                if (lane < k_chunk16) {
                    smem.p_mat[hp][t][lane] =
                        (lane <= t) ? (expf(cg_t - cg) * smem.raw_qk[t][lane]) : 0.0f;
                }
            }
            __syncwarp();
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int k0 = kk * 8 + tig;
                dst.p_frag[kk][lane] = make_uint4(
                    f32_to_tf32_bits(smem.p_mat[hp][gid][k0]),
                    f32_to_tf32_bits(smem.p_mat[hp][gid + 8][k0]),
                    f32_to_tf32_bits(smem.p_mat[hp][gid][k0 + 4]),
                    f32_to_tf32_bits(smem.p_mat[hp][gid + 8][k0 + 4]));
            }
        }
    }
}

template <class StateT, class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_scan16_threads, 4)
prefill_scan_wy16_kernel(const uint16_t* __restrict__ k_f16_buf,
                         const uint16_t* __restrict__ q_f16_buf,
                         const __nv_bfloat16* __restrict__ v, int v_stride,
                         const ChunkWy16* __restrict__ wy_buf, const StateT* state_in,
                         StateT* state_out, OutT* __restrict__ out, int k_heads, int v_heads,
                         int v_per_k, int tokens, int num_chunks) {
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_scan16_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int v0 = wv * 8;

    const std::size_t state_head_off = static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    float s[8][4];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        if (state_in) {
            const int kb = 16 * mt + gid;
            const std::size_t r0 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + 2 * tig) * k_head_dim + kb;
            const std::size_t r1 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + 2 * tig + 1) * k_head_dim + kb;
            if constexpr (std::is_same_v<StateT, __half>) {
                s[mt][0] = __half2float(state_in[r0]);
                s[mt][1] = __half2float(state_in[r1]);
                s[mt][2] = __half2float(state_in[r0 + 8]);
                s[mt][3] = __half2float(state_in[r1 + 8]);
            } else {
                s[mt][0] = state_in[r0];
                s[mt][1] = state_in[r1];
                s[mt][2] = state_in[r0 + 8];
                s[mt][3] = state_in[r1 + 8];
            }
        } else {
            s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.0f;
        }
    }

    __shared__ ScanWy16Smem smem;

    const int a_row_ld = lane & 15;
    const int a_c2 = lane >> 4;
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_c_ld = (lane >> 3) & 1;
    const bool v_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(v) & 15u) == 0u) && ((v_stride & 7) == 0);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_chunk = [&](int ci, int st) {
        const int cs = ci * k_chunk16;
        const int rem_c = tokens - cs;
        const int val_c = rem_c < k_chunk16 ? rem_c : k_chunk16;
        const ChunkWy16& wy = wy_buf[static_cast<std::size_t>(h) * num_chunks + ci];
        const std::size_t kq_off =
            (static_cast<std::size_t>(hk) * num_chunks + ci) * (k_chunk16 * k_head_dim);
        const uint16_t* const k_src = k_f16_buf + kq_off;
        const uint16_t* const q_src = q_f16_buf + kq_off;

#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * k_scan16_threads;
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int dst = swizzle_chunk<16>(r, c8);
            cp_async_ca16(&smem.k[st][dst], k_src + r * k_head_dim + c8 * 8);
            cp_async_ca16(&smem.q[st][dst], q_src + r * k_head_dim + c8 * 8);
        }
        cp_async_ca16(&smem.t_frag[st][wv][lane], &wy.t_frag[wv][lane]);
        cp_async_ca16(&smem.p_frag[st][wv][lane], &wy.p_frag[wv][lane]);
        if (tid < 32) {
            const int vr = tid >> 1;
            const int vc8 = (tid & 1) * 8;
            if (v_aligned16) {
                const int vr_safe = vr < val_c ? vr : 0;
                cp_async16(&smem.v[st][vr][vc8],
                           v + static_cast<std::size_t>(cs + vr_safe) * v_stride +
                               static_cast<std::size_t>(h) * k_head_dim + j0 + vc8,
                           vr < val_c ? 16 : 0);
            } else if (vr < val_c) {
                const __nv_bfloat16* vrow = v + static_cast<std::size_t>(cs + vr) * v_stride +
                                            static_cast<std::size_t>(h) * k_head_dim + j0 + vc8;
#pragma unroll
                for (int i = 0; i < 8; ++i) smem.v[st][vr][vc8 + i] = vrow[i];
            } else {
                *reinterpret_cast<uint4*>(&smem.v[st][vr][vc8]) = zero4;
            }
        }
        if (tid < 16) {
            cp_async4(&smem.beta[st][tid], &wy.beta[tid]);
            cp_async4(&smem.exp_cg[st][tid], &wy.exp_cg[tid]);
            cp_async4(&smem.exp_dec[st][tid], &wy.exp_dec[tid]);
            cp_async4(&smem.k_post[st][tid], &wy.k_post[tid]);
            cp_async4(&smem.q_post[st][tid], &wy.q_post[tid]);
        }
        if (tid == 16) cp_async4(&smem.chunk_decay[st], &wy.chunk_decay);
        cp_async_commit();
    };

    prefetch_chunk(0, 0);

    for (int c = 0; c < num_chunks; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        const int chunk_start = c * k_chunk16;
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk16 ? rem : k_chunk16;

        cp_async_wait<0>();
        __syncthreads();
        if (c + 1 < num_chunks) prefetch_chunk(c + 1, nxt);

        float ms = 0.0f;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            ms = fmaxf(ms, fmaxf(fmaxf(fabsf(s[mt][0]), fabsf(s[mt][1])),
                                 fmaxf(fabsf(s[mt][2]), fabsf(s[mt][3]))));
        }
        const int es = fp16_scale_exp(warp_reduce_max(ms));
        const float s_a = pow2_f32(es);
        const float inv_sa = pow2_f32(-es);

        float xt[4] = {};
        float qs[4] = {};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t sh0, sl0, sh1, sl1;
            split_f16x2(s[kk][0] * s_a, s[kk][1] * s_a, sh0, sl0);
            split_f16x2(s[kk][2] * s_a, s[kk][3] * s_a, sh1, sl1);
            const uint32_t sbh0 = movmatrix_x1(sh0);
            const uint32_t sbh1 = movmatrix_x1(sh1);
            const uint32_t sbl0 = movmatrix_x1(sl0);
            const uint32_t sbl1 = movmatrix_x1(sl1);
            uint32_t ak[4], aq[4];
            const int off = swizzle_chunk<16>(a_row_ld, 2 * kk + a_c2);
            ldmatrix_x4(ak, &smem.k[cur][off]);
            ldmatrix_x4(aq, &smem.q[cur][off]);
            mma_m16n8k16_f16(xt, ak, sbl0, sbl1);
            mma_m16n8k16_f16(xt, ak, sbh0, sbh1);
            mma_m16n8k16_f16(qs, aq, sbl0, sbl1);
            mma_m16n8k16_f16(qs, aq, sbh0, sbh1);
        }

        const float kp0 = smem.k_post[cur][gid];
        const float kp1 = smem.k_post[cur][gid + 8];
        const float qp0 = smem.q_post[cur][gid];
        const float qp1 = smem.q_post[cur][gid + 8];
        const float b0 = smem.beta[cur][gid];
        const float b1 = smem.beta[cur][gid + 8];
        const float e0 = smem.exp_cg[cur][gid];
        const float e1 = smem.exp_cg[cur][gid + 8];
        const int vc = 2 * tig;
        const float yt[4] = {
            b0 * fmaf(-e0 * inv_sa * kp0, xt[0], __bfloat162float(smem.v[cur][gid][v0 + vc])),
            b0 * fmaf(-e0 * inv_sa * kp0, xt[1], __bfloat162float(smem.v[cur][gid][v0 + vc + 1])),
            b1 * fmaf(-e1 * inv_sa * kp1, xt[2], __bfloat162float(smem.v[cur][gid + 8][v0 + vc])),
            b1 * fmaf(-e1 * inv_sa * kp1, xt[3],
                      __bfloat162float(smem.v[cur][gid + 8][v0 + vc + 1])),
        };

        uint32_t yb0, yb1, yb2, yb3;
        pack_reg16x8_tf32_b(yt, gid, tig, yb0, yb1, yb2, yb3);
        const uint4 ta0 = smem.t_frag[cur][0][lane];
        const uint4 ta1 = smem.t_frag[cur][1][lane];
        float dt[4] = {};
        mma_m16n8k8_tf32(dt, ta0.x, ta0.y, ta0.z, ta0.w, yb0, yb1);
        mma_m16n8k8_tf32(dt, ta1.x, ta1.y, ta1.z, ta1.w, yb2, yb3);

        uint32_t db0, db1, db2, db3;
        pack_reg16x8_tf32_b(dt, gid, tig, db0, db1, db2, db3);
        const uint4 pa0 = smem.p_frag[cur][0][lane];
        const uint4 pa1 = smem.p_frag[cur][1][lane];
        float intra[4] = {};
        mma_m16n8k8_tf32(intra, pa0.x, pa0.y, pa0.z, pa0.w, db0, db1);
        mma_m16n8k8_tf32(intra, pa1.x, pa1.y, pa1.z, pa1.w, db2, db3);

        if (gid < valid) {
            const std::size_t base0 =
                (static_cast<std::size_t>(chunk_start + gid) * v_heads + h) * k_head_dim + j0 + v0 +
                vc;
            detail::store_out_pair<OutT>(out + base0, fmaf(e0 * inv_sa * qp0, qs[0], intra[0]),
                                         fmaf(e0 * inv_sa * qp0, qs[1], intra[1]));
        }
        if (gid + 8 < valid) {
            const std::size_t base1 =
                (static_cast<std::size_t>(chunk_start + gid + 8) * v_heads + h) * k_head_dim + j0 +
                v0 + vc;
            detail::store_out_pair<OutT>(out + base1, fmaf(e1 * inv_sa * qp1, qs[2], intra[2]),
                                         fmaf(e1 * inv_sa * qp1, qs[3], intra[3]));
        }

        const float dec0 = smem.exp_dec[cur][gid] * kp0;
        const float dec1 = smem.exp_dec[cur][gid + 8] * kp1;
        const float dd[4] = {dt[0] * dec0, dt[1] * dec0, dt[2] * dec1, dt[3] * dec1};
        const float mdd =
            fmaxf(fmaxf(fabsf(dd[0]), fabsf(dd[1])), fmaxf(fabsf(dd[2]), fabsf(dd[3])));
        const int edd = fp16_scale_exp(warp_reduce_max(mdd));
        const float s_dd = pow2_f32(edd);
        const float s_upd = pow2_f32(-edd);
        uint32_t dh0, dl0, dh1, dl1;
        split_f16x2(dd[0] * s_dd, dd[1] * s_dd, dh0, dl0);
        split_f16x2(dd[2] * s_dd, dd[3] * s_dd, dh1, dl1);
        const uint32_t ddbh0 = movmatrix_x1(dh0);
        const uint32_t ddbh1 = movmatrix_x1(dh1);
        const uint32_t ddbl0 = movmatrix_x1(dl0);
        const uint32_t ddbl1 = movmatrix_x1(dl1);
        const float ch_dec = smem.chunk_decay[cur];

#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            float u[4] = {};
            uint32_t ak[4];
            ldmatrix_x4_trans(ak, &smem.k[cur][swizzle_chunk<16>(b_row_ld, 2 * mt + b_c_ld)]);
            mma_m16n8k16_f16(u, ak, ddbl0, ddbl1);
            mma_m16n8k16_f16(u, ak, ddbh0, ddbh1);
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                s[mt][q_i] = fmaf(u[q_i], s_upd, s[mt][q_i] * ch_dec);
            }
        }
    }

    if (!state_out) return;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int kb = 16 * mt + gid;
        const std::size_t r0 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + 2 * tig) * k_head_dim + kb;
        const std::size_t r1 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + 2 * tig + 1) * k_head_dim + kb;
        if constexpr (std::is_same_v<StateT, __half>) {
            state_out[r0] = __float2half_rn(s[mt][0]);
            state_out[r1] = __float2half_rn(s[mt][1]);
            state_out[r0 + 8] = __float2half_rn(s[mt][2]);
            state_out[r1 + 8] = __float2half_rn(s[mt][3]);
        } else {
            state_out[r0] = s[mt][0];
            state_out[r1] = s[mt][1];
            state_out[r0 + 8] = s[mt][2];
            state_out[r1 + 8] = s[mt][3];
        }
    }
}

__device__ __forceinline__ void split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    split_f16x2(v.x * scale, v.y * scale, h0, l0);
    split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

__device__ __forceinline__ void load_norm_split_chunk(uint16_t (&dst_hi)[k_chunk][k_kp],
                                                      uint16_t (&dst_lo)[k_chunk][k_kp],
                                                      const __nv_bfloat16* __restrict__ src,
                                                      int stride, int hk, int chunk_start,
                                                      int valid, float eps, float extra_scale,
                                                      int hw, int hl) {
    const uint2 zero2 = make_uint2(0u, 0u);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int r = hw + rep * 8;
        if (r < valid) {
            const __nv_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                       static_cast<std::size_t>(hk) * k_head_dim;
            const float4 v0 = load_bf16x4(row + hl * 4);
            const float4 v1 = load_bf16x4(row + 64 + hl * 4);
            const float ss = half_warp_reduce_sum(dot4(v0, v0) + dot4(v1, v1));
            const float inv = rsqrtf(ss + eps) * extra_scale;
            split_store4(&dst_hi[r][hl * 4], &dst_lo[r][hl * 4], v0, inv);
            split_store4(&dst_hi[r][64 + hl * 4], &dst_lo[r][64 + hl * 4], v1, inv);
        } else {
            *reinterpret_cast<uint2*>(&dst_hi[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_hi[r][64 + hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][64 + hl * 4]) = zero2;
        }
    }
}

__device__ __forceinline__ void prod_reg16x32_tril(const float (&a)[4][4], float s_a,
                                                   const uint16_t* bh_m, const uint16_t* bl_m,
                                                   int lane, float (&c)[4][4]) {
    const int b_row = 8 * (lane >> 4) + (lane & 7);
    const int b_c4 = (lane >> 3) & 1;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4], al[4];
        split_f16x2(a[2 * kk][0] * s_a, a[2 * kk][1] * s_a, ah[0], al[0]);
        split_f16x2(a[2 * kk][2] * s_a, a[2 * kk][3] * s_a, ah[1], al[1]);
        split_f16x2(a[2 * kk + 1][0] * s_a, a[2 * kk + 1][1] * s_a, ah[2], al[2]);
        split_f16x2(a[2 * kk + 1][2] * s_a, a[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
        for (int np = kk; np < 2; ++np) {
            uint32_t bh[4], bl[4];
            const int off = (16 * np + b_row) * k_pp + 16 * kk + 8 * b_c4;
            ldmatrix_x4(bh, bh_m + off);
            ldmatrix_x4(bl, bl_m + off);
            mma3_f16(c[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(c[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

template <class StateT>
__device__ __forceinline__ void load_state_tile(const StateT* state_in,
                                                std::size_t state_head_off, int j0, int v0, int k0,
                                                int gid, int tig, float (&s)[8][4]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (state_in) {
            const int c_col = k0 + 8 * j + 2 * tig;
            const std::size_t r0 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + c_col;
            const std::size_t r1 =
                state_head_off + static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + c_col;
            const float2 f0 = load_state_pair<StateT>(state_in + r0);
            const float2 f1 = load_state_pair<StateT>(state_in + r1);
            s[j][0] = f0.x;
            s[j][1] = f0.y;
            s[j][2] = f1.x;
            s[j][3] = f1.y;
        } else {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
        }
    }
}

template <class StateT>
__device__ __forceinline__ void store_state_tile(StateT* state_out, std::size_t state_head_off,
                                                 int j0, int v0, int k0, int gid, int tig,
                                                 const float (&s)[8][4]) {
    if (!state_out) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c_col = k0 + 8 * j + 2 * tig;
        const std::size_t r0 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + c_col;
        const std::size_t r1 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + c_col;
        store_state_pair<StateT>(state_out + r0, s[j][0], s[j][1]);
        store_state_pair<StateT>(state_out + r1, s[j][2], s[j][3]);
    }
}

template <int Stride>
__device__ __forceinline__ float split_store_col32(const float (&v)[k_chunk],
                                                   const float (&m4)[4],
                                                   uint16_t (&hi_dst)[k_chunk][Stride],
                                                   uint16_t (&lo_dst)[k_chunk][Stride], int lane) {
    const int e =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]))));
    const float sc = pow2_f32(e);
#pragma unroll
    for (int t = 0; t < k_chunk; ++t) {
        const float x = v[t] * sc;
        const __half hi = __float2half_rn(x);
        hi_dst[t][lane] = __half_as_ushort(hi);
        lo_dst[t][lane] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    return pow2_f32(-e);
}

__device__ __forceinline__ void mma_state_kq(
    const float (&s)[8][4], const uint16_t (&k_hi)[k_chunk][k_kp],
    const uint16_t (&k_lo)[k_chunk][k_kp], const uint16_t (&q_hi)[k_chunk][k_kp],
    const uint16_t (&q_lo)[k_chunk][k_kp], int k0, int b_row_ld, int b_col_ld,
    float (&xt)[4][4], float (&qs)[4][4]) {
    float ms[4] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) ms[q_i] = fmaxf(ms[q_i], fabsf(s[j][q_i]));
    }
    const int es =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(ms[0], ms[1]), fmaxf(ms[2], ms[3]))));
    const float s_a = pow2_f32(es);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t ah[4], al[4];
        split_f16x2(s[2 * kk][0] * s_a, s[2 * kk][1] * s_a, ah[0], al[0]);
        split_f16x2(s[2 * kk][2] * s_a, s[2 * kk][3] * s_a, ah[1], al[1]);
        split_f16x2(s[2 * kk + 1][0] * s_a, s[2 * kk + 1][1] * s_a, ah[2], al[2]);
        split_f16x2(s[2 * kk + 1][2] * s_a, s[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint32_t bh[4], bl[4];
            ldmatrix_x4(bh, &k_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            ldmatrix_x4(bl, &k_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            mma3_f16(xt[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(xt[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            ldmatrix_x4(bh, &q_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            ldmatrix_x4(bl, &q_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
            mma3_f16(qs[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(qs[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
    const float descale_x = pow2_f32(-(k_k_exp + es));
    const float descale_q = pow2_f32(-(k_q_exp + es));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            xt[nt][q_i] *= descale_x;
            qs[nt][q_i] *= descale_q;
        }
    }
}

template <class OutT>
__device__ __forceinline__ void emit_chunk_outputs(
    int valid, int chunk_start, int h, int v_heads, int j0, int v0, int gid, int tig, int lane,
    const float (&yt)[4][4], const float (&my)[4], const float (&qs)[4][4],
    const float (&exp_cg)[k_chunk], const float (&exp_dec)[k_chunk], const uint16_t* t_hi,
    const uint16_t* t_lo, const uint16_t* p_hi, const uint16_t* p_lo, float inv_st, float inv_sp,
    OutT* __restrict__ out, uint16_t* dd_hi, uint16_t* dd_lo, float& inv_sdd) {
    const int ey =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(my[0], my[1]), fmaxf(my[2], my[3]))));
    float dt[4][4] = {};
    prod_reg16x32_tril(yt, pow2_f32(ey), t_hi, t_lo, lane, dt);
    const float s_yt = pow2_f32(-ey) * inv_st;
    float md[4] = {};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            dt[nt][q_i] *= s_yt;
            md[q_i] = fmaxf(md[q_i], fabsf(dt[nt][q_i]));
        }
    }

    const int ed =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(md[0], md[1]), fmaxf(md[2], md[3]))));
    float intra[4][4] = {};
    prod_reg16x32_tril(dt, pow2_f32(ed), p_hi, p_lo, lane, intra);
    const float s_dp = pow2_f32(-ed) * inv_sp;

    float dd[4][4];
    float mdd[4] = {};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = 8 * nt + 2 * tig;
        const int t1 = t0 + 1;
        const float e0 = exp_cg[t0];
        const float e1 = exp_cg[t1];
        if (t0 < valid) {
            const std::size_t base0 =
                (static_cast<std::size_t>(chunk_start + t0) * v_heads + h) * k_head_dim + j0 + v0 +
                gid;
            detail::store_out<OutT>(out + base0, fmaf(intra[nt][0], s_dp, e0 * qs[nt][0]));
            detail::store_out<OutT>(out + base0 + 8, fmaf(intra[nt][2], s_dp, e0 * qs[nt][2]));
        }
        if (t1 < valid) {
            const std::size_t base1 =
                (static_cast<std::size_t>(chunk_start + t1) * v_heads + h) * k_head_dim + j0 + v0 +
                gid;
            detail::store_out<OutT>(out + base1, fmaf(intra[nt][1], s_dp, e1 * qs[nt][1]));
            detail::store_out<OutT>(out + base1 + 8, fmaf(intra[nt][3], s_dp, e1 * qs[nt][3]));
        }
        const float d0 = exp_dec[t0];
        const float d1 = exp_dec[t1];
        dd[nt][0] = dt[nt][0] * d0;
        dd[nt][1] = dt[nt][1] * d1;
        dd[nt][2] = dt[nt][2] * d0;
        dd[nt][3] = dt[nt][3] * d1;
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) mdd[q_i] = fmaxf(mdd[q_i], fabsf(dd[nt][q_i]));
    }

    const int edd =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(mdd[0], mdd[1]), fmaxf(mdd[2], mdd[3]))));
    const float s_dd = pow2_f32(edd);
    if (lane == 0) inv_sdd = pow2_f32(-edd);
    __syncwarp();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        uint32_t ph0, pl0, ph1, pl1;
        split_f16x2(dd[nt][0] * s_dd, dd[nt][1] * s_dd, ph0, pl0);
        split_f16x2(dd[nt][2] * s_dd, dd[nt][3] * s_dd, ph1, pl1);
        const int d0 = (v0 + gid) * k_pp + 8 * nt + 2 * tig;
        const int d1 = (v0 + gid + 8) * k_pp + 8 * nt + 2 * tig;
        *reinterpret_cast<uint32_t*>(dd_hi + d0) = ph0;
        *reinterpret_cast<uint32_t*>(dd_lo + d0) = pl0;
        *reinterpret_cast<uint32_t*>(dd_hi + d1) = ph1;
        *reinterpret_cast<uint32_t*>(dd_lo + d1) = pl1;
    }
}

__device__ __forceinline__ void update_state_tile(
    const uint16_t (&dd_hi)[k_v_tile][k_pp], const uint16_t (&dd_lo)[k_v_tile][k_pp],
    const uint16_t (&k_hi)[k_chunk][k_kp], const uint16_t (&k_lo)[k_chunk][k_kp], int v0, int k0,
    int a_row_ld, int a_col_ld, float inv_sdd, float chunk_decay, float (&s)[8][4]) {
    float upd[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        uint32_t ah[4], al[4];
        ldmatrix_x4(ah, &dd_hi[v0 + a_row_ld][16 * kk + a_col_ld]);
        ldmatrix_x4(al, &dd_lo[v0 + a_row_ld][16 * kk + a_col_ld]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            uint32_t bh[4], bl[4];
            ldmatrix_x4_trans(bh, &k_hi[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
            ldmatrix_x4_trans(bl, &k_lo[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
            mma3_f16(upd[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
            mma3_f16(upd[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
    const float s_upd = inv_sdd * pow2_f32(-k_k_exp);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            s[j][q_i] = fmaf(upd[j][q_i], s_upd, s[j][q_i] * chunk_decay);
        }
    }
}

template <class StateT, class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_chunk32_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride,
                       int v_stride, const float* __restrict__ g, const float* __restrict__ beta,
                       const StateT* state_in, StateT* state_out, OutT* __restrict__ out,
                       int k_heads, int v_heads, int v_per_k, int tokens, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int w_v = wid >> 1;
    const int w_k = wid & 1;
    const int v0 = w_v * 16;
    const int k0 = w_k * 64;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const std::size_t state_head_off = static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    float s[8][4];
    load_state_tile(state_in, state_head_off, j0, v0, k0, gid, tig, s);

    __shared__ PrefillSmem smem;

    const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col_ld = 8 * (lane >> 4);
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_col_ld = 8 * ((lane >> 3) & 1);

    for (int chunk_start = 0; chunk_start < tokens; chunk_start += k_chunk) {
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk ? rem : k_chunk;

        if (tid < k_chunk) {
            const std::size_t gh = static_cast<std::size_t>(chunk_start + tid) * v_heads + h;
            const float g_val = tid < valid ? g[gh] : 0.0f;
            const float b_val = tid < valid ? beta[gh] : 0.0f;
            float cg = g_val;
#pragma unroll
            for (int off = 1; off < k_chunk; off <<= 1) {
                const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
                if (lane >= off) cg += prev;
            }
            const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
            smem.cg[tid] = cg;
            smem.beta[tid] = b_val;
            smem.exp_cg[tid] = expf(cg);
            smem.exp_dec[tid] = tid < valid ? expf(g_end - cg) : 0.0f;
        }

        load_norm_split_chunk(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid, eps,
                              pow2_f32(k_k_exp), hw, hl);
        load_norm_split_chunk(smem.u.q.hi, smem.u.q.lo, q, q_stride, hk, chunk_start, valid, eps,
                              inv_sqrt_d * pow2_f32(k_q_exp), hw, hl);

#pragma unroll
        for (int rep = 0; rep < 8; ++rep) {
            const int idx = tid + rep * k_threads;
            const int vr = idx >> 5;
            const int vc = idx & 31;
            smem.v[vr][vc] =
                vr < valid
                    ? __bfloat162float(v[static_cast<std::size_t>(chunk_start + vr) * v_stride +
                                         static_cast<std::size_t>(h) * k_head_dim + j0 + vc])
                    : 0.0f;
        }
        __syncthreads();

        {
            const int pr = wid >> 1;
            const int mt = wid & 1;
            const uint16_t (&ah_m)[k_chunk][k_kp] = pr ? smem.u.q.hi : smem.k_hi;
            const uint16_t (&al_m)[k_chunk][k_kp] = pr ? smem.u.q.lo : smem.k_lo;
            const float descale = pr ? pow2_f32(-(k_q_exp + k_k_exp)) : pow2_f32(-2 * k_k_exp);
            const int np_end = mt + 1;
            for (int np = 0; np < np_end; ++np) {
                float c0[4] = {};
                float c1[4] = {};
#pragma unroll
                for (int kk = 0; kk < k_head_dim / 16; ++kk) {
                    uint32_t ah[4], al[4], bh[4], bl[4];
                    ldmatrix_x4(ah, &ah_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
                    ldmatrix_x4(al, &al_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
                    ldmatrix_x4(bh, &smem.k_hi[16 * np + b_row_ld][16 * kk + b_col_ld]);
                    ldmatrix_x4(bl, &smem.k_lo[16 * np + b_row_ld][16 * kk + b_col_ld]);
                    mma3_f16(c0, ah, al, bh[0], bh[1], bl[0], bl[1]);
                    mma3_f16(c1, ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
                const float* cs[2] = {c0, c1};
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int q_i = 0; q_i < 4; ++q_i) {
                        const int t = 16 * mt + gid + 8 * (q_i >> 1);
                        const int i = 16 * np + 8 * nt + 2 * tig + (q_i & 1);
                        if (pr == 0) {
                            if (i < t) {
                                smem.g.gram.a_mat[t][i] =
                                    smem.beta[t] * expf(smem.cg[t] - smem.cg[i]) *
                                    (cs[nt][q_i] * descale);
                            }
                        } else if (i <= t) {
                            smem.g.gram.p_mat[t][i] =
                                expf(smem.cg[t] - smem.cg[i]) * (cs[nt][q_i] * descale);
                        }
                    }
                }
            }
        }

        float xt[4][4] = {};
        float qs[4][4] = {};
        mma_state_kq(s, smem.k_hi, smem.k_lo, smem.u.q.hi, smem.u.q.lo, k0, b_row_ld, b_col_ld,
                     xt, qs);
        __syncthreads();

        if (w_k == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                smem.u.p2.x_red[v0 + gid][t0] = xt[nt][0];
                smem.u.p2.x_red[v0 + gid][t0 + 1] = xt[nt][1];
                smem.u.p2.x_red[v0 + gid + 8][t0] = xt[nt][2];
                smem.u.p2.x_red[v0 + gid + 8][t0 + 1] = xt[nt][3];
                smem.u.p2.qs_red[v0 + gid][t0] = qs[nt][0];
                smem.u.p2.qs_red[v0 + gid][t0 + 1] = qs[nt][1];
                smem.u.p2.qs_red[v0 + gid + 8][t0] = qs[nt][2];
                smem.u.p2.qs_red[v0 + gid + 8][t0 + 1] = qs[nt][3];
            }
            if (wid == 1) {
                float tv[k_chunk];
                tv[0] = lane == 0 ? 1.0f : 0.0f;
#pragma unroll
                for (int t = 1; t < k_chunk; ++t) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < t; ++j) {
                        acc = fmaf(-smem.g.gram.a_mat[t][j], tv[j], acc);
                    }
                    tv[t] = lane < t ? acc : (lane == t ? 1.0f : 0.0f);
                }
                float mt4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
                }
                const float inv_st =
                    split_store_col32(tv, mt4, smem.u.p2.t_hi, smem.u.p2.t_lo, lane);
                if (lane == 0) smem.inv_st = inv_st;
            } else {
                float pv[k_chunk];
                float mp4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    const float val = lane <= t ? smem.g.gram.p_mat[t][lane] : 0.0f;
                    pv[t] = val;
                    mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
                }
                const float inv_sp =
                    split_store_col32(pv, mp4, smem.u.p2.p_hi, smem.u.p2.p_lo, lane);
                if (lane == 0) smem.inv_sp = inv_sp;
            }
        }
        __syncthreads();

        if (w_k == 0) {
            float yt[4][4];
            float my[4] = {};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0 = 8 * nt + 2 * tig;
                const int t1 = t0 + 1;
                const float b0 = smem.beta[t0];
                const float b1 = smem.beta[t1];
                const float e0 = smem.exp_cg[t0];
                const float e1 = smem.exp_cg[t1];
                const float x0 = xt[nt][0] + smem.u.p2.x_red[v0 + gid][t0];
                const float x1 = xt[nt][1] + smem.u.p2.x_red[v0 + gid][t1];
                const float x2 = xt[nt][2] + smem.u.p2.x_red[v0 + gid + 8][t0];
                const float x3 = xt[nt][3] + smem.u.p2.x_red[v0 + gid + 8][t1];
                qs[nt][0] += smem.u.p2.qs_red[v0 + gid][t0];
                qs[nt][1] += smem.u.p2.qs_red[v0 + gid][t1];
                qs[nt][2] += smem.u.p2.qs_red[v0 + gid + 8][t0];
                qs[nt][3] += smem.u.p2.qs_red[v0 + gid + 8][t1];
                yt[nt][0] = b0 * fmaf(-e0, x0, smem.v[t0][v0 + gid]);
                yt[nt][1] = b1 * fmaf(-e1, x1, smem.v[t1][v0 + gid]);
                yt[nt][2] = b0 * fmaf(-e0, x2, smem.v[t0][v0 + gid + 8]);
                yt[nt][3] = b1 * fmaf(-e1, x3, smem.v[t1][v0 + gid + 8]);
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) my[q_i] = fmaxf(my[q_i], fabsf(yt[nt][q_i]));
            }
            emit_chunk_outputs(valid, chunk_start, h, v_heads, j0, v0, gid, tig, lane, yt, my, qs,
                               smem.exp_cg, smem.exp_dec, &smem.u.p2.t_hi[0][0],
                               &smem.u.p2.t_lo[0][0], &smem.u.p2.p_hi[0][0], &smem.u.p2.p_lo[0][0],
                               smem.inv_st, smem.inv_sp, out, &smem.g.dd.hi[0][0],
                               &smem.g.dd.lo[0][0], smem.inv_sdd[w_v]);
        }
        __syncthreads();

        update_state_tile(smem.g.dd.hi, smem.g.dd.lo, smem.k_hi, smem.k_lo, v0, k0, a_row_ld,
                          a_col_ld, smem.inv_sdd[w_v], expf(smem.cg[valid - 1]), s);

        if (chunk_start + k_chunk < tokens) __syncthreads();
    }

    store_state_tile(state_out, state_head_off, j0, v0, k0, gid, tig, s);
}

struct Wy16Views {
    ChunkWy16* wy_buf = nullptr;
    uint16_t* k_f16 = nullptr;
    uint16_t* q_f16 = nullptr;
    int num_chunks = 0;
};

Wy16Views slice_wy16_workspace(const Shape& shape, int tokens, void* workspace) noexcept {
    const int num_chunks = (tokens + k_chunk16 - 1) / k_chunk16;
    const std::size_t wy_bytes = math::align_up(
        static_cast<std::size_t>(shape.v_heads) * num_chunks * sizeof(ChunkWy16),
        std::size_t{256});
    const std::size_t kq_bytes = math::align_up(
        static_cast<std::size_t>(shape.k_heads) * num_chunks * k_chunk16 * k_head_dim *
            sizeof(uint16_t),
        std::size_t{256});
    auto* base = static_cast<uint8_t*>(workspace);
    return {reinterpret_cast<ChunkWy16*>(base), reinterpret_cast<uint16_t*>(base + wy_bytes),
            reinterpret_cast<uint16_t*>(base + wy_bytes + kq_bytes), num_chunks};
}

template <class StateT, class OutT, bool k_tiled_heads>
void dispatch_prefill_kernel(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                             const float* g, const float* beta, const StateT* state_in,
                             StateT* state_out, OutT* out, int tokens, cudaStream_t stream,
                             void* workspace, std::size_t workspace_bytes) {
    const std::size_t need = prefill_workspace_bytes(shape, tokens);
    if (need > 0 && workspace != nullptr && workspace_bytes >= need &&
        ((reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u)) {
        const Wy16Views wv = slice_wy16_workspace(shape, tokens, workspace);
        const dim3 prep_grid(static_cast<unsigned>(shape.k_heads),
                             static_cast<unsigned>(wv.num_chunks));
        prefill_prep_wy16_kernel<k_tiled_heads><<<prep_grid, k_threads, 0, stream>>>(
            q, k, q_stride, k_stride, g, beta, wv.wy_buf, wv.k_f16, wv.q_f16, shape.k_heads,
            shape.v_heads, shape.v_per_k(), tokens, wv.num_chunks, shape.rms_eps);
        CUDA_CHECK(cudaGetLastError());

        set_smem_carveout_once(prefill_scan_wy16_kernel<StateT, OutT, k_tiled_heads>);
        const dim3 scan_grid(static_cast<unsigned>(shape.v_heads),
                             static_cast<unsigned>(k_head_dim / k_scan16_v_tile));
        prefill_scan_wy16_kernel<StateT, OutT, k_tiled_heads>
            <<<scan_grid, k_scan16_threads, 0, stream>>>(
                wv.k_f16, wv.q_f16, v, v_stride, wv.wy_buf, state_in, state_out, out, shape.k_heads,
                shape.v_heads, shape.v_per_k(), tokens, wv.num_chunks);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(k_head_dim / k_v_tile));
    prefill_chunk32_kernel<StateT, OutT, k_tiled_heads><<<grid, k_threads, 0, stream>>>(
        q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, shape.k_heads,
        shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

template <class StateT, class OutT>
void launch_prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const StateT* state_in, StateT* state_out,
                    OutT* out, int tokens, cudaStream_t stream, void* workspace,
                    std::size_t workspace_bytes) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (tokens == 0) return;
    SEPPIA_CHECK(g && beta, "gdn::prefill: null g or beta pointer");
    if (shape.head_dim != k_head_dim) {
        if constexpr (std::is_same_v<StateT, float>) {
            recurrent_step(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                           state_out, out, tokens, stream);
        } else {
            recurrent_step_snap16(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream, nullptr);
        }
        return;
    }

    dispatch_bool(shape.head_map == HeadMap::tiled, [&](auto tiled_c) {
        dispatch_prefill_kernel<StateT, OutT, decltype(tiled_c)::value>(
            shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out,
            tokens, stream, workspace, workspace_bytes);
    });
}

}  // namespace

std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept {
    if (shape.head_dim != k_head_dim || tokens < 128 || shape.v_heads <= 0 || shape.k_heads <= 0) {
        return 0;
    }
    const std::size_t num_chunks = static_cast<std::size_t>((tokens + k_chunk16 - 1) / k_chunk16);
    const std::size_t wy_bytes = math::align_up(
        static_cast<std::size_t>(shape.v_heads) * num_chunks * sizeof(ChunkWy16),
        std::size_t{256});
    const std::size_t kq_bytes = math::align_up(
        static_cast<std::size_t>(shape.k_heads) * num_chunks * k_chunk16 * k_head_dim *
            sizeof(uint16_t),
        std::size_t{256});
    return wy_bytes + 2u * kq_bytes;
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<float, float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                 state_out, out, tokens, stream, workspace, workspace_bytes);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<float, __nv_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                         state_in, state_out, out, tokens, stream, workspace,
                                         workspace_bytes);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const __half* state_in, __half* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<__half, float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream, workspace, workspace_bytes);
}

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const __half* state_in, __half* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<__half, __nv_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                          state_in, state_out, out, tokens, stream, workspace,
                                          workspace_bytes);
}

}  // namespace seppia::kernels::gdn
