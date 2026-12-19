#include "models/nemochonk/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels_nc {
namespace {

constexpr int k_chunk = 10;
constexpr int k_r = 3;
constexpr int k_l = k_chunk * k_r;
constexpr int k_l_pad = 32;
constexpr int k_q_pad = 16;
constexpr int k_dk = 128;
constexpr int k_dv = 64;
constexpr int k_prep_threads = 128;
constexpr float k_l2_eps = 1e-6f;
constexpr float k_q_scale = 0.08838834764831844f;

struct alignas(16) GdpChunkCtrl {
    uint16_t t00_b0[16][16];
    uint16_t t00_b1[16][16];
    uint16_t t00_b2[16][16];
    uint16_t t11_b0[16][16];
    uint16_t t11_b1[16][16];
    uint16_t t11_b2[16][16];
    uint16_t l10_b0[16][16];
    uint16_t l10_b1[16][16];
    uint16_t l10_b2[16][16];
    uint16_t p_b0[16][32];
    uint16_t p_b1[16][32];
    uint16_t p_b2[16][32];
    float beta[k_l_pad];
    float exp_cg_k[k_l_pad];
    float exp_dec_k[k_l_pad];
    float exp_cg_q[k_q_pad];
    float chunk_decay;
    float pad[3];
};
static_assert(sizeof(GdpChunkCtrl) == 8144u);
static_assert((sizeof(GdpChunkCtrl) & 15u) == 0u);

struct alignas(16) GdpPrepSmem {
    uint16_t k[k_l_pad * k_dk];
    uint16_t q[k_q_pad * k_dk];
    float a_mat[k_l_pad][k_l_pad + 1];
    float p_mat[k_q_pad][k_l_pad + 1];
    float cg[k_q_pad];
    float exp_cg[k_q_pad];
    float exp_dec[k_q_pad];
    float decay_mat[k_chunk][k_chunk];
    float beta[k_l_pad];
    float inv_q[k_q_pad];
    float inv_k[k_l_pad];
};
static_assert(sizeof(GdpPrepSmem) <= 24u * 1024u);

template <int VTile>
struct alignas(16) GdpRingStage {
    uint16_t k[k_l_pad * k_dk];
    uint16_t q[k_q_pad * k_dk];
    __nv_bfloat16 v[k_l_pad][VTile];
    GdpChunkCtrl ctrl;
};

template <int VTile, int Stages>
struct alignas(128) GdpScanRingSmem {
    GdpRingStage<VTile> stage[Stages];
    uint64_t full[Stages];
    uint64_t empty[Stages];
};
static_assert(sizeof(GdpScanRingSmem<16, 4>) <= 96u * 1024u);
static_assert(sizeof(GdpScanRingSmem<8, 4>) <= 96u * 1024u);

__device__ __forceinline__ int div3_u32(int u) {
    // Exact floor(u / 3) for 0 <= u <= 31 without 32-bit integer division.
    return (u * 11) >> 5;
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count) {
    const uint32_t addr = kernels::smem_addr(bar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_cp_async_noinc(uint64_t* bar) {
    const uint32_t addr = kernels::smem_addr(bar);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
    const uint32_t addr = kernels::smem_addr(bar);
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
    const uint32_t addr = kernels::smem_addr(bar);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "L_gdp_mb_%=:\n"
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra L_gdp_mb_%=;\n"
                 "}\n"
                 :: "r"(addr), "r"(parity)
                 : "memory");
#else
    asm volatile("{\n"
                 ".reg .pred p;\n"
                 "L_gdp_mb_%=:\n"
                 "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n"
                 "@!p bra L_gdp_mb_%=;\n"
                 "}\n"
                 :: "r"(addr), "r"(parity)
                 : "memory");
#endif
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    }
    return x;
}

__device__ __forceinline__ float softplus_20(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float compute_log_decay(float a_raw, float neg_exp_a, float dt_bias,
                                                   float decay_min) {
    float g = neg_exp_a * softplus_20(a_raw + dt_bias);
    if (decay_min < 0.0f) {
        g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    return g;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// 3-term BF16 split reproduces all 24 FP32 significand bits across the full FP32 exponent range.
__device__ __forceinline__ void split_bf16_3(float x, uint16_t& b0, uint16_t& b1, uint16_t& b2) {
    const __nv_bfloat16 h0 = __float2bfloat16_rn(x);
    b0 = *reinterpret_cast<const uint16_t*>(&h0);
    const float r1 = x - __bfloat162float(h0);
    const __nv_bfloat16 h1 = __float2bfloat16_rn(r1);
    b1 = *reinterpret_cast<const uint16_t*>(&h1);
    const __nv_bfloat16 h2 = __float2bfloat16_rn(r1 - __bfloat162float(h1));
    b2 = *reinterpret_cast<const uint16_t*>(&h2);
}

__device__ __forceinline__ void split_bf16x2_3(float x0, float x1, uint32_t& p0, uint32_t& p1,
                                               uint32_t& p2) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
    p0 = *reinterpret_cast<const uint32_t*>(&b0);
    const float2 f0 = __bfloat1622float2(b0);
    const float r0 = x0 - f0.x;
    const float r1 = x1 - f0.y;
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(r0, r1);
    p1 = *reinterpret_cast<const uint32_t*>(&b1);
    const float2 f1 = __bfloat1622float2(b1);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(r0 - f1.x, r1 - f1.y);
    p2 = *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void pack_reg16x8_bf16_3(const float (&y)[4], uint32_t (&b0)[2],
                                                    uint32_t (&b1)[2], uint32_t (&b2)[2]) {
    uint32_t p0, p1, p2;
    split_bf16x2_3(y[0], y[1], p0, p1, p2);
    b0[0] = kernels::movmatrix_x1(p0);
    b1[0] = kernels::movmatrix_x1(p1);
    b2[0] = kernels::movmatrix_x1(p2);
    split_bf16x2_3(y[2], y[3], p0, p1, p2);
    b0[1] = kernels::movmatrix_x1(p0);
    b1[1] = kernels::movmatrix_x1(p1);
    b2[1] = kernels::movmatrix_x1(p2);
}

__device__ __forceinline__ void mma6_bf16(float (&c)[4], const uint32_t (&a0)[4],
                                          const uint32_t (&a1)[4], const uint32_t (&a2)[4],
                                          const uint32_t (&b0)[2], const uint32_t (&b1)[2],
                                          const uint32_t (&b2)[2]) {
    kernels::mma_m16n8k16_bf16(c, a2, b0[0], b0[1]);
    kernels::mma_m16n8k16_bf16(c, a1, b1[0], b1[1]);
    kernels::mma_m16n8k16_bf16(c, a0, b2[0], b2[1]);
    kernels::mma_m16n8k16_bf16(c, a1, b0[0], b0[1]);
    kernels::mma_m16n8k16_bf16(c, a0, b1[0], b1[1]);
    kernels::mma_m16n8k16_bf16(c, a0, b0[0], b0[1]);
}

__global__ void __launch_bounds__(k_prep_threads, 4)
gdp_prefill_prepare_kernel(const __nv_bfloat16* __restrict__ qkv,
                           const __nv_bfloat16* __restrict__ a,
                           const __nv_bfloat16* __restrict__ b,
                           const float* __restrict__ neg_exp_a,
                           const float* __restrict__ dt_bias, GdpChunkCtrl* __restrict__ ctrl_buf,
                           int strip_tokens, int heads, int channels, int num_chunks,
                           float decay_min) {
    __shared__ GdpPrepSmem smem;

    const int hi = static_cast<int>(blockIdx.x);
    const int ci = static_cast<int>(blockIdx.y);
    const int chunk_start = ci * k_chunk;
    const int rem = strip_tokens - chunk_start;
    const int valid = rem < k_chunk ? rem : k_chunk;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_dk;
    const int b_stride = k_r * heads;

#pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = tid + p * k_prep_threads;
        const int vec = idx >> 4;
        const int c8 = idx & 15;
        const int d8 = c8 << 3;
        if (vec < k_q_pad) {
            const bool ok = vec < valid;
            const int ct_safe = ok ? vec : 0;
            const __nv_bfloat16* const src =
                qkv + static_cast<std::size_t>(chunk_start + ct_safe) * channels +
                static_cast<std::size_t>(hi) * k_dk + d8;
            kernels::cp_async16(smem.q + kernels::swizzle_chunk<16>(vec, c8), src, ok ? 16 : 0);
        } else {
            const int u = vec - k_q_pad;
            const int ct = div3_u32(u);
            const int j = u - ct * k_r;
            const bool ok = (u < k_l) && (ct < valid);
            const int ct_safe = ok ? ct : 0;
            const int j_safe = ok ? j : 0;
            const __nv_bfloat16* const src =
                qkv + static_cast<std::size_t>(chunk_start + ct_safe) * channels + k_off_base +
                static_cast<std::size_t>(j_safe * heads + hi) * k_dk + d8;
            kernels::cp_async16(smem.k + kernels::swizzle_chunk<16>(u, c8), src, ok ? 16 : 0);
        }
    }
    kernels::cp_async_commit();

    if (wid == 0) {
        const float neg_exp_a_val = __ldg(neg_exp_a + hi);
        const float dt_bias_val = __ldg(dt_bias + hi);
        float g_val = 0.0f;
        if (lane < valid) {
            const float a_raw = __bfloat162float(
                __ldg(a + static_cast<std::size_t>(chunk_start + lane) * heads + hi));
            g_val = compute_log_decay(a_raw, neg_exp_a_val, dt_bias_val, decay_min);
        }
        float cg = g_val;
#pragma unroll
        for (int off = 1; off < k_q_pad; off <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
            if (lane >= off && lane < k_q_pad) cg += prev;
        }
        const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
        if (lane < k_q_pad) {
            smem.cg[lane] = cg;
            smem.exp_cg[lane] = expf(cg);
            smem.exp_dec[lane] = (lane < valid) ? expf(g_end - cg) : 0.0f;
        }
        __syncwarp();
        for (int idx = lane; idx < k_chunk * k_chunk; idx += 32) {
            const int tr = idx / k_chunk;
            const int tc = idx - tr * k_chunk;
            smem.decay_mat[tr][tc] =
                (tc <= tr && tr < valid) ? expf(smem.cg[tr] - smem.cg[tc]) : 0.0f;
        }
    }
    if (tid < k_l) {
        const int ct = div3_u32(tid);
        const int j = tid - ct * k_r;
        if (ct < valid) {
            const float b_raw = __bfloat162float(
                __ldg(b + static_cast<std::size_t>(chunk_start + ct) * b_stride + j * heads + hi));
            smem.beta[tid] = sigmoid_f32(b_raw);
        } else {
            smem.beta[tid] = 0.0f;
        }
    } else if (tid < k_l_pad) {
        smem.beta[tid] = 0.0f;
    }

    kernels::cp_async_wait<0>();
    __syncthreads();

    for (int ct = wid; ct < k_q_pad; ct += 4) {
        float inv_q_val = 0.0f;
        if (ct < valid) {
            const int d = 4 * lane;
            const int off = kernels::swizzle_chunk<16>(ct, d >> 3) + (d & 7);
            const uint2 raw = *reinterpret_cast<const uint2*>(smem.q + off);
            const float2 lo =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 hi2 =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float nsq = warp_sum(
                fmaf(lo.x, lo.x, fmaf(lo.y, lo.y, fmaf(hi2.x, hi2.x, hi2.y * hi2.y))));
            inv_q_val = rsqrtf(nsq + k_l2_eps) * k_q_scale;
        }
        if (lane == 0) smem.inv_q[ct] = inv_q_val;
    }

    const int a_row_ld = lane & 15;
    const int a_c2 = lane >> 4;
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_c_ld = (lane >> 3) & 1;

    if (wid < 3) {
        const int mt = (wid == 0) ? 0 : 1;
        const int np = (wid == 2) ? 1 : 0;
        float c0[4] = {};
        float c1[4] = {};
#pragma unroll
        for (int kk = 0; kk < k_dk / 16; ++kk) {
            uint32_t a_f[4], b_f[4];
            const int a_off = kernels::swizzle_chunk<16>(16 * mt + a_row_ld, 2 * kk + a_c2);
            const int b_off = kernels::swizzle_chunk<16>(16 * np + b_row_ld, 2 * kk + b_c_ld);
            kernels::ldmatrix_x4(a_f, smem.k + a_off);
            kernels::ldmatrix_x4(b_f, smem.k + b_off);
            kernels::mma_m16n8k16_bf16(c0, a_f, b_f[0], b_f[1]);
            kernels::mma_m16n8k16_bf16(c1, a_f, b_f[2], b_f[3]);
        }
        const float* cs[2] = {c0, c1};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                const int row = 16 * mt + gid + 8 * (q_i >> 1);
                const int col = 16 * np + 8 * nt + 2 * tig + (q_i & 1);
                if (col < row) {
                    smem.a_mat[row][col] = cs[nt][q_i];
                } else if (col == row) {
                    smem.inv_k[row] = (row < valid * k_r) ? rsqrtf(cs[nt][q_i] + k_l2_eps) : 0.0f;
                    smem.a_mat[row][col] = 0.0f;
                } else {
                    smem.a_mat[row][col] = 0.0f;
                }
            }
        }
    } else {
        for (int np = 0; np < 2; ++np) {
            float c0[4] = {};
            float c1[4] = {};
#pragma unroll
            for (int kk = 0; kk < k_dk / 16; ++kk) {
                uint32_t a_f[4], b_f[4];
                const int a_off = kernels::swizzle_chunk<16>(a_row_ld, 2 * kk + a_c2);
                const int b_off = kernels::swizzle_chunk<16>(16 * np + b_row_ld, 2 * kk + b_c_ld);
                kernels::ldmatrix_x4(a_f, smem.q + a_off);
                kernels::ldmatrix_x4(b_f, smem.k + b_off);
                kernels::mma_m16n8k16_bf16(c0, a_f, b_f[0], b_f[1]);
                kernels::mma_m16n8k16_bf16(c1, a_f, b_f[2], b_f[3]);
            }
            const float* cs[2] = {c0, c1};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const int row = gid + 8 * (q_i >> 1);
                    const int col = 16 * np + 8 * nt + 2 * tig + (q_i & 1);
                    const bool causal = (row < valid) && (col <= row * k_r + (k_r - 1));
                    smem.p_mat[row][col] = causal ? cs[nt][q_i] : 0.0f;
                }
            }
        }
    }
    __syncthreads();

    GdpChunkCtrl& dst = ctrl_buf[static_cast<std::size_t>(hi) * num_chunks + ci];

    if (wid == 0 || wid == 1) {
        const int base_u = (wid == 0) ? 0 : 16;
        float tv[16];
        tv[0] = (lane == 0) ? 1.0f : 0.0f;
#pragma unroll
        for (int r = 1; r < 16; ++r) {
            const int u_r = base_u + r;
            const int t_r = div3_u32(u_r);
            const float r_scale = (u_r < k_l) ? (smem.beta[u_r] * smem.inv_k[u_r]) : 0.0f;
            float acc = 0.0f;
#pragma unroll
            for (int m = 0; m < r; ++m) {
                const int u_m = base_u + m;
                const float a_rm =
                    (u_r < k_l && u_m < k_l)
                        ? (r_scale * smem.inv_k[u_m] * smem.decay_mat[t_r][div3_u32(u_m)] *
                           smem.a_mat[u_r][u_m])
                        : 0.0f;
                acc = fmaf(-a_rm, tv[m], acc);
            }
            tv[r] = (lane < r) ? acc : ((lane == r) ? 1.0f : 0.0f);
        }
        if (wid == 0) {
            if (lane == 0) dst.chunk_decay = smem.exp_cg[valid - 1];
            if (lane < k_q_pad) dst.exp_cg_q[lane] = smem.exp_cg[lane] * smem.inv_q[lane];
            dst.beta[lane] = smem.beta[lane];
            const int tc = div3_u32(lane);
            const bool ok_u = (lane < k_l) && (tc < valid);
            dst.exp_cg_k[lane] = ok_u ? (smem.exp_cg[tc] * smem.inv_k[lane]) : 0.0f;
            dst.exp_dec_k[lane] = ok_u ? (smem.exp_dec[tc] * smem.inv_k[lane]) : 0.0f;
            if (lane < 16) {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    split_bf16_3(tv[r], dst.t00_b0[r][lane], dst.t00_b1[r][lane],
                                 dst.t00_b2[r][lane]);
                }
            }
        } else if (lane < 16) {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                split_bf16_3(tv[r], dst.t11_b0[r][lane], dst.t11_b1[r][lane], dst.t11_b2[r][lane]);
            }
        }
    } else if (wid == 2) {
        if (lane < 16) {
            const float inv_c = smem.inv_k[lane];
            const int t_c = div3_u32(lane);
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int u_r = 16 + r;
                const float val =
                    (u_r < k_l) ? (smem.beta[u_r] * smem.inv_k[u_r] * inv_c *
                                   smem.decay_mat[div3_u32(u_r)][t_c] * smem.a_mat[u_r][lane])
                                : 0.0f;
                split_bf16_3(val, dst.l10_b0[r][lane], dst.l10_b1[r][lane], dst.l10_b2[r][lane]);
            }
        }
    } else {
        const float inv_c = smem.inv_k[lane];
        const int t_c = div3_u32(lane);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const bool ok = (r < valid) && (lane <= r * k_r + (k_r - 1));
            const float val =
                ok ? (smem.inv_q[r] * inv_c * smem.decay_mat[r][t_c] * smem.p_mat[r][lane]) : 0.0f;
            split_bf16_3(val, dst.p_b0[r][lane], dst.p_b1[r][lane], dst.p_b2[r][lane]);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ float2 wy_fma_f32x2(float2 a, float2 b, float2 c) {
    float2 out;
    asm("{\n\t"
        ".reg .b64 ra, rb, rc, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "mov.b64 rc, {%6, %7};\n\t"
        "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
    return out;
}
#endif

__device__ __forceinline__ void state_decay_add4(float (&s)[4], float ch_dec,
                                                 const float (&upd)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const float2 dv = make_float2(ch_dec, ch_dec);
    const float2 lo =
        wy_fma_f32x2(make_float2(s[0], s[1]), dv, make_float2(upd[0], upd[1]));
    const float2 hi =
        wy_fma_f32x2(make_float2(s[2], s[3]), dv, make_float2(upd[2], upd[3]));
    s[0] = lo.x;
    s[1] = lo.y;
    s[2] = hi.x;
    s[3] = hi.y;
#else
#pragma unroll
    for (int q_i = 0; q_i < 4; ++q_i) {
        s[q_i] = fmaf(s[q_i], ch_dec, upd[q_i]);
    }
#endif
}

template <int VTile, int Stages>
__global__ void __launch_bounds__((VTile / 8 + 1) * 32, (Stages == 2) ? 2 : 1)
gdp_prefill_scan_ring_kernel(const __nv_bfloat16* __restrict__ qkv,
                             const GdpChunkCtrl* __restrict__ ctrl_buf,
                             float* __restrict__ rec_state, __nv_bfloat16* __restrict__ out,
                             int strip_tokens, int heads, int channels, int num_chunks) {
    constexpr int k_cons_warps = VTile / 8;
    constexpr int k_v_u4s = k_l * (VTile / 8);
    constexpr int k_ctrl_u4s = static_cast<int>(sizeof(GdpChunkCtrl) / sizeof(uint4));
    static_assert((Stages & (Stages - 1)) == 0);

    const int hi = static_cast<int>(blockIdx.x);
    const int j0 = static_cast<int>(blockIdx.y) * VTile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(128) unsigned char raw_smem[];
    auto& smem = *reinterpret_cast<GdpScanRingSmem<VTile, Stages>*>(raw_smem);

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            mbarrier_init(&smem.full[s], 32u);
            mbarrier_init(&smem.empty[s], static_cast<uint32_t>(k_cons_warps * 32));
        }
    }
    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        constexpr int k_tot_threads = (k_cons_warps + 1) * 32;
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            for (int idx = tid; idx < 6 * 16; idx += k_tot_threads) {
                const int row = k_chunk + (idx >> 4);
                const int c8 = idx & 15;
                *reinterpret_cast<uint4*>(smem.stage[s].q + kernels::swizzle_chunk<16>(row, c8)) =
                    z4;
            }
            for (int idx = tid; idx < 2 * 16; idx += k_tot_threads) {
                const int row = k_l + (idx >> 4);
                const int c8 = idx & 15;
                *reinterpret_cast<uint4*>(smem.stage[s].k + kernels::swizzle_chunk<16>(row, c8)) =
                    z4;
            }
            for (int idx = tid; idx < 2 * k_cons_warps; idx += k_tot_threads) {
                const int row = k_l + (idx / k_cons_warps);
                const int v8 = (idx % k_cons_warps) * 8;
                *reinterpret_cast<uint4*>(&smem.stage[s].v[row][v8]) = z4;
            }
        }
    }
    __syncthreads();

    if (wid == k_cons_warps) {
        const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_dk;
        const std::size_t v_off_base = static_cast<std::size_t>(1 + k_r) * heads * k_dk;
        const std::size_t ctrl_head_base = static_cast<std::size_t>(hi) * num_chunks;
        constexpr int k_stage_shift = (Stages == 4) ? 2 : 1;

#pragma unroll 1
        for (int c = 0; c < num_chunks; ++c) {
            const int st = c & (Stages - 1);
            if (c >= Stages) {
                const uint32_t empty_phase =
                    (static_cast<uint32_t>(c >> k_stage_shift) - 1u) & 1u;
                mbarrier_wait_parity(&smem.empty[st], empty_phase);
            }
            const int cs = c * k_chunk;
            const int rem = strip_tokens - cs;
            const int valid = rem < k_chunk ? rem : k_chunk;
            GdpRingStage<VTile>& dst = smem.stage[st];

#pragma unroll
            for (int p = 0; p < 20; ++p) {
                const int idx = p * 32 + lane;
                const int vec = idx >> 4;
                const int c8 = idx & 15;
                const int d8 = c8 << 3;
                if (vec < k_chunk) {
                    const bool ok = vec < valid;
                    const int ct_safe = ok ? vec : 0;
                    const __nv_bfloat16* const src =
                        qkv + static_cast<std::size_t>(cs + ct_safe) * channels +
                        static_cast<std::size_t>(hi) * k_dk + d8;
                    kernels::cp_async16(dst.q + kernels::swizzle_chunk<16>(vec, c8), src,
                                        ok ? 16 : 0);
                } else {
                    const int u = vec - k_chunk;
                    const int ct = div3_u32(u);
                    const int j = u - ct * k_r;
                    const bool ok = ct < valid;
                    const int ct_safe = ok ? ct : 0;
                    const __nv_bfloat16* const src =
                        qkv + static_cast<std::size_t>(cs + ct_safe) * channels + k_off_base +
                        static_cast<std::size_t>(j * heads + hi) * k_dk + d8;
                    kernels::cp_async16(dst.k + kernels::swizzle_chunk<16>(u, c8), src,
                                        ok ? 16 : 0);
                }
            }
#pragma unroll
            for (int idx = lane; idx < k_v_u4s; idx += 32) {
                const int u = idx / k_cons_warps;
                const int v8 = (idx % k_cons_warps) * 8;
                const int ct = div3_u32(u);
                const int j = u - ct * k_r;
                const bool ok = ct < valid;
                const int ct_safe = ok ? ct : 0;
                const __nv_bfloat16* const src =
                    qkv + static_cast<std::size_t>(cs + ct_safe) * channels + v_off_base +
                    static_cast<std::size_t>(j * heads + hi) * k_dv + j0 + v8;
                kernels::cp_async16(&dst.v[u][v8], src, ok ? 16 : 0);
            }

            const auto* ctrl_src = reinterpret_cast<const uint4*>(&ctrl_buf[ctrl_head_base + c]);
            auto* ctrl_dst = reinterpret_cast<uint4*>(&dst.ctrl);
            constexpr int k_ctrl_full = k_ctrl_u4s / 32;
            constexpr int k_ctrl_rem = k_ctrl_u4s % 32;
#pragma unroll
            for (int i = 0; i < k_ctrl_full; ++i) {
                kernels::cp_async_ca16(ctrl_dst + i * 32 + lane, ctrl_src + i * 32 + lane);
            }
            if constexpr (k_ctrl_rem > 0) {
                if (lane < k_ctrl_rem) {
                    kernels::cp_async_ca16(ctrl_dst + k_ctrl_full * 32 + lane,
                                           ctrl_src + k_ctrl_full * 32 + lane);
                }
            }
            mbarrier_arrive_cp_async_noinc(&smem.full[st]);
        }
        return;
    }

    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int v0 = wid * 8;
    const int vc = 2 * tig;
    const std::size_t state_head_off = static_cast<std::size_t>(hi) * k_dv * k_dk;
    const int out_stride = heads * k_dv;

    float s[8][4];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int kb = 16 * mt + gid;
        const std::size_t r0 = state_head_off + static_cast<std::size_t>(j0 + v0 + vc) * k_dk + kb;
        const std::size_t r1 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + vc + 1) * k_dk + kb;
        s[mt][0] = rec_state[r0];
        s[mt][1] = rec_state[r1];
        s[mt][2] = rec_state[r0 + 8];
        s[mt][3] = rec_state[r1 + 8];
    }

    const int a_row_ld = lane & 15;
    const int a_c2 = lane >> 4;
    const int b_row_ld = 8 * (lane >> 4) + (lane & 7);
    const int b_c_ld = (lane >> 3) & 1;
    constexpr int k_stage_shift = (Stages == 4) ? 2 : 1;

#pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int st = c & (Stages - 1);
        const uint32_t full_phase = static_cast<uint32_t>(c >> k_stage_shift) & 1u;
        const int cs = c * k_chunk;
        const int rem = strip_tokens - cs;
        const int valid = rem < k_chunk ? rem : k_chunk;

        mbarrier_wait_parity(&smem.full[st], full_phase);
        const GdpRingStage<VTile>& cur = smem.stage[st];

        float xt0[4] = {};
        float xt1[4] = {};
        float qs[4] = {};
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            uint32_t sb0[2], sb1[2], sb2[2];
            pack_reg16x8_bf16_3(s[mt], sb0, sb1, sb2);

            uint32_t ak0[4], ak1[4], aq[4];
            const int off0 = kernels::swizzle_chunk<16>(a_row_ld, 2 * mt + a_c2);
            const int off1 = kernels::swizzle_chunk<16>(16 + a_row_ld, 2 * mt + a_c2);
            kernels::ldmatrix_x4(ak0, cur.k + off0);
            kernels::ldmatrix_x4(ak1, cur.k + off1);
            kernels::ldmatrix_x4(aq, cur.q + off0);

            kernels::mma_m16n8k16_bf16(xt0, ak0, sb2[0], sb2[1]);
            kernels::mma_m16n8k16_bf16(xt1, ak1, sb2[0], sb2[1]);
            kernels::mma_m16n8k16_bf16(qs, aq, sb2[0], sb2[1]);
            kernels::mma_m16n8k16_bf16(xt0, ak0, sb1[0], sb1[1]);
            kernels::mma_m16n8k16_bf16(xt1, ak1, sb1[0], sb1[1]);
            kernels::mma_m16n8k16_bf16(qs, aq, sb1[0], sb1[1]);
            kernels::mma_m16n8k16_bf16(xt0, ak0, sb0[0], sb0[1]);
            kernels::mma_m16n8k16_bf16(xt1, ak1, sb0[0], sb0[1]);
            kernels::mma_m16n8k16_bf16(qs, aq, sb0[0], sb0[1]);
        }

        const float b00 = cur.ctrl.beta[gid];
        const float b01 = cur.ctrl.beta[gid + 8];
        const float e00 = cur.ctrl.exp_cg_k[gid];
        const float e01 = cur.ctrl.exp_cg_k[gid + 8];
        const float y0[4] = {
            b00 * fmaf(-e00, xt0[0], __bfloat162float(cur.v[gid][v0 + vc])),
            b00 * fmaf(-e00, xt0[1], __bfloat162float(cur.v[gid][v0 + vc + 1])),
            b01 * fmaf(-e01, xt0[2], __bfloat162float(cur.v[gid + 8][v0 + vc])),
            b01 * fmaf(-e01, xt0[3], __bfloat162float(cur.v[gid + 8][v0 + vc + 1])),
        };

        const int u10 = 16 + gid;
        const int u11 = 24 + gid;
        const float b10 = cur.ctrl.beta[u10];
        const float b11 = cur.ctrl.beta[u11];
        const float e10 = cur.ctrl.exp_cg_k[u10];
        const float e11 = cur.ctrl.exp_cg_k[u11];
        float y1[4] = {
            b10 * fmaf(-e10, xt1[0], __bfloat162float(cur.v[u10][v0 + vc])),
            b10 * fmaf(-e10, xt1[1], __bfloat162float(cur.v[u10][v0 + vc + 1])),
            b11 * fmaf(-e11, xt1[2], __bfloat162float(cur.v[u11][v0 + vc])),
            b11 * fmaf(-e11, xt1[3], __bfloat162float(cur.v[u11][v0 + vc + 1])),
        };

        uint32_t y0_b0[2], y0_b1[2], y0_b2[2];
        pack_reg16x8_bf16_3(y0, y0_b0, y0_b1, y0_b2);

        float dt0[4] = {};
        {
            uint32_t a0[4], a1[4], a2[4];
            kernels::ldmatrix_x4(a0, &cur.ctrl.t00_b0[a_row_ld][8 * a_c2]);
            kernels::ldmatrix_x4(a1, &cur.ctrl.t00_b1[a_row_ld][8 * a_c2]);
            kernels::ldmatrix_x4(a2, &cur.ctrl.t00_b2[a_row_ld][8 * a_c2]);
            mma6_bf16(dt0, a0, a1, a2, y0_b0, y0_b1, y0_b2);
        }

        uint32_t d0_b0[2], d0_b1[2], d0_b2[2];
        pack_reg16x8_bf16_3(dt0, d0_b0, d0_b1, d0_b2);

        float l10_d0[4] = {};
        float intra[4] = {};
        {
            uint32_t l0[4], l1[4], l2[4];
            kernels::ldmatrix_x4(l0, &cur.ctrl.l10_b0[a_row_ld][8 * a_c2]);
            kernels::ldmatrix_x4(l1, &cur.ctrl.l10_b1[a_row_ld][8 * a_c2]);
            kernels::ldmatrix_x4(l2, &cur.ctrl.l10_b2[a_row_ld][8 * a_c2]);
            mma6_bf16(l10_d0, l0, l1, l2, d0_b0, d0_b1, d0_b2);
        }
        {
            uint32_t p0[4], p1[4], p2[4];
            kernels::ldmatrix_x4(p0, &cur.ctrl.p_b0[a_row_ld][8 * a_c2]);
            kernels::ldmatrix_x4(p1, &cur.ctrl.p_b1[a_row_ld][8 * a_c2]);
            kernels::ldmatrix_x4(p2, &cur.ctrl.p_b2[a_row_ld][8 * a_c2]);
            mma6_bf16(intra, p0, p1, p2, d0_b0, d0_b1, d0_b2);
        }
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) y1[q_i] -= l10_d0[q_i];

        uint32_t y1_b0[2], y1_b1[2], y1_b2[2];
        pack_reg16x8_bf16_3(y1, y1_b0, y1_b1, y1_b2);

        float dt1[4] = {};
        {
            uint32_t a0[4], a1[4], a2[4];
            kernels::ldmatrix_x4(a0, &cur.ctrl.t11_b0[a_row_ld][8 * a_c2]);
            kernels::ldmatrix_x4(a1, &cur.ctrl.t11_b1[a_row_ld][8 * a_c2]);
            kernels::ldmatrix_x4(a2, &cur.ctrl.t11_b2[a_row_ld][8 * a_c2]);
            mma6_bf16(dt1, a0, a1, a2, y1_b0, y1_b1, y1_b2);
        }

        uint32_t d1_b0[2], d1_b1[2], d1_b2[2];
        pack_reg16x8_bf16_3(dt1, d1_b0, d1_b1, d1_b2);
        {
            uint32_t p0[4], p1[4], p2[4];
            kernels::ldmatrix_x4(p0, &cur.ctrl.p_b0[a_row_ld][16 + 8 * a_c2]);
            kernels::ldmatrix_x4(p1, &cur.ctrl.p_b1[a_row_ld][16 + 8 * a_c2]);
            kernels::ldmatrix_x4(p2, &cur.ctrl.p_b2[a_row_ld][16 + 8 * a_c2]);
            mma6_bf16(intra, p0, p1, p2, d1_b0, d1_b1, d1_b2);
        }

        if (gid < valid) {
            const float e0 = cur.ctrl.exp_cg_q[gid];
            const std::size_t dst0 = static_cast<std::size_t>(cs + gid) * out_stride +
                                     static_cast<std::size_t>(hi) * k_dv + j0 + v0 + vc;
            *reinterpret_cast<__nv_bfloat162*>(out + dst0) = __floats2bfloat162_rn(
                fmaf(e0, qs[0], intra[0]), fmaf(e0, qs[1], intra[1]));
        }
        if (gid + 8 < valid) {
            const float e1 = cur.ctrl.exp_cg_q[gid + 8];
            const std::size_t dst1 = static_cast<std::size_t>(cs + gid + 8) * out_stride +
                                     static_cast<std::size_t>(hi) * k_dv + j0 + v0 + vc;
            *reinterpret_cast<__nv_bfloat162*>(out + dst1) = __floats2bfloat162_rn(
                fmaf(e1, qs[2], intra[2]), fmaf(e1, qs[3], intra[3]));
        }

        const float dec00 = cur.ctrl.exp_dec_k[gid];
        const float dec01 = cur.ctrl.exp_dec_k[gid + 8];
        const float dec10 = cur.ctrl.exp_dec_k[u10];
        const float dec11 = cur.ctrl.exp_dec_k[u11];
        const float dd0[4] = {dt0[0] * dec00, dt0[1] * dec00, dt0[2] * dec01, dt0[3] * dec01};
        const float dd1[4] = {dt1[0] * dec10, dt1[1] * dec10, dt1[2] * dec11, dt1[3] * dec11};

        uint32_t dd0_b0[2], dd0_b1[2], dd0_b2[2];
        uint32_t dd1_b0[2], dd1_b1[2], dd1_b2[2];
        pack_reg16x8_bf16_3(dd0, dd0_b0, dd0_b1, dd0_b2);
        pack_reg16x8_bf16_3(dd1, dd1_b0, dd1_b1, dd1_b2);

        const float ch_dec = cur.ctrl.chunk_decay;
#pragma unroll
        for (int mt = 0; mt < 8; mt += 2) {
            float upd0[4] = {};
            float upd1[4] = {};
            uint32_t a0[4], a1[4];
            kernels::ldmatrix_x4_trans(
                a0, cur.k + kernels::swizzle_chunk<16>(b_row_ld, 2 * mt + b_c_ld));
            kernels::ldmatrix_x4_trans(
                a1, cur.k + kernels::swizzle_chunk<16>(b_row_ld, 2 * (mt + 1) + b_c_ld));
            kernels::mma_m16n8k16_bf16(upd0, a0, dd0_b2[0], dd0_b2[1]);
            kernels::mma_m16n8k16_bf16(upd1, a1, dd0_b2[0], dd0_b2[1]);
            kernels::mma_m16n8k16_bf16(upd0, a0, dd0_b1[0], dd0_b1[1]);
            kernels::mma_m16n8k16_bf16(upd1, a1, dd0_b1[0], dd0_b1[1]);
            kernels::mma_m16n8k16_bf16(upd0, a0, dd0_b0[0], dd0_b0[1]);
            kernels::mma_m16n8k16_bf16(upd1, a1, dd0_b0[0], dd0_b0[1]);

            kernels::ldmatrix_x4_trans(
                a0, cur.k + kernels::swizzle_chunk<16>(16 + b_row_ld, 2 * mt + b_c_ld));
            kernels::ldmatrix_x4_trans(
                a1, cur.k + kernels::swizzle_chunk<16>(16 + b_row_ld, 2 * (mt + 1) + b_c_ld));
            kernels::mma_m16n8k16_bf16(upd0, a0, dd1_b2[0], dd1_b2[1]);
            kernels::mma_m16n8k16_bf16(upd1, a1, dd1_b2[0], dd1_b2[1]);
            kernels::mma_m16n8k16_bf16(upd0, a0, dd1_b1[0], dd1_b1[1]);
            kernels::mma_m16n8k16_bf16(upd1, a1, dd1_b1[0], dd1_b1[1]);
            kernels::mma_m16n8k16_bf16(upd0, a0, dd1_b0[0], dd1_b0[1]);
            kernels::mma_m16n8k16_bf16(upd1, a1, dd1_b0[0], dd1_b0[1]);
            state_decay_add4(s[mt], ch_dec, upd0);
            state_decay_add4(s[mt + 1], ch_dec, upd1);
        }

        mbarrier_arrive(&smem.empty[st]);
    }

#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int kb = 16 * mt + gid;
        const std::size_t r0 = state_head_off + static_cast<std::size_t>(j0 + v0 + vc) * k_dk + kb;
        const std::size_t r1 =
            state_head_off + static_cast<std::size_t>(j0 + v0 + vc + 1) * k_dk + kb;
        rec_state[r0] = s[mt][0];
        rec_state[r1] = s[mt][1];
        rec_state[r0 + 8] = s[mt][2];
        rec_state[r1 + 8] = s[mt][3];
    }
}

int current_device_sms() {
    static std::atomic<int> cached_sms[32]{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 32) {
        const int v = cached_sms[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        cached_sms[dev].store(sms, std::memory_order_relaxed);
        return sms;
    }
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms;
}

template <int VTile, int Stages>
void launch_scan_ring(const __nv_bfloat16* qkv, const GdpChunkCtrl* ctrl_buf, float* rec_state,
                      __nv_bfloat16* out, int strip_tokens, int heads, int channels,
                      int num_chunks, cudaStream_t stream) {
    constexpr std::size_t k_smem = sizeof(GdpScanRingSmem<VTile, Stages>);
    auto* kernel = gdp_prefill_scan_ring_kernel<VTile, Stages>;
    kernels::set_dynamic_smem_once(kernel, k_smem);
    const dim3 scan_grid(static_cast<unsigned>(heads), static_cast<unsigned>(k_dv / VTile));
    kernel<<<scan_grid, (VTile / 8 + 1) * 32, k_smem, stream>>>(
        qkv, ctrl_buf, rec_state, out, strip_tokens, heads, channels, num_chunks);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::size_t gdp_prefill_wy_scratch_bytes(int strip_tokens, const GdpShape& shape) noexcept {
    if (strip_tokens <= 16 || shape.heads <= 0) return 0;
    const int clamped = std::min(strip_tokens, k_wy_strip_tokens);
    const std::size_t chunks = static_cast<std::size_t>((clamped + k_chunk - 1) / k_chunk);
    return math::align_up(static_cast<std::size_t>(shape.heads) * chunks * sizeof(GdpChunkCtrl),
                          std::size_t{256});
}

void gdp_prefill_wy(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                    const float* neg_exp_a, const float* dt_bias, float* rec_state_f32,
                    void* out_bf16, int tokens, const GdpShape& shape, void* scratch,
                    std::size_t scratch_bytes, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(shape.heads > 0 && shape.qk_dim == k_dk && shape.v_dim == k_dv &&
                     shape.num_updates == k_r,
                 "gdp_prefill_wy: unsupported GDP shape");
    if (tokens <= 16) {
        gdp_decode(qkv_bf16, a_bf16, b_bf16, neg_exp_a, dt_bias, rec_state_f32, out_bf16, tokens,
                   shape, true, nullptr, stream);
        return;
    }
    SEPPIA_CHECK(qkv_bf16 && a_bf16 && b_bf16 && neg_exp_a && dt_bias && rec_state_f32 && out_bf16,
                 "gdp_prefill_wy: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(qkv_bf16) & 15u) == 0u,
                 "gdp_prefill_wy: qkv_bf16 must be 16-byte aligned");

    const int max_strip = std::min(tokens, k_wy_strip_tokens);
    const std::size_t need = gdp_prefill_wy_scratch_bytes(max_strip, shape);
    SEPPIA_CHECK(scratch != nullptr && scratch_bytes >= need &&
                     ((reinterpret_cast<std::uintptr_t>(scratch) & 15u) == 0u),
                 "gdp_prefill_wy: insufficient or unaligned scratch workspace");

    auto* const ctrl_buf = static_cast<GdpChunkCtrl*>(scratch);
    const auto* const qkv_all = static_cast<const __nv_bfloat16*>(qkv_bf16);
    const auto* const a_all = static_cast<const __nv_bfloat16*>(a_bf16);
    const auto* const b_all = static_cast<const __nv_bfloat16*>(b_bf16);
    auto* const out_all = static_cast<__nv_bfloat16*>(out_bf16);

    const int heads = shape.heads;
    const int channels = shape.channels();
    const int out_dim = shape.out_dim();
    const int sms = current_device_sms();
    const bool use_stage4 = (heads * (k_dv / 16) <= sms);
    auto s = static_cast<cudaStream_t>(stream);

    for (int t0 = 0; t0 < tokens; t0 += k_wy_strip_tokens) {
        const int strip_t = std::min(k_wy_strip_tokens, tokens - t0);
        const int num_chunks = (strip_t + k_chunk - 1) / k_chunk;

        const __nv_bfloat16* const qkv_s = qkv_all + static_cast<std::size_t>(t0) * channels;
        const __nv_bfloat16* const a_s = a_all + static_cast<std::size_t>(t0) * heads;
        const __nv_bfloat16* const b_s = b_all + static_cast<std::size_t>(t0) * (k_r * heads);
        __nv_bfloat16* const out_s = out_all + static_cast<std::size_t>(t0) * out_dim;

        const dim3 prep_grid(static_cast<unsigned>(heads), static_cast<unsigned>(num_chunks));
        gdp_prefill_prepare_kernel<<<prep_grid, k_prep_threads, 0, s>>>(
            qkv_s, a_s, b_s, neg_exp_a, dt_bias, ctrl_buf, strip_t, heads, channels, num_chunks,
            shape.decay_min);
        CUDA_CHECK(cudaGetLastError());

        if (use_stage4) {
            launch_scan_ring<16, 4>(qkv_s, ctrl_buf, rec_state_f32, out_s, strip_t, heads, channels,
                                    num_chunks, s);
        } else {
            launch_scan_ring<16, 2>(qkv_s, ctrl_buf, rec_state_f32, out_s, strip_t, heads, channels,
                                    num_chunks, s);
        }
    }
}

}  // namespace seppia::models::nemochonk::kernels_nc
