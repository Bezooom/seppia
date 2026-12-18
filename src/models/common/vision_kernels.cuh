#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::vision_common {

inline constexpr int k_fa_nw = 4;
inline constexpr int k_fa_nt = k_fa_nw * 32;
inline constexpr int k_fa_br = k_fa_nw * 16;
inline constexpr int k_fa_bc = 64;

struct FloatDD {
    float hi;
    float lo;
};

__device__ __forceinline__ FloatDD dd_add(FloatDD a, FloatDD b) {
    const float s = __fadd_rn(a.hi, b.hi);
    const float v = __fsub_rn(s, a.hi);
    const float e = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, v)), __fsub_rn(b.hi, v));
    const float t = __fadd_rn(__fadd_rn(e, a.lo), b.lo);
    const float hi = __fadd_rn(s, t);
    return {hi, __fsub_rn(t, __fsub_rn(hi, s))};
}

__device__ __forceinline__ FloatDD dd_sum4(float a, float b, float c, float d) {
    return dd_add(dd_add(FloatDD{a, 0.0f}, FloatDD{b, 0.0f}),
                  dd_add(FloatDD{c, 0.0f}, FloatDD{d, 0.0f}));
}

template <int k_warps>
__device__ __forceinline__ FloatDD block_sum_dd(FloatDD v, float2* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        FloatDD other{__shfl_xor_sync(0xFFFFFFFFu, v.hi, o),
                      __shfl_xor_sync(0xFFFFFFFFu, v.lo, o)};
        v = dd_add(v, other);
    }
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = make_float2(v.hi, v.lo);
    __syncthreads();
    FloatDD total{0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < k_warps; ++w) {
        const float2 p = smem[w];
        total = dd_add(total, FloatDD{p.x, p.y});
    }
    __syncthreads();
    return total;
}

template <int k_warps>
__device__ __forceinline__ float block_max_f32(float v, float* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = 0.0f;
#pragma unroll
    for (int w = 0; w < k_warps; ++w) m = fmaxf(m, smem[w]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ void patch_position(int p, int cols, int& row, int& col) {
    const int tile = p >> 2;
    const int in = p & 3;
    row = (tile / cols) * 2 + (in >> 1);
    col = (tile % cols) * 2 + (in & 1);
}

template <int k_hidden, int k_row_threads>
__device__ __forceinline__ float4 layernorm_row4(const float* x, const float* __restrict__ w,
                                                 const float* __restrict__ b, float eps,
                                                 float2* smem, std::size_t off, int c) {
    constexpr int k_warps = k_row_threads / 32;
    const float4 v = *reinterpret_cast<const float4*>(x + off);
    const FloatDD sum = block_sum_dd<k_warps>(dd_sum4(v.x, v.y, v.z, v.w), smem);
    const float inv_n = 1.0f / static_cast<float>(k_hidden);
    const float mean_hi = __fmul_rn(sum.hi, inv_n);
    const float mean_lo = __fmul_rn(sum.lo, inv_n);
    const float d0 = __fsub_rn(__fsub_rn(v.x, mean_hi), mean_lo);
    const float d1 = __fsub_rn(__fsub_rn(v.y, mean_hi), mean_lo);
    const float d2 = __fsub_rn(__fsub_rn(v.z, mean_hi), mean_lo);
    const float d3 = __fsub_rn(__fsub_rn(v.w, mean_hi), mean_lo);
    const FloatDD vsum = block_sum_dd<k_warps>(dd_sum4(d0 * d0, d1 * d1, d2 * d2, d3 * d3), smem);
    const float var = __fadd_rn(__fmul_rn(vsum.hi, inv_n), __fmul_rn(vsum.lo, inv_n));
    const float r = rsqrtf(var + eps);
    const float4 w4 = *reinterpret_cast<const float4*>(w + c);
    const float4 b4 = *reinterpret_cast<const float4*>(b + c);
    return make_float4(fmaf(d0 * r, w4.x, b4.x), fmaf(d1 * r, w4.y, b4.y),
                       fmaf(d2 * r, w4.z, b4.z), fmaf(d3 * r, w4.w, b4.w));
}

template <int k_hidden, int k_row_threads>
__global__ void __launch_bounds__(k_row_threads)
layernorm_kernel(const float* x, const float* __restrict__ w, const float* __restrict__ b,
                 float eps, void* out, bool out_fp32) {
    __shared__ float2 smem[k_row_threads / 32];
    const int c = static_cast<int>(threadIdx.x) * 4;
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_hidden + c;
    const float4 y = layernorm_row4<k_hidden, k_row_threads>(x, w, b, eps, smem, off, c);
    if (out_fp32) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + off) = y;
    } else {
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + off) =
            make_uint2(pack_bf16x2(y.x, y.y), pack_bf16x2(y.z, y.w));
    }
}

template <bool k_is_fp8, int k_weight_group, int k_threads>
__global__ void __launch_bounds__(k_threads)
dequant_8bit_kernel(const void* __restrict__ w_q, const float* __restrict__ scales, int rows,
                    int cols, uint16_t* __restrict__ out_bf16) {
    const int vecs_per_group = k_weight_group >> 4;
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_q);
    auto* dst = reinterpret_cast<uint4*>(out_bf16);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const float s = scales[idx / static_cast<std::size_t>(vecs_per_group)];
        const uint4 raw = src[idx];
        float f[16];
        if constexpr (k_is_fp8) {
            fp8x::unpack_e4m3x16(raw, f);
        } else {
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t u = words[w];
                f[w * 4 + 0] = static_cast<float>(static_cast<int8_t>(u & 0xFFu));
                f[w * 4 + 1] = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu));
                f[w * 4 + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
                f[w * 4 + 3] = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
            }
        }
        dst[idx * 2 + 0] = make_uint4(pack_bf16x2(f[0] * s, f[1] * s),
                                      pack_bf16x2(f[2] * s, f[3] * s),
                                      pack_bf16x2(f[4] * s, f[5] * s),
                                      pack_bf16x2(f[6] * s, f[7] * s));
        dst[idx * 2 + 1] = make_uint4(pack_bf16x2(f[8] * s, f[9] * s),
                                      pack_bf16x2(f[10] * s, f[11] * s),
                                      pack_bf16x2(f[12] * s, f[13] * s),
                                      pack_bf16x2(f[14] * s, f[15] * s));
    }
}

template <class Traits>
struct FaSmem {
    uint16_t k[2][k_fa_bc * Traits::k_fa_stride];
    uint16_t v[2][k_fa_bc * Traits::k_fa_stride];
};

template <class Traits, int k_nt = k_fa_nt>
__device__ __forceinline__ void fa_issue_tile(uint16_t* dst, const uint16_t* src_head,
                                              int seq_valid, int j0, int tid) {
    constexpr int k_dch = Traits::k_head_dim_pad / 8;
    constexpr int k_total = k_fa_bc * k_dch;
#pragma unroll
    for (int id = tid; id < k_total; id += k_nt) {
        const int row = id / k_dch;
        const int ch = id - row * k_dch;
        const int j = j0 + row;
        const int bytes = (j < seq_valid) ? 16 : 0;
        const uint16_t* src = src_head +
                              static_cast<std::size_t>(min(j, seq_valid - 1)) *
                                  Traits::k_head_dim_pad +
                              ch * 8;
        cp_async16(dst + Traits::smem_off(row, ch), src, bytes);
    }
}

template <class Traits, int k_nw = k_fa_nw>
__global__ void __launch_bounds__(k_nw * 32, k_nw >= 8 ? 1 : 2)
flash_attention_kernel(const uint16_t* __restrict__ q_all, const uint16_t* __restrict__ k_all,
                       const uint16_t* __restrict__ v_all, int seq_valid, int seq_padded,
                       uint16_t* __restrict__ out) {
    static_assert(k_nw == 4 || k_nw == 8);
    static_assert(sizeof(FaSmem<Traits>) <= 49152);
    constexpr int k_nt = k_nw * 32;
    constexpr int k_br = k_nw * 16;
    constexpr int k_dch = Traits::k_head_dim_pad / 8;
    constexpr int k_o_tiles = Traits::k_head_dim / 8;

    __shared__ FaSmem<Traits> s;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = static_cast<int>(blockIdx.y);
    const int q0 = static_cast<int>(blockIdx.x) * k_br;

    const std::size_t head_off =
        static_cast<std::size_t>(head) * seq_padded * Traits::k_head_dim_pad;
    const uint16_t* q_head = q_all + head_off;
    const uint16_t* k_head = k_all + head_off;
    const uint16_t* v_head = v_all + head_off;

    fa_issue_tile<Traits, k_nt>(s.k[0], q_head, seq_valid, q0, tid);
    if constexpr (k_nw == 8) {
        fa_issue_tile<Traits, k_nt>(s.v[0], q_head, seq_valid, q0 + k_fa_bc, tid);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t qf[k_dch / 2][4];
    const uint16_t* q_smem = (k_nw == 8 && warp >= 4) ? s.v[0] : s.k[0];
    const int q_r = (warp & 3) * 16 + (lane & 15);
#pragma unroll
    for (int kk = 0; kk < k_dch / 2; ++kk) {
        ldmatrix_x4(qf[kk], &q_smem[Traits::smem_off(q_r, kk * 2 + (lane >> 4))]);
    }
    __syncthreads();

    float o[k_o_tiles][4];
#pragma unroll
    for (int di = 0; di < k_o_tiles; ++di) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;
    float row_m[2] = {-INFINITY, -INFINITY};
    float row_l[2] = {0.0f, 0.0f};

    const int ntiles = (seq_valid + k_fa_bc - 1) / k_fa_bc;
    fa_issue_tile<Traits, k_nt>(s.k[0], k_head, seq_valid, 0, tid);
    fa_issue_tile<Traits, k_nt>(s.v[0], v_head, seq_valid, 0, tid);
    cp_async_commit();

    const int t4 = lane & 3;
    for (int tile = 0; tile < ntiles; ++tile) {
        const int stage = tile & 1;
        const int next = stage ^ 1;
        if (tile + 1 < ntiles) {
            const int j_next = (tile + 1) * k_fa_bc;
            fa_issue_tile<Traits, k_nt>(s.k[next], k_head, seq_valid, j_next, tid);
            fa_issue_tile<Traits, k_nt>(s.v[next], v_head, seq_valid, j_next, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float sc[k_fa_bc / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_fa_bc / 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
        }

#pragma unroll
        for (int kk = 0; kk < k_dch / 2; ++kk) {
#pragma unroll
            for (int np = 0; np < k_fa_bc / 16; ++np) {
                uint32_t kb[4];
                // Maps lanes 0..31 to two 8x16 K tiles matching mma.m16n8k16.row.col B layout.
                ldmatrix_x4(kb, &s.k[stage][Traits::smem_off(
                                    np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                    kk * 2 + ((lane >> 3) & 1))]);
                mma_m16n8k16_bf16(sc[2 * np], qf[kk], kb[0], kb[1]);
                mma_m16n8k16_bf16(sc[2 * np + 1], qf[kk], kb[2], kb[3]);
            }
        }

        const int j0 = tile * k_fa_bc;
        const bool partial = (j0 + k_fa_bc > seq_valid);
        float m_tile[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < k_fa_bc / 8; ++nt) {
            sc[nt][0] *= Traits::k_scale_log2;
            sc[nt][1] *= Traits::k_scale_log2;
            sc[nt][2] *= Traits::k_scale_log2;
            sc[nt][3] *= Traits::k_scale_log2;
            if (partial) {
                const int col0 = j0 + nt * 8 + t4 * 2;
                if (col0 >= seq_valid) {
                    sc[nt][0] = -INFINITY;
                    sc[nt][2] = -INFINITY;
                }
                if (col0 + 1 >= seq_valid) {
                    sc[nt][1] = -INFINITY;
                    sc[nt][3] = -INFINITY;
                }
            }
            m_tile[0] = fmaxf(m_tile[0], fmaxf(sc[nt][0], sc[nt][1]));
            m_tile[1] = fmaxf(m_tile[1], fmaxf(sc[nt][2], sc[nt][3]));
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xFFFFFFFFu, m_tile[r], 1));
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xFFFFFFFFu, m_tile[r], 2));
        }

        const float m_new0 = tile == 0 ? m_tile[0] : fmaxf(row_m[0], m_tile[0]);
        const float m_new1 = tile == 0 ? m_tile[1] : fmaxf(row_m[1], m_tile[1]);
        if (tile > 0) {
            const float a0 = exp2f(row_m[0] - m_new0);
            const float a1 = exp2f(row_m[1] - m_new1);
            row_l[0] *= a0;
            row_l[1] *= a1;
#pragma unroll
            for (int di = 0; di < k_o_tiles; ++di) {
                o[di][0] *= a0;
                o[di][1] *= a0;
                o[di][2] *= a1;
                o[di][3] *= a1;
            }
        }
        row_m[0] = m_new0;
        row_m[1] = m_new1;

        uint32_t pa[k_fa_bc / 16][4];
        float l_tile[2] = {0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < k_fa_bc / 16; ++kk) {
            const float p00 = exp2f(sc[2 * kk][0] - m_new0);
            const float p01 = exp2f(sc[2 * kk][1] - m_new0);
            const float p02 = exp2f(sc[2 * kk][2] - m_new1);
            const float p03 = exp2f(sc[2 * kk][3] - m_new1);
            const float p10 = exp2f(sc[2 * kk + 1][0] - m_new0);
            const float p11 = exp2f(sc[2 * kk + 1][1] - m_new0);
            const float p12 = exp2f(sc[2 * kk + 1][2] - m_new1);
            const float p13 = exp2f(sc[2 * kk + 1][3] - m_new1);
            l_tile[0] += (p00 + p01) + (p10 + p11);
            l_tile[1] += (p02 + p03) + (p12 + p13);
            pa[kk][0] = pack_bf16x2(p00, p01);
            pa[kk][1] = pack_bf16x2(p02, p03);
            pa[kk][2] = pack_bf16x2(p10, p11);
            pa[kk][3] = pack_bf16x2(p12, p13);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            l_tile[r] += __shfl_xor_sync(0xFFFFFFFFu, l_tile[r], 1);
            l_tile[r] += __shfl_xor_sync(0xFFFFFFFFu, l_tile[r], 2);
            row_l[r] += l_tile[r];
        }

#pragma unroll
        for (int kk = 0; kk < k_fa_bc / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < k_dch / 2; ++dp) {
                uint32_t vb[4];
                ldmatrix_x4_trans(
                    vb, &s.v[stage][Traits::smem_off(kk * 16 + (lane & 15), dp * 2 + (lane >> 4))]);
                mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                if (2 * dp + 1 < k_o_tiles) {
                    mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / row_l[0];
    const float inv1 = 1.0f / row_l[1];
    const int gr0 = q0 + warp * 16 + (lane >> 2);
    const int gr1 = gr0 + 8;
    const int h_col = head * Traits::k_head_dim + t4 * 2;
#pragma unroll
    for (int di = 0; di < k_o_tiles; ++di) {
        const int col = h_col + di * 8;
        if (gr0 < seq_padded) {
            *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(gr0) * Traits::k_hidden +
                                         col) =
                gr0 < seq_valid ? pack_bf16x2(o[di][0] * inv0, o[di][1] * inv0) : 0u;
        }
        if (gr1 < seq_padded) {
            *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(gr1) * Traits::k_hidden +
                                         col) =
                gr1 < seq_valid ? pack_bf16x2(o[di][2] * inv1, o[di][3] * inv1) : 0u;
        }
    }
}

}
