#pragma once

#include "kernels/attn/kv_codec.cuh"
#include "seppia/kv.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_seal_sink = kv::k_seal_sink_tokens;
inline constexpr int k_seal_ring = kv::k_seal_ring_tokens;
inline constexpr int k_seal_eff_tail = kv::k_seal_eff_tail_tokens;
inline constexpr int k_seal_delta = kv::k_seal_distance_tokens;
inline constexpr int k_seal_blk = kv::k_seal_block_tokens;
inline constexpr int k_seal_aux_bytes = 144;
inline constexpr float k_seal_sigma_c = 2.0f;

inline constexpr uint64_t k_seal_sign_lo = 0x2638575833613CF3ULL;
inline constexpr uint64_t k_seal_sign_hi = 0x1D8EB24658C92DBFULL;

static __constant__ const uint16_t k_cptc10_tab64_f16_c[64] = {
    0x46C0u, 0x4600u, 0x45A0u, 0x4560u, 0x4520u, 0x44E0u, 0x44C0u, 0x44A0u,
    0x4480u, 0x4460u, 0x4440u, 0x4420u, 0x43E0u, 0x43A0u, 0x4380u, 0x4340u,
    0x4300u, 0x42E0u, 0x42A0u, 0x4280u, 0x4260u, 0x4220u, 0x4200u, 0x41C0u,
    0x41A0u, 0x4180u, 0x4160u, 0x4140u, 0x4100u, 0x40E0u, 0x40C0u, 0x40A0u,
    0x4080u, 0x4040u, 0x4020u, 0x4000u, 0x3FA0u, 0x3F60u, 0x3F20u, 0x3EC0u,
    0x3E80u, 0x3E40u, 0x3DE0u, 0x3DA0u, 0x3D60u, 0x3D20u, 0x3CE0u, 0x3C80u,
    0x3C40u, 0x3C00u, 0x3B80u, 0x3B00u, 0x3A40u, 0x39C0u, 0x3940u, 0x38C0u,
    0x3800u, 0x3700u, 0x3600u, 0x3500u, 0x3300u, 0x3100u, 0x2C00u, 0x0000u,
};

__device__ __forceinline__ uint16_t cptc10_f16(uint32_t w) {
    const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
    const uint32_t h = x0 + x1;
    if (h < 64u) return k_cptc10_tab64_f16_c[h];
    return static_cast<uint16_t>(k_cptc10_tab64_f16_c[126u - h] | 0x8000u);
}

__device__ __forceinline__ float seal_sign(int d) {
    const uint64_t mask = (d < 64) ? k_seal_sign_lo : k_seal_sign_hi;
    return ((mask >> (d & 63)) & 1ULL) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void rotate_seal(float (&x)[4], int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= seal_sign(4 * lane + e) * k_rsqrt_d;
    fwht128(x, lane);
}

__device__ __forceinline__ void unrotate_seal(float (&x)[4], int lane) {
    fwht128(x, lane);
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= seal_sign(4 * lane + e) * k_rsqrt_d;
}

__device__ __forceinline__ int seal_boundary_dev(int tokens) {
    if (tokens < k_seal_sink + k_seal_eff_tail) {
        return tokens < k_seal_sink ? (tokens > 0 ? tokens : 0) : k_seal_sink;
    }
    const int stage = ((tokens + k_seal_blk - 1) / k_seal_blk) * k_seal_blk;
    return stage - k_seal_eff_tail;
}

template <int B_K, int B_V>
struct SealTag {
    static constexpr int k_bk = B_K;
    static constexpr int k_bv = B_V;
    static constexpr std::size_t k_key_block_bytes = static_cast<std::size_t>(B_K * 256 + 32);
    static constexpr std::size_t k_val_block_bytes = static_cast<std::size_t>(B_V * 256 + 32);
    static constexpr std::size_t k_aux_block_bytes = static_cast<std::size_t>(k_seal_aux_bytes);
};

template <class Fn>
inline void dispatch_seal_format(kv::Format fmt, Fn&& fn) {
    switch (fmt) {
        case kv::Format::seal4:  fn(SealTag<4, 4>{}); return;
        case kv::Format::seal42: fn(SealTag<4, 2>{}); return;
        case kv::Format::seal3:  fn(SealTag<3, 3>{}); return;
        case kv::Format::seal2:  fn(SealTag<2, 2>{}); return;
        default: SEPPIA_CHECK(false, "attn: not a sealed KV format");
    }
}

inline constexpr int k_seal_lut_entries = 1024;
inline constexpr int k_seal_lut_bytes = k_seal_lut_entries * 2;

__device__ __forceinline__ void fill_seal_lut(uint16_t* s_lut, int tid, int nt) {
    for (int w = tid; w < k_seal_lut_entries; w += nt) {
        s_lut[w] = cptc10_f16(static_cast<uint32_t>(w));
    }
}

__device__ __forceinline__ uint16_t read_seal_lut(const uint16_t* s_lut, uint32_t w) {
    return s_lut[w];
}

__device__ __forceinline__ void decode_seal_half_aux(const char* __restrict__ aux_half, int kv,
                                                     int lane, float (&mu)[4]) {
    const uint32_t u_pack =
        __ldg(reinterpret_cast<const uint16_t*>(aux_half + kv * 64 + 2 * lane));
    const float m_val =
        bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(aux_half + 128 + kv * 2)));
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mu[e] = m_val * static_cast<float>(static_cast<int>((u_pack >> (4 * e)) & 0xFu) - 8);
    }
}

template <int B>
__device__ __forceinline__ uint32_t extract_w10(uint32_t s0, uint32_t s1, uint32_t s2, int rel) {
    if constexpr (B == 2) {
        (void)s2;
        return __funnelshift_r(s0, s1, rel) & 0x3FFu;
    } else {
        const uint32_t lo = (rel < 32) ? s0 : s1;
        const uint32_t hi = (rel < 32) ? s1 : s2;
        return __funnelshift_r(lo, hi, rel & 31) & 0x3FFu;
    }
}

template <int B>
__device__ __forceinline__ uint32_t select_cptc_word(const uint32_t (&w)[B], int idx) {
    if constexpr (B == 2) {
        return (idx & 1) ? w[1] : w[0];
    } else if constexpr (B == 3) {
        return (idx == 0) ? w[0] : ((idx == 1) ? w[1] : w[2]);
    } else {
        return (idx < 2) ? ((idx == 0) ? w[0] : w[1]) : ((idx == 2) ? w[2] : w[3]);
    }
}

template <int B>
__device__ __forceinline__ void decode_cptc_slice(const uint32_t (&w0)[B], const uint32_t (&w1)[B],
                                                  int ks, const uint16_t* s_lut, int lane,
                                                  uint32_t (&a)[4]) {
    const int base_lane = lane & ~3;
    const int t4 = lane & 3;
    constexpr int k_nw_tok = 4 * B;
    const int word0 = (B * 16 * ks) >> 5;
    const int wi0 = word0;
    const int wi1 = (word0 + 1) % k_nw_tok;
    const int wi2 = (word0 + 2) % k_nw_tok;

    const uint32_t k0_s0 =
        __shfl_sync(0xFFFFFFFFu, select_cptc_word<B>(w0, wi0 % B), base_lane | (wi0 / B));
    const uint32_t k0_s1 =
        __shfl_sync(0xFFFFFFFFu, select_cptc_word<B>(w0, wi1 % B), base_lane | (wi1 / B));
    const uint32_t k1_s0 =
        __shfl_sync(0xFFFFFFFFu, select_cptc_word<B>(w1, wi0 % B), base_lane | (wi0 / B));
    const uint32_t k1_s1 =
        __shfl_sync(0xFFFFFFFFu, select_cptc_word<B>(w1, wi1 % B), base_lane | (wi1 / B));
    uint32_t k0_s2 = 0u;
    uint32_t k1_s2 = 0u;
    if constexpr (B >= 3) {
        k0_s2 = __shfl_sync(0xFFFFFFFFu, select_cptc_word<B>(w0, wi2 % B), base_lane | (wi2 / B));
        k1_s2 = __shfl_sync(0xFFFFFFFFu, select_cptc_word<B>(w1, wi2 % B), base_lane | (wi2 / B));
    }

    const int rel_base = (B * 16 * ks) - (32 * word0);
    const int r0 = rel_base + B * (2 * t4);
    const int r1 = rel_base + B * (2 * t4 + 1);
    const int r2 = rel_base + B * (2 * t4 + 8);
    const int r3 = rel_base + B * (2 * t4 + 9);

    auto pack2 = [&](uint32_t s0, uint32_t s1, uint32_t s2, int ra, int rb) -> uint32_t {
        const uint16_t ha = read_seal_lut(s_lut, extract_w10<B>(s0, s1, s2, ra));
        const uint16_t hb = read_seal_lut(s_lut, extract_w10<B>(s0, s1, s2, rb));
        return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
    };

    a[0] = pack2(k0_s0, k0_s1, k0_s2, r0, r1);
    a[1] = pack2(k1_s0, k1_s1, k1_s2, r0, r1);
    a[2] = pack2(k0_s0, k0_s1, k0_s2, r2, r3);
    a[3] = pack2(k1_s0, k1_s1, k1_s2, r2, r3);
}

template <int B, l2::Evict E>
__device__ __forceinline__ void load_cptc_words(const char* blk, uint32_t (&w0)[B],
                                                uint32_t (&w1)[B], int lane, uint64_t pol) {
    if constexpr (B == 4) {
        const uint4 u0 = ld_blk16<true, E>(blk + 16 * lane, pol);
        const uint4 u1 = ld_blk16<true, E>(blk + 512 + 16 * lane, pol);
        w0[0] = u0.x; w0[1] = u0.y; w0[2] = u0.z; w0[3] = u0.w;
        w1[0] = u1.x; w1[1] = u1.y; w1[2] = u1.z; w1[3] = u1.w;
    } else if constexpr (B == 3) {
        const int off0 = 12 * lane;
        const int off1 = 384 + 12 * lane;
        w0[0] = ld_blk4<true, E>(blk + off0 + 0, pol);
        w0[1] = ld_blk4<true, E>(blk + off0 + 4, pol);
        w0[2] = ld_blk4<true, E>(blk + off0 + 8, pol);
        w1[0] = ld_blk4<true, E>(blk + off1 + 0, pol);
        w1[1] = ld_blk4<true, E>(blk + off1 + 4, pol);
        w1[2] = ld_blk4<true, E>(blk + off1 + 8, pol);
    } else {
        const uint2 u0 = ld_blk8<true, E>(blk + 8 * lane, pol);
        const uint2 u1 = ld_blk8<true, E>(blk + 256 + 8 * lane, pol);
        w0[0] = u0.x; w0[1] = u0.y;
        w1[0] = u1.x; w1[1] = u1.y;
    }
}

template <int B>
__device__ __forceinline__ uint32_t load_cptc_scales(const char* blk, int lane) {
    const int gid = lane >> 2;
    const auto* const sc = reinterpret_cast<const uint16_t*>(blk + B * 256);
    const uint16_t s0 = __ldg(sc + gid);
    const uint16_t s1 = __ldg(sc + gid + 8);
    return static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 16);
}

template <int B, l2::Evict E>
__device__ __forceinline__ void load_cptc_half_blk(const char* blk, uint32_t (&w0)[B],
                                                   uint32_t (&w1)[B], uint32_t& sc_pair, int lane,
                                                   uint64_t pol) {
    load_cptc_words<B, E>(blk, w0, w1, lane, pol);
    sc_pair = load_cptc_scales<B>(blk, lane);
}

template <int Ntn>
struct SealSoft {
    float acc[8][Ntn][4];
    float m[Ntn][2];
    float l[Ntn][2];

    __device__ __forceinline__ void init() {
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                m[nn][h] = k_neg_init;
                l[nn][h] = 0.0f;
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[dt][nn][v] = 0.0f;
        }
    }

    __device__ __forceinline__ void update_max(const float (&s)[Ntn][4]) {
        bool grow = false;
        float fac[Ntn][2];
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mx = fmaxf(s[nn][h], s[nn][h + 2]);
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
                const float mn = fmaxf(m[nn][h], mx);
                fac[nn][h] = ex2_approx_ftz(m[nn][h] - mn);
                grow |= (mn > m[nn][h]);
                m[nn][h] = mn;
                l[nn][h] *= fac[nn][h];
            }
        }
        if (__any_sync(0xFFFFFFFFu, grow)) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < Ntn; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) acc[dt][nn][v] *= fac[nn][v & 1];
        }
    }

    __device__ __forceinline__ void exp_weights_scaled(const float (&s)[Ntn][4], float av0,
                                                       float av1, uint32_t (&pb)[Ntn][2],
                                                       float (&pj)[Ntn][2]) {
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            const float p0 = ex2_approx_ftz(s[nn][0] - m[nn][0]);
            const float p1 = ex2_approx_ftz(s[nn][1] - m[nn][1]);
            const float p2 = ex2_approx_ftz(s[nn][2] - m[nn][0]);
            const float p3 = ex2_approx_ftz(s[nn][3] - m[nn][1]);
            l[nn][0] += p0 + p2;
            l[nn][1] += p1 + p3;
            float b0 = p0 + p2;
            float b1 = p1 + p3;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, o);
                b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, o);
            }
            pj[nn][0] = b0;
            pj[nn][1] = b1;
            pb[nn][0] = movmatrix_x1(pack_f16x2(p0 * av0, p1 * av0));
            pb[nn][1] = movmatrix_x1(pack_f16x2(p2 * av1, p3 * av1));
        }
    }
};

template <int B_K, int B_V, int Ntn, l2::Evict Evict, class QFragFn, class FixFn>
__device__ __forceinline__ void attend_seal_block_direct(
    const char* kb, const char* vb, const char* ab, uint64_t pol, const __half* qh_base, int qhs,
    int n_qrows, float* s_dot_k, const uint16_t* s_lut, QFragFn&& qfrag, FixFn&& fix,
    SealSoft<Ntn>& st, int lane) {
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const uint32_t uk = __ldg(reinterpret_cast<const uint16_t*>(ab + 2 * lane));
    const float mk = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ab + 128)));

    float muk[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int u = static_cast<int>((uk >> (4 * e)) & 0xFu);
        muk[e] = mk * static_cast<float>(u - 8);
    }
#pragma unroll 1
    for (int row = 0; row < n_qrows; ++row) {
        const uint2 qv = *reinterpret_cast<const uint2*>(qh_base + row * qhs + 4 * lane);
        const float2 q01 = unpack_f16x2(qv.x);
        const float2 q23 = unpack_f16x2(qv.y);
        float d = fmaf(q01.x, muk[0], fmaf(q01.y, muk[1], fmaf(q23.x, muk[2], q23.y * muk[3])));
        d = warp_reduce_sum(d);
        if (lane == 0) s_dot_k[row] = d;
    }
    __syncwarp();

    uint32_t k0[B_K], k1[B_K];
    load_cptc_words<B_K, Evict>(kb, k0, k1, lane, pol);

    float s[Ntn][4];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) s[nn][0] = s[nn][1] = s[nn][2] = s[nn][3] = 0.0f;
#pragma unroll
    for (int ksl = 0; ksl < 8; ++ksl) {
        uint32_t a[4];
        decode_cptc_slice<B_K>(k0, k1, ksl, s_lut, lane, a);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(s[nn], a, qfrag(nn, ksl, 0), qfrag(nn, ksl, 1));
        }
    }

    const uint32_t ks = load_cptc_scales<B_K>(kb, lane);
    const float ak0 = bf16_bits_to_f32(static_cast<uint16_t>(ks & 0xFFFFu));
    const float ak1 = bf16_bits_to_f32(static_cast<uint16_t>(ks >> 16));
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int key = gid + (v >> 1) * 8;
            const int row = 8 * nn + 2 * t4 + (v & 1);
            const float ak = (v >> 1) ? ak1 : ak0;
            const float dot_k = (row < n_qrows) ? s_dot_k[row] : 0.0f;
            const float sc = fmaf(ak, s[nn][v], dot_k) * k_q_scale;
            s[nn][v] = fix(key, row, sc);
        }
    }

    st.update_max(s);

    const uint32_t vs = load_cptc_scales<B_V>(vb, lane);
    const float av0 = bf16_bits_to_f32(static_cast<uint16_t>(vs & 0xFFFFu));
    const float av1 = bf16_bits_to_f32(static_cast<uint16_t>(vs >> 16));
    uint32_t pb[Ntn][2];
    float pj[Ntn][2];
    st.exp_weights_scaled(s, av0, av1, pb, pj);

    uint32_t v0[B_V], v1[B_V];
    load_cptc_words<B_V, Evict>(vb, v0, v1, lane, pol);
    const uint32_t uv_lane = __ldg(reinterpret_cast<const uint16_t*>(ab + 64 + 2 * lane));

    const float mv = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ab + 130)));
    const int uv_nib_sh = 4 * (gid & 3);
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        uint32_t raw[4];
        decode_cptc_slice<B_V>(v0, v1, dt, s_lut, lane, raw);
        uint32_t av[4];
        av[0] = movmatrix_x1(raw[0]);
        av[1] = movmatrix_x1(raw[2]);
        av[2] = movmatrix_x1(raw[1]);
        av[3] = movmatrix_x1(raw[3]);
        const uint32_t uv0_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * dt + (gid >> 2));
        const uint32_t uv1_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * dt + 2 + (gid >> 2));
        const float muv0 = mv * static_cast<float>(static_cast<int>((uv0_w >> uv_nib_sh) & 0xFu) - 8);
        const float muv1 = mv * static_cast<float>(static_cast<int>((uv1_w >> uv_nib_sh) & 0xFu) - 8);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(st.acc[dt][nn], av, pb[nn][0], pb[nn][1]);
            st.acc[dt][nn][0] = fmaf(pj[nn][0], muv0, st.acc[dt][nn][0]);
            st.acc[dt][nn][1] = fmaf(pj[nn][1], muv0, st.acc[dt][nn][1]);
            st.acc[dt][nn][2] = fmaf(pj[nn][0], muv1, st.acc[dt][nn][2]);
            st.acc[dt][nn][3] = fmaf(pj[nn][1], muv1, st.acc[dt][nn][3]);
        }
    }
}

template <int Ntn, class QFragFn, class FixFn>
__device__ __forceinline__ void attend_bf16_block(const uint16_t* k_blk, const uint16_t* v_blk,
                                                  int valid_keys, QFragFn&& qfrag, FixFn&& fix,
                                                  SealSoft<Ntn>& st, int lane) {
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const bool v0 = (gid < valid_keys);
    const bool v1 = (gid + 8 < valid_keys);

    float s[Ntn][4];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) s[nn][0] = s[nn][1] = s[nn][2] = s[nn][3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int off_a = 16 * ks + 2 * t4;
        const int off_b = off_a + 8;
        uint32_t a[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            a[0] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(k_blk + gid * k_d + off_a));
            a[2] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(k_blk + gid * k_d + off_b));
        }
        if (v1) {
            a[1] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(k_blk + (gid + 8) * k_d + off_a));
            a[3] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(k_blk + (gid + 8) * k_d + off_b));
        }
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(s[nn], a, qfrag(nn, ks, 0), qfrag(nn, ks, 1));
        }
    }

#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int key = gid + (v >> 1) * 8;
            const int row = 8 * nn + 2 * t4 + (v & 1);
            s[nn][v] = fix(key, row, s[nn][v] * k_q_scale);
        }
    }

    st.update_max(s);

    uint32_t pb[Ntn][2];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
        const float p0 = ex2_approx_ftz(s[nn][0] - st.m[nn][0]);
        const float p1 = ex2_approx_ftz(s[nn][1] - st.m[nn][1]);
        const float p2 = ex2_approx_ftz(s[nn][2] - st.m[nn][0]);
        const float p3 = ex2_approx_ftz(s[nn][3] - st.m[nn][1]);
        st.l[nn][0] += p0 + p2;
        st.l[nn][1] += p1 + p3;
        pb[nn][0] = movmatrix_x1(pack_f16x2(p0, p1));
        pb[nn][1] = movmatrix_x1(pack_f16x2(p2, p3));
    }

#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int off_a = 16 * dt + 2 * t4;
        const int off_b = off_a + 8;
        uint32_t raw[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            raw[0] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(v_blk + gid * k_d + off_a));
            raw[2] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(v_blk + gid * k_d + off_b));
        }
        if (v1) {
            raw[1] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(v_blk + (gid + 8) * k_d + off_a));
            raw[3] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(v_blk + (gid + 8) * k_d + off_b));
        }
        uint32_t av[4];
        av[0] = movmatrix_x1(raw[0]);
        av[1] = movmatrix_x1(raw[2]);
        av[2] = movmatrix_x1(raw[1]);
        av[3] = movmatrix_x1(raw[3]);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(st.acc[dt][nn], av, pb[nn][0], pb[nn][1]);
        }
    }
}

template <class GateFn>
__device__ __forceinline__ void write_seal_row(float (&x)[4], __nv_bfloat16* out,
                                               GateFn&& gate_logit, int lane) {
    unrotate_seal(x, lane);
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int dim = 4 * lane + e;
        y[e] = round_bf16(x[e]) * sigmoid_fast(gate_logit(dim));
    }
    reinterpret_cast<uint2*>(out)[lane] = make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
}

template <int B>
struct ViterbiWarpSmem {
    static constexpr int k_ns = 1 << (10 - B);
    static constexpr int k_bp_row_bytes = (B == 4) ? 32 : 64;
    static constexpr int k_cost_off = 0;
    static constexpr int k_z_off = k_cost_off + 2 * k_ns * 4;
    static constexpr int k_bp_off = k_z_off + (B == 2 ? 0 : 128 * 4);
    static constexpr int k_bytes = k_bp_off + 128 * k_bp_row_bytes;
};

template <int SmemRows>
__device__ __host__ constexpr int seal_viterbi_b2_smem_bytes() {
    static_assert(SmemRows >= 16 && SmemRows <= 128 && (SmemRows % 16) == 0);
    return 2 * 256 * 4 + SmemRows * 64;
}

static_assert(ViterbiWarpSmem<2>::k_bytes == seal_viterbi_b2_smem_bytes<128>());

__device__ __forceinline__ void seal_precompute_cb_f32_b2(float (&cb_f)[32], int lane) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t base = static_cast<uint32_t>((lane + 32 * k) << 2);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            cb_f[4 * k + p] = __half2float(__ushort_as_half(cptc10_f16(base | static_cast<uint32_t>(p))));
        }
    }
}

template <bool WantBp>
__device__ __forceinline__ uint32_t seal_dp_step_b2(const float* __restrict__ cur_cost,
                                                    float* __restrict__ nxt_cost,
                                                    const float (&cb_f)[32], float zd, int off_e,
                                                    int off_o, int lane) {
    // Double-buffered cur_cost/nxt_cost eliminates the mid-step barrier (1 __syncwarp per step).
    const float4 ce = *reinterpret_cast<const float4*>(cur_cost + off_e);
    const float4 co = *reinterpret_cast<const float4*>(cur_cost + off_o);
    uint32_t bp_pack = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 cur = (k & 1) ? co : ce;
        const float d0 = zd - cb_f[4 * k + 0];
        const float d1 = zd - cb_f[4 * k + 1];
        const float d2 = zd - cb_f[4 * k + 2];
        const float d3 = zd - cb_f[4 * k + 3];
        const float c0 = fmaf(d0, d0, cur.x);
        const float c1 = fmaf(d1, d1, cur.y);
        const float c2 = fmaf(d2, d2, cur.z);
        const float c3 = fmaf(d3, d3, cur.w);
        const float m01 = fminf(c0, c1);
        const float m23 = fminf(c2, c3);
        nxt_cost[lane + 32 * k] = fminf(m01, m23);
        if constexpr (WantBp) {
            const uint32_t best_p = (m23 < m01) ? ((c3 < c2) ? 3u : 2u) : ((c1 < c0) ? 1u : 0u);
            bp_pack |= (best_p << (2 * k));
        }
    }
    __syncwarp();
    return bp_pack;
}

__device__ __forceinline__ int seal_viterbi_b2_warmup(const float (&z_lane)[4],
                                                      const float (&cb_f)[32], float* cost0,
                                                      float* cost1, uint32_t* bp32, int off_e,
                                                      int off_o, int lane) {
#pragma unroll
    for (int k = 0; k < 8; ++k) cost0[lane + 32 * k] = 0.0f;
    __syncwarp();

#pragma unroll 1
    for (int g4 = 29; g4 < 32; ++g4) {
        (void)seal_dp_step_b2<false>(cost0, cost1, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[0], g4), off_e, off_o, lane);
        (void)seal_dp_step_b2<false>(cost1, cost0, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[1], g4), off_e, off_o, lane);
        (void)seal_dp_step_b2<false>(cost0, cost1, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[2], g4), off_e, off_o, lane);
        (void)seal_dp_step_b2<false>(cost1, cost0, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[3], g4), off_e, off_o, lane);
    }
#pragma unroll 1
    for (int g4 = 0; g4 < 3; ++g4) {
        const uint32_t b0 = seal_dp_step_b2<true>(cost0, cost1, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[0], g4), off_e, off_o, lane);
        const uint32_t b1 = seal_dp_step_b2<true>(cost1, cost0, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[1], g4), off_e, off_o, lane);
        bp32[(2 * g4 + 0) * 32 + lane] = b0 | (b1 << 16);
        const uint32_t b2 = seal_dp_step_b2<true>(cost0, cost1, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[2], g4), off_e, off_o, lane);
        const uint32_t b3 = seal_dp_step_b2<true>(cost1, cost0, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[3], g4), off_e, off_o, lane);
        bp32[(2 * g4 + 1) * 32 + lane] = b2 | (b3 << 16);
    }
    __syncwarp();

    float best_end = 1e30f;
    int best_s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int s = lane + 32 * k;
        const float c = cost0[s];
        if (c < best_end) {
            best_end = c;
            best_s = s;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_end, o);
        const int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, o);
        if (oc < best_end || (oc == best_end && os < best_s)) {
            best_end = oc;
            best_s = os;
        }
    }

    int s_init = best_s;
    if (lane == 0) {
        for (int step = 11; step >= 0; --step) {
            const uint32_t w = bp32[(step >> 1) * 32 + (s_init & 31)];
            const uint32_t h16 = (step & 1) ? (w >> 16) : (w & 0xFFFFu);
            const uint32_t p = (h16 >> (2 * (s_init >> 5))) & 0x3u;
            s_init = ((s_init << 2) | static_cast<int>(p)) & 255;
        }
    }
    return __shfl_sync(0xFFFFFFFFu, s_init, 0);
}

template <int SmemRows>
__device__ __forceinline__ void seal_viterbi_b2_forward_smem(const float (&z_lane)[4],
                                                             const float (&cb_f)[32], float* cost0,
                                                             float* cost1, uint32_t* bp32,
                                                             int s_init, int off_e, int off_o,
                                                             int lane) {
    constexpr int k_smem_g4 = SmemRows / 4;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int s = lane + 32 * k;
        cost0[s] = (s == s_init) ? 0.0f : 1e30f;
    }
    __syncwarp();

#pragma unroll 1
    for (int g4 = 0; g4 < k_smem_g4; ++g4) {
        const uint32_t b0 = seal_dp_step_b2<true>(cost0, cost1, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[0], g4), off_e, off_o, lane);
        const uint32_t b1 = seal_dp_step_b2<true>(cost1, cost0, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[1], g4), off_e, off_o, lane);
        bp32[(2 * g4 + 0) * 32 + lane] = b0 | (b1 << 16);
        const uint32_t b2 = seal_dp_step_b2<true>(cost0, cost1, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[2], g4), off_e, off_o, lane);
        const uint32_t b3 = seal_dp_step_b2<true>(cost1, cost0, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[3], g4), off_e, off_o, lane);
        bp32[(2 * g4 + 1) * 32 + lane] = b2 | (b3 << 16);
    }
    __syncwarp();
}

template <int SmemRows>
__device__ __forceinline__ int seal_viterbi_b2_tail_pack(const float (&z_lane)[4],
                                                         const float (&cb_f)[32], float* cost0,
                                                         float* cost1, uint32_t* dst_words, int s,
                                                         int off_e, int off_o, int lane) {
    constexpr int k_smem_g4 = SmemRows / 4;
    constexpr int k_reg_pairs = (128 - SmemRows) / 2;
    constexpr int k_hi_words = (128 - SmemRows) / 16;
    if constexpr (k_reg_pairs > 0) {
        uint32_t bp_hi[k_reg_pairs];
#pragma unroll
        for (int i = 0; i < k_reg_pairs; ++i) bp_hi[i] = 0u;
#pragma unroll 1
        for (int g4 = k_smem_g4; g4 < 32; ++g4) {
            const uint32_t b0 = seal_dp_step_b2<true>(cost0, cost1, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[0], g4), off_e, off_o, lane);
            const uint32_t b1 = seal_dp_step_b2<true>(cost1, cost0, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[1], g4), off_e, off_o, lane);
            const uint32_t p01 = b0 | (b1 << 16);
            const uint32_t b2 = seal_dp_step_b2<true>(cost0, cost1, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[2], g4), off_e, off_o, lane);
            const uint32_t b3 = seal_dp_step_b2<true>(cost1, cost0, cb_f, __shfl_sync(0xFFFFFFFFu, z_lane[3], g4), off_e, off_o, lane);
            const uint32_t p23 = b2 | (b3 << 16);
            const int r = g4 - k_smem_g4;
#pragma unroll
            for (int t = 0; t < k_reg_pairs / 2; ++t) {
                if (r == t) {
                    bp_hi[2 * t + 0] = p01;
                    bp_hi[2 * t + 1] = p23;
                }
            }
        }
        for (int wi = 7; wi >= 8 - k_hi_words; --wi) {
            uint32_t out_w = 0u;
            const int base_pair = (wi * 16 - SmemRows) / 2;
            for (int pi = 7; pi >= 0; --pi) {
                const int idx_p = base_pair + pi;
                uint32_t my_w = 0u;
#pragma unroll
                for (int t = 0; t < k_reg_pairs; ++t) {
                    if (idx_p == t) my_w = bp_hi[t];
                }
                const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, my_w, s & 31);
                const uint32_t p1 = ((w1 >> 16) >> (2 * (s >> 5))) & 0x3u;
                out_w |= (p1 << (2 * (2 * pi + 1)));
                s = ((s << 2) | static_cast<int>(p1)) & 255;
                const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, my_w, s & 31);
                const uint32_t p0 = ((w0 & 0xFFFFu) >> (2 * (s >> 5))) & 0x3u;
                out_w |= (p0 << (2 * (2 * pi)));
                s = ((s << 2) | static_cast<int>(p0)) & 255;
            }
            if (lane == 0) dst_words[wi] = out_w;
        }
    }
    return s;
}

template <int SmemRows>
__device__ __forceinline__ void seal_viterbi_b2_traceback_pack(const uint32_t* bp32,
                                                               uint32_t* dst_words, int s,
                                                               int lane) {
    constexpr int k_hi_words = (128 - SmemRows) / 16;
    if (lane == 0) {
        for (int wi = 7 - k_hi_words; wi >= 0; --wi) {
            uint32_t out_w = 0u;
#pragma unroll
            for (int j = 15; j >= 0; --j) {
                const int d = wi * 16 + j;
                const uint32_t w = bp32[(d >> 1) * 32 + (s & 31)];
                const uint32_t h16 = (d & 1) ? (w >> 16) : (w & 0xFFFFu);
                const uint32_t p = (h16 >> (2 * (s >> 5))) & 0x3u;
                out_w |= (p << (2 * j));
                s = ((s << 2) | static_cast<int>(p)) & 255;
            }
            dst_words[wi] = out_w;
        }
    }
    __syncwarp();
}

template <int SmemRows>
__device__ __forceinline__ void seal_viterbi_warp_b2(const float (&z_lane)[4],
                                                     const float (&cb_f)[32], uint32_t* dst_words,
                                                     char* smem_warp, int lane) {
    static_assert(SmemRows >= 16 && SmemRows <= 128 && (SmemRows % 16) == 0);
    auto* const cost0 = reinterpret_cast<float*>(smem_warp);
    auto* const cost1 = cost0 + 256;
    auto* const bp32 = reinterpret_cast<uint32_t*>(smem_warp + 2 * 256 * 4);
    const int off_e = (lane << 2) & 255;
    const int off_o = ((lane << 2) + 128) & 255;
    const int s_init = seal_viterbi_b2_warmup(z_lane, cb_f, cost0, cost1, bp32, off_e, off_o, lane);
    seal_viterbi_b2_forward_smem<SmemRows>(z_lane, cb_f, cost0, cost1, bp32, s_init, off_e, off_o, lane);
    const int s_mid =
        seal_viterbi_b2_tail_pack<SmemRows>(z_lane, cb_f, cost0, cost1, dst_words, s_init, off_e, off_o, lane);
    seal_viterbi_b2_traceback_pack<SmemRows>(bp32, dst_words, s_mid, lane);
}

template <int B>
__device__ __forceinline__ void seal_viterbi_warp(const float (&z_lane)[4], uint32_t* dst_words,
                                                  char* smem_warp, int lane) {
    if constexpr (B == 2) {
        float cb_f[32];
        seal_precompute_cb_f32_b2(cb_f, lane);
        seal_viterbi_warp_b2<128>(z_lane, cb_f, dst_words, smem_warp, lane);
        return;
    }
    constexpr int k_ns = 1 << (10 - B);
    constexpr int k_smask = k_ns - 1;
    constexpr int k_nb = 1 << B;
    constexpr int k_spl = k_ns / 32;
    constexpr int k_pad = 12;
    using V = ViterbiWarpSmem<B>;

    auto* const cost_buf = reinterpret_cast<float*>(smem_warp + V::k_cost_off);
    auto* const s_z = reinterpret_cast<float*>(smem_warp + V::k_z_off);
    auto* const bp_raw = reinterpret_cast<uint8_t*>(smem_warp + V::k_bp_off);

#pragma unroll
    for (int e = 0; e < 4; ++e) s_z[4 * lane + e] = z_lane[e];

    uint32_t cb[16];
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        const int idx0 = 2 * q;
        const int idx1 = 2 * q + 1;
        const int sp0 = lane + 32 * (idx0 >> B);
        const int p0 = idx0 & (k_nb - 1);
        const int sp1 = lane + 32 * (idx1 >> B);
        const int p1 = idx1 & (k_nb - 1);
        const uint16_t h0 = cptc10_f16(static_cast<uint32_t>((sp0 << B) | p0));
        const uint16_t h1 = cptc10_f16(static_cast<uint32_t>((sp1 << B) | p1));
        cb[q] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }

    auto dp_step = [&](const float* cur_c, float* nxt_c, float zd, int bp_row) {
        uint32_t bp_pack = 0u;
#pragma unroll
        for (int k = 0; k < k_spl; ++k) {
            const int sp = lane + 32 * k;
            const int base = (sp << B) & k_smask;
            float best_c = 1e30f;
            uint32_t best_p = 0u;
#pragma unroll
            for (int p2 = 0; p2 < k_nb / 2; ++p2) {
                const int q = (k * (k_nb / 2)) + p2;
                const float2 c2 = unpack_f16x2(cb[q]);
                const float d0 = zd - c2.x;
                const float d1 = zd - c2.y;
                const float cand0 = fmaf(d0, d0, cur_c[base + 2 * p2]);
                const float cand1 = fmaf(d1, d1, cur_c[base + 2 * p2 + 1]);
                if (cand0 < best_c) {
                    best_c = cand0;
                    best_p = static_cast<uint32_t>(2 * p2);
                }
                if (cand1 < best_c) {
                    best_c = cand1;
                    best_p = static_cast<uint32_t>(2 * p2 + 1);
                }
            }
            nxt_c[sp] = best_c;
            if constexpr (B == 2) {
                bp_pack |= (best_p << (2 * k));
            } else {
                bp_pack |= (best_p << (4 * k));
            }
        }
        if (bp_row >= 0) {
            if constexpr (B == 4) {
                bp_raw[bp_row * 32 + lane] = static_cast<uint8_t>(bp_pack);
            } else {
                reinterpret_cast<uint16_t*>(bp_raw)[bp_row * 32 + lane] =
                    static_cast<uint16_t>(bp_pack);
            }
        }
    };

    auto read_bp = [&](int row, int s) -> uint32_t {
        const int l = s & 31;
        const int k = s >> 5;
        if constexpr (B == 4) {
            return (static_cast<uint32_t>(bp_raw[row * 32 + l]) >> (4 * k)) & 0xFu;
        } else if constexpr (B == 3) {
            return (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(bp_raw)[row * 32 + l]) >>
                    (4 * k)) &
                   0x7u;
        } else {
            return (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(bp_raw)[row * 32 + l]) >>
                    (2 * k)) &
                   0x3u;
        }
    };

#pragma unroll
    for (int k = 0; k < k_spl; ++k) cost_buf[lane + 32 * k] = 0.0f;
    __syncwarp();

    int ping = 0;
#pragma unroll 1
    for (int step = 0; step < 2 * k_pad; ++step) {
        const int d = (128 - k_pad + step) & 127;
        dp_step(cost_buf + ping * k_ns, cost_buf + (1 - ping) * k_ns, s_z[d],
                step >= k_pad ? (step - k_pad) : -1);
        ping = 1 - ping;
        __syncwarp();
    }

    float best_end = 1e30f;
    int best_s = 0;
#pragma unroll
    for (int k = 0; k < k_spl; ++k) {
        const int s = lane + 32 * k;
        const float c = cost_buf[ping * k_ns + s];
        if (c < best_end) {
            best_end = c;
            best_s = s;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_end, o);
        const int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, o);
        if (oc < best_end || (oc == best_end && os < best_s)) {
            best_end = oc;
            best_s = os;
        }
    }

    int s_init = best_s;
    if (lane == 0) {
        for (int step = k_pad - 1; step >= 0; --step) {
            const uint32_t p = read_bp(step, s_init);
            s_init = ((s_init << B) | static_cast<int>(p)) & k_smask;
        }
    }
    s_init = __shfl_sync(0xFFFFFFFFu, s_init, 0);

#pragma unroll
    for (int k = 0; k < k_spl; ++k) {
        const int s = lane + 32 * k;
        cost_buf[s] = (s == s_init) ? 0.0f : 1e30f;
    }
    __syncwarp();

    ping = 0;
#pragma unroll 1
    for (int d = 0; d < 128; ++d) {
        dp_step(cost_buf + ping * k_ns, cost_buf + (1 - ping) * k_ns, s_z[d], d);
        ping = 1 - ping;
        __syncwarp();
    }

    auto* const s_out = reinterpret_cast<uint32_t*>(cost_buf);
    if (lane < 4 * B) s_out[lane] = 0u;
    __syncwarp();

    if (lane == 0) {
        int s = s_init;
        for (int d = 127; d >= 0; --d) {
            const uint32_t p = read_bp(d, s);
            const int bit = B * d;
            const int wi = bit >> 5;
            const int sh = bit & 31;
            s_out[wi] |= (p << sh);
            if constexpr (B == 3) {
                if (sh + 3 > 32) s_out[wi + 1] |= (p >> (32 - sh));
            }
            s = ((s << B) | static_cast<int>(p)) & k_smask;
        }
    }
    __syncwarp();

    if (lane < 4 * B) dst_words[lane] = s_out[lane];
}

template <int B>
__device__ __host__ constexpr int seal_step_viterbi_warp_bytes() {
    if constexpr (B == 2) {
        return seal_viterbi_b2_smem_bytes<80>();
    } else {
        return ViterbiWarpSmem<B>::k_bytes;
    }
}

template <int B>
__device__ __forceinline__ void seal_step_viterbi_encode(const float (&z)[4], uint32_t* dst_words,
                                                         char* smc, int warp, int lane) {
    char* const vit_smem = smc + warp * seal_step_viterbi_warp_bytes<B>();
    if constexpr (B == 2) {
        float cb_f[32];
        seal_precompute_cb_f32_b2(cb_f, lane);
        seal_viterbi_warp_b2<80>(z, cb_f, dst_words, vit_smem, lane);
    } else {
        seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
    }
}

__device__ __forceinline__ void quantize_bms_mean(const float (&mu)[4], uint16_t& m_bf16,
                                                  uint16_t& u_pack, float (&mu_hat)[4]) {
    const float amax = warp_reduce_max(amax4(mu));
    m_bf16 = f32_to_bf16_bits(amax * (1.0f / 7.0f));
    const float m_val = bf16_bits_to_f32(m_bf16);
    uint32_t pk = 0u;
    if (m_val == 0.0f) {
        pk = 0x8888u;
#pragma unroll
        for (int e = 0; e < 4; ++e) mu_hat[e] = 0.0f;
    } else {
        const float inv_m = 1.0f / m_val;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int u = kvf::clampi(__float2int_rn(mu[e] * inv_m) + 8, 0, 15);
            pk |= static_cast<uint32_t>(u) << (4 * e);
            mu_hat[e] = m_val * static_cast<float>(u - 8);
        }
    }
    u_pack = static_cast<uint16_t>(pk);
}

__device__ __forceinline__ void write_bms_aux(char* aux_blk, int kv, uint16_t u_pack,
                                              uint16_t m_bf16, int lane) {
    reinterpret_cast<uint16_t*>(aux_blk + kv * 64)[lane] = u_pack;
    if (lane == 0) {
        reinterpret_cast<uint16_t*>(aux_blk + 128)[kv] = m_bf16;
        if (kv == 1) {
            *reinterpret_cast<uint32_t*>(aux_blk + 132) = 0u;
            *reinterpret_cast<uint32_t*>(aux_blk + 136) = 0u;
            *reinterpret_cast<uint32_t*>(aux_blk + 140) = 0u;
        }
    }
}

__device__ __forceinline__ void prepare_residual(const float (&x)[4], const float (&mu_hat)[4],
                                                 float (&z_fp16)[4], uint16_t& a_bf16) {
    float r[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) r[e] = x[e] - mu_hat[e];
    const float e_bar = warp_reduce_sum(r[0] + r[1] + r[2] + r[3]) * (1.0f / 128.0f);
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float df = r[e] - e_bar;
        ss = fmaf(df, df, ss);
    }
    const float rho = fmaxf(sqrtf(warp_reduce_sum(ss) * (1.0f / 128.0f)), 1e-12f);
    a_bf16 = f32_to_bf16_bits(rho * (1.0f / k_seal_sigma_c));
    const float inv_scale = k_seal_sigma_c / rho;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        z_fp16[e] = __half2float(__float2half_rn(r[e] * inv_scale));
    }
}

}  // namespace seppia::kernels::attn::detail
