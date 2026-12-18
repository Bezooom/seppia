#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/moe/wgemm_common.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

struct WgemmArgs {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const float* factors = nullptr;
    const uint16_t* a = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
    int hidden = 0;
    int inter = 0;
    int k = 0;
};

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_kquant_chunk32_lane4(const uint8_t* row_data, int chunk32,
                                                            int c, uint32_t (&b_out)[4]) {
    if constexpr (k_fmt == ExpertFormat::q2_k) {
        const int sb = chunk32 >> 3;
        const int sub = chunk32 & 7;
        const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ2_K);
        const int half = sub >> 2;
        const int shift = 2 * (sub & 3);
        const float d = quant_f16_to_f32(load_u16_unaligned(blk + 80));
        const float dmin = quant_f16_to_f32(load_u16_unaligned(blk + 82));
        const uint8_t sc0 = blk[2 * sub + 0];
        const uint8_t sc1 = blk[2 * sub + 1];
        const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
        const float ml0 = -dmin * static_cast<float>(sc0 >> 4);
        const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
        const float ml1 = -dmin * static_cast<float>(sc1 >> 4);
        const uint8_t* q = blk + 16 + half * 32;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int l0 = p * 8 + 2 * c;
            const int l1 = l0 + 1;
            const float dl = (p < 2) ? dl0 : dl1;
            const float ml = (p < 2) ? ml0 : ml1;
            const int q0 = static_cast<int>((q[l0] >> shift) & 3u);
            const int q1 = static_cast<int>((q[l1] >> shift) & 3u);
            b_out[p] = pack_bf16x2(fmaf(dl, static_cast<float>(q0), ml),
                                   fmaf(dl, static_cast<float>(q1), ml));
        }
    } else if constexpr (k_fmt == ExpertFormat::q3_k) {
        const int sb = chunk32 >> 3;
        const int sub = chunk32 & 7;
        const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ3_K);
        const int half = sub >> 2;
        const int shift = 2 * (sub & 3);
        const uint8_t m_bit = static_cast<uint8_t>(1u << sub);
        const float d = quant_f16_to_f32(load_u16_unaligned(blk + 108));
        const float ds0 = d * static_cast<float>(q3_k_scale_at(blk + 96, 2 * sub + 0));
        const float ds1 = d * static_cast<float>(q3_k_scale_at(blk + 96, 2 * sub + 1));
        const uint8_t* hm = blk;
        const uint8_t* q = blk + 32 + half * 32;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int l0 = p * 8 + 2 * c;
            const int l1 = l0 + 1;
            const float ds = (p < 2) ? ds0 : ds1;
            const int q0 = static_cast<int>((q[l0] >> shift) & 3u) - ((hm[l0] & m_bit) ? 0 : 4);
            const int q1 = static_cast<int>((q[l1] >> shift) & 3u) - ((hm[l1] & m_bit) ? 0 : 4);
            b_out[p] = pack_bf16x2(ds * static_cast<float>(q0), ds * static_cast<float>(q1));
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k) {
        constexpr bool k_q5 = (k_fmt == ExpertFormat::q5_k);
        const int sb = chunk32 >> 3;
        const int sub = chunk32 & 7;
        const uint8_t* blk = row_data + static_cast<std::size_t>(sb) *
                                            (k_q5 ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K));
        uint8_t sc = 0, m = 0;
        decode_k4_scale_min(sub, blk + 4, sc, m);
        const float d_sub = quant_f16_to_f32(load_u16_unaligned(blk)) * static_cast<float>(sc);
        const float m_sub = quant_f16_to_f32(load_u16_unaligned(blk + 2)) * static_cast<float>(m);
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + (k_q5 ? 48 : 16) + (sub >> 1) * 32;
        const bool hi_nib = (sub & 1) != 0;
        const uint8_t u_mask = static_cast<uint8_t>(1u << sub);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int l0 = p * 8 + 2 * c;
            const int l1 = l0 + 1;
            const int lo0 = hi_nib ? static_cast<int>(ql[l0] >> 4) : static_cast<int>(ql[l0] & 0x0Fu);
            const int lo1 = hi_nib ? static_cast<int>(ql[l1] >> 4) : static_cast<int>(ql[l1] & 0x0Fu);
            const int hi0 = (k_q5 && (qh[l0] & u_mask)) ? 16 : 0;
            const int hi1 = (k_q5 && (qh[l1] & u_mask)) ? 16 : 0;
            b_out[p] = pack_bf16x2(d_sub * static_cast<float>(lo0 + hi0) - m_sub,
                                   d_sub * static_cast<float>(lo1 + hi1) - m_sub);
        }
    } else {
        const int sb = chunk32 >> 3;
        const int sub = chunk32 & 7;
        const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        const int half = sub >> 2;
        const int q_idx = sub & 3;
        const uint8_t* ql = blk + half * 64 + ((q_idx & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + half * 32;
        const auto* sc_base = reinterpret_cast<const int8_t*>(blk + 192) + half * 8 + q_idx * 2;
        const float d = quant_f16_to_f32(load_u16_unaligned(blk + 208));
        const bool hi_nib = q_idx >= 2;
        const int qh_shift = q_idx * 2;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int l0 = p * 8 + 2 * c;
            const int l1 = l0 + 1;
            const float ds = d * static_cast<float>(sc_base[p >> 1]);
            const uint8_t lo0 = hi_nib ? static_cast<uint8_t>(ql[l0] >> 4)
                                       : static_cast<uint8_t>(ql[l0] & 0x0Fu);
            const uint8_t lo1 = hi_nib ? static_cast<uint8_t>(ql[l1] >> 4)
                                       : static_cast<uint8_t>(ql[l1] & 0x0Fu);
            const uint8_t hi0 = static_cast<uint8_t>((qh[l0] >> qh_shift) & 3u);
            const uint8_t hi1 = static_cast<uint8_t>((qh[l1] >> qh_shift) & 3u);
            const int q0 = static_cast<int>(lo0 | (hi0 << 4)) - 32;
            const int q1 = static_cast<int>(lo1 | (hi1 << 4)) - 32;
            b_out[p] = pack_bf16x2(ds * static_cast<float>(q0), ds * static_cast<float>(q1));
        }
    }
}

__host__ __device__ constexpr bool is_iq_lane4_format(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::iq1_s || fmt == ExpertFormat::iq1_m ||
           fmt == ExpertFormat::iq2_xxs || fmt == ExpertFormat::iq2_xs ||
           fmt == ExpertFormat::iq2_s || fmt == ExpertFormat::iq3_xxs ||
           fmt == ExpertFormat::iq3_s;
}

template <int kH, int kI, ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_k,
          int k_tm, bool k_softcap, bool k_has_delta = false, bool k_s8tc = false,
          bool k_nongated = false>
__device__ __forceinline__ void wgemm_generic_body(const WgemmArgs& g,
                                                   const float2* __restrict__ delta_gu = nullptr) {
    static_assert(!(k_split && k_nongated));
    const int k_cols = k_k > 0 ? k_k : g.k;
    const int n_ks = k_cols / k_bk;
    const int ne = k_mode == WgemmMode::up
                       ? (k_nongated ? (kI > 0 ? kI : g.inter) : 2 * (kI > 0 ? kI : g.inter))
                       : (kH > 0 ? kH : g.hidden);
    const int ntiles_n = kH > 0 ? (ne / k_tn) : ((ne + k_tn - 1) / k_tn);
    const std::size_t rb = expert_row_bytes(k_fmt, k_cols);

    __shared__ __align__(128) uint16_t a_smem[k_tm * k_bk];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int tile_idx = blockIdx.x / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n_tile = blockIdx.x % ntiles_n;
    const int n0 = n_tile * k_tn;
    const int mact = min((n + 15) / 16, k_tm / 16);

    int local_row[2];
    std::size_t global_row[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int row = 0;
        if constexpr (k_mode == WgemmMode::up && k_split) {
            const int pair_row = n_tile * 64 + warp * 8 + (lane >> 2);
            const int inter_init = kI > 0 ? kI : g.inter;
            const int clamped = (kH == 0 && pair_row >= inter_init) ? 0 : pair_row;
            row = nt == 0 ? clamped : (inter_init + clamped);
        } else {
            const int raw_row = n0 + warp * 16 + nt * 8 + (lane >> 2);
            row = (kH == 0 && raw_row >= ne) ? 0 : raw_row;
        }
        local_row[nt] = row;
        global_row[nt] = static_cast<std::size_t>(e) * ne + row;
    }

    const uint16_t* arow[k_mode == WgemmMode::up ? (k_tm / 32) : 1];
    if constexpr (k_mode == WgemmMode::up) {
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int rr = r < n ? r : 0;
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_cols;
        }
    } else {
        arow[0] = g.a + static_cast<std::size_t>(pb) * k_cols;
    }

    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(lane & 15, lane >> 4));
    const uint32_t a_smem_addr = smem_addr(a_smem);

    float acc[k_tm / 16][2][4];
    zero_acc(acc);

    for (int ks = 0; ks < n_ks; ++ks) {
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int ch = tid & 7;
            auto* dst = reinterpret_cast<uint4*>(a_smem + swizzle_chunk<k_kch>(r, ch));
            if (r < n) {
                const uint16_t* src_row = nullptr;
                if constexpr (k_mode == WgemmMode::up) {
                    src_row = arow[i];
                } else {
                    src_row = arow[0] + static_cast<std::size_t>(r) * k_cols;
                }
                *dst = *reinterpret_cast<const uint4*>(src_row + ks * k_bk + ch * 8);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int chunk32 = ks * 2 + sub;
            auto mma_sub_k = [&](int sk, uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11) {
                const int kk = sub * 2 + sk;
                const uint32_t a_kk = a_smem_addr + (a_off0 ^ static_cast<uint32_t>(kk << 5));
#pragma unroll
                for (int mt = 0; mt < k_tm / 16; ++mt) {
                    if (mt >= mact) break;
                    uint32_t a_frag[4];
                    ldmatrix_x4(a_frag, a_kk + static_cast<uint32_t>(mt * 16 * k_bk * 2));
                    mma_m16n8k16_bf16(acc[mt][0], a_frag, b00, b01);
                    mma_m16n8k16_bf16(acc[mt][1], a_frag, b10, b11);
                }
            };
            if constexpr (!k_s8tc &&
                          (k_fmt == ExpertFormat::q2_k || k_fmt == ExpertFormat::q3_k ||
                           k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k ||
                           k_fmt == ExpertFormat::q6_k || k_fmt == ExpertFormat::mxfp4 ||
                           is_iq_lane4_format(k_fmt))) {
                uint32_t b_lane[2][4];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint8_t* row_ptr = g.codes + global_row[nt] * rb;
                    if constexpr (k_fmt == ExpertFormat::mxfp4) {
                        decode_mxfp4_chunk32_lane4(row_ptr, chunk32, c, b_lane[nt]);
                    } else if constexpr (is_iq_lane4_format(k_fmt)) {
                        decode_iq_chunk32_lane4<k_fmt>(row_ptr, chunk32, c, b_lane[nt]);
                    } else {
                        decode_kquant_chunk32_lane4<k_fmt>(row_ptr, chunk32, c, b_lane[nt]);
                    }
                }
#pragma unroll
                for (int sk = 0; sk < 2; ++sk) {
                    mma_sub_k(sk, b_lane[0][sk * 2 + 0], b_lane[0][sk * 2 + 1],
                              b_lane[1][sk * 2 + 0], b_lane[1][sk * 2 + 1]);
                }
            } else {
                uint32_t w16[2][16];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if constexpr (k_s8tc) {
                        decode_s8tc_row_chunk32<k_fmt>(g.codes, e, local_row[nt], ne, k_cols,
                                                       chunk32, w16[nt]);
                    } else {
                        decode_row_chunk32<k_fmt>(g.codes + global_row[nt] * rb, g.scales,
                                                  g.factors, e, global_row[nt], k_cols, chunk32,
                                                  w16[nt]);
                    }
                }
                auto sel4 = [c](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
                    return c == 0 ? v0 : (c == 1 ? v1 : (c == 2 ? v2 : v3));
                };
#pragma unroll
                for (int sk = 0; sk < 2; ++sk) {
                    mma_sub_k(sk,
                              sel4(w16[0][sk * 8 + 0], w16[0][sk * 8 + 1], w16[0][sk * 8 + 2],
                                   w16[0][sk * 8 + 3]),
                              sel4(w16[0][sk * 8 + 4], w16[0][sk * 8 + 5], w16[0][sk * 8 + 6],
                                   w16[0][sk * 8 + 7]),
                              sel4(w16[1][sk * 8 + 0], w16[1][sk * 8 + 1], w16[1][sk * 8 + 2],
                                   w16[1][sk * 8 + 3]),
                              sel4(w16[1][sk * 8 + 4], w16[1][sk * 8 + 5], w16[1][sk * 8 + 6],
                                   w16[1][sk * 8 + 7]));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int inter_ep = kI > 0 ? kI : g.inter;
                const int pair_base = n_tile * 64 + warp * 8 + c * 2;
                if (kH == 0 && pair_base >= inter_ep) continue;
                float g0 = acc[mt][0][2 * half];
                float u0 = acc[mt][1][2 * half];
                float g1 = acc[mt][0][2 * half + 1];
                float u1 = acc[mt][1][2 * half + 1];
                const std::size_t base_idx = static_cast<std::size_t>(pb + row) * inter_ep + pair_base;
                if constexpr (k_has_delta) {
                    const float2 d0 = delta_gu[base_idx];
                    g0 += d0.x;
                    u0 += d0.y;
                    if (kH > 0 || pair_base + 1 < inter_ep) {
                        const float2 d1 = delta_gu[base_idx + 1];
                        g1 += d1.x;
                        u1 += d1.y;
                    }
                }
                uint16_t* dst = g.out + base_idx;
                dst[0] = f32_to_bf16_bits(swiglu_act<k_softcap>(g0, u0, g.w.shape.swiglu_limit));
                if (kH > 0 || pair_base + 1 < inter_ep) {
                    dst[1] =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(g1, u1, g.w.shape.swiglu_limit));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    if (kH == 0 && n0 + cl >= ne) continue;
                    float c0 = acc[mt][nt][2 * half];
                    float c1 = acc[mt][nt][2 * half + 1];
                    if constexpr (k_mode == WgemmMode::up && k_nongated) {
                        const int inter_ep = kI > 0 ? kI : g.inter;
                        const std::size_t oi =
                            static_cast<std::size_t>(pb + row) * inter_ep + n0 + cl;
                        const float a0 = squared_relu_tanh_act(c0, g.w.shape.act_clamp);
                        const float a1 = squared_relu_tanh_act(c1, g.w.shape.act_clamp);
                        if (kH > 0 || n0 + cl + 1 < ne) {
                            *reinterpret_cast<uint32_t*>(g.out + oi) = pack_bf16x2(a0, a1);
                        } else {
                            g.out[oi] = f32_to_bf16_bits(a0);
                        }
                    } else if constexpr (k_mode == WgemmMode::up) {
                        const int inter_ep = kI > 0 ? kI : g.inter;
                        const std::size_t oi =
                            static_cast<std::size_t>(pb + row) * inter_ep + (n0 + cl) / 2;
                        if constexpr (k_has_delta) {
                            const float2 dg = delta_gu[oi];
                            c0 += dg.x;
                            c1 += dg.y;
                        }
                        g.out[oi] =
                            f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1, g.w.shape.swiglu_limit));
                    } else {
                        const int hidden_ep = kH > 0 ? kH : g.hidden;
                        const int dst = g.w.pair_dst[pb + row];
                        *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * hidden_ep +
                                                     n0 + cl) = pack_bf16x2(c0, c1);
                    }
                }
            }
        }
    }
}

template <int kH, int kI, ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_k,
          int k_tm, bool k_softcap>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_nt, (k_tm <= 32 && k_fmt != ExpertFormat::q5_1) ? 2 : 1)
#else
__global__ void __launch_bounds__(k_nt, k_tm <= 32 ? 2 : 1)
#endif
wgemm_generic_kernel(const WgemmArgs g) {
    wgemm_generic_body<kH, kI, k_fmt, k_mode, k_split, k_k, k_tm, k_softcap>(g);
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, 1) wgemm_generic_runtime_kernel(const WgemmArgs g) {
    wgemm_generic_body<0, 0, k_fmt, k_mode, k_split, 0, k_tm, k_softcap, false>(g);
}

template <ExpertFormat k_fmt, int k_tm>
__global__ void __launch_bounds__(k_nt, 1) wgemm_generic_nongated_kernel(const WgemmArgs g) {
    wgemm_generic_body<0, 0, k_fmt, WgemmMode::up, false, 0, k_tm, false, false, false, true>(g);
}

template <ExpertFormat k_fmt, bool k_split, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, 1)
wgemm_generic_lora_kernel(const WgemmArgs g, const float2* __restrict__ delta_gu) {
    wgemm_generic_body<0, 0, k_fmt, WgemmMode::up, k_split, 0, k_tm, k_softcap, true>(g, delta_gu);
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap,
          bool k_has_delta>
__global__ void __launch_bounds__(k_nt, 1)
wgemm_generic_s8tc_kernel(const WgemmArgs g, const float2* __restrict__ delta_gu) {
    wgemm_generic_body<0, 0, k_fmt, k_mode, k_split, 0, k_tm, k_softcap, k_has_delta, true>(
        g, delta_gu);
}

__device__ __forceinline__ float u6_to_f32(uint32_t q) {
    return __uint_as_float(0x4B400000u | q) - 12582912.0f;
}

__device__ __forceinline__ void load_u32x4_2b(const uint8_t* p, uint32_t (&out)[4]) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    if ((addr & 2u) == 0u) {
        const auto* a = reinterpret_cast<const uint32_t*>(addr);
        out[0] = __ldg(a + 0);
        out[1] = __ldg(a + 1);
        out[2] = __ldg(a + 2);
        out[3] = __ldg(a + 3);
        return;
    }
    const auto* a = reinterpret_cast<const uint32_t*>(addr - 2u);
    const uint32_t v0 = __ldg(a + 0);
    const uint32_t v1 = __ldg(a + 1);
    const uint32_t v2 = __ldg(a + 2);
    const uint32_t v3 = __ldg(a + 3);
    const uint32_t v4 = __ldg(a + 4);
    out[0] = prmt(v0, v1, 0x5432u);
    out[1] = prmt(v1, v2, 0x5432u);
    out[2] = prmt(v2, v3, 0x5432u);
    out[3] = prmt(v3, v4, 0x5432u);
}

__device__ __forceinline__ void pack_u8x4_bf16(uint32_t q4, float sd, float sm, uint32_t& b0,
                                               uint32_t& b1) {
    b0 = pack_bf16x2(fmaf(u6_to_f32(q4 & 0xFFu), sd, sm),
                     fmaf(u6_to_f32((q4 >> 8) & 0xFFu), sd, sm));
    b1 = pack_bf16x2(fmaf(u6_to_f32((q4 >> 16) & 0xFFu), sd, sm),
                     fmaf(u6_to_f32(q4 >> 24), sd, sm));
}

__device__ __forceinline__ void dequant_q6k_64_bf16(const uint8_t* wbase0, const uint8_t* wbase1,
                                                    int row_bytes, int ks, int tid,
                                                    unsigned char* w_bf16_smem) {
    const int r0 = tid >> 2;
    const int t4 = tid & 3;
    const int sb = ks >> 2;
    const int q64 = ks & 3;
    const int sb_half = q64 >> 1;
    const bool hi = (q64 & 1) != 0;
    const int q_idx = (hi ? 2 : 0) + (t4 >> 1);
    const int half16 = t4 & 1;

#pragma unroll
    for (int half_n = 0; half_n < 2; ++half_n) {
        const int row = r0 + half_n * 64;
        const uint8_t* blk = (half_n == 0 ? wbase0 : wbase1) + static_cast<int64_t>(r0) * row_bytes +
                             static_cast<int64_t>(sb) * 210;
        const float d_f =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
        const auto* sc_base = reinterpret_cast<const int8_t*>(blk + 192) + sb_half * 8;
        const float sd = d_f * static_cast<float>(sc_base[q_idx * 2 + half16]);
        const float sm = -32.0f * sd;
        const uint8_t* ql_ptr = blk + sb_half * 64 + (t4 >> 1) * 32 + half16 * 16;
        const uint8_t* qh_ptr = blk + 128 + sb_half * 32 + half16 * 16;
        uint32_t qlw[4];
        uint32_t qhw[4];
        load_u32x4_2b(ql_ptr, qlw);
        load_u32x4_2b(qh_ptr, qhw);
        uint32_t bf[8];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t lo = hi ? ((qlw[w] >> 4) & 0x0F0F0F0Fu) : (qlw[w] & 0x0F0F0F0Fu);
            const uint32_t q4 = lo | q6k_hi2_bits(qhw[w], q_idx);
            pack_u8x4_bf16(q4, sd, sm, bf[2 * w], bf[2 * w + 1]);
        }
        *reinterpret_cast<uint4*>(w_bf16_smem +
                                  static_cast<uint32_t>(2 * swizzle_chunk<8>(row, t4 * 2))) =
            make_uint4(bf[0], bf[1], bf[2], bf[3]);
        *reinterpret_cast<uint4*>(w_bf16_smem +
                                  static_cast<uint32_t>(2 * swizzle_chunk<8>(row, t4 * 2 + 1))) =
            make_uint4(bf[4], bf[5], bf[6], bf[7]);
    }
}

template <int k_tm>
struct WgemmKquantBf16Cfg {
    static constexpr int k_bk = 64;
    static constexpr int k_as = k_tm <= 32 ? 3 : 2;
    static constexpr int k_min_blocks = 2;
    static constexpr int k_a_bytes = k_tm * k_bk * 2;
    static constexpr int k_w_bytes = k_tn * k_bk * 2;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_w_bytes;
    static_assert(k_tm == 32 || k_tm == 128);
    static_assert(k_smem_bytes <= 49152);
};

template <WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmKquantBf16Cfg<k_tm>::k_min_blocks)
wgemm_q6k_bf16_kernel(const WgemmArgs g) {
    using C = WgemmKquantBf16Cfg<k_tm>;
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    constexpr int k_mt_max = k_tm / 16;
    const int hidden = g.hidden;
    const int inter = g.inter;
    const int k_cols = g.k;
    const int n_ks = k_cols / C::k_bk;
    const int ne = k_is_up ? (2 * inter) : hidden;
    const int ntiles_n = ne / k_tn;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int mact = min((n + 15) / 16, k_mt_max);
    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;

    const int row_bytes = static_cast<int>(expert_row_bytes(ExpertFormat::q6_k, k_cols));
    const uint8_t* wbase0 = nullptr;
    const uint8_t* wbase1 = nullptr;
    if constexpr (k_is_up && k_split) {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + n_tile * 64) * row_bytes;
        wbase1 = g.codes + (static_cast<int64_t>(e) * ne + inter + n_tile * 64) * row_bytes;
    } else {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + n0) * row_bytes;
        wbase1 = wbase0 + static_cast<int64_t>(64) * row_bytes;
    }

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t w_smem_addr = smem_addr(w_smem);
    const int r_ld_g = tid >> 3;
    const int ch_ld_g = tid & 7;
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<8>(r_ld_g, ch_ld_g));
    const uint32_t a_off0 = static_cast<uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
    const int mat = lane >> 3;
    const int w_row_ld = (k_is_up && k_split) ? ((mat >> 1) * 64 + warp * 8 + (lane & 7))
                                              : (warp * 16 + (mat >> 1) * 8 + (lane & 7));
    const uint32_t w_off0 = static_cast<uint32_t>(2 * swizzle_chunk<8>(w_row_ld, mat & 1));

    constexpr int k_a_iters = k_tm / 32;
    const uint16_t* asrc[k_a_iters];
    uint32_t asz_mask = 0u;
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int r = r_ld_g + 32 * i;
        const int rr = r < n ? r : 0;
        const uint16_t* arow =
            k_is_up ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_cols)
                    : (g.a + static_cast<std::size_t>(pb + rr) * k_cols);
        asrc[i] = arow + ch_ld_g * 8;
        if (r < n) asz_mask |= (1u << i);
    }
    auto load_a = [&](uint32_t a_slot) SEPPIA_INLINE_LAMBDA {
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            cp_async16(a_smem_addr + a_slot + adst0 + static_cast<uint32_t>(i * 4096), asrc[i],
                       (asz_mask & (1u << i)) ? 16 : 0);
            asrc[i] += C::k_bk;
        }
    };

    load_a(0u);
    cp_async_commit();
    if constexpr (C::k_as == 3) {
        if (n_ks > 1) load_a(static_cast<uint32_t>(C::k_a_bytes));
        cp_async_commit();
    }

    float acc[k_mt_max][2][4];
    zero_acc(acc);

    uint32_t a_rd = 0u;
    uint32_t a_wr = static_cast<uint32_t>((C::k_as - 1) * C::k_a_bytes);

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        dequant_q6k_64_bf16(wbase0, wbase1, row_bytes, ks, tid, w_smem);
        if constexpr (C::k_as == 3) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (ks + (C::k_as - 1) < n_ks) {
            load_a(a_wr);
            a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
        }
        cp_async_commit();

        const uint32_t a_stage = a_smem_addr + a_rd;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b[4];
            ldmatrix_x4(b, w_smem_addr + (w_off0 ^ static_cast<uint32_t>(kk << 5)));
            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
            uint32_t a0[4];
            uint32_t a1[4];
            ldmatrix_x4(a0, a_kk);
#pragma unroll
            for (int mt = 0; mt < k_mt_max; ++mt) {
                if (mt < mact) {
                    uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                    uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                    if (mt + 1 < mact) {
                        ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 2048));
                    }
                    mma_m16n8k16_bf16(acc[mt][0], ac, b[0], b[1]);
                    mma_m16n8k16_bf16(acc[mt][1], ac, b[2], b[3]);
                }
            }
        }
        a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
        __syncthreads();
    }
    cp_async_wait<0>();
    __syncthreads();

    store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, false>(
        smem, acc, mact, n, pb, n0, tid, warp, lane, c, hidden, inter, nullptr, g.w, g.out);
}

template <WgemmMode k_mode, bool k_softcap>
void launch_wgemm_q6k_bf16(bool split, int tr, int grid, cudaStream_t stream, const WgemmArgs& g) {
    if constexpr (k_mode == WgemmMode::up) {
        dispatch_bool(split, [&](auto split_c) {
            dispatch_bool(tr == 32, [&](auto tr32_c) {
                constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
                launch_dyn_smem(
                    wgemm_q6k_bf16_kernel<WgemmMode::up, std::decay_t<decltype(split_c)>::value,
                                          k_tm, k_softcap>,
                    grid, WgemmKquantBf16Cfg<k_tm>::k_smem_bytes, stream, g);
            });
        });
    } else {
        (void)split;
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            launch_dyn_smem(wgemm_q6k_bf16_kernel<WgemmMode::down, false, k_tm, false>, grid,
                            WgemmKquantBf16Cfg<k_tm>::k_smem_bytes, stream, g);
        });
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap>
void launch_wgemm_bf16_s8tc_typed(int grid, cudaStream_t stream, const WgemmArgs& g,
                                  const float2* delta_gu) {
    if constexpr (k_mode == WgemmMode::up) {
        if (delta_gu != nullptr) {
            wgemm_generic_s8tc_kernel<k_fmt, WgemmMode::up, k_split, k_tm, k_softcap, true>
                <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g, delta_gu);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    wgemm_generic_s8tc_kernel<k_fmt, k_mode, k_split, k_tm, k_softcap, false>
        <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_softcap>
void launch_wgemm_bf16_s8tc_fmt(bool split, int tr, int grid, cudaStream_t stream,
                                const WgemmArgs& g, const float2* delta_gu) {
    for_bools(
        [&](auto split_c, auto tr32_c) {
            constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            launch_wgemm_bf16_s8tc_typed<k_fmt, k_mode, k_sp, k_tm, k_softcap>(grid, stream, g,
                                                                               delta_gu);
        },
        split, tr == 32);
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_bf16(const void* codes, const void* scales, const float* factors,
                    ExpertFormat fmt, GateUpLayout layout, ExpertLayout exp_layout,
                    const uint16_t* a_bf16, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    cudaStream_t stream, const char* tag, const float2* delta_gu = nullptr) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    constexpr int k_k = k_is_up ? kH : kI;
    const int k_val = k_k > 0 ? k_k : (k_is_up ? work.shape.hidden : work.shape.inter);
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(codes != nullptr && a_bf16 != nullptr && out_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    SEPPIA_CHECK(fmt != ExpertFormat::exl3, tag);
    if constexpr (k_is_up) {
        SEPPIA_CHECK(is_supported_moe_act_layout(layout, work.shape.act), tag);
        if (layout == GateUpLayout::nongated) {
            SEPPIA_CHECK(delta_gu == nullptr && exp_layout == ExpertLayout::row_major, tag);
        }
    }
    if (exp_layout == ExpertLayout::s8tc_16x256) {
        SEPPIA_CHECK(k_is_up ? supports_moe_s8tc_gate_up(fmt, layout, work.shape.inter,
                                                         work.shape.hidden)
                             : supports_moe_s8tc(fmt, work.shape.hidden, work.shape.inter),
                     tag);
    }
    if (fmt == ExpertFormat::nvfp4) {
        SEPPIA_CHECK(scales != nullptr && factors != nullptr, tag);
    } else if (fmt == ExpertFormat::mxfp8) {
        SEPPIA_CHECK(scales != nullptr, tag);
    } else if (fmt == ExpertFormat::mxfp8_block32) {
        SEPPIA_CHECK(scales != nullptr, tag);
        SEPPIA_CHECK((work.shape.hidden % 32) == 0 && (work.shape.inter % 32) == 0, tag);
        if constexpr (k_is_up) {
            SEPPIA_CHECK(layout == GateUpLayout::split, tag);
        }
    } else if (fmt == ExpertFormat::fp8_block) {
        SEPPIA_CHECK(scales != nullptr, tag);
        SEPPIA_CHECK((work.shape.hidden % 128) == 0 && (work.shape.inter % 128) == 0, tag);
        if constexpr (k_is_up) {
            SEPPIA_CHECK(layout == GateUpLayout::split, tag);
        }
    }
    SEPPIA_CHECK(k_val > 0 && (k_val % k_bk) == 0 && (k_val % expert_block_qk(fmt)) == 0, tag);

    int tr = 0;
    const int grid = plan_wgemm_grid<k_mode, kH == 0>(tokens, work, tr, tag, layout);
    const bool split = k_is_up && layout == GateUpLayout::split;
    const bool nongated = k_is_up && layout == GateUpLayout::nongated;
    const WgemmArgs g{static_cast<const uint8_t*>(codes),
                      scales,
                      factors,
                      a_bf16,
                      work,
                      out_bf16,
                      work.shape.hidden,
                      work.shape.inter,
                      k_val};

    if constexpr (k_is_up) {
        if (nongated) {
            dispatch_expert_format(fmt, [&](auto fmt_tag) {
                dispatch_bool(tr == 32, [&](auto tr32_c) {
                    constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
                    wgemm_generic_nongated_kernel<std::decay_t<decltype(fmt_tag)>::value, k_tm>
                        <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g);
                    CUDA_CHECK(cudaGetLastError());
                });
            });
            return;
        }
    }

    if (exp_layout == ExpertLayout::s8tc_16x256) {
        dispatch_moe_s8tc_fmt(fmt, [&](auto fmt_tag) {
            launch_wgemm_bf16_s8tc_fmt<std::decay_t<decltype(fmt_tag)>::value, k_mode, k_softcap>(
                split, tr, grid, stream, g, delta_gu);
        });
        return;
    }

    const int ne = k_is_up ? w13_rows(layout, work.shape.inter) : work.shape.hidden;
    if (delta_gu == nullptr && fmt == ExpertFormat::q6_k && (ne % k_tn) == 0 &&
        (k_val % 256) == 0) {
        launch_wgemm_q6k_bf16<k_mode, k_softcap>(split, tr, grid, stream, g);
        return;
    }

    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (k_k == 0 || (k_k % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value)) == 0) {
            dispatch_bool(split, [&](auto split_c) {
                dispatch_bool(tr == 32, [&](auto tr32_c) {
                    constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
                    if constexpr (k_mode == WgemmMode::up) {
                        if (delta_gu != nullptr) {
                            wgemm_generic_lora_kernel<std::decay_t<decltype(fmt_tag)>::value,
                                                      std::decay_t<decltype(split_c)>::value, k_tm,
                                                      k_softcap>
                                <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g, delta_gu);
                            CUDA_CHECK(cudaGetLastError());
                            return;
                        }
                    }
                    if constexpr (kH > 0) {
                        wgemm_generic_kernel<kH, kI, std::decay_t<decltype(fmt_tag)>::value, k_mode,
                                             std::decay_t<decltype(split_c)>::value, k_k, k_tm,
                                             k_softcap>
                            <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g);
                    } else {
                        wgemm_generic_runtime_kernel<std::decay_t<decltype(fmt_tag)>::value, k_mode,
                                                     std::decay_t<decltype(split_c)>::value, k_tm,
                                                     k_softcap>
                            <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g);
                    }
                    CUDA_CHECK(cudaGetLastError());
                });
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

}  // namespace

void wgemm_gate_up(const Expert& expert, const uint16_t* x_bf16, int tokens,
                   const RouteWork& work, uint16_t* act_bf16, const LaunchPolicy&,
                   cudaStream_t stream, const float2* delta_gu) {
    dispatch_wgemm_shape<WgemmMode::up>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_bf16<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            expert.w13_layout, x_bf16, tokens, work, act_bf16, stream,
            "moe::wgemm_gate_up: invalid args", delta_gu);
    });
}

void wgemm_down(const Expert& expert, const uint16_t* act_bf16, int tokens,
                const RouteWork& work, uint16_t* down_bf16, const LaunchPolicy&, cudaStream_t stream) {
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_bf16<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            GateUpLayout::interleaved, expert.w2_layout, act_bf16, tokens, work, down_bf16, stream,
            "moe::wgemm_down: invalid args");
    });
}

#ifndef SEPPIA_HAS_SM120A
bool wgemm_nvfp4_supported(ExpertFormat, GateUpLayout, bool, const LaunchPolicy&,
                           const Shape&) noexcept {
    return false;
}

void quantize_nvfp4(const uint16_t*, int, int, uint8_t*, uint8_t*, float*, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::quantize_nvfp4: requires sm_120a/sm_120f build");
}

void wgemm_gate_up_nvfp4(const Expert&, const uint8_t*, const uint8_t*, const float*, int,
                         const RouteWork&, uint16_t*, const LaunchPolicy&, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::wgemm_gate_up_nvfp4: requires sm_120a/sm_120f build");
}

void wgemm_down_nvfp4(const Expert&, const uint8_t*, const uint8_t*, const float*, int,
                      const RouteWork&, uint16_t*, const LaunchPolicy&, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::wgemm_down_nvfp4: requires sm_120a/sm_120f build");
}

bool wgemm_mxfp4_supported(ExpertFormat, GateUpLayout, bool, const LaunchPolicy&,
                           const Shape&) noexcept {
    return false;
}

void quantize_mxfp4(const uint16_t*, int, int, uint8_t*, uint8_t*, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::quantize_mxfp4: requires sm_120a/sm_120f build");
}

void wgemm_gate_up_mxfp4(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&,
                         uint16_t*, const LaunchPolicy&, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::wgemm_gate_up_mxfp4: requires sm_120a/sm_120f build");
}

void wgemm_down_mxfp4(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&,
                      uint16_t*, const LaunchPolicy&, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::wgemm_down_mxfp4: requires sm_120a/sm_120f build");
}

bool wgemm_mxfp4_w4a8_supported(ExpertFormat, GateUpLayout, bool, const LaunchPolicy&,
                                const Shape&) noexcept {
    return false;
}

void wgemm_gate_up_mxfp4_w4a8_quant(const Expert&, const uint8_t*, const uint8_t*, int,
                                    const RouteWork&, uint8_t*, uint8_t*, const LaunchPolicy&,
                                    cudaStream_t) {
    SEPPIA_CHECK(false, "moe::wgemm_gate_up_mxfp4_w4a8_quant: requires sm_120a/sm_120f build");
}

void wgemm_down_mxfp4_w4a8(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&,
                           uint16_t*, const LaunchPolicy&, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::wgemm_down_mxfp4_w4a8: requires sm_120a/sm_120f build");
}

bool wgemm_mxfp8_120a_supported(ExpertFormat, GateUpLayout, bool, const LaunchPolicy&,
                                const Shape&) noexcept {
    return false;
}

void quantize_mxfp8(const uint16_t*, int, int, uint8_t*, uint8_t*, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::quantize_mxfp8: requires sm_120a/sm_120f build");
}

void wgemm_gate_up_mxfp8_120a(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&,
                              uint16_t*, const LaunchPolicy&, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::wgemm_gate_up_mxfp8_120a: requires sm_120a/sm_120f build");
}

void wgemm_down_mxfp8_120a(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&,
                           uint16_t*, const LaunchPolicy&, cudaStream_t) {
    SEPPIA_CHECK(false, "moe::wgemm_down_mxfp8_120a: requires sm_120a/sm_120f build");
}
#endif

}  // namespace seppia::kernels::moe
