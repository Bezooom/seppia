#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/moe/wgemm_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

constexpr int k_fmt_nvfp4 = k_fast_nvfp4;
constexpr int k_fmt_mxfp8 = k_fast_mxfp8;
constexpr int k_fmt_fp8_block = k_fast_fp8_block;
constexpr int k_bk = 64;
constexpr int k_kch = k_bk / 8;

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

template <class AType>
struct Wgemm8BitArgs {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const float* factors = nullptr;
    const AType* a = nullptr;
    const float* a_scales = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
    int hidden = 0;
    int inter = 0;
    int k = 0;
};

template <int k_mt>
__device__ __forceinline__ void zero_acc(float (&acc)[k_mt][2][4]) {
#pragma unroll
    for (int a = 0; a < k_mt; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
        }
    }
}

__device__ __forceinline__ void accum_scaled_mma(float (&acc)[2][4], const float (&t0)[4],
                                                 const float (&t1)[4], float s0x, float s0y,
                                                 float s1x, float s1y) {
    acc[0][0] = fmaf(t0[0], s0x, acc[0][0]);
    acc[0][1] = fmaf(t0[1], s0y, acc[0][1]);
    acc[0][2] = fmaf(t0[2], s0x, acc[0][2]);
    acc[0][3] = fmaf(t0[3], s0y, acc[0][3]);
    acc[1][0] = fmaf(t1[0], s1x, acc[1][0]);
    acc[1][1] = fmaf(t1[1], s1y, acc[1][1]);
    acc[1][2] = fmaf(t1[2], s1x, acc[1][2]);
    acc[1][3] = fmaf(t1[3], s1y, acc[1][3]);
}

template <bool k_is_fp8>
__device__ __forceinline__ uint2 pack_8bit_x8(const float (&f)[8], float inv_s) {
    if constexpr (k_is_fp8) {
        return make_uint2(
            fp8x::f32x4_to_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
            fp8x::f32x4_to_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
    } else {
        return make_uint2(f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv_s),
                          f32x4_to_i8x4(f[4], f[5], f[6], f[7], inv_s));
    }
}

template <WgemmMode k_mode, int k_tm, class AType>
__device__ __forceinline__ void init_a_ptrs_8bit(const AType* a, const RouteWork& w, int k_cols,
                                                 int pb, int n, int tid,
                                                 const AType* (&asrc)[k_tm / 32],
                                                 int (&asz)[k_tm / 32]) {
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        const AType* arow = k_mode == WgemmMode::up
                                ? (a + static_cast<std::size_t>(w.pair_token[pb + rr]) * k_cols)
                                : (a + static_cast<std::size_t>(pb + rr) * k_cols);
        asrc[i] = arow + (tid & 7) * 16;
        asz[i] = r < n ? 16 : 0;
    }
}

template <int k_tm, int k_bk_bytes, class AType>
__device__ __forceinline__ void load_a_stage_8bit(uint32_t a_smem_addr, uint32_t stage,
                                                  uint32_t adst0, const AType* (&asrc)[k_tm / 32],
                                                  const int (&asz)[k_tm / 32]) {
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        cp_async16(a_smem_addr + stage + adst0 + static_cast<uint32_t>(i * 32 * k_bk_bytes),
                   asrc[i], asz[i]);
        asrc[i] += k_bk_bytes;
    }
}

template <bool k_load_nvfp4_scales, int k_wcode_bytes, int k_wstride_bytes>
__device__ __forceinline__ void load_w_stage_8bit(unsigned char* w_smem, uint32_t slot,
                                                  uint32_t wdst0, int tid,
                                                  int64_t second_half_bytes,
                                                  const uint8_t*& wsrc, const uint8_t*& ssrc) {
    unsigned char* ws = w_smem + slot;
    cp_async16(ws + wdst0, wsrc);
    cp_async16(ws + wdst0 + static_cast<uint32_t>(64 * k_wstride_bytes),
               wsrc + second_half_bytes);
    wsrc += k_wcode_bytes;
    if constexpr (k_load_nvfp4_scales) {
        if (tid < k_tn) {
            cp_async8(ws + tid * k_wstride_bytes + k_wcode_bytes, ssrc);
            ssrc += 8;
        }
    }
}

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

template <int kH, int kI, ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_k,
          int k_tm, bool k_softcap, bool k_has_delta = false, bool k_s8tc = false>
__device__ __forceinline__ void wgemm_generic_body(const WgemmArgs& g,
                                                   const float2* __restrict__ delta_gu = nullptr) {
    const int k_cols = k_k > 0 ? k_k : g.k;
    const int n_ks = k_cols / k_bk;
    const int ne = k_mode == WgemmMode::up ? 2 * (kI > 0 ? kI : g.inter) : (kH > 0 ? kH : g.hidden);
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
                           k_fmt == ExpertFormat::q6_k)) {
                uint32_t b_lane[2][4];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    decode_kquant_chunk32_lane4<k_fmt>(g.codes + global_row[nt] * rb, chunk32, c,
                                                       b_lane[nt]);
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
                dst[0] = f32_to_bf16_bits(swiglu_act<k_softcap>(g0, u0));
                if (kH > 0 || pair_base + 1 < inter_ep) {
                    dst[1] = f32_to_bf16_bits(swiglu_act<k_softcap>(g1, u1));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    if (kH == 0 && n0 + cl >= ne) continue;
                    float c0 = acc[mt][nt][2 * half];
                    float c1 = acc[mt][nt][2 * half + 1];
                    if constexpr (k_mode == WgemmMode::up) {
                        const int inter_ep = kI > 0 ? kI : g.inter;
                        const std::size_t oi =
                            static_cast<std::size_t>(pb + row) * inter_ep + (n0 + cl) / 2;
                        if constexpr (k_has_delta) {
                            const float2 dg = delta_gu[oi];
                            c0 += dg.x;
                            c1 += dg.y;
                        }
                        g.out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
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
__global__ void __launch_bounds__(k_nt, k_tm <= 32 ? 2 : 1)
wgemm_generic_kernel(const WgemmArgs g) {
    wgemm_generic_body<kH, kI, k_fmt, k_mode, k_split, k_k, k_tm, k_softcap>(g);
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, 1) wgemm_generic_runtime_kernel(const WgemmArgs g) {
    wgemm_generic_body<0, 0, k_fmt, k_mode, k_split, 0, k_tm, k_softcap, false>(g);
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

template <bool k_is_fp8, int k_cols, int k_lanes>
__global__ void __launch_bounds__(256)
quantize_8bit_row_kernel(const uint16_t* __restrict__ x, int rows, uint8_t* __restrict__ out,
                         float* __restrict__ scales) {
    static_assert(k_cols % (8 * k_lanes) == 0);
    constexpr int k_u4 = k_cols / (8 * k_lanes);
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (k_lanes - 1);
    const int row = static_cast<int>(blockIdx.x) * (256 / k_lanes) + (tid / k_lanes);
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * k_cols);
    uint4 buf[k_u4];
    __nv_bfloat162 vmax = __float2bfloat162_rn(0.0f);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        const uint4 v = __ldg(xr + i * k_lanes + lane);
        buf[i] = v;
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w)));
    }
    const float2 fm = __bfloat1622float2(vmax);
    float amax = fmaxf(fm.x, fm.y);
    const uint32_t mask = lane_group_mask<k_lanes>();
#pragma unroll
    for (int off = k_lanes / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    }
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * k_cols);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        float f[8];
        unpack_bf16x8(buf[i], f);
        qr[i * k_lanes + lane] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

template <bool k_is_fp8>
__global__ void __launch_bounds__(256)
quantize_8bit_generic_kernel(const uint16_t* __restrict__ x, int rows, int cols,
                             uint8_t* __restrict__ out, float* __restrict__ scales) {
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * cols);
    const int cols8 = cols >> 3;
    float amax = 0.0f;
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    amax = warp_reduce_max(amax);
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * cols);
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
        qr[i] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

template <int k_tm, class Fn>
__device__ __forceinline__ void dispatch_mact(int mact, Fn&& fn) {
    switch (mact) {
        case 1: if constexpr (1 <= k_tm / 16) fn(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (2 <= k_tm / 16) fn(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (3 <= k_tm / 16) fn(std::integral_constant<int, 3>{}); break;
        case 4: if constexpr (4 <= k_tm / 16) fn(std::integral_constant<int, 4>{}); break;
        case 5: if constexpr (5 <= k_tm / 16) fn(std::integral_constant<int, 5>{}); break;
        case 6: if constexpr (6 <= k_tm / 16) fn(std::integral_constant<int, 6>{}); break;
        case 7: if constexpr (7 <= k_tm / 16) fn(std::integral_constant<int, 7>{}); break;
        default: fn(std::integral_constant<int, k_tm / 16>{}); break;
    }
}

template <int kH, int kI, WgemmMode k_mode, int k_tm, bool k_softcap>
__device__ __forceinline__ void store_wgemm_8bit_epilogue(
    const float (&acc)[k_tm / 16][2][4], int mact, int n, int pb, int n0, int warp, int lane, int c,
    float factor, const float* a_scales, const RouteWork& w, uint16_t* out, int h_rt = kH,
    int i_rt = kI) {
    const int hidden = kH > 0 ? kH : h_rt;
    const int inter = kI > 0 ? kI : i_rt;
#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            const float xs = k_mode == WgemmMode::up ? __ldg(a_scales + w.pair_token[pb + row])
                                                     : __ldg(a_scales + (pb + row));
            const float row_scale = xs * factor;
            const int dst = k_mode == WgemmMode::down ? w.pair_dst[pb + row] : 0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * row_scale;
                const float c1 = acc[mt][nt][2 * half + 1] * row_scale;
                if constexpr (k_mode == WgemmMode::up) {
                    out[static_cast<std::size_t>(pb + row) * inter + (n0 + cl) / 2] =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
                } else {
                    *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(dst) * hidden +
                                                 n0 + cl) = pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <bool k_scale>
__device__ __forceinline__ float maybe_scale(float v, float s) {
    if constexpr (k_scale) return v * s;
    (void)s;
    return v;
}

template <WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap, bool k_has_a_scales>
__device__ __forceinline__ void store_wgemm_smem_epilogue(
    unsigned char* smem, const float (&acc)[k_tm / 16][2][4], int mact, int n, int pb, int n0,
    int tid, int warp, int lane, int c, int hidden, int inter, const float* a_scales,
    const RouteWork& w, uint16_t* out) {
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    constexpr int k_epi_stride = k_is_up ? 72 : 136;
    if constexpr (!k_has_a_scales) (void)a_scales;
    if constexpr (k_is_up) {
        (void)hidden;
    } else {
        (void)inter;
    }
    auto* epi = reinterpret_cast<uint16_t*>(smem);
#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            float xs = 1.0f;
            if constexpr (k_has_a_scales) {
                xs = k_is_up ? __ldg(a_scales + w.pair_token[pb + row])
                             : __ldg(a_scales + (pb + row));
            }
            if constexpr (k_is_up && k_split) {
                const float g0 = maybe_scale<k_has_a_scales>(acc[mt][0][2 * half], xs);
                const float u0 = maybe_scale<k_has_a_scales>(acc[mt][1][2 * half], xs);
                const float g1 = maybe_scale<k_has_a_scales>(acc[mt][0][2 * half + 1], xs);
                const float u1 = maybe_scale<k_has_a_scales>(acc[mt][1][2 * half + 1], xs);
                const uint32_t packed = pack_bf16x2(swiglu_act<k_softcap>(g0, u0),
                                                    swiglu_act<k_softcap>(g1, u1));
                *reinterpret_cast<uint32_t*>(epi + row * k_epi_stride + warp * 8 + c * 2) = packed;
            } else if constexpr (k_is_up) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const float g0 = maybe_scale<k_has_a_scales>(acc[mt][nt][2 * half], xs);
                    const float u0 = maybe_scale<k_has_a_scales>(acc[mt][nt][2 * half + 1], xs);
                    epi[row * k_epi_stride + warp * 8 + nt * 4 + c] =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(g0, u0));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    const float c0 = maybe_scale<k_has_a_scales>(acc[mt][nt][2 * half], xs);
                    const float c1 = maybe_scale<k_has_a_scales>(acc[mt][nt][2 * half + 1], xs);
                    *reinterpret_cast<uint32_t*>(epi + row * k_epi_stride + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
    flush_wgemm_smem_epilogue<k_mode>(epi, k_epi_stride, n, pb, n0, tid, hidden, inter, w, out);
}

constexpr float k_e2m1_int_scale = 20.0f;
constexpr uint32_t k_nvfp4_fp8_lut_lo = 0x6C686000u;
constexpr uint32_t k_nvfp4_fp8_lut_hi = 0x7C787470u;

__device__ const uint8_t k_e4m3_to_s8_q4[256] = {
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x02u, 0x02u, 0x02u, 0x02u,
    0x02u, 0x02u, 0x03u, 0x03u, 0x03u, 0x03u, 0x04u, 0x04u, 0x04u, 0x05u, 0x05u, 0x06u, 0x06u, 0x07u, 0x07u, 0x08u,
    0x08u, 0x09u, 0x0Au, 0x0Bu, 0x0Cu, 0x0Du, 0x0Eu, 0x0Fu, 0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1Au, 0x1Cu, 0x1Eu,
    0x20u, 0x24u, 0x28u, 0x2Cu, 0x30u, 0x34u, 0x38u, 0x3Cu, 0x40u, 0x48u, 0x50u, 0x58u, 0x60u, 0x68u, 0x70u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFEu, 0xFEu, 0xFEu, 0xFEu,
    0xFEu, 0xFEu, 0xFDu, 0xFDu, 0xFDu, 0xFDu, 0xFCu, 0xFCu, 0xFCu, 0xFBu, 0xFBu, 0xFAu, 0xFAu, 0xF9u, 0xF9u, 0xF8u,
    0xF8u, 0xF7u, 0xF6u, 0xF5u, 0xF4u, 0xF3u, 0xF2u, 0xF1u, 0xF0u, 0xEEu, 0xECu, 0xEAu, 0xE8u, 0xE6u, 0xE4u, 0xE2u,
    0xE0u, 0xDCu, 0xD8u, 0xD4u, 0xD0u, 0xCCu, 0xC8u, 0xC4u, 0xC0u, 0xB8u, 0xB0u, 0xA8u, 0xA0u, 0x98u, 0x90u, 0x00u,
};

__device__ __forceinline__ uint32_t e4m3x4_to_s8x4_lut(uint32_t u) {
    const uint32_t b0 = __ldg(&k_e4m3_to_s8_q4[u & 0xFFu]);
    const uint32_t b1 = __ldg(&k_e4m3_to_s8_q4[(u >> 8) & 0xFFu]);
    const uint32_t b2 = __ldg(&k_e4m3_to_s8_q4[(u >> 16) & 0xFFu]);
    const uint32_t b3 = __ldg(&k_e4m3_to_s8_q4[u >> 24]);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void mma_m16n8k32_s8_bias(int32_t (&d)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1) {
    constexpr int32_t k_bias = 0x4B400000;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(k_bias));
}

__device__ __forceinline__ void unbias_s32x4(const int32_t (&t)[4], float (&f)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = __uint_as_float(static_cast<uint32_t>(t[i])) - 12582912.0f;
}

constexpr int fp8_block_smem_bytes(bool is_up, int tm) noexcept {
    constexpr int k_stages = 3;
    const int bk = (is_up && tm == 128) ? 128 : 64;
    return k_stages * (tm * bk + k_tn * bk);
}

constexpr int fp8_smem_bytes(int fmt, int k, int tm, bool is_up = true) noexcept {
    if (fmt == k_fmt_fp8_block) return fp8_block_smem_bytes(is_up, tm);
    const int a_stages = 3;
    const int w_stages = fmt == k_fmt_mxfp8 ? 4 : 3;
    const int a_bytes = a_stages * tm * 128;
    const int w_bytes = w_stages * k_tn * 80;
    const int sc_bytes = fmt == k_fmt_mxfp8 ? k_tn * (k / 32) : 0;
    return a_bytes + w_bytes + sc_bytes;
}

template <WgemmMode k_mode, int k_tm>
struct WgemmFp8BlockCfg {
    static constexpr bool k_wide_k = (k_mode == WgemmMode::up && k_tm == 128);
    static constexpr int k_bk = k_wide_k ? 128 : 64;
    static constexpr int k_stages = 3;
    static constexpr int k_min_blocks = k_wide_k ? 1 : 2;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_bk;
    static constexpr int k_off_w = k_stages * k_a_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_stages * k_w_bytes;
    static_assert(k_tm == 32 || k_tm == 128);
    static_assert(k_smem_bytes <= 101376);
};

static_assert(WgemmFp8BlockCfg<WgemmMode::up, 32>::k_smem_bytes == fp8_block_smem_bytes(true, 32));
static_assert(WgemmFp8BlockCfg<WgemmMode::up, 128>::k_smem_bytes == fp8_block_smem_bytes(true, 128));
static_assert(WgemmFp8BlockCfg<WgemmMode::down, 32>::k_smem_bytes == fp8_block_smem_bytes(false, 32));
static_assert(WgemmFp8BlockCfg<WgemmMode::down, 128>::k_smem_bytes == fp8_block_smem_bytes(false, 128));

template <int kH, int kI, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmFp8BlockCfg<k_mode, k_tm>::k_min_blocks)
wgemm_fp8_block_kernel(const Wgemm8BitArgs<uint8_t> g) {
    using C = WgemmFp8BlockCfg<k_mode, k_tm>;
    constexpr bool k_split = (k_mode == WgemmMode::up);
    constexpr int k_mt_max = k_tm / 16;
    const int hidden = kH > 0 ? kH : g.hidden;
    const int inter = kI > 0 ? kI : g.inter;
    const int k_cols = k_k > 0 ? k_k : g.k;
    const int n_ks = k_cols / C::k_bk;
    const int n_sblks = k_cols >> 7;
    const int ne = k_split ? 2 * inter : hidden;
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
    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;

    const uint8_t* code_tile =
        k_split ? (g.codes + (static_cast<int64_t>(e) * ne + n_tile * 64) * k_cols)
                : (g.codes + (static_cast<int64_t>(e) * ne + n0) * k_cols);
    const int64_t second_half_bytes =
        k_split ? (static_cast<int64_t>(inter) * k_cols) : (static_cast<int64_t>(64) * k_cols);

    const auto* sf = static_cast<const float*>(g.scales);
    const float* blk_scale_g = nullptr;
    const float* blk_scale_u = nullptr;
    if constexpr (k_split) {
        const int64_t inter_blks = static_cast<int64_t>(inter >> 7);
        blk_scale_g = sf + (static_cast<int64_t>(e) * (2 * inter_blks) + (n_tile >> 1)) * n_sblks;
        blk_scale_u = blk_scale_g + inter_blks * n_sblks;
    } else {
        const int64_t row_blks = static_cast<int64_t>(ne >> 7);
        blk_scale_g = sf + (static_cast<int64_t>(e) * row_blks + n_tile) * n_sblks;
        blk_scale_u = blk_scale_g;
    }

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t w_smem_addr = smem_addr(w_smem);
    constexpr int k_t_per_row = C::k_bk / 16;
    constexpr int k_rows_per_pass = k_nt / k_t_per_row;
    const int r_ld_g = tid / k_t_per_row;
    const int ch_ld_g = tid & (k_t_per_row - 1);
    const uint32_t adst0 = C::k_wide_k
                               ? static_cast<uint32_t>(2 * swizzle_chunk<8>(r_ld_g, ch_ld_g))
                               : swizzle_a64(r_ld_g, ch_ld_g);
    const uint32_t wdst0 = adst0;
    const uint32_t a_off0 = C::k_wide_k
                                ? static_cast<uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4))
                                : swizzle_a64(lane & 15, lane >> 4);
    const int mat = lane >> 3;
    const int w_row_ld = k_split ? ((mat >> 1) * 64 + warp * 8 + (lane & 7))
                                 : (warp * 16 + (mat >> 1) * 8 + (lane & 7));
    const uint32_t w_off0 = C::k_wide_k
                                ? static_cast<uint32_t>(2 * swizzle_chunk<8>(w_row_ld, mat & 1))
                                : swizzle_a64(w_row_ld, mat & 1);

    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int mact = min((n + 15) / 16, k_mt_max);

    constexpr int k_a_iters = (k_tm + k_rows_per_pass - 1) / k_rows_per_pass;
    const uint8_t* asrc[k_a_iters];
    uint32_t asz_mask = 0u;
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int r = r_ld_g + k_rows_per_pass * i;
        if (r < k_tm) {
            const int rr = r < n ? r : 0;
            const uint8_t* arow =
                k_split ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_cols)
                        : (g.a + static_cast<std::size_t>(pb + rr) * k_cols);
            asrc[i] = arow + ch_ld_g * 16;
            if (r < n) asz_mask |= (1u << i);
        } else {
            asrc[i] = nullptr;
        }
    }
    const uint8_t* wsrc = code_tile + static_cast<int64_t>(r_ld_g) * k_cols + ch_ld_g * 16;

    auto load_stage = [&](uint32_t a_slot, uint32_t w_slot) SEPPIA_INLINE_LAMBDA {
        if constexpr (C::k_wide_k) {
            cp_async16_256b(w_smem_addr + w_slot + wdst0, wsrc);
            cp_async16_256b(w_smem_addr + w_slot + wdst0 + 4096u,
                            wsrc + static_cast<int64_t>(32) * k_cols);
            cp_async16_256b(w_smem_addr + w_slot + wdst0 + 8192u, wsrc + second_half_bytes);
            cp_async16_256b(w_smem_addr + w_slot + wdst0 + 12288u,
                            wsrc + second_half_bytes + static_cast<int64_t>(32) * k_cols);
        } else {
            cp_async16_256b(w_smem_addr + w_slot + wdst0, wsrc);
            cp_async16_256b(w_smem_addr + w_slot + wdst0 + 4096u, wsrc + second_half_bytes);
        }
        wsrc += C::k_bk;
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            if constexpr (k_tm >= k_rows_per_pass) {
                cp_async16(a_smem_addr + a_slot + adst0 + static_cast<uint32_t>(i * 4096),
                           asrc[i], (asz_mask & (1u << i)) ? 16 : 0);
                asrc[i] += C::k_bk;
            } else {
                if (tid < k_tm * k_t_per_row) {
                    cp_async16(a_smem_addr + a_slot + adst0, asrc[0],
                               (asz_mask & 1u) ? 16 : 0);
                    asrc[0] += C::k_bk;
                }
            }
        }
    };

    load_stage(0u, 0u);
    cp_async_commit();
    if (n_ks > 1) {
        load_stage(static_cast<uint32_t>(C::k_a_bytes), static_cast<uint32_t>(C::k_w_bytes));
    }
    cp_async_commit();

    float acc[k_mt_max][2][4];
    zero_acc(acc);

    uint32_t a_rd = 0u;
    uint32_t w_rd = 0u;
    uint32_t a_wr = static_cast<uint32_t>(2 * C::k_a_bytes);
    uint32_t w_wr = static_cast<uint32_t>(2 * C::k_w_bytes);

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        cp_async_wait<1>();
        __syncthreads();
        if (ks + 2 < n_ks) {
            load_stage(a_wr, w_wr);
            a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_stages);
            w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_stages);
        }
        cp_async_commit();

        const int sblk = C::k_wide_k ? ks : (ks >> 1);
        const float sg = __ldg(blk_scale_g + sblk);
        const float su = k_split ? __ldg(blk_scale_u + sblk) : sg;
        if constexpr (C::k_wide_k) {
            const uint32_t a_stage = a_smem_addr + a_rd;
            const uint32_t w_stage = w_smem_addr + w_rd;
#pragma unroll
            for (int half_k = 0; half_k < 2; ++half_k) {
                const uint32_t w_k0 = w_stage + (w_off0 ^ static_cast<uint32_t>((half_k * 2) << 5));
                const uint32_t w_k1 =
                    w_stage + (w_off0 ^ static_cast<uint32_t>((half_k * 2 + 1) << 5));
                uint32_t b0[4];
                uint32_t b1[4];
                ldmatrix_x4(b0, w_k0);
                ldmatrix_x4(b1, w_k1);
                const uint32_t a_k0 =
                    a_stage + (a_off0 ^ static_cast<uint32_t>((half_k * 2) << 5));
                const uint32_t a_k1 =
                    a_stage + (a_off0 ^ static_cast<uint32_t>((half_k * 2 + 1) << 5));
                uint32_t a0[4];
                ldmatrix_x4(a0, a_k0);
#pragma unroll
                for (int mt = 0; mt < k_mt_max; ++mt) {
                    if (mt < mact) {
                        uint32_t a1[4];
                        ldmatrix_x4(a1, a_k1 + static_cast<uint32_t>(mt * 2048));
                        float t0[4];
                        float t1[4];
                        mma_m16n8k32_e4m3_z(t0, a0, b0[0], b0[1]);
                        mma_m16n8k32_e4m3_z(t1, a0, b0[2], b0[3]);
                        if (mt + 1 < mact) {
                            ldmatrix_x4(a0, a_k0 + static_cast<uint32_t>((mt + 1) * 2048));
                        }
                        mma_m16n8k32_e4m3_acc(t0, a1, b1[0], b1[1]);
                        mma_m16n8k32_e4m3_acc(t1, a1, b1[2], b1[3]);
                        accum_scaled_mma(acc[mt], t0, t1, sg, sg, su, su);
                        asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
                    }
                }
            }
        } else {
            const uint32_t w_base = w_smem_addr + w_rd + w_off0;
            uint32_t b0[4];
            uint32_t b1[4];
            ldmatrix_x4(b0, w_base);
            ldmatrix_x4(b1, w_base ^ 32u);

            const uint32_t a_k0 = a_smem_addr + a_rd + a_off0;
            const uint32_t a_k1 = a_smem_addr + a_rd + (a_off0 ^ 32u);
#pragma unroll
            for (int mt = 0; mt < k_mt_max; ++mt) {
                if (mt < mact) {
                    uint32_t a0[4];
                    uint32_t a1[4];
                    ldmatrix_x4(a0, a_k0 + static_cast<uint32_t>(mt * 1024));
                    ldmatrix_x4(a1, a_k1 + static_cast<uint32_t>(mt * 1024));
                    float t0[4];
                    float t1[4];
                    mma_m16n8k32_e4m3_z(t0, a0, b0[0], b0[1]);
                    mma_m16n8k32_e4m3_z(t1, a0, b0[2], b0[3]);
                    mma_m16n8k32_e4m3_acc(t0, a1, b1[0], b1[1]);
                    mma_m16n8k32_e4m3_acc(t1, a1, b1[2], b1[3]);
                    accum_scaled_mma(acc[mt], t0, t1, sg, sg, su, su);
                    // Scheduling barrier keeps ptxas from overlapping mt tiles and blowing past 128 regs.
                    asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
                }
            }
        }

        a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_stages);
        w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_stages);
    }
    cp_async_wait<0>();
    __syncthreads();

    store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, true>(
        smem, acc, mact, n, pb, n0, tid, warp, lane, c, hidden, inter, g.a_scales, g.w, g.out);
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

template <int k_fmt, int k_k, int k_tm>
struct WgemmFp8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 3;
    static constexpr int k_ws = k_fmt == k_fmt_mxfp8 ? 4 : 3;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes =
        k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wcode_bytes = 64;
    static constexpr int k_wstride_bytes = 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_sc_bytes = k_fmt == k_fmt_mxfp8 ? k_tn * k_scale_row_bytes : 0;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_smem_bytes = k_off_sc + k_sc_bytes;
    static_assert((k_k == 0 || (k_k % k_bk == 0 && k_scale_row_bytes % 4 == 0)) &&
                  k_smem_bytes <= 101376);
};

template <int kH, int kI, int k_fmt, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmFp8Cfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_fp8_kernel(const Wgemm8BitArgs<uint8_t> g) {
    using C = WgemmFp8Cfg<k_fmt, k_k, k_tm>;
    const int hidden = kH > 0 ? kH : g.hidden;
    const int inter = kI > 0 ? kI : g.inter;
    const int k_cols = k_k > 0 ? k_k : g.k;
    const int n_ks = k_cols / C::k_bk;
    const int ne = k_mode == WgemmMode::up ? 2 * inter : hidden;
    const int ntiles_n = ne / k_tn;
    const int code_row_bytes =
        k_k > 0 ? C::k_code_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 2 : k_cols);
    const int scale_row_bytes =
        k_k > 0 ? C::k_scale_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 16 : k_cols / 32);
    const int sc_bytes = k_fmt == k_fmt_mxfp8 ? (k_tn * scale_row_bytes) : 0;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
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
    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * ne + n0) * code_row_bytes;
    const int64_t second_half_bytes = static_cast<int64_t>(64) * code_row_bytes;
    const uint8_t* scale_tile = static_cast<const uint8_t*>(g.scales) +
                                (static_cast<int64_t>(e) * ne + n0) * scale_row_bytes;

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc0 =
        code_tile + static_cast<int64_t>(tid / k_cpr) * code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 = static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* ssrc =
        (k_fmt == k_fmt_nvfp4) ? (scale_tile + static_cast<int64_t>(tid) * scale_row_bytes)
                               : nullptr;

    if constexpr (k_fmt == k_fmt_mxfp8) {
        for (int id = tid; id < sc_bytes / 4; id += k_nt) {
            const int row = (id * 4) / scale_row_bytes;
            const int col = (id * 4) % scale_row_bytes;
            cp_async4(sc_smem + id * 4,
                      scale_tile + static_cast<int64_t>(row) * scale_row_bytes + col);
        }
    }

    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;
    const float factor = k_fmt == k_fmt_nvfp4 ? (__ldg(g.factors + e) * (1.0f / 64.0f)) : 1.0f;

    const uint8_t* asrc[k_tm / 32];
    int asz[k_tm / 32];
    init_a_ptrs_8bit<k_mode, k_tm>(g.a, g.w, k_cols, pb, n, tid, asrc, asz);
    auto load_a = [&](uint32_t stage) SEPPIA_INLINE_LAMBDA {
        load_a_stage_8bit<k_tm, C::k_bk>(a_smem_addr, stage, adst0, asrc, asz);
    };
    auto load_w = [&](uint32_t slot) SEPPIA_INLINE_LAMBDA {
        load_w_stage_8bit<k_fmt == k_fmt_nvfp4, C::k_wcode_bytes, C::k_wstride_bytes>(
            w_smem, slot, wdst0, tid, second_half_bytes, wsrc0, ssrc);
    };

        if constexpr (k_fmt == k_fmt_mxfp8) {
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            cp_async_commit();
            load_w(static_cast<uint32_t>(2 * C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
            cp_async_commit();
        } else {
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
            cp_async_commit();
        }

        const int mact = min((n + 15) / 16, k_tm / 16);
        float acc[k_tm / 16][2][4];
        zero_acc(acc);

        auto kloop = [&](auto mt_c) SEPPIA_INLINE_LAMBDA {
            constexpr int k_mt = std::decay_t<decltype(mt_c)>::value;
            uint32_t a_rd = 0u;
            uint32_t w_rd = 0u;
            uint32_t a_wr = static_cast<uint32_t>((C::k_as - 1) * C::k_a_bytes);
            uint32_t w_wr = static_cast<uint32_t>((C::k_ws - 1) * C::k_w_bytes);

#pragma unroll 1
            for (int ks = 0; ks < n_ks; ++ks) {
                if constexpr (k_fmt == k_fmt_nvfp4) {
                    cp_async_wait<1>();
                    __syncthreads();
                    if (ks + 2 < n_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    const unsigned char* ws = w_smem + w_rd;
                    auto decode_nv = [&](int kk, uint32_t (&b0)[2], uint32_t (&b1)[2],
                                         float2 (&sm)[2]) SEPPIA_INLINE_LAMBDA {
                        const int my_nt = c >> 1;
                        const int my_row = warp * 16 + my_nt * 8 + (lane >> 2);
                        const uint16_t sb = *reinterpret_cast<const uint16_t*>(
                            ws + my_row * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                        const uint32_t s0_b = sb & 0xFFu;
                        const uint32_t s1_b = sb >> 8;
                        const bool my_dom = (s0_b >= s1_b);
                        const float2 sf = fp8x::e4m3x2_to_f32x2(sb);
                        const float smax_f = my_dom ? sf.x : sf.y;
                        const float smin_f = my_dom ? sf.y : sf.x;
                        const float r =
                            smax_f > 0.0f ? (64.0f * smin_f * __frcp_rn(smax_f)) : 0.0f;
                        const uint32_t my_lut =
                            fp8x::f32x4_to_e4m3x4(lut_m0 * r, lut_m1 * r, lut_m2 * r, lut_m3 * r);
                        const uint32_t dyn_lo[2] = {
                            __shfl_sync(0xFFFFFFFFu, my_lut, base_lane | 0),
                            __shfl_sync(0xFFFFFFFFu, my_lut, base_lane | 2),
                        };
                        const uint32_t dyn_hi[2] = {
                            __shfl_sync(0xFFFFFFFFu, my_lut, base_lane | 1),
                            __shfl_sync(0xFFFFFFFFu, my_lut, base_lane | 3),
                        };
                        const bool b0_dom[2] = {
                            __shfl_sync(0xFFFFFFFFu, my_dom ? 1 : 0, base_lane | 0) != 0,
                            __shfl_sync(0xFFFFFFFFu, my_dom ? 1 : 0, base_lane | 2) != 0,
                        };
                        sm[0] = make_float2(
                            __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c) * 4 + 0),
                            __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c + 1) * 4 + 0));
                        sm[1] = make_float2(
                            __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c) * 4 + 2),
                            __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c + 1) * 4 + 2));
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int row = warp * 16 + nt * 8 + (lane >> 2);
                            const uint32_t l0_lo = b0_dom[nt] ? k_nvfp4_fp8_lut_lo : dyn_lo[nt];
                            const uint32_t l0_hi = b0_dom[nt] ? k_nvfp4_fp8_lut_hi : dyn_hi[nt];
                            const uint32_t l1_lo = b0_dom[nt] ? dyn_lo[nt] : k_nvfp4_fp8_lut_lo;
                            const uint32_t l1_hi = b0_dom[nt] ? dyn_hi[nt] : k_nvfp4_fp8_lut_hi;
                            const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                            const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                            b0[nt] = e2m1x4_lut_e4m3x4(u0, l0_lo, l0_hi);
                            b1[nt] = e2m1x4_lut_e4m3x4(u1, l1_lo, l1_hi);
                        }
                    };
                    uint32_t b0_a[2], b1_a[2], b0_b[2], b1_b[2];
                    float2 sm_a[2], sm_b[2];
                    decode_nv(0, b0_a, b1_a, sm_a);
                    auto run_kk = [&](auto kk_c, const uint32_t (&bc0)[2], const uint32_t (&bc1)[2],
                                      const float2 (&smc)[2], uint32_t (&bn0)[2],
                                      uint32_t (&bn1)[2], float2 (&smn)[2])
                                      SEPPIA_INLINE_LAMBDA {
                        constexpr int k_kk = std::decay_t<decltype(kk_c)>::value;
                        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(k_kk << 5));
                        uint32_t a0[4], a1[4];
                        ldmatrix_x4(a0, a_kk);
                        constexpr int k_mid = k_mt / 2;
#pragma unroll
                        for (int mt = 0; mt < k_mt; ++mt) {
                            uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                            uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                            if (mt + 1 < k_mt) {
                                ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                            }
                            if constexpr (k_kk < 3) {
                                if (mt == k_mid) decode_nv(k_kk + 1, bn0, bn1, smn);
                            }
                            float t0[4], t1[4];
                            mma_m16n8k32_e4m3_z(t0, ac, bc0[0], bc1[0]);
                            mma_m16n8k32_e4m3_z(t1, ac, bc0[1], bc1[1]);
                            accum_scaled_mma(acc[mt], t0, t1, smc[0].x, smc[0].y, smc[1].x,
                                             smc[1].y);
                        }
                    };
                    run_kk(std::integral_constant<int, 0>{}, b0_a, b1_a, sm_a, b0_b, b1_b, sm_b);
                    run_kk(std::integral_constant<int, 1>{}, b0_b, b1_b, sm_b, b0_a, b1_a, sm_a);
                    run_kk(std::integral_constant<int, 2>{}, b0_a, b1_a, sm_a, b0_b, b1_b, sm_b);
                    run_kk(std::integral_constant<int, 3>{}, b0_b, b1_b, sm_b, b0_a, b1_a, sm_a);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                } else {
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    auto run_half = [&](int sub, const unsigned char* ws) SEPPIA_INLINE_LAMBDA {
#pragma unroll 1
                        for (int lkk = 0; lkk < 2; ++lkk) {
                            const int kk = sub * 2 + lkk;
                            uint32_t b0[2], b1[2];
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int row = warp * 16 + nt * 8 + (lane >> 2);
                                b0[nt] = *reinterpret_cast<const uint32_t*>(
                                    ws + row * C::k_wstride_bytes + lkk * 32 + c * 4);
                                b1[nt] = *reinterpret_cast<const uint32_t*>(
                                    ws + row * C::k_wstride_bytes + lkk * 32 + 16 + c * 4);
                            }
                            float s0[2], s1[2];
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int col0 = warp * 16 + nt * 8 + c * 2;
                                s0[nt] = e8m0_to_f32(sc_smem[col0 * scale_row_bytes + ks * 4 + kk]);
                                s1[nt] = e8m0_to_f32(sc_smem[(col0 + 1) * scale_row_bytes + ks * 4 + kk]);
                            }
                            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                            uint32_t a0[4], a1[4];
                            ldmatrix_x4(a0, a_kk);
#pragma unroll
                            for (int mt = 0; mt < k_mt; ++mt) {
                                uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                                if (mt + 1 < k_mt) {
                                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                                }
                                float t0[4], t1[4];
                                mma_m16n8k32_e4m3_z(t0, ac, b0[0], b1[0]);
                                mma_m16n8k32_e4m3_z(t1, ac, b0[1], b1[1]);
                                accum_scaled_mma(acc[mt], t0, t1, s0[0], s1[0], s0[1], s1[1]);
                            }
                        }
                    };
                    cp_async_wait<2>();
                    __syncthreads();
                    if (ks + 1 < n_ks) {
                        load_w(w_wr);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half(0, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);

                    cp_async_wait<2>();
                    __syncthreads();
                    if (ks + 2 < n_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half(1, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                }
            }
            cp_async_wait<0>();
        };

    dispatch_mact<k_tm>(mact, kloop);
    store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap>(
        acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out, hidden, inter);
}

constexpr int int8_smem_bytes(int fmt, int k, int tm) noexcept {
    if (tm <= 32) {
        const int a_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
        const int w_stages = 3;
        const int sc_bytes = fmt == k_fmt_nvfp4 ? 0 : k_tn * (k / 32);
        return a_stages * tm * 128 + w_stages * k_tn * 80 + sc_bytes;
    }
    const int a_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
    const int w_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
    const int w_stride = fmt == k_fmt_nvfp4 ? 48 : 80;
    return a_stages * tm * 64 + w_stages * k_tn * w_stride;
}

template <int k_fmt, int k_k, int k_tm>
struct WgemmInt8Cfg {
    static constexpr int k_bk = k_tm <= 32 ? 128 : 64;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_mt_max = k_tm / 16;
    static constexpr int k_as = k_fmt == k_fmt_nvfp4 ? 3 : 2;
    static constexpr int k_ws = (k_fmt == k_fmt_nvfp4 || k_tm <= 32) ? 3 : 2;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wcode_bytes = (k_tm <= 32 || k_fmt == k_fmt_mxfp8) ? 64 : 32;
    static constexpr int k_wstride_bytes = (k_tm > 32 && k_fmt == k_fmt_nvfp4) ? 48 : 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_sc_bytes =
        (k_tm <= 32 && k_fmt == k_fmt_mxfp8) ? (k_tn * k_scale_row_bytes) : 0;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_smem_bytes = k_off_sc + k_sc_bytes;
    static constexpr int k_min_blocks = 2;
    static_assert((k_k == 0 || (k_k % 128 == 0 && k_scale_row_bytes % 4 == 0)) &&
                  k_smem_bytes <= 49152);
};

template <int kH, int kI, int k_fmt, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmInt8Cfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_int8_kernel(const Wgemm8BitArgs<int8_t> g) {
    using C = WgemmInt8Cfg<k_fmt, k_k, k_tm>;
    const int hidden = kH > 0 ? kH : g.hidden;
    const int inter = kI > 0 ? kI : g.inter;
    const int k_cols = k_k > 0 ? k_k : g.k;
    const int n_ks = k_cols / C::k_bk;
    const int ne = k_mode == WgemmMode::up ? 2 * inter : hidden;
    const int ntiles_n = ne / k_tn;
    const int code_row_bytes =
        k_k > 0 ? C::k_code_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 2 : k_cols);
    const int scale_row_bytes =
        k_k > 0 ? C::k_scale_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 16 : k_cols / 32);
    const int sc_bytes = (k_tm <= 32 && k_fmt == k_fmt_mxfp8) ? (k_tn * scale_row_bytes) : 0;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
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
    const int n0 = (blk % ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * ne + n0) * code_row_bytes;
    const uint8_t* scale_tile = static_cast<const uint8_t*>(g.scales) +
                                (static_cast<int64_t>(e) * ne + n0) * scale_row_bytes;

    if constexpr (k_tm <= 32 && k_fmt == k_fmt_mxfp8) {
        for (int id = tid; id < sc_bytes / 4; id += k_nt) {
            const int row = (id * 4) / scale_row_bytes;
            const int col = (id * 4) % scale_row_bytes;
            cp_async4(sc_smem + id * 4,
                      scale_tile + static_cast<int64_t>(row) * scale_row_bytes + col);
        }
    }

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 =
        C::k_bk == 64 ? swizzle_a64(tid >> 2, tid & 3)
                      : static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    const uint32_t a_off0 =
        C::k_bk == 64 ? swizzle_a64(lane & 15, lane >> 4)
                      : static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc =
        code_tile + static_cast<int64_t>(tid / k_cpr) * code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 =
        static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* ssrc =
        (k_fmt == k_fmt_nvfp4) ? (scale_tile + static_cast<int64_t>(tid) * scale_row_bytes)
                               : nullptr;

    constexpr int k_a_iters = C::k_bk == 64 ? (k_tm / 64) : (k_tm / 32);
    constexpr int k_a_rstep = C::k_bk == 64 ? 64 : 32;
    const int8_t* asrc[k_a_iters];
    uint32_t asz_mask = 0u;
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int r = (C::k_bk == 64 ? (tid >> 2) : (tid >> 3)) + k_a_rstep * i;
        const int rr = r < n ? r : 0;
        const int8_t* arow = k_mode == WgemmMode::up
                                 ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_cols)
                                 : (g.a + static_cast<std::size_t>(pb + rr) * k_cols);
        asrc[i] = arow + (C::k_bk == 64 ? (tid & 3) : (tid & 7)) * 16;
        if (r < n) asz_mask |= (1u << i);
    }
    auto load_a = [&](uint32_t stage) SEPPIA_INLINE_LAMBDA {
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            cp_async16(a_smem_addr + stage + adst0 + static_cast<uint32_t>(i * k_a_rstep * C::k_bk),
                       asrc[i], (asz_mask & (1u << i)) ? 16 : 0);
            asrc[i] += C::k_bk;
        }
    };
    auto load_w = [&](uint32_t w_slot) SEPPIA_INLINE_LAMBDA {
        unsigned char* ws = w_smem + w_slot;
        cp_async16(ws + wdst0, wsrc);
        if constexpr (k_cpr == 4) {
            cp_async16(ws + wdst0 + static_cast<uint32_t>(64 * C::k_wstride_bytes),
                       wsrc + static_cast<int64_t>(64) * code_row_bytes);
        }
        wsrc += C::k_wcode_bytes;
        if constexpr (k_fmt == k_fmt_nvfp4) {
            if (tid < k_tn) {
                if constexpr (k_tm <= 32) {
                    cp_async8(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                    ssrc += 8;
                } else {
                    cp_async4(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                    ssrc += 4;
                }
            }
        }
    };

    load_w(0u);
    load_a(0u);
    cp_async_commit();
    if constexpr (k_fmt == k_fmt_nvfp4) {
        if (n_ks > 1) {
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
        }
        cp_async_commit();
    } else if constexpr (k_tm <= 32) {
        load_w(static_cast<uint32_t>(C::k_w_bytes));
        cp_async_commit();
    }

    const int mact = min((n + 15) / 16, C::k_mt_max);
    float acc[C::k_mt_max][2][4];
    zero_acc(acc);

    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;

    uint32_t a_rd = 0u;
    uint32_t w_rd = 0u;
    uint32_t a_wr = static_cast<uint32_t>((C::k_as - 1) * C::k_a_bytes);
    uint32_t w_wr = static_cast<uint32_t>((C::k_ws - 1) * C::k_w_bytes);

    auto run_nvfp4_64 = [&](uint32_t a_stage, const unsigned char* ws, int half) SEPPIA_INLINE_LAMBDA {
        const int my_nt = c >> 1;
        const int my_row = warp * 16 + my_nt * 8 + (lane >> 2);
        const uint32_t my_sc = *reinterpret_cast<const uint32_t*>(
            ws + my_row * C::k_wstride_bytes + C::k_wcode_bytes + half * 4);
        const uint32_t smax_b = max_u8x4(my_sc);
        const float smax_f = e4m3_pos_to_f32(smax_b);
        const float my_inv = smax_f > 0.0f ? (k_e2m1_int_scale * __frcp_rn(smax_f)) : 0.0f;
        const float row_inv[2] = {
            __shfl_sync(0xFFFFFFFFu, my_inv, base_lane | 0),
            __shfl_sync(0xFFFFFFFFu, my_inv, base_lane | 2),
        };
        const uint32_t sc_w[2] = {
            __shfl_sync(0xFFFFFFFFu, my_sc, base_lane | 0),
            __shfl_sync(0xFFFFFFFFu, my_sc, base_lane | 2),
        };
        const float2 sm[2] = {
            make_float2(__shfl_sync(0xFFFFFFFFu, smax_f, (2 * c) * 4 + 0),
                        __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c + 1) * 4 + 0)),
            make_float2(__shfl_sync(0xFFFFFFFFu, smax_f, (2 * c) * 4 + 2),
                        __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c + 1) * 4 + 2)),
        };

        uint32_t b0[2][2], b1[2][2];
#pragma unroll
        for (int lkk = 0; lkk < 2; ++lkk) {
            const int kk = half * 2 + lkk;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t shift = (lkk * 16) + ((c & 2) ? 8 : 0);
                const uint32_t sb_cur = (sc_w[nt] >> shift) & 0xFFu;
                const float r = e4m3_pos_to_f32(sb_cur) * row_inv[nt];
                const uint32_t lut = e2m1_lut_u8x4(lut_m0, lut_m1, lut_m2, lut_m3, r);
                const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                    ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                    ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                b0[lkk][nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi);
                b1[lkk][nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi);
            }
        }

        const uint32_t a_kk0 = a_stage + (a_off0 ^ static_cast<uint32_t>((half * 2) << 5));
        const uint32_t a_kk1 = a_stage + (a_off0 ^ static_cast<uint32_t>((half * 2 + 1) << 5));
        uint32_t af0[4];
        ldmatrix_x4(af0, a_kk0);
#pragma unroll
        for (int mt = 0; mt < C::k_mt_max; ++mt) {
            if (mt < mact) {
                uint32_t af1[4];
                ldmatrix_x4(af1, a_kk1 + static_cast<uint32_t>(mt * 16 * C::k_bk));
                int32_t t0[4], t1[4];
                mma_m16n8k32_s8_bias(t0, af0, b0[0][0], b1[0][0]);
                mma_m16n8k32_s8_bias(t1, af0, b0[0][1], b1[0][1]);
                if (mt + 1 < mact) {
                    ldmatrix_x4(af0, a_kk0 + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                }
                mma_m16n8k32_s8(t0, af1, b0[1][0], b1[1][0]);
                mma_m16n8k32_s8(t1, af1, b0[1][1], b1[1][1]);
                float f0[4], f1[4];
                unbias_s32x4(t0, f0);
                unbias_s32x4(t1, f1);
                accum_scaled_mma(acc[mt], f0, f1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
                // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }
        }
    };

    auto run_mxfp8_kk = [&](uint32_t a_kk, const uint32_t (&b0)[2], const uint32_t (&b1)[2],
                            const float2 (&sm)[2]) SEPPIA_INLINE_LAMBDA {
        uint32_t a0[4], a1[4];
        ldmatrix_x4(a0, a_kk);
#pragma unroll
        for (int mt = 0; mt < C::k_mt_max; ++mt) {
            if (mt < mact) {
                uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                if (mt + 1 < mact) {
                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                }
                int32_t t0[4], t1[4];
                mma_m16n8k32_s8_bias(t0, ac, b0[0], b1[0]);
                mma_m16n8k32_s8_bias(t1, ac, b0[1], b1[1]);
                float f0[4], f1[4];
                unbias_s32x4(t0, f0);
                unbias_s32x4(t1, f1);
                accum_scaled_mma(acc[mt], f0, f1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
                // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }
        }
    };

    auto run_mxfp8_64 = [&](uint32_t a_stage, const unsigned char* ws, int kk_base,
                            int sc_base) SEPPIA_INLINE_LAMBDA {
#pragma unroll 1
        for (int lkk = 0; lkk < 2; ++lkk) {
            uint32_t b0[2], b1[2];
            float2 sm[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const uint32_t r0 = *reinterpret_cast<const uint32_t*>(
                    ws + row * C::k_wstride_bytes + lkk * 32 + c * 4);
                const uint32_t r1 = *reinterpret_cast<const uint32_t*>(
                    ws + row * C::k_wstride_bytes + lkk * 32 + 16 + c * 4);
                b0[nt] = e4m3x4_to_s8x4_lut(r0);
                b1[nt] = e4m3x4_to_s8x4_lut(r1);
                const int col0 = warp * 16 + nt * 8 + c * 2;
                const int sc_col = sc_base + lkk;
                if constexpr (k_tm <= 32) {
                    sm[nt] = make_float2(
                        e8m0_to_f32(sc_smem[col0 * scale_row_bytes + sc_col]),
                        e8m0_to_f32(sc_smem[(col0 + 1) * scale_row_bytes + sc_col]));
                } else {
                    sm[nt] = make_float2(
                        e8m0_to_f32(__ldg(scale_tile + static_cast<int64_t>(col0) * scale_row_bytes +
                                          sc_col)),
                        e8m0_to_f32(__ldg(scale_tile +
                                          static_cast<int64_t>(col0 + 1) * scale_row_bytes +
                                          sc_col)));
                }
            }
            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>((kk_base + lkk) << 5));
            run_mxfp8_kk(a_kk, b0, b1, sm);
        }
    };

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        if constexpr (k_fmt == k_fmt_nvfp4) {
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 2 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();

            const uint32_t a_stage = a_smem_addr + a_rd;
            const unsigned char* ws = w_smem + w_rd;
            run_nvfp4_64(a_stage, ws, 0);
            if constexpr (C::k_bk == 128) run_nvfp4_64(a_stage, ws, 1);

            a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
        } else if constexpr (k_tm <= 32) {
            const uint32_t a_stage = a_smem_addr + a_rd;
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr ^= static_cast<uint32_t>(C::k_a_bytes);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            run_mxfp8_64(a_stage, w_smem + w_rd, 0, ks * 4);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);

            cp_async_wait<1>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_w(w_wr);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            run_mxfp8_64(a_stage, w_smem + w_rd, 2, ks * 4 + 2);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            a_rd ^= static_cast<uint32_t>(C::k_a_bytes);
        } else {
            cp_async_wait<0>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr ^= static_cast<uint32_t>(C::k_a_bytes);
                w_wr ^= static_cast<uint32_t>(C::k_w_bytes);
            }
            cp_async_commit();

            run_mxfp8_64(a_smem_addr + a_rd, w_smem + w_rd, 0, ks * 2);
            a_rd ^= static_cast<uint32_t>(C::k_a_bytes);
            w_rd ^= static_cast<uint32_t>(C::k_w_bytes);
        }
    }
    cp_async_wait<0>();

    const float factor =
        k_fmt == k_fmt_nvfp4 ? (__ldg(g.factors + e) * (1.0f / k_e2m1_int_scale)) : 4.0f;
    store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap>(
        acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out, hidden, inter);
}

struct WgemmQ8Args {
    const uint8_t* codes = nullptr;
    const int8_t* a = nullptr;
    const float2* a_ds = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
    int hidden = 0;
    int inter = 0;
    int k = 0;
};

template <int k_tm, ExpertFormat k_fmt>
struct WgemmQ8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr bool k_compact =
        (k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    static constexpr int k_as = 2;
    static constexpr int k_ws = 2;
    static constexpr int k_wstride_bytes = k_compact ? 80 : 112;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_ads_bytes = k_tm * 4 * static_cast<int>(sizeof(float2));
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_ads = k_as * k_a_bytes;
    static constexpr int k_off_w = k_off_ads + k_as * k_ads_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_tm == 32 || k_tm == 64);
    static_assert(k_smem_bytes <= 49152);
};

template <ExpertFormat k_fmt>
constexpr int smem_for_tile(int tile_m) noexcept {
    return tile_m == 32 ? WgemmQ8Cfg<32, k_fmt>::k_smem_bytes
                        : WgemmQ8Cfg<64, k_fmt>::k_smem_bytes;
}

constexpr int q8_smem_bytes(int tile_m, ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::q5_k) return smem_for_tile<ExpertFormat::q5_k>(tile_m);
    return smem_for_tile<ExpertFormat::q4_k>(tile_m);
}

__global__ void __launch_bounds__(256)
quantize_q8_kernel(const uint16_t* __restrict__ x, int64_t total_blocks, int8_t* __restrict__ out_i8,
                   float2* __restrict__ out_ds) {
    const int tid = static_cast<int>(threadIdx.x);
    const int gl = tid & 3;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 64 + (tid >> 2);
    const bool active = blk < total_blocks;

    float f[8] = {};
    float amax = 0.0f;
    if (active) {
        const auto* src = reinterpret_cast<const uint4*>(x + blk * 32 + gl * 8);
        unpack_bf16x8(__ldg(src), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;

    int q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = min(127, max(-127, __float2int_rn(f[i] * inv_d)));
    }
    int sum_q = q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7];
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);

    if (active) {
        const uint32_t w0 = (static_cast<uint32_t>(q[0]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
        const uint32_t w1 = (static_cast<uint32_t>(q[4]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[5]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[6]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[7]) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(out_i8 + blk * 32 + gl * 8) = make_uint2(w0, w1);
        if (gl == 0) out_ds[blk] = make_float2(d, d * static_cast<float>(sum_q));
    }
}

template <ExpertFormat k_fmt, bool k_s8tc = false>
__device__ __forceinline__ void load_w_half_q8(unsigned char* w_smem, uint32_t slot, int tid,
                                               const uint8_t* wbase0, int w_half_bytes,
                                               int row_bytes, int ks) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    unsigned char* ws = w_smem + slot;
    const uint8_t* wbase1 = wbase0 + w_half_bytes;
    const int sb = ks >> 1;
    const int half = ks & 1;
    if constexpr (k_s8tc) {
        static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
        constexpr int k_tile_bytes = static_cast<int>(moe_s8tc_tile_bytes(k_fmt));
        const int strip_bytes = 16 * row_bytes;
        const int st = tid >> 6;
        const int off16 = (tid & 63) * 16;
        const int ql_src_off = st * strip_bytes + sb * k_tile_bytes + half * 1024 + off16;
        cp_async16_256b(smem_addr(ws + st * 1024 + off16), wbase0 + ql_src_off);
        cp_async16_256b(smem_addr(ws + (4 + st) * 1024 + off16), wbase1 + ql_src_off);
        constexpr int k_hdr_threads = (k_fmt == ExpertFormat::iq4_xs) ? 32 : 64;
        constexpr int k_hdr_shift = (k_fmt == ExpertFormat::iq4_xs) ? 3 : 4;
        constexpr int k_hdr_mask = (k_fmt == ExpertFormat::iq4_xs) ? 7 : 15;
        constexpr int k_hdr_strip_bytes = (k_fmt == ExpertFormat::iq4_xs) ? 128 : 256;
        if (tid < k_hdr_threads) {
            const int hst = tid >> k_hdr_shift;
            const int hoff = (tid & k_hdr_mask) * 16;
            const int src_off = hst * strip_bytes + sb * k_tile_bytes + 2048 + hoff;
            cp_async16(ws + 8192 + hst * k_hdr_strip_bytes + hoff, wbase0 + src_off);
            cp_async16(ws + 8192 + (4 + hst) * k_hdr_strip_bytes + hoff, wbase1 + src_off);
        }
        return;
    }
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const int sb_off = sb * 136;
        const int qs_off = sb_off + 8 + half * 64;
        const int r0 = tid >> 3;
        const int c8 = (tid & 7) * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + i * 32;
            cp_async8(ws + r * k_wstride + 16 + c8, wbase0 + r * row_bytes + qs_off + c8);
            cp_async8(ws + (64 + r) * k_wstride + 16 + c8, wbase1 + r * row_bytes + qs_off + c8);
        }
        if (tid < 64) {
            cp_async8(ws + tid * k_wstride, wbase0 + tid * row_bytes + sb_off);
        } else if (tid < 128) {
            cp_async8(ws + tid * k_wstride, wbase1 + (tid - 64) * row_bytes + sb_off);
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int sb_off = sb * 144;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        const uint8_t* p0 = wbase0 + r * row_bytes + sb_off;
        const uint8_t* p1 = wbase1 + r * row_bytes + sb_off;
        cp_async16_256b(smem_addr(ws + r * k_wstride + 16 + c16), p0 + 16 + half * 64 + c16);
        cp_async16_256b(smem_addr(ws + (64 + r) * k_wstride + 16 + c16), p1 + 16 + half * 64 + c16);
        if (c16 == 0) {
            cp_async16(ws + r * k_wstride, p0);
            cp_async16(ws + (64 + r) * k_wstride, p1);
        }
    } else {
        const int sb_off = sb * 176;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        const uint8_t* p0 = wbase0 + r * row_bytes + sb_off + c16;
        const uint8_t* p1 = wbase1 + r * row_bytes + sb_off + c16;
        cp_async16_256b(smem_addr(ws + r * k_wstride + 48 + c16), p0 + 48 + half * 64);
        cp_async16_256b(smem_addr(ws + (64 + r) * k_wstride + 48 + c16), p1 + 48 + half * 64);
        if (c16 < 48) {
            cp_async16(ws + r * k_wstride + c16, p0);
            cp_async16(ws + (64 + r) * k_wstride + c16, p1);
        }
    }
}

template <int k_tm, ExpertFormat k_fmt>
__device__ __forceinline__ void load_a_half_q8(uint32_t a_smem_addr, int slot, uint32_t adst0,
                                               int tid, const int8_t* (&asrc)[k_tm / 32],
                                               uint32_t asz_mask, const float2*& dssrc, int dssz) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    const uint32_t a_base = a_smem_addr + static_cast<uint32_t>(slot * C::k_a_bytes);
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        cp_async16(a_base + adst0 + static_cast<uint32_t>(i * 32 * C::k_bk), asrc[i],
                   (asz_mask & (1u << i)) ? 16 : 0);
        asrc[i] += C::k_bk;
    }
    if (tid < k_tm * 2) {
        const int dsr = tid >> 1;
        const int sw_h = (tid & 1) ^ ((dsr >> 2) & 1);
        const uint32_t ds_dst =
            a_smem_addr +
            static_cast<uint32_t>(C::k_off_ads + slot * C::k_ads_bytes + (dsr * 2 + sw_h) * 16);
        cp_async16(ds_dst, dssrc, dssz);
        dssrc += 4;
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_q8_scale(const unsigned char* row_blk, int ib,
                                                float& d_sub, float& m_sub) {
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint2 hdr = *reinterpret_cast<const uint2*>(row_blk);
        const int ls = static_cast<int>(((hdr.y >> (4 * ib)) & 0x0Fu) |
                                        (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        d_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
                static_cast<float>(ls - 32);
        m_sub = 0.0f;
    } else {
        const uint4 hdr = *reinterpret_cast<const uint4*>(row_blk);
        const int kk = ib & 3;
        const uint32_t sc =
            ib < 4 ? ((hdr.y >> (8 * kk)) & 0x3Fu)
                   : (((hdr.w >> (8 * kk)) & 0x0Fu) | ((hdr.y >> (8 * kk + 2)) & 0x30u));
        const uint32_t mv =
            ib < 4 ? ((hdr.z >> (8 * kk)) & 0x3Fu)
                   : (((hdr.w >> (8 * kk + 4)) & 0x0Fu) | ((hdr.z >> (8 * kk + 2)) & 0x30u));
        d_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
                static_cast<float>(sc);
        m_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16))) *
                static_cast<float>(mv);
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt,
          bool k_s8tc = false>
__device__ __forceinline__ void run_q8_stage(const unsigned char* ws, uint32_t a_stage,
                                             const float2* ads_stage, uint32_t a_off0, int warp,
                                             int lane, int c, int ks,
                                             float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    const int g = lane >> 2;
    const int half = ks & 1;

    const int nt_g = g >> 2;
    const int ib_g = half * 4 + (g & 3);
    const int base_n_g = (k_mode == WgemmMode::up && k_split) ? (nt_g * 64 + warp * 8)
                                                              : (warp * 16 + nt_g * 8);
    const int col0_g = base_n_g + c * 2;
    float dw_g0, mw_g0, dw_g1, mw_g1;
    if constexpr (k_s8tc) {
        constexpr int k_hdr_row_bytes = (k_fmt == ExpertFormat::iq4_xs) ? 8 : 16;
        decode_q8_scale<k_fmt>(ws + 8192 + col0_g * k_hdr_row_bytes, ib_g, dw_g0, mw_g0);
        decode_q8_scale<k_fmt>(ws + 8192 + (col0_g + 1) * k_hdr_row_bytes, ib_g, dw_g1, mw_g1);
    } else {
        decode_q8_scale<k_fmt>(ws + col0_g * C::k_wstride_bytes, ib_g, dw_g0, mw_g0);
        decode_q8_scale<k_fmt>(ws + (col0_g + 1) * C::k_wstride_bytes, ib_g, dw_g1, mw_g1);
    }

#pragma unroll 1
    for (int kk = 0; kk < 4; ++kk) {
        const int ib = half * 4 + kk;
        uint32_t b0[2];
        uint32_t b1[2];
        float dw[2][2];
        float mw[2][2];
        if constexpr (k_s8tc) {
            const auto* ql_base = reinterpret_cast<const uint4*>(ws);
            const int qg = kk >> 1;
            const bool q_odd = (kk & 1) != 0;
            uint32_t w0 = 0u;
            uint32_t w1 = 0u;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int strip0 = warp >> 1;
                const bool hi_half = (warp & 1) != 0;
                const uint4 p0 = ql_base[(strip0 * 2 + qg) * 32 + lane];
                const uint4 p1 = ql_base[((4 + strip0) * 2 + qg) * 32 + lane];
                w0 = q_odd ? (hi_half ? p0.w : p0.z) : (hi_half ? p0.y : p0.x);
                w1 = q_odd ? (hi_half ? p1.w : p1.z) : (hi_half ? p1.y : p1.x);
            } else {
                const uint4 p = ql_base[(warp * 2 + qg) * 32 + lane];
                w0 = q_odd ? p.z : p.x;
                w1 = q_odd ? p.w : p.y;
            }
            if constexpr (k_fmt == ExpertFormat::iq4_xs) {
                b0[0] = iq4_lo_to_s8x4(w0);
                b1[0] = iq4_hi_to_s8x4(w0);
                b0[1] = iq4_lo_to_s8x4(w1);
                b1[1] = iq4_hi_to_s8x4(w1);
            } else {
                b0[0] = w0 & 0x0F0F0F0Fu;
                b1[0] = (w0 >> 4) & 0x0F0F0F0Fu;
                b0[1] = w1 & 0x0F0F0F0Fu;
                b1[1] = (w1 >> 4) & 0x0F0F0F0Fu;
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int base_n = (k_mode == WgemmMode::up && k_split) ? (nt * 64 + warp * 8)
                                                                        : (warp * 16 + nt * 8);
                const unsigned char* rb = ws + (base_n + g) * C::k_wstride_bytes;
                if constexpr (k_fmt == ExpertFormat::iq4_xs) {
                    const uint32_t q32 =
                        *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 16 + c * 4);
                    b0[nt] = iq4_lo_to_s8x4(q32);
                    b1[nt] = iq4_hi_to_s8x4(q32);
                } else if constexpr (k_fmt == ExpertFormat::q4_k) {
                    const unsigned char* ql = rb + 16 + (kk >> 1) * 32;
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                    if (kk & 1) {
                        b0[nt] = (u0 >> 4) & 0x0F0F0F0Fu;
                        b1[nt] = (u1 >> 4) & 0x0F0F0F0Fu;
                    } else {
                        b0[nt] = u0 & 0x0F0F0F0Fu;
                        b1[nt] = u1 & 0x0F0F0F0Fu;
                    }
                } else {
                    const unsigned char* ql = rb + 48 + (kk >> 1) * 32;
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                    const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                    const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                    const uint32_t lo0 = (kk & 1) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (kk & 1) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu);
                    b0[nt] = lo0 | q5k_hi_bit(h0, ib);
                    b1[nt] = lo1 | q5k_hi_bit(h1, ib);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int src_lane = (nt * 4 + kk) * 4 + c;
            dw[nt][0] = __shfl_sync(0xFFFFFFFFu, dw_g0, src_lane);
            dw[nt][1] = __shfl_sync(0xFFFFFFFFu, dw_g1, src_lane);
            if constexpr (k_fmt != ExpertFormat::iq4_xs) {
                mw[nt][0] = __shfl_sync(0xFFFFFFFFu, mw_g0, src_lane);
                mw[nt][1] = __shfl_sync(0xFFFFFFFFu, mw_g1, src_lane);
            }
        }

        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
        const int kk_sw = kk ^ (((g >> 2) & 1) << 1);
        constexpr bool k_single_a = (k_tm == 64);
        uint32_t a0[4];
        uint32_t a1[4];
        if constexpr (!k_single_a) ldmatrix_x4(a0, a_kk);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            uint32_t (&ac)[4] = (!k_single_a && (mt & 1)) ? a1 : a0;
            uint32_t (&an)[4] = (!k_single_a && (mt & 1)) ? a0 : a1;
            if constexpr (k_single_a) {
                ldmatrix_x4(a0, a_kk + static_cast<uint32_t>(mt * 16 * C::k_bk));
            } else if (mt + 1 < k_mt) {
                ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
            }
            const float2 ar0 = ads_stage[(mt * 16 + g) * 4 + kk_sw];
            const float2 ar8 = ads_stage[(mt * 16 + g + 8) * 4 + kk_sw];
            int32_t t0[4];
            int32_t t1[4];
            mma_m16n8k32_s8_bias(t0, ac, b0[0], b1[0]);
            mma_m16n8k32_s8_bias(t1, ac, b0[1], b1[1]);
            if constexpr (k_fmt != ExpertFormat::iq4_xs) {
                acc[mt][0][0] = fmaf(-ar0.y, mw[0][0], acc[mt][0][0]);
                acc[mt][0][1] = fmaf(-ar0.y, mw[0][1], acc[mt][0][1]);
                acc[mt][0][2] = fmaf(-ar8.y, mw[0][0], acc[mt][0][2]);
                acc[mt][0][3] = fmaf(-ar8.y, mw[0][1], acc[mt][0][3]);
                acc[mt][1][0] = fmaf(-ar0.y, mw[1][0], acc[mt][1][0]);
                acc[mt][1][1] = fmaf(-ar0.y, mw[1][1], acc[mt][1][1]);
                acc[mt][1][2] = fmaf(-ar8.y, mw[1][0], acc[mt][1][2]);
                acc[mt][1][3] = fmaf(-ar8.y, mw[1][1], acc[mt][1][3]);
            }
            acc[mt][0][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t0[0])) - 12582912.0f,
                                 dw[0][0] * ar0.x, acc[mt][0][0]);
            acc[mt][0][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t0[1])) - 12582912.0f,
                                 dw[0][1] * ar0.x, acc[mt][0][1]);
            acc[mt][0][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t0[2])) - 12582912.0f,
                                 dw[0][0] * ar8.x, acc[mt][0][2]);
            acc[mt][0][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t0[3])) - 12582912.0f,
                                 dw[0][1] * ar8.x, acc[mt][0][3]);
            acc[mt][1][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t1[0])) - 12582912.0f,
                                 dw[1][0] * ar0.x, acc[mt][1][0]);
            acc[mt][1][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t1[1])) - 12582912.0f,
                                 dw[1][1] * ar0.x, acc[mt][1][1]);
            acc[mt][1][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t1[2])) - 12582912.0f,
                                 dw[1][0] * ar8.x, acc[mt][1][2]);
            acc[mt][1][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t1[3])) - 12582912.0f,
                                 dw[1][1] * ar8.x, acc[mt][1][3]);
            // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
            asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
        }
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt,
          bool k_s8tc = false>
__device__ __forceinline__ void wgemm_q8_kloop(unsigned char* smem, uint32_t a_smem_addr,
                                               uint32_t adst0, uint32_t a_off0, int tid, int warp,
                                               int lane, int c, int n_ks, const uint8_t* wbase0,
                                               int w_half_bytes, int row_bytes,
                                               const int8_t* (&asrc)[k_tm / 32], uint32_t asz_mask,
                                               const float2* dssrc, int dssz,
                                               float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    unsigned char* w_smem = smem + C::k_off_w;
    const auto* ads_smem = reinterpret_cast<const float2*>(smem + C::k_off_ads);
    load_w_half_q8<k_fmt, k_s8tc>(w_smem, 0u, tid, wbase0, w_half_bytes, row_bytes, 0);
    load_a_half_q8<k_tm, k_fmt>(a_smem_addr, 0, adst0, tid, asrc, asz_mask, dssrc, dssz);
    cp_async_commit();

    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const int nxt = cur ^ 1;
        cp_async_wait<0>();
        __syncthreads();
        if (ks + 1 < n_ks) {
            load_w_half_q8<k_fmt, k_s8tc>(w_smem, static_cast<uint32_t>(nxt * C::k_w_bytes), tid,
                                          wbase0, w_half_bytes, row_bytes, ks + 1);
            load_a_half_q8<k_tm, k_fmt>(a_smem_addr, nxt, adst0, tid, asrc, asz_mask, dssrc, dssz);
            cp_async_commit();
        }
        run_q8_stage<k_fmt, k_mode, k_split, k_tm, k_mt, k_s8tc>(
            w_smem + static_cast<uint32_t>(cur * C::k_w_bytes),
            a_smem_addr + static_cast<uint32_t>(cur * C::k_a_bytes), ads_smem + cur * k_tm * 4,
            a_off0, warp, lane, c, ks, acc);
        cur = nxt;
    }
    cp_async_wait<0>();
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap,
          bool k_s8tc = false>
__global__ void __launch_bounds__(k_nt, 2)
wgemm_q8_kernel(const WgemmQ8Args g) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;

    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int tile_hdr[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int ne = k_mode == WgemmMode::up ? (2 * g.inter) : g.hidden;
    const int ntiles_n = ne / k_tn;
    const int init_tile_idx = static_cast<int>(blockIdx.x) / ntiles_n;
    if (init_tile_idx >= *g.w.tiles_n) return;
    if (tid == 0) {
        const TileDesc td = g.w.tiles[init_tile_idx];
        tile_hdr[0] = td.expert;
        tile_hdr[1] = td.pair_begin;
        tile_hdr[2] = td.pairs;
        tile_hdr[3] = static_cast<int>(blockIdx.x) % ntiles_n;
    }
    __syncthreads();
    const int e = tile_hdr[0];

    const int init_n_tile = tile_hdr[3];
    const int n_ks = g.k / C::k_bk;
    const int row_bytes = static_cast<int>(expert_row_bytes(k_fmt, g.k));
    const uint8_t* wbase0 = nullptr;
    int w_half_bytes = 0;
    if constexpr (k_mode == WgemmMode::up && k_split) {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + init_n_tile * 64) * row_bytes;
        w_half_bytes = g.inter * row_bytes;
    } else {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + init_n_tile * k_tn) * row_bytes;
        w_half_bytes = 64 * row_bytes;
    }

    const uint32_t a_smem_addr = smem_addr(smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const int ds_cols = g.k / 32;

#pragma unroll 1
    for (int sub = 0; sub < tile_hdr[2]; sub += k_tm) {
            if (sub > 0) __syncthreads();
            const int pb = tile_hdr[1] + sub;
            const int n = min(k_tm, tile_hdr[2] - sub);
            const int mact = (n + 15) / 16;

            const int8_t* asrc[k_tm / 32];
            uint32_t asz_mask = 0u;
#pragma unroll
            for (int i = 0; i < k_tm / 32; ++i) {
                const int r = (tid >> 3) + 32 * i;
                const int rr = r < n ? r : 0;
                const int8_t* arow =
                    k_mode == WgemmMode::up
                        ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * g.k)
                        : (g.a + static_cast<std::size_t>(pb + rr) * g.k);
                asrc[i] = arow + (tid & 7) * 16;
                if (r < n) asz_mask |= (1u << i);
            }
            const int dsr = tid >> 1;
            const int dsrr = dsr < n ? dsr : 0;
            const float2* dssrc = nullptr;
            int dssz = 0;
            if (dsr < k_tm) {
                const float2* dsrow =
                    k_mode == WgemmMode::up
                        ? (g.a_ds + static_cast<std::size_t>(g.w.pair_token[pb + dsrr]) * ds_cols)
                        : (g.a_ds + static_cast<std::size_t>(pb + dsrr) * ds_cols);
                dssrc = dsrow + (tid & 1) * 2;
                dssz = dsr < n ? 16 : 0;
            }

            float acc[k_tm / 16][2][4];
            zero_acc(acc);

            switch (mact) {
                case 1:
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 1, k_s8tc>(
                        smem, a_smem_addr, adst0, a_off0, tid, warp,
                        lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    break;
                case 2:
                    if constexpr (2 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 2, k_s8tc>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 3:
                    if constexpr (3 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 3, k_s8tc>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                default:
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, k_tm / 16, k_s8tc>(
                        smem, a_smem_addr, adst0, a_off0, tid, warp,
                        lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    break;
            }

            __syncthreads();
            const int epi_n0 = tile_hdr[3] * k_tn;
            store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, false>(
                smem, acc, mact, n, pb, epi_n0, tid, warp, lane, c, g.hidden, g.inter, nullptr,
                g.w, g.out);
    }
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
    } else if (fmt == ExpertFormat::fp8_block) {
        SEPPIA_CHECK(scales != nullptr, tag);
        SEPPIA_CHECK((work.shape.hidden % 128) == 0 && (work.shape.inter % 128) == 0, tag);
        if constexpr (k_is_up) {
            SEPPIA_CHECK(layout == GateUpLayout::split, tag);
        }
    }
    SEPPIA_CHECK(k_val > 0 && (k_val % k_bk) == 0 && (k_val % expert_block_qk(fmt)) == 0, tag);

    int tr = 0;
    const int grid = plan_wgemm_grid<k_mode, kH == 0>(tokens, work, tr, tag);
    const bool split = k_is_up && layout == GateUpLayout::split;
    const WgemmArgs g{static_cast<const uint8_t*>(codes),
                      scales,
                      factors,
                      a_bf16,
                      work,
                      out_bf16,
                      work.shape.hidden,
                      work.shape.inter,
                      k_val};

    if (exp_layout == ExpertLayout::s8tc_16x256) {
        for_bools(
            [&](auto iq4_c, auto split_c, auto tr32_c) {
                constexpr ExpertFormat k_f =
                    std::decay_t<decltype(iq4_c)>::value ? ExpertFormat::iq4_xs : ExpertFormat::q4_k;
                constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
                launch_wgemm_bf16_s8tc_typed<k_f, k_mode, k_sp, k_tm, k_softcap>(grid, stream, g,
                                                                                  delta_gu);
            },
            fmt == ExpertFormat::iq4_xs, split, tr == 32);
        return;
    }

    const int ne = k_is_up ? (2 * work.shape.inter) : work.shape.hidden;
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

template <WgemmMode k_mode>
int validate_wgemm_8bit_grid(const void* codes, const void* scales, const void* a_8bit,
                             const float* a_scales, const uint16_t* out_bf16, int tokens,
                             const RouteWork& work, int& tr, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(codes != nullptr && scales != nullptr && a_8bit != nullptr &&
                     a_scales != nullptr && out_bf16 != nullptr && work.tiles_n != nullptr &&
                     work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    return plan_wgemm_grid<k_mode, false>(tokens, work, tr, tag);
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_fp8(const void* codes, const void* scales, const float* factors,
                   ExpertFormat fmt, GateUpLayout layout, const uint8_t* a_fp8,
                   const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                   const LaunchPolicy& policy, cudaStream_t stream, const char* tag) {
    constexpr int k_k = k_mode == WgemmMode::up ? kH : kI;
    const int k_val = k_k > 0 ? k_k : (k_mode == WgemmMode::up ? work.shape.hidden : work.shape.inter);
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_fp8_supported(fmt, layout, k_mode == WgemmMode::up, policy, work.shape), tag);
    if (fmt == ExpertFormat::nvfp4) SEPPIA_CHECK(factors != nullptr, tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode>(codes, scales, a_fp8, a_scales, out_bf16,
                                                      tokens, work, tr, tag);
    const Wgemm8BitArgs<uint8_t> g{static_cast<const uint8_t*>(codes),
                                   scales,
                                   factors,
                                   a_fp8,
                                   a_scales,
                                   work,
                                   out_bf16,
                                   work.shape.hidden,
                                   work.shape.inter,
                                   k_val};
    if (fmt == ExpertFormat::fp8_block) {
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            launch_dyn_smem(wgemm_fp8_block_kernel<kH, kI, k_mode, k_k, k_tm, k_softcap>,
                            grid, WgemmFp8BlockCfg<k_mode, k_tm>::k_smem_bytes, stream, g);
        });
        return;
    }
    dispatch_bool(fmt == ExpertFormat::nvfp4, [&](auto nvfp4_c) {
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_f = std::decay_t<decltype(nvfp4_c)>::value ? k_fmt_nvfp4 : k_fmt_mxfp8;
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            const int smem =
                k_k > 0 ? WgemmFp8Cfg<k_f, k_k, k_tm>::k_smem_bytes : fp8_smem_bytes(k_f, k_val, k_tm);
            launch_dyn_smem(wgemm_fp8_kernel<kH, kI, k_f, k_mode, k_k, k_tm, k_softcap>,
                            grid, smem, stream, g);
        });
    });
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_int8(const void* codes, const void* scales, const float* factors,
                    ExpertFormat fmt, GateUpLayout layout, const int8_t* a_i8,
                    const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    const LaunchPolicy& policy, cudaStream_t stream, const char* tag) {
    constexpr int k_k = k_mode == WgemmMode::up ? kH : kI;
    const int k_val = k_k > 0 ? k_k : (k_mode == WgemmMode::up ? work.shape.hidden : work.shape.inter);
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_int8_supported(fmt, layout, k_mode == WgemmMode::up, policy, work.shape),
                 tag);
    if (fmt == ExpertFormat::nvfp4) SEPPIA_CHECK(factors != nullptr, tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode>(codes, scales, a_i8, a_scales, out_bf16,
                                                      tokens, work, tr, tag);
    const Wgemm8BitArgs<int8_t> g{static_cast<const uint8_t*>(codes),
                                  scales,
                                  factors,
                                  a_i8,
                                  a_scales,
                                  work,
                                  out_bf16,
                                  work.shape.hidden,
                                  work.shape.inter,
                                  k_val};
    dispatch_bool(fmt == ExpertFormat::nvfp4, [&](auto nvfp4_c) {
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_f = std::decay_t<decltype(nvfp4_c)>::value ? k_fmt_nvfp4 : k_fmt_mxfp8;
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            const int smem =
                k_k > 0 ? WgemmInt8Cfg<k_f, k_k, k_tm>::k_smem_bytes
                        : int8_smem_bytes(k_f, k_val, k_tm);
            launch_dyn_smem(wgemm_int8_kernel<kH, kI, k_f, k_mode, k_k, k_tm, k_softcap>,
                            grid, smem, stream, g);
        });
    });
}

template <bool k_is_fp8>
void launch_quantize_8bit(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_8bit,
                          float* out_scales, cudaStream_t stream, const char* shape_tag,
                          const char* null_tag) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0), shape_tag);
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_8bit != nullptr && out_scales != nullptr, null_tag);
    if (cols == 2304) {
        quantize_8bit_row_kernel<k_is_fp8, 2304, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 2048) {
        quantize_8bit_row_kernel<k_is_fp8, 2048, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 1152) {
        quantize_8bit_row_kernel<k_is_fp8, 1152, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else if (cols == 512) {
        quantize_8bit_row_kernel<k_is_fp8, 512, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else {
        quantize_8bit_generic_kernel<k_is_fp8>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, cols,
                                                                        out_8bit, out_scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, bool k_softcap, bool k_s8tc>
void launch_wgemm_q8_tile(int tile_m, int grid, cudaStream_t stream, const WgemmQ8Args& g) {
    if (tile_m == 32) {
        launch_dyn_smem(wgemm_q8_kernel<k_fmt, k_mode, k_split, 32, k_softcap, k_s8tc>,
                        grid, WgemmQ8Cfg<32, k_fmt>::k_smem_bytes, stream, g);
    } else {
        launch_dyn_smem(wgemm_q8_kernel<k_fmt, k_mode, k_split, 64, k_softcap, k_s8tc>,
                        grid, WgemmQ8Cfg<64, k_fmt>::k_smem_bytes, stream, g);
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_s8tc>
void launch_wgemm_q8_fmt(bool split, bool softcap, int tile_m, int grid, cudaStream_t stream,
                         const WgemmQ8Args& g) {
    if constexpr (k_mode == WgemmMode::up) {
        for_bools(
            [&](auto split_c, auto soft_c) {
                launch_wgemm_q8_tile<k_fmt, WgemmMode::up, std::decay_t<decltype(split_c)>::value,
                                     std::decay_t<decltype(soft_c)>::value, k_s8tc>(
                    tile_m, grid, stream, g);
            },
            split, softcap);
    } else {
        (void)split;
        (void)softcap;
        launch_wgemm_q8_tile<k_fmt, WgemmMode::down, false, false, k_s8tc>(tile_m, grid, stream, g);
    }
}

template <WgemmMode k_mode>
void run_wgemm_q8(const void* codes, ExpertFormat fmt, GateUpLayout layout,
                  ExpertLayout exp_layout, const int8_t* a_i8, const float* a_ds, int tokens,
                  const RouteWork& work, uint16_t* out_bf16, const LaunchPolicy& policy,
                  cudaStream_t stream, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_q8_supported(fmt, layout, k_is_up, policy, work.shape), tag);
    if (exp_layout == ExpertLayout::s8tc_16x256) {
        SEPPIA_CHECK(k_is_up ? supports_moe_s8tc_gate_up(fmt, layout, work.shape.inter,
                                                         work.shape.hidden)
                             : supports_moe_s8tc(fmt, work.shape.hidden, work.shape.inter),
                     tag);
    }
    SEPPIA_CHECK(codes != nullptr && a_i8 != nullptr && a_ds != nullptr && out_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    const Shape& s = work.shape;
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const int k = k_is_up ? s.hidden : s.inter;
    const int ne = k_is_up ? (2 * s.inter) : s.hidden;
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int grid = (ne / k_tn) * row_tiles;
    const bool split = k_is_up && layout == GateUpLayout::split;
    const bool softcap = k_is_up && s.softcap_act;

    const int tile_m = (tr == 32) ? 32 : 64;
    const WgemmQ8Args g{static_cast<const uint8_t*>(codes), a_i8,
                        reinterpret_cast<const float2*>(a_ds), work, out_bf16, s.hidden, s.inter, k};
    const bool is_s8tc = exp_layout == ExpertLayout::s8tc_16x256;

    switch (fmt) {
        case ExpertFormat::iq4_xs:
            dispatch_bool(is_s8tc, [&](auto s8_c) {
                launch_wgemm_q8_fmt<ExpertFormat::iq4_xs, k_mode,
                                    std::decay_t<decltype(s8_c)>::value>(split, softcap, tile_m,
                                                                         grid, stream, g);
            });
            break;
        case ExpertFormat::q4_k:
            dispatch_bool(is_s8tc, [&](auto s8_c) {
                launch_wgemm_q8_fmt<ExpertFormat::q4_k, k_mode,
                                    std::decay_t<decltype(s8_c)>::value>(split, softcap, tile_m,
                                                                         grid, stream, g);
            });
            break;
        case ExpertFormat::q5_k:
            launch_wgemm_q8_fmt<ExpertFormat::q5_k, k_mode, false>(split, softcap, tile_m, grid,
                                                                   stream, g);
            break;
        default:
            SEPPIA_UNREACHABLE();
    }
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

bool wgemm_fp8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                         const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (!policy.has_fp8) return false;
    if (format == ExpertFormat::fp8_block) {
        if (is_up && layout != GateUpLayout::split) return false;
        if (shape.hidden <= 0 || shape.inter <= 0 || (shape.hidden % 128) != 0 ||
            (shape.inter % 128) != 0) {
            return false;
        }
        const int k = is_up ? shape.hidden : shape.inter;
        return fast_smem_fits(policy, fp8_smem_bytes(k_fmt_fp8_block, k, 128, is_up));
    }
    if (is_up && layout != GateUpLayout::interleaved) return false;
    if (format != ExpertFormat::nvfp4 && format != ExpertFormat::mxfp8) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % k_tn) != 0) return false;
    const int fmt = format == ExpertFormat::nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8;
    return fast_smem_fits(policy, fp8_smem_bytes(fmt, k, 128));
}

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                  float* out_scales, cudaStream_t stream) {
    launch_quantize_8bit<true>(x_bf16, rows, cols, out_fp8, out_scales, stream,
                               "moe::quantize_fp8: invalid shape",
                               "moe::quantize_fp8: null pointer");
}

void wgemm_gate_up_fp8(const Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const LaunchPolicy& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w13_layout == ExpertLayout::row_major,
                 "moe::wgemm_gate_up_fp8: unsupported expert layout");
    dispatch_wgemm_shape<WgemmMode::up>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_fp8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                      WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_fp8, x_scales, tokens, work, act_bf16, policy, stream,
            "moe::wgemm_gate_up_fp8: invalid arguments");
    });
}

void wgemm_down_fp8(const Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const LaunchPolicy& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w2_layout == ExpertLayout::row_major,
                 "moe::wgemm_down_fp8: unsupported expert layout");
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_fp8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                      WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            GateUpLayout::interleaved, act_fp8, act_scales, tokens, work, down_bf16, policy,
            stream, "moe::wgemm_down_fp8: invalid arguments");
    });
}

bool wgemm_int8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                          const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (policy.cc < 80) return false;
    if (is_up && layout != GateUpLayout::interleaved) return false;
    if (format != ExpertFormat::nvfp4 && format != ExpertFormat::mxfp8) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % k_tn) != 0) return false;
    const int fmt = format == ExpertFormat::nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8;
    const int need_smem = std::max(int8_smem_bytes(fmt, k, 32), int8_smem_bytes(fmt, k, 128));
    return need_smem <= 49152 && fast_smem_fits(policy, need_smem);
}

void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8,
                   float* out_scales, cudaStream_t stream) {
    launch_quantize_8bit<false>(x_bf16, rows, cols, reinterpret_cast<uint8_t*>(out_i8), out_scales,
                                stream, "moe::quantize_int8: invalid shape",
                                "moe::quantize_int8: null pointer");
}

void wgemm_gate_up_int8(const Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const LaunchPolicy& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w13_layout == ExpertLayout::row_major,
                 "moe::wgemm_gate_up_int8: unsupported expert layout");
    dispatch_wgemm_shape<WgemmMode::up>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_int8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_i8, x_scales, tokens, work, act_bf16, policy, stream,
            "moe::wgemm_gate_up_int8: invalid arguments");
    });
}

void wgemm_down_int8(const Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const LaunchPolicy& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w2_layout == ExpertLayout::row_major,
                 "moe::wgemm_down_int8: unsupported expert layout");
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_int8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            GateUpLayout::interleaved, act_i8, act_scales, tokens, work, down_bf16, policy,
            stream, "moe::wgemm_down_int8: invalid arguments");
    });
}

bool wgemm_q8_supported(ExpertFormat format, GateUpLayout, bool is_up,
                        const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (policy.cc < 80) return false;
    if (format != ExpertFormat::iq4_xs && format != ExpertFormat::q4_k &&
        format != ExpertFormat::q5_k) {
        return false;
    }
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 256) != 0 || (n % k_tn) != 0) return false;
    return fast_smem_fits(policy, q8_smem_bytes(64, format));
}

void quantize_q8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_ds,
                 cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 32 == 0), "moe::quantize_q8: invalid shape");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_i8 != nullptr && out_ds != nullptr,
                 "moe::quantize_q8: null pointer");
    const int64_t total_blocks = static_cast<int64_t>(rows) * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_blocks + 63) / 64);
    quantize_q8_kernel<<<grid, 256, 0, stream>>>(
        x_bf16, total_blocks, out_i8, reinterpret_cast<float2*>(out_ds));
    CUDA_CHECK(cudaGetLastError());
}

void wgemm_gate_up_q8(const Expert& expert, const int8_t* x_i8, const float* x_ds,
                      int tokens, const RouteWork& work, uint16_t* act_bf16,
                      const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::up>(expert.w13, expert.w13_format, expert.gate_up, expert.w13_layout,
                                x_i8, x_ds, tokens, work, act_bf16, policy, stream,
                                "moe::wgemm_gate_up_q8: invalid arguments");
}

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds,
                   int tokens, const RouteWork& work, uint16_t* down_bf16,
                   const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::down>(expert.w2, expert.w2_format, GateUpLayout::interleaved,
                                  expert.w2_layout, act_i8, act_ds, tokens, work, down_bf16,
                                  policy, stream, "moe::wgemm_down_q8: invalid arguments");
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
#endif

}  // namespace seppia::kernels::moe
