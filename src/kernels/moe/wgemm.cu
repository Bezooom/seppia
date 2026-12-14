#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/moe/moe_device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define SEPPIA_INLINE_LAMBDA __attribute__((always_inline))
#else
#define SEPPIA_INLINE_LAMBDA
#endif

namespace seppia::kernels::moe {
namespace {

using namespace detail;

enum class WgemmMode { up, down };

constexpr int k_fmt_nvfp4 = k_fast_nvfp4;
constexpr int k_fmt_mxfp8 = k_fast_mxfp8;
constexpr int k_fmt_fp8_block = k_fast_fp8_block;
constexpr int k_tn = 128;
constexpr int k_bk = 64;
constexpr int k_nt = 256;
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

__device__ __forceinline__ uint32_t ring_step(uint32_t off, uint32_t size, uint32_t count) {
    return off + size == size * count ? 0u : off + size;
}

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
    if constexpr (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k) {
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
          int k_tm, bool k_softcap, bool k_has_delta = false>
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
            if constexpr (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k ||
                          k_fmt == ExpertFormat::q6_k) {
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
                    decode_row_chunk32<k_fmt>(g.codes + global_row[nt] * rb, g.scales, g.factors, e,
                                              global_row[nt], k_cols, chunk32, w16[nt]);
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
__global__ void __launch_bounds__(k_nt) wgemm_generic_kernel(const WgemmArgs g) {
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

template <int kH, int kI, WgemmMode k_mode, int k_tm, bool k_softcap, bool k_split = false>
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
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int pair_base = (n0 >> 1) + warp * 8 + c * 2;
                uint16_t* dst = out + static_cast<std::size_t>(pb + row) * inter + pair_base;
                const float g0 = acc[mt][0][2 * half] * row_scale;
                const float u0 = acc[mt][1][2 * half] * row_scale;
                const float g1 = acc[mt][0][2 * half + 1] * row_scale;
                const float u1 = acc[mt][1][2 * half + 1] * row_scale;
                dst[0] = f32_to_bf16_bits(swiglu_act<k_softcap>(g0, u0));
                dst[1] = f32_to_bf16_bits(swiglu_act<k_softcap>(g1, u1));
            } else {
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

__device__ __forceinline__ uint32_t swizzle_a64(int row, int chunk) {
    return static_cast<uint32_t>(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4));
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

constexpr int fp8_smem_bytes(int fmt, int k, int tm) noexcept {
    const int a_stages = fmt == k_fmt_fp8_block ? 2 : 3;
    const int w_stages = fmt == k_fmt_mxfp8 ? 4 : 3;
    const int a_bytes = a_stages * tm * 128;
    const int w_bytes = w_stages * k_tn * 80;
    const int sc_bytes = fmt == k_fmt_mxfp8 ? k_tn * (k / 32) : 0;
    return a_bytes + w_bytes + sc_bytes;
}

template <int k_fmt, int k_k, int k_tm>
struct WgemmFp8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = k_fmt == k_fmt_fp8_block ? 2 : 3;
    static constexpr int k_ws = k_fmt == k_fmt_mxfp8 ? 4 : 3;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes =
        k_fmt == k_fmt_nvfp4 ? k_k / 16 : (k_fmt == k_fmt_mxfp8 ? k_k / 32 : (k_k >> 7) * 4);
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

static_assert(WgemmFp8Cfg<k_fmt_fp8_block, 2048, 32>::k_smem_bytes ==
              fp8_smem_bytes(k_fmt_fp8_block, 2048, 32));
static_assert(WgemmFp8Cfg<k_fmt_fp8_block, 2048, 128>::k_smem_bytes ==
              fp8_smem_bytes(k_fmt_fp8_block, 2048, 128));
static_assert(WgemmFp8Cfg<k_fmt_fp8_block, 512, 32>::k_smem_bytes ==
              fp8_smem_bytes(k_fmt_fp8_block, 512, 32));
static_assert(WgemmFp8Cfg<k_fmt_fp8_block, 512, 128>::k_smem_bytes ==
              fp8_smem_bytes(k_fmt_fp8_block, 512, 128));

template <int kH, int kI, int k_fmt, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmFp8Cfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_fp8_kernel(const Wgemm8BitArgs<uint8_t> g) {
    using C = WgemmFp8Cfg<k_fmt, k_k, k_tm>;
    constexpr bool k_split = (k_fmt == k_fmt_fp8_block && k_mode == WgemmMode::up);
    const int hidden = kH > 0 ? kH : g.hidden;
    const int inter = kI > 0 ? kI : g.inter;
    const int k_cols = k_k > 0 ? k_k : g.k;
    const int n_ks = k_cols / C::k_bk;
    const int ne = k_mode == WgemmMode::up ? 2 * inter : hidden;
    const int ntiles_n = ne / k_tn;
    const int code_row_bytes =
        k_k > 0 ? C::k_code_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 2 : k_cols);
    const int scale_row_bytes =
        k_k > 0 ? C::k_scale_row_bytes
                : (k_fmt == k_fmt_nvfp4 ? k_cols / 16
                                        : (k_fmt == k_fmt_mxfp8 ? k_cols / 32 : (k_cols >> 7) * 4));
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
    const uint8_t* code_tile =
        k_split ? (g.codes + (static_cast<int64_t>(e) * ne + n_tile * 64) * code_row_bytes)
                : (g.codes + (static_cast<int64_t>(e) * ne + n0) * code_row_bytes);
    const int64_t second_half_bytes =
        k_split ? (static_cast<int64_t>(inter) * code_row_bytes)
                : (static_cast<int64_t>(64) * code_row_bytes);
    const uint8_t* scale_tile =
        (k_fmt == k_fmt_fp8_block)
            ? nullptr
            : (static_cast<const uint8_t*>(g.scales) +
               (static_cast<int64_t>(e) * ne + n0) * scale_row_bytes);
    const float* blk_scale_g = nullptr;
    const float* blk_scale_u = nullptr;
    if constexpr (k_fmt == k_fmt_fp8_block) {
        const auto* sf = static_cast<const float*>(g.scales);
        if constexpr (k_split) {
            const int64_t inter_blks = static_cast<int64_t>(inter >> 7);
            blk_scale_g = sf + (static_cast<int64_t>(e) * (2 * inter_blks) + (n_tile >> 1)) * n_ks;
            blk_scale_u = blk_scale_g + inter_blks * n_ks;
        } else {
            const int64_t row_blks = static_cast<int64_t>(ne >> 7);
            blk_scale_g = sf + (static_cast<int64_t>(e) * row_blks + n_tile) * n_ks;
            blk_scale_u = blk_scale_g;
        }
    }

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
        } else if constexpr (k_fmt == k_fmt_fp8_block) {
            static_assert(C::k_as == 2 && C::k_ws == 3);
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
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
                } else if constexpr (k_fmt == k_fmt_fp8_block) {
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    const float sg = __ldg(blk_scale_g + ks);
                    const float su = (k_mode == WgemmMode::up) ? __ldg(blk_scale_u + ks) : sg;
                    auto run_half_blk = [&](int sub, const unsigned char* ws) SEPPIA_INLINE_LAMBDA {
                        uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int row = (k_mode == WgemmMode::up)
                                                ? (nt * 64 + warp * 8 + (lane >> 2))
                                                : (warp * 16 + nt * 8 + (lane >> 2));
                            const unsigned char* wp = ws + row * C::k_wstride_bytes;
                            b0_0[nt] = *reinterpret_cast<const uint32_t*>(wp + c * 4);
                            b1_0[nt] = *reinterpret_cast<const uint32_t*>(wp + 16 + c * 4);
                            b0_1[nt] = *reinterpret_cast<const uint32_t*>(wp + 32 + c * 4);
                            b1_1[nt] = *reinterpret_cast<const uint32_t*>(wp + 48 + c * 4);
                        }
                        const uint32_t a_kk0 =
                            a_stage + (a_off0 ^ static_cast<uint32_t>((sub * 2) << 5));
                        const uint32_t a_kk1 =
                            a_stage + (a_off0 ^ static_cast<uint32_t>((sub * 2 + 1) << 5));
                        uint32_t a0[4], a1[4];
                        ldmatrix_x4(a0, a_kk0);
#pragma unroll
                        for (int mt = 0; mt < k_mt; ++mt) {
                            ldmatrix_x4(a1, a_kk1 + static_cast<uint32_t>(mt * 16 * C::k_bk));
                            float t0[4], t1[4];
                            mma_m16n8k32_e4m3_z(t0, a0, b0_0[0], b1_0[0]);
                            mma_m16n8k32_e4m3_z(t1, a0, b0_0[1], b1_0[1]);
                            if (mt + 1 < k_mt) {
                                ldmatrix_x4(a0,
                                            a_kk0 + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                            }
                            mma_m16n8k32_e4m3_acc(t0, a1, b0_1[0], b1_1[0]);
                            mma_m16n8k32_e4m3_acc(t1, a1, b0_1[1], b1_1[1]);
                            accum_scaled_mma(acc[mt], t0, t1, sg, sg, su, su);
                        }
                    };
                    cp_async_wait<1>();
                    __syncthreads();
                    if (ks + 1 < n_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half_blk(0, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);

                    cp_async_wait<1>();
                    __syncthreads();
                    if (ks + 1 < n_ks) {
                        load_w(w_wr);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half_blk(1, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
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
    store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap, k_split>(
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
    const uint8_t* scale_tile =
        (k_fmt == k_fmt_fp8_block)
            ? nullptr
            : (static_cast<const uint8_t*>(g.scales) +
               (static_cast<int64_t>(e) * ne + n0) * scale_row_bytes);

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
    static constexpr int k_as = (k_compact && k_tm == 128) ? 3 : 2;
    static constexpr int k_ws = (k_compact && k_tm == 128) ? 3 : 2;
    static constexpr int k_wstride_bytes =
        k_compact ? 80 : (k_fmt == ExpertFormat::q5_k ? 112 : 120);
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_ads_bytes = k_tm * 4 * static_cast<int>(sizeof(float2));
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_ads = k_as * k_a_bytes;
    static constexpr int k_off_w = k_off_ads + k_as * k_ads_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_smem_bytes <= 101376);
    static_assert(k_tm > 64 || !k_compact || k_smem_bytes <= 49152);
    static_assert(k_tm > 32 || k_smem_bytes <= 49152);
};

template <ExpertFormat k_fmt>
constexpr int smem_for_tile(int tile_m) noexcept {
    return tile_m == 32 ? WgemmQ8Cfg<32, k_fmt>::k_smem_bytes
                        : (tile_m == 64 ? WgemmQ8Cfg<64, k_fmt>::k_smem_bytes
                                        : WgemmQ8Cfg<128, k_fmt>::k_smem_bytes);
}

constexpr int q8_smem_bytes(int tile_m, ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::q5_k) return smem_for_tile<ExpertFormat::q5_k>(tile_m);
    if (fmt == ExpertFormat::q6_k) return smem_for_tile<ExpertFormat::q6_k>(tile_m);
    return smem_for_tile<ExpertFormat::q4_k>(tile_m);
}

__device__ __forceinline__ uint32_t lds_u32_off2(const unsigned char* base, int byte_off, int odd) {
    const auto* p = reinterpret_cast<const uint32_t*>(base + byte_off);
    if (!odd) return p[0];
    return prmt(p[0], p[1], 0x5432u);
}

__device__ __forceinline__ uint32_t iq4_lo_to_s8x4(uint32_t q32) {
    const uint32_t p = (q32 & 0x000F000Fu) | ((q32 >> 4) & 0x00F000F0u);
    return iq4nl_sel_to_s8x4(prmt(p, 0u, 0x4420u));
}

__device__ __forceinline__ uint32_t iq4_hi_to_s8x4(uint32_t q32) {
    const uint32_t p = ((q32 >> 4) & 0x000F000Fu) | ((q32 >> 8) & 0x00F000F0u);
    return iq4nl_sel_to_s8x4(prmt(p, 0u, 0x4420u));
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

template <ExpertFormat k_fmt>
__device__ __forceinline__ void load_w_half_q8(unsigned char* w_smem, uint32_t slot, int tid,
                                               const uint8_t* wbase0, const uint8_t* wbase1,
                                               int row_bytes, int ks) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    unsigned char* ws = w_smem + slot;
    const int sb = ks >> 1;
    const int half = ks & 1;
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
        const int qs_off = sb_off + 16 + half * 64;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        cp_async16(ws + r * k_wstride + 16 + c16, wbase0 + r * row_bytes + qs_off + c16);
        cp_async16(ws + (64 + r) * k_wstride + 16 + c16, wbase1 + r * row_bytes + qs_off + c16);
        if (tid < 64) {
            cp_async16(ws + tid * k_wstride, wbase0 + tid * row_bytes + sb_off);
        } else if (tid < 128) {
            cp_async16(ws + tid * k_wstride, wbase1 + (tid - 64) * row_bytes + sb_off);
        }
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int sb_off = sb * 176;
        const int qs_off = sb_off + 48 + half * 64;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        cp_async16(ws + r * k_wstride + 48 + c16, wbase0 + r * row_bytes + qs_off + c16);
        cp_async16(ws + (64 + r) * k_wstride + 48 + c16, wbase1 + r * row_bytes + qs_off + c16);
        const int rh = tid >> 1;
        const int h16 = (tid & 1) * 16;
        const uint8_t* hsrc =
            (rh < 64) ? (wbase0 + rh * row_bytes) : (wbase1 + (rh - 64) * row_bytes);
        cp_async16(ws + rh * k_wstride + h16, hsrc + sb_off + h16);
        if (tid < 128) {
            const uint8_t* qhsrc =
                (tid < 64) ? (wbase0 + tid * row_bytes) : (wbase1 + (tid - 64) * row_bytes);
            cp_async16(ws + tid * k_wstride + 32, qhsrc + sb_off + 32);
        }
    } else {
        const int odd = sb & 1;
        const int shift = odd ? 2 : 0;
        const int blk_off = sb * 210 - shift;
        {
            const int r0 = tid >> 4;
            const int w4 = (tid & 15) * 4;
            const int src_off = r0 * row_bytes + blk_off + half * 64 + w4;
            int dst_off = r0 * k_wstride + w4;
            int roff = 0;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                cp_async4(ws + dst_off, wbase0 + src_off + roff);
                cp_async4(ws + dst_off + 64 * k_wstride, wbase1 + src_off + roff);
                dst_off += 16 * k_wstride;
                roff += 16 * row_bytes;
            }
        }
        {
            const int r0 = tid >> 3;
            const int w4 = (tid & 7) * 4;
            const int src_off = r0 * row_bytes + blk_off + 128 + half * 32 + w4;
            int dst_off = r0 * k_wstride + 68 + w4;
            int roff = 0;
#pragma unroll 1
            for (int j = 0; j < 2; ++j) {
                cp_async4(ws + dst_off, wbase0 + src_off + roff);
                cp_async4(ws + dst_off + 64 * k_wstride, wbase1 + src_off + roff);
                dst_off += 32 * k_wstride;
                roff += 32 * row_bytes;
            }
        }
        {
            const int r = tid >> 1;
            const int w4 = (tid & 1) * 4;
            const uint8_t* sr =
                (r < 64) ? (wbase0 + r * row_bytes) : (wbase1 + (r - 64) * row_bytes);
            cp_async4(ws + r * k_wstride + 104 + w4, sr + blk_off + 192 + half * 8 + w4);
        }
        if (tid < 128) {
            const uint8_t* sr =
                (tid < 64) ? (wbase0 + tid * row_bytes) : (wbase1 + (tid - 64) * row_bytes);
            unsigned char* dr = ws + tid * k_wstride;
            cp_async4(dr + 116, sr + sb * 210 + (odd ? 206 : 208));
            if (odd) {
                cp_async4(dr + 64, sr + blk_off + half * 64 + 64);
                cp_async4(dr + 100, sr + blk_off + 128 + half * 32 + 32);
                cp_async4(dr + 112, sr + blk_off + 192 + half * 8 + 8);
            }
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
        const uint32_t ds_dst =
            a_smem_addr + static_cast<uint32_t>(C::k_off_ads + slot * C::k_ads_bytes + tid * 16);
        cp_async16(ds_dst, dssrc, dssz);
        dssrc += 4;
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_q8_scale(const unsigned char* row_blk, int ib, int odd,
                                                float& d_sub, float& m_sub) {
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        (void)odd;
        const uint2 hdr = *reinterpret_cast<const uint2*>(row_blk);
        const int ls = static_cast<int>(((hdr.y >> (4 * ib)) & 0x0Fu) |
                                        (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        d_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
                static_cast<float>(ls - 32);
        m_sub = 0.0f;
    } else if constexpr (k_fmt == ExpertFormat::q4_k ||
                         k_fmt == ExpertFormat::q5_k) {
        (void)odd;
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
    } else {
        const int kk = ib & 3;
        const uint32_t d_word = *reinterpret_cast<const uint32_t*>(row_blk + 116);
        const uint16_t d_bits = static_cast<uint16_t>(odd ? (d_word >> 16) : (d_word & 0xFFFFu));
        const float d = __half2float(__ushort_as_half(d_bits));
        const int sc_off = 104 + (odd ? 2 : 0) + 2 * kk;
        d_sub = d * static_cast<float>(static_cast<int8_t>(row_blk[sc_off]));
        m_sub = d * static_cast<float>(static_cast<int8_t>(row_blk[sc_off + 1]));
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt>
__device__ __forceinline__ void run_q8_stage(const unsigned char* ws, uint32_t a_stage,
                                             const float2* ads_stage, uint32_t a_off0, int warp,
                                             int lane, int c, int ks,
                                             float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    const int g = lane >> 2;
    const int half = ks & 1;
    const int odd = (ks >> 1) & 1;

#pragma unroll 1
    for (int kk = 0; kk < 4; ++kk) {
        const int ib = half * 4 + kk;
        uint32_t b0[2];
        uint32_t b1[2];
        float dw[2][2];
        float mw[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int base_n = (k_mode == WgemmMode::up && k_split) ? (nt * 64 + warp * 8)
                                                                    : (warp * 16 + nt * 8);
            const unsigned char* rb = ws + (base_n + g) * C::k_wstride_bytes;
            if constexpr (k_fmt == ExpertFormat::iq4_xs) {
                const uint32_t q32 = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 16 + c * 4);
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
            } else if constexpr (k_fmt == ExpertFormat::q5_k) {
                const unsigned char* ql = rb + 48 + (kk >> 1) * 32;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                const uint32_t lo0 = (kk & 1) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu);
                const uint32_t lo1 = (kk & 1) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu);
                b0[nt] = lo0 | q5k_hi_bit(h0, ib);
                b1[nt] = lo1 | q5k_hi_bit(h1, ib);
            } else {
                const int ql_off = (kk & 1) ? 32 : 0;
                const uint32_t ql0 = lds_u32_off2(rb, ql_off + c * 4, odd);
                const uint32_t ql1 = lds_u32_off2(rb, ql_off + 16 + c * 4, odd);
                const uint32_t qh0 = lds_u32_off2(rb, 68 + c * 4, odd);
                const uint32_t qh1 = lds_u32_off2(rb, 68 + 16 + c * 4, odd);
                const uint32_t lo0 = (kk >= 2) ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu);
                const uint32_t lo1 = (kk >= 2) ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu);
                b0[nt] = q6_sub32_u32(lo0 | q6k_hi2_bits(qh0, kk));
                b1[nt] = q6_sub32_u32(lo1 | q6k_hi2_bits(qh1, kk));
            }
            const int col0 = base_n + c * 2;
            decode_q8_scale<k_fmt>(ws + col0 * C::k_wstride_bytes, ib, odd, dw[nt][0], mw[nt][0]);
            decode_q8_scale<k_fmt>(ws + (col0 + 1) * C::k_wstride_bytes, ib, odd, dw[nt][1],
                                   mw[nt][1]);
        }

        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
        constexpr bool k_single_a = (k_tm == 64 || k_fmt == ExpertFormat::q6_k);
        uint32_t a0[4];
        uint32_t a1[4];
        if constexpr (!k_single_a) ldmatrix_x4(a0, a_kk);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            uint32_t (&ac)[4] = k_single_a ? a0 : ((mt & 1) ? a1 : a0);
            if constexpr (k_single_a) {
                ldmatrix_x4(ac, a_kk + static_cast<uint32_t>(mt * 16 * C::k_bk));
            } else {
                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                if (mt + 1 < k_mt) {
                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                }
            }
            const float2 ar0 = ads_stage[(mt * 16 + g) * 4 + kk];
            const float2 ar8 = ads_stage[(mt * 16 + g + 8) * 4 + kk];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int32_t t[4];
                if constexpr (k_fmt == ExpertFormat::q6_k) {
                    mma_m16n8k32_s8_bias(t, ac, b0[nt], 0u);
                    acc[mt][nt][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                                          dw[nt][0] * ar0.x, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                                          dw[nt][1] * ar0.x, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                                          dw[nt][0] * ar8.x, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                                          dw[nt][1] * ar8.x, acc[mt][nt][3]);
                    mma_m16n8k32_s8_bias(t, ac, 0u, b1[nt]);
                    acc[mt][nt][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                                          mw[nt][0] * ar0.x, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                                          mw[nt][1] * ar0.x, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                                          mw[nt][0] * ar8.x, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                                          mw[nt][1] * ar8.x, acc[mt][nt][3]);
                } else {
                    mma_m16n8k32_s8_bias(t, ac, b0[nt], b1[nt]);
                    if constexpr (k_fmt == ExpertFormat::q4_k ||
                                  k_fmt == ExpertFormat::q5_k) {
                        acc[mt][nt][0] = fmaf(-ar0.y, mw[nt][0], acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(-ar0.y, mw[nt][1], acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(-ar8.y, mw[nt][0], acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(-ar8.y, mw[nt][1], acc[mt][nt][3]);
                    }
                    acc[mt][nt][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                                          dw[nt][0] * ar0.x, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                                          dw[nt][1] * ar0.x, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                                          dw[nt][0] * ar8.x, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                                          dw[nt][1] * ar8.x, acc[mt][nt][3]);
                }
            }
        }
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt>
__device__ __forceinline__ void wgemm_q8_kloop(unsigned char* smem, uint32_t a_smem_addr,
                                               uint32_t adst0, uint32_t a_off0, int tid, int warp,
                                               int lane, int c, int n_ks, const uint8_t* wbase0,
                                               const uint8_t* wbase1, int row_bytes,
                                               const int8_t* (&asrc)[k_tm / 32], uint32_t asz_mask,
                                               const float2* dssrc, int dssz,
                                               float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    unsigned char* w_smem = smem + C::k_off_w;
    const auto* ads_smem = reinterpret_cast<const float2*>(smem + C::k_off_ads);
    if constexpr (C::k_ws == 3) {
        const int preload = n_ks < 2 ? n_ks : 2;
        for (int p = 0; p < preload; ++p) {
            load_w_half_q8<k_fmt>(w_smem, static_cast<uint32_t>(p * C::k_w_bytes), tid, wbase0,
                                  wbase1, row_bytes, p);
            load_a_half_q8<k_tm, k_fmt>(a_smem_addr, p, adst0, tid, asrc, asz_mask, dssrc, dssz);
            cp_async_commit();
        }
        int cur = 0;
        int wr = preload;
#pragma unroll 1
        for (int ks = 0; ks < n_ks; ++ks) {
            if (ks + 1 < n_ks) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (ks + 2 < n_ks) {
                load_w_half_q8<k_fmt>(w_smem, static_cast<uint32_t>(wr * C::k_w_bytes), tid, wbase0,
                                      wbase1, row_bytes, ks + 2);
                load_a_half_q8<k_tm, k_fmt>(a_smem_addr, wr, adst0, tid, asrc, asz_mask, dssrc,
                                            dssz);
                cp_async_commit();
                wr = (wr + 1 == 3) ? 0 : (wr + 1);
            }
            run_q8_stage<k_fmt, k_mode, k_split, k_tm, k_mt>(
                w_smem + static_cast<uint32_t>(cur * C::k_w_bytes),
                a_smem_addr + static_cast<uint32_t>(cur * C::k_a_bytes), ads_smem + cur * k_tm * 4,
                a_off0, warp, lane, c, ks, acc);
            cur = (cur + 1 == 3) ? 0 : (cur + 1);
        }
        cp_async_wait<0>();
    } else {
        load_w_half_q8<k_fmt>(w_smem, 0u, tid, wbase0, wbase1, row_bytes, 0);
        load_a_half_q8<k_tm, k_fmt>(a_smem_addr, 0, adst0, tid, asrc, asz_mask, dssrc, dssz);
        cp_async_commit();

        int cur = 0;
#pragma unroll 1
        for (int ks = 0; ks < n_ks; ++ks) {
            const int nxt = cur ^ 1;
            cp_async_wait<0>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_w_half_q8<k_fmt>(w_smem, static_cast<uint32_t>(nxt * C::k_w_bytes), tid, wbase0,
                                      wbase1, row_bytes, ks + 1);
                load_a_half_q8<k_tm, k_fmt>(a_smem_addr, nxt, adst0, tid, asrc, asz_mask, dssrc,
                                            dssz);
                cp_async_commit();
            }
            run_q8_stage<k_fmt, k_mode, k_split, k_tm, k_mt>(
                w_smem + static_cast<uint32_t>(cur * C::k_w_bytes),
                a_smem_addr + static_cast<uint32_t>(cur * C::k_a_bytes), ads_smem + cur * k_tm * 4,
                a_off0, warp, lane, c, ks, acc);
            cur = nxt;
        }
        cp_async_wait<0>();
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(
    k_nt,
    (k_tm <= 32 ||
     (k_tm == 64 &&
      !(k_fmt == ExpertFormat::q4_k && k_mode == WgemmMode::up && !k_split) &&
      k_fmt != ExpertFormat::q6_k))
        ? 2
        : 1)
wgemm_q8_kernel(const WgemmQ8Args g) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;

    extern __shared__ __align__(128) unsigned char smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int ne = k_mode == WgemmMode::up ? (2 * g.inter) : g.hidden;
    const int ntiles_n = ne / k_tn;
    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    const int tiles_n = *g.w.tiles_n;
    if (tile_idx >= tiles_n) return;
    const int e = __ldg(&g.w.tiles[tile_idx].expert);

    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;
    const int n_ks = g.k / C::k_bk;
    const int row_bytes = static_cast<int>(expert_row_bytes(k_fmt, g.k));
    const uint8_t* wbase0 = nullptr;
    const uint8_t* wbase1 = nullptr;
    if constexpr (k_mode == WgemmMode::up && k_split) {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + n_tile * 64) * row_bytes;
        wbase1 = g.codes + (static_cast<int64_t>(e) * ne + g.inter + n_tile * 64) * row_bytes;
    } else {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + n0) * row_bytes;
        wbase1 = wbase0 + static_cast<int64_t>(64) * row_bytes;
    }

    const uint32_t a_smem_addr = smem_addr(smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const int ds_cols = g.k / 32;

#pragma unroll 1
    for (int sub = 0; sub < __ldg(&g.w.tiles[tile_idx].pairs); sub += k_tm) {
            if (sub > 0) __syncthreads();
            const int pb = __ldg(&g.w.tiles[tile_idx].pair_begin) + sub;
            const int n = min(k_tm, __ldg(&g.w.tiles[tile_idx].pairs) - sub);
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
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 1>(
                        smem, a_smem_addr, adst0, a_off0, tid, warp,
                        lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    break;
                case 2:
                    if constexpr (2 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 2>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 3:
                    if constexpr (3 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 3>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 4:
                    if constexpr (4 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 4>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 5:
                    if constexpr (5 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 5>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 6:
                    if constexpr (6 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 6>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 7:
                    if constexpr (7 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 7>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                default:
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, k_tm / 16>(
                        smem, a_smem_addr, adst0, a_off0, tid, warp,
                        lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    break;
            }

#pragma unroll
            for (int mt = 0; mt < k_tm / 16; ++mt) {
                if (mt >= mact) continue;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = mt * 16 + (lane >> 2) + half * 8;
                    if (row >= n) continue;
                    if constexpr (k_mode == WgemmMode::up && k_split) {
                        const int pair_base = n_tile * 64 + warp * 8 + c * 2;
                        uint16_t* dst =
                            g.out + static_cast<std::size_t>(pb + row) * g.inter + pair_base;
                        dst[0] = f32_to_bf16_bits(
                            swiglu_act<k_softcap>(acc[mt][0][2 * half], acc[mt][1][2 * half]));
                        dst[1] = f32_to_bf16_bits(swiglu_act<k_softcap>(
                            acc[mt][0][2 * half + 1], acc[mt][1][2 * half + 1]));
                    } else {
                        const int dst_row = k_mode == WgemmMode::down ? g.w.pair_dst[pb + row] : 0;
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int cl = warp * 16 + nt * 8 + c * 2;
                            const float c0 = acc[mt][nt][2 * half];
                            const float c1 = acc[mt][nt][2 * half + 1];
                            if constexpr (k_mode == WgemmMode::up) {
                                g.out[static_cast<std::size_t>(pb + row) * g.inter + (n0 + cl) / 2] =
                                    f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
                            } else {
                                *reinterpret_cast<uint32_t*>(
                                    g.out + static_cast<std::size_t>(dst_row) * g.hidden + n0 +
                                    cl) = pack_bf16x2(c0, c1);
                            }
                        }
                    }
                }
        }
    }
}

bool fast_smem_fits(const LaunchPolicy& policy, int smem_bytes) noexcept {
    const int limit_bytes =
        policy.smem_block_optin_bytes > 0 ? policy.smem_block_optin_bytes : 101376;
    return smem_bytes <= limit_bytes;
}

template <WgemmMode k_mode, bool k_allow_n_tail = false>
int plan_wgemm_grid(int tokens, const RouteWork& work, int& tr, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const Shape& s = work.shape;
    SEPPIA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, tag);
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int ne = k_is_up ? 2 * s.inter : s.hidden;
    if constexpr (!k_allow_n_tail) {
        SEPPIA_CHECK((ne % k_tn) == 0, tag);
        return (ne / k_tn) * row_tiles;
    } else {
        SEPPIA_CHECK((ne % 2) == 0, tag);
        return math::ceil_div(ne, k_tn) * row_tiles;
    }
}

template <class Kernel, class Args>
void launch_dyn_smem(Kernel* kernel, int grid, int smem_bytes, cudaStream_t stream, const Args& g) {
    set_dynamic_smem_once(kernel, static_cast<std::size_t>(smem_bytes));
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(grid));
    cfg.blockDim = dim3(k_nt);
    cfg.dynamicSmemBytes = static_cast<std::size_t>(smem_bytes);
    cfg.stream = stream;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, g));
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_bf16(const void* codes, const void* scales, const float* factors,
                    ExpertFormat fmt, GateUpLayout layout,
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
    dispatch_fast_fmt(fmt, [&](auto fmt_c) {
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_f = std::decay_t<decltype(fmt_c)>::value;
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

template <WgemmMode k_mode, class Fn>
void dispatch_wgemm_shape(const Shape& shape, Fn&& fn) {
    auto invoke = [&](auto h_c, auto i_c) {
        if constexpr (k_mode == WgemmMode::up) {
            dispatch_bool(shape.softcap_act, [&](auto soft_c) { fn(h_c, i_c, soft_c); });
        } else {
            fn(h_c, i_c, std::false_type{});
        }
    };
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            invoke(std::integral_constant<int, 2304>{}, std::integral_constant<int, 1152>{});
            return;
        case TileSpec::h2048_i512_e256:
            invoke(std::integral_constant<int, 2048>{}, std::integral_constant<int, 512>{});
            return;
        case TileSpec::generic:
            invoke(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
            return;
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, bool k_softcap>
void launch_wgemm_q8_tile(int tile_m, int grid, cudaStream_t stream, const WgemmQ8Args& g) {
    if (tile_m == 32) {
        launch_dyn_smem(wgemm_q8_kernel<k_fmt, k_mode, k_split, 32, k_softcap>,
                        grid, WgemmQ8Cfg<32, k_fmt>::k_smem_bytes, stream, g);
    } else if (tile_m == 64) {
        launch_dyn_smem(wgemm_q8_kernel<k_fmt, k_mode, k_split, 64, k_softcap>,
                        grid, WgemmQ8Cfg<64, k_fmt>::k_smem_bytes, stream, g);
    } else {
        launch_dyn_smem(wgemm_q8_kernel<k_fmt, k_mode, k_split, 128, k_softcap>,
                        grid, WgemmQ8Cfg<128, k_fmt>::k_smem_bytes, stream, g);
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode>
void launch_wgemm_q8_fmt(bool split, bool softcap, int tile_m, int grid, cudaStream_t stream,
                         const WgemmQ8Args& g) {
    if constexpr (k_mode == WgemmMode::up) {
        dispatch_bool(split, [&](auto split_c) {
            dispatch_bool(softcap, [&](auto soft_c) {
                launch_wgemm_q8_tile<k_fmt, WgemmMode::up, std::decay_t<decltype(split_c)>::value,
                                     std::decay_t<decltype(soft_c)>::value>(tile_m, grid, stream,
                                                                            g);
            });
        });
    } else {
        (void)split;
        (void)softcap;
        launch_wgemm_q8_tile<k_fmt, WgemmMode::down, false, false>(tile_m, grid, stream, g);
    }
}

template <WgemmMode k_mode>
void run_wgemm_q8(const void* codes, ExpertFormat fmt, GateUpLayout layout,
                  const int8_t* a_i8, const float* a_ds, int tokens, const RouteWork& work,
                  uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_q8_supported(fmt, layout, k_is_up, policy, work.shape), tag);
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

    const int avg_pairs = (tokens * s.top_k + s.experts - 1) / s.experts;
    const int smem128 = q8_smem_bytes(128, fmt);
    const int tile_m =
        (tr == 32) ? 32 : ((k_is_up && avg_pairs > 32 && fast_smem_fits(policy, smem128)) ? 128 : 64);
    const WgemmQ8Args g{static_cast<const uint8_t*>(codes), a_i8,
                        reinterpret_cast<const float2*>(a_ds), work, out_bf16, s.hidden, s.inter, k};

    switch (fmt) {
        case ExpertFormat::iq4_xs:
            launch_wgemm_q8_fmt<ExpertFormat::iq4_xs, k_mode>(split, softcap, tile_m, grid,
                                                                       stream, g);
            break;
        case ExpertFormat::q4_k:
            launch_wgemm_q8_fmt<ExpertFormat::q4_k, k_mode>(split, softcap, tile_m, grid,
                                                                     stream, g);
            break;
        case ExpertFormat::q5_k:
            launch_wgemm_q8_fmt<ExpertFormat::q5_k, k_mode>(split, softcap, tile_m, grid,
                                                                     stream, g);
            break;
        case ExpertFormat::q6_k:
            launch_wgemm_q8_fmt<ExpertFormat::q6_k, k_mode>(split, softcap, tile_m, grid,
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
            x_bf16, tokens, work, act_bf16, stream, "moe::wgemm_gate_up: invalid args", delta_gu);
    });
}

void wgemm_down(const Expert& expert, const uint16_t* act_bf16, int tokens,
                const RouteWork& work, uint16_t* down_bf16, const LaunchPolicy&, cudaStream_t stream) {
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_bf16<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            GateUpLayout::interleaved, act_bf16, tokens, work, down_bf16, stream,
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
        return fast_smem_fits(policy, fp8_smem_bytes(k_fmt_fp8_block, k, 128));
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
    if (!is_kquant_fast_format(format)) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 256) != 0 || (n % k_tn) != 0) return false;
    if (format == ExpertFormat::q6_k && (k % 512) != 0) return false;
    return fast_smem_fits(policy, q8_smem_bytes(128, format));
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
    run_wgemm_q8<WgemmMode::up>(expert.w13, expert.w13_format, expert.gate_up, x_i8, x_ds, tokens,
                                work, act_bf16, policy, stream,
                                "moe::wgemm_gate_up_q8: invalid arguments");
}

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds,
                   int tokens, const RouteWork& work, uint16_t* down_bf16,
                   const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::down>(expert.w2, expert.w2_format, GateUpLayout::interleaved,
                                  act_i8, act_ds, tokens, work, down_bf16, policy, stream,
                                  "moe::wgemm_down_q8: invalid arguments");
}

}  // namespace seppia::kernels::moe
