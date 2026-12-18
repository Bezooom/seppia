#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "wgemm_mxfp4_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/moe/wgemm_mx_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

#if SEPPIA_HAS_SM120_FAMILY
template <int kBidA, int kTidA, int kBidB, int kTidB>
__device__ __forceinline__ void mma_m16n8k64_mxfp4(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1, uint32_t sfa,
                                                   uint32_t sfb) {
    static_assert((kBidA == 0 || kBidA == 2) && (kTidA == 0 || kTidA == 1));
    static_assert((kBidB == 0 || kBidB == 2) && kTidB >= 0 && kTidB <= 3);
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col"
        ".f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "n"(kBidA), "n"(kTidA), "r"(sfb), "n"(kBidB), "n"(kTidB));
}

template <int kBidA, int kTidA, int kBidB, int kTidB>
__device__ __forceinline__ void mma_m16n8k32_w4a8(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1, uint32_t sfa,
                                                  uint32_t sfb) {
    static_assert(kBidA >= 0 && kBidA <= 3 && (kTidA == 0 || kTidA == 1));
    static_assert(kBidB >= 0 && kBidB <= 3 && kTidB >= 0 && kTidB <= 3);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "n"(kBidA), "n"(kTidA), "r"(sfb), "n"(kBidB), "n"(kTidB));
}
#endif

__global__ void __launch_bounds__(256)
quantize_mxfp4_bf16_kernel(const uint16_t* __restrict__ x_bf16, int rows, int cols,
                           uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales) {
    const int n_blks = cols >> 5;
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_blks);
    const std::size_t bi =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    if (bi >= total) return;
    const auto* src = reinterpret_cast<const uint4*>(x_bf16 + bi * 32u);
    const uint4 v0 = __ldg(src + 0);
    const uint4 v1 = __ldg(src + 1);
    const uint4 v2 = __ldg(src + 2);
    const uint4 v3 = __ldg(src + 3);
    const float amax =
        fmaxf(fmaxf(nvfp4::bf16x8_finite_amax(v0), nvfp4::bf16x8_finite_amax(v1)),
              fmaxf(nvfp4::bf16x8_finite_amax(v2), nvfp4::bf16x8_finite_amax(v3)));
    uint8_t sc = 0x7Fu;
    float inv = 0.0f;
    amax_to_ue8m0(amax, 1.0f / nvfp4::k_e2m1_max, sc, inv);
    out_scales[bi] = sc;
    *reinterpret_cast<uint4*>(out_codes + bi * 16u) = make_uint4(
        nvfp4::quantize_bf16x8_to_e2m1x8(v0, inv), nvfp4::quantize_bf16x8_to_e2m1x8(v1, inv),
        nvfp4::quantize_bf16x8_to_e2m1x8(v2, inv), nvfp4::quantize_bf16x8_to_e2m1x8(v3, inv));
}

template <int k_tm>
struct WgemmMxfp4Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_as = k_tm <= 32 ? 3 : 2;
    static constexpr int k_min_blocks = 2;
    static constexpr int k_warp_m = k_tm / 2;
    static constexpr int k_mt = k_warp_m / 16;
    static constexpr int k_a_bytes = k_tm * (k_bk / 2);
    static constexpr int k_a_sc_bytes = (k_tm * 4 + 255) & ~255;
    static constexpr int k_a_stage_bytes = k_a_bytes + k_a_sc_bytes;
    static constexpr int k_w_bytes = k_tn * (k_bk / 2);
    static constexpr int k_w_sc_bytes = k_tn * 4;
    static constexpr int k_off_w = k_as * k_a_stage_bytes;
    static constexpr int k_off_w_sc = k_off_w + k_w_bytes;
    static constexpr int k_loop_bytes = k_off_w_sc + k_w_sc_bytes;
    static constexpr int k_epi_bytes = k_tm * 136 * static_cast<int>(sizeof(uint16_t));
    static constexpr int k_smem_bytes = k_loop_bytes > k_epi_bytes ? k_loop_bytes : k_epi_bytes;
    static_assert(k_tm == 32 || k_tm == 128);
    static_assert(k_smem_bytes <= 49152);
};

template <int k_tm>
struct WgemmMxfp4W4A8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_as = 2;
    static constexpr int k_min_blocks = 2;
    static constexpr int k_warp_m = k_tm / 2;
    static constexpr int k_mt = k_warp_m / 16;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_a_sc_bytes = (k_tm * 4 + 255) & ~255;
    static constexpr int k_a_stage_bytes = k_a_bytes + k_a_sc_bytes;
    static constexpr int k_w_bytes = k_tn * (k_bk / 2);
    static constexpr int k_w_sc_bytes = k_tn * 4;
    static constexpr int k_off_w = k_as * k_a_stage_bytes;
    static constexpr int k_off_w_sc = k_off_w + k_w_bytes;
    static constexpr int k_loop_bytes = k_off_w_sc + k_w_sc_bytes;
    static constexpr int k_epi_bytes = k_tm * 136 * static_cast<int>(sizeof(uint16_t));
    static constexpr int k_smem_bytes = k_loop_bytes > k_epi_bytes ? k_loop_bytes : k_epi_bytes;
    static_assert(k_tm == 32 || k_tm == 64);
    static_assert(k_smem_bytes <= 49152);
};

__device__ __forceinline__ uint4 mxfp4_ggml_to_mma_u4(const uint8_t* qs, const uint8_t* row_end) {
    uint32_t w[4];
    mxfp4_load_qs_safe(qs, row_end, w);
    auto pack_lo = [](uint32_t a, uint32_t b) {
        const uint32_t t0 = (a & 0x000F000Fu) | ((a >> 4) & 0x00F000F0u);
        const uint32_t t1 = (b & 0x000F000Fu) | ((b >> 4) & 0x00F000F0u);
        return __byte_perm(t0, t1, 0x6420u);
    };
    auto pack_hi = [](uint32_t a, uint32_t b) {
        const uint32_t t0 = ((a >> 4) & 0x000F000Fu) | ((a >> 8) & 0x00F000F0u);
        const uint32_t t1 = ((b >> 4) & 0x000F000Fu) | ((b >> 8) & 0x00F000F0u);
        return __byte_perm(t0, t1, 0x6420u);
    };
    return make_uint4(pack_lo(w[0], w[1]), pack_lo(w[2], w[3]), pack_hi(w[0], w[1]),
                      pack_hi(w[2], w[3]));
}

template <int k_bid, int k_tid_a>
__device__ __forceinline__ void mma_mxfp4_row_x4(float (&row_acc)[4][4], const uint32_t (&a)[4],
                                                 const uint32_t (&b0)[4], const uint32_t (&b1)[4],
                                                 uint32_t sfa, uint32_t sfb) {
#if SEPPIA_HAS_SM120_FAMILY
    mma_m16n8k64_mxfp4<k_bid, k_tid_a, k_bid, 0>(row_acc[0], a, b0[0], b0[1], sfa, sfb);
    mma_m16n8k64_mxfp4<k_bid, k_tid_a, k_bid, 1>(row_acc[1], a, b0[2], b0[3], sfa, sfb);
    mma_m16n8k64_mxfp4<k_bid, k_tid_a, k_bid, 2>(row_acc[2], a, b1[0], b1[1], sfa, sfb);
    mma_m16n8k64_mxfp4<k_bid, k_tid_a, k_bid, 3>(row_acc[3], a, b1[2], b1[3], sfa, sfb);
#else
    (void)row_acc;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
#endif
}

#if SEPPIA_HAS_SM120_FAMILY
template <int k_kk, int k_mt, int k_nt>
__device__ __forceinline__ void mxfp4_w4a8_nstep(const uint32_t (&a0)[4], const uint32_t (&a1)[4],
                                                 const unsigned char* w_smem, int warp_n, int g_id,
                                                 int c, uint32_t sfa, uint32_t sfb,
                                                 float (&acc)[k_mt][4][4]) {
    const int w_row = warp_n * 32 + k_nt * 8 + g_id;
    const uint32_t x = *reinterpret_cast<const uint32_t*>(w_smem + w_row * 64 + k_kk * 16 + c * 4);
    const uint32_t b0 = (x & 0x0F0F0F0Fu) << 2;
    const uint32_t b1 = (x >> 2) & 0x3C3C3C3Cu;
    mma_m16n8k32_w4a8<k_kk, 0, k_kk, k_nt>(acc[0][k_nt], a0, b0, b1, sfa, sfb);
    if constexpr (k_mt == 2) {
        mma_m16n8k32_w4a8<k_kk, 1, k_kk, k_nt>(acc[1][k_nt], a1, b0, b1, sfa, sfb);
    }
}
#endif

template <int k_kk, int k_mt>
__device__ __forceinline__ void mxfp4_w4a8_kstep(uint32_t a_base, uint32_t a_off0,
                                                 const unsigned char* w_smem, int warp_n, int g_id,
                                                 int c, uint32_t sfa, uint32_t sfb,
                                                 float (&acc)[k_mt][4][4]) {
    constexpr uint32_t k_xor = static_cast<uint32_t>(k_kk << 5);
    const uint32_t a_k = a_base + (a_off0 ^ k_xor);
    uint32_t a0[4];
    ldmatrix_x4(a0, a_k);
    uint32_t a1[4];
    if constexpr (k_mt == 2) {
        ldmatrix_x4(a1, a_k + 2048u);
    }
#if SEPPIA_HAS_SM120_FAMILY
    mxfp4_w4a8_nstep<k_kk, k_mt, 0>(a0, a1, w_smem, warp_n, g_id, c, sfa, sfb, acc);
    mxfp4_w4a8_nstep<k_kk, k_mt, 1>(a0, a1, w_smem, warp_n, g_id, c, sfa, sfb, acc);
    mxfp4_w4a8_nstep<k_kk, k_mt, 2>(a0, a1, w_smem, warp_n, g_id, c, sfa, sfb, acc);
    mxfp4_w4a8_nstep<k_kk, k_mt, 3>(a0, a1, w_smem, warp_n, g_id, c, sfa, sfb, acc);
#else
    (void)w_smem;
    (void)warp_n;
    (void)g_id;
    (void)c;
    (void)sfa;
    (void)sfb;
    (void)acc;
    (void)a1;
#endif
}

template <int k_tm, int k_mt>
__device__ __forceinline__ void store_wgemm_sqrelu_mxfp8_epilogue(
    const float (&acc)[k_mt][4][4], int sub_n, int sub_pb, int n0, int warp_m, int warp_n, int lane,
    const WgemmMxArgs& g) {
    constexpr int k_warp_m = k_tm / 2;
    const int g_id = lane >> 2;
    const int c = lane & 3;
    const int m_base = warp_m * k_warp_m;
    const int col_blk = (n0 >> 5) + warp_n;
    const int col_base = n0 + warp_n * 32;
    const float clamp = g.w.shape.act_clamp;

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = m_base + mt * 16 + g_id + half * 8;
            float v[8];
            float amax = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float v0 = squared_relu_tanh_act(acc[mt][nt][2 * half], clamp);
                const float v1 = squared_relu_tanh_act(acc[mt][nt][2 * half + 1], clamp);
                v[2 * nt] = v0;
                v[2 * nt + 1] = v1;
                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            uint8_t sc = 0x7Fu;
            float inv = 0.0f;
            amax_to_ue8m0(amax, 1.0f / nvfp4::k_e4m3_max, sc, inv);

            if (row < sub_n) {
                const std::size_t out_row = static_cast<std::size_t>(sub_pb + row);
                uint8_t* const code_row =
                    g.out_mx_codes + out_row * static_cast<std::size_t>(g.inter) + col_base;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t p4 =
                        fp8x::f32x4_to_e4m3x4(v[2 * nt] * inv, v[2 * nt + 1] * inv, 0.0f, 0.0f);
                    *reinterpret_cast<uint16_t*>(code_row + nt * 8 + c * 2) =
                        static_cast<uint16_t>(p4 & 0xFFFFu);
                }
                if (c == 0) {
                    g.out_mx_scales[out_row * static_cast<std::size_t>(g.inter >> 5) + col_blk] =
                        sc;
                }
            }
        }
    }
}

template <WgemmMode k_mode, int k_tm, bool k_emit_mx8>
__global__ void __launch_bounds__(k_nt, WgemmMxfp4W4A8Cfg<k_tm>::k_min_blocks)
wgemm_mxfp4_w4a8_120a_kernel(const WgemmMxArgs g) {
    using C = WgemmMxfp4W4A8Cfg<k_tm>;
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    static_assert(!k_emit_mx8 || k_is_up);
    const int k_cols = g.k;
    const int n_ks = k_cols / C::k_bk;
    const int sc_cols = k_cols >> 5;
    const int ne = k_is_up ? g.inter : g.hidden;
    const int ntiles_n = ne / k_tn;
    const std::size_t w_rb = static_cast<std::size_t>(k_cols >> 5) * sizeof(BlockMXFP4);

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb_all = tile.pair_begin;
    const int n_all = tile.pairs;
    if (n_all <= 0) return;
    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;

    extern __shared__ __align__(128) unsigned char smem[];
    const uint32_t smem_base = smem_addr(smem);
    unsigned char* const w_smem = smem + C::k_off_w;
    uint8_t* const w_sc_smem = smem + C::k_off_w_sc;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int g_id = lane >> 2;
    const int c = lane & 3;

    const int r_ld_a = tid >> 3;
    const int ch_ld_a = tid & 7;
    const uint32_t a_dst0 = swizzle_128(r_ld_a, ch_ld_a);

    const int r_ld_w = tid >> 2;
    const int ch_ld_w = tid & 3;
    const uint8_t* const wrow0 =
        g.codes + (static_cast<std::size_t>(e) * ne + static_cast<std::size_t>(n0 + r_ld_w)) * w_rb;
    const uint8_t* const wrow1 =
        g.codes +
        (static_cast<std::size_t>(e) * ne + static_cast<std::size_t>(n0 + r_ld_w + 64)) * w_rb;

    const uint32_t a_off0 = swizzle_128(warp_m * C::k_warp_m + (lane & 15), lane >> 4);
    const uint32_t w_sc_off = static_cast<uint32_t>((warp_n * 32 + c * 8 + g_id) * 4);
    const uint32_t a_sc_off0 =
        (k_tm == 32) ? static_cast<uint32_t>((warp_m * 16 + (c & 1) * 8 + g_id) * 4)
                     : static_cast<uint32_t>((warp_m * 32 + (c >> 1) * 16 + (c & 1) * 8 + g_id) * 4);

    for (int m_sub = 0; m_sub < n_all; m_sub += k_tm) {
        const int pb = pb_all + m_sub;
        const int n = (n_all - m_sub < k_tm) ? (n_all - m_sub) : k_tm;

        constexpr int k_a_iters = k_tm / 32;
        const uint8_t* asrc[k_a_iters];
        uint32_t asz_mask = 0u;
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            const int r = r_ld_a + i * 32;
            const int rr = r < n ? r : 0;
            const uint8_t* arow =
                k_is_up ? (g.a_codes + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_cols)
                        : (g.a_codes + static_cast<std::size_t>(pb + rr) * k_cols);
            asrc[i] = arow + static_cast<std::size_t>(ch_ld_a) * 16u;
            if (r < n) asz_mask |= (1u << i);
        }
        const uint8_t* a_ssrc = nullptr;
        int a_ssz = 0;
        if (tid < k_tm) {
            const int rr = tid < n ? tid : 0;
            a_ssrc =
                k_is_up
                    ? (g.a_scales + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * sc_cols)
                    : (g.a_scales + static_cast<std::size_t>(pb + rr) * sc_cols);
            a_ssz = tid < n ? 4 : 0;
        }

        auto load_a = [&](uint32_t stage_off) SEPPIA_INLINE_LAMBDA {
            const uint32_t base = smem_base + stage_off;
#pragma unroll
            for (int i = 0; i < k_a_iters; ++i) {
                cp_async16(base + a_dst0 + static_cast<uint32_t>(i * 4096), asrc[i],
                           (asz_mask & (1u << i)) ? 16 : 0);
                asrc[i] += C::k_bk;
            }
            if (tid < k_tm) {
                cp_async4_z_u32(base + C::k_a_bytes + static_cast<uint32_t>(tid * 4), a_ssrc, a_ssz);
                a_ssrc += 4;
            }
        };

        if (n_ks > 0) load_a(0u);
        cp_async_commit();

        float acc[C::k_mt][4][4];
#pragma unroll
        for (int mt = 0; mt < C::k_mt; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
            }
        }

        const bool warp_active = (warp_m * C::k_warp_m) < n;
        uint32_t a_rd = 0u;
        uint32_t a_wr = static_cast<uint32_t>(C::k_a_stage_bytes);

#pragma unroll 1
        for (int ks = 0; ks < n_ks; ++ks) {
            const std::size_t blk_off =
                static_cast<std::size_t>(ks * 4 + ch_ld_w) * sizeof(BlockMXFP4);
            const uint8_t* p0 = wrow0 + blk_off;
            const uint8_t* p1 = wrow1 + blk_off;
            *reinterpret_cast<uint4*>(w_smem + r_ld_w * 64 + ch_ld_w * 16) =
                mxfp4_load_qs_u4_safe(p0 + 1, wrow0 + w_rb);
            *reinterpret_cast<uint4*>(w_smem + (r_ld_w + 64) * 64 + ch_ld_w * 16) =
                mxfp4_load_qs_u4_safe(p1 + 1, wrow1 + w_rb);
            w_sc_smem[r_ld_w * 4 + ch_ld_w] = __ldg(p0);
            w_sc_smem[(r_ld_w + 64) * 4 + ch_ld_w] = __ldg(p1);

            cp_async_wait<0>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_a(a_wr);
                a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_stage_bytes), C::k_as);
            }
            cp_async_commit();

            if (warp_active) {
                const uint32_t a_base = smem_base + a_rd;
                const unsigned char* a_ptr = smem + a_rd;
                const uint32_t sfb = *reinterpret_cast<const uint32_t*>(w_sc_smem + w_sc_off);
                const uint32_t sfa =
                    *reinterpret_cast<const uint32_t*>(a_ptr + C::k_a_bytes + a_sc_off0);
                mxfp4_w4a8_kstep<0, C::k_mt>(a_base, a_off0, w_smem, warp_n, g_id, c, sfa, sfb, acc);
                mxfp4_w4a8_kstep<1, C::k_mt>(a_base, a_off0, w_smem, warp_n, g_id, c, sfa, sfb, acc);
                mxfp4_w4a8_kstep<2, C::k_mt>(a_base, a_off0, w_smem, warp_n, g_id, c, sfa, sfb, acc);
                mxfp4_w4a8_kstep<3, C::k_mt>(a_base, a_off0, w_smem, warp_n, g_id, c, sfa, sfb, acc);
            }
            a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_stage_bytes), C::k_as);
            __syncthreads();
        }

        cp_async_wait<0>();
        __syncthreads();
        if constexpr (k_emit_mx8) {
            if (warp_active) {
                store_wgemm_sqrelu_mxfp8_epilogue<k_tm, C::k_mt>(acc, n, pb, n0, warp_m, warp_n,
                                                                 lane, g);
            }
            __syncthreads();
        } else {
            store_wgemm_mx_epilogue<k_mode, k_tm, C::k_mt, false, k_is_up>(
                smem, acc, n, pb, n0, tid, warp_m, warp_n, lane, g);
        }
    }
}

template <WgemmMode k_mode, bool k_split, bool k_nongated, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmMxfp4Cfg<k_tm>::k_min_blocks)
wgemm_mxfp4_120a_kernel(const WgemmMxArgs g) {
    static_assert(!(k_split && k_nongated));
    using C = WgemmMxfp4Cfg<k_tm>;
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    const int k_cols = g.k;
    const int n_ks = k_cols / C::k_bk;
    const int ne = k_is_up ? (k_nongated ? g.inter : (2 * g.inter)) : g.hidden;
    const int ntiles_n = ne / k_tn;
    const int a_code_rb = k_cols >> 1;
    const int a_sc_rb = k_cols >> 5;
    const std::size_t w_rb = static_cast<std::size_t>(k_cols >> 5) * sizeof(BlockMXFP4);

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    if (n <= 0) return;
    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;

    extern __shared__ __align__(128) unsigned char smem[];
    const uint32_t smem_base = smem_addr(smem);
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* w_sc_smem = smem + C::k_off_w_sc;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int g_id = lane >> 2;
    const int c = lane & 3;

    const int r_ld = tid >> 2;
    const int ch_ld = tid & 3;
    const uint32_t adst0 = swizzle_a64(r_ld, ch_ld);

    auto w_row_ptr = [&](int smem_row) -> const uint8_t* {
        int local_r = 0;
        if constexpr (k_is_up && k_split) {
            local_r = n_tile * 64 + (smem_row >> 1) + ((smem_row & 1) ? g.inter : 0);
        } else {
            local_r = n0 + smem_row;
        }
        return g.codes + (static_cast<std::size_t>(e) * ne + static_cast<std::size_t>(local_r)) * w_rb;
    };
    const uint8_t* wrow0 = w_row_ptr(r_ld);
    const uint8_t* wrow1 = w_row_ptr(r_ld + 64);

    constexpr int k_a_iters = k_tm <= 64 ? 1 : (k_tm / 64);
    const uint8_t* asrc[k_a_iters];
    uint32_t asz_mask = 0u;
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int r = r_ld + 64 * i;
        if (r < k_tm) {
            const int rr = r < n ? r : 0;
            const uint8_t* arow =
                k_is_up ? (g.a_codes + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * a_code_rb)
                        : (g.a_codes + static_cast<std::size_t>(pb + rr) * a_code_rb);
            asrc[i] = arow + ch_ld * 16;
            if (r < n) asz_mask |= (1u << i);
        } else {
            asrc[i] = nullptr;
        }
    }
    const uint8_t* a_ssrc = nullptr;
    int a_ssz = 0;
    if (tid < k_tm) {
        const int rr = tid < n ? tid : 0;
        a_ssrc = k_is_up ? (g.a_scales + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * a_sc_rb)
                         : (g.a_scales + static_cast<std::size_t>(pb + rr) * a_sc_rb);
        a_ssz = tid < n ? 4 : 0;
    }

    auto load_a = [&](uint32_t stage_off) SEPPIA_INLINE_LAMBDA {
        const uint32_t base = smem_base + stage_off;
        if constexpr (k_tm == 32) {
            if (tid < 128) {
                cp_async16(base + adst0, asrc[0], (asz_mask & 1u) ? 16 : 0);
                asrc[0] += 64;
            }
        } else {
#pragma unroll
            for (int i = 0; i < k_a_iters; ++i) {
                cp_async16(base + adst0 + static_cast<uint32_t>(i * 4096), asrc[i],
                           (asz_mask & (1u << i)) ? 16 : 0);
                asrc[i] += 64;
            }
        }
        if (tid < k_tm) {
            cp_async4_z_u32(base + C::k_a_bytes + static_cast<uint32_t>(tid * 4), a_ssrc, a_ssz);
            a_ssrc += 4;
        }
    };

#pragma unroll
    for (int s = 0; s < C::k_as - 1; ++s) {
        if (s < n_ks) load_a(static_cast<uint32_t>(s * C::k_a_stage_bytes));
        cp_async_commit();
    }

    const uint32_t a_off0 = swizzle_a64(warp_m * C::k_warp_m + (lane & 15), lane >> 4);
    const int mat = lane >> 3;
    const int w_row_ld = warp_n * 32 + (mat >> 1) * 8 + (lane & 7);
    const uint32_t w_off0 = swizzle_a64(w_row_ld, mat & 1);
    const uint32_t w_sc_off = static_cast<uint32_t>((warp_n * 32 + c * 8 + g_id) * 4);
    const uint32_t a_sc_off0 =
        k_tm == 32 ? static_cast<uint32_t>((warp_m * 16 + (c & 1) * 8 + g_id) * 4)
                   : static_cast<uint32_t>((warp_m * 64 + (c >> 1) * 16 + (c & 1) * 8 + g_id) * 4);

    float acc[C::k_mt][4][4];
#pragma unroll
    for (int mt = 0; mt < C::k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    const bool warp_active = (warp_m * C::k_warp_m) < n;
    uint32_t a_rd = 0u;
    uint32_t a_wr = static_cast<uint32_t>((C::k_as - 1) * C::k_a_stage_bytes);

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const std::size_t blk_off = static_cast<std::size_t>(ks * 4 + ch_ld) * sizeof(BlockMXFP4);
        const uint8_t* p0 = wrow0 + blk_off;
        const uint8_t* p1 = wrow1 + blk_off;
        *reinterpret_cast<uint4*>(w_smem + adst0) = mxfp4_ggml_to_mma_u4(p0 + 1, wrow0 + w_rb);
        *reinterpret_cast<uint4*>(w_smem + adst0 + 4096u) =
            mxfp4_ggml_to_mma_u4(p1 + 1, wrow1 + w_rb);
        w_sc_smem[r_ld * 4 + ch_ld] = __ldg(p0);
        w_sc_smem[(r_ld + 64) * 4 + ch_ld] = __ldg(p1);

        if constexpr (C::k_as == 3) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        if (ks + (C::k_as - 1) < n_ks) {
            load_a(a_wr);
            a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_stage_bytes), C::k_as);
        }
        cp_async_commit();

        if (warp_active) {
            const uint32_t a_base = smem_base + a_rd;
            const unsigned char* a_ptr = smem + a_rd;
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(w_sc_smem + w_sc_off);
            const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(a_ptr + C::k_a_bytes + a_sc_off0);
            const uint32_t sfa1 =
                (C::k_mt == 4)
                    ? *reinterpret_cast<const uint32_t*>(a_ptr + C::k_a_bytes + a_sc_off0 + 128u)
                    : 0u;

            auto run_kk = [&](auto bid_c, uint32_t k_xor) SEPPIA_INLINE_LAMBDA {
                constexpr int k_bid = decltype(bid_c)::value;
                const uint32_t w_k = smem_base + C::k_off_w + (w_off0 ^ k_xor);
                const uint32_t a_k = a_base + (a_off0 ^ k_xor);
                uint32_t b0[4], b1[4], a0[4];
                ldmatrix_x4(b0, w_k);
                ldmatrix_x4(b1, w_k + 1024u);
                ldmatrix_x4(a0, a_k);
                if constexpr (C::k_mt == 1) {
                    mma_mxfp4_row_x4<k_bid, 0>(acc[0], a0, b0, b1, sfa0, sfb);
                } else {
                    static_assert(C::k_mt == 4);
                    uint32_t a1[4];
                    ldmatrix_x4(a1, a_k + 1024u);
                    mma_mxfp4_row_x4<k_bid, 0>(acc[0], a0, b0, b1, sfa0, sfb);
                    ldmatrix_x4(a0, a_k + 2048u);
                    mma_mxfp4_row_x4<k_bid, 1>(acc[1], a1, b0, b1, sfa0, sfb);
                    ldmatrix_x4(a1, a_k + 3072u);
                    mma_mxfp4_row_x4<k_bid, 0>(acc[2], a0, b0, b1, sfa1, sfb);
                    mma_mxfp4_row_x4<k_bid, 1>(acc[3], a1, b0, b1, sfa1, sfb);
                    asm volatile("" : "+f"(acc[0][0][0]), "+f"(acc[1][0][0]), "+f"(acc[2][0][0]),
                                      "+f"(acc[3][0][0]));
                }
            };
            run_kk(std::integral_constant<int, 0>{}, 0u);
            run_kk(std::integral_constant<int, 2>{}, 32u);
        }
        a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_stage_bytes), C::k_as);
        __syncthreads();
    }

    cp_async_wait<0>();
    __syncthreads();
    store_wgemm_mx_epilogue<k_mode, k_tm, C::k_mt, k_softcap, k_nongated>(smem, acc, n, pb, n0,
                                                                          tid, warp_m, warp_n,
                                                                          lane, g);
}

template <WgemmMode k_mode>
void run_wgemm_mxfp4(const void* codes, ExpertFormat fmt, GateUpLayout layout,
                     ExpertLayout exp_layout, const uint8_t* a_codes, const uint8_t* a_scales,
                     int tokens, const RouteWork& work, uint16_t* out_bf16,
                     const LaunchPolicy& policy, cudaStream_t stream, const char* tag) {
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(exp_layout == ExpertLayout::row_major, tag);
    SEPPIA_CHECK(wgemm_mxfp4_supported(fmt, layout, k_is_up, policy, work.shape), tag);
    SEPPIA_CHECK(codes != nullptr && a_codes != nullptr && a_scales != nullptr &&
                     out_bf16 != nullptr && work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(a_codes) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(a_scales) & 3u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(out_bf16) & 15u) == 0u,
                 tag);

    int tr = 0;
    const int grid = plan_wgemm_grid<k_mode, false>(tokens, work, tr, tag, layout);
    const int k_val = k_is_up ? work.shape.hidden : work.shape.inter;
    const WgemmMxArgs g{static_cast<const uint8_t*>(codes), nullptr, a_codes, a_scales, work,
                        out_bf16, nullptr, nullptr, work.shape.hidden, work.shape.inter, k_val};
    if constexpr (k_is_up) {
        if (layout == GateUpLayout::nongated) {
            dispatch_bool(tr == 32, [&](auto tr32_c) {
                constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
                launch_dyn_smem(wgemm_mxfp4_120a_kernel<k_mode, false, true, k_tm, false>, grid,
                                WgemmMxfp4Cfg<k_tm>::k_smem_bytes, stream, g);
            });
            return;
        }
    }
    const bool split = k_is_up && (layout == GateUpLayout::split);
    const bool soft = k_is_up && work.shape.softcap_act;
    for_bools(
        [&](auto sp_c, auto tr32_c, auto sf_c) {
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            launch_dyn_smem(
                wgemm_mxfp4_120a_kernel<k_mode, std::decay_t<decltype(sp_c)>::value, false, k_tm,
                                        std::decay_t<decltype(sf_c)>::value>,
                grid, WgemmMxfp4Cfg<k_tm>::k_smem_bytes, stream, g);
        },
        split, tr == 32, soft);
}

}  // namespace

bool wgemm_mxfp4_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                           const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (!policy.block_scaled_mma || format != ExpertFormat::mxfp4) return false;
    if (is_up && !is_supported_moe_act_layout(layout, shape.act)) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? w13_rows(layout, shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % k_tn) != 0) return false;
    return fast_smem_fits(policy, WgemmMxfp4Cfg<128>::k_smem_bytes);
}

bool wgemm_mxfp4_w4a8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                                const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (!policy.block_scaled_mma || format != ExpertFormat::mxfp4) return false;
    if (is_up && (layout != GateUpLayout::nongated || shape.act != MoeAct::squared_relu_tanh)) {
        return false;
    }
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? shape.inter : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % k_tn) != 0) return false;
    return fast_smem_fits(policy, WgemmMxfp4W4A8Cfg<64>::k_smem_bytes);
}

void quantize_mxfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 32) == 0, "moe::quantize_mxfp4: invalid shape");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_codes != nullptr && out_scales != nullptr,
                 "moe::quantize_mxfp4: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(out_codes) & 15u) == 0u,
                 "moe::quantize_mxfp4: misaligned buffer");
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols >> 5);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    quantize_mxfp4_bf16_kernel<<<grid, 256, 0, stream>>>(x_bf16, rows, cols, out_codes, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void wgemm_gate_up_mxfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         int tokens, const RouteWork& work, uint16_t* act_bf16,
                         const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_mxfp4<WgemmMode::up>(expert.w13, expert.w13_format, expert.gate_up,
                                   expert.w13_layout, x_codes, x_scales, tokens, work, act_bf16,
                                   policy, stream, "moe::wgemm_gate_up_mxfp4: invalid arguments");
}

void wgemm_down_mxfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      int tokens, const RouteWork& work, uint16_t* down_bf16,
                      const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_mxfp4<WgemmMode::down>(expert.w2, expert.w2_format, GateUpLayout::interleaved,
                                     expert.w2_layout, act_codes, act_scales, tokens, work,
                                     down_bf16, policy, stream,
                                     "moe::wgemm_down_mxfp4: invalid arguments");
}

void wgemm_gate_up_mxfp4_w4a8_quant(const Expert& expert, const uint8_t* x_codes,
                                    const uint8_t* x_scales, int tokens, const RouteWork& work,
                                    uint8_t* act_mx_codes, uint8_t* act_mx_scales,
                                    const LaunchPolicy& policy, cudaStream_t stream) {
    const char* tag = "moe::wgemm_gate_up_mxfp4_w4a8_quant: invalid arguments";
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(expert.w13_layout == ExpertLayout::row_major, tag);
    SEPPIA_CHECK(wgemm_mxfp4_w4a8_supported(expert.w13_format, expert.gate_up, true, policy,
                                            work.shape),
                 tag);
    SEPPIA_CHECK(expert.w13 != nullptr && x_codes != nullptr && x_scales != nullptr &&
                     act_mx_codes != nullptr && act_mx_scales != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr && work.pair_token != nullptr,
                 tag);
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(x_codes) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(x_scales) & 3u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(act_mx_codes) & 15u) == 0u,
                 tag);
    int tr = 0;
    const int grid = plan_wgemm_grid<WgemmMode::up, false>(tokens, work, tr, tag, expert.gate_up);
    const WgemmMxArgs g{static_cast<const uint8_t*>(expert.w13), nullptr, x_codes, x_scales, work,
                        nullptr, act_mx_codes, act_mx_scales, work.shape.hidden, work.shape.inter,
                        work.shape.hidden};
    dispatch_bool(tr == 32, [&](auto tr32_c) {
        constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 64;
        launch_dyn_smem(wgemm_mxfp4_w4a8_120a_kernel<WgemmMode::up, k_tm, true>, grid,
                        WgemmMxfp4W4A8Cfg<k_tm>::k_smem_bytes, stream, g);
    });
}

void wgemm_down_mxfp4_w4a8(const Expert& expert, const uint8_t* act_codes,
                           const uint8_t* act_scales, int tokens, const RouteWork& work,
                           uint16_t* down_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    const char* tag = "moe::wgemm_down_mxfp4_w4a8: invalid arguments";
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(expert.w2_layout == ExpertLayout::row_major, tag);
    SEPPIA_CHECK(wgemm_mxfp4_w4a8_supported(expert.w2_format, GateUpLayout::nongated, false, policy,
                                            work.shape),
                 tag);
    SEPPIA_CHECK(expert.w2 != nullptr && act_codes != nullptr && act_scales != nullptr &&
                     down_bf16 != nullptr && work.tiles_n != nullptr && work.tiles != nullptr &&
                     work.pair_dst != nullptr,
                 tag);
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(act_codes) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(act_scales) & 3u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(down_bf16) & 15u) == 0u,
                 tag);
    int tr = 0;
    const int grid =
        plan_wgemm_grid<WgemmMode::down, false>(tokens, work, tr, tag, GateUpLayout::interleaved);
    const WgemmMxArgs g{static_cast<const uint8_t*>(expert.w2), nullptr, act_codes, act_scales, work,
                        down_bf16, nullptr, nullptr, work.shape.hidden, work.shape.inter,
                        work.shape.inter};
    dispatch_bool(tr == 32, [&](auto tr32_c) {
        constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 64;
        launch_dyn_smem(wgemm_mxfp4_w4a8_120a_kernel<WgemmMode::down, k_tm, false>, grid,
                        WgemmMxfp4W4A8Cfg<k_tm>::k_smem_bytes, stream, g);
    });
}

}  // namespace seppia::kernels::moe
