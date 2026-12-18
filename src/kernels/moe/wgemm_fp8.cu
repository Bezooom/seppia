#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/moe/wgemm_common.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

constexpr uint32_t k_nvfp4_fp8_lut_lo = 0x6C686000u;
constexpr uint32_t k_nvfp4_fp8_lut_hi = 0x7C787470u;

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

}  // namespace

bool wgemm_fp8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                         const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (!policy.has_fp8) return false;
    if (is_up && shape.act != MoeAct::swiglu) return false;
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
    detail::launch_quantize_8bit(true, x_bf16, rows, cols, out_fp8, out_scales, stream,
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

}  // namespace seppia::kernels::moe
