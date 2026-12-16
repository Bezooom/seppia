#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "wgemm_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/moe/wgemm_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

struct WgemmNvfp4Args {
    const uint8_t* codes = nullptr;
    const uint8_t* scales = nullptr;
    const float* factors = nullptr;
    const uint8_t* a_codes = nullptr;
    const uint8_t* a_scales = nullptr;
    const float* a_factors = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
    int hidden = 0;
    int inter = 0;
    int k = 0;
};

template <int k_tm>
struct WgemmNvfp4Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_stages = k_tm <= 32 ? 3 : 4;
    static constexpr int k_min_blocks = 2;
    static constexpr int k_warp_m = k_tm / 2;
    static constexpr int k_mt = k_warp_m / 16;
    static constexpr int k_a_bytes = k_tm * (k_bk / 2);
    static constexpr int k_w_bytes = k_tn * (k_bk / 2);
    static constexpr int k_w_sc_bytes = k_tn * (k_bk / 16);
    static constexpr int k_a_sc_bytes = k_tm * (k_bk / 16);
    static constexpr int k_off_w = k_a_bytes;
    static constexpr int k_off_w_sc = k_off_w + k_w_bytes;
    static constexpr int k_off_a_sc = k_off_w_sc + k_w_sc_bytes;
    static constexpr int k_stage_bytes = k_off_a_sc + k_a_sc_bytes;
    static constexpr int k_smem_bytes = k_stages * k_stage_bytes;
    static_assert(k_tm == 32 || k_tm == 128);
    static_assert((k_stage_bytes % 256) == 0);
    static_assert(k_smem_bytes <= 81920);
    static_assert(k_tm * 136 * static_cast<int>(sizeof(uint16_t)) <= k_smem_bytes);
};

template <WgemmMode k_mode, int k_tm, bool k_softcap>
__device__ __forceinline__ void store_wgemm_2x4_smem_epilogue(
    unsigned char* smem, const float (&acc)[WgemmNvfp4Cfg<k_tm>::k_mt][4][4], int n, int pb, int n0,
    int tid, int warp_m, int warp_n, int lane, float w_factor, const WgemmNvfp4Args& g) {
    using C = WgemmNvfp4Cfg<k_tm>;
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    constexpr int k_epi_stride = k_is_up ? 72 : 136;
    auto* epi = reinterpret_cast<uint16_t*>(smem);
    const int g_id = lane >> 2;
    const int c = lane & 3;
    const int m_base = warp_m * C::k_warp_m;
    const int n_base = warp_n * 32;

#pragma unroll
    for (int mt = 0; mt < C::k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = m_base + mt * 16 + g_id + half * 8;
            if (row >= n) continue;
            const float a_factor =
                k_is_up ? __ldg(g.a_factors + g.w.pair_token[pb + row])
                        : __ldg(g.a_factors + (pb + row));
            const float row_scale = a_factor * w_factor;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cl = n_base + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * row_scale;
                const float c1 = acc[mt][nt][2 * half + 1] * row_scale;
                if constexpr (k_is_up) {
                    epi[row * k_epi_stride + (cl >> 1)] =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1, g.w.shape.swiglu_limit));
                } else {
                    *reinterpret_cast<uint32_t*>(epi + row * k_epi_stride + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
    flush_wgemm_smem_epilogue<k_mode>(epi, k_epi_stride, n, pb, n0, tid, g.hidden, g.inter, g.w,
                                      g.out);
}

template <int k_tid_a>
__device__ __forceinline__ void mma_nvfp4_row_x4(float (&row_acc)[4][4], const uint32_t (&a)[4],
                                                 const uint32_t (&b0)[4], const uint32_t (&b1)[4],
                                                 uint32_t sfa, uint32_t sfb) {
#if SEPPIA_HAS_SM120_FAMILY
    mma_m16n8k64_nvfp4<0, k_tid_a, 0, 0>(row_acc[0], a, b0[0], b0[1], sfa, sfb);
    mma_m16n8k64_nvfp4<0, k_tid_a, 0, 1>(row_acc[1], a, b0[2], b0[3], sfa, sfb);
    mma_m16n8k64_nvfp4<0, k_tid_a, 0, 2>(row_acc[2], a, b1[0], b1[1], sfa, sfb);
    mma_m16n8k64_nvfp4<0, k_tid_a, 0, 3>(row_acc[3], a, b1[2], b1[3], sfa, sfb);
#else
    (void)row_acc;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
#endif
}

template <WgemmMode k_mode, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmNvfp4Cfg<k_tm>::k_min_blocks)
wgemm_nvfp4_120a_kernel(const WgemmNvfp4Args g) {
    using C = WgemmNvfp4Cfg<k_tm>;
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    const int k_cols = g.k;
    const int n_ks = k_cols / C::k_bk;
    const int ne = k_is_up ? (2 * g.inter) : g.hidden;
    const int ntiles_n = ne / k_tn;
    const int code_row_bytes = k_cols >> 1;
    const int scale_row_bytes = k_cols >> 4;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    if (n <= 0) return;
    const int n0 = (blk % ntiles_n) * k_tn;

    extern __shared__ __align__(128) unsigned char smem[];
    const uint32_t smem_base = smem_addr(smem);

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
    const uint32_t wdst0 = adst0;

    const uint8_t* code_tile =
        g.codes + (static_cast<int64_t>(e) * ne + n0) * code_row_bytes;
    const uint8_t* scale_tile =
        g.scales + (static_cast<int64_t>(e) * ne + n0) * scale_row_bytes;
    const uint32_t second_half_bytes = static_cast<uint32_t>(64 * code_row_bytes);
    const uint8_t* wsrc =
        code_tile + static_cast<int64_t>(r_ld) * code_row_bytes + ch_ld * 16;

    constexpr int k_a_iters = k_tm <= 64 ? 1 : (k_tm / 64);
    const uint8_t* asrc[k_a_iters];
    uint32_t asz_mask = 0u;
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int r = r_ld + 64 * i;
        if (r < k_tm) {
            const int rr = r < n ? r : 0;
            const uint8_t* arow =
                k_is_up ? (g.a_codes +
                           static_cast<std::size_t>(g.w.pair_token[pb + rr]) * code_row_bytes)
                        : (g.a_codes + static_cast<std::size_t>(pb + rr) * code_row_bytes);
            asrc[i] = arow + ch_ld * 16;
            if (r < n) asz_mask |= (1u << i);
        } else {
            asrc[i] = nullptr;
        }
    }

    const uint8_t* ssrc = nullptr;
    int a_ssz = 0;
    if (tid < k_tn) {
        ssrc = scale_tile + static_cast<int64_t>(tid) * scale_row_bytes;
    } else if (tid < k_tn + k_tm) {
        const int r = tid - k_tn;
        const int rr = r < n ? r : 0;
        ssrc = k_is_up ? (g.a_scales +
                          static_cast<std::size_t>(g.w.pair_token[pb + rr]) * scale_row_bytes)
                       : (g.a_scales + static_cast<std::size_t>(pb + rr) * scale_row_bytes);
        a_ssz = r < n ? 8 : 0;
    }

    auto load_stage = [&](uint32_t stage_off) SEPPIA_INLINE_LAMBDA {
        const uint32_t base = smem_base + stage_off;
        cp_async16_256b(base + C::k_off_w + wdst0, wsrc);
        cp_async16_256b(base + C::k_off_w + wdst0 + 4096u, wsrc + second_half_bytes);
        wsrc += 64;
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
        if (tid < k_tn) {
            cp_async8_z(base + C::k_off_w_sc + static_cast<uint32_t>(tid * 8), ssrc, 8);
            ssrc += 8;
        } else if (tid < k_tn + k_tm) {
            cp_async8_z(base + C::k_off_a_sc + static_cast<uint32_t>((tid - k_tn) * 8), ssrc,
                        a_ssz);
            ssrc += 8;
        }
    };

#pragma unroll
    for (int s = 0; s < C::k_stages - 1; ++s) {
        if (s < n_ks) {
            load_stage(static_cast<uint32_t>(s * C::k_stage_bytes));
        }
        cp_async_commit();
    }

    const uint32_t a_off0 = swizzle_a64(warp_m * C::k_warp_m + (lane & 15), lane >> 4);
    const int mat = lane >> 3;
    const int w_row_ld = warp_n * 32 + (mat >> 1) * 8 + (lane & 7);
    const uint32_t w_off0 = swizzle_a64(w_row_ld, mat & 1);
    const uint32_t w_sc_off = static_cast<uint32_t>((warp_n * 32 + c * 8 + g_id) * 8);
    const uint32_t a_sc_off0 =
        k_tm == 32
            ? static_cast<uint32_t>((warp_m * 16 + (c & 1) * 8 + g_id) * 8)
            : static_cast<uint32_t>((warp_m * 64 + (c >> 1) * 16 + (c & 1) * 8 + g_id) * 8);

    float acc[C::k_mt][4][4];
#pragma unroll
    for (int mt = 0; mt < C::k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    const bool warp_active = (warp_m * C::k_warp_m) < n;
    uint32_t rd_off = 0u;
    uint32_t wr_off = static_cast<uint32_t>((C::k_stages - 1) * C::k_stage_bytes);

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        cp_async_wait<C::k_stages - 2>();
        __syncthreads();
        if (ks + (C::k_stages - 1) < n_ks) {
            load_stage(wr_off);
            wr_off = ring_step(wr_off, static_cast<uint32_t>(C::k_stage_bytes), C::k_stages);
        }
        cp_async_commit();

        if (warp_active) {
            const uint32_t rd_base = smem_base + rd_off;
            const unsigned char* rd_ptr = smem + rd_off;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const uint32_t k_xor = static_cast<uint32_t>(kk << 5);
                const uint32_t w_k = rd_base + C::k_off_w + (w_off0 ^ k_xor);
                const uint32_t a_k = rd_base + (a_off0 ^ k_xor);
                const uint32_t sfb_k =
                    *reinterpret_cast<const uint32_t*>(rd_ptr + C::k_off_w_sc + w_sc_off + kk * 4);
                const uint32_t sfa0_k =
                    *reinterpret_cast<const uint32_t*>(rd_ptr + C::k_off_a_sc + a_sc_off0 + kk * 4);

                uint32_t b0[4];
                uint32_t b1[4];
                ldmatrix_x4(b0, w_k);
                ldmatrix_x4(b1, w_k + 1024u);

                uint32_t a0[4];
                ldmatrix_x4(a0, a_k);
                if constexpr (C::k_mt == 1) {
                    mma_nvfp4_row_x4<0>(acc[0], a0, b0, b1, sfa0_k, sfb_k);
                } else {
                    static_assert(C::k_mt == 4);
                    const uint32_t sfa1_k = *reinterpret_cast<const uint32_t*>(
                        rd_ptr + C::k_off_a_sc + a_sc_off0 + 256u + kk * 4);
                    uint32_t a1[4];
                    ldmatrix_x4(a1, a_k + 1024u);
                    mma_nvfp4_row_x4<0>(acc[0], a0, b0, b1, sfa0_k, sfb_k);
                    ldmatrix_x4(a0, a_k + 2048u);
                    mma_nvfp4_row_x4<1>(acc[1], a1, b0, b1, sfa0_k, sfb_k);
                    ldmatrix_x4(a1, a_k + 3072u);
                    mma_nvfp4_row_x4<0>(acc[2], a0, b0, b1, sfa1_k, sfb_k);
                    mma_nvfp4_row_x4<1>(acc[3], a1, b0, b1, sfa1_k, sfb_k);
                    // Scheduling barrier keeps ptxas from overlapping kk iterations past 128 regs.
                    asm volatile("" : "+f"(acc[0][0][0]), "+f"(acc[1][0][0]), "+f"(acc[2][0][0]),
                                      "+f"(acc[3][0][0]));
                }
            }
        }
        rd_off = ring_step(rd_off, static_cast<uint32_t>(C::k_stage_bytes), C::k_stages);
    }

    cp_async_wait<0>();
    __syncthreads();

    const int ep_blk = static_cast<int>(blockIdx.x);
    const int ep_ntiles_n = (k_is_up ? (2 * g.inter) : g.hidden) / k_tn;
    const TileDesc ep_tile = g.w.tiles[ep_blk / ep_ntiles_n];
    const int ep_n0 = (ep_blk % ep_ntiles_n) * k_tn;
    const float w_factor = __ldg(g.factors + ep_tile.expert);
    store_wgemm_2x4_smem_epilogue<k_mode, k_tm, k_softcap>(smem, acc, ep_tile.pairs,
                                                           ep_tile.pair_begin, ep_n0, tid, warp_m,
                                                           warp_n, lane, w_factor, g);
}

template <WgemmMode k_mode, bool k_softcap>
void launch_wgemm_nvfp4_tile(int tr, int grid, cudaStream_t stream, const WgemmNvfp4Args& g) {
    if (tr == 32) {
        launch_dyn_smem(wgemm_nvfp4_120a_kernel<k_mode, 32, k_softcap>, grid,
                        WgemmNvfp4Cfg<32>::k_smem_bytes, stream, g);
    } else {
        launch_dyn_smem(wgemm_nvfp4_120a_kernel<k_mode, 128, k_softcap>, grid,
                        WgemmNvfp4Cfg<128>::k_smem_bytes, stream, g);
    }
}

template <WgemmMode k_mode>
void run_wgemm_nvfp4(const void* codes, const void* scales, const float* factors,
                     ExpertFormat fmt, GateUpLayout layout, ExpertLayout exp_layout,
                     const uint8_t* a_codes, const uint8_t* a_scales, const float* a_factors,
                     int tokens, const RouteWork& work, uint16_t* out_bf16,
                     const LaunchPolicy& policy, cudaStream_t stream, const char* tag) {
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(exp_layout == ExpertLayout::row_major, tag);
    SEPPIA_CHECK(wgemm_nvfp4_supported(fmt, layout, k_is_up, policy, work.shape), tag);
    SEPPIA_CHECK(codes != nullptr && scales != nullptr && factors != nullptr &&
                     a_codes != nullptr && a_scales != nullptr && a_factors != nullptr &&
                     out_bf16 != nullptr && work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(codes) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(a_codes) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(scales) & 7u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(a_scales) & 7u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(out_bf16) & 15u) == 0u,
                 tag);

    int tr = 0;
    const int grid = plan_wgemm_grid<k_mode, false>(tokens, work, tr, tag);
    const int k_val = k_is_up ? work.shape.hidden : work.shape.inter;
    const WgemmNvfp4Args g{static_cast<const uint8_t*>(codes),
                           static_cast<const uint8_t*>(scales),
                           factors,
                           a_codes,
                           a_scales,
                           a_factors,
                           work,
                           out_bf16,
                           work.shape.hidden,
                           work.shape.inter,
                           k_val};

    if constexpr (k_is_up) {
        if (work.shape.softcap_act) {
            launch_wgemm_nvfp4_tile<k_mode, true>(tr, grid, stream, g);
        } else {
            launch_wgemm_nvfp4_tile<k_mode, false>(tr, grid, stream, g);
        }
    } else {
        launch_wgemm_nvfp4_tile<k_mode, false>(tr, grid, stream, g);
    }
}

}  // namespace

bool wgemm_nvfp4_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                           const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (!policy.block_scaled_mma) return false;
    if (format != ExpertFormat::nvfp4) return false;
    if (is_up && layout != GateUpLayout::interleaved) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % k_tn) != 0) return false;
    return fast_smem_fits(policy, WgemmNvfp4Cfg<128>::k_smem_bytes);
}

void quantize_nvfp4(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                    uint8_t* out_scales, float* out_factors, cudaStream_t stream) {
    nvfp4::launch_quantize_bf16(x_bf16, rows, cols, out_codes, out_scales, out_factors, stream,
                                "moe::quantize_nvfp4: invalid arguments");
}

void wgemm_gate_up_nvfp4(const Expert& expert, const uint8_t* x_codes, const uint8_t* x_scales,
                         const float* x_factors, int tokens, const RouteWork& work,
                         uint16_t* act_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_nvfp4<WgemmMode::up>(expert.w13, expert.w13_scale, expert.w13_factor,
                                   expert.w13_format, expert.gate_up, expert.w13_layout, x_codes,
                                   x_scales, x_factors, tokens, work, act_bf16, policy, stream,
                                   "moe::wgemm_gate_up_nvfp4: invalid arguments");
}

void wgemm_down_nvfp4(const Expert& expert, const uint8_t* act_codes, const uint8_t* act_scales,
                      const float* act_factors, int tokens, const RouteWork& work,
                      uint16_t* down_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_nvfp4<WgemmMode::down>(expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
                                     GateUpLayout::interleaved, expert.w2_layout, act_codes,
                                     act_scales, act_factors, tokens, work, down_bf16, policy,
                                     stream, "moe::wgemm_down_nvfp4: invalid arguments");
}

}  // namespace seppia::kernels::moe
