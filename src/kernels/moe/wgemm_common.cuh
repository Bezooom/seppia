#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/arch.cuh"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/moe/common.cuh"
#include "kernels/moe/decode_formats.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define SEPPIA_INLINE_LAMBDA __attribute__((always_inline))
#else
#define SEPPIA_INLINE_LAMBDA
#endif

namespace seppia::kernels::moe::detail {

enum class WgemmMode { up, down };

inline constexpr int k_tn = 128;
inline constexpr int k_nt = 256;

__device__ __forceinline__ uint32_t ring_step(uint32_t off, uint32_t size, uint32_t count) {
    return off + size == size * count ? 0u : off + size;
}

// XOR with ((row >> 1) & 3) spreads 8 consecutive 64B rows across all 32 SMEM banks for ldmatrix_x4.
__device__ __forceinline__ uint32_t swizzle_a64(int row, int chunk) {
    return static_cast<uint32_t>(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4));
}

__device__ __forceinline__ void cp_async16_256b(uint32_t smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                 :: "r"(smem_dst), "l"(gmem_src)
                 : "memory");
#else
    cp_async16(smem_dst, gmem_src);
#endif
}

__device__ __forceinline__ void cp_async8_z(uint32_t smem_dst, const void* gmem_src,
                                            int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

#if SEPPIA_HAS_SM120_FAMILY
// PTX 8.7 scale_vec::4X: bidA=0, tidA in {0,1} (lanes c=2*tidA+{0,1} hold rows g, g+8); bidB=0, tidB in {0..3} (lane c=tidB holds row g).
template <int kBidA, int kTidA, int kBidB, int kTidB>
__device__ __forceinline__ void mma_m16n8k64_nvfp4(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1, uint32_t sfa,
                                                   uint32_t sfb) {
    static_assert(kBidA == 0 && (kTidA == 0 || kTidA == 1));
    static_assert(kBidB == 0 && kTidB >= 0 && kTidB <= 3);
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "n"(kBidA), "n"(kTidA), "r"(sfb), "n"(kBidB), "n"(kTidB));
}

using nvfp4::f32x8_to_e2m1x8;
#endif

template <WgemmMode k_mode, bool k_nongated = false>
__device__ __forceinline__ void flush_wgemm_smem_epilogue(const uint16_t* epi, int epi_stride,
                                                          int n, int pb, int n0, int tid,
                                                          int hidden, int inter, const RouteWork& w,
                                                          uint16_t* out) {
    __syncthreads();
    if constexpr (k_mode == WgemmMode::up && !k_nongated) {
        (void)hidden;
        (void)w;
        const int c8 = (tid & 7) * 8;
        for (int r = tid >> 3; r < n; r += 32) {
            const uint4 v = *reinterpret_cast<const uint4*>(epi + r * epi_stride + c8);
            *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(pb + r) * inter + (n0 >> 1) +
                                      c8) = v;
        }
    } else if constexpr (k_mode == WgemmMode::up && k_nongated) {
        (void)hidden;
        (void)w;
        const int c8 = (tid & 15) * 8;
        for (int r = tid >> 4; r < n; r += 16) {
            const uint4 v = *reinterpret_cast<const uint4*>(epi + r * epi_stride + c8);
            *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(pb + r) * inter + n0 + c8) = v;
        }
    } else {
        (void)inter;
        const int c8 = (tid & 15) * 8;
        for (int r = tid >> 4; r < n; r += 16) {
            const int dst = w.pair_dst[pb + r];
            const uint4 v = *reinterpret_cast<const uint4*>(epi + r * epi_stride + c8);
            *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(dst) * hidden + n0 + c8) = v;
        }
    }
}

inline bool fast_smem_fits(const LaunchPolicy& policy, int smem_bytes) noexcept {
    const int limit_bytes =
        policy.smem_block_optin_bytes > 0 ? policy.smem_block_optin_bytes : 101376;
    return smem_bytes <= limit_bytes;
}

template <WgemmMode k_mode, bool k_allow_n_tail = false>
inline int plan_wgemm_grid(int tokens, const RouteWork& work, int& tr, const char* tag,
                           GateUpLayout layout = GateUpLayout::interleaved) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const Shape& s = work.shape;
    SEPPIA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, tag);
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int ne = k_is_up ? w13_rows(layout, s.inter) : s.hidden;
    if constexpr (!k_allow_n_tail) {
        SEPPIA_CHECK((ne % k_tn) == 0, tag);
        return (ne / k_tn) * row_tiles;
    } else {
        SEPPIA_CHECK((ne % 2) == 0, tag);
        return math::ceil_div(ne, k_tn) * row_tiles;
    }
}

template <class Kernel, class Args>
inline void launch_dyn_smem(Kernel* kernel, int grid, int smem_bytes, cudaStream_t stream,
                            const Args& g) {
    set_dynamic_smem_once(kernel, static_cast<std::size_t>(smem_bytes));
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(grid));
    cfg.blockDim = dim3(k_nt);
    cfg.dynamicSmemBytes = static_cast<std::size_t>(smem_bytes);
    cfg.stream = stream;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, g));
}

template <WgemmMode k_mode, class Fn>
inline void dispatch_wgemm_shape(const Shape& shape, Fn&& fn) {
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

inline constexpr int k_fmt_nvfp4 = k_fast_nvfp4;
inline constexpr int k_fmt_mxfp8 = k_fast_mxfp8;
inline constexpr int k_fmt_fp8_block = k_fast_fp8_block;
inline constexpr int k_bk = 64;
inline constexpr int k_kch = k_bk / 8;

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
                        f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1, w.shape.swiglu_limit));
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

template <WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap, bool k_has_a_scales,
          bool k_nongated = false>
__device__ __forceinline__ void store_wgemm_smem_epilogue(
    unsigned char* smem, const float (&acc)[k_tm / 16][2][4], int mact, int n, int pb, int n0,
    int tid, int warp, int lane, int c, int hidden, int inter, const float* a_scales,
    const RouteWork& w, uint16_t* out) {
    static_assert(!(k_split && k_nongated));
    static_assert(!k_nongated || k_mode == WgemmMode::up);
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    constexpr int k_epi_stride = (k_is_up && !k_nongated) ? 72 : 136;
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
                const uint32_t packed =
                    pack_bf16x2(swiglu_act<k_softcap>(g0, u0, w.shape.swiglu_limit),
                                swiglu_act<k_softcap>(g1, u1, w.shape.swiglu_limit));
                *reinterpret_cast<uint32_t*>(epi + row * k_epi_stride + warp * 8 + c * 2) = packed;
            } else if constexpr (k_is_up && k_nongated) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    const float c0 = maybe_scale<k_has_a_scales>(acc[mt][nt][2 * half], xs);
                    const float c1 = maybe_scale<k_has_a_scales>(acc[mt][nt][2 * half + 1], xs);
                    *reinterpret_cast<uint32_t*>(epi + row * k_epi_stride + cl) =
                        pack_bf16x2(squared_relu_tanh_act(c0, w.shape.act_clamp),
                                    squared_relu_tanh_act(c1, w.shape.act_clamp));
                }
            } else if constexpr (k_is_up) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const float g0 = maybe_scale<k_has_a_scales>(acc[mt][nt][2 * half], xs);
                    const float u0 = maybe_scale<k_has_a_scales>(acc[mt][nt][2 * half + 1], xs);
                    epi[row * k_epi_stride + warp * 8 + nt * 4 + c] =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(g0, u0, w.shape.swiglu_limit));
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
    flush_wgemm_smem_epilogue<k_mode, k_nongated>(epi, k_epi_stride, n, pb, n0, tid, hidden, inter,
                                                  w, out);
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

template <WgemmMode k_mode>
inline int validate_wgemm_8bit_grid(const void* codes, const void* scales, const void* a_8bit,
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

void launch_quantize_8bit(bool is_fp8, const uint16_t* x_bf16, int rows, int cols,
                          uint8_t* out_8bit, float* out_scales, cudaStream_t stream,
                          const char* shape_tag, const char* null_tag);

}  // namespace seppia::kernels::moe::detail
