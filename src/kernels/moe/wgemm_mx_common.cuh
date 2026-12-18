#pragma once

#include "kernels/common/arch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/wgemm_common.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::detail {

struct WgemmMxArgs {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const uint8_t* a_codes = nullptr;
    const uint8_t* a_scales = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
    uint8_t* out_mx_codes = nullptr;
    uint8_t* out_mx_scales = nullptr;
    int hidden = 0;
    int inter = 0;
    int k = 0;
};

__device__ __forceinline__ uint32_t swizzle_128(int row, int chunk) {
    return static_cast<uint32_t>(row * 128 + ((chunk ^ (row & 7)) << 4));
}

__device__ __forceinline__ void cp_async4_z_u32(uint32_t smem_dst, const void* gmem_src,
                                                int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void amax_to_ue8m0(float amax, float inv_max_code, uint8_t& ue8m0,
                                              float& inv) {
    if (isfinite(amax) && amax > 0.0f) {
        const float req = amax * inv_max_code;
        const uint32_t u = __float_as_uint(req);
        int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = static_cast<uint8_t>(e + 127);
        inv = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
    } else {
        ue8m0 = 0x7Fu;
        inv = 0.0f;
    }
}

template <WgemmMode k_mode, int k_tm, int k_mt, bool k_softcap, bool k_nongated = false>
__device__ __forceinline__ void store_wgemm_mx_epilogue(unsigned char* smem,
                                                        const float (&acc)[k_mt][4][4], int n,
                                                        int pb, int n0, int tid, int warp_m,
                                                        int warp_n, int lane,
                                                        const WgemmMxArgs& g) {
    constexpr bool k_is_up = (k_mode == WgemmMode::up);
    constexpr int k_epi_stride = (k_is_up && !k_nongated) ? 72 : 136;
    constexpr int k_warp_m = k_tm / 2;
    auto* epi = reinterpret_cast<uint16_t*>(smem);
    const int g_id = lane >> 2;
    const int c = lane & 3;
    const int m_base = warp_m * k_warp_m;
    const int n_base = warp_n * 32;

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = m_base + mt * 16 + g_id + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cl = n_base + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half];
                const float c1 = acc[mt][nt][2 * half + 1];
                if constexpr (k_is_up && k_nongated) {
                    *reinterpret_cast<uint32_t*>(epi + row * k_epi_stride + cl) = pack_bf16x2(
                        squared_relu_tanh_act(c0, g.w.shape.act_clamp),
                        squared_relu_tanh_act(c1, g.w.shape.act_clamp));
                } else if constexpr (k_is_up) {
                    epi[row * k_epi_stride + (cl >> 1)] =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1, g.w.shape.swiglu_limit));
                } else {
                    *reinterpret_cast<uint32_t*>(epi + row * k_epi_stride + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
    flush_wgemm_smem_epilogue<k_mode, k_nongated>(epi, k_epi_stride, n, pb, n0, tid, g.hidden,
                                                  g.inter, g.w, g.out);
}

}  // namespace seppia::kernels::moe::detail
