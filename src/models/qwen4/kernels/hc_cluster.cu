#include "models/qwen4/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/dense/fp8_a16.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

namespace fp8 = seppia::kernels::dense::fp8_a16;
namespace l2 = seppia::kernels::l2;

constexpr int k_fuse_hidden = k_hidden;
constexpr int k_fuse_streams = k_hc_count;
constexpr int k_fuse_width = k_fuse_hidden * k_fuse_streams;
constexpr int k_fuse_down_rows = k_hc_lowrank;
constexpr int k_fuse_values = 8;
constexpr int k_fuse_slice = 32 * k_fuse_values;
constexpr int k_fuse_warps = k_fuse_hidden / k_fuse_slice;
constexpr int k_fuse_threads = k_fuse_warps * 32;
static_assert(k_fuse_hidden == 2048 && k_fuse_streams == 4 && k_fuse_down_rows == 256);
static_assert(k_fuse_warps == 8 && k_fuse_threads == 256);

enum class InjectMode : uint8_t {
    none = 0,
    merged_fp8 = 1,
    separate_bf16 = 2,
    separate_fp8 = 3,
};

struct HcMix {
    using Epilogue = fp8::GatedMix;
    static Epilogue make(const __nv_bfloat16* xn, __nv_bfloat16* out, int group_dim,
                         uint16_t* taps, int num_taps, int tap_slot) {
        const bool want_tap = (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps);
        return Epilogue{
            .dst = reinterpret_cast<uint16_t*>(out),
            .xn = xn,
            .tap_out = want_tap ? taps : nullptr,
            .tap_row_elems = want_tap ? (static_cast<std::size_t>(num_taps) * group_dim) : 0u,
            .tap_col_offset = want_tap ? (static_cast<std::size_t>(tap_slot) * group_dim) : 0u,
            .group_dim = group_dim,
        };
    }
};

template <bool HasAdd, bool HasBias, bool DstIsF32>
struct HcWrite {
    using Epilogue = fp8::ScaledResidualAdd<HasAdd, HasBias, DstIsF32, k_hc_count>;
    static Epilogue make(const HcWriteSpec& spec, int rows) {
        return Epilogue{
            .dst = spec.hc_state,
            .stream_weights = spec.inject_w,
            .rows = rows,
            .stream_count = k_hc_count,
            .add_bf16 = spec.shared_out,
            .add_gate_logit = spec.shared_gate_logit,
            .add_gate_is_f32 = spec.shared_gate_is_f32,
            .bias_vec = spec.cvec_dir,
        };
    }
};

__device__ __forceinline__ void decode_e4m3x8(uint2 q, float (&w)[8]) {
    const float2 a = fp8::e4m3x2_word_to_f32x2(q.x, false);
    const float2 b = fp8::e4m3x2_word_to_f32x2(q.x, true);
    const float2 c = fp8::e4m3x2_word_to_f32x2(q.y, false);
    const float2 d = fp8::e4m3x2_word_to_f32x2(q.y, true);
    w[0] = a.x;
    w[1] = a.y;
    w[2] = b.x;
    w[3] = b.y;
    w[4] = c.x;
    w[5] = c.y;
    w[6] = d.x;
    w[7] = d.y;
}

__device__ __forceinline__ float dot8_bf16_u4(const float (&w)[8], const uint4& xb) {
    float a = 0.0f;
    a = fmaf(w[0], seppia::kernels::bf16_lo_to_f32(xb.x), a);
    a = fmaf(w[1], seppia::kernels::bf16_hi_to_f32(xb.x), a);
    a = fmaf(w[2], seppia::kernels::bf16_lo_to_f32(xb.y), a);
    a = fmaf(w[3], seppia::kernels::bf16_hi_to_f32(xb.y), a);
    a = fmaf(w[4], seppia::kernels::bf16_lo_to_f32(xb.z), a);
    a = fmaf(w[5], seppia::kernels::bf16_hi_to_f32(xb.z), a);
    a = fmaf(w[6], seppia::kernels::bf16_lo_to_f32(xb.w), a);
    a = fmaf(w[7], seppia::kernels::bf16_hi_to_f32(xb.w), a);
    return a;
}

__device__ __forceinline__ float lane_ss_bf16_u4(const uint4& xv) {
    const float f0 = seppia::kernels::bf16_lo_to_f32(xv.x);
    const float f1 = seppia::kernels::bf16_hi_to_f32(xv.x);
    const float f2 = seppia::kernels::bf16_lo_to_f32(xv.y);
    const float f3 = seppia::kernels::bf16_hi_to_f32(xv.y);
    const float f4 = seppia::kernels::bf16_lo_to_f32(xv.z);
    const float f5 = seppia::kernels::bf16_hi_to_f32(xv.z);
    const float f6 = seppia::kernels::bf16_lo_to_f32(xv.w);
    const float f7 = seppia::kernels::bf16_hi_to_f32(xv.w);
    return fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, f7 * f7)))))));
}

__device__ __forceinline__ uint4 norm_pack_bf16_u4(const uint4& xv, float rs, const float (&h)[8]) {
    using seppia::kernels::bf16_hi_to_f32;
    using seppia::kernels::bf16_lo_to_f32;
    using seppia::kernels::pack_bf16x2;
    return make_uint4(pack_bf16x2(bf16_lo_to_f32(xv.x) * rs * h[0], bf16_hi_to_f32(xv.x) * rs * h[1]),
                      pack_bf16x2(bf16_lo_to_f32(xv.y) * rs * h[2], bf16_hi_to_f32(xv.y) * rs * h[3]),
                      pack_bf16x2(bf16_lo_to_f32(xv.z) * rs * h[4], bf16_hi_to_f32(xv.z) * rs * h[5]),
                      pack_bf16x2(bf16_lo_to_f32(xv.w) * rs * h[6], bf16_hi_to_f32(xv.w) * rs * h[7]));
}

template <InjectMode Mode, int Chunk, int FuseRows, l2::Evict Evict>
__global__ void __launch_bounds__(k_fuse_threads)
hc_norm_down_cluster_kernel(const __nv_bfloat16* __restrict__ hc_state, int tokens,
                            const float* __restrict__ hc_norm,
                            const void* __restrict__ inject_data,
                            const float* __restrict__ inject_scales,
                            const uint8_t* __restrict__ down_codes,
                            const float* __restrict__ down_scales, float eps,
                            __nv_bfloat16* __restrict__ xn_out, __nv_bfloat16* __restrict__ lo_out,
                            float* __restrict__ inject_out, uint32_t zero_opaque) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr bool k_has_inject = (Mode != InjectMode::none);
    constexpr int k_rows_all = FuseRows + (k_has_inject ? 1 : 0);
    static_assert(Chunk == 1 || Chunk == 2 || Chunk == 4);
    static_assert(FuseRows * k_hc_norm_down_max_tokens <= k_fuse_threads);

    uint32_t s_u32 = 0;
    asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(s_u32));
    const int s = static_cast<int>(s_u32);
    const int group = static_cast<int>(blockIdx.x) >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = warp * k_fuse_slice + lane * k_fuse_values;
    const int k0 = s * k_fuse_hidden + d0;
    const bool has_inject = k_has_inject && (group < k_fuse_streams);
    auto writes_xn_token = [&](int t) -> bool {
        return k_has_inject ? (group == 4 + (t & 3)) : (group == (t & 3));
    };

    __shared__ float s_ss[k_fuse_warps][k_hc_norm_down_max_tokens];
    __shared__ float s_part[k_fuse_warps][k_rows_all][Chunk];
    __shared__ float s_cta[k_fuse_streams][k_rows_all][k_hc_norm_down_max_tokens];

    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    const uint64_t wpol = l2::policy<Evict>();
    uint2 wq[FuseRows];
#pragma unroll
    for (int j = 0; j < FuseRows; ++j) {
        wq[j] = l2::ld_stream_u2_256b<Evict>(
            down_codes + static_cast<std::size_t>(group * FuseRows + j) * k_fuse_width + k0, wpol);
    }
    const float4 ha = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(hc_norm + k0));
    const float4 hb = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(hc_norm + k0 + 4));
    const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};

    uint4 iw_bf16 = make_uint4(0u, 0u, 0u, 0u);
    uint2 iw_fp8 = make_uint2(0u, 0u);
    if constexpr (Mode == InjectMode::separate_bf16) {
        if (has_inject) {
            const auto* inj_bf = static_cast<const __nv_bfloat16*>(inject_data);
            iw_bf16 = l2::ld_ro_weight_u128(inj_bf + static_cast<std::size_t>(group) * k_fuse_width + k0);
        }
    } else if constexpr (Mode == InjectMode::merged_fp8) {
        if (has_inject) {
            iw_fp8 = l2::ld_stream_u2_256b<Evict>(
                down_codes + static_cast<std::size_t>(k_fuse_down_rows + group) * k_fuse_width + k0,
                wpol);
        }
    } else if constexpr (Mode == InjectMode::separate_fp8) {
        if (has_inject) {
            const auto* inj_fp8 = static_cast<const uint8_t*>(inject_data);
            iw_fp8 = l2::ld_stream_u2_256b<Evict>(
                inj_fp8 + static_cast<std::size_t>(group) * k_fuse_width + k0, wpol);
        }
    }

    const int epi_row = min(tid / tokens, FuseRows - 1);
    const float row_scale = (s == 0) ? l2::ld_ro_weight_f32(down_scales + group * FuseRows + epi_row) : 0.0f;
    float inj_scale = 1.0f;
    if constexpr (Mode == InjectMode::merged_fp8) {
        if (s == 0 && has_inject) inj_scale = l2::ld_ro_weight_f32(down_scales + k_fuse_down_rows + group);
    } else if constexpr (Mode == InjectMode::separate_fp8) {
        if (s == 0 && has_inject) inj_scale = l2::ld_ro_weight_f32(inject_scales + group);
    }

    seppia::kernels::pdl_wait_fenced(zero_opaque);

    const __nv_bfloat16* const xs = fp8::pdl_coherent(hc_state);
    auto load_x_u4 = [&](int t) -> uint4 {
        return *reinterpret_cast<const uint4*>(
            xs + (static_cast<std::size_t>(t) * k_fuse_streams + s) * k_fuse_hidden + d0);
    };

    uint4 xv0[Chunk];
#pragma unroll
    for (int u = 0; u < Chunk; ++u) {
        xv0[u] = (u < tokens) ? load_x_u4(u) : make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (Chunk == 1) {
        const float ss = seppia::kernels::warp_reduce_sum(lane_ss_bf16_u4(xv0[0]));
        if (lane == 0) s_ss[warp][0] = ss;
    } else if constexpr (Chunk == 2) {
        const float s2 = fp8::warp_sum2(lane_ss_bf16_u4(xv0[0]), lane_ss_bf16_u4(xv0[1]), lane);
        if ((lane & 15) == 0 && (lane >> 4) < tokens) s_ss[warp][lane >> 4] = s2;
    } else {
        const float s4 = fp8::warp_sum4(lane_ss_bf16_u4(xv0[0]), lane_ss_bf16_u4(xv0[1]),
                                        lane_ss_bf16_u4(xv0[2]), lane_ss_bf16_u4(xv0[3]), lane);
        if ((lane & 7) == 0 && (lane >> 3) < tokens) s_ss[warp][lane >> 3] = s4;
        for (int t = 4; t < tokens; ++t) {
            const float ss = seppia::kernels::warp_reduce_sum(lane_ss_bf16_u4(load_x_u4(t)));
            if (lane == 0) s_ss[warp][t] = ss;
        }
    }
    __syncthreads();

    for (int t0 = 0; t0 < tokens; t0 += Chunk) {
        const int nt = (Chunk == 1) ? 1 : min(Chunk, tokens - t0);
        uint4 xb[Chunk];
#pragma unroll
        for (int u = 0; u < Chunk; ++u) {
            if (u >= nt) {
                xb[u] = make_uint4(0u, 0u, 0u, 0u);
                continue;
            }
            const int t = t0 + u;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < k_fuse_warps; ++w) sum += s_ss[w][t];
            const float rs = rsqrtf(sum / static_cast<float>(k_fuse_hidden) + eps);
            const uint4 raw_x = (t0 == 0) ? xv0[u] : load_x_u4(t);
            xb[u] = norm_pack_bf16_u4(raw_x, rs, h);
            if (writes_xn_token(t)) {
                *reinterpret_cast<uint4*>(xn_out + static_cast<std::size_t>(t) * k_fuse_width + k0) =
                    xb[u];
            }
        }

#pragma unroll
        for (int j = 0; j < FuseRows; ++j) {
            float wf[8];
            decode_e4m3x8(wq[j], wf);
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = (u < nt) ? dot8_bf16_u4(wf, xb[u]) : 0.0f;
            if constexpr (Chunk == 1) {
                const float r0 = seppia::kernels::warp_reduce_sum(a[0]);
                if (lane == 0) s_part[warp][j][0] = r0;
            } else if constexpr (Chunk == 2) {
                const float r2 = fp8::warp_sum2(a[0], a[1], lane);
                if ((lane & 15) == 0 && (lane >> 4) < nt) s_part[warp][j][lane >> 4] = r2;
            } else {
                const float r4 = fp8::warp_sum4(a[0], a[1], a[2], a[3], lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_part[warp][j][lane >> 3] = r4;
            }
        }

        if constexpr (k_has_inject) {
            if (has_inject) {
                float wf[8];
                if constexpr (Mode == InjectMode::separate_bf16) {
                    seppia::kernels::unpack_bf16x8(iw_bf16, wf);
                } else {
                    decode_e4m3x8(iw_fp8, wf);
                }
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = (u < nt) ? dot8_bf16_u4(wf, xb[u]) : 0.0f;
                if constexpr (Chunk == 1) {
                    const float r0 = seppia::kernels::warp_reduce_sum(a[0]);
                    if (lane == 0) s_part[warp][FuseRows][0] = r0;
                } else if constexpr (Chunk == 2) {
                    const float r2 = fp8::warp_sum2(a[0], a[1], lane);
                    if ((lane & 15) == 0 && (lane >> 4) < nt) s_part[warp][FuseRows][lane >> 4] = r2;
                } else {
                    const float r4 = fp8::warp_sum4(a[0], a[1], a[2], a[3], lane);
                    if ((lane & 7) == 0 && (lane >> 3) < nt) s_part[warp][FuseRows][lane >> 3] = r4;
                }
            }
        }
        __syncthreads();

        if (t0 == 0) {
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        }
        const int rows_here = has_inject ? k_rows_all : FuseRows;
        if (tid < rows_here * nt) {
            const int j = (Chunk == 1) ? tid : (tid / nt);
            const int u = (Chunk == 1) ? 0 : (tid % nt);
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < k_fuse_warps; ++w) v += s_part[w][j][u];
            const uint32_t local_addr = seppia::kernels::smem_addr(&s_cta[s][j][t0 + u]);
            uint32_t remote_addr = 0;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote_addr) : "r"(local_addr));
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote_addr), "f"(v) : "memory");
        }
        if (t0 + Chunk < tokens) __syncthreads();
    }

    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    seppia::kernels::pdl_launch_dependents();
    if (s != 0) return;

    if (tid < FuseRows * tokens) {
        const int j = tid / tokens;
        const int t = tid % tokens;
        const float v = ((s_cta[0][j][t] + s_cta[1][j][t]) + s_cta[2][j][t]) + s_cta[3][j][t];
        const int row = group * FuseRows + j;
        lo_out[static_cast<std::size_t>(t) * k_fuse_down_rows + row] =
            __float2bfloat16_rn(seppia::kernels::silu_f32((v * row_scale) * 0.25f));
    }
    if constexpr (k_has_inject) {
        if (has_inject && tid < tokens) {
            const float v = ((s_cta[0][FuseRows][tid] + s_cta[1][FuseRows][tid]) +
                             s_cta[2][FuseRows][tid]) +
                            s_cta[3][FuseRows][tid];
            inject_out[static_cast<std::size_t>(tid) * k_fuse_streams + group] =
                2.0f * seppia::kernels::sigmoid_f32((v * inj_scale) * 0.25f);
        }
    }
#else
    (void)hc_state;
    (void)tokens;
    (void)hc_norm;
    (void)inject_data;
    (void)inject_scales;
    (void)down_codes;
    (void)down_scales;
    (void)eps;
    (void)xn_out;
    (void)lo_out;
    (void)inject_out;
    (void)zero_opaque;
    __trap();
#endif
}

template <InjectMode Mode, int CtaRows, int CtaChunk, l2::Evict Evict>
__global__ void __launch_bounds__(k_fuse_threads)
hc_norm_down_cta_kernel(const __nv_bfloat16* __restrict__ hc_state, int tokens,
                        const float* __restrict__ hc_norm, const void* __restrict__ inject_data,
                        const float* __restrict__ inject_scales,
                        const uint8_t* __restrict__ down_codes,
                        const float* __restrict__ down_scales, float eps,
                        __nv_bfloat16* __restrict__ xn_out, __nv_bfloat16* __restrict__ lo_out,
                        float* __restrict__ inject_out, uint32_t zero_opaque) {
    constexpr bool k_has_inject = (Mode != InjectMode::none);
    static_assert(k_fuse_down_rows % CtaRows == 0);
    static_assert(CtaChunk == 1 || CtaChunk == 2 || CtaChunk == 4);

    const int group = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = warp * k_fuse_slice + lane * k_fuse_values;
    const bool owner = (group == 0);
    constexpr int k_rows_all = CtaRows + (k_has_inject ? k_fuse_streams : 0);

    __shared__ float s_ss[2][k_fuse_warps][CtaChunk];
    __shared__ float s_part[k_fuse_warps][k_rows_all][CtaChunk];

    const uint64_t wpol = l2::policy<Evict>();
    seppia::kernels::pdl_wait_fenced(zero_opaque);
    const __nv_bfloat16* const xs = fp8::pdl_coherent(hc_state);

    for (int t0 = 0; t0 < tokens; t0 += CtaChunk) {
        const int nt = (CtaChunk == 1) ? 1 : min(CtaChunk, tokens - t0);
        float acc[CtaRows][CtaChunk] = {};
        float iacc[k_fuse_streams][CtaChunk] = {};

#pragma unroll 1
        for (int s = 0; s < k_fuse_streams; ++s) {
            const int ss_buf = s & 1;
            const int k0 = s * k_fuse_hidden + d0;
            uint4 xv[CtaChunk];
            if constexpr (CtaChunk == 1) {
                xv[0] = *reinterpret_cast<const uint4*>(
                    xs + (static_cast<std::size_t>(t0) * k_fuse_streams + s) * k_fuse_hidden + d0);
                const float ws = seppia::kernels::warp_reduce_sum(lane_ss_bf16_u4(xv[0]));
                if (lane == 0) s_ss[ss_buf][warp][0] = ws;
            } else {
                float ss4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int u = 0; u < CtaChunk; ++u) {
                    if (u < nt) {
                        xv[u] = *reinterpret_cast<const uint4*>(
                            xs + (static_cast<std::size_t>(t0 + u) * k_fuse_streams + s) *
                                     k_fuse_hidden +
                            d0);
                        ss4[u] = lane_ss_bf16_u4(xv[u]);
                    } else {
                        xv[u] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                const float s4 = fp8::warp_sum4(ss4[0], ss4[1], ss4[2], ss4[3], lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_ss[ss_buf][warp][lane >> 3] = s4;
            }
            __syncthreads();

            const float4 ha = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(hc_norm + k0));
            const float4 hb = l2::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(hc_norm + k0 + 4));
            const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};

#pragma unroll
            for (int u = 0; u < CtaChunk; ++u) {
                if (CtaChunk == 1 || u < nt) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < k_fuse_warps; ++w) sum += s_ss[ss_buf][w][u];
                    const float rs = rsqrtf(sum / static_cast<float>(k_fuse_hidden) + eps);
                    xv[u] = norm_pack_bf16_u4(xv[u], rs, h);
                    if (owner) {
                        *reinterpret_cast<uint4*>(
                            xn_out + (static_cast<std::size_t>(t0 + u) * k_fuse_streams + s) *
                                         k_fuse_hidden +
                            d0) = xv[u];
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < CtaRows; ++j) {
                const uint2 wq = l2::ld_stream_u2_256b<Evict>(
                    down_codes + static_cast<std::size_t>(group * CtaRows + j) * k_fuse_width + k0,
                    wpol);
                float wf[8];
                decode_e4m3x8(wq, wf);
#pragma unroll
                for (int u = 0; u < CtaChunk; ++u) {
                    if (CtaChunk == 1 || u < nt) acc[j][u] += dot8_bf16_u4(wf, xv[u]);
                }
            }

            if constexpr (k_has_inject) {
                if (owner) {
#pragma unroll
                    for (int q = 0; q < k_fuse_streams; ++q) {
                        float wf[8];
                        if constexpr (Mode == InjectMode::separate_bf16) {
                            const auto* inj_bf = static_cast<const __nv_bfloat16*>(inject_data);
                            const uint4 iwq =
                                l2::ld_ro_weight_u128(inj_bf + static_cast<std::size_t>(q) * k_fuse_width + k0);
                            seppia::kernels::unpack_bf16x8(iwq, wf);
                        } else if constexpr (Mode == InjectMode::merged_fp8) {
                            const uint2 iwq = l2::ld_stream_u2_256b<Evict>(
                                down_codes +
                                    static_cast<std::size_t>(k_fuse_down_rows + q) * k_fuse_width +
                                    k0,
                                wpol);
                            decode_e4m3x8(iwq, wf);
                        } else {
                            const auto* inj_fp8 = static_cast<const uint8_t*>(inject_data);
                            const uint2 iwq = l2::ld_stream_u2_256b<Evict>(
                                inj_fp8 + static_cast<std::size_t>(q) * k_fuse_width + k0, wpol);
                            decode_e4m3x8(iwq, wf);
                        }
#pragma unroll
                        for (int u = 0; u < CtaChunk; ++u) {
                            if (CtaChunk == 1 || u < nt) iacc[q][u] += dot8_bf16_u4(wf, xv[u]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < CtaRows; ++j) {
            if constexpr (CtaChunk == 1) {
                const float r0 = seppia::kernels::warp_reduce_sum(acc[j][0]);
                if (lane == 0) s_part[warp][j][0] = r0;
            } else if constexpr (CtaChunk == 2) {
                const float r2 = fp8::warp_sum2(acc[j][0], acc[j][1], lane);
                if ((lane & 15) == 0 && (lane >> 4) < nt) s_part[warp][j][lane >> 4] = r2;
            } else {
                const float r4 = fp8::warp_sum4(acc[j][0], acc[j][1], acc[j][2], acc[j][3], lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_part[warp][j][lane >> 3] = r4;
            }
        }
        if constexpr (k_has_inject) {
            if (owner) {
#pragma unroll
                for (int q = 0; q < k_fuse_streams; ++q) {
                    if constexpr (CtaChunk == 1) {
                        const float r0 = seppia::kernels::warp_reduce_sum(iacc[q][0]);
                        if (lane == 0) s_part[warp][CtaRows + q][0] = r0;
                    } else if constexpr (CtaChunk == 2) {
                        const float r2 = fp8::warp_sum2(iacc[q][0], iacc[q][1], lane);
                        if ((lane & 15) == 0 && (lane >> 4) < nt) {
                            s_part[warp][CtaRows + q][lane >> 4] = r2;
                        }
                    } else {
                        const float r4 = fp8::warp_sum4(iacc[q][0], iacc[q][1], iacc[q][2],
                                                        iacc[q][3], lane);
                        if ((lane & 7) == 0 && (lane >> 3) < nt) {
                            s_part[warp][CtaRows + q][lane >> 3] = r4;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (t0 + CtaChunk >= tokens) seppia::kernels::pdl_launch_dependents();

        if (tid < CtaRows * nt) {
            const int j = (CtaChunk == 1) ? tid : (tid / nt);
            const int u = (CtaChunk == 1) ? 0 : (tid % nt);
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < k_fuse_warps; ++w) v += s_part[w][j][u];
            const int row = group * CtaRows + j;
            const float rs_row = l2::ld_ro_weight_f32(down_scales + row);
            lo_out[static_cast<std::size_t>(t0 + u) * k_fuse_down_rows + row] =
                __float2bfloat16_rn(seppia::kernels::silu_f32((v * rs_row) * 0.25f));
        }
        if constexpr (k_has_inject) {
            if (owner && tid < k_fuse_streams * nt) {
                const int q = (CtaChunk == 1) ? tid : (tid / nt);
                const int u = (CtaChunk == 1) ? 0 : (tid % nt);
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < k_fuse_warps; ++w) v += s_part[w][CtaRows + q][u];
                float isc = 1.0f;
                if constexpr (Mode == InjectMode::merged_fp8) {
                    isc = l2::ld_ro_weight_f32(down_scales + k_fuse_down_rows + q);
                } else if constexpr (Mode == InjectMode::separate_fp8) {
                    isc = l2::ld_ro_weight_f32(inject_scales + q);
                }
                inject_out[static_cast<std::size_t>(t0 + u) * k_fuse_streams + q] =
                    2.0f * seppia::kernels::sigmoid_f32((v * isc) * 0.25f);
            }
        }
        if constexpr (CtaChunk > 1) {
            if (t0 + CtaChunk < tokens) __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128)
hc_apply_inject_inplace_kernel(float* __restrict__ inject_out, int total, float pre_scale) {
    const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    seppia::kernels::pdl_wait();
    if (idx < total) {
        float* const p = fp8::pdl_coherent(inject_out);
        p[idx] = 2.0f * seppia::kernels::sigmoid_f32(p[idx] * pre_scale);
    }
    seppia::kernels::pdl_launch_dependents();
}

template <InjectMode Mode, int Chunk, int FuseRows, l2::Evict Evict>
void launch_cluster(const __nv_bfloat16* hc_state, int tokens, const float* hc_norm,
                    const void* inject_data, const float* inject_scales, const uint8_t* down_codes,
                    const float* down_scales, float eps, __nv_bfloat16* xn_out,
                    __nv_bfloat16* lo_out, float* inject_out, bool use_pdl, cudaStream_t stream) {
    constexpr int k_clusters = k_fuse_down_rows / FuseRows;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(k_clusters * 4));
    cfg.blockDim = dim3(k_fuse_threads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {4, 1, 1};
    int nattrs = 1;
    if (use_pdl) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        nattrs = 2;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = nattrs;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, hc_norm_down_cluster_kernel<Mode, Chunk, FuseRows, Evict>,
                                  hc_state, tokens, hc_norm, inject_data, inject_scales, down_codes,
                                  down_scales, eps, xn_out, lo_out, inject_out, 0u));
}

template <InjectMode Mode, l2::Evict Evict>
void dispatch_cluster_mode(const __nv_bfloat16* hc_state, int tokens, const float* hc_norm,
                           const void* inject_data, const float* inject_scales,
                           const uint8_t* down_codes, const float* down_scales, float eps,
                           __nv_bfloat16* xn_out, __nv_bfloat16* lo_out, float* inject_out,
                           bool use_pdl, cudaStream_t stream) {
    if (tokens == 1) {
        launch_cluster<Mode, 1, 4, Evict>(hc_state, 1, hc_norm, inject_data, inject_scales,
                                          down_codes, down_scales, eps, xn_out, lo_out, inject_out,
                                          use_pdl, stream);
    } else if (tokens == 2) {
        launch_cluster<Mode, 2, 4, Evict>(hc_state, 2, hc_norm, inject_data, inject_scales,
                                          down_codes, down_scales, eps, xn_out, lo_out, inject_out,
                                          use_pdl, stream);
    } else {
        launch_cluster<Mode, 4, 8, Evict>(hc_state, tokens, hc_norm, inject_data, inject_scales,
                                          down_codes, down_scales, eps, xn_out, lo_out, inject_out,
                                          use_pdl, stream);
    }
}

template <InjectMode Mode, l2::Evict Evict>
void dispatch_cta_mode(const __nv_bfloat16* hc_state, int tokens, const float* hc_norm,
                       const void* inject_data, const float* inject_scales,
                       const uint8_t* down_codes, const float* down_scales, float eps,
                       __nv_bfloat16* xn_out, __nv_bfloat16* lo_out, float* inject_out,
                       bool use_pdl, cudaStream_t stream) {
    if (tokens == 1) {
        CUDA_CHECK(seppia::kernels::pdl_launch(hc_norm_down_cta_kernel<Mode, 2, 1, Evict>,
                                               dim3(k_fuse_down_rows / 2), dim3(k_fuse_threads), 0,
                                               stream, use_pdl, hc_state, 1, hc_norm, inject_data,
                                               inject_scales, down_codes, down_scales, eps, xn_out,
                                               lo_out, inject_out, 0u));
    } else if (tokens == 2) {
        CUDA_CHECK(seppia::kernels::pdl_launch(hc_norm_down_cta_kernel<Mode, 2, 2, Evict>,
                                               dim3(k_fuse_down_rows / 2), dim3(k_fuse_threads), 0,
                                               stream, use_pdl, hc_state, 2, hc_norm, inject_data,
                                               inject_scales, down_codes, down_scales, eps, xn_out,
                                               lo_out, inject_out, 0u));
    } else if (tokens <= 8) {
        CUDA_CHECK(seppia::kernels::pdl_launch(hc_norm_down_cta_kernel<Mode, 2, 4, Evict>,
                                               dim3(k_fuse_down_rows / 2), dim3(k_fuse_threads), 0,
                                               stream, use_pdl, hc_state, tokens, hc_norm,
                                               inject_data, inject_scales, down_codes, down_scales,
                                               eps, xn_out, lo_out, inject_out, 0u));
    } else {
        CUDA_CHECK(seppia::kernels::pdl_launch(hc_norm_down_cta_kernel<Mode, 4, 4, Evict>,
                                               dim3(k_fuse_down_rows / 4), dim3(k_fuse_threads), 0,
                                               stream, use_pdl, hc_state, tokens, hc_norm,
                                               inject_data, inject_scales, down_codes, down_scales,
                                               eps, xn_out, lo_out, inject_out, 0u));
    }
}

template <InjectMode Mode>
void dispatch_fused_evict(const __nv_bfloat16* hc_state, int tokens, const float* hc_norm,
                          const void* inject_data, const float* inject_scales,
                          const uint8_t* down_codes, const float* down_scales, float eps,
                          __nv_bfloat16* xn_out, __nv_bfloat16* lo_out, float* inject_out,
                          bool use_clusters, bool use_pdl, bool use_l2, cudaStream_t stream) {
    if (use_clusters) {
        if (use_l2) {
            dispatch_cluster_mode<Mode, l2::Evict::first>(hc_state, tokens, hc_norm, inject_data,
                                                          inject_scales, down_codes, down_scales,
                                                          eps, xn_out, lo_out, inject_out, use_pdl,
                                                          stream);
        } else {
            dispatch_cluster_mode<Mode, l2::Evict::none>(hc_state, tokens, hc_norm, inject_data,
                                                         inject_scales, down_codes, down_scales,
                                                         eps, xn_out, lo_out, inject_out, use_pdl,
                                                         stream);
        }
        return;
    }
    if (use_l2) {
        dispatch_cta_mode<Mode, l2::Evict::first>(hc_state, tokens, hc_norm, inject_data,
                                                  inject_scales, down_codes, down_scales, eps,
                                                  xn_out, lo_out, inject_out, use_pdl, stream);
    } else {
        dispatch_cta_mode<Mode, l2::Evict::none>(hc_state, tokens, hc_norm, inject_data,
                                                 inject_scales, down_codes, down_scales, eps,
                                                 xn_out, lo_out, inject_out, use_pdl, stream);
    }
}

template <bool HasAdd, bool HasBias, bool DstIsF32>
void launch_hc_write_impl(const __nv_bfloat16* x_bf16, int tokens, const weights::Dense& w_proj,
                          const HcWriteSpec& spec, const kernels::dense::Fp8A16Workspace& ws,
                          const gpu::Facts& facts, const gpu::Paths& paths, cudaStream_t stream) {
    const fp8::WeightView wv{
        .w0 = static_cast<const uint8_t*>(w_proj.data),
        .s0 = static_cast<const float*>(w_proj.scales),
        .w1 = nullptr,
        .s1 = nullptr,
        .row_map = w_proj.row_map,
        .rows = w_proj.rows,
        .cols = w_proj.cols,
    };
    if (tokens > kernels::dense::k_fp8_a16_max_m) {
        fp8::note_fallback_once("hc_write_m_gt_32_chunked");
    }
    for (int off = 0; off < tokens; off += kernels::dense::k_fp8_a16_max_m) {
        const int cur = std::min(kernels::dense::k_fp8_a16_max_m, tokens - off);
        HcWriteSpec slice = spec;
        const std::size_t state_stride =
            static_cast<std::size_t>(k_hc_count) * static_cast<std::size_t>(w_proj.rows);
        slice.hc_state =
            spec.hc_state_is_f32
                ? static_cast<void*>(static_cast<float*>(spec.hc_state) +
                                     static_cast<std::size_t>(off) * state_stride)
                : static_cast<void*>(static_cast<uint16_t*>(spec.hc_state) +
                                     static_cast<std::size_t>(off) * state_stride);
        slice.inject_w = spec.inject_w + static_cast<std::size_t>(off) * k_hc_count;
        if constexpr (HasAdd) {
            slice.shared_out = spec.shared_out + static_cast<std::size_t>(off) * w_proj.rows;
            slice.shared_gate_logit =
                spec.shared_gate_is_f32
                    ? static_cast<const void*>(static_cast<const float*>(spec.shared_gate_logit) +
                                               off)
                    : static_cast<const void*>(
                          static_cast<const uint16_t*>(spec.shared_gate_logit) + off);
        }
        auto epi = HcWrite<HasAdd, HasBias, DstIsF32>::make(slice, w_proj.rows);
        fp8::launch_epilogue(x_bf16 + static_cast<std::size_t>(off) * w_proj.cols, cur, wv,
                             w_proj.rows, epi, ws, facts, paths, stream);
    }
}

}  // namespace

bool supports_hc_norm_down_fp8(int tokens, int hidden, int hc_lowrank, const weights::Dense& down,
                               const weights::Dense* inject) noexcept {
    if (tokens <= 0 || tokens > k_hc_norm_down_max_tokens) return false;
    if (hidden != k_fuse_hidden || hc_lowrank != k_fuse_down_rows) return false;
    if (down.format != weights::DenseFormat::fp8 || down.layout != weights::DenseLayout::row_major ||
        down.data == nullptr || down.scales == nullptr || down.row_map != nullptr ||
        down.cols != k_fuse_width) {
        return false;
    }
    if (!fp8::is_aligned_16(down.data)) return false;
    if (inject != nullptr && inject->data != nullptr) {
        if (down.rows != hc_lowrank || inject->rows != k_fuse_streams ||
            inject->cols != k_fuse_width || inject->layout != weights::DenseLayout::row_major ||
            inject->row_map != nullptr || !fp8::is_aligned_16(inject->data)) {
            return false;
        }
        if (inject->format == weights::DenseFormat::bf16) return true;
        return inject->format == weights::DenseFormat::fp8 && inject->scales != nullptr;
    }
    return down.rows == hc_lowrank || down.rows == (hc_lowrank + k_fuse_streams);
}

void hc_norm_down_fp8(const __nv_bfloat16* hc_state, int tokens, int hidden, int hc_lowrank,
                      const float* hc_norm, const weights::Dense& down,
                      const weights::Dense* inject, float eps, __nv_bfloat16* xn_out,
                      __nv_bfloat16* lo_out, float* inject_out,
                      const kernels::dense::Fp8A16Workspace& ws, const gpu::Facts& facts,
                      const gpu::Paths& paths, cudaStream_t stream) {
    SEPPIA_CHECK(hc_state != nullptr && hc_norm != nullptr && xn_out != nullptr && lo_out != nullptr &&
                     tokens > 0 && hidden > 0 && hc_lowrank > 0,
                 "qwen4::hc_norm_down_fp8: invalid arguments");
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const bool ptrs_aligned =
        fp8::is_aligned_16(hc_state) && fp8::is_aligned_16(hc_norm) && fp8::is_aligned_16(xn_out);
    if (ptrs_aligned && supports_hc_norm_down_fp8(tokens, hidden, hc_lowrank, down, inject)) {
        const auto* down_codes = static_cast<const uint8_t*>(down.data);
        const auto* down_scales = static_cast<const float*>(down.scales);
        if (inject_out == nullptr) {
            dispatch_fused_evict<InjectMode::none>(hc_state, tokens, hc_norm, nullptr, nullptr,
                                                   down_codes, down_scales, eps, xn_out, lo_out,
                                                   nullptr, facts.has_clusters, use_pdl, use_l2,
                                                   stream);
        } else if (inject != nullptr && inject->data != nullptr) {
            if (inject->format == weights::DenseFormat::bf16) {
                dispatch_fused_evict<InjectMode::separate_bf16>(
                    hc_state, tokens, hc_norm, inject->data, nullptr, down_codes, down_scales, eps,
                    xn_out, lo_out, inject_out, facts.has_clusters, use_pdl, use_l2, stream);
            } else {
                dispatch_fused_evict<InjectMode::separate_fp8>(
                    hc_state, tokens, hc_norm, inject->data,
                    static_cast<const float*>(inject->scales), down_codes, down_scales, eps, xn_out,
                    lo_out, inject_out, facts.has_clusters, use_pdl, use_l2, stream);
            }
        } else {
            SEPPIA_CHECK(down.rows == hc_lowrank + k_fuse_streams,
                         "qwen4::hc_norm_down_fp8: inject_out requires merged down_inject or inject");
            dispatch_fused_evict<InjectMode::merged_fp8>(
                hc_state, tokens, hc_norm, nullptr, nullptr, down_codes, down_scales, eps, xn_out,
                lo_out, inject_out, facts.has_clusters, use_pdl, use_l2, stream);
        }
        return;
    }

    grouped_rms_norm_bf16(hc_state, hc_norm, xn_out, tokens, k_hc_count, hidden, eps, stream);
    const int hc_dim = k_hc_count * hidden;
    const bool merged = (inject == nullptr || inject->data == nullptr) &&
                        (down.rows == hc_lowrank + k_hc_count);
    kernels::dense::SiluQ8Spec sspec{};
    sspec.silu_rows = hc_lowrank;
    sspec.tail_rows = (merged && inject_out != nullptr) ? k_hc_count : 0;
    sspec.pre_scale = 1.0f / static_cast<float>(k_hc_count);
    sspec.tail_scale = 2.0f;
    kernels::dense::fp8_a16_silu_tail(xn_out, tokens, down, sspec, lo_out,
                                      (merged && inject_out != nullptr) ? inject_out : nullptr, ws,
                                      facts, paths, stream);
    if (!merged && inject_out != nullptr && inject != nullptr && inject->data != nullptr) {
        SEPPIA_CHECK(inject->rows == k_hc_count && inject->cols == hc_dim,
                     "qwen4::hc_norm_down_fp8: invalid separate inject shape");
        if (inject->format == weights::DenseFormat::fp8) {
            kernels::dense::fp8_a16_f32(xn_out, tokens, *inject, inject_out, k_hc_count, false,
                                        0.0f, ws, facts, paths, stream);
        } else {
            for (int off = 0; off < tokens; off += kernels::dense::k_max_decode_m) {
                const int cur = std::min(kernels::dense::k_max_decode_m, tokens - off);
                kernels::dense::gemv(xn_out + static_cast<std::size_t>(off) * hc_dim, cur, hc_dim,
                                     *inject, inject_out + static_cast<std::size_t>(off) * k_hc_count,
                                     facts, paths, stream);
            }
        }
        const int total = tokens * k_hc_count;
        CUDA_CHECK(seppia::kernels::pdl_launch(
            hc_apply_inject_inplace_kernel, dim3(static_cast<unsigned>((total + 127) / 128)),
            dim3(128), 0, stream, use_pdl, inject_out, total,
            1.0f / static_cast<float>(k_hc_count)));
    }
}

void hc_mix_fp8(const __nv_bfloat16* lo_bf16, const __nv_bfloat16* xn_bf16, int tokens,
                const weights::Dense& w_up, __nv_bfloat16* mixed_out,
                const kernels::dense::Fp8A16Workspace& ws, const gpu::Facts& facts,
                const gpu::Paths& paths, cudaStream_t stream, uint16_t* taps, int num_taps,
                int tap_slot) {
    SEPPIA_CHECK(lo_bf16 != nullptr && xn_bf16 != nullptr && mixed_out != nullptr && tokens > 0 &&
                     w_up.format == weights::DenseFormat::fp8 &&
                     w_up.layout == weights::DenseLayout::row_major && w_up.scales != nullptr &&
                     w_up.row_map == nullptr && (w_up.rows % k_hc_count) == 0,
                 "qwen4::hc_mix_fp8: invalid arguments");
    const int group_dim = w_up.rows / k_hc_count;
    const fp8::WeightView wv{
        .w0 = static_cast<const uint8_t*>(w_up.data),
        .s0 = static_cast<const float*>(w_up.scales),
        .w1 = nullptr,
        .s1 = nullptr,
        .row_map = nullptr,
        .rows = w_up.rows,
        .cols = w_up.cols,
    };
    if (tokens > kernels::dense::k_fp8_a16_max_m) {
        fp8::note_fallback_once("hc_mix_m_gt_32_chunked");
    }
    for (int off = 0; off < tokens; off += kernels::dense::k_fp8_a16_max_m) {
        const int cur = std::min(kernels::dense::k_fp8_a16_max_m, tokens - off);
        uint16_t* tap_slice =
            (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps)
                ? (taps + static_cast<std::size_t>(off) * static_cast<std::size_t>(num_taps) *
                              group_dim)
                : nullptr;
        auto epi = HcMix::make(xn_bf16 + static_cast<std::size_t>(off) * k_hc_count * group_dim,
                               mixed_out + static_cast<std::size_t>(off) * group_dim, group_dim,
                               tap_slice, num_taps, tap_slot);
        fp8::launch_epilogue(lo_bf16 + static_cast<std::size_t>(off) * w_up.cols, cur, wv,
                             group_dim, epi, ws, facts, paths, stream);
    }
}

void hc_write_fp8(const __nv_bfloat16* x_bf16, int tokens, const weights::Dense& w_proj,
                  const HcWriteSpec& spec, const kernels::dense::Fp8A16Workspace& ws,
                  const gpu::Facts& facts, const gpu::Paths& paths, cudaStream_t stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && spec.hc_state != nullptr && spec.inject_w != nullptr &&
                     tokens > 0 && w_proj.format == weights::DenseFormat::fp8 &&
                     w_proj.layout == weights::DenseLayout::row_major && w_proj.scales != nullptr &&
                     ((spec.shared_out == nullptr) == (spec.shared_gate_logit == nullptr)),
                 "qwen4::hc_write_fp8: invalid arguments");
    const bool has_add = (spec.shared_out != nullptr);
    const bool has_bias = (spec.cvec_dir != nullptr);
    if (spec.hc_state_is_f32) {
        if (has_add && has_bias) {
            launch_hc_write_impl<true, true, true>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                   stream);
        } else if (has_add) {
            launch_hc_write_impl<true, false, true>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                    stream);
        } else if (has_bias) {
            launch_hc_write_impl<false, true, true>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                    stream);
        } else {
            launch_hc_write_impl<false, false, true>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                     stream);
        }
    } else {
        if (has_add && has_bias) {
            launch_hc_write_impl<true, true, false>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                    stream);
        } else if (has_add) {
            launch_hc_write_impl<true, false, false>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                     stream);
        } else if (has_bias) {
            launch_hc_write_impl<false, true, false>(x_bf16, tokens, w_proj, spec, ws, facts, paths,
                                                     stream);
        } else {
            launch_hc_write_impl<false, false, false>(x_bf16, tokens, w_proj, spec, ws, facts,
                                                      paths, stream);
        }
    }
}

}  // namespace seppia::models::qwen4::kernels_q4
