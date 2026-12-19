#include "models/nemochonk/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/q8_quant.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels_nc {
namespace {

constexpr int k_gdp_dk = 128;
constexpr int k_gdp_dv = 64;
constexpr int k_gdp_r = 3;
constexpr float k_gdp_l2_eps = 1e-6f;
constexpr float k_gdp_q_scale = 0.08838834764831844f;

__device__ __forceinline__ float gdp_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    }
    return x;
}

__device__ __forceinline__ float softplus_20(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float gdp_compute_decay(float a_raw, float neg_exp_a, float dt_bias,
                                                   float decay_min) {
    float g = neg_exp_a * softplus_20(a_raw + dt_bias);
    if (decay_min < 0.0f) {
        g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    return g;
}

__device__ __forceinline__ float gdp_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdp_silu_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x / (1.0f + expf(-x))));
}

__device__ __forceinline__ float gdp_load_bf16(const __nv_bfloat16* ptr) {
    const uint16_t bits = kernels::pdl_load_gpu_relaxed_u16(reinterpret_cast<const uint16_t*>(ptr));
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
}

__device__ __forceinline__ float4 gdp_load_bf16x4(const __nv_bfloat16* ptr) {
    const uint2 raw = kernels::pdl_load_gpu_relaxed_u2(ptr);
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ float2 gdp_mul_f32x2(float2 a, float2 b) {
    float2 out;
    asm("{\n\t"
        ".reg .b64 ra, rb, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "mul.rn.f32x2 rd, ra, rb;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    return out;
}

__device__ __forceinline__ float2 gdp_fma_f32x2(float2 a, float2 b, float2 c) {
    float2 out;
    asm("{\n\t"
        ".reg .b64 ra, rb, rc, rd;\n\t"
        "mov.b64 ra, {%2, %3};\n\t"
        "mov.b64 rb, {%4, %5};\n\t"
        "mov.b64 rc, {%6, %7};\n\t"
        "fma.rn.f32x2 rd, ra, rb, rc;\n\t"
        "mov.b64 {%0, %1}, rd;\n\t"
        "}"
        : "=f"(out.x), "=f"(out.y)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
    return out;
}
#endif

__device__ __forceinline__ float4 gdp_scale4(float4 v, float s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const float2 sv = make_float2(s, s);
    const float2 lo = gdp_mul_f32x2(make_float2(v.x, v.y), sv);
    const float2 hi = gdp_mul_f32x2(make_float2(v.z, v.w), sv);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
#else
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
#endif
}

__device__ __forceinline__ float4 gdp_fma4(float4 a, float s, float4 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const float2 sv = make_float2(s, s);
    const float2 lo = gdp_fma_f32x2(make_float2(a.x, a.y), sv, make_float2(c.x, c.y));
    const float2 hi = gdp_fma_f32x2(make_float2(a.z, a.w), sv, make_float2(c.z, c.w));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
#else
    return make_float4(fmaf(s, a.x, c.x), fmaf(s, a.y, c.y), fmaf(s, a.z, c.z),
                       fmaf(s, a.w, c.w));
#endif
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const float2 lo = gdp_mul_f32x2(make_float2(a.x, a.y), make_float2(b.x, b.y));
    const float2 acc = gdp_fma_f32x2(make_float2(a.z, a.w), make_float2(b.z, b.w), lo);
    return acc.x + acc.y;
#else
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
#endif
}

template <int RowsPerWarp>
__device__ __forceinline__ void gdp_step_warp32(
    float4 (&s)[RowsPerWarp], const __nv_bfloat16* __restrict__ qkv_row,
    const __nv_bfloat16* __restrict__ a_row, const __nv_bfloat16* __restrict__ b_row, int hi,
    int heads, int v_base, float neg_exp_a_val, float dt_bias_val, float decay_min,
    __nv_bfloat16* __restrict__ out_row, int lane) {
    const float a_raw = gdp_load_bf16(a_row + hi);
    const float decay = expf(gdp_compute_decay(a_raw, neg_exp_a_val, dt_bias_val, decay_min));
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        s[r] = gdp_scale4(s[r], decay);
    }

    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
    const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;

#pragma unroll
    for (int j = 0; j < k_gdp_r; ++j) {
        const __nv_bfloat16* const kp =
            qkv_row + k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk + 4 * lane;
        const float4 k_raw = gdp_load_bf16x4(kp);
        const float nsq = gdp_warp_sum(dot4(k_raw, k_raw));
        const float inv = rsqrtf(nsq + k_gdp_l2_eps);
        const float4 kh = gdp_scale4(k_raw, inv);

        const float beta = gdp_sigmoid(gdp_load_bf16(b_row + j * heads + hi));
        const __nv_bfloat16* const vp =
            qkv_row + v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv + v_base;

#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float p = gdp_warp_sum(dot4(s[r], kh));
            const float vv = gdp_load_bf16(vp + r);
            const float delta = beta * (vv - p);
            s[r] = gdp_fma4(kh, delta, s[r]);
        }
    }

    if (out_row != nullptr) {
        const __nv_bfloat16* const qp =
            qkv_row + static_cast<std::size_t>(hi) * k_gdp_dk + 4 * lane;
        const float4 q_raw = gdp_load_bf16x4(qp);
        const float nsq = gdp_warp_sum(dot4(q_raw, q_raw));
        const float inv = rsqrtf(nsq + k_gdp_l2_eps) * k_gdp_q_scale;
        const float4 qh = gdp_scale4(q_raw, inv);
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float o = gdp_warp_sum(dot4(s[r], qh));
            if (lane == 0) {
                out_row[hi * k_gdp_dv + v_base + r] = __float2bfloat16(o);
            }
        }
    }
}

template <bool FusedNormGate, int RowsPerWarp, bool InlineConv, bool EmitQ8, bool NeedsSum>
__global__ void __launch_bounds__(FusedNormGate ? 512 : 64, FusedNormGate ? 2 : 16)
gdp_decode_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ a,
                  const __nv_bfloat16* __restrict__ b, const float* __restrict__ neg_exp_a,
                  const float* __restrict__ dt_bias, float* __restrict__ rec_state,
                  __nv_bfloat16* __restrict__ out, int tokens, int heads, int channels,
                  float decay_min, float rms_eps, bool update_state,
                  const uint8_t* __restrict__ tree_parent, const __nv_bfloat16* __restrict__ z,
                  const float* __restrict__ o_norm, const float* __restrict__ conv_w,
                  float* __restrict__ conv_state, int32_t* __restrict__ q8_qs,
                  float2* __restrict__ q8_ds, const kernels::SlotInput* __restrict__ slots_dev,
                  int64_t rec_slot_stride_elems, int64_t conv_slot_stride_elems) {
    kernels::pdl_wait();

    if constexpr (FusedNormGate) {
        if (slots_dev != nullptr) {
            const kernels::SlotInput slot = slots_dev[0];
            if (slot.slot_id < 0) {
                kernels::pdl_trigger();
                return;
            }
            rec_state += static_cast<int64_t>(slot.slot_id) * rec_slot_stride_elems;
            if constexpr (InlineConv) {
                conv_state += static_cast<int64_t>(slot.slot_id) * conv_slot_stride_elems;
            }
        }
    } else {
        (void)slots_dev;
        (void)rec_slot_stride_elems;
        (void)conv_slot_stride_elems;
    }

    const int hi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float neg_exp_a_val = kernels::ld_ro_weight_f32(neg_exp_a + hi);
    const float dt_bias_val = kernels::ld_ro_weight_f32(dt_bias + hi);
    const int a_stride = heads;
    const int b_stride = k_gdp_r * heads;
    const int out_stride = heads * k_gdp_dv;

    if constexpr (FusedNormGate) {
        __shared__ float s_q[k_gdp_dk];
        __shared__ float s_k[k_gdp_r][k_gdp_dk];
        __shared__ float s_v[k_gdp_r][k_gdp_dv];
        __shared__ float s_o[k_gdp_dv];
        __shared__ float s_wsq[4][4];
        __shared__ float s_beta[k_gdp_r];
        __shared__ float s_decay;

        const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
        const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;

        const int grp = tid >> 7;
        const int d = tid & 127;
        const std::size_t qk_ch =
            (grp == 0) ? (static_cast<std::size_t>(hi) * k_gdp_dk + d)
                       : (k_off_base + static_cast<std::size_t>((grp - 1) * heads + hi) * k_gdp_dk +
                          d);

        float qk_val = gdp_load_bf16(qkv + qk_ch);
        if constexpr (InlineConv) {
            const float c0 = conv_state[qk_ch];
            const float c1 = conv_state[static_cast<std::size_t>(channels) + qk_ch];
            const float c2 = conv_state[2u * static_cast<std::size_t>(channels) + qk_ch];
            const float4 cw =
                kernels::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(conv_w + qk_ch * 4u));
            const float x_raw = qk_val;
            const float acc = fmaf(cw.w, x_raw, fmaf(cw.z, c2, fmaf(cw.y, c1, cw.x * c0)));
            qk_val = gdp_silu_bf16(acc);
            conv_state[qk_ch] = c1;
            conv_state[static_cast<std::size_t>(channels) + qk_ch] = c2;
            conv_state[2u * static_cast<std::size_t>(channels) + qk_ch] = x_raw;
        }

        const float sq = gdp_warp_sum(qk_val * qk_val);
        if (lane == 0) s_wsq[grp][warp & 3] = sq;

        if (tid < k_gdp_r * k_gdp_dv) {
            const int j = tid >> 6;
            const int vc = tid & 63;
            const std::size_t v_ch =
                v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv + vc;
            float vv = gdp_load_bf16(qkv + v_ch);
            if constexpr (InlineConv) {
                const float c0 = conv_state[v_ch];
                const float c1 = conv_state[static_cast<std::size_t>(channels) + v_ch];
                const float c2 = conv_state[2u * static_cast<std::size_t>(channels) + v_ch];
                const float4 cw =
                    kernels::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(conv_w + v_ch * 4u));
                const float x_raw = vv;
                const float acc = fmaf(cw.w, x_raw, fmaf(cw.z, c2, fmaf(cw.y, c1, cw.x * c0)));
                vv = gdp_silu_bf16(acc);
                conv_state[v_ch] = c1;
                conv_state[static_cast<std::size_t>(channels) + v_ch] = c2;
                conv_state[2u * static_cast<std::size_t>(channels) + v_ch] = x_raw;
            }
            s_v[j][vc] = vv;
        }

        if (tid == 0) {
            const float a_raw = gdp_load_bf16(a + hi);
            s_decay = expf(gdp_compute_decay(a_raw, neg_exp_a_val, dt_bias_val, decay_min));
#pragma unroll
            for (int j = 0; j < k_gdp_r; ++j) {
                s_beta[j] = gdp_sigmoid(gdp_load_bf16(b + j * heads + hi));
            }
        }
        __syncthreads();

        const float tot_sq = s_wsq[grp][0] + s_wsq[grp][1] + s_wsq[grp][2] + s_wsq[grp][3];
        const float inv =
            rsqrtf(tot_sq + k_gdp_l2_eps) * ((grp == 0) ? k_gdp_q_scale : 1.0f);
        if (grp == 0) {
            s_q[d] = qk_val * inv;
        } else {
            s_k[grp - 1][d] = qk_val * inv;
        }
        __syncthreads();

        const int v_base = warp * RowsPerWarp;
        float* const st_head =
            rec_state + (static_cast<std::size_t>(hi) * k_gdp_dv + v_base) * k_gdp_dk;
        float4 s[RowsPerWarp];
        const float dec = s_decay;
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float4 sv = *reinterpret_cast<const float4*>(
                st_head + static_cast<std::size_t>(r) * k_gdp_dk + 4 * lane);
            s[r] = gdp_scale4(sv, dec);
        }

#pragma unroll
        for (int j = 0; j < k_gdp_r; ++j) {
            const float4 kh = *reinterpret_cast<const float4*>(&s_k[j][4 * lane]);
            const float beta = s_beta[j];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                const float p = gdp_warp_sum(dot4(s[r], kh));
                const float delta = beta * (s_v[j][v_base + r] - p);
                s[r] = gdp_fma4(kh, delta, s[r]);
            }
        }

        if (update_state) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                *reinterpret_cast<float4*>(st_head + static_cast<std::size_t>(r) * k_gdp_dk +
                                           4 * lane) = s[r];
            }
        }

        const float4 qh = *reinterpret_cast<const float4*>(&s_q[4 * lane]);
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            const float o = gdp_warp_sum(dot4(s[r], qh));
            if (lane == 0) s_o[v_base + r] = o;
        }
        __syncthreads();

        if (warp == 0) {
            const std::size_t base = static_cast<std::size_t>(hi) * k_gdp_dv;
            const int i0 = lane;
            const int i1 = lane + 32;
            const float z0 = gdp_load_bf16(z + base + i0);
            const float z1 = gdp_load_bf16(z + base + i1);
            const float u0 = s_o[i0] * (z0 / (1.0f + expf(-z0)));
            const float u1 = s_o[i1] * (z1 / (1.0f + expf(-z1)));
            const float ss = gdp_warp_sum(fmaf(u0, u0, u1 * u1));
            const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(k_gdp_dv)) + rms_eps);
            const float w0 = kernels::ld_ro_weight_f32(o_norm + base + i0);
            const float w1 = kernels::ld_ro_weight_f32(o_norm + base + i1);
            const __nv_bfloat16 y0 = __float2bfloat16_rn(u0 * inv_rms * w0);
            const __nv_bfloat16 y1 = __float2bfloat16_rn(u1 * inv_rms * w1);
            out[base + i0] = y0;
            out[base + i1] = y1;
            if constexpr (EmitQ8) {
                const std::size_t blk0 = static_cast<std::size_t>(hi) * 2u;
                float d0 = 0.0f;
                float sm0 = 0.0f;
                kernels::q8::quantize_f32_warp32<NeedsSum>(__bfloat162float(y0),
                                                           q8_qs + blk0 * 8u, d0, &sm0, lane);
                if (lane == 0) q8_ds[blk0] = make_float2(d0, sm0);

                const std::size_t blk1 = blk0 + 1u;
                float d1 = 0.0f;
                float sm1 = 0.0f;
                kernels::q8::quantize_f32_warp32<NeedsSum>(__bfloat162float(y1),
                                                           q8_qs + blk1 * 8u, d1, &sm1, lane);
                if (lane == 0) q8_ds[blk1] = make_float2(d1, sm1);
            }
        }
        kernels::pdl_trigger();
        return;
    }

    const int tile = static_cast<int>(blockIdx.y);
    const int v_base = tile * (2 * RowsPerWarp) + warp * RowsPerWarp;
    float* const st_head =
        rec_state + (static_cast<std::size_t>(hi) * k_gdp_dv + v_base) * k_gdp_dk;

    auto load_s = [&](float4 (&dst)[RowsPerWarp]) {
#pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            dst[r] = *reinterpret_cast<const float4*>(
                st_head + static_cast<std::size_t>(r) * k_gdp_dk + 4 * lane);
        }
    };

    float4 s[RowsPerWarp];
    load_s(s);

    if (tree_parent == nullptr) {
        for (int t = 0; t < tokens; ++t) {
            gdp_step_warp32<RowsPerWarp>(
                s, qkv + static_cast<std::size_t>(t) * channels,
                a + static_cast<std::size_t>(t) * a_stride,
                b + static_cast<std::size_t>(t) * b_stride, hi, heads, v_base, neg_exp_a_val,
                dt_bias_val, decay_min,
                out != nullptr ? (out + static_cast<std::size_t>(t) * out_stride) : nullptr, lane);
        }
        if (update_state) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                *reinterpret_cast<float4*>(st_head + static_cast<std::size_t>(r) * k_gdp_dk +
                                           4 * lane) = s[r];
            }
        }
        kernels::pdl_trigger();
        return;
    }

    for (int t = 0; t < tokens; ++t) {
        const uint8_t par = kernels::pdl_load_gpu_relaxed_u8(tree_parent + t);
        if (t > 0 && static_cast<int>(par) != t - 1) {
            load_s(s);
            int chain_lane = 0;
            int depth = 0;
            int cur = static_cast<int>(par);
            while (cur >= 0 && cur < t && depth < 16) {
                if (lane == depth) chain_lane = cur;
                ++depth;
                const uint8_t p = kernels::pdl_load_gpu_relaxed_u8(tree_parent + cur);
                if (static_cast<int>(p) >= cur) break;
                cur = static_cast<int>(p);
            }
            for (int k = depth - 1; k >= 0; --k) {
                const int anc = __shfl_sync(0xFFFFFFFFu, chain_lane, k);
                gdp_step_warp32<RowsPerWarp>(
                    s, qkv + static_cast<std::size_t>(anc) * channels,
                    a + static_cast<std::size_t>(anc) * a_stride,
                    b + static_cast<std::size_t>(anc) * b_stride, hi, heads, v_base, neg_exp_a_val,
                    dt_bias_val, decay_min, nullptr, lane);
            }
        }
        gdp_step_warp32<RowsPerWarp>(
            s, qkv + static_cast<std::size_t>(t) * channels,
            a + static_cast<std::size_t>(t) * a_stride, b + static_cast<std::size_t>(t) * b_stride,
            hi, heads, v_base, neg_exp_a_val, dt_bias_val, decay_min,
            out != nullptr ? (out + static_cast<std::size_t>(t) * out_stride) : nullptr, lane);
    }
    kernels::pdl_trigger();
}

__global__ void __launch_bounds__(64, 16)
gdp_decode_slots_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ a,
                        const __nv_bfloat16* __restrict__ b, const float* __restrict__ neg_exp_a,
                        const float* __restrict__ dt_bias, float* __restrict__ rec_state_base,
                        int64_t rec_slot_stride_elems,
                        const kernels::SlotInput* __restrict__ slots_dev,
                        __nv_bfloat16* __restrict__ out, int heads, int channels, float decay_min,
                        bool update_state) {
    kernels::pdl_wait();

    const int hi = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int b_slot = static_cast<int>(blockIdx.z);
    const kernels::SlotInput slot = slots_dev[b_slot];
    if (slot.slot_id < 0) {
        kernels::pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_base = tile * 4 + warp * 2;

    const float neg_exp_a_val = kernels::ld_ro_weight_f32(neg_exp_a + hi);
    const float dt_bias_val = kernels::ld_ro_weight_f32(dt_bias + hi);
    const int a_stride = heads;
    const int b_stride = k_gdp_r * heads;
    const int out_stride = heads * k_gdp_dv;

    float* const st_head =
        rec_state_base + static_cast<int64_t>(slot.slot_id) * rec_slot_stride_elems +
        (static_cast<int64_t>(hi) * k_gdp_dv + static_cast<int64_t>(v_base)) * k_gdp_dk;

    float4 s[2];
    s[0] = *reinterpret_cast<const float4*>(st_head + 4 * lane);
    s[1] = *reinterpret_cast<const float4*>(st_head + k_gdp_dk + 4 * lane);

    const int n_tok = 1 + slot.draft_tokens;
    for (int dt = 0; dt < n_tok; ++dt) {
        const int row = slot.offset_rows + dt;
        gdp_step_warp32<2>(
            s, qkv + static_cast<std::size_t>(row) * channels,
            a + static_cast<std::size_t>(row) * a_stride,
            b + static_cast<std::size_t>(row) * b_stride, hi, heads, v_base, neg_exp_a_val,
            dt_bias_val, decay_min,
            out != nullptr ? (out + static_cast<std::size_t>(row) * out_stride) : nullptr, lane);
    }

    if (update_state) {
        *reinterpret_cast<float4*>(st_head + 4 * lane) = s[0];
        *reinterpret_cast<float4*>(st_head + k_gdp_dk + 4 * lane) = s[1];
    }
    kernels::pdl_trigger();
}

__global__ void __launch_bounds__(256, 2)
gdp_commit_conv_inplace_kernel(const GdpCommitLayerDesc* __restrict__ descs, int num_layers,
                               const kernels::TreeCommit* __restrict__ commit_dev, int channels,
                               int conv_k) {
    const int layer = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (layer >= num_layers || c >= channels) return;
    const int acc = commit_dev->count;
    if (acc <= 0) return;

    const GdpCommitLayerDesc d = descs[layer];
    if (d.conv_state == nullptr || d.conv_in_stash == nullptr) return;
    (void)conv_k;
    const auto* const stash = static_cast<const __nv_bfloat16*>(d.conv_in_stash);
    float r0 = d.conv_state[c];
    float r1 = d.conv_state[static_cast<std::size_t>(channels) + c];
    float r2 = d.conv_state[2u * static_cast<std::size_t>(channels) + c];
    for (int step = 0; step < acc; ++step) {
        const int row = static_cast<int>(commit_dev->path[step]);
        const float v = __bfloat162float(stash[static_cast<std::size_t>(row) * channels + c]);
        r0 = r1;
        r1 = r2;
        r2 = v;
    }
    d.conv_state[c] = r0;
    d.conv_state[static_cast<std::size_t>(channels) + c] = r1;
    d.conv_state[2u * static_cast<std::size_t>(channels) + c] = r2;
}

__device__ __forceinline__ void gdp_commit_step_warp32(
    float4 (&s)[2], float (&s_kh)[k_gdp_r][3][k_gdp_dk], float (&s_vh)[k_gdp_r][4][3],
    float (&s_k)[k_gdp_r][k_gdp_dk], float (&s_v)[k_gdp_r][4],
    const __nv_bfloat16* __restrict__ conv_in_row, const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ a_row, const __nv_bfloat16* __restrict__ b_row, int hi,
    int heads, int tile_v0, float neg_exp_a_val, float dt_bias_val, float decay_min, int tid,
    int warp, int lane, bool do_conv) {
    const float a_raw = gdp_load_bf16(a_row + hi);
    const float decay = expf(gdp_compute_decay(a_raw, neg_exp_a_val, dt_bias_val, decay_min));
    s[0] = gdp_scale4(s[0], decay);
    s[1] = gdp_scale4(s[1], decay);

    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
    const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;

    for (int j = 0; j < k_gdp_r; ++j) {
        if (warp == 0) {
            const std::size_t k_row_base =
                k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk + 4 * lane;
            float4 k_raw = gdp_load_bf16x4(conv_in_row + k_row_base);
            if (do_conv) {
                float kv[4] = {k_raw.x, k_raw.y, k_raw.z, k_raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int d = 4 * lane + e;
                    const float x_k = kv[e];
                    const float4 kw = kernels::ld_ro_weight_f32x4(
                        reinterpret_cast<const float4*>(conv_w + (k_row_base + e) * 4u));
                    const float acc = fmaf(
                        kw.w, x_k,
                        fmaf(kw.z, s_kh[j][2][d], fmaf(kw.y, s_kh[j][1][d], kw.x * s_kh[j][0][d])));
                    kv[e] = gdp_silu_bf16(acc);
                    s_kh[j][0][d] = s_kh[j][1][d];
                    s_kh[j][1][d] = s_kh[j][2][d];
                    s_kh[j][2][d] = x_k;
                }
                k_raw = make_float4(kv[0], kv[1], kv[2], kv[3]);
            }
            const float nsq = gdp_warp_sum(dot4(k_raw, k_raw));
            const float inv = rsqrtf(nsq + k_gdp_l2_eps);
            *reinterpret_cast<float4*>(&s_k[j][4 * lane]) = gdp_scale4(k_raw, inv);
        }
        if (tid < 4) {
            const std::size_t v_ch =
                v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv + tile_v0 + tid;
            float vv = gdp_load_bf16(conv_in_row + v_ch);
            if (do_conv) {
                const float x_v = vv;
                const float4 vw =
                    kernels::ld_ro_weight_f32x4(reinterpret_cast<const float4*>(conv_w + v_ch * 4u));
                const float acc = fmaf(
                    vw.w, x_v,
                    fmaf(vw.z, s_vh[j][tid][2],
                         fmaf(vw.y, s_vh[j][tid][1], vw.x * s_vh[j][tid][0])));
                vv = gdp_silu_bf16(acc);
                s_vh[j][tid][0] = s_vh[j][tid][1];
                s_vh[j][tid][1] = s_vh[j][tid][2];
                s_vh[j][tid][2] = x_v;
            }
            s_v[j][tid] = vv;
        }
    }
    __syncthreads();

    for (int j = 0; j < k_gdp_r; ++j) {
        const float4 kh = *reinterpret_cast<const float4*>(&s_k[j][4 * lane]);
        const float beta = gdp_sigmoid(gdp_load_bf16(b_row + j * heads + hi));
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float p = gdp_warp_sum(dot4(s[r], kh));
            const float delta = beta * (s_v[j][warp * 2 + r] - p);
            s[r] = gdp_fma4(kh, delta, s[r]);
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(64, 16)
gdp_commit_rec_kernel(const GdpCommitLayerDesc* __restrict__ descs, int num_layers,
                      const kernels::TreeCommit* __restrict__ commit_dev, int heads, int channels,
                      float decay_min) {
    __shared__ float s_kh[k_gdp_r][3][k_gdp_dk];
    __shared__ float s_vh[k_gdp_r][4][3];
    __shared__ float s_k[k_gdp_r][k_gdp_dk];
    __shared__ float s_v[k_gdp_r][4];

    const int hi = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int layer = static_cast<int>(blockIdx.z);
    if (layer >= num_layers) return;

    const int acc = commit_dev->count;
    if (acc <= 0) return;

    const GdpCommitLayerDesc d = descs[layer];
    if (d.rec_state == nullptr || d.conv_in_stash == nullptr || d.a_stash == nullptr ||
        d.b_stash == nullptr) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_v0 = tile * 4;
    const int v_base = tile_v0 + warp * 2;
    const bool do_conv = (d.conv_w != nullptr && d.conv_state != nullptr);

    if (do_conv) {
        const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
        const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;
#pragma unroll
        for (int j = 0; j < k_gdp_r; ++j) {
            const std::size_t k_base =
                k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk;
            for (int dc = tid; dc < k_gdp_dk; dc += 64) {
                s_kh[j][0][dc] = d.conv_state[k_base + dc];
                s_kh[j][1][dc] = d.conv_state[static_cast<std::size_t>(channels) + k_base + dc];
                s_kh[j][2][dc] =
                    d.conv_state[2u * static_cast<std::size_t>(channels) + k_base + dc];
            }
            if (tid < 4) {
                const std::size_t v_ch =
                    v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv + tile_v0 +
                    tid;
                s_vh[j][tid][0] = d.conv_state[v_ch];
                s_vh[j][tid][1] = d.conv_state[static_cast<std::size_t>(channels) + v_ch];
                s_vh[j][tid][2] = d.conv_state[2u * static_cast<std::size_t>(channels) + v_ch];
            }
        }
    }
    __syncthreads();

    const float neg_exp_a_val = kernels::ld_ro_weight_f32(d.neg_exp_a + hi);
    const float dt_bias_val = kernels::ld_ro_weight_f32(d.dt_bias + hi);
    float* const st_head =
        d.rec_state + (static_cast<std::size_t>(hi) * k_gdp_dv + v_base) * k_gdp_dk;
    float4 s[2];
    s[0] = *reinterpret_cast<const float4*>(st_head + 4 * lane);
    s[1] = *reinterpret_cast<const float4*>(st_head + k_gdp_dk + 4 * lane);

    const auto* const cin_st = static_cast<const __nv_bfloat16*>(d.conv_in_stash);
    const auto* const a_st = static_cast<const __nv_bfloat16*>(d.a_stash);
    const auto* const b_st = static_cast<const __nv_bfloat16*>(d.b_stash);

    for (int step = 0; step < acc; ++step) {
        const int row = static_cast<int>(commit_dev->path[step]);
        gdp_commit_step_warp32(
            s, s_kh, s_vh, s_k, s_v, cin_st + static_cast<std::size_t>(row) * channels, d.conv_w,
            a_st + static_cast<std::size_t>(row) * d.a_stride,
            b_st + static_cast<std::size_t>(row) * d.b_stride, hi, heads, tile_v0, neg_exp_a_val,
            dt_bias_val, decay_min, tid, warp, lane, do_conv);
    }

    *reinterpret_cast<float4*>(st_head + 4 * lane) = s[0];
    *reinterpret_cast<float4*>(st_head + k_gdp_dk + 4 * lane) = s[1];
}

__global__ void __launch_bounds__(256, 2)
gdp_commit_conv_slots_inplace_kernel(const GdpCommitLayerDesc* __restrict__ descs, int num_layers,
                                     const kernels::SlotInput* __restrict__ slots_dev,
                                     const int32_t* __restrict__ slot_accepted_dev,
                                     const kernels::SlotTreeCommit* __restrict__ slot_commits_dev,
                                     int bucket_slots, int channels, int conv_k) {
    const int layer = static_cast<int>(blockIdx.y);
    const int b_slot = static_cast<int>(blockIdx.z);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (layer >= num_layers || b_slot >= bucket_slots || c >= channels) return;

    const kernels::SlotInput slot = slots_dev[b_slot];
    if (slot.slot_id < 0) return;

    const int acc =
        (slot_commits_dev != nullptr) ? slot_commits_dev[b_slot].count : slot_accepted_dev[b_slot];
    if (acc <= 0) return;

    const GdpCommitLayerDesc d = descs[layer];
    if (d.conv_state == nullptr || d.conv_in_stash == nullptr) return;
    (void)conv_k;

    float* const dst = d.conv_state + static_cast<int64_t>(slot.slot_id) * d.conv_slot_stride_elems;
    const auto* const stash = static_cast<const __nv_bfloat16*>(d.conv_in_stash);
    float r0 = dst[c];
    float r1 = dst[static_cast<std::size_t>(channels) + c];
    float r2 = dst[2u * static_cast<std::size_t>(channels) + c];
    for (int step = 0; step < acc; ++step) {
        const int row = (slot_commits_dev != nullptr)
                            ? (slot.offset_rows + static_cast<int>(slot_commits_dev[b_slot].path[step]))
                            : (slot.offset_rows + step);
        const float v = __bfloat162float(stash[static_cast<std::size_t>(row) * channels + c]);
        r0 = r1;
        r1 = r2;
        r2 = v;
    }
    dst[c] = r0;
    dst[static_cast<std::size_t>(channels) + c] = r1;
    dst[2u * static_cast<std::size_t>(channels) + c] = r2;
}

__global__ void __launch_bounds__(64, 16)
gdp_commit_rec_slots_kernel(const GdpCommitLayerDesc* __restrict__ descs, int num_layers,
                            const kernels::SlotInput* __restrict__ slots_dev,
                            const int32_t* __restrict__ slot_accepted_dev,
                            const kernels::SlotTreeCommit* __restrict__ slot_commits_dev,
                            int bucket_slots, int heads, int channels, float decay_min) {
    __shared__ float s_kh[k_gdp_r][3][k_gdp_dk];
    __shared__ float s_vh[k_gdp_r][4][3];
    __shared__ float s_k[k_gdp_r][k_gdp_dk];
    __shared__ float s_v[k_gdp_r][4];

    const int hi = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int lb = static_cast<int>(blockIdx.z);
    const int layer = lb / bucket_slots;
    const int b_slot = lb - layer * bucket_slots;
    if (layer >= num_layers) return;

    const kernels::SlotInput slot = slots_dev[b_slot];
    if (slot.slot_id < 0) return;

    const int acc =
        (slot_commits_dev != nullptr) ? slot_commits_dev[b_slot].count : slot_accepted_dev[b_slot];
    if (acc <= 0) return;

    const GdpCommitLayerDesc& d = descs[layer];
    if (d.rec_state == nullptr || d.conv_in_stash == nullptr || d.a_stash == nullptr ||
        d.b_stash == nullptr) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_v0 = tile * 4;
    const int v_base = tile_v0 + warp * 2;
    const bool do_conv = (d.conv_w != nullptr && d.conv_state != nullptr);

    if (do_conv) {
        const float* const cstate =
            d.conv_state + static_cast<int64_t>(slot.slot_id) * d.conv_slot_stride_elems;
        const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
        const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;
#pragma unroll
        for (int j = 0; j < k_gdp_r; ++j) {
            const std::size_t k_base =
                k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk;
            for (int dc = tid; dc < k_gdp_dk; dc += 64) {
                s_kh[j][0][dc] = cstate[k_base + dc];
                s_kh[j][1][dc] = cstate[static_cast<std::size_t>(channels) + k_base + dc];
                s_kh[j][2][dc] = cstate[2u * static_cast<std::size_t>(channels) + k_base + dc];
            }
            if (tid < 4) {
                const std::size_t v_ch =
                    v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv + tile_v0 +
                    tid;
                s_vh[j][tid][0] = cstate[v_ch];
                s_vh[j][tid][1] = cstate[static_cast<std::size_t>(channels) + v_ch];
                s_vh[j][tid][2] = cstate[2u * static_cast<std::size_t>(channels) + v_ch];
            }
        }
    }
    __syncthreads();

    const float neg_exp_a_val = kernels::ld_ro_weight_f32(d.neg_exp_a + hi);
    const float dt_bias_val = kernels::ld_ro_weight_f32(d.dt_bias + hi);
    float4 s[2];
    {
        const float* const st_in =
            d.rec_state + static_cast<int64_t>(slot.slot_id) * d.rec_slot_stride_elems +
            (static_cast<int64_t>(hi) * k_gdp_dv + static_cast<int64_t>(v_base)) * k_gdp_dk;
        s[0] = *reinterpret_cast<const float4*>(st_in + 4 * lane);
        s[1] = *reinterpret_cast<const float4*>(st_in + k_gdp_dk + 4 * lane);
    }

    const int offset_rows = slot.offset_rows;
    const auto* const commit_path =
        (slot_commits_dev != nullptr) ? slot_commits_dev[b_slot].path : nullptr;
    for (int step = 0; step < acc; ++step) {
        const int row =
            (commit_path != nullptr) ? (offset_rows + static_cast<int>(commit_path[step]))
                                     : (offset_rows + step);
        gdp_commit_step_warp32(
            s, s_kh, s_vh, s_k, s_v,
            static_cast<const __nv_bfloat16*>(d.conv_in_stash) +
                static_cast<std::size_t>(row) * channels,
            d.conv_w,
            static_cast<const __nv_bfloat16*>(d.a_stash) +
                static_cast<std::size_t>(row) * d.a_stride,
            static_cast<const __nv_bfloat16*>(d.b_stash) +
                static_cast<std::size_t>(row) * d.b_stride,
            hi, heads, tile_v0, neg_exp_a_val, dt_bias_val, decay_min, tid, warp, lane, do_conv);
    }

    float* const st_out =
        d.rec_state + static_cast<int64_t>(slot.slot_id) * d.rec_slot_stride_elems +
        (static_cast<int64_t>(hi) * k_gdp_dv + static_cast<int64_t>(v_base)) * k_gdp_dk;
    *reinterpret_cast<float4*>(st_out + 4 * lane) = s[0];
    *reinterpret_cast<float4*>(st_out + k_gdp_dk + 4 * lane) = s[1];
}

template <bool EmitQ8, bool NeedsSum>
__global__ void __launch_bounds__(128, 4)
gdp_mamba2_norm_gate_kernel(const __nv_bfloat16* __restrict__ o,
                            const __nv_bfloat16* __restrict__ z,
                            const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
                            int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds, int heads,
                            int v_dim, float eps) {
    kernels::pdl_wait();

    const int tok = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int head = static_cast<int>(blockIdx.y) * 4 + warp;
    if (head >= heads) return;

    const std::size_t base =
        (static_cast<std::size_t>(tok) * heads + static_cast<std::size_t>(head)) * v_dim;
    const std::size_t w_base = static_cast<std::size_t>(head) * v_dim;

    const int i0 = lane;
    const int i1 = lane + 32;
    const float o0 = gdp_load_bf16(o + base + i0);
    const float o1 = gdp_load_bf16(o + base + i1);
    const float z0 = gdp_load_bf16(z + base + i0);
    const float z1 = gdp_load_bf16(z + base + i1);
    const float u0 = o0 * (z0 / (1.0f + expf(-z0)));
    const float u1 = o1 * (z1 / (1.0f + expf(-z1)));

    const float ss = gdp_warp_sum(fmaf(u0, u0, u1 * u1));
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(k_gdp_dv)) + eps);
    const float w0 = kernels::ld_ro_weight_f32(norm_w + w_base + i0);
    const float w1 = kernels::ld_ro_weight_f32(norm_w + w_base + i1);

    const __nv_bfloat16 y0 = __float2bfloat16_rn(u0 * inv * w0);
    const __nv_bfloat16 y1 = __float2bfloat16_rn(u1 * inv * w1);
    out[base + i0] = y0;
    out[base + i1] = y1;

    if constexpr (EmitQ8) {
        const std::size_t blk0 =
            (static_cast<std::size_t>(tok) * static_cast<std::size_t>(heads) + head) * 2u;
        float d0 = 0.0f;
        float s0 = 0.0f;
        kernels::q8::quantize_f32_warp32<NeedsSum>(__bfloat162float(y0), q8_qs + blk0 * 8u, d0,
                                                   &s0, lane);
        if (lane == 0) q8_ds[blk0] = make_float2(d0, s0);

        const std::size_t blk1 = blk0 + 1u;
        float d1 = 0.0f;
        float s1 = 0.0f;
        kernels::q8::quantize_f32_warp32<NeedsSum>(__bfloat162float(y1), q8_qs + blk1 * 8u, d1,
                                                   &s1, lane);
        if (lane == 0) q8_ds[blk1] = make_float2(d1, s1);
    }

    kernels::pdl_trigger();
}

__global__ void __launch_bounds__(256, 4)
strided_slice_rows_bf16_kernel(const uint16_t* __restrict__ src, int src_stride_cols,
                               uint16_t* __restrict__ dst, int col_offset, int copy_cols,
                               int rows) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(copy_cols);
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<std::size_t>(copy_cols));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(r) * copy_cols);
    dst[idx] =
        kernels::pdl_load_gpu_relaxed_u16(src + static_cast<std::size_t>(r) * src_stride_cols +
                                          col_offset + c);
}

__global__ void __launch_bounds__(256, 4)
reorder_updates_rows_bf16_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                 int rows, int heads, int updates, int head_dim) {
    const int row_elems = heads * updates * head_dim;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(row_elems);
    if (idx >= total) return;
    const int r = static_cast<int>(idx / static_cast<std::size_t>(row_elems));
    const int rem = static_cast<int>(idx - static_cast<std::size_t>(r) * row_elems);
    const int u = rem / (heads * head_dim);
    const int rem2 = rem - u * (heads * head_dim);
    const int h = rem2 / head_dim;
    const int d = rem2 - h * head_dim;
    const std::size_t src_col = static_cast<std::size_t>((h * updates + u) * head_dim + d);
    dst[idx] =
        kernels::pdl_load_gpu_relaxed_u16(src + static_cast<std::size_t>(r) * row_elems + src_col);
}

template <bool InlineConv, bool EmitQ8, bool NeedsSum>
void dispatch_gdp_fused_one(dim3 grid, dim3 block, cudaStream_t s, bool enable_pdl,
                            const __nv_bfloat16* qkv_p, const __nv_bfloat16* a_p,
                            const __nv_bfloat16* b_p, const float* neg_exp_a, const float* dt_bias,
                            float* rec_state_f32, __nv_bfloat16* out_p, int tokens,
                            const GdpShape& shape, bool update_state,
                            const uint8_t* tree_parent_dev, const GdpFusedDecodeArgs* fused) {
    CUDA_CHECK(kernels::pdl_launch(
        gdp_decode_kernel<true, 4, InlineConv, EmitQ8, NeedsSum>, grid, block, 0, s, enable_pdl,
        qkv_p, a_p, b_p, neg_exp_a, dt_bias, rec_state_f32, out_p, tokens, shape.heads,
        shape.channels(), shape.decay_min, shape.rms_eps, update_state, tree_parent_dev,
        static_cast<const __nv_bfloat16*>(fused->z_bf16), fused->o_norm, fused->conv_w,
        fused->conv_state, fused->q8_qs, reinterpret_cast<float2*>(fused->q8_ds),
        fused->slots_dev, fused->rec_slot_stride_elems, fused->conv_slot_stride_elems));
}

}  // namespace

void gdp_decode(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                const float* neg_exp_a, const float* dt_bias, float* rec_state_f32, void* out_bf16,
                int tokens, const GdpShape& shape, bool update_state,
                const uint8_t* tree_parent_dev, Stream stream, const GdpFusedDecodeArgs* fused) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(shape.heads > 0 && shape.qk_dim == k_gdp_dk && shape.v_dim == k_gdp_dv &&
                     shape.num_updates == k_gdp_r,
                 "gdp_decode: unsupported GDP shape");
    SEPPIA_CHECK(qkv_bf16 && a_bf16 && b_bf16 && neg_exp_a && dt_bias && rec_state_f32,
                 "gdp_decode: null pointer");
    auto s = static_cast<cudaStream_t>(stream);
    const bool enable_pdl = (fused != nullptr) ? fused->enable_pdl : false;
    const bool use_fused = (fused != nullptr && fused->z_bf16 != nullptr &&
                            fused->o_norm != nullptr && out_bf16 != nullptr && tokens == 1 &&
                            tree_parent_dev == nullptr);
    if (use_fused) {
        const bool inline_conv = (fused->conv_w != nullptr && fused->conv_state != nullptr &&
                                  update_state);
        const bool emit_q8 = (fused->q8_qs != nullptr && fused->q8_ds != nullptr);
        const bool needs_sum = emit_q8 && fused->q8_needs_sum;
        const dim3 grid(static_cast<unsigned>(shape.heads));
        const dim3 block(512u);
        auto* const qkv_p = static_cast<const __nv_bfloat16*>(qkv_bf16);
        auto* const a_p = static_cast<const __nv_bfloat16*>(a_bf16);
        auto* const b_p = static_cast<const __nv_bfloat16*>(b_bf16);
        auto* const out_p = static_cast<__nv_bfloat16*>(out_bf16);
        if (inline_conv) {
            if (!emit_q8) {
                dispatch_gdp_fused_one<true, false, false>(
                    grid, block, s, enable_pdl, qkv_p, a_p, b_p, neg_exp_a, dt_bias, rec_state_f32,
                    out_p, tokens, shape, update_state, tree_parent_dev, fused);
            } else if (needs_sum) {
                dispatch_gdp_fused_one<true, true, true>(
                    grid, block, s, enable_pdl, qkv_p, a_p, b_p, neg_exp_a, dt_bias, rec_state_f32,
                    out_p, tokens, shape, update_state, tree_parent_dev, fused);
            } else {
                dispatch_gdp_fused_one<true, true, false>(
                    grid, block, s, enable_pdl, qkv_p, a_p, b_p, neg_exp_a, dt_bias, rec_state_f32,
                    out_p, tokens, shape, update_state, tree_parent_dev, fused);
            }
        } else {
            if (!emit_q8) {
                dispatch_gdp_fused_one<false, false, false>(
                    grid, block, s, enable_pdl, qkv_p, a_p, b_p, neg_exp_a, dt_bias, rec_state_f32,
                    out_p, tokens, shape, update_state, tree_parent_dev, fused);
            } else if (needs_sum) {
                dispatch_gdp_fused_one<false, true, true>(
                    grid, block, s, enable_pdl, qkv_p, a_p, b_p, neg_exp_a, dt_bias, rec_state_f32,
                    out_p, tokens, shape, update_state, tree_parent_dev, fused);
            } else {
                dispatch_gdp_fused_one<false, true, false>(
                    grid, block, s, enable_pdl, qkv_p, a_p, b_p, neg_exp_a, dt_bias, rec_state_f32,
                    out_p, tokens, shape, update_state, tree_parent_dev, fused);
            }
        }
        return;
    }

    const dim3 grid(static_cast<unsigned>(shape.heads), 16u);
    const dim3 block(64u);
    CUDA_CHECK(kernels::pdl_launch(
        gdp_decode_kernel<false, 2, false, false, false>, grid, block, 0, s, enable_pdl,
        static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16), neg_exp_a, dt_bias, rec_state_f32,
        static_cast<__nv_bfloat16*>(out_bf16), tokens, shape.heads, shape.channels(),
        shape.decay_min, shape.rms_eps, update_state, tree_parent_dev,
        static_cast<const __nv_bfloat16*>(nullptr), static_cast<const float*>(nullptr),
        static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
        static_cast<int32_t*>(nullptr), static_cast<float2*>(nullptr),
        static_cast<const kernels::SlotInput*>(nullptr), int64_t{0}, int64_t{0}));
}

void gdp_decode_slots(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                      const float* neg_exp_a, const float* dt_bias, float* rec_state_base,
                      int64_t rec_slot_stride_elems, const kernels::SlotInput* slots_dev,
                      int bucket_slots, void* out_bf16, const GdpShape& shape, bool update_state,
                      Stream stream, bool enable_pdl) {
    if (bucket_slots <= 0) return;
    SEPPIA_CHECK(shape.heads > 0 && shape.qk_dim == k_gdp_dk && shape.v_dim == k_gdp_dv &&
                     shape.num_updates == k_gdp_r,
                 "gdp_decode_slots: unsupported GDP shape");
    SEPPIA_CHECK(qkv_bf16 && a_bf16 && b_bf16 && neg_exp_a && dt_bias && rec_state_base &&
                     slots_dev,
                 "gdp_decode_slots: null pointer");
    const dim3 grid(static_cast<unsigned>(shape.heads), 16u, static_cast<unsigned>(bucket_slots));
    CUDA_CHECK(kernels::pdl_launch(
        gdp_decode_slots_kernel, grid, dim3(64u), 0, static_cast<cudaStream_t>(stream), enable_pdl,
        static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16), neg_exp_a, dt_bias, rec_state_base,
        rec_slot_stride_elems, slots_dev, static_cast<__nv_bfloat16*>(out_bf16), shape.heads,
        shape.channels(), shape.decay_min, update_state));
}

void gdp_commit_all_layers(const GdpCommitLayerDesc* descs_dev, int num_layers,
                           const kernels::TreeCommit* commit_dev, const GdpShape& shape,
                           Stream stream) {
    if (num_layers <= 0) return;
    SEPPIA_CHECK(descs_dev != nullptr && commit_dev != nullptr,
                 "gdp_commit_all_layers: null pointer");
    auto s = static_cast<cudaStream_t>(stream);
    const int channels = shape.channels();

    const dim3 rgrid(static_cast<unsigned>(shape.heads), 16u, static_cast<unsigned>(num_layers));
    gdp_commit_rec_kernel<<<rgrid, 64, 0, s>>>(descs_dev, num_layers, commit_dev, shape.heads,
                                               channels, shape.decay_min);
    CUDA_CHECK(cudaGetLastError());

    const dim3 cgrid(static_cast<unsigned>((channels + 255) / 256),
                     static_cast<unsigned>(num_layers));
    gdp_commit_conv_inplace_kernel<<<cgrid, 256, 0, s>>>(descs_dev, num_layers, commit_dev,
                                                         channels, shape.conv_k);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_commit_slots_all_layers(const GdpCommitLayerDesc* descs_dev, int num_layers,
                                 const kernels::SlotInput* slots_dev,
                                 const int32_t* slot_accepted_dev,
                                 const kernels::SlotTreeCommit* slot_commits_dev, int bucket_slots,
                                 const GdpShape& shape, Stream stream) {
    if (num_layers <= 0 || bucket_slots <= 0) return;
    SEPPIA_CHECK(descs_dev != nullptr && slots_dev != nullptr,
                 "gdp_commit_slots_all_layers: null pointer");
    auto s = static_cast<cudaStream_t>(stream);
    const int channels = shape.channels();

    const dim3 rgrid(static_cast<unsigned>(shape.heads), 16u,
                     static_cast<unsigned>(num_layers * bucket_slots));
    gdp_commit_rec_slots_kernel<<<rgrid, 64, 0, s>>>(descs_dev, num_layers, slots_dev,
                                                     slot_accepted_dev, slot_commits_dev,
                                                     bucket_slots, shape.heads, channels,
                                                     shape.decay_min);
    CUDA_CHECK(cudaGetLastError());

    const dim3 cgrid(static_cast<unsigned>((channels + 255) / 256),
                     static_cast<unsigned>(num_layers), static_cast<unsigned>(bucket_slots));
    gdp_commit_conv_slots_inplace_kernel<<<cgrid, 256, 0, s>>>(
        descs_dev, num_layers, slots_dev, slot_accepted_dev, slot_commits_dev, bucket_slots,
        channels, shape.conv_k);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_mamba2_norm_gate(const void* o_bf16, const void* z_bf16, const float* norm_w,
                          void* out_bf16, int tokens, int heads, int v_dim, float eps,
                          Stream stream, int32_t* q8_qs, float* q8_ds, bool q8_needs_sum,
                          bool enable_pdl) {
    if (tokens <= 0 || heads <= 0) return;
    SEPPIA_CHECK(v_dim == k_gdp_dv, "gdp_mamba2_norm_gate: v_dim must be 64");
    SEPPIA_CHECK(o_bf16 && z_bf16 && norm_w && out_bf16, "gdp_mamba2_norm_gate: null pointer");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((heads + 3) / 4));
    const dim3 block(128u);
    auto s = static_cast<cudaStream_t>(stream);
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    auto* const op = static_cast<const __nv_bfloat16*>(o_bf16);
    auto* const zp = static_cast<const __nv_bfloat16*>(z_bf16);
    auto* const outp = static_cast<__nv_bfloat16*>(out_bf16);
    auto* const ds2 = reinterpret_cast<float2*>(q8_ds);
    if (!emit_q8) {
        CUDA_CHECK(kernels::pdl_launch(gdp_mamba2_norm_gate_kernel<false, false>, grid, block, 0, s,
                                       enable_pdl, op, zp, norm_w, outp, q8_qs, ds2, heads, v_dim,
                                       eps));
    } else if (q8_needs_sum) {
        CUDA_CHECK(kernels::pdl_launch(gdp_mamba2_norm_gate_kernel<true, true>, grid, block, 0, s,
                                       enable_pdl, op, zp, norm_w, outp, q8_qs, ds2, heads, v_dim,
                                       eps));
    } else {
        CUDA_CHECK(kernels::pdl_launch(gdp_mamba2_norm_gate_kernel<true, false>, grid, block, 0, s,
                                       enable_pdl, op, zp, norm_w, outp, q8_qs, ds2, heads, v_dim,
                                       eps));
    }
}

void strided_slice_rows_bf16(const void* src_bf16, int src_stride_cols, void* dst_bf16,
                             int col_offset, int copy_cols, int rows, Stream stream) {
    if (rows <= 0 || copy_cols <= 0) return;
    SEPPIA_CHECK(src_bf16 != nullptr && dst_bf16 != nullptr && col_offset >= 0 &&
                     col_offset + copy_cols <= src_stride_cols,
                 "strided_slice_rows_bf16: invalid arguments");
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(copy_cols);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    strided_slice_rows_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(src_bf16), src_stride_cols, static_cast<uint16_t*>(dst_bf16),
        col_offset, copy_cols, rows);
    CUDA_CHECK(cudaGetLastError());
}

void reorder_updates_rows_bf16(const void* src_bf16, void* dst_bf16, int rows, int heads,
                               int updates, int head_dim, Stream stream) {
    if (rows <= 0 || heads <= 0 || updates <= 0 || head_dim <= 0) return;
    SEPPIA_CHECK(src_bf16 != nullptr && dst_bf16 != nullptr && src_bf16 != dst_bf16,
                 "reorder_updates_rows_bf16: invalid or aliasing pointers");
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(heads) *
                              static_cast<std::size_t>(updates) * static_cast<std::size_t>(head_dim);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    reorder_updates_rows_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(src_bf16), static_cast<uint16_t*>(dst_bf16), rows, heads,
        updates, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::nemochonk::kernels_nc
