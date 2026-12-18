#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace seppia::kernels {

inline constexpr float k_int8_sm_unit = 64.0f;

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void load_bf16x4(const uint16_t* p, float (&f)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    f[0] = bf16_lo_to_f32(u.x);
    f[1] = bf16_hi_to_f32(u.x);
    f[2] = bf16_lo_to_f32(u.y);
    f[3] = bf16_hi_to_f32(u.y);
}

__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(bf16_lo_to_f32(u.x), bf16_hi_to_f32(u.x), bf16_lo_to_f32(u.y),
                       bf16_hi_to_f32(u.y));
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    v[0] = bf16_lo_to_f32(u.x);
    v[1] = bf16_hi_to_f32(u.x);
    v[2] = bf16_lo_to_f32(u.y);
    v[3] = bf16_hi_to_f32(u.y);
}

__device__ __forceinline__ void store_bf16x4(uint16_t* p, const float (&f)[4]) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]));
}

__device__ __forceinline__ void store_bf16x4(uint16_t* p, float a, float b, float c, float d) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(a, b), pack_bf16x2(c, d));
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, float4 v) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, const float (&v)[4]) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]));
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
    out[0] = bf16_lo_to_f32(v.x);
    out[1] = bf16_hi_to_f32(v.x);
    out[2] = bf16_lo_to_f32(v.y);
    out[3] = bf16_hi_to_f32(v.y);
    out[4] = bf16_lo_to_f32(v.z);
    out[5] = bf16_hi_to_f32(v.z);
    out[6] = bf16_lo_to_f32(v.w);
    out[7] = bf16_hi_to_f32(v.w);
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float2 unpack_f16x2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

__device__ __forceinline__ void load_f16x4(const __half* p, float (&v)[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = unpack_f16x2(u.x);
    const float2 b = unpack_f16x2(u.y);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = b.x;
    v[3] = b.y;
}

__device__ __forceinline__ void store_f16x4(__half* p, const float (&v)[4]) {
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_f16x2(v[0], v[1]), pack_f16x2(v[2], v[3]));
}

__device__ __forceinline__ uint32_t clamped_f16x2(float lo, float hi) {
    return pack_f16x2(fminf(fmaxf(lo, -65504.0f), 65504.0f),
                      fminf(fmaxf(hi, -65504.0f), 65504.0f));
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t u) {
    return pack_f16x2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t u) {
    return clamped_f16x2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
}

__device__ __forceinline__ uint32_t f32_to_i8_byte(float v, float inv_s) {
    const int q = min(127, max(-127, __float2int_rn(v * inv_s)));
    return static_cast<uint32_t>(q) & 0xFFu;
}

__device__ __forceinline__ uint32_t f32x4_to_i8x4(float a, float b, float c, float d,
                                                  float inv_s) {
    return f32_to_i8_byte(a, inv_s) | (f32_to_i8_byte(b, inv_s) << 8) |
           (f32_to_i8_byte(c, inv_s) << 16) | (f32_to_i8_byte(d, inv_s) << 24);
}

// Sign-magnitude INT8 bytes masked into BF16 subnormals (|q|*2^-133); FMA by 2^127 (+ -0.0) yields exact q*2^-6.
__device__ __forceinline__ uint32_t i8_sm_lo_to_bf16x2(uint32_t word) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;"
        : "=r"(r)
        : "r"(word & 0x807F807Fu), "r"(0x7F007F00u), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ uint32_t i8_sm_hi_to_bf16x2(uint32_t word) {
    return i8_sm_lo_to_bf16x2(__funnelshift_l(word, word, 8));
}

// Unswizzles [m0|s2, m3|s0, m1|s3, m2|s1] sign-magnitude words to two's-complement int8x4; nz prevents -0 byte carry.
__device__ __forceinline__ uint32_t i8_sm_word_to_i8x4(uint32_t word) {
    const uint32_t mags = __byte_perm(word, 0u, 0x1320u) & 0x7F7F7F7Fu;
    const uint32_t nz = (mags + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t signs = __byte_perm(word, 0u, 0x2031u) & nz;
    const uint32_t sbit = signs >> 7;
    const uint32_t mask = signs | (signs - sbit);
    return (mags ^ mask) + sbit;
}

__device__ __forceinline__ void unpack_i8_sm_x16(const uint4& v, float (&out)[16]) {
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = i8_sm_lo_to_bf16x2(words[i]);
        const uint32_t hi = i8_sm_hi_to_bf16x2(words[i]);
        out[4 * i + 0] = bf16_lo_to_f32(lo);
        out[4 * i + 1] = bf16_hi_to_f32(lo);
        out[4 * i + 2] = bf16_lo_to_f32(hi);
        out[4 * i + 3] = bf16_hi_to_f32(hi);
    }
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Cody-Waite 2*pi reduction before hardware __sincosf avoids libm local-memory stack spills.
__device__ __forceinline__ void sincos_cody_waite(float angle, float& s, float& c) {
    constexpr float k_inv_two_pi = 0.15915494309189533577f;
    constexpr float k_two_pi_hi = 6.28318500518798828125f;
    constexpr float k_two_pi_lo = 3.019915982909033e-7f;
    const float turns = rintf(angle * k_inv_two_pi);
    const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
    __sincosf(rem, &s, &c);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float k_sqrt_2_over_pi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(k_sqrt_2_over_pi * fmaf(0.044715f, x * x * x, x)));
}

__device__ __forceinline__ float gelu_exact_f32(float x) {
    constexpr float k_inv_sqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + erff(x * k_inv_sqrt2));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

template <class Ptr>
__device__ __forceinline__ Ptr pick4(Ptr const (&p)[4], int t) {
    return t == 0 ? p[0] : (t == 1 ? p[1] : (t == 2 ? p[2] : p[3]));
}

template <int k_lanes>
__device__ __forceinline__ uint32_t lane_group_mask() {
    static_assert(k_lanes == 4 || k_lanes == 8 || k_lanes == 16 || k_lanes == 32);
    if constexpr (k_lanes == 32) {
        return 0xFFFFFFFFu;
    } else {
        constexpr uint32_t k_base = (1u << k_lanes) - 1u;
        return k_base << ((threadIdx.x & 31) & ~(k_lanes - 1));
    }
}

template <int k_lanes>
__device__ __forceinline__ float group_reduce_sum(float v) {
    const uint32_t mask = lane_group_mask<k_lanes>();
#pragma unroll
    for (int offset = k_lanes / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(mask, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    return group_reduce_sum<32>(v);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
    return group_reduce_sum<16>(v);
}

template <int k_n_threads = 256>
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < (k_n_threads >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if (lane == 0) smem[0] = acc;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* sm8) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) sm8[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? sm8[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) total += __shfl_xor_sync(0xFFFFFFFFu, total, off);
        if (lane == 0) sm8[0] = total;
    }
    __syncthreads();
    const float out = sm8[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* sm8,
                                                      float neg_init = -INFINITY) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) sm8[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float best = (lane < 8) ? sm8[lane] : neg_init;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
        }
        if (lane == 0) sm8[0] = best;
    }
    __syncthreads();
    const float out = sm8[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t float_order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t pack_argmax(float score, uint32_t index) {
    return (static_cast<uint64_t>(float_order_key(score)) << 32) | (0xFFFFFFFFu - index);
}

__device__ __forceinline__ uint32_t unpack_argmax_index(uint64_t packed) {
    return 0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFu);
}

__device__ __forceinline__ void fwht128(float (&x)[4], int lane) {
    const float a = x[0] + x[1];
    const float b = x[0] - x[1];
    const float c = x[2] + x[3];
    const float d = x[2] - x[3];
    x[0] = a + c;
    x[1] = b + d;
    x[2] = a - c;
    x[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool up = (lane & m) != 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, x[e], m);
            x[e] = up ? (o - x[e]) : (x[e] + o);
        }
    }
}

}  // namespace seppia::kernels
