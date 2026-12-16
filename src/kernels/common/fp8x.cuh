#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "kernels/common/arch.cuh"

namespace seppia::kernels::fp8x {

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(u)));
    return r;
#else
    // Bit-places E4M3 fields into FP16 (2^-8 scaled, subnormals preserved) and multiplies by 2^8 (0x5c00).
    const uint32_t b = ((u & 0x7Fu) << 7) | ((u & 0x80u) << 8) |
                       ((u & 0x7F00u) << 15) | ((u & 0x8000u) << 16);
    const __half2 scale = __halves2half2(__ushort_as_half(0x5C00), __ushort_as_half(0x5C00));
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&b), scale);
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t u) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    uint32_t r;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(u)));
    return r;
#else
    // Bit-places E4M3 fields into BF16 (2^-120 scaled, subnormals preserved); FMA by 2^120 (+ -0.0) is exact.
    const uint32_t w = __byte_perm(u, 0u, 0x4140u);
    const uint32_t b = ((w << 4) & 0x07F007F0u) | ((w << 8) & 0x80008000u);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(b), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t u) {
    const uint32_t h = e4m3x2_to_f16x2(u);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t u, float* out) {
    const float2 lo = e4m3x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
    const float2 hi = e4m3x2_to_f32x2(static_cast<uint16_t>(u >> 16));
    out[0] = lo.x;
    out[1] = lo.y;
    out[2] = hi.x;
    out[3] = hi.y;
}

__device__ __forceinline__ void unpack_e4m3x16(const uint4& v, float* out) {
    unpack_e4m3x4(v.x, out + 0);
    unpack_e4m3x4(v.y, out + 4);
    unpack_e4m3x4(v.z, out + 8);
    unpack_e4m3x4(v.w, out + 12);
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    const float clamped = fminf(fmaxf(x, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    // PTX packs 2nd source (%1=lo) into bits [7:0] and 1st source (%2=hi) into bits [15:8].
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(lo), "f"(hi));
    return static_cast<uint16_t>(r);
#else
    return static_cast<uint16_t>(f32_to_e4m3(lo)) |
           (static_cast<uint16_t>(f32_to_e4m3(hi)) << 8);
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    return static_cast<uint32_t>(f32x2_to_e4m3x2(a, b)) |
           (static_cast<uint32_t>(f32x2_to_e4m3x2(c, d)) << 16);
}

__device__ __forceinline__ float dot_e4m3x4_bf16(uint32_t w, uint32_t xlo, uint32_t xhi,
                                                 float acc) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    const uint32_t lo = e4m3x2_to_bf16x2(w & 0xFFFFu);
    acc = fmaf(__uint_as_float(lo << 16), __uint_as_float(xlo << 16), acc);
    acc = fmaf(__uint_as_float(lo & 0xFFFF0000u), __uint_as_float(xlo & 0xFFFF0000u), acc);
    const uint32_t hi = e4m3x2_to_bf16x2(w >> 16);
    acc = fmaf(__uint_as_float(hi << 16), __uint_as_float(xhi << 16), acc);
    acc = fmaf(__uint_as_float(hi & 0xFFFF0000u), __uint_as_float(xhi & 0xFFFF0000u), acc);
    return acc;
#else
    const float2 lo = e4m3x2_to_f32x2(static_cast<uint16_t>(w & 0xFFFFu));
    acc = fmaf(lo.x, __uint_as_float(xlo << 16), acc);
    acc = fmaf(lo.y, __uint_as_float(xlo & 0xFFFF0000u), acc);
    const float2 hi = e4m3x2_to_f32x2(static_cast<uint16_t>(w >> 16));
    acc = fmaf(hi.x, __uint_as_float(xhi << 16), acc);
    acc = fmaf(hi.y, __uint_as_float(xhi & 0xFFFF0000u), acc);
    return acc;
#endif
}

__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    const float norm = __uint_as_float((u << 20) + 0x3C000000u);
    const float sub = __uint_as_float(0x3C800000u | (u << 20)) - __uint_as_float(0x3C800000u);
    return u >= 8u ? norm : sub;
}

__device__ __forceinline__ float e4m3_round(float x) {
    return __half2float(__half(
        __nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3), __NV_E4M3)));
}

}  // namespace seppia::kernels::fp8x
