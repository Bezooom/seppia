#include "models/qwen4/kernels.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/gqa_common.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

constexpr int k_threads = 256;

using seppia::kernels::block_reduce_sum;
using seppia::kernels::load_bf16x4;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_ldg_dep_bf16;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_f32x4;
using seppia::kernels::pdl_ldg_dep_i32;
using seppia::kernels::pdl_ldg_dep_u4;
using seppia::kernels::sigmoid_f32;
using seppia::kernels::silu_f32;
using seppia::kernels::sincos_cody_waite;
using seppia::kernels::softplus_f32;
using seppia::kernels::store_bf16x4;

struct alignas(16) Bf16x8 {
    __nv_bfloat162 p0;
    __nv_bfloat162 p1;
    __nv_bfloat162 p2;
    __nv_bfloat162 p3;
};
static_assert(sizeof(Bf16x8) == 16 && alignof(Bf16x8) == 16);

__device__ __forceinline__ Bf16x8 u4_to_bf16x8(uint4 u) {
    Bf16x8 v{};
    *reinterpret_cast<uint4*>(&v) = u;
    return v;
}

__device__ __forceinline__ uint4 bf16x8_to_u4(Bf16x8 v) {
    return *reinterpret_cast<const uint4*>(&v);
}

__device__ __forceinline__ Bf16x8 ld_dep_bf16x8(const Bf16x8* p) {
    return u4_to_bf16x8(pdl_ldg_dep_u4(p));
}

inline bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ int32_t pack_q8x4(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    return static_cast<int32_t>((static_cast<uint32_t>(q0) & 0xFFu) |
                                ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                                ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                                ((static_cast<uint32_t>(q3) & 0xFFu) << 24));
}

__device__ __forceinline__ void emit_q8_1_lane4(Bf16x8 v, int32_t* dst_qs, float2* dst_ds,
                                                int sub4) {
    const float f0 = __low2float(v.p0), f1 = __high2float(v.p0);
    const float f2 = __low2float(v.p1), f3 = __high2float(v.p1);
    const float f4 = __low2float(v.p2), f5 = __high2float(v.p2);
    const float f6 = __low2float(v.p3), f7 = __high2float(v.p3);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
    const int32_t q0 = qv(f0), q1 = qv(f1), q2 = qv(f2), q3 = qv(f3);
    const int32_t q4 = qv(f4), q5 = qv(f5), q6 = qv(f6), q7 = qv(f7);
    reinterpret_cast<int2*>(dst_qs)[sub4] =
        make_int2(pack_q8x4(q0, q1, q2, q3), pack_q8x4(q4, q5, q6, q7));
    int32_t qsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    if (sub4 == 0) *dst_ds = make_float2(d, d * static_cast<float>(qsum));
}

__device__ __forceinline__ void emit_q8_1_warp32(float xf, int32_t* dst_qs, float2* dst_ds,
                                                 int lane) {
    float amax = fabsf(xf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        dst_qs[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    int32_t qsum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) *dst_ds = make_float2(d, d * static_cast<float>(qsum));
}

template <bool HasShared, bool AccumSs, bool HasCvec = false>
__device__ __forceinline__ __nv_bfloat162 combine_pair(__nv_bfloat162 h_pair, float b0, float b1,
                                                       __nv_bfloat162 s_pair, float sh_g,
                                                       float inj, float& ss, float c0 = 0.0f,
                                                       float c1 = 0.0f) {
    float a0 = b0;
    float a1 = b1;
    if constexpr (HasShared) {
        const __nv_bfloat162 sh_blk = __floats2bfloat162_rn(
            fmaf(sh_g, __low2float(s_pair), a0), fmaf(sh_g, __high2float(s_pair), a1));
        a0 = __low2float(sh_blk);
        a1 = __high2float(sh_blk);
    }
    float r0 = fmaf(inj, a0, __low2float(h_pair));
    float r1 = fmaf(inj, a1, __high2float(h_pair));
    if constexpr (HasCvec) {
        r0 += c0;
        r1 += c1;
    }
    const __nv_bfloat162 h_new = __floats2bfloat162_rn(r0, r1);
    if constexpr (AccumSs) {
        const float v0 = __low2float(h_new);
        const float v1 = __high2float(h_new);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
    }
    return h_new;
}

template <bool HasShared, bool AccumSs, bool HasCvec>
__device__ __forceinline__ Bf16x8 combine_vec8(Bf16x8 h_old, float4 b0, float4 b1, Bf16x8 s_val,
                                               float sh_g, float inj,
                                               const float4* __restrict__ cvec_dir, int tid,
                                               float& ss) {
    float4 cv0{}, cv1{};
    if constexpr (HasCvec) {
        const std::size_t cv4_off = static_cast<std::size_t>(tid) * 2;
        cv0 = seppia::kernels::ld_ro_weight_f32x4(cvec_dir + cv4_off);
        cv1 = seppia::kernels::ld_ro_weight_f32x4(cvec_dir + cv4_off + 1);
    }
    Bf16x8 h_new{};
    h_new.p0 = combine_pair<HasShared, AccumSs, HasCvec>(h_old.p0, b0.x, b0.y, s_val.p0, sh_g, inj,
                                                         ss, cv0.x, cv0.y);
    h_new.p1 = combine_pair<HasShared, AccumSs, HasCvec>(h_old.p1, b0.z, b0.w, s_val.p1, sh_g, inj,
                                                         ss, cv0.z, cv0.w);
    h_new.p2 = combine_pair<HasShared, AccumSs, HasCvec>(h_old.p2, b1.x, b1.y, s_val.p2, sh_g, inj,
                                                         ss, cv1.x, cv1.y);
    h_new.p3 = combine_pair<HasShared, AccumSs, HasCvec>(h_old.p3, b1.z, b1.w, s_val.p3, sh_g, inj,
                                                         ss, cv1.z, cv1.w);
    return h_new;
}

template <class VecT>
__global__ void __launch_bounds__(k_threads)
broadcast_hc_init_kernel(const VecT* __restrict__ embed, VecT* __restrict__ hc_state, int tokens,
                         int width, int hc_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * width;
    if (idx >= total) return;
    const std::size_t d = idx % static_cast<std::size_t>(width);
    const std::size_t t = idx / (static_cast<std::size_t>(hc_count) * width);
    seppia::kernels::pdl_wait();
    hc_state[idx] = embed[t * static_cast<std::size_t>(width) + d];
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_vec8_kernel(const Bf16x8* x, const float4* __restrict__ w,
                                  Bf16x8* out, int groups, int group_dim, float eps,
                                  int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = group_dim >> 3;
    const std::size_t row_off = static_cast<std::size_t>(tg) * n_vec + tid;

    float4 w0{}, w1{};
    if (tid < n_vec) {
        const std::size_t w4_off = (static_cast<std::size_t>(g) * n_vec + tid) * 2;
        w0 = seppia::kernels::ld_ro_weight_f32x4(w + w4_off);
        w1 = seppia::kernels::ld_ro_weight_f32x4(w + w4_off + 1);
    }

    seppia::kernels::pdl_wait();
    Bf16x8 xv{};
    float ss = 0.0f;
    if (tid < n_vec) {
        xv = x[row_off];
        const float v0 = __low2float(xv.p0);
        const float v1 = __high2float(xv.p0);
        const float v2 = __low2float(xv.p1);
        const float v3 = __high2float(xv.p1);
        const float v4 = __low2float(xv.p2);
        const float v5 = __high2float(xv.p2);
        const float v6 = __low2float(xv.p3);
        const float v7 = __high2float(xv.p3);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
        ss = fmaf(v2, v2, ss);
        ss = fmaf(v3, v3, ss);
        ss = fmaf(v4, v4, ss);
        ss = fmaf(v5, v5, ss);
        ss = fmaf(v6, v6, ss);
        ss = fmaf(v7, v7, ss);
    }

    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    if (tid < n_vec) {
        Bf16x8 yv{};
        yv.p0 = __floats2bfloat162_rn(__low2float(xv.p0) * inv_rms * w0.x,
                                      __high2float(xv.p0) * inv_rms * w0.y);
        yv.p1 = __floats2bfloat162_rn(__low2float(xv.p1) * inv_rms * w0.z,
                                      __high2float(xv.p1) * inv_rms * w0.w);
        yv.p2 = __floats2bfloat162_rn(__low2float(xv.p2) * inv_rms * w1.x,
                                      __high2float(xv.p2) * inv_rms * w1.y);
        yv.p3 = __floats2bfloat162_rn(__low2float(xv.p3) * inv_rms * w1.z,
                                      __high2float(xv.p3) * inv_rms * w1.w);
        out[row_off] = yv;
        if (q8_qs != nullptr) {
            const std::size_t blk =
                static_cast<std::size_t>(tg) * static_cast<std::size_t>(n_vec >> 2) +
                static_cast<std::size_t>(tid >> 2);
            emit_q8_1_lane4(yv, q8_qs + blk * 8, q8_ds + blk, tid & 3);
        }
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_kernel(const __nv_bfloat16* x, const float* __restrict__ w,
                             __nv_bfloat16* out, int groups, int group_dim,
                             float eps) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const std::size_t row_off = static_cast<std::size_t>(tg) * group_dim;
    const std::size_t w_off = static_cast<std::size_t>(g) * group_dim;

    seppia::kernels::pdl_wait();
    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        out[row_off + d] = __float2bfloat16_rn(v * inv_rms * w[w_off + d]);
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
hc_silu_div_and_inject_kernel(const __nv_bfloat16* __restrict__ src,
                              const __nv_bfloat16* __restrict__ raw_inject,
                              __nv_bfloat16* __restrict__ lo_out, float* __restrict__ inject_out,
                              int lo_dim, int hc_count, bool merged_inject,
                              int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int src_stride = merged_inject ? (lo_dim + hc_count) : lo_dim;
    const std::size_t src_row = static_cast<std::size_t>(t) * src_stride;
    const std::size_t lo_row = static_cast<std::size_t>(t) * lo_dim;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    seppia::kernels::pdl_wait();
    if (q8_qs != nullptr && lo_dim == k_threads) {
        const float v = __bfloat162float(src[src_row + tid]) * inv_hc;
        const __nv_bfloat16 bf = __float2bfloat16_rn(silu_f32(v));
        lo_out[lo_row + tid] = bf;
        const std::size_t blk = static_cast<std::size_t>(t) * 8 + static_cast<std::size_t>(tid >> 5);
        emit_q8_1_warp32(__bfloat162float(bf), q8_qs + blk * 8, q8_ds + blk, tid & 31);
    } else {
        for (int c = tid; c < lo_dim; c += k_threads) {
            const float v = __bfloat162float(src[src_row + c]) * inv_hc;
            lo_out[lo_row + c] = __float2bfloat16_rn(silu_f32(v));
        }
    }
    if (inject_out != nullptr && (merged_inject || raw_inject != nullptr)) {
        const __nv_bfloat16* const inj_src =
            merged_inject ? (src + src_row + lo_dim)
                          : (raw_inject + static_cast<std::size_t>(t) * hc_count);
        for (int j = tid; j < hc_count; j += k_threads) {
            const float v = __bfloat162float(inj_src[j]) * inv_hc;
            inject_out[static_cast<std::size_t>(t) * hc_count + j] = 2.0f * sigmoid_f32(v);
        }
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(64)
hc_pre_mix_wide_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                       __nv_bfloat16* __restrict__ mixed, int hidden, int hc_count,
                       __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                       int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
                            static_cast<std::size_t>(d);
    const std::size_t base =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(hc_count) *
            static_cast<std::size_t>(hidden) +
        static_cast<std::size_t>(d);
    seppia::kernels::pdl_wait();
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * static_cast<std::size_t>(hidden);
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(d);
        taps[tap_off] = out;
    }
    if (q8_qs != nullptr) {
        const std::size_t blk = idx >> 5;
        emit_q8_1_warp32(__bfloat162float(out), q8_qs + blk * 8, q8_ds + blk,
                         static_cast<int>(threadIdx.x) & 31);
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_prefill_hc4_kernel(const Bf16x8* __restrict__ xn, const Bf16x8* __restrict__ gate,
                              Bf16x8* __restrict__ mixed, int n_vec, Bf16x8* __restrict__ taps,
                              int num_taps, int tap_slot) {
    const int vd = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (vd >= n_vec) return;
    const int t = static_cast<int>(blockIdx.y);
    const std::size_t nv = static_cast<std::size_t>(n_vec);
    const std::size_t base = static_cast<std::size_t>(t) * 4u * nv + static_cast<std::size_t>(vd);
    const uint64_t pol_first = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * nv;
        const Bf16x8 xv = u4_to_bf16x8(
            seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(xn + off, pol_first));
        const Bf16x8 gv = u4_to_bf16x8(
            seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(gate + off,
                                                                              pol_first));
        a0 = fmaf(__low2float(xv.p0), sigmoid_f32(__low2float(gv.p0)), a0);
        a1 = fmaf(__high2float(xv.p0), sigmoid_f32(__high2float(gv.p0)), a1);
        a2 = fmaf(__low2float(xv.p1), sigmoid_f32(__low2float(gv.p1)), a2);
        a3 = fmaf(__high2float(xv.p1), sigmoid_f32(__high2float(gv.p1)), a3);
        a4 = fmaf(__low2float(xv.p2), sigmoid_f32(__low2float(gv.p2)), a4);
        a5 = fmaf(__high2float(xv.p2), sigmoid_f32(__high2float(gv.p2)), a5);
        a6 = fmaf(__low2float(xv.p3), sigmoid_f32(__low2float(gv.p3)), a6);
        a7 = fmaf(__high2float(xv.p3), sigmoid_f32(__high2float(gv.p3)), a7);
    }

    Bf16x8 out{};
    out.p0 = __floats2bfloat162_rn(a0 * 0.25f, a1 * 0.25f);
    out.p1 = __floats2bfloat162_rn(a2 * 0.25f, a3 * 0.25f);
    out.p2 = __floats2bfloat162_rn(a4 * 0.25f, a5 * 0.25f);
    out.p3 = __floats2bfloat162_rn(a6 * 0.25f, a7 * 0.25f);
    const std::size_t idx = static_cast<std::size_t>(t) * nv + static_cast<std::size_t>(vd);
    seppia::kernels::l2::st16<seppia::kernels::l2::Evict::none>(mixed + idx, bf16x8_to_u4(out), 0);
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                nv +
            static_cast<std::size_t>(vd);
        seppia::kernels::l2::st16<seppia::kernels::l2::Evict::first>(
            taps + tap_off, bf16x8_to_u4(out), pol_first);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_vec8_kernel(const Bf16x8* __restrict__ xn, const Bf16x8* __restrict__ gate,
                       Bf16x8* __restrict__ mixed, int tokens, int n_vec, int hc_count,
                       Bf16x8* __restrict__ taps, int num_taps, int tap_slot,
                       int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * n_vec;
    if (idx >= total) return;
    const std::size_t t = idx / static_cast<std::size_t>(n_vec);
    const std::size_t vd = idx - t * static_cast<std::size_t>(n_vec);
    const std::size_t base = t * static_cast<std::size_t>(hc_count) * n_vec + vd;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * n_vec;
        const Bf16x8 xv = xn[off];
        const Bf16x8 gv = gate[off];
        a0 = fmaf(__low2float(xv.p0), sigmoid_f32(__low2float(gv.p0)), a0);
        a1 = fmaf(__high2float(xv.p0), sigmoid_f32(__high2float(gv.p0)), a1);
        a2 = fmaf(__low2float(xv.p1), sigmoid_f32(__low2float(gv.p1)), a2);
        a3 = fmaf(__high2float(xv.p1), sigmoid_f32(__high2float(gv.p1)), a3);
        a4 = fmaf(__low2float(xv.p2), sigmoid_f32(__low2float(gv.p2)), a4);
        a5 = fmaf(__high2float(xv.p2), sigmoid_f32(__high2float(gv.p2)), a5);
        a6 = fmaf(__low2float(xv.p3), sigmoid_f32(__low2float(gv.p3)), a6);
        a7 = fmaf(__high2float(xv.p3), sigmoid_f32(__high2float(gv.p3)), a7);
    }
    const float hc_f = static_cast<float>(hc_count);
    Bf16x8 out{};
    out.p0 = __floats2bfloat162_rn(a0 / hc_f, a1 / hc_f);
    out.p1 = __floats2bfloat162_rn(a2 / hc_f, a3 / hc_f);
    out.p2 = __floats2bfloat162_rn(a4 / hc_f, a5 / hc_f);
    out.p3 = __floats2bfloat162_rn(a6 / hc_f, a7 / hc_f);
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (t * static_cast<std::size_t>(num_taps) + static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(n_vec) +
            vd;
        taps[tap_off] = out;
    }
    if (q8_qs != nullptr) {
        const std::size_t blk = idx >> 2;
        emit_q8_1_lane4(out, q8_qs + blk * 8, q8_ds + blk, static_cast<int>(threadIdx.x) & 3);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                  __nv_bfloat16* __restrict__ mixed, int tokens, int hidden, int hc_count,
                  __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx - static_cast<std::size_t>(t) * hidden);
    const std::size_t base = static_cast<std::size_t>(t) * hc_count * hidden + d;
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * hidden;
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(d);
        taps[tap_off] = out;
    }
}

__device__ __forceinline__ float block_reduce_sum_fast_256(float v, float* smem) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    return (smem[0] + smem[1]) + (smem[2] + smem[3]) + (smem[4] + smem[5]) + (smem[6] + smem[7]);
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, bool FromSlots = false,
          bool HasCvec = false, bool EvictHcState = false, int StreamsPerCta = 1>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_threads, 2)
#else
__global__ void __launch_bounds__(k_threads)
#endif
hc_post_combine_vec8_kernel(Bf16x8* __restrict__ hc_state, const float4* __restrict__ block_f32,
                            const Bf16x8* __restrict__ block_bf16,
                            const Bf16x8* __restrict__ shared_out,
                            const __nv_bfloat16* __restrict__ shared_gate_logit,
                            const float* __restrict__ inject_w,
                            const float4* __restrict__ next_norm_w,
                            Bf16x8* __restrict__ hc_norm_out, int hidden, int hc_count, float eps,
                            int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
                            const float4* __restrict__ cvec_dir = nullptr,
                            const int32_t* __restrict__ slot_idx = nullptr, int top_k = 0,
                            int experts = 0) {
    static_assert(StreamsPerCta == 1 || StreamsPerCta == 2 || StreamsPerCta == 4);
    const int groups_per_tok = hc_count / StreamsPerCta;
    const int bid = static_cast<int>(blockIdx.x);
    const int t = bid / groups_per_tok;
    const int c0 = (bid - t * groups_per_tok) * StreamsPerCta;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = hidden >> 3;
    const std::size_t blk_vec_off = static_cast<std::size_t>(t) * n_vec + tid;

    float4 w0_single{}, w1_single{};
    if constexpr (WithNorm && StreamsPerCta == 1) {
        if (tid < n_vec) {
            const std::size_t w4_off = (static_cast<std::size_t>(c0) * n_vec + tid) * 2;
            w0_single = seppia::kernels::ld_ro_weight_f32x4(next_norm_w + w4_off);
            w1_single = seppia::kernels::ld_ro_weight_f32x4(next_norm_w + w4_off + 1);
        }
    }

    seppia::kernels::pdl_wait();
    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(pdl_ldg_dep_bf16(shared_gate_logit + t)));
    }

    uint32_t vmask = 0u;
    if constexpr (FromSlots) {
        if constexpr (StreamsPerCta == 1) {
            if (top_k <= 32) {
                const int lane = tid & 31;
                const bool ok =
                    (lane < top_k) &&
                    (static_cast<unsigned>(pdl_ldg_dep_i32(slot_idx + t * top_k + lane)) <
                     static_cast<unsigned>(experts));
                vmask = __ballot_sync(0xFFFFFFFFu, ok);
            }
        } else {
            __shared__ uint32_t s_vmask;
            if (top_k <= 32) {
                if (tid < 32) {
                    const bool ok =
                        (tid < top_k) &&
                        (static_cast<unsigned>(pdl_ldg_dep_i32(slot_idx + t * top_k + tid)) <
                         static_cast<unsigned>(experts));
                    const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
                    if (tid == 0) s_vmask = m;
                }
                __syncthreads();
                vmask = s_vmask;
            }
        }
    }

    float4 b0{0.0f, 0.0f, 0.0f, 0.0f};
    float4 b1{0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < n_vec) {
        if constexpr (FromSlots) {
            const int slot_base = t * top_k;
            const std::size_t row_f4 = static_cast<std::size_t>(n_vec) * 2;
            const std::size_t col_f4 = static_cast<std::size_t>(tid) * 2;
            if (top_k == 8 && vmask == 0xFFu) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const std::size_t f4_off =
                        static_cast<std::size_t>(slot_base + k) * row_f4 + col_f4;
                    const float4 s0 = pdl_ldg_dep_f32x4(block_f32 + f4_off);
                    const float4 s1 = pdl_ldg_dep_f32x4(block_f32 + f4_off + 1);
                    b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
                    b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
                }
            } else {
                for (int k = 0; k < top_k; ++k) {
                    const bool valid =
                        (top_k <= 32)
                            ? (((vmask >> k) & 1u) != 0u)
                            : (static_cast<unsigned>(pdl_ldg_dep_i32(slot_idx + slot_base + k)) <
                               static_cast<unsigned>(experts));
                    if (valid) {
                        const std::size_t f4_off =
                            static_cast<std::size_t>(slot_base + k) * row_f4 + col_f4;
                        const float4 s0 = pdl_ldg_dep_f32x4(block_f32 + f4_off);
                        const float4 s1 = pdl_ldg_dep_f32x4(block_f32 + f4_off + 1);
                        b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
                        b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
                    }
                }
            }
        } else if constexpr (BlockIsF32) {
            const std::size_t f4_off = blk_vec_off * 2;
            b0 = pdl_ldg_dep_f32x4(block_f32 + f4_off);
            b1 = pdl_ldg_dep_f32x4(block_f32 + f4_off + 1);
        } else {
            const Bf16x8 b = ld_dep_bf16x8(block_bf16 + blk_vec_off);
            b0 = make_float4(__low2float(b.p0), __high2float(b.p0),
                             __low2float(b.p1), __high2float(b.p1));
            b1 = make_float4(__low2float(b.p2), __high2float(b.p2),
                             __low2float(b.p3), __high2float(b.p3));
        }
        if constexpr (HasShared) {
            const Bf16x8 s_val = ld_dep_bf16x8(shared_out + blk_vec_off);
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val.p0), b0.x), fmaf(sh_g, __high2float(s_val.p0), b0.y));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val.p1), b0.z), fmaf(sh_g, __high2float(s_val.p1), b0.w));
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val.p2), b1.x), fmaf(sh_g, __high2float(s_val.p2), b1.y));
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val.p3), b1.z), fmaf(sh_g, __high2float(s_val.p3), b1.w));
            b0 = make_float4(__low2float(p0), __high2float(p0), __low2float(p1), __high2float(p1));
            b1 = make_float4(__low2float(p2), __high2float(p2), __low2float(p3), __high2float(p3));
        }
    }

    __shared__ float smem[k_threads >> 5];
    uint64_t pol_first = 0;
    if constexpr (EvictHcState) {
        pol_first = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();
    }

#pragma unroll 1
    for (int s = 0; s < StreamsPerCta; ++s) {
        const int c = c0 + s;
        const int tc = t * hc_count + c;
        const std::size_t hc_vec_off = static_cast<std::size_t>(tc) * n_vec + tid;
        float4 w0{}, w1{};
        if constexpr (WithNorm) {
            if constexpr (StreamsPerCta == 1) {
                w0 = w0_single;
                w1 = w1_single;
            } else if (tid < n_vec) {
                const std::size_t w4_off = (static_cast<std::size_t>(c) * n_vec + tid) * 2;
                w0 = seppia::kernels::ld_ro_weight_f32x4(next_norm_w + w4_off);
                w1 = seppia::kernels::ld_ro_weight_f32x4(next_norm_w + w4_off + 1);
            }
        }
        const float inj = pdl_ldg_dep_f32(inject_w + tc);
        Bf16x8 h_new{};
        float ss = 0.0f;
        if (tid < n_vec) {
            Bf16x8 h_old{};
            if constexpr (EvictHcState) {
                h_old = u4_to_bf16x8(seppia::kernels::l2::ld_kv<seppia::kernels::l2::Evict::first>(
                    hc_state + hc_vec_off, pol_first));
            } else {
                h_old = hc_state[hc_vec_off];
            }
            h_new = combine_vec8<false, WithNorm, HasCvec>(h_old, b0, b1, Bf16x8{}, 0.0f, inj,
                                                           cvec_dir, tid, ss);
            if constexpr (EvictHcState) {
                seppia::kernels::l2::st16<seppia::kernels::l2::Evict::first>(
                    hc_state + hc_vec_off, bf16x8_to_u4(h_new), pol_first);
            } else {
                hc_state[hc_vec_off] = h_new;
            }
        }
        if constexpr (WithNorm) {
            if constexpr (StreamsPerCta > 1) {
                if (s > 0) __syncthreads();
            }
            const float inv_rms =
                rsqrtf(block_reduce_sum_fast_256(ss, smem) / static_cast<float>(hidden) + eps);
            if (tid < n_vec) {
                Bf16x8 normed{};
                normed.p0 = __floats2bfloat162_rn(__low2float(h_new.p0) * inv_rms * w0.x,
                                                  __high2float(h_new.p0) * inv_rms * w0.y);
                normed.p1 = __floats2bfloat162_rn(__low2float(h_new.p1) * inv_rms * w0.z,
                                                  __high2float(h_new.p1) * inv_rms * w0.w);
                normed.p2 = __floats2bfloat162_rn(__low2float(h_new.p2) * inv_rms * w1.x,
                                                  __high2float(h_new.p2) * inv_rms * w1.y);
                normed.p3 = __floats2bfloat162_rn(__low2float(h_new.p3) * inv_rms * w1.z,
                                                  __high2float(h_new.p3) * inv_rms * w1.w);
                seppia::kernels::l2::st16<seppia::kernels::l2::Evict::none>(
                    hc_norm_out + hc_vec_off, bf16x8_to_u4(normed), 0);
                if (q8_qs != nullptr) {
                    const std::size_t blk =
                        static_cast<std::size_t>(tc) * static_cast<std::size_t>(n_vec >> 2) +
                        static_cast<std::size_t>(tid >> 2);
                    emit_q8_1_lane4(normed, q8_qs + blk * 8, q8_ds + blk, tid & 3);
                }
            }
        }
    }
    seppia::kernels::pdl_trigger();
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, bool FromSlots = false,
          bool HasCvec = false>
__global__ void __launch_bounds__(k_threads)
hc_post_combine_scalar_kernel(__nv_bfloat16* __restrict__ hc_state,
                              const float* __restrict__ block_f32,
                              const __nv_bfloat16* __restrict__ block_bf16,
                              const __nv_bfloat16* __restrict__ shared_out,
                              const __nv_bfloat16* __restrict__ shared_gate_logit,
                              const float* __restrict__ inject_w,
                              const float* __restrict__ next_norm_w,
                              __nv_bfloat16* __restrict__ hc_norm_out, int hidden, int hc_count,
                              float eps, const float* __restrict__ cvec_dir = nullptr,
                              const int32_t* __restrict__ slot_idx = nullptr, int top_k = 0,
                              int experts = 0) {
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const int c = tc - t * hc_count;
    const std::size_t hc_row = static_cast<std::size_t>(tc) * hidden;
    const std::size_t blk_row = static_cast<std::size_t>(t) * hidden;
    seppia::kernels::pdl_wait();
    const float inj = inject_w[tc];
    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    }

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        float blk = 0.0f;
        if constexpr (FromSlots) {
            const int slot_base = t * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int e = slot_idx[slot_base + k];
                if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
                    blk += block_f32[static_cast<std::size_t>(slot_base + k) * hidden + d];
                }
            }
        } else {
            blk = BlockIsF32 ? block_f32[blk_row + d] : __bfloat162float(block_bf16[blk_row + d]);
        }
        if constexpr (HasShared) {
            blk = __bfloat162float(
                __float2bfloat16_rn(fmaf(sh_g, __bfloat162float(shared_out[blk_row + d]), blk)));
        }
        const float res = __bfloat162float(hc_state[hc_row + d]);
        float val = fmaf(inj, blk, res);
        if constexpr (HasCvec) {
            val += cvec_dir[d];
        }
        const __nv_bfloat16 h_new = __float2bfloat16_rn(val);
        hc_state[hc_row + d] = h_new;
        if constexpr (WithNorm) {
            const float v = __bfloat162float(h_new);
            ss = fmaf(v, v, ss);
        }
    }

    if constexpr (WithNorm) {
        __shared__ float smem[k_threads >> 5];
        const float inv_rms =
            rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(hidden) + eps);
        const std::size_t w_off = static_cast<std::size_t>(c) * hidden;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
            const float v = __bfloat162float(hc_state[hc_row + d]);
            hc_norm_out[hc_row + d] = __float2bfloat16_rn(v * inv_rms * next_norm_w[w_off + d]);
        }
    }
    seppia::kernels::pdl_trigger();
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, bool FromSlots, bool HasCvec,
          bool EvictHcState, int StreamsPerCta>
void launch_hc_post_combine_vec8(__nv_bfloat16* hc_state, const float* block_f32,
                                 const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                                 const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                                 const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                                 int hidden, int hc_count, float eps, bool use_pdl, bool emit_q8,
                                 int32_t* q8_qs, float* q8_ds, const float* cvec_dir,
                                 const int32_t* slot_idx, int top_k, int experts,
                                 cudaStream_t stream) {
    const unsigned vec_grid = static_cast<unsigned>(tokens * (hc_count / StreamsPerCta));
    CUDA_CHECK(seppia::kernels::pdl_launch(
        hc_post_combine_vec8_kernel<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec,
                                    EvictHcState, StreamsPerCta>,
        dim3(vec_grid), dim3(k_threads), 0, stream, use_pdl,
        reinterpret_cast<Bf16x8*>(hc_state), reinterpret_cast<const float4*>(block_f32),
        reinterpret_cast<const Bf16x8*>(block_bf16), reinterpret_cast<const Bf16x8*>(shared_out),
        shared_gate_logit, inject_w, reinterpret_cast<const float4*>(next_norm_w),
        reinterpret_cast<Bf16x8*>(hc_norm_out), hidden, hc_count, eps,
        emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr,
        reinterpret_cast<const float4*>(cvec_dir), slot_idx, top_k, experts));
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, bool FromSlots = false,
          bool HasCvec = false>
bool launch_hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                            const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                            const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                            const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                            int hidden, int hc_count, float eps, cudaStream_t stream,
                            int32_t* q8_qs, float* q8_ds, const float* cvec_dir = nullptr,
                            const int32_t* slot_idx = nullptr, int top_k = 0, int experts = 0) {
    const unsigned grid = static_cast<unsigned>(tokens * hc_count);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    const bool aligned =
        is_aligned_16(hc_state) &&
        (!(BlockIsF32 || FromSlots) || is_aligned_16(block_f32)) &&
        ((BlockIsF32 || FromSlots) || is_aligned_16(block_bf16)) &&
        (!HasShared || is_aligned_16(shared_out)) &&
        (!WithNorm || (is_aligned_16(next_norm_w) && is_aligned_16(hc_norm_out))) &&
        (!HasCvec || is_aligned_16(cvec_dir));
    if (hidden > 0 && hidden <= 8 * k_threads && (hidden & 7) == 0 && aligned) {
        const bool emit_q8 = WithNorm && (q8_qs != nullptr) && (q8_ds != nullptr) &&
                             ((hidden & 255) == 0);
        if constexpr (FromSlots) {
            if (hc_count == 4 && tokens >= 128) {
                launch_hc_post_combine_vec8<HasShared, BlockIsF32, WithNorm, true, HasCvec, false,
                                            4>(
                    hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                    next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, use_pdl, emit_q8,
                    q8_qs, q8_ds, cvec_dir, slot_idx, top_k, experts, stream);
                return emit_q8;
            }
            if (hc_count == 4 && tokens >= 64) {
                launch_hc_post_combine_vec8<HasShared, BlockIsF32, WithNorm, true, HasCvec, false,
                                            2>(
                    hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                    next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, use_pdl, emit_q8,
                    q8_qs, q8_ds, cvec_dir, slot_idx, top_k, experts, stream);
                return emit_q8;
            }
        } else if (tokens >= 64) {
            launch_hc_post_combine_vec8<HasShared, BlockIsF32, WithNorm, false, HasCvec, true, 1>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, use_pdl, emit_q8, q8_qs,
                q8_ds, cvec_dir, slot_idx, top_k, experts, stream);
            return emit_q8;
        }
        launch_hc_post_combine_vec8<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec, false, 1>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, use_pdl, emit_q8, q8_qs, q8_ds, cvec_dir,
            slot_idx, top_k, experts, stream);
        return emit_q8;
    }
    CUDA_CHECK(seppia::kernels::pdl_launch(
        hc_post_combine_scalar_kernel<HasShared, BlockIsF32, WithNorm, FromSlots, HasCvec>,
        dim3(grid), dim3(k_threads), 0, stream, use_pdl, hc_state, block_f32, block_bf16,
        shared_out, shared_gate_logit, inject_w, next_norm_w, hc_norm_out, hidden, hc_count, eps,
        cvec_dir, slot_idx, top_k, experts));
    return false;
}

template <bool HasShared, bool BlockIsF32, bool FromSlots = false>
bool dispatch_hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                              const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                              const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                              const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                              int hidden, int hc_count, float eps, cudaStream_t stream,
                              int32_t* q8_qs, float* q8_ds, const float* cvec_dir,
                              bool with_norm, const int32_t* slot_idx = nullptr, int top_k = 0,
                              int experts = 0) {
    if (cvec_dir != nullptr) {
        if (with_norm) {
            return launch_hc_post_combine<HasShared, BlockIsF32, true, FromSlots, true>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds,
                cvec_dir, slot_idx, top_k, experts);
        }
        return launch_hc_post_combine<HasShared, BlockIsF32, false, FromSlots, true>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, slot_idx,
            top_k, experts);
    }
    if (with_norm) {
        return launch_hc_post_combine<HasShared, BlockIsF32, true, FromSlots, false>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, nullptr, slot_idx,
            top_k, experts);
    }
    return launch_hc_post_combine<HasShared, BlockIsF32, false, FromSlots, false>(
        hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
        hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, nullptr, slot_idx, top_k,
        experts);
}

__global__ void __launch_bounds__(k_threads)
q_extract_rmsnorm_kernel(const __nv_bfloat16* __restrict__ qg, const float* __restrict__ q_norm_w,
                         __nv_bfloat16* __restrict__ q_out, int head_dim, float eps) {
    __shared__ float smem[k_threads >> 5];
    const int th = static_cast<int>(blockIdx.x);
    const std::size_t src_off = static_cast<std::size_t>(th) * (2 * head_dim);
    const std::size_t dst_off = static_cast<std::size_t>(th) * head_dim;
    const int tid = static_cast<int>(threadIdx.x);

    if (head_dim <= k_threads) {
        const float v = (tid < head_dim) ? __bfloat162float(qg[src_off + tid]) : 0.0f;
        const float inv_rms =
            rsqrtf(block_reduce_sum(v * v, smem) / static_cast<float>(head_dim) + eps);
        if (tid < head_dim) {
            q_out[dst_off + tid] = __float2bfloat16_rn(v * inv_rms * q_norm_w[tid]);
        }
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(head_dim) + eps);
    for (int d = tid; d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        q_out[dst_off + d] = __float2bfloat16_rn(v * inv_rms * q_norm_w[d]);
    }
}

template <class VecT>
__global__ void __launch_bounds__(k_threads)
split_cols_kernel(const VecT* __restrict__ src, VecT* __restrict__ dst_a, VecT* __restrict__ dst_b,
                  int tokens, int width_a, int width_b) {
    const int stride = width_a + width_b;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < width_a) dst_a[static_cast<std::size_t>(t) * width_a + c] = src[idx];
    else dst_b[static_cast<std::size_t>(t) * width_b + (c - width_a)] = src[idx];
}

template <class VecT>
__global__ void __launch_bounds__(k_threads)
split_qkv_kernel(const VecT* __restrict__ src, VecT* __restrict__ dst_q, VecT* __restrict__ dst_k,
                 VecT* __restrict__ dst_v, int tokens, int width_q, int width_k, int width_v) {
    const int stride = width_q + width_k + width_v;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < width_q) dst_q[static_cast<std::size_t>(t) * width_q + c] = src[idx];
    else if (c < width_q + width_k) {
        dst_k[static_cast<std::size_t>(t) * width_k + (c - width_q)] = src[idx];
    } else {
        dst_v[static_cast<std::size_t>(t) * width_v + (c - width_q - width_k)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
ple_gate_value_kernel(const __nv_bfloat16* __restrict__ key_normed,
                      const __nv_bfloat16* __restrict__ query_normed,
                      const __nv_bfloat16* __restrict__ value,
                      __nv_bfloat16* __restrict__ gated_out, int hc_count, int hidden,
                      float inv_sqrt_hidden) {
    __shared__ float smem[k_threads >> 5];
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const std::size_t hc_off = static_cast<std::size_t>(tc) * hidden;
    const std::size_t v_off = static_cast<std::size_t>(t) * hidden;

    seppia::kernels::pdl_wait();
    float dot = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        dot = fmaf(__bfloat162float(key_normed[hc_off + d]),
                   __bfloat162float(query_normed[hc_off + d]), dot);
    }
    const float s = block_reduce_sum(dot, smem) * inv_sqrt_hidden;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sg = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = sigmoid_f32(sg * mag);

    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        gated_out[hc_off + d] = __float2bfloat16_rn(__bfloat162float(value[v_off + d]) * g);
    }
    seppia::kernels::pdl_trigger();
}

// Explicit 9-slot register shift avoids dynamic local-array indexing (zero spills on K=4, D=3).
__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_kernel(const __nv_bfloat16* __restrict__ x_norm,
                             const __nv_bfloat16* __restrict__ gated_val,
                             const float* __restrict__ conv_w, const float* state_in,
                             float* state_out, __nv_bfloat16* __restrict__ hc_state,
                             int tokens, int channels, float* __restrict__ state_snapshots,
                             int commit_tokens, int eff_snap) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    float s0 = state_in ? state_in[0 * C + c] : 0.0f;
    float s1 = state_in ? state_in[1 * C + c] : 0.0f;
    float s2 = state_in ? state_in[2 * C + c] : 0.0f;
    float s3 = state_in ? state_in[3 * C + c] : 0.0f;
    float s4 = state_in ? state_in[4 * C + c] : 0.0f;
    float s5 = state_in ? state_in[5 * C + c] : 0.0f;
    float s6 = state_in ? state_in[6 * C + c] : 0.0f;
    float s7 = state_in ? state_in[7 * C + c] : 0.0f;
    float s8 = state_in ? state_in[8 * C + c] : 0.0f;

    const int commit_at = (commit_tokens >= 0 && commit_tokens <= tokens) ? commit_tokens : tokens;
    seppia::kernels::pdl_wait();
    if (commit_at == 0 && state_out != nullptr && state_out != state_in) {
        state_out[0 * C + c] = s0;
        state_out[1 * C + c] = s1;
        state_out[2 * C + c] = s2;
        state_out[3 * C + c] = s3;
        state_out[4 * C + c] = s4;
        state_out[5 * C + c] = s5;
        state_out[6 * C + c] = s6;
        state_out[7 * C + c] = s7;
        state_out[8 * C + c] = s8;
    }

    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const float xt = __bfloat162float(x_norm[off]);
        const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = s4;
        s4 = s5;
        s5 = s6;
        s6 = s7;
        s7 = s8;
        s8 = xt;

        if (state_snapshots != nullptr && t < eff_snap) {
            float* snap = state_snapshots + static_cast<std::size_t>(t) * 9 * C;
            snap[0 * C + c] = s0;
            snap[1 * C + c] = s1;
            snap[2 * C + c] = s2;
            snap[3 * C + c] = s3;
            snap[4 * C + c] = s4;
            snap[5 * C + c] = s5;
            snap[6 * C + c] = s6;
            snap[7 * C + c] = s7;
            snap[8 * C + c] = s8;
        }
        if (state_out != nullptr && (t + 1) == commit_at) {
            state_out[0 * C + c] = s0;
            state_out[1 * C + c] = s1;
            state_out[2 * C + c] = s2;
            state_out[3 * C + c] = s3;
            state_out[4 * C + c] = s4;
            state_out[5 * C + c] = s5;
            state_out[6 * C + c] = s6;
            state_out[7 * C + c] = s7;
            state_out[8 * C + c] = s8;
        }
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_deferred_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                      const __nv_bfloat16* __restrict__ gated_val,
                                      const float* __restrict__ conv_w,
                                      const float* __restrict__ state_in,
                                      __nv_bfloat16* __restrict__ hc_state,
                                      __nv_bfloat16* __restrict__ conv_in_stash, int tokens,
                                      int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    float s0 = state_in ? state_in[0 * C + c] : 0.0f;
    float s1 = state_in ? state_in[1 * C + c] : 0.0f;
    float s2 = state_in ? state_in[2 * C + c] : 0.0f;
    float s3 = state_in ? state_in[3 * C + c] : 0.0f;
    float s4 = state_in ? state_in[4 * C + c] : 0.0f;
    float s5 = state_in ? state_in[5 * C + c] : 0.0f;
    float s6 = state_in ? state_in[6 * C + c] : 0.0f;
    float s7 = state_in ? state_in[7 * C + c] : 0.0f;
    float s8 = state_in ? state_in[8 * C + c] : 0.0f;

    seppia::kernels::pdl_wait();
    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const __nv_bfloat16 x_raw = x_norm[off];
        if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
        const float xt = __bfloat162float(x_raw);
        const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = s4;
        s4 = s5;
        s5 = s6;
        s6 = s7;
        s7 = s8;
        s8 = xt;
    }
    seppia::kernels::pdl_trigger();
}

__device__ __forceinline__ float fetch_ple_tree_anc(const __nv_bfloat16* __restrict__ x_norm,
                                                    const float* __restrict__ state_in,
                                                    std::size_t C, int c, int idx) {
    if (idx >= 0) return __bfloat162float(x_norm[static_cast<std::size_t>(idx) * C + c]);
    return state_in ? state_in[static_cast<std::size_t>(9 + idx) * C + c] : 0.0f;
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_tree_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                  const __nv_bfloat16* __restrict__ gated_val,
                                  const float* __restrict__ conv_w,
                                  const float* __restrict__ state_in,
                                  __nv_bfloat16* __restrict__ hc_state,
                                  __nv_bfloat16* __restrict__ conv_in_stash, int tokens,
                                  int channels, const kernels::TreeSpec* __restrict__ tree_spec) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    seppia::kernels::pdl_wait();
    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const __nv_bfloat16 x_raw = x_norm[off];
        if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
        const float xt = __bfloat162float(x_raw);
        const float h0 = fetch_ple_tree_anc(x_norm, state_in, C, c, tree_spec->ple_anc[t][0]);
        const float h1 = fetch_ple_tree_anc(x_norm, state_in, C, c, tree_spec->ple_anc[t][1]);
        const float h2 = fetch_ple_tree_anc(x_norm, state_in, C, c, tree_spec->ple_anc[t][2]);
        const float acc = fmaf(w3, xt, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));
    }
    seppia::kernels::pdl_trigger();
}

__device__ __forceinline__ float select_slot9(int slot, float o0, float o1, float o2, float o3,
                                              float o4, float o5, float o6, float o7, float o8) {
    if (slot <= 3) {
        if (slot <= 1) return slot == 0 ? o0 : o1;
        return slot == 2 ? o2 : o3;
    }
    if (slot <= 5) return slot == 4 ? o4 : o5;
    if (slot <= 7) return slot == 6 ? o6 : o7;
    return o8;
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_commit_kernel(const __nv_bfloat16* __restrict__ conv_in_stash,
                                    float* __restrict__ state, int channels,
                                    const kernels::TreeCommit* __restrict__ commit_dev,
                                    int linear_count,
                                    const int32_t* __restrict__ linear_count_dev) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;
    const int n = commit_dev ? commit_dev->count
                             : (linear_count_dev ? *linear_count_dev : linear_count);
    if (n <= 0) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float o0 = state[0 * C + c];
    const float o1 = state[1 * C + c];
    const float o2 = state[2 * C + c];
    const float o3 = state[3 * C + c];
    const float o4 = state[4 * C + c];
    const float o5 = state[5 * C + c];
    const float o6 = state[6 * C + c];
    const float o7 = state[7 * C + c];
    const float o8 = state[8 * C + c];

    auto resolve = [&](int j) -> float {
        const int src_i = n - 9 + j;
        if (src_i < 0) return select_slot9(src_i + 9, o0, o1, o2, o3, o4, o5, o6, o7, o8);
        const int tok = commit_dev ? static_cast<int>(commit_dev->path[src_i]) : src_i;
        return __bfloat162float(conv_in_stash[static_cast<std::size_t>(tok) * C + c]);
    };

    state[0 * C + c] = resolve(0);
    state[1 * C + c] = resolve(1);
    state[2 * C + c] = resolve(2);
    state[3 * C + c] = resolve(3);
    state[4 * C + c] = resolve(4);
    state[5 * C + c] = resolve(5);
    state[6 * C + c] = resolve(6);
    state[7 * C + c] = resolve(7);
    state[8 * C + c] = resolve(8);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_fp8_kernel(const uint8_t* __restrict__ src, float scale, int elems,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(seppia::kernels::fp8x::e4m3x2_to_f32x2(src[idx]).x * scale);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f16_kernel(const __half* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(__half2float(src[idx]));
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f32_kernel(const float* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(src[idx]);
}

template <weights::Storage k_fmt>
__device__ __forceinline__ constexpr int ple_block_bytes() {
    static_assert(k_fmt == weights::Storage::iq4_nl || k_fmt == weights::Storage::q4_1 ||
                  k_fmt == weights::Storage::q8_0 || k_fmt == weights::Storage::fp8_e4m3 ||
                  k_fmt == weights::Storage::bf16);
    if constexpr (k_fmt == weights::Storage::bf16) return 64;
    if constexpr (k_fmt == weights::Storage::fp8_e4m3) return 32;
    if constexpr (k_fmt == weights::Storage::q8_0) return 34;
    if constexpr (k_fmt == weights::Storage::q4_1) return 20;
    return 18;
}

template <weights::Storage k_fmt>
__device__ __forceinline__ __nv_bfloat16 ple_dequant_elem(const uint8_t* bp, int off,
                                                          float fp8_scale = 1.0f) {
    if constexpr (k_fmt == weights::Storage::fp8_e4m3) {
        const float2 v = kernels::fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(bp[off]));
        return __float2bfloat16_rn(v.x * fp8_scale);
    } else if constexpr (k_fmt == weights::Storage::bf16) {
        (void)fp8_scale;
        return __ushort_as_bfloat16(kernels::load_u16_unaligned(bp + off * 2));
    } else {
        (void)fp8_scale;
        const float d = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp));
        if constexpr (k_fmt == weights::Storage::q8_0) {
            return __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>(bp[2 + off])) * d);
        } else if constexpr (k_fmt == weights::Storage::q4_1) {
            const float m = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp + 2));
            const uint8_t qb = bp[4 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(nib) * d + m);
        } else {
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(kernels::iq4nl_value(nib)) * d);
        }
    }
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_q4_1_kernel(const uint8_t* __restrict__ src, int elems,
                        __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    const int blk = idx >> 5;
    const int off = idx & 31;
    const uint8_t* bp = src + static_cast<std::size_t>(blk) * std::size_t{20};
    dst[idx] = ple_dequant_elem<weights::Storage::q4_1>(bp, off);
}

__global__ void __launch_bounds__(k_threads)
select_row_bf16_kernel(const __nv_bfloat16* __restrict__ src, int row_idx, int cols,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= cols) return;
    dst[idx] = src[static_cast<std::size_t>(row_idx) * cols + idx];
}

__global__ void __launch_bounds__(k_threads)
select_last_row_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                            const int32_t* __restrict__ active_rows_dev, int max_rows, int cols,
                            __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= cols) return;
    const int active = active_rows_dev != nullptr ? *active_rows_dev : max_rows;
    const int row_idx = max(0, min(active - 1, max_rows - 1));
    dst[idx] = src[static_cast<std::size_t>(row_idx) * cols + idx];
}

__global__ void __launch_bounds__(k_threads)
compact_rows_u16_kernel(uint16_t* __restrict__ buf, int row_elems,
                        const kernels::TreeCommit* __restrict__ commit_dev) {
    const int n = commit_dev->count;
    if (n <= 1) return;
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= row_elems) return;
    const std::size_t stride = static_cast<std::size_t>(row_elems);
    for (int i = 1; i < n; ++i) {
        const int src = static_cast<int>(commit_dev->path[i]);
        if (src != i) {
            buf[static_cast<std::size_t>(i) * stride + c] =
                buf[static_cast<std::size_t>(src) * stride + c];
        }
    }
}

__global__ void __launch_bounds__(k_threads)
compact_batch_rows_u16_kernel(uint16_t* const* __restrict__ bufs_dev, int row_elems,
                              const kernels::TreeCommit* __restrict__ commit_dev) {
    const int n = commit_dev->count;
    if (n <= 1) return;
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= row_elems) return;
    uint16_t* const buf = bufs_dev[blockIdx.y];
    if (buf == nullptr) return;
    const std::size_t stride = static_cast<std::size_t>(row_elems);
    for (int i = 1; i < n; ++i) {
        const int src = static_cast<int>(commit_dev->path[i]);
        if (src != i) {
            buf[static_cast<std::size_t>(i) * stride + c] =
                buf[static_cast<std::size_t>(src) * stride + c];
        }
    }
}

__device__ __forceinline__ void rope_sincos_cody_waite(int pair, int64_t pos,
                                                       float neg_2_log_theta_over_d, float& s,
                                                       float& c) {
    const float inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
}

template <int k_n_threads>
__device__ __forceinline__ void rmsnorm_neox_rope_head(
    const __nv_bfloat16* __restrict__ src, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst, int head_dim, int rotary_dim, float eps,
    float neg_2_log_theta_over_d, int64_t pos, bool apply_rope, float* smem, float* s_rot,
    uint8_t* __restrict__ dst_fp8 = nullptr, float* __restrict__ dst_fp8_scale = nullptr,
    int8_t* __restrict__ dst_i8 = nullptr, uint16_t* __restrict__ dst_i8_scales = nullptr) {
    const int tid = static_cast<int>(threadIdx.x);
    const float v = (tid < head_dim) ? __bfloat162float(src[tid]) : 0.0f;
    const float inv_rms =
        rsqrtf(block_reduce_sum<k_n_threads>(v * v, smem) / static_cast<float>(head_dim) + eps);
    const float w = (tid < head_dim && norm_w != nullptr) ? norm_w[tid] : 1.0f;
    const __nv_bfloat16 normed =
        (tid < head_dim) ? __float2bfloat16_rn(v * inv_rms * w) : __nv_bfloat16{};

    if (!apply_rope || rotary_dim <= 0) {
        if (dst_fp8 != nullptr) {
            __syncthreads();
            seppia::kernels::attn::detail::gqa_fp8_store_block<k_n_threads>(
                tid < head_dim ? __bfloat162float(normed) : 0.0f, tid, head_dim, smem, dst_fp8,
                dst_fp8_scale);
        } else if (dst_i8 != nullptr) {
            seppia::kernels::attn::detail::gqa_i8_store_warp32(
                tid < head_dim ? __bfloat162float(normed) : 0.0f, tid, head_dim, dst_i8,
                dst_i8_scales);
        } else if (tid < head_dim) {
            dst[tid] = normed;
        }
        return;
    }

    if (dst_fp8 != nullptr || dst_i8 != nullptr) {
        if (tid < head_dim) s_rot[tid] = __bfloat162float(normed);
        __syncthreads();
        const int half_dim = rotary_dim >> 1;
        if (tid < half_dim) {
            float s = 0.0f;
            float c = 0.0f;
            rope_sincos_cody_waite(tid, pos, neg_2_log_theta_over_d, s, c);
            const float x0 = s_rot[tid];
            const float x1 = s_rot[tid + half_dim];
            s_rot[tid] = __bfloat162float(__float2bfloat16_rn(fmaf(x0, c, -x1 * s)));
            s_rot[tid + half_dim] = __bfloat162float(__float2bfloat16_rn(fmaf(x0, s, x1 * c)));
        }
        __syncthreads();
        if (dst_fp8 != nullptr) {
            seppia::kernels::attn::detail::gqa_fp8_store_block<k_n_threads>(
                tid < head_dim ? s_rot[tid] : 0.0f, tid, head_dim, smem, dst_fp8, dst_fp8_scale);
        } else {
            seppia::kernels::attn::detail::gqa_i8_store_warp32(
                tid < head_dim ? s_rot[tid] : 0.0f, tid, head_dim, dst_i8, dst_i8_scales);
        }
        return;
    }

    if (tid < rotary_dim) s_rot[tid] = __bfloat162float(normed);
    __syncthreads();

    const int half_dim = rotary_dim >> 1;
    if (tid < half_dim) {
        float s = 0.0f;
        float c = 0.0f;
        rope_sincos_cody_waite(tid, pos, neg_2_log_theta_over_d, s, c);
        const float x0 = s_rot[tid];
        const float x1 = s_rot[tid + half_dim];
        dst[tid] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
        dst[tid + half_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
    } else if (tid >= rotary_dim && tid < head_dim) {
        dst[tid] = normed;
    }
}

__global__ void __launch_bounds__(k_threads)
qsa_qkv_prep_bf16_kernel(const __nv_bfloat16* __restrict__ qg, int qg_row_stride,
                         const __nv_bfloat16* k_src, int k_row_stride,
                         const __nv_bfloat16* __restrict__ v_src, int v_row_stride,
                         const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                         __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* __restrict__ v_out, int q_heads, int kv_heads,
                         int total_slots, int head_dim, int rotary_dim, float eps,
                         float neg_2_log_theta_over_d, int64_t pos0,
                         const int64_t* __restrict__ pos_dev, bool apply_rope,
                         const int8_t* __restrict__ tree_depth_dev, QsaDirectKvStore kv_store) {
    __shared__ float smem[k_threads >> 5];
    __shared__ float s_rot[k_threads];

    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk / total_slots;
    const int slot = blk - token * total_slots;
    const int tid = static_cast<int>(threadIdx.x);
    const bool direct_kv = (kv_store.k_cache != nullptr && kv_store.v_cache != nullptr);

    seppia::kernels::pdl_wait();
    auto map_kv_ptok = [&]() -> int64_t {
        const int64_t kv_pos =
            (kv_store.kv_pos_dev != nullptr ? kv_store.kv_pos_dev[0] : kv_store.kv_pos0) + token;
        if (kv_store.block_tables == nullptr) return kv_pos;
        const int lp = static_cast<int>(kv_pos >> 4);
        const int pp = (lp >= 0 && lp < kv_store.max_pages_per_slot)
                           ? pdl_ldg_dep_i32(kv_store.block_tables + lp)
                           : 0;
        return (static_cast<int64_t>(pp) << 4) | (kv_pos & 15);
    };
    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        const __nv_bfloat16 val =
            (tid < head_dim) ? v_src[static_cast<std::size_t>(token) * v_row_stride +
                                     static_cast<std::size_t>(vh) * head_dim + tid]
                             : __nv_bfloat16{};
        if (direct_kv) {
            const int64_t ptok = map_kv_ptok();
            const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + vh;
            if (kv_store.kv_fmt == kv::Format::fp8) {
                seppia::kernels::attn::detail::gqa_fp8_store_block<k_threads>(
                    tid < head_dim ? __bfloat162float(val) : 0.0f, tid, head_dim, smem,
                    static_cast<uint8_t*>(kv_store.v_cache) + tok_h * head_dim,
                    &(static_cast<float2*>(kv_store.aux_cache)[tok_h].y));
            } else if (kv_store.kv_fmt == kv::Format::int8) {
                const int groups = head_dim >> 5;
                seppia::kernels::attn::detail::gqa_i8_store_warp32(
                    tid < head_dim ? __bfloat162float(val) : 0.0f, tid, head_dim,
                    static_cast<int8_t*>(kv_store.v_cache) + tok_h * head_dim,
                    static_cast<uint16_t*>(kv_store.aux_cache) + tok_h * (2 * groups) + groups);
            } else if (tid < head_dim) {
                static_cast<__nv_bfloat16*>(kv_store.v_cache)[tok_h * head_dim + tid] = val;
            }
        } else if (tid < head_dim) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * kv_heads + vh) * head_dim + tid;
            v_out[dst_off] = val;
        }
        seppia::kernels::pdl_trigger();
        return;
    }

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    uint8_t* dst_fp8 = nullptr;
    float* dst_fp8_scale = nullptr;
    int8_t* dst_i8 = nullptr;
    uint16_t* dst_i8_scales = nullptr;
    const float* norm_w = nullptr;
    if (slot < q_heads) {
        src = qg + static_cast<std::size_t>(token) * qg_row_stride +
              static_cast<std::size_t>(slot) * (2 * head_dim);
        dst = q_out + (static_cast<std::size_t>(token) * q_heads + slot) * head_dim;
        norm_w = q_norm_w;
    } else {
        const int kh = slot - q_heads;
        src = k_src + static_cast<std::size_t>(token) * k_row_stride +
              static_cast<std::size_t>(kh) * head_dim;
        if (direct_kv) {
            const int64_t ptok = map_kv_ptok();
            const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + kh;
            const std::size_t kv_base = tok_h * head_dim;
            if (kv_store.kv_fmt == kv::Format::fp8) {
                dst_fp8 = static_cast<uint8_t*>(kv_store.k_cache) + kv_base;
                dst_fp8_scale = &(static_cast<float2*>(kv_store.aux_cache)[tok_h].x);
            } else if (kv_store.kv_fmt == kv::Format::int8) {
                const int groups = head_dim >> 5;
                dst_i8 = static_cast<int8_t*>(kv_store.k_cache) + kv_base;
                dst_i8_scales = static_cast<uint16_t*>(kv_store.aux_cache) + tok_h * (2 * groups);
            } else {
                dst = static_cast<__nv_bfloat16*>(kv_store.k_cache) + kv_base;
            }
        } else {
            dst = k_out + (static_cast<std::size_t>(token) * kv_heads + kh) * head_dim;
        }
        norm_w = k_norm_w;
    }

    const int64_t delta =
        tree_depth_dev != nullptr ? static_cast<int64_t>(tree_depth_dev[token])
                                  : static_cast<int64_t>(token);
    const int64_t pos = pos_dev != nullptr ? (pos_dev[0] + delta) : (pos0 + delta);
    rmsnorm_neox_rope_head<k_threads>(src, norm_w, dst, head_dim, rotary_dim, eps,
                                      neg_2_log_theta_over_d, pos, apply_rope, smem, s_rot,
                                      dst_fp8, dst_fp8_scale, dst_i8, dst_i8_scales);
    seppia::kernels::pdl_trigger();
}

constexpr int k_idx_threads = 128;

__global__ void __launch_bounds__(k_idx_threads)
qsa_idx_prep_bf16_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                         const float* __restrict__ q_norm_w, __nv_bfloat16* q_out,
                         __nv_bfloat16* __restrict__ k_out, int idx_q_heads, int idx_kv_heads,
                         int q_slots, int total_slots, int head_dim, int rotary_dim, float eps,
                         float neg_2_log_theta_over_d, int64_t pos0,
                         const int64_t* __restrict__ pos_dev,
                         const int8_t* __restrict__ tree_depth_dev) {
    __shared__ float smem[k_idx_threads >> 5];
    __shared__ float s_rot[k_idx_threads];

    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk / total_slots;
    const int slot = blk - token * total_slots;
    const int tid = static_cast<int>(threadIdx.x);

    seppia::kernels::pdl_wait();
    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        if (tid < head_dim) {
            const std::size_t src_off = static_cast<std::size_t>(token) * src_row_stride +
                                        static_cast<std::size_t>(idx_q_heads + kh) * head_dim + tid;
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * idx_kv_heads + kh) * head_dim + tid;
            k_out[dst_off] = qk_src[src_off];
        }
        seppia::kernels::pdl_trigger();
        return;
    }

    const __nv_bfloat16* src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                               static_cast<std::size_t>(slot) * head_dim;
    __nv_bfloat16* dst = q_out + (static_cast<std::size_t>(token) * idx_q_heads + slot) * head_dim;

    const int64_t delta =
        tree_depth_dev != nullptr ? static_cast<int64_t>(tree_depth_dev[token])
                                  : static_cast<int64_t>(token);
    const int64_t pos = pos_dev != nullptr ? (pos_dev[0] + delta) : (pos0 + delta);
    rmsnorm_neox_rope_head<k_idx_threads>(src, q_norm_w, dst, head_dim, rotary_dim, eps,
                                          neg_2_log_theta_over_d, pos, true, smem, s_rot);
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
gdn_compute_gates_strided_kernel(const __nv_bfloat16* __restrict__ ba, int ba_row_stride,
                                 const float* __restrict__ a_log,
                                 const float* __restrict__ dt_bias, int total, int v_heads,
                                 bool a_is_neg_exp, float* __restrict__ g_out,
                                 float* __restrict__ beta_out) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int t = idx / v_heads;
    const int h = idx - t * v_heads;
    const std::size_t row = static_cast<std::size_t>(t) * ba_row_stride;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float a_val = __bfloat162float(ba[row + v_heads + h]) + dt_bias[h];
    g_out[idx] = neg_a * softplus_f32(a_val);
    beta_out[idx] = sigmoid_f32(__bfloat162float(ba[row + h]));
}

template <class SrcT, int BlockThreads, int RowsPerThread>
__global__ void __launch_bounds__(BlockThreads)
scale_unpad_vec4_multirow_kernel(const SrcT* __restrict__ src, int src_ld,
                                 __nv_bfloat16* __restrict__ dst, int dst_ld,
                                 const float* __restrict__ row_scales,
                                 const float* __restrict__ col_scales, int rows, int cols4) {
    const int c4 = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
    if (c4 >= cols4) return;
    const int c = c4 << 2;
    const float4 cs = __ldg(reinterpret_cast<const float4*>(col_scales + c));
    const int r0 = static_cast<int>(blockIdx.y) * RowsPerThread;
#pragma unroll
    for (int i = 0; i < RowsPerThread; ++i) {
        const int r = r0 + i;
        if (r >= rows) break;
        const float rs = __ldg(row_scales + r);
        float4 v{};
        if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
            v = load_bf16x4(src + static_cast<std::size_t>(r) * src_ld + c);
        } else {
            const int4 iv =
                *reinterpret_cast<const int4*>(src + static_cast<std::size_t>(r) * src_ld + c);
            v = make_float4(static_cast<float>(iv.x), static_cast<float>(iv.y),
                            static_cast<float>(iv.z), static_cast<float>(iv.w));
        }
        store_bf16x4(dst + static_cast<std::size_t>(r) * dst_ld + c,
                     make_float4(v.x * rs * cs.x, v.y * rs * cs.y, v.z * rs * cs.z,
                                 v.w * rs * cs.w));
    }
}

template <class SrcT, int BlockThreads, int RowsPerThread>
void launch_scale_unpad_multirow(const SrcT* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                                 const float* row_scales, const float* col_scales, int rows,
                                 int cols4, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(math::ceil_div(cols4, BlockThreads)),
                    static_cast<unsigned>(math::ceil_div(rows, RowsPerThread)));
    scale_unpad_vec4_multirow_kernel<SrcT, BlockThreads, RowsPerThread>
        <<<grid, BlockThreads, 0, stream>>>(src, src_ld, dst, dst_ld, row_scales, col_scales, rows,
                                            cols4);
}

template <class SrcT>
__global__ void __launch_bounds__(k_threads)
scale_unpad_kernel(const SrcT* __restrict__ src, int src_ld, __nv_bfloat16* __restrict__ dst,
                   int dst_ld, const float* __restrict__ row_scales,
                   const float* __restrict__ col_scales, int rows, int cols) {
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (r >= rows || c >= cols) return;
    const SrcT raw = src[static_cast<std::size_t>(r) * src_ld + c];
    const float v =
        std::is_same_v<SrcT, __nv_bfloat16> ? __bfloat162float(raw) : static_cast<float>(raw);
    dst[static_cast<std::size_t>(r) * dst_ld + c] =
        __float2bfloat16_rn(v * row_scales[r] * col_scales[c]);
}

template <class SrcT>
void launch_scale_unpad(const SrcT* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                        const float* row_scales, const float* col_scales, int rows, int cols,
                        const char* err, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr && row_scales != nullptr &&
                     col_scales != nullptr && src_ld >= cols && dst_ld >= cols,
                 err);
    constexpr std::uintptr_t k_src_mask = std::is_same_v<SrcT, int32_t> ? 15u : 7u;
    if ((cols & 3) == 0 && (src_ld & 3) == 0 && (dst_ld & 3) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(src) & k_src_mask) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u) && is_aligned_16(col_scales)) {
        const int cols4 = cols >> 2;
        if (rows >= 16) {
            if (cols4 <= 64) {
                launch_scale_unpad_multirow<SrcT, 64, 2>(src, src_ld, dst, dst_ld, row_scales,
                                                         col_scales, rows, cols4, stream);
            } else if (cols4 <= 96) {
                launch_scale_unpad_multirow<SrcT, 96, 2>(src, src_ld, dst, dst_ld, row_scales,
                                                         col_scales, rows, cols4, stream);
            } else if (cols4 <= 128) {
                launch_scale_unpad_multirow<SrcT, 128, 4>(src, src_ld, dst, dst_ld, row_scales,
                                                          col_scales, rows, cols4, stream);
            } else {
                launch_scale_unpad_multirow<SrcT, k_threads, 4>(src, src_ld, dst, dst_ld,
                                                                row_scales, col_scales, rows, cols4,
                                                                stream);
            }
        } else {
            launch_scale_unpad_multirow<SrcT, k_threads, 1>(src, src_ld, dst, dst_ld, row_scales,
                                                            col_scales, rows, cols4, stream);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(math::ceil_div(cols, k_threads)),
                        static_cast<unsigned>(rows));
        scale_unpad_kernel<SrcT><<<grid, k_threads, 0, stream>>>(src, src_ld, dst, dst_ld,
                                                                 row_scales, col_scales, rows, cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream) {
    if (tokens <= 0) return;
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if ((hidden & 7) == 0 && is_aligned_16(embed) && is_aligned_16(hc_state)) {
        const int n_vec = hidden >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * n_vec;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        CUDA_CHECK(seppia::kernels::pdl_launch(
            broadcast_hc_init_kernel<Bf16x8>, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            reinterpret_cast<const Bf16x8*>(embed), reinterpret_cast<Bf16x8*>(hc_state), tokens,
            n_vec, hc_count));
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        CUDA_CHECK(seppia::kernels::pdl_launch(
            broadcast_hc_init_kernel<__nv_bfloat16>, dim3(grid), dim3(k_threads), 0, stream,
            use_pdl, embed, hc_state, tokens, hidden, hc_count));
    }
}

bool grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream,
                           int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const unsigned grid = static_cast<unsigned>(tokens * groups);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if (group_dim > 0 && group_dim <= 8 * k_threads && (group_dim & 7) == 0 &&
        is_aligned_16(x) && is_aligned_16(w) && is_aligned_16(out)) {
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((group_dim & 31) == 0);
        CUDA_CHECK(seppia::kernels::pdl_launch(
            grouped_rms_norm_bf16_vec8_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            reinterpret_cast<const Bf16x8*>(x), reinterpret_cast<const float4*>(w),
            reinterpret_cast<Bf16x8*>(out), groups, group_dim, eps, emit_q8 ? q8_qs : nullptr,
            emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr));
        return emit_q8;
    }
    CUDA_CHECK(seppia::kernels::pdl_launch(grouped_rms_norm_bf16_kernel, dim3(grid),
                                           dim3(k_threads), 0, stream, use_pdl, x, w, out, groups,
                                           group_dim, eps));
    return false;
}

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && (lo_dim == k_threads);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(
        hc_silu_div_and_inject_kernel, dim3(static_cast<unsigned>(tokens)), dim3(k_threads), 0,
        stream, use_pdl, src, raw_inject, lo_out, inject_out, lo_dim, hc_count, merged_inject,
        emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr));
    return emit_q8;
}

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps, int num_taps, int tap_slot,
                int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool write_tap = (taps != nullptr) && (num_taps > 0) && (tap_slot >= 0) &&
                           (tap_slot < num_taps);
    const bool tap_aligned = !write_tap || is_aligned_16(taps);
    if (tokens <= 16 && (hidden & 63) == 0) {
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
        const dim3 grid(static_cast<unsigned>(hidden >> 6), static_cast<unsigned>(tokens));
        CUDA_CHECK(seppia::kernels::pdl_launch(
            hc_pre_mix_wide_kernel, grid, dim3(64), 0, stream, pdl_device_enabled(), xn, gate, mixed,
            hidden, hc_count, write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr,
            num_taps, tap_slot, emit_q8 ? q8_qs : nullptr,
            emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr));
        return emit_q8;
    }
    if ((hidden & 7) == 0 && is_aligned_16(xn) && is_aligned_16(gate) && is_aligned_16(mixed) &&
        tap_aligned) {
        const int n_vec = hidden >> 3;
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
        if (hc_count == 4 && !emit_q8 && tokens <= 65535) {
            const dim3 grid(static_cast<unsigned>(math::ceil_div(n_vec, k_threads)),
                            static_cast<unsigned>(tokens));
            hc_pre_mix_prefill_hc4_kernel<<<grid, k_threads, 0, stream>>>(
                reinterpret_cast<const Bf16x8*>(xn), reinterpret_cast<const Bf16x8*>(gate),
                reinterpret_cast<Bf16x8*>(mixed), n_vec,
                write_tap ? reinterpret_cast<Bf16x8*>(taps) : nullptr, num_taps, tap_slot);
            CUDA_CHECK(cudaGetLastError());
            return false;
        }
        const std::size_t total = static_cast<std::size_t>(tokens) * n_vec;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        hc_pre_mix_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(xn), reinterpret_cast<const Bf16x8*>(gate),
            reinterpret_cast<Bf16x8*>(mixed), tokens, n_vec, hc_count,
            write_tap ? reinterpret_cast<Bf16x8*>(taps) : nullptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
        CUDA_CHECK(cudaGetLastError());
        return emit_q8;
    }
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    hc_pre_mix_kernel<<<grid, k_threads, 0, stream>>>(
        xn, gate, mixed, tokens, hidden, hc_count,
        write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr, num_taps, tap_slot);
    CUDA_CHECK(cudaGetLastError());
    return false;
}

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs, float* q8_ds, const float* cvec_dir) {
    if (tokens <= 0) return false;
    const bool has_shared = (shared_out != nullptr);
    const bool block_is_f32 = (block_f32 != nullptr);
    const bool with_norm = (next_norm_w != nullptr && hc_norm_out != nullptr);
    SEPPIA_CHECK(block_is_f32 || block_bf16 != nullptr,
                 "qwen4::hc_post_combine: missing block output");
    SEPPIA_CHECK(!has_shared || shared_gate_logit != nullptr,
                 "qwen4::hc_post_combine: missing shared_gate_logit");

    if (has_shared) {
        if (block_is_f32) {
            return dispatch_hc_post_combine<true, true>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds,
                cvec_dir, with_norm);
        }
        return dispatch_hc_post_combine<true, false>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm);
    }
    SEPPIA_CHECK(!block_is_f32, "qwen4::hc_post_combine: unexpected f32 block without shared");
    return dispatch_hc_post_combine<false, false>(
        hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w, next_norm_w,
        hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm);
}

bool hc_post_combine_moe_slots(__nv_bfloat16* hc_state, const float* moe_slots_f32,
                               const int32_t* slot_idx, int top_k, int experts,
                               const __nv_bfloat16* shared_out,
                               const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                               const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                               int hidden, int hc_count, float eps, cudaStream_t stream,
                               int32_t* q8_qs, float* q8_ds, const float* cvec_dir) {
    if (tokens <= 0) return false;
    const bool has_shared = (shared_out != nullptr);
    const bool with_norm = (next_norm_w != nullptr && hc_norm_out != nullptr);
    SEPPIA_CHECK(moe_slots_f32 != nullptr && slot_idx != nullptr && top_k > 0 && experts > 0,
                 "qwen4::hc_post_combine_moe_slots: missing moe slot inputs");
    SEPPIA_CHECK(!has_shared || shared_gate_logit != nullptr,
                 "qwen4::hc_post_combine_moe_slots: missing shared_gate_logit");
    if (has_shared) {
        return dispatch_hc_post_combine<true, true, true>(
            hc_state, moe_slots_f32, nullptr, shared_out, shared_gate_logit, inject_w, next_norm_w,
            hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm,
            slot_idx, top_k, experts);
    }
    return dispatch_hc_post_combine<false, true, true>(
        hc_state, moe_slots_f32, nullptr, shared_out, shared_gate_logit, inject_w, next_norm_w,
        hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds, cvec_dir, with_norm,
        slot_idx, top_k, experts);
}

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    q_extract_rmsnorm_kernel<<<grid, k_threads, 0, stream>>>(qg, q_norm_w, q_out, head_dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((cols_a & 7) == 0 && (cols_b & 7) == 0 && is_aligned_16(src) && is_aligned_16(dst_a) &&
        is_aligned_16(dst_b)) {
        const int vec_a = cols_a >> 3;
        const int vec_b = cols_b >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * (vec_a + vec_b);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_cols_kernel<Bf16x8><<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(src), reinterpret_cast<Bf16x8*>(dst_a),
            reinterpret_cast<Bf16x8*>(dst_b), tokens, vec_a, vec_b);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * (cols_a + cols_b);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_cols_kernel<__nv_bfloat16><<<grid, k_threads, 0, stream>>>(src, dst_a, dst_b, tokens, cols_a,
                                                               cols_b);
    }
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((cols_q & 7) == 0 && (cols_k & 7) == 0 && (cols_v & 7) == 0 && is_aligned_16(src) &&
        is_aligned_16(dst_q) && is_aligned_16(dst_k) && is_aligned_16(dst_v)) {
        const int vec_q = cols_q >> 3;
        const int vec_k = cols_k >> 3;
        const int vec_v = cols_v >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * (vec_q + vec_k + vec_v);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_qkv_kernel<Bf16x8><<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(src), reinterpret_cast<Bf16x8*>(dst_q),
            reinterpret_cast<Bf16x8*>(dst_k), reinterpret_cast<Bf16x8*>(dst_v), tokens, vec_q,
            vec_k, vec_v);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * (cols_q + cols_k + cols_v);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_qkv_kernel<__nv_bfloat16><<<grid, k_threads, 0, stream>>>(src, dst_q, dst_k, dst_v, tokens,
                                                              cols_q, cols_k, cols_v);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * hc_count);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hidden));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(ple_gate_value_kernel, dim3(grid), dim3(k_threads), 0,
                                           stream, use_pdl, key_normed, query_normed, value,
                                           gated_out, hc_count, hidden, inv_sqrt_h));
}

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream, float* state_snapshots,
                                 int commit_tokens, int snap_tokens) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4: ple_dilated_conv1d_silu_add requires conv_k=4, dilation=3");
    SEPPIA_CHECK(snap_tokens <= tokens, "qwen4: ple_dilated_conv1d_silu_add snap_tokens > tokens");
    const int eff_snap = snap_tokens < 0 ? tokens : snap_tokens;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(
        ple_dilated_conv_k4d3_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl, x_norm,
        gated_val, conv_w, state_in, state_out, hc_state, tokens, channels, state_snapshots,
        commit_tokens, eff_snap));
}

void ple_dilated_conv1d_silu_add_deferred(const __nv_bfloat16* x_norm,
                                          const __nv_bfloat16* gated_val, const float* conv_w,
                                          const float* state_in, __nv_bfloat16* hc_state,
                                          __nv_bfloat16* conv_in_stash, int tokens, int channels,
                                          int conv_k, int dilation,
                                          const kernels::TreeSpec* tree_spec, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4: ple_dilated_conv1d_silu_add_deferred requires conv_k=4, dilation=3");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if (tree_spec != nullptr) {
        SEPPIA_CHECK(tokens <= kernels::k_max_tree_nodes,
                     "qwen4: ple_dilated_conv1d_silu_add_deferred tree tokens > 8");
        CUDA_CHECK(seppia::kernels::pdl_launch(
            ple_dilated_conv_k4d3_tree_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            x_norm, gated_val, conv_w, state_in, hc_state, conv_in_stash, tokens, channels,
            tree_spec));
    } else {
        CUDA_CHECK(seppia::kernels::pdl_launch(
            ple_dilated_conv_k4d3_deferred_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            x_norm, gated_val, conv_w, state_in, hc_state, conv_in_stash, tokens, channels));
    }
}

void ple_dilated_conv1d_commit(const __nv_bfloat16* conv_in_stash, float* state, int channels,
                               const kernels::TreeCommit* commit_dev, int linear_count,
                               cudaStream_t stream, const int32_t* linear_count_dev) {
    if (channels <= 0 ||
        (commit_dev == nullptr && linear_count_dev == nullptr && linear_count <= 0)) {
        return;
    }
    SEPPIA_CHECK(conv_in_stash != nullptr && state != nullptr,
                 "qwen4::ple_dilated_conv1d_commit: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    ple_dilated_conv_k4d3_commit_kernel<<<grid, k_threads, 0, stream>>>(
        conv_in_stash, state, channels, commit_dev, linear_count, linear_count_dev);
    CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ uint64_t ple_hash_row_id(const PleDeviceParams& p,
                                                    const int32_t* __restrict__ tokens,
                                                    const int32_t* __restrict__ prev_tokens,
                                                    const int8_t* __restrict__ tree_parent,
                                                    int tok_idx, int head) {
    const int n_gram = p.ngram_size;
    const int n_prev = n_gram - 1;
    const int target_n = (head / p.heads_per_ngram) + 2;
    const int32_t eos = p.eos_token_id;
    const int32_t cur = tokens[tok_idx];
    const uint64_t c0 = static_cast<uint64_t>(
        cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(p.fallback_token_id));
    uint64_t mixed = c0 * p.multipliers[0];
    bool cut = false;
    int node = tok_idx;
    int prev_back = 0;
    for (int s = 1; s < target_n; ++s) {
        int32_t t = -1;
        if (!cut) {
            if (node >= 0) {
                node = (tree_parent != nullptr) ? static_cast<int>(tree_parent[node]) : (node - 1);
            }
            if (node >= 0) {
                t = tokens[node];
            } else {
                ++prev_back;
                const int pi = n_prev - prev_back;
                if (pi >= 0 && prev_tokens != nullptr) {
                    t = prev_tokens[pi];
                }
            }
        }
        int64_t cs = eos;
        if (cut || t < 0 || t == eos) {
            cut = true;
            cs = eos;
        } else {
            cs = static_cast<int64_t>(t);
        }
        mixed ^= static_cast<uint64_t>(cs) * p.multipliers[s];
    }
    return (mixed % static_cast<uint64_t>(p.head_vocab_sizes[head])) +
           static_cast<uint64_t>(p.head_offsets[head]);
}

constexpr int k_ple_uva_warps = 4;
constexpr int k_ple_uva_threads = k_ple_uva_warps * 32;

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_hd128_kernel(const uint8_t* __restrict__ table_dev, PleDeviceParams params,
                                    const int32_t* __restrict__ tokens_dev,
                                    const int32_t* __restrict__ prev_tokens_dev,
                                    const int8_t* __restrict__ tree_parent_dev, int tokens,
                                    __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();
    constexpr int k_row_bytes = 4 * k_block_bytes;
    constexpr int k_row_u32 = k_row_bytes / 4;
    static_assert(k_row_bytes % 4 == 0);

    __shared__ uint32_t smem_rows[k_ple_uva_warps][k_row_u32];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = tokens * params.n_heads;
    if (row_linear >= total_out_rows) return;

    const int tok_idx = row_linear / params.n_heads;
    const int head = row_linear - tok_idx * params.n_heads;

    seppia::kernels::pdl_wait();
    uint64_t row_id = 0;
    if (lane == 0) {
        row_id = ple_hash_row_id(params, tokens_dev, prev_tokens_dev, tree_parent_dev, tok_idx, head);
    }
    const uint32_t row_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t row_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(row_hi) << 32) | static_cast<uint64_t>(row_lo);
    if (row_id >= params.total_rows) {
        seppia::kernels::pdl_trigger();
        return;
    }

    const auto* src_u32 =
        reinterpret_cast<const uint32_t*>(table_dev + row_id * static_cast<std::size_t>(k_row_bytes));
#pragma unroll
    for (int i = lane; i < k_row_u32; i += 32) {
        smem_rows[warp][i] = src_u32[i];
    }
    __syncwarp();

    const auto* raw = reinterpret_cast<const uint8_t*>(smem_rows[warp]);
    __nv_bfloat16* dst = out_bf16 + static_cast<std::size_t>(row_linear) * std::size_t{128};
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        dst[blk * 32 + lane] =
            ple_dequant_elem<k_fmt>(raw + blk * k_block_bytes, lane, params.fp8_scale);
    }
    seppia::kernels::pdl_trigger();
}

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_generic_kernel(const uint8_t* __restrict__ table_dev, PleDeviceParams params,
                                      const int32_t* __restrict__ tokens_dev,
                                      const int32_t* __restrict__ prev_tokens_dev,
                                      const int8_t* __restrict__ tree_parent_dev, int tokens,
                                      __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();

    __shared__ uint8_t smem_blk[k_ple_uva_warps][k_block_bytes];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = tokens * params.n_heads;
    if (row_linear >= total_out_rows) return;

    const int tok_idx = row_linear / params.n_heads;
    const int head = row_linear - tok_idx * params.n_heads;

    uint64_t row_id = 0;
    if (lane == 0) {
        row_id = ple_hash_row_id(params, tokens_dev, prev_tokens_dev, tree_parent_dev, tok_idx, head);
    }
    const uint32_t row_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t row_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(row_hi) << 32) | static_cast<uint64_t>(row_lo);
    if (row_id >= params.total_rows) return;

    const int n_blocks = params.head_dim / 32;
    const std::size_t row_bytes =
        static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(k_block_bytes);
    const uint8_t* src_row = table_dev + row_id * row_bytes;
    __nv_bfloat16* dst =
        out_bf16 + static_cast<std::size_t>(row_linear) * static_cast<std::size_t>(params.head_dim);

    for (int blk = 0; blk < n_blocks; ++blk) {
#pragma unroll
        for (int i = lane; i < k_block_bytes; i += 32) {
            smem_blk[warp][i] = src_row[static_cast<std::size_t>(blk) * k_block_bytes + i];
        }
        __syncwarp();
        dst[blk * 32 + lane] = ple_dequant_elem<k_fmt>(smem_blk[warp], lane, params.fp8_scale);
        __syncwarp();
    }
}

template <weights::Storage k_fmt>
void launch_ple_uva_gather_dequant(const uint8_t* table_u8, const PleDeviceParams& params,
                                   const int32_t* tokens_dev, const int32_t* prev_tokens_dev,
                                   const int8_t* tree_parent_dev, int tokens,
                                   __nv_bfloat16* out_bf16, cudaStream_t stream) {
    const int total_out_rows = tokens * params.n_heads;
    const unsigned grid =
        static_cast<unsigned>(math::ceil_div(total_out_rows, k_ple_uva_warps));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if (params.head_dim == 128 && (reinterpret_cast<std::uintptr_t>(table_u8) & 3u) == 0u) {
        auto hd128_fn = ple_uva_gather_dequant_hd128_kernel<k_fmt>;
        CUDA_CHECK(seppia::kernels::pdl_launch(
            hd128_fn, dim3(grid), dim3(k_ple_uva_threads), 0, stream, use_pdl, table_u8, params,
            tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16));
    } else {
        ple_uva_gather_dequant_generic_kernel<k_fmt><<<grid, k_ple_uva_threads, 0, stream>>>(
            table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ple_uva_gather_dequant(weights::Storage storage, const void* table_dev,
                            const PleDeviceParams& params, const int32_t* tokens_dev,
                            const int32_t* prev_tokens_dev, const int8_t* tree_parent_dev,
                            int tokens, __nv_bfloat16* out_bf16, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(table_dev != nullptr && tokens_dev != nullptr && out_bf16 != nullptr,
                 "qwen4::ple_uva_gather_dequant: null pointer");
    SEPPIA_CHECK(params.ngram_size >= 2 && params.ngram_size <= k_max_ple_ngram &&
                     params.n_heads > 0 && params.n_heads <= k_max_ple_heads &&
                     params.heads_per_ngram > 0 && params.head_dim > 0 &&
                     (params.head_dim % 32) == 0,
                 "qwen4::ple_uva_gather_dequant: invalid PleDeviceParams");
    const auto* table_u8 = static_cast<const uint8_t*>(table_dev);
    switch (storage) {
        case weights::Storage::iq4_nl:
            launch_ple_uva_gather_dequant<weights::Storage::iq4_nl>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        case weights::Storage::q4_1:
            launch_ple_uva_gather_dequant<weights::Storage::q4_1>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        case weights::Storage::q8_0:
            launch_ple_uva_gather_dequant<weights::Storage::q8_0>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        case weights::Storage::fp8_e4m3:
            SEPPIA_CHECK(std::isfinite(params.fp8_scale) && params.fp8_scale > 0.0f,
                         "qwen4::ple_uva_gather_dequant: invalid fp8_scale");
            launch_ple_uva_gather_dequant<weights::Storage::fp8_e4m3>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        case weights::Storage::bf16:
            launch_ple_uva_gather_dequant<weights::Storage::bf16>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        default:
            SEPPIA_CHECK(false, "qwen4::ple_uva_gather_dequant: unsupported PLE storage");
    }
}

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream) {
    if (elems <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(elems, k_threads));
    if (storage == weights::Storage::fp8_e4m3) {
        dequant_ple_fp8_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), scale, elems, dst);
    } else if (storage == weights::Storage::f16) {
        dequant_ple_f16_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const __half*>(src), elems, dst);
    } else if (storage == weights::Storage::f32) {
        dequant_ple_f32_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const float*>(src), elems, dst);
    } else if (storage == weights::Storage::q4_1) {
        SEPPIA_CHECK((elems & 31) == 0, "qwen4: q4_1 PLE elems must be a multiple of 32");
        dequant_ple_q4_1_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), elems, dst);
    } else {
        SEPPIA_CHECK(false, "qwen4: unsupported scalar PLE storage");
    }
    CUDA_CHECK(cudaGetLastError());
}

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream) {
    if (cols <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(cols, k_threads));
    select_row_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, row_idx, cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void select_last_row_bf16(const __nv_bfloat16* src, const int32_t* active_rows_dev, int max_rows,
                          int cols, __nv_bfloat16* dst, cudaStream_t stream) {
    if (cols <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr, "qwen4::select_last_row_bf16: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(cols, k_threads));
    select_last_row_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, active_rows_dev, max_rows,
                                                                cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void compact_rows_u16(uint16_t* buf, int row_elems, const kernels::TreeCommit* commit_dev,
                      cudaStream_t stream) {
    if (buf == nullptr || row_elems <= 0 || commit_dev == nullptr) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(row_elems, k_threads));
    compact_rows_u16_kernel<<<grid, k_threads, 0, stream>>>(buf, row_elems, commit_dev);
    CUDA_CHECK(cudaGetLastError());
}

void compact_batch_rows_u16(uint16_t* const* bufs_dev, int num_bufs, int row_elems,
                            const kernels::TreeCommit* commit_dev, cudaStream_t stream) {
    if (bufs_dev == nullptr || num_bufs <= 0 || row_elems <= 0 || commit_dev == nullptr) return;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(row_elems, k_threads)),
                    static_cast<unsigned>(num_bufs));
    compact_batch_rows_u16_kernel<<<grid, k_threads, 0, stream>>>(bufs_dev, row_elems, commit_dev);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
imrope_neox_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                        const int32_t* __restrict__ mrope_thw, int q_heads, int total_heads,
                        int head_dim, int half_dim, float neg_2_log_theta_over_d) {
    const int token = static_cast<int>(blockIdx.x);
    const int idx = static_cast<int>(blockIdx.y) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total_heads * half_dim) return;

    const int head = idx / half_dim;
    const int pair = idx - head * half_dim;
    const int32_t pos = mrope_thw[static_cast<std::size_t>(token) * 3 + (pair % 3)];

    float s = 0.0f;
    float c = 0.0f;
    rope_sincos_cody_waite(pair, pos, neg_2_log_theta_over_d, s, c);

    __nv_bfloat16* vec =
        (head < q_heads)
            ? (q + (static_cast<std::size_t>(token) * q_heads + head) * head_dim)
            : (k + (static_cast<std::size_t>(token) * (total_heads - q_heads) + (head - q_heads)) *
                       head_dim);
    const float x0 = __bfloat162float(vec[pair]);
    const float x1 = __bfloat162float(vec[pair + half_dim]);
    vec[pair] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    vec[pair + half_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(q != nullptr && mrope_thw != nullptr && q_heads > 0 && head_dim > 0 &&
                     rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2) == 0 &&
                     rope_theta > 1.0f,
                 "qwen4::apply_imrope_neox_bf16: invalid arguments");
    const int active_kv = k != nullptr ? kv_heads : 0;
    const int half_dim = rotary_dim / 2;
    const int total_heads = q_heads + active_kv;
    const float neg_2_log_theta_over_d = static_cast<float>(
        -2.0 * std::log(static_cast<double>(rope_theta)) / static_cast<double>(rotary_dim));
    const unsigned blocks_y = static_cast<unsigned>(
        math::ceil_div(static_cast<std::size_t>(total_heads) * half_dim, std::size_t{k_threads}));
    const dim3 grid(static_cast<unsigned>(tokens), blocks_y);
    imrope_neox_bf16_kernel<<<grid, k_threads, 0, stream>>>(
        q, k, mrope_thw, q_heads, total_heads, head_dim, half_dim, neg_2_log_theta_over_d);
    CUDA_CHECK(cudaGetLastError());
}

template <class VecT>
__global__ void __launch_bounds__(k_threads)
mtp_concat_eh_kernel(const VecT* __restrict__ e_norm, const VecT* __restrict__ h_norm,
                     VecT* __restrict__ out, int total_rows, int width, int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(width);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(width));
    const int d = static_cast<int>(idx % static_cast<std::size_t>(width));
    const int t = row / hc_count;
    const std::size_t out_row = static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * width);
    seppia::kernels::pdl_wait();
    out[out_row + static_cast<std::size_t>(d)] =
        e_norm[static_cast<std::size_t>(t) * static_cast<std::size_t>(width) +
               static_cast<std::size_t>(d)];
    out[out_row + static_cast<std::size_t>(width + d)] = h_norm[idx];
    seppia::kernels::pdl_trigger();
}

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || hc_count <= 0) return;
    SEPPIA_CHECK(e_norm != nullptr && h_norm != nullptr && out != nullptr,
                 "qwen4::mtp_concat_eh_bf16: null pointer");
    const int total_rows = tokens * hc_count;
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if ((hidden & 7) == 0 && is_aligned_16(e_norm) && is_aligned_16(h_norm) &&
        is_aligned_16(out)) {
        const int n_vec = hidden >> 3;
        const std::size_t total =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(n_vec);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        CUDA_CHECK(seppia::kernels::pdl_launch(
            mtp_concat_eh_kernel<Bf16x8>, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            reinterpret_cast<const Bf16x8*>(e_norm), reinterpret_cast<const Bf16x8*>(h_norm),
            reinterpret_cast<Bf16x8*>(out), total_rows, n_vec, hc_count));
    } else {
        const std::size_t total =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        CUDA_CHECK(seppia::kernels::pdl_launch(mtp_concat_eh_kernel<__nv_bfloat16>, dim3(grid),
                                               dim3(k_threads), 0, stream, use_pdl, e_norm, h_norm,
                                               out, total_rows, hidden, hc_count));
    }
}

__global__ void __launch_bounds__(k_threads)
mtp_add_broadcast_kernel(const __nv_bfloat16* __restrict__ h_proj,
                         const __nv_bfloat16* __restrict__ e_proj,
                         __nv_bfloat16* __restrict__ out, int total_rows, int hidden,
                         int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx % static_cast<std::size_t>(hidden));
    const int t = row / hc_count;
    seppia::kernels::pdl_wait();
    const float sum = __bfloat162float(h_proj[idx]) +
                      __bfloat162float(e_proj[static_cast<std::size_t>(t) *
                                                  static_cast<std::size_t>(hidden) +
                                              static_cast<std::size_t>(d)]);
    out[idx] = __float2bfloat16_rn(sum);
    seppia::kernels::pdl_trigger();
}

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || hc_count <= 0) return;
    SEPPIA_CHECK(h_proj != nullptr && e_proj != nullptr && out != nullptr,
                 "qwen4::mtp_add_broadcast_bf16: null pointer");
    const int total_rows = tokens * hc_count;
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(mtp_add_broadcast_kernel, dim3(grid), dim3(k_threads), 0,
                                           stream, use_pdl, h_proj, e_proj, out, total_rows, hidden,
                                           hc_count));
}

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope, cudaStream_t stream,
                       const int8_t* tree_depth_dev, const QsaDirectKvStore* kv_store) {
    if (tokens <= 0) return;
    const QsaDirectKvStore kv = kv_store != nullptr ? *kv_store : QsaDirectKvStore{};
    const bool direct_kv = (kv.k_cache != nullptr && kv.v_cache != nullptr);
    SEPPIA_CHECK(qg != nullptr && k_src != nullptr && q_out != nullptr &&
                     (direct_kv || k_out != nullptr),
                 "qwen4::qsa_qkv_prep_bf16: null pointer");
    SEPPIA_CHECK(!direct_kv || (v_src != nullptr &&
                                (kv.kv_fmt == kv::Format::bf16 ||
                                 (kv.kv_fmt == kv::Format::fp8 && kv.aux_cache != nullptr) ||
                                 (kv.kv_fmt == kv::Format::int8 && kv.aux_cache != nullptr &&
                                  (head_dim % 32) == 0))),
                 "qwen4::qsa_qkv_prep_bf16: invalid direct kv store");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_qkv_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!apply_rope || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_qkv_prep_bf16: invalid rope_theta");
    const bool need_v = direct_kv || (v_out != nullptr && v_src != nullptr && v_out != v_src);
    const int total_slots = q_heads + kv_heads + (need_v ? kv_heads : 0);
    const float neg_2_log_theta_over_d =
        (apply_rope && rotary_dim > 0)
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                 static_cast<double>(rotary_dim))
            : 0.0f;
    const unsigned grid = static_cast<unsigned>(tokens * total_slots);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(
        qsa_qkv_prep_bf16_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl, qg,
        qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out, k_out,
        v_out, q_heads, kv_heads, total_slots, head_dim, rotary_dim, eps, neg_2_log_theta_over_d,
        pos0, pos_dev, apply_rope, tree_depth_dev, kv));
}

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream, const int8_t* tree_depth_dev) {
    if (tokens <= 0) return;
    const int q_slots = prepare_q ? idx_q_heads : 0;
    const int k_slots = copy_k ? idx_kv_heads : 0;
    const int total_slots = q_slots + k_slots;
    if (total_slots <= 0) return;
    SEPPIA_CHECK(qk_src != nullptr && (!prepare_q || q_out != nullptr) &&
                     (!copy_k || k_out != nullptr),
                 "qwen4::qsa_idx_prep_bf16: null pointer");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_idx_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_idx_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!prepare_q || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_idx_prep_bf16: invalid rope_theta");
    const float neg_2_log_theta_over_d =
        (prepare_q && rotary_dim > 0)
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                 static_cast<double>(rotary_dim))
            : 0.0f;
    const unsigned grid = static_cast<unsigned>(tokens * total_slots);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(
        qsa_idx_prep_bf16_kernel, dim3(grid), dim3(k_idx_threads), 0, stream, use_pdl, qk_src,
        src_row_stride, q_norm_w, q_out, k_out, idx_q_heads, idx_kv_heads, q_slots, total_slots,
        head_dim, rotary_dim, eps, neg_2_log_theta_over_d, pos0, pos_dev, tree_depth_dev));
}

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(ba != nullptr && a_log != nullptr && dt_bias != nullptr && g_out != nullptr &&
                     beta_out != nullptr && v_heads > 0 && ba_row_stride >= 2 * v_heads,
                 "qwen4::gdn_compute_gates_strided: invalid arguments");
    const int total = tokens * v_heads;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    gdn_compute_gates_strided_kernel<<<grid, k_threads, 0, stream>>>(
        ba, ba_row_stride, a_log, dt_bias, total, v_heads, a_is_neg_exp, g_out, beta_out);
    CUDA_CHECK(cudaGetLastError());
}

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream) {
    launch_scale_unpad(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols,
                       "qwen4::scale_bf16_unpad: invalid arguments", stream);
}

__global__ void __launch_bounds__(k_threads)
mask_inactive_router_rows_kernel(int32_t* __restrict__ top_idx, float* __restrict__ top_wts,
                                 int tokens, int top_k, const int32_t* __restrict__ active_rows_dev) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    const int total = tokens * top_k;
    if (idx >= total) return;
    seppia::kernels::pdl_wait();
    const int active = pdl_ldg_dep_i32(active_rows_dev);
    const int row = idx / top_k;
    if (row >= active) {
        top_idx[idx] = -1;
        top_wts[idx] = 0.0f;
    }
    seppia::kernels::pdl_trigger();
}

void mask_inactive_router_rows(int32_t* top_idx, float* top_wts, int tokens, int top_k,
                               const int32_t* active_rows_dev, cudaStream_t stream) {
    if (tokens <= 0 || top_k <= 0) return;
    SEPPIA_CHECK(top_idx != nullptr && top_wts != nullptr && active_rows_dev != nullptr,
                 "qwen4::mask_inactive_router_rows: null pointer");
    const int total = tokens * top_k;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    const bool use_pdl = pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(mask_inactive_router_rows_kernel, dim3(grid),
                                           dim3(k_threads), 0, stream, use_pdl, top_idx, top_wts,
                                           tokens, top_k, active_rows_dev));
}

}  // namespace seppia::models::qwen4::kernels_q4
