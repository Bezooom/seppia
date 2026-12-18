#include "models/common/hybrid_ops.h"
#include "models/common/hybrid_ops_device.cuh"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/attn/gqa_common.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/head/head_device.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::hybrid_ops {
namespace {

constexpr int k_threads = 256;

using detail::Bf16x8;
using detail::bf16x8_to_u4;
using detail::emit_q8_1_lane4;
using detail::find_slot_row;
using detail::is_aligned_16;
using detail::ld_dep_bf16x8;
using detail::rmsnorm_neox_rope_head;
using detail::slot_rmsnorm_neox_rope;
using detail::u4_to_bf16x8;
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

// Empty asm strips kernel-parameter provenance so ptxas emits coherent loads ordered after pdl_wait.
template <class T>
__device__ __forceinline__ T* pdl_coherent(T* ptr) {
    asm("" : "+l"(ptr));
    return ptr;
}

__device__ __forceinline__ float block_reduce_sum_fast_256(float v, float* smem) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    const float4 s0 = *reinterpret_cast<const float4*>(smem);
    const float4 s1 = *reinterpret_cast<const float4*>(smem + 4);
    return ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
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
                            int experts = 0, uint32_t zero_opaque = 0u) {
    static_assert(StreamsPerCta == 1 || StreamsPerCta == 2 || StreamsPerCta == 4);
    const int groups_per_tok = hc_count / StreamsPerCta;
    const int bid = static_cast<int>(blockIdx.x);
    int t = bid;
    int c0 = 0;
    if (groups_per_tok == 4) {
        t = bid >> 2;
        c0 = (bid & 3) * StreamsPerCta;
    } else if (groups_per_tok == 2) {
        t = bid >> 1;
        c0 = (bid & 1) * StreamsPerCta;
    } else if (groups_per_tok != 1) {
        t = bid / groups_per_tok;
        c0 = (bid - t * groups_per_tok) * StreamsPerCta;
    }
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

    seppia::kernels::pdl_wait_fenced(zero_opaque);
    seppia::kernels::pdl_trigger();
    const float4* const block_f32_coh = pdl_coherent(block_f32);
    const uint4* const block_bf16_coh =
        pdl_coherent(reinterpret_cast<const uint4*>(block_bf16));
    const uint4* const shared_out_coh =
        pdl_coherent(reinterpret_cast<const uint4*>(shared_out));
    const __nv_bfloat16* const shared_gate_coh = pdl_coherent(shared_gate_logit);
    const float* const inject_w_coh = pdl_coherent(inject_w);
    const int32_t* const slot_idx_coh = pdl_coherent(slot_idx);
    uint4* const hc_state_coh = pdl_coherent(reinterpret_cast<uint4*>(hc_state));

    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(shared_gate_coh[t]));
    }

    uint32_t vmask = 0u;
    if constexpr (FromSlots) {
        if constexpr (StreamsPerCta == 1) {
            if (top_k <= 32) {
                const int lane = tid & 31;
                const bool ok =
                    (lane < top_k) &&
                    (static_cast<unsigned>(slot_idx_coh[t * top_k + lane]) <
                     static_cast<unsigned>(experts));
                vmask = __ballot_sync(0xFFFFFFFFu, ok);
            }
        } else {
            __shared__ uint32_t s_vmask;
            if (top_k <= 32) {
                if (tid < 32) {
                    const bool ok =
                        (tid < top_k) &&
                        (static_cast<unsigned>(slot_idx_coh[t * top_k + tid]) <
                         static_cast<unsigned>(experts));
                    const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
                    if (tid == 0) s_vmask = m;
                }
                __syncthreads();
                vmask = s_vmask;
            }
        }
    }

    uint64_t pol_first = 0;
    if constexpr (EvictHcState) {
        pol_first = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();
    }

    Bf16x8 h_old_single{};
    float inj_single = 1.0f;
    if constexpr (StreamsPerCta == 1) {
        const int tc0 = t * hc_count + c0;
        inj_single = inject_w_coh != nullptr ? inject_w_coh[tc0] : 1.0f;
        if (tid < n_vec) {
            const std::size_t hc_vec_off = static_cast<std::size_t>(tc0) * n_vec + tid;
            if constexpr (EvictHcState) {
                h_old_single =
                    u4_to_bf16x8(seppia::kernels::l2::ld_kv<seppia::kernels::l2::Evict::first>(
                        hc_state_coh + hc_vec_off, pol_first));
            } else {
                h_old_single = u4_to_bf16x8(hc_state_coh[hc_vec_off]);
            }
        }
    }

    Bf16x8 s_val_pre{};
    if constexpr (HasShared) {
        if (tid < n_vec) s_val_pre = u4_to_bf16x8(shared_out_coh[blk_vec_off]);
    }

    float4 b0{0.0f, 0.0f, 0.0f, 0.0f};
    float4 b1{0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < n_vec) {
        if constexpr (FromSlots) {
            const int slot_base = t * top_k;
            const std::size_t row_f4 = static_cast<std::size_t>(n_vec) * 2;
            const std::size_t col_f4 = static_cast<std::size_t>(tid) * 2;
            if (top_k == 8 && vmask == 0xFFu) {
                const float4* const base =
                    block_f32_coh + static_cast<std::size_t>(slot_base) * row_f4 + col_f4;
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const std::size_t o0 = static_cast<std::size_t>(pair * 2) * row_f4;
                    const std::size_t o1 = static_cast<std::size_t>(pair * 2 + 1) * row_f4;
                    const float4 a0 = base[o0];
                    const float4 a1 = base[o0 + 1];
                    const float4 c0_v = base[o1];
                    const float4 c1_v = base[o1 + 1];
                    b0.x += a0.x; b0.y += a0.y; b0.z += a0.z; b0.w += a0.w;
                    b1.x += a1.x; b1.y += a1.y; b1.z += a1.z; b1.w += a1.w;
                    b0.x += c0_v.x; b0.y += c0_v.y; b0.z += c0_v.z; b0.w += c0_v.w;
                    b1.x += c1_v.x; b1.y += c1_v.y; b1.z += c1_v.z; b1.w += c1_v.w;
                }
            } else {
                for (int k = 0; k < top_k; ++k) {
                    const bool valid =
                        (top_k <= 32)
                            ? (((vmask >> k) & 1u) != 0u)
                            : (static_cast<unsigned>(slot_idx_coh[slot_base + k]) <
                               static_cast<unsigned>(experts));
                    if (valid) {
                        const std::size_t f4_off =
                            static_cast<std::size_t>(slot_base + k) * row_f4 + col_f4;
                        const float4 s0 = block_f32_coh[f4_off];
                        const float4 s1 = block_f32_coh[f4_off + 1];
                        b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
                        b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
                    }
                }
            }
        } else if constexpr (BlockIsF32) {
            const std::size_t f4_off = blk_vec_off * 2;
            b0 = block_f32_coh[f4_off];
            b1 = block_f32_coh[f4_off + 1];
        } else {
            const Bf16x8 b = u4_to_bf16x8(block_bf16_coh[blk_vec_off]);
            b0 = make_float4(__low2float(b.p0), __high2float(b.p0),
                             __low2float(b.p1), __high2float(b.p1));
            b1 = make_float4(__low2float(b.p2), __high2float(b.p2),
                             __low2float(b.p3), __high2float(b.p3));
        }
        if constexpr (HasShared) {
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val_pre.p0), b0.x),
                fmaf(sh_g, __high2float(s_val_pre.p0), b0.y));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val_pre.p1), b0.z),
                fmaf(sh_g, __high2float(s_val_pre.p1), b0.w));
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val_pre.p2), b1.x),
                fmaf(sh_g, __high2float(s_val_pre.p2), b1.y));
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(
                fmaf(sh_g, __low2float(s_val_pre.p3), b1.z),
                fmaf(sh_g, __high2float(s_val_pre.p3), b1.w));
            b0 = make_float4(__low2float(p0), __high2float(p0), __low2float(p1), __high2float(p1));
            b1 = make_float4(__low2float(p2), __high2float(p2), __low2float(p3), __high2float(p3));
        }
    }

    __shared__ __align__(16) float smem[k_threads >> 5];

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
        const float inj =
            (StreamsPerCta == 1) ? inj_single : (inject_w_coh != nullptr ? inject_w_coh[tc] : 1.0f);
        Bf16x8 h_new{};
        float ss = 0.0f;
        if (tid < n_vec) {
            Bf16x8 h_old{};
            if constexpr (StreamsPerCta == 1) {
                h_old = h_old_single;
            } else if constexpr (EvictHcState) {
                h_old = u4_to_bf16x8(seppia::kernels::l2::ld_kv<seppia::kernels::l2::Evict::first>(
                    hc_state_coh + hc_vec_off, pol_first));
            } else {
                h_old = u4_to_bf16x8(hc_state_coh[hc_vec_off]);
            }
            h_new = combine_vec8<false, WithNorm, HasCvec>(h_old, b0, b1, Bf16x8{}, 0.0f, inj,
                                                           cvec_dir, tid, ss);
            if constexpr (EvictHcState) {
                seppia::kernels::l2::st16<seppia::kernels::l2::Evict::first>(
                    hc_state_coh + hc_vec_off, bf16x8_to_u4(h_new), pol_first);
            } else {
                hc_state_coh[hc_vec_off] = bf16x8_to_u4(h_new);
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
    const float inj = inject_w != nullptr ? inject_w[tc] : 1.0f;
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
        reinterpret_cast<const float4*>(cvec_dir), slot_idx, top_k, experts, 0u));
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


__global__ void __launch_bounds__(k_threads)
qsa_qkv_prep_slots_kernel(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                          int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                          const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                          __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                          const kernels::SlotInput* __restrict__ slots_dev,
                          const kernels::TreeSpec* __restrict__ slot_trees_dev,
                          const int64_t* __restrict__ slot_rope_deltas_dev, int bucket_slots,
                          int q_heads, int kv_heads, int total_slots, int head_dim, int rotary_dim,
                          float eps, float neg_2_log_theta_over_d, bool apply_rope,
                          QsaDirectKvStore kv_store, uint32_t zero_opaque) {
    __shared__ float smem[k_threads >> 5];
    __shared__ float s_rot[k_threads];
    __shared__ int64_t s_pos;
    __shared__ int s_phys_page;
    __shared__ int s_kv_sub;

    const int blk = static_cast<int>(blockIdx.x);
    const int row_idx = blk / total_slots;
    const int slot = blk - row_idx * total_slots;
    const int tid = static_cast<int>(threadIdx.x);
    const bool direct_kv = (kv_store.k_cache != nullptr && kv_store.v_cache != nullptr);

    kernels::pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const int b = find_slot_row(slots_dev, bucket_slots, row_idx);
        if (b >= 0) {
            const kernels::SlotInput slot = slots_dev[b];
            const int dt = row_idx - slot.offset_rows;
            const int pos_off =
                (slot_trees_dev != nullptr && dt >= 0 && dt < kernels::k_max_tree_nodes)
                    ? static_cast<int>(slot_trees_dev[b].depth[dt])
                    : dt;
            const int64_t rope_delta =
                (slot_rope_deltas_dev != nullptr && slot.slot_id >= 0)
                    ? slot_rope_deltas_dev[slot.slot_id]
                    : 0;
            s_pos = static_cast<int64_t>(slot.seq_tokens) + rope_delta + pos_off;
            if (direct_kv) {
                const int64_t kv_pos = static_cast<int64_t>(slot.seq_tokens) + dt;
                const int lp = static_cast<int>(kv_pos >> 4);
                s_kv_sub = static_cast<int>(kv_pos & 15);
                s_phys_page =
                    (lp >= 0 && lp < kv_store.max_pages_per_slot)
                        ? kv_store.block_tables[static_cast<int64_t>(slot.slot_id) *
                                                    kv_store.max_pages_per_slot +
                                                lp]
                        : -1;
            } else {
                s_kv_sub = 0;
                s_phys_page = -1;
            }
        } else {
            s_pos = -1;
            s_kv_sub = 0;
            s_phys_page = -1;
        }
    }
    __syncthreads();
    if (s_pos < 0) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int sub = s_kv_sub;
    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        const __nv_bfloat16 val =
            (tid < head_dim) ? v_src[static_cast<int64_t>(row_idx) * v_row_stride +
                                     static_cast<int64_t>(vh) * head_dim + tid]
                             : __nv_bfloat16{};
        if (direct_kv) {
            if (s_phys_page >= 0) {
                char* const v_page = static_cast<char*>(kv_store.v_cache) +
                                     static_cast<int64_t>(s_phys_page) *
                                         kv_store.v_page_stride_bytes;
                const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + vh;
                const int64_t sub_off = sub_tok_h * head_dim;
                if (kv_store.kv_fmt == kv::Format::fp8) {
                    char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                           static_cast<int64_t>(s_phys_page) *
                                               kv_store.aux_page_stride_bytes;
                    kernels::attn::detail::gqa_fp8_store_block<k_threads>(
                        tid < head_dim ? __bfloat162float(val) : 0.0f, tid, head_dim, smem,
                        reinterpret_cast<uint8_t*>(v_page) + sub_off,
                        &(reinterpret_cast<float2*>(aux_page)[sub_tok_h].y));
                } else if (kv_store.kv_fmt == kv::Format::int8) {
                    char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                           static_cast<int64_t>(s_phys_page) *
                                               kv_store.aux_page_stride_bytes;
                    const int groups = head_dim >> 5;
                    kernels::attn::detail::gqa_i8_store_warp32(
                        tid < head_dim ? __bfloat162float(val) : 0.0f, tid, head_dim,
                        reinterpret_cast<int8_t*>(v_page) + sub_off,
                        reinterpret_cast<uint16_t*>(aux_page) + sub_tok_h * (2 * groups) + groups);
                } else if (tid < head_dim) {
                    reinterpret_cast<__nv_bfloat16*>(v_page)[sub_off + tid] = val;
                }
            }
        } else if (tid < head_dim) {
            const int64_t dst_off =
                (static_cast<int64_t>(row_idx) * kv_heads + vh) * head_dim + tid;
            v_out[dst_off] = val;
        }
        kernels::pdl_launch_dependents();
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
        src = qg + static_cast<int64_t>(row_idx) * qg_row_stride +
              static_cast<int64_t>(slot) * (2 * head_dim);
        dst = q_out + (static_cast<int64_t>(row_idx) * q_heads + slot) * head_dim;
        norm_w = q_norm_w;
    } else {
        const int kh = slot - q_heads;
        src = k_src + static_cast<int64_t>(row_idx) * k_row_stride +
              static_cast<int64_t>(kh) * head_dim;
        if (direct_kv) {
            if (s_phys_page < 0) {
                kernels::pdl_launch_dependents();
                return;
            }
            char* const k_page = static_cast<char*>(kv_store.k_cache) +
                                 static_cast<int64_t>(s_phys_page) * kv_store.k_page_stride_bytes;
            const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + kh;
            const int64_t sub_off = sub_tok_h * head_dim;
            if (kv_store.kv_fmt == kv::Format::fp8) {
                char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                       static_cast<int64_t>(s_phys_page) *
                                           kv_store.aux_page_stride_bytes;
                dst_fp8 = reinterpret_cast<uint8_t*>(k_page) + sub_off;
                dst_fp8_scale = &(reinterpret_cast<float2*>(aux_page)[sub_tok_h].x);
            } else if (kv_store.kv_fmt == kv::Format::int8) {
                char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                       static_cast<int64_t>(s_phys_page) *
                                           kv_store.aux_page_stride_bytes;
                const int groups = head_dim >> 5;
                dst_i8 = reinterpret_cast<int8_t*>(k_page) + sub_off;
                dst_i8_scales =
                    reinterpret_cast<uint16_t*>(aux_page) + sub_tok_h * (2 * groups);
            } else {
                dst = reinterpret_cast<__nv_bfloat16*>(k_page) + sub_off;
            }
        } else {
            dst = k_out + (static_cast<int64_t>(row_idx) * kv_heads + kh) * head_dim;
        }
        norm_w = k_norm_w;
    }

    slot_rmsnorm_neox_rope<k_threads>(src, norm_w, dst, head_dim, rotary_dim, eps,
                                      neg_2_log_theta_over_d, s_pos, apply_rope, smem, s_rot,
                                      dst_fp8, dst_fp8_scale, dst_i8, dst_i8_scales);
    kernels::pdl_launch_dependents();
}

}  // namespace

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
                 "hybrid_ops::hc_post_combine: missing block output");
    SEPPIA_CHECK(!has_shared || shared_gate_logit != nullptr,
                 "hybrid_ops::hc_post_combine: missing shared_gate_logit");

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
    SEPPIA_CHECK(!block_is_f32, "hybrid_ops::hc_post_combine: unexpected f32 block without shared");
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
                 "hybrid_ops::hc_post_combine_moe_slots: missing moe slot inputs");
    SEPPIA_CHECK(!has_shared || shared_gate_logit != nullptr,
                 "hybrid_ops::hc_post_combine_moe_slots: missing shared_gate_logit");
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
    SEPPIA_CHECK(src != nullptr && dst != nullptr, "hybrid_ops::select_last_row_bf16: null pointer");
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
    detail::rope_sincos_cody_waite(pair, pos, neg_2_log_theta_over_d, s, c);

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
                 "hybrid_ops::apply_imrope_neox_bf16: invalid arguments");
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
                 "hybrid_ops::mtp_concat_eh_bf16: null pointer");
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
                 "hybrid_ops::qsa_qkv_prep_bf16: null pointer");
    SEPPIA_CHECK(!direct_kv || (v_src != nullptr &&
                                (kv.kv_fmt == kv::Format::bf16 ||
                                 (kv.kv_fmt == kv::Format::fp8 && kv.aux_cache != nullptr) ||
                                 (kv.kv_fmt == kv::Format::int8 && kv.aux_cache != nullptr &&
                                  (head_dim % 32) == 0))),
                 "hybrid_ops::qsa_qkv_prep_bf16: invalid direct kv store");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "hybrid_ops::qsa_qkv_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!apply_rope || rotary_dim == 0 || rope_theta > 1.0f,
                 "hybrid_ops::qsa_qkv_prep_bf16: invalid rope_theta");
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

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(ba != nullptr && a_log != nullptr && dt_bias != nullptr && g_out != nullptr &&
                     beta_out != nullptr && v_heads > 0 && ba_row_stride >= 2 * v_heads,
                 "hybrid_ops::gdn_compute_gates_strided: invalid arguments");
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
                       "hybrid_ops::scale_bf16_unpad: invalid arguments", stream);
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
                 "hybrid_ops::mask_inactive_router_rows: null pointer");
    const int total = tokens * top_k;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    const bool use_pdl = pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(mask_inactive_router_rows_kernel, dim3(grid),
                                           dim3(k_threads), 0, stream, use_pdl, top_idx, top_wts,
                                           tokens, top_k, active_rows_dev));
}

void qsa_qkv_prep_slots_bf16(const __nv_bfloat16* qg, int qg_row_stride,
                             const __nv_bfloat16* k_src, int k_row_stride,
                             const __nv_bfloat16* v_src, int v_row_stride, const float* q_norm_w,
                             const float* k_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int max_rows, int q_heads, int kv_heads,
                             int head_dim, int rotary_dim, float eps, float rope_theta,
                             bool apply_rope, cudaStream_t stream,
                             const QsaDirectKvStore* kv_store,
                             const kernels::TreeSpec* slot_trees_dev,
                             const int64_t* slot_rope_deltas_dev) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    QsaDirectKvStore kv = kv_store != nullptr ? *kv_store : QsaDirectKvStore{};
    if (kv.k_cache != nullptr && kv.v_cache != nullptr) {
        SEPPIA_CHECK(kv.block_tables != nullptr && kv.max_pages_per_slot > 0 &&
                         (kv.kv_fmt == kv::Format::bf16 ||
                          (kv.kv_fmt == kv::Format::fp8 && kv.aux_cache != nullptr) ||
                          (kv.kv_fmt == kv::Format::int8 && kv.aux_cache != nullptr &&
                           (head_dim % 32) == 0)),
                     "hybrid_ops::qsa_qkv_prep_slots_bf16: invalid direct kv store");
        const int64_t default_stride =
            static_cast<int64_t>(kernels::attn::gqa_k_bytes(
                kv.kv_fmt, kernels::attn::k_kv_page_tokens, kv_heads, head_dim));
        if (kv.k_page_stride_bytes <= 0) kv.k_page_stride_bytes = default_stride;
        if (kv.v_page_stride_bytes <= 0) kv.v_page_stride_bytes = default_stride;
        if ((kv.kv_fmt == kv::Format::fp8 || kv.kv_fmt == kv::Format::int8) &&
            kv.aux_page_stride_bytes <= 0) {
            kv.aux_page_stride_bytes =
                static_cast<int64_t>(kernels::attn::gqa_aux_bytes(
                    kv.kv_fmt, kernels::attn::k_kv_page_tokens, kv_heads, head_dim));
        }
    }
    const int total_slots = q_heads + 2 * kv_heads;
    const float neg_2_log_theta_over_d =
        rotary_dim > 0 ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                            static_cast<double>(rotary_dim))
                       : 0.0f;
    const dim3 grid(static_cast<unsigned>(max_rows * total_slots));
    CUDA_CHECK(kernels::pdl_launch(qsa_qkv_prep_slots_kernel, grid, dim3(k_threads), 0, stream,
                                   kernels::pdl_device_enabled(), qg, qg_row_stride, k_src,
                                   k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
                                   k_out, v_out, slots_dev, slot_trees_dev, slot_rope_deltas_dev,
                                   bucket_slots, q_heads, kv_heads, total_slots, head_dim,
                                   rotary_dim, eps, neg_2_log_theta_over_d, apply_rope, kv, 0u));
}

__global__ void __launch_bounds__(k_threads)
copy_strided_bf16_kernel(const __nv_bfloat16* __restrict__ src, int src_row_stride,
                         __nv_bfloat16* __restrict__ dst, int dst_row_stride, int rows, int cols,
                         uint32_t zero_opaque) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    kernels::pdl_wait_fenced(zero_opaque);
    const int total = rows * cols;
    if (idx < total) {
        const int r = idx / cols;
        const int c = idx - r * cols;
        dst[static_cast<int64_t>(r) * dst_row_stride + c] =
            src[static_cast<int64_t>(r) * src_row_stride + c];
    }
    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(32)
apply_solo_step_args_kernel(const SoloStepArgs* __restrict__ args, int64_t* __restrict__ dev_pos,
                            int32_t* __restrict__ dev_ple_prev, int ple_prev_cap,
                            uint32_t zero_opaque) {
    kernels::pdl_wait_fenced(zero_opaque);
    if (threadIdx.x == 0) {
        if (dev_pos != nullptr) {
            dev_pos[0] = args->verify_pos[0];
            dev_pos[1] = args->verify_pos[1];
        }
        if (dev_ple_prev != nullptr && ple_prev_cap > 0) {
            const int n = min(args->ple_prev_count, min(ple_prev_cap, k_max_ple_ngram));
            for (int i = 0; i < n; ++i) {
                dev_ple_prev[i] = args->ple_prev[i];
            }
        }
    }
    kernels::pdl_launch_dependents();
}

__device__ __forceinline__ void solo_compute_sorted_topk_probs(const float* vals, int k,
                                                               float temperature, float top_p,
                                                               float min_p, float softcap,
                                                               float* probs) {
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const float zmax = kernels::head::detail::transform_logit(vals[0], softcap, inv_sc, inv_t);
    const float min_z =
        (min_p > 0.0f) ? (min_p >= 1.0f ? zmax : fminf(zmax + logf(min_p), zmax)) : -CUDART_INF_F;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float z = kernels::head::detail::transform_logit(vals[i], softcap, inv_sc, inv_t);
        const float w = (i == 0 || z >= min_z) ? expf(z - zmax) : 0.0f;
        probs[i] = w;
        sum += w;
    }
    if (sum > 0.0f && sum == sum) {
        const float inv_sum = 1.0f / sum;
        for (int i = 0; i < k; ++i) probs[i] *= inv_sum;
    } else {
        probs[0] = 1.0f;
        for (int i = 1; i < k; ++i) probs[i] = 0.0f;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cdf = 0.0f;
        float kept_sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            const float p = probs[i];
            const bool keep = (i == 0) || (p > 0.0f && cdf < top_p);
            cdf += p;
            if (keep) {
                kept_sum += p;
            } else {
                probs[i] = 0.0f;
            }
        }
        if (kept_sum > 0.0f && kept_sum == kept_sum) {
            const float inv_k = 1.0f / kept_sum;
            for (int i = 0; i < k; ++i) probs[i] *= inv_k;
        } else {
            probs[0] = 1.0f;
            for (int i = 1; i < k; ++i) probs[i] = 0.0f;
        }
    }
}

__device__ __forceinline__ int32_t solo_sample_cdf_topk(const int32_t* ids, const float* probs,
                                                        int k, float u) {
    float cdf = 0.0f;
    int32_t last_valid = -1;
    for (int i = 0; i < k; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || id == 0x7FFFFFFF) continue;
        const float p = probs[i];
        if (p > 0.0f) {
            last_valid = id;
            cdf += p;
            if (cdf > u) return id;
        }
    }
    return last_valid;
}

__global__ void __launch_bounds__(32)
verify_accept_tree_topk_dev_kernel(const int32_t* __restrict__ topk_ids,
                                   const float* __restrict__ topk_vals, int row_stride,
                                   const kernels::TreeSpec* __restrict__ tree_spec,
                                   const SoloStepArgs* __restrict__ args,
                                   kernels::head::AcceptResult* __restrict__ accept_out,
                                   kernels::TreeCommit* __restrict__ commit_out,
                                   int32_t* __restrict__ emitted_out) {
    __shared__ float probs[kernels::head::k_max_pruned_topk];
    if (threadIdx.x != 0) return;
    const int n_nodes = tree_spec->num_nodes;
    const int eff_k = (args->top_k > 0 && args->top_k < row_stride) ? args->top_k : row_stride;
    const float temperature = args->temperature;
    const float top_p = args->top_p;
    const float min_p = args->min_p;
    const float softcap = args->softcap;
    const unsigned long long seed = static_cast<unsigned long long>(args->rng_seed);
    const unsigned long long counter = static_cast<unsigned long long>(args->rng_counter);
    int cur = 0;
    int accepted = 0;
    commit_out->path[0] = 0;
    for (;;) {
        const int32_t* ids = topk_ids + static_cast<std::size_t>(cur) * row_stride;
        const float* vals = topk_vals + static_cast<std::size_t>(cur) * row_stride;
        solo_compute_sorted_topk_probs(vals, eff_k, temperature, top_p, min_p, softcap, probs);
        const float u =
            static_cast<float>(kernels::head::detail::random_bits(
                seed, counter + static_cast<unsigned long long>(accepted), 0x544F504Bu, 0u)) *
            (1.0f / 16777216.0f);
        const int32_t pred = solo_sample_cdf_topk(ids, probs, eff_k, u);
        emitted_out[accepted] = pred;
        int next_c = -1;
        uint32_t cm = (pred >= 0) ? static_cast<uint32_t>(tree_spec->child_mask[cur]) : 0u;
        while (cm != 0u) {
            const int c = __ffs(static_cast<int>(cm)) - 1;
            cm &= (cm - 1u);
            if (c > cur && c < n_nodes && tree_spec->tokens[c] == pred) {
                next_c = c;
                break;
            }
        }
        if (next_c < 0 || accepted + 1 >= n_nodes) {
            accept_out->accepted = accepted;
            accept_out->next = pred;
            commit_out->count = accepted + 1;
            return;
        }
        ++accepted;
        commit_out->path[accepted] = static_cast<int16_t>(next_c);
        cur = next_c;
    }
}

__global__ void __launch_bounds__(k_threads)
zero_inactive_rows_bf16_kernel(__nv_bfloat16* __restrict__ rows_bf16,
                               const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                               int cols, uint32_t pdl_tag) {
    (void)pdl_tag;
    kernels::pdl_wait();
    const int row = static_cast<int>(blockIdx.x);
    bool active = false;
    for (int b = 0; b < bucket_slots; ++b) {
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id >= 0 && row >= s.offset_rows && row < s.offset_rows + 1 + s.draft_tokens) {
            active = true;
            break;
        }
    }
    if (!active) {
        __nv_bfloat16* dst = rows_bf16 + static_cast<std::size_t>(row) * cols;
        const int tid = static_cast<int>(threadIdx.x);
        if ((cols & 7) == 0) {
            auto* dst4 = reinterpret_cast<uint4*>(dst);
            const int n4 = cols >> 3;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int i = tid; i < n4; i += k_threads) dst4[i] = z;
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            for (int i = tid; i < cols; i += k_threads) dst[i] = z;
        }
    }
    kernels::pdl_trigger();
}

void copy_strided_bf16(const __nv_bfloat16* src, int src_row_stride, __nv_bfloat16* dst,
                       int dst_row_stride, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr && src_row_stride >= cols &&
                     dst_row_stride >= cols,
                 "hybrid_ops::copy_strided_bf16: invalid arguments");
    const int total = rows * cols;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(total, k_threads)));
    CUDA_CHECK(kernels::pdl_launch(copy_strided_bf16_kernel, grid, dim3(k_threads), 0, stream,
                                   kernels::pdl_device_enabled(), src, src_row_stride, dst,
                                   dst_row_stride, rows, cols, 0u));
}

void zero_inactive_rows_bf16(__nv_bfloat16* rows_bf16, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int batch_rows, int cols, cudaStream_t stream) {
    if (batch_rows <= 0 || cols <= 0 || bucket_slots <= 0) return;
    SEPPIA_CHECK(rows_bf16 != nullptr && slots_dev != nullptr,
                 "hybrid_ops::zero_inactive_rows_bf16: null pointer");
    CUDA_CHECK(kernels::pdl_launch(zero_inactive_rows_bf16_kernel,
                                   dim3(static_cast<unsigned>(batch_rows)), dim3(k_threads), 0,
                                   stream, kernels::pdl_device_enabled(), rows_bf16, slots_dev,
                                   bucket_slots, cols, 0u));
}

void apply_solo_step_args(const SoloStepArgs* args_dev, int64_t* dev_pos, int32_t* dev_ple_prev,
                          int ple_prev_cap, cudaStream_t stream) {
    SEPPIA_CHECK(args_dev != nullptr, "hybrid_ops::apply_solo_step_args: null args");
    CUDA_CHECK(kernels::pdl_launch(apply_solo_step_args_kernel, dim3(1), dim3(32), 0, stream,
                                   kernels::pdl_device_enabled(), args_dev, dev_pos, dev_ple_prev,
                                   ple_prev_cap, 0u));
}

void verify_accept_tree_topk_dev(const int32_t* topk_ids, const float* topk_vals, int top_k,
                                 const kernels::TreeSpec* tree_spec_dev,
                                 const SoloStepArgs* args_dev,
                                 kernels::head::AcceptResult* accept_out,
                                 kernels::TreeCommit* commit_out, int32_t* emitted_out,
                                 cudaStream_t stream) {
    SEPPIA_CHECK(topk_ids != nullptr && topk_vals != nullptr && tree_spec_dev != nullptr &&
                     args_dev != nullptr && accept_out != nullptr && commit_out != nullptr &&
                     emitted_out != nullptr && top_k > 0 &&
                     top_k <= kernels::head::k_max_pruned_topk,
                 "hybrid_ops::verify_accept_tree_topk_dev: invalid arguments");
    verify_accept_tree_topk_dev_kernel<<<1, 32, 0, stream>>>(
        topk_ids, topk_vals, top_k, tree_spec_dev, args_dev, accept_out, commit_out, emitted_out);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(32)
patch_batch_draft_tokens_kernel(int32_t* __restrict__ batch_tokens,
                                int32_t* __restrict__ sampler_draft_tokens,
                                const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                                const int32_t* const* __restrict__ src_tokens_ptr_dev,
                                const int32_t* __restrict__ src_stride_dev,
                                const int8_t* __restrict__ src_slot_idx_dev, int max_rows) {
    const int32_t* const src_tokens = *src_tokens_ptr_dev;
    if (src_tokens == nullptr) return;
    const int stride = *src_stride_dev;
    if (stride <= 0) return;
    const int lane = static_cast<int>(threadIdx.x);
    for (int b = 0; b < bucket_slots; ++b) {
        const int src_idx = static_cast<int>(src_slot_idx_dev[b]);
        if (src_idx < 0) continue;
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id < 0 || s.draft_tokens <= 0) continue;
        const int draft_base = s.offset_rows - b;
        const int32_t* const src_row =
            src_tokens + static_cast<std::size_t>(src_idx) * static_cast<std::size_t>(stride);
        for (int j = lane; j < s.draft_tokens; j += 32) {
            const int32_t tok = src_row[j];
            if (s.offset_rows + 1 + j < max_rows) {
                batch_tokens[s.offset_rows + 1 + j] = tok;
            }
            if (sampler_draft_tokens != nullptr && draft_base + j >= 0 &&
                draft_base + j < max_rows) {
                sampler_draft_tokens[draft_base + j] = tok;
            }
        }
    }
}

void patch_batch_draft_tokens(int32_t* batch_tokens, int32_t* sampler_draft_tokens,
                              const kernels::SlotInput* slots_dev, int bucket_slots,
                              const int32_t* const* src_tokens_ptr_dev,
                              const int32_t* src_stride_dev, const int8_t* src_slot_idx_dev,
                              int max_rows, cudaStream_t stream) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(batch_tokens != nullptr && slots_dev != nullptr &&
                     src_tokens_ptr_dev != nullptr && src_stride_dev != nullptr &&
                     src_slot_idx_dev != nullptr,
                 "hybrid_ops::patch_batch_draft_tokens: null pointer");
    patch_batch_draft_tokens_kernel<<<1, 32, 0, stream>>>(
        batch_tokens, sampler_draft_tokens, slots_dev, bucket_slots, src_tokens_ptr_dev,
        src_stride_dev, src_slot_idx_dev, max_rows);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(32)
patch_batch_tree_specs_kernel(int32_t* __restrict__ batch_tokens,
                              kernels::TreeSpec* __restrict__ dst_trees,
                              const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                              const kernels::TreeSpec* const* __restrict__ src_trees_ptr_dev,
                              const int8_t* __restrict__ src_slot_idx_dev, int max_rows) {
    const kernels::TreeSpec* const src_trees = *src_trees_ptr_dev;
    if (src_trees == nullptr) return;
    const int lane = static_cast<int>(threadIdx.x);
    constexpr int k_words = static_cast<int>(sizeof(kernels::TreeSpec) / sizeof(uint32_t));
    for (int b = 0; b < bucket_slots; ++b) {
        const int src_idx = static_cast<int>(src_slot_idx_dev[b]);
        if (src_idx < 0) continue;
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id < 0) continue;
        const auto* const src_u32 = reinterpret_cast<const uint32_t*>(src_trees + src_idx);
        auto* const dst_u32 = reinterpret_cast<uint32_t*>(dst_trees + b);
        for (int w = lane; w < k_words; w += 32) dst_u32[w] = src_u32[w];
        __syncwarp();
        if (lane == 0) {
            const int n_nodes = max(
                1, min(dst_trees[b].num_nodes,
                       min(1 + max(0, s.draft_tokens), kernels::k_max_tree_nodes)));
            dst_trees[b].num_nodes = n_nodes;
            if (s.offset_rows >= 0 && s.offset_rows < max_rows) {
                dst_trees[b].tokens[0] = batch_tokens[s.offset_rows];
            }
            for (int j = 1; j < n_nodes; ++j) {
                if (s.offset_rows + j < max_rows) {
                    batch_tokens[s.offset_rows + j] = dst_trees[b].tokens[j];
                }
            }
        }
        __syncwarp();
    }
}

void patch_batch_tree_specs(int32_t* batch_tokens, kernels::TreeSpec* dst_trees_dev,
                            const kernels::SlotInput* slots_dev, int bucket_slots,
                            const kernels::TreeSpec* const* src_trees_ptr_dev,
                            const int8_t* src_slot_idx_dev, int max_rows, cudaStream_t stream) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(batch_tokens != nullptr && dst_trees_dev != nullptr && slots_dev != nullptr &&
                     src_trees_ptr_dev != nullptr && src_slot_idx_dev != nullptr,
                 "hybrid_ops::patch_batch_tree_specs: null pointer");
    patch_batch_tree_specs_kernel<<<1, 32, 0, stream>>>(
        batch_tokens, dst_trees_dev, slots_dev, bucket_slots, src_trees_ptr_dev, src_slot_idx_dev,
        max_rows);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::hybrid_ops
