#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/pdl.cuh"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_gate_threads = 256;
constexpr int k_warps = 4;
constexpr int k_rows_per_warp = 2;
constexpr int k_cta_rows = k_warps * k_rows_per_warp;
constexpr int k_threads = k_warps * 32;
constexpr int k_g16_warps = 4;
constexpr int k_g16_rows_per_warp = 4;
constexpr int k_g16_cta_rows = k_g16_warps * k_g16_rows_per_warp;
constexpr int k_g16_threads = k_g16_warps * 32;
constexpr int k_g16_chunk = 8;
constexpr int k_c16_rec_warps = 8;
constexpr int k_c16_rows_per_warp = 2;
constexpr int k_c16_cta_rows = k_c16_rec_warps * k_c16_rows_per_warp;
constexpr int k_c16_threads = (k_c16_rec_warps + 1) * 32;
constexpr int k_c16_chunk = 8;

__device__ __forceinline__ float gdn_row_sums(const float (&partial)[4], int lane) {
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? partial[2] : partial[0]) +
                        __shfl_xor_sync(0xFFFFFFFFu, upper16 ? partial[0] : partial[2], 16);
    const float pair1 = (upper16 ? partial[3] : partial[1]) +
                        __shfl_xor_sync(0xFFFFFFFFu, upper16 ? partial[1] : partial[3], 16);
    const bool upper8 = (lane & 8) != 0;
    float sum =
        (upper8 ? pair1 : pair0) + __shfl_xor_sync(0xFFFFFFFFu, upper8 ? pair0 : pair1, 8);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    return sum;
}

__device__ __forceinline__ float gdn_2row_sums(float a0, float a1, int lane) {
    const bool upper16 = (lane & 16) != 0;
    float sum =
        (upper16 ? a1 : a0) + __shfl_xor_sync(0xFFFFFFFFu, upper16 ? a0 : a1, 16);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    return sum;
}

template <class V>
__device__ __forceinline__ void gdn_update_2rows(typename V::Vec& s0, typename V::Vec& s1,
                                                 typename V::Vec kv, float decay, float beta_t,
                                                 float v_owned, int lane) {
    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float kv_mem = gdn_2row_sums(V::dot(s0, kv), V::dot(s1, kv), lane);
    const float delta_owned = (v_owned - kv_mem) * beta_t;
    const float d0 = __shfl_sync(0xFFFFFFFFu, delta_owned, 0);
    const float d1 = __shfl_sync(0xFFFFFFFFu, delta_owned, 16);
    s0 = V::fma(kv, d0, s0);
    s1 = V::fma(kv, d1, s1);
}

template <class V>
__device__ __forceinline__ void gdn_step_2rows_out(typename V::Vec& s0, typename V::Vec& s1,
                                                   typename V::Vec qv, typename V::Vec kv,
                                                   float decay, float beta_t, float v_owned,
                                                   int lane, __nv_bfloat16* __restrict__ out_ptr) {
    gdn_update_2rows<V>(s0, s1, kv, decay, beta_t, v_owned, lane);
    const float o_owned = gdn_2row_sums(V::dot(s0, qv), V::dot(s1, qv), lane);
    const float o0 = __shfl_sync(0xFFFFFFFFu, o_owned, 0);
    const float o1 = __shfl_sync(0xFFFFFFFFu, o_owned, 16);
    if (lane == 0) {
        detail::store_out_pair<__nv_bfloat16>(out_ptr, o0, o1);
    }
}

template <bool k_evict>
__device__ __forceinline__ float4 load_state_f32x4_256b(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 r;
    if constexpr (k_evict) {
        if constexpr (l2::k_hinted<l2::Evict::first>) {
            const uint64_t pol = l2::policy<l2::Evict::first>();
            asm volatile(
                "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                : "l"(p), "l"(pol)
                : "memory");
        } else {
            asm volatile("ld.global.cg.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                         : "l"(p)
                         : "memory");
        }
    } else {
        if constexpr (l2::k_hinted<l2::Evict::last>) {
            const uint64_t pol = l2::policy<l2::Evict::last>();
            asm volatile(
                "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                : "l"(p), "l"(pol)
                : "memory");
        } else {
            asm volatile("ld.global.cg.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                         : "l"(p)
                         : "memory");
        }
    }
    return r;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

template <class V>
__device__ __forceinline__ void gdn_update_4rows(typename V::Vec (&s)[4], typename V::Vec kv,
                                                 float decay, float beta_t, float v_owned,
                                                 int lane) {
    float pk[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        s[r] = V::scale(s[r], decay);
        pk[r] = V::dot(s[r], kv);
    }
    const float kv_mem = gdn_row_sums(pk, lane);
    const float delta_owned = (v_owned - kv_mem) * beta_t;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float delta = __shfl_sync(0xFFFFFFFFu, delta_owned, r * 8);
        s[r] = V::fma(kv, delta, s[r]);
    }
}

template <class V>
__device__ __forceinline__ void gdn_step_4rows_out(typename V::Vec (&s)[4], typename V::Vec qv,
                                                   typename V::Vec kv, float decay, float beta_t,
                                                   float v_owned, int lane,
                                                   __nv_bfloat16* __restrict__ out_ptr) {
    gdn_update_4rows<V>(s, kv, decay, beta_t, v_owned, lane);
    float pq[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        pq[r] = V::dot(s[r], qv);
    }
    const float o_owned = gdn_row_sums(pq, lane);
    const float o0 = __shfl_sync(0xFFFFFFFFu, o_owned, 0);
    const float o1 = __shfl_sync(0xFFFFFFFFu, o_owned, 8);
    const float o2 = __shfl_sync(0xFFFFFFFFu, o_owned, 16);
    const float o3 = __shfl_sync(0xFFFFFFFFu, o_owned, 24);
    if (lane == 0) {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(o0, o1);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(o2, o3);
        *reinterpret_cast<uint2*>(out_ptr) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                       *reinterpret_cast<const uint32_t*>(&p1));
    }
}

template <class DstFn>
__device__ __forceinline__ void conv1d_chunk_ch(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    int conv_ch, int base, int chunk, std::size_t qkv_dim_sz,
    __nv_bfloat16* __restrict__ cin_dst, __nv_bfloat16* __restrict__ qkv_dst, bool write_cin,
    bool write_qkv, float& h0, float& h1, float& h2, DstFn&& store_y) {
    const float4 cw = detail::load_conv_w4(conv_w, conv_ch);
    for (int c = 0; c < chunk; ++c) {
        const std::size_t t_sz = static_cast<std::size_t>(base + c);
        const __nv_bfloat16 x_raw = qkv_raw[t_sz * qkv_stride + conv_ch];
        if (write_cin) cin_dst[t_sz * qkv_dim_sz + conv_ch] = x_raw;
        const float xt = __bfloat162float(x_raw);
        const float acc = fmaf(cw.w, xt, fmaf(cw.z, h2, fmaf(cw.y, h1, cw.x * h0)));
        h0 = h1;
        h1 = h2;
        h2 = xt;
        const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(silu_f32(acc));
        if (write_qkv) qkv_dst[t_sz * qkv_dim_sz + conv_ch] = y_bf16;
        store_y(c, y_bf16);
    }
}

__global__ void __launch_bounds__(k_gate_threads)
compute_gates_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                     const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                     int total, int v_heads, bool a_is_neg_exp, float* __restrict__ g_out,
                     float* __restrict__ beta_out) {
    const int idx = static_cast<int>(blockIdx.x) * k_gate_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int h = idx % v_heads;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    const float a_val = __bfloat162float(a[idx]) + dt_b;
    g_out[idx] = neg_a * softplus_f32(a_val);
    beta_out[idx] = sigmoid_f32(__bfloat162float(b[idx]));
    pdl_trigger();
}

template <int k_head_dim>
struct VecTraits;

template <>
struct VecTraits<128> {
    using Vec = float4;
    static constexpr int k_elems = 4;

    __device__ __forceinline__ static Vec zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

    template <class StateT, bool k_evict = true>
    __device__ __forceinline__ static Vec load_state(const StateT* p) {
        if constexpr (std::is_same_v<StateT, __half>) {
            const uint2 u =
                k_evict ? l2::load_u32x2_cs(p) : *reinterpret_cast<const uint2*>(p);
            const float2 p0 = unpack_f16x2(u.x);
            const float2 p1 = unpack_f16x2(u.y);
            return make_float4(p0.x, p0.y, p1.x, p1.y);
        } else {
            if constexpr (k_evict) return l2::load_f32x4_cs(p);
            else {
                const uint64_t pol = l2::policy<l2::Evict::last>();
                const uint4 u = l2::ld_kv<l2::Evict::last>(p, pol);
                return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                                   __uint_as_float(u.z), __uint_as_float(u.w));
            }
        }
    }

    template <class StateT, bool k_evict = true>
    __device__ __forceinline__ static void store_state(StateT* p, Vec v) {
        if constexpr (std::is_same_v<StateT, __half>) {
            const uint2 u = make_uint2(pack_f16x2(v.x, v.y), pack_f16x2(v.z, v.w));
            if constexpr (k_evict) l2::store_u32x2_cs(p, u);
            else *reinterpret_cast<uint2*>(p) = u;
        } else {
            if constexpr (k_evict) l2::store_f32x4_cs(p, v);
            else {
                const uint64_t pol = l2::policy<l2::Evict::last>();
                const uint4 u = make_uint4(__float_as_uint(v.x), __float_as_uint(v.y),
                                           __float_as_uint(v.z), __float_as_uint(v.w));
                l2::st16<l2::Evict::last>(p, u, pol);
            }
        }
    }

    __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
        return load_bf16x4(p);
    }

    __device__ __forceinline__ static float dot(Vec a, Vec b) { return dot4(a, b); }

    __device__ __forceinline__ static Vec scale(Vec v, float s) {
        return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    }

    __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
        return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z),
                           fmaf(a.w, b, c.w));
    }
};

template <>
struct VecTraits<64> {
    using Vec = float2;
    static constexpr int k_elems = 2;

    __device__ __forceinline__ static Vec zero() { return make_float2(0.0f, 0.0f); }

    template <class StateT, bool k_evict = true>
    __device__ __forceinline__ static Vec load_state(const StateT* p) {
        if constexpr (std::is_same_v<StateT, __half>) {
            return unpack_f16x2(k_evict ? l2::load_u32_cs(p)
                                        : *reinterpret_cast<const uint32_t*>(p));
        } else {
            if constexpr (k_evict) return l2::load_f32x2_cs(p);
            else return *reinterpret_cast<const float2*>(p);
        }
    }

    template <class StateT, bool k_evict = true>
    __device__ __forceinline__ static void store_state(StateT* p, Vec v) {
        if constexpr (std::is_same_v<StateT, __half>) {
            const uint32_t u = pack_f16x2(v.x, v.y);
            if constexpr (k_evict) l2::store_u32_cs(p, u);
            else *reinterpret_cast<uint32_t*>(p) = u;
        } else {
            if constexpr (k_evict) l2::store_f32x2_cs(p, v);
            else *reinterpret_cast<float2*>(p) = v;
        }
    }

    __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
        return make_float2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
    }

    __device__ __forceinline__ static float dot(Vec a, Vec b) {
        return fmaf(a.x, b.x, a.y * b.y);
    }

    __device__ __forceinline__ static Vec scale(Vec v, float s) {
        return make_float2(v.x * s, v.y * s);
    }

    __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
        return make_float2(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y));
    }
};

template <int k_head_dim, class StateT, class OutT, bool k_tiled_heads, bool k_fused_gates,
          bool k_evict_state = true>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_m1_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                         const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                         const float* __restrict__ beta, const __nv_bfloat16* __restrict__ a,
                         const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
                         const float* __restrict__ dt_bias, bool a_is_neg_exp,
                         const StateT* state_in, StateT* state_out, OutT* __restrict__ out,
                         int k_heads, int v_per_k, float eps) {
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    const float neg_a = k_fused_gates ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
    const float dt_b = k_fused_gates ? dt_bias[h] : 0.0f;

    pdl_wait();
    Vec s0 = V::template load_state<StateT, k_evict_state>(state_in + off0);
    Vec s1 = V::template load_state<StateT, k_evict_state>(state_in + off1);
    Vec qv = V::load_bf16(q + static_cast<std::size_t>(hk) * k_head_dim + i0);
    Vec kv = V::load_bf16(k + static_cast<std::size_t>(hk) * k_head_dim + i0);
    const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
    const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
    qv = V::scale(qv, qinv);
    kv = V::scale(kv, kinv);

    float decay;
    float beta_t;
    if constexpr (k_fused_gates) {
        const float g_val = neg_a * softplus_f32(__bfloat162float(a[h]) + dt_b);
        decay = expf(g_val);
        beta_t = sigmoid_f32(__bfloat162float(b[h]));
    } else {
        decay = expf(g[h]);
        beta_t = beta[h];
    }

    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
    const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
    const std::size_t v_base = static_cast<std::size_t>(h) * k_head_dim + j0;
    const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_base));
    const float delta0 = (vf.x - kv_mem0) * beta_t;
    const float delta1 = (vf.y - kv_mem1) * beta_t;
    s0 = V::fma(kv, delta0, s0);
    s1 = V::fma(kv, delta1, s1);

    const float o0 = warp_reduce_sum(V::dot(s0, qv));
    const float o1 = warp_reduce_sum(V::dot(s1, qv));
    if (lane == 0) {
        detail::store_out_pair<OutT>(out + static_cast<std::size_t>(h) * k_head_dim + j0, o0, o1);
    }
    pdl_trigger();

    V::template store_state<StateT, k_evict_state>(state_out + off0, s0);
    V::template store_state<StateT, k_evict_state>(state_out + off1, s1);
}

template <int k_head_dim, class StateT, class OutT, class SnapT, bool k_tiled_heads,
          bool k_fused_gates, bool k_evict_state = true>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                      const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
                      const float* __restrict__ g, const float* __restrict__ beta,
                      const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                      const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                      bool a_is_neg_exp, int gate_stride, const StateT* state_in, StateT* state_out,
                      SnapT* __restrict__ state_snapshots, OutT* __restrict__ out, int k_heads,
                      int v_heads, int v_per_k, int tokens, float eps, int eff_commit,
                      int eff_snap) {
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_layer_stride = static_cast<std::size_t>(v_heads) * state_head_stride;
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    const float neg_a = k_fused_gates ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
    const float dt_b = k_fused_gates ? dt_bias[h] : 0.0f;

    pdl_wait();
    Vec s0 = state_in ? V::template load_state<StateT, k_evict_state>(state_in + off0) : V::zero();
    Vec s1 = state_in ? V::template load_state<StateT, k_evict_state>(state_in + off1) : V::zero();
    if (eff_commit == 0 && state_out) {
        V::template store_state<StateT, k_evict_state>(state_out + off0, s0);
        V::template store_state<StateT, k_evict_state>(state_out + off1, s1);
    }
    for (int t = 0; t < tokens; ++t) {
        Vec qv = V::load_bf16(q + static_cast<std::size_t>(t) * q_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * k_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
        const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
        qv = V::scale(qv, qinv);
        kv = V::scale(kv, kinv);

        const std::size_t gh = static_cast<std::size_t>(t) * gate_stride + h;
        float decay;
        float beta_t;
        if constexpr (k_fused_gates) {
            const float g_val = neg_a * softplus_f32(__bfloat162float(a[gh]) + dt_b);
            decay = expf(g_val);
            beta_t = sigmoid_f32(__bfloat162float(b[gh]));
        } else {
            decay = expf(g[gh]);
            beta_t = beta[gh];
        }

        s0 = V::scale(s0, decay);
        s1 = V::scale(s1, decay);
        const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
        const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
        const std::size_t v_base =
            static_cast<std::size_t>(t) * v_stride + static_cast<std::size_t>(h) * k_head_dim + j0;
        const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_base));
        const float delta0 = (vf.x - kv_mem0) * beta_t;
        const float delta1 = (vf.y - kv_mem1) * beta_t;
        s0 = V::fma(kv, delta0, s0);
        s1 = V::fma(kv, delta1, s1);

        const float o0 = warp_reduce_sum(V::dot(s0, qv));
        const float o1 = warp_reduce_sum(V::dot(s1, qv));
        if (lane == 0) {
            const std::size_t out_base =
                (static_cast<std::size_t>(t) * v_heads + h) * k_head_dim + j0;
            detail::store_out_pair<OutT>(out + out_base, o0, o1);
        }

        if (state_snapshots && t < eff_snap) {
            const std::size_t snap_base = static_cast<std::size_t>(t) * state_layer_stride;
            V::template store_state<SnapT, true>(state_snapshots + snap_base + off0, s0);
            V::template store_state<SnapT, true>(state_snapshots + snap_base + off1, s1);
        }
        if (t + 1 == eff_commit && state_out) {
            V::template store_state<StateT, k_evict_state>(state_out + off0, s0);
            V::template store_state<StateT, k_evict_state>(state_out + off1, s1);
        }
    }
    pdl_trigger();
}

template <bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_norm_gated_128_q8_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const float* state_in, float* state_out, __half* __restrict__ state_snapshots,
    const __nv_bfloat16* __restrict__ z, int z_stride, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    int32_t* __restrict__ head_counters, int k_heads, int v_heads, int v_per_k, int tokens,
    float eps, int eff_commit, int eff_snap, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_layer_stride = static_cast<std::size_t>(v_heads) * state_head_stride;
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    Vec s0 = state_in ? V::template load_state<float, k_evict_state>(state_in + off0) : V::zero();
    Vec s1 = state_in ? V::template load_state<float, k_evict_state>(state_in + off1) : V::zero();
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    if (eff_commit == 0 && state_out) {
        V::template store_state<float, k_evict_state>(state_out + off0, s0);
        V::template store_state<float, k_evict_state>(state_out + off1, s1);
    }
    for (int t = 0; t < tokens; ++t) {
        Vec qv = V::load_bf16(q + static_cast<std::size_t>(t) * q_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * k_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
        const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
        qv = V::scale(qv, qinv);
        kv = V::scale(kv, kinv);

        const std::size_t gh = static_cast<std::size_t>(t) * gate_stride + h;
        const float g_val = neg_a * softplus_f32(__bfloat162float(a[gh]) + dt_b);
        const float decay = expf(g_val);
        const float beta_t = sigmoid_f32(__bfloat162float(b[gh]));

        s0 = V::scale(s0, decay);
        s1 = V::scale(s1, decay);
        const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
        const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
        const std::size_t v_base =
            static_cast<std::size_t>(t) * v_stride + static_cast<std::size_t>(h) * k_head_dim + j0;
        const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_base));
        const float delta0 = (vf.x - kv_mem0) * beta_t;
        const float delta1 = (vf.y - kv_mem1) * beta_t;
        s0 = V::fma(kv, delta0, s0);
        s1 = V::fma(kv, delta1, s1);

        const float o0 = warp_reduce_sum(V::dot(s0, qv));
        const float o1 = warp_reduce_sum(V::dot(s1, qv));
        const int row = t * v_heads + h;
        const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
        if (lane == 0) {
            detail::store_out_pair<__nv_bfloat16>(out + row_base + j0, o0, o1);
        }

        if (state_snapshots && t < eff_snap) {
            const std::size_t snap_base = static_cast<std::size_t>(t) * state_layer_stride;
            V::template store_state<__half, true>(state_snapshots + snap_base + off0, s0);
            V::template store_state<__half, true>(state_snapshots + snap_base + off1, s1);
        }
        if (t + 1 == eff_commit && eff_commit < tokens && state_out) {
            V::template store_state<float, k_evict_state>(state_out + off0, s0);
            V::template store_state<float, k_evict_state>(state_out + off1, s1);
        }
    }

    // __threadfence flushes CTA out stores to L2 before last-CTA ld.global.cg norm reads them.
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + h, 1);
        s_is_last = (prev == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (threadIdx.x == 0) head_counters[h] = 0;
        for (int t = wid; t < tokens; t += k_warps) {
            const int row = t * v_heads + h;
            const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
            const std::size_t z_off = static_cast<std::size_t>(t) * z_stride +
                                      static_cast<std::size_t>(h) * k_head_dim;
            detail::rms_norm_gated_128_warp<__nv_bfloat16, float, true, true>(
                out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane,
                gate_silu);
        }
    }
    pdl_trigger();

    if (eff_commit == tokens && state_out) {
        V::template store_state<float, k_evict_state>(state_out + off0, s0);
        V::template store_state<float, k_evict_state>(state_out + off1, s1);
    }
}

template <bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_conv_norm_gated_128_q8_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, bool a_is_neg_exp, const float* state_in, float* state_out,
    const __nv_bfloat16* __restrict__ z, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    int32_t* __restrict__ head_counters, int k_heads, int v_heads, int v_per_k, float eps,
    bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;
    __shared__ __align__(16) float s_q[k_head_dim];
    __shared__ __align__(16) float s_k[k_head_dim];
    __shared__ float s_v[k_cta_rows];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int j0 = j_base + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int channels = 2 * key_dim + v_heads * k_head_dim;
    const std::size_t ch = static_cast<std::size_t>(channels);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    Vec s0 = state_in ? V::template load_state<float, k_evict_state>(state_in + off0) : V::zero();
    Vec s1 = state_in ? V::template load_state<float, k_evict_state>(state_in + off1) : V::zero();
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    auto eval_conv = [&](int c, bool shift) -> float {
        const float4 wv =
            ld_ro_weight_f32x4(reinterpret_cast<const float4*>(conv_w + static_cast<std::size_t>(c) * 4));
        const float h0 = conv_state[0u * ch + c];
        const float h1 = conv_state[1u * ch + c];
        const float h2 = conv_state[2u * ch + c];
        const float xt = __bfloat162float(qkv_raw[c]);
        if (shift) {
            conv_state[0u * ch + c] = h1;
            conv_state[1u * ch + c] = h2;
            conv_state[2u * ch + c] = xt;
        }
        return round_bf16(silu_f32(fmaf(wv.w, xt, fmaf(wv.z, h2, fmaf(wv.y, h1, wv.x * h0)))));
    };

    const int cq = hk * k_head_dim + tid;
    const int ck = key_dim + cq;
    s_q[tid] = eval_conv(cq, false);
    s_k[tid] = eval_conv(ck, false);
    if (tid < k_cta_rows) {
        s_v[tid] = eval_conv(2 * key_dim + h * k_head_dim + j_base + tid, true);
    }
    __syncthreads();

    Vec qv = reinterpret_cast<const float4*>(s_q)[lane];
    Vec kv = reinterpret_cast<const float4*>(s_k)[lane];
    const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
    const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
    qv = V::scale(qv, qinv);
    kv = V::scale(kv, kinv);

    const float vf0 = s_v[wid * k_rows_per_warp + 0];
    const float vf1 = s_v[wid * k_rows_per_warp + 1];

    const float g_val = neg_a * softplus_f32(__bfloat162float(a[h]) + dt_b);
    const float decay = expf(g_val);
    const float beta_t = sigmoid_f32(__bfloat162float(b[h]));

    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
    const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
    const float delta0 = (vf0 - kv_mem0) * beta_t;
    const float delta1 = (vf1 - kv_mem1) * beta_t;
    s0 = V::fma(kv, delta0, s0);
    s1 = V::fma(kv, delta1, s1);

    const float o0 = warp_reduce_sum(V::dot(s0, qv));
    const float o1 = warp_reduce_sum(V::dot(s1, qv));
    const std::size_t row_base = static_cast<std::size_t>(h) * k_head_dim;
    if (lane == 0) {
        detail::store_out_pair<__nv_bfloat16>(out + row_base + j0, o0, o1);
    }
    if (state_out) {
        V::template store_state<float, k_evict_state>(state_out + off0, s0);
        V::template store_state<float, k_evict_state>(state_out + off1, s1);
    }

    // Release+acquire __threadfence around atomicAdd on head_counters[hk] orders all out stores
    // and Q/K conv_state reads across every v_head sharing hk before last-CTA norm and Q/K shift.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + hk, 1);
        const int is_last = (prev == v_per_k * static_cast<int>(gridDim.y) - 1) ? 1 : 0;
        s_is_last = is_last;
        if (is_last) {
            __threadfence();
            head_counters[hk] = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) {
        pdl_trigger();
        return;
    }

    for (int vi = wid; vi < v_per_k; vi += k_warps) {
        const int hv = k_tiled_heads ? (vi * k_heads + hk) : (hk * v_per_k + vi);
        const std::size_t hv_base = static_cast<std::size_t>(hv) * k_head_dim;
        detail::rms_norm_gated_128_warp<__nv_bfloat16, float, true, true>(
            out + hv_base, z + hv_base, norm_w, hv, eps, out + hv_base, q8_qs, q8_ds, lane,
            gate_silu);
    }
    pdl_trigger();

    auto shift_conv = [&](int c) {
        const float h1 = conv_state[1u * ch + c];
        const float h2 = conv_state[2u * ch + c];
        const float xt = __bfloat162float(qkv_raw[c]);
        conv_state[0u * ch + c] = h1;
        conv_state[1u * ch + c] = h2;
        conv_state[2u * ch + c] = xt;
    };
    shift_conv(cq);
    shift_conv(ck);
}

template <bool k_tiled_heads, bool k_is_tree, bool k_emit_q8, bool k_evict_state>
__global__ void __launch_bounds__(k_g16_threads, k_is_tree ? 2 : 4)
recurrent_step_deferred_norm_gated_128_g16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const float* __restrict__ state_in, const __nv_bfloat16* __restrict__ z,
    int z_stride, const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
    int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds, int32_t* __restrict__ head_counters,
    int k_heads, int v_heads, int v_per_k, int tokens, float eps,
    const TreeSpec* __restrict__ tree_spec, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;
    __shared__ __align__(16) float4 s_q[k_g16_chunk][32];
    __shared__ __align__(16) float4 s_k[k_g16_chunk][32];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_g16_chunk][k_g16_cta_rows];
    __shared__ float s_decay[k_g16_chunk];
    __shared__ float s_beta[k_g16_chunk];
    extern __shared__ __align__(16) float4 sm_dyn[];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 3) & 3;
    const int j_base = static_cast<int>(blockIdx.y) * k_g16_cta_rows;
    const int j0 = j_base + wid * k_g16_rows_per_warp;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);

    Vec s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        s[r] = state_in ? load_state_f32x4_256b<k_evict_state>(
                              state_in + off0 + static_cast<std::size_t>(r) * k_head_dim)
                        : V::zero();
    }

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    uint64_t load_slots_u64 = 0ULL;
    uint64_t save_slots_u64 = 0ULL;
    if constexpr (k_is_tree) {
        const auto* ld32 = reinterpret_cast<const int32_t*>(tree_spec->load_slot);
        const auto* sv32 = reinterpret_cast<const int32_t*>(tree_spec->save_slot);
        load_slots_u64 =
            static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(ld32))) |
            (static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(ld32 + 1)))
             << 32);
        save_slots_u64 =
            static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(sv32))) |
            (static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(sv32 + 1)))
             << 32);
    } else {
        (void)tree_spec;
    }

    constexpr int k_stack_slot_stride = k_g16_warps * 4 * 32;
    const int stack_lane_off = (wid * 4) * 32 + lane;
    for (int base = 0; base < tokens; base += k_g16_chunk) {
        const int chunk = min(k_g16_chunk, tokens - base);
        for (int c = wid; c < chunk; c += k_g16_warps) {
            const int t_p = base + c;
            Vec qv_p = V::load_bf16(q + static_cast<std::size_t>(t_p) * q_stride +
                                    static_cast<std::size_t>(hk) * k_head_dim + i0);
            Vec kv_p = V::load_bf16(k + static_cast<std::size_t>(t_p) * k_stride +
                                    static_cast<std::size_t>(hk) * k_head_dim + i0);
            if (lane < k_g16_cta_rows) {
                s_v[c][lane] = v[static_cast<std::size_t>(t_p) * v_stride +
                                 static_cast<std::size_t>(h) * k_head_dim + j_base + lane];
            }
            const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
            const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
            s_q[c][lane] = V::scale(qv_p, qinv_p);
            s_k[c][lane] = V::scale(kv_p, kinv_p);
            if (lane == 0) {
                const std::size_t gh = static_cast<std::size_t>(t_p) * gate_stride + h;
                const float g_val = neg_a * softplus_f32(__bfloat162float(a[gh]) + dt_b);
                s_decay[c] = expf(g_val);
                s_beta[c] = sigmoid_f32(__bfloat162float(b[gh]));
            }
        }
        __syncthreads();

        for (int c = 0; c < chunk; ++c) {
            const int t = base + c;
            if constexpr (k_is_tree) {
                if (t > 0) {
                    const int ld =
                        static_cast<int>(static_cast<int8_t>((load_slots_u64 >> (t * 8)) & 0xFFu));
                    if (ld >= 0) {
                        const int base_off = ld * k_stack_slot_stride + stack_lane_off;
#pragma unroll
                        for (int r = 0; r < 4; ++r) s[r] = sm_dyn[base_off + r * 32];
                    }
                }
            }
            const int row = t * v_heads + h;
            const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
            gdn_step_4rows_out<V>(s, s_q[c][lane], s_k[c][lane], s_decay[c], s_beta[c],
                                  __bfloat162float(s_v[c][wid * 4 + owned_r]), lane,
                                  out + row_base + j0);
            if constexpr (k_is_tree) {
                const int sv =
                    static_cast<int>(static_cast<int8_t>((save_slots_u64 >> (t * 8)) & 0xFFu));
                if (sv >= 0) {
                    const int base_off = sv * k_stack_slot_stride + stack_lane_off;
#pragma unroll
                    for (int r = 0; r < 4; ++r) sm_dyn[base_off + r * 32] = s[r];
                }
            }
        }
        if (base + k_g16_chunk < tokens) __syncthreads();
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + h, 1);
        s_is_last = (prev == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) head_counters[h] = 0;
        for (int t = wid; t < tokens; t += k_g16_warps) {
            const int row = t * v_heads + h;
            const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
            const std::size_t z_off = static_cast<std::size_t>(t) * z_stride +
                                      static_cast<std::size_t>(h) * k_head_dim;
            detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
                out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane,
                gate_silu);
        }
    }
    pdl_trigger();
}

template <class T>
__device__ __forceinline__ T* pick_bank(T* b0, T* b1, int bank) {
    return bank ? b1 : b0;
}

template <bool k_deferred_fold>
__device__ __forceinline__ void init_conv_hist_solo(const float* __restrict__ prev_cs,
                                                    float* __restrict__ cur_cs,
                                                    const __nv_bfloat16* __restrict__ prev_cin,
                                                    const TreeCommit* __restrict__ prev_commit,
                                                    int prev_n, int prev_qkv_stride, int conv_ch,
                                                    std::size_t qkv_dim_sz, bool write_cs,
                                                    float& h0, float& h1, float& h2) {
    h0 = prev_cs ? prev_cs[0u * qkv_dim_sz + conv_ch] : 0.0f;
    h1 = prev_cs ? prev_cs[1u * qkv_dim_sz + conv_ch] : 0.0f;
    h2 = prev_cs ? prev_cs[2u * qkv_dim_sz + conv_ch] : 0.0f;
    if constexpr (k_deferred_fold) {
        if (prev_n > 0) {
            const int start_step = prev_n > 3 ? (prev_n - 3) : 0;
            for (int step = start_step; step < prev_n; ++step) {
                const int idx = static_cast<int>(prev_commit->path[step]);
                h0 = h1;
                h1 = h2;
                h2 = __bfloat162float(
                    prev_cin[static_cast<std::size_t>(idx) * prev_qkv_stride + conv_ch]);
            }
        }
        if (write_cs && cur_cs != nullptr) {
            cur_cs[0u * qkv_dim_sz + conv_ch] = h0;
            cur_cs[1u * qkv_dim_sz + conv_ch] = h1;
            cur_cs[2u * qkv_dim_sz + conv_ch] = h2;
        }
    } else {
        (void)cur_cs;
        (void)prev_cin;
        (void)prev_commit;
        (void)prev_n;
        (void)prev_qkv_stride;
        (void)write_cs;
    }
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state, bool k_deferred_fold = false>
__global__ void __launch_bounds__(k_c16_threads, 3)
conv1d_recurrent_deferred_norm_gated_128_g16_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_in, __nv_bfloat16* __restrict__ qkv_conv_stash,
    __nv_bfloat16* __restrict__ conv_in_stash, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, bool a_is_neg_exp, int gate_stride,
    float* rec_state_io, const __nv_bfloat16* __restrict__ z, int z_stride,
    const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs,
    float2* __restrict__ q8_ds, int32_t* __restrict__ head_counters, int k_heads, int v_heads,
    int v_per_k, int tokens, float eps, DeferredBanks banks, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    constexpr int k_conv_threads_cta = 2 * k_head_dim + k_c16_cta_rows;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;
    __shared__ int s_cur_bank;
    __shared__ int s_prev_n;
    __shared__ __align__(16) float s_q[k_c16_chunk][k_head_dim];
    __shared__ __align__(16) float s_k[k_c16_chunk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_c16_chunk][k_c16_cta_rows];
    __shared__ float s_decay[k_c16_chunk];
    __shared__ float s_beta[k_c16_chunk];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const bool owns_qk =
        (blockIdx.y == 0) && detail::owns_key_head<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int j_base = static_cast<int>(blockIdx.y) * k_c16_cta_rows;
    const int j0 = j_base + wid * k_c16_rows_per_warp;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
    const std::size_t qkv_dim_sz = static_cast<std::size_t>(qkv_dim);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    Vec s0 = V::zero();
    Vec s1 = V::zero();
    if (wid < k_c16_rec_warps && rec_state_io != nullptr) {
        s0 = load_state_f32x4_256b<k_evict_state>(rec_state_io + off0);
        s1 = load_state_f32x4_256b<k_evict_state>(rec_state_io + off0 + k_head_dim);
    }

    const int role = tid >> 7;
    const int ch_d = tid & 127;
    int conv_ch = 0;
    bool write_ch = false;
    if (role == 0) {
        conv_ch = hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (role == 1) {
        conv_ch = key_dim + hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (tid < k_conv_threads_cta) {
        conv_ch = 2 * key_dim + h * k_head_dim + j_base + ch_d;
        write_ch = true;
    }
    float4 cw{};
    if (tid < k_conv_threads_cta) {
        cw = detail::load_conv_w4(conv_w, conv_ch);
    }

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    int cur_bank = 0;
    int prev_n = 0;
    if constexpr (k_deferred_fold) {
        if (tid == 0) {
            s_cur_bank = banks.cur_bank_dev ? (pdl_load_gpu_relaxed_i32(banks.cur_bank_dev) & 1)
                                            : 0;
            s_prev_n =
                banks.prev_tree_commit ? pdl_load_gpu_relaxed_i32(&banks.prev_tree_commit->count)
                                       : 0;
        }
        __syncthreads();
        cur_bank = s_cur_bank;
        prev_n = s_prev_n;
    }

    const float* const prev_cs =
        k_deferred_fold ? pick_bank(banks.conv_state[0], banks.conv_state[1], cur_bank ^ 1)
                        : conv_state_in;
    float* const cur_cs =
        k_deferred_fold ? pick_bank(banks.conv_state[0], banks.conv_state[1], cur_bank) : nullptr;
    const __nv_bfloat16* const prev_cin =
        k_deferred_fold ? pick_bank(banks.conv_in[0], banks.conv_in[1], cur_bank ^ 1) : nullptr;

    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    if (tid < k_conv_threads_cta) {
        init_conv_hist_solo<k_deferred_fold>(prev_cs, cur_cs, prev_cin, banks.prev_tree_commit,
                                             prev_n, banks.qkv_stride, conv_ch, qkv_dim_sz,
                                             write_ch, h0, h1, h2);
    }

    if constexpr (k_deferred_fold) {
        if (prev_n > 0) {
            const int prev_bank = cur_bank ^ 1;
            const __nv_bfloat16* const prev_qkv =
                pick_bank(banks.qkv_conv[0], banks.qkv_conv[1], prev_bank);
            const __nv_bfloat16* const prev_a = pick_bank(banks.a[0], banks.a[1], prev_bank);
            const __nv_bfloat16* const prev_b = pick_bank(banks.b[0], banks.b[1], prev_bank);
            for (int pbase = 0; pbase < prev_n; pbase += k_c16_chunk) {
                const int pchunk = min(k_c16_chunk, prev_n - pbase);
                if (wid < pchunk) {
                    const int idx = static_cast<int>(banks.prev_tree_commit->path[pbase + wid]);
                    const std::size_t row_off = static_cast<std::size_t>(idx) * banks.qkv_stride;
                    Vec kv_p = V::load_bf16(prev_qkv + row_off +
                                            static_cast<std::size_t>(key_dim + hk * k_head_dim) +
                                            i0);
                    const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                    reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
                    if (lane < k_c16_cta_rows) {
                        s_v[wid][lane] = prev_qkv[row_off + static_cast<std::size_t>(
                                                                2 * key_dim + h * k_head_dim +
                                                                j_base + lane)];
                    }
                    if (lane == 0) {
                        const std::size_t gh = static_cast<std::size_t>(idx) * banks.ba_stride + h;
                        s_decay[wid] =
                            expf(neg_a * softplus_f32(__bfloat162float(prev_a[gh]) + dt_b));
                        s_beta[wid] = sigmoid_f32(__bfloat162float(prev_b[gh]));
                    }
                }
                __syncthreads();
                if (wid < k_c16_rec_warps) {
                    for (int c = 0; c < pchunk; ++c) {
                        gdn_update_2rows<V>(s0, s1, reinterpret_cast<const Vec*>(s_k[c])[lane],
                                            s_decay[c], s_beta[c],
                                            __bfloat162float(s_v[c][wid * 2 + owned_r]), lane);
                    }
                }
                __syncthreads();
            }
            if (wid < k_c16_rec_warps && rec_state_io != nullptr) {
                V::template store_state<float, k_evict_state>(rec_state_io + off0, s0);
                V::template store_state<float, k_evict_state>(rec_state_io + off0 + k_head_dim, s1);
            }
        }
    }

    __nv_bfloat16* const cin_dst =
        k_deferred_fold ? pick_bank(banks.conv_in[0], banks.conv_in[1], cur_bank) : conv_in_stash;
    __nv_bfloat16* const qkv_dst =
        k_deferred_fold ? pick_bank(banks.qkv_conv[0], banks.qkv_conv[1], cur_bank)
                        : qkv_conv_stash;
    const bool write_cin = (cin_dst != nullptr) && write_ch;
    const bool write_qkv = (qkv_dst != nullptr) && write_ch;

    for (int base = 0; base < tokens; base += k_c16_chunk) {
        const int chunk = min(k_c16_chunk, tokens - base);
        if (tid < k_conv_threads_cta) {
            for (int c = 0; c < chunk; ++c) {
                const std::size_t t_sz = static_cast<std::size_t>(base + c);
                const __nv_bfloat16 x_raw = qkv_raw[t_sz * qkv_stride + conv_ch];
                if (write_cin) cin_dst[t_sz * qkv_dim_sz + conv_ch] = x_raw;
                const float xt = __bfloat162float(x_raw);
                const float acc = fmaf(cw.w, xt, fmaf(cw.z, h2, fmaf(cw.y, h1, cw.x * h0)));
                h0 = h1;
                h1 = h2;
                h2 = xt;
                const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(silu_f32(acc));
                if (write_qkv) qkv_dst[t_sz * qkv_dim_sz + conv_ch] = y_bf16;
                if (role == 0) {
                    s_q[c][ch_d] = __bfloat162float(y_bf16);
                } else if (role == 1) {
                    s_k[c][ch_d] = __bfloat162float(y_bf16);
                } else {
                    s_v[c][ch_d] = y_bf16;
                }
            }
        } else if (tid < k_conv_threads_cta + chunk) {
            const int c = tid - k_conv_threads_cta;
            const std::size_t gh = static_cast<std::size_t>(base + c) * gate_stride + h;
            const __nv_bfloat16 a_raw = a[gh];
            const __nv_bfloat16 b_raw = b[gh];
            if constexpr (k_deferred_fold) {
                if (blockIdx.y == 0) {
                    const std::size_t st_gh =
                        static_cast<std::size_t>(base + c) * static_cast<std::size_t>(v_heads) + h;
                    __nv_bfloat16* const a_dst = pick_bank(banks.a[0], banks.a[1], cur_bank);
                    __nv_bfloat16* const b_dst = pick_bank(banks.b[0], banks.b[1], cur_bank);
                    if (a_dst != nullptr) a_dst[st_gh] = a_raw;
                    if (b_dst != nullptr) b_dst[st_gh] = b_raw;
                }
            }
            const float g_val = neg_a * softplus_f32(__bfloat162float(a_raw) + dt_b);
            s_decay[c] = expf(g_val);
            s_beta[c] = sigmoid_f32(__bfloat162float(b_raw));
        }
        __syncthreads();

        if (wid < chunk) {
            Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
            Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
            const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
            const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
            reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
            reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
        }
        __syncthreads();

        if (wid < k_c16_rec_warps) {
            for (int c = 0; c < chunk; ++c) {
                const int row = (base + c) * v_heads + h;
                const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
                gdn_step_2rows_out<V>(s0, s1, reinterpret_cast<const Vec*>(s_q[c])[lane],
                                      reinterpret_cast<const Vec*>(s_k[c])[lane], s_decay[c],
                                      s_beta[c], __bfloat162float(s_v[c][wid * 2 + owned_r]), lane,
                                      out + row_base + j0);
            }
        }
        if (base + k_c16_chunk < tokens) __syncthreads();
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + h, 1);
        s_is_last = (prev == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) head_counters[h] = 0;
        if (wid < k_c16_rec_warps) {
            for (int t = wid; t < tokens; t += k_c16_rec_warps) {
                const int row = t * v_heads + h;
                const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
                const std::size_t z_off = static_cast<std::size_t>(t) * z_stride +
                                          static_cast<std::size_t>(h) * k_head_dim;
                detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
                    out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds,
                    lane, gate_silu);
            }
        }
    }
    pdl_trigger();
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state, bool k_deferred_fold = false>
__global__ void __launch_bounds__(k_c16_threads, 3)
conv1d_recurrent_deferred_norm_gated_128_tree_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_in, __nv_bfloat16* __restrict__ qkv_conv_stash,
    __nv_bfloat16* __restrict__ conv_in_stash, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, bool a_is_neg_exp, int gate_stride,
    float* rec_state_io, const __nv_bfloat16* __restrict__ z, int z_stride,
    const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs,
    float2* __restrict__ q8_ds, int32_t* __restrict__ head_counters, int k_heads, int v_heads,
    int v_per_k, int tokens, float eps, const TreeSpec* __restrict__ tree_spec,
    DeferredBanks banks, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    constexpr int k_conv_threads_cta = 2 * k_head_dim + k_c16_cta_rows;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;
    __shared__ int s_cur_bank;
    __shared__ int s_prev_n;
    __shared__ __align__(16) float s_q[k_max_tree_nodes][k_head_dim];
    __shared__ __align__(16) float s_k[k_max_tree_nodes][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_max_tree_nodes][k_c16_cta_rows];
    __shared__ float s_decay[k_max_tree_nodes];
    __shared__ float s_beta[k_max_tree_nodes];
    extern __shared__ __align__(16) float4 sm_dyn[];
    auto* const sm_x = reinterpret_cast<float*>(sm_dyn);

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const bool owns_qk =
        (blockIdx.y == 0) && detail::owns_key_head<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int j_base = static_cast<int>(blockIdx.y) * k_c16_cta_rows;
    const int j0 = j_base + wid * k_c16_rows_per_warp;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
    const std::size_t qkv_dim_sz = static_cast<std::size_t>(qkv_dim);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    Vec s0 = V::zero();
    Vec s1 = V::zero();
    if (wid < k_c16_rec_warps && rec_state_io != nullptr) {
        s0 = load_state_f32x4_256b<k_evict_state>(rec_state_io + off0);
        s1 = load_state_f32x4_256b<k_evict_state>(rec_state_io + off0 + k_head_dim);
    }

    const int role = tid >> 7;
    const int ch_d = tid & 127;
    int conv_ch = 0;
    bool write_ch = false;
    if (role == 0) {
        conv_ch = hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (role == 1) {
        conv_ch = key_dim + hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (tid < k_conv_threads_cta) {
        conv_ch = 2 * key_dim + h * k_head_dim + j_base + ch_d;
        write_ch = true;
    }
    float4 cw{};
    if (tid < k_conv_threads_cta) {
        cw = detail::load_conv_w4(conv_w, conv_ch);
    }

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    int cur_bank = 0;
    int prev_n = 0;
    if constexpr (k_deferred_fold) {
        if (tid == 0) {
            s_cur_bank = banks.cur_bank_dev ? (pdl_load_gpu_relaxed_i32(banks.cur_bank_dev) & 1)
                                            : 0;
            s_prev_n =
                banks.prev_tree_commit ? pdl_load_gpu_relaxed_i32(&banks.prev_tree_commit->count)
                                       : 0;
        }
        __syncthreads();
        cur_bank = s_cur_bank;
        prev_n = s_prev_n;
        if (prev_n > 0) {
            const int prev_bank = cur_bank ^ 1;
            const __nv_bfloat16* const prev_qkv =
                pick_bank(banks.qkv_conv[0], banks.qkv_conv[1], prev_bank);
            const __nv_bfloat16* const prev_a = pick_bank(banks.a[0], banks.a[1], prev_bank);
            const __nv_bfloat16* const prev_b = pick_bank(banks.b[0], banks.b[1], prev_bank);
            for (int pbase = 0; pbase < prev_n; pbase += k_max_tree_nodes) {
                const int pchunk = min(k_max_tree_nodes, prev_n - pbase);
                if (wid < pchunk) {
                    const int idx = static_cast<int>(banks.prev_tree_commit->path[pbase + wid]);
                    const std::size_t row_off = static_cast<std::size_t>(idx) * banks.qkv_stride;
                    Vec kv_p = V::load_bf16(prev_qkv + row_off +
                                            static_cast<std::size_t>(key_dim + hk * k_head_dim) +
                                            i0);
                    const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                    reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
                    if (lane < k_c16_cta_rows) {
                        s_v[wid][lane] = prev_qkv[row_off + static_cast<std::size_t>(
                                                                2 * key_dim + h * k_head_dim +
                                                                j_base + lane)];
                    }
                    if (lane == 0) {
                        const std::size_t gh = static_cast<std::size_t>(idx) * banks.ba_stride + h;
                        s_decay[wid] =
                            expf(neg_a * softplus_f32(__bfloat162float(prev_a[gh]) + dt_b));
                        s_beta[wid] = sigmoid_f32(__bfloat162float(prev_b[gh]));
                    }
                }
                __syncthreads();
                if (wid < k_c16_rec_warps) {
                    for (int c = 0; c < pchunk; ++c) {
                        gdn_update_2rows<V>(s0, s1, reinterpret_cast<const Vec*>(s_k[c])[lane],
                                            s_decay[c], s_beta[c],
                                            __bfloat162float(s_v[c][wid * 2 + owned_r]), lane);
                    }
                }
                __syncthreads();
            }
            if (wid < k_c16_rec_warps && rec_state_io != nullptr) {
                V::template store_state<float, k_evict_state>(rec_state_io + off0, s0);
                V::template store_state<float, k_evict_state>(rec_state_io + off0 + k_head_dim, s1);
            }
        }
    }

    const auto* ld32 = reinterpret_cast<const int32_t*>(tree_spec->load_slot);
    const auto* sv32 = reinterpret_cast<const int32_t*>(tree_spec->save_slot);
    const uint64_t load_slots_u64 =
        static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(ld32))) |
        (static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(ld32 + 1))) << 32);
    const uint64_t save_slots_u64 =
        static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(sv32))) |
        (static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(sv32 + 1))) << 32);

    if (tid < k_conv_threads_cta) {
        __nv_bfloat16* const cin_dst =
            k_deferred_fold ? pick_bank(banks.conv_in[0], banks.conv_in[1], cur_bank)
                            : conv_in_stash;
        __nv_bfloat16* const qkv_dst =
            k_deferred_fold ? pick_bank(banks.qkv_conv[0], banks.qkv_conv[1], cur_bank)
                            : qkv_conv_stash;
        const float* const prev_cs =
            k_deferred_fold ? pick_bank(banks.conv_state[0], banks.conv_state[1], cur_bank ^ 1)
                            : conv_state_in;
        float* const cur_cs =
            k_deferred_fold ? pick_bank(banks.conv_state[0], banks.conv_state[1], cur_bank)
                            : nullptr;
        const __nv_bfloat16* const prev_cin =
            k_deferred_fold ? pick_bank(banks.conv_in[0], banks.conv_in[1], cur_bank ^ 1) : nullptr;
        float cs0 = 0.0f, cs1 = 0.0f, cs2 = 0.0f;
        init_conv_hist_solo<k_deferred_fold>(prev_cs, cur_cs, prev_cin, banks.prev_tree_commit,
                                             prev_n, banks.qkv_stride, conv_ch, qkv_dim_sz,
                                             write_ch, cs0, cs1, cs2);
        sm_x[0 * k_conv_threads_cta + tid] = cs0;
        sm_x[1 * k_conv_threads_cta + tid] = cs1;
        sm_x[2 * k_conv_threads_cta + tid] = cs2;
        const bool write_cin = (cin_dst != nullptr) && write_ch;
        const bool write_qkv = (qkv_dst != nullptr) && write_ch;
        for (int t = 0; t < tokens; ++t) {
            const std::size_t t_sz = static_cast<std::size_t>(t);
            const __nv_bfloat16 x_raw = qkv_raw[t_sz * qkv_stride + conv_ch];
            if (write_cin) cin_dst[t_sz * qkv_dim_sz + conv_ch] = x_raw;
            const float xt = __bfloat162float(x_raw);
            sm_x[(t + 3) * k_conv_threads_cta + tid] = xt;
            const int a0 = static_cast<int>(tree_spec->gdn_anc[t][0]) + 3;
            const int a1 = static_cast<int>(tree_spec->gdn_anc[t][1]) + 3;
            const int a2 = static_cast<int>(tree_spec->gdn_anc[t][2]) + 3;
            const float h0 = sm_x[a0 * k_conv_threads_cta + tid];
            const float h1 = sm_x[a1 * k_conv_threads_cta + tid];
            const float h2 = sm_x[a2 * k_conv_threads_cta + tid];
            const float acc = fmaf(cw.w, xt, fmaf(cw.z, h2, fmaf(cw.y, h1, cw.x * h0)));
            const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(silu_f32(acc));
            if (write_qkv) qkv_dst[t_sz * qkv_dim_sz + conv_ch] = y_bf16;
            if (role == 0) {
                s_q[t][ch_d] = __bfloat162float(y_bf16);
            } else if (role == 1) {
                s_k[t][ch_d] = __bfloat162float(y_bf16);
            } else {
                s_v[t][ch_d] = y_bf16;
            }
        }
    } else if (tid < k_conv_threads_cta + tokens) {
        const int t = tid - k_conv_threads_cta;
        const std::size_t gh = static_cast<std::size_t>(t) * gate_stride + h;
        const __nv_bfloat16 a_raw = a[gh];
        const __nv_bfloat16 b_raw = b[gh];
        if constexpr (k_deferred_fold) {
            if (blockIdx.y == 0) {
                const std::size_t st_gh =
                    static_cast<std::size_t>(t) * static_cast<std::size_t>(v_heads) + h;
                __nv_bfloat16* const a_dst = pick_bank(banks.a[0], banks.a[1], cur_bank);
                __nv_bfloat16* const b_dst = pick_bank(banks.b[0], banks.b[1], cur_bank);
                if (a_dst != nullptr) a_dst[st_gh] = a_raw;
                if (b_dst != nullptr) b_dst[st_gh] = b_raw;
            }
        }
        const float g_val = neg_a * softplus_f32(__bfloat162float(a_raw) + dt_b);
        s_decay[t] = expf(g_val);
        s_beta[t] = sigmoid_f32(__bfloat162float(b_raw));
    }
    __syncthreads();

    if (wid < tokens) {
        Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
        Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
        const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
        const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
        reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
        reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
    }
    __syncthreads();

    constexpr int k_stack_slot_stride = k_c16_rec_warps * 2 * 32;
    const int stack_lane_off = (wid * 2) * 32 + lane;
    if (wid < k_c16_rec_warps) {
        for (int t = 0; t < tokens; ++t) {
            if (t > 0) {
                const int ld =
                    static_cast<int>(static_cast<int8_t>((load_slots_u64 >> (t * 8)) & 0xFFu));
                if (ld >= 0) {
                    const int base_off = ld * k_stack_slot_stride + stack_lane_off;
                    s0 = sm_dyn[base_off];
                    s1 = sm_dyn[base_off + 32];
                }
            }
            const int row = t * v_heads + h;
            const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
            gdn_step_2rows_out<V>(s0, s1, reinterpret_cast<const Vec*>(s_q[t])[lane],
                                  reinterpret_cast<const Vec*>(s_k[t])[lane], s_decay[t],
                                  s_beta[t], __bfloat162float(s_v[t][wid * 2 + owned_r]), lane,
                                  out + row_base + j0);
            const int sv =
                static_cast<int>(static_cast<int8_t>((save_slots_u64 >> (t * 8)) & 0xFFu));
            if (sv >= 0) {
                const int base_off = sv * k_stack_slot_stride + stack_lane_off;
                sm_dyn[base_off] = s0;
                sm_dyn[base_off + 32] = s1;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + h, 1);
        s_is_last = (prev == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) head_counters[h] = 0;
        if (wid < k_c16_rec_warps) {
            for (int t = wid; t < tokens; t += k_c16_rec_warps) {
                const int row = t * v_heads + h;
                const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
                const std::size_t z_off = static_cast<std::size_t>(t) * z_stride +
                                          static_cast<std::size_t>(h) * k_head_dim;
                detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
                    out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds,
                    lane, gate_silu);
            }
        }
    }
    pdl_trigger();
}

template <int k_head_dim, bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
commit_rec_all_layers_kernel(const CommitLayerDesc* __restrict__ layers, int k_heads, int v_heads,
                             int v_per_k, float eps, const TreeCommit* __restrict__ commit_dev,
                             int linear_count, const int32_t* __restrict__ linear_count_dev) {
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    pdl_wait();
    const int n = commit_dev ? commit_dev->count
                             : (linear_count_dev ? *linear_count_dev : linear_count);
    if (n <= 0) {
        pdl_trigger();
        return;
    }

    const CommitLayerDesc desc = layers[blockIdx.z];
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);

    const float neg_a = desc.a_is_neg_exp ? desc.a_log[h] : -expf(desc.a_log[h]);
    const float dt_b = desc.dt_bias[h];
    const int key_dim = k_heads * k_head_dim;
    const int qkv_stride = desc.qkv_stride;
    const int ba_stride = desc.ba_stride;
    const __nv_bfloat16* const k_base = desc.qkv_conv + key_dim;
    const __nv_bfloat16* const v_base_ptr = desc.qkv_conv + 2 * key_dim;

    __shared__ float4 s_k_c[k_head_dim == 128 ? k_max_tree_nodes : 1][k_head_dim == 128 ? 32 : 1];
    __shared__ float s_v_c[k_head_dim == 128 ? k_max_tree_nodes : 1]
                          [k_head_dim == 128 ? k_cta_rows : 1];
    __shared__ float s_decay_c[k_head_dim == 128 ? k_max_tree_nodes : 1];
    __shared__ float s_beta_c[k_head_dim == 128 ? k_max_tree_nodes : 1];

    if constexpr (k_head_dim == 128) {
        const int hw = tid >> 4;
        const int hl = tid & 15;
        const int j = j_base + hw;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j) * k_head_dim +
                                 static_cast<std::size_t>(hl * 4);
        const std::size_t off1 = off0 + 64u;
        Vec s0 = V::template load_state<float, k_evict_state>(desc.rec_state + off0);
        Vec s1 = V::template load_state<float, k_evict_state>(desc.rec_state + off1);

        for (int base = 0; base < n; base += k_max_tree_nodes) {
            const int chunk = min(k_max_tree_nodes, n - base);
            for (int c = wid; c < chunk; c += k_warps) {
                const int step = base + c;
                const int t = commit_dev ? static_cast<int>(commit_dev->path[step]) : step;
                Vec kv_p = V::load_bf16(k_base + static_cast<std::size_t>(t) * qkv_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
                const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                s_k_c[c][lane] = V::scale(kv_p, kinv_p);
                if (lane < k_cta_rows) {
                    s_v_c[c][lane] = __bfloat162float(
                        v_base_ptr[static_cast<std::size_t>(t) * qkv_stride +
                                   static_cast<std::size_t>(h) * k_head_dim + j_base + lane]);
                }
                if (lane == 0) {
                    const std::size_t gh = static_cast<std::size_t>(t) * ba_stride + h;
                    const float g_val =
                        neg_a * softplus_f32(__bfloat162float(desc.a[gh]) + dt_b);
                    s_decay_c[c] = expf(g_val);
                    s_beta_c[c] = sigmoid_f32(__bfloat162float(desc.b[gh]));
                }
            }
            __syncthreads();
            for (int c = 0; c < chunk; ++c) {
                const Vec kv0 = s_k_c[c][hl];
                const Vec kv1 = s_k_c[c][hl + 16];
                const float decay = s_decay_c[c];
                const float beta_t = s_beta_c[c];
                s0 = V::scale(s0, decay);
                s1 = V::scale(s1, decay);
                float kv_mem = V::dot(s0, kv0) + V::dot(s1, kv1);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
                const float delta = (s_v_c[c][hw] - kv_mem) * beta_t;
                s0 = V::fma(kv0, delta, s0);
                s1 = V::fma(kv1, delta, s1);
            }
            if (base + k_max_tree_nodes < n) __syncthreads();
        }
        V::template store_state<float, k_evict_state>(desc.rec_state + off0, s0);
        V::template store_state<float, k_evict_state>(desc.rec_state + off1, s1);
    } else {
        const int j0 = j_base + wid * k_rows_per_warp;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j0) * k_head_dim +
                                 static_cast<std::size_t>(i0);
        const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);
        Vec s0 = V::template load_state<float, k_evict_state>(desc.rec_state + off0);
        Vec s1 = V::template load_state<float, k_evict_state>(desc.rec_state + off1);
        for (int step = 0; step < n; ++step) {
            const int t = commit_dev ? static_cast<int>(commit_dev->path[step]) : step;
            Vec kv = V::load_bf16(k_base + static_cast<std::size_t>(t) * qkv_stride +
                                 static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            kv = V::scale(kv, kinv);
            const std::size_t gh = static_cast<std::size_t>(t) * ba_stride + h;
            const float g_val = neg_a * softplus_f32(__bfloat162float(desc.a[gh]) + dt_b);
            const float decay = expf(g_val);
            const float beta_t = sigmoid_f32(__bfloat162float(desc.b[gh]));

            s0 = V::scale(s0, decay);
            s1 = V::scale(s1, decay);
            const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
            const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
            const std::size_t v_off = static_cast<std::size_t>(t) * qkv_stride +
                                      static_cast<std::size_t>(h) * k_head_dim + j0;
            const float2 vf =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_base_ptr + v_off));
            const float delta0 = (vf.x - kv_mem0) * beta_t;
            const float delta1 = (vf.y - kv_mem1) * beta_t;
            s0 = V::fma(kv, delta0, s0);
            s1 = V::fma(kv, delta1, s1);
        }
        V::template store_state<float, k_evict_state>(desc.rec_state + off0, s0);
        V::template store_state<float, k_evict_state>(desc.rec_state + off1, s1);
    }
    pdl_trigger();
}

template <int k_head_dim, class StateT, class OutT, class SnapT, bool k_tiled_heads,
          bool k_fused_gates, bool k_evict_state>
void dispatch_recurrent_kernel(dim3 grid, const Shape& shape, const __nv_bfloat16* q,
                               const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                               int k_stride, int v_stride, const float* g, const float* beta,
                               const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                               const float* dt_bias, bool a_is_neg_exp, int gate_stride,
                               const StateT* state_in, StateT* state_out, SnapT* state_snapshots,
                               OutT* out, int tokens, int eff_commit, int eff_snap,
                               cudaStream_t stream) {
    const bool use_pdl = pdl_device_enabled();
    if (tokens == 1 && state_snapshots == nullptr && eff_commit == 1 && state_in != nullptr &&
        state_out != nullptr) {
        CUDA_CHECK(pdl_launch(
            recurrent_step_m1_kernel<k_head_dim, StateT, OutT, k_tiled_heads, k_fused_gates,
                                     k_evict_state>,
            grid, dim3(k_threads), 0, stream, use_pdl, q, k, v, g, beta, a, b, a_log, dt_bias,
            a_is_neg_exp, state_in, state_out, out, shape.k_heads, shape.v_per_k(), shape.rms_eps));
        return;
    }
    CUDA_CHECK(pdl_launch(
        recurrent_step_kernel<k_head_dim, StateT, OutT, SnapT, k_tiled_heads, k_fused_gates,
                              k_evict_state>,
        grid, dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride, v_stride, g, beta,
        a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out,
        shape.k_heads, shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps, eff_commit,
        eff_snap));
}

template <int k_head_dim, class StateT, class OutT, class SnapT, bool k_fused_gates>
void dispatch_recurrent_tiled(bool tiled, dim3 grid, const Shape& shape, const __nv_bfloat16* q,
                              const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                              int k_stride, int v_stride, const float* g, const float* beta,
                              const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                              const float* dt_bias, bool a_is_neg_exp, int gate_stride,
                              const StateT* state_in, StateT* state_out, SnapT* state_snapshots,
                              OutT* out, int tokens, int eff_commit, int eff_snap,
                              cudaStream_t stream) {
    for_bools(
        [&](auto tiled_c, auto evict_c) {
            dispatch_recurrent_kernel<k_head_dim, StateT, OutT, SnapT, decltype(tiled_c)::value,
                                      k_fused_gates, decltype(evict_c)::value>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, eff_snap, stream);
        },
        tiled, !shape.persist_state_l2);
}

template <class StateT, class OutT, class SnapT, bool k_fused_gates>
void launch_recurrent(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                      const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                      const float* g, const float* beta, const __nv_bfloat16* a,
                      const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                      bool a_is_neg_exp, const StateT* state_in, StateT* state_out, OutT* out,
                      int tokens, cudaStream_t stream, SnapT* state_snapshots, int commit_tokens,
                      int snap_tokens, int ba_stride = 0) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    SEPPIA_CHECK(commit_tokens <= tokens, "gdn::recurrent_step: commit_tokens exceeds tokens");
    SEPPIA_CHECK(snap_tokens <= tokens, "gdn::recurrent_step: snap_tokens exceeds tokens");
    if (tokens == 0) return;
    if constexpr (k_fused_gates) {
        SEPPIA_CHECK(a && b && a_log && dt_bias, "gdn::recurrent_step_fused: null gate pointer");
    } else {
        SEPPIA_CHECK(g && beta, "gdn::recurrent_step: null g or beta pointer");
    }

    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    const int eff_snap = snap_tokens < 0 ? tokens : snap_tokens;
    const int gate_stride = (k_fused_gates && ba_stride > 0) ? ba_stride : shape.v_heads;
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows));
    const bool tiled = (shape.head_map == HeadMap::tiled);

    if (shape.head_dim == 128) {
        dispatch_recurrent_tiled<128, StateT, OutT, SnapT, k_fused_gates>(
            tiled, grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log,
            dt_bias, a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out, tokens,
            eff_commit, eff_snap, stream);
    } else {
        dispatch_recurrent_tiled<64, StateT, OutT, SnapT, k_fused_gates>(
            tiled, grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log,
            dt_bias, a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out, tokens,
            eff_commit, eff_snap, stream);
    }
}

}  // namespace

void compute_gates(const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                   const float* dt_bias, int tokens, int v_heads, float* g_out, float* beta_out,
                   cudaStream_t stream, bool a_is_neg_exp) {
    SEPPIA_CHECK(tokens >= 0 && v_heads > 0, "gdn::compute_gates: invalid tokens or v_heads");
    if (tokens == 0) return;
    SEPPIA_CHECK(a && b && a_log && dt_bias && g_out && beta_out,
                 "gdn::compute_gates: null pointer");
    const int total = tokens * v_heads;
    const int blocks = math::ceil_div(total, k_gate_threads);
    CUDA_CHECK(pdl_launch(compute_gates_kernel, dim3(blocks), dim3(k_gate_threads), 0, stream,
                          pdl_device_enabled(), a, b, a_log, dt_bias, total, v_heads, a_is_neg_exp,
                          g_out, beta_out));
}

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    float* out, int tokens, cudaStream_t stream, float* state_snapshots,
                    int commit_tokens, int snap_tokens) {
    launch_recurrent<float, float, float, false>(shape, q, k, v, q_stride, k_stride, v_stride, g,
                                                 beta, nullptr, nullptr, nullptr, nullptr, false,
                                                 state_in, state_out, out, tokens, stream,
                                                 state_snapshots, commit_tokens, snap_tokens);
}

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    __nv_bfloat16* out, int tokens, cudaStream_t stream, float* state_snapshots,
                    int commit_tokens, int snap_tokens) {
    launch_recurrent<float, __nv_bfloat16, float, false>(
        shape, q, k, v, q_stride, k_stride, v_stride, g, beta, nullptr, nullptr, nullptr, nullptr,
        false, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens);
}

void recurrent_step_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                           const float* g, const float* beta, const __half* state_in,
                           __half* state_out, float* out, int tokens, cudaStream_t stream,
                           __half* state_snapshots, int commit_tokens, int snap_tokens) {
    launch_recurrent<__half, float, __half, false>(shape, q, k, v, q_stride, k_stride, v_stride, g,
                                                   beta, nullptr, nullptr, nullptr, nullptr, false,
                                                   state_in, state_out, out, tokens, stream,
                                                   state_snapshots, commit_tokens, snap_tokens);
}

void recurrent_step_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                           const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                           const float* g, const float* beta, const __half* state_in,
                           __half* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                           __half* state_snapshots, int commit_tokens, int snap_tokens) {
    launch_recurrent<__half, __nv_bfloat16, __half, false>(
        shape, q, k, v, q_stride, k_stride, v_stride, g, beta, nullptr, nullptr, nullptr, nullptr,
        false, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens);
}

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, float* out, int tokens, cudaStream_t stream,
                          float* state_snapshots, int commit_tokens, int snap_tokens,
                          int ba_stride) {
    launch_recurrent<float, float, float, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                          float* state_snapshots, int commit_tokens, int snap_tokens,
                          int ba_stride) {
    launch_recurrent<float, __nv_bfloat16, float, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                                 float* state_out, float* out, int tokens, cudaStream_t stream,
                                 __half* state_snapshots, int commit_tokens, int snap_tokens,
                                 int ba_stride) {
    launch_recurrent<float, float, __half, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                                 float* state_out, __nv_bfloat16* out, int tokens,
                                 cudaStream_t stream, __half* state_snapshots, int commit_tokens,
                                 int snap_tokens, int ba_stride) {
    launch_recurrent<float, __nv_bfloat16, __half, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const __half* state_in,
                                 __half* state_out, float* out, int tokens, cudaStream_t stream,
                                 __half* state_snapshots, int commit_tokens, int snap_tokens,
                                 int ba_stride) {
    launch_recurrent<__half, float, __half, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

void recurrent_step_fused_snap16(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                                 const float* dt_bias, bool a_is_neg_exp, const __half* state_in,
                                 __half* state_out, __nv_bfloat16* out, int tokens,
                                 cudaStream_t stream, __half* state_snapshots, int commit_tokens,
                                 int snap_tokens, int ba_stride) {
    launch_recurrent<__half, __nv_bfloat16, __half, true>(
        shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
        a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots, commit_tokens,
        snap_tokens, ba_stride);
}

bool recurrent_step_fused_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* state_in,
    float* state_out, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters, int tokens,
    cudaStream_t stream, __half* state_snapshots, int commit_tokens, int snap_tokens,
    int ba_stride) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    SEPPIA_CHECK(commit_tokens <= tokens,
                 "gdn::recurrent_step_fused_norm_gated_q8: commit_tokens exceeds tokens");
    SEPPIA_CHECK(snap_tokens <= tokens,
                 "gdn::recurrent_step_fused_norm_gated_q8: snap_tokens exceeds tokens");
    if (tokens == 0) return false;
    SEPPIA_CHECK(a && b && a_log && dt_bias && z && norm_w,
                 "gdn::recurrent_step_fused_norm_gated_q8: null pointer");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim(),
                 "gdn::recurrent_step_fused_norm_gated_q8: z_stride smaller than value_dim");

    const bool aligned_z = ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                           ((eff_z_stride & 3) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u);
    if (shape.head_dim == 128 && aligned_z && q8_qs != nullptr && q8_ds != nullptr &&
        head_counters != nullptr) {
        const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
        const int eff_snap = snap_tokens < 0 ? tokens : snap_tokens;
        const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
        const dim3 grid(static_cast<unsigned>(shape.v_heads),
                        static_cast<unsigned>(shape.head_dim / k_cta_rows));
        const bool use_pdl = pdl_device_enabled();
        for_bools(
            [&](auto tiled_c, auto evict_c) {
                CUDA_CHECK(pdl_launch(
                    recurrent_step_norm_gated_128_q8_kernel<decltype(tiled_c)::value,
                                                            decltype(evict_c)::value>,
                    grid, dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride,
                    v_stride, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, state_in, state_out,
                    state_snapshots, z, eff_z_stride, norm_w, out, q8_qs,
                    reinterpret_cast<float2*>(q8_ds), head_counters, shape.k_heads, shape.v_heads,
                    shape.v_per_k(), tokens, shape.rms_eps, eff_commit, eff_snap,
                    shape.gate_act == GateAct::silu));
            },
            shape.head_map == HeadMap::tiled, !shape.persist_state_l2);
        return true;
    }

    recurrent_step_fused_snap16(shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                                a_is_neg_exp, state_in, state_out, out, tokens, stream,
                                state_snapshots, commit_tokens, snap_tokens, ba_stride);
    return rms_norm_gated_sigmoid_strided_q8(out, z, eff_z_stride, norm_w, tokens, shape.v_heads,
                                             shape.head_dim, shape.rms_eps, out, q8_qs, q8_ds,
                                             stream, shape.gate_act);
}

bool recurrent_step_conv_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* qkv_raw, const float* conv_w, float* conv_state,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* state_in, float* state_out, const __nv_bfloat16* z,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    cudaStream_t stream) {
    SEPPIA_CHECK(shape.k_heads > 0 && shape.v_heads > 0 && (shape.v_heads % shape.k_heads) == 0,
                 "gdn::recurrent_step_conv_norm_gated_q8: invalid head counts");
    SEPPIA_CHECK(qkv_raw && conv_w && conv_state && a && b && a_log && dt_bias && z && norm_w &&
                     out,
                 "gdn::recurrent_step_conv_norm_gated_q8: null pointer");
    const bool aligned =
        ((reinterpret_cast<std::uintptr_t>(qkv_raw) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_w) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u) &&
        (state_in == nullptr || (reinterpret_cast<std::uintptr_t>(state_in) & 15u) == 0u) &&
        (state_out == nullptr || (reinterpret_cast<std::uintptr_t>(state_out) & 15u) == 0u);
    if (shape.head_dim != 128 || shape.conv_k != 4 || !aligned || q8_qs == nullptr ||
        q8_ds == nullptr || head_counters == nullptr) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows));
    const bool use_pdl = pdl_device_enabled();
    for_bools(
        [&](auto tiled_c, auto evict_c) {
            CUDA_CHECK(pdl_launch(
                recurrent_step_conv_norm_gated_128_q8_kernel<decltype(tiled_c)::value,
                                                             decltype(evict_c)::value>,
                grid, dim3(k_threads), 0, stream, use_pdl, qkv_raw, conv_w, conv_state, a, b,
                a_log, dt_bias, a_is_neg_exp, state_in, state_out, z, norm_w, out, q8_qs,
                reinterpret_cast<float2*>(q8_ds), head_counters, shape.k_heads, shape.v_heads,
                shape.v_per_k(), shape.rms_eps, shape.gate_act == GateAct::silu));
        },
        shape.head_map == HeadMap::tiled, !shape.persist_state_l2);
    return true;
}

bool recurrent_step_deferred_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* state_in,
    const __nv_bfloat16* z, int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs,
    float* q8_ds, int32_t* head_counters, int tokens, const TreeSpec* tree_spec,
    cudaStream_t stream, int ba_stride) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (tokens == 0) return false;
    SEPPIA_CHECK(a && b && a_log && dt_bias && z && norm_w,
                 "gdn::recurrent_step_deferred_norm_gated_q8: null pointer");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim(),
                 "gdn::recurrent_step_deferred_norm_gated_q8: z_stride smaller than value_dim");
    const bool aligned_z = ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                           ((eff_z_stride & 3) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u);
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    if (shape.head_dim == 128 && aligned_z && head_counters != nullptr) {
        const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
        const dim3 grid(static_cast<unsigned>(shape.v_heads),
                        static_cast<unsigned>(shape.head_dim / k_g16_cta_rows));
        const bool use_pdl = pdl_device_enabled();
        constexpr std::size_t k_tree_dyn_smem =
            static_cast<std::size_t>(k_max_tree_stack) * k_g16_warps * 4 * 32 * sizeof(float4);
        for_bools(
            [&](auto tiled_c, auto tree_c, auto q8_c, auto evict_c) {
                auto fn = recurrent_step_deferred_norm_gated_128_g16_kernel<
                    decltype(tiled_c)::value, decltype(tree_c)::value, decltype(q8_c)::value,
                    decltype(evict_c)::value>;
                const std::size_t dyn_smem = decltype(tree_c)::value ? k_tree_dyn_smem : 0u;
                if constexpr (decltype(tree_c)::value) {
                    set_dynamic_smem_once(fn, k_tree_dyn_smem, true);
                }
                CUDA_CHECK(pdl_launch(fn, grid, dim3(k_g16_threads), dyn_smem, stream, use_pdl, q,
                                      k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                                      a_is_neg_exp, gate_stride, state_in, z, eff_z_stride, norm_w,
                                      out, q8_qs, reinterpret_cast<float2*>(q8_ds), head_counters,
                                      shape.k_heads, shape.v_heads, shape.v_per_k(), tokens,
                                      shape.rms_eps, tree_spec, shape.gate_act == GateAct::silu));
            },
            shape.head_map == HeadMap::tiled, tree_spec != nullptr, emit_q8,
            !shape.persist_state_l2);
        return emit_q8;
    }

    SEPPIA_CHECK(tree_spec == nullptr,
                 "gdn::recurrent_step_deferred_norm_gated_q8: tree mode requires head_dim=128");
    recurrent_step_fused_snap16(shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                                a_is_neg_exp, state_in, static_cast<float*>(nullptr), out, tokens,
                                stream, nullptr, 0, 0, ba_stride);
    if (emit_q8) {
        return rms_norm_gated_sigmoid_strided_q8(out, z, eff_z_stride, norm_w, tokens,
                                                 shape.v_heads, shape.head_dim, shape.rms_eps, out,
                                                 q8_qs, q8_ds, stream, shape.gate_act);
    }
    rms_norm_gated_sigmoid_strided(out, z, eff_z_stride, norm_w, tokens, shape.v_heads,
                                   shape.head_dim, shape.rms_eps, out, stream, shape.gate_act);
    return false;
}

bool conv1d_recurrent_deferred_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, __nv_bfloat16* qkv_conv_stash, __nv_bfloat16* conv_in_stash,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* rec_state_in, const __nv_bfloat16* z, int z_stride,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    int tokens, const TreeSpec* tree_spec, cudaStream_t stream, int ba_stride) {
    SEPPIA_CHECK(shape.k_heads > 0 && shape.v_heads > 0 && (shape.v_heads % shape.k_heads) == 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8: invalid head counts");
    SEPPIA_CHECK(shape.head_dim == 128 || shape.head_dim == 64,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8: head_dim must be 64 or 128");
    SEPPIA_CHECK(shape.conv_k >= 2 && shape.conv_k <= 4,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8: conv_k must be in [2, 4]");
    SEPPIA_CHECK(tokens >= 0, "gdn::conv1d_recurrent_deferred_norm_gated_q8: negative tokens");
    if (tokens == 0) return false;
    SEPPIA_CHECK(qkv_raw && conv_w && a && b && a_log && dt_bias && z && norm_w && out,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8: null pointer");
    const int qkv_dim = shape.qkv_dim();
    SEPPIA_CHECK(qkv_stride >= qkv_dim,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8: qkv_stride smaller than qkv_dim");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim(),
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8: z_stride smaller than value_dim");

    const bool aligned =
        ((reinterpret_cast<std::uintptr_t>(conv_w) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
        ((eff_z_stride & 3) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u) &&
        (rec_state_in == nullptr || (reinterpret_cast<std::uintptr_t>(rec_state_in) & 15u) == 0u);
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    const bool use_pdl = pdl_device_enabled();

    if (shape.head_dim == 128 && shape.conv_k == 4 && aligned && head_counters != nullptr) {
        const DeferredBanks empty_banks{};
        const dim3 grid(static_cast<unsigned>(shape.v_heads),
                        static_cast<unsigned>(shape.head_dim / k_c16_cta_rows));
        if (tree_spec == nullptr) {
            for_bools(
                [&](auto tiled_c, auto q8_c, auto evict_c) {
                    CUDA_CHECK(pdl_launch(
                        conv1d_recurrent_deferred_norm_gated_128_g16_kernel<
                            decltype(tiled_c)::value, decltype(q8_c)::value,
                            decltype(evict_c)::value, false>,
                        grid, dim3(k_c16_threads), 0, stream, use_pdl, qkv_raw, qkv_stride, conv_w,
                        conv_state_in, qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias,
                        a_is_neg_exp, gate_stride, const_cast<float*>(rec_state_in), z,
                        eff_z_stride, norm_w, out, q8_qs, reinterpret_cast<float2*>(q8_ds),
                        head_counters, shape.k_heads, shape.v_heads, shape.v_per_k(), tokens,
                        shape.rms_eps, empty_banks, shape.gate_act == GateAct::silu));
                },
                shape.head_map == HeadMap::tiled, emit_q8, !shape.persist_state_l2);
            return emit_q8;
        }
        if (tokens <= k_max_tree_nodes) {
            constexpr std::size_t k_tree_dyn_smem =
                static_cast<std::size_t>(k_max_tree_stack) * k_c16_rec_warps * 2 * 32 *
                sizeof(float4);
            for_bools(
                [&](auto tiled_c, auto q8_c, auto evict_c) {
                    auto fn = conv1d_recurrent_deferred_norm_gated_128_tree_kernel<
                        decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value,
                        false>;
                    set_dynamic_smem_once(fn, k_tree_dyn_smem, true);
                    CUDA_CHECK(pdl_launch(
                        fn, grid, dim3(k_c16_threads), k_tree_dyn_smem, stream, use_pdl, qkv_raw,
                        qkv_stride, conv_w, conv_state_in, qkv_conv_stash, conv_in_stash, a, b,
                        a_log, dt_bias, a_is_neg_exp, gate_stride, const_cast<float*>(rec_state_in),
                        z, eff_z_stride, norm_w, out, q8_qs, reinterpret_cast<float2*>(q8_ds),
                        head_counters, shape.k_heads, shape.v_heads, shape.v_per_k(), tokens,
                        shape.rms_eps, tree_spec, empty_banks, shape.gate_act == GateAct::silu));
                },
                shape.head_map == HeadMap::tiled, emit_q8, !shape.persist_state_l2);
            return emit_q8;
        }
    }

    SEPPIA_CHECK(qkv_conv_stash != nullptr,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8: fallback requires qkv_conv_stash");
    conv1d_silu_deferred(qkv_raw, qkv_stride, conv_w, conv_state_in, qkv_conv_stash, conv_in_stash,
                         tokens, qkv_dim, shape.conv_k, tree_spec, stream);
    return recurrent_step_deferred_norm_gated_q8(
        shape, qkv_conv_stash, qkv_conv_stash + shape.key_dim(),
        qkv_conv_stash + 2 * shape.key_dim(), qkv_dim, qkv_dim, qkv_dim, a, b, a_log, dt_bias,
        a_is_neg_exp, rec_state_in, z, eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters,
        tokens, tree_spec, stream, ba_stride);
}

bool conv1d_recurrent_deferred_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, float* rec_state, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters, int tokens,
    const TreeSpec* tree_spec, const DeferredBanks& banks_in, cudaStream_t stream, int ba_stride) {
    SEPPIA_CHECK(shape.k_heads > 0 && shape.v_heads > 0 && (shape.v_heads % shape.k_heads) == 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8(banks): invalid head counts");
    SEPPIA_CHECK(shape.head_dim == 128 && shape.conv_k == 4,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8(banks): requires head_dim=128, conv_k=4");
    SEPPIA_CHECK(tokens >= 0, "gdn::conv1d_recurrent_deferred_norm_gated_q8(banks): negative tokens");
    if (tokens == 0) return false;
    SEPPIA_CHECK(qkv_raw && conv_w && a && b && a_log && dt_bias && z && norm_w && out &&
                     head_counters && banks_in.conv_state[0] && banks_in.conv_state[1] &&
                     banks_in.qkv_conv[0] && banks_in.qkv_conv[1] && banks_in.conv_in[0] &&
                     banks_in.conv_in[1] && banks_in.a[0] && banks_in.a[1] && banks_in.b[0] &&
                     banks_in.b[1],
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8(banks): null pointer");
    const int qkv_dim = shape.qkv_dim();
    SEPPIA_CHECK(qkv_stride >= qkv_dim,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8(banks): qkv_stride < qkv_dim");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim() && (eff_z_stride & 3) == 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8(banks): invalid z_stride");

    DeferredBanks banks = banks_in;
    if (banks.qkv_stride <= 0) banks.qkv_stride = qkv_dim;
    if (banks.ba_stride <= 0) banks.ba_stride = shape.v_heads;
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    const bool use_pdl = pdl_device_enabled();
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_c16_cta_rows));

    if (tree_spec == nullptr) {
        for_bools(
            [&](auto tiled_c, auto q8_c, auto evict_c) {
                CUDA_CHECK(pdl_launch(
                    conv1d_recurrent_deferred_norm_gated_128_g16_kernel<
                        decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value,
                        true>,
                    grid, dim3(k_c16_threads), 0, stream, use_pdl, qkv_raw, qkv_stride, conv_w,
                    static_cast<const float*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                    static_cast<__nv_bfloat16*>(nullptr), a, b, a_log, dt_bias, a_is_neg_exp,
                    gate_stride, rec_state, z, eff_z_stride, norm_w, out, q8_qs,
                    reinterpret_cast<float2*>(q8_ds), head_counters, shape.k_heads, shape.v_heads,
                    shape.v_per_k(), tokens, shape.rms_eps, banks,
                    shape.gate_act == GateAct::silu));
            },
            shape.head_map == HeadMap::tiled, emit_q8, !shape.persist_state_l2);
        return emit_q8;
    }

    SEPPIA_CHECK(tokens <= k_max_tree_nodes,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8(banks): tree tokens > max");
    constexpr std::size_t k_tree_dyn_smem =
        static_cast<std::size_t>(k_max_tree_stack) * k_c16_rec_warps * 2 * 32 * sizeof(float4);
    for_bools(
        [&](auto tiled_c, auto q8_c, auto evict_c) {
            auto fn = conv1d_recurrent_deferred_norm_gated_128_tree_kernel<
                decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value, true>;
            set_dynamic_smem_once(fn, k_tree_dyn_smem, true);
            CUDA_CHECK(pdl_launch(
                fn, grid, dim3(k_c16_threads), k_tree_dyn_smem, stream, use_pdl, qkv_raw,
                qkv_stride, conv_w, static_cast<const float*>(nullptr),
                static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state, z, eff_z_stride, norm_w, out,
                q8_qs, reinterpret_cast<float2*>(q8_ds), head_counters, shape.k_heads,
                shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps, tree_spec, banks,
                shape.gate_act == GateAct::silu));
        },
        shape.head_map == HeadMap::tiled, emit_q8, !shape.persist_state_l2);
    return emit_q8;
}

void commit_rec_all_layers(const Shape& shape, const CommitLayerDesc* layers_dev, int num_layers,
                           const TreeCommit* commit_dev, int linear_count, cudaStream_t stream,
                           const int32_t* linear_count_dev) {
    SEPPIA_CHECK(num_layers >= 0 && shape.k_heads > 0 && shape.v_heads > 0 &&
                     (shape.v_heads % shape.k_heads) == 0 &&
                     (shape.head_dim == 128 || shape.head_dim == 64),
                 "gdn::commit_rec_all_layers: invalid shape");
    if (num_layers == 0 ||
        (commit_dev == nullptr && linear_count_dev == nullptr && linear_count <= 0)) {
        return;
    }
    SEPPIA_CHECK(layers_dev != nullptr, "gdn::commit_rec_all_layers: null layers_dev");
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows),
                    static_cast<unsigned>(num_layers));
    const bool use_pdl = pdl_device_enabled();
    for_bools(
        [&](auto hd128_c, auto tiled_c, auto evict_c) {
            CUDA_CHECK(pdl_launch(
                commit_rec_all_layers_kernel<decltype(hd128_c)::value ? 128 : 64,
                                             decltype(tiled_c)::value, decltype(evict_c)::value>,
                grid, dim3(k_threads), 0, stream, use_pdl, layers_dev, shape.k_heads,
                shape.v_heads, shape.v_per_k(), shape.rms_eps, commit_dev, linear_count,
                linear_count_dev));
        },
        shape.head_dim == 128, shape.head_map == HeadMap::tiled, !shape.persist_state_l2);
}

void commit_all_layers(const Shape& shape, const CommitLayerDesc* layers_dev, int num_layers,
                       const TreeCommit* commit_dev, int linear_count, cudaStream_t stream,
                       const int32_t* linear_count_dev) {
    commit_conv_all_layers(layers_dev, num_layers, shape.qkv_dim(), shape.conv_k, commit_dev,
                           linear_count, stream, linear_count_dev);
    commit_rec_all_layers(shape, layers_dev, num_layers, commit_dev, linear_count, stream,
                          linear_count_dev);
}

}  // namespace seppia::kernels::gdn
