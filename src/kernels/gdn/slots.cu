#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/pdl.cuh"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_conv_threads = 64;
constexpr int k_warps = 4;
constexpr int k_rows_per_warp = 2;
constexpr int k_cta_rows = k_warps * k_rows_per_warp;
constexpr int k_threads = k_warps * 32;
constexpr int k_g16_warps = 4;
constexpr int k_g16_rows_per_warp = 4;
constexpr int k_g16_cta_rows = k_g16_warps * k_g16_rows_per_warp;
constexpr int k_g16_threads = k_g16_warps * 32;
constexpr int k_v128_warps = 16;
constexpr int k_v128_rows_per_warp = 2;
constexpr int k_v128_tile_rows = k_v128_warps * k_v128_rows_per_warp;
constexpr int k_v128_tiles = 128 / k_v128_tile_rows;
constexpr int k_v128_threads = k_v128_warps * 32;
constexpr int k_v128_chunk = 8;
constexpr int k_tree_warps = 8;
constexpr int k_tree_rows_per_warp = 2;
constexpr int k_tree_tile_rows = k_tree_warps * k_tree_rows_per_warp;
constexpr int k_tree_tiles = 128 / k_tree_tile_rows;
constexpr int k_tree_threads = k_tree_warps * 32;
constexpr int k_tree_conv_channels = 3 * 128;
constexpr std::size_t k_tree_dyn_smem_bytes =
    static_cast<std::size_t>(k_max_tree_stack) * static_cast<std::size_t>(k_tree_warps) * 2 * 32 *
    sizeof(float4);

template <int k_head_dim>
struct SlotVecTraits;

template <>
struct SlotVecTraits<128> {
    using Vec = float4;
    static constexpr int k_elems = 4;

    __device__ __forceinline__ static Vec zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

    template <bool k_evict>
    __device__ __forceinline__ static Vec load_state(const float* p) {
        if constexpr (k_evict) return l2::load_f32x4_cs(p);
        const uint64_t pol = l2::policy<l2::Evict::last>();
        const uint4 u = l2::ld_kv<l2::Evict::last>(p, pol);
        return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z),
                           __uint_as_float(u.w));
    }

    template <bool k_evict>
    __device__ __forceinline__ static Vec load_state_256b(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float4 r;
        if constexpr (k_evict) {
            if constexpr (l2::k_hinted<l2::Evict::first>) {
                const uint64_t pol = l2::policy<l2::Evict::first>();
                asm volatile(
                    "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4], "
                    "%5;"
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
                    "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4], "
                    "%5;"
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
        return load_state<k_evict>(p);
#endif
    }

    template <bool k_evict>
    __device__ __forceinline__ static void store_state(float* p, Vec v) {
        if constexpr (k_evict) {
            l2::store_f32x4_cs(p, v);
        } else {
            const uint64_t pol = l2::policy<l2::Evict::last>();
            const uint4 u = make_uint4(__float_as_uint(v.x), __float_as_uint(v.y),
                                       __float_as_uint(v.z), __float_as_uint(v.w));
            l2::st16<l2::Evict::last>(p, u, pol);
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
struct SlotVecTraits<64> {
    using Vec = float2;
    static constexpr int k_elems = 2;

    __device__ __forceinline__ static Vec zero() { return make_float2(0.0f, 0.0f); }

    template <bool k_evict>
    __device__ __forceinline__ static Vec load_state(const float* p) {
        if constexpr (k_evict) return l2::load_f32x2_cs(p);
        return *reinterpret_cast<const float2*>(p);
    }

    template <bool k_evict>
    __device__ __forceinline__ static void store_state(float* p, Vec v) {
        if constexpr (k_evict) {
            l2::store_f32x2_cs(p, v);
        } else {
            *reinterpret_cast<float2*>(p) = v;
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

__device__ __forceinline__ float gdn_row_sums_owned(float a0, float a1, float a2, float a3,
                                                    int lane) {
    const unsigned m = 0xffffffffu;
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? a2 : a0) + __shfl_xor_sync(m, upper16 ? a0 : a2, 16);
    const float pair1 = (upper16 ? a3 : a1) + __shfl_xor_sync(m, upper16 ? a1 : a3, 16);
    const bool upper8 = (lane & 8) != 0;
    float sum = (upper8 ? pair1 : pair0) + __shfl_xor_sync(m, upper8 ? pair0 : pair1, 8);
    sum += __shfl_xor_sync(m, sum, 4);
    sum += __shfl_xor_sync(m, sum, 2);
    sum += __shfl_xor_sync(m, sum, 1);
    return sum;
}

__device__ __forceinline__ float4 gdn_row_sums_slots(float a0, float a1, float a2, float a3) {
    const unsigned m = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float sum = gdn_row_sums_owned(a0, a1, a2, a3, lane);
    return make_float4(__shfl_sync(m, sum, 0), __shfl_sync(m, sum, 8), __shfl_sync(m, sum, 16),
                       __shfl_sync(m, sum, 24));
}

__device__ __forceinline__ float gdn_2row_sums_slots(float a0, float a1, int lane) {
    const unsigned m = 0xffffffffu;
    const bool upper16 = (lane & 16) != 0;
    float sum = (upper16 ? a1 : a0) + __shfl_xor_sync(m, upper16 ? a0 : a1, 16);
    sum += __shfl_xor_sync(m, sum, 8);
    sum += __shfl_xor_sync(m, sum, 4);
    sum += __shfl_xor_sync(m, sum, 2);
    sum += __shfl_xor_sync(m, sum, 1);
    return sum;
}

__device__ __forceinline__ void gdn_update_2rows_slots(float4& s0, float4& s1, float4 kv,
                                                       float decay, float beta_t, float v_owned,
                                                       int lane) {
    using V = SlotVecTraits<128>;
    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float kv_mem = gdn_2row_sums_slots(V::dot(s0, kv), V::dot(s1, kv), lane);
    const float d_owned = (v_owned - kv_mem) * beta_t;
    s0 = V::fma(kv, __shfl_sync(0xffffffffu, d_owned, 0), s0);
    s1 = V::fma(kv, __shfl_sync(0xffffffffu, d_owned, 16), s1);
}

__device__ __forceinline__ void gdn_step_2rows_slots(float4& s0, float4& s1, float4 qv, float4 kv,
                                                     float decay, float beta_t, float v_owned,
                                                     int lane, __nv_bfloat16* dst) {
    using V = SlotVecTraits<128>;
    gdn_update_2rows_slots(s0, s1, kv, decay, beta_t, v_owned, lane);
    const float o_owned = gdn_2row_sums_slots(V::dot(s0, qv), V::dot(s1, qv), lane);
    const float o0 = __shfl_sync(0xffffffffu, o_owned, 0);
    const float o1 = __shfl_sync(0xffffffffu, o_owned, 16);
    if (lane == 0) {
        detail::store_out_pair<__nv_bfloat16>(dst, o0, o1);
    }
}

__device__ __forceinline__ float4 load_v4_bf16(const __nv_bfloat16* p) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p + 2));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_out_quad(__nv_bfloat16* p, float4 o) {
    detail::store_out_pair<__nv_bfloat16>(p, o.x, o.y);
    detail::store_out_pair<__nv_bfloat16>(p + 2, o.z, o.w);
}

template <class T>
__device__ __forceinline__ T* pick_bank(T* b0, T* b1, int bank) {
    return bank ? b1 : b0;
}

template <int k_conv>
__device__ __forceinline__ void load_conv_w(const float* __restrict__ weight, int c,
                                            float (&w)[k_conv]) {
    if constexpr (k_conv == 4) {
        const float4 v = ld_ro_weight_f32x4(
            reinterpret_cast<const float4*>(weight + static_cast<int64_t>(c) * 4));
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    } else {
        const int64_t base = static_cast<int64_t>(c) * k_conv;
#pragma unroll
        for (int j = 0; j < k_conv; ++j) {
            w[j] = ld_ro_weight_f32(weight + base + j);
        }
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_conv_threads)
conv1d_silu_slots_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                         const float* __restrict__ weight, float* conv_state_base,
                         int64_t conv_slot_stride_elems, __nv_bfloat16* __restrict__ out,
                         const SlotInput* __restrict__ slots, int channels, uint32_t zero_opaque) {
    const int c = static_cast<int>(blockIdx.x) * k_conv_threads + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    float w[k_conv];
    if (c < channels) load_conv_w<k_conv>(weight, c, w);

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = slots[b];
    if (s.slot_id < 0 || c >= channels) {
        pdl_launch_dependents();
        return;
    }

    float* const state = conv_state_base + static_cast<int64_t>(s.slot_id) * conv_slot_stride_elems;
    const int64_t ch = static_cast<int64_t>(channels);
    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        hist[j] = state[static_cast<int64_t>(j) * ch + c];
    }
    const float xt = __bfloat162float(x[static_cast<int64_t>(b) * x_row_stride + c]);
    float acc = w[0] * hist[0];
#pragma unroll
    for (int j = 1; j < k_conv - 1; ++j) {
        acc = fmaf(w[j], hist[j], acc);
    }
    acc = fmaf(w[k_conv - 1], xt, acc);
    out[static_cast<int64_t>(b) * ch + c] = __float2bfloat16_rn(silu_f32(acc));
    pdl_launch_dependents();

#pragma unroll
    for (int j = 0; j < k_conv - 2; ++j) {
        state[static_cast<int64_t>(j) * ch + c] = hist[j + 1];
    }
    state[static_cast<int64_t>(k_conv - 2) * ch + c] = xt;
}

template <int k_conv, bool k_deferred_commit>
__global__ void __launch_bounds__(k_conv_threads)
conv1d_silu_deferred_slots_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                  const float* __restrict__ weight, const float* conv_state_in_base,
                                  float* conv_state_out_base, int64_t conv_slot_stride_elems,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_in_stash,
                                  const SlotInput* __restrict__ slots, int channels,
                                  const __nv_bfloat16* __restrict__ prev_conv_in,
                                  const int32_t* __restrict__ prev_slot_offsets,
                                  const int32_t* __restrict__ prev_slot_accepted,
                                  uint32_t zero_opaque) {
    const int c = static_cast<int>(blockIdx.x) * k_conv_threads + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    float w[k_conv];
    if (c < channels) load_conv_w<k_conv>(weight, c, w);

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = slots[b];
    if (s.slot_id < 0 || c >= channels) {
        pdl_launch_dependents();
        return;
    }

    const int n_tok = 1 + s.draft_tokens;
    const int row0 = s.offset_rows;
    const int64_t slot_off = static_cast<int64_t>(s.slot_id) * conv_slot_stride_elems;
    const float* const state_in = conv_state_in_base + slot_off;
    const int64_t ch = static_cast<int64_t>(channels);
    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        hist[j] = state_in[static_cast<int64_t>(j) * ch + c];
    }

    if constexpr (k_deferred_commit) {
        const int prev_acc = prev_slot_accepted[s.slot_id];
        if (prev_acc > 0) {
            const int prev_row0 = prev_slot_offsets[s.slot_id];
            float next_s[k_conv - 1];
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                const int src_i = prev_acc - (k_conv - 1) + j;
                if (src_i < 0) {
                    const int s_row = src_i + (k_conv - 1);
                    if constexpr (k_conv == 4) {
                        next_s[j] = (s_row == 0) ? hist[0] : ((s_row == 1) ? hist[1] : hist[2]);
                    } else if constexpr (k_conv == 3) {
                        next_s[j] = (s_row == 0) ? hist[0] : hist[1];
                    } else {
                        next_s[j] = hist[0];
                    }
                } else {
                    const int64_t prow = static_cast<int64_t>(prev_row0 + src_i);
                    next_s[j] = __bfloat162float(prev_conv_in[prow * ch + c]);
                }
            }
            float* const state_out = conv_state_out_base + slot_off;
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                hist[j] = next_s[j];
                state_out[static_cast<int64_t>(j) * ch + c] = next_s[j];
            }
        }
    } else {
        (void)conv_state_out_base;
        (void)prev_conv_in;
        (void)prev_slot_offsets;
        (void)prev_slot_accepted;
    }

    for (int t = 0; t < n_tok; ++t) {
        const int64_t row = static_cast<int64_t>(row0 + t);
        const __nv_bfloat16 x_raw = x[row * x_row_stride + c];
        if (conv_in_stash) conv_in_stash[row * ch + c] = x_raw;
        const float xt = __bfloat162float(x_raw);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) out[row * ch + c] = __float2bfloat16_rn(silu_f32(acc));
#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;
    }
    pdl_launch_dependents();
}

template <int k_head_dim, bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_slots_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                            const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride,
                            int v_stride, const __nv_bfloat16* __restrict__ a,
                            const __nv_bfloat16* __restrict__ b_gate,
                            const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                            bool a_is_neg_exp, int gate_stride, float* rec_state_base,
                            int64_t rec_slot_stride_elems, __nv_bfloat16* __restrict__ out,
                            const SlotInput* __restrict__ slots, int k_heads, int v_heads,
                            int v_per_k, float eps, uint32_t zero_opaque) {
    using V = SlotVecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int b = static_cast<int>(blockIdx.z);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = slots[b];
    if (s.slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    const int64_t state_head_stride =
        static_cast<int64_t>(k_head_dim) * static_cast<int64_t>(k_head_dim);
    const int64_t slot_base = static_cast<int64_t>(s.slot_id) * rec_slot_stride_elems;
    const int64_t off0 = slot_base + static_cast<int64_t>(h) * state_head_stride +
                         static_cast<int64_t>(j0) * k_head_dim + static_cast<int64_t>(i0);
    const int64_t off1 = off0 + static_cast<int64_t>(k_head_dim);

    Vec s0 = V::template load_state<k_evict_state>(rec_state_base + off0);
    Vec s1 = V::template load_state<k_evict_state>(rec_state_base + off1);
    Vec qv = V::load_bf16(q + static_cast<int64_t>(b) * q_stride +
                          static_cast<int64_t>(hk) * k_head_dim + i0);
    Vec kv = V::load_bf16(k + static_cast<int64_t>(b) * k_stride +
                          static_cast<int64_t>(hk) * k_head_dim + i0);
    const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
    const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
    qv = V::scale(qv, qinv);
    kv = V::scale(kv, kinv);

    const int64_t gh = static_cast<int64_t>(b) * gate_stride + h;
    const float decay = expf(neg_a * softplus_f32(__bfloat162float(a[gh]) + dt_b));
    const float beta_t = sigmoid_f32(__bfloat162float(b_gate[gh]));

    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
    const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
    const int64_t v_base =
        static_cast<int64_t>(b) * v_stride + static_cast<int64_t>(h) * k_head_dim + j0;
    const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_base));
    const float delta0 = (vf.x - kv_mem0) * beta_t;
    const float delta1 = (vf.y - kv_mem1) * beta_t;
    s0 = V::fma(kv, delta0, s0);
    s1 = V::fma(kv, delta1, s1);

    const float o0 = warp_reduce_sum(V::dot(s0, qv));
    const float o1 = warp_reduce_sum(V::dot(s1, qv));
    if (lane == 0) {
        const int64_t out_base = (static_cast<int64_t>(b) * v_heads + h) * k_head_dim + j0;
        detail::store_out_pair<__nv_bfloat16>(out + out_base, o0, o1);
    }
    pdl_launch_dependents();

    V::template store_state<k_evict_state>(rec_state_base + off0, s0);
    V::template store_state<k_evict_state>(rec_state_base + off1, s1);
}

template <bool k_emit_q8, bool k_m1>
__global__ void __launch_bounds__(k_m1 ? 32 : k_g16_threads)
rms_norm_gated_slots_128_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ z,
                                int z_stride, const float* __restrict__ norm_w,
                                int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
                                const SlotInput* __restrict__ slots, int v_heads, float eps,
                                bool gate_silu, uint32_t zero_opaque) {
    constexpr int k_head_dim = 128;
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    pdl_wait_fenced(zero_opaque);
    const SlotInput s_in = slots[b];
    if (s_in.slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    if constexpr (k_m1) {
        const int row = b * v_heads + h;
        const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
        const int64_t z_off =
            static_cast<int64_t>(b) * z_stride + static_cast<int64_t>(h) * k_head_dim;
        detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, false>(
            out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane,
            gate_silu);
    } else {
        const int n_tok = 1 + s_in.draft_tokens;
        const int row0 = s_in.offset_rows;
        for (int t = wid; t < n_tok; t += k_g16_warps) {
            const int64_t t_row = static_cast<int64_t>(row0 + t);
            const int row = static_cast<int>(t_row) * v_heads + h;
            const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
            const int64_t z_off = t_row * z_stride + static_cast<int64_t>(h) * k_head_dim;
            detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, false>(
                out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane,
                gate_silu);
        }
    }
    pdl_launch_dependents();
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state, bool k_fused_norm>
__global__ void __launch_bounds__(k_g16_threads, 4)
recurrent_step_fused_norm_gated_slots_128_g16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b_gate,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, float* rec_state_base, int64_t rec_slot_stride_elems,
    const __nv_bfloat16* __restrict__ z, int z_stride, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    int32_t* __restrict__ head_counters, const SlotInput* __restrict__ slots, int k_heads,
    int v_heads, int v_per_k, float eps, bool gate_silu, uint32_t zero_opaque) {
    using V = SlotVecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int b = static_cast<int>(blockIdx.z);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_g16_cta_rows + wid * k_g16_rows_per_warp;
    const int i0 = lane * k_elems;

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = slots[b];
    if (s.slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    const int64_t state_head_stride =
        static_cast<int64_t>(k_head_dim) * static_cast<int64_t>(k_head_dim);
    const int64_t slot_base = static_cast<int64_t>(s.slot_id) * rec_slot_stride_elems;
    const int64_t off0 = slot_base + static_cast<int64_t>(h) * state_head_stride +
                         static_cast<int64_t>(j0) * k_head_dim + static_cast<int64_t>(i0);
    const int64_t off1 = off0 + static_cast<int64_t>(k_head_dim);
    const int64_t off2 = off0 + 2 * static_cast<int64_t>(k_head_dim);
    const int64_t off3 = off0 + 3 * static_cast<int64_t>(k_head_dim);

    Vec s0 = V::template load_state_256b<k_evict_state>(rec_state_base + off0);
    Vec s1 = V::template load_state_256b<k_evict_state>(rec_state_base + off1);
    Vec s2 = V::template load_state_256b<k_evict_state>(rec_state_base + off2);
    Vec s3 = V::template load_state_256b<k_evict_state>(rec_state_base + off3);

    Vec qv = V::load_bf16(q + static_cast<int64_t>(b) * q_stride +
                          static_cast<int64_t>(hk) * k_head_dim + i0);
    Vec kv = V::load_bf16(k + static_cast<int64_t>(b) * k_stride +
                          static_cast<int64_t>(hk) * k_head_dim + i0);
    const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
    const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
    qv = V::scale(qv, qinv);
    kv = V::scale(kv, kinv);

    const int64_t gh = static_cast<int64_t>(b) * gate_stride + h;
    const float decay = expf(neg_a * softplus_f32(__bfloat162float(a[gh]) + dt_b));
    const float beta_t = sigmoid_f32(__bfloat162float(b_gate[gh]));

    const int64_t v_base =
        static_cast<int64_t>(b) * v_stride + static_cast<int64_t>(h) * k_head_dim + j0;
    const float4 vf = load_v4_bf16(v + v_base);

    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    s2 = V::scale(s2, decay);
    s3 = V::scale(s3, decay);
    const float4 kv_mem =
        gdn_row_sums_slots(V::dot(s0, kv), V::dot(s1, kv), V::dot(s2, kv), V::dot(s3, kv));
    s0 = V::fma(kv, (vf.x - kv_mem.x) * beta_t, s0);
    s1 = V::fma(kv, (vf.y - kv_mem.y) * beta_t, s1);
    s2 = V::fma(kv, (vf.z - kv_mem.z) * beta_t, s2);
    s3 = V::fma(kv, (vf.w - kv_mem.w) * beta_t, s3);

    const float4 o =
        gdn_row_sums_slots(V::dot(s0, qv), V::dot(s1, qv), V::dot(s2, qv), V::dot(s3, qv));
    const int row = b * v_heads + h;
    const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
    if (lane == 0) {
        store_out_quad(out + row_base + j0, o);
    }

    if constexpr (k_fused_norm) {
        __syncthreads();
        const int counter_idx = b * v_heads + h;
        if (threadIdx.x == 0) {
            __threadfence();
            const int prev = atomicAdd(head_counters + counter_idx, 1);
            s_is_last = (prev == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            if (threadIdx.x == 0) head_counters[counter_idx] = 0;
            if (wid == 0) {
                const int64_t z_off =
                    static_cast<int64_t>(b) * z_stride + static_cast<int64_t>(h) * k_head_dim;
                detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
                    out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds,
                    lane, gate_silu);
            }
        }
    } else {
        (void)z;
        (void)z_stride;
        (void)norm_w;
        (void)q8_qs;
        (void)q8_ds;
        (void)head_counters;
        (void)gate_silu;
        (void)s_is_last;
    }
    pdl_launch_dependents();

    V::template store_state<k_evict_state>(rec_state_base + off0, s0);
    V::template store_state<k_evict_state>(rec_state_base + off1, s1);
    V::template store_state<k_evict_state>(rec_state_base + off2, s2);
    V::template store_state<k_evict_state>(rec_state_base + off3, s3);
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state, bool k_deferred_commit>
__global__ void __launch_bounds__(k_v128_threads, 2)
recurrent_step_deferred_norm_gated_slots_128_v128_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b_gate,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const float* rec_state_in_base, float* rec_state_out_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* __restrict__ z, int z_stride,
    const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs,
    float2* __restrict__ q8_ds, const SlotInput* __restrict__ slots, int k_heads, int v_heads,
    int v_per_k, float eps, DeferredCommitInputs deferred, bool gate_silu, uint32_t zero_opaque) {
    using V = SlotVecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ __align__(16) float4 s_q[k_v128_chunk][32];
    __shared__ __align__(16) float4 s_k[k_v128_chunk][32];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_v128_chunk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_out[k_v128_chunk][k_head_dim];
    __shared__ float s_decay[k_v128_chunk];
    __shared__ float s_beta[k_v128_chunk];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int b = static_cast<int>(blockIdx.z);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int owned_r = (lane >> 4) & 1;
    const int i0 = lane * k_elems;

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = slots[b];
    if (s.slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    const int n_tok = 1 + s.draft_tokens;
    const int row0 = s.offset_rows;
    const bool use_smem_out = (n_tok <= k_v128_chunk);
    const int prev_acc = k_deferred_commit ? deferred.prev_slot_accepted[s.slot_id] : 0;
    const int64_t state_head_stride =
        static_cast<int64_t>(k_head_dim) * static_cast<int64_t>(k_head_dim);
    const int64_t head_base = static_cast<int64_t>(s.slot_id) * rec_slot_stride_elems +
                              static_cast<int64_t>(h) * state_head_stride +
                              static_cast<int64_t>(wid * k_v128_rows_per_warp) * k_head_dim +
                              static_cast<int64_t>(i0);
    constexpr int64_t k_tile_stride = static_cast<int64_t>(k_v128_tile_rows) * k_head_dim;

    Vec cur0 = V::template load_state_256b<k_evict_state>(rec_state_in_base + head_base);
    Vec cur1 =
        V::template load_state_256b<k_evict_state>(rec_state_in_base + head_base + k_head_dim);

    for (int tile = 0; tile < k_v128_tiles; ++tile) {
        const int64_t off0 = head_base + static_cast<int64_t>(tile) * k_tile_stride;
        const int j0 = tile * k_v128_tile_rows + wid * k_v128_rows_per_warp;
        Vec nxt0{};
        Vec nxt1{};
        const bool has_nxt = (tile + 1 < k_v128_tiles);
        if (has_nxt && (!k_deferred_commit || prev_acc == 0) && use_smem_out && tile > 0) {
            nxt0 = V::template load_state_256b<k_evict_state>(rec_state_in_base + off0 +
                                                              k_tile_stride);
            nxt1 = V::template load_state_256b<k_evict_state>(rec_state_in_base + off0 +
                                                              k_tile_stride + k_head_dim);
        }

        if constexpr (k_deferred_commit) {
            if (prev_acc > 0) {
                const int prev_row0 = deferred.prev_slot_offsets[s.slot_id];
                const int key_dim = k_heads * k_head_dim;
                const __nv_bfloat16* const pk_base = deferred.prev_qkv + key_dim;
                const __nv_bfloat16* const pv_base = deferred.prev_qkv + 2 * key_dim;
                const int pqkv_stride = deferred.prev_qkv_stride;
                const int pba_stride = deferred.prev_ba_stride;
                for (int pbase = 0; pbase < prev_acc; pbase += k_v128_chunk) {
                    const int pchunk = min(k_v128_chunk, prev_acc - pbase);
                    if (wid < pchunk) {
                        const int64_t p_row = static_cast<int64_t>(prev_row0 + pbase + wid);
                        Vec kv_p = V::load_bf16(pk_base + p_row * pqkv_stride +
                                                static_cast<int64_t>(hk) * k_head_dim + i0);
                        reinterpret_cast<uint2*>(s_v[wid])[lane] = *reinterpret_cast<const uint2*>(
                            pv_base + p_row * pqkv_stride + static_cast<int64_t>(h) * k_head_dim +
                            i0);
                        const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                        s_k[wid][lane] = V::scale(kv_p, kinv_p);
                        if (lane == 0) {
                            const int64_t gh = p_row * pba_stride + h;
                            s_decay[wid] = expf(
                                neg_a * softplus_f32(__bfloat162float(deferred.prev_a[gh]) + dt_b));
                            s_beta[wid] = sigmoid_f32(__bfloat162float(deferred.prev_b[gh]));
                        }
                    }
                    __syncthreads();
                    for (int c = 0; c < pchunk; ++c) {
                        gdn_update_2rows_slots(cur0, cur1, s_k[c][lane], s_decay[c], s_beta[c],
                                               __bfloat162float(s_v[c][j0 + owned_r]), lane);
                    }
                    __syncthreads();
                }
                V::template store_state<k_evict_state>(rec_state_out_base + off0, cur0);
                V::template store_state<k_evict_state>(rec_state_out_base + off0 + k_head_dim,
                                                       cur1);
            }
        } else {
            (void)rec_state_out_base;
            (void)deferred;
        }

        if (n_tok > 0) {
            const bool need_load = (tile == 0) || !use_smem_out || (prev_acc > 0);
            for (int base = 0; base < n_tok; base += k_v128_chunk) {
                const int chunk = min(k_v128_chunk, n_tok - base);
                if (need_load) {
                    if (wid < chunk) {
                        const int64_t t_row = static_cast<int64_t>(row0 + base + wid);
                        Vec qv_p = V::load_bf16(q + t_row * q_stride +
                                                static_cast<int64_t>(hk) * k_head_dim + i0);
                        Vec kv_p = V::load_bf16(k + t_row * k_stride +
                                                static_cast<int64_t>(hk) * k_head_dim + i0);
                        reinterpret_cast<uint2*>(s_v[wid])[lane] = *reinterpret_cast<const uint2*>(
                            v + t_row * v_stride + static_cast<int64_t>(h) * k_head_dim + i0);
                        const float qinv_p =
                            rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
                        const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                        s_q[wid][lane] = V::scale(qv_p, qinv_p);
                        s_k[wid][lane] = V::scale(kv_p, kinv_p);
                        if (lane == 0) {
                            const int64_t gh = t_row * gate_stride + h;
                            s_decay[wid] =
                                expf(neg_a * softplus_f32(__bfloat162float(a[gh]) + dt_b));
                            s_beta[wid] = sigmoid_f32(__bfloat162float(b_gate[gh]));
                        }
                    }
                    __syncthreads();
                }
                if (has_nxt && tile == 0 && (!k_deferred_commit || prev_acc == 0) && use_smem_out) {
                    nxt0 = V::template load_state_256b<k_evict_state>(rec_state_in_base + off0 +
                                                                      k_tile_stride);
                    nxt1 = V::template load_state_256b<k_evict_state>(rec_state_in_base + off0 +
                                                                      k_tile_stride + k_head_dim);
                }

                for (int c = 0; c < chunk; ++c) {
                    const int64_t t_row = static_cast<int64_t>(row0 + base + c);
                    __nv_bfloat16* const dst =
                        use_smem_out
                            ? &s_out[c][j0]
                            : (out + static_cast<int64_t>(static_cast<int>(t_row) * v_heads + h) *
                                         k_head_dim +
                               j0);
                    gdn_step_2rows_slots(cur0, cur1, s_q[c][lane], s_k[c][lane], s_decay[c],
                                         s_beta[c], __bfloat162float(s_v[c][j0 + owned_r]), lane,
                                         dst);
                }
                if (!use_smem_out || (prev_acc > 0 && has_nxt)) __syncthreads();
            }
        }
        if (has_nxt) {
            if ((!k_deferred_commit || prev_acc == 0) && use_smem_out) {
                cur0 = nxt0;
                cur1 = nxt1;
            } else {
                cur0 = V::template load_state_256b<k_evict_state>(rec_state_in_base + off0 +
                                                                  k_tile_stride);
                cur1 = V::template load_state_256b<k_evict_state>(rec_state_in_base + off0 +
                                                                  k_tile_stride + k_head_dim);
            }
        }
    }

    if (n_tok <= 0) {
        pdl_launch_dependents();
        return;
    }
    __syncthreads();

    for (int t = wid; t < n_tok; t += k_v128_warps) {
        const int64_t t_row = static_cast<int64_t>(row0 + t);
        const int row = static_cast<int>(t_row) * v_heads + h;
        const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
        const int64_t z_off = t_row * z_stride + static_cast<int64_t>(h) * k_head_dim;
        const __nv_bfloat16* const src = use_smem_out ? s_out[t] : (out + row_base);
        detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, false>(
            src, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane, gate_silu);
    }
    pdl_launch_dependents();
}

template <bool k_deferred_fold>
__device__ __forceinline__ void init_conv_hist_4(
    const float* conv_s_src, float* conv_s_dst, const __nv_bfloat16* prev_cin, int64_t qkv_dim_i64,
    int prev_qkv_stride, int prev_acc, int prev_row0, int ch, bool write_dst, float& h0, float& h1,
    float& h2, const int* prev_path = nullptr) {
    h0 = conv_s_src ? conv_s_src[0 * qkv_dim_i64 + ch] : 0.0f;
    h1 = conv_s_src ? conv_s_src[1 * qkv_dim_i64 + ch] : 0.0f;
    h2 = conv_s_src ? conv_s_src[2 * qkv_dim_i64 + ch] : 0.0f;
    if constexpr (k_deferred_fold) {
        if (prev_acc > 0) {
            const int start_step = prev_acc > 3 ? (prev_acc - 3) : 0;
            for (int step = start_step; step < prev_acc; ++step) {
                const int step_off = prev_path ? prev_path[step] : step;
                const int64_t p_row = static_cast<int64_t>(prev_row0 + step_off);
                h0 = h1;
                h1 = h2;
                h2 = __bfloat162float(prev_cin[p_row * prev_qkv_stride + ch]);
            }
        }
        if (conv_s_dst != nullptr && write_dst) {
            conv_s_dst[0 * qkv_dim_i64 + ch] = h0;
            conv_s_dst[1 * qkv_dim_i64 + ch] = h1;
            conv_s_dst[2 * qkv_dim_i64 + ch] = h2;
        }
    } else {
        (void)conv_s_dst;
        (void)prev_cin;
        (void)prev_qkv_stride;
        (void)prev_acc;
        (void)prev_row0;
        (void)prev_path;
        (void)write_dst;
    }
}

struct SlotBankSmem {
    const float* conv_src;
    float* conv_dst;
    const __nv_bfloat16* prev_cin;
    const __nv_bfloat16* prev_qkv;
    const __nv_bfloat16* prev_a;
    const __nv_bfloat16* prev_b;
    __nv_bfloat16* cin_dst;
    __nv_bfloat16* qkv_dst;
    __nv_bfloat16* a_dst;
    __nv_bfloat16* b_dst;
};

__device__ __forceinline__ void load_slot_banks_pdl(
    const DeferredBanks& banks, int slot_id, int64_t conv_slot_stride_elems, SlotBankSmem& out,
    int& out_prev_acc, int& out_prev_row0) {
    const int cb = banks.cur_bank_dev ? (pdl_load_dep_i32(banks.cur_bank_dev) & 1) : 0;
    const int pb = cb ^ 1;
    out_prev_acc =
        banks.prev_slot_accepted ? pdl_load_dep_i32(banks.prev_slot_accepted + slot_id) : 0;
    out_prev_row0 =
        banks.prev_slot_offsets ? pdl_load_dep_i32(banks.prev_slot_offsets + slot_id) : 0;
    const float* const csrc = pick_bank(banks.conv_state[0], banks.conv_state[1], pb);
    float* const cdst = pick_bank(banks.conv_state[0], banks.conv_state[1], cb);
    out.conv_src = csrc ? (csrc + static_cast<int64_t>(slot_id) * conv_slot_stride_elems) : nullptr;
    out.conv_dst = cdst ? (cdst + static_cast<int64_t>(slot_id) * conv_slot_stride_elems) : nullptr;
    out.prev_cin = pick_bank(banks.conv_in[0], banks.conv_in[1], pb);
    out.prev_qkv = pick_bank(banks.qkv_conv[0], banks.qkv_conv[1], pb);
    out.prev_a = pick_bank(banks.a[0], banks.a[1], pb);
    out.prev_b = pick_bank(banks.b[0], banks.b[1], pb);
    out.cin_dst = pick_bank(banks.conv_in[0], banks.conv_in[1], cb);
    out.qkv_dst = pick_bank(banks.qkv_conv[0], banks.qkv_conv[1], cb);
    out.a_dst = pick_bank(banks.a[0], banks.a[1], cb);
    out.b_dst = pick_bank(banks.b[0], banks.b[1], cb);
}

template <bool k_deferred>
struct V128PrevFoldSmem {};

template <>
struct V128PrevFoldSmem<true> {
    alignas(16) float k[k_v128_chunk][128];
    alignas(16) __nv_bfloat16 v[k_v128_chunk][128];
    float decay[k_v128_chunk];
    float beta[k_v128_chunk];
};

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state, bool k_deferred_fold>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_v128_threads, k_deferred_fold ? 1 : 2)
#else
__global__ void __launch_bounds__(k_v128_threads, 2)
#endif
conv1d_recurrent_deferred_norm_gated_slots_128_v128_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_base, int64_t conv_slot_stride_elems,
    __nv_bfloat16* __restrict__ qkv_conv_stash, __nv_bfloat16* __restrict__ conv_in_stash,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b_gate,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, float* rec_state_io_base, int64_t rec_slot_stride_elems,
    const __nv_bfloat16* __restrict__ z, int z_stride, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    const SlotInput* __restrict__ slots, int k_heads, int v_heads, int v_per_k, float eps,
    DeferredBanks banks, bool gate_silu, uint32_t zero_opaque) {
    using V = SlotVecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    constexpr int k_conv_threads_cta = 3 * k_head_dim;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_prev_acc;
    __shared__ int s_prev_row0;
    __shared__ int s_slot_id;
    __shared__ int s_row0;
    __shared__ int s_n_tok;
    __shared__ int64_t s_state_base;
    __shared__ float s_neg_a;
    __shared__ float s_dt_b;
    __shared__ const float* s_conv_src;
    __shared__ float* s_conv_dst;
    __shared__ const __nv_bfloat16* s_prev_cin;
    __shared__ const __nv_bfloat16* s_prev_qkv;
    __shared__ const __nv_bfloat16* s_prev_a;
    __shared__ const __nv_bfloat16* s_prev_b;
    __shared__ __nv_bfloat16* s_cin_dst;
    __shared__ __nv_bfloat16* s_qkv_dst;
    __shared__ __nv_bfloat16* s_a_dst;
    __shared__ __nv_bfloat16* s_b_dst;
    __shared__ __align__(16) float s_q[k_v128_chunk][k_head_dim];
    __shared__ __align__(16) float s_k[k_v128_chunk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_v128_chunk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_out[k_v128_chunk][k_head_dim];
    __shared__ float s_decay[k_v128_chunk];
    __shared__ float s_beta[k_v128_chunk];
    __shared__ V128PrevFoldSmem<k_deferred_fold> s_prev;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const bool owns_qk = detail::owns_key_head<k_tiled_heads>(h, k_heads, v_per_k);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
    const int64_t qkv_dim_i64 = static_cast<int64_t>(qkv_dim);

    if (tid == 0) {
        s_neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
        s_dt_b = dt_bias[h];
    }

    pdl_wait_fenced(zero_opaque);
    const SlotInput s_in = slots[b];
    if (s_in.slot_id < 0) {
        pdl_launch_dependents();
        return;
    }
    const int n_tok = 1 + s_in.draft_tokens;
    if (n_tok <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int64_t state_head_stride =
        static_cast<int64_t>(k_head_dim) * static_cast<int64_t>(k_head_dim);
    const int64_t warp_state_off =
        static_cast<int64_t>(wid * k_v128_rows_per_warp) * k_head_dim + static_cast<int64_t>(i0);
    constexpr int64_t k_tile_stride = static_cast<int64_t>(k_v128_tile_rows) * k_head_dim;

    if (tid == 0) {
        s_slot_id = s_in.slot_id;
        s_row0 = s_in.offset_rows;
        s_n_tok = n_tok;
        s_state_base = static_cast<int64_t>(s_in.slot_id) * rec_slot_stride_elems +
                       static_cast<int64_t>(h) * state_head_stride;
        if constexpr (k_deferred_fold) {
            const int cb = banks.cur_bank_dev ? (pdl_load_dep_i32(banks.cur_bank_dev) & 1) : 0;
            const int pb = cb ^ 1;
            s_prev_acc = banks.prev_slot_accepted
                             ? pdl_load_dep_i32(banks.prev_slot_accepted + s_in.slot_id)
                             : 0;
            s_prev_row0 = banks.prev_slot_offsets
                              ? pdl_load_dep_i32(banks.prev_slot_offsets + s_in.slot_id)
                              : 0;
            const float* const csrc = pick_bank(banks.conv_state[0], banks.conv_state[1], pb);
            float* const cdst = pick_bank(banks.conv_state[0], banks.conv_state[1], cb);
            s_conv_src = csrc ? (csrc + static_cast<int64_t>(s_in.slot_id) * conv_slot_stride_elems)
                              : nullptr;
            s_conv_dst = cdst ? (cdst + static_cast<int64_t>(s_in.slot_id) * conv_slot_stride_elems)
                              : nullptr;
            s_prev_cin = pick_bank(banks.conv_in[0], banks.conv_in[1], pb);
            s_prev_qkv = pick_bank(banks.qkv_conv[0], banks.qkv_conv[1], pb);
            s_prev_a = pick_bank(banks.a[0], banks.a[1], pb);
            s_prev_b = pick_bank(banks.b[0], banks.b[1], pb);
            s_cin_dst = pick_bank(banks.conv_in[0], banks.conv_in[1], cb);
            s_qkv_dst = pick_bank(banks.qkv_conv[0], banks.qkv_conv[1], cb);
            s_a_dst = pick_bank(banks.a[0], banks.a[1], cb);
            s_b_dst = pick_bank(banks.b[0], banks.b[1], cb);
        }
    }
    __syncthreads();
    if constexpr (!k_deferred_fold) {
        (void)banks;
        (void)s_prev;
        (void)s_prev_acc;
        (void)s_prev_row0;
        (void)s_conv_src;
        (void)s_conv_dst;
        (void)s_prev_cin;
        (void)s_prev_qkv;
        (void)s_prev_a;
        (void)s_prev_b;
        (void)s_cin_dst;
        (void)s_qkv_dst;
        (void)s_a_dst;
        (void)s_b_dst;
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
    } else if (role == 2) {
        conv_ch = 2 * key_dim + h * k_head_dim + ch_d;
        write_ch = true;
    }

    const bool use_smem_out = (s_n_tok <= k_v128_chunk);
    const bool fast_db = use_smem_out && (!k_deferred_fold || s_prev_acc <= k_v128_chunk);

    if (fast_db) {
        const int64_t head_base = s_state_base + warp_state_off;
        Vec cur0{};
        Vec cur1{};
        if constexpr (!k_deferred_fold) {
            cur0 = V::template load_state_256b<k_evict_state>(rec_state_io_base + head_base);
            cur1 = V::template load_state_256b<k_evict_state>(rec_state_io_base + head_base +
                                                              k_head_dim);
        }
        if constexpr (k_deferred_fold) {
            const int pa = s_prev_acc;
            if (pa > 0 && wid < pa) {
                const int64_t p_row = static_cast<int64_t>(s_prev_row0 + wid);
                Vec pkv = V::load_bf16(s_prev_qkv + p_row * banks.qkv_stride +
                                       static_cast<int64_t>(key_dim + hk * k_head_dim) + i0);
                reinterpret_cast<uint2*>(s_prev.v[wid])[lane] = *reinterpret_cast<const uint2*>(
                    s_prev_qkv + p_row * banks.qkv_stride +
                    static_cast<int64_t>(2 * key_dim + h * k_head_dim) + i0);
                const float pkinv = rsqrtf(warp_reduce_sum(V::dot(pkv, pkv)) + eps);
                reinterpret_cast<Vec*>(s_prev.k[wid])[lane] = V::scale(pkv, pkinv);
                if (lane == 0) {
                    const int64_t gh = p_row * banks.ba_stride + h;
                    s_prev.decay[wid] =
                        expf(s_neg_a * softplus_f32(__bfloat162float(s_prev_a[gh]) + s_dt_b));
                    s_prev.beta[wid] = sigmoid_f32(__bfloat162float(s_prev_b[gh]));
                }
            }
        }
        if (tid < k_conv_threads_cta) {
            float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
            const float* const conv_s_src =
                k_deferred_fold
                    ? s_conv_src
                    : (conv_state_base
                           ? (conv_state_base +
                              static_cast<int64_t>(s_slot_id) * conv_slot_stride_elems)
                           : nullptr);
            float* const conv_s_dst = k_deferred_fold ? s_conv_dst : nullptr;
            init_conv_hist_4<k_deferred_fold>(conv_s_src, conv_s_dst,
                                              k_deferred_fold ? s_prev_cin : nullptr, qkv_dim_i64,
                                              k_deferred_fold ? banks.qkv_stride : 0,
                                              k_deferred_fold ? s_prev_acc : 0,
                                              k_deferred_fold ? s_prev_row0 : 0, conv_ch, write_ch,
                                              h0, h1, h2);
            __nv_bfloat16* const cin_dst = k_deferred_fold ? s_cin_dst : conv_in_stash;
            __nv_bfloat16* const qkv_dst = k_deferred_fold ? s_qkv_dst : qkv_conv_stash;
            const bool write_cin = (cin_dst != nullptr) && write_ch;
            const bool write_qkv = (qkv_dst != nullptr) && write_ch;
            const float4 cw = detail::load_conv_w4(conv_w, conv_ch);
            const int nt = s_n_tok;
            const int r0 = s_row0;
            for (int c = 0; c < nt; ++c) {
                const int64_t t_row = static_cast<int64_t>(r0 + c);
                const __nv_bfloat16 x_raw = qkv_raw[t_row * qkv_stride + conv_ch];
                if (write_cin) cin_dst[t_row * qkv_dim_i64 + conv_ch] = x_raw;
                const float xt = __bfloat162float(x_raw);
                const float acc = fmaf(cw.w, xt, fmaf(cw.z, h2, fmaf(cw.y, h1, cw.x * h0)));
                h0 = h1;
                h1 = h2;
                h2 = xt;
                const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(silu_f32(acc));
                if (write_qkv) qkv_dst[t_row * qkv_dim_i64 + conv_ch] = y_bf16;
                if (role == 0) {
                    s_q[c][ch_d] = __bfloat162float(y_bf16);
                } else if (role == 1) {
                    s_k[c][ch_d] = __bfloat162float(y_bf16);
                } else {
                    s_v[c][ch_d] = y_bf16;
                }
            }
        } else if (tid < k_conv_threads_cta + s_n_tok) {
            const int c = tid - k_conv_threads_cta;
            const int64_t t_row = static_cast<int64_t>(s_row0 + c);
            const int64_t gh = t_row * gate_stride + h;
            const __nv_bfloat16 a_raw = a[gh];
            const __nv_bfloat16 b_raw = b_gate[gh];
            if constexpr (k_deferred_fold) {
                const int64_t st_gh = t_row * v_heads + h;
                if (s_a_dst != nullptr) s_a_dst[st_gh] = a_raw;
                if (s_b_dst != nullptr) s_b_dst[st_gh] = b_raw;
            }
            s_decay[c] = expf(s_neg_a * softplus_f32(__bfloat162float(a_raw) + s_dt_b));
            s_beta[c] = sigmoid_f32(__bfloat162float(b_raw));
        }
        __syncthreads();

        if constexpr (k_deferred_fold) {
            cur0 = V::template load_state_256b<k_evict_state>(rec_state_io_base + head_base);
            cur1 = V::template load_state_256b<k_evict_state>(rec_state_io_base + head_base +
                                                              k_head_dim);
        }

        if (wid < s_n_tok) {
            Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
            Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
            const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
            const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
            reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
            reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
        }
        __syncthreads();

#pragma unroll 1
        for (int tile = 0; tile < k_v128_tiles; ++tile) {
            const int64_t off0 = head_base + static_cast<int64_t>(tile) * k_tile_stride;
            const int j0 = tile * k_v128_tile_rows + wid * k_v128_rows_per_warp;
            const bool has_nxt = (tile + 1 < k_v128_tiles);
            Vec nxt0{};
            Vec nxt1{};
            if (has_nxt) {
                nxt0 = V::template load_state_256b<k_evict_state>(rec_state_io_base + off0 +
                                                                  k_tile_stride);
                nxt1 = V::template load_state_256b<k_evict_state>(rec_state_io_base + off0 +
                                                                  k_tile_stride + k_head_dim);
            }
            if constexpr (k_deferred_fold) {
                const int pa = s_prev_acc;
                if (pa > 0) {
#pragma unroll 1
                    for (int c = 0; c < pa; ++c) {
                        gdn_update_2rows_slots(cur0, cur1,
                                               reinterpret_cast<const Vec*>(s_prev.k[c])[lane],
                                               s_prev.decay[c], s_prev.beta[c],
                                               __bfloat162float(s_prev.v[c][j0 + owned_r]), lane);
                    }
                    V::template store_state<k_evict_state>(rec_state_io_base + off0, cur0);
                    V::template store_state<k_evict_state>(rec_state_io_base + off0 + k_head_dim,
                                                           cur1);
                }
            }
            const int nt = s_n_tok;
#pragma unroll 1
            for (int c = 0; c < nt; ++c) {
                gdn_step_2rows_slots(cur0, cur1, reinterpret_cast<const Vec*>(s_q[c])[lane],
                                     reinterpret_cast<const Vec*>(s_k[c])[lane], s_decay[c],
                                     s_beta[c], __bfloat162float(s_v[c][j0 + owned_r]), lane,
                                     &s_out[c][j0]);
            }
            if (has_nxt) {
                cur0 = nxt0;
                cur1 = nxt1;
            }
        }
    } else {
        const int64_t head_base = s_state_base + warp_state_off;
#pragma unroll 1
        for (int tile = 0; tile < k_v128_tiles; ++tile) {
            const int64_t off0 = head_base + static_cast<int64_t>(tile) * k_tile_stride;
            const int j0 = tile * k_v128_tile_rows + wid * k_v128_rows_per_warp;
            const bool has_nxt = (tile + 1 < k_v128_tiles);
            Vec cur0 = V::template load_state_256b<k_evict_state>(rec_state_io_base + off0);
            Vec cur1 =
                V::template load_state_256b<k_evict_state>(rec_state_io_base + off0 + k_head_dim);

            if constexpr (k_deferred_fold) {
                const int prev_acc_all = s_prev_acc;
                if (prev_acc_all > 0) {
                    const int prev_row0 = s_prev_row0;
                    const __nv_bfloat16* const prev_qkv = s_prev_qkv;
                    const __nv_bfloat16* const prev_a = s_prev_a;
                    const __nv_bfloat16* const prev_b = s_prev_b;
                    for (int pbase = 0; pbase < prev_acc_all; pbase += k_v128_chunk) {
                        const int pchunk = min(k_v128_chunk, prev_acc_all - pbase);
                        if (wid < pchunk) {
                            const int64_t p_row = static_cast<int64_t>(prev_row0 + pbase + wid);
                            Vec pkv = V::load_bf16(prev_qkv + p_row * banks.qkv_stride +
                                                   static_cast<int64_t>(key_dim + hk * k_head_dim) +
                                                   i0);
                            reinterpret_cast<uint2*>(s_v[wid])[lane] =
                                *reinterpret_cast<const uint2*>(
                                    prev_qkv + p_row * banks.qkv_stride +
                                    static_cast<int64_t>(2 * key_dim + h * k_head_dim) + i0);
                            const float pkinv = rsqrtf(warp_reduce_sum(V::dot(pkv, pkv)) + eps);
                            reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(pkv, pkinv);
                            if (lane == 0) {
                                const int64_t gh = p_row * banks.ba_stride + h;
                                s_decay[wid] = expf(
                                    s_neg_a * softplus_f32(__bfloat162float(prev_a[gh]) + s_dt_b));
                                s_beta[wid] = sigmoid_f32(__bfloat162float(prev_b[gh]));
                            }
                        }
                        __syncthreads();
                        for (int c = 0; c < pchunk; ++c) {
                            gdn_update_2rows_slots(cur0, cur1,
                                                   reinterpret_cast<const Vec*>(s_k[c])[lane],
                                                   s_decay[c], s_beta[c],
                                                   __bfloat162float(s_v[c][j0 + owned_r]), lane);
                        }
                        __syncthreads();
                    }
                    V::template store_state<k_evict_state>(rec_state_io_base + off0, cur0);
                    V::template store_state<k_evict_state>(rec_state_io_base + off0 + k_head_dim,
                                                           cur1);
                }
            }

            float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
            if (tid < k_conv_threads_cta) {
                const float* const conv_s_src =
                    k_deferred_fold
                        ? s_conv_src
                        : (conv_state_base
                               ? (conv_state_base +
                                  static_cast<int64_t>(s_slot_id) * conv_slot_stride_elems)
                               : nullptr);
                float* const conv_s_dst = (k_deferred_fold && tile == 0) ? s_conv_dst : nullptr;
                init_conv_hist_4<k_deferred_fold>(conv_s_src, conv_s_dst,
                                                  k_deferred_fold ? s_prev_cin : nullptr,
                                                  qkv_dim_i64,
                                                  k_deferred_fold ? banks.qkv_stride : 0,
                                                  k_deferred_fold ? s_prev_acc : 0,
                                                  k_deferred_fold ? s_prev_row0 : 0, conv_ch,
                                                  write_ch, h0, h1, h2);
            }

            const int nt = s_n_tok;
            const int r0 = s_row0;
            for (int base = 0; base < nt; base += k_v128_chunk) {
                const int chunk = min(k_v128_chunk, nt - base);
                if (tid < k_conv_threads_cta) {
                    __nv_bfloat16* const cin_dst = k_deferred_fold ? s_cin_dst : conv_in_stash;
                    __nv_bfloat16* const qkv_dst = k_deferred_fold ? s_qkv_dst : qkv_conv_stash;
                    const bool write_cin = (tile == 0) && (cin_dst != nullptr) && write_ch;
                    const bool write_qkv = (tile == 0) && (qkv_dst != nullptr) && write_ch;
                    const float4 cw = detail::load_conv_w4(conv_w, conv_ch);
                    for (int c = 0; c < chunk; ++c) {
                        const int64_t t_row = static_cast<int64_t>(r0 + base + c);
                        const __nv_bfloat16 x_raw = qkv_raw[t_row * qkv_stride + conv_ch];
                        if (write_cin) cin_dst[t_row * qkv_dim_i64 + conv_ch] = x_raw;
                        const float xt = __bfloat162float(x_raw);
                        const float acc = fmaf(cw.w, xt, fmaf(cw.z, h2, fmaf(cw.y, h1, cw.x * h0)));
                        h0 = h1;
                        h1 = h2;
                        h2 = xt;
                        const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(silu_f32(acc));
                        if (write_qkv) qkv_dst[t_row * qkv_dim_i64 + conv_ch] = y_bf16;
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
                    const int64_t t_row = static_cast<int64_t>(r0 + base + c);
                    const int64_t gh = t_row * gate_stride + h;
                    const __nv_bfloat16 a_raw = a[gh];
                    const __nv_bfloat16 b_raw = b_gate[gh];
                    if constexpr (k_deferred_fold) {
                        if (tile == 0) {
                            const int64_t st_gh = t_row * v_heads + h;
                            if (s_a_dst != nullptr) s_a_dst[st_gh] = a_raw;
                            if (s_b_dst != nullptr) s_b_dst[st_gh] = b_raw;
                        }
                    }
                    s_decay[c] = expf(s_neg_a * softplus_f32(__bfloat162float(a_raw) + s_dt_b));
                    s_beta[c] = sigmoid_f32(__bfloat162float(b_raw));
                }
                __syncthreads();

                if (wid < chunk) {
                    Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
                    Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
                    const float qinv_p =
                        rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
                    const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                    reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
                    reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
                }
                __syncthreads();

                for (int c = 0; c < chunk; ++c) {
                    const int64_t t_row = static_cast<int64_t>(r0 + base + c);
                    __nv_bfloat16* const dst =
                        use_smem_out
                            ? &s_out[c][j0]
                            : (out + static_cast<int64_t>(static_cast<int>(t_row) * v_heads + h) *
                                         k_head_dim +
                               j0);
                    gdn_step_2rows_slots(cur0, cur1, reinterpret_cast<const Vec*>(s_q[c])[lane],
                                         reinterpret_cast<const Vec*>(s_k[c])[lane], s_decay[c],
                                         s_beta[c], __bfloat162float(s_v[c][j0 + owned_r]), lane,
                                         dst);
                }
                if (base + k_v128_chunk < nt || has_nxt) __syncthreads();
            }
        }
    }

    __syncthreads();
    const int nt_out = s_n_tok;
    const int r0_out = s_row0;
    for (int t = wid; t < nt_out; t += k_v128_warps) {
        const int64_t t_row = static_cast<int64_t>(r0_out + t);
        const int row = static_cast<int>(t_row) * v_heads + h;
        const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
        const int64_t z_off = t_row * z_stride + static_cast<int64_t>(h) * k_head_dim;
        const __nv_bfloat16* const src = use_smem_out ? s_out[t] : (out + row_base);
        detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, false>(
            src, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane, gate_silu);
    }
    pdl_launch_dependents();
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state, bool k_deferred_fold>
__global__ void __launch_bounds__(k_tree_threads, 2)
conv1d_recurrent_deferred_norm_gated_slots_tree_128_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_base, int64_t conv_slot_stride_elems,
    __nv_bfloat16* __restrict__ qkv_conv_stash, __nv_bfloat16* __restrict__ conv_in_stash,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b_gate,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, float* rec_state_io_base, int64_t rec_slot_stride_elems,
    const __nv_bfloat16* __restrict__ z, int z_stride, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    const SlotInput* __restrict__ slots, const TreeSpec* __restrict__ slot_trees, int k_heads,
    int v_heads, int v_per_k, float eps, DeferredBanks banks, bool gate_silu, uint32_t zero_opaque) {
    using V = SlotVecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_prev_acc, s_prev_row0, s_slot_id, s_row0, s_n_tok;
    __shared__ int64_t s_state_base;
    __shared__ float s_neg_a, s_dt_b;
    __shared__ SlotBankSmem s_bk;
    __shared__ int s_prev_path[k_max_tree_nodes];
    __shared__ int8_t s_gdn_anc[k_max_tree_nodes][3];
    __shared__ uint64_t s_load_slots_u64, s_save_slots_u64;
    __shared__ __align__(16) float s_q[k_max_tree_nodes][k_head_dim];
    __shared__ __align__(16) float s_k[k_max_tree_nodes][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_max_tree_nodes][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_out[k_max_tree_nodes][k_head_dim];
    __shared__ float s_decay[k_max_tree_nodes];
    __shared__ float s_beta[k_max_tree_nodes];
    __shared__ V128PrevFoldSmem<k_deferred_fold> s_prev;
    extern __shared__ __align__(16) float4 sm_dyn[];
    auto* const sm_x = reinterpret_cast<float*>(sm_dyn);

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const bool owns_qk = detail::owns_key_head<k_tiled_heads>(h, k_heads, v_per_k);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
    const int64_t qkv_dim_i64 = static_cast<int64_t>(qkv_dim);

    if (tid == 0) {
        s_neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
        s_dt_b = dt_bias[h];
    }

    pdl_wait_fenced(zero_opaque);
    const SlotInput s_in = slots[b];
    const int n_tok = min(1 + s_in.draft_tokens, k_max_tree_nodes);
    if (s_in.slot_id < 0 || n_tok <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int64_t state_head_stride =
        static_cast<int64_t>(k_head_dim) * static_cast<int64_t>(k_head_dim);
    const int64_t warp_state_off =
        static_cast<int64_t>(wid * k_tree_rows_per_warp) * k_head_dim + static_cast<int64_t>(i0);
    constexpr int64_t k_tile_stride = static_cast<int64_t>(k_tree_tile_rows) * k_head_dim;

    if (tid == 0) {
        s_slot_id = s_in.slot_id;
        s_row0 = s_in.offset_rows;
        s_n_tok = n_tok;
        s_state_base = static_cast<int64_t>(s_in.slot_id) * rec_slot_stride_elems +
                       static_cast<int64_t>(h) * state_head_stride;
        const TreeSpec& ts = slot_trees[b];
        const auto* ld32 = reinterpret_cast<const int32_t*>(ts.load_slot);
        const auto* sv32 = reinterpret_cast<const int32_t*>(ts.save_slot);
        s_load_slots_u64 =
            static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_dep_i32(ld32))) |
            (static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_dep_i32(ld32 + 1))) << 32);
        s_save_slots_u64 =
            static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_dep_i32(sv32))) |
            (static_cast<uint64_t>(static_cast<uint32_t>(pdl_load_dep_i32(sv32 + 1))) << 32);
        for (int t = 0; t < k_max_tree_nodes; ++t) {
            s_gdn_anc[t][0] = ts.gdn_anc[t][0];
            s_gdn_anc[t][1] = ts.gdn_anc[t][1];
            s_gdn_anc[t][2] = ts.gdn_anc[t][2];
        }
        if constexpr (k_deferred_fold) {
            int raw_pa = 0;
            load_slot_banks_pdl(banks, s_in.slot_id, conv_slot_stride_elems, s_bk, raw_pa,
                                s_prev_row0);
            s_prev_acc = min(raw_pa, k_max_tree_nodes);
            if (banks.prev_slot_commits != nullptr) {
                const auto* pc32 =
                    reinterpret_cast<const int32_t*>(banks.prev_slot_commits + s_in.slot_id);
                const uint32_t w0 = static_cast<uint32_t>(pdl_load_dep_i32(pc32 + 0));
                const uint32_t w1 = static_cast<uint32_t>(pdl_load_dep_i32(pc32 + 1));
                const uint32_t w2 = static_cast<uint32_t>(pdl_load_dep_i32(pc32 + 2));
                s_prev_path[0] = static_cast<int>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
                s_prev_path[1] = static_cast<int>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
                s_prev_path[2] = static_cast<int>(static_cast<int8_t>((w0 >> 24) & 0xFFu));
                s_prev_path[3] = static_cast<int>(static_cast<int8_t>((w1 >> 0) & 0xFFu));
                s_prev_path[4] = static_cast<int>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
                s_prev_path[5] = static_cast<int>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
                s_prev_path[6] = static_cast<int>(static_cast<int8_t>((w1 >> 24) & 0xFFu));
                s_prev_path[7] = static_cast<int>(static_cast<int8_t>((w2 >> 0) & 0xFFu));
            } else {
                for (int i = 0; i < k_max_tree_nodes; ++i) s_prev_path[i] = i;
            }
        }
    }
    __syncthreads();
    if constexpr (!k_deferred_fold) {
        (void)banks;
        (void)s_prev;
        (void)s_prev_acc;
        (void)s_prev_row0;
        (void)s_prev_path;
        (void)s_bk;
    }

    if constexpr (k_deferred_fold) {
        const int pa = s_prev_acc;
        if (pa > 0 && wid < pa) {
            const int64_t p_row = static_cast<int64_t>(s_prev_row0 + s_prev_path[wid]);
            Vec pkv = V::load_bf16(s_bk.prev_qkv + p_row * banks.qkv_stride +
                                   static_cast<int64_t>(key_dim + hk * k_head_dim) + i0);
            reinterpret_cast<uint2*>(s_prev.v[wid])[lane] = *reinterpret_cast<const uint2*>(
                s_bk.prev_qkv + p_row * banks.qkv_stride +
                static_cast<int64_t>(2 * key_dim + h * k_head_dim) + i0);
            const float pkinv = rsqrtf(warp_reduce_sum(V::dot(pkv, pkv)) + eps);
            reinterpret_cast<Vec*>(s_prev.k[wid])[lane] = V::scale(pkv, pkinv);
            if (lane == 0) {
                const int64_t gh = p_row * banks.ba_stride + h;
                s_prev.decay[wid] =
                    expf(s_neg_a * softplus_f32(__bfloat162float(s_bk.prev_a[gh]) + s_dt_b));
                s_prev.beta[wid] = sigmoid_f32(__bfloat162float(s_bk.prev_b[gh]));
            }
        }
    }

    const int nt = s_n_tok;
    const int r0 = s_row0;
    const float* const conv_s_src =
        k_deferred_fold
            ? s_bk.conv_src
            : (conv_state_base
                   ? (conv_state_base + static_cast<int64_t>(s_slot_id) * conv_slot_stride_elems)
                   : nullptr);
    float* const conv_s_dst = k_deferred_fold ? s_bk.conv_dst : nullptr;
    __nv_bfloat16* const cin_dst = k_deferred_fold ? s_bk.cin_dst : conv_in_stash;
    __nv_bfloat16* const qkv_dst = k_deferred_fold ? s_bk.qkv_dst : qkv_conv_stash;

    for (int ch_idx = tid; ch_idx < k_tree_conv_channels; ch_idx += k_tree_threads) {
        const int role = ch_idx >> 7;
        const int ch_d = ch_idx & 127;
        const int conv_ch = (role == 0) ? (hk * k_head_dim + ch_d)
                          : (role == 1) ? (key_dim + hk * k_head_dim + ch_d)
                                        : (2 * key_dim + h * k_head_dim + ch_d);
        const bool write_ch = (role == 2) ? true : owns_qk;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        init_conv_hist_4<k_deferred_fold>(conv_s_src, conv_s_dst,
                                          k_deferred_fold ? s_bk.prev_cin : nullptr, qkv_dim_i64,
                                          k_deferred_fold ? banks.qkv_stride : 0,
                                          k_deferred_fold ? s_prev_acc : 0,
                                          k_deferred_fold ? s_prev_row0 : 0, conv_ch, write_ch, h0,
                                          h1, h2, k_deferred_fold ? s_prev_path : nullptr);
        sm_x[0 * k_tree_conv_channels + ch_idx] = h0;
        sm_x[1 * k_tree_conv_channels + ch_idx] = h1;
        sm_x[2 * k_tree_conv_channels + ch_idx] = h2;
        const bool write_cin = (cin_dst != nullptr) && write_ch;
        const bool write_qkv = (qkv_dst != nullptr) && write_ch;
        const float4 cw = detail::load_conv_w4(conv_w, conv_ch);
        for (int c = 0; c < nt; ++c) {
            const int64_t t_row = static_cast<int64_t>(r0 + c);
            const __nv_bfloat16 x_raw = qkv_raw[t_row * qkv_stride + conv_ch];
            if (write_cin) cin_dst[t_row * qkv_dim_i64 + conv_ch] = x_raw;
            const float xt = __bfloat162float(x_raw);
            sm_x[(c + 3) * k_tree_conv_channels + ch_idx] = xt;
            const float x0 = sm_x[(static_cast<int>(s_gdn_anc[c][0]) + 3) * k_tree_conv_channels + ch_idx];
            const float x1 = sm_x[(static_cast<int>(s_gdn_anc[c][1]) + 3) * k_tree_conv_channels + ch_idx];
            const float x2 = sm_x[(static_cast<int>(s_gdn_anc[c][2]) + 3) * k_tree_conv_channels + ch_idx];
            const float acc = fmaf(cw.w, xt, fmaf(cw.z, x2, fmaf(cw.y, x1, cw.x * x0)));
            const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(silu_f32(acc));
            if (write_qkv) qkv_dst[t_row * qkv_dim_i64 + conv_ch] = y_bf16;
            if (role == 0) s_q[c][ch_d] = __bfloat162float(y_bf16);
            else if (role == 1) s_k[c][ch_d] = __bfloat162float(y_bf16);
            else s_v[c][ch_d] = y_bf16;
        }
    }
    if (tid >= 128 && tid < 128 + nt) {
        const int c = tid - 128;
        const int64_t t_row = static_cast<int64_t>(r0 + c);
        const int64_t gh = t_row * gate_stride + h;
        const __nv_bfloat16 a_raw = a[gh];
        const __nv_bfloat16 b_raw = b_gate[gh];
        if constexpr (k_deferred_fold) {
            const int64_t st_gh = t_row * v_heads + h;
            if (s_bk.a_dst != nullptr) s_bk.a_dst[st_gh] = a_raw;
            if (s_bk.b_dst != nullptr) s_bk.b_dst[st_gh] = b_raw;
        }
        s_decay[c] = expf(s_neg_a * softplus_f32(__bfloat162float(a_raw) + s_dt_b));
        s_beta[c] = sigmoid_f32(__bfloat162float(b_raw));
    }
    __syncthreads();

    if (wid < nt) {
        Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
        Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
        const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
        const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
        reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
        reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
    }
    __syncthreads();

    const int64_t head_base = s_state_base + warp_state_off;
    Vec cur0 = V::template load_state_256b<k_evict_state>(rec_state_io_base + head_base);
    Vec cur1 =
        V::template load_state_256b<k_evict_state>(rec_state_io_base + head_base + k_head_dim);
    const uint64_t load_slots_u64 = s_load_slots_u64;
    const uint64_t save_slots_u64 = s_save_slots_u64;
    constexpr int k_stack_slot_stride = k_tree_warps * 2 * 32;
    const int stack_lane_off = (wid * 2) * 32 + lane;

#pragma unroll 1
    for (int tile = 0; tile < k_tree_tiles; ++tile) {
        const int64_t off0 = head_base + static_cast<int64_t>(tile) * k_tile_stride;
        const int j0 = tile * k_tree_tile_rows + wid * k_tree_rows_per_warp;
        const bool has_nxt = (tile + 1 < k_tree_tiles);
        Vec nxt0{};
        Vec nxt1{};
        if (has_nxt) {
            nxt0 = V::template load_state_256b<k_evict_state>(rec_state_io_base + off0 +
                                                              k_tile_stride);
            nxt1 = V::template load_state_256b<k_evict_state>(rec_state_io_base + off0 +
                                                              k_tile_stride + k_head_dim);
        }
        if constexpr (k_deferred_fold) {
            const int pa = s_prev_acc;
            if (pa > 0) {
#pragma unroll 1
                for (int c = 0; c < pa; ++c) {
                    gdn_update_2rows_slots(cur0, cur1,
                                           reinterpret_cast<const Vec*>(s_prev.k[c])[lane],
                                           s_prev.decay[c], s_prev.beta[c],
                                           __bfloat162float(s_prev.v[c][j0 + owned_r]), lane);
                }
                V::template store_state<k_evict_state>(rec_state_io_base + off0, cur0);
                V::template store_state<k_evict_state>(rec_state_io_base + off0 + k_head_dim, cur1);
            }
        }
#pragma unroll 1
        for (int c = 0; c < nt; ++c) {
            if (c > 0) {
                const int ld =
                    static_cast<int>(static_cast<int8_t>((load_slots_u64 >> (c * 8)) & 0xFFu));
                if (ld >= 0) {
                    const int base_off = ld * k_stack_slot_stride + stack_lane_off;
                    cur0 = sm_dyn[base_off];
                    cur1 = sm_dyn[base_off + 32];
                }
            }
            gdn_step_2rows_slots(cur0, cur1, reinterpret_cast<const Vec*>(s_q[c])[lane],
                                 reinterpret_cast<const Vec*>(s_k[c])[lane], s_decay[c], s_beta[c],
                                 __bfloat162float(s_v[c][j0 + owned_r]), lane, &s_out[c][j0]);
            const int sv =
                static_cast<int>(static_cast<int8_t>((save_slots_u64 >> (c * 8)) & 0xFFu));
            if (sv >= 0) {
                const int base_off = sv * k_stack_slot_stride + stack_lane_off;
                sm_dyn[base_off] = cur0;
                sm_dyn[base_off + 32] = cur1;
            }
        }
        if (has_nxt) {
            cur0 = nxt0;
            cur1 = nxt1;
        }
    }

    __syncthreads();
    for (int t = wid; t < nt; t += k_tree_warps) {
        const int64_t t_row = static_cast<int64_t>(r0 + t);
        const int row = static_cast<int>(t_row) * v_heads + h;
        const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
        const int64_t z_off = t_row * z_stride + static_cast<int64_t>(h) * k_head_dim;
        detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, false>(
            s_out[t], z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane, gate_silu);
    }
    pdl_launch_dependents();
}

template <bool k_m1>
void launch_rms_norm_gated_slots_128(__nv_bfloat16* out, const __nv_bfloat16* z, int z_stride,
                                     const float* norm_w, int32_t* q8_qs, float* q8_ds,
                                     const SlotInput* slots_dev, int v_heads, int bucket_slots,
                                     float eps, bool gate_silu, bool emit_q8, bool use_pdl,
                                     cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(v_heads), static_cast<unsigned>(bucket_slots));
    const dim3 block(k_m1 ? 32u : static_cast<unsigned>(k_g16_threads));
    for_bools(
        [&](auto q8_c) {
            CUDA_CHECK(pdl_launch(
                rms_norm_gated_slots_128_kernel<decltype(q8_c)::value, k_m1>, grid, block, 0,
                stream, use_pdl, out, z, z_stride, norm_w, emit_q8 ? q8_qs : nullptr,
                emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr, slots_dev, v_heads, eps,
                gate_silu, 0u));
        },
        emit_q8);
}

template <bool k_deferred_commit>
void launch_conv1d_silu_deferred_slots(
    const __nv_bfloat16* x, int x_row_stride, const float* weight, const float* conv_state_in_base,
    float* conv_state_out_base, int64_t conv_slot_stride_elems, __nv_bfloat16* out,
    __nv_bfloat16* conv_in_stash, const SlotInput* slots_dev, int bucket_slots, int channels,
    int conv_k, const __nv_bfloat16* prev_conv_in, const int32_t* prev_slot_offsets,
    const int32_t* prev_slot_accepted, cudaStream_t stream) {
    SEPPIA_CHECK(bucket_slots >= 0 && channels > 0 && x_row_stride >= channels,
                 "gdn::conv1d_silu_deferred_slots: invalid dimensions");
    SEPPIA_CHECK(conv_k >= 2 && conv_k <= 4,
                 "gdn::conv1d_silu_deferred_slots: conv_k must be in [2, 4]");
    if (bucket_slots == 0) return;
    SEPPIA_CHECK(x && weight && conv_state_in_base && slots_dev,
                 "gdn::conv1d_silu_deferred_slots: null pointer");
    if constexpr (k_deferred_commit) {
        SEPPIA_CHECK(conv_state_out_base && prev_conv_in && prev_slot_offsets && prev_slot_accepted,
                     "gdn::conv1d_silu_deferred_slots: null deferred-commit pointer");
    }
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_conv_threads)),
                    static_cast<unsigned>(bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    switch (conv_k) {
        case 2:
            CUDA_CHECK(pdl_launch(conv1d_silu_deferred_slots_kernel<2, k_deferred_commit>, grid,
                                  dim3(k_conv_threads), 0, stream, use_pdl, x, x_row_stride, weight,
                                  conv_state_in_base, conv_state_out_base, conv_slot_stride_elems,
                                  out, conv_in_stash, slots_dev, channels, prev_conv_in,
                                  prev_slot_offsets, prev_slot_accepted, 0u));
            break;
        case 3:
            CUDA_CHECK(pdl_launch(conv1d_silu_deferred_slots_kernel<3, k_deferred_commit>, grid,
                                  dim3(k_conv_threads), 0, stream, use_pdl, x, x_row_stride, weight,
                                  conv_state_in_base, conv_state_out_base, conv_slot_stride_elems,
                                  out, conv_in_stash, slots_dev, channels, prev_conv_in,
                                  prev_slot_offsets, prev_slot_accepted, 0u));
            break;
        case 4:
            CUDA_CHECK(pdl_launch(conv1d_silu_deferred_slots_kernel<4, k_deferred_commit>, grid,
                                  dim3(k_conv_threads), 0, stream, use_pdl, x, x_row_stride, weight,
                                  conv_state_in_base, conv_state_out_base, conv_slot_stride_elems,
                                  out, conv_in_stash, slots_dev, channels, prev_conv_in,
                                  prev_slot_offsets, prev_slot_accepted, 0u));
            break;
    }
}

template <bool k_deferred_commit>
bool launch_recurrent_step_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_in_base,
    float* rec_state_out_base, int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, cudaStream_t stream,
    int ba_stride, const DeferredCommitInputs& deferred_in) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, total_rows);
    if (bucket_slots == 0 || total_rows == 0) return false;
    SEPPIA_CHECK(a && b && a_log && dt_bias && rec_state_in_base && z && norm_w && slots_dev,
                 "gdn::recurrent_step_deferred_norm_gated_slots: null pointer");
    SEPPIA_CHECK(shape.head_dim == 128,
                 "gdn::recurrent_step_deferred_norm_gated_slots: requires head_dim=128");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim() && (eff_z_stride & 3) == 0,
                 "gdn::recurrent_step_deferred_norm_gated_slots: invalid z_stride");

    DeferredCommitInputs deferred = deferred_in;
    if constexpr (k_deferred_commit) {
        SEPPIA_CHECK(rec_state_out_base && deferred.prev_qkv && deferred.prev_a &&
                         deferred.prev_b && deferred.prev_slot_offsets &&
                         deferred.prev_slot_accepted,
                     "gdn::recurrent_step_deferred_norm_gated_slots: null deferred-commit pointer");
        if (deferred.prev_qkv_stride <= 0) deferred.prev_qkv_stride = shape.qkv_dim();
        if (deferred.prev_ba_stride <= 0) deferred.prev_ba_stride = shape.v_heads;
        SEPPIA_CHECK(deferred.prev_qkv_stride >= shape.qkv_dim() &&
                         deferred.prev_ba_stride >= shape.v_heads,
                     "gdn::recurrent_step_deferred_norm_gated_slots: invalid deferred strides");
    }

    const bool emit_q8 = (total_rows <= 32 && q8_qs != nullptr && q8_ds != nullptr);
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    const bool use_pdl = pdl_device_enabled();
    const bool evict = !shape.persist_state_l2;
    (void)head_counters;
    const dim3 grid(static_cast<unsigned>(shape.v_heads), 1u,
                    static_cast<unsigned>(bucket_slots));
    for_bools(
        [&](auto tiled_c, auto q8_c, auto evict_c) {
            CUDA_CHECK(pdl_launch(
                recurrent_step_deferred_norm_gated_slots_128_v128_kernel<
                    decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value,
                    k_deferred_commit>,
                grid, dim3(k_v128_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride,
                v_stride, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in_base,
                rec_state_out_base, rec_slot_stride_elems, z, eff_z_stride, norm_w, out,
                emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr,
                slots_dev, shape.k_heads, shape.v_heads, shape.v_per_k(), shape.rms_eps, deferred,
                shape.gate_act == GateAct::silu, 0u));
        },
        shape.head_map == HeadMap::tiled, emit_q8, evict);
    return emit_q8;
}

}  // namespace

void conv1d_silu_slots(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                       float* conv_state_base, int64_t conv_slot_stride_elems, __nv_bfloat16* out,
                       const SlotInput* slots_dev, int bucket_slots, int channels, int conv_k,
                       cudaStream_t stream) {
    SEPPIA_CHECK(bucket_slots >= 0 && channels > 0 && x_row_stride >= channels,
                 "gdn::conv1d_silu_slots: invalid dimensions");
    SEPPIA_CHECK(conv_k >= 2 && conv_k <= 4, "gdn::conv1d_silu_slots: conv_k must be in [2, 4]");
    if (bucket_slots == 0) return;
    SEPPIA_CHECK(x && weight && conv_state_base && out && slots_dev,
                 "gdn::conv1d_silu_slots: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_conv_threads)),
                    static_cast<unsigned>(bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    switch (conv_k) {
        case 2:
            CUDA_CHECK(pdl_launch(conv1d_silu_slots_kernel<2>, grid, dim3(k_conv_threads), 0,
                                  stream, use_pdl, x, x_row_stride, weight, conv_state_base,
                                  conv_slot_stride_elems, out, slots_dev, channels, 0u));
            break;
        case 3:
            CUDA_CHECK(pdl_launch(conv1d_silu_slots_kernel<3>, grid, dim3(k_conv_threads), 0,
                                  stream, use_pdl, x, x_row_stride, weight, conv_state_base,
                                  conv_slot_stride_elems, out, slots_dev, channels, 0u));
            break;
        case 4:
            CUDA_CHECK(pdl_launch(conv1d_silu_slots_kernel<4>, grid, dim3(k_conv_threads), 0,
                                  stream, use_pdl, x, x_row_stride, weight, conv_state_base,
                                  conv_slot_stride_elems, out, slots_dev, channels, 0u));
            break;
    }
}

void conv1d_silu_deferred_slots(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                                const float* conv_state_base, int64_t conv_slot_stride_elems,
                                __nv_bfloat16* out, __nv_bfloat16* conv_in_stash,
                                const SlotInput* slots_dev, int bucket_slots, int channels,
                                int conv_k, cudaStream_t stream) {
    launch_conv1d_silu_deferred_slots<false>(x, x_row_stride, weight, conv_state_base, nullptr,
                                             conv_slot_stride_elems, out, conv_in_stash, slots_dev,
                                             bucket_slots, channels, conv_k, nullptr, nullptr,
                                             nullptr, stream);
}

void conv1d_silu_deferred_slots(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                                float* conv_state_base, int64_t conv_slot_stride_elems,
                                __nv_bfloat16* out, __nv_bfloat16* conv_in_stash,
                                const SlotInput* slots_dev, int bucket_slots, int channels,
                                int conv_k, const __nv_bfloat16* prev_conv_in,
                                const int32_t* prev_slot_offsets,
                                const int32_t* prev_slot_accepted, cudaStream_t stream) {
    if (prev_slot_accepted == nullptr) {
        launch_conv1d_silu_deferred_slots<false>(x, x_row_stride, weight, conv_state_base, nullptr,
                                                 conv_slot_stride_elems, out, conv_in_stash,
                                                 slots_dev, bucket_slots, channels, conv_k, nullptr,
                                                 nullptr, nullptr, stream);
        return;
    }
    launch_conv1d_silu_deferred_slots<true>(x, x_row_stride, weight, conv_state_base,
                                            conv_state_base, conv_slot_stride_elems, out,
                                            conv_in_stash, slots_dev, bucket_slots, channels,
                                            conv_k, prev_conv_in, prev_slot_offsets,
                                            prev_slot_accepted, stream);
}

void recurrent_step_slots(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, float* rec_state_base,
                          int64_t rec_slot_stride_elems, __nv_bfloat16* out,
                          const SlotInput* slots_dev, int bucket_slots, cudaStream_t stream,
                          int ba_stride) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, bucket_slots);
    if (bucket_slots == 0) return;
    SEPPIA_CHECK(a && b && a_log && dt_bias && rec_state_base && slots_dev,
                 "gdn::recurrent_step_slots: null pointer");
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows),
                    static_cast<unsigned>(bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    const bool evict = !shape.persist_state_l2;
    for_bools(
        [&](auto hd128_c, auto tiled_c, auto evict_c) {
            CUDA_CHECK(pdl_launch(
                recurrent_step_slots_kernel<decltype(hd128_c)::value ? 128 : 64,
                                            decltype(tiled_c)::value, decltype(evict_c)::value>,
                grid, dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride, v_stride,
                a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_base,
                rec_slot_stride_elems, out, slots_dev, shape.k_heads, shape.v_heads,
                shape.v_per_k(), shape.rms_eps, 0u));
        },
        shape.head_dim == 128, shape.head_map == HeadMap::tiled, evict);
}

bool recurrent_step_fused_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, cudaStream_t stream, int ba_stride) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, bucket_slots);
    if (bucket_slots == 0) return false;
    SEPPIA_CHECK(a && b && a_log && dt_bias && rec_state_base && z && norm_w && slots_dev,
                 "gdn::recurrent_step_fused_norm_gated_slots: null pointer");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim(),
                 "gdn::recurrent_step_fused_norm_gated_slots: z_stride smaller than value_dim");

    const bool aligned_z = ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                           ((eff_z_stride & 3) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u);
    const bool emit_q8 = (bucket_slots <= 8 && q8_qs != nullptr && q8_ds != nullptr);
    if (shape.head_dim == 128 && aligned_z) {
        const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
        const dim3 grid(static_cast<unsigned>(shape.v_heads),
                        static_cast<unsigned>(shape.head_dim / k_g16_cta_rows),
                        static_cast<unsigned>(bucket_slots));
        const bool use_pdl = pdl_device_enabled();
        const bool evict = !shape.persist_state_l2;
        if (head_counters != nullptr) {
            for_bools(
                [&](auto tiled_c, auto q8_c, auto evict_c) {
                    CUDA_CHECK(pdl_launch(
                        recurrent_step_fused_norm_gated_slots_128_g16_kernel<
                            decltype(tiled_c)::value, decltype(q8_c)::value,
                            decltype(evict_c)::value, true>,
                        grid, dim3(k_g16_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride,
                        v_stride, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_base,
                        rec_slot_stride_elems, z, eff_z_stride, norm_w, out,
                        emit_q8 ? q8_qs : nullptr,
                        emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr, head_counters,
                        slots_dev, shape.k_heads, shape.v_heads, shape.v_per_k(), shape.rms_eps,
                        shape.gate_act == GateAct::silu, 0u));
                },
                shape.head_map == HeadMap::tiled, emit_q8, evict);
            return emit_q8;
        }
        for_bools(
            [&](auto tiled_c, auto evict_c) {
                CUDA_CHECK(pdl_launch(
                    recurrent_step_fused_norm_gated_slots_128_g16_kernel<
                        decltype(tiled_c)::value, false, decltype(evict_c)::value, false>,
                    grid, dim3(k_g16_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride,
                    v_stride, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_base,
                    rec_slot_stride_elems, z, eff_z_stride, norm_w, out,
                    static_cast<int32_t*>(nullptr), static_cast<float2*>(nullptr),
                    static_cast<int32_t*>(nullptr), slots_dev, shape.k_heads, shape.v_heads,
                    shape.v_per_k(), shape.rms_eps, shape.gate_act == GateAct::silu, 0u));
            },
            shape.head_map == HeadMap::tiled, evict);
        launch_rms_norm_gated_slots_128<true>(out, z, eff_z_stride, norm_w, q8_qs, q8_ds, slots_dev,
                                              shape.v_heads, bucket_slots, shape.rms_eps,
                                              shape.gate_act == GateAct::silu, emit_q8, use_pdl,
                                              stream);
        return emit_q8;
    }

    recurrent_step_slots(shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                         a_is_neg_exp, rec_state_base, rec_slot_stride_elems, out, slots_dev,
                         bucket_slots, stream, ba_stride);
    if (emit_q8) {
        return rms_norm_gated_sigmoid_strided_q8(out, z, eff_z_stride, norm_w, bucket_slots,
                                                 shape.v_heads, shape.head_dim, shape.rms_eps, out,
                                                 q8_qs, q8_ds, stream, shape.gate_act);
    }
    rms_norm_gated_sigmoid_strided(out, z, eff_z_stride, norm_w, bucket_slots, shape.v_heads,
                                   shape.head_dim, shape.rms_eps, out, stream, shape.gate_act);
    return false;
}

bool recurrent_step_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, cudaStream_t stream,
    int ba_stride) {
    return launch_recurrent_step_deferred_norm_gated_slots<false>(
        shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias, a_is_neg_exp,
        rec_state_base, nullptr, rec_slot_stride_elems, z, z_stride, norm_w, out, q8_qs, q8_ds,
        head_counters, slots_dev, bucket_slots, total_rows, stream, ba_stride,
        DeferredCommitInputs{});
}

bool recurrent_step_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, cudaStream_t stream,
    int ba_stride, const DeferredCommitInputs& deferred) {
    if (deferred.prev_slot_accepted == nullptr) {
        return launch_recurrent_step_deferred_norm_gated_slots<false>(
            shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias, a_is_neg_exp,
            rec_state_base, nullptr, rec_slot_stride_elems, z, z_stride, norm_w, out, q8_qs, q8_ds,
            head_counters, slots_dev, bucket_slots, total_rows, stream, ba_stride,
            DeferredCommitInputs{});
    }
    return launch_recurrent_step_deferred_norm_gated_slots<true>(
        shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias, a_is_neg_exp,
        rec_state_base, rec_state_base, rec_slot_stride_elems, z, z_stride, norm_w, out, q8_qs,
        q8_ds, head_counters, slots_dev, bucket_slots, total_rows, stream, ba_stride, deferred);
}

bool conv1d_recurrent_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_base, int64_t conv_slot_stride_elems, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, cudaStream_t stream,
    int ba_stride, const TreeSpec* slot_trees) {
    SEPPIA_CHECK(shape.k_heads > 0 && shape.v_heads > 0 && (shape.v_heads % shape.k_heads) == 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots: invalid head counts");
    SEPPIA_CHECK(shape.head_dim == 128,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots: requires head_dim=128");
    SEPPIA_CHECK(shape.conv_k >= 2 && shape.conv_k <= 4,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots: conv_k must be in [2, 4]");
    SEPPIA_CHECK(bucket_slots >= 0 && total_rows >= 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots: negative count");
    if (bucket_slots == 0 || total_rows == 0) return false;
    SEPPIA_CHECK(qkv_raw && conv_w && a && b && a_log && dt_bias && rec_state_base && z && norm_w &&
                     out && slots_dev,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots: null pointer");
    const int qkv_dim = shape.qkv_dim();
    SEPPIA_CHECK(qkv_stride >= qkv_dim,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots: qkv_stride smaller than qkv_dim");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim() && (eff_z_stride & 3) == 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots: invalid z_stride");

    const bool aligned = ((reinterpret_cast<std::uintptr_t>(conv_w) & 15u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(rec_state_base) & 15u) == 0u);
    const bool emit_q8 = (total_rows <= 32 && q8_qs != nullptr && q8_ds != nullptr);
    if (slot_trees != nullptr) {
        SEPPIA_CHECK(shape.conv_k == 4 && aligned,
                     "gdn::conv1d_recurrent_deferred_norm_gated_slots(tree): requires conv_k=4 "
                     "and aligned buffers");
        (void)head_counters;
        const DeferredBanks empty_banks{};
        const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
        const dim3 grid(static_cast<unsigned>(shape.v_heads), 1u,
                        static_cast<unsigned>(bucket_slots));
        const bool use_pdl = pdl_device_enabled();
        const bool evict = !shape.persist_state_l2;
        for_bools(
            [&](auto tiled_c, auto q8_c, auto evict_c) {
                CUDA_CHECK(pdl_launch(
                    conv1d_recurrent_deferred_norm_gated_slots_tree_128_kernel<
                        decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value,
                        false>,
                    grid, dim3(k_tree_threads), k_tree_dyn_smem_bytes, stream, use_pdl, qkv_raw,
                    qkv_stride, conv_w, conv_state_base, conv_slot_stride_elems, qkv_conv_stash,
                    conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    const_cast<float*>(rec_state_base), rec_slot_stride_elems, z, eff_z_stride,
                    norm_w, out, emit_q8 ? q8_qs : nullptr,
                    emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr, slots_dev, slot_trees,
                    shape.k_heads, shape.v_heads, shape.v_per_k(), shape.rms_eps, empty_banks,
                    shape.gate_act == GateAct::silu, 0u));
            },
            shape.head_map == HeadMap::tiled, emit_q8, evict);
        return emit_q8;
    }
    if (shape.conv_k == 4 && aligned) {
        (void)head_counters;
        const DeferredBanks empty_banks{};
        const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
        const dim3 grid(static_cast<unsigned>(shape.v_heads), 1u,
                        static_cast<unsigned>(bucket_slots));
        const bool use_pdl = pdl_device_enabled();
        const bool evict = !shape.persist_state_l2;
        for_bools(
            [&](auto tiled_c, auto q8_c, auto evict_c) {
                CUDA_CHECK(pdl_launch(
                    conv1d_recurrent_deferred_norm_gated_slots_128_v128_kernel<
                        decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value,
                        false>,
                    grid, dim3(k_v128_threads), 0, stream, use_pdl, qkv_raw, qkv_stride, conv_w,
                    conv_state_base, conv_slot_stride_elems, qkv_conv_stash, conv_in_stash, a, b,
                    a_log, dt_bias, a_is_neg_exp, gate_stride, const_cast<float*>(rec_state_base),
                    rec_slot_stride_elems, z, eff_z_stride, norm_w, out,
                    emit_q8 ? q8_qs : nullptr,
                    emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr, slots_dev, shape.k_heads,
                    shape.v_heads, shape.v_per_k(), shape.rms_eps, empty_banks,
                    shape.gate_act == GateAct::silu, 0u));
            },
            shape.head_map == HeadMap::tiled, emit_q8, evict);
        return emit_q8;
    }

    SEPPIA_CHECK(qkv_conv_stash != nullptr && conv_state_base != nullptr,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots: fallback requires stashes");
    conv1d_silu_deferred_slots(qkv_raw, qkv_stride, conv_w, conv_state_base, conv_slot_stride_elems,
                               qkv_conv_stash, conv_in_stash, slots_dev, bucket_slots, qkv_dim,
                               shape.conv_k, stream);
    return recurrent_step_deferred_norm_gated_slots(
        shape, qkv_conv_stash, qkv_conv_stash + shape.key_dim(),
        qkv_conv_stash + 2 * shape.key_dim(), qkv_dim, qkv_dim, qkv_dim, a, b, a_log, dt_bias,
        a_is_neg_exp, rec_state_base, rec_slot_stride_elems, z, eff_z_stride, norm_w, out, q8_qs,
        q8_ds, head_counters, slots_dev, bucket_slots, total_rows, stream, ba_stride);
}

bool conv1d_recurrent_deferred_norm_gated_slots(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    int64_t conv_slot_stride_elems, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, float* rec_state_base,
    int64_t rec_slot_stride_elems, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    const SlotInput* slots_dev, int bucket_slots, int total_rows, const DeferredBanks& banks_in,
    cudaStream_t stream, int ba_stride, const TreeSpec* slot_trees) {
    SEPPIA_CHECK(shape.k_heads > 0 && shape.v_heads > 0 && (shape.v_heads % shape.k_heads) == 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots(banks): invalid head counts");
    SEPPIA_CHECK(shape.head_dim == 128 && shape.conv_k == 4,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots(banks): requires head_dim=128, conv_k=4");
    SEPPIA_CHECK(bucket_slots >= 0 && total_rows >= 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots(banks): negative count");
    if (bucket_slots == 0 || total_rows == 0) return false;
    SEPPIA_CHECK(qkv_raw && conv_w && a && b && a_log && dt_bias && rec_state_base && z && norm_w &&
                     out && slots_dev && banks_in.conv_state[0] && banks_in.conv_state[1] &&
                     banks_in.qkv_conv[0] && banks_in.qkv_conv[1] && banks_in.conv_in[0] &&
                     banks_in.conv_in[1] && banks_in.a[0] && banks_in.a[1] && banks_in.b[0] &&
                     banks_in.b[1],
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots(banks): null pointer");
    const int qkv_dim = shape.qkv_dim();
    SEPPIA_CHECK(qkv_stride >= qkv_dim,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots(banks): qkv_stride < qkv_dim");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim() && (eff_z_stride & 3) == 0,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots(banks): invalid z_stride");

    DeferredBanks banks = banks_in;
    if (banks.qkv_stride <= 0) banks.qkv_stride = qkv_dim;
    if (banks.ba_stride <= 0) banks.ba_stride = shape.v_heads;
    const bool emit_q8 = (total_rows <= 32 && q8_qs != nullptr && q8_ds != nullptr);
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    (void)head_counters;
    const dim3 grid(static_cast<unsigned>(shape.v_heads), 1u, static_cast<unsigned>(bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    const bool evict = !shape.persist_state_l2;
    if (slot_trees != nullptr) {
        for_bools(
            [&](auto tiled_c, auto q8_c, auto evict_c) {
                CUDA_CHECK(pdl_launch(
                    conv1d_recurrent_deferred_norm_gated_slots_tree_128_kernel<
                        decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value,
                        true>,
                    grid, dim3(k_tree_threads), k_tree_dyn_smem_bytes, stream, use_pdl, qkv_raw,
                    qkv_stride, conv_w, static_cast<const float*>(nullptr), conv_slot_stride_elems,
                    static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), a,
                    b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_base,
                    rec_slot_stride_elems, z, eff_z_stride, norm_w, out, emit_q8 ? q8_qs : nullptr,
                    emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr, slots_dev, slot_trees,
                    shape.k_heads, shape.v_heads, shape.v_per_k(), shape.rms_eps, banks,
                    shape.gate_act == GateAct::silu, 0u));
            },
            shape.head_map == HeadMap::tiled, emit_q8, evict);
        return emit_q8;
    }
    for_bools(
        [&](auto tiled_c, auto q8_c, auto evict_c) {
            CUDA_CHECK(pdl_launch(
                conv1d_recurrent_deferred_norm_gated_slots_128_v128_kernel<
                    decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value,
                    true>,
                grid, dim3(k_v128_threads), 0, stream, use_pdl, qkv_raw, qkv_stride, conv_w,
                static_cast<const float*>(nullptr), conv_slot_stride_elems,
                static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_base, rec_slot_stride_elems, z,
                eff_z_stride, norm_w, out, emit_q8 ? q8_qs : nullptr,
                emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr, slots_dev, shape.k_heads,
                shape.v_heads, shape.v_per_k(), shape.rms_eps, banks,
                shape.gate_act == GateAct::silu, 0u));
        },
        shape.head_map == HeadMap::tiled, emit_q8, evict);
    return emit_q8;
}

}  // namespace seppia::kernels::gdn
