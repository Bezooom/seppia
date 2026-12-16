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

template <int k_conv>
__device__ __forceinline__ void load_conv_w(const float* __restrict__ weight, int c,
                                            float (&w)[k_conv]) {
    if constexpr (k_conv == 4) {
        const float4 v =
            __ldg(reinterpret_cast<const float4*>(weight + static_cast<int64_t>(c) * 4));
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    } else {
        const int64_t base = static_cast<int64_t>(c) * k_conv;
#pragma unroll
        for (int j = 0; j < k_conv; ++j) {
            w[j] = __ldg(weight + base + j);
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

template <int k_conv>
__global__ void __launch_bounds__(k_conv_threads)
conv1d_silu_deferred_slots_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                  const float* __restrict__ weight, const float* conv_state_base,
                                  int64_t conv_slot_stride_elems, __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_in_stash,
                                  const SlotInput* __restrict__ slots, int channels,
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
    const float* const state =
        conv_state_base + static_cast<int64_t>(s.slot_id) * conv_slot_stride_elems;
    const int64_t ch = static_cast<int64_t>(channels);
    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        hist[j] = state[static_cast<int64_t>(j) * ch + c];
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

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_fused_norm_gated_slots_128_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b_gate,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, float* rec_state_base, int64_t rec_slot_stride_elems,
    const __nv_bfloat16* __restrict__ z, int z_stride, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    int32_t* __restrict__ head_counters, const SlotInput* __restrict__ slots, int k_heads,
    int v_heads, int v_per_k, float eps, uint32_t zero_opaque) {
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
    const int row = b * v_heads + h;
    const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
    if (lane == 0) {
        detail::store_out_pair<__nv_bfloat16>(out + row_base + j0, o0, o1);
    }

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
                out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane);
        }
    }
    pdl_launch_dependents();

    V::template store_state<k_evict_state>(rec_state_base + off0, s0);
    V::template store_state<k_evict_state>(rec_state_base + off1, s1);
}

template <bool k_tiled_heads, bool k_emit_q8>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_deferred_norm_gated_slots_128_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b_gate,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const float* __restrict__ rec_state_base, int64_t rec_slot_stride_elems,
    const __nv_bfloat16* __restrict__ z, int z_stride, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    int32_t* __restrict__ head_counters, const SlotInput* __restrict__ slots, int k_heads,
    int v_heads, int v_per_k, float eps, uint32_t zero_opaque) {
    using V = SlotVecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    constexpr int k_chunk = 4;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;
    __shared__ float4 s_q[k_chunk][32];
    __shared__ float4 s_k[k_chunk][32];
    __shared__ float s_decay[k_chunk];
    __shared__ float s_beta[k_chunk];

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

    const int n_tok = 1 + s.draft_tokens;
    if (n_tok <= 0) {
        pdl_launch_dependents();
        return;
    }
    const int row0 = s.offset_rows;
    const int64_t state_head_stride =
        static_cast<int64_t>(k_head_dim) * static_cast<int64_t>(k_head_dim);
    const int64_t slot_base = static_cast<int64_t>(s.slot_id) * rec_slot_stride_elems;
    const int64_t off0 = slot_base + static_cast<int64_t>(h) * state_head_stride +
                         static_cast<int64_t>(j0) * k_head_dim + static_cast<int64_t>(i0);
    const int64_t off1 = off0 + static_cast<int64_t>(k_head_dim);

    Vec s0 = V::template load_state<true>(rec_state_base + off0);
    Vec s1 = V::template load_state<true>(rec_state_base + off1);

    for (int base = 0; base < n_tok; base += k_chunk) {
        const int chunk = min(k_chunk, n_tok - base);
        if (wid < chunk) {
            const int64_t t_row = static_cast<int64_t>(row0 + base + wid);
            Vec qv_p = V::load_bf16(q + t_row * q_stride +
                                    static_cast<int64_t>(hk) * k_head_dim + i0);
            Vec kv_p = V::load_bf16(k + t_row * k_stride +
                                    static_cast<int64_t>(hk) * k_head_dim + i0);
            const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
            const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
            s_q[wid][lane] = V::scale(qv_p, qinv_p);
            s_k[wid][lane] = V::scale(kv_p, kinv_p);
            if (lane == 0) {
                const int64_t gh = t_row * gate_stride + h;
                const float g_val = neg_a * softplus_f32(__bfloat162float(a[gh]) + dt_b);
                s_decay[wid] = expf(g_val);
                s_beta[wid] = sigmoid_f32(__bfloat162float(b_gate[gh]));
            }
        }
        __syncthreads();

        for (int c = 0; c < chunk; ++c) {
            const int64_t t_row = static_cast<int64_t>(row0 + base + c);
            const Vec qv = s_q[c][lane];
            const Vec kv = s_k[c][lane];
            const float decay = s_decay[c];
            const float beta_t = s_beta[c];

            s0 = V::scale(s0, decay);
            s1 = V::scale(s1, decay);
            const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
            const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
            const int64_t v_base =
                t_row * v_stride + static_cast<int64_t>(h) * k_head_dim + j0;
            const float2 vf =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_base));
            const float delta0 = (vf.x - kv_mem0) * beta_t;
            const float delta1 = (vf.y - kv_mem1) * beta_t;
            s0 = V::fma(kv, delta0, s0);
            s1 = V::fma(kv, delta1, s1);

            const float o0 = warp_reduce_sum(V::dot(s0, qv));
            const float o1 = warp_reduce_sum(V::dot(s1, qv));
            const int row = static_cast<int>(t_row) * v_heads + h;
            const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
            if (lane == 0) {
                detail::store_out_pair<__nv_bfloat16>(out + row_base + j0, o0, o1);
            }
        }
        if (base + k_chunk < n_tok) __syncthreads();
    }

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
        for (int t = wid; t < n_tok; t += k_warps) {
            const int64_t t_row = static_cast<int64_t>(row0 + t);
            const int row = static_cast<int>(t_row) * v_heads + h;
            const int64_t row_base = static_cast<int64_t>(row) * k_head_dim;
            const int64_t z_off = t_row * z_stride + static_cast<int64_t>(h) * k_head_dim;
            detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
                out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane);
        }
    }
    pdl_launch_dependents();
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
    SEPPIA_CHECK(bucket_slots >= 0 && channels > 0 && x_row_stride >= channels,
                 "gdn::conv1d_silu_deferred_slots: invalid dimensions");
    SEPPIA_CHECK(conv_k >= 2 && conv_k <= 4,
                 "gdn::conv1d_silu_deferred_slots: conv_k must be in [2, 4]");
    if (bucket_slots == 0) return;
    SEPPIA_CHECK(x && weight && conv_state_base && slots_dev,
                 "gdn::conv1d_silu_deferred_slots: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_conv_threads)),
                    static_cast<unsigned>(bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    switch (conv_k) {
        case 2:
            CUDA_CHECK(pdl_launch(conv1d_silu_deferred_slots_kernel<2>, grid, dim3(k_conv_threads),
                                  0, stream, use_pdl, x, x_row_stride, weight, conv_state_base,
                                  conv_slot_stride_elems, out, conv_in_stash, slots_dev, channels,
                                  0u));
            break;
        case 3:
            CUDA_CHECK(pdl_launch(conv1d_silu_deferred_slots_kernel<3>, grid, dim3(k_conv_threads),
                                  0, stream, use_pdl, x, x_row_stride, weight, conv_state_base,
                                  conv_slot_stride_elems, out, conv_in_stash, slots_dev, channels,
                                  0u));
            break;
        case 4:
            CUDA_CHECK(pdl_launch(conv1d_silu_deferred_slots_kernel<4>, grid, dim3(k_conv_threads),
                                  0, stream, use_pdl, x, x_row_stride, weight, conv_state_base,
                                  conv_slot_stride_elems, out, conv_in_stash, slots_dev, channels,
                                  0u));
            break;
    }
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
    const bool evict = (bucket_slots >= 2) ? true : !shape.persist_state_l2;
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
    if (shape.head_dim == 128 && aligned_z && head_counters != nullptr) {
        const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
        const dim3 grid(static_cast<unsigned>(shape.v_heads),
                        static_cast<unsigned>(shape.head_dim / k_cta_rows),
                        static_cast<unsigned>(bucket_slots));
        const bool use_pdl = pdl_device_enabled();
        const bool evict = (bucket_slots >= 2) ? true : !shape.persist_state_l2;
        for_bools(
            [&](auto tiled_c, auto q8_c, auto evict_c) {
                CUDA_CHECK(pdl_launch(
                    recurrent_step_fused_norm_gated_slots_128_kernel<
                        decltype(tiled_c)::value, decltype(q8_c)::value, decltype(evict_c)::value>,
                    grid, dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride,
                    v_stride, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_base,
                    rec_slot_stride_elems, z, eff_z_stride, norm_w, out,
                    emit_q8 ? q8_qs : nullptr,
                    emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr, head_counters, slots_dev,
                    shape.k_heads, shape.v_heads, shape.v_per_k(), shape.rms_eps, 0u));
            },
            shape.head_map == HeadMap::tiled, emit_q8, evict);
        return emit_q8;
    }

    recurrent_step_slots(shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                         a_is_neg_exp, rec_state_base, rec_slot_stride_elems, out, slots_dev,
                         bucket_slots, stream, ba_stride);
    if (emit_q8) {
        return rms_norm_gated_sigmoid_strided_q8(out, z, eff_z_stride, norm_w, bucket_slots,
                                                 shape.v_heads, shape.head_dim, shape.rms_eps, out,
                                                 q8_qs, q8_ds, stream);
    }
    rms_norm_gated_sigmoid_strided(out, z, eff_z_stride, norm_w, bucket_slots, shape.v_heads,
                                   shape.head_dim, shape.rms_eps, out, stream);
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
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, total_rows);
    if (bucket_slots == 0 || total_rows == 0) return false;
    SEPPIA_CHECK(a && b && a_log && dt_bias && rec_state_base && z && norm_w && slots_dev &&
                     head_counters,
                 "gdn::recurrent_step_deferred_norm_gated_slots: null pointer");
    SEPPIA_CHECK(shape.head_dim == 128,
                 "gdn::recurrent_step_deferred_norm_gated_slots: requires head_dim=128");
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    SEPPIA_CHECK(eff_z_stride >= shape.value_dim() && (eff_z_stride & 3) == 0,
                 "gdn::recurrent_step_deferred_norm_gated_slots: invalid z_stride");

    const bool emit_q8 = (total_rows <= 8 && q8_qs != nullptr && q8_ds != nullptr);
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows),
                    static_cast<unsigned>(bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    for_bools(
        [&](auto tiled_c, auto q8_c) {
            CUDA_CHECK(pdl_launch(
                recurrent_step_deferred_norm_gated_slots_128_kernel<decltype(tiled_c)::value,
                                                                    decltype(q8_c)::value>,
                grid, dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride, v_stride,
                a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_base,
                rec_slot_stride_elems, z, eff_z_stride, norm_w, out, emit_q8 ? q8_qs : nullptr,
                emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr, head_counters, slots_dev,
                shape.k_heads, shape.v_heads, shape.v_per_k(), shape.rms_eps, 0u));
        },
        shape.head_map == HeadMap::tiled, emit_q8);
    return emit_q8;
}


}  // namespace seppia::kernels::gdn
