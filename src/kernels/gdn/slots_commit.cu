#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/pdl.cuh"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_commit_conv_threads = 256;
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
__global__ void __launch_bounds__(k_commit_conv_threads)
commit_conv_all_layers_slots_kernel(const CommitLayerDesc* __restrict__ layers, int channels,
                                    const SlotInput* __restrict__ slots,
                                    const int32_t* __restrict__ slot_accepted,
                                    const SlotTreeCommit* __restrict__ slot_commits,
                                    uint32_t zero_opaque) {
    const int c =
        static_cast<int>(blockIdx.x) * k_commit_conv_threads + static_cast<int>(threadIdx.x);
    const int layer_idx = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = slots[b];
    const int acc = (s.slot_id >= 0) ? slot_accepted[b] : 0;
    if (s.slot_id < 0 || acc <= 0 || acc > 1 + s.draft_tokens || c >= channels) {
        pdl_launch_dependents();
        return;
    }

    const CommitLayerDesc desc = layers[layer_idx];
    const int64_t ch = static_cast<int64_t>(channels);
    float* const conv_state =
        desc.conv_state + static_cast<int64_t>(s.slot_id) * desc.conv_slot_stride_elems;
    float old_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        old_s[j] = conv_state[static_cast<int64_t>(j) * ch + c];
    }
    float next_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_i = acc - (k_conv - 1) + j;
        if (src_i < 0) {
            const int s_row = src_i + (k_conv - 1);
            if constexpr (k_conv == 4) {
                next_s[j] = (s_row == 0) ? old_s[0] : ((s_row == 1) ? old_s[1] : old_s[2]);
            } else if constexpr (k_conv == 3) {
                next_s[j] = (s_row == 0) ? old_s[0] : old_s[1];
            } else {
                next_s[j] = old_s[0];
            }
        } else {
            const int src_step =
                slot_commits ? static_cast<int>(slot_commits[b].path[src_i]) : src_i;
            const int64_t row = static_cast<int64_t>(s.offset_rows + src_step);
            next_s[j] = __bfloat162float(desc.conv_in[row * ch + c]);
        }
    }
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        conv_state[static_cast<int64_t>(j) * ch + c] = next_s[j];
    }
    pdl_launch_dependents();
}

template <int k_head_dim, bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
commit_rec_all_layers_slots_kernel(const CommitLayerDesc* __restrict__ layers, int k_heads,
                                   int v_per_k, float eps, const SlotInput* __restrict__ slots,
                                   const int32_t* __restrict__ slot_accepted,
                                   const SlotTreeCommit* __restrict__ slot_commits,
                                   int bucket_slots, uint32_t zero_opaque) {
    using V = SlotVecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;
    constexpr int k_chunk = 8;

    pdl_wait_fenced(zero_opaque);
    const int layer_idx = static_cast<int>(blockIdx.z) / bucket_slots;
    const int b = static_cast<int>(blockIdx.z) % bucket_slots;
    const SlotInput s = slots[b];
    const int acc = (s.slot_id >= 0) ? slot_accepted[b] : 0;
    if (s.slot_id < 0 || acc <= 0 || acc > 1 + s.draft_tokens) {
        pdl_launch_dependents();
        return;
    }

    const CommitLayerDesc desc = layers[layer_idx];
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int i0 = lane * k_elems;

    const int64_t state_head_stride =
        static_cast<int64_t>(k_head_dim) * static_cast<int64_t>(k_head_dim);
    float* const rec_state =
        desc.rec_state + static_cast<int64_t>(s.slot_id) * desc.rec_slot_stride_elems;

    const float neg_a = desc.a_is_neg_exp ? desc.a_log[h] : -expf(desc.a_log[h]);
    const float dt_b = desc.dt_bias[h];
    const int key_dim = k_heads * k_head_dim;
    const int qkv_stride = desc.qkv_stride;
    const int ba_stride = desc.ba_stride;
    const __nv_bfloat16* const k_base = desc.qkv_conv + key_dim;
    const __nv_bfloat16* const v_base_ptr = desc.qkv_conv + 2 * key_dim;

    __shared__ float4 s_k_c[k_head_dim == 128 ? k_chunk : 1][k_head_dim == 128 ? 32 : 1];
    __shared__ float s_v_c[k_head_dim == 128 ? k_chunk : 1][k_head_dim == 128 ? k_cta_rows : 1];
    __shared__ float s_decay_c[k_head_dim == 128 ? k_chunk : 1];
    __shared__ float s_beta_c[k_head_dim == 128 ? k_chunk : 1];

    if constexpr (k_head_dim == 128) {
        const int hw = tid >> 4;
        const int hl = tid & 15;
        const int j = j_base + hw;
        const int64_t off0 = static_cast<int64_t>(h) * state_head_stride +
                             static_cast<int64_t>(j) * k_head_dim + static_cast<int64_t>(hl * 4);
        const int64_t off1 = off0 + 64;
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);

        for (int base = 0; base < acc; base += k_chunk) {
            const int chunk = min(k_chunk, acc - base);
            for (int c = wid; c < chunk; c += k_warps) {
                const int src_step =
                    slot_commits ? static_cast<int>(slot_commits[b].path[base + c]) : (base + c);
                const int64_t row = static_cast<int64_t>(s.offset_rows + src_step);
                Vec kv_p = V::load_bf16(k_base + row * qkv_stride +
                                        static_cast<int64_t>(hk) * k_head_dim + i0);
                const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                s_k_c[c][lane] = V::scale(kv_p, kinv_p);
                if (lane < k_cta_rows) {
                    s_v_c[c][lane] = __bfloat162float(
                        v_base_ptr[row * qkv_stride + static_cast<int64_t>(h) * k_head_dim +
                                   j_base + lane]);
                }
                if (lane == 0) {
                    const int64_t gh = row * ba_stride + h;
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
            if (base + k_chunk < acc) __syncthreads();
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    } else {
        const int j0 = j_base + wid * k_rows_per_warp;
        const int64_t off0 = static_cast<int64_t>(h) * state_head_stride +
                             static_cast<int64_t>(j0) * k_head_dim + static_cast<int64_t>(i0);
        const int64_t off1 = off0 + static_cast<int64_t>(k_head_dim);
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);
        for (int step = 0; step < acc; ++step) {
            const int src_step =
                slot_commits ? static_cast<int>(slot_commits[b].path[step]) : step;
            const int64_t row = static_cast<int64_t>(s.offset_rows + src_step);
            Vec kv = V::load_bf16(k_base + row * qkv_stride +
                                  static_cast<int64_t>(hk) * k_head_dim + i0);
            const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            kv = V::scale(kv, kinv);
            const int64_t gh = row * ba_stride + h;
            const float decay = expf(neg_a * softplus_f32(__bfloat162float(desc.a[gh]) + dt_b));
            const float beta_t = sigmoid_f32(__bfloat162float(desc.b[gh]));

            s0 = V::scale(s0, decay);
            s1 = V::scale(s1, decay);
            const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
            const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
            const int64_t v_off =
                row * qkv_stride + static_cast<int64_t>(h) * k_head_dim + j0;
            const float2 vf =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_base_ptr + v_off));
            const float delta0 = (vf.x - kv_mem0) * beta_t;
            const float delta1 = (vf.y - kv_mem1) * beta_t;
            s0 = V::fma(kv, delta0, s0);
            s1 = V::fma(kv, delta1, s1);
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    }
    pdl_launch_dependents();
}

}  // namespace


void commit_conv_all_layers_slots(const CommitLayerDesc* layers_dev, int num_layers, int channels,
                                  int conv_k, const SlotInput* slots_dev,
                                  const int32_t* slot_accepted_dev, int bucket_slots,
                                  cudaStream_t stream, const SlotTreeCommit* slot_commits_dev) {
    SEPPIA_CHECK(num_layers >= 0 && channels > 0 && bucket_slots >= 0,
                 "gdn::commit_conv_all_layers_slots: invalid shape");
    SEPPIA_CHECK(conv_k >= 2 && conv_k <= 4,
                 "gdn::commit_conv_all_layers_slots: conv_k must be in [2, 4]");
    if (num_layers == 0 || bucket_slots == 0) return;
    SEPPIA_CHECK(layers_dev && slots_dev && slot_accepted_dev,
                 "gdn::commit_conv_all_layers_slots: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_commit_conv_threads)),
                    static_cast<unsigned>(num_layers), static_cast<unsigned>(bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    switch (conv_k) {
        case 2:
            CUDA_CHECK(pdl_launch(commit_conv_all_layers_slots_kernel<2>, grid,
                                  dim3(k_commit_conv_threads), 0, stream, use_pdl, layers_dev,
                                  channels, slots_dev, slot_accepted_dev, slot_commits_dev, 0u));
            break;
        case 3:
            CUDA_CHECK(pdl_launch(commit_conv_all_layers_slots_kernel<3>, grid,
                                  dim3(k_commit_conv_threads), 0, stream, use_pdl, layers_dev,
                                  channels, slots_dev, slot_accepted_dev, slot_commits_dev, 0u));
            break;
        case 4:
            CUDA_CHECK(pdl_launch(commit_conv_all_layers_slots_kernel<4>, grid,
                                  dim3(k_commit_conv_threads), 0, stream, use_pdl, layers_dev,
                                  channels, slots_dev, slot_accepted_dev, slot_commits_dev, 0u));
            break;
    }
}

void commit_rec_all_layers_slots(const Shape& shape, const CommitLayerDesc* layers_dev,
                                 int num_layers, const SlotInput* slots_dev,
                                 const int32_t* slot_accepted_dev, int bucket_slots,
                                 cudaStream_t stream, const SlotTreeCommit* slot_commits_dev) {
    SEPPIA_CHECK(num_layers >= 0 && bucket_slots >= 0 && shape.k_heads > 0 && shape.v_heads > 0 &&
                     (shape.v_heads % shape.k_heads) == 0 &&
                     (shape.head_dim == 128 || shape.head_dim == 64),
                 "gdn::commit_rec_all_layers_slots: invalid shape");
    if (num_layers == 0 || bucket_slots == 0) return;
    SEPPIA_CHECK(layers_dev && slots_dev && slot_accepted_dev,
                 "gdn::commit_rec_all_layers_slots: null pointer");
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows),
                    static_cast<unsigned>(num_layers * bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    const bool evict = !shape.persist_state_l2;
    for_bools(
        [&](auto hd128_c, auto tiled_c, auto evict_c) {
            CUDA_CHECK(pdl_launch(
                commit_rec_all_layers_slots_kernel<decltype(hd128_c)::value ? 128 : 64,
                                                   decltype(tiled_c)::value,
                                                   decltype(evict_c)::value>,
                grid, dim3(k_threads), 0, stream, use_pdl, layers_dev, shape.k_heads,
                shape.v_per_k(), shape.rms_eps, slots_dev, slot_accepted_dev, slot_commits_dev,
                bucket_slots, 0u));
        },
        shape.head_dim == 128, shape.head_map == HeadMap::tiled, evict);
}

void commit_all_layers_slots(const Shape& shape, const CommitLayerDesc* layers_dev, int num_layers,
                             const SlotInput* slots_dev, const int32_t* slot_accepted_dev,
                             int bucket_slots, cudaStream_t stream,
                             const SlotTreeCommit* slot_commits_dev) {
    commit_conv_all_layers_slots(layers_dev, num_layers, shape.qkv_dim(), shape.conv_k, slots_dev,
                                 slot_accepted_dev, bucket_slots, stream, slot_commits_dev);
    commit_rec_all_layers_slots(shape, layers_dev, num_layers, slots_dev, slot_accepted_dev,
                                bucket_slots, stream, slot_commits_dev);
}

}  // namespace seppia::kernels::gdn
