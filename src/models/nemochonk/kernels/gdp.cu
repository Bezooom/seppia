#include "models/nemochonk/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels_nc {
namespace {

constexpr int k_gdp_dk = 128;
constexpr int k_gdp_dv = 64;
constexpr int k_gdp_r = 3;
constexpr int k_gdp_dv_tile = 8;
constexpr int k_gdp_v_tiles = k_gdp_dv / k_gdp_dv_tile;
constexpr int k_gdp_dec_nt = k_gdp_dk;
constexpr int k_gdp_dec_nw = k_gdp_dec_nt / 32;
constexpr float k_gdp_l2_eps = 1e-6f;
constexpr float k_gdp_q_scale = 0.08838834764831844f;

constexpr int k_wy_nt = 256;
constexpr int k_wy_nw = k_wy_nt / 32;
constexpr int k_wy_chunk = 8;
constexpr int k_wy_steps = k_wy_chunk * k_gdp_r;

__device__ __forceinline__ float warp_sum_f(float x) {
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

__device__ __forceinline__ float reduce_128_smem(float x, float* s_w4, int warp, int lane) {
    x = warp_sum_f(x);
    if (lane == 0) s_w4[warp] = x;
    __syncthreads();
    const float sum = s_w4[0] + s_w4[1] + s_w4[2] + s_w4[3];
    __syncthreads();
    return sum;
}

__device__ __forceinline__ void gdp_step_128x8(
    float (&s)[k_gdp_dv_tile], const __nv_bfloat16* __restrict__ qkv_row,
    const __nv_bfloat16* __restrict__ a_row, const __nv_bfloat16* __restrict__ b_row, int hi,
    int heads, int v0, float neg_exp_a_val, float dt_bias_val, float decay_min,
    __nv_bfloat16* __restrict__ out_row, float (&s_wred8)[k_gdp_dv_tile][k_gdp_dec_nw],
    float (&s_v8)[k_gdp_dv_tile], float (&s_w4)[k_gdp_dec_nw], int dk, int warp, int lane) {
    const float a_raw = __bfloat162float(__ldg(a_row + hi));
    const float decay = expf(gdp_compute_decay(a_raw, neg_exp_a_val, dt_bias_val, decay_min));
#pragma unroll
    for (int r = 0; r < k_gdp_dv_tile; ++r) {
        s[r] *= decay;
    }

    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
    const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;

#pragma unroll
    for (int j = 0; j < k_gdp_r; ++j) {
        const __nv_bfloat16* const k_ptr =
            qkv_row + k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk;
        const float k_raw = __bfloat162float(__ldg(k_ptr + dk));
        const float k_norm_sq = reduce_128_smem(k_raw * k_raw, s_w4, warp, lane);
        const float k_hat = k_raw * rsqrtf(k_norm_sq + k_gdp_l2_eps);

        const float beta = gdp_sigmoid(__bfloat162float(__ldg(b_row + j * heads + hi)));

        if (dk < k_gdp_dv_tile) {
            const __nv_bfloat16* const v_ptr =
                qkv_row + v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv;
            s_v8[dk] = __bfloat162float(__ldg(v_ptr + v0 + dk));
        }

#pragma unroll
        for (int r = 0; r < k_gdp_dv_tile; ++r) {
            const float pr = warp_sum_f(s[r] * k_hat);
            if (lane == 0) s_wred8[r][warp] = pr;
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < k_gdp_dv_tile; ++r) {
            const float p =
                s_wred8[r][0] + s_wred8[r][1] + s_wred8[r][2] + s_wred8[r][3];
            const float delta = beta * (s_v8[r] - p);
            s[r] = fmaf(delta, k_hat, s[r]);
        }
        __syncthreads();
    }

    if (out_row != nullptr) {
        const __nv_bfloat16* const q_ptr = qkv_row + static_cast<std::size_t>(hi) * k_gdp_dk;
        const float q_raw = __bfloat162float(__ldg(q_ptr + dk));
        const float q_norm_sq = reduce_128_smem(q_raw * q_raw, s_w4, warp, lane);
        const float q_hat = q_raw * rsqrtf(q_norm_sq + k_gdp_l2_eps) * k_gdp_q_scale;

#pragma unroll
        for (int r = 0; r < k_gdp_dv_tile; ++r) {
            const float orow = warp_sum_f(s[r] * q_hat);
            if (lane == 0) s_wred8[r][warp] = orow;
        }
        __syncthreads();

        if (dk < k_gdp_dv_tile) {
            const float o =
                s_wred8[dk][0] + s_wred8[dk][1] + s_wred8[dk][2] + s_wred8[dk][3];
            out_row[hi * k_gdp_dv + v0 + dk] = __float2bfloat16(o);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(k_gdp_dec_nt, 4)
gdp_decode_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ a,
                  const __nv_bfloat16* __restrict__ b, const float* __restrict__ neg_exp_a,
                  const float* __restrict__ dt_bias, float* __restrict__ rec_state,
                  __nv_bfloat16* __restrict__ out, int tokens, int heads, int channels,
                  float decay_min, bool update_state, const uint8_t* __restrict__ tree_parent) {
    __shared__ float s_wred8[k_gdp_dv_tile][k_gdp_dec_nw];
    __shared__ float s_v8[k_gdp_dv_tile];
    __shared__ float s_w4[k_gdp_dec_nw];
    __shared__ int s_chain[16];
    __shared__ int s_depth;

    const int hi = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int v0 = tile * k_gdp_dv_tile;
    const int dk = static_cast<int>(threadIdx.x);
    const int warp = dk >> 5;
    const int lane = dk & 31;

    const float neg_exp_a_val = __ldg(neg_exp_a + hi);
    const float dt_bias_val = __ldg(dt_bias + hi);
    const int a_stride = heads;
    const int b_stride = k_gdp_r * heads;
    const int out_stride = heads * k_gdp_dv;

    float* const st_head =
        rec_state + (static_cast<std::size_t>(hi) * k_gdp_dv + static_cast<std::size_t>(v0)) *
                        k_gdp_dk;

    auto load_state = [&](float (&dst)[k_gdp_dv_tile]) {
#pragma unroll
        for (int r = 0; r < k_gdp_dv_tile; ++r) {
            dst[r] = st_head[static_cast<std::size_t>(r) * k_gdp_dk + dk];
        }
    };

    float s[k_gdp_dv_tile];
    load_state(s);

    if (tree_parent == nullptr) {
        for (int t = 0; t < tokens; ++t) {
            gdp_step_128x8(s, qkv + static_cast<std::size_t>(t) * channels,
                           a + static_cast<std::size_t>(t) * a_stride,
                           b + static_cast<std::size_t>(t) * b_stride, hi, heads, v0,
                           neg_exp_a_val, dt_bias_val, decay_min,
                           out != nullptr ? (out + static_cast<std::size_t>(t) * out_stride)
                                          : nullptr,
                           s_wred8, s_v8, s_w4, dk, warp, lane);
        }
        if (update_state) {
#pragma unroll
            for (int r = 0; r < k_gdp_dv_tile; ++r) {
                st_head[static_cast<std::size_t>(r) * k_gdp_dk + dk] = s[r];
            }
        }
        return;
    }

    for (int t = 0; t < tokens; ++t) {
        const uint8_t par = tree_parent[t];
        if (t > 0 && static_cast<int>(par) != t - 1) {
            load_state(s);
            if (dk == 0) {
                int depth = 0;
                int cur = static_cast<int>(par);
                while (cur >= 0 && cur < t && depth < 16) {
                    s_chain[depth++] = cur;
                    const uint8_t p = tree_parent[cur];
                    if (static_cast<int>(p) >= cur) break;
                    cur = static_cast<int>(p);
                }
                s_depth = depth;
            }
            __syncthreads();
            const int depth = s_depth;
            for (int k = depth - 1; k >= 0; --k) {
                const int anc = s_chain[k];
                gdp_step_128x8(s, qkv + static_cast<std::size_t>(anc) * channels,
                               a + static_cast<std::size_t>(anc) * a_stride,
                               b + static_cast<std::size_t>(anc) * b_stride, hi, heads, v0,
                               neg_exp_a_val, dt_bias_val, decay_min, nullptr, s_wred8, s_v8, s_w4,
                               dk, warp, lane);
            }
        }
        gdp_step_128x8(s, qkv + static_cast<std::size_t>(t) * channels,
                       a + static_cast<std::size_t>(t) * a_stride,
                       b + static_cast<std::size_t>(t) * b_stride, hi, heads, v0, neg_exp_a_val,
                       dt_bias_val, decay_min,
                       out != nullptr ? (out + static_cast<std::size_t>(t) * out_stride) : nullptr,
                       s_wred8, s_v8, s_w4, dk, warp, lane);
    }
}

__global__ void __launch_bounds__(k_gdp_dec_nt, 4)
gdp_decode_slots_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ a,
                        const __nv_bfloat16* __restrict__ b, const float* __restrict__ neg_exp_a,
                        const float* __restrict__ dt_bias, float* __restrict__ rec_state_base,
                        int64_t rec_slot_stride_elems,
                        const kernels::SlotInput* __restrict__ slots_dev,
                        __nv_bfloat16* __restrict__ out, int heads, int channels, float decay_min,
                        bool update_state) {
    __shared__ float s_wred8[k_gdp_dv_tile][k_gdp_dec_nw];
    __shared__ float s_v8[k_gdp_dv_tile];
    __shared__ float s_w4[k_gdp_dec_nw];

    const int hi = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int b_slot = static_cast<int>(blockIdx.z);
    const kernels::SlotInput slot = slots_dev[b_slot];
    if (slot.slot_id < 0) return;

    const int v0 = tile * k_gdp_dv_tile;
    const int dk = static_cast<int>(threadIdx.x);
    const int warp = dk >> 5;
    const int lane = dk & 31;

    const float neg_exp_a_val = __ldg(neg_exp_a + hi);
    const float dt_bias_val = __ldg(dt_bias + hi);
    const int a_stride = heads;
    const int b_stride = k_gdp_r * heads;
    const int out_stride = heads * k_gdp_dv;

    float* const st_head =
        rec_state_base + static_cast<int64_t>(slot.slot_id) * rec_slot_stride_elems +
        (static_cast<int64_t>(hi) * k_gdp_dv + static_cast<int64_t>(v0)) * k_gdp_dk;

    float s[k_gdp_dv_tile];
#pragma unroll
    for (int r = 0; r < k_gdp_dv_tile; ++r) {
        s[r] = st_head[static_cast<std::size_t>(r) * k_gdp_dk + dk];
    }

    const int n_tok = 1 + slot.draft_tokens;
    for (int dt = 0; dt < n_tok; ++dt) {
        const int row = slot.offset_rows + dt;
        gdp_step_128x8(s, qkv + static_cast<std::size_t>(row) * channels,
                       a + static_cast<std::size_t>(row) * a_stride,
                       b + static_cast<std::size_t>(row) * b_stride, hi, heads, v0, neg_exp_a_val,
                       dt_bias_val, decay_min,
                       out != nullptr ? (out + static_cast<std::size_t>(row) * out_stride)
                                      : nullptr,
                       s_wred8, s_v8, s_w4, dk, warp, lane);
    }

    if (update_state) {
#pragma unroll
        for (int r = 0; r < k_gdp_dv_tile; ++r) {
            st_head[static_cast<std::size_t>(r) * k_gdp_dk + dk] = s[r];
        }
    }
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

__device__ __forceinline__ void gdp_commit_step_reconstruct(
    float (&s)[k_gdp_dv_tile], float (&kh)[k_gdp_r][3],
    float (&s_vh)[k_gdp_r][k_gdp_dv_tile][3], const __nv_bfloat16* __restrict__ conv_in_row,
    const float* __restrict__ conv_w, const __nv_bfloat16* __restrict__ a_row,
    const __nv_bfloat16* __restrict__ b_row, int hi, int heads, int v0, float neg_exp_a_val,
    float dt_bias_val, float decay_min, float (&s_wred8)[k_gdp_dv_tile][k_gdp_dec_nw],
    float (&s_v8)[k_gdp_dv_tile], float (&s_w4)[k_gdp_dec_nw], int dk, int warp, int lane,
    bool do_conv) {
    const float a_raw = __bfloat162float(__ldg(a_row + hi));
    const float decay = expf(gdp_compute_decay(a_raw, neg_exp_a_val, dt_bias_val, decay_min));
#pragma unroll
    for (int r = 0; r < k_gdp_dv_tile; ++r) {
        s[r] *= decay;
    }

    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
    const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;

#pragma unroll
    for (int j = 0; j < k_gdp_r; ++j) {
        const std::size_t k_ch =
            k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk + dk;
        const float x_k = __bfloat162float(__ldg(conv_in_row + k_ch));
        float k_raw = x_k;
        if (do_conv) {
            const float4 kw = __ldg(reinterpret_cast<const float4*>(conv_w + k_ch * 4u));
            const float acc =
                fmaf(kw.w, x_k, fmaf(kw.z, kh[j][2], fmaf(kw.y, kh[j][1], kw.x * kh[j][0])));
            k_raw = gdp_silu_bf16(acc);
            kh[j][0] = kh[j][1];
            kh[j][1] = kh[j][2];
            kh[j][2] = x_k;
        }

        const float k_norm_sq = reduce_128_smem(k_raw * k_raw, s_w4, warp, lane);
        const float k_hat = k_raw * rsqrtf(k_norm_sq + k_gdp_l2_eps);
        const float beta = gdp_sigmoid(__bfloat162float(__ldg(b_row + j * heads + hi)));

        if (dk < k_gdp_dv_tile) {
            const std::size_t v_ch =
                v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv + v0 + dk;
            const float x_v = __bfloat162float(__ldg(conv_in_row + v_ch));
            float v_val = x_v;
            if (do_conv) {
                const float4 vw = __ldg(reinterpret_cast<const float4*>(conv_w + v_ch * 4u));
                const float acc = fmaf(
                    vw.w, x_v,
                    fmaf(vw.z, s_vh[j][dk][2],
                         fmaf(vw.y, s_vh[j][dk][1], vw.x * s_vh[j][dk][0])));
                v_val = gdp_silu_bf16(acc);
                s_vh[j][dk][0] = s_vh[j][dk][1];
                s_vh[j][dk][1] = s_vh[j][dk][2];
                s_vh[j][dk][2] = x_v;
            }
            s_v8[dk] = v_val;
        }

#pragma unroll
        for (int r = 0; r < k_gdp_dv_tile; ++r) {
            const float pr = warp_sum_f(s[r] * k_hat);
            if (lane == 0) s_wred8[r][warp] = pr;
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < k_gdp_dv_tile; ++r) {
            const float p =
                s_wred8[r][0] + s_wred8[r][1] + s_wred8[r][2] + s_wred8[r][3];
            const float delta = beta * (s_v8[r] - p);
            s[r] = fmaf(delta, k_hat, s[r]);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(k_gdp_dec_nt, 4)
gdp_commit_rec_kernel(const GdpCommitLayerDesc* __restrict__ descs, int num_layers,
                      const kernels::TreeCommit* __restrict__ commit_dev, int heads, int channels,
                      float decay_min) {
    __shared__ float s_wred8[k_gdp_dv_tile][k_gdp_dec_nw];
    __shared__ float s_v8[k_gdp_dv_tile];
    __shared__ float s_w4[k_gdp_dec_nw];
    __shared__ float s_vh[k_gdp_r][k_gdp_dv_tile][3];

    const int layer = static_cast<int>(blockIdx.z);
    if (layer >= num_layers) return;
    const int acc = commit_dev->count;
    if (acc <= 0) return;

    const GdpCommitLayerDesc d = descs[layer];
    const int hi = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int v0 = tile * k_gdp_dv_tile;
    const int dk = static_cast<int>(threadIdx.x);
    const int warp = dk >> 5;
    const int lane = dk & 31;

    const float neg_exp_a_val = __ldg(d.neg_exp_a + hi);
    const float dt_bias_val = __ldg(d.dt_bias + hi);
    float* const st_head =
        d.rec_state +
        (static_cast<std::size_t>(hi) * k_gdp_dv + static_cast<std::size_t>(v0)) * k_gdp_dk;

    float s[k_gdp_dv_tile];
#pragma unroll
    for (int r = 0; r < k_gdp_dv_tile; ++r) {
        s[r] = st_head[static_cast<std::size_t>(r) * k_gdp_dk + dk];
    }

    const bool do_conv = (d.conv_state != nullptr && d.conv_w != nullptr);
    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
    const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;
    float kh[k_gdp_r][3];
    if (do_conv) {
#pragma unroll
        for (int j = 0; j < k_gdp_r; ++j) {
            const std::size_t k_ch =
                k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk + dk;
            kh[j][0] = d.conv_state[k_ch];
            kh[j][1] = d.conv_state[static_cast<std::size_t>(channels) + k_ch];
            kh[j][2] = d.conv_state[2u * static_cast<std::size_t>(channels) + k_ch];
            if (dk < k_gdp_dv_tile) {
                const std::size_t v_ch =
                    v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv + v0 + dk;
                s_vh[j][dk][0] = d.conv_state[v_ch];
                s_vh[j][dk][1] = d.conv_state[static_cast<std::size_t>(channels) + v_ch];
                s_vh[j][dk][2] = d.conv_state[2u * static_cast<std::size_t>(channels) + v_ch];
            }
        }
    }

    const auto* const conv_in = static_cast<const __nv_bfloat16*>(d.conv_in_stash);
    const auto* const a = static_cast<const __nv_bfloat16*>(d.a_stash);
    const auto* const b = static_cast<const __nv_bfloat16*>(d.b_stash);
    for (int step = 0; step < acc; ++step) {
        const int row = static_cast<int>(commit_dev->path[step]);
        gdp_commit_step_reconstruct(s, kh, s_vh, conv_in + static_cast<std::size_t>(row) * channels,
                                    d.conv_w, a + static_cast<std::size_t>(row) * d.a_stride,
                                    b + static_cast<std::size_t>(row) * d.b_stride, hi, heads, v0,
                                    neg_exp_a_val, dt_bias_val, decay_min, s_wred8, s_v8, s_w4, dk,
                                    warp, lane, do_conv);
    }

#pragma unroll
    for (int r = 0; r < k_gdp_dv_tile; ++r) {
        st_head[static_cast<std::size_t>(r) * k_gdp_dk + dk] = s[r];
    }
}

__global__ void __launch_bounds__(256, 2)
gdp_commit_conv_slots_inplace_kernel(const GdpCommitLayerDesc* __restrict__ descs, int num_layers,
                                     const kernels::SlotInput* __restrict__ slots_dev,
                                     const int32_t* __restrict__ slot_accepted_dev,
                                     const kernels::SlotTreeCommit* __restrict__ slot_commits_dev,
                                     int bucket_slots, int channels, int conv_k) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    const int b_slot = static_cast<int>(blockIdx.z);
    if (layer >= num_layers || b_slot >= bucket_slots || c >= channels) return;
    const kernels::SlotInput slot = slots_dev[b_slot];
    if (slot.slot_id < 0) return;
    const int acc = slot_accepted_dev != nullptr ? slot_accepted_dev[b_slot] : 1;
    if (acc <= 0) return;

    const GdpCommitLayerDesc d = descs[layer];
    if (d.conv_state == nullptr || d.conv_in_stash == nullptr) return;
    (void)conv_k;
    const auto* const stash = static_cast<const __nv_bfloat16*>(d.conv_in_stash);
    float* const st =
        d.conv_state + static_cast<int64_t>(slot.slot_id) * d.conv_slot_stride_elems;
    float r0 = st[c];
    float r1 = st[static_cast<std::size_t>(channels) + c];
    float r2 = st[2u * static_cast<std::size_t>(channels) + c];
    for (int step = 0; step < acc; ++step) {
        const int off =
            slot_commits_dev != nullptr ? static_cast<int>(slot_commits_dev[b_slot].path[step])
                                        : step;
        const int row = slot.offset_rows + off;
        const float v = __bfloat162float(stash[static_cast<std::size_t>(row) * channels + c]);
        r0 = r1;
        r1 = r2;
        r2 = v;
    }
    st[c] = r0;
    st[static_cast<std::size_t>(channels) + c] = r1;
    st[2u * static_cast<std::size_t>(channels) + c] = r2;
}

__global__ void __launch_bounds__(k_gdp_dec_nt, 4)
gdp_commit_rec_slots_kernel(const GdpCommitLayerDesc* __restrict__ descs, int num_layers,
                            const kernels::SlotInput* __restrict__ slots_dev,
                            const int32_t* __restrict__ slot_accepted_dev,
                            const kernels::SlotTreeCommit* __restrict__ slot_commits_dev,
                            int bucket_slots, int heads, int channels, float decay_min) {
    __shared__ float s_wred8[k_gdp_dv_tile][k_gdp_dec_nw];
    __shared__ float s_v8[k_gdp_dv_tile];
    __shared__ float s_w4[k_gdp_dec_nw];
    __shared__ float s_vh[k_gdp_r][k_gdp_dv_tile][3];

    const int hi = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int lb = static_cast<int>(blockIdx.z);
    const int layer = lb / bucket_slots;
    const int b_slot = lb % bucket_slots;
    if (layer >= num_layers) return;
    const kernels::SlotInput slot = slots_dev[b_slot];
    if (slot.slot_id < 0) return;
    const int acc = slot_accepted_dev != nullptr ? slot_accepted_dev[b_slot] : 1;
    if (acc <= 0) return;

    const GdpCommitLayerDesc d = descs[layer];
    const int v0 = tile * k_gdp_dv_tile;
    const int dk = static_cast<int>(threadIdx.x);
    const int warp = dk >> 5;
    const int lane = dk & 31;

    const float neg_exp_a_val = __ldg(d.neg_exp_a + hi);
    const float dt_bias_val = __ldg(d.dt_bias + hi);
    float* const st_head =
        d.rec_state + static_cast<int64_t>(slot.slot_id) * d.rec_slot_stride_elems +
        (static_cast<int64_t>(hi) * k_gdp_dv + static_cast<int64_t>(v0)) * k_gdp_dk;

    float s[k_gdp_dv_tile];
#pragma unroll
    for (int r = 0; r < k_gdp_dv_tile; ++r) {
        s[r] = st_head[static_cast<std::size_t>(r) * k_gdp_dk + dk];
    }

    const bool do_conv = (d.conv_state != nullptr && d.conv_w != nullptr);
    const float* const conv_st =
        do_conv ? (d.conv_state + static_cast<int64_t>(slot.slot_id) * d.conv_slot_stride_elems)
                : nullptr;
    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
    const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;
    float kh[k_gdp_r][3];
    if (do_conv) {
#pragma unroll
        for (int j = 0; j < k_gdp_r; ++j) {
            const std::size_t k_ch =
                k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk + dk;
            kh[j][0] = conv_st[k_ch];
            kh[j][1] = conv_st[static_cast<std::size_t>(channels) + k_ch];
            kh[j][2] = conv_st[2u * static_cast<std::size_t>(channels) + k_ch];
            if (dk < k_gdp_dv_tile) {
                const std::size_t v_ch =
                    v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv + v0 + dk;
                s_vh[j][dk][0] = conv_st[v_ch];
                s_vh[j][dk][1] = conv_st[static_cast<std::size_t>(channels) + v_ch];
                s_vh[j][dk][2] = conv_st[2u * static_cast<std::size_t>(channels) + v_ch];
            }
        }
    }

    const auto* const conv_in = static_cast<const __nv_bfloat16*>(d.conv_in_stash);
    const auto* const a = static_cast<const __nv_bfloat16*>(d.a_stash);
    const auto* const b = static_cast<const __nv_bfloat16*>(d.b_stash);
    for (int step = 0; step < acc; ++step) {
        const int off =
            slot_commits_dev != nullptr ? static_cast<int>(slot_commits_dev[b_slot].path[step])
                                        : step;
        const int row = slot.offset_rows + off;
        gdp_commit_step_reconstruct(s, kh, s_vh, conv_in + static_cast<std::size_t>(row) * channels,
                                    d.conv_w, a + static_cast<std::size_t>(row) * d.a_stride,
                                    b + static_cast<std::size_t>(row) * d.b_stride, hi, heads, v0,
                                    neg_exp_a_val, dt_bias_val, decay_min, s_wred8, s_v8, s_w4, dk,
                                    warp, lane, do_conv);
    }

#pragma unroll
    for (int r = 0; r < k_gdp_dv_tile; ++r) {
        st_head[static_cast<std::size_t>(r) * k_gdp_dk + dk] = s[r];
    }
}

__global__ void __launch_bounds__(k_wy_nt, 2)
gdp_prefill_wy_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ a,
                      const __nv_bfloat16* __restrict__ b, const float* __restrict__ neg_exp_a,
                      const float* __restrict__ dt_bias, float* __restrict__ rec_state,
                      __nv_bfloat16* __restrict__ out, int tokens, int heads, int channels,
                      float decay_min) {
    __shared__ float s_K[k_wy_steps][k_gdp_dk];
    __shared__ float s_U[k_wy_steps][k_gdp_dv];
    __shared__ float s_Q[k_wy_chunk][k_gdp_dk];
    __shared__ float s_A[k_wy_steps][k_wy_steps];
    __shared__ float s_QK[k_wy_chunk][k_wy_steps];
    __shared__ float s_G[k_wy_steps];
    __shared__ float s_beta[k_wy_steps];

    const int hi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float neg_exp_a_val = __ldg(neg_exp_a + hi);
    const float dt_bias_val = __ldg(dt_bias + hi);
    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_gdp_dk;
    const std::size_t v_off_base = static_cast<std::size_t>(1 + k_gdp_r) * heads * k_gdp_dk;
    const int a_stride = heads;
    const int b_stride = k_gdp_r * heads;
    const int out_stride = heads * k_gdp_dv;

    float* const st_head = rec_state + static_cast<std::size_t>(hi) * k_gdp_dv * k_gdp_dk;
    float4 st[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v = warp * 8 + r;
        st[r] = *reinterpret_cast<const float4*>(st_head + static_cast<std::size_t>(v) * k_gdp_dk +
                                                 4 * lane);
    }

    for (int t0 = 0; t0 < tokens; t0 += k_wy_chunk) {
        const int C = (tokens - t0 < k_wy_chunk) ? (tokens - t0) : k_wy_chunk;
        const int L = C * k_gdp_r;

        if (tid == 0) {
            float g_acc = 0.0f;
            for (int ct = 0; ct < C; ++ct) {
                const int tok = t0 + ct;
                const float a_raw =
                    __bfloat162float(__ldg(a + static_cast<std::size_t>(tok) * a_stride + hi));
                g_acc += gdp_compute_decay(a_raw, neg_exp_a_val, dt_bias_val, decay_min);
                for (int j = 0; j < k_gdp_r; ++j) {
                    const int u = ct * k_gdp_r + j;
                    s_G[u] = g_acc;
                    const float b_raw = __bfloat162float(
                        __ldg(b + static_cast<std::size_t>(tok) * b_stride + j * heads + hi));
                    s_beta[u] = gdp_sigmoid(b_raw);
                }
            }
        }

        for (int u = warp; u < L; u += k_wy_nw) {
            const int ct = u / k_gdp_r;
            const int j = u - ct * k_gdp_r;
            const __nv_bfloat16* const row =
                qkv + static_cast<std::size_t>(t0 + ct) * channels;
            const __nv_bfloat16* const k_ptr =
                row + k_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dk;
            float kv[4];
            float nsq = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                kv[e] = __bfloat162float(__ldg(k_ptr + 4 * lane + e));
                nsq = fmaf(kv[e], kv[e], nsq);
            }
            const float inv = rsqrtf(warp_sum_f(nsq) + k_gdp_l2_eps);
            *reinterpret_cast<float4*>(&s_K[u][4 * lane]) =
                make_float4(kv[0] * inv, kv[1] * inv, kv[2] * inv, kv[3] * inv);

            const __nv_bfloat16* const v_ptr =
                row + v_off_base + static_cast<std::size_t>(j * heads + hi) * k_gdp_dv;
            s_U[u][2 * lane] = __bfloat162float(__ldg(v_ptr + 2 * lane));
            s_U[u][2 * lane + 1] = __bfloat162float(__ldg(v_ptr + 2 * lane + 1));
        }

        if (warp < C) {
            const __nv_bfloat16* const q_ptr =
                qkv + static_cast<std::size_t>(t0 + warp) * channels +
                static_cast<std::size_t>(hi) * k_gdp_dk;
            float qv[4];
            float nsq = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                qv[e] = __bfloat162float(__ldg(q_ptr + 4 * lane + e));
                nsq = fmaf(qv[e], qv[e], nsq);
            }
            const float inv = rsqrtf(warp_sum_f(nsq) + k_gdp_l2_eps) * k_gdp_q_scale;
            *reinterpret_cast<float4*>(&s_Q[warp][4 * lane]) =
                make_float4(qv[0] * inv, qv[1] * inv, qv[2] * inv, qv[3] * inv);
        }
        __syncthreads();

        for (int idx = warp; idx < L * L; idx += k_wy_nw) {
            const int i = idx / L;
            const int j = idx - i * L;
            if (j < i) {
                const float4 ki = *reinterpret_cast<const float4*>(&s_K[i][4 * lane]);
                const float4 kj = *reinterpret_cast<const float4*>(&s_K[j][4 * lane]);
                const float d = warp_sum_f(
                    fmaf(ki.x, kj.x, fmaf(ki.y, kj.y, fmaf(ki.z, kj.z, ki.w * kj.w))));
                if (lane == 0) {
                    s_A[i][j] = s_beta[i] * expf(s_G[i] - s_G[j]) * d;
                }
            }
        }

        for (int idx = warp; idx < C * L; idx += k_wy_nw) {
            const int ct = idx / L;
            const int j = idx - ct * L;
            const int i_read = ct * k_gdp_r + (k_gdp_r - 1);
            if (j <= i_read) {
                const float4 qt = *reinterpret_cast<const float4*>(&s_Q[ct][4 * lane]);
                const float4 kj = *reinterpret_cast<const float4*>(&s_K[j][4 * lane]);
                const float d = warp_sum_f(
                    fmaf(qt.x, kj.x, fmaf(qt.y, kj.y, fmaf(qt.z, kj.z, qt.w * kj.w))));
                if (lane == 0) {
                    s_QK[ct][j] = expf(s_G[i_read] - s_G[j]) * d;
                }
            }
        }

        for (int u = 0; u < L; ++u) {
            const float4 ku = *reinterpret_cast<const float4*>(&s_K[u][4 * lane]);
            const float eg = expf(s_G[u]);
            const float bu = s_beta[u];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float d = warp_sum_f(fmaf(st[r].x, ku.x,
                                                fmaf(st[r].y, ku.y,
                                                     fmaf(st[r].z, ku.z, st[r].w * ku.w))));
                if (lane == 0) {
                    const int v = warp * 8 + r;
                    s_U[u][v] = bu * (s_U[u][v] - eg * d);
                }
            }
        }
        __syncthreads();

        if (tid < k_gdp_dv) {
            const int v = tid;
            for (int i = 1; i < L; ++i) {
                float acc = s_U[i][v];
                for (int j = 0; j < i; ++j) {
                    acc = fmaf(-s_A[i][j], s_U[j][v], acc);
                }
                s_U[i][v] = acc;
            }
        }
        __syncthreads();

        for (int ct = 0; ct < C; ++ct) {
            const int i_read = ct * k_gdp_r + (k_gdp_r - 1);
            const float4 qt = *reinterpret_cast<const float4*>(&s_Q[ct][4 * lane]);
            const float eg = expf(s_G[i_read]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float d0 = warp_sum_f(fmaf(st[r].x, qt.x,
                                                 fmaf(st[r].y, qt.y,
                                                      fmaf(st[r].z, qt.z, st[r].w * qt.w))));
                if (lane == 0) {
                    const int v = warp * 8 + r;
                    float o = eg * d0;
                    for (int j = 0; j <= i_read; ++j) {
                        o = fmaf(s_QK[ct][j], s_U[j][v], o);
                    }
                    out[static_cast<std::size_t>(t0 + ct) * out_stride + hi * k_gdp_dv + v] =
                        __float2bfloat16(o);
                }
            }
        }

        const float g_end = s_G[L - 1];
        const float dec_end = expf(g_end);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            st[r].x *= dec_end;
            st[r].y *= dec_end;
            st[r].z *= dec_end;
            st[r].w *= dec_end;
        }
        for (int j = 0; j < L; ++j) {
            const float4 kj = *reinterpret_cast<const float4*>(&s_K[j][4 * lane]);
            const float w_dec = expf(g_end - s_G[j]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float u_val = w_dec * s_U[j][warp * 8 + r];
                st[r].x = fmaf(u_val, kj.x, st[r].x);
                st[r].y = fmaf(u_val, kj.y, st[r].y);
                st[r].z = fmaf(u_val, kj.z, st[r].z);
                st[r].w = fmaf(u_val, kj.w, st[r].w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v = warp * 8 + r;
        *reinterpret_cast<float4*>(st_head + static_cast<std::size_t>(v) * k_gdp_dk + 4 * lane) =
            st[r];
    }
}

__global__ void __launch_bounds__(128, 4)
gdp_mamba2_norm_gate_kernel(const __nv_bfloat16* __restrict__ o,
                            const __nv_bfloat16* __restrict__ z,
                            const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
                            int heads, int v_dim, float eps) {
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
    const float o0 = __bfloat162float(__ldg(o + base + i0));
    const float o1 = __bfloat162float(__ldg(o + base + i1));
    const float z0 = __bfloat162float(__ldg(z + base + i0));
    const float z1 = __bfloat162float(__ldg(z + base + i1));
    const float u0 = o0 * (z0 / (1.0f + expf(-z0)));
    const float u1 = o1 * (z1 / (1.0f + expf(-z1)));

    const float ss = warp_sum_f(fmaf(u0, u0, u1 * u1));
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(k_gdp_dv)) + eps);
    const float w0 = __ldg(norm_w + w_base + i0);
    const float w1 = __ldg(norm_w + w_base + i1);

    out[base + i0] = __float2bfloat16(u0 * inv * w0);
    out[base + i1] = __float2bfloat16(u1 * inv * w1);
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
    dst[idx] = __ldg(src + static_cast<std::size_t>(r) * src_stride_cols + col_offset + c);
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
    dst[idx] = __ldg(src + static_cast<std::size_t>(r) * row_elems + src_col);
}

}  // namespace

void gdp_decode(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                const float* neg_exp_a, const float* dt_bias, float* rec_state_f32, void* out_bf16,
                int tokens, const GdpShape& shape, bool update_state,
                const uint8_t* tree_parent_dev, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(shape.heads > 0 && shape.qk_dim == k_gdp_dk && shape.v_dim == k_gdp_dv &&
                     shape.num_updates == k_gdp_r,
                 "gdp_decode: unsupported GDP shape");
    SEPPIA_CHECK(qkv_bf16 && a_bf16 && b_bf16 && neg_exp_a && dt_bias && rec_state_f32,
                 "gdp_decode: null pointer");
    const dim3 grid(static_cast<unsigned>(shape.heads), static_cast<unsigned>(k_gdp_v_tiles));
    gdp_decode_kernel<<<grid, k_gdp_dec_nt, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16), neg_exp_a, dt_bias, rec_state_f32,
        static_cast<__nv_bfloat16*>(out_bf16), tokens, shape.heads, shape.channels(),
        shape.decay_min, update_state, tree_parent_dev);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_decode_slots(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                      const float* neg_exp_a, const float* dt_bias, float* rec_state_base,
                      int64_t rec_slot_stride_elems, const kernels::SlotInput* slots_dev,
                      int bucket_slots, void* out_bf16, const GdpShape& shape, bool update_state,
                      Stream stream) {
    if (bucket_slots <= 0) return;
    SEPPIA_CHECK(shape.heads > 0 && shape.qk_dim == k_gdp_dk && shape.v_dim == k_gdp_dv &&
                     shape.num_updates == k_gdp_r,
                 "gdp_decode_slots: unsupported GDP shape");
    SEPPIA_CHECK(qkv_bf16 && a_bf16 && b_bf16 && neg_exp_a && dt_bias && rec_state_base &&
                     slots_dev,
                 "gdp_decode_slots: null pointer");
    const dim3 grid(static_cast<unsigned>(shape.heads), static_cast<unsigned>(k_gdp_v_tiles),
                    static_cast<unsigned>(bucket_slots));
    gdp_decode_slots_kernel<<<grid, k_gdp_dec_nt, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16), neg_exp_a, dt_bias, rec_state_base,
        rec_slot_stride_elems, slots_dev, static_cast<__nv_bfloat16*>(out_bf16), shape.heads,
        shape.channels(), shape.decay_min, update_state);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_commit_all_layers(const GdpCommitLayerDesc* descs_dev, int num_layers,
                           const kernels::TreeCommit* commit_dev, const GdpShape& shape,
                           Stream stream) {
    if (num_layers <= 0) return;
    SEPPIA_CHECK(descs_dev != nullptr && commit_dev != nullptr,
                 "gdp_commit_all_layers: null pointer");
    auto s = static_cast<cudaStream_t>(stream);
    const int channels = shape.channels();

    const dim3 rgrid(static_cast<unsigned>(shape.heads), static_cast<unsigned>(k_gdp_v_tiles),
                     static_cast<unsigned>(num_layers));
    gdp_commit_rec_kernel<<<rgrid, k_gdp_dec_nt, 0, s>>>(descs_dev, num_layers, commit_dev,
                                                         shape.heads, channels, shape.decay_min);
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

    const dim3 rgrid(static_cast<unsigned>(shape.heads), static_cast<unsigned>(k_gdp_v_tiles),
                     static_cast<unsigned>(num_layers * bucket_slots));
    gdp_commit_rec_slots_kernel<<<rgrid, k_gdp_dec_nt, 0, s>>>(
        descs_dev, num_layers, slots_dev, slot_accepted_dev, slot_commits_dev, bucket_slots,
        shape.heads, channels, shape.decay_min);
    CUDA_CHECK(cudaGetLastError());

    const dim3 cgrid(static_cast<unsigned>((channels + 255) / 256),
                     static_cast<unsigned>(num_layers), static_cast<unsigned>(bucket_slots));
    gdp_commit_conv_slots_inplace_kernel<<<cgrid, 256, 0, s>>>(
        descs_dev, num_layers, slots_dev, slot_accepted_dev, slot_commits_dev, bucket_slots,
        channels, shape.conv_k);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_prefill_wy(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                    const float* neg_exp_a, const float* dt_bias, float* rec_state_f32,
                    void* out_bf16, int tokens, const GdpShape& shape, Stream stream) {
    if (tokens <= 0) return;
    if (tokens <= 32) {
        gdp_decode(qkv_bf16, a_bf16, b_bf16, neg_exp_a, dt_bias, rec_state_f32, out_bf16, tokens,
                   shape, true, nullptr, stream);
        return;
    }
    SEPPIA_CHECK(shape.heads > 0 && shape.qk_dim == k_gdp_dk && shape.v_dim == k_gdp_dv &&
                     shape.num_updates == k_gdp_r,
                 "gdp_prefill_wy: unsupported GDP shape");
    SEPPIA_CHECK(qkv_bf16 && a_bf16 && b_bf16 && neg_exp_a && dt_bias && rec_state_f32 && out_bf16,
                 "gdp_prefill_wy: null pointer");
    gdp_prefill_wy_kernel<<<static_cast<unsigned>(shape.heads), k_wy_nt, 0,
                            static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16), static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16), neg_exp_a, dt_bias, rec_state_f32,
        static_cast<__nv_bfloat16*>(out_bf16), tokens, shape.heads, shape.channels(),
        shape.decay_min);
    CUDA_CHECK(cudaGetLastError());
}

void gdp_mamba2_norm_gate(const void* o_bf16, const void* z_bf16, const float* norm_w,
                          void* out_bf16, int tokens, int heads, int v_dim, float eps,
                          Stream stream) {
    if (tokens <= 0 || heads <= 0) return;
    SEPPIA_CHECK(v_dim == k_gdp_dv, "gdp_mamba2_norm_gate: v_dim must be 64");
    SEPPIA_CHECK(o_bf16 && z_bf16 && norm_w && out_bf16, "gdp_mamba2_norm_gate: null pointer");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((heads + 3) / 4));
    gdp_mamba2_norm_gate_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(o_bf16), static_cast<const __nv_bfloat16*>(z_bf16),
        norm_w, static_cast<__nv_bfloat16*>(out_bf16), heads, v_dim, eps);
    CUDA_CHECK(cudaGetLastError());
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
