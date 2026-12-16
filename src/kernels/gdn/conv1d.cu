#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/pdl.cuh"

namespace seppia::kernels::gdn {
namespace {

constexpr int k_decode_threads = 64;
constexpr int k_prefill_threads = 256;
constexpr int k_prefill_tile_t = 32;
constexpr int k_decode_max_tokens = 16;

template <class WeightT, int k_conv>
__device__ __forceinline__ void load_weights(const WeightT* __restrict__ weight, int c,
                                             float (&w)[k_conv]) {
    if constexpr (k_conv == 4 && std::is_same_v<WeightT, float>) {
        const float4 v =
            ld_ro_weight_f32x4(reinterpret_cast<const float4*>(weight + static_cast<std::size_t>(c) * 4));
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    } else if constexpr (k_conv == 4 && std::is_same_v<WeightT, __nv_bfloat16>) {
        const uint2 u =
            ld_ro_weight_u32x2(reinterpret_cast<const uint2*>(weight + static_cast<std::size_t>(c) * 4));
        w[0] = bf16_lo_to_f32(u.x);
        w[1] = bf16_hi_to_f32(u.x);
        w[2] = bf16_lo_to_f32(u.y);
        w[3] = bf16_hi_to_f32(u.y);
    } else {
        const std::size_t base = static_cast<std::size_t>(c) * k_conv;
#pragma unroll
        for (int j = 0; j < k_conv; ++j) {
            w[j] = to_f32(weight[base + j]);
        }
    }
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_decode_threads)
conv1d_decode_m1_kernel(const __nv_bfloat16* __restrict__ x, const WeightT* __restrict__ weight,
                        const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                        int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_decode_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    pdl_wait();
    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        hist[j] = state_in[static_cast<std::size_t>(j) * channels + c];
    }

    const float xt = __bfloat162float(x[c]);
    float acc = w[0] * hist[0];
#pragma unroll
    for (int j = 1; j < k_conv - 1; ++j) {
        acc = fmaf(w[j], hist[j], acc);
    }
    acc = fmaf(w[k_conv - 1], xt, acc);
    out[c] = __float2bfloat16_rn(silu_f32(acc));
    pdl_trigger();

#pragma unroll
    for (int j = 0; j < k_conv - 2; ++j) {
        state_out[static_cast<std::size_t>(j) * channels + c] = hist[j + 1];
    }
    state_out[static_cast<std::size_t>(k_conv - 2) * channels + c] = xt;
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_decode_threads, 16)
conv1d_decode_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                     const WeightT* __restrict__ weight, const float* state_in, float* state_out,
                     __nv_bfloat16* __restrict__ out, float* __restrict__ state_snapshots,
                     int tokens, int channels, int eff_commit, int eff_snap) {
    const int c = static_cast<int>(blockIdx.x) * k_decode_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    pdl_wait();
    float hist[k_conv - 1];
    float commit_hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const float v = state_in ? state_in[static_cast<std::size_t>(j) * channels + c] : 0.0f;
        hist[j] = v;
        commit_hist[j] = v;
    }

    for (int t = 0; t < tokens; ++t) {
        const std::size_t x_idx = static_cast<std::size_t>(t) * x_row_stride + c;
        const std::size_t out_idx = static_cast<std::size_t>(t) * channels + c;
        const float xt = __bfloat162float(x[x_idx]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) {
            out[out_idx] = __float2bfloat16_rn(silu_f32(acc));
        }

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;

        if (state_snapshots && t < eff_snap) {
            const std::size_t snap_base =
                static_cast<std::size_t>(t) * (k_conv - 1) * channels + c;
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                state_snapshots[snap_base + static_cast<std::size_t>(j) * channels] = hist[j];
            }
        }
        if (t + 1 == eff_commit) {
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                commit_hist[j] = hist[j];
            }
        }
    }

    if (state_out) {
#pragma unroll
        for (int j = 0; j < k_conv - 1; ++j) {
            state_out[static_cast<std::size_t>(j) * channels + c] = commit_hist[j];
        }
    }
    pdl_trigger();
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_prefill_threads)
conv1d_prefill_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                      const WeightT* __restrict__ weight, const float* __restrict__ state_in,
                      __nv_bfloat16* __restrict__ out, int tokens, int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_prefill_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int t_base = static_cast<int>(blockIdx.y) * k_prefill_tile_t;
    const int t_end = t_base + k_prefill_tile_t < tokens ? t_base + k_prefill_tile_t : tokens;

    float w[k_conv];
    load_weights<WeightT, k_conv>(weight, c, w);

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = t_base - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            hist[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            hist[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }

    for (int t = t_base; t < t_end; ++t) {
        const std::size_t x_idx = static_cast<std::size_t>(t) * x_row_stride + c;
        const std::size_t out_idx = static_cast<std::size_t>(t) * channels + c;
        const float xt = __bfloat162float(x[x_idx]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        out[out_idx] = __float2bfloat16_rn(silu_f32(acc));

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_prefill_threads)
conv1d_state_epilogue_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                             const float* state_in, float* state_out, int channels,
                             int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_prefill_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float next_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = eff_commit - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            next_s[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            next_s[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }

#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        state_out[static_cast<std::size_t>(j) * channels + c] = next_s[j];
    }
}

template <class WeightT, int k_conv>
void launch_conv1d_k(const __nv_bfloat16* x, int x_row_stride, const WeightT* weight,
                     const float* state_in, float* state_out, __nv_bfloat16* out, int tokens,
                     int channels, cudaStream_t stream, float* state_snapshots, int eff_commit,
                     int eff_snap) {
    if (tokens == 1 && state_snapshots == nullptr && eff_commit == 1 && state_in != nullptr &&
        state_out != nullptr && out != nullptr) {
        const int grid_c = math::ceil_div(channels, k_decode_threads);
        CUDA_CHECK(pdl_launch(conv1d_decode_m1_kernel<WeightT, k_conv>, dim3(grid_c),
                              dim3(k_decode_threads), 0, stream, pdl_device_enabled(), x, weight,
                              state_in, state_out, out, channels));
        return;
    }

    if (tokens <= k_decode_max_tokens || state_snapshots != nullptr || out == nullptr) {
        const int grid_c = math::ceil_div(channels, k_decode_threads);
        CUDA_CHECK(pdl_launch(conv1d_decode_kernel<WeightT, k_conv>, dim3(grid_c),
                              dim3(k_decode_threads), 0, stream, pdl_device_enabled(), x,
                              x_row_stride, weight, state_in, state_out, out, state_snapshots,
                              tokens, channels, eff_commit, eff_snap));
        return;
    }

    const int grid_c = math::ceil_div(channels, k_prefill_threads);
    const dim3 grid(static_cast<unsigned>(grid_c),
                    static_cast<unsigned>(math::ceil_div(tokens, k_prefill_tile_t)));
    conv1d_prefill_kernel<WeightT, k_conv><<<grid, k_prefill_threads, 0, stream>>>(
        x, x_row_stride, weight, state_in, out, tokens, channels);
    CUDA_CHECK(cudaGetLastError());

    if (state_out) {
        conv1d_state_epilogue_kernel<k_conv><<<grid_c, k_prefill_threads, 0, stream>>>(
            x, x_row_stride, state_in, state_out, channels, eff_commit);
        CUDA_CHECK(cudaGetLastError());
    }
}

__device__ __forceinline__ float fetch_tree_conv_anc_smem(
    const float (&sm_x)[k_max_tree_nodes][k_decode_threads], int tx, int idx, float s0, float s1,
    float s2) {
    if (idx >= 0) return sm_x[idx][tx];
    return idx == -3 ? s0 : (idx == -2 ? s1 : s2);
}

__global__ void __launch_bounds__(k_decode_threads)
conv1d_deferred_tree_k4_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                               const float* __restrict__ weight, const float* __restrict__ state_in,
                               __nv_bfloat16* __restrict__ out,
                               __nv_bfloat16* __restrict__ conv_in_stash, int tokens, int channels,
                               const TreeSpec* __restrict__ tree_spec) {
    __shared__ float sm_x[k_max_tree_nodes][k_decode_threads];
    __shared__ int8_t sm_anc[k_max_tree_nodes][3];

    const int tx = static_cast<int>(threadIdx.x);
    pdl_wait();
    if (tx < tokens * 3) {
        sm_anc[tx / 3][tx % 3] = tree_spec->gdn_anc[tx / 3][tx % 3];
    }
    __syncthreads();

    const int c = static_cast<int>(blockIdx.x) * k_decode_threads + tx;
    if (c >= channels) return;

    float w[4];
    load_weights<float, 4>(weight, c, w);
    const std::size_t C = static_cast<std::size_t>(channels);
    const float s0 = state_in ? state_in[0 * C + c] : 0.0f;
    const float s1 = state_in ? state_in[1 * C + c] : 0.0f;
    const float s2 = state_in ? state_in[2 * C + c] : 0.0f;

    for (int t = 0; t < tokens; ++t) {
        const std::size_t x_idx = static_cast<std::size_t>(t) * x_row_stride + c;
        const std::size_t out_idx = static_cast<std::size_t>(t) * C + c;
        const __nv_bfloat16 x_raw = x[x_idx];
        if (conv_in_stash) conv_in_stash[out_idx] = x_raw;
        const float xt = __bfloat162float(x_raw);
        sm_x[t][tx] = xt;
        const float h0 = fetch_tree_conv_anc_smem(sm_x, tx, sm_anc[t][0], s0, s1, s2);
        const float h1 = fetch_tree_conv_anc_smem(sm_x, tx, sm_anc[t][1], s0, s1, s2);
        const float h2 = fetch_tree_conv_anc_smem(sm_x, tx, sm_anc[t][2], s0, s1, s2);
        const float acc = fmaf(w[3], xt, fmaf(w[2], h2, fmaf(w[1], h1, w[0] * h0)));
        if (out) out[out_idx] = __float2bfloat16_rn(silu_f32(acc));
    }
    pdl_trigger();
}

template <int k_conv>
__global__ void __launch_bounds__(k_decode_threads)
conv1d_deferred_decode_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                              const float* __restrict__ weight, const float* __restrict__ state_in,
                              __nv_bfloat16* __restrict__ out,
                              __nv_bfloat16* __restrict__ conv_in_stash, int tokens, int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_decode_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_weights<float, k_conv>(weight, c, w);

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        hist[j] = state_in ? state_in[static_cast<std::size_t>(j) * channels + c] : 0.0f;
    }

    pdl_wait();
    for (int t = 0; t < tokens; ++t) {
        const std::size_t x_idx = static_cast<std::size_t>(t) * x_row_stride + c;
        const std::size_t out_idx = static_cast<std::size_t>(t) * channels + c;
        const __nv_bfloat16 x_raw = x[x_idx];
        if (conv_in_stash) conv_in_stash[out_idx] = x_raw;
        const float xt = __bfloat162float(x_raw);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) out[out_idx] = __float2bfloat16_rn(silu_f32(acc));
#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;
    }
    pdl_trigger();
}

template <int k_conv>
__global__ void __launch_bounds__(k_prefill_threads)
conv1d_deferred_prefill_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                               const float* __restrict__ weight, const float* __restrict__ state_in,
                               __nv_bfloat16* __restrict__ out,
                               __nv_bfloat16* __restrict__ conv_in_stash, int tokens,
                               int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_prefill_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int t_base = static_cast<int>(blockIdx.y) * k_prefill_tile_t;
    const int t_end = t_base + k_prefill_tile_t < tokens ? t_base + k_prefill_tile_t : tokens;

    float w[k_conv];
    load_weights<float, k_conv>(weight, c, w);

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = t_base - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            hist[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            hist[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }

    for (int t = t_base; t < t_end; ++t) {
        const std::size_t x_idx = static_cast<std::size_t>(t) * x_row_stride + c;
        const std::size_t out_idx = static_cast<std::size_t>(t) * channels + c;
        const __nv_bfloat16 x_raw = x[x_idx];
        if (conv_in_stash) conv_in_stash[out_idx] = x_raw;
        const float xt = __bfloat162float(x_raw);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) out[out_idx] = __float2bfloat16_rn(silu_f32(acc));
#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k_conv - 2] = xt;
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_prefill_threads)
commit_conv_all_layers_kernel(const CommitLayerDesc* __restrict__ layers, int channels,
                              const TreeCommit* __restrict__ commit_dev, int linear_count,
                              const int32_t* __restrict__ linear_count_dev) {
    const int c = static_cast<int>(blockIdx.x) * k_prefill_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;
    pdl_wait();
    const int n = commit_dev ? commit_dev->count
                             : (linear_count_dev ? *linear_count_dev : linear_count);
    if (n <= 0) {
        pdl_trigger();
        return;
    }

    const CommitLayerDesc desc = layers[blockIdx.y];
    const std::size_t C = static_cast<std::size_t>(channels);
    float old_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        old_s[j] = desc.conv_state[static_cast<std::size_t>(j) * C + c];
    }
    float next_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_i = n - (k_conv - 1) + j;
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
            const int tok = commit_dev ? static_cast<int>(commit_dev->path[src_i]) : src_i;
            next_s[j] = __bfloat162float(desc.conv_in[static_cast<std::size_t>(tok) * C + c]);
        }
    }
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        desc.conv_state[static_cast<std::size_t>(j) * C + c] = next_s[j];
    }
    pdl_trigger();
}

template <int k_conv>
void launch_conv1d_deferred_k(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                              const float* state_in, __nv_bfloat16* out,
                              __nv_bfloat16* conv_in_stash, int tokens, int channels,
                              const TreeSpec* tree_spec, cudaStream_t stream) {
    if (tree_spec != nullptr) {
        SEPPIA_CHECK(k_conv == 4 && tokens <= k_max_tree_nodes,
                     "gdn::conv1d_silu_deferred: tree mode requires conv_k=4 and tokens<=8");
        const int grid_c = math::ceil_div(channels, k_decode_threads);
        CUDA_CHECK(pdl_launch(conv1d_deferred_tree_k4_kernel, dim3(grid_c), dim3(k_decode_threads),
                              0, stream, pdl_device_enabled(), x, x_row_stride, weight, state_in,
                              out, conv_in_stash, tokens, channels, tree_spec));
        return;
    }
    if (tokens <= k_decode_max_tokens) {
        const int grid_c = math::ceil_div(channels, k_decode_threads);
        CUDA_CHECK(pdl_launch(conv1d_deferred_decode_kernel<k_conv>, dim3(grid_c),
                              dim3(k_decode_threads), 0, stream, pdl_device_enabled(), x,
                              x_row_stride, weight, state_in, out, conv_in_stash, tokens,
                              channels));
        return;
    }
    const int grid_c = math::ceil_div(channels, k_prefill_threads);
    const dim3 grid(static_cast<unsigned>(grid_c),
                    static_cast<unsigned>(math::ceil_div(tokens, k_prefill_tile_t)));
    conv1d_deferred_prefill_kernel<k_conv><<<grid, k_prefill_threads, 0, stream>>>(
        x, x_row_stride, weight, state_in, out, conv_in_stash, tokens, channels);
    CUDA_CHECK(cudaGetLastError());
}

template <class WeightT>
void launch_conv1d(const __nv_bfloat16* x, int x_row_stride, const WeightT* weight,
                   const float* state_in, float* state_out, __nv_bfloat16* out, int tokens,
                   int channels, int conv_k, cudaStream_t stream, float* state_snapshots,
                   int commit_tokens, int snap_tokens) {
    SEPPIA_CHECK(tokens >= 0 && channels > 0 && x_row_stride >= channels,
                 "gdn::conv1d_silu: invalid tokens, channels, or stride");
    SEPPIA_CHECK(conv_k >= 2 && conv_k <= 4, "gdn::conv1d_silu: conv_k must be in [2, 4]");
    SEPPIA_CHECK(commit_tokens <= tokens, "gdn::conv1d_silu: commit_tokens exceeds tokens");
    SEPPIA_CHECK(snap_tokens <= tokens, "gdn::conv1d_silu: snap_tokens exceeds tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(x && weight, "gdn::conv1d_silu: null x or weight pointer");
    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    const int eff_snap = snap_tokens < 0 ? tokens : snap_tokens;
    switch (conv_k) {
        case 2:
            launch_conv1d_k<WeightT, 2>(x, x_row_stride, weight, state_in, state_out, out, tokens,
                                        channels, stream, state_snapshots, eff_commit, eff_snap);
            break;
        case 3:
            launch_conv1d_k<WeightT, 3>(x, x_row_stride, weight, state_in, state_out, out, tokens,
                                        channels, stream, state_snapshots, eff_commit, eff_snap);
            break;
        case 4:
            launch_conv1d_k<WeightT, 4>(x, x_row_stride, weight, state_in, state_out, out, tokens,
                                        channels, stream, state_snapshots, eff_commit, eff_snap);
            break;
    }
}

}  // namespace

void conv1d_silu(const __nv_bfloat16* x, const float* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots, int commit_tokens, int snap_tokens) {
    launch_conv1d<float>(x, channels, weight, state_in, state_out, out, tokens, channels, conv_k,
                         stream, state_snapshots, commit_tokens, snap_tokens);
}

void conv1d_silu(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots, int commit_tokens, int snap_tokens) {
    launch_conv1d<__nv_bfloat16>(x, channels, weight, state_in, state_out, out, tokens, channels,
                                 conv_k, stream, state_snapshots, commit_tokens, snap_tokens);
}

void conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                         const float* state_in, float* state_out, __nv_bfloat16* out, int tokens,
                         int channels, int conv_k, cudaStream_t stream, float* state_snapshots,
                         int commit_tokens, int snap_tokens) {
    launch_conv1d<float>(x, x_row_stride, weight, state_in, state_out, out, tokens, channels,
                         conv_k, stream, state_snapshots, commit_tokens, snap_tokens);
}

void conv1d_silu_deferred(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                          const float* state_in, __nv_bfloat16* out, __nv_bfloat16* conv_in_stash,
                          int tokens, int channels, int conv_k, const TreeSpec* tree_spec,
                          cudaStream_t stream) {
    SEPPIA_CHECK(tokens >= 0 && channels > 0 && x_row_stride >= channels,
                 "gdn::conv1d_silu_deferred: invalid tokens, channels, or stride");
    SEPPIA_CHECK(conv_k >= 2 && conv_k <= 4, "gdn::conv1d_silu_deferred: conv_k must be in [2, 4]");
    if (tokens == 0) return;
    SEPPIA_CHECK(x && weight, "gdn::conv1d_silu_deferred: null x or weight pointer");
    switch (conv_k) {
        case 2:
            launch_conv1d_deferred_k<2>(x, x_row_stride, weight, state_in, out, conv_in_stash,
                                        tokens, channels, tree_spec, stream);
            break;
        case 3:
            launch_conv1d_deferred_k<3>(x, x_row_stride, weight, state_in, out, conv_in_stash,
                                        tokens, channels, tree_spec, stream);
            break;
        case 4:
            launch_conv1d_deferred_k<4>(x, x_row_stride, weight, state_in, out, conv_in_stash,
                                        tokens, channels, tree_spec, stream);
            break;
    }
}

void commit_conv_all_layers(const CommitLayerDesc* layers_dev, int num_layers, int channels,
                            int conv_k, const TreeCommit* commit_dev, int linear_count,
                            cudaStream_t stream, const int32_t* linear_count_dev) {
    SEPPIA_CHECK(num_layers >= 0 && channels > 0, "gdn::commit_conv_all_layers: invalid shape");
    SEPPIA_CHECK(conv_k >= 2 && conv_k <= 4,
                 "gdn::commit_conv_all_layers: conv_k must be in [2, 4]");
    if (num_layers == 0 ||
        (commit_dev == nullptr && linear_count_dev == nullptr && linear_count <= 0)) {
        return;
    }
    SEPPIA_CHECK(layers_dev != nullptr, "gdn::commit_conv_all_layers: null layers_dev");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_prefill_threads)),
                    static_cast<unsigned>(num_layers));
    const bool use_pdl = pdl_device_enabled();
    switch (conv_k) {
        case 2:
            CUDA_CHECK(pdl_launch(commit_conv_all_layers_kernel<2>, grid, dim3(k_prefill_threads),
                                  0, stream, use_pdl, layers_dev, channels, commit_dev,
                                  linear_count, linear_count_dev));
            break;
        case 3:
            CUDA_CHECK(pdl_launch(commit_conv_all_layers_kernel<3>, grid, dim3(k_prefill_threads),
                                  0, stream, use_pdl, layers_dev, channels, commit_dev,
                                  linear_count, linear_count_dev));
            break;
        case 4:
            CUDA_CHECK(pdl_launch(commit_conv_all_layers_kernel<4>, grid, dim3(k_prefill_threads),
                                  0, stream, use_pdl, layers_dev, channels, commit_dev,
                                  linear_count, linear_count_dev));
            break;
    }
}

}  // namespace seppia::kernels::gdn
