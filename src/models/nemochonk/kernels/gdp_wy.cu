#include "models/nemochonk/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/blas/blas.h"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels_nc {
namespace {

constexpr int k_wy_c = 32;
constexpr int k_wy_r = 3;
constexpr int k_wy_l = k_wy_c * k_wy_r;
constexpr int k_wy_dk = 128;
constexpr int k_wy_dv = 64;
constexpr int k_wy_rhs_cols = k_wy_dk + k_wy_dv;
constexpr float k_wy_l2_eps = 1e-6f;
constexpr float k_wy_q_scale = 0.08838834764831844f;
constexpr std::size_t k_wy_blas_ws_bytes = std::size_t{4} << 20;

struct alignas(256) WyBlock {
    float qk[k_wy_l + k_wy_c][k_wy_dk];
    float gram[k_wy_l + k_wy_c][k_wy_l];
    float rhs[k_wy_l][k_wy_rhs_cols];
    float wu[k_wy_l][k_wy_rhs_cols];
    float beta[k_wy_l];
    float d_tok[k_wy_c];
    float g_start[k_wy_c];
    float g_end_ratio[k_wy_c];
    float g_end;
    float pad[63];
};
static_assert(sizeof(WyBlock) % 256 == 0);
static_assert(sizeof(WyBlock) % sizeof(float) == 0);

constexpr int64_t k_wy_block_floats = static_cast<int64_t>(sizeof(WyBlock) / sizeof(float));

__device__ __forceinline__ float wy_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    }
    return x;
}

__device__ __forceinline__ float wy_softplus_20(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float wy_decay_step(float a_raw, float neg_exp_a, float dt_bias,
                                               float decay_min) {
    float g = neg_exp_a * wy_softplus_20(a_raw + dt_bias);
    if (decay_min < 0.0f) {
        g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    return expf(g);
}

__device__ __forceinline__ float wy_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float4 wy_load_bf16x4(const __nv_bfloat16* ptr) {
    const uint2 raw = kernels::pdl_load_gpu_relaxed_u2(ptr);
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void __launch_bounds__(128, 8)
gdp_wy_prepare_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ a,
                      const __nv_bfloat16* __restrict__ b, const float* __restrict__ neg_exp_a,
                      const float* __restrict__ dt_bias, WyBlock* __restrict__ blocks,
                      int strip_tokens, int heads, int channels, float decay_min) {
    __shared__ float s_d[k_wy_c];
    __shared__ float s_g_start;

    const int ct = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int ci = blk / heads;
    const int hi = blk - ci * heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    WyBlock* const wb = blocks + blk;
    const int t_base = ci * k_wy_c;
    const int t = t_base + ct;
    const bool valid = t < strip_tokens;

    if (warp == 0) {
        const float na = __ldg(neg_exp_a + hi);
        const float dtb = __ldg(dt_bias + hi);
        const int tm = t_base + lane;
        float dm = 1.0f;
        if (tm < strip_tokens) {
            const uint16_t ab = kernels::pdl_load_gpu_relaxed_u16(
                reinterpret_cast<const uint16_t*>(a + static_cast<std::size_t>(tm) * heads + hi));
            const float av = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&ab));
            dm = wy_decay_step(av, na, dtb, decay_min);
        }
        s_d[lane] = dm;
        __syncwarp();
        if (lane == 0) {
            float gs = 1.0f;
            for (int m = 0; m <= ct; ++m) gs *= s_d[m];
            float gr = 1.0f;
            for (int m = ct + 1; m < k_wy_c; ++m) gr *= s_d[m];
            s_g_start = gs;
            wb->d_tok[ct] = s_d[ct];
            wb->g_start[ct] = gs;
            wb->g_end_ratio[ct] = gr;
            if (ct == k_wy_c - 1) wb->g_end = gs;
        }
    }
    __syncthreads();

    const float g_start = s_g_start;
    const std::size_t k_off_base = static_cast<std::size_t>(heads) * k_wy_dk;
    const std::size_t v_off_base = static_cast<std::size_t>(1 + k_wy_r) * heads * k_wy_dk;

    if (warp == 0) {
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            const __nv_bfloat16* const qp = qkv + static_cast<std::size_t>(t) * channels +
                                            static_cast<std::size_t>(hi) * k_wy_dk + 4 * lane;
            const float4 raw = wy_load_bf16x4(qp);
            const float nsq = wy_warp_sum(fmaf(
                raw.x, raw.x, fmaf(raw.y, raw.y, fmaf(raw.z, raw.z, raw.w * raw.w))));
            const float inv = rsqrtf(nsq + k_wy_l2_eps) * k_wy_q_scale;
            qv = make_float4(raw.x * inv, raw.y * inv, raw.z * inv, raw.w * inv);
        }
        *reinterpret_cast<float4*>(&wb->qk[k_wy_l + ct][4 * lane]) = qv;
        return;
    }

    const int j = warp - 1;
    const int u = ct * k_wy_r + j;
    float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float beta_u = 0.0f;
    if (valid) {
        const __nv_bfloat16* const row = qkv + static_cast<std::size_t>(t) * channels;
        const __nv_bfloat16* const kp =
            row + k_off_base + static_cast<std::size_t>(j * heads + hi) * k_wy_dk + 4 * lane;
        const float4 raw = wy_load_bf16x4(kp);
        const float nsq =
            wy_warp_sum(fmaf(raw.x, raw.x, fmaf(raw.y, raw.y, fmaf(raw.z, raw.z, raw.w * raw.w))));
        const float inv = rsqrtf(nsq + k_wy_l2_eps);
        kv = make_float4(raw.x * inv, raw.y * inv, raw.z * inv, raw.w * inv);

        const uint16_t bb = kernels::pdl_load_gpu_relaxed_u16(reinterpret_cast<const uint16_t*>(
            b + static_cast<std::size_t>(t) * (k_wy_r * heads) + j * heads + hi));
        beta_u = wy_sigmoid(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bb)));
    }
    if (lane == 0) wb->beta[u] = beta_u;
    *reinterpret_cast<float4*>(&wb->qk[u][4 * lane]) = kv;
    const float bg = beta_u * g_start;
    *reinterpret_cast<float4*>(&wb->rhs[u][4 * lane]) =
        make_float4(kv.x * bg, kv.y * bg, kv.z * bg, kv.w * bg);

    if (lane < 16) {
        float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            const __nv_bfloat16* const vp =
                qkv + static_cast<std::size_t>(t) * channels + v_off_base +
                static_cast<std::size_t>(j * heads + hi) * k_wy_dv + 4 * lane;
            const float4 raw = wy_load_bf16x4(vp);
            vv = make_float4(raw.x * beta_u, raw.y * beta_u, raw.z * beta_u, raw.w * beta_u);
        }
        *reinterpret_cast<float4*>(&wb->rhs[u][k_wy_dk + 4 * lane]) = vv;
    }
}

__global__ void __launch_bounds__(256, 2)
gdp_wy_factor_kernel(WyBlock* __restrict__ blocks) {
    __shared__ float s_L[k_wy_l][k_wy_l + 1];
    __shared__ float s_g[k_wy_c][k_wy_c + 1];
    static_assert(sizeof(s_L) + sizeof(s_g) <= 49152u, "gdp_wy_factor_kernel SMEM > 48 KiB");

    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    WyBlock* const wb = blocks + blk;

    if (tid < k_wy_c) {
        const int i = tid;
        float acc = 1.0f;
        s_g[i][i] = 1.0f;
        for (int j = i - 1; j >= 0; --j) {
            acc *= wb->d_tok[j + 1];
            s_g[i][j] = acc;
        }
        for (int j = i + 1; j < k_wy_c; ++j) {
            s_g[i][j] = 0.0f;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < k_wy_l * k_wy_l; idx += 256) {
        const int i = idx / k_wy_l;
        const int j = idx - i * k_wy_l;
        if (i == j) {
            s_L[i][j] = 1.0f;
        } else if (j < i) {
            s_L[i][j] = wb->beta[i] * s_g[i / k_wy_r][j / k_wy_r] * wb->gram[i][j];
        } else {
            s_L[i][j] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < k_wy_l / 2) {
        const int r = tid * 2 + 1;
        const int c = tid * 2;
        s_L[r][c] = -s_L[r][c];
    }
    __syncthreads();

#pragma unroll
    for (int s = 1; s <= 6; ++s) {
        const int bs = 1 << s;
        const int pair_stride = bs * 2;
        const int n_pairs = (k_wy_l + pair_stride - 1) / pair_stride;
        const int pair_elems = bs * bs;
        const int total_elems = n_pairs * pair_elems;

        for (int idx = tid; idx < total_elems; idx += 256) {
            const int p = idx / pair_elems;
            const int rem = idx - p * pair_elems;
            const int lr = rem / bs;
            const int lc = rem - lr * bs;
            const int c0 = p * pair_stride;
            const int r0 = c0 + bs;
            const int r = r0 + lr;
            const int c = c0 + lc;
            if (r < k_wy_l) {
                float acc = s_L[r][c];
                for (int m = r0; m < r; ++m) {
                    acc = fmaf(s_L[r][m], s_L[m][c], acc);
                }
                s_L[c][r] = -acc;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < total_elems; idx += 256) {
            const int p = idx / pair_elems;
            const int rem = idx - p * pair_elems;
            const int lr = rem / bs;
            const int lc = rem - lr * bs;
            const int c0 = p * pair_stride;
            const int r0 = c0 + bs;
            const int r = r0 + lr;
            const int c = c0 + lc;
            if (r < k_wy_l) {
                float acc = s_L[c][r];
                const int m_end = c0 + bs;
                for (int m = c + 1; m < m_end; ++m) {
                    acc = fmaf(s_L[m][r], s_L[m][c], acc);
                }
                s_L[r][c] = acc;
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < k_wy_l * k_wy_l; idx += 256) {
        const int i = idx / k_wy_l;
        const int j = idx - i * k_wy_l;
        wb->gram[i][j] = (j <= i) ? s_L[i][j] : 0.0f;
    }

    for (int idx = tid; idx < k_wy_c * k_wy_l; idx += 256) {
        const int ct = idx / k_wy_l;
        const int j = idx - ct * k_wy_l;
        const int i_read = ct * k_wy_r + (k_wy_r - 1);
        wb->gram[k_wy_l + ct][j] =
            (j <= i_read) ? (s_g[ct][j / k_wy_r] * wb->gram[k_wy_l + ct][j]) : 0.0f;
    }

    for (int idx = tid; idx < (k_wy_l + k_wy_c) * (k_wy_dk / 4); idx += 256) {
        const int row = idx >> 5;
        const int d4 = (idx & 31) << 2;
        const float scale = (row < k_wy_l) ? wb->g_end_ratio[row / k_wy_r]
                                           : wb->g_start[row - k_wy_l];
        float4* const p = reinterpret_cast<float4*>(&wb->qk[row][d4]);
        const float4 v = *p;
        *p = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
}

__global__ void __launch_bounds__(256, 4)
gdp_wy_store_kernel(const WyBlock* __restrict__ chunk_blocks, const float* __restrict__ qs_buf,
                    const float* __restrict__ s_delta, float* __restrict__ rec_state,
                    __nv_bfloat16* __restrict__ out, int t_chunk_base, int strip_tokens,
                    int heads) {
    const int bx = static_cast<int>(blockIdx.x);
    const int hi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    if (bx < 32) {
        const int elem = bx * 256 + tid;
        const float g_end = chunk_blocks[hi].g_end;
        const std::size_t off = static_cast<std::size_t>(hi) * (k_wy_dv * k_wy_dk) + elem;
        rec_state[off] = fmaf(g_end, rec_state[off], s_delta[off]);
        return;
    }

    const int o_idx = (bx - 32) * 256 + tid;
    const int ct = o_idx / k_wy_dv;
    const int v = o_idx - ct * k_wy_dv;
    const int t = t_chunk_base + ct;
    if (t < strip_tokens) {
        const float val = qs_buf[static_cast<std::size_t>(hi) * (k_wy_c * k_wy_dv) + o_idx];
        out[static_cast<std::size_t>(t) * (heads * k_wy_dv) + hi * k_wy_dv + v] =
            __float2bfloat16(val);
    }
}

struct WyScratchLayout {
    std::size_t blocks_off = 0;
    std::size_t qs_off = 0;
    std::size_t sdelta_off = 0;
    std::size_t blas_off = 0;
    std::size_t total_bytes = 0;
};

WyScratchLayout compute_wy_layout(int strip_tokens, int heads) noexcept {
    WyScratchLayout l{};
    if (strip_tokens <= 0 || heads <= 0) return l;
    const int clamped = std::min(strip_tokens, k_wy_strip_tokens);
    const int chunks = (clamped + k_wy_c - 1) / k_wy_c;
    const std::size_t count = static_cast<std::size_t>(chunks) * static_cast<std::size_t>(heads);
    std::size_t off = 0;
    l.blocks_off = off;
    off = math::align_up(off + count * sizeof(WyBlock), std::size_t{256});
    l.qs_off = off;
    off = math::align_up(
        off + static_cast<std::size_t>(heads) * k_wy_c * k_wy_dv * sizeof(float),
        std::size_t{256});
    l.sdelta_off = off;
    off = math::align_up(
        off + static_cast<std::size_t>(heads) * k_wy_dv * k_wy_dk * sizeof(float),
        std::size_t{256});
    l.blas_off = off;
    off = math::align_up(off + k_wy_blas_ws_bytes, std::size_t{256});
    l.total_bytes = off;
    return l;
}

}  // namespace

std::size_t gdp_prefill_wy_scratch_bytes(int strip_tokens, const GdpShape& shape) noexcept {
    if (strip_tokens <= 16 || shape.heads <= 0) return 0;
    return compute_wy_layout(strip_tokens, shape.heads).total_bytes;
}

void gdp_prefill_wy(const void* qkv_bf16, const void* a_bf16, const void* b_bf16,
                    const float* neg_exp_a, const float* dt_bias, float* rec_state_f32,
                    void* out_bf16, int tokens, const GdpShape& shape, void* scratch,
                    std::size_t scratch_bytes, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(shape.heads > 0 && shape.qk_dim == k_wy_dk && shape.v_dim == k_wy_dv &&
                     shape.num_updates == k_wy_r,
                 "gdp_prefill_wy: unsupported GDP shape");
    if (tokens <= 16) {
        gdp_decode(qkv_bf16, a_bf16, b_bf16, neg_exp_a, dt_bias, rec_state_f32, out_bf16, tokens,
                   shape, true, nullptr, stream);
        return;
    }
    SEPPIA_CHECK(qkv_bf16 && a_bf16 && b_bf16 && neg_exp_a && dt_bias && rec_state_f32 && out_bf16,
                 "gdp_prefill_wy: null pointer");

    const int max_strip = std::min(tokens, k_wy_strip_tokens);
    const WyScratchLayout layout = compute_wy_layout(max_strip, shape.heads);
    SEPPIA_CHECK(scratch != nullptr && scratch_bytes >= layout.total_bytes,
                 "gdp_prefill_wy: insufficient scratch workspace");

    auto* const base = static_cast<std::byte*>(scratch);
    auto* const blocks = reinterpret_cast<WyBlock*>(base + layout.blocks_off);
    auto* const qs_buf = reinterpret_cast<float*>(base + layout.qs_off);
    auto* const s_delta = reinterpret_cast<float*>(base + layout.sdelta_off);
    void* const blas_ws = base + layout.blas_off;

    const auto* const qkv_all = static_cast<const __nv_bfloat16*>(qkv_bf16);
    const auto* const a_all = static_cast<const __nv_bfloat16*>(a_bf16);
    const auto* const b_all = static_cast<const __nv_bfloat16*>(b_bf16);
    auto* const out_all = static_cast<__nv_bfloat16*>(out_bf16);

    const int heads = shape.heads;
    const int channels = shape.channels();
    const int out_dim = shape.out_dim();
    auto s = static_cast<cudaStream_t>(stream);

    for (int t0 = 0; t0 < tokens; t0 += k_wy_strip_tokens) {
        const int strip_t = std::min(k_wy_strip_tokens, tokens - t0);
        const int chunks = (strip_t + k_wy_c - 1) / k_wy_c;
        const int count = chunks * heads;

        const __nv_bfloat16* const qkv_s = qkv_all + static_cast<std::size_t>(t0) * channels;
        const __nv_bfloat16* const a_s = a_all + static_cast<std::size_t>(t0) * heads;
        const __nv_bfloat16* const b_s = b_all + static_cast<std::size_t>(t0) * (k_wy_r * heads);
        __nv_bfloat16* const out_s = out_all + static_cast<std::size_t>(t0) * out_dim;

        const dim3 prep_grid(static_cast<unsigned>(k_wy_c), static_cast<unsigned>(count));
        gdp_wy_prepare_kernel<<<prep_grid, 128, 0, s>>>(
            qkv_s, a_s, b_s, neg_exp_a, dt_bias, blocks, strip_t, heads, channels, shape.decay_min);
        CUDA_CHECK(cudaGetLastError());

        kernels::blas::f32_gemm_strided_batched(
            &blocks[0].qk[0][0], k_wy_dk, k_wy_block_floats, false, &blocks[0].qk[0][0], k_wy_dk,
            k_wy_block_floats, true, &blocks[0].gram[0][0], k_wy_l, k_wy_block_floats,
            k_wy_l + k_wy_c, k_wy_l, k_wy_dk, count, 1.0f, 0.0f, true, blas_ws, k_wy_blas_ws_bytes,
            stream);

        gdp_wy_factor_kernel<<<static_cast<unsigned>(count), 256, 0, s>>>(blocks);
        CUDA_CHECK(cudaGetLastError());

        kernels::blas::f32_gemm_strided_batched(
            &blocks[0].gram[0][0], k_wy_l, k_wy_block_floats, false, &blocks[0].rhs[0][0],
            k_wy_rhs_cols, k_wy_block_floats, false, &blocks[0].wu[0][0], k_wy_rhs_cols,
            k_wy_block_floats, k_wy_l, k_wy_rhs_cols, k_wy_l, count, 1.0f, 0.0f, true, blas_ws,
            k_wy_blas_ws_bytes, stream);

        for (int ci = 0; ci < chunks; ++ci) {
            WyBlock* const cb = blocks + static_cast<std::size_t>(ci) * heads;
            const int64_t s_stride = static_cast<int64_t>(k_wy_dv * k_wy_dk);
            const int64_t qs_stride = static_cast<int64_t>(k_wy_c * k_wy_dv);

            kernels::blas::f32_gemm_strided_batched(
                &cb[0].wu[0][0], k_wy_rhs_cols, k_wy_block_floats, false, rec_state_f32, k_wy_dk,
                s_stride, true, &cb[0].wu[0][k_wy_dk], k_wy_rhs_cols, k_wy_block_floats, k_wy_l,
                k_wy_dv, k_wy_dk, heads, -1.0f, 1.0f, true, blas_ws, k_wy_blas_ws_bytes, stream);

            kernels::blas::f32_gemm_strided_batched(
                &cb[0].qk[k_wy_l][0], k_wy_dk, k_wy_block_floats, false, rec_state_f32, k_wy_dk,
                s_stride, true, qs_buf, k_wy_dv, qs_stride, k_wy_c, k_wy_dv, k_wy_dk, heads, 1.0f,
                0.0f, true, blas_ws, k_wy_blas_ws_bytes, stream);

            kernels::blas::f32_gemm_strided_batched(
                &cb[0].gram[k_wy_l][0], k_wy_l, k_wy_block_floats, false, &cb[0].wu[0][k_wy_dk],
                k_wy_rhs_cols, k_wy_block_floats, false, qs_buf, k_wy_dv, qs_stride, k_wy_c,
                k_wy_dv, k_wy_l, heads, 1.0f, 1.0f, true, blas_ws, k_wy_blas_ws_bytes, stream);

            kernels::blas::f32_gemm_strided_batched(
                &cb[0].wu[0][k_wy_dk], k_wy_rhs_cols, k_wy_block_floats, true, &cb[0].qk[0][0],
                k_wy_dk, k_wy_block_floats, false, s_delta, k_wy_dk, s_stride, k_wy_dv, k_wy_dk,
                k_wy_l, heads, 1.0f, 0.0f, true, blas_ws, k_wy_blas_ws_bytes, stream);

            const dim3 st_grid(40u, static_cast<unsigned>(heads));
            gdp_wy_store_kernel<<<st_grid, 256, 0, s>>>(cb, qs_buf, s_delta, rec_state_f32, out_s,
                                                        ci * k_wy_c, strip_t, heads);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

}  // namespace seppia::models::nemochonk::kernels_nc
