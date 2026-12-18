#include "kernels/common/fp8x.cuh"
#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda_check.h"
#include "core/math.h"

namespace seppia::kernels::gdn {
namespace {

constexpr int k_small_warps = 1;
constexpr int k_large_warps = 8;
constexpr int k_small_max_rows = 512;

template <class ActT, class WeightT, bool k_emit_q8, int k_warps_cta, bool k_strided>
__global__ void __launch_bounds__(k_warps_cta * 32)
rms_norm_gated_sigmoid_128_kernel(const ActT* __restrict__ x, const __nv_bfloat16* __restrict__ z,
                                  int z_row_stride, const WeightT* __restrict__ weight, int rows,
                                  int v_heads, float eps, __nv_bfloat16* __restrict__ out,
                                  int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
                                  bool gate_silu) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_warps_cta + wid;
    if (row >= rows) return;

    const std::size_t x_off = static_cast<std::size_t>(row) * 128;
    std::size_t z_off = x_off;
    if constexpr (k_strided) {
        const int tok = row / v_heads;
        const int head = row - tok * v_heads;
        z_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(z_row_stride) +
                static_cast<std::size_t>(head) * 128;
    } else {
        (void)z_row_stride;
        (void)v_heads;
    }
    detail::rms_norm_gated_128_warp<ActT, WeightT, k_emit_q8>(
        x + x_off, z + z_off, weight, row, eps, out + x_off, q8_qs, q8_ds, lane, gate_silu);
}

template <class ActT, class WeightT, int k_warps_cta, bool k_strided>
__global__ void __launch_bounds__(k_warps_cta * 32)
rms_norm_gated_sigmoid_generic_kernel(const ActT* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ z, int z_row_stride,
                                      const WeightT* __restrict__ weight, int rows, int v_heads,
                                      int head_dim, float eps, __nv_bfloat16* __restrict__ out,
                                      bool gate_silu) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_warps_cta + wid;
    if (row >= rows) return;

    const std::size_t x_base = static_cast<std::size_t>(row) * head_dim;
    std::size_t z_base = x_base;
    if constexpr (k_strided) {
        const int tok = row / v_heads;
        const int head = row - tok * v_heads;
        z_base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(z_row_stride) +
                 static_cast<std::size_t>(head) * head_dim;
    } else {
        (void)z_row_stride;
        (void)v_heads;
    }

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = to_f32(x[x_base + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(warp_reduce_sum(ss) / static_cast<float>(head_dim) + eps);

    for (int d = lane; d < head_dim; d += 32) {
        const float v = to_f32(x[x_base + d]) * inv * to_f32(weight[d]) *
                        detail::apply_gate_f32(__bfloat162float(z[z_base + d]), gate_silu);
        out[x_base + d] = __float2bfloat16_rn(v);
    }
}

template <class ActT, class WeightT, bool k_emit_q8, bool k_strided>
void launch_128(const ActT* x, const __nv_bfloat16* z, int z_row_stride, const WeightT* weight,
                int rows, int v_heads, float eps, __nv_bfloat16* out, int32_t* q8_qs,
                float2* q8_ds, cudaStream_t stream, bool gate_silu) {
    if (rows <= k_small_max_rows) {
        const int blocks = math::ceil_div(rows, k_small_warps);
        rms_norm_gated_sigmoid_128_kernel<ActT, WeightT, k_emit_q8, k_small_warps, k_strided>
            <<<blocks, k_small_warps * 32, 0, stream>>>(x, z, z_row_stride, weight, rows, v_heads,
                                                        eps, out, q8_qs, q8_ds, gate_silu);
    } else {
        const int blocks = math::ceil_div(rows, k_large_warps);
        rms_norm_gated_sigmoid_128_kernel<ActT, WeightT, k_emit_q8, k_large_warps, k_strided>
            <<<blocks, k_large_warps * 32, 0, stream>>>(x, z, z_row_stride, weight, rows, v_heads,
                                                        eps, out, q8_qs, q8_ds, gate_silu);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class ActT, class WeightT, bool k_strided>
void launch_generic(const ActT* x, const __nv_bfloat16* z, int z_row_stride, const WeightT* weight,
                    int rows, int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                    cudaStream_t stream, bool gate_silu) {
    if (rows <= k_small_max_rows) {
        const int blocks = math::ceil_div(rows, k_small_warps);
        rms_norm_gated_sigmoid_generic_kernel<ActT, WeightT, k_small_warps, k_strided>
            <<<blocks, k_small_warps * 32, 0, stream>>>(x, z, z_row_stride, weight, rows, v_heads,
                                                        head_dim, eps, out, gate_silu);
    } else {
        const int blocks = math::ceil_div(rows, k_large_warps);
        rms_norm_gated_sigmoid_generic_kernel<ActT, WeightT, k_large_warps, k_strided>
            <<<blocks, k_large_warps * 32, 0, stream>>>(x, z, z_row_stride, weight, rows, v_heads,
                                                        head_dim, eps, out, gate_silu);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class ActT, class WeightT>
void launch_rms_norm_gated_sigmoid(const ActT* x, const __nv_bfloat16* z, const WeightT* weight,
                                   int rows, int head_dim, float eps, __nv_bfloat16* out,
                                   cudaStream_t stream, GateAct gate_act) {
    SEPPIA_CHECK(rows >= 0 && head_dim > 0,
                 "gdn::rms_norm_gated_sigmoid: invalid rows or head_dim");
    if (rows == 0) return;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_sigmoid: null pointer");
    const bool gate_silu = (gate_act == GateAct::silu);
    if (head_dim == 128) {
        launch_128<ActT, WeightT, false, false>(x, z, 0, weight, rows, 0, eps, out, nullptr,
                                                nullptr, stream, gate_silu);
    } else {
        launch_generic<ActT, WeightT, false>(x, z, 0, weight, rows, 0, head_dim, eps, out, stream,
                                             gate_silu);
    }
}

inline bool is_strided_128_aligned(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                   int z_row_stride, const float* weight,
                                   const __nv_bfloat16* out) noexcept {
    return ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
           ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) && ((z_row_stride & 3) == 0) &&
           ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u);
}

__device__ __forceinline__ uint32_t pack_s8x4_f32(float4 v, float inv_s) {
    const int32_t q0 = max(-127, min(127, __float2int_rn(v.x * inv_s)));
    const int32_t q1 = max(-127, min(127, __float2int_rn(v.y * inv_s)));
    const int32_t q2 = max(-127, min(127, __float2int_rn(v.z * inv_s)));
    const int32_t q3 = max(-127, min(127, __float2int_rn(v.w * inv_s)));
    return (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

template <bool k_is_fp8, int k_heads_per_warp>
__global__ void __launch_bounds__(256)
gdn_out_norm_token_kernel(const __nv_bfloat16* __restrict__ x,
                          const __nv_bfloat16* __restrict__ z, int z_row_stride,
                          const float* __restrict__ weight, int tokens, int v_heads, float eps,
                          uint8_t* __restrict__ out_q, float* __restrict__ out_scales,
                          bool gate_silu) {
    constexpr int k_warps = 8;
    __shared__ float s_max[k_warps];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int val_dim = v_heads * 128;

    if (tok >= tokens) {
        if (tid == 0) out_scales[tok] = 0.0f;
        const int cols16 = val_dim >> 4;
        auto* qr = reinterpret_cast<uint4*>(out_q + static_cast<std::size_t>(tok) * val_dim);
        for (int i = tid; i < cols16; i += 256) qr[i] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const std::size_t col = static_cast<std::size_t>(lane) * 4;
    const float4 wv = detail::load4_f32(weight + col);
    const std::size_t x_tok_base = static_cast<std::size_t>(tok) * val_dim;
    const std::size_t z_tok_base = static_cast<std::size_t>(tok) * z_row_stride;

    float4 yv[k_heads_per_warp];
    float amax = 0.0f;
#pragma unroll
    for (int hi = 0; hi < k_heads_per_warp; ++hi) {
        const int h = wid + hi * k_warps;
        const std::size_t h_off = static_cast<std::size_t>(h) * 128 + col;
        const float4 xv = load_bf16x4(x + x_tok_base + h_off);
        const float4 zv = load_bf16x4(z + z_tok_base + h_off);
        const float ss = warp_reduce_sum(dot4(xv, xv));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float4 y = make_float4(xv.x * inv * wv.x * detail::apply_gate_f32(zv.x, gate_silu),
                                     xv.y * inv * wv.y * detail::apply_gate_f32(zv.y, gate_silu),
                                     xv.z * inv * wv.z * detail::apply_gate_f32(zv.z, gate_silu),
                                     xv.w * inv * wv.w * detail::apply_gate_f32(zv.w, gate_silu));
        yv[hi] = y;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }

    amax = warp_reduce_max(amax);
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();

    float row_max = 0.0f;
#pragma unroll
    for (int w = 0; w < k_warps; ++w) row_max = fmaxf(row_max, s_max[w]);

    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const bool valid = (row_max > 1e-30f) && isfinite(row_max);
    const float scale = valid ? (row_max * (1.0f / k_qmax)) : 0.0f;
    const float inv_s = valid ? (k_qmax / row_max) : 0.0f;
    if (tid == 0) out_scales[tok] = scale;

#pragma unroll
    for (int hi = 0; hi < k_heads_per_warp; ++hi) {
        const int h = wid + hi * k_warps;
        const std::size_t dst_off = x_tok_base + static_cast<std::size_t>(h) * 128 + col;
        const uint32_t packed =
            k_is_fp8 ? fp8x::f32x4_to_e4m3x4(yv[hi].x * inv_s, yv[hi].y * inv_s,
                                             yv[hi].z * inv_s, yv[hi].w * inv_s)
                     : pack_s8x4_f32(yv[hi], inv_s);
        *reinterpret_cast<uint32_t*>(out_q + dst_off) = packed;
    }
}

template <bool k_is_fp8>
void launch_out_norm_token_quant(const __nv_bfloat16* x, const __nv_bfloat16* z, int z_row_stride,
                                 const float* weight, int tokens, int padded_tokens, int v_heads,
                                 int head_dim, float eps, uint8_t* out_q, float* out_scales,
                                 cudaStream_t stream, GateAct gate_act, const char* tag) {
    SEPPIA_CHECK(tokens >= 0 && padded_tokens >= tokens && v_heads > 0 && head_dim == 128 &&
                     (v_heads == 8 || v_heads == 16 || v_heads == 32 || v_heads == 64) &&
                     z_row_stride >= v_heads * head_dim && (z_row_stride & 3) == 0,
                 tag);
    if (padded_tokens == 0) return;
    SEPPIA_CHECK(x && z && weight && out_q && out_scales, tag);
    SEPPIA_CHECK(((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(out_q) & 15u) == 0u),
                 tag);
    const bool gate_silu = (gate_act == GateAct::silu);
    const unsigned grid = static_cast<unsigned>(padded_tokens);
    switch (v_heads) {
        case 8:
            gdn_out_norm_token_kernel<k_is_fp8, 1><<<grid, 256, 0, stream>>>(
                x, z, z_row_stride, weight, tokens, v_heads, eps, out_q, out_scales, gate_silu);
            break;
        case 16:
            gdn_out_norm_token_kernel<k_is_fp8, 2><<<grid, 256, 0, stream>>>(
                x, z, z_row_stride, weight, tokens, v_heads, eps, out_q, out_scales, gate_silu);
            break;
        case 32:
            gdn_out_norm_token_kernel<k_is_fp8, 4><<<grid, 256, 0, stream>>>(
                x, z, z_row_stride, weight, tokens, v_heads, eps, out_q, out_scales, gate_silu);
            break;
        case 64:
            gdn_out_norm_token_kernel<k_is_fp8, 8><<<grid, 256, 0, stream>>>(
                x, z, z_row_stride, weight, tokens, v_heads, eps, out_q, out_scales, gate_silu);
            break;
        default:
            SEPPIA_CHECK(false, tag);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const float* weight, int rows,
                            int head_dim, float eps, __nv_bfloat16* out, cudaStream_t stream,
                            GateAct gate_act) {
    launch_rms_norm_gated_sigmoid<float, float>(x, z, weight, rows, head_dim, eps, out, stream,
                                                gate_act);
}

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const __nv_bfloat16* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream, GateAct gate_act) {
    launch_rms_norm_gated_sigmoid<float, __nv_bfloat16>(x, z, weight, rows, head_dim, eps, out,
                                                        stream, gate_act);
}

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream, GateAct gate_act) {
    launch_rms_norm_gated_sigmoid<__nv_bfloat16, float>(x, z, weight, rows, head_dim, eps, out,
                                                        stream, gate_act);
}

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z,
                            const __nv_bfloat16* weight, int rows, int head_dim, float eps,
                            __nv_bfloat16* out, cudaStream_t stream, GateAct gate_act) {
    launch_rms_norm_gated_sigmoid<__nv_bfloat16, __nv_bfloat16>(x, z, weight, rows, head_dim, eps,
                                                                out, stream, gate_act);
}

bool rms_norm_gated_sigmoid_q8(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                               int rows, int head_dim, float eps, __nv_bfloat16* out,
                               int32_t* q8_qs, float* q8_ds, cudaStream_t stream,
                               GateAct gate_act) {
    SEPPIA_CHECK(rows >= 0 && head_dim > 0,
                 "gdn::rms_norm_gated_sigmoid_q8: invalid rows or head_dim");
    if (rows == 0) return false;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_sigmoid_q8: null pointer");
    const bool gate_silu = (gate_act == GateAct::silu);
    if (head_dim == 128 && q8_qs != nullptr && q8_ds != nullptr) {
        launch_128<__nv_bfloat16, float, true, false>(x, z, 0, weight, rows, 0, eps, out, q8_qs,
                                                      reinterpret_cast<float2*>(q8_ds), stream,
                                                      gate_silu);
        return true;
    }
    launch_rms_norm_gated_sigmoid<__nv_bfloat16, float>(x, z, weight, rows, head_dim, eps, out,
                                                        stream, gate_act);
    return false;
}

void rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                    int z_row_stride, const float* weight, int tokens, int v_heads,
                                    int head_dim, float eps, __nv_bfloat16* out,
                                    cudaStream_t stream, GateAct gate_act) {
    SEPPIA_CHECK(tokens >= 0 && v_heads > 0 && head_dim > 0 && z_row_stride >= v_heads * head_dim,
                 "gdn::rms_norm_gated_sigmoid_strided: invalid arguments");
    if (tokens == 0) return;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_sigmoid_strided: null pointer");
    const int rows = tokens * v_heads;
    const bool gate_silu = (gate_act == GateAct::silu);
    if (head_dim == 128 && is_strided_128_aligned(x, z, z_row_stride, weight, out)) {
        launch_128<__nv_bfloat16, float, false, true>(x, z, z_row_stride, weight, rows, v_heads,
                                                      eps, out, nullptr, nullptr, stream,
                                                      gate_silu);
    } else {
        launch_generic<__nv_bfloat16, float, true>(x, z, z_row_stride, weight, rows, v_heads,
                                                   head_dim, eps, out, stream, gate_silu);
    }
}

bool rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                       int z_row_stride, const float* weight, int tokens,
                                       int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                       int32_t* q8_qs, float* q8_ds, cudaStream_t stream,
                                       GateAct gate_act) {
    SEPPIA_CHECK(tokens >= 0 && v_heads > 0 && head_dim > 0 && z_row_stride >= v_heads * head_dim,
                 "gdn::rms_norm_gated_sigmoid_strided_q8: invalid arguments");
    if (tokens == 0) return false;
    SEPPIA_CHECK(x && z && weight && out, "gdn::rms_norm_gated_sigmoid_strided_q8: null pointer");
    const int rows = tokens * v_heads;
    const bool gate_silu = (gate_act == GateAct::silu);
    if (head_dim == 128 && is_strided_128_aligned(x, z, z_row_stride, weight, out) &&
        q8_qs != nullptr && q8_ds != nullptr) {
        launch_128<__nv_bfloat16, float, true, true>(x, z, z_row_stride, weight, rows, v_heads, eps,
                                                     out, q8_qs, reinterpret_cast<float2*>(q8_ds),
                                                     stream, gate_silu);
        return true;
    }
    rms_norm_gated_sigmoid_strided(x, z, z_row_stride, weight, tokens, v_heads, head_dim, eps, out,
                                   stream, gate_act);
    return false;
}

void rms_norm_gated_sigmoid_quant_fp8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                      int z_row_stride, const float* weight, int tokens,
                                      int padded_tokens, int v_heads, int head_dim, float eps,
                                      uint8_t* out_fp8, float* out_scales, cudaStream_t stream,
                                      GateAct gate_act) {
    launch_out_norm_token_quant<true>(x, z, z_row_stride, weight, tokens, padded_tokens, v_heads,
                                      head_dim, eps, out_fp8, out_scales, stream, gate_act,
                                      "gdn::rms_norm_gated_sigmoid_quant_fp8: invalid arguments");
}

void rms_norm_gated_sigmoid_quant_int8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                       int z_row_stride, const float* weight, int tokens,
                                       int v_heads, int head_dim, float eps, int8_t* out_i8,
                                       float* out_scales, cudaStream_t stream, GateAct gate_act) {
    launch_out_norm_token_quant<false>(x, z, z_row_stride, weight, tokens, tokens, v_heads,
                                       head_dim, eps, reinterpret_cast<uint8_t*>(out_i8),
                                       out_scales, stream, gate_act,
                                       "gdn::rms_norm_gated_sigmoid_quant_int8: invalid arguments");
}

}  // namespace seppia::kernels::gdn
