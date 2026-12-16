#include "models/deepseek/engram.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/quant_blocks.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::deepseek::ek {
namespace {

__device__ __forceinline__ float e2m1_lut(uint8_t nib) {
    constexpr uint64_t k_mag = 0x0C08060403020100ULL;
    const uint32_t u = static_cast<uint32_t>(nib & 0xFu);
    const float m = static_cast<float>((k_mag >> (8u * (u & 7u))) & 0xFFu) * 0.5f;
    return (u & 8u) ? -m : m;
}

__global__ void __launch_bounds__(256)
dequant_engram_bf16_kernel(const __nv_bfloat16* __restrict__ src, int total_rows, int head_dim,
                           __nv_bfloat16* __restrict__ dst) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int d = tid; d < head_dim; d += 256) {
        dst[static_cast<std::size_t>(row) * head_dim + d] =
            src[static_cast<std::size_t>(row) * head_dim + d];
    }
}

__global__ void __launch_bounds__(256)
dequant_engram_fp8_e8m0_kernel(const uint8_t* __restrict__ src, int total_rows, int head_dim,
                               __nv_bfloat16* __restrict__ dst) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t row_bytes = static_cast<std::size_t>(head_dim) + head_dim / 32u;
    const uint8_t* rptr = src + static_cast<std::size_t>(row) * row_bytes;
    __nv_bfloat16* optr = dst + static_cast<std::size_t>(row) * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        const uint8_t exp_b = __ldg(rptr + head_dim + (d >> 5));
        const float sc = __uint_as_float(static_cast<uint32_t>(exp_b) << 23);
        const float v = __half2float(__nv_cvt_fp8_to_halfraw(__ldg(rptr + d), __NV_E4M3)) * sc;
        optr[d] = __float2bfloat16_rn(v);
    }
}

__global__ void __launch_bounds__(256)
dequant_engram_mxfp4_kernel(const uint8_t* __restrict__ src, int total_rows, int head_dim,
                            __nv_bfloat16* __restrict__ dst) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t n_blk = static_cast<std::size_t>(head_dim / 32);
    const uint8_t* rptr = src + static_cast<std::size_t>(row) * (n_blk * 17u);
    __nv_bfloat16* optr = dst + static_cast<std::size_t>(row) * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = rptr + static_cast<std::size_t>(blk) * 17u;
        const float sc = __uint_as_float(static_cast<uint32_t>(__ldg(bp)) << 23);
        const uint8_t packed = __ldg(bp + 1 + (sub & 15));
        const uint8_t nib = (sub < 16) ? (packed & 0x0Fu) : (packed >> 4);
        optr[d] = __float2bfloat16_rn(e2m1_lut(nib) * sc);
    }
}

__global__ void __launch_bounds__(256)
dequant_engram_iq4_nl_kernel(const uint8_t* __restrict__ src, int total_rows, int head_dim,
                             __nv_bfloat16* __restrict__ dst) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t n_blk = static_cast<std::size_t>(head_dim / 32);
    const auto* blocks = reinterpret_cast<const kernels::BlockIQ4_NL*>(
        src + static_cast<std::size_t>(row) * (n_blk * sizeof(kernels::BlockIQ4_NL)));
    __nv_bfloat16* optr = dst + static_cast<std::size_t>(row) * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        const int blk = d >> 5;
        const int sub = d & 31;
        const auto& b = blocks[blk];
        const float sc = kernels::quant_f16_to_f32(b.d);
        const uint8_t packed = b.qs[sub & 15];
        const uint8_t nib = (sub < 16) ? (packed & 0x0Fu) : (packed >> 4);
        optr[d] = __float2bfloat16_rn(static_cast<float>(kernels::iq4nl_value(nib)) * sc);
    }
}

__global__ void __launch_bounds__(256)
dequant_engram_q5_k_kernel(const uint8_t* __restrict__ src, int total_rows, int head_dim,
                           __nv_bfloat16* __restrict__ dst) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t n_blk = static_cast<std::size_t>(head_dim / 256);
    const uint8_t* rptr = src + static_cast<std::size_t>(row) * (n_blk * sizeof(kernels::BlockQ5_K));
    __nv_bfloat16* optr = dst + static_cast<std::size_t>(row) * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        const int blk_idx = d >> 8;
        const int sub = d & 255;
        const uint8_t* bp = rptr + static_cast<std::size_t>(blk_idx) * sizeof(kernels::BlockQ5_K);
        const float d_all = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp));
        const float dmin = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp + 2));
        const int j = sub >> 5;
        uint8_t sc = 0;
        uint8_t mn = 0;
        kernels::decode_k4_scale_min(j, bp + 4, sc, mn);
        const int pair = sub >> 6;
        const int in_pair = sub & 63;
        const int lo_hi = in_pair >> 5;
        const int l = in_pair & 31;
        const uint8_t qbyte = __ldg(bp + 48 + pair * 32 + l);
        const uint8_t q4 = (lo_hi == 0) ? (qbyte & 0x0Fu) : (qbyte >> 4);
        const uint8_t hm = static_cast<uint8_t>(1u << (pair * 2 + lo_hi));
        const uint8_t q5 = static_cast<uint8_t>(q4 | ((__ldg(bp + 16 + l) & hm) ? 16u : 0u));
        const float v = d_all * static_cast<float>(sc) * static_cast<float>(q5) -
                        dmin * static_cast<float>(mn);
        optr[d] = __float2bfloat16_rn(v);
    }
}

__global__ void __launch_bounds__(256)
dequant_engram_q6_k_kernel(const uint8_t* __restrict__ src, int total_rows, int head_dim,
                           __nv_bfloat16* __restrict__ dst) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= total_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t n_blk = static_cast<std::size_t>(head_dim / 256);
    const uint8_t* rptr = src + static_cast<std::size_t>(row) * (n_blk * sizeof(kernels::BlockQ6_K));
    __nv_bfloat16* optr = dst + static_cast<std::size_t>(row) * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        const int blk_idx = d >> 8;
        const int sub = d & 255;
        const uint8_t* bp = rptr + static_cast<std::size_t>(blk_idx) * sizeof(kernels::BlockQ6_K);
        const float d_all = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp + 208));
        const int half = sub >> 7;
        const int in_half = sub & 127;
        const int quad = in_half >> 5;
        const int l = in_half & 31;
        const int ql_off = half * 64 + (quad & 1) * 32 + l;
        const uint8_t ql_b = __ldg(bp + ql_off);
        const uint8_t ql = (quad < 2) ? (ql_b & 0x0Fu) : (ql_b >> 4);
        const uint8_t qh = (__ldg(bp + 128 + half * 32 + l) >> (quad * 2)) & 0x03u;
        const int q = static_cast<int>(ql | (qh << 4)) - 32;
        const int sc_idx = half * 8 + quad * 2 + (l >> 4);
        const int8_t sc = static_cast<int8_t>(__ldg(bp + 192 + sc_idx));
        const float v = d_all * static_cast<float>(sc) * static_cast<float>(q);
        optr[d] = __float2bfloat16_rn(v);
    }
}

template <typename StreamT>
__global__ void __launch_bounds__(256)
fuse_engram_gate_kernel(StreamT* __restrict__ x_stream, const __nv_bfloat16* __restrict__ kv_proj,
                        const float* __restrict__ wg_f32, const uint8_t* __restrict__ image_mask,
                        int tokens, int hc_count, int hidden, float rms_eps) {
    const int tok = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    if (tok >= tokens || c >= hc_count) return;
    if (image_mask != nullptr && __ldg(image_mask + tok) != 0u) return;

    __shared__ float sm_x[8];
    __shared__ float sm_k[8];
    __shared__ float sm_dot[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    StreamT* xc = x_stream + (static_cast<std::size_t>(tok) * hc_count + c) * hidden;
    const std::size_t kv_stride = static_cast<std::size_t>(hc_count + 1) * hidden;
    const __nv_bfloat16* kc =
        kv_proj + static_cast<std::size_t>(tok) * kv_stride + static_cast<std::size_t>(c) * hidden;
    const __nv_bfloat16* val =
        kv_proj + static_cast<std::size_t>(tok) * kv_stride +
        static_cast<std::size_t>(hc_count) * hidden;
    const float* wg = wg_f32 + static_cast<std::size_t>(c) * hidden;

    float sx = 0.0f;
    float sk = 0.0f;
    float sdot = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        float xv;
        if constexpr (std::is_same_v<StreamT, float>) {
            xv = xc[d];
        } else {
            xv = __bfloat162float(xc[d]);
        }
        const float kv = __bfloat162float(kc[d]);
        const float wv = wg != nullptr ? __ldg(wg + d) : 1.0f;
        sx = fmaf(xv, xv, sx);
        sk = fmaf(kv, kv, sk);
        sdot = fmaf(xv * wv, kv, sdot);
    }

    sx = kernels::warp_reduce_sum(sx);
    sk = kernels::warp_reduce_sum(sk);
    sdot = kernels::warp_reduce_sum(sdot);
    if (lane == 0) {
        sm_x[warp] = sx;
        sm_k[warp] = sk;
        sm_dot[warp] = sdot;
    }
    __syncthreads();

    float tot_x = (lane < 8) ? sm_x[lane] : 0.0f;
    float tot_k = (lane < 8) ? sm_k[lane] : 0.0f;
    float tot_d = (lane < 8) ? sm_dot[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        tot_x += __shfl_xor_sync(0xFFFFFFFFu, tot_x, off);
        tot_k += __shfl_xor_sync(0xFFFFFFFFu, tot_k, off);
        tot_d += __shfl_xor_sync(0xFFFFFFFFu, tot_d, off);
    }
    tot_x = __shfl_sync(0xFFFFFFFFu, tot_x, 0);
    tot_k = __shfl_sync(0xFFFFFFFFu, tot_k, 0);
    tot_d = __shfl_sync(0xFFFFFFFFu, tot_d, 0);
    const float inv_h = 1.0f / static_cast<float>(hidden);
    const float rstd_x = rsqrtf(tot_x * inv_h + rms_eps);
    const float rstd_k = rsqrtf(tot_k * inv_h + rms_eps);
    const float dot_c = (rstd_x * rstd_k * sqrtf(inv_h)) * tot_d;
    const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(dot_c), 1e-6f)), dot_c);
    const float gate = 1.0f / (1.0f + expf(-signed_sqrt));

    for (int d = tid; d < hidden; d += 256) {
        if constexpr (std::is_same_v<StreamT, float>) {
            xc[d] = fmaf(gate, __bfloat162float(val[d]), xc[d]);
        } else {
            xc[d] = __float2bfloat16_rn(fmaf(gate, __bfloat162float(val[d]), __bfloat162float(xc[d])));
        }
    }
}

__global__ void __launch_bounds__(256)
repeat_streams_bf16_kernel(const __nv_bfloat16* __restrict__ embed,
                           __nv_bfloat16* __restrict__ streams, int tokens, int hidden,
                           int hc_count) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    const __nv_bfloat16* src = embed + static_cast<std::size_t>(tok) * hidden;
    __nv_bfloat16* dst_base = streams + static_cast<std::size_t>(tok) * hc_count * hidden;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += 256) {
        const __nv_bfloat16 v = src[d];
        for (int c = 0; c < hc_count; ++c) {
            dst_base[static_cast<std::size_t>(c) * hidden + d] = v;
        }
    }
}

__global__ void __launch_bounds__(256)
init_pre_mix_f32_kernel(float* __restrict__ pre_mix, int tokens, int hc_count) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = tokens * hc_count;
    if (idx >= total) return;
    pre_mix[idx] = ((idx % hc_count) == 0) ? 1.0f : 0.0f;
}

__global__ void __launch_bounds__(256)
add_steer_bf16_kernel(__nv_bfloat16* __restrict__ x, const float* __restrict__ steer, int tokens,
                      int hidden) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    __nv_bfloat16* row = x + static_cast<std::size_t>(tok) * hidden;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += 256) {
        row[d] = __float2bfloat16_rn(__bfloat162float(row[d]) + __ldg(steer + d));
    }
}

__global__ void __launch_bounds__(256)
write_tap_slice_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                            int tokens, int hidden, int tap_idx, int num_taps) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    const __nv_bfloat16* s = src + static_cast<std::size_t>(tok) * hidden;
    __nv_bfloat16* d_row =
        dst + (static_cast<std::size_t>(tok) * num_taps + tap_idx) * hidden;
    for (int i = static_cast<int>(threadIdx.x); i < hidden; i += 256) {
        d_row[i] = s[i];
    }
}

}  // namespace

void dequant_rows(const void* raw_dev, int tokens, int total_heads, int head_dim,
                  weights::Storage storage, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && total_heads > 0 && head_dim > 0,
                 "deepseek::ek::dequant_rows: invalid shape");
    if (tokens == 0) return;
    SEPPIA_CHECK(raw_dev != nullptr && out_bf16 != nullptr,
                 "deepseek::ek::dequant_rows: null pointer");
    const int total_rows = tokens * total_heads;
    const unsigned grid = static_cast<unsigned>(total_rows);
    auto* dst = static_cast<__nv_bfloat16*>(out_bf16);
    switch (storage) {
        case weights::Storage::bf16:
            dequant_engram_bf16_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(raw_dev), total_rows, head_dim, dst);
            break;
        case weights::Storage::fp8_e8m0:
        case weights::Storage::i8:
        case weights::Storage::u8:
            dequant_engram_fp8_e8m0_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(raw_dev), total_rows, head_dim, dst);
            break;
        case weights::Storage::mxfp4:
            dequant_engram_mxfp4_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(raw_dev), total_rows, head_dim, dst);
            break;
        case weights::Storage::iq4_nl:
            dequant_engram_iq4_nl_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(raw_dev), total_rows, head_dim, dst);
            break;
        case weights::Storage::q5_k:
            dequant_engram_q5_k_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(raw_dev), total_rows, head_dim, dst);
            break;
        case weights::Storage::q6_k:
            dequant_engram_q6_k_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(raw_dev), total_rows, head_dim, dst);
            break;
        default:
            SEPPIA_CHECK(false, "deepseek::ek::dequant_rows: unsupported storage");
    }
    CUDA_CHECK(cudaGetLastError());
}

void fuse_gate(float* x_f32, const void* kv_proj_bf16, const float* wg_f32,
               const uint8_t* image_mask, int tokens, int hc_count, int hidden, float rms_eps,
               Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && hc_count > 0 && hidden > 0,
                 "deepseek::ek::fuse_gate: invalid shape");
    if (tokens == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && kv_proj_bf16 != nullptr,
                 "deepseek::ek::fuse_gate: null pointer");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(hc_count));
    fuse_engram_gate_kernel<float><<<grid, 256, 0, stream>>>(
        x_f32, static_cast<const __nv_bfloat16*>(kv_proj_bf16), wg_f32, image_mask, tokens,
        hc_count, hidden, rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

void fuse_gate_bf16(void* x_bf16, const void* kv_proj_bf16, const float* wg_f32,
                    const uint8_t* image_mask, int tokens, int hc_count, int hidden, float rms_eps,
                    Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && hc_count > 0 && hidden > 0,
                 "deepseek::ek::fuse_gate_bf16: invalid shape");
    if (tokens == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && kv_proj_bf16 != nullptr,
                 "deepseek::ek::fuse_gate_bf16: null pointer");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(hc_count));
    fuse_engram_gate_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(kv_proj_bf16),
        wg_f32, image_mask, tokens, hc_count, hidden, rms_eps);
    CUDA_CHECK(cudaGetLastError());
}

void repeat_streams_bf16(const void* embed_bf16, void* streams_bf16, int tokens, int hidden,
                         int hc_count, Stream stream) {
    if (tokens <= 0) return;
    repeat_streams_bf16_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(embed_bf16), static_cast<__nv_bfloat16*>(streams_bf16),
        tokens, hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void init_pre_mix_f32(float* pre_mix_f32, int tokens, int hc_count, Stream stream) {
    if (tokens <= 0) return;
    const int total = tokens * hc_count;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    init_pre_mix_f32_kernel<<<grid, 256, 0, stream>>>(pre_mix_f32, tokens, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void add_steer_bf16(void* x_bf16, const float* steer_f32, int tokens, int hidden, Stream stream) {
    if (tokens <= 0 || steer_f32 == nullptr) return;
    add_steer_bf16_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x_bf16), steer_f32, tokens, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void write_tap_slice_bf16(const void* src_bf16, void* dst_taps_bf16, int tokens, int hidden,
                          int tap_idx, int num_taps, Stream stream) {
    if (tokens <= 0) return;
    write_tap_slice_bf16_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), static_cast<__nv_bfloat16*>(dst_taps_bf16),
        tokens, hidden, tap_idx, num_taps);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::deepseek::ek
