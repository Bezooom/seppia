#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::dense {
namespace {

constexpr int k_h = 2304;
constexpr float k_eps = 1e-6f;
constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
constexpr int k_conv_rows = 64;
constexpr int k_row_t = k_h / 4;
constexpr int k_row_t8 = k_h / 8;
constexpr int k_row_w8 = k_row_t8 / 32;

__device__ __forceinline__ float4 ld_f4_stream_first(const void* ptr, uint64_t pol) {
    const uint4 u = l2::ld_stream<l2::Evict::first>(ptr, pol);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z),
                       __uint_as_float(u.w));
}

__device__ __forceinline__ uint4 ld_u4_l2_first(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && SEPPIA_L2_HINTS
    uint4 r;
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr), "l"(pol));
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ uint4 pack_bf16x4_pair_to_u4(uint2 p0, uint2 p1, int lane) {
    const int s0 = (lane & 15) * 2;
    const int s1 = s0 + 1;
    const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, p0.x, s0);
    const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, p0.y, s0);
    const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, p0.x, s1);
    const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, p0.y, s1);
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, p1.x, s0);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, p1.y, s0);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, p1.x, s1);
    const uint32_t b3 = __shfl_sync(0xFFFFFFFFu, p1.y, s1);
    return lane < 16 ? make_uint4(a0, a1, a2, a3) : make_uint4(b0, b1, b2, b3);
}

__device__ __forceinline__ uint4 pack_scaled_bf16x8(float4 a, float4 b, float s, int lane) {
    const uint2 p0 = make_uint2(pack_bf16x2(a.x * s, a.y * s), pack_bf16x2(a.z * s, a.w * s));
    const uint2 p1 = make_uint2(pack_bf16x2(b.x * s, b.y * s), pack_bf16x2(b.z * s, b.w * s));
    return pack_bf16x4_pair_to_u4(p0, p1, lane);
}

__global__ void __launch_bounds__(256) rms_norm_kernel(const float* __restrict__ x,
                                                       const float* __restrict__ norm_w, int cols,
                                                       uint16_t* __restrict__ out_bf16,
                                                       float* __restrict__ out_f32) {
    __shared__ float warp_ss[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* xr = x + static_cast<std::size_t>(row) * cols;

    float ss = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        const float v = xr[c];
        ss = fmaf(v, v, ss);
    }
    const float rinv = rsqrtf(block_reduce_sum_256(ss, warp_ss) / static_cast<float>(cols) + k_eps);
    uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<std::size_t>(row) * cols) : nullptr;
    float* of = out_f32 ? (out_f32 + static_cast<std::size_t>(row) * cols) : nullptr;
    for (int c = tid; c < cols; c += 256) {
        const float w = norm_w ? norm_w[c] : 1.0f;
        const float y = xr[c] * rinv * w;
        if (ob) ob[c] = f32_to_bf16_bits(y);
        if (of) of[c] = y;
    }
}

__global__ void __launch_bounds__(256)
static_conv_kernel(const uint16_t* __restrict__ x, int ld, int tokens, int cols,
                   const float* __restrict__ w, const float* __restrict__ state,
                   float* __restrict__ out) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= cols) return;
    const int t0 = static_cast<int>(blockIdx.y) * k_conv_rows;
    const int t1 = min(tokens, t0 + k_conv_rows);
    const float4 w4 = __ldg(reinterpret_cast<const float4*>(w + static_cast<std::size_t>(c) * 4));
    auto in = [&](int src) {
        return src >= 0 ? bf16_bits_to_f32(__ldg(x + static_cast<std::size_t>(src) * ld + c))
                        : __ldg(state + (3 + src) * cols + c);
    };
    float e0 = in(t0 - 3);
    float e1 = in(t0 - 2);
    float e2 = in(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const float e3 = bf16_bits_to_f32(__ldg(x + static_cast<std::size_t>(t) * ld + c));
        float acc = __fmul_rn(w4.x, e0);
        acc = __fadd_rn(acc, __fmul_rn(w4.y, e1));
        acc = __fadd_rn(acc, __fmul_rn(w4.z, e2));
        acc = __fadd_rn(acc, __fmul_rn(w4.w, e3));
        out[static_cast<std::size_t>(t) * cols + c] = __fmul_rn(__fadd_rn(acc, e3), k_inv_sqrt5);
        e0 = e1;
        e1 = e2;
        e2 = e3;
    }
}

__global__ void conv_state_kernel(float* __restrict__ state, const uint16_t* __restrict__ x, int ld,
                                  int tokens, int cols) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (c >= cols) return;
    for (int i = 0; i < 3; ++i) {
        const int src = tokens - 3 + i;
        state[i * cols + c] = src >= 0 ? bf16_bits_to_f32(x[static_cast<std::size_t>(src) * ld + c])
                                       : state[(3 + src) * cols + c];
    }
}

__global__ void __launch_bounds__(256)
static_conv_slots_kernel(const uint16_t* __restrict__ x, int ld, int cols,
                         const float* __restrict__ w, float* __restrict__ state_base,
                         int64_t state_slot_stride_elems, const SlotInput* __restrict__ slots_dev,
                         bool update_state, float* __restrict__ out) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= cols) return;
    const SlotInput si = slots_dev[blockIdx.y];
    if (si.slot_id < 0) return;
    float* const st = state_base + static_cast<int64_t>(si.slot_id) * state_slot_stride_elems;
    const float4 w4 = __ldg(reinterpret_cast<const float4*>(w + static_cast<std::size_t>(c) * 4));
    float e0 = __ldg(st + static_cast<int64_t>(0) * cols + c);
    float e1 = __ldg(st + static_cast<int64_t>(1) * cols + c);
    float e2 = __ldg(st + static_cast<int64_t>(2) * cols + c);
    const int cnt = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    for (int j = 0; j < cnt; ++j) {
        const int row = si.offset_rows + j;
        const float e3 = bf16_bits_to_f32(__ldg(x + static_cast<std::size_t>(row) * ld + c));
        float acc = __fmul_rn(w4.x, e0);
        acc = __fadd_rn(acc, __fmul_rn(w4.y, e1));
        acc = __fadd_rn(acc, __fmul_rn(w4.z, e2));
        acc = __fadd_rn(acc, __fmul_rn(w4.w, e3));
        out[static_cast<std::size_t>(row) * cols + c] = __fmul_rn(__fadd_rn(acc, e3), k_inv_sqrt5);
        e0 = e1;
        e1 = e2;
        e2 = e3;
    }
    if (update_state) {
        st[static_cast<int64_t>(0) * cols + c] = e0;
        st[static_cast<int64_t>(1) * cols + c] = e1;
        st[static_cast<int64_t>(2) * cols + c] = e2;
    }
}

__global__ void __launch_bounds__(256)
conv_state_commit_slots_kernel(const uint16_t* __restrict__ x, int ld, int cols,
                               float* __restrict__ state_base, int64_t state_slot_stride_elems,
                               const SlotInput* __restrict__ slots_dev,
                               const int32_t* __restrict__ slot_accepted_dev) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= cols) return;
    const int b = static_cast<int>(blockIdx.y);
    const SlotInput si = slots_dev[b];
    if (si.slot_id < 0) return;
    const int acc = slot_accepted_dev[b];
    if (acc <= 0) return;
    float* const st = state_base + static_cast<int64_t>(si.slot_id) * state_slot_stride_elems;
    float s0 = st[static_cast<int64_t>(0) * cols + c];
    float s1 = st[static_cast<int64_t>(1) * cols + c];
    float s2 = st[static_cast<int64_t>(2) * cols + c];
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;
    for (int j = 0; j < n; ++j) {
        const int row = si.offset_rows + j;
        s0 = s1;
        s1 = s2;
        s2 = bf16_bits_to_f32(__ldg(x + static_cast<std::size_t>(row) * ld + c));
    }
    st[static_cast<int64_t>(0) * cols + c] = s0;
    st[static_cast<int64_t>(1) * cols + c] = s1;
    st[static_cast<int64_t>(2) * cols + c] = s2;
}

__device__ __forceinline__ uint4 norm_pack_row8(const float* row_ptr, int c4_0, int c4_1,
                                                int lane, int warp, uint64_t pol, float* red) {
    const auto* fp = reinterpret_cast<const float4*>(row_ptr);
    const float4 v0 = ld_f4_stream_first(fp + c4_0, pol);
    const float4 v1 = ld_f4_stream_first(fp + c4_1, pol);
    const float s = warp_reduce_sum(dot4(v0, v0) + dot4(v1, v1));
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < k_row_w8; ++w) tot += red[w];
    return pack_scaled_bf16x8(v0, v1, rsqrtf(tot * (1.0f / k_h) + k_eps), lane);
}

__global__ void __launch_bounds__(k_row_t8)
gate_inputs_kernel(const GateRows rows, int tokens, uint16_t* __restrict__ gin) {
    __shared__ float red[2][k_row_w8];
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const int row = static_cast<int>(blockIdx.x);
    const int g = row / tokens;
    const int t = row - g * tokens;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c4_0 = warp * 64 + lane;
    const float* hg = g == 0 ? rows.h[0] : (g == 1 ? rows.h[1] : rows.h[2]);
    const float* mg = g == 0 ? rows.msg[0] : (g == 1 ? rows.msg[1] : rows.msg[2]);
    const std::size_t row_off = static_cast<std::size_t>(t) * k_h;
    const uint4 ho = norm_pack_row8(hg + row_off, c4_0, c4_0 + 32, lane, warp, pol, red[0]);
    const uint4 mo = norm_pack_row8(mg + row_off, c4_0, c4_0 + 32, lane, warp, pol, red[1]);
    uint16_t* o = gin + static_cast<std::size_t>(row) * 2 * k_h;
    reinterpret_cast<uint4*>(o)[tid] = ho;
    reinterpret_cast<uint4*>(o + k_h)[tid] = mo;
}

__global__ void __launch_bounds__(k_row_t8)
gate_inputs_shared_h_kernel(const GateRows rows, int tokens, uint16_t* __restrict__ gin) {
    __shared__ float red[4][k_row_w8];
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c4_0 = warp * 64 + lane;
    const std::size_t row_off = static_cast<std::size_t>(t) * k_h;
    const std::size_t g_stride = static_cast<std::size_t>(tokens) * 2 * k_h;
    const uint4 ho = norm_pack_row8(rows.h[0] + row_off, c4_0, c4_0 + 32, lane, warp, pol, red[0]);
    uint16_t* o0 = gin + static_cast<std::size_t>(t) * 2 * k_h;
    reinterpret_cast<uint4*>(o0)[tid] = ho;
    reinterpret_cast<uint4*>(o0 + g_stride)[tid] = ho;
    reinterpret_cast<uint4*>(o0 + 2 * g_stride)[tid] = ho;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const uint4 mo =
            norm_pack_row8(rows.msg[g] + row_off, c4_0, c4_0 + 32, lane, warp, pol, red[1 + g]);
        uint16_t* og = gin + static_cast<std::size_t>(g) * g_stride +
                       static_cast<std::size_t>(t) * 2 * k_h + k_h;
        reinterpret_cast<uint4*>(og)[tid] = mo;
    }
}

__device__ __forceinline__ float tanh_fast(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float gate_blend(float h, float msg, float f, float g) {
    return __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanh_fast(f)), h), __fmul_rn(tanh_fast(g), msg));
}

__device__ __forceinline__ float4 gate_blend4(const float* h, const float* msg, const float* f,
                                              const float* gn, std::size_t off, uint64_t pol,
                                              float& ss) {
    const float4 h4 = __ldg(reinterpret_cast<const float4*>(h + off));
    const float4 m4 = ld_f4_stream_first(msg + off, pol);
    const float4 f4 = ld_f4_stream_first(f + off, pol);
    const float4 g4 = ld_f4_stream_first(gn + off, pol);
    const float4 y = make_float4(gate_blend(h4.x, m4.x, f4.x, g4.x),
                                 gate_blend(h4.y, m4.y, f4.y, g4.y),
                                 gate_blend(h4.z, m4.z, f4.z, g4.z),
                                 gate_blend(h4.w, m4.w, f4.w, g4.w));
    ss += y.x * y.x;
    ss += y.y * y.y;
    ss += y.z * y.z;
    ss += y.w * y.w;
    return y;
}

__global__ void __launch_bounds__(k_row_t8)
gate_apply_kernel(const float* __restrict__ h, const float* __restrict__ msg,
                  const float* __restrict__ f, const float* __restrict__ gn,
                  const float* __restrict__ norm_w, uint16_t* __restrict__ out) {
    __shared__ float red[k_row_w8];
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c4_0 = warp * 64 + lane;
    const int c4_1 = c4_0 + 32;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * k_h;

    float ss = 0.0f;
    const float4 y0 = gate_blend4(h, msg, f, gn, row + static_cast<std::size_t>(c4_0) * 4, pol, ss);
    const float4 y1 = gate_blend4(h, msg, f, gn, row + static_cast<std::size_t>(c4_1) * 4, pol, ss);

    ss = warp_reduce_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < k_row_w8; ++w) tot += red[w];
    const float r = rsqrtf(tot * (1.0f / k_h) + k_eps);
    const auto* nw4 = reinterpret_cast<const float4*>(norm_w);
    const float4 w0 = __ldg(nw4 + c4_0);
    const float4 w1 = __ldg(nw4 + c4_1);
    const uint2 p0 = make_uint2(pack_bf16x2(y0.x * r * w0.x, y0.y * r * w0.y),
                                pack_bf16x2(y0.z * r * w0.z, y0.w * r * w0.w));
    const uint2 p1 = make_uint2(pack_bf16x2(y1.x * r * w1.x, y1.y * r * w1.y),
                                pack_bf16x2(y1.z * r * w1.z, y1.w * r * w1.w));
    reinterpret_cast<uint4*>(out + row)[tid] = pack_bf16x4_pair_to_u4(p0, p1, lane);
}

__global__ void widen_kernel(const int32_t* __restrict__ in, int tokens, int64_t* __restrict__ out,
                             int32_t negative_as) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i < tokens) out[i] = in[i] < 0 ? negative_as : in[i];
}

__global__ void __launch_bounds__(k_row_t) put_rows_kernel(const uint16_t* __restrict__ src,
                                                           float* __restrict__ dst) {
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_h + threadIdx.x * 4;
    const uint16_t* s = src + off;
    *reinterpret_cast<float4*>(dst + off) =
        make_float4(bf16_bits_to_f32(s[0]), bf16_bits_to_f32(s[1]),
                    bf16_bits_to_f32(s[2]), bf16_bits_to_f32(s[3]));
}

__global__ void __launch_bounds__(256)
cast_bf16_to_f32_kernel(const uint16_t* __restrict__ src, std::size_t elems,
                        float* __restrict__ dst) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < elems) dst[idx] = bf16_bits_to_f32(src[idx]);
}

__global__ void __launch_bounds__(k_row_t) tap_kernel(const float* __restrict__ x,
                                                      uint16_t* __restrict__ out, int64_t stride) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const float4 v = *reinterpret_cast<const float4*>(x + static_cast<std::size_t>(t) * k_h + c);
    store_bf16x4(out + static_cast<std::size_t>(t) * stride + c, v.x, v.y, v.z, v.w);
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256) head_logits_kernel(const uint16_t* __restrict__ x,
                                                          weights::Dense w,
                                                          float* __restrict__ out) {
    using Tile = WeightTile<Fmt>;
    __shared__ uint32_t xs[k_h / 2];
    for (int i = static_cast<int>(threadIdx.x); i < k_h / 2; i += 256) {
        xs[i] = reinterpret_cast<const uint32_t*>(x)[i];
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= w.rows) return;
    const int phys_row = w.row_map ? __ldg(w.row_map + row) : row;
    const float rscale = Tile::load_row_scale(w, phys_row);

    float acc = 0.0f;
    for (int col = lane * 8; col < k_h; col += 256) {
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, col / Tile::k_block_k);
        const uint32_t xb[4] = {xs[col / 2 + 0], xs[col / 2 + 1], xs[col / 2 + 2], xs[col / 2 + 3]};
        if constexpr (Fmt == weights::DenseFormat::fp8 || Fmt == weights::DenseFormat::int8) {
            float wf[8];
            Tile::decode8_f32(st, col % Tile::k_block_k, wf);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(round_bf16(wf[2 * j + 0] * rscale), bf16_lo_to_f32(xb[j]), acc);
                acc = fmaf(round_bf16(wf[2 * j + 1] * rscale), bf16_hi_to_f32(xb[j]), acc);
            }
        } else {
            acc += Tile::dot8(st, col % Tile::k_block_k, xb);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = tanhf(round_bf16(acc) * (1.0f / 30.0f)) * 30.0f;
}

constexpr int k_wproj_k_col = 6552;
constexpr int k_wproj_v_col = 7576;
constexpr int k_wproj_k_dyn_col = 8600;
constexpr int k_wproj_v_dyn_col = 8632;

template <bool IsFp8>
__device__ __forceinline__ uint4 pack_act_8bit_u4(const float (&f0)[8], const float (&f1)[8],
                                                  float inv_s) {
    if constexpr (IsFp8) {
        return make_uint4(
            fp8x::f32x4_to_e4m3x4(f0[0] * inv_s, f0[1] * inv_s, f0[2] * inv_s, f0[3] * inv_s),
            fp8x::f32x4_to_e4m3x4(f0[4] * inv_s, f0[5] * inv_s, f0[6] * inv_s, f0[7] * inv_s),
            fp8x::f32x4_to_e4m3x4(f1[0] * inv_s, f1[1] * inv_s, f1[2] * inv_s, f1[3] * inv_s),
            fp8x::f32x4_to_e4m3x4(f1[4] * inv_s, f1[5] * inv_s, f1[6] * inv_s, f1[7] * inv_s));
    }
    return make_uint4(f32x4_to_i8x4(f0[0], f0[1], f0[2], f0[3], inv_s),
                      f32x4_to_i8x4(f0[4], f0[5], f0[6], f0[7], inv_s),
                      f32x4_to_i8x4(f1[0], f1[1], f1[2], f1[3], inv_s),
                      f32x4_to_i8x4(f1[4], f1[5], f1[6], f1[7], inv_s));
}

__device__ __forceinline__ uint4 pack_scaled_bf16x8_u4(const float (&f)[8], float rs, float4 cs0,
                                                       float4 cs1) {
    return make_uint4(pack_bf16x2(f[0] * (rs * cs0.x), f[1] * (rs * cs0.y)),
                      pack_bf16x2(f[2] * (rs * cs0.z), f[3] * (rs * cs0.w)),
                      pack_bf16x2(f[4] * (rs * cs1.x), f[5] * (rs * cs1.y)),
                      pack_bf16x2(f[6] * (rs * cs1.z), f[7] * (rs * cs1.w)));
}

template <bool IsFp8>
__device__ __forceinline__ void act_8bit_scales(float amax, float& s, float& inv_s) {
    constexpr float k_qmax = IsFp8 ? 448.0f : 127.0f;
    const bool valid = (amax > 1e-30f) && isfinite(amax);
    s = valid ? (amax * (1.0f / k_qmax)) : 0.0f;
    inv_s = valid ? (k_qmax / amax) : 0.0f;
}

template <bool IsFp8>
__global__ void __launch_bounds__(64)
quantize_act_8bit_small_kernel(const uint16_t* __restrict__ x, int slots, int slot_rows,
                               int slot_stride, int cols, uint4* __restrict__ out_u4,
                               float* __restrict__ scales) {
    constexpr int k_lanes = 16;
    constexpr int k_rows_per_cta = 64 / k_lanes;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (k_lanes - 1);
    const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + (tid >> 4);
    const int total_out = slots * slot_stride;
    if (out_row >= total_out) return;

    const int cols16 = cols >> 4;
    uint4* qr = out_u4 + static_cast<std::size_t>(out_row) * cols16;
    const int slot = slots == 1 ? 0 : (out_row / slot_stride);
    const int local_r = slots == 1 ? out_row : (out_row - slot * slot_stride);
    if (local_r >= slot_rows) {
        if (lane == 0) scales[out_row] = 0.0f;
        if (lane < cols16) qr[lane] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint64_t pol = l2::policy<l2::Evict::first>();
    const int src_row = slot * slot_rows + local_r;
    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(src_row) * cols);
    float f0[8], f1[8];
    float amax = 0.0f;
    if (lane < cols16) {
        const uint4 v0 = ld_u4_l2_first(xr + 2 * lane, pol);
        const uint4 v1 = ld_u4_l2_first(xr + 2 * lane + 1, pol);
        unpack_bf16x8(v0, f0);
        unpack_bf16x8(v1, f1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            amax = fmaxf(amax, fabsf(f0[j]));
            amax = fmaxf(amax, fabsf(f1[j]));
        }
    }
    const uint32_t mask = 0xFFFFu << (tid & 16);
#pragma unroll
    for (int off = k_lanes / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    }

    float s = 0.0f;
    float inv_s = 0.0f;
    act_8bit_scales<IsFp8>(amax, s, inv_s);
    if (lane == 0) scales[out_row] = s;
    if (lane >= cols16) return;

    qr[lane] = pack_act_8bit_u4<IsFp8>(f0, f1, inv_s);
}

template <bool IsFp8, int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
quantize_act_8bit_fast_kernel(const uint16_t* __restrict__ x, int slots, int slot_rows,
                              int slot_stride, int cols, uint4* __restrict__ out_u4,
                              float* __restrict__ scales) {
    constexpr int k_warps = BlockThreads / 32;
    __shared__ float red[k_warps];
    const int out_row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int cols16 = cols >> 4;
    uint4* qr = out_u4 + static_cast<std::size_t>(out_row) * cols16;
    const int slot = slots == 1 ? 0 : (out_row / slot_stride);
    const int local_r = slots == 1 ? out_row : (out_row - slot * slot_stride);
    if (local_r >= slot_rows) {
        if (tid == 0) scales[out_row] = 0.0f;
        if (tid < cols16) qr[tid] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint64_t pol = l2::policy<l2::Evict::first>();
    const int src_row = slot * slot_rows + local_r;
    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(src_row) * cols);
    float f0[8], f1[8];
    float amax = 0.0f;
    if (tid < cols16) {
        const uint4 v0 = ld_u4_l2_first(xr + 2 * tid, pol);
        const uint4 v1 = ld_u4_l2_first(xr + 2 * tid + 1, pol);
        unpack_bf16x8(v0, f0);
        unpack_bf16x8(v1, f1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            amax = fmaxf(amax, fabsf(f0[j]));
            amax = fmaxf(amax, fabsf(f1[j]));
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    amax = warp_reduce_max(amax);
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    float row_max = 0.0f;
#pragma unroll
    for (int w = 0; w < k_warps; ++w) row_max = fmaxf(row_max, red[w]);

    float s = 0.0f;
    float inv_s = 0.0f;
    act_8bit_scales<IsFp8>(row_max, s, inv_s);
    if (tid == 0) scales[out_row] = s;
    if (tid >= cols16) return;

    qr[tid] = pack_act_8bit_u4<IsFp8>(f0, f1, inv_s);
}

template <bool IsFp8>
__global__ void __launch_bounds__(256)
quantize_act_8bit_kernel(const uint16_t* __restrict__ x, int slots, int slot_rows, int slot_stride,
                         int cols, uint4* __restrict__ out_u4, float* __restrict__ scales) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_row = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    const int total_out = slots * slot_stride;
    if (out_row >= total_out) return;

    const int cols16 = cols >> 4;
    uint4* qr = out_u4 + static_cast<std::size_t>(out_row) * cols16;
    const int slot = slots == 1 ? 0 : (out_row / slot_stride);
    const int local_r = slots == 1 ? out_row : (out_row - slot * slot_stride);
    if (local_r >= slot_rows) {
        if (lane == 0) scales[out_row] = 0.0f;
        for (int i = lane; i < cols16; i += 32) qr[i] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const int src_row = slot * slot_rows + local_r;
    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(src_row) * cols);
    const int cols8 = cols >> 3;
    float amax = 0.0f;
    for (int i = lane; i < cols8; i += 32) {
        const uint4 v = __ldg(xr + i);
        float f[8];
        unpack_bf16x8(v, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    amax = warp_reduce_max(amax);
    float s = 0.0f;
    float inv_s = 0.0f;
    act_8bit_scales<IsFp8>(amax, s, inv_s);
    if (lane == 0) scales[out_row] = s;

    for (int i = lane; i < cols16; i += 32) {
        const uint4 v0 = __ldg(xr + 2 * i);
        const uint4 v1 = __ldg(xr + 2 * i + 1);
        float f0[8], f1[8];
        unpack_bf16x8(v0, f0);
        unpack_bf16x8(v1, f1);
        qr[i] = pack_act_8bit_u4<IsFp8>(f0, f1, inv_s);
    }
}

template <int BlockX, int RowsPerThread>
__global__ void __launch_bounds__(BlockX)
scale_bf16_multirow_kernel(const uint16_t* __restrict__ src, int src_ld, uint16_t* __restrict__ dst,
                           int dst_ld, const float* __restrict__ row_scales,
                           const float* __restrict__ col_scales, int rows, int cols8) {
    const int c8 = static_cast<int>(blockIdx.x) * BlockX + static_cast<int>(threadIdx.x);
    if (c8 >= cols8) return;
    const auto* cs4 = reinterpret_cast<const float4*>(col_scales);
    const float4 cs0 = __ldg(cs4 + 2 * c8);
    const float4 cs1 = __ldg(cs4 + 2 * c8 + 1);
    const int r_base = static_cast<int>(blockIdx.y) * RowsPerThread;
#pragma unroll
    for (int i = 0; i < RowsPerThread; ++i) {
        const int r = r_base + i;
        if (r >= rows) break;
        const float rs = __ldg(row_scales + r);
        const uint4* sp = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(r) * src_ld) + c8;
        uint4* dp = reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(r) * dst_ld) + c8;
        float f[8];
        unpack_bf16x8(*sp, f);
        *dp = pack_scaled_bf16x8_u4(f, rs, cs0, cs1);
    }
}

template <bool Wproj>
__global__ void __launch_bounds__(128)
scale_bf16_kernel(const uint16_t* __restrict__ src, int src_ld, uint16_t* __restrict__ dst,
                  int dst_ld, const float* __restrict__ row_scales, int row_stride,
                  const float* __restrict__ col_scales, int cols8) {
    const int c8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (c8 >= cols8) return;
    const int r = static_cast<int>(blockIdx.y);
    int slot = 0;
    if constexpr (Wproj) {
        const int col = c8 << 3;
        slot = col < k_wproj_k_col
                   ? 0
                   : (col < k_wproj_v_col ? 1
                                          : (col < k_wproj_k_dyn_col
                                                 ? 2
                                                 : (col < k_wproj_v_dyn_col ? 1 : 2)));
    }
    const float rs = __ldg(row_scales + static_cast<std::size_t>(slot) * row_stride + r);
    const auto* cs4 = reinterpret_cast<const float4*>(col_scales);
    const float4 cs0 = __ldg(cs4 + 2 * c8);
    const float4 cs1 = __ldg(cs4 + 2 * c8 + 1);
    const uint4* sp = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(r) * src_ld) + c8;
    uint4* dp = reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(r) * dst_ld) + c8;
    float f[8];
    unpack_bf16x8(*sp, f);
    *dp = pack_scaled_bf16x8_u4(f, rs, cs0, cs1);
}

__global__ void __launch_bounds__(256)
scale_bf16_unpad_scalar_kernel(const uint16_t* __restrict__ src, int src_ld,
                               uint16_t* __restrict__ dst, int dst_ld,
                               const float* __restrict__ row_scales,
                               const float* __restrict__ col_scales, int rows, int cols) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows || c >= cols) return;
    const float rs = __ldg(row_scales + r);
    const float cs = __ldg(col_scales + c);
    const float v = bf16_bits_to_f32(src[static_cast<std::size_t>(r) * src_ld + c]);
    dst[static_cast<std::size_t>(r) * dst_ld + c] = f32_to_bf16_bits(v * (rs * cs));
}

template <bool IsFp8>
void launch_quantize_act_8bit(const uint16_t* x, int slots, int slot_rows, int slot_stride,
                              int cols, uint4* out_u4, float* out_scales, Stream stream) {
    const int total_out = slots * slot_stride;
    const int cols16 = cols >> 4;
    if (cols16 <= 16) {
        quantize_act_8bit_small_kernel<IsFp8>
            <<<static_cast<unsigned>((total_out + 3) / 4), 64, 0, stream>>>(
                x, slots, slot_rows, slot_stride, cols, out_u4, out_scales);
    } else if (cols16 <= 128) {
        quantize_act_8bit_fast_kernel<IsFp8, 128><<<static_cast<unsigned>(total_out), 128, 0, stream>>>(
            x, slots, slot_rows, slot_stride, cols, out_u4, out_scales);
    } else if (cols16 <= 160) {
        quantize_act_8bit_fast_kernel<IsFp8, 160><<<static_cast<unsigned>(total_out), 160, 0, stream>>>(
            x, slots, slot_rows, slot_stride, cols, out_u4, out_scales);
    } else if (cols16 <= 192) {
        quantize_act_8bit_fast_kernel<IsFp8, 192><<<static_cast<unsigned>(total_out), 192, 0, stream>>>(
            x, slots, slot_rows, slot_stride, cols, out_u4, out_scales);
    } else if (cols16 <= 256) {
        quantize_act_8bit_fast_kernel<IsFp8, 256><<<static_cast<unsigned>(total_out), 256, 0, stream>>>(
            x, slots, slot_rows, slot_stride, cols, out_u4, out_scales);
    } else if (cols16 <= 512) {
        quantize_act_8bit_fast_kernel<IsFp8, 512><<<static_cast<unsigned>(total_out), 512, 0, stream>>>(
            x, slots, slot_rows, slot_stride, cols, out_u4, out_scales);
    } else {
        quantize_act_8bit_kernel<IsFp8><<<static_cast<unsigned>((total_out + 7) / 8), 256, 0, stream>>>(
            x, slots, slot_rows, slot_stride, cols, out_u4, out_scales);
    }
}

__device__ __forceinline__ std::size_t mxfp8_sf_swizzle_idx(int r, int k_blk, int k_sf_tiles) {
    const int r_tile = r >> 7;
    const int r_in = r & 127;
    const int k_tile = k_blk >> 2;
    const int k_in = k_blk & 3;
    const int sub_r = r_in & 31;
    const int grp4 = r_in >> 5;
    return (static_cast<std::size_t>(r_tile) * static_cast<std::size_t>(k_sf_tiles) +
            static_cast<std::size_t>(k_tile)) *
               512u +
           static_cast<std::size_t>(sub_r * 16 + grp4 * 4 + k_in);
}

__global__ void __launch_bounds__(256)
quantize_mxfp8_rows_kernel(const uint16_t* __restrict__ x_bf16, int rows, int rows_pad, int cols,
                           uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_scales_linear,
                           uint8_t* __restrict__ out_scales_swz) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sub = tid & 3;
    const int n_blks = cols >> 5;
    const int k_sf_tiles = (n_blks + 3) >> 2;
    const int n_blks_pad = k_sf_tiles << 2;
    const int kb = static_cast<int>(blockIdx.y) * 64 + (tid >> 2);
    const int r = static_cast<int>(blockIdx.x);
    if (kb >= n_blks_pad) return;

    if (r >= rows) {
        if (r < rows_pad && kb < n_blks) {
            const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                                     static_cast<std::size_t>(kb) * 32u +
                                     static_cast<std::size_t>(sub) * 8u;
            *reinterpret_cast<uint2*>(out_fp8 + base) = make_uint2(0u, 0u);
            if (out_scales_linear != nullptr && sub == 0) {
                out_scales_linear[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blks) +
                                  static_cast<std::size_t>(kb)] = 0x7Fu;
            }
        }
        if (out_scales_swz != nullptr && sub == 0) {
            out_scales_swz[mxfp8_sf_swizzle_idx(r, kb, k_sf_tiles)] = 0x7Fu;
        }
        return;
    }
    if (kb >= n_blks) {
        if (out_scales_swz != nullptr && sub == 0) {
            out_scales_swz[mxfp8_sf_swizzle_idx(r, kb, k_sf_tiles)] = 0x7Fu;
        }
        return;
    }

    const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                             static_cast<std::size_t>(kb) * 32u +
                             static_cast<std::size_t>(sub) * 8u;
    const uint4 raw = *reinterpret_cast<const uint4*>(x_bf16 + base);
    float v[8];
    unpack_bf16x8(raw, v);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = isfinite(v[i]) ? v[i] : 0.0f;
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const unsigned group_mask = 0xFu << ((tid & 31) & ~3);
    amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 2));

    uint8_t ue8m0 = 0x7Fu;
    float inv = 0.0f;
    fp8x::amax_to_ue8m0(amax, ue8m0, inv);

    const uint32_t p0 = fp8x::f32x4_to_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    const uint32_t p1 = fp8x::f32x4_to_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    *reinterpret_cast<uint2*>(out_fp8 + base) = make_uint2(p0, p1);
    if (sub == 0) {
        if (out_scales_linear != nullptr) {
            out_scales_linear[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_blks) +
                              static_cast<std::size_t>(kb)] = ue8m0;
        }
        if (out_scales_swz != nullptr) {
            out_scales_swz[mxfp8_sf_swizzle_idx(r, kb, k_sf_tiles)] = ue8m0;
        }
    }
}

}  // namespace

void rms_norm(const float* x, const float* norm_w, int rows, int cols, void* out_bf16,
              float* out_f32, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && x && (out_bf16 || out_f32),
                 "dense::rms_norm: invalid argument");
    if (rows == 0) return;
    rms_norm_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        x, norm_w, cols, static_cast<uint16_t*>(out_bf16), out_f32);
    CUDA_CHECK(cudaGetLastError());
}

void static_conv(const void* x_bf16, int ld, int tokens, int cols, const float* w,
                 const float* state, float* out, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && cols > 0 && ld >= cols && x_bf16 && w && state && out,
                 "dense::static_conv: invalid argument");
    if (tokens == 0) return;
    const dim3 grid(static_cast<unsigned>((cols + 255) / 256),
                    static_cast<unsigned>((tokens + k_conv_rows - 1) / k_conv_rows));
    static_conv_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), ld, tokens, cols, w, state, out);
    CUDA_CHECK(cudaGetLastError());
}

void conv_state_update(float* state, const void* x_bf16, int ld, int tokens, int cols,
                       Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && cols > 0 && ld >= cols && state && x_bf16,
                 "dense::conv_state_update: invalid argument");
    if (tokens == 0) return;
    conv_state_kernel<<<static_cast<unsigned>((cols + 127) / 128), 128, 0, stream>>>(
        state, static_cast<const uint16_t*>(x_bf16), ld, tokens, cols);
    CUDA_CHECK(cudaGetLastError());
}

void static_conv_slots(const void* x_bf16, int ld, int cols, const float* w, float* state_base,
                       int64_t state_slot_stride_elems, const SlotInput* slots_dev,
                       int bucket_slots, bool update_state, float* out, Stream stream) {
    if (bucket_slots <= 0) return;
    SEPPIA_CHECK(cols > 0 && ld >= cols && x_bf16 && w && state_base && slots_dev && out,
                 "dense::static_conv_slots: invalid argument");
    const dim3 grid(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(bucket_slots));
    static_conv_slots_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), ld, cols, w, state_base, state_slot_stride_elems,
        slots_dev, update_state, out);
    CUDA_CHECK(cudaGetLastError());
}

void conv_state_commit_slots(const void* x_bf16, int ld, int cols, float* state_base,
                             int64_t state_slot_stride_elems, const SlotInput* slots_dev,
                             const int32_t* slot_accepted_dev, int bucket_slots, Stream stream) {
    if (bucket_slots <= 0) return;
    SEPPIA_CHECK(cols > 0 && ld >= cols && x_bf16 && state_base && slots_dev && slot_accepted_dev,
                 "dense::conv_state_commit_slots: invalid argument");
    const dim3 grid(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(bucket_slots));
    conv_state_commit_slots_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), ld, cols, state_base, state_slot_stride_elems,
        slots_dev, slot_accepted_dev);
    CUDA_CHECK(cudaGetLastError());
}

void gate_inputs(const GateRows& rows, int num_gates, int tokens, void* gin_bf16, Stream stream) {
    SEPPIA_CHECK(num_gates >= 1 && num_gates <= k_max_gates && tokens >= 0 && gin_bf16,
                 "dense::gate_inputs: invalid argument");
    if (tokens == 0) return;
    auto* gin = static_cast<uint16_t*>(gin_bf16);
    if (num_gates == 3 && rows.h[1] == rows.h[0] && rows.h[2] == rows.h[0]) {
        gate_inputs_shared_h_kernel<<<static_cast<unsigned>(tokens), k_row_t8, 0, stream>>>(
            rows, tokens, gin);
    } else {
        gate_inputs_kernel<<<static_cast<unsigned>(num_gates * tokens), k_row_t8, 0, stream>>>(
            rows, tokens, gin);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gate_apply(const float* h, const float* msg, const float* f, const float* g,
                const float* norm_w, int tokens, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && h && msg && f && g && norm_w && out_bf16,
                 "dense::gate_apply: invalid argument");
    if (tokens == 0) return;
    gate_apply_kernel<<<static_cast<unsigned>(tokens), k_row_t8, 0, stream>>>(
        h, msg, f, g, norm_w, static_cast<uint16_t*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void block_residual_prefill(const Mix& args, Stream stream) {
    gpu::Paths paths{};
    paths.pdl = gpu::PdlMode::off;
    mix(args, paths, stream);
}

void widen_ids(const int32_t* in, int tokens, int64_t* out, int32_t negative_as, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && in && out, "dense::widen_ids: invalid argument");
    if (tokens == 0) return;
    widen_kernel<<<static_cast<unsigned>((tokens + 255) / 256), 256, 0, stream>>>(
        in, tokens, out, negative_as);
    CUDA_CHECK(cudaGetLastError());
}

void put_rows(const void* src_bf16, int count, float* dst, Stream stream) {
    SEPPIA_CHECK(count >= 0 && (count == 0 || (src_bf16 && dst)),
                 "dense::put_rows: invalid argument");
    if (count == 0) return;
    put_rows_kernel<<<static_cast<unsigned>(count), k_row_t, 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), dst);
    CUDA_CHECK(cudaGetLastError());
}

void cast_bf16_to_f32(const void* src_bf16, std::size_t elems, float* dst, Stream stream) {
    if (elems == 0) return;
    SEPPIA_CHECK(src_bf16 && dst, "dense::cast_bf16_to_f32: null pointer");
    const unsigned grid = static_cast<unsigned>((elems + 255u) / 256u);
    cast_bf16_to_f32_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), elems, dst);
    CUDA_CHECK(cudaGetLastError());
}

void store_tap(const float* x, int tokens, void* out_bf16, int64_t out_stride, Stream stream) {
    SEPPIA_CHECK(tokens >= 0 && x && out_bf16 && out_stride >= k_h,
                 "dense::store_tap: invalid argument");
    if (tokens == 0) return;
    tap_kernel<<<static_cast<unsigned>(tokens), k_row_t, 0, stream>>>(
        x, static_cast<uint16_t*>(out_bf16), out_stride);
    CUDA_CHECK(cudaGetLastError());
}

void head_logits(const void* x_bf16, const weights::Dense& w, float* out, Stream stream) {
    SEPPIA_CHECK(x_bf16 && w.data && w.rows > 0 && w.cols == k_h && out,
                 "dense::head_logits: invalid argument");
    const auto* xs = static_cast<const uint16_t*>(x_bf16);
    const unsigned grid = static_cast<unsigned>((w.rows + 7) / 8);
    auto launch = [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        if constexpr (k_fmt == weights::DenseFormat::fp8 || k_fmt == weights::DenseFormat::int8) {
            SEPPIA_CHECK(w.scales != nullptr, "dense::head_logits: scales required");
        } else if constexpr (k_fmt == weights::DenseFormat::int4) {
            SEPPIA_CHECK(w.group_elems == 128 && w.scales != nullptr,
                         "dense::head_logits int4: requires group_elems == 128");
        }
        head_logits_kernel<k_fmt><<<grid, 256, 0, stream>>>(xs, w, out);
    };
    dispatch_dense_format(w.format, "dense::head_logits: unsupported format", launch);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_act_fp8(const void* x_bf16, int rows, int cols, void* out_fp8, float* out_scales,
                      Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0),
                 "dense::quantize_act_fp8: cols must be a multiple of 16");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 && out_fp8 && out_scales, "dense::quantize_act_fp8: null pointer");
    launch_quantize_act_8bit<true>(static_cast<const uint16_t*>(x_bf16), 1, rows, rows, cols,
                                   static_cast<uint4*>(out_fp8), out_scales, stream);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_mxfp8_rows(const void* x_bf16, int rows, int rows_pad, int cols, uint8_t* out_fp8,
                         uint8_t* out_scales_linear, uint8_t* out_scales_swz, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && rows_pad >= rows && cols > 0 && (cols % 32 == 0),
                 "dense::quantize_mxfp8_rows: invalid shape");
    if (rows == 0 && rows_pad == 0) return;
    SEPPIA_CHECK(x_bf16 && out_fp8 && (out_scales_linear != nullptr || out_scales_swz != nullptr),
                 "dense::quantize_mxfp8_rows: null pointer");
    const int n_blks = cols >> 5;
    const int n_blks_pad = (out_scales_swz != nullptr) ? ((n_blks + 3) & ~3) : n_blks;
    const int grid_rows = (out_scales_swz != nullptr) ? ((rows_pad + 127) & ~127) : rows_pad;
    const dim3 grid(static_cast<unsigned>(grid_rows),
                    static_cast<unsigned>((n_blks_pad + 63) / 64));
    quantize_mxfp8_rows_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), rows, rows_pad, cols, out_fp8, out_scales_linear,
        out_scales_swz);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_act_int8(const void* x_bf16, int slots, int slot_rows, int slot_stride, int cols,
                       int8_t* out_i8, float* out_scales, Stream stream) {
    SEPPIA_CHECK(slots >= 1 && slot_rows >= 0 && slot_stride >= slot_rows && cols > 0 &&
                     (cols % 16 == 0),
                 "dense::quantize_act_int8: invalid layout");
    const int total_out = slots * slot_stride;
    if (total_out == 0) return;
    SEPPIA_CHECK(x_bf16 && out_i8 && out_scales, "dense::quantize_act_int8: null pointer");
    launch_quantize_act_8bit<false>(static_cast<const uint16_t*>(x_bf16), slots, slot_rows,
                                    slot_stride, cols, reinterpret_cast<uint4*>(out_i8), out_scales,
                                    stream);
    CUDA_CHECK(cudaGetLastError());
}

void scale_bf16_unpad(const void* src, int src_ld, void* dst, int dst_ld, const float* row_scales,
                      const float* col_scales, int rows, int cols, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols >= 0 && src_ld >= cols && dst_ld >= cols,
                 "dense::scale_bf16_unpad: invalid shape");
    if (rows == 0 || cols == 0) return;
    SEPPIA_CHECK(src && dst && row_scales && col_scales, "dense::scale_bf16_unpad: null pointer");
    const auto* s_u16 = static_cast<const uint16_t*>(src);
    auto* d_u16 = static_cast<uint16_t*>(dst);
    const bool vec_ok = (cols % 8 == 0) && (src_ld % 8 == 0) && (dst_ld % 8 == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(col_scales) & 15u) == 0u);
    if (!vec_ok) {
        const dim3 grid(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(rows));
        scale_bf16_unpad_scalar_kernel<<<grid, 256, 0, stream>>>(
            s_u16, src_ld, d_u16, dst_ld, row_scales, col_scales, rows, cols);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int cols8 = cols >> 3;
    if (rows >= 64 && cols8 > 64) {
        constexpr int k_bx = 128;
        constexpr int k_rows_per_t = 4;
        const dim3 grid(static_cast<unsigned>((cols8 + k_bx - 1) / k_bx),
                        static_cast<unsigned>((rows + k_rows_per_t - 1) / k_rows_per_t));
        scale_bf16_multirow_kernel<k_bx, k_rows_per_t>
            <<<grid, k_bx, 0, stream>>>(s_u16, src_ld, d_u16, dst_ld, row_scales, col_scales, rows,
                                        cols8);
    } else {
        const dim3 grid(static_cast<unsigned>((cols8 + 127) / 128), static_cast<unsigned>(rows));
        scale_bf16_kernel<false><<<grid, 128, 0, stream>>>(
            s_u16, src_ld, d_u16, dst_ld, row_scales, 0, col_scales, cols8);
    }
    CUDA_CHECK(cudaGetLastError());
}

void scale_bf16_rows_cols(void* y_bf16, int ldy, const float* row_scales, const float* col_scales,
                          int rows, int cols, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols >= 0 && (cols % 8 == 0) && (ldy % 8 == 0) && ldy >= cols,
                 "dense::scale_bf16_rows_cols: invalid shape");
    scale_bf16_unpad(y_bf16, ldy, y_bf16, ldy, row_scales, col_scales, rows, cols, stream);
}

void scale_wproj_bf16(void* proj_bf16, int ldy, const float* row_scales, int row_stride,
                      const float* col_scales, int rows, int cols, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols >= 0 && (cols % 8 == 0) && (ldy % 8 == 0) && ldy >= cols &&
                     row_stride >= rows,
                 "dense::scale_wproj_bf16: invalid shape");
    if (rows == 0 || cols == 0) return;
    SEPPIA_CHECK(proj_bf16 && row_scales && col_scales, "dense::scale_wproj_bf16: null pointer");
    const int cols8 = cols >> 3;
    const dim3 grid(static_cast<unsigned>((cols8 + 127) / 128), static_cast<unsigned>(rows));
    auto* p_u16 = static_cast<uint16_t*>(proj_bf16);
    scale_bf16_kernel<true><<<grid, 128, 0, stream>>>(
        p_u16, ldy, p_u16, ldy, row_scales, row_stride, col_scales, cols8);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
