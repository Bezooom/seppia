#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/moe/moe_device.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

constexpr int k_threads = 256;
constexpr int k_warps = k_threads / 32;
constexpr int k_b_group = 8;
constexpr int k_b_rows_per_block = k_threads / k_b_group;
constexpr int k_z_tile = 256;

__device__ __forceinline__ float dot_bf16_vec(const uint16_t* __restrict__ a_row,
                                              const uint16_t* __restrict__ x_row, int cols,
                                              int tid) {
    float acc = 0.0f;
    const int n8 = cols >> 3;
    const auto* a4 = reinterpret_cast<const uint4*>(a_row);
    const auto* x4 = reinterpret_cast<const uint4*>(x_row);
    for (int i = tid; i < n8; i += k_threads) {
        const uint4 av = __ldg(a4 + i);
        const uint4 xv = __ldg(x4 + i);
        acc = fmaf(bf16_lo_to_f32(av.x), bf16_lo_to_f32(xv.x), acc);
        acc = fmaf(bf16_hi_to_f32(av.x), bf16_hi_to_f32(xv.x), acc);
        acc = fmaf(bf16_lo_to_f32(av.y), bf16_lo_to_f32(xv.y), acc);
        acc = fmaf(bf16_hi_to_f32(av.y), bf16_hi_to_f32(xv.y), acc);
        acc = fmaf(bf16_lo_to_f32(av.z), bf16_lo_to_f32(xv.z), acc);
        acc = fmaf(bf16_hi_to_f32(av.z), bf16_hi_to_f32(xv.z), acc);
        acc = fmaf(bf16_lo_to_f32(av.w), bf16_lo_to_f32(xv.w), acc);
        acc = fmaf(bf16_hi_to_f32(av.w), bf16_hi_to_f32(xv.w), acc);
    }
    const int tail_start = n8 << 3;
    for (int c = tail_start + tid; c < cols; c += k_threads) {
        acc = fmaf(bf16_bits_to_f32(__ldg(a_row + c)), bf16_bits_to_f32(__ldg(x_row + c)), acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_b_row_chunk(const uint16_t* __restrict__ b_ptr,
                                                 const float* __restrict__ sh_z, int r_end,
                                                 int lane8, bool vec8) {
    float acc = 0.0f;
    if (vec8) {
        const int n8 = r_end >> 3;
        const auto* b4 = reinterpret_cast<const uint4*>(b_ptr);
        for (int v = lane8; v < n8; v += k_b_group) {
            const uint4 bv = __ldg(b4 + v);
            const int k0 = v << 3;
            acc = fmaf(bf16_lo_to_f32(bv.x), sh_z[k0 + 0], acc);
            acc = fmaf(bf16_hi_to_f32(bv.x), sh_z[k0 + 1], acc);
            acc = fmaf(bf16_lo_to_f32(bv.y), sh_z[k0 + 2], acc);
            acc = fmaf(bf16_hi_to_f32(bv.y), sh_z[k0 + 3], acc);
            acc = fmaf(bf16_lo_to_f32(bv.z), sh_z[k0 + 4], acc);
            acc = fmaf(bf16_hi_to_f32(bv.z), sh_z[k0 + 5], acc);
            acc = fmaf(bf16_lo_to_f32(bv.w), sh_z[k0 + 6], acc);
            acc = fmaf(bf16_hi_to_f32(bv.w), sh_z[k0 + 7], acc);
        }
    } else {
        for (int k = lane8; k < r_end; k += k_b_group) {
            acc = fmaf(bf16_bits_to_f32(__ldg(b_ptr + k)), sh_z[k], acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float reduce_group8(float v) {
#pragma unroll
    for (int off = k_b_group >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float reduce_block_f32(float v, float (&sh)[k_warps]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp != 0) return 0.0f;
    float s = lane < k_warps ? sh[lane] : 0.0f;
#pragma unroll
    for (int off = k_warps >> 1; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    }
    return s;
}

__global__ void __launch_bounds__(k_threads)
proj_a_shared_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ a, int cols,
                     int rank, float* __restrict__ z) {
    __shared__ float sh[k_warps];
    const int r = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const uint16_t* x_row = x + static_cast<std::size_t>(tok) * cols;
    const uint16_t* a_row = a + static_cast<std::size_t>(r) * cols;
    const float sum =
        reduce_block_f32(dot_bf16_vec(a_row, x_row, cols, static_cast<int>(threadIdx.x)), sh);
    if (threadIdx.x == 0) z[static_cast<std::size_t>(tok) * rank + r] = sum;
}

__global__ void __launch_bounds__(k_threads)
proj_a_dual_shared_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ a0,
                          const uint16_t* __restrict__ a1, int cols, int rank, int tokens,
                          float* __restrict__ z0, float* __restrict__ z1) {
    __shared__ float sh[k_warps];
    const int r = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const bool is_second = (blockIdx.z != 0);
    const uint16_t* a = is_second ? a1 : a0;
    float* z = is_second ? z1 : z0;
    const uint16_t* x_row = x + static_cast<std::size_t>(tok) * cols;
    const uint16_t* a_row = a + static_cast<std::size_t>(r) * cols;
    const float sum =
        reduce_block_f32(dot_bf16_vec(a_row, x_row, cols, static_cast<int>(threadIdx.x)), sh);
    if (threadIdx.x == 0 && tok < tokens) z[static_cast<std::size_t>(tok) * rank + r] = sum;
}

template <bool k_routed, bool k_per_slot_x>
__global__ void __launch_bounds__(k_threads)
proj_a_expert_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                     const int32_t* __restrict__ pair_token,
                     const int32_t* __restrict__ pair_dst, const uint16_t* __restrict__ a,
                     int a_experts, int cols, int rank, int top_k, float* __restrict__ z) {
    __shared__ float sh[k_warps];
    const int r = static_cast<int>(blockIdx.x);
    const int pos = static_cast<int>(blockIdx.y);
    const int x_idx =
        k_per_slot_x ? pos : (k_routed ? __ldg(pair_token + pos) : (pos / top_k));
    const int e =
        (a_experts == 1) ? 0 : __ldg(idx + (k_routed ? __ldg(pair_dst + pos) : pos));
    const uint16_t* x_row = x + static_cast<std::size_t>(x_idx) * cols;
    const uint16_t* a_row = a + (static_cast<std::size_t>(e) * rank + r) * cols;
    const float sum =
        reduce_block_f32(dot_bf16_vec(a_row, x_row, cols, static_cast<int>(threadIdx.x)), sh);
    if (threadIdx.x == 0) z[static_cast<std::size_t>(pos) * rank + r] = sum;
}

template <bool k_routed>
__global__ void __launch_bounds__(k_threads)
proj_b_gu_dual_kernel(const float* __restrict__ z1, const float* __restrict__ z3,
                      const int32_t* __restrict__ idx, const int32_t* __restrict__ pair_token,
                      const int32_t* __restrict__ pair_dst, const uint16_t* __restrict__ b1,
                      const uint16_t* __restrict__ b3, int b1_experts, int b3_experts, int inter,
                      int rank, int top_k, float scale1, float scale3,
                      float2* __restrict__ delta_gu) {
    __shared__ float sh_z1[k_z_tile];
    __shared__ float sh_z3[k_z_tile];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_local = tid / k_b_group;
    const int lane8 = tid & (k_b_group - 1);
    const int col = static_cast<int>(blockIdx.x) * k_b_rows_per_block + row_local;
    const int pos = static_cast<int>(blockIdx.y);
    const int tok = k_routed ? __ldg(pair_token + pos) : (pos / top_k);
    const int slot = k_routed ? __ldg(pair_dst + pos) : pos;
    const int e = __ldg(idx + slot);
    const std::size_t z_off = static_cast<std::size_t>(tok) * rank;
    const std::size_t b1_off =
        (static_cast<std::size_t>((b1_experts == 1) ? 0 : e) * inter + col) * rank;
    const std::size_t b3_off =
        (static_cast<std::size_t>((b3_experts == 1) ? 0 : e) * inter + col) * rank;
    const bool vec8 = ((rank & 7) == 0);

    float acc1 = 0.0f;
    float acc3 = 0.0f;
    for (int r0 = 0; r0 < rank; r0 += k_z_tile) {
        const int r_end = min(rank - r0, k_z_tile);
        if (tid < r_end) {
            sh_z1[tid] = __ldg(z1 + z_off + r0 + tid);
            sh_z3[tid] = __ldg(z3 + z_off + r0 + tid);
        }
        __syncthreads();
        if (col < inter) {
            acc1 += dot_b_row_chunk(b1 + b1_off + r0, sh_z1, r_end, lane8, vec8);
            acc3 += dot_b_row_chunk(b3 + b3_off + r0, sh_z3, r_end, lane8, vec8);
        }
        __syncthreads();
    }

    acc1 = reduce_group8(acc1);
    acc3 = reduce_group8(acc3);
    if (lane8 == 0 && col < inter) {
        delta_gu[static_cast<std::size_t>(pos) * inter + col] =
            make_float2(acc1 * scale1, acc3 * scale3);
    }
}

template <int k_field, bool k_routed>
__global__ void __launch_bounds__(k_threads)
proj_b_gu_kernel(const float* __restrict__ z, const int32_t* __restrict__ idx,
                 const int32_t* __restrict__ pair_token, const int32_t* __restrict__ pair_dst,
                 const uint16_t* __restrict__ b, int a_experts, int b_experts, int inter, int rank,
                 int top_k, float scale, bool zero_other, bool accum,
                 float2* __restrict__ delta_gu) {
    __shared__ float sh_z[k_z_tile];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_local = tid / k_b_group;
    const int lane8 = tid & (k_b_group - 1);
    const int col = static_cast<int>(blockIdx.x) * k_b_rows_per_block + row_local;
    const int pos = static_cast<int>(blockIdx.y);
    const int tok = k_routed ? __ldg(pair_token + pos) : (pos / top_k);
    const int slot = k_routed ? __ldg(pair_dst + pos) : pos;
    const int e = (b_experts == 1) ? 0 : __ldg(idx + slot);
    const int z_row_idx = (a_experts == 1) ? tok : pos;
    const float* z_row = z + static_cast<std::size_t>(z_row_idx) * rank;
    const uint16_t* b_row =
        (col < inter) ? (b + (static_cast<std::size_t>(e) * inter + col) * rank) : nullptr;
    const bool vec8 = ((rank & 7) == 0);

    float acc = 0.0f;
    for (int r0 = 0; r0 < rank; r0 += k_z_tile) {
        const int r_end = min(rank - r0, k_z_tile);
        if (tid < r_end) sh_z[tid] = __ldg(z_row + r0 + tid);
        __syncthreads();
        if (b_row != nullptr) {
            acc += dot_b_row_chunk(b_row + r0, sh_z, r_end, lane8, vec8);
        }
        __syncthreads();
    }

    acc = reduce_group8(acc);
    if (lane8 == 0 && col < inter) {
        const float val = acc * scale;
        const std::size_t oi = static_cast<std::size_t>(pos) * inter + col;
        float2 cur = (accum || !zero_other) ? delta_gu[oi] : make_float2(0.0f, 0.0f);
        if constexpr (k_field == 0) {
            cur.x = accum ? (cur.x + val) : val;
            if (zero_other) cur.y = 0.0f;
        } else {
            cur.y = accum ? (cur.y + val) : val;
            if (zero_other) cur.x = 0.0f;
        }
        delta_gu[oi] = cur;
    }
}

__global__ void __launch_bounds__(k_threads)
build_slot_to_pos_kernel(const int32_t* __restrict__ pair_dst, int total_pairs,
                         int32_t* __restrict__ slot_to_pos) {
    const int pos = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (pos < total_pairs) slot_to_pos[__ldg(pair_dst + pos)] = pos;
}

template <bool k_routed>
__global__ void __launch_bounds__(k_threads)
weighted_sum_z_kernel(const float* __restrict__ z, const float* __restrict__ wts,
                      const int32_t* __restrict__ slot_to_pos, int tokens, int top_k, int rank,
                      float* __restrict__ z_sum) {
    const int r = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    if (r >= rank || tok >= tokens) return;
    float acc = 0.0f;
    const int base_slot = tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int slot = base_slot + k;
        const int src_pos = k_routed ? __ldg(slot_to_pos + slot) : slot;
        acc = fmaf(__ldg(wts + slot), __ldg(z + static_cast<std::size_t>(src_pos) * rank + r), acc);
    }
    z_sum[static_cast<std::size_t>(tok) * rank + r] = acc;
}

template <class OutT>
__device__ __forceinline__ void add_out_elem(OutT* dst, std::size_t idx, float delta) {
    if constexpr (std::is_same_v<OutT, float>) {
        dst[idx] += delta;
    } else {
        dst[idx] = f32_to_bf16_bits(bf16_bits_to_f32(dst[idx]) + delta);
    }
}

template <class OutT>
__global__ void __launch_bounds__(k_threads)
down_b_broadcast_add_kernel(const float* __restrict__ z_sum, const uint16_t* __restrict__ b,
                            int hidden, int rank, float scale, OutT* __restrict__ out) {
    __shared__ float sh_z[k_z_tile];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_local = tid / k_b_group;
    const int lane8 = tid & (k_b_group - 1);
    const int ch = static_cast<int>(blockIdx.x) * k_b_rows_per_block + row_local;
    const int tok = static_cast<int>(blockIdx.y);
    const float* z_row = z_sum + static_cast<std::size_t>(tok) * rank;
    const uint16_t* b_row = (ch < hidden) ? (b + static_cast<std::size_t>(ch) * rank) : nullptr;
    const bool vec8 = ((rank & 7) == 0);

    float acc = 0.0f;
    for (int r0 = 0; r0 < rank; r0 += k_z_tile) {
        const int r_end = min(rank - r0, k_z_tile);
        if (tid < r_end) sh_z[tid] = __ldg(z_row + r0 + tid);
        __syncthreads();
        if (b_row != nullptr) {
            acc += dot_b_row_chunk(b_row + r0, sh_z, r_end, lane8, vec8);
        }
        __syncthreads();
    }

    acc = reduce_group8(acc);
    if (lane8 == 0 && ch < hidden) {
        add_out_elem(out, static_cast<std::size_t>(tok) * hidden + ch, acc * scale);
    }
}

template <class OutT, bool k_routed>
__global__ void __launch_bounds__(k_threads)
down_b_expert_add_kernel(const float* __restrict__ z, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const int32_t* __restrict__ slot_to_pos,
                         const uint16_t* __restrict__ b, int hidden, int top_k, int rank,
                         float scale, OutT* __restrict__ out) {
    __shared__ float sh_z[k_z_tile];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_local = tid / k_b_group;
    const int lane8 = tid & (k_b_group - 1);
    const int ch = static_cast<int>(blockIdx.x) * k_b_rows_per_block + row_local;
    const int tok = static_cast<int>(blockIdx.y);
    const bool vec8 = ((rank & 7) == 0);

    float total = 0.0f;
    const int base_slot = tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int slot = base_slot + k;
        const int src_pos = k_routed ? __ldg(slot_to_pos + slot) : slot;
        const int e = __ldg(idx + slot);
        const uint16_t* b_row =
            (ch < hidden) ? (b + (static_cast<std::size_t>(e) * hidden + ch) * rank) : nullptr;
        float acc = 0.0f;
        for (int r0 = 0; r0 < rank; r0 += k_z_tile) {
            const int r_end = min(rank - r0, k_z_tile);
            if (tid < r_end) {
                sh_z[tid] = __ldg(z + static_cast<std::size_t>(src_pos) * rank + r0 + tid);
            }
            __syncthreads();
            if (b_row != nullptr) {
                acc += dot_b_row_chunk(b_row + r0, sh_z, r_end, lane8, vec8);
            }
            __syncthreads();
        }
        total = fmaf(__ldg(wts + slot), acc, total);
    }

    total = reduce_group8(total);
    if (lane8 == 0 && ch < hidden) {
        add_out_elem(out, static_cast<std::size_t>(tok) * hidden + ch, total * scale);
    }
}

template <bool k_tree>
__device__ __forceinline__ void apply_conv_ch(int ch, int m, int hidden, const float (&s)[k_max_m],
                                              const float* __restrict__ conv_w,
                                              float* __restrict__ conv_state,
                                              float* __restrict__ out,
                                              float* __restrict__ conv_hist,
                                              const uint8_t* __restrict__ tree_mask) {
    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    const float cs0 = conv_state[ch];
    const float cs1 = conv_state[hidden + ch];
    const float cs2 = conv_state[static_cast<std::size_t>(2) * hidden + ch];

    if constexpr (k_tree) {
        auto load_e = [&](int idx) -> float {
            float v = cs0;
            if (idx == 1) v = cs1;
            else if (idx == 2) v = cs2;
#pragma unroll
            for (int mm = 0; mm < k_max_m; ++mm) {
                if (idx == 3 + mm) v = s[mm];
            }
            return v;
        };
        for (int mm = 0; mm < m; ++mm) {
            int i1 = 2;
            int i2 = 1;
            int i3 = 0;
            decode_tree_ancestors(__ldg(tree_mask + mm), mm, i1, i2, i3);
            const float v0 = load_e(3 + mm);
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, load_e(i3), load_e(i2), load_e(i1), v0);
            if (conv_hist != nullptr) conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = v0;
        }
        return;
    }

    float ext[k_max_m + 3];
    ext[0] = cs0;
    ext[1] = cs1;
    ext[2] = cs2;
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) ext[mm + 3] = mm < m ? s[mm] : 0.0f;
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        if (mm < m) {
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, ext[mm], ext[mm + 1], ext[mm + 2], ext[mm + 3]);
            if (conv_hist != nullptr) {
                conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = ext[mm + 3];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float v = ext[j];
#pragma unroll
        for (int mm = 1; mm <= k_max_m; ++mm) v = mm <= m ? ext[mm + j] : v;
        conv_state[static_cast<std::size_t>(j) * hidden + ch] = v;
    }
}

template <bool k_tree>
__global__ void __launch_bounds__(k_threads)
down_b_broadcast_conv_decode_kernel(const float* __restrict__ z_sum, const uint16_t* __restrict__ b,
                                    int m, int hidden, int rank, float scale,
                                    const float* __restrict__ conv_w,
                                    float* __restrict__ conv_state, float* __restrict__ out,
                                    float* __restrict__ conv_hist,
                                    const uint8_t* __restrict__ tree_mask) {
    __shared__ float sh_z[k_max_m][k_z_tile];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_local = tid / k_b_group;
    const int lane8 = tid & (k_b_group - 1);
    const int ch = static_cast<int>(blockIdx.x) * k_b_rows_per_block + row_local;
    const uint16_t* b_row = (ch < hidden) ? (b + static_cast<std::size_t>(ch) * rank) : nullptr;
    const bool vec8 = ((rank & 7) == 0);

    float acc[k_max_m];
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) acc[mm] = 0.0f;

    for (int r0 = 0; r0 < rank; r0 += k_z_tile) {
        const int r_end = min(rank - r0, k_z_tile);
        if (tid < r_end) {
            for (int mm = 0; mm < m; ++mm) {
                sh_z[mm][tid] = __ldg(z_sum + static_cast<std::size_t>(mm) * rank + r0 + tid);
            }
        }
        __syncthreads();
        if (b_row != nullptr) {
            if (vec8) {
                const int n8 = r_end >> 3;
                const auto* b4 = reinterpret_cast<const uint4*>(b_row + r0);
                for (int v = lane8; v < n8; v += k_b_group) {
                    const uint4 bv = __ldg(b4 + v);
                    const float f0 = bf16_lo_to_f32(bv.x);
                    const float f1 = bf16_hi_to_f32(bv.x);
                    const float f2 = bf16_lo_to_f32(bv.y);
                    const float f3 = bf16_hi_to_f32(bv.y);
                    const float f4 = bf16_lo_to_f32(bv.z);
                    const float f5 = bf16_hi_to_f32(bv.z);
                    const float f6 = bf16_lo_to_f32(bv.w);
                    const float f7 = bf16_hi_to_f32(bv.w);
                    const int k0 = v << 3;
#pragma unroll
                    for (int mm = 0; mm < k_max_m; ++mm) {
                        if (mm < m) {
                            float a = acc[mm];
                            a = fmaf(f0, sh_z[mm][k0 + 0], a);
                            a = fmaf(f1, sh_z[mm][k0 + 1], a);
                            a = fmaf(f2, sh_z[mm][k0 + 2], a);
                            a = fmaf(f3, sh_z[mm][k0 + 3], a);
                            a = fmaf(f4, sh_z[mm][k0 + 4], a);
                            a = fmaf(f5, sh_z[mm][k0 + 5], a);
                            a = fmaf(f6, sh_z[mm][k0 + 6], a);
                            a = fmaf(f7, sh_z[mm][k0 + 7], a);
                            acc[mm] = a;
                        }
                    }
                }
            } else {
                const uint16_t* bp = b_row + r0;
                for (int k = lane8; k < r_end; k += k_b_group) {
                    const float bf = bf16_bits_to_f32(__ldg(bp + k));
#pragma unroll
                    for (int mm = 0; mm < k_max_m; ++mm) {
                        if (mm < m) acc[mm] = fmaf(bf, sh_z[mm][k], acc[mm]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        if (mm < m) acc[mm] = reduce_group8(acc[mm]);
    }
    if (lane8 != 0 || ch >= hidden) return;

    float s[k_max_m];
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        s[mm] = mm < m ? (out[static_cast<std::size_t>(mm) * hidden + ch] + acc[mm] * scale) : 0.0f;
    }
    if (conv_w == nullptr) {
#pragma unroll
        for (int mm = 0; mm < k_max_m; ++mm) {
            if (mm < m) out[static_cast<std::size_t>(mm) * hidden + ch] = s[mm];
        }
        return;
    }
    apply_conv_ch<k_tree>(ch, m, hidden, s, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <bool k_tree>
__global__ void __launch_bounds__(k_threads)
down_conv_epilogue_kernel(int m, int hidden, const float* __restrict__ conv_w,
                          float* __restrict__ conv_state, float* __restrict__ out,
                          float* __restrict__ conv_hist, const uint8_t* __restrict__ tree_mask) {
    const int ch = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (ch >= hidden) return;
    float s[k_max_m];
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        s[mm] = mm < m ? out[static_cast<std::size_t>(mm) * hidden + ch] : 0.0f;
    }
    apply_conv_ch<k_tree>(ch, m, hidden, s, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <bool k_routed>
void run_gate_up_lora(const uint16_t* x_bf16, int tokens, const int32_t* idx,
                      const int32_t* pair_token, const int32_t* pair_dst, const ExpertLora& lora,
                      float2* delta_gu, float* z_buf, const Shape& shape, cudaStream_t stream) {
    SEPPIA_CHECK(tokens > 0 && x_bf16 != nullptr && idx != nullptr && delta_gu != nullptr &&
                     z_buf != nullptr,
                 "moe::lora_gate_up: invalid arguments");
    const int total_pairs = tokens * shape.top_k;
    const unsigned b_blocks_x =
        static_cast<unsigned>(math::ceil_div(shape.inter, k_b_rows_per_block));

    if (lora.n_w1 == 1 && lora.n_w3 == 1 && shape.top_k >= 2 && lora.w1[0].a_experts == 1 &&
        lora.w3[0].a_experts == 1 && lora.w1[0].rank == lora.w3[0].rank && lora.w1[0].rank > 0 &&
        lora.w1[0].scale != 0.0f && lora.w3[0].scale != 0.0f && lora.w1[0].a != nullptr &&
        lora.w1[0].b != nullptr && lora.w3[0].a != nullptr && lora.w3[0].b != nullptr) {
        const LoraProj& p1 = lora.w1[0];
        const LoraProj& p3 = lora.w3[0];
        float* z1 = z_buf;
        float* z3 = z_buf + static_cast<std::size_t>(tokens) * p1.rank;
        proj_a_dual_shared_kernel<<<dim3(static_cast<unsigned>(p1.rank),
                                         static_cast<unsigned>(tokens), 2u),
                                    k_threads, 0, stream>>>(x_bf16, p1.a, p3.a, shape.hidden,
                                                            p1.rank, tokens, z1, z3);
        CUDA_CHECK(cudaGetLastError());
        proj_b_gu_dual_kernel<k_routed><<<dim3(b_blocks_x, static_cast<unsigned>(total_pairs)),
                                          k_threads, 0, stream>>>(
            z1, z3, idx, pair_token, pair_dst, p1.b, p3.b, p1.b_experts, p3.b_experts, shape.inter,
            p1.rank, shape.top_k, p1.scale, p3.scale, delta_gu);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    auto run_list = [&](const LoraProj* projs, int count, int field, bool zero_other) {
        bool wrote = false;
        for (int i = 0; i < count; ++i) {
            const LoraProj& p = projs[i];
            if (p.a == nullptr || p.b == nullptr || p.rank <= 0 || p.scale == 0.0f) continue;
            if (p.a_experts == 1) {
                proj_a_shared_kernel<<<dim3(static_cast<unsigned>(p.rank),
                                            static_cast<unsigned>(tokens)),
                                       k_threads, 0, stream>>>(x_bf16, p.a, shape.hidden, p.rank,
                                                               z_buf);
            } else {
                proj_a_expert_kernel<k_routed, false><<<
                    dim3(static_cast<unsigned>(p.rank), static_cast<unsigned>(total_pairs)),
                    k_threads, 0, stream>>>(x_bf16, idx, pair_token, pair_dst, p.a, p.a_experts,
                                            shape.hidden, p.rank, shape.top_k, z_buf);
            }
            CUDA_CHECK(cudaGetLastError());
            const bool accum = wrote;
            const bool z_other = !wrote && zero_other;
            wrote = true;
            if (field == 0) {
                proj_b_gu_kernel<0, k_routed><<<
                    dim3(b_blocks_x, static_cast<unsigned>(total_pairs)), k_threads, 0, stream>>>(
                    z_buf, idx, pair_token, pair_dst, p.b, p.a_experts, p.b_experts, shape.inter,
                    p.rank, shape.top_k, p.scale, z_other, accum, delta_gu);
            } else {
                proj_b_gu_kernel<1, k_routed><<<
                    dim3(b_blocks_x, static_cast<unsigned>(total_pairs)), k_threads, 0, stream>>>(
                    z_buf, idx, pair_token, pair_dst, p.b, p.a_experts, p.b_experts, shape.inter,
                    p.rank, shape.top_k, p.scale, z_other, accum, delta_gu);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    };

    const bool has_w1 = lora.n_w1 > 0;
    const bool has_w3 = lora.n_w3 > 0;
    if (has_w1) run_list(lora.w1, lora.n_w1, 0, !has_w3);
    if (has_w3) run_list(lora.w3, lora.n_w3, 1, !has_w1);
}

template <class OutT, bool k_routed>
void run_down_lora_add(const uint16_t* act_bf16, int tokens, const int32_t* idx, const float* wts,
                       const int32_t* pair_token, const int32_t* pair_dst,
                       const int32_t* slot_to_pos, const ExpertLora& lora, OutT* out, float* z_buf,
                       float* z_sum, const Shape& shape, cudaStream_t stream) {
    const int total_pairs = tokens * shape.top_k;
    const unsigned h_blocks =
        static_cast<unsigned>(math::ceil_div(shape.hidden, k_b_rows_per_block));
    for (int i = 0; i < lora.n_w2; ++i) {
        const LoraProj& p = lora.w2[i];
        if (p.a == nullptr || p.b == nullptr || p.rank <= 0 || p.scale == 0.0f) continue;
        proj_a_expert_kernel<k_routed, true><<<
            dim3(static_cast<unsigned>(p.rank), static_cast<unsigned>(total_pairs)), k_threads, 0,
            stream>>>(act_bf16, idx, pair_token, pair_dst, p.a, p.a_experts, shape.inter, p.rank,
                      shape.top_k, z_buf);
        CUDA_CHECK(cudaGetLastError());
        if (p.b_experts == 1) {
            const unsigned r_blocks = static_cast<unsigned>(math::ceil_div(p.rank, k_threads));
            weighted_sum_z_kernel<k_routed><<<dim3(r_blocks, static_cast<unsigned>(tokens)),
                                              k_threads, 0, stream>>>(
                z_buf, wts, slot_to_pos, tokens, shape.top_k, p.rank, z_sum);
            CUDA_CHECK(cudaGetLastError());
            down_b_broadcast_add_kernel<OutT><<<dim3(h_blocks, static_cast<unsigned>(tokens)),
                                                k_threads, 0, stream>>>(
                z_sum, p.b, shape.hidden, p.rank, p.scale, out);
        } else {
            down_b_expert_add_kernel<OutT, k_routed><<<
                dim3(h_blocks, static_cast<unsigned>(tokens)), k_threads, 0, stream>>>(
                z_buf, idx, wts, slot_to_pos, p.b, shape.hidden, shape.top_k, p.rank, p.scale, out);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

void lora_gate_up_decode(const uint16_t* x_bf16, int m, const int32_t* idx, const ExpertLora& lora,
                         float2* delta_gu, float* z_buf, const Shape& shape, cudaStream_t stream) {
    if (m <= 0 || !lora.has_up()) return;
    run_gate_up_lora<false>(x_bf16, m, idx, nullptr, nullptr, lora, delta_gu, z_buf, shape, stream);
}

void lora_gate_up_prefill(const uint16_t* x_bf16, int tokens, const int32_t* idx,
                          const RouteWork& work, const ExpertLora& lora, float2* delta_gu,
                          float* z_buf, const Shape& shape, cudaStream_t stream) {
    if (tokens <= 0 || !lora.has_up()) return;
    run_gate_up_lora<true>(x_bf16, tokens, idx, work.pair_token, work.pair_dst, lora, delta_gu,
                           z_buf, shape, stream);
}

void lora_down_decode(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                      const ExpertLora& lora, const float* conv_w, float* conv_state,
                      float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
                      float* z_buf, float* z_sum, const Shape& shape, cudaStream_t stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr && out_f32 != nullptr &&
                     z_buf != nullptr && z_sum != nullptr,
                 "moe::lora_down_decode: null pointer");
    if (lora.n_w2 == 1 && lora.w2[0].b_experts == 1 && lora.w2[0].a != nullptr &&
        lora.w2[0].b != nullptr && lora.w2[0].rank > 0 && lora.w2[0].scale != 0.0f) {
        const LoraProj& p = lora.w2[0];
        const int total_pairs = m * shape.top_k;
        proj_a_expert_kernel<false, true><<<
            dim3(static_cast<unsigned>(p.rank), static_cast<unsigned>(total_pairs)), k_threads, 0,
            stream>>>(act_bf16, idx, nullptr, nullptr, p.a, p.a_experts, shape.inter, p.rank,
                      shape.top_k, z_buf);
        CUDA_CHECK(cudaGetLastError());
        const unsigned r_blocks = static_cast<unsigned>(math::ceil_div(p.rank, k_threads));
        weighted_sum_z_kernel<false><<<dim3(r_blocks, static_cast<unsigned>(m)), k_threads, 0,
                                       stream>>>(z_buf, wts, nullptr, m, shape.top_k, p.rank,
                                                 z_sum);
        CUDA_CHECK(cudaGetLastError());
        const unsigned h_blocks =
            static_cast<unsigned>(math::ceil_div(shape.hidden, k_b_rows_per_block));
        if (conv_w != nullptr) {
            SEPPIA_CHECK(conv_state != nullptr, "moe::lora_down_decode: null conv_state");
        }
        if (tree_mask != nullptr && conv_w != nullptr) {
            down_b_broadcast_conv_decode_kernel<true><<<h_blocks, k_threads, 0, stream>>>(
                z_sum, p.b, m, shape.hidden, p.rank, p.scale, conv_w, conv_state, out_f32,
                conv_hist_f32, tree_mask);
        } else {
            down_b_broadcast_conv_decode_kernel<false><<<h_blocks, k_threads, 0, stream>>>(
                z_sum, p.b, m, shape.hidden, p.rank, p.scale, conv_w, conv_state, out_f32,
                conv_hist_f32, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (lora.has_down()) {
        run_down_lora_add<float, false>(act_bf16, m, idx, wts, nullptr, nullptr, nullptr, lora,
                                        out_f32, z_buf, z_sum, shape, stream);
    }
    if (conv_w != nullptr) {
        SEPPIA_CHECK(conv_state != nullptr, "moe::lora_down_decode: null conv_state");
        const unsigned blocks = static_cast<unsigned>(math::ceil_div(shape.hidden, k_threads));
        if (tree_mask != nullptr) {
            down_conv_epilogue_kernel<true><<<blocks, k_threads, 0, stream>>>(
                m, shape.hidden, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask);
        } else {
            down_conv_epilogue_kernel<false><<<blocks, k_threads, 0, stream>>>(
                m, shape.hidden, conv_w, conv_state, out_f32, conv_hist_f32, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

void lora_down_prefill(const uint16_t* act_bf16, int tokens, const int32_t* idx, const float* wts,
                       const RouteWork& work, const ExpertLora& lora, uint16_t* out_bf16,
                       int32_t* slot_to_pos, float* z_buf, float* z_sum, const Shape& shape,
                       cudaStream_t stream) {
    if (tokens <= 0 || !lora.has_down()) return;
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr && out_bf16 != nullptr &&
                     work.pair_token != nullptr && work.pair_dst != nullptr &&
                     slot_to_pos != nullptr && z_buf != nullptr && z_sum != nullptr,
                 "moe::lora_down_prefill: null pointer");
    const int total_pairs = tokens * shape.top_k;
    const unsigned p_blocks = static_cast<unsigned>(math::ceil_div(total_pairs, k_threads));
    build_slot_to_pos_kernel<<<p_blocks, k_threads, 0, stream>>>(work.pair_dst, total_pairs,
                                                                 slot_to_pos);
    CUDA_CHECK(cudaGetLastError());
    run_down_lora_add<uint16_t, true>(act_bf16, tokens, idx, wts, work.pair_token, work.pair_dst,
                                      slot_to_pos, lora, out_bf16, z_buf, z_sum, shape, stream);
}

}  // namespace seppia::kernels::moe
