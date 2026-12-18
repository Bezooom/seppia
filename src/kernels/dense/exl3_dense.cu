#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/exl3_device.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using exl3::finish_had_out;
using exl3::k_had_scale;
using exl3::ldg_decode_mcg;
using exl3::store_f32x4;
using exl3::tile_words;

constexpr int k_dense_max_m_pass = 16;
constexpr int k_dense_max_k = 16384;
constexpr std::size_t k_dense_max_partial_floats = std::size_t{2} << 20;
constexpr int k_dense_max_counters = 2048;
constexpr std::size_t k_prefill_stage_default_bytes = std::size_t{16} << 20;
constexpr int k_max_cuda_devices = 16;
constexpr int k_default_measure_sms = 256;

struct DenseScratch {
    __half* xh = nullptr;
    float* z = nullptr;
    int* counters = nullptr;
};

struct DenseScratchLayout {
    std::size_t xh_bytes = 0;
    std::size_t z_bytes = 0;
    std::size_t cnt_bytes = 0;
    std::size_t total_bytes = 0;
    int wk = 4;
    int sk = 1;
};

void dense_strides(const weights::Dense& w, int tw, int64_t& stride_k, int64_t& stride_nb) noexcept {
    const int64_t kt = static_cast<int64_t>(w.cols >> 4);
    const int64_t nt = static_cast<int64_t>(w.rows >> 4);
    if ((w.exl3_flags & weights::k_exl3_flag_strips) != 0u) {
        stride_k = static_cast<int64_t>(8) * tw;
        stride_nb = kt * stride_k;
    } else {
        stride_k = nt * tw;
        stride_nb = static_cast<int64_t>(8) * tw;
    }
}

template <int K>
__global__ void __launch_bounds__(256)
exl3_repack_strips_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int kt, int nb) {
    constexpr int k_u4_per_tile = tile_words<K>() / 4;
    constexpr int k_u4_per_step = 8 * k_u4_per_tile;
    const int64_t total_u4 = static_cast<int64_t>(kt) * nb * k_u4_per_step;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_u4) return;
    const int in_step = static_cast<int>(idx % k_u4_per_step);
    const int64_t step_id = idx / k_u4_per_step;
    const int b = static_cast<int>(step_id % nb);
    const int k = static_cast<int>(step_id / nb);
    const int64_t dst_idx = (static_cast<int64_t>(b) * kt + k) * k_u4_per_step + in_step;
    dst[dst_idx] = src[idx];
}

template <int K>
__global__ void __launch_bounds__(256)
exl3_repack_strips_batched_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int kt,
                                  int nb) {
    constexpr int k_u4_per_tile = tile_words<K>() / 4;
    constexpr int k_u4_per_step = 8 * k_u4_per_tile;
    const int64_t mat_u4 = static_cast<int64_t>(kt) * nb * k_u4_per_step;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= mat_u4) return;
    const int64_t base = static_cast<int64_t>(blockIdx.y) * mat_u4;
    const int in_step = static_cast<int>(idx % k_u4_per_step);
    const int64_t step_id = idx / k_u4_per_step;
    const int b = static_cast<int>(step_id % nb);
    const int k = static_cast<int>(step_id / nb);
    const int64_t dst_idx = (static_cast<int64_t>(b) * kt + k) * k_u4_per_step + in_step;
    dst[base + dst_idx] = src[base + idx];
}

__global__ void __launch_bounds__(128)
exl3_rot_in_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh,
                        __half* __restrict__ xh, int kdim, int* __restrict__ counters,
                        int num_counters) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && num_counters > 0) {
        for (int i = static_cast<int>(threadIdx.x); i < num_counters; i += 128) counters[i] = 0;
    }
    const int blk = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk * 128 >= kdim) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load_bf16x4(x + static_cast<std::size_t>(row) * kdim + k, v);
    load_f16x4(suh + k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= k_had_scale;
    store_f16x4(xh + static_cast<std::size_t>(row) * kdim + k, v);
}

struct DenseLinearArgs {
    const __half* xh;
    const uint32_t* trellis;
    int64_t stride_k;
    int64_t stride_nb;
    const __half* svh;
    const __half* bias;
    const int32_t* strip_map;
    void* y;
    int32_t* stage_ids;
    float* z;
    int* counters;
    int m;
    int n;
    int k;
    int sk;
    int valid_vocab;
    int top_k;
};

// Intra-warp top-k avoids __syncthreads() so non-uniform per-warp row loops never deadlock.
__device__ __forceinline__ void warp_topk_128_store(float (&v)[4], int lane, int phys_col0,
                                                    int valid_vocab, int top_k,
                                                    float* __restrict__ out_vals,
                                                    int32_t* __restrict__ out_ids) {
    const float neg_inf = __int_as_float(0xFF800000u);
    const int32_t base_id = phys_col0 + 4 * lane;
    uint32_t alive = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (base_id + j < valid_vocab) {
            alive |= (1u << j);
        } else {
            v[j] = neg_inf;
        }
    }
    float my_v = neg_inf;
    int32_t my_id = 0x7FFFFFFF;
    for (int r = 0; r < top_k; ++r) {
        float bv = neg_inf;
        int32_t bi = 0x7FFFFFFF;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((alive & (1u << j)) != 0u) {
                const int32_t gid = base_id + j;
                if (common::topk_better(v[j], gid, bv, bi)) {
                    bv = v[j];
                    bi = gid;
                }
            }
        }
        common::warp_argmax_id(bv, bi);
        if (lane == r) {
            my_v = bv;
            my_id = bi;
        }
        const int diff = bi - base_id;
        if (static_cast<unsigned>(diff) < 4u) {
            alive &= ~(1u << diff);
        }
    }
    if (lane < top_k) {
        out_vals[lane] = my_v;
        out_ids[lane] = my_id;
    }
}

template <int K, int WK, int OutKind, bool MaxM8>
__global__ void __launch_bounds__(WK * 32, 2)
exl3_dense_linear_kernel(DenseLinearArgs a) {
    constexpr int k_tw = tile_words<K>();
    extern __shared__ __align__(16) float red[];
    __shared__ int sm_last;

    const int m = a.m;
    const int k = a.k;
    const int n = a.n;
    const int sk = a.sk;
    const int nb_total = n >> 7;
    const int rh = m < 8 ? m : 8;
    const int bid = static_cast<int>(blockIdx.x);
    const int nb = bid % nb_total;
    const int split = bid / nb_total;
    const int phys_nb = (a.strip_map != nullptr) ? __ldg(a.strip_map + nb) : nb;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int per_warp = (k >> 4) / (sk * WK);
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const int col0 = nb * 128;
    const int phys_col0 = phys_nb * 128;

    float acc[8][2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    const int r0 = g < m ? g : (m - 1);
    const __half* x0 = a.xh + static_cast<std::size_t>(r0) * k + kt0 * 16 + 2 * t;
    const __half* x1 = nullptr;
    if constexpr (!MaxM8) {
        const int r1 = (g + 8) < m ? (g + 8) : (m - 1);
        x1 = a.xh + static_cast<std::size_t>(r1) * k + kt0 * 16 + 2 * t;
    }
    const uint32_t* tile = a.trellis + static_cast<int64_t>(phys_nb) * a.stride_nb +
                           static_cast<int64_t>(kt0) * a.stride_k;

#pragma unroll 1
    for (int i = 0; i < per_warp; ++i) {
        const int koff = i * 16;
        uint32_t u[4];
        u[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + koff));
        u[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + koff + 8));
        if constexpr (MaxM8) {
            u[1] = 0u;
            u[3] = 0u;
        } else {
            u[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + koff));
            u[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + koff + 8));
        }

        const uint32_t* t_step = tile + static_cast<int64_t>(i) * a.stride_k;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t b0[2], b1[2];
            ldg_decode_mcg<K>(t_step + j * k_tw, lane, b0, b1);
            mma_m16n8k16_f16(acc[j][0], u, b0);
            mma_m16n8k16_f16(acc[j][1], u, b1);
        }
    }

    auto reduce_half = [&](auto hi_tag) {
        constexpr bool k_hi = decltype(hi_tag)::value;
        const int rlo = k_hi ? 8 : 0;
        const int rn = MaxM8 ? m : ((m - rlo) < 8 ? (m - rlo) : 8);
        if constexpr (k_hi) __syncthreads();
        if (g < rh) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(red + (warp * rh + g) * 128 + col) =
                        k_hi ? make_float2(acc[i][h][2], acc[i][h][3])
                             : make_float2(acc[i][h][0], acc[i][h][1]);
                }
            }
        }
        __syncthreads();

        if (sk == 1) {
            for (int r = warp; r < rn; r += WK) {
                const float4 u0 = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                float v[4] = {u0.x, u0.y, u0.z, u0.w};
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q =
                        *reinterpret_cast<const float4*>(red + (w * rh + r) * 128 + 4 * lane);
                    v[0] += q.x;
                    v[1] += q.y;
                    v[2] += q.z;
                    v[3] += q.w;
                }
                finish_had_out(v, lane, a.svh, a.bias, phys_col0 + 4 * lane);
                if constexpr (OutKind == 2) {
                    const std::size_t s_off =
                        (static_cast<std::size_t>(rlo + r) * nb_total + nb) * a.top_k;
                    warp_topk_128_store(v, lane, phys_col0, a.valid_vocab, a.top_k,
                                        static_cast<float*>(a.y) + s_off, a.stage_ids + s_off);
                } else {
                    const std::size_t out_off =
                        static_cast<std::size_t>(rlo + r) * n + col0 + 4 * lane;
                    if constexpr (OutKind == 0) {
                        store_f32x4(static_cast<float*>(a.y) + out_off, v);
                    } else {
                        store_bf16x4(static_cast<__nv_bfloat16*>(a.y) + out_off, v);
                    }
                }
            }
        } else {
            for (int idx = static_cast<int>(threadIdx.x); idx < rn * 32; idx += WK * 32) {
                const int r = idx >> 5;
                const int c = 4 * (idx & 31);
                float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * rh + r) * 128 + c);
                    s.x += q.x;
                    s.y += q.y;
                    s.z += q.z;
                    s.w += q.w;
                }
                const std::size_t z_off =
                    (static_cast<std::size_t>(split) * m + (rlo + r)) * n + col0 + c;
                *reinterpret_cast<float4*>(a.z + z_off) = s;
            }
        }
    };
    reduce_half(std::false_type{});
    if constexpr (!MaxM8) {
        if (m > 8) reduce_half(std::true_type{});
    }

    if (sk > 1) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            sm_last = (atomicAdd(a.counters + nb, 1) == sk - 1) ? 1 : 0;
        }
        __syncthreads();
        if (sm_last != 0) {
            __threadfence();
            for (int r = warp; r < m; r += WK) {
                const std::size_t at = static_cast<std::size_t>(r) * n + col0 + 4 * lane;
                float4 s = __ldcg(reinterpret_cast<const float4*>(a.z + at));
                for (int q = 1; q < sk; ++q) {
                    const float4 u = __ldcg(reinterpret_cast<const float4*>(
                        a.z + static_cast<std::size_t>(q) * m * n + at));
                    s.x += u.x;
                    s.y += u.y;
                    s.z += u.z;
                    s.w += u.w;
                }
                float v[4] = {s.x, s.y, s.z, s.w};
                finish_had_out(v, lane, a.svh, a.bias, phys_col0 + 4 * lane);
                if constexpr (OutKind == 2) {
                    const std::size_t s_off =
                        (static_cast<std::size_t>(r) * nb_total + nb) * a.top_k;
                    warp_topk_128_store(v, lane, phys_col0, a.valid_vocab, a.top_k,
                                        static_cast<float*>(a.y) + s_off, a.stage_ids + s_off);
                } else if constexpr (OutKind == 0) {
                    store_f32x4(static_cast<float*>(a.y) + at, v);
                } else {
                    store_bf16x4(static_cast<__nv_bfloat16*>(a.y) + at, v);
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) a.counters[nb] = 0;
        }
    }
}

// Bijective 16B-aligned SMEM swizzle over 128x128 FP32 dynamic SMEM (64 KiB).
__device__ __forceinline__ int had_smem_idx(int r, int c) {
    return r * 128 + (c ^ ((r & 31) << 2));
}

template <int K, int OutKind>
__global__ void __launch_bounds__(256, 1)
exl3_reconstruct_had_kernel(const uint32_t* __restrict__ trellis, int64_t stride_k,
                            int64_t stride_nb, const __half* __restrict__ suh,
                            const __half* __restrict__ svh, int nb_base, int kdim,
                            void* __restrict__ out) {
    constexpr int k_tw = tile_words<K>();
    extern __shared__ __align__(16) float sm[];

    const int nb_rel = static_cast<int>(blockIdx.x);
    const int nb = nb_base + nb_rel;
    const int kb = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int kt = kb * 8 + warp;
    const uint32_t* t_row = trellis + static_cast<int64_t>(nb) * stride_nb +
                            static_cast<int64_t>(kt) * stride_k;
    const int r_lo = warp * 16 + 2 * t;
    const int r_hi = r_lo + 8;
#pragma unroll
    for (int tn = 0; tn < 8; ++tn) {
        uint32_t b0[2], b1[2];
        ldg_decode_mcg<K>(t_row + tn * k_tw, lane, b0, b1);
        const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&b0[0]));
        const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&b0[1]));
        const float2 v45 = __half22float2(*reinterpret_cast<const __half2*>(&b1[0]));
        const float2 v67 = __half22float2(*reinterpret_cast<const __half2*>(&b1[1]));
        const int c0 = tn * 16 + g;
        const int c1 = c0 + 8;
        sm[had_smem_idx(r_lo, c0)] = v01.x;
        sm[had_smem_idx(r_lo + 1, c0)] = v01.y;
        sm[had_smem_idx(r_hi, c0)] = v23.x;
        sm[had_smem_idx(r_hi + 1, c0)] = v23.y;
        sm[had_smem_idx(r_lo, c1)] = v45.x;
        sm[had_smem_idx(r_lo + 1, c1)] = v45.y;
        sm[had_smem_idx(r_hi, c1)] = v67.x;
        sm[had_smem_idx(r_hi + 1, c1)] = v67.y;
    }
    __syncthreads();

    float sv[4];
    load_f16x4(svh + nb * 128 + 4 * lane, sv);
#pragma unroll
    for (int j = 0; j < 4; ++j) sv[j] *= k_had_scale;

    for (int r = warp; r < 128; r += 8) {
        const int idx = had_smem_idx(r, 4 * lane);
        const float4 u = *reinterpret_cast<const float4*>(sm + idx);
        float v[4] = {u.x, u.y, u.z, u.w};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        *reinterpret_cast<float4*>(sm + idx) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();

    float su[4];
    load_f16x4(suh + kb * 128 + 4 * lane, su);
#pragma unroll
    for (int j = 0; j < 4; ++j) su[j] *= k_had_scale;

    for (int c = warp; c < 128; c += 8) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sm[had_smem_idx(4 * lane + j, c)];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= su[j];
        const std::size_t out_off =
            static_cast<std::size_t>(nb_rel * 128 + c) * kdim + kb * 128 + 4 * lane;
        if constexpr (OutKind == 0) {
            store_f32x4(static_cast<float*>(out) + out_off, v);
        } else {
            store_bf16x4(static_cast<__nv_bfloat16*>(out) + out_off, v);
        }
    }
}

template <int K, int OutKind>
void init_reconstruct_had_smem() {
    CUDA_CHECK(cudaFuncSetAttribute(exl3_reconstruct_had_kernel<K, OutKind>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    128 * 128 * static_cast<int>(sizeof(float))));
}

template <int K, int OutKind>
void launch_reconstruct_had(const weights::Dense& w, int n0, int n_rows, void* out,
                            cudaStream_t stream) {
    constexpr int k_smem_bytes = 128 * 128 * static_cast<int>(sizeof(float));
    static std::array<std::once_flag, k_max_cuda_devices> once_per_dev;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    SEPPIA_CHECK(dev >= 0 && dev < k_max_cuda_devices, "exl3 dense: invalid CUDA device index");
    std::call_once(once_per_dev[static_cast<std::size_t>(dev)],
                   &init_reconstruct_had_smem<K, OutKind>);
    int64_t stride_k = 0;
    int64_t stride_nb = 0;
    dense_strides(w, tile_words<K>(), stride_k, stride_nb);
    const dim3 grid(static_cast<unsigned>(n_rows >> 7), static_cast<unsigned>(w.cols >> 7));
    exl3_reconstruct_had_kernel<K, OutKind><<<grid, 256, k_smem_bytes, stream>>>(
        static_cast<const uint32_t*>(w.data), stride_k, stride_nb,
        static_cast<const __half*>(w.scales), static_cast<const __half*>(w.zeros), n0 >> 7, w.cols,
        out);
    CUDA_CHECK(cudaGetLastError());
}

template <bool SrcIsBf16>
__global__ void __launch_bounds__(256)
exl3_quant_to_split_q8_0_kernel(const void* __restrict__ src, int64_t num_blocks,
                                int8_t* __restrict__ dst_qs, uint16_t* __restrict__ dst_ds,
                                uint32_t* __restrict__ bad_cnt) {
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (tid >> 5);
    const int lane = tid & 31;
    if (blk >= num_blocks) return;

    const int64_t elem = blk * 32 + lane;
    float x = SrcIsBf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(src)[elem])
                        : static_cast<const float*>(src)[elem];
    if (!isfinite(x)) {
        if (bad_cnt != nullptr) atomicAdd(bad_cnt, 1u);
        x = 0.0f;
    }
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    const float d_raw = amax * (1.0f / 127.0f);
    __half dh = __float2half_rn(d_raw);
    float d = __half2float(dh);
    if (!isfinite(d)) {
        if (lane == 0 && bad_cnt != nullptr) atomicAdd(bad_cnt, 1u);
        dh = __float2half_rn(0.0f);
        d = 0.0f;
    }
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(x * inv_d);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    dst_qs[elem] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst_ds[blk] = *reinterpret_cast<const uint16_t*>(&dh);
    }
}

void pick_dense_launch(int m, int n, int k, int sms, int& wk, int& sk) noexcept {
    const int nb = n >> 7;
    const int kt = k >> 4;
    const int target_ctas = (sms > 0 ? sms : 128) * 2;

    if (nb >= target_ctas || nb > k_dense_max_counters) {
        wk = (kt >= 4 && (kt % 4) == 0) ? 4 : 2;
        sk = 1;
        return;
    }

    wk = (kt >= 32 && (kt % 4) == 0 && nb * (kt / 4) >= target_ctas / 2) ? 4 : 2;
    const int max_div = kt / wk;
    sk = 1;
    while (sk * 2 <= max_div) {
        const int cand = sk * 2;
        if ((max_div % cand) != 0) break;
        const int per_warp = max_div / cand;
        if (per_warp < 2 && nb * sk >= target_ctas / 2) break;
        const std::size_t need_z = static_cast<std::size_t>(cand) * m * n;
        if (need_z > k_dense_max_partial_floats) break;
        sk = cand;
        if (nb * sk >= target_ctas) break;
    }
}

template <int K, int OutKind>
void launch_linear_pass(const DenseLinearArgs& a, int wk, cudaStream_t stream) {
    const int rh = a.m < 8 ? a.m : 8;
    const std::size_t smem = static_cast<std::size_t>(wk) * rh * 128 * sizeof(float);
    const unsigned grid = static_cast<unsigned>((a.n >> 7) * a.sk);
    if (a.m <= 8) {
        if (wk == 4) {
            exl3_dense_linear_kernel<K, 4, OutKind, true><<<grid, 128, smem, stream>>>(a);
        } else {
            exl3_dense_linear_kernel<K, 2, OutKind, true><<<grid, 64, smem, stream>>>(a);
        }
    } else {
        if (wk == 4) {
            exl3_dense_linear_kernel<K, 4, OutKind, false><<<grid, 128, smem, stream>>>(a);
        } else {
            exl3_dense_linear_kernel<K, 2, OutKind, false><<<grid, 64, smem, stream>>>(a);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Fn>
void dispatch_exl3_bits(int bits, Fn&& fn) {
    switch (bits) {
        case 2: fn(std::integral_constant<int, 2>{}); break;
        case 3: fn(std::integral_constant<int, 3>{}); break;
        case 4: fn(std::integral_constant<int, 4>{}); break;
        case 6: fn(std::integral_constant<int, 6>{}); break;
        case 8: fn(std::integral_constant<int, 8>{}); break;
        default: SEPPIA_CHECK(false, "exl3 dense: unsupported bitrate");
    }
}

void validate_exl3_dense(const weights::Dense& w, const char* tag) {
    SEPPIA_CHECK(w.format == weights::DenseFormat::exl3, tag);
    SEPPIA_CHECK(w.data != nullptr && w.scales != nullptr && w.zeros != nullptr, tag);
    SEPPIA_CHECK(w.row_map == nullptr, "exl3 dense: row_map is not supported");
    SEPPIA_CHECK(w.rows > 0 && w.cols > 0 && (w.rows % 128) == 0 && (w.cols % 128) == 0,
                 "exl3 dense: rows and cols must be positive multiples of 128");
    SEPPIA_CHECK(exl3::is_supported_bits(w.exl3_bits),
                 "exl3 dense: only {2,3,4,6,8}-bit bitrates are supported");
    SEPPIA_CHECK(w.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mcg),
                 "exl3 dense: only MCG codebook (cb=1) is supported");
    if (w.strip_map != nullptr) {
        SEPPIA_CHECK(w.map_strips > 0 && w.map_strips <= (w.rows >> 7),
                     "exl3 dense: invalid strip_map count");
    }
}

DenseScratchLayout plan_dense_scratch(int rm, int eff_rows, int cols, int sms) noexcept {
    DenseScratchLayout l{};
    pick_dense_launch(rm, eff_rows, cols, sms, l.wk, l.sk);
    l.xh_bytes =
        math::align_up(static_cast<std::size_t>(rm) * static_cast<std::size_t>(cols) * sizeof(__half),
                       std::size_t{256});
    if (l.sk > 1) {
        l.z_bytes = math::align_up(static_cast<std::size_t>(l.sk) * static_cast<std::size_t>(rm) *
                                       static_cast<std::size_t>(eff_rows) * sizeof(float),
                                   std::size_t{256});
        l.cnt_bytes = math::align_up(static_cast<std::size_t>(eff_rows >> 7) * sizeof(int),
                                     std::size_t{256});
    }
    l.total_bytes = l.xh_bytes + l.z_bytes + l.cnt_bytes;
    return l;
}

DenseScratch bind_dense_scratch(void* ws, std::size_t ws_bytes, const DenseScratchLayout& l,
                                const char* tag) {
    SEPPIA_CHECK(ws != nullptr && ws_bytes >= l.total_bytes, tag);
    auto* base = static_cast<std::byte*>(ws);
    DenseScratch sc{};
    sc.xh = reinterpret_cast<__half*>(base);
    if (l.sk > 1) {
        sc.z = reinterpret_cast<float*>(base + l.xh_bytes);
        sc.counters = reinterpret_cast<int*>(base + l.xh_bytes + l.z_bytes);
    }
    return sc;
}

int resolve_eff_rows(const weights::Dense& w, int valid_vocab) noexcept {
    if (valid_vocab > 0) return exl3_gemv_topk_blocks(w, valid_vocab) * 128;
    if (w.strip_map != nullptr) return w.map_strips > 0 ? w.map_strips * 128 : 0;
    return w.rows;
}

}  // namespace

bool exl3_supports_gemv(const weights::Dense& w, int rows) noexcept {
    if (w.format != weights::DenseFormat::exl3) return false;
    if (rows <= 0 || rows > k_dense_max_m_pass) return false;
    if (w.row_map != nullptr) return false;
    if (w.rows <= 0 || w.cols <= 0 || (w.rows % 128) != 0 || (w.cols % 128) != 0) return false;
    if (w.cols > k_dense_max_k) return false;
    if (!exl3::is_supported_bits(w.exl3_bits)) return false;
    if (w.strip_map != nullptr && (w.map_strips <= 0 || w.map_strips > (w.rows >> 7))) return false;
    return w.exl3_codebook == static_cast<uint8_t>(weights::Exl3Codebook::mcg);
}

bool exl3_supports_gemv_topk(const weights::Dense& w, int m, int top_k) noexcept {
    if (top_k <= 0 || top_k > k_gemv_topk_max_k) return false;
    return exl3_supports_gemv(w, m);
}

std::size_t exl3_gemv_scratch_bytes(int m, const weights::Dense& w, int sms,
                                    int valid_vocab) noexcept {
    if (m <= 0 || w.rows <= 0 || w.cols <= 0 || (w.rows % 128) != 0 || (w.cols % 128) != 0) {
        return 0;
    }
    const int eff_rows = resolve_eff_rows(w, valid_vocab);
    if (eff_rows <= 0) return 0;
    const int rm_full = std::min(m, k_dense_max_m_pass);
    const int rm_tail = (m > k_dense_max_m_pass && (m % k_dense_max_m_pass) != 0)
                            ? (m % k_dense_max_m_pass)
                            : rm_full;
    const int eff_sms = sms > 0 ? sms : k_default_measure_sms;
    return std::max(plan_dense_scratch(rm_full, eff_rows, w.cols, eff_sms).total_bytes,
                    plan_dense_scratch(rm_tail, eff_rows, w.cols, eff_sms).total_bytes);
}

std::size_t exl3_dequant_fp8_stage_bytes(const weights::Dense& w) noexcept {
    if (w.rows <= 0 || w.cols <= 0) return 0;
    const std::size_t row_bytes = static_cast<std::size_t>(w.cols) * sizeof(__nv_bfloat16);
    const std::size_t min_bytes = std::size_t{128} * row_bytes;
    const std::size_t full_bytes = static_cast<std::size_t>(w.rows) * row_bytes;
    return std::max(min_bytes, std::min(full_bytes, k_prefill_stage_default_bytes));
}

void exl3_repack_strips(const void* src, void* dst, int rows, int cols, int bits, Stream stream) {
    SEPPIA_CHECK(src != nullptr && dst != nullptr && src != dst,
                 "dense::exl3_repack_strips: invalid pointers");
    SEPPIA_CHECK(rows > 0 && cols > 0 && (rows % 128) == 0 && (cols % 128) == 0,
                 "dense::exl3_repack_strips: shape must be multiples of 128");
    SEPPIA_CHECK(exl3::is_supported_bits(bits), "dense::exl3_repack_strips: unsupported bitrate");
    const int kt = cols >> 4;
    const int nb = rows >> 7;
    const auto* s4 = static_cast<const uint4*>(src);
    auto* d4 = static_cast<uint4*>(dst);
    dispatch_exl3_bits(bits, [&](auto k_tag) {
        constexpr int k_bits = decltype(k_tag)::value;
        const int64_t total = static_cast<int64_t>(kt) * nb * (8 * (tile_words<k_bits>() / 4));
        exl3_repack_strips_kernel<k_bits>
            <<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(s4, d4, kt, nb);
    });
    CUDA_CHECK(cudaGetLastError());
}

void exl3_repack_strips_batched(const void* src, void* dst, int count, int rows, int cols, int bits,
                                Stream stream) {
    if (count <= 0) return;
    if (count == 1) {
        exl3_repack_strips(src, dst, rows, cols, bits, stream);
        return;
    }
    SEPPIA_CHECK(src != nullptr && dst != nullptr && src != dst,
                 "dense::exl3_repack_strips_batched: invalid pointers");
    SEPPIA_CHECK(count <= 65535, "dense::exl3_repack_strips_batched: count exceeds grid.y limit");
    SEPPIA_CHECK(rows > 0 && cols > 0 && (rows % 128) == 0 && (cols % 128) == 0,
                 "dense::exl3_repack_strips_batched: shape must be multiples of 128");
    SEPPIA_CHECK(exl3::is_supported_bits(bits),
                 "dense::exl3_repack_strips_batched: unsupported bitrate");
    const int kt = cols >> 4;
    const int nb = rows >> 7;
    const auto* s4 = static_cast<const uint4*>(src);
    auto* d4 = static_cast<uint4*>(dst);
    dispatch_exl3_bits(bits, [&](auto k_tag) {
        constexpr int k_bits = decltype(k_tag)::value;
        const int64_t mat_u4 = static_cast<int64_t>(kt) * nb * (8 * (tile_words<k_bits>() / 4));
        const dim3 grid(static_cast<unsigned>((mat_u4 + 255) / 256), static_cast<unsigned>(count));
        exl3_repack_strips_batched_kernel<k_bits><<<grid, 256, 0, stream>>>(s4, d4, kt, nb);
    });
    CUDA_CHECK(cudaGetLastError());
}

void exl3_gemv(const void* x_bf16, int m, const weights::Dense& w, float* out_f32, void* out_bf16,
               void* ws, std::size_t ws_bytes, int sms, Stream stream, const void* bias_f16) {
    validate_exl3_dense(w, "dense::exl3_gemv: invalid weight");
    SEPPIA_CHECK(m > 0 && w.cols <= k_dense_max_k, "dense::exl3_gemv: invalid m or k");
    SEPPIA_CHECK(x_bf16 != nullptr && ((out_f32 != nullptr) != (out_bf16 != nullptr)),
                 "dense::exl3_gemv: invalid I/O pointers");

    const int tw = 8 * static_cast<int>(w.exl3_bits);
    int64_t stride_k = 0;
    int64_t stride_nb = 0;
    dense_strides(w, tw, stride_k, stride_nb);

    const auto* x_base = static_cast<const __nv_bfloat16*>(x_bf16);
    const auto* suh = static_cast<const __half*>(w.scales);
    const auto* svh = static_cast<const __half*>(w.zeros);
    const auto* bias = static_cast<const __half*>(bias_f16);
    const int eff_rows = (w.strip_map != nullptr) ? (w.map_strips * 128) : w.rows;
    const unsigned rot_gx = static_cast<unsigned>(((w.cols >> 7) + 3) / 4);

    for (int r0 = 0; r0 < m; r0 += k_dense_max_m_pass) {
        const int rm = std::min(k_dense_max_m_pass, m - r0);
        const DenseScratchLayout lay = plan_dense_scratch(rm, eff_rows, w.cols, sms);
        SEPPIA_CHECK(((w.cols >> 4) % (lay.sk * lay.wk)) == 0,
                     "dense::exl3_gemv: split-K divisibility mismatch");
        const DenseScratch sc =
            bind_dense_scratch(ws, ws_bytes, lay, "dense::exl3_gemv: workspace too small");
        const int num_cnt = lay.sk > 1 ? (eff_rows >> 7) : 0;
        exl3_rot_in_bf16_kernel<<<dim3(rot_gx, static_cast<unsigned>(rm)), 128, 0, stream>>>(
            x_base + static_cast<std::size_t>(r0) * w.cols, suh, sc.xh, w.cols, sc.counters,
            num_cnt);
        CUDA_CHECK(cudaGetLastError());

        void* y_ptr =
            out_f32 != nullptr
                ? static_cast<void*>(out_f32 + static_cast<std::size_t>(r0) * eff_rows)
                : static_cast<void*>(static_cast<__nv_bfloat16*>(out_bf16) +
                                     static_cast<std::size_t>(r0) * eff_rows);
        const DenseLinearArgs args{
            sc.xh, static_cast<const uint32_t*>(w.data), stride_k, stride_nb, svh, bias,
            w.strip_map, y_ptr, nullptr, sc.z, sc.counters, rm, eff_rows, w.cols, lay.sk, w.rows, 0,
        };
        dispatch_exl3_bits(w.exl3_bits, [&](auto k_tag) {
            constexpr int k_bits = decltype(k_tag)::value;
            if (out_f32 != nullptr) launch_linear_pass<k_bits, 0>(args, lay.wk, stream);
            else launch_linear_pass<k_bits, 1>(args, lay.wk, stream);
        });
    }
}

void exl3_gemv_topk(const void* x_bf16, int m, const weights::Dense& w, int valid_vocab, int top_k,
                    float* stage_vals, int32_t* stage_ids, void* ws, std::size_t ws_bytes, int sms,
                    Stream stream, const void* bias_f16) {
    validate_exl3_dense(w, "dense::exl3_gemv_topk: invalid weight");
    SEPPIA_CHECK(m > 0 && w.cols <= k_dense_max_k, "dense::exl3_gemv_topk: invalid m or k");
    SEPPIA_CHECK(top_k >= 1 && top_k <= k_gemv_topk_max_k, "dense::exl3_gemv_topk: invalid top_k");
    SEPPIA_CHECK(valid_vocab >= 1 && valid_vocab <= w.rows,
                 "dense::exl3_gemv_topk: invalid valid_vocab");
    SEPPIA_CHECK(x_bf16 != nullptr && stage_vals != nullptr && stage_ids != nullptr,
                 "dense::exl3_gemv_topk: null I/O pointer");

    const int n_blocks = exl3_gemv_topk_blocks(w, valid_vocab);
    SEPPIA_CHECK(n_blocks > 0 && n_blocks <= (w.rows >> 7),
                 "dense::exl3_gemv_topk: invalid strip count");
    const int eff_rows = n_blocks * 128;

    const int tw = 8 * static_cast<int>(w.exl3_bits);
    int64_t stride_k = 0;
    int64_t stride_nb = 0;
    dense_strides(w, tw, stride_k, stride_nb);

    const auto* x_base = static_cast<const __nv_bfloat16*>(x_bf16);
    const auto* suh = static_cast<const __half*>(w.scales);
    const auto* svh = static_cast<const __half*>(w.zeros);
    const auto* bias = static_cast<const __half*>(bias_f16);
    const unsigned rot_gx = static_cast<unsigned>(((w.cols >> 7) + 3) / 4);
    const std::size_t row_stage_stride = static_cast<std::size_t>(n_blocks) * top_k;

    for (int r0 = 0; r0 < m; r0 += k_dense_max_m_pass) {
        const int rm = std::min(k_dense_max_m_pass, m - r0);
        const DenseScratchLayout lay = plan_dense_scratch(rm, eff_rows, w.cols, sms);
        SEPPIA_CHECK(((w.cols >> 4) % (lay.sk * lay.wk)) == 0,
                     "dense::exl3_gemv_topk: split-K divisibility mismatch");
        const DenseScratch sc =
            bind_dense_scratch(ws, ws_bytes, lay, "dense::exl3_gemv_topk: workspace too small");
        const int num_cnt = lay.sk > 1 ? (eff_rows >> 7) : 0;
        exl3_rot_in_bf16_kernel<<<dim3(rot_gx, static_cast<unsigned>(rm)), 128, 0, stream>>>(
            x_base + static_cast<std::size_t>(r0) * w.cols, suh, sc.xh, w.cols, sc.counters,
            num_cnt);
        CUDA_CHECK(cudaGetLastError());

        const DenseLinearArgs args{
            sc.xh,
            static_cast<const uint32_t*>(w.data),
            stride_k,
            stride_nb,
            svh,
            bias,
            w.strip_map,
            stage_vals + static_cast<std::size_t>(r0) * row_stage_stride,
            stage_ids + static_cast<std::size_t>(r0) * row_stage_stride,
            sc.z,
            sc.counters,
            rm,
            eff_rows,
            w.cols,
            lay.sk,
            valid_vocab,
            top_k,
        };
        dispatch_exl3_bits(w.exl3_bits, [&](auto k_tag) {
            constexpr int k_bits = decltype(k_tag)::value;
            launch_linear_pass<k_bits, 2>(args, lay.wk, stream);
        });
    }
}

void exl3_dequant_rows_bf16(const weights::Dense& w, void* out_bf16, Stream stream) {
    validate_exl3_dense(w, "dense::exl3_dequant_rows_bf16: invalid weight");
    SEPPIA_CHECK(w.strip_map == nullptr, "dense::exl3_dequant_rows_bf16: strip_map unsupported");
    SEPPIA_CHECK(out_bf16 != nullptr, "dense::exl3_dequant_rows_bf16: null output");
    dispatch_exl3_bits(w.exl3_bits, [&](auto k_tag) {
        constexpr int k_bits = decltype(k_tag)::value;
        launch_reconstruct_had<k_bits, 1>(w, 0, w.rows, out_bf16, stream);
    });
}

void exl3_dequant_rows_f32(const weights::Dense& w, float* out_f32, Stream stream) {
    validate_exl3_dense(w, "dense::exl3_dequant_rows_f32: invalid weight");
    SEPPIA_CHECK(w.strip_map == nullptr, "dense::exl3_dequant_rows_f32: strip_map unsupported");
    SEPPIA_CHECK(out_f32 != nullptr, "dense::exl3_dequant_rows_f32: null output");
    dispatch_exl3_bits(w.exl3_bits, [&](auto k_tag) {
        constexpr int k_bits = decltype(k_tag)::value;
        launch_reconstruct_had<k_bits, 0>(w, 0, w.rows, out_f32, stream);
    });
}

template <bool k_to_int8>
void exl3_dequant_8bit_rows(const weights::Dense& w, void* out_q, float* out_scales,
                            void* stage_bf16, std::size_t stage_bytes, Stream stream) {
    validate_exl3_dense(w, k_to_int8 ? "dense::exl3_dequant_int8_rows: invalid weight"
                                     : "dense::exl3_dequant_fp8_rows: invalid weight");
    SEPPIA_CHECK(w.strip_map == nullptr,
                 k_to_int8 ? "dense::exl3_dequant_int8_rows: strip_map unsupported"
                           : "dense::exl3_dequant_fp8_rows: strip_map unsupported");
    SEPPIA_CHECK(out_q != nullptr && out_scales != nullptr && stage_bf16 != nullptr,
                 k_to_int8 ? "dense::exl3_dequant_int8_rows: null pointer"
                           : "dense::exl3_dequant_fp8_rows: null pointer");
    const std::size_t row_bf16_bytes = static_cast<std::size_t>(w.cols) * sizeof(__nv_bfloat16);
    SEPPIA_CHECK(stage_bytes >= std::size_t{128} * row_bf16_bytes,
                 k_to_int8 ? "dense::exl3_dequant_int8_rows: stage smaller than 128 rows"
                           : "dense::exl3_dequant_fp8_rows: stage smaller than 128 rows");
    int chunk_rows = static_cast<int>((stage_bytes / row_bf16_bytes) & ~std::size_t{127});
    chunk_rows = std::max(128, std::min(chunk_rows, w.rows));

    auto* dst_q = static_cast<uint8_t*>(out_q);
    for (int n0 = 0; n0 < w.rows; n0 += chunk_rows) {
        const int nr = std::min(chunk_rows, w.rows - n0);
        dispatch_exl3_bits(w.exl3_bits, [&](auto k_tag) {
            constexpr int k_bits = decltype(k_tag)::value;
            launch_reconstruct_had<k_bits, 1>(w, n0, nr, stage_bf16, stream);
        });
        if constexpr (k_to_int8) {
            quantize_act_int8(stage_bf16, 1, nr, nr, w.cols,
                              reinterpret_cast<int8_t*>(dst_q) + static_cast<std::size_t>(n0) * w.cols,
                              out_scales + n0, stream);
        } else {
            quantize_fp8_rows(stage_bf16, nr, w.cols,
                              dst_q + static_cast<std::size_t>(n0) * w.cols, out_scales + n0,
                              stream);
        }
    }
}

void exl3_dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales,
                           void* stage_bf16, std::size_t stage_bytes, Stream stream) {
    exl3_dequant_8bit_rows<false>(w, out_fp8, out_scales, stage_bf16, stage_bytes, stream);
}

void exl3_dequant_int8_rows(const weights::Dense& w, int8_t* out_i8, float* out_scales,
                            void* stage_bf16, std::size_t stage_bytes, Stream stream) {
    exl3_dequant_8bit_rows<true>(w, out_i8, out_scales, stage_bf16, stage_bytes, stream);
}

void exl3_quant_f32_to_split_q8_0(const float* src_f32, int rows, int cols, void* dst_qs,
                                  void* dst_ds, uint32_t* bad_cnt_dev, Stream stream) {
    if (rows == 0) return;
    SEPPIA_CHECK(src_f32 != nullptr && dst_qs != nullptr && dst_ds != nullptr,
                 "dense::exl3_quant_f32_to_split_q8_0: null pointer");
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % 32) == 0,
                 "dense::exl3_quant_f32_to_split_q8_0: cols must be a multiple of 32");
    const int64_t num_blocks = static_cast<int64_t>(rows) * (cols / 32);
    exl3_quant_to_split_q8_0_kernel<false>
        <<<static_cast<unsigned>((num_blocks + 7) / 8), 256, 0, stream>>>(
            src_f32, num_blocks, static_cast<int8_t*>(dst_qs), static_cast<uint16_t*>(dst_ds),
            bad_cnt_dev);
    CUDA_CHECK(cudaGetLastError());
}

void exl3_quant_bf16_to_split_q8_0(const void* src_bf16, int rows, int cols, void* dst_qs,
                                   void* dst_ds, uint32_t* bad_cnt_dev, Stream stream) {
    if (rows == 0) return;
    SEPPIA_CHECK(src_bf16 != nullptr && dst_qs != nullptr && dst_ds != nullptr,
                 "dense::exl3_quant_bf16_to_split_q8_0: null pointer");
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % 32) == 0,
                 "dense::exl3_quant_bf16_to_split_q8_0: cols must be a multiple of 32");
    const int64_t num_blocks = static_cast<int64_t>(rows) * (cols / 32);
    exl3_quant_to_split_q8_0_kernel<true>
        <<<static_cast<unsigned>((num_blocks + 7) / 8), 256, 0, stream>>>(
            src_bf16, num_blocks, static_cast<int8_t*>(dst_qs), static_cast<uint16_t*>(dst_ds),
            bad_cnt_dev);
    CUDA_CHECK(cudaGetLastError());
}

void exl3_transcode_dense_chunked(const weights::Dense& src_exl3, void* dst_qs, void* dst_ds,
                                  float* f32_stage, std::size_t f32_stage_bytes,
                                  uint32_t* bad_cnt_dev, Stream stream) {
    validate_exl3_dense(src_exl3, "dense::exl3_transcode_dense_chunked: invalid source EXL3");
    SEPPIA_CHECK(src_exl3.strip_map == nullptr,
                 "dense::exl3_transcode_dense_chunked: strip_map unsupported");
    SEPPIA_CHECK(dst_qs != nullptr && dst_ds != nullptr && f32_stage != nullptr,
                 "dense::exl3_transcode_dense_chunked: null pointer");

    const std::size_t row_f32_bytes = static_cast<std::size_t>(src_exl3.cols) * sizeof(float);
    SEPPIA_CHECK(f32_stage_bytes >= std::size_t{128} * row_f32_bytes,
                 "dense::exl3_transcode_dense_chunked: f32_stage smaller than 128 rows");
    int chunk_rows = static_cast<int>((f32_stage_bytes / row_f32_bytes) & ~std::size_t{127});
    chunk_rows = std::max(128, std::min(chunk_rows, src_exl3.rows));

    auto* qs_b = static_cast<std::byte*>(dst_qs);
    auto* ds_b = static_cast<std::byte*>(dst_ds);
    for (int n0 = 0; n0 < src_exl3.rows; n0 += chunk_rows) {
        const int nr = std::min(chunk_rows, src_exl3.rows - n0);
        dispatch_exl3_bits(src_exl3.exl3_bits, [&](auto k_tag) {
            constexpr int k_bits = decltype(k_tag)::value;
            launch_reconstruct_had<k_bits, 0>(src_exl3, n0, nr, f32_stage, stream);
        });
        const std::size_t qs_off =
            static_cast<std::size_t>(n0) * static_cast<std::size_t>(src_exl3.cols);
        const std::size_t ds_off = static_cast<std::size_t>(n0) *
                                   static_cast<std::size_t>(src_exl3.cols / 32) * sizeof(uint16_t);
        exl3_quant_f32_to_split_q8_0(f32_stage, nr, src_exl3.cols, qs_b + qs_off, ds_b + ds_off,
                                     bad_cnt_dev, stream);
    }
}

}  // namespace seppia::kernels::dense
