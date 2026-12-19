#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/format_predicates.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

constexpr int k_group_m = 8;

__device__ __forceinline__ void mma_m16n8k32_s8_bias(int32_t (&d)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1) {
    constexpr int32_t k_bias = 0x4B400000;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(k_bias));
}

__device__ __forceinline__ void cp_async8_z(uint32_t smem_dst, const void* gmem_src,
                                            int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ uint32_t swizzle_u4_byte_off(int row, int chunk16) {
    const int swiz = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row * 4 + swiz) * 16);
}

__global__ void __launch_bounds__(256)
quantize_act_q8_tc_kernel(const uint16_t* __restrict__ x, int64_t total_blocks,
                          int8_t* __restrict__ out_i8, float* __restrict__ out_d) {
    const int tid = static_cast<int>(threadIdx.x);
    const int gl = tid & 3;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 64 + (tid >> 2);
    const bool active = blk < total_blocks;

    float f[8] = {};
    float amax = 0.0f;
    if (active) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(x + blk * 32 + gl * 8));
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        f[0] = p0.x;
        f[1] = p0.y;
        f[2] = p1.x;
        f[3] = p1.y;
        f[4] = p2.x;
        f[5] = p2.y;
        f[6] = p3.x;
        f[7] = p3.y;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax >= 1e-30f) ? (127.0f / amax) : 0.0f;

    int q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = min(127, max(-127, __float2int_rn(f[i] * inv_d)));
    }
    if (active) {
        const uint32_t w0 = (static_cast<uint32_t>(q[0]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
        const uint32_t w1 = (static_cast<uint32_t>(q[4]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[5]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[6]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[7]) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(out_i8 + blk * 32 + gl * 8) = make_uint2(w0, w1);
        if (gl == 0) out_d[blk] = d;
    }
}

template <bool k_split_w>
__global__ void __launch_bounds__(256, 2)
q8_tc_gemm_bf16_kernel(const uint8_t* __restrict__ x_i8, const float* __restrict__ x_d,
                       const uint8_t* __restrict__ w_data, const uint16_t* __restrict__ w_scales,
                       uint16_t* __restrict__ y_bf16, int ldy, int m, int n, int k) {
    constexpr int k_bm = 128;
    constexpr int k_bn = 64;
    constexpr int k_bk = 64;
    constexpr int k_wm = 4;
    constexpr int k_wn = 2;
    constexpr int k_stages = 3;
    constexpr int k_warp_m = k_bm / k_wm;
    constexpr int k_warp_n = k_bn / k_wn;
    constexpr int k_m_tiles = k_warp_m / 16;
    constexpr int k_n_tiles = k_warp_n / 8;

    constexpr int k_a_bytes = k_bm * k_bk;
    constexpr int k_b_bytes = k_bn * k_bk;
    constexpr int k_ad_bytes = k_bm * 2 * static_cast<int>(sizeof(float));
    constexpr int k_bd_bytes = 512;
    constexpr int k_off_b = k_a_bytes;
    constexpr int k_off_ad = k_off_b + k_b_bytes;
    constexpr int k_off_bd = k_off_ad + k_ad_bytes;
    constexpr int k_stage_bytes = k_off_bd + k_bd_bytes;
    constexpr int k_smem_bytes = k_stages * k_stage_bytes;
    constexpr int k_epi_stride = k_bn + 8;
    static_assert(k_stage_bytes == 13824);
    static_assert(k_smem_bytes == 41472 && k_smem_bytes <= 49152);
    static_assert(k_bm * k_epi_stride * static_cast<int>(sizeof(uint16_t)) <= k_smem_bytes);

    extern __shared__ uint4 smem_raw[];
    auto* smem_buf = reinterpret_cast<uint8_t*>(smem_raw);

    const int grid_m = (m + k_bm - 1) / k_bm;
    const int grid_n = (n + k_bn - 1) / k_bn;
    const int blocks_in_group = k_group_m * grid_n;
    const int group_id = static_cast<int>(blockIdx.x) / blocks_in_group;
    const int first_m = group_id * k_group_m;
    const int group_size_m = min(grid_m - first_m, k_group_m);
    const int rem = static_cast<int>(blockIdx.x) - group_id * blocks_in_group;
    const int bm = first_m + (rem % group_size_m);
    const int bn = rem / group_size_m;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / k_wn) * k_warp_m;
    const int warp_n = (warp_id % k_wn) * k_warp_n;

    const uint32_t smem_base = smem_addr(smem_buf);
    const int n_blks_k = k >> 5;
    const int num_kt = k >> 6;
    const int cp_chunk = tid & 3;
    const int cp_row0 = tid >> 2;

    const uint8_t* a_row_ptr[2];
    bool a_row_ok[2];
    uint32_t a_dst_off[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int lr = cp_row0 + i * 64;
        const int gr = bm * k_bm + lr;
        a_row_ok[i] = (gr < m);
        a_row_ptr[i] = x_i8 + (a_row_ok[i] ? (static_cast<std::size_t>(gr) * k) : 0u);
        a_dst_off[i] = swizzle_u4_byte_off(lr, cp_chunk);
    }

    const bool ad_ok = (tid < k_bm) && (bm * k_bm + tid < m);
    const float* ad_row_ptr =
        x_d + (ad_ok ? (static_cast<std::size_t>(bm * k_bm + tid) * n_blks_k) : 0u);

    const int b_gr = bn * k_bn + cp_row0;
    const bool b_row_ok = (b_gr < n);
    const std::size_t w_row_stride =
        k_split_w ? static_cast<std::size_t>(k)
                  : (static_cast<std::size_t>(n_blks_k) * sizeof(BlockQ8_0));
    const uint8_t* b_row_ptr = w_data + (b_row_ok ? (static_cast<std::size_t>(b_gr) * w_row_stride) : 0u);
    const uint32_t b_dst_off = static_cast<uint32_t>(k_off_b) + swizzle_u4_byte_off(cp_row0, cp_chunk);

    const bool bd_ok = (tid < k_bn) && (bn * k_bn + tid < n);
    const uint16_t* bd_row_ptr =
        k_split_w ? (w_scales + (bd_ok ? (static_cast<std::size_t>(bn * k_bn + tid) * n_blks_k) : 0u))
                  : nullptr;

    auto issue_stage = [&](int stage_idx, int kt) {
        const uint32_t stage_base = smem_base + static_cast<uint32_t>(stage_idx * k_stage_bytes);
        const int k_off = kt * k_bk + cp_chunk * 16;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp_async16(stage_base + a_dst_off[i], a_row_ptr[i] + k_off, a_row_ok[i] ? 16 : 0);
        }
        if (tid < k_bm) {
            cp_async8_z(stage_base + static_cast<uint32_t>(k_off_ad + tid * 8),
                        ad_row_ptr + kt * 2, ad_ok ? 8 : 0);
        }
        if constexpr (k_split_w) {
            cp_async16(stage_base + b_dst_off, b_row_ptr + k_off, b_row_ok ? 16 : 0);
            if (tid < k_bn) {
                cp_async4_z(smem_buf + stage_idx * k_stage_bytes + k_off_bd + tid * 4,
                            bd_row_ptr + kt * 2, bd_ok);
            }
        } else {
            uint8_t* const stage_ptr = smem_buf + stage_idx * k_stage_bytes;
            auto* const b_dst = reinterpret_cast<uint32_t*>(stage_ptr + b_dst_off);
            auto* const bd_dst = reinterpret_cast<uint16_t*>(stage_ptr + k_off_bd + cp_row0 * 4);
            if (b_row_ok) {
                const uint8_t* const grp = b_row_ptr + static_cast<std::size_t>(kt) * 68u;
                const auto* const p32 = reinterpret_cast<const uint32_t*>(grp);
                if (cp_chunk < 2) {
                    const int w0_idx = cp_chunk * 4;
                    uint32_t prev = __ldg(p32 + w0_idx);
                    if (cp_chunk == 0) bd_dst[0] = static_cast<uint16_t>(prev & 0xFFFFu);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t nxt = __ldg(p32 + w0_idx + j + 1);
                        b_dst[j] = __byte_perm(prev, nxt, 0x5432u);
                        prev = nxt;
                    }
                } else {
                    const int w0_idx = 9 + (cp_chunk - 2) * 4;
                    if (cp_chunk == 2) {
                        bd_dst[1] = static_cast<uint16_t>(__ldg(p32 + 8) >> 16);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) b_dst[j] = __ldg(p32 + w0_idx + j);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) b_dst[j] = 0u;
                if (cp_chunk == 0) bd_dst[0] = 0u;
                if (cp_chunk == 2) bd_dst[1] = 0u;
            }
        }
    };

#pragma unroll
    for (int s = 0; s < k_stages - 1; ++s) {
        if (s < num_kt) issue_stage(s, s);
        cp_async_commit();
    }

    float acc[k_m_tiles][k_n_tiles][4];
#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int a_lane_row = lane & 15;
    const int a_lane_hi = lane >> 4;
    const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_hi = (lane >> 3) & 1;

    uint32_t a_ld_off[k_m_tiles];
    uint32_t b_ld_off[k_n_tiles / 2];
#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
        a_ld_off[mt] = swizzle_u4_byte_off(warp_m + mt * 16 + a_lane_row, a_lane_hi);
    }
#pragma unroll
    for (int np = 0; np < k_n_tiles / 2; ++np) {
        b_ld_off[np] = static_cast<uint32_t>(k_off_b) +
                       swizzle_u4_byte_off(warp_n + np * 16 + b_lane_row, b_lane_hi);
    }

    int smem_read = 0;
    int smem_write = k_stages - 1;

#pragma unroll 1
    for (int kt = 0; kt < num_kt; ++kt) {
        cp_async_wait<k_stages - 2>();
        __syncthreads();

        const int next_kt = kt + (k_stages - 1);
        if (next_kt < num_kt) issue_stage(smem_write, next_kt);
        cp_async_commit();

        const uint32_t read_base = smem_base + static_cast<uint32_t>(smem_read * k_stage_bytes);
        const auto* const ad_s =
            reinterpret_cast<const float2*>(smem_buf + smem_read * k_stage_bytes + k_off_ad);
        const auto* const bd_s =
            reinterpret_cast<const uint32_t*>(smem_buf + smem_read * k_stage_bytes + k_off_bd);

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t cur_xor = static_cast<uint32_t>(ks * 32);
            uint32_t rb[k_n_tiles][2];
#pragma unroll
            for (int np = 0; np < k_n_tiles / 2; ++np) {
                uint32_t b4[4];
                ldmatrix_x4(b4, read_base + (b_ld_off[np] ^ cur_xor));
                rb[2 * np + 0][0] = b4[0];
                rb[2 * np + 0][1] = b4[1];
                rb[2 * np + 1][0] = b4[2];
                rb[2 * np + 1][1] = b4[3];
            }
#pragma unroll
            for (int mt = 0; mt < k_m_tiles; ++mt) {
                uint32_t ra[4];
                ldmatrix_x4(ra, read_base + (a_ld_off[mt] ^ cur_xor));
                const float2 a0 = ad_s[warp_m + mt * 16 + gid];
                const float2 a8 = ad_s[warp_m + mt * 16 + gid + 8];
                const float ad0 = ks ? a0.y : a0.x;
                const float ad8 = ks ? a8.y : a8.x;
#pragma unroll
                for (int nt = 0; nt < k_n_tiles; ++nt) {
                    const int col0 = warp_n + nt * 8 + gth * 2;
                    const uint32_t p0 = bd_s[col0];
                    const uint32_t p1 = bd_s[col0 + 1];
                    const float bd0 =
                        quant_f16_to_f32(static_cast<uint16_t>(ks ? (p0 >> 16) : (p0 & 0xFFFFu)));
                    const float bd1 =
                        quant_f16_to_f32(static_cast<uint16_t>(ks ? (p1 >> 16) : (p1 & 0xFFFFu)));
                    int32_t t[4];
                    mma_m16n8k32_s8_bias(t, ra, rb[nt][0], rb[nt][1]);
                    acc[mt][nt][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                                          ad0 * bd0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                                          ad0 * bd1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                                          ad8 * bd0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                                          ad8 * bd1, acc[mt][nt][3]);
                }
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][k_n_tiles - 1][3]));
            }
        }

        smem_read = (smem_read + 1 == k_stages) ? 0 : (smem_read + 1);
        smem_write = (smem_write + 1 == k_stages) ? 0 : (smem_write + 1);
    }

    cp_async_wait_all();
    __syncthreads();

    auto* const smem_y = reinterpret_cast<uint16_t*>(smem_buf);
#pragma unroll
    for (int mt = 0; mt < k_m_tiles; ++mt) {
        const int r0 = warp_m + mt * 16 + gid;
        const int r8 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < k_n_tiles; ++nt) {
            const int c0 = warp_n + nt * 8 + gth * 2;
            const uint32_t v0 = pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]);
            const uint32_t v8 = pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]);
            *reinterpret_cast<uint32_t*>(smem_y + r0 * k_epi_stride + c0) = v0;
            *reinterpret_cast<uint32_t*>(smem_y + r8 * k_epi_stride + c0) = v8;
        }
    }
    __syncthreads();

    const int n_rem = n - bn * k_bn;
    const bool vec_ok = (n_rem >= k_bn) && ((ldy & 7) == 0) && (((bn * k_bn) & 7) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(y_bf16) & 15u) == 0u);
    if (vec_ok) {
        const int row0 = tid >> 3;
        const int col8 = (tid & 7) * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lr = row0 + i * 32;
            const int gr = bm * k_bm + lr;
            if (gr < m) {
                const uint4 v = *reinterpret_cast<const uint4*>(smem_y + lr * k_epi_stride + col8);
                *reinterpret_cast<uint4*>(y_bf16 + static_cast<std::size_t>(gr) * ldy +
                                          bn * k_bn + col8) = v;
            }
        }
    } else {
        const int row0 = tid >> 4;
        const int col4 = (tid & 15) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = row0 + i * 16;
            const int gr = bm * k_bm + lr;
            if (gr < m) {
                uint16_t* const dst =
                    y_bf16 + static_cast<std::size_t>(gr) * ldy + bn * k_bn + col4;
                const uint16_t* const src = smem_y + lr * k_epi_stride + col4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (col4 + j < n_rem) dst[j] = src[j];
                }
            }
        }
    }
}

}  // namespace

bool supports_q8_tc_gemm_shape(const weights::Dense& w, const gpu::Facts& facts) noexcept {
    return kernels::supports_q8_tc_gemm_shape(w, facts);
}

bool supports_q8_tc_gemm(const weights::Dense& w, int m, const gpu::Facts& facts) noexcept {
    return m > k_small_gemm_max_m && supports_q8_tc_gemm_shape(w, facts);
}

void quantize_act_q8_tc(const void* x_bf16, int m, int k, int8_t* out_i8, float* out_d,
                        Stream stream) {
    SEPPIA_CHECK(m >= 0 && k > 0 && (k % 32) == 0, "dense::quantize_act_q8_tc: invalid shape");
    if (m == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_i8 != nullptr && out_d != nullptr,
                 "dense::quantize_act_q8_tc: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(out_i8) & 7u) == 0u,
                 "dense::quantize_act_q8_tc: misaligned activation pointers");
    const int64_t total_blocks = static_cast<int64_t>(m) * (k / 32);
    const unsigned grid = static_cast<unsigned>((total_blocks + 63) / 64);
    quantize_act_q8_tc_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), total_blocks, out_i8, out_d);
    CUDA_CHECK(cudaGetLastError());
}

void q8_tc_gemm(const Q8TcGemm& args, const gpu::Facts& facts, Stream stream) {
    SEPPIA_CHECK(args.w != nullptr && args.m >= 0, "dense::q8_tc_gemm: invalid arguments");
    if (args.m == 0) return;
    SEPPIA_CHECK(args.m >= 1 && supports_q8_tc_gemm_shape(*args.w, facts),
                 "dense::q8_tc_gemm: unsupported weight or device");
    SEPPIA_CHECK(args.x_i8 != nullptr && args.x_d != nullptr && args.y_bf16 != nullptr &&
                     args.ldy >= args.w->rows,
                 "dense::q8_tc_gemm: null pointer or invalid ldy");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(args.x_i8) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(args.x_d) & 7u) == 0u,
                 "dense::q8_tc_gemm: misaligned activation pointers");

    const int m = args.m;
    const int n = args.w->rows;
    const int k = args.w->cols;
    const int grid_m = (m + 127) / 128;
    const int grid_n = (n + 63) / 64;
    const unsigned grid = static_cast<unsigned>(grid_m * grid_n);
    constexpr std::size_t k_smem_bytes = 41472u;
    const bool split_w = (args.w->scales != nullptr);
    const auto* x_i8 = static_cast<const uint8_t*>(args.x_i8);
    const auto* w_data = static_cast<const uint8_t*>(args.w->data);
    const auto* w_scales = static_cast<const uint16_t*>(args.w->scales);
    auto* y_bf16 = static_cast<uint16_t*>(args.y_bf16);

    dispatch_bool(split_w, [&](auto split_c) {
        constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
        q8_tc_gemm_bf16_kernel<k_sp><<<grid, 256, k_smem_bytes, stream>>>(
            x_i8, args.x_d, w_data, w_scales, y_bf16, args.ldy, m, n, k);
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
