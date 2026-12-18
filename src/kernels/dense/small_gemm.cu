#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/gemv_common.cuh"
#include "kernels/dense/s8tc_tiles.cuh"
#include "kernels/dense/weight_tile_dp4a.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

constexpr int k_gated_mix_max_m = 64;
constexpr int k_gated_mix_max_rows = 1024;
constexpr int k_gated_mix_max_groups = 8;

__device__ __forceinline__ int dp4a_u4_q8(uint4 a, uint4 b) {
    int dp = __dp4a(static_cast<int32_t>(a.x), static_cast<int32_t>(b.x), 0);
    dp = __dp4a(static_cast<int32_t>(a.y), static_cast<int32_t>(b.y), dp);
    dp = __dp4a(static_cast<int32_t>(a.z), static_cast<int32_t>(b.z), dp);
    return __dp4a(static_cast<int32_t>(a.w), static_cast<int32_t>(b.w), dp);
}

bool is_split_q8_0_weight(const weights::Dense& w) noexcept {
    return w.format == weights::DenseFormat::q8_0 && w.layout == weights::DenseLayout::row_major &&
           w.scales != nullptr && w.row_map == nullptr && w.data != nullptr &&
           (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u;
}

template <bool NeedsSum>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_dyn_kernel(const __nv_bfloat16* __restrict__ x, int m_total, int cols, int nblocks,
                           int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m_total * nblocks;
    if (idx >= total) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

template <l2::Evict Evict>
__global__ void __launch_bounds__(256, 3)
small_gemm_q8_0_down_f32_kernel(const uint8_t* __restrict__ w_qs,
                                const uint16_t* __restrict__ w_ds, int rows, int cols,
                                const int32_t* __restrict__ in_qs, const float2* __restrict__ in_ds,
                                int m, float* __restrict__ out_f32) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wid;
    const int m_base = static_cast<int>(blockIdx.y) * 8;
    const int m_cnt = min(8, m - m_base);
    if (row >= rows || m_cnt <= 0) return;

    const int nblocks = cols >> 5;
    const uint64_t pol = l2::policy<Evict>();
    const std::size_t row_q_off = static_cast<std::size_t>(row) * cols;
    const std::size_t row_d_off = static_cast<std::size_t>(row) * nblocks;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int kb = lane; kb < nblocks; kb += 32) {
        const uint4 wq0 = l2::ld_stream<Evict>(w_qs + row_q_off + kb * 32, pol);
        const uint4 wq1 = l2::ld_stream<Evict>(w_qs + row_q_off + kb * 32 + 16, pol);
        const float wd = quant_f16_to_f32(__ldg(w_ds + row_d_off + kb));
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < m_cnt) {
                const std::size_t xb = static_cast<std::size_t>(m_base + mi) * nblocks + kb;
                const uint4 xq0 = __ldg(reinterpret_cast<const uint4*>(in_qs + xb * 8u));
                const uint4 xq1 = __ldg(reinterpret_cast<const uint4*>(in_qs + xb * 8u + 4u));
                const float xd = __ldg(&in_ds[xb].x);
                const int dp = dp4a_u4_q8(wq0, xq0) + dp4a_u4_q8(wq1, xq1);
                acc[mi] = fmaf(wd * xd, static_cast<float>(dp), acc[mi]);
            }
        }
    }
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        if (mi < m_cnt) {
            const float v = warp_reduce_sum(acc[mi]);
            if (lane == 0) {
                out_f32[static_cast<std::size_t>(m_base + mi) * rows + row] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
small_gemm_silu_q8_emit_kernel(const float* __restrict__ down_f32, int m, int w_rows,
                               float* __restrict__ tail_out, int32_t* __restrict__ q8_qs_out,
                               float2* __restrict__ q8_ds_out, int silu_rows, int tail_rows,
                               int silu_nblocks, float pre_scale, float tail_scale) {
    const int mi = static_cast<int>(blockIdx.x);
    if (mi >= m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 256 + tid;

    if (row < silu_rows) {
        const float total =
            down_f32[static_cast<std::size_t>(mi) * static_cast<std::size_t>(w_rows) +
                     static_cast<std::size_t>(row)];
        const float scaled = round_bf16(total) * pre_scale;
        const float sv = scaled / (1.0f + expf(-scaled));
        const uint16_t bf_bits = f32_to_bf16_bits(sv);
        const int lane = tid & 31;
        const std::size_t blk =
            static_cast<std::size_t>(mi) * static_cast<std::size_t>(silu_nblocks) + (row >> 5);
        float qd = 0.0f;
        float qs = 0.0f;
        quantize_f32_warp32<true>(bf16_bits_to_f32(bf_bits), q8_qs_out + blk * 8u, qd, &qs, lane);
        if (lane == 0) q8_ds_out[blk] = make_float2(qd, qs);
    }

    if (blockIdx.y == 0 && tail_out != nullptr && tid < tail_rows) {
        const float total =
            down_f32[static_cast<std::size_t>(mi) * static_cast<std::size_t>(w_rows) +
                     static_cast<std::size_t>(silu_rows + tid)];
        const float scaled = round_bf16(total) * pre_scale;
        tail_out[static_cast<std::size_t>(mi) * tail_rows + tid] =
            tail_scale / (1.0f + expf(-scaled));
    }
}

template <l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
small_gemm_q8_0_gated_mix_kernel(const uint8_t* __restrict__ w_qs,
                                 const uint16_t* __restrict__ w_ds, int silu_rows, int groups,
                                 int group_dim, const int32_t* __restrict__ lo_qs,
                                 const float2* __restrict__ lo_ds,
                                 const __nv_bfloat16* __restrict__ xn, int m,
                                 uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                 std::size_t tap_row_elems, std::size_t tap_col_offset,
                                 int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out) {
    __shared__ uint16_t s_out[8][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ch_in_warp = lane >> 3;
    const int k_lane = lane & 7;
    const int ch = wid * 4 + ch_in_warp;
    const int tile32 = static_cast<int>(blockIdx.x);
    const int d = tile32 * 32 + ch;
    const int m_base = static_cast<int>(blockIdx.y) * 8;
    const int m_cnt = min(8, m - m_base);
    if (d >= group_dim || m_cnt <= 0) return;

    const int lo_nb = silu_rows >> 5;
    const uint64_t pol = l2::policy<Evict>();
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        const int row = g * group_dim + d;
        const std::size_t row_q_off = static_cast<std::size_t>(row) * silu_rows;
        const std::size_t row_d_off = static_cast<std::size_t>(row) * lo_nb;
        float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int kb = k_lane; kb < lo_nb; kb += 8) {
            const uint4 wq0 = l2::ld_stream<Evict>(w_qs + row_q_off + kb * 32, pol);
            const uint4 wq1 = l2::ld_stream<Evict>(w_qs + row_q_off + kb * 32 + 16, pol);
            const float wd = quant_f16_to_f32(__ldg(w_ds + row_d_off + kb));
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m_cnt) {
                    const std::size_t xb = static_cast<std::size_t>(m_base + mi) * lo_nb + kb;
                    const uint4 xq0 = __ldg(reinterpret_cast<const uint4*>(lo_qs + xb * 8u));
                    const uint4 xq1 = __ldg(reinterpret_cast<const uint4*>(lo_qs + xb * 8u + 4u));
                    const float xd = __ldg(&lo_ds[xb].x);
                    const int dp = dp4a_u4_q8(wq0, xq0) + dp4a_u4_q8(wq1, xq1);
                    dot[mi] = fmaf(wd * xd, static_cast<float>(dp), dot[mi]);
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < m_cnt) {
                float v = dot[mi];
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                if (k_lane == 0) {
                    const float g_bf = round_bf16(v);
                    const float sig = 1.0f / (1.0f + expf(-g_bf));
                    const std::size_t xn_off =
                        (static_cast<std::size_t>(m_base + mi) * groups + g) * group_dim + d;
                    const float x_val = __bfloat162float(xn[xn_off]);
                    acc[mi] = fmaf(x_val, sig, acc[mi]);
                }
            }
        }
    }

    const float inv_groups = 1.0f / static_cast<float>(groups);
    if (k_lane == 0) {
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < m_cnt) {
                const uint16_t bf_bits = f32_to_bf16_bits(acc[mi] * inv_groups);
                const std::size_t row_m = static_cast<std::size_t>(m_base + mi);
                out_bf16[row_m * group_dim + d] = bf_bits;
                if (tap_out != nullptr) {
                    tap_out[row_m * tap_row_elems + tap_col_offset + d] = bf_bits;
                }
                if (q8_qs_out != nullptr) s_out[mi][ch] = bf_bits;
            }
        }
    }
    if (q8_qs_out != nullptr) {
        __syncthreads();
        if (wid < m_cnt) {
            const std::size_t blk = static_cast<std::size_t>(m_base + wid) *
                                        static_cast<std::size_t>(group_dim >> 5) +
                                    tile32;
            detail::emit_q8_blk_warp32(s_out[wid][lane], q8_qs_out, q8_ds_out, blk, lane);
        }
    }
}

__global__ void __launch_bounds__(256)
bf16_row1_dot_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                     int cols, __nv_bfloat16* __restrict__ out) {
    __shared__ float sm_red[8];
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_vec8 = cols >> 3;
    const auto* x4 = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(m) * cols);
    const auto* w4 = reinterpret_cast<const uint4*>(w);

    float acc = 0.0f;
    for (int i = tid; i < n_vec8; i += 256) {
        const uint4 xv = x4[i];
        const uint4 wv = __ldg(w4 + i);
        const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[j]));
            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[j]));
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) sm_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) out[m] = __float2bfloat16_rn(v);
    }
}

}  // namespace

bool supports_small_gemm_q8(const weights::Dense& w, int m) noexcept {
    return m > k_max_decode_m && m <= k_small_gemm_max_m &&
           w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
           w.data != nullptr && w.rows > 0 && w.cols > 0 && (w.cols & 255) == 0 &&
           (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u && s8tc_supports_format(w.format);
}

std::size_t small_gemm_q8_scratch_bytes(int m, int cols) noexcept {
    if (m <= 0 || cols <= 0 || (cols & 31) != 0) return 0;
    const std::size_t nblocks = static_cast<std::size_t>(cols >> 5);
    const std::size_t qs_bytes =
        math::align_up(static_cast<std::size_t>(m) * nblocks * 8u * sizeof(int32_t),
                       std::size_t{256});
    const std::size_t ds_bytes =
        math::align_up(static_cast<std::size_t>(m) * nblocks * sizeof(float2), std::size_t{256});
    return qs_bytes + ds_bytes;
}

void prepare_small_gemm_q8(const void* x_bf16, int m, int cols, bool needs_sum, void* ws,
                           std::size_t ws_bytes, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && ws != nullptr, "dense::prepare_small_gemm_q8: null pointer");
    SEPPIA_CHECK(m > 0 && m <= k_small_gemm_max_m && cols > 0 && (cols & 255) == 0,
                 "dense::prepare_small_gemm_q8: invalid shape");
    const std::size_t need = small_gemm_q8_scratch_bytes(m, cols);
    SEPPIA_CHECK(ws_bytes >= need, "dense::prepare_small_gemm_q8: workspace too small");
    const int nblocks = cols >> 5;
    const std::size_t qs_bytes =
        math::align_up(static_cast<std::size_t>(m) * static_cast<std::size_t>(nblocks) * 8u *
                           sizeof(int32_t),
                       std::size_t{256});
    auto* qs = reinterpret_cast<int32_t*>(ws);
    auto* ds = reinterpret_cast<float2*>(static_cast<std::byte*>(ws) + qs_bytes);
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (needs_sum) {
        quantize_x_q8_1_dyn_kernel<true><<<qgrid, 128, 0, stream>>>(xp, m, cols, nblocks, qs, ds);
    } else {
        quantize_x_q8_1_dyn_kernel<false><<<qgrid, 128, 0, stream>>>(xp, m, cols, nblocks, qs, ds);
    }
    CUDA_CHECK(cudaGetLastError());
}

void small_gemm_bf16(const void* x_bf16, int m, int cols, const weights::Dense& w, void* out_bf16,
                     void* ws, std::size_t ws_bytes, bool x_q8_ready, const gpu::Facts& facts,
                     const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(out_bf16 != nullptr && ws != nullptr && w.cols == cols &&
                     supports_small_gemm_q8(w, m),
                 "dense::small_gemm_bf16: invalid arguments");
    if (!x_q8_ready) {
        prepare_small_gemm_q8(x_bf16, m, cols, q8_1_needs_sum(w.format), ws, ws_bytes, stream);
    }
    const int nblocks = cols >> 5;
    const std::size_t qs_bytes =
        math::align_up(static_cast<std::size_t>(m) * static_cast<std::size_t>(nblocks) * 8u *
                           sizeof(int32_t),
                       std::size_t{256});
    const auto* qs = reinterpret_cast<const int32_t*>(ws);
    const auto* ds = reinterpret_cast<const float2*>(static_cast<const std::byte*>(ws) + qs_bytes);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const detail::Q8ScratchDev q8 = detail::q8_scratch_for_current_device(stream);
    detail::s8tc_gemv_q8(w, m, qs, ds, static_cast<uint16_t*>(out_bf16), nullptr, facts.sms,
                         use_pdl, use_l2, stream, q8.split_partial, q8.split_done);
}

bool supports_small_gemm_gated_mix(const weights::Dense& down_w, const weights::Dense& up_w, int m,
                                   int silu_rows, int tail_rows, int groups,
                                   int group_dim) noexcept {
    if (groups < 1 || groups > k_gated_mix_max_groups) return false;
    if (silu_rows <= 0 || (silu_rows & 31) != 0 || tail_rows < 0 || tail_rows > 32) return false;
    if ((silu_rows + tail_rows) != down_w.rows || down_w.rows > k_gated_mix_max_rows) return false;
    if (group_dim <= 0 || (group_dim & 31) != 0 || groups * group_dim != up_w.rows) return false;
    if (up_w.cols != silu_rows) return false;

    if (is_split_q8_0_weight(down_w) && is_split_q8_0_weight(up_w)) {
        return m > k_max_decode_m && m <= k_gated_mix_max_m && down_w.cols > 0 &&
               (down_w.cols & 31) == 0;
    }

    if (m <= k_max_batch_decode_m || m > k_gated_mix_max_m) return false;
    if (groups != 4 || silu_rows != 256) return false;
    if (up_w.layout != weights::DenseLayout::s8tc_16x32 || !s8tc_supports_format(up_w.format) ||
        up_w.data == nullptr || up_w.row_map != nullptr ||
        (reinterpret_cast<std::uintptr_t>(up_w.data) & 15u) != 0u) {
        return false;
    }
    return down_w.layout == weights::DenseLayout::s8tc_16x32 &&
           s8tc_supports_format(down_w.format) && down_w.data != nullptr &&
           down_w.row_map == nullptr && (down_w.cols & 255) == 0 && (down_w.cols >> 8) >= 8 &&
           (reinterpret_cast<std::uintptr_t>(down_w.data) & 15u) == 0u;
}

std::size_t small_gemm_gated_mix_scratch_bytes(int m, int in_cols, int down_rows,
                                               int silu_rows) noexcept {
    if (m <= 0 || in_cols <= 0 || down_rows <= 0 || silu_rows <= 0) return 0;
    const std::size_t in_nb = static_cast<std::size_t>(in_cols >> 5);
    const std::size_t lo_nb = static_cast<std::size_t>(silu_rows >> 5);
    const std::size_t in_qs =
        math::align_up(static_cast<std::size_t>(m) * in_nb * 8u * sizeof(int32_t), 256u);
    const std::size_t in_ds =
        math::align_up(static_cast<std::size_t>(m) * in_nb * sizeof(float2), 256u);
    const std::size_t lo_qs =
        math::align_up(static_cast<std::size_t>(m) * lo_nb * 8u * sizeof(int32_t), 256u);
    const std::size_t lo_ds =
        math::align_up(static_cast<std::size_t>(m) * lo_nb * sizeof(float2), 256u);
    const std::size_t part = math::align_up(
        static_cast<std::size_t>(m) * static_cast<std::size_t>(down_rows) * sizeof(float), 256u);
    return in_qs + in_ds + lo_qs + lo_ds + part;
}

void small_gemm_gated_mix(const void* xn_bf16, int m, int in_cols, const weights::Dense& down_w,
                          const weights::Dense& up_w, int silu_rows, int tail_rows, int groups,
                          int group_dim, float pre_scale, float tail_scale, float* tail_out,
                          void* out_bf16, void* tap_out, std::size_t tap_row_elems,
                          std::size_t tap_col_offset, void* ws, std::size_t ws_bytes,
                          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                          int q8_out_slot) {
    SEPPIA_CHECK(xn_bf16 != nullptr && out_bf16 != nullptr && ws != nullptr &&
                     down_w.cols == in_cols &&
                     supports_small_gemm_gated_mix(down_w, up_w, m, silu_rows, tail_rows, groups,
                                                   group_dim),
                 "dense::small_gemm_gated_mix: invalid arguments");
    const std::size_t need =
        small_gemm_gated_mix_scratch_bytes(m, in_cols, down_w.rows, silu_rows);
    SEPPIA_CHECK(ws_bytes >= need, "dense::small_gemm_gated_mix: workspace too small");

    const int in_nb = in_cols >> 5;
    const int lo_nb = silu_rows >> 5;
    const std::size_t in_qs_b =
        math::align_up(static_cast<std::size_t>(m) * in_nb * 8u * sizeof(int32_t), 256u);
    const std::size_t in_ds_b =
        math::align_up(static_cast<std::size_t>(m) * in_nb * sizeof(float2), 256u);
    const std::size_t lo_qs_b =
        math::align_up(static_cast<std::size_t>(m) * lo_nb * 8u * sizeof(int32_t), 256u);
    const std::size_t lo_ds_b =
        math::align_up(static_cast<std::size_t>(m) * lo_nb * sizeof(float2), 256u);
    auto* base = static_cast<std::byte*>(ws);
    auto* in_qs = reinterpret_cast<int32_t*>(base);
    auto* in_ds = reinterpret_cast<float2*>(base + in_qs_b);
    auto* lo_qs = reinterpret_cast<int32_t*>(base + in_qs_b + in_ds_b);
    auto* lo_ds = reinterpret_cast<float2*>(base + in_qs_b + in_ds_b + lo_qs_b);
    auto* part = reinterpret_cast<float*>(base + in_qs_b + in_ds_b + lo_qs_b + lo_ds_b);

    const auto* xn_ptr = static_cast<const __nv_bfloat16*>(xn_bf16);
    const dim3 qgrid(static_cast<unsigned>((m * in_nb + 3) / 4));
    if (q8_1_needs_sum(down_w.format)) {
        quantize_x_q8_1_dyn_kernel<true>
            <<<qgrid, 128, 0, stream>>>(xn_ptr, m, in_cols, in_nb, in_qs, in_ds);
    } else {
        quantize_x_q8_1_dyn_kernel<false>
            <<<qgrid, 128, 0, stream>>>(xn_ptr, m, in_cols, in_nb, in_qs, in_ds);
    }
    CUDA_CHECK(cudaGetLastError());

    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const bool split_q8 = is_split_q8_0_weight(down_w) && is_split_q8_0_weight(up_w);

    const bool emit_q8 = (q8_out_slot >= 0);
    if (emit_q8) {
        SEPPIA_CHECK(m <= k_max_batch_decode_m && (group_dim >> 5) <= detail::k_q8_max_blocks,
                     "dense::small_gemm_gated_mix: q8_out_slot requires m <= 32");
    }

    if (split_q8) {
        const dim3 dgrid(static_cast<unsigned>((down_w.rows + 7) / 8),
                         static_cast<unsigned>((m + 7) / 8));
        if (use_l2) {
            small_gemm_q8_0_down_f32_kernel<l2::Evict::first><<<dgrid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(down_w.data),
                static_cast<const uint16_t*>(down_w.scales), down_w.rows, in_cols, in_qs, in_ds, m,
                part);
        } else {
            small_gemm_q8_0_down_f32_kernel<l2::Evict::none><<<dgrid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(down_w.data),
                static_cast<const uint16_t*>(down_w.scales), down_w.rows, in_cols, in_qs, in_ds, m,
                part);
        }
        CUDA_CHECK(cudaGetLastError());

        const dim3 rgrid(static_cast<unsigned>(m), static_cast<unsigned>((silu_rows + 255) / 256));
        small_gemm_silu_q8_emit_kernel<<<rgrid, 256, 0, stream>>>(
            part, m, down_w.rows, tail_out, lo_qs, lo_ds, silu_rows, tail_rows, lo_nb, pre_scale,
            tail_scale);
        CUDA_CHECK(cudaGetLastError());

        const detail::Q8ScratchDev q8_out =
            emit_q8 ? detail::slot_of(detail::q8_scratch_for_current_device(stream), q8_out_slot)
                    : detail::Q8ScratchDev{};
        const dim3 mgrid(static_cast<unsigned>(group_dim >> 5), static_cast<unsigned>((m + 7) / 8));
        if (use_l2) {
            small_gemm_q8_0_gated_mix_kernel<l2::Evict::first><<<mgrid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(up_w.data), static_cast<const uint16_t*>(up_w.scales),
                silu_rows, groups, group_dim, lo_qs, lo_ds, xn_ptr, m,
                static_cast<uint16_t*>(out_bf16), static_cast<uint16_t*>(tap_out), tap_row_elems,
                tap_col_offset, q8_out.qs, q8_out.ds);
        } else {
            small_gemm_q8_0_gated_mix_kernel<l2::Evict::none><<<mgrid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(up_w.data), static_cast<const uint16_t*>(up_w.scales),
                silu_rows, groups, group_dim, lo_qs, lo_ds, xn_ptr, m,
                static_cast<uint16_t*>(out_bf16), static_cast<uint16_t*>(tap_out), tap_row_elems,
                tap_col_offset, q8_out.qs, q8_out.ds);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const detail::Q8ScratchDev q8 = detail::q8_scratch_for_current_device(stream);
    detail::s8tc_gemv_q8(down_w, m, in_qs, in_ds, nullptr, part, facts.sms, use_pdl, use_l2,
                         stream, q8.split_partial, q8.split_done);

    const dim3 rgrid(static_cast<unsigned>(m), static_cast<unsigned>((silu_rows + 255) / 256));
    small_gemm_silu_q8_emit_kernel<<<rgrid, 256, 0, stream>>>(
        part, m, down_w.rows, tail_out, lo_qs, lo_ds, silu_rows, tail_rows, lo_nb, pre_scale,
        tail_scale);
    CUDA_CHECK(cudaGetLastError());

    const detail::Q8ScratchDev q8_out =
        emit_q8 ? detail::slot_of(q8, q8_out_slot) : detail::Q8ScratchDev{};
    GatedMixSpec mix_spec{};
    mix_spec.groups = groups;
    mix_spec.group_dim = group_dim;
    mix_spec.emit_q8 = emit_q8;
    mix_spec.tap_out = tap_out;
    mix_spec.tap_row_elems = tap_row_elems;
    mix_spec.tap_col_offset = tap_col_offset;
    detail::s8tc_gated_mix_q8(up_w, m, lo_qs, lo_ds, xn_ptr, nullptr, nullptr,
                              static_cast<uint16_t*>(out_bf16), q8_out.qs, q8_out.ds, mix_spec,
                              facts.sms, use_pdl, use_l2, stream);
}

bool supports_bf16_row1_dot(const weights::Dense& w) noexcept {
    return w.format == weights::DenseFormat::bf16 && w.rows == 1 && w.cols > 0 &&
           (w.cols & 7) == 0 && w.row_map == nullptr &&
           (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
}

void bf16_row1_dot(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16,
                   Stream stream) {
    SEPPIA_CHECK(x_bf16 && w.data && out_bf16 && m > 0, "dense::bf16_row1_dot: invalid args");
    SEPPIA_CHECK(supports_bf16_row1_dot(w), "dense::bf16_row1_dot: unsupported weight");
    bf16_row1_dot_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(w.data),
        w.cols, static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

#ifndef SEPPIA_HAS_SM120A
bool supports_block_gemm_120a(const weights::Dense&, int, const gpu::Facts&,
                              const gpu::Paths&) noexcept {
    return false;
}

std::size_t block_gemm_120a_scratch_bytes(const weights::Dense&, int) noexcept {
    return 0;
}

void block_gemm_120a(const void*, int, const weights::Dense&, void*, void*, std::size_t,
                     const gpu::Facts&, const gpu::Paths&, Stream) {
    SEPPIA_CHECK(false, "dense::block_gemm_120a: binary built without sm_120a/sm_120f support");
}
#endif

}  // namespace seppia::kernels::dense
