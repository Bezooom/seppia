#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/s8tc_tiles.cuh"
#include "kernels/dense/small_gemm.h"
#include "kernels/dense/weight_tile_dp4a.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

constexpr int k_hc_mix_max_m = 64;
constexpr int k_hc_mix_max_rows = 1024;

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
    detail::s8tc_gemv_q8(w, m, qs, ds, static_cast<uint16_t*>(out_bf16), nullptr, facts.sms,
                         use_pdl, use_l2, stream);
}

bool supports_small_gemm_hc_mix(const weights::Dense& down_w, const weights::Dense& up_w, int m,
                                int silu_rows, int tail_rows, int groups, int group_dim) noexcept {
    if (m <= k_max_decode_m || m > k_hc_mix_max_m) return false;
    if (groups != 4 || silu_rows != 256 || tail_rows < 0 || tail_rows > 32) return false;
    if ((silu_rows + tail_rows) != down_w.rows || down_w.rows > k_hc_mix_max_rows) return false;
    if (group_dim <= 0 || (group_dim & 31) != 0 || groups * group_dim != up_w.rows) return false;
    if (up_w.layout != weights::DenseLayout::s8tc_16x32 || up_w.cols != 256 ||
        !s8tc_supports_format(up_w.format) || up_w.data == nullptr || up_w.row_map != nullptr ||
        (reinterpret_cast<std::uintptr_t>(up_w.data) & 15u) != 0u) {
        return false;
    }
    return down_w.layout == weights::DenseLayout::s8tc_16x32 &&
           s8tc_supports_format(down_w.format) && down_w.data != nullptr &&
           down_w.row_map == nullptr && (down_w.cols & 255) == 0 && (down_w.cols >> 8) >= 8 &&
           (reinterpret_cast<std::uintptr_t>(down_w.data) & 15u) == 0u;
}

std::size_t small_gemm_hc_mix_scratch_bytes(int m, int hc_dim, int down_rows,
                                            int silu_rows) noexcept {
    if (m <= 0 || hc_dim <= 0 || down_rows <= 0 || silu_rows <= 0) return 0;
    const std::size_t in_nb = static_cast<std::size_t>(hc_dim >> 5);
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

void small_gemm_hc_mix(const void* xn_bf16, int m, int hc_dim, const weights::Dense& down_w,
                       const weights::Dense& up_w, int silu_rows, int tail_rows, int groups,
                       int group_dim, float pre_scale, float tail_scale, float* tail_out,
                       void* out_bf16, void* tap_out, std::size_t tap_row_elems,
                       std::size_t tap_col_offset, void* ws, std::size_t ws_bytes,
                       const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(xn_bf16 != nullptr && out_bf16 != nullptr && ws != nullptr &&
                     down_w.cols == hc_dim &&
                     supports_small_gemm_hc_mix(down_w, up_w, m, silu_rows, tail_rows, groups,
                                                group_dim),
                 "dense::small_gemm_hc_mix: invalid arguments");
    const std::size_t need = small_gemm_hc_mix_scratch_bytes(m, hc_dim, down_w.rows, silu_rows);
    SEPPIA_CHECK(ws_bytes >= need, "dense::small_gemm_hc_mix: workspace too small");

    const int in_nb = hc_dim >> 5;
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
        quantize_x_q8_1_dyn_kernel<true><<<qgrid, 128, 0, stream>>>(xn_ptr, m, hc_dim, in_nb, in_qs,
                                                                    in_ds);
    } else {
        quantize_x_q8_1_dyn_kernel<false><<<qgrid, 128, 0, stream>>>(xn_ptr, m, hc_dim, in_nb,
                                                                     in_qs, in_ds);
    }
    CUDA_CHECK(cudaGetLastError());

    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    detail::s8tc_gemv_q8(down_w, m, in_qs, in_ds, nullptr, part, facts.sms, use_pdl, use_l2,
                         stream);

    const dim3 rgrid(static_cast<unsigned>(m), static_cast<unsigned>((silu_rows + 255) / 256));
    small_gemm_silu_q8_emit_kernel<<<rgrid, 256, 0, stream>>>(
        part, m, down_w.rows, tail_out, lo_qs, lo_ds, silu_rows, tail_rows, lo_nb, pre_scale,
        tail_scale);
    CUDA_CHECK(cudaGetLastError());

    GatedMixSpec mix_spec{};
    mix_spec.groups = groups;
    mix_spec.group_dim = group_dim;
    mix_spec.emit_q8 = false;
    mix_spec.tap_out = tap_out;
    mix_spec.tap_row_elems = tap_row_elems;
    mix_spec.tap_col_offset = tap_col_offset;
    detail::s8tc_gated_mix_q8(up_w, m, lo_qs, lo_ds, xn_ptr, nullptr, nullptr,
                              static_cast<uint16_t*>(out_bf16), nullptr, nullptr, mix_spec,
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
