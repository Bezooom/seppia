#include "kernels/dense/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

enum class NativeMmaOp { silu, swiglu, gemv };

__device__ __forceinline__ float sum_tile_partials_cg(const float* base, int count,
                                                      std::size_t stride = 128u) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    int k = 0;
    for (; k + 3 < count; k += 4) {
        s0 += __ldcg(base + static_cast<std::size_t>(k + 0) * stride);
        s1 += __ldcg(base + static_cast<std::size_t>(k + 1) * stride);
        s2 += __ldcg(base + static_cast<std::size_t>(k + 2) * stride);
        s3 += __ldcg(base + static_cast<std::size_t>(k + 3) * stride);
    }
    for (; k < count; ++k) s0 += __ldcg(base + static_cast<std::size_t>(k) * stride);
    return (s0 + s1) + (s2 + s3);
}

template <weights::DenseFormat Fmt, l2::Evict Evict, NativeMmaOp Op, int MBlocks, int Warps = 4>
__global__ void __launch_bounds__(Warps * 32, (Warps == 2) ? 8 : ((Warps == 4) ? 4 : 2))
gemv_native_mma_wide_kernel(const uint8_t* __restrict__ w0, const float* __restrict__ s0,
                            const int32_t* __restrict__ row_map, int rows, int cols,
                            const __nv_bfloat16* __restrict__ x, int active_m,
                            float* __restrict__ split_partial, uint32_t* __restrict__ split_done,
                            uint16_t* __restrict__ out_bf16, float* __restrict__ tail_out,
                            int silu_rows, int tail_rows, float pre_scale, float tail_scale,
                            uint32_t zero_opaque) {
    static_assert(Fmt == weights::DenseFormat::bf16 || Fmt == weights::DenseFormat::int8);
    static_assert(Op == NativeMmaOp::gemv || Op == NativeMmaOp::silu);
    static_assert(MBlocks >= 2 && MBlocks <= 4);
    static_assert(Warps == 2 || Warps == 4 || Warps == 8);
    constexpr int k_warps = Warps;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_epi_steps = (k_threads >= 128) ? 1 : (128 / k_threads);
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_unit = k_warps * k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_unit_bytes = static_cast<std::size_t>(k_unit) * k_elem_bytes;
    __shared__ float cs[k_warps][8][17];
    __shared__ uint32_t s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int r0 = bx * 16;
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);

    const int total_units = cols / k_unit;
    const int u_beg = (total_units * sk) / split_k;
    const int u_end = (total_units * (sk + 1)) / split_k;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool la = (ra < rows);
    const bool lb = (rb < rows);
    const bool has_rm = (Op == NativeMmaOp::silu) && (row_map != nullptr);
    const int wra = la ? (has_rm ? ld_ro_weight_i32(row_map + ra) : ra) : 0;
    const int wrb = lb ? (has_rm ? ld_ro_weight_i32(row_map + rb) : rb) : 0;

    const std::size_t row_bytes = static_cast<std::size_t>(cols) * k_elem_bytes;
    const std::size_t warp_c0 = static_cast<std::size_t>(warp * k_span + t * k_cpl);
    const uint8_t* wa_base = w0 + static_cast<std::size_t>(wra) * row_bytes + warp_c0 * k_elem_bytes;
    const uint8_t* wb_base = w0 + static_cast<std::size_t>(wrb) * row_bytes + warp_c0 * k_elem_bytes;
    const uint64_t wpol = l2::policy<Evict>();

    const __nv_bfloat16* xp_base[MBlocks];
    bool lx[MBlocks];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        const int gm = mb * 8 + g;
        lx[mb] = (gm < active_m);
        xp_base[mb] = x + static_cast<std::size_t>(lx[mb] ? gm : 0) * cols + warp_c0;
    }

    float c[MBlocks][4];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        c[mb][0] = 0.0f;
        c[mb][1] = 0.0f;
        c[mb][2] = 0.0f;
        c[mb][3] = 0.0f;
    }

    bool waited = false;
    if constexpr (Fmt == weights::DenseFormat::bf16) {
        auto step_bf16 = [&](uint4 a0, uint4 b0, std::size_t xoff) {
            const uint32_t af0[4] = {a0.x, b0.x, a0.y, b0.y};
            const uint32_t af1[4] = {a0.z, b0.z, a0.w, b0.w};
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                const uint4 x0 =
                    lx[mb] ? load_x_u4(xp_base[mb] + xoff) : make_uint4(0u, 0u, 0u, 0u);
                mma_m16n8k16_bf16(c[mb], af0, x0.x, x0.y);
                mma_m16n8k16_bf16(c[mb], af1, x0.z, x0.w);
            }
        };
        int u = u_beg;
#pragma unroll 1
        for (; u + 1 < u_end; u += 2) {
            const std::size_t off0 = static_cast<std::size_t>(u) * k_unit_bytes;
            const std::size_t off1 = off0 + k_unit_bytes;
            const uint4 a0 = ld_stream_256b_pred<Evict>(wa_base + off0, la, wpol);
            const uint4 b0 = ld_stream_256b_pred<Evict>(wb_base + off0, lb, wpol);
            const uint4 a1 = ld_stream_256b_pred<Evict>(wa_base + off1, la, wpol);
            const uint4 b1 = ld_stream_256b_pred<Evict>(wb_base + off1, lb, wpol);
            if (!waited) {
                pdl_wait_fenced(zero_opaque);
                waited = true;
            }
            const std::size_t xoff0 = static_cast<std::size_t>(u) * k_unit;
            step_bf16(a0, b0, xoff0);
            step_bf16(a1, b1, xoff0 + k_unit);
        }
        if (u < u_end) {
            const std::size_t off0 = static_cast<std::size_t>(u) * k_unit_bytes;
            const uint4 a0 = ld_stream_256b_pred<Evict>(wa_base + off0, la, wpol);
            const uint4 b0 = ld_stream_256b_pred<Evict>(wb_base + off0, lb, wpol);
            if (!waited) {
                pdl_wait_fenced(zero_opaque);
                waited = true;
            }
            step_bf16(a0, b0, static_cast<std::size_t>(u) * k_unit);
        }
    } else {
        auto lo = [](uint32_t w) { return i8_sm_lo_to_bf16x2(w); };
        auto hi = [](uint32_t w) { return i8_sm_hi_to_bf16x2(w); };
#pragma unroll 1
        for (int u = u_beg; u < u_end; ++u) {
            const std::size_t off = static_cast<std::size_t>(u) * k_unit;
            const uint4 a0 = ld_stream_256b_pred<Evict>(wa_base + off, la, wpol);
            const uint4 b0 = ld_stream_256b_pred<Evict>(wb_base + off, lb, wpol);
            if (!waited) {
                pdl_wait_fenced(zero_opaque);
                waited = true;
            }
            const uint32_t af0[4] = {lo(a0.x), lo(b0.x), hi(a0.x), hi(b0.x)};
            const uint32_t af1[4] = {lo(a0.y), lo(b0.y), hi(a0.y), hi(b0.y)};
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                const uint4 x0 =
                    lx[mb] ? load_x_u4(xp_base[mb] + off) : make_uint4(0u, 0u, 0u, 0u);
                mma_m16n8k16_bf16(c[mb], af0, x0.x, x0.y);
                mma_m16n8k16_bf16(c[mb], af1, x0.z, x0.w);
            }
            const uint32_t af2[4] = {lo(a0.z), lo(b0.z), hi(a0.z), hi(b0.z)};
            const uint32_t af3[4] = {lo(a0.w), lo(b0.w), hi(a0.w), hi(b0.w)};
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                const uint4 x1 =
                    lx[mb] ? load_x_u4(xp_base[mb] + off + 8) : make_uint4(0u, 0u, 0u, 0u);
                mma_m16n8k16_bf16(c[mb], af2, x1.x, x1.y);
                mma_m16n8k16_bf16(c[mb], af3, x1.z, x1.w);
            }
        }
    }
    if (!waited) pdl_wait_fenced(zero_opaque);

    auto sum_warps = [&](int pm, int pr) {
        float s = cs[0][pm][pr] + cs[1][pm][pr];
        if constexpr (k_warps >= 4) s += cs[2][pm][pr] + cs[3][pm][pr];
        if constexpr (k_warps == 8) {
            s += (cs[4][pm][pr] + cs[5][pm][pr]) + (cs[6][pm][pr] + cs[7][pm][pr]);
        }
        return s;
    };

    auto store_out = [&](int gm, int row, float tot) {
        if constexpr (Op == NativeMmaOp::gemv) {
            (void)row_map;
            (void)tail_out;
            (void)silu_rows;
            (void)tail_rows;
            (void)pre_scale;
            (void)tail_scale;
            const float scale = native_row_scale<Fmt>(s0, static_cast<std::size_t>(row));
            out_bf16[static_cast<std::size_t>(gm) * rows + row] = f32_to_bf16_bits(tot * scale);
        } else {
            const int phys_row = (row_map != nullptr) ? ld_ro_weight_i32(row_map + row) : row;
            const float scale = native_row_scale<Fmt>(s0, static_cast<std::size_t>(phys_row));
            const float scaled = round_bf16(tot * scale) * pre_scale;
            if (row < silu_rows) {
                out_bf16[static_cast<std::size_t>(gm) * silu_rows + row] =
                    f32_to_bf16_bits(silu_f32(scaled));
            } else if (tail_out != nullptr && (row - silu_rows) < tail_rows) {
                tail_out[static_cast<std::size_t>(gm) * tail_rows + (row - silu_rows)] =
                    tail_scale / (1.0f + expf(-scaled));
            }
        }
    };

    if (split_k == 1) {
#pragma unroll
        for (int mb = 0; mb < MBlocks; ++mb) {
            if (mb > 0) __syncthreads();
            mma_store_tile_smem(cs[warp], c[mb], g, t);
            __syncthreads();
            const int m_base = mb * 8;
#pragma unroll
            for (int e = 0; e < k_epi_steps; ++e) {
                const int slot = tid + e * k_threads;
                if (slot < 128) {
                    const int pm = slot >> 4;
                    const int pr = slot & 15;
                    const int gm = m_base + pm;
                    const int row = r0 + pr;
                    if (gm < active_m && row < rows) store_out(gm, row, sum_warps(pm, pr));
                }
            }
        }
        pdl_trigger();
        return;
    }

    constexpr std::size_t k_sk_stride = static_cast<std::size_t>(MBlocks) * 128u;
    const std::size_t tile_base =
        static_cast<std::size_t>(bx) * static_cast<std::size_t>(split_k) * k_sk_stride;
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if (mb > 0) __syncthreads();
        mma_store_tile_smem(cs[warp], c[mb], g, t);
        __syncthreads();
        const int m_base = mb * 8;
        float* const p_dst = split_partial + tile_base +
                             static_cast<std::size_t>(sk) * k_sk_stride +
                             static_cast<std::size_t>(mb) * 128u;
#pragma unroll
        for (int e = 0; e < k_epi_steps; ++e) {
            const int slot = tid + e * k_threads;
            if (slot < 128) {
                const int pm = slot >> 4;
                const int pr = slot & 15;
                const int gm = m_base + pm;
                const int row = r0 + pr;
                if (gm < active_m && row < rows) __stcg(p_dst + slot, sum_warps(pm, pr));
            }
        }
    }
    __syncthreads();
    if (tid == 0) s_last = splitk_arrive_last_u32(split_done, bx, split_k);
    __syncthreads();
    if (s_last == 0u) return;

    constexpr int k_total_slots = MBlocks * 128;
    for (int idx = tid; idx < k_total_slots; idx += k_threads) {
        const int mb = idx >> 7;
        const int slot = idx & 127;
        const int pm = slot >> 4;
        const int pr = slot & 15;
        const int gm = mb * 8 + pm;
        const int row = r0 + pr;
        if (gm < active_m && row < rows) {
            const float* const p_base =
                split_partial + tile_base + static_cast<std::size_t>(mb) * 128u;
            const float tot = sum_tile_partials_cg(p_base + slot, split_k, k_sk_stride);
            store_out(gm, row, tot);
        }
    }
    pdl_trigger();
}

int pick_bf16_split_k(int rows, int cols, int m_blocks, int sms, int warps) noexcept {
    const int k_unit = warps * 32;
    if (k_unit <= 0 || (cols % k_unit) != 0) return 1;
    const int total_units = cols / k_unit;
    const int row_tiles = (rows + 15) / 16;
    if (total_units < 2 || row_tiles <= 0 || row_tiles > k_q8_done_max_tiles) return 1;
    const std::size_t per_sk =
        static_cast<std::size_t>(row_tiles) * static_cast<std::size_t>(m_blocks) * 128u;
    if (per_sk == 0 || per_sk > k_q8_partial_floats) return 1;
    const int cap_sk = static_cast<int>(std::min<std::size_t>(8, k_q8_partial_floats / per_sk));
    const int max_sk = std::min(total_units / 2, cap_sk);
    const int target = (sms > 0) ? sms : 128;
    int split_k = 1;
    while (split_k * 2 <= max_sk && row_tiles * (split_k * 2) <= target) split_k *= 2;
    return split_k;
}

int pick_native_wide_split_k(int rows, int cols, int m_blocks, weights::DenseFormat fmt, int sms,
                             int warps) noexcept {
    if (fmt == weights::DenseFormat::bf16) {
        return pick_bf16_split_k(rows, cols, m_blocks, sms, warps);
    }
    const int k_unit = warps * 64;
    if (k_unit <= 0 || (cols % k_unit) != 0) return 1;
    const int total_units = cols / k_unit;
    const int row_tiles = (rows + 15) / 16;
    if (total_units <= 1 || row_tiles <= 0 || row_tiles > k_q8_done_max_tiles) return 1;
    const std::size_t per_sk =
        static_cast<std::size_t>(row_tiles) * static_cast<std::size_t>(m_blocks) * 128u;
    if (per_sk == 0 || per_sk > k_q8_partial_floats) return 1;
    const int cap_sk = static_cast<int>(std::min<std::size_t>(16, k_q8_partial_floats / per_sk));
    const int max_sk = std::min(total_units, cap_sk);
    const int target = (sms > 0) ? sms : 128;
    int split_k = 1;
    while (split_k * 2 <= max_sk && row_tiles * split_k < target) split_k *= 2;
    return split_k;
}

template <NativeMmaOp Op, int MBlocks, int Warps>
void launch_native_mma_wide_impl(const weights::Dense& w, const void* x_bf16, int m, int split_k,
                                 uint16_t* out_bf16, float* tail_out, const SiluQ8Spec& spec,
                                 bool use_pdl, bool use_l2, Stream stream) {
    const Q8ScratchDev scratch =
        (split_k > 1) ? q8_scratch_for_current_device(stream) : Q8ScratchDev{};
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), static_cast<unsigned>(split_k), 1u);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    dispatch_native_mma(w.format, use_l2, [&](auto fc, auto ec) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fc)>::value;
        constexpr l2::Evict k_ev = std::decay_t<decltype(ec)>::value;
        if constexpr (k_fmt == weights::DenseFormat::bf16 && Warps == 2) {
            return;
        } else if constexpr (k_fmt == weights::DenseFormat::int8 && Warps == 8) {
            return;
        } else {
            launch_dense(gemv_native_mma_wide_kernel<k_fmt, k_ev, Op, MBlocks, Warps>, grid,
                         Warps * 32, 0, 1, false, use_pdl, stream,
                         static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales),
                         w.row_map, w.rows, w.cols, xp, m, scratch.split_partial,
                         scratch.split_done, out_bf16, tail_out, spec.silu_rows, spec.tail_rows,
                         spec.pre_scale, spec.tail_scale, 0u);
        }
    });
}

template <NativeMmaOp Op>
void dispatch_native_mma_wide(const weights::Dense& w, const void* x_bf16, int m,
                              uint16_t* out_bf16, float* tail_out, const SiluQ8Spec& spec, int sms,
                              bool use_pdl, bool use_l2, Stream stream) {
    const int target_sms = (sms > 0) ? sms : 128;
    const int m_blocks = std::max(2, (m + 7) / 8);
    const int row_tiles = (w.rows + 15) / 16;
    int split_k = 1;
    int warps = 4;
    if (w.format == weights::DenseFormat::bf16) {
        const int sk8 = pick_bf16_split_k(w.rows, w.cols, m_blocks, target_sms, 8);
        if (sk8 > 1) {
            split_k = sk8;
            warps = 8;
        } else if (row_tiles < target_sms) {
            split_k = pick_bf16_split_k(w.rows, w.cols, m_blocks, target_sms, 4);
            warps = 4;
        }
    } else {
        const int sk4 =
            pick_native_wide_split_k(w.rows, w.cols, m_blocks, w.format, target_sms, 4);
        const int sk2 =
            (row_tiles * sk4 < target_sms)
                ? pick_native_wide_split_k(w.rows, w.cols, m_blocks, w.format, target_sms, 2)
                : 1;
        const bool use_w2 = (sk4 < 4 && sk2 > sk4 && sk2 > 1);
        split_k = use_w2 ? sk2 : sk4;
        warps = use_w2 ? 2 : 4;
    }
    auto dispatch_warps = [&](auto mb_c) {
        constexpr int k_mb = decltype(mb_c)::value;
        if (warps == 8) {
            launch_native_mma_wide_impl<Op, k_mb, 8>(w, x_bf16, m, split_k, out_bf16, tail_out,
                                                     spec, use_pdl, use_l2, stream);
        } else if (warps == 2) {
            launch_native_mma_wide_impl<Op, k_mb, 2>(w, x_bf16, m, split_k, out_bf16, tail_out,
                                                     spec, use_pdl, use_l2, stream);
        } else {
            launch_native_mma_wide_impl<Op, k_mb, 4>(w, x_bf16, m, split_k, out_bf16, tail_out,
                                                     spec, use_pdl, use_l2, stream);
        }
    };
    if (m_blocks == 2) dispatch_warps(std::integral_constant<int, 2>{});
    else if (m_blocks == 3) dispatch_warps(std::integral_constant<int, 3>{});
    else dispatch_warps(std::integral_constant<int, 4>{});
}

int pick_bf16_fused_split_k(int rows, int cols, int sms) noexcept {
    constexpr int k_unit = 4 * 32;
    if ((cols % k_unit) != 0) return 1;
    const int total_units = cols / k_unit;
    const int row_tiles = (rows + 15) / 16;
    if (total_units < 2 || row_tiles <= 0 || row_tiles > k_q8_done_max_tiles) return 1;
    const std::size_t per_sk = static_cast<std::size_t>(row_tiles) * 128u;
    if (per_sk == 0 || per_sk > k_q8_partial_floats) return 1;
    const int cap_sk = static_cast<int>(std::min<std::size_t>(8, k_q8_partial_floats / per_sk));
    const int max_sk = std::min(total_units / 2, cap_sk);
    const int target = (sms > 0) ? sms : 128;
    int split_k = 1;
    while (split_k * 2 <= max_sk && row_tiles * split_k < target) split_k *= 2;
    return split_k;
}

template <weights::DenseFormat Fmt, l2::Evict Evict, NativeMmaOp Op, int Warps = 4>
__global__ void __launch_bounds__(Warps * 32, (Warps == 2) ? 8 : 4)
gemv_native_mma_fused_kernel(const uint8_t* __restrict__ w0, const float* __restrict__ s0,
                             const uint8_t* __restrict__ w1, const float* __restrict__ s1,
                             const int32_t* __restrict__ row_map, int rows, int cols,
                             const __nv_bfloat16* __restrict__ x, int active_m,
                             float* __restrict__ split_partial, uint32_t* __restrict__ split_done,
                             uint16_t* __restrict__ out_bf16, float* __restrict__ tail_out,
                             int silu_rows, int tail_rows, float pre_scale, float tail_scale,
                             uint32_t zero_opaque) {
    static_assert(Warps == 2 || Warps == 4);
    constexpr int k_warps = Warps;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_epi_steps = 128 / k_threads;
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_unit = k_warps * k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_unit_bytes = static_cast<std::size_t>(k_unit) * k_elem_bytes;
    // Stride 17 avoids 2-way SMEM bank conflicts between MMA store and 16-row coalesced read.
    __shared__ float cs[k_warps][8][17];
    __shared__ uint32_t s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int r0 = bx * 16;
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int mat = (Op == NativeMmaOp::swiglu) ? static_cast<int>(blockIdx.z) : 0;
    const uint8_t* w = (Op == NativeMmaOp::swiglu && mat != 0) ? w1 : w0;

    const int total_units = cols / k_unit;
    const int u_beg = (total_units * sk) / split_k;
    const int u_end = (total_units * (sk + 1)) / split_k;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool la = (ra < rows);
    const bool lb = (rb < rows);
    const bool has_rm = (Op != NativeMmaOp::swiglu) && (row_map != nullptr);
    const int wra = la ? (has_rm ? ld_ro_weight_i32(row_map + ra) : ra) : 0;
    const int wrb = lb ? (has_rm ? ld_ro_weight_i32(row_map + rb) : rb) : 0;

    const std::size_t row_bytes = static_cast<std::size_t>(cols) * k_elem_bytes;
    const std::size_t warp_c0 = static_cast<std::size_t>(warp * k_span + t * k_cpl);
    const uint8_t* wa_base = w + static_cast<std::size_t>(wra) * row_bytes + warp_c0 * k_elem_bytes;
    const uint8_t* wb_base = w + static_cast<std::size_t>(wrb) * row_bytes + warp_c0 * k_elem_bytes;
    const bool lx = (g < active_m);
    const __nv_bfloat16* xp_base = x + static_cast<std::size_t>(lx ? g : 0) * cols + warp_c0;
    const uint64_t wpol = l2::policy<Evict>();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool waited = false;
    int u = u_beg;
#pragma unroll 1
    for (; u + 1 < u_end; u += 2) {
        const std::size_t off0 = static_cast<std::size_t>(u) * k_unit_bytes;
        const std::size_t off1 = off0 + k_unit_bytes;
        const uint4 a0 = ld_stream_256b_pred<Evict>(wa_base + off0, la, wpol);
        const uint4 b0 = ld_stream_256b_pred<Evict>(wb_base + off0, lb, wpol);
        const uint4 a1 = ld_stream_256b_pred<Evict>(wa_base + off1, la, wpol);
        const uint4 b1 = ld_stream_256b_pred<Evict>(wb_base + off1, lb, wpol);
        if (!waited) {
            pdl_wait_fenced(zero_opaque);
            waited = true;
        }
        const std::size_t xoff0 = static_cast<std::size_t>(u) * k_unit;
        mma_load_x_step<Fmt>(c, a0, b0, xp_base + xoff0, lx);
        mma_load_x_step<Fmt>(c, a1, b1, xp_base + xoff0 + k_unit, lx);
    }
    if (u < u_end) {
        const std::size_t off0 = static_cast<std::size_t>(u) * k_unit_bytes;
        const uint4 a0 = ld_stream_256b_pred<Evict>(wa_base + off0, la, wpol);
        const uint4 b0 = ld_stream_256b_pred<Evict>(wb_base + off0, lb, wpol);
        if (!waited) {
            pdl_wait_fenced(zero_opaque);
            waited = true;
        }
        const std::size_t xoff0 = static_cast<std::size_t>(u) * k_unit;
        mma_load_x_step<Fmt>(c, a0, b0, xp_base + xoff0, lx);
    }
    if (!waited) pdl_wait_fenced(zero_opaque);

    mma_store_tile_smem(cs[warp], c, g, t);
    __syncthreads();

    float local_sum[k_epi_steps];
#pragma unroll
    for (int e = 0; e < k_epi_steps; ++e) {
        const int slot = tid + e * k_threads;
        const int pm = slot >> 4;
        const int pr = slot & 15;
        const int row = r0 + pr;
        if (pm < active_m && row < rows) {
            float s = cs[0][pm][pr] + cs[1][pm][pr];
            if constexpr (k_warps == 4) s += cs[2][pm][pr] + cs[3][pm][pr];
            local_sum[e] = s;
        } else {
            local_sum[e] = 0.0f;
        }
    }

    constexpr int k_mats = (Op == NativeMmaOp::swiglu) ? 2 : 1;
    const int arrivals = split_k * k_mats;
    float tot0[k_epi_steps];
    float tot1[k_epi_steps];
#pragma unroll
    for (int e = 0; e < k_epi_steps; ++e) {
        tot0[e] = local_sum[e];
        tot1[e] = 0.0f;
    }
    if (arrivals > 1) {
        const std::size_t tile_base = static_cast<std::size_t>(bx) * arrivals * 128u;
#pragma unroll
        for (int e = 0; e < k_epi_steps; ++e) {
            const int slot = tid + e * k_threads;
            const int pm = slot >> 4;
            const int row = r0 + (slot & 15);
            if (pm < active_m && row < rows) {
                __stcg(split_partial + tile_base +
                           (static_cast<std::size_t>(mat) * split_k + sk) * 128u + slot,
                       local_sum[e]);
            }
        }
        __syncthreads();
        if (tid == 0) s_last = splitk_arrive_last_u32(split_done, bx, arrivals);
        __syncthreads();
        if (s_last == 0u) return;
#pragma unroll
        for (int e = 0; e < k_epi_steps; ++e) {
            const int slot = tid + e * k_threads;
            const int pm = slot >> 4;
            const int row = r0 + (slot & 15);
            if (pm < active_m && row < rows) {
                const float* pbase = split_partial + tile_base + slot;
                tot0[e] = sum_tile_partials_cg(pbase, split_k);
                if constexpr (Op == NativeMmaOp::swiglu) {
                    tot1[e] = sum_tile_partials_cg(
                        pbase + static_cast<std::size_t>(split_k) * 128u, split_k);
                }
            }
        }
    }

#pragma unroll
    for (int e = 0; e < k_epi_steps; ++e) {
        const int slot = tid + e * k_threads;
        const int pm = slot >> 4;
        const int row = r0 + (slot & 15);
        if (pm >= active_m || row >= rows) continue;
        if constexpr (Op == NativeMmaOp::gemv) {
            (void)s1;
            (void)tot1;
            (void)silu_rows;
            (void)tail_rows;
            (void)pre_scale;
            (void)tail_scale;
            const int phys_row = (row_map != nullptr) ? ld_ro_weight_i32(row_map + row) : row;
            const float scale = native_row_scale<Fmt>(s0, static_cast<std::size_t>(phys_row));
            const float v = tot0[e] * scale;
            const std::size_t off = static_cast<std::size_t>(pm) * rows + row;
            if (out_bf16 != nullptr) out_bf16[off] = f32_to_bf16_bits(v);
            else tail_out[off] = round_bf16(v);
        } else if constexpr (Op == NativeMmaOp::silu) {
            (void)s1;
            (void)tot1;
            const int phys_row = (row_map != nullptr) ? ld_ro_weight_i32(row_map + row) : row;
            const float scale = native_row_scale<Fmt>(s0, static_cast<std::size_t>(phys_row));
            const float scaled = round_bf16(tot0[e] * scale) * pre_scale;
            if (row < silu_rows) {
                out_bf16[static_cast<std::size_t>(pm) * silu_rows + row] =
                    f32_to_bf16_bits(silu_f32(scaled));
            } else if (tail_out != nullptr && (row - silu_rows) < tail_rows) {
                tail_out[static_cast<std::size_t>(pm) * tail_rows + (row - silu_rows)] =
                    tail_scale / (1.0f + expf(-scaled));
            }
        } else {
            (void)tail_out;
            (void)silu_rows;
            (void)tail_rows;
            (void)pre_scale;
            (void)tail_scale;
            const float sc_g = native_row_scale<Fmt>(s0, static_cast<std::size_t>(row));
            const float sc_u = native_row_scale<Fmt>(s1, static_cast<std::size_t>(row));
            const float gv = round_bf16(tot0[e] * sc_g);
            const float uv = round_bf16(tot1[e] * sc_u);
            out_bf16[static_cast<std::size_t>(pm) * rows + row] =
                f32_to_bf16_bits(silu_f32(gv) * uv);
        }
    }
    pdl_trigger();
}

template <int Warps>
void launch_native_mma_gemv_splitk(const weights::Dense& w, const void* x_bf16, int m, int split_k,
                                   float* out_f32, uint16_t* out_bf16, bool use_pdl, bool use_l2,
                                   Stream stream) {
    const Q8ScratchDev scratch = q8_scratch_for_current_device(stream);
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), static_cast<unsigned>(split_k), 1u);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    dispatch_native_mma(w.format, use_l2, [&](auto fc, auto ec) {
        launch_dense(gemv_native_mma_fused_kernel<decltype(fc)::value, decltype(ec)::value,
                                                  NativeMmaOp::gemv, Warps>,
                     grid, Warps * 32, 0, 1, false, use_pdl, stream,
                     static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales),
                     static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                     w.row_map, w.rows, w.cols, xp, m, scratch.split_partial, scratch.split_done,
                     out_bf16, out_f32, 0, 0, 0.0f, 0.0f, 0u);
    });
}

void run_gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out_f32,
              uint16_t* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && (out_f32 || out_bf16), "dense::gemv: null argument");
    validate_weight(w, k, true);
    SEPPIA_CHECK(w.format != weights::DenseFormat::exl3,
                 "dense::gemv: call exl3_gemv with caller-owned scratch");
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        SEPPIA_CHECK(w.row_map == nullptr && m >= 1 && m <= k_q8_max_m,
                     "dense::gemv: invalid s8tc_16x32 descriptor");
        prepare_q8_1(x_bf16, m, k, q8_1_needs_sum(w.format), stream, 0);
        const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), 0);
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        detail::s8tc_gemv_q8(w, m, q8.qs, q8.ds, out_bf16, out_f32, facts.sms, use_pdl, use_l2,
                             stream, q8.split_partial, q8.split_done);
        return;
    }
    if (w.format == weights::DenseFormat::fp8 && w.layout == weights::DenseLayout::row_major) {
        if (out_bf16 != nullptr) {
            fp8_a16_bf16(x_bf16, m, w, out_bf16, w.rows, Fp8A16Workspace{}, facts, paths, stream);
        } else {
            fp8_a16_f32(x_bf16, m, w, out_f32, w.rows, true, 0.0f, Fp8A16Workspace{}, facts, paths,
                        stream);
        }
        return;
    }
    if (!is_native_format(w.format)) {
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        detail::launch_dp4a_or_tile_gemv(w, m, x_bf16, out_f32, out_bf16, facts.sms, use_pdl,
                                         use_l2, stream);
        return;
    }
    const bool bf16_row_wide = (w.format == weights::DenseFormat::bf16) && (m <= 4) &&
                               (k == 2048 || k == 8192) && w.rows >= 32 && w.rows <= 512;
    if (m >= 2 && m <= k_max_decode_m && w.layout == weights::DenseLayout::row_major &&
        k != 3072 && !bf16_row_wide) {
        const int row_tiles = (w.rows + 15) / 16;
        const int target_sms = (facts.sms > 0) ? facts.sms : 128;
        if (row_tiles < target_sms) {
            const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
            const bool use_l2 =
                (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
            if (w.format == weights::DenseFormat::bf16) {
                const int sk4 = pick_bf16_fused_split_k(w.rows, k, target_sms);
                if (sk4 > 1) {
                    launch_native_mma_gemv_splitk<4>(w, x_bf16, m, sk4, out_f32, out_bf16, use_pdl,
                                                     use_l2, stream);
                    return;
                }
            } else {
                const int sk4 = pick_native_mma_split_k(w.rows, k, 1, w.format, target_sms, 4);
                const int sk2 =
                    (sk4 == 0 || row_tiles * sk4 < target_sms)
                        ? pick_native_mma_split_k(w.rows, k, 1, w.format, target_sms, 2)
                        : 0;
                if (sk2 > sk4 && sk2 > 1) {
                    launch_native_mma_gemv_splitk<2>(w, x_bf16, m, sk2, out_f32, out_bf16, use_pdl,
                                                     use_l2, stream);
                    return;
                }
                if (sk4 > 1) {
                    launch_native_mma_gemv_splitk<4>(w, x_bf16, m, sk4, out_f32, out_bf16, use_pdl,
                                                     use_l2, stream);
                    return;
                }
            }
        }
    }
    detail::launch_native_gemv(x_bf16, m, k, w, out_f32, out_bf16, facts, paths, stream);
}

}  // namespace

namespace detail {

void validate_weight(const weights::Dense& w, int expected_k, bool allow_row_map) {
    weights::validate_dense(w, expected_k, allow_row_map);
}

void launch_native_mma_silu(const weights::Dense& w, const void* x_bf16, int m,
                            uint16_t* out_bf16, float* tail_out, const SiluQ8Spec& spec,
                            int sms, bool use_pdl, bool use_l2, Stream stream) {
    if (m > k_max_decode_m) {
        dispatch_native_mma_wide<NativeMmaOp::silu>(w, x_bf16, m, out_bf16, tail_out, spec, sms,
                                                    use_pdl, use_l2, stream);
        return;
    }
    const int split_k = (w.format == weights::DenseFormat::bf16)
                            ? pick_bf16_fused_split_k(w.rows, w.cols, sms)
                            : pick_native_mma_split_k(w.rows, w.cols, 1, w.format, sms);
    SEPPIA_CHECK(split_k >= 1, "dense::gemv_silu_q8: native mma split_k scratch overflow");
    const Q8ScratchDev scratch =
        (split_k > 1) ? q8_scratch_for_current_device(stream) : Q8ScratchDev{};
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), static_cast<unsigned>(split_k), 1u);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    dispatch_native_mma(w.format, use_l2, [&](auto fc, auto ec) {
        launch_dense(gemv_native_mma_fused_kernel<decltype(fc)::value, decltype(ec)::value,
                                                  NativeMmaOp::silu>,
                     grid, 128, 0, 1, false, use_pdl, stream,
                     static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales),
                     static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                     w.row_map, w.rows, w.cols, xp, m, scratch.split_partial, scratch.split_done,
                     out_bf16, tail_out, spec.silu_rows, spec.tail_rows, spec.pre_scale,
                     spec.tail_scale, 0u);
    });
}

void launch_native_mma_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up,
                              const void* x_bf16, int m, uint16_t* out_bf16, int sms,
                              bool use_pdl, bool use_l2, Stream stream) {
    const int split_k =
        pick_native_mma_split_k(w_gate.rows, w_gate.cols, 2, w_gate.format, sms);
    SEPPIA_CHECK(split_k >= 1,
                 "dense::gemv_swiglu_bf16_prepared: native mma split_k scratch overflow");
    const Q8ScratchDev scratch = q8_scratch_for_current_device(stream);
    const dim3 grid(static_cast<unsigned>((w_gate.rows + 15) / 16),
                    static_cast<unsigned>(split_k), 2u);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    dispatch_native_mma(w_gate.format, use_l2, [&](auto fc, auto ec) {
        launch_dense(gemv_native_mma_fused_kernel<decltype(fc)::value, decltype(ec)::value,
                                                  NativeMmaOp::swiglu>,
                     grid, 128, 0, 1, false, use_pdl, stream,
                     static_cast<const uint8_t*>(w_gate.data),
                     static_cast<const float*>(w_gate.scales),
                     static_cast<const uint8_t*>(w_up.data),
                     static_cast<const float*>(w_up.scales),
                     static_cast<const int32_t*>(nullptr), w_gate.rows, w_gate.cols, xp, m,
                     scratch.split_partial, scratch.split_done, out_bf16,
                     static_cast<float*>(nullptr), 0, 0, 0.0f, 0.0f, 0u);
    });
}

}  // namespace detail

bool supports_gemv(const weights::Dense& w, int rows) noexcept {
    if (w.format == weights::DenseFormat::exl3) {
        return exl3_supports_gemv(w, rows);
    }
    if (w.format == weights::DenseFormat::mxfp8 ||
        w.format == weights::DenseFormat::mxfp8_block32 ||
        w.format == weights::DenseFormat::nvfp4 ||
        w.format == weights::DenseFormat::fp8_block) {
        return false;
    }
    if (rows <= 0 || rows > k_max_decode_m) return false;
    if (!is_native_format(w.format)) return true;
    return w.cols == 256 || w.cols == 512 || w.cols == 2048 || w.cols == 2304 ||
           w.cols == 3072 || w.cols == 4096 || w.cols == 6144 || w.cols == 6912 ||
           w.cols == 8192 || w.cols == 9216 || w.cols == 10240;
}

bool supports_native_wide_gemv(const weights::Dense& w, int rows) noexcept {
    return rows > k_max_decode_m && rows <= k_max_batch_decode_m &&
           (w.format == weights::DenseFormat::bf16 || w.format == weights::DenseFormat::int8 ||
            w.format == weights::DenseFormat::fp8) &&
           w.layout == weights::DenseLayout::row_major && w.row_map == nullptr &&
           w.zeros == nullptr && w.group_elems == 0 && w.rows > 0 && w.cols > 0 &&
           (w.cols & 255) == 0 &&
           (w.format == weights::DenseFormat::bf16 || w.data == nullptr || w.scales != nullptr) &&
           (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
}

void gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out,
          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    run_gemv(x_bf16, m, k, w, out, nullptr, facts, paths, stream);
}

void gemv_bf16(const void* x_bf16, int m, int k, const weights::Dense& w, void* out_bf16,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    run_gemv(x_bf16, m, k, w, nullptr, static_cast<uint16_t*>(out_bf16), facts, paths, stream);
}

void gemv_bf16_wide(const void* x_bf16, int m, int cols, const weights::Dense& w, void* out_bf16,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_bf16 != nullptr && w.cols == cols && m >= 1 &&
                     m <= k_max_batch_decode_m &&
                     supports_native_wide_gemv(w, std::max(m, k_max_decode_m + 1)),
                 "dense::gemv_bf16_wide: invalid arguments");
    validate_weight(w, cols, false);
    if (w.format == weights::DenseFormat::fp8) {
        fp8_a16_bf16(x_bf16, m, w, out_bf16, w.rows, Fp8A16Workspace{}, facts, paths, stream);
        return;
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    dispatch_native_mma_wide<NativeMmaOp::gemv>(w, x_bf16, m, static_cast<uint16_t*>(out_bf16),
                                                nullptr, SiluQ8Spec{}, facts.sms, use_pdl, use_l2,
                                                stream);
}

void gemv_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w,
                        void* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths,
                        Stream stream, int q8_slot) {
    if (!can_prepare_q8_1(w, m) || w.cols != cols) {
        gemv_bf16(x_bf16, m, cols, w, out_bf16, facts, paths, stream);
        return;
    }
    SEPPIA_CHECK(out_bf16 != nullptr, "dense::gemv_bf16_prepared: null output");
    validate_weight(w, cols, true);
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), q8_slot);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        detail::s8tc_gemv_q8(w, m, q8.qs, q8.ds, out_bf16, nullptr, facts.sms, use_pdl, use_l2,
                             stream, q8.split_partial, q8.split_done);
        return;
    }
    detail::launch_dp4a_gemv_prepared(w, m, q8, x_bf16, static_cast<uint16_t*>(out_bf16),
                                      facts.sms, use_pdl, use_l2, stream);
}

void gemv_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w,
                        void* out_bf16, const Q8Scratch& q8, const gpu::Facts& facts,
                        const gpu::Paths& paths, Stream stream) {
    if (!can_prepare_q8_1(w, m) || w.cols != cols || q8.qs == nullptr || q8.ds == nullptr) {
        gemv_bf16(x_bf16, m, cols, w, out_bf16, facts, paths, stream);
        return;
    }
    SEPPIA_CHECK(out_bf16 != nullptr, "dense::gemv_bf16_prepared: null output");
    validate_weight(w, cols, true);
    const Q8ScratchDev dev{q8.qs, reinterpret_cast<float2*>(q8.ds), nullptr, nullptr};
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        detail::s8tc_gemv_q8(w, m, dev.qs, dev.ds, out_bf16, nullptr, facts.sms, use_pdl, use_l2,
                             stream, nullptr, nullptr);
        return;
    }
    detail::launch_dp4a_gemv_prepared(w, m, dev, x_bf16, static_cast<uint16_t*>(out_bf16),
                                      facts.sms, use_pdl, use_l2, stream);
}

}  // namespace seppia::kernels::dense
