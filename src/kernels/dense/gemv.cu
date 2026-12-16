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

__device__ __forceinline__ uint32_t splitk_arrive_last_u32(uint32_t* split_done, int tile_idx,
                                                           int arrivals) {
    const uint32_t ticket = atom_add_acq_rel_gpu(split_done + tile_idx, 1u);
    const uint32_t is_last = (ticket == static_cast<uint32_t>(arrivals - 1)) ? 1u : 0u;
    if (is_last != 0u) __stcg(split_done + tile_idx, 0u);
    return is_last;
}

__device__ __forceinline__ float sum_tile_partials_cg(const float* base, int count) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    int k = 0;
    for (; k + 3 < count; k += 4) {
        s0 += __ldcg(base + static_cast<std::size_t>(k + 0) * 128u);
        s1 += __ldcg(base + static_cast<std::size_t>(k + 1) * 128u);
        s2 += __ldcg(base + static_cast<std::size_t>(k + 2) * 128u);
        s3 += __ldcg(base + static_cast<std::size_t>(k + 3) * 128u);
    }
    for (; k < count; ++k) s0 += __ldcg(base + static_cast<std::size_t>(k) * 128u);
    return (s0 + s1) + (s2 + s3);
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
    if (!is_native_format(w.format)) {
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        detail::launch_dp4a_or_tile_gemv(w, m, x_bf16, out_f32, out_bf16, facts.sms, use_pdl,
                                         use_l2, stream);
        return;
    }
    if (m >= 2 && m <= k_max_decode_m && w.layout == weights::DenseLayout::row_major && k != 3072) {
        const int row_tiles = (w.rows + 15) / 16;
        const int target_sms = (facts.sms > 0) ? facts.sms : 128;
        if (row_tiles < target_sms) {
            const int sk4 = pick_native_mma_split_k(w.rows, k, 1, w.format, target_sms, 4);
            const int sk2 =
                (sk4 == 0 || row_tiles * sk4 < target_sms)
                    ? pick_native_mma_split_k(w.rows, k, 1, w.format, target_sms, 2)
                    : 0;
            if (sk2 > sk4 && sk2 > 1) {
                const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
                const bool use_l2 =
                    (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
                launch_native_mma_gemv_splitk<2>(w, x_bf16, m, sk2, out_f32, out_bf16, use_pdl,
                                                 use_l2, stream);
                return;
            }
            if (sk4 > 1) {
                const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
                const bool use_l2 =
                    (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
                launch_native_mma_gemv_splitk<4>(w, x_bf16, m, sk4, out_f32, out_bf16, use_pdl,
                                                 use_l2, stream);
                return;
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
    const int split_k = pick_native_mma_split_k(w.rows, w.cols, 1, w.format, sms);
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

void gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out,
          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    run_gemv(x_bf16, m, k, w, out, nullptr, facts, paths, stream);
}

void gemv_bf16(const void* x_bf16, int m, int k, const weights::Dense& w, void* out_bf16,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    run_gemv(x_bf16, m, k, w, nullptr, static_cast<uint16_t*>(out_bf16), facts, paths, stream);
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

}  // namespace seppia::kernels::dense
