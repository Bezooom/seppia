#include "kernels/common/topk.cuh"
#include "kernels/dense/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

inline constexpr int k_gemv_topk_max_m = 32;

template <weights::DenseFormat Fmt, int NJ, int U, l2::Evict Evict, bool Pred, bool Use256B, int MB>
__device__ __forceinline__ void mma_k_loop_mb(float (&acc)[MB][4], const uint8_t* wa,
                                              const uint8_t* wb, const __nv_bfloat16* x, int K,
                                              int m, int g, std::size_t c0, bool la, bool lb,
                                              uint64_t wpol, uint32_t zero_opaque, bool& waited) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_span_bytes = static_cast<std::size_t>(k_span) * k_elem_bytes;

#pragma unroll 1
    for (int jb = 0; jb < NJ; jb += U) {
        uint4 a_vec[U];
        uint4 b_vec[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
            auto ld_w = [&](const void* p) {
                if constexpr (Use256B) return l2::ld_stream_256b<Evict>(p, wpol);
                else return l2::ld_stream<Evict>(p, wpol);
            };
            if constexpr (Pred) {
                a_vec[u] = la ? ld_w(wa + off) : make_uint4(0u, 0u, 0u, 0u);
                b_vec[u] = lb ? ld_w(wb + off) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                a_vec[u] = ld_w(wa + off);
                b_vec[u] = ld_w(wb + off);
            }
        }
        if (!waited) {
            pdl_wait_fenced(zero_opaque);
            waited = true;
        }
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int row_x = mb * 8 + g;
            const bool lx = (row_x < m);
            const __nv_bfloat16* xp = x + static_cast<std::size_t>(lx ? row_x : 0) * K + c0;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
                const uint4 x0 = lx ? load_x_u4(xp + xoff) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 x1 = (Fmt != weights::DenseFormat::bf16 && lx)
                                     ? load_x_u4(xp + xoff + 8)
                                     : make_uint4(0u, 0u, 0u, 0u);
                mma_step<Fmt, true>(acc[mb], a_vec[u], b_vec[u], x0, x1);
            }
        }
    }
}

template <weights::DenseFormat Fmt, int K, int U, l2::Evict Evict, int MB>
__global__ void __launch_bounds__(128, (MB == 4) ? 2 : 4)
gemv_topk_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                 const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ row_map,
                 int valid_rows, int m, int top_k, uint32_t zero_opaque,
                 float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16 * k_warps;
    constexpr int k_m_cap = MB * 8;
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    static_assert(K % (k_span * U) == 0);
    constexpr int k_nj = K / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;

    __shared__ float sm_vals[k_m_cap][k_gemv_topk_max_k];
    __shared__ int32_t sm_ids[k_m_cap][k_gemv_topk_max_k];
    __shared__ float sm_cvals[k_m_cap][k_tile_rows];
    __shared__ int32_t sm_cids[k_m_cap][k_tile_rows];
    __shared__ int sm_cnt[k_m_cap];
    __shared__ float sm_kth_val[k_m_cap];
    __shared__ int32_t sm_kth_id[k_m_cap];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < m * top_k; i += 32 * k_warps) {
        const int pm = i / top_k;
        const int pk = i % top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < m) {
        sm_cnt[tid] = 0;
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const std::size_t c0 = static_cast<std::size_t>(t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const uint64_t wpol = l2::policy<Evict>();
    bool waited = false;

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int tile_r0 = static_cast<int>(blockIdx.x) * k_tile_rows; tile_r0 < valid_rows;
         tile_r0 += stride) {
        const int r0 = tile_r0 + warp * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;
        const bool valid_a = ra < valid_rows;
        const bool valid_b = rb < valid_rows;

        float acc[MB][4];
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            acc[mb][0] = -INFINITY;
            acc[mb][1] = -INFINITY;
            acc[mb][2] = -INFINITY;
            acc[mb][3] = -INFINITY;
        }
        if (r0 < valid_rows) {
            const int wra = (row_map && valid_a) ? ld_ro_weight_i32(row_map + ra) : ra;
            const int wrb = (row_map && valid_b) ? ld_ro_weight_i32(row_map + rb) : rb;
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
                acc[mb][0] = 0.0f;
                acc[mb][1] = 0.0f;
                acc[mb][2] = 0.0f;
                acc[mb][3] = 0.0f;
            }
            if (r0 + 16 <= valid_rows) {
                const uint8_t* wa = w + static_cast<std::size_t>(wra) * k_row_bytes + c0_bytes;
                const uint8_t* wb = w + static_cast<std::size_t>(wrb) * k_row_bytes + c0_bytes;
                mma_k_loop_mb<Fmt, k_nj, U, Evict, false, true, MB>(
                    acc, wa, wb, x, K, m, g, c0, true, true, wpol, zero_opaque, waited);
            } else {
                const uint8_t* wa =
                    w + static_cast<std::size_t>(valid_a ? wra : 0) * k_row_bytes + c0_bytes;
                const uint8_t* wb =
                    w + static_cast<std::size_t>(valid_b ? wrb : 0) * k_row_bytes + c0_bytes;
                mma_k_loop_mb<Fmt, k_nj, U, Evict, true, true, MB>(
                    acc, wa, wb, x, K, m, g, c0, valid_a, valid_b, wpol, zero_opaque, waited);
            }
            const float sa =
                valid_a ? native_row_scale<Fmt>(scales, static_cast<std::size_t>(wra)) : 0.0f;
            const float sb =
                valid_b ? native_row_scale<Fmt>(scales, static_cast<std::size_t>(wrb)) : 0.0f;
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
                acc[mb][0] = valid_a ? round_bf16(acc[mb][0] * sa) : -INFINITY;
                acc[mb][1] = valid_a ? round_bf16(acc[mb][1] * sa) : -INFINITY;
                acc[mb][2] = valid_b ? round_bf16(acc[mb][2] * sb) : -INFINITY;
                acc[mb][3] = valid_b ? round_bf16(acc[mb][3] * sb) : -INFINITY;
            }
        }

        bool any_beat = false;
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int m0 = mb * 8 + 2 * t;
            const int m1 = m0 + 1;
            if (m0 < m) {
                const float kth_v0 = sm_kth_val[m0];
                const int32_t kth_i0 = sm_kth_id[m0];
                if ((valid_a && common::topk_better(acc[mb][0], ra, kth_v0, kth_i0)) ||
                    (valid_b && common::topk_better(acc[mb][2], rb, kth_v0, kth_i0))) {
                    any_beat = true;
                }
            }
            if (m1 < m) {
                const float kth_v1 = sm_kth_val[m1];
                const int32_t kth_i1 = sm_kth_id[m1];
                if ((valid_a && common::topk_better(acc[mb][1], ra, kth_v1, kth_i1)) ||
                    (valid_b && common::topk_better(acc[mb][3], rb, kth_v1, kth_i1))) {
                    any_beat = true;
                }
            }
        }

        if (__syncthreads_or(any_beat)) {
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
                const int m0 = mb * 8 + 2 * t;
                const int m1 = m0 + 1;
                if (m0 < m) {
                    const float kth_v0 = sm_kth_val[m0];
                    const int32_t kth_i0 = sm_kth_id[m0];
                    if (valid_a && common::topk_better(acc[mb][0], ra, kth_v0, kth_i0)) {
                        const int slot = atomicAdd(&sm_cnt[m0], 1);
                        sm_cvals[m0][slot] = acc[mb][0];
                        sm_cids[m0][slot] = ra;
                    }
                    if (valid_b && common::topk_better(acc[mb][2], rb, kth_v0, kth_i0)) {
                        const int slot = atomicAdd(&sm_cnt[m0], 1);
                        sm_cvals[m0][slot] = acc[mb][2];
                        sm_cids[m0][slot] = rb;
                    }
                }
                if (m1 < m) {
                    const float kth_v1 = sm_kth_val[m1];
                    const int32_t kth_i1 = sm_kth_id[m1];
                    if (valid_a && common::topk_better(acc[mb][1], ra, kth_v1, kth_i1)) {
                        const int slot = atomicAdd(&sm_cnt[m1], 1);
                        sm_cvals[m1][slot] = acc[mb][1];
                        sm_cids[m1][slot] = ra;
                    }
                    if (valid_b && common::topk_better(acc[mb][3], rb, kth_v1, kth_i1)) {
                        const int slot = atomicAdd(&sm_cnt[m1], 1);
                        sm_cvals[m1][slot] = acc[mb][3];
                        sm_cids[m1][slot] = rb;
                    }
                }
            }
            __syncthreads();
            if (tid < m) {
                const int count = sm_cnt[tid];
                for (int i = 0; i < count; ++i) {
                    common::insert_topk_smem(sm_vals[tid], sm_ids[tid], top_k, sm_cvals[tid][i],
                                             sm_cids[tid][i]);
                }
                sm_kth_val[tid] = sm_vals[tid][top_k - 1];
                sm_kth_id[tid] = sm_ids[tid][top_k - 1];
                sm_cnt[tid] = 0;
            }
            __syncthreads();
        }
    }

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < m * top_k; i += 32 * k_warps) {
        const int pm = i / top_k;
        const int pk = i % top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[pm][pk];
        stage_ids[out_idx] = sm_ids[pm][pk];
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int K, l2::Evict Evict, int MB>
void launch_gemv_topk_mb(const uint8_t* w, const float* scales, const __nv_bfloat16* x,
                         const int32_t* row_map, int valid_rows, int m, int top_k, int n_blocks,
                         bool use_pdl, Stream stream, float* stage_vals, int32_t* stage_ids) {
    constexpr int k_span = (Fmt == weights::DenseFormat::bf16) ? 32 : 64;
    constexpr int k_u_pref =
        (MB == 1) ? ((Fmt == weights::DenseFormat::bf16) ? k_mma_u_bf16 : k_mma_u_q_proj) : 2;
    constexpr int k_u = (K % (k_span * k_u_pref) == 0) ? k_u_pref
                        : (K % (k_span * 2) == 0)      ? 2
                                                       : 1;
    launch_dense(gemv_topk_kernel<Fmt, K, k_u, Evict, MB>,
                 dim3(static_cast<unsigned>(n_blocks)), 128, 0, 1, false, use_pdl, stream, w,
                 scales, x, row_map, valid_rows, m, top_k, 0u, stage_vals, stage_ids);
}

template <weights::DenseFormat Fmt, int K, l2::Evict Evict>
void launch_gemv_topk(const uint8_t* w, const float* scales, const __nv_bfloat16* x,
                      const int32_t* row_map, int valid_rows, int m, int top_k, int n_blocks,
                      bool use_pdl, Stream stream, float* stage_vals, int32_t* stage_ids) {
    if (m <= 8) {
        launch_gemv_topk_mb<Fmt, K, Evict, 1>(w, scales, x, row_map, valid_rows, m, top_k, n_blocks,
                                              use_pdl, stream, stage_vals, stage_ids);
    } else if (m <= 16) {
        launch_gemv_topk_mb<Fmt, K, Evict, 2>(w, scales, x, row_map, valid_rows, m, top_k, n_blocks,
                                              use_pdl, stream, stage_vals, stage_ids);
    } else {
        launch_gemv_topk_mb<Fmt, K, Evict, 4>(w, scales, x, row_map, valid_rows, m, top_k, n_blocks,
                                              use_pdl, stream, stage_vals, stage_ids);
    }
}

template <int K, l2::Evict Evict>
void dispatch_gemv_topk_fmt(const weights::Dense& w, const __nv_bfloat16* x, int valid_rows, int m,
                            int top_k, int n_blocks, bool use_pdl, Stream stream,
                            float* stage_vals, int32_t* stage_ids) {
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    switch (w.format) {
        case weights::DenseFormat::bf16:
            launch_gemv_topk<weights::DenseFormat::bf16, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals,
                stage_ids);
            break;
        case weights::DenseFormat::fp8:
            launch_gemv_topk<weights::DenseFormat::fp8, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals,
                stage_ids);
            break;
        case weights::DenseFormat::int8:
            launch_gemv_topk<weights::DenseFormat::int8, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals,
                stage_ids);
            break;
        default:
            SEPPIA_CHECK(false, "dense::gemv_topk: unsupported weight format");
    }
}

}  // namespace

bool supports_gemv_topk(const weights::Dense& w, int m, int top_k) noexcept {
    if (m <= 0 || m > k_gemv_topk_max_m) return false;
    if (top_k <= 0 || top_k > k_gemv_topk_max_k) return false;
    return is_native_format(w.format) && (w.cols == k_head_hidden || w.cols == 2048);
}

void gemv_topk(const void* x_bf16, int m, int k, const weights::Dense& w, int valid_rows, int top_k,
               float* stage_vals, int32_t* stage_ids, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && stage_vals && stage_ids, "dense::gemv_topk: null argument");
    SEPPIA_CHECK(supports_gemv_topk(w, m, top_k) && k == w.cols,
                 "dense::gemv_topk: unsupported shape or format");
    SEPPIA_CHECK(valid_rows >= top_k && valid_rows <= w.rows,
                 "dense::gemv_topk: invalid valid_rows");
    validate_weight(w, k, true);
    const int n_blocks = gemv_topk_blocks(valid_rows);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (k == 2048) {
        if (use_l2) {
            dispatch_gemv_topk_fmt<2048, l2::Evict::first>(w, xp, valid_rows, m, top_k, n_blocks,
                                                           use_pdl, stream, stage_vals, stage_ids);
        } else {
            dispatch_gemv_topk_fmt<2048, l2::Evict::none>(w, xp, valid_rows, m, top_k, n_blocks,
                                                          use_pdl, stream, stage_vals, stage_ids);
        }
    } else if (use_l2) {
        dispatch_gemv_topk_fmt<k_head_hidden, l2::Evict::first>(
            w, xp, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals, stage_ids);
    } else {
        dispatch_gemv_topk_fmt<k_head_hidden, l2::Evict::none>(
            w, xp, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals, stage_ids);
    }
}

}  // namespace seppia::kernels::dense
