#include "kernels/dense/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <weights::DenseFormat Fmt, int Epc>
__device__ __forceinline__ void unpack_vec_weights(uint4 wv, float (&wf)[Epc]) {
    if constexpr (Fmt == weights::DenseFormat::int8) {
        unpack_i8_sm_x16(wv, wf);
    } else {
        unpack_bf16x8(wv, wf);
    }
}

template <int Epc>
__device__ __forceinline__ float dot_vec_weights(const float (&wf)[Epc], const __nv_bfloat16* xm,
                                                 float acc) {
    if constexpr (Epc == 16) {
        float xf_lo[8], xf_hi[8];
        unpack_bf16x8(load_x_u4(xm), xf_lo);
        unpack_bf16x8(load_x_u4(xm + 8), xf_hi);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = fmaf(wf[j], xf_lo[j], acc);
            acc = fmaf(wf[8 + j], xf_hi[j], acc);
        }
    } else {
        float xf[8];
        unpack_bf16x8(load_x_u4(xm), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(wf[j], xf[j], acc);
    }
    return acc;
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int k_ch, int k_batch, l2::Evict Evict>
__device__ __forceinline__ void vec_k_accum(const uint8_t* wr, const __nv_bfloat16* x, int col_base,
                                            uint64_t wpol, uint32_t zero_opaque, float (&acc)[M],
                                            bool do_pdl = true) {
    static_assert(k_ch % k_batch == 0);
    auto load_w = [&](int s) {
        return l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(s) * Lanes * 16, wpol);
    };
    auto accum_one = [&](uint4 wv, int s) {
        constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
        const int col = col_base + s * Lanes * k_epc;
        float wf[k_epc];
        unpack_vec_weights<Fmt, k_epc>(wv, wf);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = dot_vec_weights<k_epc>(wf, x + static_cast<std::size_t>(m) * K + col,
                                            acc[m]);
        }
    };
    auto batch_step = [&](int base) {
        uint4 wv[k_batch];
#pragma unroll
        for (int b = 0; b < k_batch; ++b) wv[b] = load_w(base + b);
        if (do_pdl && base == 0) pdl_wait_fenced(zero_opaque);
#pragma unroll
        for (int b = 0; b < k_batch; ++b) accum_one(wv[b], base + b);
    };
    if constexpr (k_batch == k_ch) {
        batch_step(0);
    } else if constexpr (M == 1) {
        uint4 ring[k_batch];
#pragma unroll
        for (int b = 0; b < k_batch; ++b) ring[b] = load_w(b);
        if (do_pdl) pdl_wait_fenced(zero_opaque);
#pragma unroll 1
        for (int base = 0; base < k_ch; base += k_batch) {
#pragma unroll
            for (int b = 0; b < k_batch; ++b) {
                const int s = base + b;
                const uint4 wv = ring[b];
                if (s + k_batch < k_ch) ring[b] = load_w(s + k_batch);
                accum_one(wv, s);
            }
        }
    } else {
#pragma unroll 1
        for (int base = 0; base < k_ch; base += k_batch) batch_step(base);
    }
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int k_ch, int k_batch, class Epi,
          bool Gather, l2::Evict Evict>
__device__ __forceinline__ bool gemv_vec_row(const uint8_t* __restrict__ w,
                                             const float* __restrict__ scales, uint32_t zero_opaque,
                                             const Epi& epi, const int32_t* __restrict__ row_map,
                                             int row, int gl, uint64_t wpol, bool do_pdl) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(K) * (Fmt != weights::DenseFormat::bf16 ? 1 : 2);
    const int in = epi.input_of(row);
    if (in < 0) return false;
    const __nv_bfloat16* x = epi.x_of(in);
    const std::size_t wrow = Gather ? static_cast<std::size_t>(ld_ro_weight_i32(row_map + row))
                                    : static_cast<std::size_t>(row);
    const uint8_t* wr = w + wrow * k_row_bytes + static_cast<std::size_t>(gl) * 16;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    vec_k_accum<Fmt, K, M, Lanes, k_ch, k_batch, Evict>(wr, x, gl * k_epc, wpol, zero_opaque, acc,
                                                        do_pdl);

    const float scale = native_row_scale<Fmt>(scales, wrow);
    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = group_reduce_sum<Lanes>(acc[m]) * scale;
    if constexpr (Epi::k_scatter) {
        if (gl == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
        }
    } else {
        epi.store(row, v, gl, lane_group_mask<Lanes>());
    }
    return true;
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int Block, class Epi, bool Gather,
          l2::Evict Evict>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(Block, 512 / Block) gemv_vec_kernel(const uint8_t* __restrict__ w,
#else
__global__ void __launch_bounds__(Block) gemv_vec_kernel(const uint8_t* __restrict__ w,
#endif
                                                         const float* __restrict__ scales, int rows,
                                                         uint32_t zero_opaque, Epi epi,
                                                         const int32_t* __restrict__ row_map) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (k_epc * Lanes);
    static_assert(K % (k_epc * Lanes) == 0);
    constexpr int k_batch_step = (k_ch % 4 == 0) ? 4 : ((k_ch % 3 == 0) ? 3 : 2);
    constexpr bool k_split_batch =
        (Fmt != weights::DenseFormat::bf16 && (K % 512) == 0 && k_ch > 4) || (k_ch > 9);
    constexpr int k_batch = (M == 1) ? (k_split_batch ? k_batch_step : k_ch) : 1;
    constexpr int k_rpc = Block / Lanes;

    const int gid = static_cast<int>(threadIdx.x) / Lanes;
    const int gl = static_cast<int>(threadIdx.x) % Lanes;
    const uint64_t wpol = l2::policy<Evict>();

    if constexpr (M == 1) {
        const int grid_x = static_cast<int>(gridDim.x);
        const int stride = k_rpc * grid_x;
        const int row0 = gid * grid_x + static_cast<int>(blockIdx.x);
        bool pdl_pending = true;
#pragma unroll 1
        for (int row = row0; row < rows; row += stride) {
            if (gemv_vec_row<Fmt, K, M, Lanes, k_ch, k_batch, Epi, Gather, Evict>(
                    w, scales, zero_opaque, epi, row_map, row, gl, wpol, pdl_pending)) {
                pdl_pending = false;
            }
        }
    } else {
        const int row = static_cast<int>(blockIdx.x) * k_rpc + gid;
        if (row < rows) {
            gemv_vec_row<Fmt, K, M, Lanes, k_ch, k_batch, Epi, Gather, Evict>(
                w, scales, zero_opaque, epi, row_map, row, gl, wpol, true);
        }
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int K, int M, int NJ, int U, class Epi, l2::Evict Evict>
__device__ __forceinline__ bool mma_run_rows(
    float (&c)[4], const uint8_t* w, int rows, int r0, int ia, int ib, int wra, int wrb,
    std::size_t c0, std::size_t c0_bytes, int g, bool lx, uint64_t wpol, uint32_t zero_opaque,
    const Epi& epi) {
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(K) * ((Fmt != weights::DenseFormat::bf16) ? 1 : 2);
    bool waited = false;
    const int in0 = (Epi::k_inputs == 1) ? 0 : __shfl_sync(0xFFFFFFFFu, ia, 0);
    const bool uniform_valid =
        (Epi::k_inputs == 1) ? (r0 + 16 <= rows)
                             : ((in0 >= 0) && __all_sync(0xFFFFFFFFu, ia == in0 && ib == in0));
    if (uniform_valid) {
        const uint8_t* wa = w + static_cast<std::size_t>(wra) * k_row_bytes + c0_bytes;
        const uint8_t* wb = w + static_cast<std::size_t>(wrb) * k_row_bytes + c0_bytes;
        const __nv_bfloat16* xp = epi.x_of(in0) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
        mma_k_loop<Fmt, NJ, U, Evict, false, true>(c, wa, wb, xp, true, true, lx, wpol,
                                                   zero_opaque, waited);
    } else {
        auto run_pred = [&](int cur) {
            const bool la = (ia == cur);
            const bool lb = (ib == cur);
            const uint8_t* wa = w + static_cast<std::size_t>(la ? wra : 0) * k_row_bytes + c0_bytes;
            const uint8_t* wb = w + static_cast<std::size_t>(lb ? wrb : 0) * k_row_bytes + c0_bytes;
            const __nv_bfloat16* xp = epi.x_of(cur) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
            mma_k_loop<Fmt, NJ, U, Evict, true, true>(c, wa, wb, xp, la, lb, lx, wpol,
                                                      zero_opaque, waited);
        };
        if constexpr (Epi::k_inputs == 1) {
            run_pred(0);
        } else {
#pragma unroll 1
            for (int i = 0; i < Epi::k_inputs; ++i) {
                if (__any_sync(0xFFFFFFFFu, ia == i || ib == i)) run_pred(i);
            }
        }
    }
    return uniform_valid;
}

template <weights::DenseFormat Fmt, int K, int M, int WarpsPerCta, int U, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * WarpsPerCta, 4)
gemv_mma_nosync_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                       uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    static_assert(Epi::k_scatter);
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    static_assert(K % (k_span * U) == 0);
    constexpr int k_nj = K / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = (static_cast<int>(blockIdx.x) * WarpsPerCta + warp) * 16;
    if (r0 >= rows) return;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = ra < rows ? epi.input_of(ra) : -1;
    const int ib = rb < rows ? epi.input_of(rb) : -1;
    const std::size_t c0 = static_cast<std::size_t>(t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    const int wra = (Gather && ia >= 0) ? ld_ro_weight_i32(row_map + ra) : ra;
    const int wrb = (Gather && ib >= 0) ? ld_ro_weight_i32(row_map + rb) : rb;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t wpol = l2::policy<Evict>();
    const bool lx = (g < M);
    mma_run_rows<Fmt, K, M, k_nj, U, Epi, Evict>(c, w, rows, r0, ia, ib, wra, wrb, c0, c0_bytes, g, lx, wpol, zero_opaque, epi);

    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (ia >= 0) {
        const float sa = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wra));
        if (m0 < M) epi.store1(ra, m0, c[0] * sa);
        if (m1 < M) epi.store1(ra, m1, c[1] * sa);
    }
    if (ib >= 0) {
        const float sb = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wrb));
        if (m0 < M) epi.store1(rb, m0, c[2] * sb);
        if (m1 < M) epi.store1(rb, m1, c[3] * sb);
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int K, int M, int SplitK, int U, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK, (SplitK <= 4) ? 4 : 1)
gemv_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    // Stride 17 avoids 2-way bank conflicts during MMA store and epilogue coalesced read.
    __shared__ float cs[SplitK][8][17];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = ra < rows ? epi.input_of(ra) : -1;
    const int ib = rb < rows ? epi.input_of(rb) : -1;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    const int wra = (Gather && ia >= 0) ? ld_ro_weight_i32(row_map + ra) : ra;
    const int wrb = (Gather && ib >= 0) ? ld_ro_weight_i32(row_map + rb) : rb;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t wpol = l2::policy<Evict>();
    const bool lx = (g < M);
    const bool uniform_valid =
        mma_run_rows<Fmt, K, M, k_nj, U, Epi, Evict>(c, w, rows, r0, ia, ib, wra, wrb, c0,
                                                     c0_bytes, g, lx, wpol, zero_opaque, epi);

    cs[warp][2 * t][g] = c[0];
    cs[warp][2 * t + 1][g] = c[1];
    cs[warp][2 * t][g + 8] = c[2];
    cs[warp][2 * t + 1][g + 8] = c[3];
    __syncthreads();

    auto total = [&](int r, int m) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < SplitK; ++k) s += cs[k][m][r];
        return s;
    };
    auto wrow_epi = [&](int r) {
        return Gather ? static_cast<std::size_t>(ld_ro_weight_i32(row_map + r))
                      : static_cast<std::size_t>(r);
    };
    if constexpr (Epi::k_scatter) {
        for (int k = threadIdx.x; k < 16 * M; k += 32 * SplitK) {
            const int m = k >> 4;
            const int r = k & 15;
            const int row = r0 + r;
            if (row < rows && (uniform_valid || epi.input_of(row) >= 0)) {
                epi.store1(row, m, total(r, m) * native_row_scale<Fmt>(scales, wrow_epi(row)));
            }
        }
    } else if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        const int row = r0 + r;
        if (row < rows) {
            const float scale = native_row_scale<Fmt>(scales, wrow_epi(row));
            float y[M];
#pragma unroll
            for (int m = 0; m < M; ++m) y[m] = total(r, m) * scale;
            epi.store_row(row, y);
        }
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int K, int Block, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(Block)
gemv_wo_vec_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                   uint32_t zero_opaque, Epi epi) {
    constexpr int k_lanes = 32;
    constexpr int k_wpb = Block >> 5;
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (k_lanes * k_epc);
    static_assert(K % (k_lanes * k_epc) == 0);
    constexpr int k_batch = (k_ch <= 6) ? k_ch : ((k_ch % 3 == 0) ? 3 : 2);
    static_assert(k_ch % k_batch == 0);
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_wpb + warp;
    if (row >= rows) return;

    const uint64_t wpol = l2::policy<Evict>();
    const __nv_bfloat16* x = epi.x_of(0);
    const uint8_t* wr =
        w + static_cast<std::size_t>(row) * k_row_bytes + static_cast<std::size_t>(lane) * 16;
    float acc[1] = {0.0f};
    vec_k_accum<Fmt, K, 1, k_lanes, k_ch, k_batch, Evict>(wr, x, lane * k_epc, wpol, zero_opaque,
                                                          acc);
    const float v =
        warp_reduce_sum(acc[0]) * native_row_scale<Fmt>(scales, static_cast<std::size_t>(row));
    if (lane == 0) {
        const float y[1] = {v};
        epi.store_row(row, y);
    }
}

template <weights::DenseFormat Fmt, int K, int M, int SplitK, int U, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK, (SplitK <= 4) ? 4 : 1)
gemv_wo_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                   uint32_t zero_opaque, Epi epi) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;
    // Stride 17 avoids 2-way SMEM bank conflicts during MMA store and epilogue read.
    __shared__ float cs[SplitK][8][17];

    const int b = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(gridDim.x);
    const int r0 = static_cast<int>((static_cast<std::int64_t>(b) * rows) / nb);
    const int r1 = static_cast<int>((static_cast<std::int64_t>(b + 1) * rows) / nb);
    const int cnt = r1 - r0;
    if (cnt <= 0) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const bool la = (g < cnt);
    const bool lb = (g + 8 < cnt);
    const uint8_t* wa = w + static_cast<std::size_t>(r0 + (la ? g : 0)) * k_row_bytes + c0_bytes;
    const uint8_t* wb =
        w + static_cast<std::size_t>(r0 + (lb ? (g + 8) : 0)) * k_row_bytes + c0_bytes;
    const bool lx = (g < M);
    const __nv_bfloat16* xp = epi.x_of(0) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
    const uint64_t wpol = l2::policy<Evict>();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool waited = false;
    if (cnt == 16) {
        mma_k_loop<Fmt, k_nj, U, Evict, false, true>(c, wa, wb, xp, true, true, lx, wpol,
                                                     zero_opaque, waited);
    } else {
        mma_k_loop<Fmt, k_nj, U, Evict, true, true>(c, wa, wb, xp, la, lb, lx, wpol, zero_opaque,
                                                    waited);
    }

    if (la) {
        cs[warp][2 * t][g] = c[0];
        cs[warp][2 * t + 1][g] = c[1];
    }
    if (lb) {
        cs[warp][2 * t][g + 8] = c[2];
        cs[warp][2 * t + 1][g + 8] = c[3];
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < cnt) {
        const int r = static_cast<int>(threadIdx.x);
        const int row = r0 + r;
        const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(row));
        float y[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < SplitK; ++k) s += cs[k][m][r];
            y[m] = s * scale;
        }
        epi.store_row(row, y);
    }
    pdl_trigger();
}

bool prefer_int8_m1_tc(const gpu::Facts& facts, const gpu::Paths& paths, bool allow_tc_hint) {
    if (paths.dense_m1 == gpu::DenseM1Path::tensor_core) return true;
    if (!allow_tc_hint || facts.cc() < 90 || facts.sms <= 0 || facts.sm_clock_khz <= 0 ||
        facts.mem_bw_gbps == 0) {
        return false;
    }
    const double issue_per_s = 4.0 * static_cast<double>(facts.sms) * facts.sm_clock_khz * 1e3;
    const double bytes_per_s = static_cast<double>(facts.mem_bw_gbps) * 1e9;
    return issue_per_s < bytes_per_s;
}

template <weights::DenseFormat k_f, int K, class E, l2::Evict k_evict>
void launch_wo_vec(int rows, int sms, bool use_pdl, Stream stream, const uint8_t* wp,
                   const float* sc, E epi) {
    auto launch = [&](auto block_c) {
        constexpr int k_block = decltype(block_c)::value;
        constexpr int k_wpb = k_block >> 5;
        const int blocks = (rows + k_wpb - 1) / k_wpb;
        launch_dense(gemv_wo_vec_kernel<k_f, K, k_block, E, k_evict>,
                     dim3(static_cast<unsigned>(blocks)), k_block, 0, 1, false, use_pdl, stream, wp,
                     sc, rows, 0u, epi);
    };
    if (sms > 0 && (rows % 6) == 0 && ((rows / 6) % sms) == 0) {
        launch(std::integral_constant<int, 192>{});
    } else if (has_high_tail(rows, 4, sms)) {
        launch(std::integral_constant<int, 64>{});
    } else {
        launch(std::integral_constant<int, 128>{});
    }
}

template <weights::DenseFormat k_f, int K, int k_m, int k_sk, int k_u, class E, l2::Evict k_evict>
void launch_wo_mma(int grid_x, int rows, bool use_pdl, Stream stream, const uint8_t* wp,
                   const float* sc, E epi) {
    launch_dense(gemv_wo_mma_kernel<k_f, K, k_m, k_sk, k_u, E, k_evict>,
                 dim3(static_cast<unsigned>(grid_x)), k_sk * 32, 0, 1, false, use_pdl, stream, wp,
                 sc, rows, 0u, epi);
}

template <weights::DenseFormat Fmt, int K, int M, int Block, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(Block, (Block <= 128) ? 8 : ((Block <= 256 && M <= 2) ? 4 : 2))
gemv_row_wide_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                     uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    static_assert(Epi::k_inputs == 1);
    static_assert(M >= 1 && M <= 4);
    constexpr int k_warps = Block >> 5;
    constexpr bool k_use_u2 = (Fmt != weights::DenseFormat::bf16) && (K == Block * 8);
    constexpr int k_epc = (Fmt == weights::DenseFormat::bf16 || k_use_u2) ? 8 : 16;
    constexpr int k_step_elems = Block * k_epc;
    static_assert((K % k_step_elems) == 0);
    constexpr int k_steps = K / k_step_elems;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;
    __shared__ float sm_red[k_warps][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int phys_row = (Gather && row_map != nullptr) ? ld_ro_weight_i32(row_map + row) : row;
    const uint8_t* wr = w + static_cast<std::size_t>(phys_row) * k_row_bytes;
    const __nv_bfloat16* x = epi.x_of(0);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if constexpr (k_use_u2) {
        const uint2 w0 = l2::ld_stream_u2_256b<Evict>(wr + static_cast<std::size_t>(tid) * 8, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u2_m<Fmt, M>(w0, x, K, tid * 8, acc);
    } else if constexpr (k_steps == 1) {
        const uint4 w0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u4_m<Fmt, M>(w0, x, K, tid * k_epc, acc);
    } else {
        uint4 r0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        uint4 r1 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + Block) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
#pragma unroll
        for (int s = 0; s < k_steps; s += 2) {
            const uint4 w0 = r0;
            if (s + 2 < k_steps) {
                r0 = l2::ld_stream_256b<Evict>(
                    wr + static_cast<std::size_t>((s + 2) * Block + tid) * 16, wpol);
            }
            accum_native_u4_m<Fmt, M>(w0, x, K, (s * Block + tid) * k_epc, acc);
            if (s + 1 < k_steps) {
                const uint4 w1 = r1;
                if (s + 3 < k_steps) {
                    r1 = l2::ld_stream_256b<Evict>(
                        wr + static_cast<std::size_t>((s + 3) * Block + tid) * 16, wpol);
                }
                accum_native_u4_m<Fmt, M>(w1, x, K, ((s + 1) * Block + tid) * k_epc, acc);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[warp][m] = part;
    }
    __syncthreads();
    if constexpr (Epi::k_scatter) {
        if (tid < M) {
            float tot = 0.0f;
#pragma unroll
            for (int w_i = 0; w_i < k_warps; ++w_i) tot += sm_red[w_i][tid];
            const float y = tot * native_row_scale<Fmt>(scales, static_cast<std::size_t>(phys_row));
            epi.store1(row, tid, y);
        }
    } else if (tid == 0) {
        const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(phys_row));
        float yv[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float tot = 0.0f;
#pragma unroll
            for (int w_i = 0; w_i < k_warps; ++w_i) tot += sm_red[w_i][m];
            yv[m] = tot * scale;
        }
        epi.store_row(row, yv);
    }
    pdl_trigger();
}

template <weights::DenseFormat k_f, int K, int k_m, int Block, class E, bool Gather,
          l2::Evict k_evict>
void launch_row_wide(int rows, bool use_pdl, Stream stream, const uint8_t* wp, const float* sc,
                     E epi, const int32_t* rm) {
    launch_dense(gemv_row_wide_kernel<k_f, K, k_m, Block, E, Gather, k_evict>,
                 dim3(static_cast<unsigned>(rows)), Block, 0, 1, false, use_pdl, stream, wp, sc,
                 rows, 0u, epi, rm);
}

template <weights::DenseFormat k_f, int K, int k_m, int k_sk, int Uq, class E, bool Gather,
          l2::Evict k_evict>
void launch_mma_sk(int rows, bool use_pdl, Stream stream, const uint8_t* wp, const float* sc, E epi,
                   const int32_t* rm) {
    constexpr int k_span = (k_f == weights::DenseFormat::bf16) ? 32 : 64;
    constexpr int k_u_pref = (k_f == weights::DenseFormat::bf16) ? k_mma_u_bf16 : Uq;
    constexpr int k_ks = K / k_sk;
    constexpr int k_u = (k_ks % (k_span * k_u_pref) == 0) ? k_u_pref
                        : (k_ks % (k_span * 4) == 0)      ? 4
                        : (k_ks % (k_span * 2) == 0)      ? 2
                                                          : 1;
    const dim3 blocks(static_cast<unsigned>((rows + 15) / 16));
    launch_dense(gemv_mma_kernel<k_f, K, k_m, k_sk, k_u, E, Gather, k_evict>, blocks, 32 * k_sk, 0,
                 1, false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
}

template <weights::DenseFormat k_f, int K, int k_m, int k_t, int k_b, class E, bool Gather,
          l2::Evict k_evict>
void launch_vec(int rows, bool use_pdl, Stream stream, const uint8_t* wp, const float* sc, E epi,
                const int32_t* rm, int grid_override = 0) {
    constexpr int k_rpc = k_b / k_t;
    const int nblocks = (grid_override > 0) ? grid_override : ((rows + k_rpc - 1) / k_rpc);
    launch_dense(gemv_vec_kernel<k_f, K, k_m, k_t, k_b, E, Gather, k_evict>,
                 dim3(static_cast<unsigned>(nblocks)), k_b, 0, 1, false, use_pdl, stream, wp, sc,
                 rows, 0u, epi, rm);
}

template <int K, int Block, int SplitK, int Uq, class E, bool Gather, bool AllowInt8TcHint,
          int k_m, l2::Evict k_evict, weights::DenseFormat k_f>
void launch_gemv_native(const weights::Dense& w, const gpu::Facts& facts, const gpu::Paths& paths,
                        Stream stream, E epi) {
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    const int32_t* rm = w.row_map;
    const int rows = w.rows;

    constexpr bool k_is_wo = !Gather && !E::k_scatter && (K == 3072);
    if constexpr (k_is_wo) {
        if constexpr (k_m == 1) {
            launch_wo_vec<k_f, K, E, k_evict>(rows, facts.sms, use_pdl, stream, wp, sc, epi);
            return;
        } else if constexpr (k_m >= 2) {
            const int waves =
                (facts.sms > 0) ? ((rows + 16 * facts.sms - 1) / (16 * facts.sms)) : 1;
            const int grid_x =
                (facts.sms > 0) ? std::min(waves * facts.sms, rows) : ((rows + 15) / 16);
            constexpr int k_u = (k_f == weights::DenseFormat::bf16) ? 3 : 4;
            if (waves == 1 && facts.sms > 0) {
                launch_wo_mma<k_f, K, k_m, 8, 3, E, k_evict>(grid_x, rows, use_pdl, stream, wp, sc,
                                                             epi);
            } else if (facts.sms > 0 && facts.sms < 112) {
                launch_wo_mma<k_f, K, k_m, 2, k_u, E, k_evict>(grid_x, rows, use_pdl, stream, wp,
                                                               sc, epi);
            } else {
                launch_wo_mma<k_f, K, k_m, 4, k_u, E, k_evict>(grid_x, rows, use_pdl, stream, wp,
                                                               sc, epi);
            }
            return;
        }
    }

    constexpr bool k_vec_small_m =
        (k_f != weights::DenseFormat::bf16) && E::k_scatter && (K == 2304) && (Block == 256) &&
        ((k_m == 2) || (E::k_inputs == 1 && k_m >= 2 && k_m <= 4));
    if constexpr (k_vec_small_m) {
        const bool compact_l2 =
            (facts.cc() < 89) || (facts.l2_bytes > 0 && facts.l2_bytes < (32ULL << 20));
        const bool large_single = (E::k_inputs == 1) && (facts.sms > 0) &&
                                  (rows >= facts.sms * 16) && (!compact_l2 || k_m <= 3);
        if (!prefer_int8_m1_tc(facts, paths, AllowInt8TcHint) && (k_m == 2 || large_single)) {
            if constexpr (E::k_inputs > 1) {
                if (facts.cc() < 89) {
                    launch_vec<k_f, K, k_m, 16, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
                } else {
                    launch_vec<k_f, K, k_m, 16, 64, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                        sc, epi, rm);
                }
            } else {
                launch_vec<k_f, K, k_m, 16, 256, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                     epi, rm);
            }
            return;
        }
    }

    constexpr bool k_nosync_mma = E::k_scatter && (E::k_inputs == 1) && (K == 2304) && (k_m >= 2);
    if constexpr (k_nosync_mma) {
        constexpr int k_w = 4;
        constexpr int k_u = (k_f == weights::DenseFormat::bf16) ? 3 : 4;
        const dim3 blocks(static_cast<unsigned>((rows + 16 * k_w - 1) / (16 * k_w)));
        launch_dense(gemv_mma_nosync_kernel<k_f, K, k_m, k_w, k_u, E, Gather, k_evict>, blocks,
                     32 * k_w, 0, 1, false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
        return;
    }

    auto run_mma = [&]() {
        const int blocks_x = (rows + 15) / 16;
        if constexpr ((K == 2048 && SplitK == 4) || (K == 8192 && SplitK == 8)) {
            if (facts.sms > 0 && blocks_x * SplitK < facts.sms) {
                launch_mma_sk<k_f, K, k_m, 16, Uq, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                       sc, epi, rm);
                return;
            }
        }
        launch_mma_sk<k_f, K, k_m, SplitK, Uq, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                   epi, rm);
    };
    if constexpr (k_m == 1 && Block > 0) {
        const bool force_tc = (paths.dense_m1 == gpu::DenseM1Path::tensor_core);
        const bool use_tc = (k_f == weights::DenseFormat::int8)
                                ? prefer_int8_m1_tc(facts, paths, AllowInt8TcHint)
                                : force_tc;
        if (use_tc) {
            run_mma();
            return;
        }
        constexpr int k_t =
            (k_f == weights::DenseFormat::bf16 || (E::k_inputs == 1 && (K % 512) == 0)) ? 32 : 16;
        if constexpr (k_f != weights::DenseFormat::bf16 && Block == 256 && E::k_inputs > 1) {
            if (facts.cc() < 89 || facts.cc() >= 100) {
                const int grid_x = pick_persistent_grid(rows, 8, facts.sms, 8);
                launch_vec<k_f, K, k_m, k_t, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                      epi, rm, grid_x);
            } else {
                const int grid_x = pick_persistent_grid(rows, 4, facts.sms, 16);
                launch_vec<k_f, K, k_m, k_t, 64, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                     epi, rm, grid_x);
            }
            return;
        }
        if constexpr (Block == 256 && E::k_inputs == 1 && k_t == 32 &&
                      (K == 512 || K == 2048 || K == 4096)) {
            if (facts.sms > 0 && rows < 24 * facts.sms) {
                if constexpr (K == 4096) {
                    launch_row_wide<k_f, K, 1, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                        sc, epi, rm);
                } else if constexpr (K == 2048) {
                    if (rows <= 256) {
                        launch_row_wide<k_f, K, 1, 256, E, Gather, k_evict>(rows, use_pdl, stream,
                                                                            wp, sc, epi, rm);
                    } else {
                        launch_row_wide<k_f, K, 1, 128, E, Gather, k_evict>(rows, use_pdl, stream,
                                                                            wp, sc, epi, rm);
                    }
                } else if constexpr (K == 512) {
                    launch_row_wide<k_f, K, 1, 64, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                       sc, epi, rm);
                }
                return;
            }
        }
        if constexpr (Block == 256 && E::k_inputs == 1 && k_t == 32) {
            const int target_ctas = (facts.sms > 0) ? (2 * facts.sms) : 0;
            if (target_ctas > 0 && ((rows + 7) / 8) < target_ctas) {
                if (((rows + 3) / 4) < target_ctas && rows >= 32) {
                    launch_vec<k_f, K, k_m, 32, 64, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                        sc, epi, rm);
                } else {
                    launch_vec<k_f, K, k_m, 32, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
                }
                return;
            }
        }
        launch_vec<k_f, K, k_m, k_t, Block, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc, epi,
                                                                rm);
    } else if constexpr (k_m == 1 && K == 8192 && E::k_inputs == 1) {
        if (rows >= 32 && rows <= 512) {
            launch_row_wide<k_f, 8192, 1, 256, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                   epi, rm);
            return;
        }
        run_mma();
    } else if constexpr (k_m >= 2 && k_m <= 4 && k_f == weights::DenseFormat::bf16 &&
                         E::k_inputs == 1 && E::k_scatter && (K == 2048 || K == 8192)) {
        if (rows >= 32 && rows <= 512) {
            if constexpr (K == 8192) {
                launch_row_wide<k_f, 8192, k_m, 256, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
            } else if (rows <= 256) {
                launch_row_wide<k_f, 2048, k_m, 256, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
            } else {
                launch_row_wide<k_f, 2048, k_m, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
            }
            return;
        }
        run_mma();
    } else {
        run_mma();
    }
}

template <int K, int Block, int SplitK, int Uq, class E, bool Gather, bool AllowInt8TcHint,
          int k_m>
void dispatch_gemv_m(const weights::Dense& w, const gpu::Facts& facts, const gpu::Paths& paths,
                     Stream stream, E epi) {
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    l2::dispatch_evict(use_l2, [&](auto evict_tag) {
        constexpr l2::Evict k_evict = decltype(evict_tag)::value;
        SEPPIA_CHECK(w.format != weights::DenseFormat::fp8,
                     "dense: DenseFormat::fp8 must route through fp8_a16");
        if (w.format == weights::DenseFormat::int8) {
            launch_gemv_native<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m, k_evict,
                               weights::DenseFormat::int8>(w, facts, paths, stream, epi);
        } else {
            launch_gemv_native<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m, k_evict,
                               weights::DenseFormat::bf16>(w, facts, paths, stream, epi);
        }
    });
}

template <int K, int Block, int SplitK, int Uq, template <int> class Epi, bool Gather,
          bool AllowInt8TcHint, class Make>
void dispatch_gemv_impl(const weights::Dense& w, int m, const gpu::Facts& facts,
                        const gpu::Paths& paths, Stream stream, Make make) {
    dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
        constexpr int k_m = decltype(mc)::value;
        using E = Epi<k_m>;
        dispatch_gemv_m<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m>(
            w, facts, paths, stream, make(mc));
    });
}

template <int K, int Block, int SplitK, int Uq, template <int> class Epi, bool AllowInt8TcHint,
          class Make>
void dispatch_gemv(const weights::Dense& w, int m, const gpu::Facts& facts,
                   const gpu::Paths& paths, Stream stream, Make make) {
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_gemv_impl<K, Block, SplitK, Uq, Epi, decltype(gather_tag)::value, AllowInt8TcHint>(
            w, m, facts, paths, stream, make);
    });
}

}  // namespace

namespace detail {

void launch_native_gemv(const void* x_bf16, int m, int k, const weights::Dense& w,
                        float* out_f32, uint16_t* out_bf16, const gpu::Facts& facts,
                        const gpu::Paths& paths, Stream stream) {
    auto make = [&](auto mc) {
        constexpr int k_m = std::decay_t<decltype(mc)>::value;
        return GemvEpi<k_m>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16};
    };
    if (k == 256) {
        dispatch_gemv<256, 256, 2, 2, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 512) {
        dispatch_gemv<512, 256, 2, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 2048) {
        dispatch_gemv<2048, 256, 4, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 2304) {
        dispatch_gemv<2304, 256, k_proj_splitk, k_mma_u_q_proj, GemvEpi, false>(w, m, facts, paths,
                                                                                stream, make);
    } else if (k == 3072) {
        dispatch_gemv<3072, 32, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 4096) {
        dispatch_gemv<4096, 256, 16, k_mma_u_q_proj, GemvEpi, false>(w, m, facts, paths, stream,
                                                                     make);
    } else if (k == 6144) {
        dispatch_gemv<6144, 0, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 6912) {
        dispatch_gemv<6912, 0, 12, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 8192) {
        dispatch_gemv<8192, 0, 8, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 9216) {
        dispatch_gemv<9216, 0, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 10240) {
        dispatch_gemv<10240, 0, 8, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else {
        SEPPIA_CHECK(false, "dense::gemv: unsupported native k");
    }
}

}  // namespace detail

void proj(const void* xin_bf16, int m, const weights::Dense& w, const int* segments, int nseg,
          float* out, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(xin_bf16 && segments && out && nseg > 0, "dense::proj: invalid argument");
    validate_weight(w, k_h, true);
    if (w.format == weights::DenseFormat::fp8 && w.layout == weights::DenseLayout::row_major) {
        detail::fp8_a16_proj(xin_bf16, m, w, segments, nseg, out, facts, paths, stream);
        return;
    }
    if (!is_native_format(w.format)) {
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        detail::launch_dp4a_or_tile_proj(w, m, xin_bf16, segments, nseg, out, facts.sms, use_pdl,
                                         use_l2, stream);
        return;
    }
    auto make = [&](auto mc) {
        constexpr int k_m = decltype(mc)::value;
        return ProjEpi<k_m>{static_cast<const __nv_bfloat16*>(xin_bf16), segments, nseg, w.rows, out};
    };
    dispatch_gemv<k_h, 256, k_proj_splitk, k_mma_u_q_proj, ProjEpi, true>(w, m, facts, paths,
                                                                          stream, make);
}

void proj_conv(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
               float* conv_state, float* out, float* conv_hist, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && conv_w && conv_state && out, "dense::proj_conv: null argument");
    SEPPIA_CHECK(w.rows == k_h, "dense::proj_conv: w.rows must be 2304");
    validate_weight(w, 3072, false);
    if (w.format == weights::DenseFormat::fp8 && w.layout == weights::DenseLayout::row_major) {
        detail::fp8_a16_proj_conv(x_bf16, m, w, conv_w, conv_state, out, conv_hist, nullptr, facts,
                                  paths, stream);
        return;
    }
    if (!is_native_format(w.format)) {
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        detail::launch_dp4a_or_tile_conv(w, m, x_bf16, conv_w, conv_state, out, conv_hist, nullptr,
                                         facts.sms, use_pdl, use_l2, stream);
        return;
    }
    dispatch_gemv_impl<3072, 32, k_conv_splitk, k_mma_u_q, ConvEpi, false, false>(
        w, m, facts, paths, stream, [&](auto mc) {
            constexpr int k_m = decltype(mc)::value;
            return ConvEpi<k_m>{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state, out,
                               conv_hist};
        });
}

void proj_conv_tree(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
                    float* conv_state, float* out, float* conv_hist, const uint8_t* tree_mask,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    if (tree_mask == nullptr || m == 1) {
        proj_conv(x_bf16, m, w, conv_w, conv_state, out, conv_hist, facts, paths, stream);
        return;
    }
    SEPPIA_CHECK(x_bf16 && conv_w && conv_state && out, "dense::proj_conv_tree: null argument");
    SEPPIA_CHECK(w.rows == k_h, "dense::proj_conv_tree: w.rows must be 2304");
    validate_weight(w, 3072, false);
    if (w.format == weights::DenseFormat::fp8 && w.layout == weights::DenseLayout::row_major) {
        detail::fp8_a16_proj_conv(x_bf16, m, w, conv_w, conv_state, out, conv_hist, tree_mask,
                                  facts, paths, stream);
        return;
    }
    if (!is_native_format(w.format)) {
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        detail::launch_dp4a_or_tile_conv(w, m, x_bf16, conv_w, conv_state, out, conv_hist,
                                         tree_mask, facts.sms, use_pdl, use_l2, stream);
        return;
    }
    dispatch_gemv_impl<3072, 32, k_conv_splitk, k_mma_u_q, ConvTreeEpi, false, false>(
        w, m, facts, paths, stream, [&](auto mc) {
            constexpr int k_m = decltype(mc)::value;
            return ConvTreeEpi<k_m>{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state,
                                   out, conv_hist, tree_mask};
        });
}

void head(const void* x_bf16, int m, const weights::Dense& w, float* out, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && out, "dense::head: null argument");
    validate_weight(w, k_h, true);
    if (w.format == weights::DenseFormat::fp8 && w.layout == weights::DenseLayout::row_major) {
        fp8_a16_f32(x_bf16, m, w, out, w.rows, true, 30.0f, Fp8A16Workspace{}, facts, paths, stream);
        return;
    }
    if (!is_native_format(w.format)) {
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        detail::launch_dp4a_or_tile_head(w, m, x_bf16, out, facts.sms, use_pdl, use_l2, stream);
        return;
    }
    auto make = [&](auto mc) {
        constexpr int k_m = decltype(mc)::value;
        return HeadEpi<k_m>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out};
    };
    dispatch_gemv<k_h, 256, k_head_splitk, k_mma_u_q_proj, HeadEpi, false>(w, m, facts, paths,
                                                                           stream, make);
}

}  // namespace seppia::kernels::dense
