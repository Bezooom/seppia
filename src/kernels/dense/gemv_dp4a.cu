#include "kernels/dense/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(256, 4) gemv_tile_kernel(weights::Dense w, uint32_t zero_opaque,
                                                           Epi epi) {
#else
__global__ void __launch_bounds__(256) gemv_tile_kernel(weights::Dense w, uint32_t zero_opaque,
                                                        Epi epi) {
#endif
    using Tile = WeightTile<Fmt>;
    const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= w.rows) return;
    const int in = epi.input_of(row);
    if (in < 0) return;
    const int phys_row = Gather ? __ldg(w.row_map + row) : row;
    const __nv_bfloat16* x_base = epi.x_of(in);
    const int cols = w.cols;

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int col = lane * 8; col < cols; col += 256) {
        const int block_idx = col / Tile::k_block_k;
        const int sub_k = col % Tile::k_block_k;
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, block_idx);
        if constexpr (M == 1) {
            const uint4 xv = load_x_u4(x_base + col);
            const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
            acc[0] += Tile::dot8(st, sub_k, xb);
        } else {
            float wf[8];
            Tile::decode8_f32(st, sub_k, wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = load_x_u4(x_base + static_cast<std::size_t>(m) * cols + col);
                const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
                acc[m] += detail::dot_f32x8_bf16x2(wf, xb);
            }
        }
    }

    const float scale = Tile::load_row_scale(w, phys_row);
    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]) * scale;
    if constexpr (Epi::k_scatter) {
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
        }
    } else {
        epi.store(row, v, lane, 0xFFFFFFFFu);
    }
}

template <int M, bool NeedsSum, class Epi>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_kernel(int cols, int nblocks, int32_t* __restrict__ q8_qs,
                       float2* __restrict__ q8_ds, Epi epi) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = M * nblocks;
    if (idx >= total) return;
    const int in = static_cast<int>(blockIdx.y);
    const __nv_bfloat16* x_base = epi.x_of(in);
    if (x_base == nullptr) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    const std::size_t out_idx = static_cast<std::size_t>(in) * total + idx;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x_base + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + out_idx * 8, d, &s, lane);
    if (lane == 0) q8_ds[out_idx] = make_float2(d, s);
}

template <int M>
constexpr int k_smallk_min_blocks =
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
    (M <= 2 ? 4 : (M == 3 ? 3 : 2));
#else
    (M <= 4 ? 4 : 2);
#endif

template <int M, int L, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, k_smallk_min_blocks<M>)
gemv_dp4a_q8_smallk_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                           const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(L == 4 || L == 8 || L == 16);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_rows_per_cta = 256 / L;
    const int tid = static_cast<int>(threadIdx.x);
    const int local_row = tid / L;
    const int gl = tid & (L - 1);
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + local_row;
    const bool valid = row < w.rows;
    const int phys_row = (valid && w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int nblocks = w.cols >> 5;
    const uint64_t wpol = l2::policy<Evict>();
    const bool split_aligned16 =
        (w.scales != nullptr) && ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        for (int b = gl; b < nblocks; b += L) {
            const std::size_t gblk = static_cast<std::size_t>(phys_row) * nblocks + b;
            uint32_t wq[8];
            float d = 0.0f;
            if (w.scales != nullptr) {
                const uint8_t* qp = static_cast<const uint8_t*>(w.data) + gblk * 32u;
                d = quant_f16_to_f32(
                    l2::ld_u16_hinted<Evict>(static_cast<const uint16_t*>(w.scales) + gblk, wpol));
                if (split_aligned16) {
                    const uint4 v0 =
                        l2::ld_stream<Evict>(reinterpret_cast<const uint4*>(qp) + 0, wpol);
                    const uint4 v1 =
                        l2::ld_stream<Evict>(reinterpret_cast<const uint4*>(qp) + 1, wpol);
                    wq[0] = v0.x; wq[1] = v0.y; wq[2] = v0.z; wq[3] = v0.w;
                    wq[4] = v1.x; wq[5] = v1.y; wq[6] = v1.z; wq[7] = v1.w;
                } else {
                    const uint2 v0 =
                        detail::ld_u64_stream<Evict>(reinterpret_cast<const uint2*>(qp) + 0, wpol);
                    const uint2 v1 =
                        detail::ld_u64_stream<Evict>(reinterpret_cast<const uint2*>(qp) + 1, wpol);
                    const uint2 v2 =
                        detail::ld_u64_stream<Evict>(reinterpret_cast<const uint2*>(qp) + 2, wpol);
                    const uint2 v3 =
                        detail::ld_u64_stream<Evict>(reinterpret_cast<const uint2*>(qp) + 3, wpol);
                    wq[0] = v0.x; wq[1] = v0.y; wq[2] = v1.x; wq[3] = v1.y;
                    wq[4] = v2.x; wq[5] = v2.y; wq[6] = v3.x; wq[7] = v3.y;
                }
            } else {
                const uint8_t* bp =
                    static_cast<const uint8_t*>(w.data) + gblk * sizeof(BlockQ8_0);
                d = quant_f16_to_f32(l2::ld_u16_hinted<Evict>(bp, wpol));
                const auto* q16 = reinterpret_cast<const uint16_t*>(bp + 2);
#pragma unroll
                for (int i = 0; i < 8; ++i) wq[i] = ld32_b2(q16 + 2 * i);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const std::size_t xb = static_cast<std::size_t>(m) * nblocks + b;
                const int4 x0 = __ldg(reinterpret_cast<const int4*>(q8_qs + xb * 8) + 0);
                const int4 x1 = __ldg(reinterpret_cast<const int4*>(q8_qs + xb * 8) + 1);
                int32_t dp = __dp4a(static_cast<int32_t>(wq[0]), x0.x, 0);
                dp = __dp4a(static_cast<int32_t>(wq[1]), x0.y, dp);
                dp = __dp4a(static_cast<int32_t>(wq[2]), x0.z, dp);
                dp = __dp4a(static_cast<int32_t>(wq[3]), x0.w, dp);
                dp = __dp4a(static_cast<int32_t>(wq[4]), x1.x, dp);
                dp = __dp4a(static_cast<int32_t>(wq[5]), x1.y, dp);
                dp = __dp4a(static_cast<int32_t>(wq[6]), x1.z, dp);
                dp = __dp4a(static_cast<int32_t>(wq[7]), x1.w, dp);
                acc[m] = fmaf(d * __ldg(q8_ds + xb).x, static_cast<float>(dp), acc[m]);
            }
        }
    }

    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = group_reduce_sum<L>(acc[m]);
    if (valid && gl == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
    }
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, (M <= 3 ? 4 : 3))
gemv_dp4a_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs_base,
                 const float2* __restrict__ q8_ds_base, uint32_t zero_opaque, Epi epi) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4 || WarpsPerRow == 8);
    static_assert(WarpsPerRow == 1 || (Epi::k_inputs == 1 && Epi::k_scatter));
    constexpr int k_rows_per_cta = 8 / WarpsPerRow;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / WarpsPerRow;
    const int sk = warp % WarpsPerRow;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    bool valid = row < w.rows;
    const int in = valid ? epi.input_of(row) : -1;
    if (in < 0) valid = false;
    const int phys_row = (valid && w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int cols = w.cols;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        const std::size_t in_off = static_cast<std::size_t>(in) * M * nblocks;
        const int32_t* q8_qs = q8_qs_base + in_off * 8;
        const float2* q8_ds = q8_ds_base + in_off;
        dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>(w, phys_row, sk, nchunks, q8_qs, q8_ds, nblocks,
                                                   wpol, lane, acc);
    }

    if constexpr (WarpsPerRow == 1) {
        if (!valid) return;
        float v[M];
#pragma unroll
        for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]);
        if constexpr (Epi::k_scatter) {
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
            }
        } else {
            epi.store(row, v, lane, 0xFFFFFFFFu);
        }
    } else {
        __shared__ float sm_red[k_rows_per_cta][WarpsPerRow][M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[lr][sk][m] = part;
        }
        __syncthreads();
        if (static_cast<int>(threadIdx.x) < k_rows_per_cta) {
            const int r = static_cast<int>(threadIdx.x);
            const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + r;
            if (out_row < w.rows) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float s = 0.0f;
#pragma unroll
                    for (int k = 0; k < WarpsPerRow; ++k) s += sm_red[r][k][m];
                    epi.store1(out_row, m, s);
                }
            }
        }
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_mma_q5q6_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(Fmt == weights::DenseFormat::q5_k || Fmt == weights::DenseFormat::q6_k);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;

    // Row stride 68 (4 mod 32) avoids 8-way SMEM bank conflicts across rg=0..7, t=0..3.
    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            union {
                float2 q5[k_tile_rows][9];
                float q6[k_tile_rows][17];
            } ds;
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < nchunks; ++c) {
        if constexpr (Fmt == weights::DenseFormat::q5_k) {
            uint32_t hdr_r[4];
            uint32_t vl_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                const auto* ptr_u32 =
                    reinterpret_cast<const uint32_t*>(w_bytes + gb * sizeof(BlockQ5_K));
                hdr_r[k] = (lane < 12) ? detail::ld_u32_stream<Evict>(ptr_u32 + lane, wpol) : 0u;
                vl_r[k] = detail::ld_u32_stream<Evict>(ptr_u32 + 12 + lane, wpol);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q5k_to_smem(hdr_r[k], vl_r[k], lane, sm.q.w[r_local], sm.q.ds.q5[r_local]);
            }
        } else {
            uint32_t u0_r[4];
            uint32_t u1_r[4];
            bool odd_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                load_q6k_raw_warp<Evict>(w_bytes, gb, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane, sm.q.w[r_local],
                                   sm.q.ds.q6[r_local]);
            }
        }
        __syncthreads();

        const int blk_base = c << 3;
#pragma unroll
        for (int ws = 0; ws < 2; ++ws) {
            const int sb = warp * 2 + ws;
            if constexpr (Fmt == weights::DenseFormat::q5_k) {
                const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + t], sm.q.w[rg + 8][sb * 8 + t],
                                          sm.q.w[rg][sb * 8 + 4 + t],
                                          sm.q.w[rg + 8][sb * 8 + 4 + t]};
                const uint32_t b0 =
                    (rg < M)
                        ? static_cast<uint32_t>(__ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + t))
                        : 0u;
                const uint32_t b1 =
                    (rg < M) ? static_cast<uint32_t>(
                                   __ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + 4 + t))
                             : 0u;
                int32_t d_int[4] = {0, 0, 0, 0};
                mma_m16n8k32_s8(d_int, a_op, b0, b1);
                const float2 dm_a = sm.q.ds.q5[rg][sb];
                const float2 dm_b = sm.q.ds.q5[rg + 8][sb];
                const float2 xd0 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb)
                                               : make_float2(0.0f, 0.0f);
                const float2 xd1 = (2 * t + 1 < M)
                                       ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb)
                                       : make_float2(0.0f, 0.0f);
                acc[0] = fmaf(dm_a.x * xd0.x, static_cast<float>(d_int[0]),
                              fmaf(-dm_a.y, xd0.y, acc[0]));
                acc[1] = fmaf(dm_a.x * xd1.x, static_cast<float>(d_int[1]),
                              fmaf(-dm_a.y, xd1.y, acc[1]));
                acc[2] = fmaf(dm_b.x * xd0.x, static_cast<float>(d_int[2]),
                              fmaf(-dm_b.y, xd0.y, acc[2]));
                acc[3] = fmaf(dm_b.x * xd1.x, static_cast<float>(d_int[3]),
                              fmaf(-dm_b.y, xd1.y, acc[3]));
            } else {
                const float xd0 =
                    (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb).x : 0.0f;
                const float xd1 =
                    (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb).x : 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + p * 4 + t],
                                              sm.q.w[rg + 8][sb * 8 + p * 4 + t], 0u, 0u};
                    const uint32_t bx =
                        (rg < M) ? static_cast<uint32_t>(__ldg(
                                       q8_qs + (rg * nblocks + blk_base + sb) * 8 + p * 4 + t))
                                 : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                    const float ds_a = sm.q.ds.q6[rg][2 * sb + p];
                    const float ds_b = sm.q.ds.q6[rg + 8][2 * sb + p];
                    acc[0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[3]);
                }
            }
        }
        if (c + 1 < nchunks) __syncthreads();
    }

    __syncthreads();
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        sm.red[warp][m0][rg] = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        sm.red[warp][m1][rg] = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float sum =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        epi.store1(r0 + pr, pm, sum);
    }
}

template <int M, int ChunksPerStep, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)
gemv_mma_q5k_cpasync_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(ChunksPerStep == 1 || ChunksPerStep == 2);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = ChunksPerStep * 4;
    constexpr int k_u4_row = ChunksPerStep * 11;
    // Odd uint4 stride (11->44 u32 = 12 mod 32; 23->92 u32 = 28 mod 32) avoids SMEM bank conflicts.
    constexpr int k_stride = (ChunksPerStep == 1) ? 11 : 23;
    union Smem {
        uint4 raw[2][16][k_stride];
        float red[k_warps][M][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const int nsteps = nchunks / ChunksPerStep;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();
    const std::size_t row_bytes = static_cast<std::size_t>(nchunks) * sizeof(BlockQ5_K);
    const std::size_t step_bytes = static_cast<std::size_t>(ChunksPerStep) * sizeof(BlockQ5_K);

    auto resolve_row = [&](int r_local) -> const uint8_t* {
        const int row = r0 + r_local;
        const int phys =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
        return w_bytes + static_cast<std::size_t>(phys) * row_bytes;
    };

    const int r_a = (ChunksPerStep == 2) ? (warp * 2) : (warp * 4 + (lane / k_u4_row));
    const int o_a = (ChunksPerStep == 2) ? lane : (lane % k_u4_row);
    const int r_b = (ChunksPerStep == 2) ? (warp * 2 + 1) : (warp * 4 + ((lane + 32) / k_u4_row));
    const int o_b = (ChunksPerStep == 2) ? lane : ((lane + 32) % k_u4_row);
    const uint8_t* ptr_a = resolve_row(r_a) + o_a * 16;
    const uint8_t* ptr_b = resolve_row(r_b) + o_b * 16;

    auto issue_stage = [&](int step, int st) {
        const std::size_t off = static_cast<std::size_t>(step) * step_bytes;
        if constexpr (ChunksPerStep == 2) {
            if (lane < k_u4_row) {
                l2::cp_async16<Evict>(&sm.raw[st][r_a][lane], ptr_a + off, wpol);
                l2::cp_async16<Evict>(&sm.raw[st][r_b][lane], ptr_b + off, wpol);
            }
        } else {
            l2::cp_async16<Evict>(&sm.raw[st][r_a][o_a], ptr_a + off, wpol);
            if (lane < 12) {
                l2::cp_async16<Evict>(&sm.raw[st][r_b][o_b], ptr_b + off, wpol);
            }
        }
        cp_async_commit();
    };

    if (nsteps > 0) issue_stage(0, 0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int cip = (ChunksPerStep == 2) ? (warp >> 2) : 0;
    const int lw = warp & 3;

    for (int step = 0; step < nsteps; ++step) {
        const int st = step & 1;
        if (step + 1 < nsteps) {
            issue_stage(step + 1, st ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const auto* ra = reinterpret_cast<const uint32_t*>(&sm.raw[st][rg][cip * 11]);
        const auto* rb = reinterpret_cast<const uint32_t*>(&sm.raw[st][rg + 8][cip * 11]);
        mma_q5k_smem_block<M>(ra, rb, lw, rg, t, nblocks, (step * ChunksPerStep + cip) << 3, q8_qs,
                              q8_ds, acc);
        if (step + 2 < nsteps) __syncthreads();
    }

    const float sum = mma_cpasync_reduce_row<M, k_warps>(sm.red, acc, tid, warp, rg, t, r0, w.rows);
    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) epi.store1(r0 + pr, pm, sum);
}

template <int M, int ChunksPerStep, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)
gemv_mma_q6k_cpasync_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(ChunksPerStep == 1 || ChunksPerStep == 2);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = ChunksPerStep * 4;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_step_bytes = ChunksPerStep * static_cast<int>(sizeof(BlockQ6_K));
    constexpr int k_u4_row = (k_step_bytes + 14 + 15) / 16;
    // Stride 15 (60 u32 = 28 mod 32) or 29 (116 u32 = 20 mod 32) avoids bank conflicts across rg=0..7.
    constexpr int k_stride = k_u4_row + 1;
    union Smem {
        struct {
            uint4 raw[2][16][k_stride];
            uint8_t off[2][16];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const int nsteps = nchunks / ChunksPerStep;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();

    const int r_a = tid / k_u4_row;
    const int o_a = tid - r_a * k_u4_row;
    const int row_a = r0 + r_a;
    const int phys_a =
        (row_a < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row_a) : row_a)
                         : 0;

    const int idx_b = tid + k_threads;
    const bool has_b = idx_b < 16 * k_u4_row;
    const int r_b = has_b ? (idx_b / k_u4_row) : 0;
    const int o_b = has_b ? (idx_b - r_b * k_u4_row) : 0;
    const int row_b = r0 + r_b;
    const int phys_b =
        (has_b && row_b < w.rows)
            ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row_b) : row_b)
            : 0;

    const std::size_t row_bytes = static_cast<std::size_t>(nchunks) * sizeof(BlockQ6_K);
    const std::uintptr_t base_a =
        reinterpret_cast<std::uintptr_t>(w_bytes) + static_cast<std::size_t>(phys_a) * row_bytes;
    const std::uintptr_t base_b =
        reinterpret_cast<std::uintptr_t>(w_bytes) + static_cast<std::size_t>(phys_b) * row_bytes;

    auto issue_stage = [&](int step, int st) {
        const std::size_t step_off = static_cast<std::size_t>(step) * k_step_bytes;
        l2::cp_async16_slice<Evict>(&sm.q.raw[st][r_a][o_a], &sm.q.off[st][r_a],
                                        base_a + step_off, k_step_bytes, o_a, wpol);
        if (has_b) {
            l2::cp_async16_slice<Evict>(&sm.q.raw[st][r_b][o_b], &sm.q.off[st][r_b],
                                            base_b + step_off, k_step_bytes, o_b, wpol);
        }
        cp_async_commit();
    };

    if (nsteps > 0) issue_stage(0, 0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int cip = (ChunksPerStep == 2) ? (warp >> 2) : 0;
    const int lw = warp & 3;
    const int half = lw >> 1;
    const int q = lw & 1;

    auto load_xd = [&](int mi, int blk) { return __ldg(q8_ds + mi * nblocks + blk).x; };

    for (int step = 0; step < nsteps; ++step) {
        const int st = step & 1;
        if (step + 1 < nsteps) {
            issue_stage(step + 1, st ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t* pa = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg]) + sm.q.off[st][rg] +
                            cip * sizeof(BlockQ6_K);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg + 8]) +
                            sm.q.off[st][rg + 8] + cip * sizeof(BlockQ6_K);
        const int blk_base = (step * ChunksPerStep + cip) << 3;
        mma_q6k_smem_block<M>(pa, pb, half, q, rg, t, nblocks, blk_base, q8_qs, load_xd, acc);
        if (step + 2 < nsteps) __syncthreads();
    }

    const float sum = mma_cpasync_reduce_row<M, k_warps>(sm.red, acc, tid, warp, rg, t, r0, w.rows);
    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) epi.store1(r0 + pr, pm, sum);
}

template <int M, int SplitK, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 6)
gemv_mma_q8_split_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                         uint32_t* __restrict__ split_done, uint32_t zero_opaque, Epi epi) {
    static_assert(SplitK == 1 || SplitK == k_q8_splitk);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_tile_rows = 16;

    __shared__ MmaQ8TileSmem<M> sm;
    __shared__ bool sm_is_last;

    if constexpr (SplitK == 1) {
        pdl_fence_and_launch(zero_opaque);
    } else {
        pdl_wait_fenced(zero_opaque);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = (SplitK == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int r0 = bx * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    mma_q8_split_reduce<M, Evict>(w, phys_rows, sk, SplitK, nblocks, nchunks512, q8_qs, q8_ds,
                                  wpol, warp, lane, sm, false);

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if constexpr (SplitK == 1) {
        if (pm < M && (r0 + pr) < w.rows) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            epi.store1(r0 + pr, pm, sum);
        }
    } else {
        if (pm < M) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            __stcg(&split_partial[(static_cast<std::size_t>(bx) * SplitK +
                                   static_cast<std::size_t>(sk)) *
                                      16 * M +
                                  pm * 16 + pr],
                   sum);
        }
        __syncthreads();
        if (tid == 0) {
            sm_is_last = (splitk_arrive_last_u32(split_done, bx, SplitK) != 0u);
        }
        __syncthreads();
        if (!sm_is_last) return;
        if (pm < M && (r0 + pr) < w.rows) {
            float total = 0.0f;
            const std::size_t base_off = static_cast<std::size_t>(bx) * SplitK * 16 * M +
                                         static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
            for (int k = 0; k < SplitK; ++k) {
                total += __ldcg(&split_partial[base_off + static_cast<std::size_t>(k) * 16 * M]);
            }
            epi.store1(r0 + pr, pm, total);
        }
    }
}

template <weights::DenseFormat Fmt, int M, int Chunks, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_cpasync(dim3 grid, bool use_pdl, cudaStream_t stream, const weights::Dense& w,
                        const Q8ScratchDev& q8, Epi epi) {
    (void)use_pdl;
    if constexpr (Fmt == weights::DenseFormat::q5_k) {
        constexpr auto k_fn = gemv_mma_q5k_cpasync_kernel<M, Chunks, Epi, Gather, Evict>;
        set_smem_carveout_once(k_fn, 100);
        launch_dense(k_fn, grid, Chunks * 128, 0, 1, false, false, stream, w, q8.qs, q8.ds, 0u,
                     epi);
    } else {
        constexpr auto k_fn = gemv_mma_q6k_cpasync_kernel<M, Chunks, Epi, Gather, Evict>;
        set_smem_carveout_once(k_fn, 100);
        launch_dense(k_fn, grid, Chunks * 128, 0, 1, false, false, stream, w, q8.qs, q8.ds, 0u,
                     epi);
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_q5q6_fmt(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                         cudaStream_t stream, Epi epi) {
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) {
        const int nchunks = w.cols >> 8;
        const bool prefer_1 = (Fmt == weights::DenseFormat::q5_k) && (sms >= 100);
        if (!prefer_1 && (nchunks & 1) == 0 && nchunks >= 2) {
            launch_mma_cpasync<Fmt, M, 2, Epi, Gather, Evict>(grid, use_pdl, stream, w, q8, epi);
        } else {
            launch_mma_cpasync<Fmt, M, 1, Epi, Gather, Evict>(grid, use_pdl, stream, w, q8, epi);
        }
        return;
    }
    (void)use_pdl;
    launch_dense(gemv_mma_q5q6_kernel<Fmt, M, Epi, Gather, Evict>, grid, 128, 0, 1, false, false,
                 stream, w, q8.qs, q8.ds, 0u, epi);
}

template <int M, class Epi, bool Gather, l2::Evict Evict>
bool try_launch_mma_q8_split(const weights::Dense& w, const Q8ScratchDev& q8, bool use_pdl,
                             cudaStream_t stream, Epi epi) {
    if (w.scales == nullptr || (w.cols & 511) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u) {
        return false;
    }
    const int nchunks = w.cols >> 8;
    const int nchunks512 = nchunks >> 1;
    const int n_tiles = (w.rows + 15) / 16;
    if constexpr (Epi::k_allow_splitk && !Gather) {
        if (q8.split_partial != nullptr && q8.split_done != nullptr &&
            n_tiles <= k_q8_splitk_max_tiles && nchunks512 >= k_q8_splitk) {
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(k_q8_splitk));
            launch_dense(gemv_mma_q8_split_kernel<M, k_q8_splitk, Epi, Gather, Evict>, grid, 128, 0,
                         1, false, false, stream, w, q8.qs, q8.ds, q8.split_partial, q8.split_done,
                         0u, epi);
            return true;
        }
    }
    (void)use_pdl;
    if (n_tiles >= 64) {
        const dim3 grid(static_cast<unsigned>(n_tiles));
        launch_dense(gemv_mma_q8_split_kernel<M, 1, Epi, Gather, Evict>, grid, 128, 0, 1, false,
                     false, stream, w, q8.qs, q8.ds, nullptr, nullptr, 0u, epi);
        return true;
    }
    return false;
}

template <int M, int WarpsPerRow, class Epi, l2::Evict Evict>
void launch_dp4a_gemv_wpr(const weights::Dense& w, const Q8ScratchDev& q8, bool use_pdl,
                          cudaStream_t stream, Epi epi) {
    (void)use_pdl;
    constexpr int k_rpc = 8 / WarpsPerRow;
    const dim3 grid(static_cast<unsigned>((w.rows + k_rpc - 1) / k_rpc));
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_dp4a_kernel<k_fmt, M, WarpsPerRow, Epi, Evict>, grid, 256, 0, 1, false,
                     false, stream, w, q8.qs, q8.ds, 0u, epi);
    });
}

template <int M, class Epi, bool Gather, l2::Evict Evict>
void launch_dp4a_gemv_evict(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                            cudaStream_t stream, Epi epi) {
    if constexpr (Epi::k_inputs == 1 && Epi::k_scatter) {
        if (q8_smallk_eligible(w)) {
            const int nblocks = w.cols >> 5;
            if (nblocks <= 12) {
                const dim3 grid(static_cast<unsigned>((w.rows + 63) / 64));
                launch_dense(gemv_dp4a_q8_smallk_kernel<M, 4, Epi, Evict>, grid, 256, 0, 1, false,
                             use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
                return;
            }
            if (nblocks <= 24) {
                const dim3 grid(static_cast<unsigned>((w.rows + 31) / 32));
                launch_dense(gemv_dp4a_q8_smallk_kernel<M, 8, Epi, Evict>, grid, 256, 0, 1, false,
                             use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
                return;
            }
            if (M == 1 || !try_launch_mma_q8_split<M, Epi, Gather, Evict>(w, q8, use_pdl, stream, epi)) {
                const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
                launch_dense(gemv_dp4a_q8_smallk_kernel<M, 16, Epi, Evict>, grid, 256, 0, 1, false,
                             use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
                return;
            }
            return;
        }
    }
    if constexpr (M >= 2 && Epi::k_inputs == 1 && Epi::k_scatter) {
        if (w.format == weights::DenseFormat::q5_k) {
            launch_mma_q5q6_fmt<weights::DenseFormat::q5_k, M, Epi, Gather, Evict>(
                w, q8, sms, use_pdl, stream, epi);
            return;
        }
        if (w.format == weights::DenseFormat::q6_k) {
            launch_mma_q5q6_fmt<weights::DenseFormat::q6_k, M, Epi, Gather, Evict>(
                w, q8, sms, use_pdl, stream, epi);
            return;
        }
        if (w.format == weights::DenseFormat::q8_0 &&
            try_launch_mma_q8_split<M, Epi, Gather, Evict>(w, q8, use_pdl, stream, epi)) {
            return;
        }
    }
    if constexpr (Epi::k_allow_splitk && !Gather) {
        const int nchunks = w.cols >> 8;
        const int target = (sms > 0 ? sms : 82) * 6;
        if (w.rows <= target && nchunks >= 8) {
            launch_dp4a_gemv_wpr<M, 8, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 2 * target && nchunks >= 4) {
            launch_dp4a_gemv_wpr<M, 4, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 4 * target && nchunks >= 2) {
            launch_dp4a_gemv_wpr<M, 2, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
    }
    launch_dp4a_gemv_wpr<M, 1, Epi, Evict>(w, q8, use_pdl, stream, epi);
}

template <int M, class Epi, bool Gather>
void launch_dp4a_gemv(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                      bool use_l2, cudaStream_t stream, Epi epi) {
    l2::dispatch_evict(Epi::k_allow_splitk && use_l2, [&](auto ev_c) {
        launch_dp4a_gemv_evict<M, Epi, Gather, decltype(ev_c)::value>(w, q8, sms, use_pdl, stream,
                                                                      epi);
    });
}

template <int M, class Epi, bool Gather>
void launch_tile_format(const weights::Dense& w, int sms, bool use_pdl, bool use_l2,
                        cudaStream_t stream, Epi epi) {
    const bool use_dp4a =
        dp4a_eligible(w) || (Epi::k_inputs == 1 && Epi::k_scatter && q8_smallk_eligible(w));
    if (use_dp4a) {
        const int nblocks = w.cols >> 5;
        const Q8ScratchDev q8 = q8_scratch_for_current_device();
        const dim3 qgrid(static_cast<unsigned>((M * nblocks + 3) / 4),
                         static_cast<unsigned>(Epi::k_inputs));
        const bool needs_sum = q8_1_needs_sum(w.format);
        if (needs_sum) {
            quantize_x_q8_1_kernel<M, true, Epi><<<qgrid, 128, 0, stream>>>(
                w.cols, nblocks, q8.qs, q8.ds, epi);
        } else {
            quantize_x_q8_1_kernel<M, false, Epi><<<qgrid, 128, 0, stream>>>(
                w.cols, nblocks, q8.qs, q8.ds, epi);
        }
        CUDA_CHECK(cudaGetLastError());
        launch_dp4a_gemv<M, Epi, Gather>(w, q8, sms, use_pdl, use_l2, stream, epi);
        return;
    }

    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    dispatch_quant_format(w.format, "dense: unsupported tile format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_tile_kernel<k_fmt, M, Epi, Gather>, grid, 256, 0, 1, false, use_pdl,
                     stream, w, 0u, epi);
    });
}

template <int M>
void launch_dp4a_gemv_prepared_m(const weights::Dense& w, const Q8ScratchDev& q8,
                                 const void* x_bf16, uint16_t* out_bf16, int sms, bool use_pdl,
                                 bool use_l2, cudaStream_t stream) {
    GemvEpi<M> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, nullptr, out_bf16};
    if (w.row_map != nullptr) {
        launch_dp4a_gemv<M, GemvEpi<M>, true>(w, q8, sms, use_pdl, use_l2, stream, epi);
    } else {
        launch_dp4a_gemv<M, GemvEpi<M>, false>(w, q8, sms, use_pdl, use_l2, stream, epi);
    }
}

}  // namespace

namespace detail {

void launch_dp4a_or_tile_proj(const weights::Dense& w, int m, const void* xin_bf16,
                              const int* segments, int nseg, float* out, int sms, bool use_pdl,
                              bool use_l2, Stream stream) {
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
            constexpr int k_m = std::decay_t<decltype(mc)>::value;
            constexpr bool k_gather = std::decay_t<decltype(gather_tag)>::value;
            ProjEpi<k_m> epi{static_cast<const __nv_bfloat16*>(xin_bf16), segments, nseg, w.rows,
                             out};
            launch_tile_format<k_m, ProjEpi<k_m>, k_gather>(w, sms, use_pdl, use_l2, stream, epi);
        });
    });
}

void launch_dp4a_or_tile_conv(const weights::Dense& w, int m, const void* x_bf16,
                              const float* conv_w, float* conv_state, float* out,
                              float* conv_hist, const uint8_t* tree_mask, int sms, bool use_pdl,
                              bool use_l2, Stream stream) {
    dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
        constexpr int k_m = std::decay_t<decltype(mc)>::value;
        if (tree_mask != nullptr) {
            ConvTreeEpi<k_m> epi{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state,
                                 out, conv_hist, tree_mask};
            launch_tile_format<k_m, ConvTreeEpi<k_m>, false>(w, sms, use_pdl, use_l2, stream,
                                                             epi);
        } else {
            ConvEpi<k_m> epi{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state, out,
                             conv_hist};
            launch_tile_format<k_m, ConvEpi<k_m>, false>(w, sms, use_pdl, use_l2, stream, epi);
        }
    });
}

void launch_dp4a_or_tile_head(const weights::Dense& w, int m, const void* x_bf16, float* out,
                              int sms, bool use_pdl, bool use_l2, Stream stream) {
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
            constexpr int k_m = std::decay_t<decltype(mc)>::value;
            constexpr bool k_gather = std::decay_t<decltype(gather_tag)>::value;
            HeadEpi<k_m> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out};
            launch_tile_format<k_m, HeadEpi<k_m>, k_gather>(w, sms, use_pdl, use_l2, stream, epi);
        });
    });
}

void launch_dp4a_or_tile_gemv(const weights::Dense& w, int m, const void* x_bf16,
                              float* out_f32, uint16_t* out_bf16, int sms, bool use_pdl,
                              bool use_l2, Stream stream) {
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
            constexpr int k_m = std::decay_t<decltype(mc)>::value;
            constexpr bool k_gather = std::decay_t<decltype(gather_tag)>::value;
            GemvEpi<k_m> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16};
            launch_tile_format<k_m, GemvEpi<k_m>, k_gather>(w, sms, use_pdl, use_l2, stream, epi);
        });
    });
}

void launch_dp4a_gemv_prepared(const weights::Dense& w, int m, const Q8ScratchDev& q8,
                               const void* x_bf16, uint16_t* out_bf16, int sms, bool use_pdl,
                               bool use_l2, Stream stream) {
    dispatch_m(m, "dense::gemv_bf16_prepared: m must be in 1..8", [&](auto mc) {
        launch_dp4a_gemv_prepared_m<std::decay_t<decltype(mc)>::value>(
            w, q8, x_bf16, out_bf16, sms, use_pdl, use_l2, stream);
    });
}

}  // namespace detail
}  // namespace seppia::kernels::dense
