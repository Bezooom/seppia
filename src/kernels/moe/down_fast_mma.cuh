#pragma once

#include "kernels/moe/down_fast_stream.cuh"

#ifndef SEPPIA_MOE_KERNEL_NS
#define SEPPIA_MOE_KERNEL_NS portable
#endif

namespace seppia::kernels::moe::detail {

#ifdef SEPPIA_HAS_SM120A
void down_nvfp4_fp16tc_slots_120a(const uint16_t* act_bf16, int m, const Nvfp4Worklist* wl,
                                  const float* wts, const Expert& expert, float* slots_f32,
                                  const LaunchPolicy& policy, bool evict_first, bool enable_pdl,
                                  const Shape& shape, cudaStream_t stream);
#endif

namespace SEPPIA_MOE_KERNEL_NS {

__device__ __forceinline__ void accum_weighted_mask2(
    uint64_t mask, int n, int m, float s0, float s2, const float* swts, float& acc0, float& acc2) {
    if (n >= m) return;
    uint32_t km = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
    if (km == 0u) return;
    const float b0 = round_bf16(s0);
    const float b2 = round_bf16(s2);
    while (km != 0u) {
        const int k = __ffs(km) - 1;
        km &= km - 1u;
        const float wt = swts[n * k_topk + k];
        acc0 = __fadd_rn(acc0, __fmul_rn(wt, b0));
        acc2 = __fadd_rn(acc2, __fmul_rn(wt, b2));
    }
}

template <int k_fmt, l2::Evict E, int kH = k_h, int kI = k_i>
__device__ __forceinline__ void load_down_weights_16(
    int e, int tile, int g, int c, uint64_t wpol, const uint8_t* w, const uint8_t* ws,
    const float* wfactor, FastWeights<k_fmt>& fw) {
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(kI);
    const std::size_t row0 =
        static_cast<std::size_t>(e) * kH + static_cast<std::size_t>(tile) * k_tile + g;
    const std::size_t row1 = row0 + 8;
    fw.r0 = load_fast_chunk<k_fmt, E>(w + row0 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row0, kI), c, wpol);
    fw.r1 = load_fast_chunk<k_fmt, E>(w + row1 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row1, kI), c, wpol);
    fw.factor = (k_fmt == 0) ? wfactor[e] : 1.0f;
}

template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_fused_compact_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][D::k_split_warps][32][4];
    __shared__ uint16_t yslot[k_max_m][k_topk][k_tile];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
    };

    FastWeights<k_fmt> nxt;
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
#pragma unroll
        for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        __syncthreads();
        if (warp < 2) {
            const int r = (warp << 5) | lane;
            const int hi = r >> 5;
            const int rr = r & 31;
            const int p = rr >> 2;
            const int t2 = rr & 3;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int j = 0; j < D::k_split_warps; ++j) {
                s0 += part[buf][j][rr][hi ? 2 : 0];
                s1 += part[buf][j][rr][hi ? 3 : 1];
            }
            const int row_out = p + (hi ? 8 : 0);
            auto scatter_slot = [&](int n, float val) {
                if (n >= m) return;
                uint32_t km = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
                if (km == 0u) return;
                const uint16_t vb = f32_to_bf16_bits(val);
                while (km != 0u) {
                    const int kk = __ffs(km) - 1;
                    km &= km - 1;
                    yslot[n][kk][row_out] = vb;
                }
            };
            scatter_slot(2 * t2, s0);
            scatter_slot(2 * t2 + 1, s1);
        }
    }
    __syncthreads();

    const int total_out = m * k_tile;
    if (threadIdx.x < total_out) {
        const int mm = threadIdx.x >> 4;
        const int col = threadIdx.x & 15;
        float s = 0.0f;
#pragma unroll
        for (int kk = 0; kk < k_topk; ++kk) {
            s = fmaf(swts[mm * k_topk + kk], bf16_bits_to_f32(yslot[mm][kk][col]), s);
        }
        sbuf[mm][col] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}


template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_fused16_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                               const float* __restrict__ wts, const uint8_t* __restrict__ w,
                               const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                               int m, const float* __restrict__ conv_w,
                               float* __restrict__ conv_state, float* __restrict__ out,
                               float* __restrict__ conv_hist,
                               const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][D::k_split_warps][32][4];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
    };

    FastWeights<k_fmt> nxt{};
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const int n0 = 2 * t;
    const int n1 = 2 * t + 1;

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
#pragma unroll
        for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < D::k_split_warps; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[buf][j][lane][v];
            }
            accum_weighted_mask2(mask, n0, m, s[0], s[2], swts, acc0, acc2);
            accum_weighted_mask2(mask, n1, m, s[1], s[3], swts, acc1, acc3);
        }
    }
    pdl_trigger();
    if (warp != 0) return;

    if (n0 < m) {
        sbuf[n0][g] = round_bf16(acc0);
        sbuf[n0][g + 8] = round_bf16(acc2);
    }
    if (n1 < m) {
        sbuf[n1][g] = round_bf16(acc1);
        sbuf[n1][g + 8] = round_bf16(acc3);
    }
    __syncwarp();
    apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_streamk, l2::Evict E,
          bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_16_4wred_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w,
                         const uint8_t* __restrict__ ws, const float* __restrict__ wfactor, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         float* __restrict__ scratch, uint32_t* __restrict__ arrived,
                         int max_sharers, const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][4][D::k_split_warps][32];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int sched[6];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    if constexpr (k_streamk) {
        if (threadIdx.x == 0) {
            const int total_work = D::k_down_tiles * u_count;
            const int grid_n = static_cast<int>(gridDim.x);
            const int bid = static_cast<int>(blockIdx.x);
            const int wb = (bid * total_work) / grid_n;
            const int we = ((bid + 1) * total_work) / grid_n;
            if (wb >= we) {
                sched[0] = 0;
            } else {
                const int t0 = wb / u_count;
                const int u0 = wb - t0 * u_count;
                const int t0_end = (t0 + 1) * u_count;
                if (we <= t0_end) {
                    sched[0] = 1;
                    sched[1] = t0;
                    sched[2] = u0;
                    sched[3] = u0 + (we - wb);
                } else {
                    sched[0] = 2;
                    sched[1] = t0;
                    sched[2] = u0;
                    sched[3] = u_count;
                    sched[4] = t0 + 1;
                    sched[5] = we - t0_end;
                }
            }
        }
        __syncthreads();
    } else {
        (void)scratch;
        (void)arrived;
        (void)max_sharers;
    }

    const int n_phases = k_streamk ? sched[0] : 1;
    const int my_n = 2 * t + (warp & 1);
    const int my_r = g + ((warp & 2) ? 8 : 0);
    pdl_wait();

    for (int ph = 0; ph < n_phases; ++ph) {
        const int tile =
            k_streamk ? (ph == 0 ? sched[1] : sched[4]) : static_cast<int>(blockIdx.x);
        const int u_start = k_streamk ? (ph == 0 ? sched[2] : 0) : 0;
        const int u_stop = k_streamk ? (ph == 0 ? sched[3] : sched[5]) : u_count;

        auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
            load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
        };

        FastWeights<k_fmt> nxt{};
        if (u_start < u_stop) load_w(u_start, nxt);

        float acc = 0.0f;
#pragma unroll 1
        for (int u = u_start; u < u_stop; ++u) {
            const FastWeights<k_fmt> cur = nxt;
            if (u + 1 < u_stop) load_w(u + 1, nxt);
            const uint64_t mask = umask[u];
            const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_fast_weights<k_fmt>(cur, xrow, c, d);
            const int buf = u & 1;
            part[buf][0][warp][lane] = d[0];
            part[buf][1][warp][lane] = d[1];
            part[buf][2][warp][lane] = d[2];
            part[buf][3][warp][lane] = d[3];
            __syncthreads();
            if (warp < 4 && my_n < m) {
                uint32_t km = static_cast<uint32_t>((mask >> (8 * my_n)) & 0xFFu);
                if (km != 0u) {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < D::k_split_warps; ++j) s += part[buf][warp][j][lane];
                    const float b = round_bf16(s);
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        acc = __fadd_rn(acc, __fmul_rn(swts[my_n * k_topk + k], b));
                    }
                }
            }
        }

        if constexpr (!k_streamk) {
            pdl_trigger();
            if (warp < 4 && my_n < m) sbuf[my_n][my_r] = round_bf16(acc);
            __syncthreads();
            if (warp == 0) apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
        } else {
            const int total_work = D::k_down_tiles * u_count;
            const int grid_n = static_cast<int>(gridDim.x);
            const int tw0 = tile * u_count;
            const int tw1 = tw0 + u_count - 1;
            const int b0 = (tw0 * grid_n + grid_n - 1) / total_work;
            const int b1 = (tw1 * grid_n + grid_n - 1) / total_work;
            const int n_sharers = b1 - b0 + 1;
            bool do_epi = false;
            if (n_sharers == 1) {
                if (warp < 4 && my_n < m) sbuf[my_n][my_r] = round_bf16(acc);
                __syncthreads();
                do_epi = (warp == 0);
            } else {
                const int slot = static_cast<int>(blockIdx.x) - b0;
                const int stride = m * k_tile;
                if (warp < 4 && my_n < m) {
                    scratch[static_cast<std::size_t>(tile * max_sharers + slot) * stride +
                            my_n * k_tile + my_r] = acc;
                }
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) {
                    last = atomicAdd(&arrived[tile], 1u) == static_cast<uint32_t>(n_sharers - 1);
                }
                __syncthreads();
                if (last) {
                    __threadfence();
                    if (threadIdx.x == 0) arrived[tile] = 0u;
                    if (warp == 0) {
                        for (int i = lane; i < stride; i += 32) {
                            const int r = i & 15;
                            const int n = i >> 4;
                            float s = 0.0f;
                            for (int sh = 0; sh < n_sharers; ++sh) {
                                s = __fadd_rn(
                                    s, __ldcg(&scratch[static_cast<std::size_t>(tile * max_sharers +
                                                                                sh) *
                                                           stride +
                                                       i]));
                            }
                            sbuf[n][r] = round_bf16(s);
                        }
                        __syncwarp();
                        do_epi = true;
                    }
                }
            }
            if (do_epi) {
                apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                                  tree_mask);
            }
            if (ph + 1 < n_phases) __syncthreads();
        }
    }
}


template <l2::Evict E>
__global__ void __launch_bounds__(128, 4)
moe_down_nvfp4_fp16tc_slots_persistent_kernel(const uint16_t* __restrict__ act,
                                              const Nvfp4Worklist* __restrict__ wl,
                                              const float* __restrict__ wts,
                                              const uint8_t* __restrict__ w,
                                              const uint8_t* __restrict__ ws,
                                              const float* __restrict__ wfactor, int hidden,
                                              int inter, float* __restrict__ slots_f32) {
    __shared__ uint4 smem_x[4][34];
    __shared__ float smem_scale[8];
    __shared__ int32_t s_slot[8];
    __shared__ float s_tw[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grid_x = static_cast<int>(gridDim.x);
    const int n_row_tiles = (hidden + 63) >> 6;
    const int n_k_chunks = inter >> 5;
    const std::size_t row_cb = static_cast<std::size_t>(FastLayout<0>::code_bytes(inter));
    const std::size_t row_sb = static_cast<std::size_t>(FastLayout<0>::scale_bytes(inter));
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    const int n_chunks = pdl_load_gpu_relaxed_i32(&wl->n_chunks);
    const int total_work = n_chunks * n_row_tiles;

#pragma unroll 1
    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += grid_x) {
        const int ch = work / n_row_tiles;
        const int row_tile = work - ch * n_row_tiles;
        const int e = pdl_load_gpu_relaxed_i32(&wl->chunk_exp[ch]);
        const int start = pdl_load_gpu_relaxed_i32(&wl->chunk_start[ch]);
        const int m_chunk = pdl_load_gpu_relaxed_i32(&wl->chunk_cnt[ch]);

        if (tid < m_chunk) {
            const int sl = pdl_load_gpu_relaxed_i32(&wl->sorted_slot[start + tid]);
            s_slot[tid] = sl;
            s_tw[tid] = pdl_load_gpu_relaxed_f32(wts + sl);
        }
        __syncthreads();

        const int r0 = row_tile * 64 + wid * 16 + g;
        const int r1 = r0 + 8;
        const bool valid0 = r0 < hidden;
        const bool valid1 = r1 < hidden;
        const std::size_t exp_base = static_cast<std::size_t>(e) * static_cast<std::size_t>(hidden);
        const uint8_t* w0 = w + (exp_base + static_cast<std::size_t>(r0)) * row_cb;
        const uint8_t* s0 = ws + (exp_base + static_cast<std::size_t>(r0)) * row_sb;
        const uint8_t* w1 = w + (exp_base + static_cast<std::size_t>(r1)) * row_cb;
        const uint8_t* s1 = ws + (exp_base + static_cast<std::size_t>(r1)) * row_sb;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int k_base = 0; k_base < inter; k_base += 128) {
            load_bf16_tile128_to_f16_smem(act, s_slot, m_chunk, inter, k_base, smem_x, smem_scale);
            const int c = (k_base >> 5) + t;
            FastChunk<0> rw0{make_uint4(0u, 0u, 0u, 0u), 0u};
            FastChunk<0> rw1{make_uint4(0u, 0u, 0u, 0u), 0u};
            if (c < n_k_chunks) {
                if (valid0) rw0 = load_fast_chunk<0, E>(w0, s0, c, wpol);
                if (valid1) rw1 = load_fast_chunk<0, E>(w1, s1, c, wpol);
            }
            __syncthreads();

            float ld[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_nvfp4_f16_chunk(rw0, rw1, smem_x[0][g * 4 + t], smem_x[1][g * 4 + t],
                                smem_x[2][g * 4 + t], smem_x[3][g * 4 + t], ld);
            const float sc0 = smem_scale[2 * t];
            const float sc1 = smem_scale[2 * t + 1];
            acc[0] = fmaf(ld[0], sc0, acc[0]);
            acc[1] = fmaf(ld[1], sc1, acc[1]);
            acc[2] = fmaf(ld[2], sc0, acc[2]);
            acc[3] = fmaf(ld[3], sc1, acc[3]);
            __syncthreads();
        }

        const float wfac = ld_ro_weight_f32(wfactor + e);
        const int t0 = 2 * t;
        const int t1 = t0 + 1;
        if (t0 < m_chunk) {
            const std::size_t base = static_cast<std::size_t>(s_slot[t0]) * hidden;
            const float tw = s_tw[t0];
            if (valid0) slots_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[0] * wfac));
            if (valid1) slots_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[2] * wfac));
        }
        if (t1 < m_chunk) {
            const std::size_t base = static_cast<std::size_t>(s_slot[t1]) * hidden;
            const float tw = s_tw[t1];
            if (valid0) slots_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[1] * wfac));
            if (valid1) slots_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[3] * wfac));
        }
        if (work + grid_x < total_work) __syncthreads();
    }
    pdl_trigger();
}

template <bool Tree>
__global__ void __launch_bounds__(128)
nvfp4_down_reduce_kernel(const float* __restrict__ slots_f32, int m, int hidden, int top_k,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         const uint8_t* __restrict__ tree_mask) {
    __shared__ float sbuf[k_max_m][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int tile = static_cast<int>(blockIdx.x);
    const int mi = static_cast<int>(blockIdx.y) * k_max_m + (tid >> 4);
    const int r = tid & 15;
    const int ch = tile * 16 + r;

    pdl_wait();
    if (mi < m && ch < hidden) {
        float acc = 0.0f;
        const int slot_base = mi * top_k;
#pragma unroll 1
        for (int k = 0; k < top_k; ++k) {
            acc = __fadd_rn(
                acc, pdl_ldg_dep_f32(slots_f32 + static_cast<std::size_t>(slot_base + k) * hidden +
                                     ch));
        }
        const float rounded = round_bf16(acc);
        if (conv_w == nullptr) {
            out[static_cast<std::size_t>(mi) * hidden + ch] = rounded;
        } else {
            sbuf[tid >> 4][r] = rounded;
        }
    }
    if (conv_w != nullptr) {
        __syncthreads();
        apply_down_epilogue<16, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                         tree_mask, hidden);
    }
    pdl_trigger();
}

inline void launch_down_nvfp4_fp16tc_slots_impl(const uint16_t* act, int m, const Nvfp4Worklist* wl,
                                                const float* wts, const Expert& expert,
                                                float* slots_f32, const LaunchPolicy& policy,
                                                bool evict_first, bool enable_pdl,
                                                const Shape& shape, cudaStream_t stream) {
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = expert.w2_factor;
    const int sms = policy.sms > 0 ? policy.sms : 82;
    const int n_row_tiles = (shape.hidden + 63) >> 6;
    const int max_chunks = m * shape.top_k;
    const int grid_x = std::max(1, std::min(max_chunks * n_row_tiles, sms * 8));
    dispatch_evict(evict_first, [&](auto evict_c) {
        CUDA_CHECK(pdl_launch(
            moe_down_nvfp4_fp16tc_slots_persistent_kernel<std::decay_t<decltype(evict_c)>::value>,
            dim3(grid_x), dim3(128), 0, stream, enable_pdl, act, wl, wts, w, sc, wf, shape.hidden,
            shape.inter, slots_f32));
    });
}

inline void launch_nvfp4_down_reduce(const float* slots_f32, int m, const float* conv_w,
                                     float* conv_state, float* out_f32, float* conv_hist_f32,
                                     const uint8_t* tree_mask, bool enable_pdl, bool use_tree,
                                     const Shape& shape, cudaStream_t stream) {
    const int n_tiles = down_tiles(shape.hidden);
    const unsigned gy = static_cast<unsigned>(conv_w == nullptr ? ((m + k_max_m - 1) / k_max_m) : 1);
    dispatch_bool(use_tree, [&](auto tree_c) {
        CUDA_CHECK(pdl_launch(nvfp4_down_reduce_kernel<std::decay_t<decltype(tree_c)>::value>,
                              dim3(static_cast<unsigned>(n_tiles), gy), dim3(128), 0, stream,
                              enable_pdl, slots_f32, m, shape.hidden, shape.top_k, conv_w,
                              conv_state, out_f32, conv_hist_f32, tree_mask));
    });
}


template <int kH, int kI, int kExperts, int k_fmt, bool Tree>
inline void launch_down_fast_impl(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                                  const Expert& expert, const float* conv_w, float* conv_state,
                                  float* out, float* conv_hist, const uint8_t* tree_mask,
                                  const Workspace& ws, const LaunchPolicy& policy, bool evict_first,
                                  bool enable_pdl, cudaStream_t stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = k_fmt == 0 ? expert.w2_factor : nullptr;

    if constexpr (k_fmt == 0) {
        if (m > 1) {
            const Shape sh{kH, kI, kExperts, k_topk, false, 0.0f};
            const std::size_t need_bytes = nvfp4_down_slots_scratch_bytes(m, sh);
            if (ws.scratch != nullptr && ws.scratch_bytes >= need_bytes) {
                auto* base = static_cast<uint8_t*>(ws.scratch);
                auto* wl = reinterpret_cast<Nvfp4Worklist*>(base);
                const std::size_t wl_off = math::align_up(k_nvfp4_wl_bytes, k_workspace_align_bytes);
                auto* slots_f32 = reinterpret_cast<float*>(base + wl_off);
                launch_nvfp4_build_worklist(idx, m, k_topk, wl, enable_pdl, stream);
                launch_down_nvfp4_fp16tc_slots_impl(act, m, wl, wts, expert, slots_f32, policy,
                                                    evict_first, enable_pdl, sh, stream);
                launch_nvfp4_down_reduce(slots_f32, m, conv_w, conv_state, out, conv_hist,
                                         tree_mask, enable_pdl, Tree, sh, stream);
                return;
            }
            dispatch_evict(evict_first, [&](auto evict_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_fused16_direct_kernel<kH, kI, kExperts, 0,
                                                   std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act,
                    idx, wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
            });
            return;
        }
    }

    dispatch_evict(evict_first, [&](auto evict_c) {
        if (m == 1) {
            if constexpr (k_fmt == 0) {
                const bool use_pipe = (policy.sms > 0 && policy.sms < 100);
                dispatch_bool(use_pipe, [&](auto pipe_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_down_m1_stream_nvfp4_kernel<kH, kI, 4,
                                                        std::decay_t<decltype(evict_c)>::value,
                                                        std::decay_t<decltype(pipe_c)>::value>,
                        dim3(kH / 4), dim3(128), 0, stream, enable_pdl,
                        act, idx, wts, w, sc, wf, conv_w, conv_state, out, conv_hist));
                });
            } else if constexpr (k_fmt == 1 && kI == 1152) {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_stream2_mxfp8_kernel<std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 2), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, conv_w,
                    conv_state, out, conv_hist));
            } else {
                if constexpr (k_fmt == 2 && (kI % 512) == 0 && (kH % 4) == 0) {
                    CUDA_CHECK(pdl_launch(
                        moe_down_m1_fp8_block_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value,
                                                     4>,
                        dim3(kH / 4), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts, w,
                        sc, conv_w, conv_state, out, conv_hist));
                    return;
                }
                if constexpr ((kI % 256) == 0) {
                    if (policy.sms > 0 && (kH / 8) < 2 * policy.sms) {
                        CUDA_CHECK(pdl_launch(
                            moe_down_m1_warp_kernel<kH, kI, k_fmt,
                                                    std::decay_t<decltype(evict_c)>::value, 4>,
                            dim3(kH / 4), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts,
                            w, sc, conv_w, conv_state, out, conv_hist));
                        return;
                    }
                }
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_warp_kernel<kH, kI, k_fmt, std::decay_t<decltype(evict_c)>::value,
                                            8>,
                    dim3(kH / 8), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts, w, sc,
                    conv_w, conv_state, out, conv_hist));
            }
            return;
        }

        if constexpr (k_fmt == 2 && (kI % 512) == 0 && (kH % 128) == 0) {
            if (policy.has_fp8 || m <= 4) {
                constexpr int k_rows = 2;
                constexpr int k_warps = 4;
                CUDA_CHECK(pdl_launch(
                    moe_down_multi_fp8_block_kernel<kH, kI, kExperts, k_rows, k_warps,
                                                    std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(kH / k_rows), dim3(k_warps * 32), 0, stream, enable_pdl, act, idx, wts, w,
                    sc, m, conv_w, conv_state, out, conv_hist, tree_mask));
                return;
            }
        }

        if constexpr (kH == 2304 && kI == 1152 && kExperts == 128 && k_fmt == 1) {
            if (m <= 2) {
                CUDA_CHECK(pdl_launch(
                    moe_down_multi_stream_mxfp8_kernel<2304, 1152, 128,
                                                       std::decay_t<decltype(evict_c)>::value,
                                                       Tree>,
                    dim3(kH / 2), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, m, conv_w,
                    conv_state, out, conv_hist, tree_mask));
                return;
            }
        }

        if constexpr (k_fmt != 0) {
            auto launch_16 = [&](auto streamk_c, int grid_n, float* scr, uint32_t* cnt, int max_sh) {
                const bool pdl = std::decay_t<decltype(streamk_c)>::value ? false : enable_pdl;
                CUDA_CHECK(pdl_launch(
                    moe_down_16_4wred_kernel<kH, kI, kExperts, k_fmt,
                                             std::decay_t<decltype(streamk_c)>::value,
                                             std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(grid_n), dim3(D::k_split_warps * 32), 0, stream, pdl, act, idx, wts, w, sc,
                    wf, m, conv_w, conv_state, out, conv_hist, scr, cnt, max_sh, tree_mask));
            };

            if (policy.sms > 0) {
                const bool want_streamk = (policy.sms >= 100) || (m >= 5);
                if (want_streamk) {
                    const int grid_n = std::max(D::k_down_tiles + 1, 2 * policy.sms);
                    const int max_sharers = (grid_n + D::k_down_tiles - 1) / D::k_down_tiles + 1;
                    const std::size_t need_scratch_bytes =
                        static_cast<std::size_t>(D::k_down_tiles) *
                        static_cast<std::size_t>(max_sharers) * static_cast<std::size_t>(m) *
                        static_cast<std::size_t>(k_tile) * sizeof(float);
                    const std::size_t need_counter_bytes =
                        static_cast<std::size_t>(D::k_down_tiles) * sizeof(uint32_t);
                    if (ws.scratch != nullptr && ws.counters != nullptr &&
                        ws.scratch_bytes >= need_scratch_bytes &&
                        ws.counter_bytes >= need_counter_bytes) {
                        launch_16(std::true_type{}, grid_n, static_cast<float*>(ws.scratch),
                                  ws.counters, max_sharers);
                        return;
                    }
                }
                launch_16(std::false_type{}, D::k_down_tiles, nullptr, nullptr, 1);
                return;
            }
            CUDA_CHECK(pdl_launch(
                moe_down_fused_compact_kernel<kH, kI, kExperts, k_fmt,
                                              std::decay_t<decltype(evict_c)>::value, Tree>,
                dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act, idx,
                wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
        }
    });
}


}  // namespace SEPPIA_MOE_KERNEL_NS
using namespace SEPPIA_MOE_KERNEL_NS;
}  // namespace seppia::kernels::moe::detail
