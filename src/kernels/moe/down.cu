#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/moe/down_fast_mma.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

__device__ __forceinline__ std::size_t down_y_offset(int tile, int slot, int r, int n, int m) {
    return ((static_cast<std::size_t>(tile) * (k_topk * m) + slot) * k_tile + r) * m + n;
}

__device__ __forceinline__ void compact_unique_with_slot_map_warp0(
    const int32_t* __restrict__ idx, int nslots, int (&uexp)[k_topk * k_max_m],
    unsigned long long (&umask)[k_topk * k_max_m], uint8_t (&slot_u)[k_topk * k_max_m],
    int& nuniq) {
    const int lane = threadIdx.x & 31;
    // idx is read before pdl_wait because router completed before moe_up triggered dependents.
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    uint64_t remaining = nslots == 64 ? ~0ULL : ((1ULL << nslots) - 1ULL);
    int u = 0;
    for (; remaining != 0ULL; ++u) {
        const int s = __ffsll(static_cast<long long>(remaining)) - 1;
        const int e = __shfl_sync(0xFFFFFFFFu, s < 32 ? lo : hi, s & 31);
        const uint64_t mask = slot_mask(e, lo, hi);
        remaining &= ~mask;
        if (lane == 0) {
            uexp[u] = e;
            umask[u] = mask;
        }
        if ((mask >> lane) & 1ULL) slot_u[lane] = static_cast<uint8_t>(u);
        if ((mask >> (lane + 32)) & 1ULL) slot_u[lane + 32] = static_cast<uint8_t>(u);
    }
    if (lane == 0) nuniq = u;
}

template <int k_groups = k_down_groups, int k_warps = k_down_warps>
__device__ __forceinline__ void reduce_down_par_tile(int warp, int lane, int g, int t, int base,
                                                     int u_count, const float (&d)[4],
                                                     float (&part)[k_warps][32][4],
                                                     float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m]) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (threadIdx.x < k_down_par * 32 && base + (threadIdx.x >> 5) < u_count) {
        const int pp = threadIdx.x >> 5;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_groups; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[pp * k_groups + j][lane][v];
        }
        float (&y)[k_tile][k_max_m] = ybuf[base + pp];
        y[g][2 * t] = round_bf16(s[0]);
        y[g][2 * t + 1] = round_bf16(s[1]);
        y[g + 8][2 * t] = round_bf16(s[2]);
        y[g + 8][2 * t + 1] = round_bf16(s[3]);
    }
    __syncthreads();
}

__device__ __forceinline__ void combine_ybuf_to_sbuf(
    int m, const float* __restrict__ wts, const uint8_t (&slot_u)[k_topk * k_max_m],
    const float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m], float (&sbuf)[k_max_m][k_tile]) {
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), ybuf[slot_u[sl]][r][n]));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
}

template <int k_swarps = k_split_warps>
__device__ __forceinline__ void store_down_split_tile(int warp, int lane, int g, int t, int tile,
                                                      int slot, int m, const float (&d)[4],
                                                      float (&part)[k_swarps][32][4],
                                                      uint16_t* __restrict__ down_y) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_swarps; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[j][lane][v];
        }
        if (2 * t < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t, m)] = f32_to_bf16_bits(s[0]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t, m)] = f32_to_bf16_bits(s[2]);
        }
        if (2 * t + 1 < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t + 1, m)] = f32_to_bf16_bits(s[1]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t + 1, m)] = f32_to_bf16_bits(s[3]);
        }
    }
    __syncthreads();
}

template <bool Tree = false, int kH = k_h, int kExperts = k_experts>
__device__ __forceinline__ void finish_down_split(
    int tile, int m, int warp, int lane, int lo, int hi, const float* __restrict__ wts,
    const float* __restrict__ conv_w, float* __restrict__ conv_state, float* __restrict__ out,
    float* __restrict__ conv_hist, const uint16_t* __restrict__ down_y,
    uint32_t* __restrict__ arrived, int (&first)[k_topk * k_max_m + kExperts],
    float (&sbuf)[k_max_m][k_tile], bool& last, const uint8_t* __restrict__ tree_mask = nullptr) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&arrived[tile], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) arrived[tile] = 0u;
    if (warp == 0) {
        for (int i = lane; i < kExperts; i += 32) first[i] = k_topk * k_max_m;
        __syncwarp();
        if (lo >= 0) atomicMin(&first[lo], lane);
        if (hi >= 0) atomicMin(&first[hi], lane + 32);
        __syncwarp();
        if (lo >= 0) first[kExperts + lane] = first[lo];
        if (hi >= 0) first[kExperts + lane + 32] = first[hi];
    }
    __syncthreads();
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            const uint16_t y =
                __ldcg(&down_y[down_y_offset(tile, first[kExperts + sl], r, n, m)]);
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), bf16_bits_to_f32(y)));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}


template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree = false>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__((kI / 128) * k_down_par * 32, 1)
#else
__global__ void __launch_bounds__((kI / 128) * k_down_par * 32)
#endif
moe_down_fused_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float part[D::k_down_warps][32][4];
    __shared__ float ybuf[k_topk * k_max_m][k_tile][k_max_m];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ unsigned long long umask[k_topk * k_max_m];
    __shared__ uint8_t slot_u[k_topk * k_max_m];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_tile];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    if (warp == 0) compact_unique_with_slot_map_warp0(idx, nslots, uexp, umask, slot_u, nuniq);
    __syncthreads();

    pdl_wait();
    const int u_count = nuniq;
    const int p = warp / D::k_down_groups;
    const int c = 4 * (warp % D::k_down_groups) + t;

#pragma unroll 1
    for (int base = 0; base < u_count; base += k_down_par) {
        const int u = base + p;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < u_count) {
            const int e = uexp[u];
            const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
            const std::size_t row1 = row0 + 8;
            uint32_t a0[16];
            uint32_t a1[16];
            decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
            decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

            uint32_t xv[16];
            load_act_chunk_or_zero<true, kI>(act, umask[u], g, m, c, xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
                mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
            }
        }
        reduce_down_par_tile<D::k_down_groups, D::k_down_warps>(warp, lane, g, t, base, u_count,
                                                                 d, part, ybuf);
    }
    pdl_trigger();
    combine_ybuf_to_sbuf(m, wts, slot_u, ybuf, sbuf);
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool k_loop,
          bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 1)
moe_down_split_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                              uint32_t* __restrict__ arrived,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float part[D::k_split_warps][32][4];
    __shared__ int first[k_topk * k_max_m + kExperts];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const int c = 4 * warp + t;

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int slot, int e, uint64_t mask) {
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, c, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, c, a1);

        uint32_t xv[16];
        load_act_chunk_or_zero<true, kI>(act, mask, g, m, c, xv);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }
        store_down_split_tile<D::k_split_warps>(warp, lane, g, t, tile, slot, m, d, part, down_y);
    });

    finish_down_split<Tree, kH, kExperts>(tile, m, warp, lane, lo, hi, wts, conv_w, conv_state,
                                          out, conv_hist, down_y, arrived, first, sbuf, last,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree>
void launch_down_generic(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                         const Expert& expert, const float* conv_w, float* conv_state,
                         float* out, float* conv_hist, const uint8_t* tree_mask, const Workspace& ws,
                         bool use_split, bool enable_pdl, cudaStream_t stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    if (!use_split) {
        CUDA_CHECK(pdl_launch(
            moe_down_fused_generic_kernel<kH, kI, kExperts, k_fmt, Tree>, dim3(D::k_down_tiles),
            dim3(D::k_down_warps * 32), 0, stream, enable_pdl, act, idx, wts, w, expert.w2_scale,
            expert.w2_factor, m, conv_w, conv_state, out, conv_hist, tree_mask));
        return;
    }
    const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
    dispatch_bool(gy < m * k_topk, [&](auto loop_c) {
        CUDA_CHECK(pdl_launch(
            moe_down_split_generic_kernel<kH, kI, kExperts, k_fmt, std::decay_t<decltype(loop_c)>::value, Tree>,
            dim3(D::k_down_tiles, gy), dim3(D::k_split_warps * 32), 0, stream, false, act, idx,
            wts, w, expert.w2_scale, expert.w2_factor, m, conv_w, conv_state, out, conv_hist,
            static_cast<uint16_t*>(ws.scratch), ws.counters, tree_mask));
    });
}

void validate_down_args(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                        const Expert& expert, const float* conv_w, const float* conv_state,
                        const float* out_f32, const float* conv_hist_f32, const Shape& shape) {
    SEPPIA_CHECK(shape.hidden > 0 && shape.inter > 0 && shape.experts > 0 && shape.top_k > 0,
                 "moe::down: invalid MoE shape");
    const ExpertFormat fmt = expert.w2_format;
    const bool wide_nvfp4 = (fmt == ExpertFormat::nvfp4) && (conv_w == nullptr) &&
                            (static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) <=
                             static_cast<std::size_t>(k_nvfp4_max_slots));
    const bool wide_mxfp4 = (fmt == ExpertFormat::mxfp4) && (conv_w == nullptr) &&
                            (static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) <=
                             static_cast<std::size_t>(k_mxfp4_max_slots));
    const int max_m = wide_nvfp4 ? k_nvfp4_max_decode_m
                                 : (wide_mxfp4 ? k_mxfp4_max_decode_m : k_max_m);
    SEPPIA_CHECK(m >= 1 && m <= max_m, "moe::down: m out of range");
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr &&
                     expert.w2 != nullptr && out_f32 != nullptr,
                 "moe::down: null argument");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::down: conv_w and conv_state must both be null or both non-null");
    SEPPIA_CHECK(conv_w != nullptr || conv_hist_f32 == nullptr,
                 "moe::down: conv_hist_f32 requires conv_w");

    SEPPIA_CHECK(fmt != ExpertFormat::exl3, "moe::down: exl3 requires exl3_up_down_slots");
    if (fmt == ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w2_scale != nullptr && expert.w2_factor != nullptr,
                     "moe::down: nvfp4 requires w2_scale and w2_factor");
    } else if (fmt == ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: mxfp8 requires w2_scale");
    } else if (fmt == ExpertFormat::mxfp8_block32) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: mxfp8_block32 requires w2_scale");
        SEPPIA_CHECK((shape.hidden % 32) == 0 && (shape.inter % 32) == 0,
                     "moe::down: mxfp8_block32 requires hidden and inter divisible by 32");
    } else if (fmt == ExpertFormat::fp8_block) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: fp8_block requires w2_scale");
        SEPPIA_CHECK((shape.hidden % 128) == 0 && (shape.inter % 128) == 0,
                     "moe::down: fp8_block requires hidden and inter divisible by 128");
    }
    SEPPIA_CHECK((shape.inter % 32) == 0 && (shape.inter % expert_block_qk(fmt)) == 0,
                 "moe::down: inter dim must be divisible by 32 and expert w2 block size");
    if (expert.w2_layout == ExpertLayout::s8tc_16x256) {
        SEPPIA_CHECK(supports_moe_s8tc(fmt, shape.hidden, shape.inter),
                     "moe::down: unsupported s8tc_16x256 format or shape");
    }
}

template <int kH, int kI, int kExperts>
void down_impl(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream) {
    const ExpertFormat fmt = expert.w2_format;

    bool use_split = false;
    if (fmt == ExpertFormat::nvfp4) {
        use_split = false;
    } else if (fmt == ExpertFormat::mxfp8) {
        use_split = policy.split_down_mxfp8;
    } else if (fmt == ExpertFormat::fp8_block || fmt == ExpertFormat::mxfp8_block32) {
        use_split = false;
    } else if (kH == 2048 && kI == 512 && kExperts == 256 && is_kquant_fast_format(fmt)) {
        use_split = false;
    } else {
        use_split = policy.split_down_nvfp4 && ws.scratch != nullptr &&
                    ws.counters != nullptr;
    }
    if (use_split) {
        const Shape s{.hidden = kH, .inter = kI, .experts = kExperts, .top_k = k_topk};
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= decode_scratch_bytes(m, s),
                     "moe::down: split_k requires workspace scratch");
        SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= decode_counter_bytes(m, s),
                     "moe::down: split_k requires workspace counters");
    }

    const bool enable_pdl = policy.pdl;
    const bool evict_first = policy.l2_evict_first;
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree_mask = use_tree ? tree_mask : nullptr;

#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma && is_fast_expert_format(fmt)) {
        detail::down_120a(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                          conv_hist_f32, active_tree_mask, ws, policy, evict_first, enable_pdl,
                          Shape{kH, kI, kExperts, k_topk, false}, stream);
        return;
    }
#endif
    if (is_fast_expert_format(fmt)) {
        dispatch_fast_fmt(fmt, [&](auto fmt_c) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_fast_impl<kH, kI, kExperts, std::decay_t<decltype(fmt_c)>::value,
                                      std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, policy, evict_first, enable_pdl, stream);
            });
        });
        return;
    }
    if constexpr (kH == 2048 && kI == 512 && kExperts == 256) {
        if (is_kquant_fast_format(fmt)) {
            detail::down_kquant(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                conv_hist_f32, active_tree_mask, ws, policy, use_tree, evict_first,
                                enable_pdl, stream);
            return;
        }
    }
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (is_fast_expert_format(std::decay_t<decltype(fmt_tag)>::value)) {
            SEPPIA_UNREACHABLE();
        } else if constexpr (kI % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_generic<kH, kI, kExperts, std::decay_t<decltype(fmt_tag)>::value,
                                    std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, use_split, enable_pdl, stream);
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

template <ExpertFormat k_fmt, bool Tree, bool k_s8tc = false>
__global__ void __launch_bounds__(256, 1)
moe_down_runtime_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w,
                        const void* __restrict__ ws, const float* __restrict__ wfactor, int m,
                        int hidden, int inter, int top_k, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist, const uint8_t* __restrict__ tree_mask) {
    __shared__ float sbuf[k_max_m][8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = static_cast<int>(blockIdx.x);
    const int ch = tile * 8 + warp;

    pdl_wait();
    if (ch < hidden) {
        const std::size_t rb = expert_row_bytes(k_fmt, inter);
        const int n_chunks = inter >> 5;
        for (int mi = 0; mi < m; ++mi) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const int sl = mi * top_k + k;
                const int e = pdl_load_dep_i32(idx + sl);
                if (e < 0) continue;
                const float wk = pdl_load_dep_f32(wts + sl);
                const std::size_t row = static_cast<std::size_t>(e) * hidden + ch;
                const uint16_t* a_row = act + static_cast<std::size_t>(sl) * inter;
                float partial = 0.0f;
                for (int chunk = lane; chunk < n_chunks; chunk += 32) {
                    uint32_t wv[16];
                    uint32_t xv[16];
                    if constexpr (k_s8tc) {
                        decode_s8tc_row_chunk32<k_fmt>(w, e, ch, hidden, inter, chunk, wv);
                    } else {
                        decode_row_chunk32<k_fmt>(w + row * rb, ws, wfactor, e, row, inter, chunk,
                                                  wv);
                    }
                    load_x_chunk<true>(a_row + chunk * 32, xv);
                    partial += dot_bf16x2_16(wv, xv);
                }
                const float dot = warp_reduce_sum(partial);
                if (lane == 0) acc = __fadd_rn(acc, __fmul_rn(wk, round_bf16(dot)));
            }
            if (lane == 0) sbuf[mi][warp] = round_bf16(acc);
        }
    }
    __syncthreads();
    pdl_trigger();
    apply_down_epilogue<8, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask,
                                    hidden);
}

template <ExpertFormat k_f>
void launch_down_runtime_s8tc(dim3 grid, const uint16_t* act_bf16, int m, const int32_t* idx,
                              const float* wts, const uint8_t* w, const float* conv_w,
                              float* conv_state, float* out_f32, float* conv_hist_f32,
                              const uint8_t* active_tree_mask, bool use_tree, bool enable_pdl,
                              const Shape& shape, cudaStream_t stream) {
    dispatch_bool(use_tree, [&](auto tree_c) {
        CUDA_CHECK(pdl_launch(
            moe_down_runtime_kernel<k_f, std::decay_t<decltype(tree_c)>::value, true>, grid,
            dim3(256), 0, stream, enable_pdl, act_bf16, idx, wts, w, nullptr, nullptr, m,
            shape.hidden, shape.inter, shape.top_k, conv_w, conv_state, out_f32, conv_hist_f32,
            active_tree_mask));
    });
}

void down_runtime(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                  float* conv_hist_f32, const uint8_t* tree_mask, const LaunchPolicy& policy,
                  const Shape& shape, cudaStream_t stream) {
    const ExpertFormat fmt = expert.w2_format;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree_mask = use_tree ? tree_mask : nullptr;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(shape.hidden, 8)));
    if (expert.w2_layout == ExpertLayout::s8tc_16x256) {
        dispatch_moe_s8tc_fmt(fmt, [&](auto fmt_tag) {
            launch_down_runtime_s8tc<std::decay_t<decltype(fmt_tag)>::value>(
                grid, act_bf16, m, idx, wts, w, conv_w, conv_state, out_f32, conv_hist_f32,
                active_tree_mask, use_tree, policy.pdl, shape, stream);
        });
        return;
    }
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        dispatch_bool(use_tree, [&](auto tree_c) {
            CUDA_CHECK(pdl_launch(
                moe_down_runtime_kernel<std::decay_t<decltype(fmt_tag)>::value,
                                        std::decay_t<decltype(tree_c)>::value, false>,
                grid, dim3(256), 0, stream, policy.pdl, act_bf16, idx, wts, w, expert.w2_scale,
                expert.w2_factor, m, shape.hidden, shape.inter, shape.top_k, conv_w, conv_state,
                out_f32, conv_hist_f32, active_tree_mask));
        });
    });
}

enum class DownPath : std::uint8_t {
    s8tc,
    nvfp4_bf16tc,
    mxfp4_decode,
    iq_dp4a,
    fast_tile,
    runtime,
};

DownPath pick_down_path(const Expert& expert, int m, const Shape& shape, const float* conv_w,
                        const Workspace& ws) noexcept {
    if (expert.w2_layout == ExpertLayout::s8tc_16x256) {
        return (m * shape.top_k <= 64) ? DownPath::s8tc : DownPath::runtime;
    }
    if (expert.w2_format == ExpertFormat::nvfp4 &&
        static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) <=
            static_cast<std::size_t>(k_nvfp4_max_slots) &&
        (shape.hidden % 32) == 0 && (shape.inter % 32) == 0) {
        const bool need_ws = (m > k_max_m || shape.top_k > 8);
        if (!need_ws ||
            (ws.scratch != nullptr &&
             ws.scratch_bytes >= nvfp4_down_slots_scratch_bytes(m, shape))) {
            return DownPath::nvfp4_bf16tc;
        }
    }
    if (detail::supports_mxfp4_down_decode(expert, m, shape, conv_w)) {
        return DownPath::mxfp4_decode;
    }
    if (detail::supports_iq_dp4a_down_decode(expert, m, shape, conv_w, ws)) {
        return DownPath::iq_dp4a;
    }
    if (shape.has_fast_tile()) {
        return DownPath::fast_tile;
    }
    return DownPath::runtime;
}

void down_dispatch(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                   const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                   float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
                   const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape,
                   const char* err) {
    validate_down_args(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                       shape);
    if (tree_mask != nullptr && conv_w != nullptr) {
        SEPPIA_CHECK(m <= k_max_m, "moe::down_tree: conv epilogue requires m <= 8");
    }
    switch (pick_down_path(expert, m, shape, conv_w, ws)) {
        case DownPath::s8tc:
            detail::down_s8tc(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                              conv_hist_f32, tree_mask, ws, policy, stream, shape);
            return;
        case DownPath::nvfp4_bf16tc:
            down_nvfp4_bf16tc(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                              conv_hist_f32, tree_mask, ws, policy, stream, shape);
            return;
        case DownPath::mxfp4_decode:
            detail::down_mxfp4_decode(act_bf16, m, idx, wts, expert, out_f32, ws, policy, stream,
                                      shape);
            return;
        case DownPath::iq_dp4a:
            detail::down_iq_dp4a(act_bf16, m, idx, wts, expert, out_f32, ws, policy, stream, shape);
            return;
        case DownPath::fast_tile:
            SEPPIA_CHECK(m <= k_max_m, "moe::down: m > 8 requires nvfp4 workspace scratch");
            dispatch_tile_spec(shape, err, [&](auto dims) {
                using D = decltype(dims);
                down_impl<D::k_h, D::k_i, D::k_experts>(act_bf16, m, idx, wts, expert, conv_w,
                                                        conv_state, out_f32, conv_hist_f32,
                                                        tree_mask, ws, policy, stream);
            });
            return;
        case DownPath::runtime:
            SEPPIA_CHECK(m <= k_max_m, "moe::down: m > 8 requires nvfp4 workspace scratch");
            if (detail::is_accelerated_decode_moe_fmt(expert.w2_format) && conv_w == nullptr) {
                perf::state().note("moe_down_runtime_fallback",
                                   "accelerated MoE format fell back to runtime decode kernel");
            }
            down_runtime(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                         tree_mask, policy, shape, stream);
            return;
    }
    SEPPIA_UNREACHABLE();
}

}  // namespace

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const LaunchPolicy& policy,
          cudaStream_t stream, const Shape& shape) {
    down_dispatch(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                  nullptr, ws, policy, stream, shape, "moe::down: unsupported MoE shape");
}

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    down_dispatch(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                  tree_mask, ws, policy, stream, shape, "moe::down_tree: unsupported MoE shape");
}

}  // namespace seppia::kernels::moe
