#include "models/qwen4/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/attn/gqa_common.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/head/head_device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

constexpr int k_threads = 256;
constexpr int k_idx_threads = 128;
constexpr int k_ple_uva_warps = 4;
constexpr int k_ple_uva_threads = k_ple_uva_warps * 32;

__device__ __forceinline__ float select_slot9(int slot, float o0, float o1, float o2, float o3,
                                              float o4, float o5, float o6, float o7, float o8) {
    if (slot <= 3) {
        if (slot <= 1) return slot == 0 ? o0 : o1;
        return slot == 2 ? o2 : o3;
    }
    if (slot <= 5) return slot == 4 ? o4 : o5;
    if (slot <= 7) return slot == 6 ? o6 : o7;
    return o8;
}

__device__ __forceinline__ int find_slot_row(const kernels::SlotInput* __restrict__ slots,
                                             int bucket_slots, int row_idx) {
    for (int b = 0; b < bucket_slots; ++b) {
        const kernels::SlotInput s = slots[b];
        if (s.slot_id >= 0 && row_idx >= s.offset_rows &&
            row_idx <= s.offset_rows + s.draft_tokens) {
            return b;
        }
    }
    return -1;
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_slots_kernel(const __nv_bfloat16* __restrict__ x_norm,
                              const __nv_bfloat16* __restrict__ gated_val,
                              const float* __restrict__ conv_w, float* state_base,
                              int64_t state_slot_stride_elems, __nv_bfloat16* __restrict__ hc_state,
                              const kernels::SlotInput* __restrict__ slots, int channels,
                              uint32_t zero_opaque) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);

    kernels::pdl_wait_fenced(zero_opaque);
    const kernels::SlotInput s = slots[b];
    if (s.slot_id < 0 || c >= channels) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int64_t ch = static_cast<int64_t>(channels);
    float* const st = state_base + static_cast<int64_t>(s.slot_id) * state_slot_stride_elems;
    const float w0 = conv_w[static_cast<int64_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<int64_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<int64_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<int64_t>(c) * 4 + 3];

    float s0 = st[0 * ch + c];
    float s1 = st[1 * ch + c];
    float s2 = st[2 * ch + c];
    float s3 = st[3 * ch + c];
    float s4 = st[4 * ch + c];
    float s5 = st[5 * ch + c];
    float s6 = st[6 * ch + c];
    float s7 = st[7 * ch + c];
    float s8 = st[8 * ch + c];

    const int64_t off = static_cast<int64_t>(s.offset_rows) * ch + c;
    const float xt = __bfloat162float(x_norm[off]);
    const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
    const float gv = __bfloat162float(gated_val[off]);
    const float h = __bfloat162float(hc_state[off]);
    hc_state[off] = __float2bfloat16_rn(h + gv + kernels::silu_f32(acc));

    st[0 * ch + c] = s1;
    st[1 * ch + c] = s2;
    st[2 * ch + c] = s3;
    st[3 * ch + c] = s4;
    st[4 * ch + c] = s5;
    st[5 * ch + c] = s6;
    st[6 * ch + c] = s7;
    st[7 * ch + c] = s8;
    st[8 * ch + c] = xt;
    kernels::pdl_launch_dependents();
}

template <bool k_tree>
__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_deferred_slots_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                       const __nv_bfloat16* __restrict__ gated_val,
                                       const float* __restrict__ conv_w,
                                       const float* __restrict__ state_base,
                                       int64_t state_slot_stride_elems,
                                       __nv_bfloat16* __restrict__ hc_state,
                                       __nv_bfloat16* __restrict__ conv_in_stash,
                                       const kernels::SlotInput* __restrict__ slots,
                                       const kernels::TreeSpec* __restrict__ slot_trees,
                                       int channels, uint32_t zero_opaque) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);

    kernels::pdl_wait_fenced(zero_opaque);
    const kernels::SlotInput s = slots[b];
    if (s.slot_id < 0 || c >= channels) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int n_tok = 1 + s.draft_tokens;
    const int64_t ch = static_cast<int64_t>(channels);
    const float* const st = state_base + static_cast<int64_t>(s.slot_id) * state_slot_stride_elems;
    const float w0 = conv_w[static_cast<int64_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<int64_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<int64_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<int64_t>(c) * 4 + 3];

    if constexpr (k_tree) {
        __shared__ float s_hist[9 + kernels::k_max_tree_nodes][k_threads];
        const int tx = static_cast<int>(threadIdx.x);
        const kernels::TreeSpec& ts = slot_trees[b];
        const int nt = min(n_tok, kernels::k_max_tree_nodes);
#pragma unroll
        for (int i = 0; i < 9; ++i) s_hist[i][tx] = st[i * ch + c];
        for (int t = 0; t < nt; ++t) {
            const int64_t off = static_cast<int64_t>(s.offset_rows + t) * ch + c;
            const __nv_bfloat16 x_raw = x_norm[off];
            if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
            const float xt = __bfloat162float(x_raw);
            s_hist[9 + t][tx] = xt;
            const float a0 = s_hist[static_cast<int>(ts.ple_anc[t][0]) + 9][tx];
            const float a1 = s_hist[static_cast<int>(ts.ple_anc[t][1]) + 9][tx];
            const float a2 = s_hist[static_cast<int>(ts.ple_anc[t][2]) + 9][tx];
            const float acc = fmaf(w3, xt, fmaf(w2, a2, fmaf(w1, a1, w0 * a0)));
            const float gv = __bfloat162float(gated_val[off]);
            const float h = __bfloat162float(hc_state[off]);
            hc_state[off] = __float2bfloat16_rn(h + gv + kernels::silu_f32(acc));
        }
    } else {
        (void)slot_trees;
        float s0 = st[0 * ch + c];
        float s1 = st[1 * ch + c];
        float s2 = st[2 * ch + c];
        float s3 = st[3 * ch + c];
        float s4 = st[4 * ch + c];
        float s5 = st[5 * ch + c];
        float s6 = st[6 * ch + c];
        float s7 = st[7 * ch + c];
        float s8 = st[8 * ch + c];

        for (int t = 0; t < n_tok; ++t) {
            const int64_t off = static_cast<int64_t>(s.offset_rows + t) * ch + c;
            const __nv_bfloat16 x_raw = x_norm[off];
            if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
            const float xt = __bfloat162float(x_raw);
            const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
            const float gv = __bfloat162float(gated_val[off]);
            const float h = __bfloat162float(hc_state[off]);
            hc_state[off] = __float2bfloat16_rn(h + gv + kernels::silu_f32(acc));

            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = s4;
            s4 = s5;
            s5 = s6;
            s6 = s7;
            s7 = s8;
            s8 = xt;
        }
    }
    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_commit_slots_kernel(const __nv_bfloat16* __restrict__ conv_in_stash,
                                     float* state_base, int64_t state_slot_stride_elems,
                                     int channels, const kernels::SlotInput* __restrict__ slots,
                                     const int32_t* __restrict__ slot_accepted,
                                     const kernels::SlotTreeCommit* __restrict__ slot_commits,
                                     uint32_t zero_opaque) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);

    kernels::pdl_wait_fenced(zero_opaque);
    const kernels::SlotInput s = slots[b];
    const int acc = (s.slot_id >= 0) ? slot_accepted[b] : 0;
    if (s.slot_id < 0 || acc <= 0 || acc > 1 + s.draft_tokens || c >= channels) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int64_t ch = static_cast<int64_t>(channels);
    float* const st = state_base + static_cast<int64_t>(s.slot_id) * state_slot_stride_elems;
    const float o0 = st[0 * ch + c];
    const float o1 = st[1 * ch + c];
    const float o2 = st[2 * ch + c];
    const float o3 = st[3 * ch + c];
    const float o4 = st[4 * ch + c];
    const float o5 = st[5 * ch + c];
    const float o6 = st[6 * ch + c];
    const float o7 = st[7 * ch + c];
    const float o8 = st[8 * ch + c];

    auto resolve = [&](int j) -> float {
        const int src_i = acc - 9 + j;
        if (src_i < 0) return select_slot9(src_i + 9, o0, o1, o2, o3, o4, o5, o6, o7, o8);
        const int src_dt = (slot_commits != nullptr && src_i < kernels::k_max_tree_nodes)
                               ? static_cast<int>(slot_commits[b].path[src_i])
                               : src_i;
        const int64_t row = static_cast<int64_t>(s.offset_rows + src_dt);
        return __bfloat162float(conv_in_stash[row * ch + c]);
    };

    st[0 * ch + c] = resolve(0);
    st[1 * ch + c] = resolve(1);
    st[2 * ch + c] = resolve(2);
    st[3 * ch + c] = resolve(3);
    st[4 * ch + c] = resolve(4);
    st[5 * ch + c] = resolve(5);
    st[6 * ch + c] = resolve(6);
    st[7 * ch + c] = resolve(7);
    st[8 * ch + c] = resolve(8);
    kernels::pdl_launch_dependents();
}

template <weights::Storage k_fmt>
__device__ __forceinline__ constexpr int slot_ple_block_bytes() {
    if constexpr (k_fmt == weights::Storage::fp8_e4m3) return 32;
    if constexpr (k_fmt == weights::Storage::q8_0) return 34;
    if constexpr (k_fmt == weights::Storage::q4_1) return 20;
    return 18;
}

template <weights::Storage k_fmt>
__device__ __forceinline__ __nv_bfloat16 slot_ple_dequant(const uint8_t* bp, int off,
                                                          float fp8_scale) {
    if constexpr (k_fmt == weights::Storage::fp8_e4m3) {
        const float2 v = kernels::fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(bp[off]));
        return __float2bfloat16_rn(v.x * fp8_scale);
    } else {
        (void)fp8_scale;
        const float d = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp));
        if constexpr (k_fmt == weights::Storage::q8_0) {
            return __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>(bp[2 + off])) * d);
        } else if constexpr (k_fmt == weights::Storage::q4_1) {
            const float m = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp + 2));
            const uint8_t qb = bp[4 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(nib) * d + m);
        } else {
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(kernels::iq4nl_value(nib)) * d);
        }
    }
}

__device__ __forceinline__ uint64_t ple_hash_slot_row(const PleDeviceParams& p,
                                                      const int32_t* __restrict__ tokens,
                                                      const int32_t* __restrict__ prev_tokens,
                                                      const int8_t* __restrict__ tree_parent,
                                                      int row0, int dt, int head) {
    const int n_prev = p.ngram_size - 1;
    const int target_n = (head / p.heads_per_ngram) + 2;
    const int32_t eos = p.eos_token_id;
    const int32_t cur = tokens[row0 + dt];
    const uint64_t c0 = static_cast<uint64_t>(
        cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(p.fallback_token_id));
    uint64_t mixed = c0 * p.multipliers[0];
    bool cut = false;
    int node = dt;
    int prev_back = 0;
    for (int s = 1; s < target_n; ++s) {
        int32_t t = -1;
        if (!cut) {
            if (node >= 0) {
                node = (tree_parent != nullptr && node < kernels::k_max_tree_nodes)
                           ? static_cast<int>(tree_parent[node])
                           : (node - 1);
            }
            if (node >= 0) {
                t = tokens[row0 + node];
            } else {
                ++prev_back;
                const int pi = n_prev - prev_back;
                if (pi >= 0 && prev_tokens != nullptr) {
                    t = prev_tokens[pi];
                }
            }
        }
        int64_t cs = eos;
        if (cut || t < 0 || t == eos) {
            cut = true;
            cs = eos;
        } else {
            cs = static_cast<int64_t>(t);
        }
        mixed ^= static_cast<uint64_t>(cs) * p.multipliers[s];
    }
    return (mixed % static_cast<uint64_t>(p.head_vocab_sizes[head])) +
           static_cast<uint64_t>(p.head_offsets[head]);
}

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_slots_kernel(const uint8_t* __restrict__ table_dev, PleDeviceParams params,
                                    const int32_t* __restrict__ tokens_dev,
                                    const int32_t* __restrict__ slot_prev_tokens_dev,
                                    int prev_stride_elems,
                                    const kernels::SlotInput* __restrict__ slots_dev,
                                    const kernels::TreeSpec* __restrict__ slot_trees_dev,
                                    int bucket_slots, int max_rows,
                                    __nv_bfloat16* __restrict__ out_bf16, uint32_t zero_opaque) {
    constexpr int k_block_bytes = slot_ple_block_bytes<k_fmt>();
    __shared__ uint8_t smem_blk[k_ple_uva_warps][k_block_bytes];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = max_rows * params.n_heads;

    kernels::pdl_wait_fenced(zero_opaque);
    if (row_linear >= total_out_rows) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int row_idx = row_linear / params.n_heads;
    const int head = row_linear - row_idx * params.n_heads;

    int b = -1;
    if (lane == 0) b = find_slot_row(slots_dev, bucket_slots, row_idx);
    b = __shfl_sync(0xFFFFFFFFu, b, 0);
    if (b < 0) {
        kernels::pdl_launch_dependents();
        return;
    }

    const kernels::SlotInput s = slots_dev[b];
    const int32_t* const prev =
        slot_prev_tokens_dev
            ? (slot_prev_tokens_dev + static_cast<int64_t>(s.slot_id) * prev_stride_elems)
            : nullptr;
    const int8_t* const tree_parent =
        slot_trees_dev != nullptr ? slot_trees_dev[b].parent : nullptr;
    uint64_t row_id = 0;
    if (lane == 0) {
        row_id = ple_hash_slot_row(params, tokens_dev, prev, tree_parent, s.offset_rows,
                                   row_idx - s.offset_rows, head);
    }
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    if (row_id >= params.total_rows) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int blocks_per_row = params.head_dim >> 5;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks_per_row) * k_block_bytes;
    const uint8_t* src_row = table_dev + row_id * row_bytes;
    __nv_bfloat16* dst = out_bf16 + static_cast<int64_t>(row_linear) * params.head_dim;
    for (int blk = 0; blk < blocks_per_row; ++blk) {
        const uint8_t* src_blk = src_row + static_cast<std::size_t>(blk) * k_block_bytes;
        for (int i = lane; i < k_block_bytes; i += 32) smem_blk[warp][i] = src_blk[i];
        __syncwarp();
        dst[blk * 32 + lane] = slot_ple_dequant<k_fmt>(smem_blk[warp], lane, params.fp8_scale);
        __syncwarp();
    }
    kernels::pdl_launch_dependents();
}

__device__ __forceinline__ void store_slot_qsa_elem(__nv_bfloat16* dst_bf16, uint8_t* dst_fp8,
                                                    int idx, __nv_bfloat16 val) {
    if (dst_fp8 != nullptr) {
        dst_fp8[idx] = kernels::fp8x::f32_to_e4m3(__bfloat162float(val));
    } else {
        dst_bf16[idx] = val;
    }
}

template <int k_nt>
__device__ __forceinline__ void slot_rmsnorm_neox_rope(
    const __nv_bfloat16* __restrict__ src, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst, int head_dim, int rotary_dim, float eps,
    float neg_2_log_theta_over_d, int64_t pos, bool apply_rope, float* smem, float* s_rot,
    uint8_t* __restrict__ dst_fp8 = nullptr, int8_t* __restrict__ dst_i8 = nullptr,
    uint16_t* __restrict__ dst_i8_scales = nullptr) {
    const int tid = static_cast<int>(threadIdx.x);
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += k_nt) {
        const float v = __bfloat162float(src[d]);
        ss += v * v;
    }
    ss = kernels::warp_reduce_sum(ss);
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float w = tid < (k_nt >> 5) ? smem[tid] : 0.0f;
        w = kernels::warp_reduce_sum(w);
        if (tid == 0) smem[0] = rsqrtf(w / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    for (int d = tid; d < head_dim; d += k_nt) {
        s_rot[d] = __bfloat162float(src[d]) * inv * (norm_w != nullptr ? norm_w[d] : 1.0f);
    }
    __syncthreads();

    if (dst_i8 != nullptr) {
        if (apply_rope && rotary_dim > 0) {
            const int half_rot = rotary_dim >> 1;
            for (int p = tid; p < half_rot; p += k_nt) {
                const float inv_freq = expf(static_cast<float>(p) * neg_2_log_theta_over_d);
                float s = 0.0f;
                float c = 0.0f;
                kernels::sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
                const float x0 = s_rot[p];
                const float x1 = s_rot[p + half_rot];
                s_rot[p] = __bfloat162float(__float2bfloat16_rn(fmaf(x0, c, -x1 * s)));
                s_rot[p + half_rot] = __bfloat162float(__float2bfloat16_rn(fmaf(x0, s, x1 * c)));
            }
            for (int d = rotary_dim + tid; d < head_dim; d += k_nt) {
                s_rot[d] = __bfloat162float(__float2bfloat16_rn(s_rot[d]));
            }
            __syncthreads();
            kernels::attn::detail::gqa_i8_store_warp32(
                tid < head_dim ? s_rot[tid] : 0.0f, tid, head_dim, dst_i8, dst_i8_scales);
        } else {
            const float x =
                (tid < head_dim) ? __bfloat162float(__float2bfloat16_rn(s_rot[tid])) : 0.0f;
            kernels::attn::detail::gqa_i8_store_warp32(x, tid, head_dim, dst_i8, dst_i8_scales);
        }
        return;
    }

    if (apply_rope && rotary_dim > 0) {
        const int half_rot = rotary_dim >> 1;
        for (int p = tid; p < half_rot; p += k_nt) {
            const float inv_freq = expf(static_cast<float>(p) * neg_2_log_theta_over_d);
            float s = 0.0f;
            float c = 0.0f;
            kernels::sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
            const float x0 = s_rot[p];
            const float x1 = s_rot[p + half_rot];
            store_slot_qsa_elem(dst, dst_fp8, p, __float2bfloat16_rn(fmaf(x0, c, -x1 * s)));
            store_slot_qsa_elem(dst, dst_fp8, p + half_rot,
                                __float2bfloat16_rn(fmaf(x0, s, x1 * c)));
        }
        for (int d = rotary_dim + tid; d < head_dim; d += k_nt) {
            store_slot_qsa_elem(dst, dst_fp8, d, __float2bfloat16_rn(s_rot[d]));
        }
    } else {
        for (int d = tid; d < head_dim; d += k_nt) {
            store_slot_qsa_elem(dst, dst_fp8, d, __float2bfloat16_rn(s_rot[d]));
        }
    }
}

__global__ void __launch_bounds__(k_threads)
qsa_qkv_prep_slots_kernel(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                          int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                          const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                          __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                          const kernels::SlotInput* __restrict__ slots_dev,
                          const kernels::TreeSpec* __restrict__ slot_trees_dev, int bucket_slots,
                          int q_heads, int kv_heads, int total_slots, int head_dim, int rotary_dim,
                          float eps, float neg_2_log_theta_over_d, bool apply_rope,
                          QsaDirectKvStore kv_store, uint32_t zero_opaque) {
    __shared__ float smem[k_threads >> 5];
    __shared__ float s_rot[k_threads];
    __shared__ int64_t s_pos;
    __shared__ int s_phys_page;
    __shared__ int s_kv_sub;

    const int blk = static_cast<int>(blockIdx.x);
    const int row_idx = blk / total_slots;
    const int slot = blk - row_idx * total_slots;
    const int tid = static_cast<int>(threadIdx.x);
    const bool direct_kv = (kv_store.k_cache != nullptr && kv_store.v_cache != nullptr);

    kernels::pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const int b = find_slot_row(slots_dev, bucket_slots, row_idx);
        if (b >= 0) {
            const kernels::SlotInput si = slots_dev[b];
            const int dt = row_idx - si.offset_rows;
            const int pos_off =
                (slot_trees_dev != nullptr && dt >= 0 && dt < kernels::k_max_tree_nodes)
                    ? static_cast<int>(slot_trees_dev[b].depth[dt])
                    : dt;
            s_pos = static_cast<int64_t>(si.seq_tokens) + pos_off;
            if (direct_kv) {
                const int64_t kv_pos = static_cast<int64_t>(si.seq_tokens) + dt;
                const int lp = static_cast<int>(kv_pos >> 4);
                s_kv_sub = static_cast<int>(kv_pos & 15);
                s_phys_page =
                    (lp >= 0 && lp < kv_store.max_pages_per_slot)
                        ? kv_store.block_tables[static_cast<int64_t>(si.slot_id) *
                                                    kv_store.max_pages_per_slot +
                                                lp]
                        : -1;
            } else {
                s_kv_sub = 0;
                s_phys_page = -1;
            }
        } else {
            s_pos = -1;
            s_kv_sub = 0;
            s_phys_page = -1;
        }
    }
    __syncthreads();
    if (s_pos < 0) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int sub = s_kv_sub;
    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        if (tid < head_dim) {
            const int64_t src_off = static_cast<int64_t>(row_idx) * v_row_stride +
                                    static_cast<int64_t>(vh) * head_dim + tid;
            const __nv_bfloat16 val = v_src[src_off];
            if (direct_kv) {
                if (s_phys_page >= 0) {
                    char* const v_page = static_cast<char*>(kv_store.v_cache) +
                                         static_cast<int64_t>(s_phys_page) *
                                             kv_store.v_page_stride_bytes;
                    const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + vh;
                    const int64_t sub_off = sub_tok_h * head_dim;
                    if (kv_store.kv_fmt == kv::Format::fp8) {
                        reinterpret_cast<uint8_t*>(v_page)[sub_off + tid] =
                            kernels::fp8x::f32_to_e4m3(__bfloat162float(val));
                    } else if (kv_store.kv_fmt == kv::Format::int8) {
                        char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                               static_cast<int64_t>(s_phys_page) *
                                                   kv_store.aux_page_stride_bytes;
                        const int groups = head_dim >> 5;
                        kernels::attn::detail::gqa_i8_store_warp32(
                            __bfloat162float(val), tid, head_dim,
                            reinterpret_cast<int8_t*>(v_page) + sub_off,
                            reinterpret_cast<uint16_t*>(aux_page) + sub_tok_h * (2 * groups) +
                                groups);
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(v_page)[sub_off + tid] = val;
                    }
                }
            } else {
                const int64_t dst_off =
                    (static_cast<int64_t>(row_idx) * kv_heads + vh) * head_dim + tid;
                v_out[dst_off] = val;
            }
        }
        kernels::pdl_launch_dependents();
        return;
    }

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    uint8_t* dst_fp8 = nullptr;
    int8_t* dst_i8 = nullptr;
    uint16_t* dst_i8_scales = nullptr;
    const float* norm_w = nullptr;
    if (slot < q_heads) {
        src = qg + static_cast<int64_t>(row_idx) * qg_row_stride +
              static_cast<int64_t>(slot) * (2 * head_dim);
        dst = q_out + (static_cast<int64_t>(row_idx) * q_heads + slot) * head_dim;
        norm_w = q_norm_w;
    } else {
        const int kh = slot - q_heads;
        src = k_src + static_cast<int64_t>(row_idx) * k_row_stride +
              static_cast<int64_t>(kh) * head_dim;
        if (direct_kv) {
            if (s_phys_page < 0) {
                kernels::pdl_launch_dependents();
                return;
            }
            char* const k_page = static_cast<char*>(kv_store.k_cache) +
                                 static_cast<int64_t>(s_phys_page) * kv_store.k_page_stride_bytes;
            const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + kh;
            const int64_t sub_off = sub_tok_h * head_dim;
            if (kv_store.kv_fmt == kv::Format::fp8) {
                dst_fp8 = reinterpret_cast<uint8_t*>(k_page) + sub_off;
            } else if (kv_store.kv_fmt == kv::Format::int8) {
                char* const aux_page = static_cast<char*>(kv_store.aux_cache) +
                                       static_cast<int64_t>(s_phys_page) *
                                           kv_store.aux_page_stride_bytes;
                const int groups = head_dim >> 5;
                dst_i8 = reinterpret_cast<int8_t*>(k_page) + sub_off;
                dst_i8_scales =
                    reinterpret_cast<uint16_t*>(aux_page) + sub_tok_h * (2 * groups);
            } else {
                dst = reinterpret_cast<__nv_bfloat16*>(k_page) + sub_off;
            }
        } else {
            dst = k_out + (static_cast<int64_t>(row_idx) * kv_heads + kh) * head_dim;
        }
        norm_w = k_norm_w;
    }

    slot_rmsnorm_neox_rope<k_threads>(src, norm_w, dst, head_dim, rotary_dim, eps,
                                      neg_2_log_theta_over_d, s_pos, apply_rope, smem, s_rot,
                                      dst_fp8, dst_i8, dst_i8_scales);
    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(k_idx_threads)
qsa_idx_prep_slots_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                          const float* __restrict__ q_norm_w, __nv_bfloat16* q_out,
                          __nv_bfloat16* __restrict__ k_out,
                          const kernels::SlotInput* __restrict__ slots_dev,
                          const kernels::TreeSpec* __restrict__ slot_trees_dev, int bucket_slots,
                          int idx_q_heads, int idx_kv_heads, int q_slots, int total_slots,
                          int head_dim, int rotary_dim, float eps, float neg_2_log_theta_over_d,
                          uint32_t zero_opaque) {
    __shared__ float smem[k_idx_threads >> 5];
    __shared__ float s_rot[k_idx_threads];
    __shared__ int64_t s_pos;

    const int blk = static_cast<int>(blockIdx.x);
    const int row_idx = blk / total_slots;
    const int slot = blk - row_idx * total_slots;
    const int tid = static_cast<int>(threadIdx.x);

    kernels::pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const int b = find_slot_row(slots_dev, bucket_slots, row_idx);
        if (b >= 0) {
            const kernels::SlotInput si = slots_dev[b];
            const int dt = row_idx - si.offset_rows;
            const int pos_off =
                (slot_trees_dev != nullptr && dt >= 0 && dt < kernels::k_max_tree_nodes)
                    ? static_cast<int>(slot_trees_dev[b].depth[dt])
                    : dt;
            s_pos = static_cast<int64_t>(si.seq_tokens) + pos_off;
        } else {
            s_pos = -1;
        }
    }
    __syncthreads();
    if (s_pos < 0) {
        kernels::pdl_launch_dependents();
        return;
    }

    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        if (tid < head_dim) {
            const int64_t src_off = static_cast<int64_t>(row_idx) * src_row_stride +
                                    static_cast<int64_t>(idx_q_heads + kh) * head_dim + tid;
            const int64_t dst_off =
                (static_cast<int64_t>(row_idx) * idx_kv_heads + kh) * head_dim + tid;
            k_out[dst_off] = qk_src[src_off];
        }
        kernels::pdl_launch_dependents();
        return;
    }

    const __nv_bfloat16* src = qk_src + static_cast<int64_t>(row_idx) * src_row_stride +
                               static_cast<int64_t>(slot) * head_dim;
    __nv_bfloat16* dst = q_out + (static_cast<int64_t>(row_idx) * idx_q_heads + slot) * head_dim;
    slot_rmsnorm_neox_rope<k_idx_threads>(src, q_norm_w, dst, head_dim, rotary_dim, eps,
                                          neg_2_log_theta_over_d, s_pos, true, smem, s_rot);
    kernels::pdl_launch_dependents();
}

}  // namespace

void ple_dilated_conv1d_slots(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                              const float* conv_w, float* state_base,
                              int64_t state_slot_stride_elems, __nv_bfloat16* hc_state,
                              const kernels::SlotInput* slots_dev, int bucket_slots, int channels,
                              int conv_k, int dilation, cudaStream_t stream) {
    if (bucket_slots <= 0 || channels <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4::ple_dilated_conv1d_slots: requires conv_k=4, dilation=3");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)),
                    static_cast<unsigned>(bucket_slots));
    CUDA_CHECK(kernels::pdl_launch(ple_dilated_conv_slots_kernel, grid, dim3(k_threads), 0, stream,
                                   kernels::pdl_device_enabled(), x_norm, gated_val, conv_w,
                                   state_base, state_slot_stride_elems, hc_state, slots_dev,
                                   channels, 0u));
}

void ple_dilated_conv1d_deferred_slots(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                       const float* conv_w, const float* state_base,
                                       int64_t state_slot_stride_elems, __nv_bfloat16* hc_state,
                                       __nv_bfloat16* conv_in_stash,
                                       const kernels::SlotInput* slots_dev, int bucket_slots,
                                       int channels, int conv_k, int dilation, cudaStream_t stream,
                                       const kernels::TreeSpec* slot_trees_dev) {
    if (bucket_slots <= 0 || channels <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4::ple_dilated_conv1d_deferred_slots: requires conv_k=4, dilation=3");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)),
                    static_cast<unsigned>(bucket_slots));
    if (slot_trees_dev != nullptr) {
        CUDA_CHECK(kernels::pdl_launch(ple_dilated_conv_deferred_slots_kernel<true>, grid,
                                       dim3(k_threads), 0, stream, kernels::pdl_device_enabled(),
                                       x_norm, gated_val, conv_w, state_base,
                                       state_slot_stride_elems, hc_state, conv_in_stash, slots_dev,
                                       slot_trees_dev, channels, 0u));
    } else {
        CUDA_CHECK(kernels::pdl_launch(ple_dilated_conv_deferred_slots_kernel<false>, grid,
                                       dim3(k_threads), 0, stream, kernels::pdl_device_enabled(),
                                       x_norm, gated_val, conv_w, state_base,
                                       state_slot_stride_elems, hc_state, conv_in_stash, slots_dev,
                                       static_cast<const kernels::TreeSpec*>(nullptr), channels,
                                       0u));
    }
}

void ple_dilated_conv1d_commit_slots(const __nv_bfloat16* conv_in_stash, float* state_base,
                                     int64_t state_slot_stride_elems, int channels,
                                     const kernels::SlotInput* slots_dev,
                                     const int32_t* slot_accepted_dev, int bucket_slots,
                                     cudaStream_t stream,
                                     const kernels::SlotTreeCommit* slot_commits_dev) {
    if (bucket_slots <= 0 || channels <= 0) return;
    SEPPIA_CHECK(conv_in_stash && state_base && slots_dev && slot_accepted_dev,
                 "qwen4::ple_dilated_conv1d_commit_slots: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)),
                    static_cast<unsigned>(bucket_slots));
    CUDA_CHECK(kernels::pdl_launch(ple_dilated_conv_commit_slots_kernel, grid, dim3(k_threads), 0,
                                   stream, kernels::pdl_device_enabled(), conv_in_stash, state_base,
                                   state_slot_stride_elems, channels, slots_dev, slot_accepted_dev,
                                   slot_commits_dev, 0u));
}

void ple_uva_gather_dequant_slots(weights::Storage storage, const void* table_dev,
                                  const PleDeviceParams& params, const int32_t* tokens_dev,
                                  const int32_t* slot_prev_tokens_dev, int prev_stride_elems,
                                  const kernels::SlotInput* slots_dev, int bucket_slots,
                                  int max_rows, __nv_bfloat16* out_bf16, cudaStream_t stream,
                                  const kernels::TreeSpec* slot_trees_dev) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(table_dev && tokens_dev && slots_dev && out_bf16,
                 "qwen4::ple_uva_gather_dequant_slots: null pointer");
    const int total_out_rows = max_rows * params.n_heads;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(total_out_rows, k_ple_uva_warps)));
    const bool use_pdl = kernels::pdl_device_enabled();
    const auto* table_u8 = static_cast<const uint8_t*>(table_dev);
    switch (storage) {
        case weights::Storage::iq4_nl:
            CUDA_CHECK(kernels::pdl_launch(
                ple_uva_gather_dequant_slots_kernel<weights::Storage::iq4_nl>, grid,
                dim3(k_ple_uva_threads), 0, stream, use_pdl, table_u8, params, tokens_dev,
                slot_prev_tokens_dev, prev_stride_elems, slots_dev, slot_trees_dev, bucket_slots,
                max_rows, out_bf16, 0u));
            return;
        case weights::Storage::q4_1:
            CUDA_CHECK(kernels::pdl_launch(
                ple_uva_gather_dequant_slots_kernel<weights::Storage::q4_1>, grid,
                dim3(k_ple_uva_threads), 0, stream, use_pdl, table_u8, params, tokens_dev,
                slot_prev_tokens_dev, prev_stride_elems, slots_dev, slot_trees_dev, bucket_slots,
                max_rows, out_bf16, 0u));
            return;
        case weights::Storage::q8_0:
            CUDA_CHECK(kernels::pdl_launch(
                ple_uva_gather_dequant_slots_kernel<weights::Storage::q8_0>, grid,
                dim3(k_ple_uva_threads), 0, stream, use_pdl, table_u8, params, tokens_dev,
                slot_prev_tokens_dev, prev_stride_elems, slots_dev, slot_trees_dev, bucket_slots,
                max_rows, out_bf16, 0u));
            return;
        case weights::Storage::fp8_e4m3:
            CUDA_CHECK(kernels::pdl_launch(
                ple_uva_gather_dequant_slots_kernel<weights::Storage::fp8_e4m3>, grid,
                dim3(k_ple_uva_threads), 0, stream, use_pdl, table_u8, params, tokens_dev,
                slot_prev_tokens_dev, prev_stride_elems, slots_dev, slot_trees_dev, bucket_slots,
                max_rows, out_bf16, 0u));
            return;
        default:
            SEPPIA_CHECK(false, "qwen4::ple_uva_gather_dequant_slots: unsupported PLE storage");
    }
}

void qsa_qkv_prep_slots_bf16(const __nv_bfloat16* qg, int qg_row_stride,
                             const __nv_bfloat16* k_src, int k_row_stride,
                             const __nv_bfloat16* v_src, int v_row_stride, const float* q_norm_w,
                             const float* k_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int max_rows, int q_heads, int kv_heads,
                             int head_dim, int rotary_dim, float eps, float rope_theta,
                             bool apply_rope, cudaStream_t stream,
                             const QsaDirectKvStore* kv_store,
                             const kernels::TreeSpec* slot_trees_dev) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    QsaDirectKvStore kv = kv_store != nullptr ? *kv_store : QsaDirectKvStore{};
    if (kv.k_cache != nullptr && kv.v_cache != nullptr) {
        SEPPIA_CHECK(kv.block_tables != nullptr && kv.max_pages_per_slot > 0 &&
                         (kv.kv_fmt == kv::Format::bf16 || kv.kv_fmt == kv::Format::fp8 ||
                          (kv.kv_fmt == kv::Format::int8 && kv.aux_cache != nullptr &&
                           (head_dim % 32) == 0)),
                     "qwen4::qsa_qkv_prep_slots_bf16: invalid direct kv store");
        const int64_t default_stride =
            static_cast<int64_t>(kernels::attn::gqa_k_bytes(
                kv.kv_fmt, kernels::attn::k_kv_page_tokens, kv_heads, head_dim));
        if (kv.k_page_stride_bytes <= 0) kv.k_page_stride_bytes = default_stride;
        if (kv.v_page_stride_bytes <= 0) kv.v_page_stride_bytes = default_stride;
        if (kv.kv_fmt == kv::Format::int8 && kv.aux_page_stride_bytes <= 0) {
            kv.aux_page_stride_bytes =
                static_cast<int64_t>(kernels::attn::gqa_aux_bytes(
                    kv.kv_fmt, kernels::attn::k_kv_page_tokens, kv_heads, head_dim));
        }
    }
    const int total_slots = q_heads + 2 * kv_heads;
    const float neg_2_log_theta_over_d =
        rotary_dim > 0 ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                            static_cast<double>(rotary_dim))
                       : 0.0f;
    const dim3 grid(static_cast<unsigned>(max_rows * total_slots));
    CUDA_CHECK(kernels::pdl_launch(qsa_qkv_prep_slots_kernel, grid, dim3(k_threads), 0, stream,
                                   kernels::pdl_device_enabled(), qg, qg_row_stride, k_src,
                                   k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
                                   k_out, v_out, slots_dev, slot_trees_dev, bucket_slots, q_heads,
                                   kv_heads, total_slots, head_dim, rotary_dim, eps,
                                   neg_2_log_theta_over_d, apply_rope, kv, 0u));
}

void qsa_idx_prep_slots_bf16(const __nv_bfloat16* qk_src, int src_row_stride,
                             const float* q_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             const kernels::SlotInput* slots_dev, int bucket_slots, int max_rows,
                             int idx_q_heads, int idx_kv_heads, int head_dim, int rotary_dim,
                             float eps, float rope_theta, bool prepare_q, bool copy_k,
                             cudaStream_t stream, const kernels::TreeSpec* slot_trees_dev) {
    if (bucket_slots <= 0 || max_rows <= 0 || (!prepare_q && !copy_k)) return;
    const int q_slots = prepare_q ? idx_q_heads : 0;
    const int total_slots = q_slots + (copy_k ? idx_kv_heads : 0);
    const float neg_2_log_theta_over_d =
        rotary_dim > 0 ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                            static_cast<double>(rotary_dim))
                       : 0.0f;
    const dim3 grid(static_cast<unsigned>(max_rows * total_slots));
    CUDA_CHECK(kernels::pdl_launch(qsa_idx_prep_slots_kernel, grid, dim3(k_idx_threads), 0, stream,
                                   kernels::pdl_device_enabled(), qk_src, src_row_stride, q_norm_w,
                                   q_out, k_out, slots_dev, slot_trees_dev, bucket_slots,
                                   idx_q_heads, idx_kv_heads, q_slots, total_slots, head_dim,
                                   rotary_dim, eps, neg_2_log_theta_over_d, 0u));
}

namespace {

__global__ void __launch_bounds__(k_threads)
copy_strided_bf16_kernel(const __nv_bfloat16* __restrict__ src, int src_row_stride,
                         __nv_bfloat16* __restrict__ dst, int dst_row_stride, int rows, int cols,
                         uint32_t zero_opaque) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    kernels::pdl_wait_fenced(zero_opaque);
    const int total = rows * cols;
    if (idx < total) {
        const int r = idx / cols;
        const int c = idx - r * cols;
        dst[static_cast<int64_t>(r) * dst_row_stride + c] =
            src[static_cast<int64_t>(r) * src_row_stride + c];
    }
    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(32)
apply_solo_step_args_kernel(const SoloStepArgs* __restrict__ args, int64_t* __restrict__ dev_pos,
                            int32_t* __restrict__ dev_ple_prev, int ple_prev_cap,
                            uint32_t zero_opaque) {
    kernels::pdl_wait_fenced(zero_opaque);
    if (threadIdx.x == 0) {
        if (dev_pos != nullptr) {
            dev_pos[0] = args->verify_pos[0];
            dev_pos[1] = args->verify_pos[1];
        }
        if (dev_ple_prev != nullptr && ple_prev_cap > 0) {
            const int n = min(args->ple_prev_count, min(ple_prev_cap, k_max_ple_ngram));
            for (int i = 0; i < n; ++i) {
                dev_ple_prev[i] = args->ple_prev[i];
            }
        }
    }
    kernels::pdl_launch_dependents();
}

__device__ __forceinline__ void solo_compute_sorted_topk_probs(const float* vals, int k,
                                                               float temperature, float top_p,
                                                               float min_p, float softcap,
                                                               float* probs) {
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const float zmax = kernels::head::detail::transform_logit(vals[0], softcap, inv_sc, inv_t);
    const float min_z =
        (min_p > 0.0f) ? (min_p >= 1.0f ? zmax : fminf(zmax + logf(min_p), zmax)) : -CUDART_INF_F;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float z = kernels::head::detail::transform_logit(vals[i], softcap, inv_sc, inv_t);
        const float w = (i == 0 || z >= min_z) ? expf(z - zmax) : 0.0f;
        probs[i] = w;
        sum += w;
    }
    if (sum > 0.0f && sum == sum) {
        const float inv_sum = 1.0f / sum;
        for (int i = 0; i < k; ++i) probs[i] *= inv_sum;
    } else {
        probs[0] = 1.0f;
        for (int i = 1; i < k; ++i) probs[i] = 0.0f;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cdf = 0.0f;
        float kept_sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            const float p = probs[i];
            const bool keep = (i == 0) || (p > 0.0f && cdf < top_p);
            cdf += p;
            if (keep) {
                kept_sum += p;
            } else {
                probs[i] = 0.0f;
            }
        }
        if (kept_sum > 0.0f && kept_sum == kept_sum) {
            const float inv_k = 1.0f / kept_sum;
            for (int i = 0; i < k; ++i) probs[i] *= inv_k;
        } else {
            probs[0] = 1.0f;
            for (int i = 1; i < k; ++i) probs[i] = 0.0f;
        }
    }
}

__device__ __forceinline__ int32_t solo_sample_cdf_topk(const int32_t* ids, const float* probs,
                                                        int k, float u) {
    float cdf = 0.0f;
    int last_nz = 0;
    for (int i = 0; i < k; ++i) {
        const float p = probs[i];
        if (p > 0.0f) {
            last_nz = i;
            cdf += p;
            if (cdf > u) return ids[i];
        }
    }
    return ids[last_nz];
}

__global__ void __launch_bounds__(32)
verify_accept_tree_topk_dev_kernel(const int32_t* __restrict__ topk_ids,
                                   const float* __restrict__ topk_vals, int top_k,
                                   const kernels::TreeSpec* __restrict__ tree_spec,
                                   const SoloStepArgs* __restrict__ args,
                                   kernels::head::AcceptResult* __restrict__ accept_out,
                                   kernels::TreeCommit* __restrict__ commit_out,
                                   int32_t* __restrict__ emitted_out) {
    __shared__ float probs[kernels::head::k_max_pruned_topk];
    if (threadIdx.x != 0) return;
    const int n_nodes = tree_spec->num_nodes;
    const float temperature = args->temperature;
    const float top_p = args->top_p;
    const float min_p = args->min_p;
    const float softcap = args->softcap;
    const unsigned long long seed = static_cast<unsigned long long>(args->rng_seed);
    const unsigned long long counter = static_cast<unsigned long long>(args->rng_counter);
    int cur = 0;
    int accepted = 0;
    commit_out->path[0] = 0;
    for (;;) {
        const int32_t* ids = topk_ids + static_cast<std::size_t>(cur) * top_k;
        const float* vals = topk_vals + static_cast<std::size_t>(cur) * top_k;
        solo_compute_sorted_topk_probs(vals, top_k, temperature, top_p, min_p, softcap, probs);
        const float u =
            static_cast<float>(kernels::head::detail::random_bits(
                seed, counter + static_cast<unsigned long long>(accepted), 0x544F504Bu, 0u)) *
            (1.0f / 16777216.0f);
        const int32_t pred = solo_sample_cdf_topk(ids, probs, top_k, u);
        emitted_out[accepted] = pred;
        int next_c = -1;
        uint32_t cm = static_cast<uint32_t>(tree_spec->child_mask[cur]);
        while (cm != 0u) {
            const int c = __ffs(static_cast<int>(cm)) - 1;
            cm &= (cm - 1u);
            if (c > cur && c < n_nodes && tree_spec->tokens[c] == pred) {
                next_c = c;
                break;
            }
        }
        if (next_c < 0 || accepted + 1 >= n_nodes) {
            accept_out->accepted = accepted;
            accept_out->next = pred;
            commit_out->count = accepted + 1;
            return;
        }
        ++accepted;
        commit_out->path[accepted] = static_cast<int16_t>(next_c);
        cur = next_c;
    }
}

__global__ void __launch_bounds__(k_threads)
zero_inactive_rows_bf16_kernel(__nv_bfloat16* __restrict__ rows_bf16,
                               const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                               int cols, uint32_t pdl_tag) {
    (void)pdl_tag;
    kernels::pdl_wait();
    const int row = static_cast<int>(blockIdx.x);
    bool active = false;
    for (int b = 0; b < bucket_slots; ++b) {
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id >= 0 && row >= s.offset_rows && row < s.offset_rows + 1 + s.draft_tokens) {
            active = true;
            break;
        }
    }
    if (!active) {
        __nv_bfloat16* dst = rows_bf16 + static_cast<std::size_t>(row) * cols;
        const int tid = static_cast<int>(threadIdx.x);
        if ((cols & 7) == 0) {
            auto* dst4 = reinterpret_cast<uint4*>(dst);
            const int n4 = cols >> 3;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int i = tid; i < n4; i += k_threads) dst4[i] = z;
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            for (int i = tid; i < cols; i += k_threads) dst[i] = z;
        }
    }
    kernels::pdl_trigger();
}

}  // namespace

void copy_strided_bf16(const __nv_bfloat16* src, int src_row_stride, __nv_bfloat16* dst,
                       int dst_row_stride, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr && src_row_stride >= cols &&
                     dst_row_stride >= cols,
                 "qwen4::copy_strided_bf16: invalid arguments");
    const int total = rows * cols;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(total, k_threads)));
    CUDA_CHECK(kernels::pdl_launch(copy_strided_bf16_kernel, grid, dim3(k_threads), 0, stream,
                                   kernels::pdl_device_enabled(), src, src_row_stride, dst,
                                   dst_row_stride, rows, cols, 0u));
}

void zero_inactive_rows_bf16(__nv_bfloat16* rows_bf16, const kernels::SlotInput* slots_dev,
                             int bucket_slots, int batch_rows, int cols, cudaStream_t stream) {
    if (batch_rows <= 0 || cols <= 0 || bucket_slots <= 0) return;
    SEPPIA_CHECK(rows_bf16 != nullptr && slots_dev != nullptr,
                 "qwen4::zero_inactive_rows_bf16: null pointer");
    CUDA_CHECK(kernels::pdl_launch(zero_inactive_rows_bf16_kernel,
                                   dim3(static_cast<unsigned>(batch_rows)), dim3(k_threads), 0,
                                   stream, kernels::pdl_device_enabled(), rows_bf16, slots_dev,
                                   bucket_slots, cols, 0u));
}

void apply_solo_step_args(const SoloStepArgs* args_dev, int64_t* dev_pos, int32_t* dev_ple_prev,
                          int ple_prev_cap, cudaStream_t stream) {
    SEPPIA_CHECK(args_dev != nullptr, "qwen4::apply_solo_step_args: null args");
    CUDA_CHECK(kernels::pdl_launch(apply_solo_step_args_kernel, dim3(1), dim3(32), 0, stream,
                                   kernels::pdl_device_enabled(), args_dev, dev_pos, dev_ple_prev,
                                   ple_prev_cap, 0u));
}

void verify_accept_tree_topk_dev(const int32_t* topk_ids, const float* topk_vals, int top_k,
                                 const kernels::TreeSpec* tree_spec_dev,
                                 const SoloStepArgs* args_dev,
                                 kernels::head::AcceptResult* accept_out,
                                 kernels::TreeCommit* commit_out, int32_t* emitted_out,
                                 cudaStream_t stream) {
    SEPPIA_CHECK(topk_ids != nullptr && topk_vals != nullptr && tree_spec_dev != nullptr &&
                     args_dev != nullptr && accept_out != nullptr && commit_out != nullptr &&
                     emitted_out != nullptr && top_k > 0 &&
                     top_k <= kernels::head::k_max_pruned_topk,
                 "qwen4::verify_accept_tree_topk_dev: invalid arguments");
    verify_accept_tree_topk_dev_kernel<<<1, 32, 0, stream>>>(
        topk_ids, topk_vals, top_k, tree_spec_dev, args_dev, accept_out, commit_out, emitted_out);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(32)
patch_batch_draft_tokens_kernel(int32_t* __restrict__ batch_tokens,
                                int32_t* __restrict__ sampler_draft_tokens,
                                const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                                const int32_t* const* __restrict__ src_tokens_ptr_dev,
                                const int32_t* __restrict__ src_stride_dev,
                                const int8_t* __restrict__ src_slot_idx_dev, int max_rows) {
    const int32_t* const src_tokens = *src_tokens_ptr_dev;
    if (src_tokens == nullptr) return;
    const int stride = *src_stride_dev;
    if (stride <= 0) return;
    const int lane = static_cast<int>(threadIdx.x);
    for (int b = 0; b < bucket_slots; ++b) {
        const int src_idx = static_cast<int>(src_slot_idx_dev[b]);
        if (src_idx < 0) continue;
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id < 0 || s.draft_tokens <= 0) continue;
        const int draft_base = s.offset_rows - b;
        const int32_t* const src_row =
            src_tokens + static_cast<std::size_t>(src_idx) * static_cast<std::size_t>(stride);
        for (int j = lane; j < s.draft_tokens; j += 32) {
            const int32_t tok = src_row[j];
            if (s.offset_rows + 1 + j < max_rows) {
                batch_tokens[s.offset_rows + 1 + j] = tok;
            }
            if (sampler_draft_tokens != nullptr && draft_base + j >= 0 &&
                draft_base + j < max_rows) {
                sampler_draft_tokens[draft_base + j] = tok;
            }
        }
    }
}

void patch_batch_draft_tokens(int32_t* batch_tokens, int32_t* sampler_draft_tokens,
                              const kernels::SlotInput* slots_dev, int bucket_slots,
                              const int32_t* const* src_tokens_ptr_dev,
                              const int32_t* src_stride_dev, const int8_t* src_slot_idx_dev,
                              int max_rows, cudaStream_t stream) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(batch_tokens != nullptr && slots_dev != nullptr &&
                     src_tokens_ptr_dev != nullptr && src_stride_dev != nullptr &&
                     src_slot_idx_dev != nullptr,
                 "qwen4::patch_batch_draft_tokens: null pointer");
    patch_batch_draft_tokens_kernel<<<1, 32, 0, stream>>>(
        batch_tokens, sampler_draft_tokens, slots_dev, bucket_slots, src_tokens_ptr_dev,
        src_stride_dev, src_slot_idx_dev, max_rows);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(32)
patch_batch_tree_specs_kernel(int32_t* __restrict__ batch_tokens,
                              kernels::TreeSpec* __restrict__ dst_trees,
                              const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                              const kernels::TreeSpec* const* __restrict__ src_trees_ptr_dev,
                              const int8_t* __restrict__ src_slot_idx_dev, int max_rows) {
    const kernels::TreeSpec* const src_trees = *src_trees_ptr_dev;
    if (src_trees == nullptr) return;
    const int lane = static_cast<int>(threadIdx.x);
    constexpr int k_words = static_cast<int>(sizeof(kernels::TreeSpec) / sizeof(uint32_t));
    for (int b = 0; b < bucket_slots; ++b) {
        const int src_idx = static_cast<int>(src_slot_idx_dev[b]);
        if (src_idx < 0) continue;
        const kernels::SlotInput s = slots_dev[b];
        if (s.slot_id < 0) continue;
        const auto* const src_u32 = reinterpret_cast<const uint32_t*>(src_trees + src_idx);
        auto* const dst_u32 = reinterpret_cast<uint32_t*>(dst_trees + b);
        for (int w = lane; w < k_words; w += 32) dst_u32[w] = src_u32[w];
        __syncwarp();
        if (lane == 0) {
            const int n_nodes = max(
                1, min(dst_trees[b].num_nodes,
                       min(1 + max(0, s.draft_tokens), kernels::k_max_tree_nodes)));
            dst_trees[b].num_nodes = n_nodes;
            if (s.offset_rows >= 0 && s.offset_rows < max_rows) {
                dst_trees[b].tokens[0] = batch_tokens[s.offset_rows];
            }
            for (int j = 1; j < n_nodes; ++j) {
                if (s.offset_rows + j < max_rows) {
                    batch_tokens[s.offset_rows + j] = dst_trees[b].tokens[j];
                }
            }
        }
        __syncwarp();
    }
}

void patch_batch_tree_specs(int32_t* batch_tokens, kernels::TreeSpec* dst_trees_dev,
                            const kernels::SlotInput* slots_dev, int bucket_slots,
                            const kernels::TreeSpec* const* src_trees_ptr_dev,
                            const int8_t* src_slot_idx_dev, int max_rows, cudaStream_t stream) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(batch_tokens != nullptr && dst_trees_dev != nullptr && slots_dev != nullptr &&
                     src_trees_ptr_dev != nullptr && src_slot_idx_dev != nullptr,
                 "qwen4::patch_batch_tree_specs: null pointer");
    patch_batch_tree_specs_kernel<<<1, 32, 0, stream>>>(
        batch_tokens, dst_trees_dev, slots_dev, bucket_slots, src_trees_ptr_dev, src_slot_idx_dev,
        max_rows);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
