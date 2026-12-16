#include "kernels/attn/gqa_decode_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_decode_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                  int gate_head_stride, int gate_row_stride, const void* __restrict__ k_cache,
                  const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
                  const void* __restrict__ k_sink, const void* __restrict__ v_sink,
                  const void* __restrict__ k_win, const void* __restrict__ v_win, int q_heads,
                  int kv_heads, int m, int splits, int64_t pos0_val,
                  const int64_t* __restrict__ pos_dev, const int32_t* __restrict__ selected_blocks,
                  int top_blocks, int compress_ratio, float scale_log2e,
                  const uint8_t* __restrict__ tree_attn_mask,
                  const int32_t* __restrict__ block_table, int max_pages,
                  float* __restrict__ partials, uint16_t* __restrict__ out) {
    using S = GqaSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_gqa_nt);

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
    const int mi = static_cast<int>(blockIdx.z) / q_groups;
    const int q_group = static_cast<int>(blockIdx.z) % q_groups;
    const int q_local = q_group * k_gqa_nw + warp;
    const bool active_q = (q_local < gqa);
    const int hq = g * gqa + q_local;

    auto* const s_k = reinterpret_cast<float*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<float*>(smc + S::k_v_off);
    auto* const s_scores = reinterpret_cast<float*>(smc + S::k_scores_off);
    auto* const s_toks = reinterpret_cast<int32_t*>(smc + S::k_toks_off);

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int ctx_len = static_cast<int>(p0 + mi + 1);
    const int cache_len = static_cast<int>(p0 + m);
    const int boundary = Tag::k_is_seal ? kv::seal_boundary(cache_len) : 0;

    const int n_pool_blocks =
        (tree_attn_mask != nullptr ? static_cast<int>(p0) : ctx_len) / compress_ratio;
    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && n_pool_blocks > top_blocks);
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    const int eff_splits =
        (splits == 1 || total_slots <= 16)
            ? 1
            : min(splits, (total_slots + 15) / 16);
    if (splits > 1 && sp >= eff_splits) {
        if (active_q && lane == 0) {
            const std::size_t slot = static_cast<std::size_t>(mi * q_heads + hq) * splits + sp;
            gqa_partial_ml_ptr(partials, m, q_heads, splits)[slot] = make_float2(k_neg_init, 0.0f);
        }
        return;
    }

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const std::size_t q_off =
            (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        load_bf16x4(q + q_off + 4 * lane, q0);
        load_bf16x4(q + q_off + 128 + 4 * lane, q1);
        if constexpr (Tag::k_is_seal) {
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
        }
    }

    const int chunk = (total_slots + eff_splits - 1) / eff_splits;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < total_slots) ? (s_lo + chunk) : total_slots;
    const int32_t* const sel_row =
        is_sparse ? (selected_blocks + static_cast<std::size_t>(mi) * top_blocks) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = k_neg_init;
    float l_sum = 0.0f;

    for (int base = s_lo; base < s_hi; base += k_gqa_tile) {
        const int n_raw = (s_hi - base < k_gqa_tile) ? (s_hi - base) : k_gqa_tile;
        int n_tile = n_raw;
        if (is_sparse || tree_attn_mask != nullptr) {
            if (tid == 0) {
                int cnt = 0;
                for (int j = 0; j < n_raw; ++j) {
                    const int u = base + j;
                    int tok = -1;
                    if (is_sparse) {
                        if (u < sel_tokens) {
                            const int blk_id = sel_row[u / compress_ratio];
                            if (blk_id >= 0 && blk_id < n_pool_blocks) {
                                tok = blk_id * compress_ratio + (u % compress_ratio);
                            }
                        } else {
                            tok = tail_start + (u - sel_tokens);
                        }
                    } else {
                        tok = u;
                    }
                    if (tok >= 0 && tok < ctx_len &&
                        tree_tok_visible(tok, p0, mi, tree_attn_mask)) {
                        s_toks[cnt++] = tok;
                    }
                }
                while (cnt < k_gqa_tile) s_toks[cnt++] = -1;
            }
            __syncthreads();
            n_tile = 0;
            while (n_tile < n_raw && s_toks[n_tile] >= 0) ++n_tile;
        } else {
            if (tid < n_raw) s_toks[tid] = base + tid;
            __syncthreads();
        }

        if (n_tile > 0) {
            if (warp < n_tile) {
                load_gqa_kv_token<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                       kv_heads, g, s_toks[warp], boundary, s_lut, lane,
                                       s_k + warp * k_gqa_d, s_v + warp * k_gqa_d, block_table,
                                       max_pages);
            }
            __syncthreads();

            if (active_q) {
                gqa_attend_tile(q0, q1, s_k, s_v, s_scores + warp * k_gqa_tile, n_tile, scale_log2e,
                                lane, m_max, l_sum, acc0, acc1);
            }
        }
        __syncthreads();
    }

    if (!active_q) return;

    if (splits == 1) {
        const float inv_l = l_sum > 0.0f ? __fdividef(1.0f, l_sum) : 0.0f;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
                   static_cast<std::size_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr =
            out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<Tag::k_is_seal>(acc0, acc1, inv_l, gate_ptr, out_ptr, lane);
    } else {
        const std::size_t slot = static_cast<std::size_t>(mi * q_heads + hq) * splits + sp;
        float* const p_row = partials + slot * k_gqa_d;
        *reinterpret_cast<float4*>(p_row + 4 * lane) =
            make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
            make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        if (lane == 0) {
            gqa_partial_ml_ptr(partials, m, q_heads, splits)[slot] = make_float2(m_max, l_sum);
        }
    }
}

template <bool IsSeal>
__global__ void __launch_bounds__(IsSeal ? 256 : 128, 4)
gqa_reduce_splits_kernel(const float* __restrict__ partials, const uint16_t* __restrict__ gate,
                         int gate_head_stride, int gate_row_stride, int q_heads, int splits,
                         int m, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                         int top_blocks, int compress_ratio, bool has_sparse, bool is_tree,
                         bool coop_mode, bool direct_enabled, uint16_t* __restrict__ out) {
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    if (direct_enabled && static_cast<int>(p0 + m) <= k_direct_short_cutoff) {
        return;
    }
    const int item = static_cast<int>(blockIdx.x);
    const int sub_blk = static_cast<int>(blockIdx.y);
    const int mi = item / q_heads;
    const int hq = item % q_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int eff_splits =
        coop_mode ? gqa_coop_eff_splits(splits, static_cast<int>(p0 + mi + 1), p0, top_blocks,
                                        compress_ratio, has_sparse, is_tree)
                  : splits;

    const float* const base = partials + static_cast<std::size_t>(item) * splits * k_gqa_d;
    const float2* const ml_row =
        gqa_partial_ml_ptr(partials, m, q_heads, splits) + static_cast<std::size_t>(item) * splits;

    __shared__ float s_m[k_gqa_max_splits];
    __shared__ float s_l[k_gqa_max_splits];
    __shared__ float s_w[k_gqa_max_splits];
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];

    float my_m = k_neg_init;
    if (tid < eff_splits) {
        const float2 ml = __ldg(ml_row + tid);
        const float ms = (ml.y > 0.0f) ? ml.x : k_neg_init;
        s_m[tid] = ms;
        s_l[tid] = ml.y;
        my_m = ms;
    }
    if (warp < 4) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_m = fmaxf(my_m, __shfl_xor_sync(0xFFFFFFFFu, my_m, off));
        }
        if (lane == 0) s_wm[warp] = my_m;
    }
    __syncthreads();

    const float m_max = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
    float my_l = 0.0f;
    if (tid < eff_splits) {
        const float ls = s_l[tid];
        const float w = (ls > 0.0f) ? ex2_approx_ftz(s_m[tid] - m_max) : 0.0f;
        s_w[tid] = w;
        my_l = ls * w;
    }
    if (warp < 4) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_l += __shfl_xor_sync(0xFFFFFFFFu, my_l, off);
        }
        if (lane == 0) s_wl[warp] = my_l;
    }
    __syncthreads();

    const float l_tot = (s_wl[0] + s_wl[1]) + (s_wl[2] + s_wl[3]);
    const float inv_l = l_tot > 0.0f ? __fdividef(1.0f, l_tot) : 0.0f;

    auto gate_and_store_vec4 = [&](float (&o)[4], int d_base) {
        if (gate != nullptr) {
            const uint16_t* const gate_ptr =
                gate + static_cast<std::size_t>(mi) * gate_row_stride +
                static_cast<std::size_t>(hq) * gate_head_stride + d_base;
            float g4[4];
            load_bf16x4(gate_ptr, g4);
#pragma unroll
            for (int e = 0; e < 4; ++e) o[e] *= sigmoid_fast(g4[e]);
        }
        store_bf16x4(out + static_cast<std::size_t>(item) * k_gqa_d + d_base, o);
    };

    if constexpr (!IsSeal) {
        __shared__ float s_part[4][16];
        const int sp_lane = tid >> 2;
        const int vec = tid & 3;
        const int d_off = sub_blk * 16 + vec * 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sp = sp_lane; sp < eff_splits; sp += 32) {
            const float w = s_w[sp];
            if (w <= 0.0f) continue;
            const float4 a = __ldg(reinterpret_cast<const float4*>(
                base + static_cast<std::size_t>(sp) * k_gqa_d + d_off));
            acc[0] = fmaf(w, a.x, acc[0]);
            acc[1] = fmaf(w, a.y, acc[1]);
            acc[2] = fmaf(w, a.z, acc[2]);
            acc[3] = fmaf(w, a.w, acc[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc[e] += __shfl_xor_sync(0xFFFFFFFFu, acc[e], 4);
            acc[e] += __shfl_xor_sync(0xFFFFFFFFu, acc[e], 8);
            acc[e] += __shfl_xor_sync(0xFFFFFFFFu, acc[e], 16);
        }
        if ((lane >> 2) == 0) {
            *reinterpret_cast<float4*>(&s_part[warp][vec * 4]) =
                make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
        __syncthreads();
        if (tid < 4) {
            float o[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[e] = (s_part[0][tid * 4 + e] + s_part[1][tid * 4 + e] +
                        s_part[2][tid * 4 + e] + s_part[3][tid * 4 + e]) *
                       inv_l;
            }
            gate_and_store_vec4(o, sub_blk * 16 + tid * 4);
        }
    } else {
        __shared__ float s_o[8 * 128];
        const int half_off = sub_blk * 128;
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sp = warp; sp < eff_splits; sp += 8) {
            const float w = s_w[sp];
            if (w <= 0.0f) continue;
            const float4 a = __ldg(reinterpret_cast<const float4*>(
                base + static_cast<std::size_t>(sp) * k_gqa_d + half_off + 4 * lane));
            o0[0] = fmaf(w, a.x, o0[0]);
            o0[1] = fmaf(w, a.y, o0[1]);
            o0[2] = fmaf(w, a.z, o0[2]);
            o0[3] = fmaf(w, a.w, o0[3]);
        }
        *reinterpret_cast<float4*>(s_o + warp * 128 + 4 * lane) =
            make_float4(o0[0], o0[1], o0[2], o0[3]);
        __syncthreads();

        if (warp == 0) {
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float4 f0 = *reinterpret_cast<const float4*>(s_o + w * 128 + 4 * lane);
                o0[0] += f0.x;
                o0[1] += f0.y;
                o0[2] += f0.z;
                o0[3] += f0.w;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) o0[e] *= inv_l;
            unrotate_seal(o0, lane);
            gate_and_store_vec4(o0, half_off + 4 * lane);
        }
    }
}

template <class Tag>
void launch_gqa_decode_scalar(const GqaDecode& args, int splits, int gate_hs, int gate_rs,
                              float scale_log2e, cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSmem<Tag::k_is_seal>::k_bytes);
    const int scalar_q_groups = (args.shape.gqa() + k_gqa_nw - 1) / k_gqa_nw;
    const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(args.m * scalar_q_groups));
    gqa_decode_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
        static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
        gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
        args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits, args.pos0,
        args.pos_dev, args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
        args.tree_attn_mask, args.block_table, args.max_pages, static_cast<float*>(args.scratch),
        static_cast<uint16_t*>(args.out));
    CUDA_CHECK(cudaGetLastError());
}

template <bool IsSeal>
void launch_gqa_reduce_splits(const GqaDecode& args, int splits, bool use_tc_dense_m,
                              bool use_tc_split, int gate_hs, int gate_rs, cudaStream_t stream) {
    const dim3 rgrid(static_cast<unsigned>(args.m * args.shape.q_heads), IsSeal ? 2u : 16u);
    const unsigned rblk = IsSeal ? 256u : 128u;
    const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
    const bool direct_enabled = !IsSeal && use_tc_dense_m && splits >= 4 * args.m;
    gqa_reduce_splits_kernel<IsSeal><<<rgrid, rblk, 0, stream>>>(
        static_cast<const float*>(args.scratch), static_cast<const uint16_t*>(args.gate), gate_hs,
        gate_rs, args.shape.q_heads, splits, args.m, args.pos0, args.pos_dev, args.top_blocks,
        args.compress_ratio, has_sparse, args.tree_attn_mask != nullptr, use_tc_split,
        direct_enabled, static_cast<uint16_t*>(args.out));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::size_t gqa_decode_scratch_bytes(int max_m, const GqaShape& shape) noexcept {
    if (max_m <= 0 || shape.q_heads <= 0) return 0;
    return static_cast<std::size_t>(max_m) * static_cast<std::size_t>(shape.q_heads) *
           k_gqa_max_splits * k_part_stride * sizeof(float);
}

void gqa_decode(const GqaDecode& args, Stream stream) {
    validate_gqa_shape(args.shape, "gqa_decode: invalid shape");
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_gqa_max_m, "gqa_decode: invalid m");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_decode: null q/out");
    SEPPIA_CHECK(args.compress_ratio >= 1, "gqa_decode: invalid compress_ratio");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_decode: null seal sink/win");
        const int64_t ctx_bound =
            args.pos_dev != nullptr
                ? (args.max_ctx_tokens > 0 ? static_cast<int64_t>(args.max_ctx_tokens)
                                           : static_cast<int64_t>(k_seal_sink + k_seal_ring + 1))
                : (args.pos0 + args.m);
        if (ctx_bound > k_seal_sink + k_seal_ring) {
            SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                             args.aux_cache != nullptr,
                         "gqa_decode: null seal cache");
        }
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_decode: null kv cache");
    }

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs =
        args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    const std::size_t need_scratch = gqa_decode_scratch_bytes(args.m, args.shape);
    const bool has_scratch = (args.scratch != nullptr && args.scratch_bytes >= need_scratch);

    const bool guaranteed_dense = (args.selected_blocks == nullptr || args.top_blocks <= 0);
    int eff_keys = 0;
    if (args.pos_dev != nullptr) {
        eff_keys = !guaranteed_dense
                       ? std::max(args.budget_tokens, args.top_blocks * args.compress_ratio)
                       : (args.max_ctx_tokens > 0 ? args.max_ctx_tokens : 2048);
    } else {
        const int ctx_hi = static_cast<int>(args.pos0 + args.m);
        const bool sparse_now = (!guaranteed_dense && ctx_hi > args.budget_tokens);
        eff_keys = sparse_now ? (args.top_blocks * args.compress_ratio + args.compress_ratio)
                              : ctx_hi;
    }

    const int scalar_cutoff = kv::is_sealed(args.format) ? 256 : 128;
    const bool use_tc_dense_m =
        (guaranteed_dense && args.m >= 2 && (args.pos_dev != nullptr || eff_keys > scalar_cutoff));
    const bool use_tc_split =
        (!use_tc_dense_m && (args.pos_dev != nullptr || eff_keys > scalar_cutoff));

    const int q_groups = (args.shape.gqa() + 7) / 8;
    const bool host_direct_short =
        (args.pos_dev == nullptr && eff_keys <= k_direct_short_cutoff &&
         (guaranteed_dense || static_cast<int>(args.pos0 + args.m) <= args.budget_tokens));
    int splits = 1;
    if (has_scratch && eff_keys > 16 && !host_direct_short) {
        const int eff_q_groups =
            (use_tc_dense_m || use_tc_split) ? q_groups : (args.shape.gqa() + k_gqa_nw - 1) / k_gqa_nw;
        const int base_ctas =
            std::max(1, (use_tc_dense_m ? 1 : args.m) * args.shape.kv_heads * eff_q_groups);
        const int target_ctas = args.sms > 0 ? (args.sms * 2) : (use_tc_split ? 256 : 128);
        const int max_sp = std::clamp(target_ctas / base_ctas, 1, k_gqa_max_splits);
        const int n_tiles = (eff_keys + 15) / 16;
        const int raw_sp = std::min(max_sp, n_tiles);
        const int tiles_per_sp = (n_tiles + raw_sp - 1) / raw_sp;
        splits = (n_tiles + tiles_per_sp - 1) / tiles_per_sp;
    }

    auto s = static_cast<cudaStream_t>(stream);
    if (use_tc_dense_m) {
        launch_gqa_decode_tc_dense_m(args, splits, gate_hs, gate_rs, scale_log2e, s);
    } else if (use_tc_split) {
        launch_gqa_decode_tc_coop(args, splits, gate_hs, gate_rs, scale_log2e, s);
    } else {
        dispatch_gqa_format(args.format, [&](auto tag) {
            launch_gqa_decode_scalar<decltype(tag)>(args, splits, gate_hs, gate_rs, scale_log2e, s);
        });
    }

    if (splits > 1) {
        if (kv::is_sealed(args.format)) {
            launch_gqa_reduce_splits<true>(args, splits, use_tc_dense_m, use_tc_split, gate_hs,
                                           gate_rs, s);
        } else {
            launch_gqa_reduce_splits<false>(args, splits, use_tc_dense_m, use_tc_split, gate_hs,
                                            gate_rs, s);
        }
    }
}

}  // namespace seppia::kernels::attn
