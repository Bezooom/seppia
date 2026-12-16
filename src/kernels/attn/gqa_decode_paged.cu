#include "kernels/attn/gqa_common.cuh"
#include "kernels/attn/gqa_decode_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

inline int64_t resolve_k_stride(kv::Format fmt, int kv_heads, int head_dim, int64_t s) noexcept {
    if (s > 0) return s;
    if (fmt == kv::Format::bf16) return static_cast<int64_t>(k_kv_page_tokens) * kv_heads * head_dim * 2;
    if (fmt == kv::Format::fp8) return static_cast<int64_t>(k_kv_page_tokens) * kv_heads * head_dim;
    return static_cast<int64_t>(kv_heads) * static_cast<int64_t>(gqa_seal_k_block_bytes(fmt, head_dim));
}

inline int64_t resolve_v_stride(kv::Format fmt, int kv_heads, int head_dim, int64_t s) noexcept {
    if (s > 0) return s;
    if (fmt == kv::Format::bf16) return static_cast<int64_t>(k_kv_page_tokens) * kv_heads * head_dim * 2;
    if (fmt == kv::Format::fp8) return static_cast<int64_t>(k_kv_page_tokens) * kv_heads * head_dim;
    return static_cast<int64_t>(kv_heads) * static_cast<int64_t>(gqa_seal_v_block_bytes(fmt, head_dim));
}

inline int64_t resolve_aux_stride(int kv_heads, int head_dim, int64_t s) noexcept {
    if (s > 0) return s;
    return static_cast<int64_t>(kv_heads) * static_cast<int64_t>(gqa_seal_aux_block_bytes(head_dim));
}


template <class Tag>
__device__ __forceinline__ void load_gqa_kv_token_paged(
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, int64_t k_page_stride, int64_t v_page_stride,
    int64_t aux_page_stride, const void* __restrict__ k_sink, const void* __restrict__ v_sink,
    const void* __restrict__ k_win, const void* __restrict__ v_win,
    const uint16_t* __restrict__ seal_stash, const int32_t* __restrict__ bt, int max_pages,
    int kv_heads, int g, int tok, int pos0, int row0, int boundary, const uint16_t* s_lut, int lane,
    float* __restrict__ dst_k, float* __restrict__ dst_v) {
    float k0[4], k1[4], v0[4], v1[4];
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const int lp = tok >> 4;
        const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
        const int sub = tok & 15;
        const int64_t sub_off = (static_cast<int64_t>(sub) * kv_heads + g) * k_gqa_d;
        const auto* const kc =
            reinterpret_cast<const uint16_t*>(static_cast<const char*>(k_cache) +
                                              static_cast<int64_t>(phys_page) * k_page_stride) +
            sub_off;
        const auto* const vc =
            reinterpret_cast<const uint16_t*>(static_cast<const char*>(v_cache) +
                                              static_cast<int64_t>(phys_page) * v_page_stride) +
            sub_off;
        load_bf16x4(kc + 4 * lane, k0);
        load_bf16x4(kc + 128 + 4 * lane, k1);
        load_bf16x4(vc + 4 * lane, v0);
        load_bf16x4(vc + 128 + 4 * lane, v1);
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        const int lp = tok >> 4;
        const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
        const int sub = tok & 15;
        const int64_t sub_off = (static_cast<int64_t>(sub) * kv_heads + g) * k_gqa_d;
        const auto* const kc =
            reinterpret_cast<const uint8_t*>(static_cast<const char*>(k_cache) +
                                             static_cast<int64_t>(phys_page) * k_page_stride) +
            sub_off;
        const auto* const vc =
            reinterpret_cast<const uint8_t*>(static_cast<const char*>(v_cache) +
                                             static_cast<int64_t>(phys_page) * v_page_stride) +
            sub_off;
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), k0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 128 + 4 * lane), k1);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), v0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 128 + 4 * lane), v1);
    } else {
        if (seal_stash != nullptr && tok >= pos0) {
            const int64_t row = static_cast<int64_t>(row0 + (tok - pos0));
            const auto* const ks = seal_stash + ((row * 2 + 0) * kv_heads + g) * k_gqa_d;
            const auto* const vs = seal_stash + ((row * 2 + 1) * kv_heads + g) * k_gqa_d;
            load_bf16x4(ks + 4 * lane, k0);
            load_bf16x4(ks + 128 + 4 * lane, k1);
            load_bf16x4(vs + 4 * lane, v0);
            load_bf16x4(vs + 128 + 4 * lane, v1);
        } else if (tok < k_seal_sink) {
            const int64_t base = (static_cast<int64_t>(g) * k_seal_sink + tok) * k_gqa_d;
            const auto* const ks = static_cast<const uint16_t*>(k_sink) + base;
            const auto* const vs = static_cast<const uint16_t*>(v_sink) + base;
            load_bf16x4(ks + 4 * lane, k0);
            load_bf16x4(ks + 128 + 4 * lane, k1);
            load_bf16x4(vs + 4 * lane, v0);
            load_bf16x4(vs + 128 + 4 * lane, v1);
        } else if (tok >= boundary) {
            const int rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
            const int64_t base = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_gqa_d;
            const auto* const kw = static_cast<const uint16_t*>(k_win) + base;
            const auto* const vw = static_cast<const uint16_t*>(v_win) + base;
            load_bf16x4(kw + 4 * lane, k0);
            load_bf16x4(kw + 128 + 4 * lane, k1);
            load_bf16x4(vw + 4 * lane, v0);
            load_bf16x4(vw + 128 + 4 * lane, v1);
        } else {
            constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
            constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
            const int lp = tok >> 4;
            const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
            const int slot = tok & 15;
            const int64_t hb0 = static_cast<int64_t>(g) * k_gqa_halves;
            const int64_t hb1 = hb0 + 1;
            const auto* const kc =
                static_cast<const char*>(k_cache) + static_cast<int64_t>(phys_page) * k_page_stride;
            const auto* const vc =
                static_cast<const char*>(v_cache) + static_cast<int64_t>(phys_page) * v_page_stride;
            const auto* const ac = static_cast<const char*>(aux_cache) +
                                   static_cast<int64_t>(phys_page) * aux_page_stride;
            decode_seal_half_token<Tag::k_bk>(kc + hb0 * k_kb, ac + hb0 * k_seal_aux_bytes, 0, slot,
                                              s_lut, lane, k0);
            decode_seal_half_token<Tag::k_bk>(kc + hb1 * k_kb, ac + hb1 * k_seal_aux_bytes, 0, slot,
                                              s_lut, lane, k1);
            decode_seal_half_token<Tag::k_bv>(vc + hb0 * k_vb, ac + hb0 * k_seal_aux_bytes, 1, slot,
                                              s_lut, lane, v0);
            decode_seal_half_token<Tag::k_bv>(vc + hb1 * k_vb, ac + hb1 * k_seal_aux_bytes, 1, slot,
                                              s_lut, lane, v1);
        }
    }

    *reinterpret_cast<float4*>(dst_k + 4 * lane) = make_float4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<float4*>(dst_k + 128 + 4 * lane) = make_float4(k1[0], k1[1], k1[2], k1[3]);
    *reinterpret_cast<float4*>(dst_v + 4 * lane) = make_float4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<float4*>(dst_v + 128 + 4 * lane) = make_float4(v1[0], v1[1], v1[2], v1[3]);
}

__device__ __forceinline__ int find_slot_for_row(const SlotInput* __restrict__ slots,
                                                 int bucket_slots, int row_idx) {
    for (int b = 0; b < bucket_slots; ++b) {
        const SlotInput s = slots[b];
        if (s.slot_id >= 0 && row_idx >= s.offset_rows &&
            row_idx <= s.offset_rows + s.draft_tokens) {
            return b;
        }
    }
    return -1;
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_decode_paged_kernel(GqaDecodePaged args, int splits, float scale_log2e, float* partials,
                        uint32_t zero_opaque) {
    using S = GqaSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];
    __shared__ int s_meta[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int q_heads = args.shape.q_heads;
    const int kv_heads = args.shape.kv_heads;
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
    const int row_idx = static_cast<int>(blockIdx.z) / q_groups;
    const int q_group = static_cast<int>(blockIdx.z) % q_groups;
    const int q_local = q_group * k_gqa_nw + warp;
    const bool active_q = (q_local < gqa);
    const int hq = g * gqa + q_local;

    if (tid == 0) {
        int b = -1;
        if (!args.read_only_verify && args.max_rows == args.bucket_slots &&
            row_idx < args.bucket_slots) {
            b = row_idx;
        } else {
            b = find_slot_for_row(args.slots_dev, args.bucket_slots, row_idx);
        }
        if (b >= 0) {
            const SlotInput s = args.slots_dev[b];
            s_meta[0] = s.slot_id;
            s_meta[1] = s.seq_tokens;
            s_meta[2] = s.offset_rows;
            s_meta[3] = row_idx - s.offset_rows;
        } else {
            s_meta[0] = -1;
            s_meta[1] = 0;
            s_meta[2] = 0;
            s_meta[3] = 0;
        }
    }
    __syncthreads();

    const int slot_id = s_meta[0];
    if (slot_id < 0) {
        if (splits > 1 && active_q && lane == 0) {
            const std::size_t slot = static_cast<std::size_t>(row_idx * q_heads + hq) * splits + sp;
            gqa_partial_ml_ptr(partials, args.max_rows, q_heads, splits)[slot] =
                make_float2(k_neg_init, 0.0f);
        }
        pdl_launch_dependents();
        return;
    }

    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_gqa_nt);

    auto* const s_k = reinterpret_cast<float*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<float*>(smc + S::k_v_off);
    auto* const s_scores = reinterpret_cast<float*>(smc + S::k_scores_off);
    auto* const s_toks = reinterpret_cast<int32_t*>(smc + S::k_toks_off);

    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int dt = s_meta[3];
    const int ctx_len = pos0 + dt + 1;
    const int boundary = Tag::k_is_seal ? kv::seal_boundary(pos0) : 0;

    const int n_pool_blocks =
        (args.read_only_verify ? pos0 : ctx_len) / args.compress_ratio;
    const bool is_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0 &&
                            n_pool_blocks > args.top_blocks);
    const int tail_start = n_pool_blocks * args.compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = args.top_blocks * args.compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    const int eff_splits =
        (splits == 1 || total_slots <= 16) ? 1 : min(splits, (total_slots + 15) / 16);
    if (splits > 1 && sp >= eff_splits) {
        if (active_q && lane == 0) {
            const std::size_t slot = static_cast<std::size_t>(row_idx * q_heads + hq) * splits + sp;
            gqa_partial_ml_ptr(partials, args.max_rows, q_heads, splits)[slot] =
                make_float2(k_neg_init, 0.0f);
        }
        pdl_launch_dependents();
        return;
    }

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const auto* const q_ptr = static_cast<const uint16_t*>(args.q);
        const int64_t q_off = (static_cast<int64_t>(row_idx) * q_heads + hq) * k_gqa_d;
        load_bf16x4(q_ptr + q_off + 4 * lane, q0);
        load_bf16x4(q_ptr + q_off + 128 + 4 * lane, q1);
        if constexpr (Tag::k_is_seal) {
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
        }
    }

    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(slot_id) * args.max_pages_per_slot;
    const void* const k_sink =
        args.k_sink_base
            ? (static_cast<const char*>(args.k_sink_base) +
               static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
            : nullptr;
    const void* const v_sink =
        args.v_sink_base
            ? (static_cast<const char*>(args.v_sink_base) +
               static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
            : nullptr;
    const void* const k_win =
        args.k_win_base
            ? (static_cast<const char*>(args.k_win_base) +
               static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
            : nullptr;
    const void* const v_win =
        args.v_win_base
            ? (static_cast<const char*>(args.v_win_base) +
               static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
            : nullptr;
    const auto* const seal_stash = static_cast<const uint16_t*>(args.seal_kv_stash);

    const int chunk = (total_slots + eff_splits - 1) / eff_splits;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < total_slots) ? (s_lo + chunk) : total_slots;
    const int32_t* const sel_row =
        is_sparse ? (args.selected_blocks + static_cast<int64_t>(row_idx) * args.top_blocks)
                  : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = k_neg_init;
    float l_sum = 0.0f;

    for (int base = s_lo; base < s_hi; base += k_gqa_tile) {
        const int n_raw = (s_hi - base < k_gqa_tile) ? (s_hi - base) : k_gqa_tile;
        int n_tile = n_raw;
        if (is_sparse) {
            if (tid == 0) {
                int cnt = 0;
                for (int j = 0; j < n_raw; ++j) {
                    const int u = base + j;
                    int tok = -1;
                    if (u < sel_tokens) {
                        const int blk_id = sel_row[u / args.compress_ratio];
                        if (blk_id >= 0 && blk_id < n_pool_blocks) {
                            tok = blk_id * args.compress_ratio + (u % args.compress_ratio);
                        }
                    } else {
                        tok = tail_start + (u - sel_tokens);
                    }
                    if (tok >= 0 && tok < ctx_len) s_toks[cnt++] = tok;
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
                load_gqa_kv_token_paged<Tag>(
                    args.k_cache, args.v_cache, args.aux_cache, args.k_page_stride_bytes,
                    args.v_page_stride_bytes, args.aux_page_stride_bytes, k_sink, v_sink, k_win,
                    v_win, seal_stash, bt, args.max_pages_per_slot, kv_heads, g, s_toks[warp], pos0,
                    row0, boundary, s_lut, lane, s_k + warp * k_gqa_d, s_v + warp * k_gqa_d);
            }
            __syncthreads();
            if (active_q) {
                gqa_attend_tile(q0, q1, s_k, s_v, s_scores + warp * k_gqa_tile, n_tile, scale_log2e,
                                lane, m_max, l_sum, acc0, acc1);
            }
        }
        __syncthreads();
    }

    if (active_q) {
        if (splits == 1) {
            const float inv_l = l_sum > 0.0f ? __fdividef(1.0f, l_sum) : 0.0f;
            const auto* const gate = static_cast<const uint16_t*>(args.gate);
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<int64_t>(row_idx) * args.gate_row_stride +
                       static_cast<int64_t>(hq) * args.gate_head_stride)
                    : nullptr;
            auto* const out_ptr =
                static_cast<uint16_t*>(args.out) +
                (static_cast<int64_t>(row_idx) * q_heads + hq) * k_gqa_d;
            gqa_store_out<Tag::k_is_seal>(acc0, acc1, inv_l, gate_ptr, out_ptr, lane);
        } else {
            const std::size_t slot = static_cast<std::size_t>(row_idx * q_heads + hq) * splits + sp;
            float* const p_row = partials + slot * k_gqa_d;
            *reinterpret_cast<float4*>(p_row + 4 * lane) =
                make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
            *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
                make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
            if (lane == 0) {
                gqa_partial_ml_ptr(partials, args.max_rows, q_heads, splits)[slot] =
                    make_float2(m_max, l_sum);
            }
        }
    }
    pdl_launch_dependents();
}

template <bool IsSeal>
__global__ void __launch_bounds__(256, 4)
gqa_reduce_paged_splits_kernel(const float* __restrict__ partials,
                               const uint16_t* __restrict__ gate, int gate_head_stride,
                               int gate_row_stride, int q_heads, int splits, int max_rows,
                               uint16_t* __restrict__ out, uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);
    const int item = static_cast<int>(blockIdx.x);
    const int row_idx = item / q_heads;
    const int hq = item % q_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* const base = partials + static_cast<std::size_t>(item) * splits * k_gqa_d;
    const float2* const ml_row =
        gqa_partial_ml_ptr(partials, max_rows, q_heads, splits) +
        static_cast<std::size_t>(item) * splits;

    __shared__ float s_m[k_gqa_max_splits];
    __shared__ float s_l[k_gqa_max_splits];
    __shared__ float s_w[k_gqa_max_splits];
    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_o[8 * k_gqa_d];

    float my_m = k_neg_init;
    if (tid < splits) {
        const float2 ml = pdl_load_gpu_relaxed_f32x2(ml_row + tid);
        const float ms = (ml.y > 0.0f) ? ml.x : k_neg_init;
        s_m[tid] = ms;
        s_l[tid] = ml.y;
        my_m = ms;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_m = fmaxf(my_m, __shfl_xor_sync(0xFFFFFFFFu, my_m, off));
    }
    if (lane == 0) s_wm[warp] = my_m;
    __syncthreads();

    float m_max = k_neg_init;
#pragma unroll
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_wm[w]);

    float my_l = 0.0f;
    if (tid < splits) {
        const float ls = s_l[tid];
        const float w = (ls > 0.0f) ? ex2_approx_ftz(s_m[tid] - m_max) : 0.0f;
        s_w[tid] = w;
        my_l = ls * w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_l += __shfl_xor_sync(0xFFFFFFFFu, my_l, off);
    }
    if (lane == 0) s_wl[warp] = my_l;
    __syncthreads();

    float l_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) l_tot += s_wl[w];
    if (l_tot <= 0.0f) {
        pdl_launch_dependents();
        return;
    }
    const float inv_l = __fdividef(1.0f, l_tot);

    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = warp; sp < splits; sp += 8) {
        const float w = s_w[sp];
        if (w <= 0.0f) continue;
        const float4 a0 = pdl_load_gpu_relaxed_f32x4(reinterpret_cast<const float4*>(
            base + static_cast<std::size_t>(sp) * k_gqa_d + 4 * lane));
        const float4 a1 = pdl_load_gpu_relaxed_f32x4(reinterpret_cast<const float4*>(
            base + static_cast<std::size_t>(sp) * k_gqa_d + 128 + 4 * lane));
        o0[0] = fmaf(w, a0.x, o0[0]);
        o0[1] = fmaf(w, a0.y, o0[1]);
        o0[2] = fmaf(w, a0.z, o0[2]);
        o0[3] = fmaf(w, a0.w, o0[3]);
        o1[0] = fmaf(w, a1.x, o1[0]);
        o1[1] = fmaf(w, a1.y, o1[1]);
        o1[2] = fmaf(w, a1.z, o1[2]);
        o1[3] = fmaf(w, a1.w, o1[3]);
    }
    *reinterpret_cast<float4*>(s_o + warp * k_gqa_d + 4 * lane) =
        make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(s_o + warp * k_gqa_d + 128 + 4 * lane) =
        make_float4(o1[0], o1[1], o1[2], o1[3]);
    __syncthreads();

    if (warp == 0) {
        float f0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float f1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float4 v0 = *reinterpret_cast<const float4*>(s_o + w * k_gqa_d + 4 * lane);
            const float4 v1 = *reinterpret_cast<const float4*>(s_o + w * k_gqa_d + 128 + 4 * lane);
            f0[0] += v0.x; f0[1] += v0.y; f0[2] += v0.z; f0[3] += v0.w;
            f1[0] += v1.x; f1[1] += v1.y; f1[2] += v1.z; f1[3] += v1.w;
        }
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<int64_t>(row_idx) * gate_row_stride +
                   static_cast<int64_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr = out + static_cast<int64_t>(item) * k_gqa_d;
        gqa_store_out<IsSeal>(f0, f1, inv_l, gate_ptr, out_ptr, lane);
    }
    pdl_launch_dependents();
}

constexpr int gqa_paged_max_splits(int max_rows) noexcept {
    if (max_rows <= 0) return 1;
    const int s = k_gqa_max_splits / max_rows;
    return s >= 1 ? (s > k_gqa_max_splits ? k_gqa_max_splits : s) : 1;
}

int pick_paged_splits(int max_rows, int kv_heads, int sms) noexcept {
    const int cap = gqa_paged_max_splits(max_rows);
    if (cap <= 1) return 1;
    const int target = (sms > 0 ? sms : 128) * 2;
    const int base = std::max(1, max_rows * kv_heads);
    const int want = std::max(1, target / base);
    return std::min(cap, want);
}

}  // namespace


std::size_t gqa_decode_paged_scratch_bytes(int max_rows, const GqaShape& shape) noexcept {
    if (max_rows <= 0 || shape.q_heads <= 0) return 0;
    const int splits = gqa_paged_max_splits(max_rows);
    if (splits <= 1) return 256;
    const std::size_t items =
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(shape.q_heads) *
        static_cast<std::size_t>(splits);
    const std::size_t acc_bytes = items * k_gqa_d * sizeof(float);
    const std::size_t ml_bytes = items * sizeof(float2);
    return math::align_up(acc_bytes + ml_bytes, std::size_t{256});
}

void gqa_decode_paged(const GqaDecodePaged& args, Stream stream) {
    SEPPIA_CHECK(args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots &&
                     args.max_rows >= 0 && args.max_rows <= k_max_spec_verify_rows,
                 "attn::gqa_decode_paged: invalid dimensions");
    if (args.bucket_slots == 0 || args.max_rows == 0) return;
    SEPPIA_CHECK(args.q && args.out && args.slots_dev && args.block_tables &&
                     args.max_pages_per_slot > 0 && args.k_cache && args.v_cache,
                 "attn::gqa_decode_paged: null pointer");
    SEPPIA_CHECK(args.shape.head_dim == k_gqa_d && args.shape.q_heads > 0 &&
                     args.shape.kv_heads > 0 && (args.shape.q_heads % args.shape.kv_heads) == 0,
                 "attn::gqa_decode_paged: invalid shape");

    GqaDecodePaged a = args;
    a.k_page_stride_bytes =
        resolve_k_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.k_page_stride_bytes);
    a.v_page_stride_bytes =
        resolve_v_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.v_page_stride_bytes);
    a.aux_page_stride_bytes =
        resolve_aux_stride(a.shape.kv_heads, a.shape.head_dim, a.aux_page_stride_bytes);

    const float scale =
        a.scale > 0.0f ? a.scale : (1.0f / std::sqrt(static_cast<float>(a.shape.head_dim)));
    const float scale_log2e = scale * k_log2e;
    const int splits = (a.scratch != nullptr &&
                        a.scratch_bytes >= gqa_decode_paged_scratch_bytes(a.max_rows, a.shape))
                           ? pick_paged_splits(a.max_rows, a.shape.kv_heads, a.sms)
                           : 1;
    const int gqa = a.shape.gqa();
    const int q_groups = math::ceil_div(gqa, k_gqa_nw);
    const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(a.shape.kv_heads),
                    static_cast<unsigned>(a.max_rows * q_groups));
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_device_enabled();
    auto* const partials = splits > 1 ? static_cast<float*>(a.scratch) : nullptr;

    dispatch_gqa_format(a.format, [&](auto tag) {
        using Tag = decltype(tag);
        constexpr std::size_t smem = static_cast<std::size_t>(GqaSmem<Tag::k_is_seal>::k_bytes);
        auto fn = gqa_decode_paged_kernel<Tag>;
        set_dynamic_smem_once(fn, smem);
        CUDA_CHECK(pdl_launch(fn, grid, dim3(k_gqa_nt), smem, cu_stream, use_pdl, a, splits,
                              scale_log2e, partials, 0u));
        if (splits > 1) {
            const dim3 rgrid(static_cast<unsigned>(a.max_rows * a.shape.q_heads));
            CUDA_CHECK(pdl_launch(
                gqa_reduce_paged_splits_kernel<Tag::k_is_seal>, rgrid, dim3(256), 0, cu_stream,
                use_pdl, partials, static_cast<const uint16_t*>(a.gate), a.gate_head_stride,
                a.gate_row_stride, a.shape.q_heads, splits, a.max_rows,
                static_cast<uint16_t*>(a.out), 0u));
        }
    });
}

}  // namespace seppia::kernels::attn
