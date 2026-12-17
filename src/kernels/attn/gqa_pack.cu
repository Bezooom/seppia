#include "kernels/attn/gqa_common.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_pack_nw = 4;
constexpr int k_pack_nt = k_pack_nw * 32;
constexpr int k_seal_batch_layers = 16;

template <class ElemT, bool CopyAux>
__global__ void __launch_bounds__(256)
gqa_compact_kv_kernel(GqaCompactKv args, const TreeCommit* __restrict__ commit_dev) {
    const int n = commit_dev->count;
    if (n <= 1) return;
    const int layer = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (layer >= args.layers || g >= args.shape.kv_heads || d >= k_gqa_d) return;

    const int64_t p0 = args.pos_dev != nullptr ? *args.pos_dev : args.pos0;
    const int kv_heads = args.shape.kv_heads;
    auto* const kc = static_cast<ElemT*>(args.k_cache[layer]);
    auto* const vc = static_cast<ElemT*>(args.v_cache[layer]);
    auto* const ac = CopyAux ? static_cast<uint16_t*>(args.aux_cache[layer]) : nullptr;
    for (int i = 1; i < n; ++i) {
        const int src_tok = static_cast<int>(commit_dev->path[i]);
        if (src_tok == i) continue;
        const int64_t p_src = gqa_map_tok64(args.block_table, args.max_pages, p0 + src_tok);
        const int64_t p_dst = gqa_map_tok64(args.block_table, args.max_pages, p0 + i);
        const std::size_t src_tok_h = static_cast<std::size_t>(p_src) * kv_heads + g;
        const std::size_t dst_tok_h = static_cast<std::size_t>(p_dst) * kv_heads + g;
        const std::size_t src_off = src_tok_h * k_gqa_d + d;
        const std::size_t dst_off = dst_tok_h * k_gqa_d + d;
        kc[dst_off] = kc[src_off];
        vc[dst_off] = vc[src_off];
        if constexpr (CopyAux) {
            if (d < 2 * k_gqa_i8_groups) {
                ac[dst_tok_h * (2 * k_gqa_i8_groups) + d] =
                    ac[src_tok_h * (2 * k_gqa_i8_groups) + d];
            }
        }
    }
}

__global__ void __launch_bounds__(256)
gqa_compact_kv_seal_kernel(GqaCompactKv args, const TreeCommit* __restrict__ commit_dev) {
    const int n = commit_dev->count;
    if (n <= 1) return;
    const int layer = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (layer >= args.layers || g >= args.shape.kv_heads || d >= k_gqa_d) return;

    const int64_t p0 = args.pos_dev != nullptr ? *args.pos_dev : args.pos0;
    auto* const ks = static_cast<uint16_t*>(args.k_sink[layer]);
    auto* const vs = static_cast<uint16_t*>(args.v_sink[layer]);
    auto* const kw = static_cast<uint16_t*>(args.k_win[layer]);
    auto* const vw = static_cast<uint16_t*>(args.v_win[layer]);
    auto elem_ptr = [&](uint16_t* sink, uint16_t* win, int64_t pos) -> uint16_t* {
        if (pos < k_seal_sink) {
            return sink +
                   (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(pos)) *
                       k_gqa_d +
                   d;
        }
        const std::size_t rslot =
            static_cast<std::size_t>((pos - k_seal_sink) & (k_seal_ring - 1));
        return win + (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + d;
    };
    for (int i = 1; i < n; ++i) {
        const int src_tok = static_cast<int>(commit_dev->path[i]);
        if (src_tok == i) continue;
        *elem_ptr(ks, kw, p0 + i) = *elem_ptr(ks, kw, p0 + src_tok);
        *elem_ptr(vs, vw, p0 + i) = *elem_ptr(vs, vw, p0 + src_tok);
    }
}

template <bool k_restore>
__global__ void __launch_bounds__(256)
gqa_seal_win_copy_kernel(GqaSealWinCopy args) {
    int64_t begin = args.begin_pos;
    int64_t end = args.end_pos;
    if (args.pos_dev != nullptr || args.offset_dev != nullptr || args.tokens_dev != nullptr) {
        const int64_t p0 = args.pos_dev != nullptr ? *args.pos_dev : args.begin_pos;
        const int32_t skip = args.offset_dev != nullptr ? *args.offset_dev : 0;
        const int32_t total = args.tokens_dev != nullptr ? *args.tokens_dev : args.total_tokens;
        const int32_t clamped_skip = skip > 0 ? skip : 0;
        const int32_t clamped_total =
            total > k_seal_ring ? k_seal_ring : (total > 0 ? total : 0);
        begin = p0 + clamped_skip;
        end = p0 + clamped_total;
    }
    const int64_t lo = begin > k_seal_sink ? begin : k_seal_sink;
    if (lo >= end) return;
    if (end - lo > k_seal_ring) end = lo + k_seal_ring;

    const int layer = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (layer >= args.layers || g >= args.shape.kv_heads || d >= k_gqa_d) return;

    const std::size_t visit_elems =
        static_cast<std::size_t>(args.shape.kv_heads) * k_seal_ring * k_gqa_d;
    auto* const bak_base =
        static_cast<uint16_t*>(args.backup_base) +
        static_cast<std::size_t>(layer) * 2 * visit_elems;
    uint16_t* const bak_k = bak_base;
    uint16_t* const bak_v = bak_base + visit_elems;
    auto* const win_k = static_cast<uint16_t*>(args.k_win[layer]);
    auto* const win_v = static_cast<uint16_t*>(args.v_win[layer]);
    for (int64_t pos = lo; pos < end; ++pos) {
        const std::size_t rslot =
            static_cast<std::size_t>((pos - k_seal_sink) & (k_seal_ring - 1));
        const std::size_t off = (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + d;
        if constexpr (k_restore) {
            win_k[off] = bak_k[off];
            win_v[off] = bak_v[off];
        } else {
            bak_k[off] = win_k[off];
            bak_v[off] = win_v[off];
        }
    }
}

__device__ __forceinline__ void pairwise_mean_16_strided(const uint16_t* rows_16, int row_stride,
                                                         int lane, float (&mu)[4]) {
    float grp[4][4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        float r0[4], r1[4], r2[4], r3[4];
        load_bf16x4(rows_16 + (4 * g4 + 0) * row_stride + 4 * lane, r0);
        load_bf16x4(rows_16 + (4 * g4 + 1) * row_stride + 4 * lane, r1);
        load_bf16x4(rows_16 + (4 * g4 + 2) * row_stride + 4 * lane, r2);
        load_bf16x4(rows_16 + (4 * g4 + 3) * row_stride + 4 * lane, r3);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            grp[g4][e] = (r0[e] + r1[e]) + (r2[e] + r3[e]);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mu[e] = ((grp[0][e] + grp[1][e]) + (grp[2][e] + grp[3][e])) * 0.0625f;
    }
}

template <int B>
struct GqaPackBlockSmem {
    static constexpr int k_rows_off = 0;
    static constexpr int k_mu_off = k_rows_off + k_seal_blk * 128 * 2;
    static constexpr int k_vit_off = k_mu_off + 128 * 4;
    static constexpr int k_bytes = k_vit_off + k_pack_nw * ViterbiWarpSmem<B>::k_bytes;
};

__global__ void __launch_bounds__(256)
pack_gqa_bf16_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                     int tokens, int kv_heads, int64_t pos0_val,
                     const int64_t* __restrict__ pos_dev, const int32_t* __restrict__ block_table,
                     int max_pages, uint16_t* __restrict__ k_dst, uint16_t* __restrict__ v_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = item / kv_heads;
    const int g = item % kv_heads;
    const int64_t ptok = gqa_map_tok64(block_table, max_pages, p0 + tok);
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d;

    *reinterpret_cast<uint4*>(k_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(k_src + src_off + 8 * lane);
    *reinterpret_cast<uint4*>(v_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(v_src + src_off + 8 * lane);
}

template <int WarpsPerCta>
__global__ void __launch_bounds__(WarpsPerCta * 32)
pack_gqa_fp8_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                    int tokens, int kv_heads, int64_t pos0_val,
                    const int64_t* __restrict__ pos_dev, const int32_t* __restrict__ block_table,
                    int max_pages, uint8_t* __restrict__ k_dst, uint8_t* __restrict__ v_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    if (item >= tokens * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = item / kv_heads;
    const int g = item % kv_heads;
    const int64_t ptok = gqa_map_tok64(block_table, max_pages, p0 + tok);
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d;

    float k0[4], k1[4], v0[4], v1[4];
    load_bf16x4(k_src + src_off + 4 * lane, k0);
    load_bf16x4(k_src + src_off + 128 + 4 * lane, k1);
    load_bf16x4(v_src + src_off + 4 * lane, v0);
    load_bf16x4(v_src + src_off + 128 + 4 * lane, v1);

    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k1[0], k1[1], k1[2], k1[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v1[0], v1[1], v1[2], v1[3]);
}

template <int WarpsPerCta>
__global__ void __launch_bounds__(WarpsPerCta * 32)
pack_gqa_i8_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                   int tokens, int kv_heads, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                   const int32_t* __restrict__ block_table, int max_pages,
                   int8_t* __restrict__ k_dst, int8_t* __restrict__ v_dst,
                   uint16_t* __restrict__ aux_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    if (item >= tokens * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = item / kv_heads;
    const int g = item % kv_heads;
    const int64_t ptok = gqa_map_tok64(block_table, max_pages, p0 + tok);
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
    const std::size_t dst_off = dst_tok_h * k_gqa_d;
    const std::size_t aux_off = dst_tok_h * (2 * k_gqa_i8_groups);
    gqa_i8_pack_warp_token(k_src + src_off, v_src + src_off, lane, k_dst + dst_off, v_dst + dst_off,
                           aux_dst + aux_off);
}

template <int B>
__global__ void __launch_bounds__(k_pack_nt, B == 2 ? 4 : 2)
pack_gqa_seal_blocks_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ k_win,
                            const uint16_t* __restrict__ v_src, const uint16_t* __restrict__ v_win,
                            int kv_heads, int64_t pos0, int64_t b_start, int n_blocks, int kv_base,
                            const int32_t* __restrict__ block_table, int max_pages,
                            char* __restrict__ k_cache, char* __restrict__ v_cache,
                            char* __restrict__ aux_cache) {
    using S = GqaPackBlockSmem<B>;
    constexpr int k_b2_smem_rows = 80;
    constexpr int k_b2_warp_bytes = seal_viterbi_b2_smem_bytes<k_b2_smem_rows>();
    static_assert(B != 2 || k_pack_nw * k_b2_warp_bytes >= k_seal_blk * 128 * 2 + 128 * 4);
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);

    extern __shared__ __align__(16) char smc[];
    const int total_items = n_blocks * kv_heads * k_gqa_halves;
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= total_items) return;
    const int kv = kv_base + static_cast<int>(blockIdx.y);
    const uint16_t* const src = (kv == 0) ? k_src : v_src;
    const uint16_t* const win = (kv == 0) ? k_win : v_win;
    char* const cache = (kv == 0) ? k_cache : v_cache;

    const int h = idx % k_gqa_halves;
    const int tmp = idx / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int64_t bi = b_start + (tmp / kv_heads);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    auto* const s_rows = reinterpret_cast<uint16_t*>(smc + S::k_rows_off);
    auto* const s_mu = reinterpret_cast<float*>(smc + S::k_mu_off);

    auto load_slot = [&](int slot) -> uint2 {
        const int64_t t = bi * k_seal_blk + slot;
        uint2 u;
        if (t < pos0) {
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            u = *reinterpret_cast<const uint2*>(
                win + (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 +
                4 * lane);
        } else {
            float x[4];
            load_bf16x4(src + (static_cast<std::size_t>(t - pos0) * kv_heads + g) * k_gqa_d +
                            h * 128 + 4 * lane,
                        x);
            rotate_seal(x, lane);
            u = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
        }
        *reinterpret_cast<uint2*>(s_rows + slot * 128 + 4 * lane) = u;
        return u;
    };

    uint2 r0{}, r1{}, r2{}, r3{};
    if constexpr (B == 2) {
        // Keep each warp's 4 rows in scalar registers (0 stack frame) so s_rows aliases vit_smem.
        r0 = load_slot(warp + 0);
        r1 = load_slot(warp + 4);
        r2 = load_slot(warp + 8);
        r3 = load_slot(warp + 12);
    } else {
        for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) (void)load_slot(slot);
    }
    __syncthreads();

    const int phys_bi = gqa_map_block(block_table, max_pages, static_cast<int>(bi));
    const std::size_t hb = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves + h;
    if (warp == 0) {
        float mu[4], mu_hat[4];
        pairwise_mean_16_strided(s_rows, 128, lane, mu);
        uint16_t m_bf16 = 0u;
        uint16_t u_pack = 0u;
        quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);
        write_bms_aux(aux_cache + hb * k_seal_aux_bytes, kv, u_pack, m_bf16, lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) s_mu[4 * lane + e] = mu_hat[e];
    }
    __syncthreads();

    float mu_hat[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) mu_hat[e] = s_mu[4 * lane + e];

    char* const blk = cache + hb * k_blk_bytes;
    if constexpr (B == 2) {
        __syncthreads();
        float cb_f[32];
        seal_precompute_cb_f32_b2(cb_f, lane);
        char* const vit_smem = smc + warp * k_b2_warp_bytes;
#pragma unroll 1
        for (int si = 0; si < 4; ++si) {
            const uint2 ru = (si == 0) ? r0 : ((si == 1) ? r1 : ((si == 2) ? r2 : r3));
            const int slot = warp + si * 4;
            const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
            const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
            float x[4] = {fa.x, fa.y, fb.x, fb.y};
            float z[4];
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * 32);
            seal_viterbi_warp_b2<k_b2_smem_rows>(z, cb_f, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk + 512)[slot] = a_bf16;
        }
    } else {
        char* const vit_smem = smc + S::k_vit_off + warp * ViterbiWarpSmem<B>::k_bytes;
        for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) {
            float x[4], z[4];
            load_bf16x4(s_rows + slot * 128 + 4 * lane, x);
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
            seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
        }
    }
}

__global__ void __launch_bounds__(256)
pack_gqa_seal_tail_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                          int tokens, int kv_heads, int64_t pos0_val,
                          const int64_t* __restrict__ pos_dev, uint16_t* __restrict__ k_sink,
                          uint16_t* __restrict__ v_sink, uint16_t* __restrict__ k_win,
                          uint16_t* __restrict__ v_win) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;

    const int64_t pos0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_end = pos0 + tokens;

    const int64_t sink_lo = pos0 < k_seal_sink ? pos0 : k_seal_sink;
    const int64_t sink_hi = n_end < k_seal_sink ? n_end : k_seal_sink;
    const int sink_n = static_cast<int>(sink_hi > sink_lo ? (sink_hi - sink_lo) : 0);

    const int64_t ring_min = n_end - k_seal_ring;
    const int64_t ring_base = ring_min > k_seal_sink ? ring_min : k_seal_sink;
    const int64_t ring_lo = pos0 > ring_base ? pos0 : ring_base;
    const int ring_n = static_cast<int>(n_end > ring_lo ? (n_end - ring_lo) : 0);

    const int total_items = (sink_n + ring_n) * kv_heads * k_gqa_halves;
    if (item >= total_items) return;

    const int h = item % k_gqa_halves;
    const int tmp = item / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int tok_idx = tmp / kv_heads;
    const bool is_sink = (tok_idx < sink_n);
    const int64_t t = is_sink ? (sink_lo + tok_idx) : (ring_lo + (tok_idx - sink_n));

    const std::size_t src_off =
        (static_cast<std::size_t>(t - pos0) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
    float xk[4], xv[4];
    load_bf16x4(k_src + src_off, xk);
    load_bf16x4(v_src + src_off, xv);
    rotate_seal(xk, lane);
    rotate_seal(xv, lane);

    if (is_sink) {
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(t)) * k_gqa_d +
            h * 128 + 4 * lane;
        store_bf16x4(k_sink + dst_off, xk);
        store_bf16x4(v_sink + dst_off, xv);
    } else {
        const std::size_t rslot = static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 + 4 * lane;
        store_bf16x4(k_win + dst_off, xk);
        store_bf16x4(v_win + dst_off, xv);
    }
}

struct GqaSealStepParams {
    const int64_t* pos;
    int m;
    int kv_base;
    int count;
    int kv_heads;
    const int32_t* block_table;
    int max_pages;
    void* cache[2][k_seal_batch_layers];
    void* aux[k_seal_batch_layers];
    const void* win[2][k_seal_batch_layers];
};

template <int B>
__global__ void __launch_bounds__(k_pack_nt, B == 2 ? 2 : 1)
gqa_seal_step_kernel(const GqaSealStepParams p) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];

    const int64_t p0 = *p.pos;
    if (p0 - k_seal_delta + p.m - 1 < k_seal_sink) return;

    const int kv_idx = static_cast<int>(blockIdx.y);
    const int kv = p.kv_base + kv_idx;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * k_pack_nw + warp;
    const int gh_count = p.kv_heads * k_gqa_halves;
    const int total = p.m * p.count * gh_count;
    if (item >= total) return;

    const int gh = item % gh_count;
    const int h = gh % k_gqa_halves;
    const int g = gh / k_gqa_halves;
    const int tmp = item / gh_count;
    const int li = tmp % p.count;
    const int k = tmp / p.count;

    const int64_t t = p0 - k_seal_delta + k;
    if (t < k_seal_sink) return;

    const int64_t bi = t >> 4;
    const int slot = static_cast<int>(t & 15);
    const int rbase = static_cast<int>((bi * k_seal_blk - k_seal_sink) & (k_seal_ring - 1));
    const auto* const win_blk =
        static_cast<const uint16_t*>(p.win[kv_idx][li]) +
        (static_cast<std::size_t>(g) * k_seal_ring + rbase) * k_gqa_d + h * 128;

    const int phys_bi = gqa_map_block(p.block_table, p.max_pages, static_cast<int>(bi));
    const std::size_t hb = (static_cast<std::size_t>(phys_bi) * p.kv_heads + g) * k_gqa_halves + h;
    char* const aux_blk = static_cast<char*>(p.aux[li]) + hb * k_seal_aux_bytes;
    float mu_hat[4];
    if (k < slot) {
        decode_seal_half_aux(aux_blk, kv, lane, mu_hat);
    } else {
        float mu[4];
        pairwise_mean_16_strided(win_blk, k_gqa_d, lane, mu);
        uint16_t m_bf16 = 0u;
        uint16_t u_pack = 0u;
        quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);
        if (slot == 0) write_bms_aux(aux_blk, kv, u_pack, m_bf16, lane);
    }

    float x[4], z[4];
    load_bf16x4(win_blk + slot * k_gqa_d + 4 * lane, x);
    uint16_t a_bf16 = 0u;
    prepare_residual(x, mu_hat, z, a_bf16);

    char* const blk = static_cast<char*>(p.cache[kv_idx][li]) + hb * k_blk_bytes;
    auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
    seal_step_viterbi_encode<B>(z, dst_words, smc, warp, lane);
    if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
}

template <int B>
void launch_pack_gqa_seal_blocks(const uint16_t* k_src, const uint16_t* k_win,
                                 const uint16_t* v_src, const uint16_t* v_win, int kv_heads,
                                 int64_t pos0, int64_t b_start, int n_blocks, int kv_base,
                                 int kv_count, const int32_t* block_table, int max_pages,
                                 char* k_cache, char* v_cache, char* aux_cache,
                                 cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(n_blocks * kv_heads * k_gqa_halves),
                    static_cast<unsigned>(kv_count));
    constexpr std::size_t k_smem =
        (B == 2) ? static_cast<std::size_t>(k_pack_nw * seal_viterbi_b2_smem_bytes<80>())
                 : static_cast<std::size_t>(GqaPackBlockSmem<B>::k_bytes);
    set_dynamic_smem_once(pack_gqa_seal_blocks_kernel<B>, k_smem, true);
    pack_gqa_seal_blocks_kernel<B><<<grid, k_pack_nt, k_smem, stream>>>(
        k_src, k_win, v_src, v_win, kv_heads, pos0, b_start, n_blocks, kv_base, block_table,
        max_pages, k_cache, v_cache, aux_cache);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_pack_gqa_seal(const GqaPackKv& args, cudaStream_t stream) {
    const int kv_heads = args.shape.kv_heads;
    if (args.pos_dev == nullptr) {
        const int64_t n_end = args.pos0 + args.tokens;
        const int64_t earliest = std::max<int64_t>(k_seal_sink, args.pos0 - k_seal_delta);
        const int64_t b_start = earliest / k_seal_blk;
        const int64_t seal_hi =
            std::max<int64_t>(k_seal_sink, n_end - k_seal_delta + k_seal_blk - 1);
        const int64_t b_end = seal_hi / k_seal_blk;
        if (b_end > b_start) {
            SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                             args.aux_cache != nullptr,
                         "gqa_pack_kv: null seal cache");
            const int n_blocks = static_cast<int>(b_end - b_start);
            const auto* const ks = static_cast<const uint16_t*>(args.k);
            const auto* const kw = static_cast<const uint16_t*>(args.k_win);
            const auto* const vs = static_cast<const uint16_t*>(args.v);
            const auto* const vw = static_cast<const uint16_t*>(args.v_win);
            auto* const kc = static_cast<char*>(args.k_cache);
            auto* const vc = static_cast<char*>(args.v_cache);
            auto* const ac = static_cast<char*>(args.aux_cache);
            if constexpr (B_K == B_V) {
                launch_pack_gqa_seal_blocks<B_K>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 0, 2, args.block_table, args.max_pages,
                                                 kc, vc, ac, stream);
            } else {
                launch_pack_gqa_seal_blocks<B_K>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 0, 1, args.block_table, args.max_pages,
                                                 kc, vc, ac, stream);
                launch_pack_gqa_seal_blocks<B_V>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 1, 1, args.block_table, args.max_pages,
                                                 kc, vc, ac, stream);
            }
        }
    }

    const int max_tail_toks =
        args.pos_dev != nullptr ? args.tokens : std::min(args.tokens, k_seal_sink + k_seal_ring);
    if (max_tail_toks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_tail_toks * kv_heads * k_gqa_halves + 7) / 8);
        pack_gqa_seal_tail_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            kv_heads, args.pos0, args.pos_dev, static_cast<uint16_t*>(args.k_sink),
            static_cast<uint16_t*>(args.v_sink), static_cast<uint16_t*>(args.k_win),
            static_cast<uint16_t*>(args.v_win));
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int B>
void launch_gqa_seal_step(const GqaSealStepParams& p, int kv_count, cudaStream_t stream) {
    constexpr std::size_t k_smem =
        static_cast<std::size_t>(k_pack_nw * seal_step_viterbi_warp_bytes<B>());
    set_dynamic_smem_once(gqa_seal_step_kernel<B>, k_smem, true);
    const int total_warps = p.m * p.count * p.kv_heads * k_gqa_halves;
    const dim3 grid(static_cast<unsigned>((total_warps + k_pack_nw - 1) / k_pack_nw),
                    static_cast<unsigned>(kv_count));
    gqa_seal_step_kernel<B><<<grid, k_pack_nt, k_smem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_gqa_seal_step(const GqaSealStep& args, cudaStream_t stream) {
    for (int base = 0; base < args.layers; base += k_seal_batch_layers) {
        const int n = std::min(k_seal_batch_layers, args.layers - base);
        if constexpr (B_K == B_V) {
            GqaSealStepParams p{};
            p.pos = args.pos;
            p.m = args.m;
            p.kv_base = 0;
            p.count = n;
            p.kv_heads = args.shape.kv_heads;
            p.block_table = args.block_table;
            p.max_pages = args.max_pages;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                p.cache[0][i] = args.k_cache[src];
                p.cache[1][i] = args.v_cache[src];
                p.aux[i] = args.aux_cache[src];
                p.win[0][i] = args.k_win[src];
                p.win[1][i] = args.v_win[src];
            }
            launch_gqa_seal_step<B_K>(p, 2, stream);
        } else {
            GqaSealStepParams pk{};
            pk.pos = args.pos;
            pk.m = args.m;
            pk.kv_base = 0;
            pk.count = n;
            pk.kv_heads = args.shape.kv_heads;
            pk.block_table = args.block_table;
            pk.max_pages = args.max_pages;
            GqaSealStepParams pv = pk;
            pv.kv_base = 1;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                pk.cache[0][i] = args.k_cache[src];
                pk.aux[i] = args.aux_cache[src];
                pk.win[0][i] = args.k_win[src];
                pv.cache[0][i] = args.v_cache[src];
                pv.aux[i] = args.aux_cache[src];
                pv.win[0][i] = args.v_win[src];
            }
            launch_gqa_seal_step<B_K>(pk, 1, stream);
            launch_gqa_seal_step<B_V>(pv, 1, stream);
        }
    }
}

template <bool k_restore>
void launch_gqa_seal_win_copy(const GqaSealWinCopy& args, Stream stream) {
    if (args.layers <= 0) return;
    const bool has_dev_args =
        args.pos_dev != nullptr || args.offset_dev != nullptr || args.tokens_dev != nullptr;
    if (!has_dev_args) {
        if (args.begin_pos >= args.end_pos) return;
        SEPPIA_CHECK(args.end_pos - args.begin_pos <= kv::k_seal_ring_tokens,
                     "gqa_seal_win_copy: span exceeds k_seal_ring_tokens");
    } else if (args.tokens_dev == nullptr) {
        SEPPIA_CHECK(args.total_tokens >= 0 && args.total_tokens <= kv::k_seal_ring_tokens,
                     "gqa_seal_win_copy: total_tokens out of range");
    }
    validate_gqa_shape(args.shape, k_restore ? "gqa_restore_seal_win: invalid shape"
                                             : "gqa_backup_seal_win: invalid shape");
    SEPPIA_CHECK(args.layers <= kv::k_max_full_visits && args.backup_base != nullptr,
                 "gqa_seal_win_copy: invalid args");
    for (int l = 0; l < args.layers; ++l) {
        SEPPIA_CHECK(args.k_win[l] != nullptr && args.v_win[l] != nullptr,
                     "gqa_seal_win_copy: null win pointer");
    }
    const dim3 grid(static_cast<unsigned>(args.layers), static_cast<unsigned>(args.shape.kv_heads));
    auto s = static_cast<cudaStream_t>(stream);
    gqa_seal_win_copy_kernel<k_restore><<<grid, 256, 0, s>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void gqa_pack_kv(const GqaPackKv& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_pack_kv: invalid shape");
    SEPPIA_CHECK(args.k != nullptr && args.v != nullptr, "gqa_pack_kv: null k/v");
    auto s = static_cast<cudaStream_t>(stream);

    if (args.format == kv::Format::bf16) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_pack_kv: null bf16 cache");
        const unsigned grid =
            static_cast<unsigned>((args.tokens * args.shape.kv_heads + 7) / 8);
        pack_gqa_bf16_kernel<<<grid, 256, 0, s>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            args.shape.kv_heads, args.pos0, args.pos_dev, args.block_table, args.max_pages,
            static_cast<uint16_t*>(args.k_cache), static_cast<uint16_t*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (args.format == kv::Format::fp8) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_pack_kv: null fp8 cache");
        const int items = args.tokens * args.shape.kv_heads;
        if (items <= 64) {
            pack_gqa_fp8_kernel<1><<<static_cast<unsigned>(items), 32, 0, s>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.pos_dev, args.block_table,
                args.max_pages, static_cast<uint8_t*>(args.k_cache),
                static_cast<uint8_t*>(args.v_cache));
        } else {
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            pack_gqa_fp8_kernel<8><<<grid, 256, 0, s>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.pos_dev, args.block_table,
                args.max_pages, static_cast<uint8_t*>(args.k_cache),
                static_cast<uint8_t*>(args.v_cache));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (args.format == kv::Format::int8) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                         args.aux_cache != nullptr,
                     "gqa_pack_kv: null int8 cache");
        const int items = args.tokens * args.shape.kv_heads;
        if (items <= 64) {
            pack_gqa_i8_kernel<1><<<static_cast<unsigned>(items), 32, 0, s>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.pos_dev, args.block_table,
                args.max_pages, static_cast<int8_t*>(args.k_cache),
                static_cast<int8_t*>(args.v_cache), static_cast<uint16_t*>(args.aux_cache));
        } else {
            const unsigned grid = static_cast<unsigned>((items + 7) / 8);
            pack_gqa_i8_kernel<8><<<grid, 256, 0, s>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.pos_dev, args.block_table,
                args.max_pages, static_cast<int8_t*>(args.k_cache),
                static_cast<int8_t*>(args.v_cache), static_cast<uint16_t*>(args.aux_cache));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(kv::is_sealed(args.format), "gqa_pack_kv: unsupported format");
    SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                     args.v_win != nullptr,
                 "gqa_pack_kv: null seal sink/win");
    dispatch_seal_format(args.format, [&](auto tag) {
        run_pack_gqa_seal<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

void gqa_seal_step(const GqaSealStep& args, Stream stream) {
    if (args.m <= 0 || args.layers <= 0) return;
    validate_gqa_shape(args.shape, "gqa_seal_step: invalid shape");
    SEPPIA_CHECK(args.pos != nullptr && args.m <= k_gqa_max_seal_step_m &&
                     args.layers <= kv::k_max_full_visits,
                 "gqa_seal_step: invalid args");
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        run_gqa_seal_step<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

void gqa_compact_kv(const GqaCompactKv& args, const TreeCommit* commit_dev, Stream stream) {
    if (args.layers <= 0 || commit_dev == nullptr) return;
    validate_gqa_shape(args.shape, "gqa_compact_kv: invalid shape");
    SEPPIA_CHECK(args.layers <= kv::k_max_full_visits, "gqa_compact_kv: too many layers");
    const dim3 grid(static_cast<unsigned>(args.layers), static_cast<unsigned>(args.shape.kv_heads));
    auto s = static_cast<cudaStream_t>(stream);
    switch (args.format) {
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            for (int l = 0; l < args.layers; ++l) {
                SEPPIA_CHECK(args.k_sink[l] && args.v_sink[l] && args.k_win[l] && args.v_win[l],
                             "gqa_compact_kv: null seal sink/win");
            }
            gqa_compact_kv_seal_kernel<<<grid, 256, 0, s>>>(args, commit_dev);
            break;
        case kv::Format::fp8:
            gqa_compact_kv_kernel<uint8_t, false><<<grid, 256, 0, s>>>(args, commit_dev);
            break;
        case kv::Format::int8:
            for (int l = 0; l < args.layers; ++l) {
                SEPPIA_CHECK(args.aux_cache[l] != nullptr, "gqa_compact_kv: null int8 aux");
            }
            gqa_compact_kv_kernel<uint8_t, true><<<grid, 256, 0, s>>>(args, commit_dev);
            break;
        case kv::Format::bf16:
            gqa_compact_kv_kernel<uint16_t, false><<<grid, 256, 0, s>>>(args, commit_dev);
            break;
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            SEPPIA_CHECK(false, "gqa_compact_kv: unsupported format");
    }
    CUDA_CHECK(cudaGetLastError());
}

void gqa_backup_seal_win(const GqaSealWinCopy& args, Stream stream) {
    launch_gqa_seal_win_copy<false>(args, stream);
}

void gqa_restore_seal_win(const GqaSealWinCopy& args, Stream stream) {
    launch_gqa_seal_win_copy<true>(args, stream);
}

}  // namespace seppia::kernels::attn
