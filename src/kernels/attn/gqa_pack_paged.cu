#include "kernels/attn/gqa_common.cuh"
#include "kernels/attn/gqa_decode_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_paged_pack_nw = 4;
constexpr int k_paged_pack_nt = k_paged_pack_nw * 32;

__global__ void __launch_bounds__(64)
patch_block_tables_kernel(int32_t* __restrict__ block_tables, int max_pages_per_slot,
                          const SlotInput* __restrict__ slots, int bucket_slots,
                          uint32_t zero_opaque) {
    const int b = static_cast<int>(threadIdx.x);
    pdl_wait_fenced(zero_opaque);
    if (b < bucket_slots) {
        const SlotInput s = slots[b];
        if (s.slot_id >= 0 && s.new_page_id >= 0 && s.new_logical_page >= 0 &&
            s.new_logical_page < max_pages_per_slot) {
            block_tables[static_cast<int64_t>(s.slot_id) * max_pages_per_slot +
                         s.new_logical_page] = s.new_page_id;
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ void pairwise_mean_16_paged(const uint16_t* rows_16, int lane,
                                                       float (&mu)[4]) {
    float grp[4][4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        float r0[4], r1[4], r2[4], r3[4];
        load_bf16x4(rows_16 + (4 * g4 + 0) * 128 + 4 * lane, r0);
        load_bf16x4(rows_16 + (4 * g4 + 1) * 128 + 4 * lane, r1);
        load_bf16x4(rows_16 + (4 * g4 + 2) * 128 + 4 * lane, r2);
        load_bf16x4(rows_16 + (4 * g4 + 3) * 128 + 4 * lane, r3);
#pragma unroll
        for (int e = 0; e < 4; ++e) grp[g4][e] = (r0[e] + r1[e]) + (r2[e] + r3[e]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mu[e] = ((grp[0][e] + grp[1][e]) + (grp[2][e] + grp[3][e])) * 0.0625f;
    }
}

template <int B>
struct GqaPagedSealSmem {
    static constexpr int k_b2_smem_rows = 80;
    static constexpr int k_b2_warp_bytes = seal_viterbi_b2_smem_bytes<k_b2_smem_rows>();
    static constexpr int k_rows_off = 0;
    static constexpr int k_mu_off = k_rows_off + k_seal_blk * 128 * 2;
    static constexpr int k_vit_off = k_mu_off + 128 * 4;
    static constexpr int k_warp_bytes =
        B == 2 ? k_b2_warp_bytes : ViterbiWarpSmem<B>::k_bytes;
    static constexpr int k_bytes = k_vit_off + k_paged_pack_nw * k_warp_bytes;
};

template <int B>
__device__ __forceinline__ void encode_seal_half_block(
    char* smc, char* __restrict__ blk_dst, char* __restrict__ aux_dst, int kv, int warp,
    int lane) {
    using S = GqaPagedSealSmem<B>;
    constexpr int k_b2_smem_rows = S::k_b2_smem_rows;

    auto* const s_rows = reinterpret_cast<uint16_t*>(smc + S::k_rows_off);
    // volatile + non-restrict smc prevents nvcc from hoisting warps 1..3 s_mu loads above __syncthreads().
    auto* const s_mu = reinterpret_cast<volatile float*>(smc + S::k_mu_off);

    if (warp == 0) {
        float mu[4], mu_hat[4];
        pairwise_mean_16_paged(s_rows, lane, mu);
        uint16_t m_bf16 = 0u;
        uint16_t u_pack = 0u;
        quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);
        write_bms_aux(aux_dst, kv, u_pack, m_bf16, lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) s_mu[4 * lane + e] = mu_hat[e];
    }
    __syncthreads();

    float mu_hat[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) mu_hat[e] = s_mu[4 * lane + e];

    char* const vit_smem = smc + S::k_vit_off + warp * S::k_warp_bytes;
    if constexpr (B == 2) {
        float cb_f[32];
        seal_precompute_cb_f32_b2(cb_f, lane);
#pragma unroll 1
        for (int si = 0; si < 4; ++si) {
            const int slot = warp + si * 4;
            float x[4], z[4];
            load_bf16x4(s_rows + slot * 128 + 4 * lane, x);
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk_dst + slot * B * 16);
            seal_viterbi_warp_b2<k_b2_smem_rows>(z, cb_f, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk_dst + B * 256)[slot] = a_bf16;
        }
    } else {
        for (int slot = warp; slot < k_seal_blk; slot += k_paged_pack_nw) {
            float x[4], z[4];
            load_bf16x4(s_rows + slot * 128 + 4 * lane, x);
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk_dst + slot * B * 16);
            seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk_dst + B * 256)[slot] = a_bf16;
        }
    }
}

template <GqaKvKind Kind>
__global__ void __launch_bounds__(256)
pack_gqa_paged_unsealed_kernel(const uint16_t* __restrict__ k_src,
                               const uint16_t* __restrict__ v_src, int tokens, int kv_heads,
                               int64_t pos0, const int32_t* __restrict__ block_table,
                               int max_pages, char* __restrict__ k_cache,
                               char* __restrict__ v_cache, char* __restrict__ aux_cache,
                               int64_t k_page_stride, int64_t v_page_stride,
                               int64_t aux_page_stride) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * kv_heads) return;

    const int tok = item / kv_heads;
    const int g = item % kv_heads;
    const int64_t t = pos0 + tok;
    const int logical_page = static_cast<int>(t >> 4);
    if (logical_page < 0 || logical_page >= max_pages) return;
    const int phys_page = block_table[logical_page];
    if (phys_page < 0) return;
    const int sub = static_cast<int>(t & 15);

    const int64_t src_off = (static_cast<int64_t>(tok) * kv_heads + g) * k_gqa_d;
    const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
    const int64_t sub_off = sub_tok_h * k_gqa_d;
    if constexpr (Kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)aux_page_stride;
        auto* const kd =
            reinterpret_cast<uint16_t*>(k_cache + static_cast<int64_t>(phys_page) * k_page_stride) +
            sub_off;
        auto* const vd =
            reinterpret_cast<uint16_t*>(v_cache + static_cast<int64_t>(phys_page) * v_page_stride) +
            sub_off;
        *reinterpret_cast<uint4*>(kd + 8 * lane) =
            *reinterpret_cast<const uint4*>(k_src + src_off + 8 * lane);
        *reinterpret_cast<uint4*>(vd + 8 * lane) =
            *reinterpret_cast<const uint4*>(v_src + src_off + 8 * lane);
    } else if constexpr (Kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)aux_page_stride;
        auto* const kd =
            reinterpret_cast<uint8_t*>(k_cache + static_cast<int64_t>(phys_page) * k_page_stride) +
            sub_off;
        auto* const vd =
            reinterpret_cast<uint8_t*>(v_cache + static_cast<int64_t>(phys_page) * v_page_stride) +
            sub_off;
        float k0[4], k1[4], v0[4], v1[4];
        load_bf16x4(k_src + src_off + 4 * lane, k0);
        load_bf16x4(k_src + src_off + 128 + 4 * lane, k1);
        load_bf16x4(v_src + src_off + 4 * lane, v0);
        load_bf16x4(v_src + src_off + 128 + 4 * lane, v1);
        *reinterpret_cast<uint32_t*>(kd + 4 * lane) =
            fp8x::f32x4_to_e4m3x4(k0[0], k0[1], k0[2], k0[3]);
        *reinterpret_cast<uint32_t*>(kd + 128 + 4 * lane) =
            fp8x::f32x4_to_e4m3x4(k1[0], k1[1], k1[2], k1[3]);
        *reinterpret_cast<uint32_t*>(vd + 4 * lane) =
            fp8x::f32x4_to_e4m3x4(v0[0], v0[1], v0[2], v0[3]);
        *reinterpret_cast<uint32_t*>(vd + 128 + 4 * lane) =
            fp8x::f32x4_to_e4m3x4(v1[0], v1[1], v1[2], v1[3]);
    } else {
        auto* const kd =
            reinterpret_cast<int8_t*>(k_cache + static_cast<int64_t>(phys_page) * k_page_stride) +
            sub_off;
        auto* const vd =
            reinterpret_cast<int8_t*>(v_cache + static_cast<int64_t>(phys_page) * v_page_stride) +
            sub_off;
        auto* const ad = reinterpret_cast<uint16_t*>(
                             aux_cache + static_cast<int64_t>(phys_page) * aux_page_stride) +
                         sub_tok_h * (2 * k_gqa_i8_groups);
        gqa_i8_pack_warp_token(k_src + src_off, v_src + src_off, lane, kd, vd, ad);
    }
}

__global__ void __launch_bounds__(256)
pack_gqa_paged_seal_tail_kernel(const uint16_t* __restrict__ k_src,
                                const uint16_t* __restrict__ v_src, int tokens, int kv_heads,
                                int64_t pos0, uint16_t* __restrict__ k_sink,
                                uint16_t* __restrict__ v_sink, uint16_t* __restrict__ k_win,
                                uint16_t* __restrict__ v_win) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    const int total_items = tokens * kv_heads * k_gqa_halves;
    if (item >= total_items) return;

    const int h = item % k_gqa_halves;
    const int tmp = item / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int tok = tmp / kv_heads;
    const int64_t t = pos0 + tok;

    const int64_t src_off =
        (static_cast<int64_t>(tok) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
    float xk[4], xv[4];
    load_bf16x4(k_src + src_off, xk);
    load_bf16x4(v_src + src_off, xv);
    rotate_seal(xk, lane);
    rotate_seal(xv, lane);

    if (t < k_seal_sink) {
        const int64_t dst_off =
            (static_cast<int64_t>(g) * k_seal_sink + t) * k_gqa_d + h * 128 + 4 * lane;
        store_bf16x4(k_sink + dst_off, xk);
        store_bf16x4(v_sink + dst_off, xv);
    } else {
        const int64_t n_end = pos0 + tokens;
        const int64_t ring_min = n_end - k_seal_ring;
        if (t >= ring_min) {
            const int64_t rslot = (t - k_seal_sink) & (k_seal_ring - 1);
            const int64_t dst_off =
                (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 + 4 * lane;
            store_bf16x4(k_win + dst_off, xk);
            store_bf16x4(v_win + dst_off, xv);
        }
    }
}

template <int B>
__global__ void __launch_bounds__(k_paged_pack_nt, B == 2 ? 4 : 2)
pack_gqa_paged_seal_blocks_kernel(const uint16_t* __restrict__ k_src,
                                  const uint16_t* __restrict__ k_win,
                                  const uint16_t* __restrict__ v_src,
                                  const uint16_t* __restrict__ v_win, int kv_heads, int64_t pos0,
                                  int64_t b_start, int n_blocks, int kv_base,
                                  const int32_t* __restrict__ block_table, int max_pages,
                                  char* __restrict__ k_cache, char* __restrict__ v_cache,
                                  char* __restrict__ aux_cache, int64_t k_page_stride,
                                  int64_t v_page_stride, int64_t aux_page_stride) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= n_blocks * kv_heads * k_gqa_halves) return;
    const int kv = kv_base + static_cast<int>(blockIdx.y);
    const uint16_t* const src = (kv == 0) ? k_src : v_src;
    const uint16_t* const win = (kv == 0) ? k_win : v_win;
    char* const cache = (kv == 0) ? k_cache : v_cache;
    const int64_t page_stride = (kv == 0) ? k_page_stride : v_page_stride;

    const int h = idx % k_gqa_halves;
    const int tmp = idx / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int64_t bi = b_start + (tmp / kv_heads);
    if (bi < 0 || bi >= max_pages) return;
    const int phys_page = block_table[bi];
    if (phys_page < 0) return;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    auto* const s_rows = reinterpret_cast<uint16_t*>(smc);

    auto load_slot = [&](int slot) {
        const int64_t t = bi * k_seal_blk + slot;
        uint2 u;
        if (t < pos0) {
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            u = *reinterpret_cast<const uint2*>(
                win + (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 +
                4 * lane);
        } else {
            float x[4];
            load_bf16x4(src + (static_cast<int64_t>(t - pos0) * kv_heads + g) * k_gqa_d +
                            h * 128 + 4 * lane,
                        x);
            rotate_seal(x, lane);
            u = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
        }
        *reinterpret_cast<uint2*>(s_rows + slot * 128 + 4 * lane) = u;
    };

    for (int slot = warp; slot < k_seal_blk; slot += k_paged_pack_nw) load_slot(slot);
    __syncthreads();

    const int64_t hb = static_cast<int64_t>(g) * k_gqa_halves + h;
    char* const blk_dst = cache + static_cast<int64_t>(phys_page) * page_stride + hb * k_blk_bytes;
    char* const aux_dst =
        aux_cache + static_cast<int64_t>(phys_page) * aux_page_stride + hb * k_seal_aux_bytes;
    encode_seal_half_block<B>(smc, blk_dst, aux_dst, kv, warp, lane);
}

template <GqaKvKind Kind>
__global__ void __launch_bounds__(128)
gqa_pack_kv_slots_kernel(GqaPackKvSlots args, uint32_t zero_opaque) {
    const int b = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = args.slots_dev[b];
    if (s.slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    const int kv_heads = args.shape.kv_heads;
    const int n_tok = 1 + s.draft_tokens;
    const int row0 = s.offset_rows;
    const int64_t pos0 = s.seq_tokens;
    const auto* const k_src = static_cast<const uint16_t*>(args.k);
    const auto* const v_src = static_cast<const uint16_t*>(args.v);

    if constexpr (Kind == GqaKvKind::seal) {
        const int total_items = n_tok * kv_heads * k_gqa_halves;
        auto* const stash = static_cast<uint16_t*>(args.seal_kv_stash);
        auto* const k_sink =
            args.k_sink_base
                ? reinterpret_cast<uint16_t*>(static_cast<char*>(args.k_sink_base) +
                                              static_cast<int64_t>(s.slot_id) *
                                                  args.sink_slot_stride_bytes)
                : nullptr;
        auto* const v_sink =
            args.v_sink_base
                ? reinterpret_cast<uint16_t*>(static_cast<char*>(args.v_sink_base) +
                                              static_cast<int64_t>(s.slot_id) *
                                                  args.sink_slot_stride_bytes)
                : nullptr;
        auto* const k_win =
            args.k_win_base
                ? reinterpret_cast<uint16_t*>(static_cast<char*>(args.k_win_base) +
                                              static_cast<int64_t>(s.slot_id) *
                                                  args.win_slot_stride_bytes)
                : nullptr;
        auto* const v_win =
            args.v_win_base
                ? reinterpret_cast<uint16_t*>(static_cast<char*>(args.v_win_base) +
                                              static_cast<int64_t>(s.slot_id) *
                                                  args.win_slot_stride_bytes)
                : nullptr;

        for (int item = warp; item < total_items; item += 4) {
            const int h = item % k_gqa_halves;
            const int tmp = item / k_gqa_halves;
            const int g = tmp % kv_heads;
            const int dt = tmp / kv_heads;
            const int64_t row = static_cast<int64_t>(row0 + dt);
            const int64_t src_off = (row * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
            float xk[4], xv[4];
            load_bf16x4(k_src + src_off, xk);
            load_bf16x4(v_src + src_off, xv);
            rotate_seal(xk, lane);
            rotate_seal(xv, lane);
            if (stash != nullptr) {
                const int64_t k_off = ((row * 2 + 0) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
                const int64_t v_off = ((row * 2 + 1) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
                store_bf16x4(stash + k_off, xk);
                store_bf16x4(stash + v_off, xv);
            } else {
                const int64_t t = pos0 + dt;
                if (t < k_seal_sink) {
                    const int64_t dst_off =
                        (static_cast<int64_t>(g) * k_seal_sink + t) * k_gqa_d + h * 128 + 4 * lane;
                    store_bf16x4(k_sink + dst_off, xk);
                    store_bf16x4(v_sink + dst_off, xv);
                } else {
                    const int64_t rslot = (t - k_seal_sink) & (k_seal_ring - 1);
                    const int64_t dst_off =
                        (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 +
                        4 * lane;
                    store_bf16x4(k_win + dst_off, xk);
                    store_bf16x4(v_win + dst_off, xv);
                }
            }
        }
    } else {
        const int32_t* const bt =
            args.block_tables + static_cast<int64_t>(s.slot_id) * args.max_pages_per_slot;
        auto* const k_cache = static_cast<char*>(args.k_cache);
        auto* const v_cache = static_cast<char*>(args.v_cache);
        const int total_items = n_tok * kv_heads;
        for (int item = warp; item < total_items; item += 4) {
            const int dt = item / kv_heads;
            const int g = item % kv_heads;
            const int64_t t = pos0 + dt;
            const int lp = static_cast<int>(t >> 4);
            if (lp < 0 || lp >= args.max_pages_per_slot) continue;
            const int phys_page = bt[lp];
            if (phys_page < 0) continue;
            const int sub = static_cast<int>(t & 15);
            const int64_t row = static_cast<int64_t>(row0 + dt);
            const int64_t src_off = (row * kv_heads + g) * k_gqa_d;
            const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
            const int64_t sub_off = sub_tok_h * k_gqa_d;
            if constexpr (Kind == GqaKvKind::bf16) {
                auto* const kd = reinterpret_cast<uint16_t*>(
                                     k_cache + static_cast<int64_t>(phys_page) *
                                                   args.k_page_stride_bytes) +
                                 sub_off;
                auto* const vd = reinterpret_cast<uint16_t*>(
                                     v_cache + static_cast<int64_t>(phys_page) *
                                                   args.v_page_stride_bytes) +
                                 sub_off;
                *reinterpret_cast<uint4*>(kd + 8 * lane) =
                    *reinterpret_cast<const uint4*>(k_src + src_off + 8 * lane);
                *reinterpret_cast<uint4*>(vd + 8 * lane) =
                    *reinterpret_cast<const uint4*>(v_src + src_off + 8 * lane);
            } else if constexpr (Kind == GqaKvKind::fp8) {
                auto* const kd = reinterpret_cast<uint8_t*>(
                                     k_cache + static_cast<int64_t>(phys_page) *
                                                   args.k_page_stride_bytes) +
                                 sub_off;
                auto* const vd = reinterpret_cast<uint8_t*>(
                                     v_cache + static_cast<int64_t>(phys_page) *
                                                   args.v_page_stride_bytes) +
                                 sub_off;
                float k0[4], k1[4], v0[4], v1[4];
                load_bf16x4(k_src + src_off + 4 * lane, k0);
                load_bf16x4(k_src + src_off + 128 + 4 * lane, k1);
                load_bf16x4(v_src + src_off + 4 * lane, v0);
                load_bf16x4(v_src + src_off + 128 + 4 * lane, v1);
                *reinterpret_cast<uint32_t*>(kd + 4 * lane) =
                    fp8x::f32x4_to_e4m3x4(k0[0], k0[1], k0[2], k0[3]);
                *reinterpret_cast<uint32_t*>(kd + 128 + 4 * lane) =
                    fp8x::f32x4_to_e4m3x4(k1[0], k1[1], k1[2], k1[3]);
                *reinterpret_cast<uint32_t*>(vd + 4 * lane) =
                    fp8x::f32x4_to_e4m3x4(v0[0], v0[1], v0[2], v0[3]);
                *reinterpret_cast<uint32_t*>(vd + 128 + 4 * lane) =
                    fp8x::f32x4_to_e4m3x4(v1[0], v1[1], v1[2], v1[3]);
            } else {
                auto* const kd = reinterpret_cast<int8_t*>(
                                     k_cache + static_cast<int64_t>(phys_page) *
                                                   args.k_page_stride_bytes) +
                                 sub_off;
                auto* const vd = reinterpret_cast<int8_t*>(
                                     v_cache + static_cast<int64_t>(phys_page) *
                                                   args.v_page_stride_bytes) +
                                 sub_off;
                auto* const ad = reinterpret_cast<uint16_t*>(
                                     static_cast<char*>(args.aux_cache) +
                                     static_cast<int64_t>(phys_page) *
                                         args.aux_page_stride_bytes) +
                                 sub_tok_h * (2 * k_gqa_i8_groups);
                gqa_i8_pack_warp_token(k_src + src_off, v_src + src_off, lane, kd, vd, ad);
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(256)
gqa_seal_commit_slots_kernel(GqaSealCommitSlots args, uint32_t zero_opaque) {
    const int layer = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = args.slots_dev[b];
    const int acc = (s.slot_id >= 0) ? args.slot_accepted_dev[b] : 0;
    if (s.slot_id < 0 || acc <= 0 || acc > 1 + s.draft_tokens || d >= k_gqa_d) {
        pdl_launch_dependents();
        return;
    }

    const int kv_heads = args.shape.kv_heads;
    const auto* const stash = static_cast<const uint16_t*>(args.seal_kv_stash[layer]);
    auto* const k_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.k_sink_base[layer]) +
        static_cast<int64_t>(s.slot_id) * args.sink_slot_stride_bytes);
    auto* const v_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.v_sink_base[layer]) +
        static_cast<int64_t>(s.slot_id) * args.sink_slot_stride_bytes);
    auto* const k_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.k_win_base[layer]) +
        static_cast<int64_t>(s.slot_id) * args.win_slot_stride_bytes);
    auto* const v_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.v_win_base[layer]) +
        static_cast<int64_t>(s.slot_id) * args.win_slot_stride_bytes);

    for (int dt = 0; dt < acc; ++dt) {
        const int src_dt = (args.slot_commits_dev != nullptr && dt < k_max_tree_nodes)
                               ? static_cast<int>(args.slot_commits_dev[b].path[dt])
                               : dt;
        const int64_t row = static_cast<int64_t>(s.offset_rows + src_dt);
        const int64_t t = static_cast<int64_t>(s.seq_tokens) + dt;
        const uint16_t kv_k = stash[((row * 2 + 0) * kv_heads + g) * k_gqa_d + d];
        const uint16_t kv_v = stash[((row * 2 + 1) * kv_heads + g) * k_gqa_d + d];
        if (t < k_seal_sink) {
            const int64_t dst_off = (static_cast<int64_t>(g) * k_seal_sink + t) * k_gqa_d + d;
            k_sink[dst_off] = kv_k;
            v_sink[dst_off] = kv_v;
        } else {
            const int64_t rslot = (t - k_seal_sink) & (k_seal_ring - 1);
            const int64_t dst_off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_gqa_d + d;
            k_win[dst_off] = kv_k;
            v_win[dst_off] = kv_v;
        }
    }
    pdl_launch_dependents();
}

template <typename ElemT, bool CopyAux>
__global__ void __launch_bounds__(256)
gqa_compact_kv_slots_kernel(GqaCompactKvSlots args, uint32_t zero_opaque) {
    const int layer = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = args.slots_dev[b];
    if (s.slot_id < 0 || d >= k_gqa_d) {
        pdl_launch_dependents();
        return;
    }
    const SlotTreeCommit commit = args.slot_commits_dev[b];
    const int n = min(static_cast<int>(commit.count), min(1 + s.draft_tokens, k_max_tree_nodes));
    if (n <= 1) {
        pdl_launch_dependents();
        return;
    }

    const int kv_heads = args.shape.kv_heads;
    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(s.slot_id) * args.max_pages_per_slot;
    auto* const k_cache = static_cast<char*>(args.k_cache[layer]);
    auto* const v_cache = static_cast<char*>(args.v_cache[layer]);
    auto* const aux_cache = CopyAux ? static_cast<char*>(args.aux_cache[layer]) : nullptr;
    const int64_t pos0 = static_cast<int64_t>(s.seq_tokens);

    for (int i = 1; i < n; ++i) {
        const int src_idx = static_cast<int>(commit.path[i]);
        if (src_idx == i || src_idx < 0) continue;
        const int64_t src_t = pos0 + src_idx;
        const int64_t dst_t = pos0 + i;
        const int src_lp = static_cast<int>(src_t >> 4);
        const int dst_lp = static_cast<int>(dst_t >> 4);
        if (src_lp < 0 || src_lp >= args.max_pages_per_slot || dst_lp < 0 ||
            dst_lp >= args.max_pages_per_slot) {
            continue;
        }
        const int src_pp = bt[src_lp];
        const int dst_pp = bt[dst_lp];
        if (src_pp < 0 || dst_pp < 0) continue;
        const int64_t src_sub_tok_h = static_cast<int64_t>(src_t & 15) * kv_heads + g;
        const int64_t dst_sub_tok_h = static_cast<int64_t>(dst_t & 15) * kv_heads + g;
        const int64_t src_sub_off = src_sub_tok_h * k_gqa_d + d;
        const int64_t dst_sub_off = dst_sub_tok_h * k_gqa_d + d;
        auto* const ks = reinterpret_cast<const ElemT*>(
            k_cache + static_cast<int64_t>(src_pp) * args.k_page_stride_bytes);
        auto* const kd = reinterpret_cast<ElemT*>(
            k_cache + static_cast<int64_t>(dst_pp) * args.k_page_stride_bytes);
        auto* const vs = reinterpret_cast<const ElemT*>(
            v_cache + static_cast<int64_t>(src_pp) * args.v_page_stride_bytes);
        auto* const vd = reinterpret_cast<ElemT*>(
            v_cache + static_cast<int64_t>(dst_pp) * args.v_page_stride_bytes);
        kd[dst_sub_off] = ks[src_sub_off];
        vd[dst_sub_off] = vs[src_sub_off];
        if constexpr (CopyAux) {
            if (d < 2 * k_gqa_i8_groups) {
                auto* const as = reinterpret_cast<const uint16_t*>(
                    aux_cache + static_cast<int64_t>(src_pp) * args.aux_page_stride_bytes);
                auto* const ad = reinterpret_cast<uint16_t*>(
                    aux_cache + static_cast<int64_t>(dst_pp) * args.aux_page_stride_bytes);
                ad[dst_sub_tok_h * (2 * k_gqa_i8_groups) + d] =
                    as[src_sub_tok_h * (2 * k_gqa_i8_groups) + d];
            }
        }
    }
    pdl_launch_dependents();
}

template <int B>
__global__ void __launch_bounds__(k_paged_pack_nt, B == 2 ? 4 : 2)
gqa_seal_step_slots_kernel(GqaSealStepSlots args, int kv_base, uint32_t zero_opaque) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];

    const int kv = kv_base + static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int item = static_cast<int>(blockIdx.x);
    const int kv_heads = args.shape.kv_heads;
    const int h = item % k_gqa_halves;
    const int tmp = item / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int layer = tmp / kv_heads;

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = args.slots_dev[b];
    const int acc = (s.slot_id >= 0) ? (args.slot_accepted_dev ? args.slot_accepted_dev[b] : 1) : 0;
    if (s.slot_id < 0 || acc <= 0 || layer >= args.layers) {
        pdl_launch_dependents();
        return;
    }

    constexpr int k_sink_blocks = k_seal_sink >> 4;
    const int raw_old_b = kv::seal_boundary(s.seq_tokens) >> 4;
    const int raw_new_b = kv::seal_boundary(s.seq_tokens + acc) >> 4;
    const int old_b = raw_old_b > k_sink_blocks ? raw_old_b : k_sink_blocks;
    const int new_b = raw_new_b > k_sink_blocks ? raw_new_b : k_sink_blocks;
    if (new_b <= old_b) {
        pdl_launch_dependents();
        return;
    }

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    auto* const s_rows = reinterpret_cast<uint16_t*>(smc);
    const auto* const win = reinterpret_cast<const uint16_t*>(
        static_cast<const char*>(kv == 0 ? args.k_win_base[layer] : args.v_win_base[layer]) +
        static_cast<int64_t>(s.slot_id) * args.win_slot_stride_bytes);
    char* const cache = static_cast<char*>(kv == 0 ? args.k_cache[layer] : args.v_cache[layer]);
    char* const aux_cache = static_cast<char*>(args.aux_cache[layer]);
    const int64_t page_stride = (kv == 0) ? args.k_page_stride_bytes : args.v_page_stride_bytes;
    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(s.slot_id) * args.max_pages_per_slot;

    for (int bi = old_b; bi < new_b; ++bi) {
        if (bi < 0 || bi >= args.max_pages_per_slot) continue;
        const int phys_page = bt[bi];
        if (phys_page < 0) continue;

        auto load_slot = [&](int slot) {
            const int64_t t = static_cast<int64_t>(bi) * k_seal_blk + slot;
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            const uint2 u = *reinterpret_cast<const uint2*>(
                win + (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 +
                4 * lane);
            *reinterpret_cast<uint2*>(s_rows + slot * 128 + 4 * lane) = u;
        };

        for (int slot = warp; slot < k_seal_blk; slot += k_paged_pack_nw) load_slot(slot);
        __syncthreads();

        const int64_t hb = static_cast<int64_t>(g) * k_gqa_halves + h;
        char* const blk_dst =
            cache + static_cast<int64_t>(phys_page) * page_stride + hb * k_blk_bytes;
        char* const aux_dst = aux_cache + static_cast<int64_t>(phys_page) * args.aux_page_stride_bytes +
                              hb * k_seal_aux_bytes;
        encode_seal_half_block<B>(smc, blk_dst, aux_dst, kv, warp, lane);
        __syncthreads();
    }
    pdl_launch_dependents();
}


}  // namespace

void patch_block_tables(int32_t* block_tables_dev, int max_pages_per_slot,
                        const SlotInput* slots_dev, int bucket_slots, Stream stream) {
    SEPPIA_CHECK(bucket_slots >= 0 && bucket_slots <= k_max_active_slots,
                 "attn::patch_block_tables: invalid bucket_slots");
    if (bucket_slots == 0) return;
    SEPPIA_CHECK(block_tables_dev && slots_dev && max_pages_per_slot > 0,
                 "attn::patch_block_tables: invalid arguments");
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const int threads = bucket_slots <= 32 ? 32 : 64;
    CUDA_CHECK(pdl_launch(patch_block_tables_kernel, dim3(1), dim3(threads), 0, cu_stream,
                          pdl_device_enabled(), block_tables_dev, max_pages_per_slot, slots_dev,
                          bucket_slots, 0u));
}

void gqa_pack_kv_paged(const GqaPackKvPaged& args, Stream stream) {
    SEPPIA_CHECK(args.tokens >= 0 && args.pos0 >= 0, "attn::gqa_pack_kv_paged: invalid range");
    if (args.tokens == 0) return;
    SEPPIA_CHECK(args.k && args.v && args.block_table && args.max_pages > 0 && args.k_cache &&
                     args.v_cache,
                 "attn::gqa_pack_kv_paged: null pointer");
    SEPPIA_CHECK(args.shape.head_dim == k_gqa_d && args.shape.kv_heads > 0,
                 "attn::gqa_pack_kv_paged: invalid shape");
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const int64_t ks =
        resolve_k_stride(args.format, args.shape.kv_heads, args.shape.head_dim, args.k_page_stride_bytes);
    const int64_t vs =
        resolve_v_stride(args.format, args.shape.kv_heads, args.shape.head_dim, args.v_page_stride_bytes);
    const int64_t as =
        resolve_aux_stride(args.format, args.shape.kv_heads, args.shape.head_dim,
                           args.aux_page_stride_bytes);

    if (args.format == kv::Format::bf16 || args.format == kv::Format::fp8 ||
        args.format == kv::Format::int8) {
        const int blocks = math::ceil_div(args.tokens * args.shape.kv_heads, 8);
        if (args.format == kv::Format::bf16) {
            pack_gqa_paged_unsealed_kernel<GqaKvKind::bf16><<<blocks, 256, 0, cu_stream>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.block_table, args.max_pages,
                static_cast<char*>(args.k_cache), static_cast<char*>(args.v_cache), nullptr, ks,
                vs, 0);
        } else if (args.format == kv::Format::fp8) {
            pack_gqa_paged_unsealed_kernel<GqaKvKind::fp8><<<blocks, 256, 0, cu_stream>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.block_table, args.max_pages,
                static_cast<char*>(args.k_cache), static_cast<char*>(args.v_cache), nullptr, ks,
                vs, 0);
        } else {
            SEPPIA_CHECK(args.aux_cache != nullptr, "attn::gqa_pack_kv_paged: null int8 aux");
            pack_gqa_paged_unsealed_kernel<GqaKvKind::int8><<<blocks, 256, 0, cu_stream>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.shape.kv_heads, args.pos0, args.block_table, args.max_pages,
                static_cast<char*>(args.k_cache), static_cast<char*>(args.v_cache),
                static_cast<char*>(args.aux_cache), ks, vs, as);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(kv::is_sealed(args.format) && args.aux_cache && args.k_sink && args.v_sink &&
                     args.k_win && args.v_win,
                 "attn::gqa_pack_kv_paged: invalid sealed arguments");
    constexpr int64_t k_sink_blocks = k_seal_sink >> 4;
    const int64_t old_b =
        std::max<int64_t>(k_sink_blocks, kv::seal_boundary(static_cast<int>(args.pos0)) >> 4);
    const int64_t new_b = std::max<int64_t>(
        k_sink_blocks, kv::seal_boundary(static_cast<int>(args.pos0 + args.tokens)) >> 4);
    const int n_blocks = new_b > old_b ? static_cast<int>(new_b - old_b) : 0;

    if (n_blocks > 0) {
        const int kb = gqa_seal_k_bits(args.format);
        const int vb = gqa_seal_v_bits(args.format);
        const auto launch_blocks = [&](int bits, int kv_base, int kv_count) {
            const int gx = n_blocks * args.shape.kv_heads * k_gqa_halves;
            const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(kv_count));
            auto run = [&](auto bits_c) {
                constexpr int kB = decltype(bits_c)::value;
                constexpr std::size_t smem = static_cast<std::size_t>(GqaPagedSealSmem<kB>::k_bytes);
                auto fn = pack_gqa_paged_seal_blocks_kernel<kB>;
                set_dynamic_smem_once(fn, smem);
                fn<<<grid, k_paged_pack_nt, smem, cu_stream>>>(
                    static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.k_win),
                    static_cast<const uint16_t*>(args.v), static_cast<const uint16_t*>(args.v_win),
                    args.shape.kv_heads, args.pos0, old_b, n_blocks, kv_base, args.block_table,
                    args.max_pages, static_cast<char*>(args.k_cache),
                    static_cast<char*>(args.v_cache), static_cast<char*>(args.aux_cache), ks, vs,
                    as);
                CUDA_CHECK(cudaGetLastError());
            };
            if (bits == 4) run(std::integral_constant<int, 4>{});
            else if (bits == 3) run(std::integral_constant<int, 3>{});
            else run(std::integral_constant<int, 2>{});
        };
        if (kb == vb) {
            launch_blocks(kb, 0, 2);
        } else {
            launch_blocks(kb, 0, 1);
            launch_blocks(vb, 1, 1);
        }
    }

    const int tail_blocks = math::ceil_div(args.tokens * args.shape.kv_heads * k_gqa_halves, 8);
    pack_gqa_paged_seal_tail_kernel<<<tail_blocks, 256, 0, cu_stream>>>(
        static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
        args.shape.kv_heads, args.pos0, static_cast<uint16_t*>(args.k_sink),
        static_cast<uint16_t*>(args.v_sink), static_cast<uint16_t*>(args.k_win),
        static_cast<uint16_t*>(args.v_win));
    CUDA_CHECK(cudaGetLastError());
}

void gqa_pack_kv_slots(const GqaPackKvSlots& args, Stream stream) {
    SEPPIA_CHECK(args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::gqa_pack_kv_slots: invalid bucket_slots");
    if (args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.k && args.v && args.slots_dev && args.shape.head_dim == k_gqa_d &&
                     args.shape.kv_heads > 0,
                 "attn::gqa_pack_kv_slots: invalid arguments");
    GqaPackKvSlots a = args;
    a.k_page_stride_bytes =
        resolve_k_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.k_page_stride_bytes);
    a.v_page_stride_bytes =
        resolve_v_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.v_page_stride_bytes);
    a.aux_page_stride_bytes =
        resolve_aux_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.aux_page_stride_bytes);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(a.bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    switch (a.format) {
        case kv::Format::bf16:
            CUDA_CHECK(pdl_launch(gqa_pack_kv_slots_kernel<GqaKvKind::bf16>, grid, dim3(128), 0,
                                  cu_stream, use_pdl, a, 0u));
            break;
        case kv::Format::fp8:
            CUDA_CHECK(pdl_launch(gqa_pack_kv_slots_kernel<GqaKvKind::fp8>, grid, dim3(128), 0,
                                  cu_stream, use_pdl, a, 0u));
            break;
        case kv::Format::int8:
            SEPPIA_CHECK(a.aux_cache != nullptr, "attn::gqa_pack_kv_slots: null int8 aux");
            CUDA_CHECK(pdl_launch(gqa_pack_kv_slots_kernel<GqaKvKind::int8>, grid, dim3(128), 0,
                                  cu_stream, use_pdl, a, 0u));
            break;
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            CUDA_CHECK(pdl_launch(gqa_pack_kv_slots_kernel<GqaKvKind::seal>, grid, dim3(128), 0,
                                  cu_stream, use_pdl, a, 0u));
            break;
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            SEPPIA_CHECK(false, "attn::gqa_pack_kv_slots: unsupported format");
    }
}

void gqa_seal_commit_slots(const GqaSealCommitSlots& args, Stream stream) {
    SEPPIA_CHECK(args.layers >= 0 && args.layers <= kv::k_max_full_visits &&
                     args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::gqa_seal_commit_slots: invalid dimensions");
    if (args.layers == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.slot_accepted_dev && args.shape.head_dim == k_gqa_d &&
                     args.shape.kv_heads > 0,
                 "attn::gqa_seal_commit_slots: null pointer");
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(args.layers),
                    static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(args.bucket_slots));
    CUDA_CHECK(pdl_launch(gqa_seal_commit_slots_kernel, grid, dim3(256), 0, cu_stream,
                          pdl_device_enabled(), args, 0u));
}

void gqa_compact_kv_slots(const GqaCompactKvSlots& args, Stream stream) {
    SEPPIA_CHECK(args.layers >= 0 && args.layers <= kv::k_max_full_visits &&
                     args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::gqa_compact_kv_slots: invalid dimensions");
    if (args.layers == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.slot_commits_dev && args.block_tables &&
                     args.max_pages_per_slot > 0 && args.shape.head_dim == k_gqa_d &&
                     args.shape.kv_heads > 0,
                 "attn::gqa_compact_kv_slots: invalid arguments");
    if (kv::is_sealed(args.format)) return;
    GqaCompactKvSlots a = args;
    a.k_page_stride_bytes =
        resolve_k_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.k_page_stride_bytes);
    a.v_page_stride_bytes =
        resolve_v_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.v_page_stride_bytes);
    a.aux_page_stride_bytes =
        resolve_aux_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.aux_page_stride_bytes);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(a.layers), static_cast<unsigned>(a.shape.kv_heads),
                    static_cast<unsigned>(a.bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    switch (a.format) {
        case kv::Format::bf16:
            CUDA_CHECK(pdl_launch(gqa_compact_kv_slots_kernel<uint16_t, false>, grid, dim3(256), 0,
                                  cu_stream, use_pdl, a, 0u));
            break;
        case kv::Format::fp8:
            CUDA_CHECK(pdl_launch(gqa_compact_kv_slots_kernel<uint8_t, false>, grid, dim3(256), 0,
                                  cu_stream, use_pdl, a, 0u));
            break;
        case kv::Format::int8:
            for (int l = 0; l < a.layers; ++l) {
                SEPPIA_CHECK(a.aux_cache[l] != nullptr,
                             "attn::gqa_compact_kv_slots: null int8 aux");
            }
            CUDA_CHECK(pdl_launch(gqa_compact_kv_slots_kernel<uint8_t, true>, grid, dim3(256), 0,
                                  cu_stream, use_pdl, a, 0u));
            break;
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            break;
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            SEPPIA_CHECK(false, "attn::gqa_compact_kv_slots: unsupported format");
    }
}

void gqa_seal_step_slots(const GqaSealStepSlots& args, Stream stream) {
    SEPPIA_CHECK(kv::is_sealed(args.format), "attn::gqa_seal_step_slots: format must be sealed");
    SEPPIA_CHECK(args.layers >= 0 && args.layers <= kv::k_max_full_visits &&
                     args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::gqa_seal_step_slots: invalid dimensions");
    if (args.layers == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.block_tables && args.max_pages_per_slot > 0 &&
                     args.shape.head_dim == k_gqa_d && args.shape.kv_heads > 0,
                 "attn::gqa_seal_step_slots: null pointer");
    GqaSealStepSlots a = args;
    a.k_page_stride_bytes =
        resolve_k_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.k_page_stride_bytes);
    a.v_page_stride_bytes =
        resolve_v_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.v_page_stride_bytes);
    a.aux_page_stride_bytes =
        resolve_aux_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.aux_page_stride_bytes);

    auto cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_device_enabled();
    const int kb = gqa_seal_k_bits(a.format);
    const int vb = gqa_seal_v_bits(a.format);
    const int gx = a.layers * a.shape.kv_heads * k_gqa_halves;

    auto launch_kv = [&](int bits, int kv_base, int kv_count) {
        const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(kv_count),
                        static_cast<unsigned>(a.bucket_slots));
        auto run = [&](auto bits_c) {
            constexpr int kB = decltype(bits_c)::value;
            constexpr std::size_t smem = static_cast<std::size_t>(GqaPagedSealSmem<kB>::k_bytes);
            auto fn = gqa_seal_step_slots_kernel<kB>;
            set_dynamic_smem_once(fn, smem);
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_paged_pack_nt), smem, cu_stream, use_pdl, a,
                                  kv_base, 0u));
        };
        if (bits == 4) run(std::integral_constant<int, 4>{});
        else if (bits == 3) run(std::integral_constant<int, 3>{});
        else run(std::integral_constant<int, 2>{});
    };

    if (kb == vb) {
        launch_kv(kb, 0, 2);
    } else {
        launch_kv(kb, 0, 1);
        launch_kv(vb, 1, 1);
    }
}


}  // namespace seppia::kernels::attn
