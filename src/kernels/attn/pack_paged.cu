#include "kernels/attn/common.cuh"
#include "kernels/attn/kv_codec.cuh"
#include "kernels/attn/seal_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_pg_nt = 128;
constexpr int k_pg_nw = k_pg_nt / 32;
constexpr int k_pg_page = 16;

inline int64_t pack_default_k_stride(kv::Format fmt) noexcept {
    if (fmt == kv::Format::bf16) return static_cast<int64_t>(k_pg_page) * k_hkv * k_d * 2;
    if (fmt == kv::Format::fp8) return static_cast<int64_t>(k_pg_page) * k_hkv * k_d;
    return static_cast<int64_t>(k_hkv) * static_cast<int64_t>(kv::spec(fmt, k_d).k_block_bytes);
}

inline int64_t pack_default_v_stride(kv::Format fmt) noexcept {
    if (fmt == kv::Format::bf16) return static_cast<int64_t>(k_pg_page) * k_hkv * k_d * 2;
    if (fmt == kv::Format::fp8) return static_cast<int64_t>(k_pg_page) * k_hkv * k_d;
    return static_cast<int64_t>(k_hkv) * static_cast<int64_t>(kv::spec(fmt, k_d).v_block_bytes);
}

inline int64_t pack_default_aux_stride(kv::Format fmt) noexcept {
    return static_cast<int64_t>(k_hkv) * static_cast<int64_t>(kv::spec(fmt, k_d).aux_block_bytes);
}

template <class Codec>
__global__ void __launch_bounds__(256)
pack_kv_paged_lb_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                        int tokens, int64_t pos0, const int32_t* __restrict__ block_table,
                        int max_pages, char* __restrict__ k_cache, char* __restrict__ v_cache,
                        int64_t k_page_stride, int64_t v_page_stride) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * k_hkv) return;
    const int tok = item / k_hkv;
    const int g = item % k_hkv;
    const int64_t t = pos0 + tok;
    const int lp = static_cast<int>(t >> 4);
    if (lp < 0 || lp >= max_pages) return;
    const int phys = block_table[lp];
    if (phys < 0) return;
    const int sub = static_cast<int>(t & 15);
    const int64_t src_off = (static_cast<int64_t>(tok) * k_hkv + g) * k_d;
    float kf[4], vf[4];
    load_bf16x4(k_src + src_off + 4 * lane, kf);
    load_bf16x4(v_src + src_off + 4 * lane, vf);
    char* const k_blk = k_cache + static_cast<int64_t>(phys) * k_page_stride +
                        static_cast<int64_t>(g) * Codec::k_key_block_bytes;
    char* const v_blk = v_cache + static_cast<int64_t>(phys) * v_page_stride +
                        static_cast<int64_t>(g) * Codec::k_val_block_bytes;
    Codec::pack_k_warp(kf, lane, sub, k_blk);
    Codec::pack_v_warp(vf, lane, sub, v_blk);
}

template <bool IsFp8>
__global__ void __launch_bounds__(256)
pack_kv_paged_std_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                         int tokens, int64_t pos0, const int32_t* __restrict__ block_table,
                         int max_pages, char* __restrict__ k_cache, char* __restrict__ v_cache,
                         int64_t k_page_stride, int64_t v_page_stride) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * k_hkv) return;
    const int tok = item / k_hkv;
    const int g = item % k_hkv;
    const int64_t t = pos0 + tok;
    const int lp = static_cast<int>(t >> 4);
    if (lp < 0 || lp >= max_pages) return;
    const int phys = block_table[lp];
    if (phys < 0) return;
    const int sub = static_cast<int>(t & 15);
    const int64_t src_off = (static_cast<int64_t>(tok) * k_hkv + g) * k_d;
    const int64_t sub_off = (static_cast<int64_t>(sub) * k_hkv + g) * k_d;
    float kf[4], vf[4];
    load_bf16x4(k_src + src_off + 4 * lane, kf);
    load_bf16x4(v_src + src_off + 4 * lane, vf);
    if constexpr (IsFp8) {
        auto* const kd =
            reinterpret_cast<uint8_t*>(k_cache + static_cast<int64_t>(phys) * k_page_stride) +
            sub_off;
        auto* const vd =
            reinterpret_cast<uint8_t*>(v_cache + static_cast<int64_t>(phys) * v_page_stride) +
            sub_off;
        *reinterpret_cast<uint32_t*>(kd + 4 * lane) =
            fp8x::f32x4_to_e4m3x4(kf[0], kf[1], kf[2], kf[3]);
        *reinterpret_cast<uint32_t*>(vd + 4 * lane) =
            fp8x::f32x4_to_e4m3x4(vf[0], vf[1], vf[2], vf[3]);
    } else {
        auto* const kd =
            reinterpret_cast<uint16_t*>(k_cache + static_cast<int64_t>(phys) * k_page_stride) +
            sub_off;
        auto* const vd =
            reinterpret_cast<uint16_t*>(v_cache + static_cast<int64_t>(phys) * v_page_stride) +
            sub_off;
        store_bf16x4(kd + 4 * lane, kf);
        store_bf16x4(vd + 4 * lane, vf);
    }
}

__device__ __forceinline__ void attn_pairwise_mean_16(const uint16_t* rows_16, int lane,
                                                      float (&mu)[4]) {
    float grp[4][4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        float r0[4], r1[4], r2[4], r3[4];
        load_bf16x4(rows_16 + (4 * g4 + 0) * k_d + 4 * lane, r0);
        load_bf16x4(rows_16 + (4 * g4 + 1) * k_d + 4 * lane, r1);
        load_bf16x4(rows_16 + (4 * g4 + 2) * k_d + 4 * lane, r2);
        load_bf16x4(rows_16 + (4 * g4 + 3) * k_d + 4 * lane, r3);
#pragma unroll
        for (int e = 0; e < 4; ++e) grp[g4][e] = (r0[e] + r1[e]) + (r2[e] + r3[e]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mu[e] = ((grp[0][e] + grp[1][e]) + (grp[2][e] + grp[3][e])) * 0.0625f;
    }
}

template <int B>
struct AttnSealPackSmem {
    static constexpr int k_rows_off = 0;
    static constexpr int k_mu_off = k_rows_off + k_seal_blk * k_d * 2;
    static constexpr int k_vit_off = k_mu_off + k_d * 4;
    static constexpr int k_bytes = k_vit_off + k_pg_nw * ViterbiWarpSmem<B>::k_bytes;
};

template <int B>
__device__ __forceinline__ void attn_encode_seal_block(char* smc, char* __restrict__ blk_dst,
                                                       char* __restrict__ aux_dst, int kv,
                                                       int warp, int lane) {
    using S = AttnSealPackSmem<B>;
    auto* const s_rows = reinterpret_cast<uint16_t*>(smc + S::k_rows_off);
    // volatile + non-restrict smc prevents nvcc from hoisting warps 1..3 s_mu loads above __syncthreads().
    auto* const s_mu = reinterpret_cast<volatile float*>(smc + S::k_mu_off);

    if (warp == 0) {
        float mu[4], mu_hat[4];
        attn_pairwise_mean_16(s_rows, lane, mu);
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

    char* const vit_smem = smc + S::k_vit_off + warp * ViterbiWarpSmem<B>::k_bytes;
    if constexpr (B == 2) {
        float cb_f[32];
        seal_precompute_cb_f32_b2(cb_f, lane);
        for (int slot = warp; slot < k_seal_blk; slot += k_pg_nw) {
            float x[4], z[4];
            load_bf16x4(s_rows + slot * k_d + 4 * lane, x);
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk_dst + slot * B * 16);
            seal_viterbi_warp_b2<128>(z, cb_f, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk_dst + B * 256)[slot] = a_bf16;
        }
    } else {
        for (int slot = warp; slot < k_seal_blk; slot += k_pg_nw) {
            float x[4], z[4];
            load_bf16x4(s_rows + slot * k_d + 4 * lane, x);
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk_dst + slot * B * 16);
            seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk_dst + B * 256)[slot] = a_bf16;
        }
    }
}

__global__ void __launch_bounds__(256)
pack_kv_paged_seal_tail_kernel(const uint16_t* __restrict__ k_src,
                               const uint16_t* __restrict__ v_src, int tokens, int64_t pos0,
                               uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
                               uint16_t* __restrict__ k_win, uint16_t* __restrict__ v_win) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * k_hkv) return;
    const int tok = item / k_hkv;
    const int g = item % k_hkv;
    const int64_t t = pos0 + tok;
    const int64_t src_off = (static_cast<int64_t>(tok) * k_hkv + g) * k_d + 4 * lane;
    float xk[4], xv[4];
    load_bf16x4(k_src + src_off, xk);
    load_bf16x4(v_src + src_off, xv);
    rotate_seal(xk, lane);
    rotate_seal(xv, lane);
    if (t < k_seal_sink) {
        const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + t) * k_d + 4 * lane;
        store_bf16x4(k_sink + off, xk);
        store_bf16x4(v_sink + off, xv);
    } else if (t >= pos0 + tokens - k_seal_ring) {
        const int64_t rslot = (t - k_seal_sink) & (k_seal_ring - 1);
        const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d + 4 * lane;
        store_bf16x4(k_win + off, xk);
        store_bf16x4(v_win + off, xv);
    }
}

template <int B>
__global__ void __launch_bounds__(k_pg_nt, 2)
pack_kv_paged_seal_blocks_kernel(const uint16_t* __restrict__ k_src,
                                 const uint16_t* __restrict__ k_win,
                                 const uint16_t* __restrict__ v_src,
                                 const uint16_t* __restrict__ v_win, int64_t pos0, int64_t b_start,
                                 int n_blocks, int kv_base, const int32_t* __restrict__ block_table,
                                 int max_pages, char* __restrict__ k_cache,
                                 char* __restrict__ v_cache, char* __restrict__ aux_cache,
                                 int64_t k_page_stride, int64_t v_page_stride,
                                 int64_t aux_page_stride) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];
    const int bi_local = static_cast<int>(blockIdx.x) / k_hkv;
    const int g = static_cast<int>(blockIdx.x) % k_hkv;
    if (bi_local >= n_blocks) return;
    const int kv = kv_base + static_cast<int>(blockIdx.y);
    const int64_t bi = b_start + bi_local;
    if (bi < 0 || bi >= max_pages) return;
    const int phys = block_table[bi];
    if (phys < 0) return;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    auto* const s_rows = reinterpret_cast<uint16_t*>(smc);
    const uint16_t* const src = (kv == 0) ? k_src : v_src;
    const uint16_t* const win = (kv == 0) ? k_win : v_win;
    char* const cache = (kv == 0) ? k_cache : v_cache;
    const int64_t pstr = (kv == 0) ? k_page_stride : v_page_stride;

    for (int slot = warp; slot < k_seal_blk; slot += k_pg_nw) {
        const int64_t t = bi * k_seal_blk + slot;
        if (t < pos0) {
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            *reinterpret_cast<uint2*>(s_rows + slot * k_d + 4 * lane) =
                *reinterpret_cast<const uint2*>(
                    win + (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d + 4 * lane);
        } else {
            float x[4];
            load_bf16x4(src + (static_cast<int64_t>(t - pos0) * k_hkv + g) * k_d + 4 * lane, x);
            rotate_seal(x, lane);
            store_bf16x4(s_rows + slot * k_d + 4 * lane, x);
        }
    }
    __syncthreads();

    char* const blk_dst =
        cache + static_cast<int64_t>(phys) * pstr + static_cast<int64_t>(g) * k_blk_bytes;
    char* const aux_dst = aux_cache + static_cast<int64_t>(phys) * aux_page_stride +
                          static_cast<int64_t>(g) * k_seal_aux_bytes;
    attn_encode_seal_block<B>(smc, blk_dst, aux_dst, kv, warp, lane);
}

__global__ void __launch_bounds__(128)
seal_commit_slots_kernel(SealCommitSlots args, uint32_t zero_opaque) {
    const int v = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = args.slots_dev[b];
    const int acc = (s.slot_id >= 0) ? args.slot_accepted_dev[b] : 0;
    if (s.slot_id < 0 || acc <= 0 || acc > 1 + s.draft_tokens || d >= k_d) {
        pdl_launch_dependents();
        return;
    }
    const auto* const stash = static_cast<const uint16_t*>(args.seal_kv_stash[v]);
    auto* const k_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.k_sink_base[v]) +
        static_cast<int64_t>(s.slot_id) * args.sink_slot_stride_bytes);
    auto* const v_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.v_sink_base[v]) +
        static_cast<int64_t>(s.slot_id) * args.sink_slot_stride_bytes);
    auto* const k_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.k_win_base[v]) +
        static_cast<int64_t>(s.slot_id) * args.win_slot_stride_bytes);
    auto* const v_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.v_win_base[v]) +
        static_cast<int64_t>(s.slot_id) * args.win_slot_stride_bytes);
    for (int dt = 0; dt < acc; ++dt) {
        const int64_t r = static_cast<int64_t>(s.offset_rows + dt);
        const int64_t t = static_cast<int64_t>(s.seq_tokens) + dt;
        const uint16_t kk = stash[((r * 2 + 0) * k_hkv + g) * k_d + d];
        const uint16_t vv = stash[((r * 2 + 1) * k_hkv + g) * k_d + d];
        if (t < k_seal_sink) {
            const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + t) * k_d + d;
            k_sink[off] = kk;
            v_sink[off] = vv;
        } else {
            const int64_t rslot = (t - k_seal_sink) & (k_seal_ring - 1);
            const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d + d;
            k_win[off] = kk;
            v_win[off] = vv;
        }
    }
    pdl_launch_dependents();
}

template <int B>
__global__ void __launch_bounds__(k_pg_nt, 2)
seal_step_slots_kernel(SealStepSlots args, int kv_base, uint32_t zero_opaque) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];

    const int kv = kv_base + static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int item = static_cast<int>(blockIdx.x);
    const int g = item % k_hkv;
    const int v = item / k_hkv;

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = args.slots_dev[b];
    const int acc = (s.slot_id >= 0) ? (args.slot_accepted_dev ? args.slot_accepted_dev[b] : 1) : 0;
    if (s.slot_id < 0 || acc <= 0 || v >= args.full_visits) {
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
        static_cast<const char*>(kv == 0 ? args.k_win_base[v] : args.v_win_base[v]) +
        static_cast<int64_t>(s.slot_id) * args.win_slot_stride_bytes);
    char* const cache = static_cast<char*>(kv == 0 ? args.k_cache[v] : args.v_cache[v]);
    char* const aux_cache = static_cast<char*>(args.aux_cache[v]);
    const int64_t pstr = (kv == 0) ? args.k_page_stride_bytes : args.v_page_stride_bytes;
    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(s.slot_id) * args.max_pages_per_slot;

    for (int bi = old_b; bi < new_b; ++bi) {
        if (bi < 0 || bi >= args.max_pages_per_slot) continue;
        const int phys = bt[bi];
        if (phys < 0) continue;
        for (int slot = warp; slot < k_seal_blk; slot += k_pg_nw) {
            const int64_t t = static_cast<int64_t>(bi) * k_seal_blk + slot;
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            *reinterpret_cast<uint2*>(s_rows + slot * k_d + 4 * lane) =
                *reinterpret_cast<const uint2*>(
                    win + (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d + 4 * lane);
        }
        __syncthreads();
        char* const blk_dst =
            cache + static_cast<int64_t>(phys) * pstr + static_cast<int64_t>(g) * k_blk_bytes;
        char* const aux_dst = aux_cache + static_cast<int64_t>(phys) * args.aux_page_stride_bytes +
                              static_cast<int64_t>(g) * k_seal_aux_bytes;
        attn_encode_seal_block<B>(smc, blk_dst, aux_dst, kv, warp, lane);
        __syncthreads();
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128)
commit_conv_kv_slots_kernel(CommitConvKvSlots args, uint32_t zero_opaque) {
    const int v = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int ch = static_cast<int>(threadIdx.x);

    pdl_wait_fenced(zero_opaque);
    const SlotInput si = args.slots_dev[b];
    const int acc = (si.slot_id >= 0) ? args.slot_accepted_dev[b] : 0;
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;
    if (si.slot_id < 0 || n <= 0 || ch >= k_d) {
        pdl_launch_dependents();
        return;
    }
    const int c = g * k_d + ch;
    const int64_t stash_visit_off = static_cast<int64_t>(v) * args.max_rows * k_conv_c;
    const int64_t st_off = static_cast<int64_t>(si.slot_id) * args.conv_slot_stride_elems +
                           static_cast<int64_t>(v) * 3 * k_conv_c;
    auto commit_one = [&](const float* stash, float* state) {
        float s0 = state[0 * k_conv_c + c];
        float s1 = state[1 * k_conv_c + c];
        float s2 = state[2 * k_conv_c + c];
        for (int dt = 0; dt < n; ++dt) {
            const int64_t row = static_cast<int64_t>(si.offset_rows + dt);
            s0 = s1;
            s1 = s2;
            s2 = stash[row * k_conv_c + c];
        }
        state[0 * k_conv_c + c] = s0;
        state[1 * k_conv_c + c] = s1;
        state[2 * k_conv_c + c] = s2;
    };
    commit_one(args.conv_k_stash_base + stash_visit_off, args.conv_k_state_base + st_off);
    commit_one(args.conv_v_stash_base + stash_visit_off, args.conv_v_state_base + st_off);
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128)
commit_sliding_slots_kernel(CommitSlidingSlots args, uint32_t zero_opaque) {
    const int ri = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);

    pdl_wait_fenced(zero_opaque);
    const SlotInput si = args.slots_dev[b];
    const int acc = (si.slot_id >= 0) ? args.slot_accepted_dev[b] : 0;
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;
    if (si.slot_id < 0 || n <= 0 || d >= k_d) {
        pdl_launch_dependents();
        return;
    }
    const auto* const stash = static_cast<const uint16_t*>(args.kv_stash_base) +
                              static_cast<int64_t>(ri) * args.max_rows * 2 * k_hkv * k_d;
    const int64_t ring_off = static_cast<int64_t>(ri) * k_window * k_hkv * k_d;
    auto* const k_ring =
        reinterpret_cast<uint16_t*>(static_cast<char*>(args.k_ring_base) +
                                    static_cast<int64_t>(si.slot_id) * args.ring_slot_stride_bytes) +
        ring_off;
    auto* const v_ring =
        reinterpret_cast<uint16_t*>(static_cast<char*>(args.v_ring_base) +
                                    static_cast<int64_t>(si.slot_id) * args.ring_slot_stride_bytes) +
        ring_off;
    const int64_t kpos_slot_stride =
        args.ring_slot_stride_bytes / static_cast<int64_t>(k_hkv * k_d * sizeof(uint16_t));
    int64_t* const kpos = args.kpos_base + static_cast<int64_t>(si.slot_id) * kpos_slot_stride +
                          static_cast<int64_t>(ri) * k_window;
    for (int dt = 0; dt < n; ++dt) {
        const int64_t r = static_cast<int64_t>(si.offset_rows + dt);
        const int64_t pos = static_cast<int64_t>(si.seq_tokens) + dt;
        const int rslot = static_cast<int>(pos & (k_window - 1));
        const int64_t dst_off = (static_cast<int64_t>(rslot) * k_hkv + g) * k_d + d;
        k_ring[dst_off] = stash[((r * 2 + 0) * k_hkv + g) * k_d + d];
        v_ring[dst_off] = stash[((r * 2 + 1) * k_hkv + g) * k_d + d];
        if (g == 0 && d == 0) kpos[rslot] = pos;
    }
    pdl_launch_dependents();
}

template <bool IsFp8>
__global__ void __launch_bounds__(32)
commit_full_std_slots_kernel(CommitFullKvSlots args, uint32_t zero_opaque) {
    const int fi = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);

    pdl_wait_fenced(zero_opaque);
    const SlotInput si = args.slots_dev[b];
    const int acc = (si.slot_id >= 0) ? args.slot_accepted_dev[b] : 0;
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;
    if (si.slot_id < 0 || n <= 0) {
        pdl_launch_dependents();
        return;
    }
    const auto* const stash = static_cast<const uint16_t*>(args.kv_stash_base) +
                              static_cast<int64_t>(fi) * args.max_rows * 2 * k_hkv * k_d;
    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(si.slot_id) * args.max_pages_per_slot;
    for (int dt = 0; dt < n; ++dt) {
        const int64_t r = static_cast<int64_t>(si.offset_rows + dt);
        const int pos = si.seq_tokens + dt;
        const int lp = pos >> 4;
        if (lp < 0 || lp >= args.max_pages_per_slot) continue;
        const int phys = bt[lp];
        if (phys < 0) continue;
        const int64_t sub_off = (static_cast<int64_t>(pos & 15) * k_hkv + g) * k_d;
        float kf[4], vf[4];
        load_bf16x4(stash + ((r * 2 + 0) * k_hkv + g) * k_d + 4 * lane, kf);
        load_bf16x4(stash + ((r * 2 + 1) * k_hkv + g) * k_d + 4 * lane, vf);
        if constexpr (IsFp8) {
            auto* const kd =
                reinterpret_cast<uint8_t*>(static_cast<char*>(args.k_cache[fi]) +
                                           static_cast<int64_t>(phys) * args.k_page_stride_bytes) +
                sub_off;
            auto* const vd =
                reinterpret_cast<uint8_t*>(static_cast<char*>(args.v_cache[fi]) +
                                           static_cast<int64_t>(phys) * args.v_page_stride_bytes) +
                sub_off;
            *reinterpret_cast<uint32_t*>(kd + 4 * lane) =
                fp8x::f32x4_to_e4m3x4(kf[0], kf[1], kf[2], kf[3]);
            *reinterpret_cast<uint32_t*>(vd + 4 * lane) =
                fp8x::f32x4_to_e4m3x4(vf[0], vf[1], vf[2], vf[3]);
        } else {
            auto* const kd =
                reinterpret_cast<uint16_t*>(static_cast<char*>(args.k_cache[fi]) +
                                            static_cast<int64_t>(phys) * args.k_page_stride_bytes) +
                sub_off;
            auto* const vd =
                reinterpret_cast<uint16_t*>(static_cast<char*>(args.v_cache[fi]) +
                                            static_cast<int64_t>(phys) * args.v_page_stride_bytes) +
                sub_off;
            store_bf16x4(kd + 4 * lane, kf);
            store_bf16x4(vd + 4 * lane, vf);
        }
    }
    pdl_launch_dependents();
}

template <class Codec>
__global__ void __launch_bounds__(32)
commit_full_lb_slots_kernel(CommitFullKvSlots args, uint32_t zero_opaque) {
    const int fi = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);

    pdl_wait_fenced(zero_opaque);
    const SlotInput si = args.slots_dev[b];
    const int acc = (si.slot_id >= 0) ? args.slot_accepted_dev[b] : 0;
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;
    if (si.slot_id < 0 || n <= 0) {
        pdl_launch_dependents();
        return;
    }
    const auto* const stash = static_cast<const uint16_t*>(args.kv_stash_base) +
                              static_cast<int64_t>(fi) * args.max_rows * 2 * k_hkv * k_d;
    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(si.slot_id) * args.max_pages_per_slot;
    for (int dt = 0; dt < n; ++dt) {
        const int64_t r = static_cast<int64_t>(si.offset_rows + dt);
        const int pos = si.seq_tokens + dt;
        const int lp = pos >> 4;
        if (lp < 0 || lp >= args.max_pages_per_slot) continue;
        const int phys = bt[lp];
        if (phys < 0) continue;
        const int sub = pos & 15;
        float kf[4], vf[4];
        load_bf16x4(stash + ((r * 2 + 0) * k_hkv + g) * k_d + 4 * lane, kf);
        load_bf16x4(stash + ((r * 2 + 1) * k_hkv + g) * k_d + 4 * lane, vf);
        char* const k_blk = static_cast<char*>(args.k_cache[fi]) +
                            static_cast<int64_t>(phys) * args.k_page_stride_bytes +
                            static_cast<int64_t>(g) * Codec::k_key_block_bytes;
        char* const v_blk = static_cast<char*>(args.v_cache[fi]) +
                            static_cast<int64_t>(phys) * args.v_page_stride_bytes +
                            static_cast<int64_t>(g) * Codec::k_val_block_bytes;
        Codec::pack_k_warp(kf, lane, sub, k_blk);
        Codec::pack_v_warp(vf, lane, sub, v_blk);
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128)
commit_full_seal_slots_kernel(CommitFullKvSlots args, uint32_t zero_opaque) {
    const int fi = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);

    pdl_wait_fenced(zero_opaque);
    const SlotInput si = args.slots_dev[b];
    const int acc = (si.slot_id >= 0) ? args.slot_accepted_dev[b] : 0;
    const int max_n = 1 + (si.draft_tokens > 0 ? si.draft_tokens : 0);
    const int n = acc < max_n ? acc : max_n;
    if (si.slot_id < 0 || n <= 0 || d >= k_d) {
        pdl_launch_dependents();
        return;
    }
    const auto* const stash = static_cast<const uint16_t*>(args.kv_stash_base) +
                              static_cast<int64_t>(fi) * args.max_rows * 2 * k_hkv * k_d;
    auto* const k_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.k_sink_base[fi]) +
        static_cast<int64_t>(si.slot_id) * args.sink_slot_stride_bytes);
    auto* const v_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.v_sink_base[fi]) +
        static_cast<int64_t>(si.slot_id) * args.sink_slot_stride_bytes);
    auto* const k_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.k_win_base[fi]) +
        static_cast<int64_t>(si.slot_id) * args.win_slot_stride_bytes);
    auto* const v_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(args.v_win_base[fi]) +
        static_cast<int64_t>(si.slot_id) * args.win_slot_stride_bytes);
    for (int dt = 0; dt < n; ++dt) {
        const int64_t r = static_cast<int64_t>(si.offset_rows + dt);
        const int64_t t = static_cast<int64_t>(si.seq_tokens) + dt;
        const uint16_t kk = stash[((r * 2 + 0) * k_hkv + g) * k_d + d];
        const uint16_t vv = stash[((r * 2 + 1) * k_hkv + g) * k_d + d];
        if (t < k_seal_sink) {
            const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + t) * k_d + d;
            k_sink[off] = kk;
            v_sink[off] = vv;
        } else {
            const int64_t rslot = (t - k_seal_sink) & (k_seal_ring - 1);
            const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d + d;
            k_win[off] = kk;
            v_win[off] = vv;
        }
    }
    pdl_launch_dependents();
}

}  // namespace

void pack_kv_paged_impl(const PackKvPaged& args, Stream stream) {
    SEPPIA_CHECK(args.tokens >= 0 && args.pos0 >= 0, "attn::pack_kv_paged: invalid range");
    if (args.tokens == 0) return;
    SEPPIA_CHECK(args.k && args.v && args.block_table && args.max_pages > 0 && args.k_cache &&
                     args.v_cache,
                 "attn::pack_kv_paged: null pointer");
    const int64_t ks =
        args.k_page_stride_bytes > 0 ? args.k_page_stride_bytes : pack_default_k_stride(args.format);
    const int64_t vs =
        args.v_page_stride_bytes > 0 ? args.v_page_stride_bytes : pack_default_v_stride(args.format);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const int blocks = math::ceil_div(args.tokens * k_hkv, 8);
    if (args.format == kv::Format::bf16) {
        pack_kv_paged_std_kernel<false><<<blocks, 256, 0, cu_stream>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            args.pos0, args.block_table, args.max_pages, static_cast<char*>(args.k_cache),
            static_cast<char*>(args.v_cache), ks, vs);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (args.format == kv::Format::fp8) {
        pack_kv_paged_std_kernel<true><<<blocks, 256, 0, cu_stream>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            args.pos0, args.block_table, args.max_pages, static_cast<char*>(args.k_cache),
            static_cast<char*>(args.v_cache), ks, vs);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!kv::is_sealed(args.format)) {
        dispatch_lb_format(args.format, [&](auto codec) {
            using Codec = decltype(codec);
            pack_kv_paged_lb_kernel<Codec><<<blocks, 256, 0, cu_stream>>>(
                static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
                args.tokens, args.pos0, args.block_table, args.max_pages,
                static_cast<char*>(args.k_cache), static_cast<char*>(args.v_cache), ks, vs);
            CUDA_CHECK(cudaGetLastError());
        });
        return;
    }
    SEPPIA_CHECK(args.aux_cache && args.k_sink && args.v_sink && args.k_win && args.v_win,
                 "attn::pack_kv_paged: sealed requires aux/sink/win");
    const int64_t as = args.aux_page_stride_bytes > 0 ? args.aux_page_stride_bytes
                                                      : pack_default_aux_stride(args.format);
    constexpr int64_t k_sink_blocks = k_seal_sink >> 4;
    const int64_t old_b =
        std::max<int64_t>(k_sink_blocks, kv::seal_boundary(static_cast<int>(args.pos0)) >> 4);
    const int64_t new_b = std::max<int64_t>(
        k_sink_blocks, kv::seal_boundary(static_cast<int>(args.pos0 + args.tokens)) >> 4);
    const int n_blocks = new_b > old_b ? static_cast<int>(new_b - old_b) : 0;
    if (n_blocks > 0) {
        const int kb = (args.format == kv::Format::seal4 || args.format == kv::Format::seal42)
                           ? 4
                           : (args.format == kv::Format::seal3 ? 3 : 2);
        const int vb =
            (args.format == kv::Format::seal4) ? 4 : (args.format == kv::Format::seal3 ? 3 : 2);
        auto launch_blks = [&](int bits, int kv_base, int kv_count) {
            const dim3 grid(static_cast<unsigned>(n_blocks * k_hkv),
                            static_cast<unsigned>(kv_count));
            auto run = [&](auto bc) {
                constexpr int kB = decltype(bc)::value;
                constexpr std::size_t smem = static_cast<std::size_t>(AttnSealPackSmem<kB>::k_bytes);
                auto fn = pack_kv_paged_seal_blocks_kernel<kB>;
                set_dynamic_smem_once(fn, smem);
                fn<<<grid, k_pg_nt, smem, cu_stream>>>(
                    static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.k_win),
                    static_cast<const uint16_t*>(args.v), static_cast<const uint16_t*>(args.v_win),
                    args.pos0, old_b, n_blocks, kv_base, args.block_table, args.max_pages,
                    static_cast<char*>(args.k_cache), static_cast<char*>(args.v_cache),
                    static_cast<char*>(args.aux_cache), ks, vs, as);
                CUDA_CHECK(cudaGetLastError());
            };
            if (bits == 4) run(std::integral_constant<int, 4>{});
            else if (bits == 3) run(std::integral_constant<int, 3>{});
            else run(std::integral_constant<int, 2>{});
        };
        if (kb == vb) {
            launch_blks(kb, 0, 2);
        } else {
            launch_blks(kb, 0, 1);
            launch_blks(vb, 1, 1);
        }
    }
    pack_kv_paged_seal_tail_kernel<<<blocks, 256, 0, cu_stream>>>(
        static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
        args.pos0, static_cast<uint16_t*>(args.k_sink), static_cast<uint16_t*>(args.v_sink),
        static_cast<uint16_t*>(args.k_win), static_cast<uint16_t*>(args.v_win));
    CUDA_CHECK(cudaGetLastError());
}

void seal_commit_slots_impl(const SealCommitSlots& args, Stream stream) {
    SEPPIA_CHECK(args.full_visits >= 0 && args.full_visits <= kv::k_max_full_visits &&
                     args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::seal_commit_slots: invalid dimensions");
    if (args.full_visits == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.slot_accepted_dev, "attn::seal_commit_slots: null pointer");
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(args.full_visits), static_cast<unsigned>(k_hkv),
                    static_cast<unsigned>(args.bucket_slots));
    CUDA_CHECK(pdl_launch(seal_commit_slots_kernel, grid, dim3(k_d), 0, cu_stream,
                          pdl_device_enabled(), args, 0u));
}

void seal_step_slots_impl(const SealStepSlots& args, Stream stream) {
    SEPPIA_CHECK(kv::is_sealed(args.format), "attn::seal_step_slots: format must be sealed");
    SEPPIA_CHECK(args.full_visits >= 0 && args.full_visits <= kv::k_max_full_visits &&
                     args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::seal_step_slots: invalid dimensions");
    if (args.full_visits == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.block_tables && args.max_pages_per_slot > 0,
                 "attn::seal_step_slots: null pointer");
    SealStepSlots a = args;
    if (a.k_page_stride_bytes <= 0) a.k_page_stride_bytes = pack_default_k_stride(a.format);
    if (a.v_page_stride_bytes <= 0) a.v_page_stride_bytes = pack_default_v_stride(a.format);
    if (a.aux_page_stride_bytes <= 0) a.aux_page_stride_bytes = pack_default_aux_stride(a.format);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_device_enabled();
    const int kb = (a.format == kv::Format::seal4 || a.format == kv::Format::seal42)
                       ? 4
                       : (a.format == kv::Format::seal3 ? 3 : 2);
    const int vb =
        (a.format == kv::Format::seal4) ? 4 : (a.format == kv::Format::seal3 ? 3 : 2);
    auto launch_kv = [&](int bits, int kv_base, int kv_count) {
        const dim3 grid(static_cast<unsigned>(a.full_visits * k_hkv),
                        static_cast<unsigned>(kv_count), static_cast<unsigned>(a.bucket_slots));
        auto run = [&](auto bc) {
            constexpr int kB = decltype(bc)::value;
            constexpr std::size_t smem = static_cast<std::size_t>(AttnSealPackSmem<kB>::k_bytes);
            auto fn = seal_step_slots_kernel<kB>;
            set_dynamic_smem_once(fn, smem);
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_pg_nt), smem, cu_stream, use_pdl, a, kv_base,
                                  0u));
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

void commit_conv_kv_slots_impl(const CommitConvKvSlots& args, Stream stream) {
    SEPPIA_CHECK(args.num_visits >= 0 && args.max_rows >= 0 &&
                     args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::commit_conv_kv_slots: invalid dimensions");
    if (args.num_visits == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.slot_accepted_dev && args.conv_k_stash_base &&
                     args.conv_v_stash_base && args.conv_k_state_base && args.conv_v_state_base,
                 "attn::commit_conv_kv_slots: null pointer");
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(args.num_visits), static_cast<unsigned>(k_hkv),
                    static_cast<unsigned>(args.bucket_slots));
    CUDA_CHECK(pdl_launch(commit_conv_kv_slots_kernel, grid, dim3(k_d), 0, cu_stream,
                          pdl_device_enabled(), args, 0u));
}

void commit_sliding_slots_impl(const CommitSlidingSlots& args, Stream stream) {
    SEPPIA_CHECK(args.num_rings >= 0 && args.max_rows >= 0 &&
                     args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::commit_sliding_slots: invalid dimensions");
    if (args.num_rings == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.slot_accepted_dev && args.kv_stash_base &&
                     args.k_ring_base && args.v_ring_base && args.kpos_base,
                 "attn::commit_sliding_slots: null pointer");
    CommitSlidingSlots a = args;
    if (a.ring_slot_stride_bytes <= 0) {
        a.ring_slot_stride_bytes = static_cast<int64_t>(k_window) * k_hkv * k_d * sizeof(uint16_t);
    }
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(a.num_rings), static_cast<unsigned>(k_hkv),
                    static_cast<unsigned>(a.bucket_slots));
    CUDA_CHECK(pdl_launch(commit_sliding_slots_kernel, grid, dim3(k_d), 0, cu_stream,
                          pdl_device_enabled(), a, 0u));
}

void commit_full_kv_slots_impl(const CommitFullKvSlots& args, Stream stream) {
    SEPPIA_CHECK(args.full_visits >= 0 && args.full_visits <= kv::k_max_full_visits &&
                     args.max_rows >= 0 && args.bucket_slots >= 0 &&
                     args.bucket_slots <= k_max_active_slots,
                 "attn::commit_full_kv_slots: invalid dimensions");
    if (args.full_visits == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.slot_accepted_dev && args.kv_stash_base,
                 "attn::commit_full_kv_slots: null pointer");
    CommitFullKvSlots a = args;
    if (a.k_page_stride_bytes <= 0) a.k_page_stride_bytes = pack_default_k_stride(a.format);
    if (a.v_page_stride_bytes <= 0) a.v_page_stride_bytes = pack_default_v_stride(a.format);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(a.full_visits), static_cast<unsigned>(k_hkv),
                    static_cast<unsigned>(a.bucket_slots));
    const bool use_pdl = pdl_device_enabled();
    if (kv::is_sealed(a.format)) {
        CUDA_CHECK(pdl_launch(commit_full_seal_slots_kernel, grid, dim3(k_d), 0, cu_stream,
                              use_pdl, a, 0u));
        return;
    }
    SEPPIA_CHECK(a.block_tables && a.max_pages_per_slot > 0,
                 "attn::commit_full_kv_slots: block_tables required");
    if (a.format == kv::Format::bf16) {
        CUDA_CHECK(pdl_launch(commit_full_std_slots_kernel<false>, grid, dim3(32), 0, cu_stream,
                              use_pdl, a, 0u));
        return;
    }
    if (a.format == kv::Format::fp8) {
        CUDA_CHECK(pdl_launch(commit_full_std_slots_kernel<true>, grid, dim3(32), 0, cu_stream,
                              use_pdl, a, 0u));
        return;
    }
    dispatch_lb_format(a.format, [&](auto codec) {
        using Codec = decltype(codec);
        CUDA_CHECK(pdl_launch(commit_full_lb_slots_kernel<Codec>, grid, dim3(32), 0, cu_stream,
                              use_pdl, a, 0u));
    });
}

}  // namespace seppia::kernels::attn::detail
