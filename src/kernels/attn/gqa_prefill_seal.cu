#include "kernels/attn/gqa_prefill_device.cuh"

#include "core/memory.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_unpack_nw = 4;
constexpr int k_unpack_nt = k_unpack_nw * 32;
constexpr std::size_t k_unpack_default_cap_bytes = std::size_t{32} << 20;
constexpr std::size_t k_unpack_sparse_cap_bytes = std::size_t{96} << 20;
constexpr std::size_t k_unpack_sparse_max_bytes = std::size_t{512} << 20;
constexpr std::size_t k_unpack_min_headroom_bytes = std::size_t{64} << 20;
constexpr std::size_t k_unpack_large_headroom_bytes = std::size_t{256} << 20;

template <class Tag>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_to_bf16_kernel(const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                           const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                           const void* __restrict__ v_sink, const void* __restrict__ k_win,
                           const void* __restrict__ v_win, int kv_heads, int kv_len, int boundary,
                           const int32_t* __restrict__ block_table, int max_pages,
                           uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    __shared__ float s_mu[2][128];
    __shared__ uint16_t s_lut[k_seal_lut_entries];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int idx = static_cast<int>(blockIdx.x);
    const int h = idx % k_gqa_halves;
    const int tmp = idx / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int bi = tmp / kv_heads;
    const int t0 = bi * k_seal_blk;
    if (t0 >= kv_len) return;

    if (t0 < k_seal_sink) {
        const auto* const ks = static_cast<const uint16_t*>(k_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
        const auto* const vs = static_cast<const uint16_t*>(v_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= kv_len) break;
            const std::size_t dst_off =
                (static_cast<std::size_t>(t) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(k_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(ks + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(vs + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
        }
        return;
    }

    if (t0 >= boundary) {
        const auto* const kw = static_cast<const uint16_t*>(k_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
        const auto* const vw = static_cast<const uint16_t*>(v_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= kv_len) break;
            const std::size_t rslot =
                static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
            const std::size_t dst_off =
                (static_cast<std::size_t>(t) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(k_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(kw + rslot * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(vw + rslot * k_gqa_d + 4 * lane));
        }
        return;
    }

    constexpr std::size_t k_kblk_bytes = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
    constexpr std::size_t k_vblk_bytes = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
    const int phys_bi = gqa_map_block(block_table, max_pages, bi);
    const std::size_t hb = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves + h;
    const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kblk_bytes;
    const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vblk_bytes;
    const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;

    if (warp < 2) {
        float mu[4];
        decode_seal_half_aux(a_blk, warp, lane, mu);
        *reinterpret_cast<float4*>(&s_mu[warp][4 * lane]) =
            make_float4(mu[0], mu[1], mu[2], mu[3]);
    }
    fill_seal_lut(s_lut, tid, k_unpack_nt);
    __syncthreads();

    const float4 mk4 = *reinterpret_cast<const float4*>(&s_mu[0][4 * lane]);
    const float4 mv4 = *reinterpret_cast<const float4*>(&s_mu[1][4 * lane]);
    const float muk[4] = {mk4.x, mk4.y, mk4.z, mk4.w};
    const float muv[4] = {mv4.x, mv4.y, mv4.z, mv4.w};

    for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
        const int t = t0 + slot;
        float xk[4], xv[4];
        decode_seal_half_lut<Tag::k_bk>(k_blk, slot, s_lut, lane, muk, xk);
        decode_seal_half_lut<Tag::k_bv>(v_blk, slot, s_lut, lane, muv, xv);
        const std::size_t dst_off =
            (static_cast<std::size_t>(t) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
        store_bf16x4(k_out + dst_off, xk);
        store_bf16x4(v_out + dst_off, xv);
    }
}

struct UnpackScratchView {
    void* ptr = nullptr;
    std::size_t bytes = 0;
};

UnpackScratchView seal_unpack_scratch_ex(std::size_t min_bytes, std::size_t want_bytes,
                                         cudaStream_t stream) {
    static std::mutex mu;
    static std::array<cuda::DeviceBuffer, k_max_cuda_devices> bufs;

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= static_cast<int>(bufs.size())) return {};
    const auto d = static_cast<std::size_t>(dev);

    std::lock_guard<std::mutex> lock(mu);
    const std::size_t cur_cap = bufs[d].bytes();
    if (bufs[d] && cur_cap >= want_bytes) return {bufs[d].data(), cur_cap};

    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        if (bufs[d] && cur_cap >= min_bytes) return {bufs[d].data(), cur_cap};
        return {};
    }
    const std::size_t avail_total = free_b + cur_cap;
    const std::size_t max_base_b =
        avail_total > k_unpack_min_headroom_bytes ? (avail_total - k_unpack_min_headroom_bytes) : 0;
    if (max_base_b < min_bytes) {
        if (bufs[d] && cur_cap >= min_bytes) return {bufs[d].data(), cur_cap};
        return {};
    }
    const std::size_t max_large_b =
        avail_total > k_unpack_large_headroom_bytes
            ? std::min(avail_total - k_unpack_large_headroom_bytes, avail_total / 4u)
            : 0;
    const std::size_t budget_b =
        std::min(max_base_b, std::max(k_unpack_sparse_cap_bytes, max_large_b));
    const std::size_t grow_b =
        (cur_cap > 0 && want_bytes > cur_cap) ? std::max(want_bytes, cur_cap * 2u) : want_bytes;
    const std::size_t target_b =
        std::max(min_bytes, std::min(std::min(grow_b, k_unpack_sparse_max_bytes), budget_b));
    if (bufs[d] && cur_cap >= target_b) return {bufs[d].data(), cur_cap};

    cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
    struct RestoreCaptureMode {
        cudaStreamCaptureMode mode;
        bool active;
        ~RestoreCaptureMode() noexcept {
            if (active) (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    } restore{prev_mode, swapped};

    if (bufs[d]) {
        cuda::sync_setup(stream);
        bufs[d].reset();
    }
    bufs[d] = cuda::DeviceBuffer(target_b);
    return {bufs[d].data(), bufs[d].bytes()};
}

void* seal_unpack_scratch(std::size_t need_bytes, cudaStream_t stream) {
    const std::size_t want_bytes = std::max(need_bytes, k_unpack_default_cap_bytes);
    return seal_unpack_scratch_ex(need_bytes, want_bytes, stream).ptr;
}

template <class Tag>
void run_seal_unpack_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                             float scale_log2e, void* scratch, cudaStream_t stream) {
    const std::size_t half_elems =
        static_cast<std::size_t>(kv_len) * static_cast<std::size_t>(args.shape.kv_heads) * k_gqa_d;
    auto* const k_bf16 = static_cast<uint16_t*>(scratch);
    auto* const v_bf16 = k_bf16 + half_elems;
    const int n_blocks = (kv_len + k_seal_blk - 1) / k_seal_blk;
    const unsigned grid =
        static_cast<unsigned>(n_blocks * args.shape.kv_heads * k_gqa_halves);
    const int boundary = kv::seal_boundary(kv_len);
    seal_unpack_to_bf16_kernel<Tag><<<grid, k_unpack_nt, 0, stream>>>(
        args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
        args.v_win, args.shape.kv_heads, kv_len, boundary, args.block_table, args.max_pages,
        k_bf16, v_bf16);
    CUDA_CHECK(cudaGetLastError());

    GqaPrefill bf16_args = args;
    bf16_args.format = kv::Format::bf16;
    bf16_args.k_cache = k_bf16;
    bf16_args.v_cache = v_bf16;
    bf16_args.block_table = nullptr;
    bf16_args.max_pages = 0;
    launch_gqa_prefill_bf16_rot(bf16_args, kv_len, gate_hs, gate_rs, scale_log2e, stream);
}

__global__ void __launch_bounds__(256)
seal_sparse_collect_kernel(const int32_t* __restrict__ selected_blocks, int n_entries, int tail_b0,
                           int tail_b1, int n_qsa_blocks, int max_slots,
                           int32_t* __restrict__ blk_to_slot, int32_t* __restrict__ slot_to_blk,
                           uint32_t* __restrict__ slot_count) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n_tail = tail_b1 > tail_b0 ? (tail_b1 - tail_b0) : 0;
    int blk = -1;
    if (idx < n_entries) {
        blk = selected_blocks[idx];
    } else if (idx < n_entries + n_tail) {
        blk = tail_b0 + (idx - n_entries);
    } else {
        return;
    }
    if (blk < 0 || blk >= n_qsa_blocks) return;
    if (atomicCAS(blk_to_slot + blk, -1, -2) == -1) {
        const uint32_t slot = atomicAdd(slot_count, 1u);
        if (slot < static_cast<uint32_t>(max_slots)) {
            blk_to_slot[blk] = static_cast<int32_t>(slot);
            slot_to_blk[slot] = blk;
        } else {
            blk_to_slot[blk] = -3;
        }
    }
}

__global__ void __launch_bounds__(256)
seal_sparse_remap_kernel(const int32_t* __restrict__ selected_blocks, int n_entries,
                         int n_qsa_blocks, const int32_t* __restrict__ blk_to_slot,
                         int32_t* __restrict__ remapped_blocks) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_entries) return;
    const int blk = selected_blocks[idx];
    if (blk < 0 || blk >= n_qsa_blocks) {
        remapped_blocks[idx] = -1;
        return;
    }
    const int slot = blk_to_slot[blk];
    remapped_blocks[idx] = slot >= 0 ? slot : -(blk + 2);
}

template <class Tag>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_sparse_slots_kernel(const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                                const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                                const void* __restrict__ v_sink, const void* __restrict__ k_win,
                                const void* __restrict__ v_win, int kv_heads, int g_base,
                                int out_kv_heads, int kv_len, int boundary, int compress_ratio,
                                int max_slots, const int32_t* __restrict__ slot_to_blk,
                                const uint32_t* __restrict__ slot_count,
                                const int32_t* __restrict__ block_table, int max_pages,
                                uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    __shared__ uint16_t s_lut[k_seal_lut_entries];
    const uint32_t raw_cnt = *slot_count;
    const uint32_t valid_slots =
        raw_cnt < static_cast<uint32_t>(max_slots) ? raw_cnt : static_cast<uint32_t>(max_slots);
    const int slot_base = static_cast<int>(blockIdx.x) * 4;
    if (static_cast<uint32_t>(slot_base) >= valid_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.y);
    const int out_g = static_cast<int>(blockIdx.z);
    const int g = g_base + out_g;
    fill_seal_lut(s_lut, tid, k_unpack_nt);
    __syncthreads();

    constexpr std::size_t k_kblk_bytes = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
    constexpr std::size_t k_vblk_bytes = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
    const auto* const ks = static_cast<const uint16_t*>(k_sink) +
                           static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
    const auto* const vs = static_cast<const uint16_t*>(v_sink) +
                           static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
    const auto* const kw = static_cast<const uint16_t*>(k_win) +
                           static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
    const auto* const vw = static_cast<const uint16_t*>(v_win) +
                           static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;

    const int slot = slot_base + warp;
    if (static_cast<uint32_t>(slot) >= valid_slots) return;
    const int blk = slot_to_blk[slot];
    const int t0 = blk * compress_ratio;
    if (t0 >= kv_len) return;

    int cached_bi = -1;
    float muk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float muv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sub = 0; sub < compress_ratio; ++sub) {
        const int t = t0 + sub;
        if (t >= kv_len) break;
        const std::size_t dst_off =
            (static_cast<std::size_t>(slot * compress_ratio + sub) * out_kv_heads + out_g) *
                k_gqa_d +
            h * 128 + 4 * lane;
        if (t < k_seal_sink) {
            *reinterpret_cast<uint2*>(k_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(ks + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(vs + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
        } else if (t >= boundary) {
            const std::size_t rslot =
                static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
            *reinterpret_cast<uint2*>(k_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(kw + rslot * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(vw + rslot * k_gqa_d + 4 * lane));
        } else {
            const int bi = t >> 4;
            const int phys_bi = gqa_map_block(block_table, max_pages, bi);
            const int s_in = t & 15;
            const std::size_t hb = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves + h;
            const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kblk_bytes;
            const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vblk_bytes;
            const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;
            if (bi != cached_bi) {
                decode_seal_half_aux(a_blk, 0, lane, muk);
                decode_seal_half_aux(a_blk, 1, lane, muv);
                cached_bi = bi;
            }
            float xk[4], xv[4];
            decode_seal_half_lut<Tag::k_bk>(k_blk, s_in, s_lut, lane, muk, xk);
            decode_seal_half_lut<Tag::k_bv>(v_blk, s_in, s_lut, lane, muv, xv);
            store_bf16x4(k_out + dst_off, xk);
            store_bf16x4(v_out + dst_off, xv);
        }
    }
}

struct SealSparseLayout {
    static constexpr std::size_t k_count_bytes = 256u;
    int n_qsa_blocks = 0;
    std::size_t b2s_bytes = 0;
    std::size_t full_remap_bytes = 0;
    std::size_t full_s2b_bytes = 0;
    std::size_t kv_per_slot_1h_bytes = 0;
    std::size_t need_1h_bytes = 0;
    std::size_t need_all_h_bytes = 0;

    static constexpr std::size_t align256(std::size_t v) noexcept {
        return (v + 255u) & ~std::size_t{255};
    }

    static SealSparseLayout plan(const GqaPrefill& args, int kv_len) noexcept {
        SealSparseLayout l{};
        l.n_qsa_blocks = (kv_len + args.compress_ratio - 1) / args.compress_ratio;
        l.b2s_bytes = align256(static_cast<std::size_t>(l.n_qsa_blocks) * sizeof(int32_t));
        l.full_remap_bytes =
            align256(static_cast<std::size_t>(args.tokens) * args.top_blocks * sizeof(int32_t));
        l.full_s2b_bytes = l.b2s_bytes;
        l.kv_per_slot_1h_bytes = std::size_t{2} * static_cast<std::size_t>(args.compress_ratio) *
                                 k_gqa_d * sizeof(uint16_t);
        const std::size_t full_meta_bytes =
            k_count_bytes + l.b2s_bytes + l.full_remap_bytes + l.full_s2b_bytes + 256u;
        l.need_1h_bytes =
            full_meta_bytes + static_cast<std::size_t>(l.n_qsa_blocks) * l.kv_per_slot_1h_bytes;
        l.need_all_h_bytes = full_meta_bytes + static_cast<std::size_t>(l.n_qsa_blocks) *
                                                   static_cast<std::size_t>(args.shape.kv_heads) *
                                                   l.kv_per_slot_1h_bytes;
        return l;
    }
};

template <class Tag>
bool run_seal_sparse_unpack_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                    float scale_log2e, void* scratch, std::size_t scratch_bytes,
                                    cudaStream_t stream) {
    const SealSparseLayout l = SealSparseLayout::plan(args, kv_len);
    const int n_qsa_blocks = l.n_qsa_blocks;
    const int boundary = kv::seal_boundary(kv_len);

    if (can_group_sparse(args) && scratch_bytes >= l.need_1h_bytes) {
        const bool all_heads = (scratch_bytes >= l.need_all_h_bytes);
        const int out_kv_heads = all_heads ? args.shape.kv_heads : 1;
        auto* const base = static_cast<char*>(scratch);
        std::size_t off = 0;
        auto* const d_count = reinterpret_cast<uint32_t*>(base + off);
        off += SealSparseLayout::k_count_bytes;
        auto* const d_b2s = reinterpret_cast<int32_t*>(base + off);
        off += l.b2s_bytes;
        auto* const d_remap = reinterpret_cast<int32_t*>(base + off);
        off += l.full_remap_bytes;
        auto* const d_s2b = reinterpret_cast<int32_t*>(base + off);
        off += l.full_s2b_bytes;
        const std::size_t half_elems = static_cast<std::size_t>(n_qsa_blocks) *
                                       static_cast<std::size_t>(args.compress_ratio) *
                                       static_cast<std::size_t>(out_kv_heads) * k_gqa_d;
        auto* const d_k_bf16 = reinterpret_cast<uint16_t*>(base + off);
        auto* const d_v_bf16 = d_k_bf16 + half_elems;

        const int n_entries = args.tokens * args.top_blocks;
        const int tail_b0 = args.pos0 / args.compress_ratio;
        const int tail_b1 = n_qsa_blocks;
        const int n_collect = n_entries + std::max(0, tail_b1 - tail_b0);

        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_b2s, 0xFF,
                                   static_cast<std::size_t>(n_qsa_blocks) * sizeof(int32_t),
                                   stream));

        const unsigned cgrid = static_cast<unsigned>((n_collect + 255) / 256);
        seal_sparse_collect_kernel<<<cgrid, 256, 0, stream>>>(args.selected_blocks, n_entries,
                                                              tail_b0, tail_b1, n_qsa_blocks,
                                                              n_qsa_blocks, d_b2s, d_s2b, d_count);
        CUDA_CHECK(cudaGetLastError());

        const unsigned rgrid = static_cast<unsigned>((n_entries + 255) / 256);
        seal_sparse_remap_kernel<<<rgrid, 256, 0, stream>>>(args.selected_blocks, n_entries,
                                                            n_qsa_blocks, d_b2s, d_remap);
        CUDA_CHECK(cudaGetLastError());

        const int u_slots = std::min(n_collect, n_qsa_blocks);
        const dim3 ugrid(static_cast<unsigned>((u_slots + 3) / 4),
                         static_cast<unsigned>(k_gqa_halves),
                         static_cast<unsigned>(out_kv_heads));

        for (int g = 0; g < args.shape.kv_heads; g += out_kv_heads) {
            seal_unpack_sparse_slots_kernel<Tag><<<ugrid, k_unpack_nt, 0, stream>>>(
                args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                args.v_win, args.shape.kv_heads, g, out_kv_heads, kv_len, boundary,
                args.compress_ratio, n_qsa_blocks, d_s2b, d_count, args.block_table,
                args.max_pages, d_k_bf16, d_v_bf16);
            CUDA_CHECK(cudaGetLastError());

            launch_gqa_prefill_sparse_grouped_bf16_rot(args, d_k_bf16, d_v_bf16, out_kv_heads,
                                                       kv_len, gate_hs, gate_rs, scale_log2e,
                                                       d_remap, d_b2s, g, stream);
        }
        return true;
    }

    constexpr int k_q_batch = 512;
    const std::size_t remap_b =
        SealSparseLayout::align256(static_cast<std::size_t>(k_q_batch) * args.top_blocks *
                                   sizeof(int32_t));
    const std::size_t overhead = SealSparseLayout::k_count_bytes + l.b2s_bytes + remap_b + 256u;
    if (scratch_bytes <= overhead + l.kv_per_slot_1h_bytes * 512u) return false;

    const std::size_t avail = scratch_bytes - overhead;
    const int max_slots = static_cast<int>(avail / (l.kv_per_slot_1h_bytes + sizeof(int32_t)));
    if (max_slots < args.top_blocks) return false;

    auto* const base = static_cast<char*>(scratch);
    std::size_t off = 0;
    auto* const d_count = reinterpret_cast<uint32_t*>(base + off);
    off += SealSparseLayout::k_count_bytes;
    auto* const d_b2s = reinterpret_cast<int32_t*>(base + off);
    off += l.b2s_bytes;
    auto* const d_remap = reinterpret_cast<int32_t*>(base + off);
    off += remap_b;
    auto* const d_s2b = reinterpret_cast<int32_t*>(base + off);
    off += SealSparseLayout::align256(static_cast<std::size_t>(max_slots) * sizeof(int32_t));
    const std::size_t half_elems = static_cast<std::size_t>(max_slots) *
                                   static_cast<std::size_t>(args.compress_ratio) * k_gqa_d;
    auto* const d_k_bf16 = reinterpret_cast<uint16_t*>(base + off);
    auto* const d_v_bf16 = d_k_bf16 + half_elems;

    for (int qb0 = 0; qb0 < args.tokens; qb0 += k_q_batch) {
        const int qb_n = std::min(k_q_batch, args.tokens - qb0);
        const int n_entries = qb_n * args.top_blocks;
        const int32_t* const sel_sub =
            args.selected_blocks + static_cast<std::size_t>(qb0) * args.top_blocks;

        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(uint32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_b2s, 0xFF,
                                   static_cast<std::size_t>(n_qsa_blocks) * sizeof(int32_t),
                                   stream));

        const unsigned rgrid = static_cast<unsigned>((n_entries + 255) / 256);
        seal_sparse_collect_kernel<<<rgrid, 256, 0, stream>>>(
            sel_sub, n_entries, 0, 0, n_qsa_blocks, max_slots, d_b2s, d_s2b, d_count);
        CUDA_CHECK(cudaGetLastError());

        seal_sparse_remap_kernel<<<rgrid, 256, 0, stream>>>(sel_sub, n_entries, n_qsa_blocks,
                                                            d_b2s, d_remap);
        CUDA_CHECK(cudaGetLastError());

        const int u_slots = std::min(n_entries, max_slots);
        const dim3 ugrid(static_cast<unsigned>((u_slots + 3) / 4),
                         static_cast<unsigned>(k_gqa_halves), 1u);

        for (int g = 0; g < args.shape.kv_heads; ++g) {
            seal_unpack_sparse_slots_kernel<Tag><<<ugrid, k_unpack_nt, 0, stream>>>(
                args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                args.v_win, args.shape.kv_heads, g, 1, kv_len, boundary, args.compress_ratio,
                max_slots, d_s2b, d_count, args.block_table, args.max_pages, d_k_bf16, d_v_bf16);
            CUDA_CHECK(cudaGetLastError());

            launch_gqa_prefill_sparse_seal_cached(args, qb0, qb_n, kv_len, gate_hs, gate_rs,
                                                  scale_log2e, d_k_bf16, d_v_bf16, d_remap, g,
                                                  stream);
        }
    }
    return true;
}

}  // namespace

bool try_gqa_prefill_seal_unpack(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                 float scale_log2e, cudaStream_t stream) {
    const std::size_t need_bytes = gqa_prefill_scratch_bytes(args.format, kv_len, args.shape);
    void* scratch_ptr = nullptr;
    if (need_bytes > 0) {
        if (args.scratch != nullptr && args.scratch_bytes >= need_bytes) {
            scratch_ptr = args.scratch;
        } else {
            scratch_ptr = seal_unpack_scratch(need_bytes, stream);
        }
    }
    if (scratch_ptr != nullptr) {
        dispatch_gqa_format(args.format, [&](auto tag) {
            if constexpr (decltype(tag)::k_is_seal) {
                run_seal_unpack_prefill<decltype(tag)>(args, kv_len, gate_hs, gate_rs, scale_log2e,
                                                       scratch_ptr, stream);
            }
        });
        return true;
    }
    if (args.selected_blocks != nullptr && args.top_blocks > 0 &&
        args.pos0 >= args.budget_tokens && args.tokens >= 8) {
        const SealSparseLayout layout = SealSparseLayout::plan(args, kv_len);
        const std::size_t want_bytes =
            std::min(layout.need_all_h_bytes, k_unpack_sparse_max_bytes);
        UnpackScratchView sp{args.scratch, args.scratch_bytes};
        if (sp.ptr == nullptr || sp.bytes < k_unpack_default_cap_bytes) {
            sp = seal_unpack_scratch_ex(k_unpack_default_cap_bytes,
                                        std::max(want_bytes, k_unpack_sparse_cap_bytes), stream);
        }
        if (sp.ptr != nullptr) {
            bool ran = false;
            dispatch_gqa_format(args.format, [&](auto tag) {
                if constexpr (decltype(tag)::k_is_seal) {
                    ran = run_seal_sparse_unpack_prefill<decltype(tag)>(
                        args, kv_len, gate_hs, gate_rs, scale_log2e, sp.ptr, sp.bytes, stream);
                }
            });
            if (ran) return true;
        }
    }
    return false;
}

}  // namespace seppia::kernels::attn::detail
