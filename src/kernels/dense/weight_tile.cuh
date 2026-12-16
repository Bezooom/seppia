#pragma once

#include "core/check.h"
#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/quant_decode.cuh"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace seppia::kernels::dense {

namespace detail {

__device__ __forceinline__ void pack_f32x8_to_bf16x2(const float (&w)[8],
                                                     uint32_t (&out_bf16x2)[4]) {
    out_bf16x2[0] = pack_bf16x2(w[0], w[1]);
    out_bf16x2[1] = pack_bf16x2(w[2], w[3]);
    out_bf16x2[2] = pack_bf16x2(w[4], w[5]);
    out_bf16x2[3] = pack_bf16x2(w[6], w[7]);
}

__device__ __forceinline__ float dot_f32x8_bf16x2(const float (&w)[8],
                                                  const uint32_t (&x_bf16x2)[4]) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = fmaf(w[2 * i + 0], bf16_lo_to_f32(x_bf16x2[i]), acc);
        acc = fmaf(w[2 * i + 1], bf16_hi_to_f32(x_bf16x2[i]), acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_bf16x2_bf16x2(const uint32_t (&w_bf16x2)[4],
                                                   const uint32_t (&x_bf16x2)[4]) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf16_lo_to_f32(w_bf16x2[i]), bf16_lo_to_f32(x_bf16x2[i]), acc);
        acc = fmaf(bf16_hi_to_f32(w_bf16x2[i]), bf16_hi_to_f32(x_bf16x2[i]), acc);
    }
    return acc;
}

// Bit-places E4M3 into BF16 (val * 2^-120, subnormals preserved); FMA by 2^120 (+ -0.0) is exact.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_perm(uint32_t word, uint32_t perm) {
    const uint32_t w = __byte_perm(word, 0u, perm);
    const uint32_t b = ((w << 4) & 0x07F007F0u) | ((w << 8) & 0x80008000u);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(b), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ uint32_t e4m3_lo_to_bf16x2(uint32_t word) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    return fp8x::e4m3x2_to_bf16x2(word & 0xFFFFu);
#else
    return e4m3x2_to_bf16x2_perm(word, 0x4140u);
#endif
}

__device__ __forceinline__ uint32_t e4m3_hi_to_bf16x2(uint32_t word) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    return fp8x::e4m3x2_to_bf16x2(word >> 16);
#else
    return e4m3x2_to_bf16x2_perm(word, 0x4342u);
#endif
}

}  // namespace detail

template <class MapFn>
__device__ __forceinline__ void decode8_nibble_half(const uint8_t* qs, int rem, float scale,
                                                    MapFn&& map, float (&out)[8]) {
    const bool hi = rem >= 16;
    const uint8_t* q = qs + (hi ? (rem - 16) : rem);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t b = __ldg(q + i);
        const uint8_t nib = hi ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
        out[i] = map(nib) * scale;
    }
}

template <class Block>
__device__ __forceinline__ const uint8_t* block_ptr(const weights::Dense& w, int phys_row,
                                                    int block_idx, int block_k) {
    const std::size_t idx =
        static_cast<std::size_t>(phys_row) * (w.cols / block_k) + block_idx;
    return static_cast<const uint8_t*>(w.data) + idx * sizeof(Block);
}

template <class Derived, int BlockK>
struct BlockTileBase {
    static constexpr int k_block_k = BlockK;
    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }
    template <class State>
    __device__ __forceinline__ static void decode8(const State& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        float w[8];
        Derived::decode8_f32(st, sub_k, w);
        detail::pack_f32x8_to_bf16x2(w, out_bf16x2);
    }
    template <class State>
    __device__ __forceinline__ static float dot8(const State& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        Derived::decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <weights::DenseFormat Fmt>
struct WeightTile;

template <>
struct WeightTile<weights::DenseFormat::bf16> {
    static constexpr int k_block_k = 8;

    struct BlockState {
        uint4 raw;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense&, int) {
        return 1.0f;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const auto* base = static_cast<const uint16_t*>(w.data);
        const std::size_t off = static_cast<std::size_t>(phys_row) * w.cols +
                                static_cast<std::size_t>(block_idx) * 8;
        return BlockState{__ldg(reinterpret_cast<const uint4*>(base + off))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        (void)sub_k;
        unpack_bf16x8(st.raw, out);
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        (void)sub_k;
        out_bf16x2[0] = st.raw.x;
        out_bf16x2[1] = st.raw.y;
        out_bf16x2[2] = st.raw.z;
        out_bf16x2[3] = st.raw.w;
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        (void)sub_k;
        const uint32_t wv[4] = {st.raw.x, st.raw.y, st.raw.z, st.raw.w};
        return detail::dot_bf16x2_bf16x2(wv, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::fp8> {
    static constexpr int k_block_k = 16;

    struct BlockState {
        uint4 raw;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense& w, int phys_row) {
        return __ldg(static_cast<const float*>(w.scales) + phys_row);
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const auto* base = static_cast<const uint8_t*>(w.data);
        const std::size_t off = static_cast<std::size_t>(phys_row) * w.cols +
                                static_cast<std::size_t>(block_idx) * 16;
        return BlockState{__ldg(reinterpret_cast<const uint4*>(base + off))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const uint32_t w0 = sub_k == 0 ? st.raw.x : st.raw.z;
        const uint32_t w1 = sub_k == 0 ? st.raw.y : st.raw.w;
        fp8x::unpack_e4m3x4(w0, out + 0);
        fp8x::unpack_e4m3x4(w1, out + 4);
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        const uint32_t w0 = sub_k == 0 ? st.raw.x : st.raw.z;
        const uint32_t w1 = sub_k == 0 ? st.raw.y : st.raw.w;
        out_bf16x2[0] = detail::e4m3_lo_to_bf16x2(w0);
        out_bf16x2[1] = detail::e4m3_hi_to_bf16x2(w0);
        out_bf16x2[2] = detail::e4m3_lo_to_bf16x2(w1);
        out_bf16x2[3] = detail::e4m3_hi_to_bf16x2(w1);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        float w[8];
        decode8_f32(st, sub_k, w);
        return detail::dot_f32x8_bf16x2(w, x_bf16x2);
    }
};

template <>
struct WeightTile<weights::DenseFormat::int8> {
    static constexpr int k_block_k = 16;

    struct BlockState {
        uint4 raw;
    };

    __device__ __forceinline__ static float load_row_scale(const weights::Dense& w, int phys_row) {
        return __ldg(static_cast<const float*>(w.scales) + phys_row) * k_int8_sm_unit;
    }

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const auto* base = static_cast<const uint8_t*>(w.data);
        const std::size_t off = static_cast<std::size_t>(phys_row) * w.cols +
                                static_cast<std::size_t>(block_idx) * 16;
        return BlockState{__ldg(reinterpret_cast<const uint4*>(base + off))};
    }

    __device__ __forceinline__ static void decode8(const BlockState& st, int sub_k,
                                                   uint32_t (&out_bf16x2)[4]) {
        const uint32_t w0 = sub_k == 0 ? st.raw.x : st.raw.z;
        const uint32_t w1 = sub_k == 0 ? st.raw.y : st.raw.w;
        out_bf16x2[0] = i8_sm_lo_to_bf16x2(w0);
        out_bf16x2[1] = i8_sm_hi_to_bf16x2(w0);
        out_bf16x2[2] = i8_sm_lo_to_bf16x2(w1);
        out_bf16x2[3] = i8_sm_hi_to_bf16x2(w1);
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        uint32_t bf[4];
        decode8(st, sub_k, bf);
        unpack_bf16x8(make_uint4(bf[0], bf[1], bf[2], bf[3]), out);
    }

    __device__ __forceinline__ static float dot8(const BlockState& st, int sub_k,
                                                 const uint32_t (&x_bf16x2)[4]) {
        uint32_t bf[4];
        decode8(st, sub_k, bf);
        return detail::dot_bf16x2_bf16x2(bf, x_bf16x2);
    }
};

// GPTQ INT4 (group_elems == 128): byte-only loads for packed 4-bit zeros handle odd ceil_div(groups, 2) row strides.
template <>
struct WeightTile<weights::DenseFormat::int4>
    : BlockTileBase<WeightTile<weights::DenseFormat::int4>, 128> {

    struct BlockState {
        const uint32_t* words;
        float scale;
        float neg_zero_scale;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const int num_groups = w.cols / 128;
        const auto* qwords = static_cast<const uint32_t*>(w.data);
        const auto* scales_h = static_cast<const uint16_t*>(w.scales);
        const float scale = quant_f16_to_f32(
            __ldg(scales_h + static_cast<std::size_t>(phys_row) * num_groups + block_idx));
        float zero = 8.0f;
        if (w.zeros != nullptr) {
            const auto* zbytes = static_cast<const uint8_t*>(w.zeros);
            const std::size_t zstride = static_cast<std::size_t>((num_groups + 1) / 2);
            const uint8_t zb = __ldg(zbytes + static_cast<std::size_t>(phys_row) * zstride +
                                     static_cast<std::size_t>(block_idx >> 1));
            const uint8_t zn = (block_idx & 1) ? static_cast<uint8_t>(zb >> 4)
                                               : static_cast<uint8_t>(zb & 0x0Fu);
            zero = static_cast<float>(zn);
        }
        const std::size_t word_off = static_cast<std::size_t>(phys_row) * (w.cols / 8) +
                                     static_cast<std::size_t>(block_idx) * 16;
        return BlockState{qwords + word_off, scale, -zero * scale};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const uint32_t word = __ldg(st.words + (sub_k >> 3));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = (word >> (4 * i)) & 0x0Fu;
            out[i] = fmaf(static_cast<float>(q), st.scale, st.neg_zero_scale);
        }
    }
};

template <>
struct WeightTile<weights::DenseFormat::q4_0>
    : BlockTileBase<WeightTile<weights::DenseFormat::q4_0>, k_qk_q4_0> {

    struct BlockState {
        const uint8_t* qs;
        float d;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const uint8_t* ptr = block_ptr<BlockQ4_0>(w, phys_row, block_idx, k_block_k);
        return BlockState{ptr + 2, quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        decode8_nibble_half(st.qs, sub_k, st.d,
                            [](uint8_t nib) { return static_cast<float>(static_cast<int>(nib) - 8); },
                            out);
    }
};

template <>
struct WeightTile<weights::DenseFormat::q5_0>
    : BlockTileBase<WeightTile<weights::DenseFormat::q5_0>, k_qk_q5_0> {

    struct BlockState {
        const uint8_t* qs;
        uint32_t qh;
        float d;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const uint8_t* ptr = block_ptr<BlockQ5_0>(w, phys_row, block_idx, k_block_k);
        return BlockState{ptr + 6, load_u32_unaligned(ptr + 2),
                          quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const bool hi = sub_k >= 16;
        const int base = hi ? (sub_k - 16) : sub_k;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = base + i;
            const uint8_t b = __ldg(st.qs + j);
            const uint8_t xh = hi ? static_cast<uint8_t>((st.qh >> (j + 12)) & 0x10u)
                                  : static_cast<uint8_t>(((st.qh >> j) << 4) & 0x10u);
            const uint8_t nib = hi ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
            out[i] = static_cast<float>(static_cast<int>(nib | xh) - 16) * st.d;
        }
    }
};

template <>
struct WeightTile<weights::DenseFormat::q8_0>
    : BlockTileBase<WeightTile<weights::DenseFormat::q8_0>, k_qk_q8_0> {

    struct BlockState {
        const int8_t* qs;
        float d;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        if (w.scales != nullptr) {
            const std::size_t idx =
                static_cast<std::size_t>(phys_row) * (w.cols / k_block_k) + block_idx;
            return BlockState{static_cast<const int8_t*>(w.data) + idx * 32,
                              quant_f16_to_f32(__ldg(static_cast<const uint16_t*>(w.scales) + idx))};
        }
        const uint8_t* ptr = block_ptr<BlockQ8_0>(w, phys_row, block_idx, k_block_k);
        return BlockState{reinterpret_cast<const int8_t*>(ptr + 2),
                          quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<float>(__ldg(st.qs + sub_k + i)) * st.d;
        }
    }
};

template <>
struct WeightTile<weights::DenseFormat::q2_k>
    : BlockTileBase<WeightTile<weights::DenseFormat::q2_k>, k_qk_q2_k> {

    struct BlockState {
        const uint8_t* blk;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        return BlockState{block_ptr<BlockQ2_K>(w, phys_row, block_idx, k_block_k)};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int half128 = sub_k >> 7;
        const int shift = 2 * ((sub_k >> 5) & 3);
        const uint8_t sc = __ldg(st.blk + (sub_k >> 4));
        const bool aligned4 = (reinterpret_cast<std::uintptr_t>(st.blk) & 3u) == 0u;
        const uint32_t dm = aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(st.blk + 80))
                                     : load_u32_unaligned(st.blk + 80);
        const float ds =
            quant_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu)) * static_cast<float>(sc & 0x0Fu);
        const float ms =
            quant_f16_to_f32(static_cast<uint16_t>(dm >> 16)) * static_cast<float>(sc >> 4);
        const uint8_t* q = st.blk + 16 + half128 * 32 + (sub_k & 31);
        const uint32_t w0 = aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(q))
                                     : load_u32_unaligned(q);
        const uint32_t w1 = aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(q + 4))
                                     : load_u32_unaligned(q + 4);
        const uint32_t q0 = (w0 >> shift) & 0x03030303u;
        const uint32_t q1 = (w1 >> shift) & 0x03030303u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i] = fmaf(ds, static_cast<float>((q0 >> (8 * i)) & 3u), -ms);
            out[i + 4] = fmaf(ds, static_cast<float>((q1 >> (8 * i)) & 3u), -ms);
        }
    }
};

template <>
struct WeightTile<weights::DenseFormat::q3_k>
    : BlockTileBase<WeightTile<weights::DenseFormat::q3_k>, k_qk_q3_k> {

    struct BlockState {
        const uint8_t* blk;
        float d;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const uint8_t* ptr = block_ptr<BlockQ3_K>(w, phys_row, block_idx, k_block_k);
        return BlockState{ptr, quant_f16_to_f32(load_u16_unaligned(ptr + 108))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int half128 = sub_k >> 7;
        const int sb = sub_k >> 5;
        const int shift = 2 * (sb & 3);
        const uint8_t m_bit = static_cast<uint8_t>(1u << sb);
        const int l0 = sub_k & 31;
        const float ds = st.d * static_cast<float>(q3_k_scale_at(st.blk + 96, sub_k >> 4));
        const uint8_t* q = st.blk + 32 + half128 * 32 + l0;
        const uint8_t* hm = st.blk + l0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v =
                static_cast<int>((__ldg(q + i) >> shift) & 3u) - ((__ldg(hm + i) & m_bit) ? 0 : 4);
            out[i] = ds * static_cast<float>(v);
        }
    }
};

template <>
struct WeightTile<weights::DenseFormat::q4_k>
    : BlockTileBase<WeightTile<weights::DenseFormat::q4_k>, k_qk_q4_k> {

    struct BlockState {
        const uint8_t* qs;
        const uint8_t* scales;
        float d;
        float dmin;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const uint8_t* ptr = block_ptr<BlockQ4_K>(w, phys_row, block_idx, k_block_k);
        return BlockState{ptr + 16, ptr + 4, quant_f16_to_f32(load_u16_unaligned(ptr)),
                          quant_f16_to_f32(load_u16_unaligned(ptr + 2))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int chunk64 = sub_k >> 6;
        const int half32 = (sub_k >> 5) & 1;
        const int off32 = sub_k & 31;
        uint8_t sc = 0;
        uint8_t m = 0;
        decode_k4_scale_min(chunk64 * 2 + half32, st.scales, sc, m);
        const float ds = st.d * static_cast<float>(sc);
        const float ms = st.dmin * static_cast<float>(m);
        const uint8_t* q = st.qs + chunk64 * 32 + off32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(q + i);
            const uint8_t nib = half32 ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
            out[i] = ds * static_cast<float>(nib) - ms;
        }
    }
};

template <>
struct WeightTile<weights::DenseFormat::q5_k>
    : BlockTileBase<WeightTile<weights::DenseFormat::q5_k>, k_qk_q5_k> {

    struct BlockState {
        const uint8_t* qh;
        const uint8_t* qs;
        const uint8_t* scales;
        float d;
        float dmin;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const uint8_t* ptr = block_ptr<BlockQ5_K>(w, phys_row, block_idx, k_block_k);
        return BlockState{ptr + 16, ptr + 48, ptr + 4, quant_f16_to_f32(load_u16_unaligned(ptr)),
                          quant_f16_to_f32(load_u16_unaligned(ptr + 2))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int chunk64 = sub_k >> 6;
        const int half32 = (sub_k >> 5) & 1;
        const int off32 = sub_k & 31;
        uint8_t sc = 0;
        uint8_t m = 0;
        decode_k4_scale_min(chunk64 * 2 + half32, st.scales, sc, m);
        const float ds = st.d * static_cast<float>(sc);
        const float ms = st.dmin * static_cast<float>(m);
        const uint8_t ubit = static_cast<uint8_t>(1u << (chunk64 * 2 + half32));
        const uint8_t* ql = st.qs + chunk64 * 32 + off32;
        const uint8_t* qh = st.qh + off32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = __ldg(ql + i);
            const int lo = half32 ? static_cast<int>(b >> 4) : static_cast<int>(b & 0x0Fu);
            const int hi = (__ldg(qh + i) & ubit) ? 16 : 0;
            out[i] = ds * static_cast<float>(lo + hi) - ms;
        }
    }
};

template <>
struct WeightTile<weights::DenseFormat::q6_k>
    : BlockTileBase<WeightTile<weights::DenseFormat::q6_k>, k_qk_q6_k> {

    struct BlockState {
        const uint8_t* blk;
        float d;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const uint8_t* ptr = block_ptr<BlockQ6_K>(w, phys_row, block_idx, k_block_k);
        return BlockState{ptr, quant_f16_to_f32(load_u16_unaligned(ptr + 208))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int half128 = sub_k >> 7;
        const int quad32 = (sub_k >> 5) & 3;
        const int l0 = sub_k & 31;
        const uint8_t* ql = st.blk + half128 * 64 + ((quad32 & 1) ? 32 : 0) + l0;
        const uint8_t* qh = st.blk + 128 + half128 * 32 + l0;
        const auto* sc_ptr = reinterpret_cast<const int8_t*>(st.blk + 192) + half128 * 8;
        const int is = l0 >> 4;
        const float ds = st.d * static_cast<float>(__ldg(sc_ptr + is + 2 * quad32));
        const int qh_shift = 2 * quad32;
        const bool hi_nib = quad32 >= 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t lb = __ldg(ql + i);
            const uint8_t low4 = hi_nib ? static_cast<uint8_t>(lb >> 4) : static_cast<uint8_t>(lb & 0x0Fu);
            const uint8_t hi2 = static_cast<uint8_t>((__ldg(qh + i) >> qh_shift) & 3u);
            const int q = static_cast<int>(low4 | (hi2 << 4)) - 32;
            out[i] = ds * static_cast<float>(q);
        }
    }
};

template <>
struct WeightTile<weights::DenseFormat::iq4_nl>
    : BlockTileBase<WeightTile<weights::DenseFormat::iq4_nl>, k_qk_iq4_nl> {

    struct BlockState {
        const uint8_t* qs;
        float d;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const uint8_t* ptr = block_ptr<BlockIQ4_NL>(w, phys_row, block_idx, k_block_k);
        return BlockState{ptr + 2, quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        decode8_nibble_half(st.qs, sub_k, st.d,
                            [](uint8_t nib) { return static_cast<float>(iq4nl_value(nib)); }, out);
    }
};

template <>
struct WeightTile<weights::DenseFormat::iq4_xs>
    : BlockTileBase<WeightTile<weights::DenseFormat::iq4_xs>, k_qk_iq4_xs> {

    struct BlockState {
        const uint8_t* qs;
        uint32_t scales_l;
        uint16_t scales_h;
        float d;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const uint8_t* ptr = block_ptr<BlockIQ4_XS>(w, phys_row, block_idx, k_block_k);
        return BlockState{ptr + 8, load_u32_unaligned(ptr + 4), load_u16_unaligned(ptr + 2),
                          quant_f16_to_f32(load_u16_unaligned(ptr))};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const int ib = sub_k >> 5;
        const int rem = sub_k & 31;
        const int ls = static_cast<int>(((st.scales_l >> (4 * ib)) & 0x0Fu) |
                                        (((st.scales_h >> (2 * ib)) & 3u) << 4));
        const float dl = st.d * static_cast<float>(ls - 32);
        decode8_nibble_half(st.qs + ib * 16, rem, dl,
                            [](uint8_t nib) { return static_cast<float>(iq4nl_value(nib)); }, out);
    }
};

template <>
struct WeightTile<weights::DenseFormat::mxfp4>
    : BlockTileBase<WeightTile<weights::DenseFormat::mxfp4>, k_qk_mxfp4> {

    struct BlockState {
        const uint8_t* blk;
        const uint8_t* row_end;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(w.cols / k_block_k) * sizeof(BlockMXFP4);
        const uint8_t* row_ptr =
            static_cast<const uint8_t*>(w.data) + static_cast<std::size_t>(phys_row) * row_bytes;
        return BlockState{row_ptr + static_cast<std::size_t>(block_idx) * sizeof(BlockMXFP4),
                          row_ptr + row_bytes};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        qdec::decode8_mxfp4_safe(st.blk, st.row_end, sub_k, out);
    }
};

template <class Block, int BlockK, void (*DecodeFn)(const uint8_t*, int, float (&)[8])>
struct QdecWeightTile : BlockTileBase<QdecWeightTile<Block, BlockK, DecodeFn>, BlockK> {
    struct BlockState {
        const uint8_t* blk;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        return BlockState{block_ptr<Block>(w, phys_row, block_idx, BlockK)};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        DecodeFn(st.blk, sub_k, out);
    }
};

template <>
struct WeightTile<weights::DenseFormat::q4_1>
    : QdecWeightTile<BlockQ4_1, k_qk_q4_1, qdec::decode8_q4_1> {};
template <>
struct WeightTile<weights::DenseFormat::q5_1>
    : QdecWeightTile<BlockQ5_1, k_qk_q5_1, qdec::decode8_q5_1> {};
template <>
struct WeightTile<weights::DenseFormat::q2_0>
    : QdecWeightTile<BlockQ2_0, k_qk_q2_0, qdec::decode8_q2_0> {};
template <>
struct WeightTile<weights::DenseFormat::iq1_s>
    : QdecWeightTile<BlockIQ1_S, k_qk_iq1_s, qdec::decode8_iq1_s> {};
template <>
struct WeightTile<weights::DenseFormat::iq1_m>
    : QdecWeightTile<BlockIQ1_M, k_qk_iq1_m, qdec::decode8_iq1_m> {};
template <>
struct WeightTile<weights::DenseFormat::iq2_xxs>
    : QdecWeightTile<BlockIQ2_XXS, k_qk_iq2_xxs, qdec::decode8_iq2_xxs> {};
template <>
struct WeightTile<weights::DenseFormat::iq2_xs>
    : QdecWeightTile<BlockIQ2_XS, k_qk_iq2_xs, qdec::decode8_iq2_xs> {};
template <>
struct WeightTile<weights::DenseFormat::iq2_s>
    : QdecWeightTile<BlockIQ2_S, k_qk_iq2_s, qdec::decode8_iq2_s> {};
template <>
struct WeightTile<weights::DenseFormat::iq3_xxs>
    : QdecWeightTile<BlockIQ3_XXS, k_qk_iq3_xxs, qdec::decode8_iq3_xxs> {};
template <>
struct WeightTile<weights::DenseFormat::iq3_s>
    : QdecWeightTile<BlockIQ3_S, k_qk_iq3_s, qdec::decode8_iq3_s> {};

template <bool k_block32>
struct Mxfp8WeightTile : BlockTileBase<Mxfp8WeightTile<k_block32>, 8> {
    struct BlockState {
        uint2 raw;
        float scale;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t col = static_cast<std::size_t>(block_idx) * 8u;
        const auto* base = static_cast<const uint8_t*>(w.data);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
            base + static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(w.cols) + col));
        const std::size_t sc_cols = static_cast<std::size_t>((w.cols + 31) >> 5);
        const std::size_t sc_row =
            k_block32 ? static_cast<std::size_t>(phys_row >> 5) : static_cast<std::size_t>(phys_row);
        const uint8_t sc_byte =
            __ldg(static_cast<const uint8_t*>(w.scales) + sc_row * sc_cols + (col >> 5));
        return BlockState{raw, seppia::ue8m0_to_f32(sc_byte)};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int,
                                                       float (&out)[8]) {
        fp8x::unpack_e4m3x4(st.raw.x, out + 0);
        fp8x::unpack_e4m3x4(st.raw.y, out + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] *= st.scale;
    }
};

template <>
struct WeightTile<weights::DenseFormat::mxfp8> : Mxfp8WeightTile<false> {};

template <>
struct WeightTile<weights::DenseFormat::mxfp8_block32> : Mxfp8WeightTile<true> {};

template <>
struct WeightTile<weights::DenseFormat::fp8_block>
    : BlockTileBase<WeightTile<weights::DenseFormat::fp8_block>, 8> {
    struct BlockState {
        uint2 raw;
        float scale;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const std::size_t col = static_cast<std::size_t>(block_idx) * 8u;
        const auto* base = static_cast<const uint8_t*>(w.data);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
            base + static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(w.cols) + col));
        const std::size_t sc_cols = static_cast<std::size_t>((w.cols + 127) >> 7);
        const float sc = __ldg(static_cast<const float*>(w.scales) +
                               static_cast<std::size_t>(phys_row >> 7) * sc_cols + (col >> 7));
        return BlockState{raw, sc};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int,
                                                       float (&out)[8]) {
        fp8x::unpack_e4m3x4(st.raw.x, out + 0);
        fp8x::unpack_e4m3x4(st.raw.y, out + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] *= st.scale;
    }
};

template <>
struct WeightTile<weights::DenseFormat::nvfp4>
    : BlockTileBase<WeightTile<weights::DenseFormat::nvfp4>, 16> {
    struct BlockState {
        uint2 raw;
        float scale;
    };

    __device__ __forceinline__ static BlockState load_block(const weights::Dense& w, int phys_row,
                                                            int block_idx) {
        const auto* base = static_cast<const uint8_t*>(w.data);
        const std::size_t off =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(w.cols >> 1) +
            static_cast<std::size_t>(block_idx) * 8u;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + off));
        const uint8_t sc_byte = __ldg(
            static_cast<const uint8_t*>(w.scales) +
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(w.cols >> 4) +
            static_cast<std::size_t>(block_idx));
        return BlockState{raw, fp8x::e4m3_pos_to_f32(sc_byte & 0x7Fu) * w.global_scale * 0.5f};
    }

    __device__ __forceinline__ static void decode8_f32(const BlockState& st, int sub_k,
                                                       float (&out)[8]) {
        const uint32_t word = (sub_k == 0) ? st.raw.x : st.raw.y;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t byte = static_cast<uint8_t>((word >> (8 * i)) & 0xFFu);
            out[2 * i + 0] = static_cast<float>(mxfp4_value(byte & 0x0Fu)) * st.scale;
            out[2 * i + 1] = static_cast<float>(mxfp4_value(byte >> 4)) * st.scale;
        }
    }
};

template <class Fn>
void dispatch_quant_format(weights::DenseFormat fmt, const char* err, Fn&& fn) {
    using F = weights::DenseFormat;
    switch (fmt) {
        case F::int4:   fn(std::integral_constant<F, F::int4>{}); break;
        case F::q4_0:   fn(std::integral_constant<F, F::q4_0>{}); break;
        case F::q5_0:   fn(std::integral_constant<F, F::q5_0>{}); break;
        case F::q8_0:   fn(std::integral_constant<F, F::q8_0>{}); break;
        case F::q2_k:   fn(std::integral_constant<F, F::q2_k>{}); break;
        case F::q3_k:   fn(std::integral_constant<F, F::q3_k>{}); break;
        case F::q4_k:   fn(std::integral_constant<F, F::q4_k>{}); break;
        case F::q5_k:   fn(std::integral_constant<F, F::q5_k>{}); break;
        case F::q6_k:   fn(std::integral_constant<F, F::q6_k>{}); break;
        case F::iq4_nl:  fn(std::integral_constant<F, F::iq4_nl>{}); break;
        case F::iq4_xs:  fn(std::integral_constant<F, F::iq4_xs>{}); break;
        case F::mxfp4:   fn(std::integral_constant<F, F::mxfp4>{}); break;
        case F::q4_1:    fn(std::integral_constant<F, F::q4_1>{}); break;
        case F::q5_1:    fn(std::integral_constant<F, F::q5_1>{}); break;
        case F::q2_0:    fn(std::integral_constant<F, F::q2_0>{}); break;
        case F::iq1_s:   fn(std::integral_constant<F, F::iq1_s>{}); break;
        case F::iq1_m:   fn(std::integral_constant<F, F::iq1_m>{}); break;
        case F::iq2_xxs: fn(std::integral_constant<F, F::iq2_xxs>{}); break;
        case F::iq2_xs:  fn(std::integral_constant<F, F::iq2_xs>{}); break;
        case F::iq2_s:   fn(std::integral_constant<F, F::iq2_s>{}); break;
        case F::iq3_xxs: fn(std::integral_constant<F, F::iq3_xxs>{}); break;
        case F::iq3_s:   fn(std::integral_constant<F, F::iq3_s>{}); break;
        default: SEPPIA_CHECK(false, err);
    }
}

template <class Fn>
void dispatch_dense_format(weights::DenseFormat fmt, const char* err, Fn&& fn) {
    using F = weights::DenseFormat;
    switch (fmt) {
        case F::bf16: fn(std::integral_constant<F, F::bf16>{}); break;
        case F::fp8:  fn(std::integral_constant<F, F::fp8>{}); break;
        case F::int8: fn(std::integral_constant<F, F::int8>{}); break;
        default: dispatch_quant_format(fmt, err, std::forward<Fn>(fn)); break;
    }
}

}  // namespace seppia::kernels::dense
