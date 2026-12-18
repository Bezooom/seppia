#pragma once

#include "kernels/common/expert_types.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#ifdef __CUDACC__
#define SEPPIA_S8TC_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_S8TC_HD inline
#endif

namespace seppia::kernels {

inline constexpr int k_moe_s8tc_tile_rows = 16;
inline constexpr int k_moe_s8tc_tile_cols = 256;
inline constexpr int k_moe_s8tc_max_cols = 8192;
inline constexpr std::size_t k_moe_s8tc_block_iq4_xs_bytes = 136;
inline constexpr std::size_t k_moe_s8tc_block_q4_k_bytes = 144;
inline constexpr std::size_t k_moe_s8tc_block_q2_k_bytes = 84;
inline constexpr std::size_t k_moe_s8tc_block_q3_k_bytes = 110;

struct alignas(8) S8tcU32x2 {
    uint32_t x;
    uint32_t y;
};
static_assert(sizeof(S8tcU32x2) == 8 && alignof(S8tcU32x2) == 8);
static_assert(std::is_trivially_copyable_v<S8tcU32x2>);

struct alignas(16) S8tcU32x4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};
static_assert(sizeof(S8tcU32x4) == 16 && alignof(S8tcU32x4) == 16);
static_assert(std::is_trivially_copyable_v<S8tcU32x4>);

// MMA m16n8k32 operand-A lane-coalesced 16x256 super-tile: lane = gid*4 + gth,
// ql[g][lane] packs sub-blocks (2*g, 2*g+1) as {sub0_row0, sub0_row1, sub1_row0, sub1_row1}
// for 16-byte coalesced LDG.E.128 (512 B/warp per load).
struct alignas(16) MoeS8tcTileIQ4_XS {
    S8tcU32x4 ql[4][32];
    S8tcU32x2 hdr[16];
};
static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * k_moe_s8tc_block_iq4_xs_bytes);
static_assert(sizeof(MoeS8tcTileIQ4_XS) == 2176u);
static_assert(alignof(MoeS8tcTileIQ4_XS) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileIQ4_XS>);

struct alignas(16) MoeS8tcTileQ4_K {
    S8tcU32x4 ql[4][32];
    S8tcU32x4 hdr[16];
};
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * k_moe_s8tc_block_q4_k_bytes);
static_assert(sizeof(MoeS8tcTileQ4_K) == 2304u);
static_assert(alignof(MoeS8tcTileQ4_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ4_K>);

struct alignas(16) MoeS8tcTileQ2_K {
    S8tcU32x4 qs[2][32];
    S8tcU32x4 sc[16];
    uint32_t dm[16];
};
static_assert(sizeof(MoeS8tcTileQ2_K) == 16u * k_moe_s8tc_block_q2_k_bytes);
static_assert(sizeof(MoeS8tcTileQ2_K) == 1344u);
static_assert(alignof(MoeS8tcTileQ2_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ2_K>);

struct alignas(16) MoeS8tcTileQ3_K {
    S8tcU32x4 qs[2][32];
    S8tcU32x4 hm[32];
    uint32_t sc[16][3];
    uint16_t d[16];
};
static_assert(sizeof(MoeS8tcTileQ3_K) == 16u * k_moe_s8tc_block_q3_k_bytes);
static_assert(sizeof(MoeS8tcTileQ3_K) == 1760u);
static_assert(alignof(MoeS8tcTileQ3_K) == 16);
static_assert(std::is_trivially_copyable_v<MoeS8tcTileQ3_K>);

SEPPIA_S8TC_HD S8tcU32x2 moe_s8tc_ql_sub(const S8tcU32x4 (&ql)[4][32], int sub, int lane) noexcept {
    const S8tcU32x4 v = ql[sub >> 1][lane];
    return (sub & 1) ? S8tcU32x2{v.z, v.w} : S8tcU32x2{v.x, v.y};
}

SEPPIA_S8TC_HD constexpr bool supports_moe_s8tc(ExpertFormat fmt, int rows, int cols) noexcept {
    return (fmt == ExpertFormat::iq4_xs || fmt == ExpertFormat::q4_k ||
            fmt == ExpertFormat::q2_k || fmt == ExpertFormat::q3_k) &&
           rows > 0 && cols > 0 && cols <= k_moe_s8tc_max_cols &&
           (rows % k_moe_s8tc_tile_rows) == 0 && (cols % k_moe_s8tc_tile_cols) == 0;
}

SEPPIA_S8TC_HD constexpr bool supports_moe_s8tc_gate_up(ExpertFormat fmt, GateUpLayout gate_up,
                                                        int inter, int hidden) noexcept {
    if (inter <= 0 || gate_up == GateUpLayout::nongated) return false;
    if (gate_up == GateUpLayout::split && (inter % k_moe_s8tc_tile_rows) != 0) return false;
    return supports_moe_s8tc(fmt, 2 * inter, hidden);
}

SEPPIA_S8TC_HD constexpr std::size_t moe_s8tc_block_bytes(ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::iq4_xs) return k_moe_s8tc_block_iq4_xs_bytes;
    if (fmt == ExpertFormat::q4_k) return k_moe_s8tc_block_q4_k_bytes;
    if (fmt == ExpertFormat::q2_k) return k_moe_s8tc_block_q2_k_bytes;
    if (fmt == ExpertFormat::q3_k) return k_moe_s8tc_block_q3_k_bytes;
    return 0;
}

SEPPIA_S8TC_HD constexpr std::size_t moe_s8tc_tile_bytes(ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::iq4_xs) return sizeof(MoeS8tcTileIQ4_XS);
    if (fmt == ExpertFormat::q4_k) return sizeof(MoeS8tcTileQ4_K);
    if (fmt == ExpertFormat::q2_k) return sizeof(MoeS8tcTileQ2_K);
    if (fmt == ExpertFormat::q3_k) return sizeof(MoeS8tcTileQ3_K);
    return 0;
}

template <ExpertFormat k_fmt>
struct MoeS8tcTileTrait;
template <>
struct MoeS8tcTileTrait<ExpertFormat::iq4_xs> {
    using Type = MoeS8tcTileIQ4_XS;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::q4_k> {
    using Type = MoeS8tcTileQ4_K;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::q2_k> {
    using Type = MoeS8tcTileQ2_K;
};
template <>
struct MoeS8tcTileTrait<ExpertFormat::q3_k> {
    using Type = MoeS8tcTileQ3_K;
};

template <ExpertFormat k_fmt>
using MoeS8tcTile = typename MoeS8tcTileTrait<k_fmt>::Type;

template <class Fn>
inline void dispatch_moe_s8tc_fmt(ExpertFormat fmt, Fn&& fn) {
    if (fmt == ExpertFormat::iq4_xs) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_xs>{});
    } else if (fmt == ExpertFormat::q4_k) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{});
    } else if (fmt == ExpertFormat::q2_k) {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::q2_k>{});
    } else {
        fn(std::integral_constant<ExpertFormat, ExpertFormat::q3_k>{});
    }
}

SEPPIA_S8TC_HD uint16_t s8tc_load_u16(const void* ptr) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

SEPPIA_S8TC_HD uint32_t s8tc_load_u32(const void* ptr) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

template <ExpertFormat k_fmt>
SEPPIA_S8TC_HD S8tcU32x2 s8tc_pack_ql(const uint8_t* blk_row0, const uint8_t* blk_row1, int sub,
                                      int gth) noexcept {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const std::size_t off =
            8u + static_cast<std::size_t>(sub) * 16u + static_cast<std::size_t>(gth) * 4u;
        return S8tcU32x2{s8tc_load_u32(blk_row0 + off), s8tc_load_u32(blk_row1 + off)};
    } else {
        const int grp = sub >> 1;
        const int shift = (sub & 1) * 4;
        const std::size_t off_lo =
            16u + static_cast<std::size_t>(grp) * 32u + static_cast<std::size_t>(gth) * 4u;
        const std::size_t off_hi = off_lo + 16u;
        const uint32_t a0 = (s8tc_load_u32(blk_row0 + off_lo) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a2 = (s8tc_load_u32(blk_row0 + off_hi) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a1 = (s8tc_load_u32(blk_row1 + off_lo) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a3 = (s8tc_load_u32(blk_row1 + off_hi) >> shift) & 0x0F0F0F0Fu;
        return S8tcU32x2{a0 | (a2 << 4), a1 | (a3 << 4)};
    }
}

template <ExpertFormat k_fmt>
SEPPIA_S8TC_HD auto s8tc_pack_hdr(const uint8_t* blk_row) noexcept {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        return S8tcU32x2{s8tc_load_u32(blk_row), s8tc_load_u32(blk_row + 4u)};
    } else {
        return S8tcU32x4{s8tc_load_u32(blk_row), s8tc_load_u32(blk_row + 4u),
                         s8tc_load_u32(blk_row + 8u), s8tc_load_u32(blk_row + 12u)};
    }
}

template <ExpertFormat k_fmt>
SEPPIA_S8TC_HD void s8tc_repack_lane(const uint8_t* strip_src, std::size_t row_bytes,
                                     std::size_t sb_off, int lane, MoeS8tcTile<k_fmt>* tile) noexcept {
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const uint8_t* b0 = strip_src + static_cast<std::size_t>(gid) * row_bytes + sb_off;
    const uint8_t* b1 = strip_src + static_cast<std::size_t>(gid + 8) * row_bytes + sb_off;
    if constexpr (k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k) {
        for (int g = 0; g < 4; ++g) {
            const S8tcU32x2 q0 = s8tc_pack_ql<k_fmt>(b0, b1, 2 * g, gth);
            const S8tcU32x2 q1 = s8tc_pack_ql<k_fmt>(b0, b1, 2 * g + 1, gth);
            tile->ql[g][lane] = S8tcU32x4{q0.x, q0.y, q1.x, q1.y};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->hdr[lane] = s8tc_pack_hdr<k_fmt>(bh);
        }
    } else if constexpr (k_fmt == ExpertFormat::q2_k) {
        for (int n = 0; n < 2; ++n) {
            const std::size_t lo = 16u + static_cast<std::size_t>(n) * 32u + static_cast<std::size_t>(gth) * 4u;
            const std::size_t hi = lo + 16u;
            tile->qs[n][lane] = S8tcU32x4{s8tc_load_u32(b0 + lo), s8tc_load_u32(b1 + lo),
                                          s8tc_load_u32(b0 + hi), s8tc_load_u32(b1 + hi)};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->sc[lane] = S8tcU32x4{s8tc_load_u32(bh), s8tc_load_u32(bh + 4u),
                                       s8tc_load_u32(bh + 8u), s8tc_load_u32(bh + 12u)};
            tile->dm[lane] = s8tc_load_u32(bh + 80u);
        }
    } else {
        for (int n = 0; n < 2; ++n) {
            const std::size_t lo = 32u + static_cast<std::size_t>(n) * 32u + static_cast<std::size_t>(gth) * 4u;
            const std::size_t hi = lo + 16u;
            tile->qs[n][lane] = S8tcU32x4{s8tc_load_u32(b0 + lo), s8tc_load_u32(b1 + lo),
                                          s8tc_load_u32(b0 + hi), s8tc_load_u32(b1 + hi)};
        }
        const std::size_t hlo = static_cast<std::size_t>(gth) * 4u;
        const std::size_t hhi = hlo + 16u;
        tile->hm[lane] = S8tcU32x4{s8tc_load_u32(b0 + hlo), s8tc_load_u32(b1 + hlo),
                                   s8tc_load_u32(b0 + hhi), s8tc_load_u32(b1 + hhi)};
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->sc[lane][0] = s8tc_load_u32(bh + 96u);
            tile->sc[lane][1] = s8tc_load_u32(bh + 100u);
            tile->sc[lane][2] = s8tc_load_u32(bh + 104u);
            tile->d[lane] = s8tc_load_u16(bh + 108u);
        }
    }
}

}  // namespace seppia::kernels

#undef SEPPIA_S8TC_HD
