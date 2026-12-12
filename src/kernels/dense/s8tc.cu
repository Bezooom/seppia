#include "kernels/dense/s8tc_tiles.cuh"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/perf.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

bool pdl_active() {
    static std::atomic<uint32_t> probed{0};
    static std::atomic<uint32_t> enabled{0};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 32) return false;
    const uint32_t bit = 1u << static_cast<unsigned>(dev);
    if ((probed.load(std::memory_order_acquire) & bit) == 0u) {
        int cc_major = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
        if (cc_major >= 9) enabled.fetch_or(bit, std::memory_order_relaxed);
        probed.fetch_or(bit, std::memory_order_release);
    }
    return (enabled.load(std::memory_order_relaxed) & bit) != 0u;
}

constexpr int k_mix_max_qblks = 128;
constexpr int k_mix_max_splits = 4;

struct MixSplitScratch {
    float* partial = nullptr;
    uint32_t* done = nullptr;
};

MixSplitScratch ensure_mix_split_scratch(cudaStream_t stream, bool allow_alloc) {
    constexpr std::size_t k_partial_bytes =
        static_cast<std::size_t>(k_mix_max_qblks) * k_mix_max_splits * 32u * sizeof(float);
    constexpr std::size_t k_done_bytes = static_cast<std::size_t>(k_mix_max_qblks) * sizeof(uint32_t);
    static std::mutex mu;
    static std::array<cuda::DeviceBuffer, 16> bufs;
    static std::array<std::atomic<std::byte*>, 16> ptrs{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= static_cast<int>(bufs.size())) return {};
    const auto d = static_cast<std::size_t>(dev);
    std::byte* base = ptrs[d].load(std::memory_order_acquire);
    if (base == nullptr) {
        if (!allow_alloc) return {};
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st != cudaStreamCaptureStatusNone) {
            return {};
        }
        std::lock_guard<std::mutex> lock(mu);
        base = ptrs[d].load(std::memory_order_relaxed);
        if (base == nullptr) {
            bufs[d] = cuda::DeviceBuffer(k_partial_bytes + k_done_bytes);
            base = static_cast<std::byte*>(bufs[d].data());
            CUDA_CHECK(cudaMemsetAsync(base + k_partial_bytes, 0, k_done_bytes, stream));
            ptrs[d].store(base, std::memory_order_release);
        }
    }
    return MixSplitScratch{reinterpret_cast<float*>(base),
                           reinterpret_cast<uint32_t*>(base + k_partial_bytes)};
}

__device__ __forceinline__ int32_t ld_q8_word(const int32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_i32(p);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float2 ld_q8_ds(const float2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float2 v;
    asm volatile("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float ld_xn_f32(const __nv_bfloat16* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned short bits;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(bits) : "l"(p) : "memory");
    return __bfloat162float(__ushort_as_bfloat16(bits));
#else
    return __bfloat162float(__ldg(p));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint4 ld_s8tc_u4(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return l2::ld_stream<E>(ptr, pol);
#else
    (void)pol;
    if constexpr (E == l2::Evict::none) return __ldg(static_cast<const uint4*>(ptr));
    else return __ldcs(static_cast<const uint4*>(ptr));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint2 ld_s8tc_u2(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return l2::ld_stream_u2<E>(ptr, pol);
#else
    (void)pol;
    if constexpr (E == l2::Evict::none) return __ldg(static_cast<const uint2*>(ptr));
    else return __ldcs(static_cast<const uint2*>(ptr));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint32_t ld_s8tc_u32(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return l2::ld_stream_u32<E>(ptr, pol);
#else
    (void)pol;
    if constexpr (E == l2::Evict::none) return __ldg(static_cast<const uint32_t*>(ptr));
    else return __ldcs(static_cast<const uint32_t*>(ptr));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint16_t ld_s8tc_u16(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return l2::ld_stream_u16<E>(ptr, pol);
#else
    (void)pol;
    if constexpr (E == l2::Evict::none) return __ldg(static_cast<const uint16_t*>(ptr));
    else return __ldcs(static_cast<const uint16_t*>(ptr));
#endif
}

template <weights::DenseFormat Fmt>
struct RawTile;

template <>
struct RawTile<weights::DenseFormat::q4_0> {
    uint2 ql;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q5_0> {
    uint2 ql;
    uint16_t qh;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q8_0> {
    uint4 q;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q4_k> {
    uint2 ql;
    __half2 dm0;
    __half2 dm1;
};

template <>
struct RawTile<weights::DenseFormat::q5_k> {
    uint2 ql;
    uint16_t qh;
    __half2 dm0;
    __half2 dm1;
};

template <>
struct RawTile<weights::DenseFormat::q6_k> {
    uint2 ql;
    uint32_t qh;
    __half2 sc0;
    __half2 sc1;
};

template <>
struct RawTile<weights::DenseFormat::iq4_nl> {
    uint2 ql;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::iq4_xs> {
    uint2 ql;
    float d0;
    float d1;
};

template <weights::DenseFormat Fmt, l2::Evict Evict>
__device__ __forceinline__ RawTile<Fmt> fetch_raw_tile(const void* __restrict__ tile_ptr, int lane,
                                                       int gid, uint64_t wpol) {
    RawTile<Fmt> rt{};
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const auto* t = static_cast<const detail::S8tcTileQ4_0*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const auto* t = static_cast<const detail::S8tcTileQ5_0*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u16<Evict>(&t->qh[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const auto* t = static_cast<const detail::S8tcTileQ8_0*>(tile_ptr);
        rt.q = ld_s8tc_u4<Evict>(&t->q[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const auto* t = static_cast<const detail::S8tcTileQ4_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.dm0 = __ldg(&t->dm[gid]);
        rt.dm1 = __ldg(&t->dm[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const auto* t = static_cast<const detail::S8tcTileQ5_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u16<Evict>(&t->qh[lane], wpol);
        rt.dm0 = __ldg(&t->dm[gid]);
        rt.dm1 = __ldg(&t->dm[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const auto* t = static_cast<const detail::S8tcTileQ6_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u32<Evict>(&t->qh[lane], wpol);
        rt.sc0 = __ldg(&t->sc[gid]);
        rt.sc1 = __ldg(&t->sc[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const auto* t = static_cast<const detail::S8tcTileIQ4_NL*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const auto* t = static_cast<const detail::S8tcTileIQ4_XS*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    }
    return rt;
}

template <weights::DenseFormat Fmt, int BT, bool IsM1 = false>
__device__ __forceinline__ void mma_raw_tile_step(const RawTile<Fmt>& rt,
                                                  const int32_t* __restrict__ q8_qs,
                                                  const float2* __restrict__ q8_ds, int nblocks,
                                                  int blk, int loc_m, int gid, int gth,
                                                  float (&acc)[BT][4]) {
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        a0 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.x >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a2 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.x >> 4) & 0x0F0F0F0Fu), 0x08080808));
        a1 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.y >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a3 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.y >> 4) & 0x0F0F0F0Fu), 0x08080808));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const uint32_t qh16 = static_cast<uint32_t>(rt.qh);
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u)),
            0x10101010));
        a2 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u)),
            0x10101010));
        a1 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u)),
            0x10101010));
        a3 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u)),
            0x10101010));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        a0 = rt.q.x;
        a1 = rt.q.y;
        a2 = rt.q.z;
        a3 = rt.q.w;
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        a0 = (rt.ql.x >> 0) & 0x0F0F0F0Fu;
        a2 = (rt.ql.x >> 4) & 0x0F0F0F0Fu;
        a1 = (rt.ql.y >> 0) & 0x0F0F0F0Fu;
        a3 = (rt.ql.y >> 4) & 0x0F0F0F0Fu;
        const float2 f0 = __half22float2(rt.dm0);
        const float2 f1 = __half22float2(rt.dm1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const uint32_t qh16 = static_cast<uint32_t>(rt.qh);
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u);
        a2 = ((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u);
        a1 = ((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u);
        a3 = ((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u);
        const float2 f0 = __half22float2(rt.dm0);
        const float2 f1 = __half22float2(rt.dm1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        a0 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((rt.qh << 4) & 0x30303030u)),
            0x20202020));
        a2 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((rt.qh << 2) & 0x30303030u)),
            0x20202020));
        a1 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((rt.qh >> 0) & 0x30303030u)),
            0x20202020));
        a3 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((rt.qh >> 2) & 0x30303030u)),
            0x20202020));
        const float2 f0 = __half22float2(rt.sc0);
        const float2 f1 = __half22float2(rt.sc1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = rt.d0;
        dw1 = rt.d1;
    }

#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int m_base = bt * 8;
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        float2 ds0 = make_float2(0.0f, 0.0f);
        float2 ds1 = make_float2(0.0f, 0.0f);
        if constexpr (IsM1) {
            (void)nblocks;
            (void)loc_m;
            (void)m_base;
            (void)ds1;
            if (gid == 0) {
                const std::size_t qoff = static_cast<std::size_t>(blk) * 8u;
                b0 = static_cast<uint32_t>(ld_q8_word(q8_qs + qoff + static_cast<std::size_t>(gth)));
                b1 = static_cast<uint32_t>(
                    ld_q8_word(q8_qs + qoff + static_cast<std::size_t>(gth + 4)));
            }
            if (gth == 0) ds0 = ld_q8_ds(q8_ds + static_cast<std::size_t>(blk));
        } else {
            const int mg = m_base + gid;
            if (mg < loc_m) {
                const std::size_t qoff =
                    (static_cast<std::size_t>(mg) * static_cast<std::size_t>(nblocks) +
                     static_cast<std::size_t>(blk)) *
                    8u;
                b0 = static_cast<uint32_t>(ld_q8_word(q8_qs + qoff + static_cast<std::size_t>(gth)));
                b1 = static_cast<uint32_t>(
                    ld_q8_word(q8_qs + qoff + static_cast<std::size_t>(gth + 4)));
            }
            const int m0 = m_base + 2 * gth;
            const int m1 = m0 + 1;
            if (m0 < loc_m) {
                ds0 = ld_q8_ds(q8_ds +
                               static_cast<std::size_t>(m0) * static_cast<std::size_t>(nblocks) +
                               static_cast<std::size_t>(blk));
            }
            if (m1 < loc_m) {
                ds1 = ld_q8_ds(q8_ds +
                               static_cast<std::size_t>(m1) * static_cast<std::size_t>(nblocks) +
                               static_cast<std::size_t>(blk));
            }
        }

        if constexpr (Fmt == weights::DenseFormat::q6_k) {
            int32_t s[4] = {0, 0, 0, 0};
            const uint32_t a_lo[4] = {a0, a1, 0u, 0u};
            mma_m16n8k32_s8(s, a_lo, b0, 0u);
            int32_t h[4] = {0, 0, 0, 0};
            const uint32_t a_hi[4] = {0u, 0u, a2, a3};
            mma_m16n8k32_s8(h, a_hi, 0u, b1);
            acc[bt][0] = fmaf(ds0.x, fmaf(dw0, static_cast<float>(s[0]), dm0 * static_cast<float>(h[0])), acc[bt][0]);
            acc[bt][2] = fmaf(ds0.x, fmaf(dw1, static_cast<float>(s[2]), dm1 * static_cast<float>(h[2])), acc[bt][2]);
            if constexpr (!IsM1) {
                acc[bt][1] = fmaf(ds1.x, fmaf(dw0, static_cast<float>(s[1]), dm0 * static_cast<float>(h[1])), acc[bt][1]);
                acc[bt][3] = fmaf(ds1.x, fmaf(dw1, static_cast<float>(s[3]), dm1 * static_cast<float>(h[3])), acc[bt][3]);
            }
        } else {
            int32_t s[4] = {0, 0, 0, 0};
            const uint32_t af[4] = {a0, a1, a2, a3};
            mma_m16n8k32_s8(s, af, b0, b1);
            if constexpr (Fmt == weights::DenseFormat::q4_k || Fmt == weights::DenseFormat::q5_k) {
                acc[bt][0] = fmaf(dw0 * ds0.x, static_cast<float>(s[0]), fmaf(-dm0, ds0.y, acc[bt][0]));
                acc[bt][2] = fmaf(dw1 * ds0.x, static_cast<float>(s[2]), fmaf(-dm1, ds0.y, acc[bt][2]));
                if constexpr (!IsM1) {
                    acc[bt][1] = fmaf(dw0 * ds1.x, static_cast<float>(s[1]), fmaf(-dm0, ds1.y, acc[bt][1]));
                    acc[bt][3] = fmaf(dw1 * ds1.x, static_cast<float>(s[3]), fmaf(-dm1, ds1.y, acc[bt][3]));
                }
            } else {
                acc[bt][0] = fmaf(dw0 * ds0.x, static_cast<float>(s[0]), acc[bt][0]);
                acc[bt][2] = fmaf(dw1 * ds0.x, static_cast<float>(s[2]), acc[bt][2]);
                if constexpr (!IsM1) {
                    acc[bt][1] = fmaf(dw0 * ds1.x, static_cast<float>(s[1]), acc[bt][1]);
                    acc[bt][3] = fmaf(dw1 * ds1.x, static_cast<float>(s[3]), acc[bt][3]);
                }
            }
        }
    }
}

__device__ __forceinline__ void emit_q8_warp32(uint16_t bf_bits, int32_t* q8_qs_out,
                                               float2* q8_ds_out, std::size_t blk, int lane) {
    const float v = bf16_bits_to_f32(bf_bits);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(v * inv_d)));
    int32_t sum_q = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    }
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        q8_qs_out[blk * 8u + static_cast<std::size_t>(lane >> 2)] =
            static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        q8_ds_out[blk] = make_float2(d, d * static_cast<float>(sum_q));
    }
}

__device__ __forceinline__ uint32_t splitk_arrive_last(uint32_t* split_done, int tile_idx,
                                                       int split_k) {
    uint32_t ticket = 0u;
    // Acquire-release atomic orders prior split_partial stores before last-CTA reduction.
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                 : "=r"(ticket)
                 : "l"(split_done + tile_idx)
                 : "memory");
    const uint32_t is_last = (ticket == static_cast<uint32_t>(split_k - 1)) ? 1u : 0u;
    if (is_last != 0u) split_done[tile_idx] = 0u;
    return is_last;
}

__device__ __forceinline__ float sum_splitk_partials_cg(const float* base, int split_k,
                                                        std::size_t stride) {
    if (split_k == 2) {
        return __ldcg(base) + __ldcg(base + stride);
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    for (; k + 3 < split_k; k += 4) {
        s0 += __ldcg(base + static_cast<std::size_t>(k) * stride);
        s1 += __ldcg(base + static_cast<std::size_t>(k + 1) * stride);
        s2 += __ldcg(base + static_cast<std::size_t>(k + 2) * stride);
        s3 += __ldcg(base + static_cast<std::size_t>(k + 3) * stride);
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; k < split_k; ++k) {
        total += __ldcg(base + static_cast<std::size_t>(k) * stride);
    }
    return total;
}

__device__ __forceinline__ void emit_swiglu_bf16_q8(float g_sum, float u_sum, uint16_t* out_bf16,
                                                    std::size_t out_off, int32_t* q8_qs_out,
                                                    float2* q8_ds_out, std::size_t out_blk,
                                                    int lane) {
    const float gf = round_bf16(g_sum);
    const float uf = round_bf16(u_sum);
    const uint16_t bf_bits = f32_to_bf16_bits((gf / (1.0f + expf(-gf))) * uf);
    if (out_bf16 != nullptr) out_bf16[out_off] = bf_bits;
    if (q8_qs_out != nullptr) emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, out_blk, lane);
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void load_raw_row_32(const uint8_t* row_ptr, int blk, int gth,
                                                uint32_t& a_lo, uint32_t& a_hi, float& dw,
                                                float& dm) {
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ4_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 2 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ5_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t qh = load_u32_unaligned(bp + 2);
        const uint32_t w4 = load_u32_unaligned(bp + 6 + gth * 4);
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const uint32_t b = (w4 >> (j * 8)) & 0xFFu;
            const uint32_t v0 = (b & 0x0Fu) | (((qh >> o0) & 1u) << 4);
            const uint32_t v1 = (b >> 4) | (((qh >> (o0 + 16)) & 1u) << 4);
            w_lo |= v0 << (j * 8);
            w_hi |= v1 << (j * 8);
        }
        a_lo = w_lo;
        a_hi = w_hi;
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ8_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        a_lo = load_u32_unaligned(bp + 2 + gth * 4);
        a_hi = load_u32_unaligned(bp + 2 + 16 + gth * 4);
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int chunk64 = sub8 >> 1;
        const int half32 = sub8 & 1;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ4_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const float dmin = quant_f16_to_f32(load_u16_unaligned(bp + 2));
        uint8_t sc = 0, mn = 0;
        decode_k4_scale_min(sub8, bp + 4, sc, mn);
        dw = d * static_cast<float>(sc);
        dm = dmin * static_cast<float>(mn);
        const uint8_t* qs = bp + 16 + chunk64 * 32;
        const uint32_t w0 = load_u32_unaligned(qs + gth * 4);
        const uint32_t w1 = load_u32_unaligned(qs + 16 + gth * 4);
        a_lo = (half32 ? (w0 >> 4) : w0) & 0x0F0F0F0Fu;
        a_hi = (half32 ? (w1 >> 4) : w1) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int chunk64 = sub8 >> 1;
        const int half32 = sub8 & 1;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ5_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const float dmin = quant_f16_to_f32(load_u16_unaligned(bp + 2));
        uint8_t sc = 0, mn = 0;
        decode_k4_scale_min(sub8, bp + 4, sc, mn);
        dw = d * static_cast<float>(sc);
        dm = dmin * static_cast<float>(mn);
        const uint8_t ubit = static_cast<uint8_t>(1u << sub8);
        const uint8_t* qh = bp + 16;
        const uint8_t* qs = bp + 48 + chunk64 * 32;
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const int o1 = 16 + o0;
            const uint8_t b0 = qs[o0];
            const uint8_t b1 = qs[o1];
            const uint32_t v0 =
                (half32 ? static_cast<uint32_t>(b0 >> 4) : static_cast<uint32_t>(b0 & 0x0Fu)) |
                ((qh[o0] & ubit) ? 16u : 0u);
            const uint32_t v1 =
                (half32 ? static_cast<uint32_t>(b1 >> 4) : static_cast<uint32_t>(b1 & 0x0Fu)) |
                ((qh[o1] & ubit) ? 16u : 0u);
            w_lo |= v0 << (j * 8);
            w_hi |= v1 << (j * 8);
        }
        a_lo = w_lo;
        a_hi = w_hi;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int half128 = sub8 >> 2;
        const int quad32 = sub8 & 3;
        const bool hi_nib = quad32 >= 2;
        const int qh_shift = 2 * quad32;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ6_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp + 208));
        const auto* sc_ptr = reinterpret_cast<const int8_t*>(bp + 192) + half128 * 8;
        dw = d * static_cast<float>(sc_ptr[2 * quad32 + 0]);
        dm = d * static_cast<float>(sc_ptr[2 * quad32 + 1]);
        const uint8_t* ql = bp + half128 * 64 + ((quad32 & 1) ? 32 : 0);
        const uint8_t* qh = bp + 128 + half128 * 32;
        uint32_t u_lo = 0u, u_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const int o1 = 16 + o0;
            const uint32_t low0 =
                hi_nib ? static_cast<uint32_t>(ql[o0] >> 4) : static_cast<uint32_t>(ql[o0] & 0x0Fu);
            const uint32_t hi0 = static_cast<uint32_t>((qh[o0] >> qh_shift) & 3u);
            const uint32_t low1 =
                hi_nib ? static_cast<uint32_t>(ql[o1] >> 4) : static_cast<uint32_t>(ql[o1] & 0x0Fu);
            const uint32_t hi1 = static_cast<uint32_t>((qh[o1] >> qh_shift) & 3u);
            u_lo |= (low0 | (hi0 << 4)) << (j * 8);
            u_hi |= (low1 | (hi1 << 4)) << (j * 8);
        }
        a_lo = u_lo;
        a_hi = u_hi;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockIQ4_NL);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 2 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const int kbx = blk >> 3;
        const int ib = blk & 7;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockIQ4_XS);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const uint16_t scales_h = load_u16_unaligned(bp + 2);
        const uint32_t scales_l = load_u32_unaligned(bp + 4);
        const int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        dw = d * static_cast<float>(ls - 32);
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 8 + ib * 16 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
repack_s8tc_kernel(const uint8_t* __restrict__ src_raw, void* __restrict__ dst_tiles, int rows,
                   int cols, std::size_t row_bytes) {
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if (r0 < rows) {
        load_raw_row_32<Fmt>(src_raw + static_cast<std::size_t>(r0) * row_bytes, blk, gth, a0, a2,
                             dw0, dm0);
    }
    if (r1 < rows) {
        load_raw_row_32<Fmt>(src_raw + static_cast<std::size_t>(r1) * row_bytes, blk, gth, a1, a3,
                             dw1, dm1);
    }

    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        auto* t = static_cast<detail::S8tcTileQ4_0*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        auto* t = static_cast<detail::S8tcTileQ5_0*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nib = (((a0 >> (j * 8 + 4)) & 1u) << 0) |
                                 (((a2 >> (j * 8 + 4)) & 1u) << 1) |
                                 (((a1 >> (j * 8 + 4)) & 1u) << 2) |
                                 (((a3 >> (j * 8 + 4)) & 1u) << 3);
            qh |= static_cast<uint16_t>(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        auto* t = static_cast<detail::S8tcTileQ8_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint4(a0, a1, a2, a3);
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        auto* t = static_cast<detail::S8tcTileQ4_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->dm[gid] = __floats2half2_rn(dw0, dm0);
            t->dm[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        auto* t = static_cast<detail::S8tcTileQ5_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nib = (((a0 >> (j * 8 + 4)) & 1u) << 0) |
                                 (((a2 >> (j * 8 + 4)) & 1u) << 1) |
                                 (((a1 >> (j * 8 + 4)) & 1u) << 2) |
                                 (((a3 >> (j * 8 + 4)) & 1u) << 3);
            qh |= static_cast<uint16_t>(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) {
            t->dm[gid] = __floats2half2_rn(dw0, dm0);
            t->dm[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        auto* t = static_cast<detail::S8tcTileQ6_K*>(dst_tiles) + wid;
        if (r0 >= rows) {
            a0 = 0x20202020u;
            a2 = 0x20202020u;
        }
        if (r1 >= rows) {
            a1 = 0x20202020u;
            a3 = 0x20202020u;
        }
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        t->qh[lane] = (((a0 >> 4) & 0x03030303u) << 0) | (((a2 >> 4) & 0x03030303u) << 2) |
                      (((a1 >> 4) & 0x03030303u) << 4) | (((a3 >> 4) & 0x03030303u) << 6);
        if (gth == 0) {
            t->sc[gid] = __floats2half2_rn(dw0, dm0);
            t->sc[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        auto* t = static_cast<detail::S8tcTileIQ4_NL*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        auto* t = static_cast<detail::S8tcTileIQ4_XS*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = dw0;
            t->d[gid + 8] = dw1;
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
dequant_s8tc_bf16_kernel(const uint8_t* __restrict__ w_tiles, __nv_bfloat16* __restrict__ dst_bf16,
                         int rows, int cols) {
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    detail::unpack_s8tc_tile<Fmt, l2::Evict::none>(w_tiles + static_cast<std::size_t>(wid) * k_tb,
                                                   lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1,
                                                   dm1);

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool hi_q6) {
        if (r >= rows) return;
        float f[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Fmt == weights::DenseFormat::q6_k) {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = (hi_q6 ? dm : dw) * static_cast<float>(b);
            } else if constexpr (Fmt == weights::DenseFormat::q4_k ||
                                 Fmt == weights::DenseFormat::q5_k) {
                const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
                f[j] = fmaf(dw, static_cast<float>(b), -dm);
            } else {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = dw * static_cast<float>(b);
            }
        }
        uint2 out;
        reinterpret_cast<__nv_bfloat162*>(&out)[0] = __floats2bfloat162_rn(f[0], f[1]);
        reinterpret_cast<__nv_bfloat162*>(&out)[1] = __floats2bfloat162_rn(f[2], f[3]);
        *reinterpret_cast<uint2*>(dst_bf16 + static_cast<std::size_t>(r) * cols + k_off) = out;
    };

    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    const int k0 = blk * 32 + gth * 4;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k0 + 16, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k0 + 16, a3, dw1, dm1, true);
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
dequant_s8tc_fp8_kernel(const uint8_t* __restrict__ w_tiles, uint8_t* __restrict__ dst_fp8,
                        float* __restrict__ out_scales, int rows, int cols) {
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int n_tiles = (rows + 15) >> 4;
    if (tile_idx >= n_tiles) return;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;

    auto decode4 = [&](uint32_t word, float dw, float dm, bool hi_q6, float (&f)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Fmt == weights::DenseFormat::q6_k) {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = (hi_q6 ? dm : dw) * static_cast<float>(b);
            } else if constexpr (Fmt == weights::DenseFormat::q4_k ||
                                 Fmt == weights::DenseFormat::q5_k) {
                const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
                f[j] = fmaf(dw, static_cast<float>(b), -dm);
            } else {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = dw * static_cast<float>(b);
            }
        }
    };

    float amax0 = 0.0f;
    float amax1 = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
        detail::unpack_s8tc_tile<Fmt, l2::Evict::none>(tp + static_cast<std::size_t>(blk) * k_tb,
                                                       lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0,
                                                       dw1, dm1);
        float f[4];
        decode4(a0, dw0, dm0, false, f);
        amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode4(a2, dw0, dm0, true, f);
        amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode4(a1, dw1, dm1, false, f);
        amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode4(a3, dw1, dm1, true, f);
        amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));

    __shared__ float sm_amax[4][16];
    if (gth == 0) {
        sm_amax[wid][gid] = amax0;
        sm_amax[wid][gid + 8] = amax1;
    }
    __syncthreads();
    amax0 = fmaxf(fmaxf(sm_amax[0][gid], sm_amax[1][gid]),
                  fmaxf(sm_amax[2][gid], sm_amax[3][gid]));
    amax1 = fmaxf(fmaxf(sm_amax[0][gid + 8], sm_amax[1][gid + 8]),
                  fmaxf(sm_amax[2][gid + 8], sm_amax[3][gid + 8]));

    const float inv0 = (amax0 > 0.0f) ? (448.0f / amax0) : 0.0f;
    const float inv1 = (amax1 > 0.0f) ? (448.0f / amax1) : 0.0f;
    if (wid == 0 && gth == 0) {
        if (r0 < rows) out_scales[r0] = amax0 * (1.0f / 448.0f);
        if (r1 < rows) out_scales[r1] = amax1 * (1.0f / 448.0f);
    }

    for (int blk = wid; blk < n_blks; blk += 4) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
        detail::unpack_s8tc_tile<Fmt, l2::Evict::none>(tp + static_cast<std::size_t>(blk) * k_tb,
                                                       lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0,
                                                       dw1, dm1);
        const int k0 = blk * 32 + gth * 4;
        float f[4];
        if (r0 < rows) {
            decode4(a0, dw0, dm0, false, f);
            *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<std::size_t>(r0) * cols + k0) =
                fp8x::f32x4_to_e4m3x4(f[0] * inv0, f[1] * inv0, f[2] * inv0, f[3] * inv0);
            decode4(a2, dw0, dm0, true, f);
            *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<std::size_t>(r0) * cols + k0 + 16) =
                fp8x::f32x4_to_e4m3x4(f[0] * inv0, f[1] * inv0, f[2] * inv0, f[3] * inv0);
        }
        if (r1 < rows) {
            decode4(a1, dw1, dm1, false, f);
            *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<std::size_t>(r1) * cols + k0) =
                fp8x::f32x4_to_e4m3x4(f[0] * inv1, f[1] * inv1, f[2] * inv1, f[3] * inv1);
            decode4(a3, dw1, dm1, true, f);
            *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<std::size_t>(r1) * cols + k0 + 16) =
                fp8x::f32x4_to_e4m3x4(f[0] * inv1, f[1] * inv1, f[2] * inv1, f[3] * inv1);
        }
    }
}

template <weights::DenseFormat Fmt, int BT, int Warps, bool OutF32, l2::Evict Evict,
          bool IsM1 = false>
__global__ void __launch_bounds__(Warps * 32)
s8tc_gemv_16r_sk_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                        const float2* __restrict__ q8_ds, void* __restrict__ out, int rows,
                        int cols, int active_m) {
    const int m_off = static_cast<int>(blockIdx.x) * (BT * 8);
    if (m_off >= active_m) return;
    const int loc_m = min(BT * 8, active_m - m_off);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_idx = static_cast<int>(blockIdx.y);
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const int32_t* q8_qs_sub =
        q8_qs + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks) * 8u;
    const float2* q8_ds_sub =
        q8_ds + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }

    if (wid < n_blks) {
        if constexpr (BT >= 2) {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(wid) * k_tb, lane, gid, wpol);
            pdl_wait();
            mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, wid, loc_m, gid, gth,
                                       acc);
            for (int blk = wid + Warps; blk < n_blks; blk += Warps) {
                cur = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk) * k_tb, lane,
                                                 gid, wpol);
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(wid) * k_tb, lane, gid, wpol);
            pdl_wait();
            for (int blk = wid; blk < n_blks; blk += Warps) {
                RawTile<Fmt> nxt{};
                const int nblk = blk + Warps;
                if (nblk < n_blks) {
                    nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(nblk) * k_tb,
                                                     lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, 1, IsM1>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid,
                                                gth, acc);
                cur = nxt;
            }
        }
    } else {
        pdl_wait();
    }

    if constexpr (IsM1) {
        __shared__ float sm1[Warps][16];
        if (gth == 0) {
            sm1[wid][gid] = acc[0][0];
            sm1[wid][gid + 8] = acc[0][2];
        }
        __syncthreads();
        if (tid < 16) {
            const int gr = row0 + tid;
            if (gr < rows) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) s += sm1[w][tid];
                if constexpr (OutF32) {
                    static_cast<float*>(out)[gr] = round_bf16(s);
                } else {
                    static_cast<uint16_t*>(out)[gr] = f32_to_bf16_bits(s);
                }
            }
        }
        pdl_trigger();
    } else {
        __shared__ float sm[Warps][16][8];
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            const int m_base = bt * 8;
            const int t0 = 2 * gth;
            const int t1 = t0 + 1;
            sm[wid][gid][t0] = acc[bt][0];
            sm[wid][gid][t1] = acc[bt][1];
            sm[wid][gid + 8][t0] = acc[bt][2];
            sm[wid][gid + 8][t1] = acc[bt][3];
            __syncthreads();
            if (tid < 128) {
                const int lr = tid >> 3;
                const int tm = tid & 7;
                const int gr = row0 + lr;
                const int lm = m_base + tm;
                if (gr < rows && lm < loc_m) {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < Warps; ++w) s += sm[w][lr][tm];
                    const std::size_t idx =
                        static_cast<std::size_t>(m_off + lm) * static_cast<std::size_t>(rows) +
                        static_cast<std::size_t>(gr);
                    if constexpr (OutF32) {
                        static_cast<float*>(out)[idx] = round_bf16(s);
                    } else {
                        static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(s);
                    }
                }
            }
            if (bt + 1 < BT) __syncthreads();
        }
        pdl_trigger();
    }
}

template <weights::DenseFormat Fmt, bool OutF32, bool IsM1, l2::Evict Evict>
__global__ void __launch_bounds__(128)
s8tc_gemv_16r_splitk_fused_kernel(const uint8_t* __restrict__ w_tiles,
                                  const int32_t* __restrict__ q8_qs,
                                  const float2* __restrict__ q8_ds,
                                  float* __restrict__ split_partial,
                                  uint32_t* __restrict__ split_done, void* __restrict__ out,
                                  int rows, int cols, int active_m) {
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    const int first_blk = blk0 + wid;
    if (first_blk < blk1) {
        RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
            tp + static_cast<std::size_t>(first_blk) * k_tb, lane, gid, wpol);
        pdl_wait();
        for (int blk = first_blk; blk < blk1; blk += 4) {
            RawTile<Fmt> nxt{};
            const int nblk = blk + 4;
            if (nblk < blk1) {
                nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(nblk) * k_tb, lane,
                                                 gid, wpol);
            }
            mma_raw_tile_step<Fmt, 1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc);
            cur = nxt;
        }
    } else {
        pdl_wait();
    }

    if constexpr (IsM1) {
        __shared__ float sm1[4][16];
        if (gth == 0) {
            sm1[wid][gid] = acc[0][0];
            sm1[wid][gid + 8] = acc[0][2];
        }
        __syncthreads();
        if (wid != 0) {
            pdl_trigger();
            return;
        }

        if (lane < 16) {
            const float s = (sm1[0][lane] + sm1[1][lane]) + (sm1[2][lane] + sm1[3][lane]);
            const std::size_t dst_idx =
                static_cast<std::size_t>(tile_idx * split_k + sk) * 16u +
                static_cast<std::size_t>(lane);
            __stcg(split_partial + dst_idx, s);
        }
        __syncwarp();
        uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, tile_idx, split_k) : 0u;
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last == 0u || lane >= 16) {
            pdl_trigger();
            return;
        }

        const int gr = row0 + lane;
        if (gr < rows) {
            const std::size_t p_base =
                static_cast<std::size_t>(tile_idx * split_k) * 16u +
                static_cast<std::size_t>(lane);
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 16u);
            if constexpr (OutF32) {
                static_cast<float*>(out)[gr] = round_bf16(total);
            } else {
                static_cast<uint16_t*>(out)[gr] = f32_to_bf16_bits(total);
            }
        }
        pdl_trigger();
        return;
    }

    __shared__ float sm[4][16][8];
    __shared__ uint32_t s_last;
    sm[wid][gid][2 * gth] = acc[0][0];
    sm[wid][gid][2 * gth + 1] = acc[0][1];
    sm[wid][gid + 8][2 * gth] = acc[0][2];
    sm[wid][gid + 8][2 * gth + 1] = acc[0][3];
    __syncthreads();

    const int lr = tid >> 3;
    const int tm = tid & 7;
    if (tm < active_m) {
        const float s = (sm[0][lr][tm] + sm[1][lr][tm]) + (sm[2][lr][tm] + sm[3][lr][tm]);
        const std::size_t dst_idx =
            static_cast<std::size_t>(tile_idx * split_k + sk) * 128u + static_cast<std::size_t>(tid);
        __stcg(split_partial + dst_idx, s);
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, tile_idx, split_k);
    __syncthreads();
    if (s_last == 0u) {
        pdl_trigger();
        return;
    }

    const int gr = row0 + lr;
    if (gr < rows && tm < active_m) {
        const std::size_t p_base =
            static_cast<std::size_t>(tile_idx * split_k) * 128u + static_cast<std::size_t>(tid);
        const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 128u);
        const std::size_t idx =
            static_cast<std::size_t>(tm) * static_cast<std::size_t>(rows) +
            static_cast<std::size_t>(gr);
        if constexpr (OutF32) {
            static_cast<float*>(out)[idx] = round_bf16(total);
        } else {
            static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(total);
        }
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int BT, bool OutF32, l2::Evict Evict>
__global__ void __launch_bounds__(128)
s8tc_gemv_64r_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, void* __restrict__ out, int rows, int cols,
                     int active_m) {
    const int m_off = static_cast<int>(blockIdx.x) * (BT * 8);
    if (m_off >= active_m) return;
    const int loc_m = min(BT * 8, active_m - m_off);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_idx = static_cast<int>(blockIdx.y) * 4 + wid;
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const int32_t* q8_qs_sub =
        q8_qs + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks) * 8u;
    const float2* q8_ds_sub =
        q8_ds + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }

    if (n_blks == 8) {
        if constexpr (BT == 1) {
            RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(tp + 1u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(tp + 2u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(tp + 3u * k_tb, lane, gid, wpol);
            pdl_wait();
            mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 0, loc_m, gid, gth, acc);
            r0 = fetch_raw_tile<Fmt, Evict>(tp + 4u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 1, loc_m, gid, gth, acc);
            r1 = fetch_raw_tile<Fmt, Evict>(tp + 5u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 2, loc_m, gid, gth, acc);
            r2 = fetch_raw_tile<Fmt, Evict>(tp + 6u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 3, loc_m, gid, gth, acc);
            r3 = fetch_raw_tile<Fmt, Evict>(tp + 7u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 4, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 5, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 6, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 7, loc_m, gid, gth, acc);
        } else {
            RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
            pdl_wait();
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                RawTile<Fmt> r1{};
                if (blk + 1 < 8) {
                    r1 = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk + 1) * k_tb,
                                                    lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, blk, loc_m, gid, gth, acc);
                r0 = r1;
            }
        }
    } else if (n_blks > 0) {
        if constexpr (BT >= 2) {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
            pdl_wait();
            mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, 0, loc_m, gid, gth, acc);
            for (int blk = 1; blk < n_blks; ++blk) {
                cur = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk) * k_tb, lane,
                                                 gid, wpol);
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
            pdl_wait();
            for (int blk = 0; blk < n_blks; ++blk) {
                RawTile<Fmt> nxt{};
                if (blk + 1 < n_blks) {
                    nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk + 1) * k_tb,
                                                     lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
                cur = nxt;
            }
        }
    } else {
        pdl_wait();
    }

    const int r0 = row0 + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int lm0 = bt * 8 + 2 * gth;
        const int lm1 = lm0 + 1;
        auto store1 = [&](int r, int lm, float v) {
            if (r >= rows || lm >= loc_m) return;
            const std::size_t idx =
                static_cast<std::size_t>(m_off + lm) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(r);
            if constexpr (OutF32) static_cast<float*>(out)[idx] = round_bf16(v);
            else static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(v);
        };
        store1(r0, lm0, acc[bt][0]);
        store1(r0, lm1, acc[bt][1]);
        store1(r1, lm0, acc[bt][2]);
        store1(r1, lm1, acc[bt][3]);
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int BT, l2::Evict Evict>
__global__ void __launch_bounds__(256)
s8tc_gated_mix_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                      const float2* __restrict__ q8_ds, const __nv_bfloat16* __restrict__ xn,
                      uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                      std::size_t tap_row_elems, std::size_t tap_col_offset,
                      int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                      int group_dim, int cols, int active_m) {
    const int m_off = static_cast<int>(blockIdx.y) * (BT * 8);
    if (m_off >= active_m) return;
    const int loc_m = min(BT * 8, active_m - m_off);
    const int qblk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int wid_dt = wid & 1;
    const int wid_s = wid >> 1;
    const int tiles_per_group = group_dim >> 4;
    const int tile_idx = wid_s * tiles_per_group + qblk * 2 + wid_dt;

    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const int32_t* q8_qs_sub =
        q8_qs + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks) * 8u;
    const float2* q8_ds_sub =
        q8_ds + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }

    if (n_blks == 8) {
        if constexpr (BT == 1) {
            RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(tp + 1u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(tp + 2u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(tp + 3u * k_tb, lane, gid, wpol);
            pdl_wait();
            mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 0, loc_m, gid, gth, acc);
            r0 = fetch_raw_tile<Fmt, Evict>(tp + 4u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 1, loc_m, gid, gth, acc);
            r1 = fetch_raw_tile<Fmt, Evict>(tp + 5u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 2, loc_m, gid, gth, acc);
            r2 = fetch_raw_tile<Fmt, Evict>(tp + 6u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 3, loc_m, gid, gth, acc);
            r3 = fetch_raw_tile<Fmt, Evict>(tp + 7u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 4, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 5, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 6, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 7, loc_m, gid, gth, acc);
        } else {
            RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
            pdl_wait();
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                RawTile<Fmt> r1{};
                if (blk + 1 < 8) {
                    r1 = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk + 1) * k_tb,
                                                    lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, blk, loc_m, gid, gth, acc);
                r0 = r1;
            }
        }
    } else if (n_blks > 0) {
        if constexpr (BT >= 2) {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
            pdl_wait();
            mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, 0, loc_m, gid, gth, acc);
            for (int blk = 1; blk < n_blks; ++blk) {
                cur = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk) * k_tb, lane,
                                                 gid, wpol);
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
            pdl_wait();
            for (int blk = 0; blk < n_blks; ++blk) {
                RawTile<Fmt> nxt{};
                if (blk + 1 < n_blks) {
                    nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk + 1) * k_tb,
                                                     lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
                cur = nxt;
            }
        }
    } else {
        pdl_wait();
    }

    __shared__ float s_acc[4][8][32];
    const int lr0 = wid_dt * 16 + gid;
    const int lr1 = lr0 + 8;
    const int d0 = qblk * 32 + lr0;
    const int d1 = qblk * 32 + lr1;
    const std::size_t hc_dim = static_cast<std::size_t>(group_dim) * 4u;
    const std::size_t grp_off = static_cast<std::size_t>(wid_s) * static_cast<std::size_t>(group_dim);

#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int m_base = bt * 8;
        const int lt0 = m_base + 2 * gth;
        const int lt1 = lt0 + 1;
        if (lt0 < loc_m) {
            const __nv_bfloat16* nr = xn + static_cast<std::size_t>(m_off + lt0) * hc_dim + grp_off;
            const float sig0 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][0])));
            const float sig2 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][2])));
            s_acc[wid_s][2 * gth][lr0] = sig0 * ld_xn_f32(nr + d0);
            s_acc[wid_s][2 * gth][lr1] = sig2 * ld_xn_f32(nr + d1);
        }
        if (lt1 < loc_m) {
            const __nv_bfloat16* nr = xn + static_cast<std::size_t>(m_off + lt1) * hc_dim + grp_off;
            const float sig1 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][1])));
            const float sig3 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][3])));
            s_acc[wid_s][2 * gth + 1][lr0] = sig1 * ld_xn_f32(nr + d0);
            s_acc[wid_s][2 * gth + 1][lr1] = sig3 * ld_xn_f32(nr + d1);
        }
        __syncthreads();

        const int lt = m_base + wid;
        if (lt < loc_m) {
            const float mix = (s_acc[0][wid][lane] + s_acc[1][wid][lane]) +
                              (s_acc[2][wid][lane] + s_acc[3][wid][lane]);
            const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
            const int gm = m_off + lt;
            const int d = qblk * 32 + lane;
            out_bf16[static_cast<std::size_t>(gm) * static_cast<std::size_t>(group_dim) + d] =
                bf_bits;
            if (tap_out != nullptr) {
                tap_out[static_cast<std::size_t>(gm) * tap_row_elems + tap_col_offset + d] = bf_bits;
            }
            if (q8_qs_out != nullptr) {
                const std::size_t blk =
                    static_cast<std::size_t>(gm) * static_cast<std::size_t>(group_dim >> 5) +
                    static_cast<std::size_t>(qblk);
                emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int SplitS, l2::Evict Evict>
__global__ void __launch_bounds__((4 / SplitS) * 128)
s8tc_gated_mix_m1_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, const __nv_bfloat16* __restrict__ xn,
                         float* __restrict__ split_partial, uint32_t* __restrict__ split_done,
                         uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                         std::size_t tap_col_offset, int32_t* __restrict__ q8_qs_out,
                         float2* __restrict__ q8_ds_out, int group_dim) {
    static_assert(SplitS == 1 || SplitS == 2 || SplitS == 4);
    constexpr int k_groups_per_cta = 4 / SplitS;
    const int qblk = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int wid_k = wid & 1;
    const int wid_dt = (wid >> 1) & 1;
    const int local_s = wid >> 2;
    const int grp_s = sp * k_groups_per_cta + local_s;
    const int tiles_per_group = group_dim >> 4;
    const int tile_idx = grp_s * tiles_per_group + qblk * 2 + wid_dt;

    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();
    const int blk0 = wid_k * 4;
    const uint8_t* tp =
        w_tiles + (static_cast<std::size_t>(tile_idx) * 8u + static_cast<std::size_t>(blk0)) * k_tb;
    const uint64_t wpol = l2::policy<Evict>();

    const RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
    const RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(tp + 1u * k_tb, lane, gid, wpol);
    const RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(tp + 2u * k_tb, lane, gid, wpol);
    const RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(tp + 3u * k_tb, lane, gid, wpol);
    pdl_wait();

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    mma_raw_tile_step<Fmt, 1, true>(r0, q8_qs, q8_ds, 8, blk0 + 0, 1, gid, gth, acc);
    mma_raw_tile_step<Fmt, 1, true>(r1, q8_qs, q8_ds, 8, blk0 + 1, 1, gid, gth, acc);
    mma_raw_tile_step<Fmt, 1, true>(r2, q8_qs, q8_ds, 8, blk0 + 2, 1, gid, gth, acc);
    mma_raw_tile_step<Fmt, 1, true>(r3, q8_qs, q8_ds, 8, blk0 + 3, 1, gid, gth, acc);

    __shared__ float s_k[k_groups_per_cta][2][32];
    if (gth == 0) {
        const int lr0 = wid_dt * 16 + gid;
        s_k[local_s][wid_k][lr0] = acc[0][0];
        s_k[local_s][wid_k][lr0 + 8] = acc[0][2];
    }
    __syncthreads();

    const int d = qblk * 32 + lane;
    const std::size_t gd = static_cast<std::size_t>(group_dim);
    float mix = 0.0f;
    if constexpr (SplitS == 4) {
        if (wid != 0) {
            pdl_trigger();
            return;
        }
        const float raw = s_k[0][0][lane] + s_k[0][1][lane];
        const float sig = 1.0f / (1.0f + expf(-round_bf16(raw)));
        mix = sig * ld_xn_f32(xn + static_cast<std::size_t>(sp) * gd + d);
    } else {
        if (wid < k_groups_per_cta) {
            const int gs = sp * k_groups_per_cta + wid;
            const float raw = s_k[wid][0][lane] + s_k[wid][1][lane];
            const float sig = 1.0f / (1.0f + expf(-round_bf16(raw)));
            s_k[wid][0][lane] = sig * ld_xn_f32(xn + static_cast<std::size_t>(gs) * gd + d);
        }
        __syncthreads();
        if (wid != 0) {
            pdl_trigger();
            return;
        }
        if constexpr (SplitS == 2) {
            mix = s_k[0][0][lane] + s_k[1][0][lane];
        } else {
            mix = (s_k[0][0][lane] + s_k[1][0][lane]) + (s_k[2][0][lane] + s_k[3][0][lane]);
        }
    }

    if constexpr (SplitS > 1) {
        const std::size_t dst_idx =
            static_cast<std::size_t>(qblk * SplitS + sp) * 32u + static_cast<std::size_t>(lane);
        __stcg(split_partial + dst_idx, mix);
        __syncwarp();
        uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, qblk, SplitS) : 0u;
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last == 0u) {
            pdl_trigger();
            return;
        }
        const float* pbase =
            split_partial + static_cast<std::size_t>(qblk * SplitS) * 32u + static_cast<std::size_t>(lane);
        if constexpr (SplitS == 2) {
            mix += __ldcg(pbase + static_cast<std::size_t>(1 - sp) * 32u);
        } else {
            mix = (__ldcg(pbase) + __ldcg(pbase + 32u)) +
                  (__ldcg(pbase + 64u) + __ldcg(pbase + 96u));
        }
    } else {
        (void)split_partial;
        (void)split_done;
    }

    const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
    out_bf16[d] = bf_bits;
    if (tap_out != nullptr) tap_out[tap_col_offset + d] = bf_bits;
    if (q8_qs_out != nullptr) {
        emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, static_cast<std::size_t>(qblk), lane);
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, bool IsM1, int WarpsPerTile, l2::Evict Evict>
__global__ void __launch_bounds__(WarpsPerTile * 64)
s8tc_silu_q8_fused_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                          const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                          uint32_t* __restrict__ split_done, uint16_t* __restrict__ silu_bf16_out,
                          float* __restrict__ tail_out, int32_t* __restrict__ q8_qs_out,
                          float2* __restrict__ q8_ds_out, int rows, int cols, int active_m,
                          int silu_rows, int tail_rows, float pre_scale, float tail_scale) {
    static_assert(WarpsPerTile == 4 || WarpsPerTile == 8);
    constexpr int k_w_shift = (WarpsPerTile == 8) ? 3 : 2;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const bool single_tile = ((bx * 2 + 1) * 16 >= rows);
    const int half_tile = wid >> k_w_shift;
    const int sub_w = wid & (WarpsPerTile - 1);
    const int tile_idx = single_tile ? (bx * 2) : (bx * 2 + half_tile);
    const int row0 = tile_idx * 16;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    const int blk_start = blk0 + (single_tile ? wid : sub_w);
    const int blk_stride = single_tile ? (2 * WarpsPerTile) : WarpsPerTile;
    const uint64_t wpol = l2::policy<Evict>();
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    if (row0 < rows && blk_start < blk1) {
        const uint8_t* tp =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
        RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
            tp + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
        pdl_wait();
        for (int blk = blk_start; blk < blk1; blk += blk_stride) {
            RawTile<Fmt> nxt{};
            const int nblk = blk + blk_stride;
            if (nblk < blk1) {
                nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(nblk) * k_tb, lane,
                                                 gid, wpol);
            }
            mma_raw_tile_step<Fmt, 1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc);
            cur = nxt;
        }
    } else {
        pdl_wait();
    }

    if constexpr (IsM1) {
        __shared__ float sm1[2][WarpsPerTile][16];
        if (gth == 0) {
            sm1[half_tile][sub_w][gid] = acc[0][0];
            sm1[half_tile][sub_w][gid + 8] = acc[0][2];
        }
        __syncthreads();
        if (wid != 0) {
            pdl_trigger();
            return;
        }

        const int ht = lane >> 4;
        const int r16 = lane & 15;
        float s = 0.0f;
        if (single_tile) {
            if (lane < 16) {
#pragma unroll
                for (int w = 0; w < WarpsPerTile; ++w) s += sm1[0][w][lane] + sm1[1][w][lane];
            }
        } else {
#pragma unroll
            for (int w = 0; w < WarpsPerTile; ++w) s += sm1[ht][w][r16];
        }
        const std::size_t dst_idx =
            static_cast<std::size_t>(bx * split_k + sk) * 32u + static_cast<std::size_t>(lane);
        __stcg(split_partial + dst_idx, s);
        __syncwarp();

        uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, bx, split_k) : 0u;
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last == 0u) {
            pdl_trigger();
            return;
        }

        const int r_base = bx * 32;
        const int row = r_base + lane;
        const std::size_t p_base =
            static_cast<std::size_t>(bx * split_k) * 32u + static_cast<std::size_t>(lane);
        if (r_base < silu_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 32u);
            const float scaled = round_bf16(total) * pre_scale;
            const float sv = scaled / (1.0f + expf(-scaled));
            const uint16_t bf_bits = f32_to_bf16_bits(sv);
            if (silu_bf16_out != nullptr) silu_bf16_out[row] = bf_bits;
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, static_cast<std::size_t>(bx), lane);
        } else if (tail_out != nullptr && lane < tail_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 32u);
            const float scaled = round_bf16(total) * pre_scale;
            tail_out[lane] = tail_scale / (1.0f + expf(-scaled));
        }
        pdl_trigger();
        return;
    }

    __shared__ float sm[2][WarpsPerTile][16][8];
    __shared__ uint32_t s_last;
    sm[half_tile][sub_w][gid][2 * gth] = acc[0][0];
    sm[half_tile][sub_w][gid][2 * gth + 1] = acc[0][1];
    sm[half_tile][sub_w][gid + 8][2 * gth] = acc[0][2];
    sm[half_tile][sub_w][gid + 8][2 * gth + 1] = acc[0][3];
    __syncthreads();

    if (tid < active_m * 32) {
        const int mi = tid >> 5;
        const int lr = tid & 31;
        const int ht = lr >> 4;
        const int r16 = lr & 15;
        float s = 0.0f;
        if (single_tile) {
            if (lr < 16) {
#pragma unroll
                for (int w = 0; w < WarpsPerTile; ++w) s += sm[0][w][lr][mi] + sm[1][w][lr][mi];
            }
        } else {
#pragma unroll
            for (int w = 0; w < WarpsPerTile; ++w) s += sm[ht][w][r16][mi];
        }
        const std::size_t dst_idx =
            (static_cast<std::size_t>(bx * split_k + sk) * static_cast<std::size_t>(active_m) +
             static_cast<std::size_t>(mi)) *
                32u +
            static_cast<std::size_t>(lr);
        __stcg(split_partial + dst_idx, s);
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, bx, split_k);
    __syncthreads();
    if (s_last == 0u) {
        pdl_trigger();
        return;
    }

    if (wid < active_m) {
        const int r_base = bx * 32;
        const int row = r_base + lane;
        const std::size_t step_stride = static_cast<std::size_t>(active_m) * 32u;
        const std::size_t p_base = static_cast<std::size_t>(bx * split_k) * step_stride +
                                   static_cast<std::size_t>(wid) * 32u +
                                   static_cast<std::size_t>(lane);
        if (r_base < silu_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, step_stride);
            const float scaled = round_bf16(total) * pre_scale;
            const float sv = scaled / (1.0f + expf(-scaled));
            const uint16_t bf_bits = f32_to_bf16_bits(sv);
            if (silu_bf16_out != nullptr) {
                silu_bf16_out[static_cast<std::size_t>(wid) * static_cast<std::size_t>(silu_rows) +
                              static_cast<std::size_t>(row)] = bf_bits;
            }
            const std::size_t out_blk =
                static_cast<std::size_t>(wid) * static_cast<std::size_t>(silu_rows >> 5) +
                static_cast<std::size_t>(bx);
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, out_blk, lane);
        } else if (tail_out != nullptr && lane < tail_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, step_stride);
            const float scaled = round_bf16(total) * pre_scale;
            tail_out[static_cast<std::size_t>(wid) * static_cast<std::size_t>(tail_rows) +
                     static_cast<std::size_t>(lane)] = tail_scale / (1.0f + expf(-scaled));
        }
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, bool IsM1, l2::Evict Evict>
__global__ void __launch_bounds__(256)
s8tc_swiglu_q8_kernel(const uint8_t* __restrict__ w_gate_tiles,
                      const uint8_t* __restrict__ w_up_tiles, const int32_t* __restrict__ q8_qs,
                      const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                      uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                      int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out, int rows,
                      int cols, int active_m) {
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int half_tile = wid >> 2;
    const int sub_w = wid & 3;
    const int tile_idx = bx * 2 + half_tile;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    const int blk_start = blk0 + sub_w;
    const uint64_t wpol = l2::policy<Evict>();
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<Fmt>();

    const std::size_t tile_off =
        static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const uint8_t* tp_g = w_gate_tiles + tile_off;
    const uint8_t* tp_u = w_up_tiles + tile_off;

    float acc_g[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_u[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    if (blk_start < blk1) {
        RawTile<Fmt> cg = fetch_raw_tile<Fmt, Evict>(
            tp_g + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
        RawTile<Fmt> cu = fetch_raw_tile<Fmt, Evict>(
            tp_u + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
        pdl_wait();
        for (int blk = blk_start; blk < blk1; blk += 4) {
            RawTile<Fmt> ng{}, nu{};
            const int nblk = blk + 4;
            if (nblk < blk1) {
                ng = fetch_raw_tile<Fmt, Evict>(tp_g + static_cast<std::size_t>(nblk) * k_tb, lane,
                                                gid, wpol);
                nu = fetch_raw_tile<Fmt, Evict>(tp_u + static_cast<std::size_t>(nblk) * k_tb, lane,
                                                gid, wpol);
            }
            mma_raw_tile_step<Fmt, 1, IsM1>(cg, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc_g);
            mma_raw_tile_step<Fmt, 1, IsM1>(cu, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc_u);
            cg = ng;
            cu = nu;
        }
    } else {
        pdl_wait();
    }

    if constexpr (IsM1) {
        (void)rows;
        __shared__ float sm_g1[2][4][16];
        __shared__ float sm_u1[2][4][16];
        if (gth == 0) {
            sm_g1[half_tile][sub_w][gid] = acc_g[0][0];
            sm_g1[half_tile][sub_w][gid + 8] = acc_g[0][2];
            sm_u1[half_tile][sub_w][gid] = acc_u[0][0];
            sm_u1[half_tile][sub_w][gid + 8] = acc_u[0][2];
        }
        __syncthreads();
        if (wid != 0) {
            pdl_trigger();
            return;
        }

        const int ht = lane >> 4;
        const int r16 = lane & 15;
        float g_sum =
            (sm_g1[ht][0][r16] + sm_g1[ht][1][r16]) + (sm_g1[ht][2][r16] + sm_g1[ht][3][r16]);
        float u_sum =
            (sm_u1[ht][0][r16] + sm_u1[ht][1][r16]) + (sm_u1[ht][2][r16] + sm_u1[ht][3][r16]);
        if (split_k > 1) {
            const std::size_t base =
                static_cast<std::size_t>(bx * (2 * split_k) + sk) * 32u +
                static_cast<std::size_t>(lane);
            __stcg(split_partial + base, g_sum);
            __stcg(split_partial + base + static_cast<std::size_t>(split_k) * 32u, u_sum);
            __syncwarp();

            uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, bx, split_k) : 0u;
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
            if (is_last == 0u) {
                pdl_trigger();
                return;
            }

            g_sum = 0.0f;
            u_sum = 0.0f;
            const std::size_t g_base =
                static_cast<std::size_t>(bx * (2 * split_k)) * 32u + static_cast<std::size_t>(lane);
            const std::size_t u_base = g_base + static_cast<std::size_t>(split_k) * 32u;
            for (int k = 0; k < split_k; ++k) {
                g_sum += __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * 32u);
                u_sum += __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * 32u);
            }
        }
        emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, static_cast<std::size_t>(bx * 32 + lane),
                            q8_qs_out, q8_ds_out, static_cast<std::size_t>(bx), lane);
        pdl_trigger();
        return;
    }

    __shared__ float sm_g[2][4][16][8];
    __shared__ float sm_u[2][4][16][8];
    __shared__ uint32_t s_last;
    sm_g[half_tile][sub_w][gid][2 * gth] = acc_g[0][0];
    sm_g[half_tile][sub_w][gid][2 * gth + 1] = acc_g[0][1];
    sm_g[half_tile][sub_w][gid + 8][2 * gth] = acc_g[0][2];
    sm_g[half_tile][sub_w][gid + 8][2 * gth + 1] = acc_g[0][3];
    sm_u[half_tile][sub_w][gid][2 * gth] = acc_u[0][0];
    sm_u[half_tile][sub_w][gid][2 * gth + 1] = acc_u[0][1];
    sm_u[half_tile][sub_w][gid + 8][2 * gth] = acc_u[0][2];
    sm_u[half_tile][sub_w][gid + 8][2 * gth + 1] = acc_u[0][3];
    __syncthreads();

    if (split_k == 1) {
        if (wid < active_m) {
            const int ht = lane >> 4;
            const int r16 = lane & 15;
            const float g_sum = (sm_g[ht][0][r16][wid] + sm_g[ht][1][r16][wid]) +
                                (sm_g[ht][2][r16][wid] + sm_g[ht][3][r16][wid]);
            const float u_sum = (sm_u[ht][0][r16][wid] + sm_u[ht][1][r16][wid]) +
                                (sm_u[ht][2][r16][wid] + sm_u[ht][3][r16][wid]);
            const std::size_t out_off =
                static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(bx * 32 + lane);
            const std::size_t out_blk =
                static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows >> 5) +
                static_cast<std::size_t>(bx);
            emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out, out_blk,
                                lane);
        }
        pdl_trigger();
        return;
    }

    const std::size_t slice_stride = static_cast<std::size_t>(active_m) * 32u;
    if (tid < active_m * 32) {
        const int mi = tid >> 5;
        const int lr = tid & 31;
        const int ht = lr >> 4;
        const int r16 = lr & 15;
        const float gs = (sm_g[ht][0][r16][mi] + sm_g[ht][1][r16][mi]) +
                         (sm_g[ht][2][r16][mi] + sm_g[ht][3][r16][mi]);
        const float us = (sm_u[ht][0][r16][mi] + sm_u[ht][1][r16][mi]) +
                         (sm_u[ht][2][r16][mi] + sm_u[ht][3][r16][mi]);
        const std::size_t base =
            static_cast<std::size_t>(bx * (2 * split_k) + sk) * slice_stride +
            static_cast<std::size_t>(mi) * 32u + static_cast<std::size_t>(lr);
        __stcg(split_partial + base, gs);
        __stcg(split_partial + base + static_cast<std::size_t>(split_k) * slice_stride, us);
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, bx, split_k);
    __syncthreads();
    if (s_last == 0u) {
        pdl_trigger();
        return;
    }

    if (wid < active_m) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const std::size_t g_base = static_cast<std::size_t>(bx * (2 * split_k)) * slice_stride +
                                   static_cast<std::size_t>(wid) * 32u +
                                   static_cast<std::size_t>(lane);
        const std::size_t u_base = g_base + static_cast<std::size_t>(split_k) * slice_stride;
        for (int k = 0; k < split_k; ++k) {
            g_sum += __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * slice_stride);
            u_sum += __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * slice_stride);
        }
        const std::size_t out_off =
            static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows) +
            static_cast<std::size_t>(bx * 32 + lane);
        const std::size_t out_blk =
            static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows >> 5) +
            static_cast<std::size_t>(bx);
        emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out, out_blk, lane);
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int BT, bool OutF32, l2::Evict Evict>
void launch_s8tc_gemv_bt(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                         void* out, int sms, cudaStream_t stream) {
    const int n_tiles = (w.rows + 15) >> 4;
    const int n_blks = w.cols >> 5;
    const unsigned gm = static_cast<unsigned>((m + BT * 8 - 1) / (BT * 8));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const bool use_pdl = (m <= 16) && pdl_active();
    auto dispatch_tile = [&](auto ev_tag) {
        constexpr l2::Evict k_ev = decltype(ev_tag)::value;
        if (n_blks <= 8 && ((n_tiles + 3) / 4) * static_cast<int>(gm) >= sms) {
            const dim3 grid(gm, static_cast<unsigned>((n_tiles + 3) / 4));
            CUDA_CHECK(pdl_launch(s8tc_gemv_64r_kernel<Fmt, BT, OutF32, k_ev>, grid, dim3(128), 0,
                                  stream, use_pdl, w_bytes, q8_qs, q8_ds, out, w.rows, w.cols, m));
        } else {
            const dim3 grid(gm, static_cast<unsigned>(n_tiles));
            if constexpr (BT == 1) {
                if (m == 1) {
                    if (n_tiles <= 2 * sms && n_blks >= 32) {
                        CUDA_CHECK(pdl_launch(s8tc_gemv_16r_sk_kernel<Fmt, 1, 8, OutF32, k_ev, true>,
                                              grid, dim3(256), 0, stream, use_pdl, w_bytes, q8_qs,
                                              q8_ds, out, w.rows, w.cols, m));
                    } else {
                        CUDA_CHECK(pdl_launch(s8tc_gemv_16r_sk_kernel<Fmt, 1, 4, OutF32, k_ev, true>,
                                              grid, dim3(128), 0, stream, use_pdl, w_bytes, q8_qs,
                                              q8_ds, out, w.rows, w.cols, m));
                    }
                    return;
                }
            }
            if constexpr (BT <= 2) {
                if (n_tiles * static_cast<int>(gm) <= sms && n_blks >= 32) {
                    CUDA_CHECK(pdl_launch(s8tc_gemv_16r_sk_kernel<Fmt, BT, 8, OutF32, k_ev>, grid,
                                          dim3(256), 0, stream, use_pdl, w_bytes, q8_qs, q8_ds, out,
                                          w.rows, w.cols, m));
                    return;
                }
            }
            CUDA_CHECK(pdl_launch(s8tc_gemv_16r_sk_kernel<Fmt, BT, 4, OutF32, k_ev>, grid, dim3(128),
                                  0, stream, use_pdl, w_bytes, q8_qs, q8_ds, out, w.rows, w.cols,
                                  m));
        }
    };
    if (gm > 1u) {
        dispatch_tile(std::integral_constant<l2::Evict, l2::Evict::none>{});
    } else {
        dispatch_tile(std::integral_constant<l2::Evict, Evict>{});
    }
}

template <weights::DenseFormat Fmt, l2::Evict Evict>
void launch_s8tc_gemv_fmt(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                          void* out_bf16, float* out_f32, int sms, float* split_partial,
                          uint32_t* split_done, cudaStream_t stream) {
    void* out = (out_f32 != nullptr) ? static_cast<void*>(out_f32) : out_bf16;
    const int n_tiles = (w.rows + 15) >> 4;
    const int n_blks = w.cols >> 5;
    if (m <= 8 && split_partial != nullptr && split_done != nullptr && n_tiles <= 128 &&
        n_blks >= 32) {
        int split_k = 1;
        if (n_tiles < sms) {
            const int max_sk = std::min({16, n_blks / 4, 1024 / n_tiles});
            for (int cand : {16, 8, 4, 2}) {
                if (cand <= max_sk && n_tiles * cand <= 2 * sms) {
                    split_k = cand;
                    break;
                }
            }
            if (split_k == 1 && max_sk >= 2) split_k = 2;
        }
        if (split_k > 1) {
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));
            const auto* w_bytes = static_cast<const uint8_t*>(w.data);
            const bool use_pdl = pdl_active();
            const int mode = (out_f32 != nullptr ? 2 : 0) | (m == 1 ? 1 : 0);
            auto launch = [&](auto out_c, auto m1_c) {
                CUDA_CHECK(pdl_launch(
                    s8tc_gemv_16r_splitk_fused_kernel<Fmt, decltype(out_c)::value,
                                                      decltype(m1_c)::value, Evict>,
                    grid, dim3(128), 0, stream, use_pdl, w_bytes, q8_qs, q8_ds, split_partial,
                    split_done, out, w.rows, w.cols, m));
            };
            switch (mode) {
                case 3: launch(std::true_type{}, std::true_type{}); break;
                case 2: launch(std::true_type{}, std::false_type{}); break;
                case 1: launch(std::false_type{}, std::true_type{}); break;
                default: launch(std::false_type{}, std::false_type{}); break;
            }
            return;
        }
    }
    if (out_f32 != nullptr) {
        if (m <= 8) {
            launch_s8tc_gemv_bt<Fmt, 1, true, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else if (m <= 16) {
            launch_s8tc_gemv_bt<Fmt, 2, true, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else {
            launch_s8tc_gemv_bt<Fmt, 4, true, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        }
    } else {
        if (m <= 8) {
            launch_s8tc_gemv_bt<Fmt, 1, false, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else if (m <= 16) {
            launch_s8tc_gemv_bt<Fmt, 2, false, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else if (m > 64 && n_tiles >= sms && n_tiles <= 256) {
            launch_s8tc_gemv_bt<Fmt, 8, false, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        } else {
            launch_s8tc_gemv_bt<Fmt, 4, false, Evict>(w, m, q8_qs, q8_ds, out, sms, stream);
        }
    }
}

template <class Fn>
void dispatch_s8tc_fmt(weights::DenseFormat fmt, const char* msg, Fn&& fn) {
    using F = weights::DenseFormat;
    switch (fmt) {
        case F::q4_0: fn(std::integral_constant<F, F::q4_0>{}); break;
        case F::q5_0: fn(std::integral_constant<F, F::q5_0>{}); break;
        case F::q8_0: fn(std::integral_constant<F, F::q8_0>{}); break;
        case F::q4_k: fn(std::integral_constant<F, F::q4_k>{}); break;
        case F::q5_k: fn(std::integral_constant<F, F::q5_k>{}); break;
        case F::q6_k: fn(std::integral_constant<F, F::q6_k>{}); break;
        case F::iq4_nl: fn(std::integral_constant<F, F::iq4_nl>{}); break;
        case F::iq4_xs: fn(std::integral_constant<F, F::iq4_xs>{}); break;
        default: SEPPIA_CHECK(false, msg);
    }
}

template <weights::DenseFormat Fmt>
void launch_s8tc_gemv_evict(const weights::Dense& w, int m, const int32_t* q8_qs,
                            const float2* q8_ds, void* out_bf16, float* out_f32, int sms,
                            bool use_l2, float* split_partial, uint32_t* split_done,
                            cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_s8tc_gemv_fmt<Fmt, std::decay_t<decltype(ev_c)>::value>(
            w, m, q8_qs, q8_ds, out_bf16, out_f32, sms, split_partial, split_done, stream);
    });
}

template <weights::DenseFormat Fmt>
void launch_s8tc_gated_mix_fmt(const weights::Dense& w, int m, const int32_t* q8_qs,
                               const float2* q8_ds, const __nv_bfloat16* xn, uint16_t* out_bf16,
                               int32_t* qs_o, float2* ds_o, const GatedMixSpec& spec, int sms,
                               bool use_l2, cudaStream_t stream) {
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    auto* tap = static_cast<uint16_t*>(spec.tap_out);
    const int n_blks = w.cols >> 5;
    const int n_qblk = spec.group_dim >> 5;
    const bool use_pdl = (m <= 16) && pdl_active();
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (m == 1 && n_blks == 8) {
            int split_s = 1;
            if (n_qblk <= k_mix_max_qblks) {
                if (sms > 2 * n_qblk) split_s = 4;
                else if (sms >= 2 * n_qblk) split_s = 2;
            }
            MixSplitScratch ms{};
            if (split_s > 1) {
                ms = ensure_mix_split_scratch(stream, true);
                if (ms.partial == nullptr || ms.done == nullptr) {
                    perf::state().note("s8tc_mix_split_unwarmed",
                                       "s8tc_gated_mix_m1 fell back to split_s=1 during capture");
                    split_s = 1;
                }
            }
            if (split_s == 4) {
                const dim3 grid(static_cast<unsigned>(n_qblk), 4u);
                CUDA_CHECK(pdl_launch(s8tc_gated_mix_m1_kernel<Fmt, 4, k_ev>, grid, dim3(128), 0,
                                      stream, use_pdl, w_bytes, q8_qs, q8_ds, xn, ms.partial,
                                      ms.done, out_bf16, tap, spec.tap_col_offset, qs_o, ds_o,
                                      spec.group_dim));
            } else if (split_s == 2) {
                const dim3 grid(static_cast<unsigned>(n_qblk), 2u);
                CUDA_CHECK(pdl_launch(s8tc_gated_mix_m1_kernel<Fmt, 2, k_ev>, grid, dim3(256), 0,
                                      stream, use_pdl, w_bytes, q8_qs, q8_ds, xn, ms.partial,
                                      ms.done, out_bf16, tap, spec.tap_col_offset, qs_o, ds_o,
                                      spec.group_dim));
            } else {
                const dim3 grid(static_cast<unsigned>(n_qblk), 1u);
                CUDA_CHECK(pdl_launch(s8tc_gated_mix_m1_kernel<Fmt, 1, k_ev>, grid, dim3(512), 0,
                                      stream, use_pdl, w_bytes, q8_qs, q8_ds, xn, nullptr, nullptr,
                                      out_bf16, tap, spec.tap_col_offset, qs_o, ds_o,
                                      spec.group_dim));
            }
        } else if (m <= 8) {
            const dim3 grid(static_cast<unsigned>(n_qblk), 1u);
            CUDA_CHECK(pdl_launch(s8tc_gated_mix_kernel<Fmt, 1, k_ev>, grid, dim3(256), 0, stream,
                                  use_pdl, w_bytes, q8_qs, q8_ds, xn, out_bf16, tap,
                                  spec.tap_row_elems, spec.tap_col_offset, qs_o, ds_o,
                                  spec.group_dim, w.cols, m));
        } else if (m <= 16) {
            const dim3 grid(static_cast<unsigned>(n_qblk), 1u);
            CUDA_CHECK(pdl_launch(s8tc_gated_mix_kernel<Fmt, 2, k_ev>, grid, dim3(256), 0, stream,
                                  use_pdl, w_bytes, q8_qs, q8_ds, xn, out_bf16, tap,
                                  spec.tap_row_elems, spec.tap_col_offset, qs_o, ds_o,
                                  spec.group_dim, w.cols, m));
        } else {
            const dim3 grid(static_cast<unsigned>(n_qblk),
                            static_cast<unsigned>((m + 31) / 32));
            s8tc_gated_mix_kernel<Fmt, 4, k_ev><<<grid, 256, 0, stream>>>(
                w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems, spec.tap_col_offset,
                qs_o, ds_o, spec.group_dim, w.cols, m);
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

template <weights::DenseFormat Fmt, bool IsM1, int WarpsPerTile>
void launch_s8tc_silu_q8_cfg(const uint8_t* w_bytes, int rows, int cols, int m, dim3 grid,
                             const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                             uint32_t* split_done, uint16_t* silu_bf16_out, float* tail_out,
                             int32_t* q8_qs_out, float2* q8_ds_out, const SiluQ8Spec& spec,
                             bool use_l2, cudaStream_t stream) {
    const bool use_pdl = pdl_active();
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        CUDA_CHECK(pdl_launch(
            s8tc_silu_q8_fused_kernel<Fmt, IsM1, WarpsPerTile, std::decay_t<decltype(ev_c)>::value>,
            grid, dim3(WarpsPerTile * 64), 0, stream, use_pdl, w_bytes, q8_qs, q8_ds, split_partial,
            split_done, silu_bf16_out, tail_out, q8_qs_out, q8_ds_out, rows, cols, m,
            spec.silu_rows, spec.tail_rows, spec.pre_scale, spec.tail_scale));
    });
}

template <weights::DenseFormat Fmt>
void launch_s8tc_swiglu_q8_fmt(const uint8_t* wg, const uint8_t* wu, int rows, int cols, int m,
                               dim3 grid, const int32_t* q8_qs, const float2* q8_ds,
                               float* split_partial, uint32_t* split_done, uint16_t* out_bf16,
                               int32_t* qs_o, float2* ds_o, bool use_l2, cudaStream_t stream) {
    const bool use_pdl = pdl_active();
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (m == 1) {
            CUDA_CHECK(pdl_launch(s8tc_swiglu_q8_kernel<Fmt, true, k_ev>, grid, dim3(256), 0,
                                  stream, use_pdl, wg, wu, q8_qs, q8_ds, split_partial, split_done,
                                  out_bf16, qs_o, ds_o, rows, cols, m));
        } else {
            CUDA_CHECK(pdl_launch(s8tc_swiglu_q8_kernel<Fmt, false, k_ev>, grid, dim3(256), 0,
                                  stream, use_pdl, wg, wu, q8_qs, q8_ds, split_partial, split_done,
                                  out_bf16, qs_o, ds_o, rows, cols, m));
        }
    });
}

}  // namespace

void repack_to_s8tc(const void* src_raw, weights::DenseFormat fmt, int rows, int cols,
                    void* dst_tiles, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(src_raw != nullptr && dst_tiles != nullptr, "dense::repack_to_s8tc: null pointer");
    SEPPIA_CHECK(s8tc_matrix_bytes(fmt, rows, cols) > 0,
                 "dense::repack_to_s8tc: unsupported format or alignment");
    (void)ensure_mix_split_scratch(stream, true);
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    const auto* raw = static_cast<const uint8_t*>(src_raw);
    dispatch_s8tc_fmt(fmt, "dense::repack_to_s8tc: unsupported format", [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        std::size_t row_bytes = 0;
        if constexpr (k_fmt == weights::DenseFormat::q4_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ4_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q5_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ5_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q8_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ8_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q4_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ4_K);
        } else if constexpr (k_fmt == weights::DenseFormat::q5_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ5_K);
        } else if constexpr (k_fmt == weights::DenseFormat::q6_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ6_K);
        } else if constexpr (k_fmt == weights::DenseFormat::iq4_nl) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockIQ4_NL);
        } else {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockIQ4_XS);
        }
        repack_s8tc_kernel<k_fmt><<<grid, 128, 0, stream>>>(raw, dst_tiles, rows, cols, row_bytes);
    });
    CUDA_CHECK(cudaGetLastError());
}

namespace detail {

void s8tc_dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_dequant_rows: invalid descriptor");
    const int n_blks = w.cols >> 5;
    const int n_tiles = (w.rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    dispatch_s8tc_fmt(w.format, "dense::s8tc_dequant_rows: unsupported format", [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        dequant_s8tc_bf16_kernel<k_fmt><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(w.data), static_cast<__nv_bfloat16*>(out_bf16), w.rows,
            w.cols);
    });
    CUDA_CHECK(cudaGetLastError());
}

void s8tc_dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales,
                           Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_dequant_fp8_rows: invalid descriptor");
    const int n_tiles = (w.rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>(n_tiles));
    dispatch_s8tc_fmt(
        w.format, "dense::s8tc_dequant_fp8_rows: unsupported format", [&](auto fmt_c) {
            constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
            dequant_s8tc_fp8_kernel<k_fmt><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(w.data), static_cast<uint8_t*>(out_fp8), out_scales,
                w.rows, w.cols);
        });
    CUDA_CHECK(cudaGetLastError());
}

void s8tc_gemv_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                  void* out_bf16, float* out_f32, int sms, bool use_l2, Stream stream,
                  float* split_partial, uint32_t* split_done) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_gemv_q8: invalid descriptor");
    dispatch_s8tc_fmt(w.format, "dense::s8tc_gemv_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_gemv_evict<std::decay_t<decltype(fmt_c)>::value>(
            w, m, q8_qs, q8_ds, out_bf16, out_f32, sms, use_l2, split_partial, split_done, stream);
    });
}

void s8tc_gated_mix_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                       const __nv_bfloat16* xn, uint16_t* out_bf16, int32_t* q8_qs_out,
                       float2* q8_ds_out, const GatedMixSpec& spec, int sms, bool use_l2,
                       Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && spec.groups == 4 &&
                     (spec.group_dim % 32) == 0 && w.rows == spec.groups * spec.group_dim &&
                     s8tc_supports_format(w.format),
                 "dense::s8tc_gated_mix_q8: invalid descriptor");
    int32_t* qs_o = spec.emit_q8 ? q8_qs_out : nullptr;
    float2* ds_o = spec.emit_q8 ? q8_ds_out : nullptr;
    dispatch_s8tc_fmt(w.format, "dense::s8tc_gated_mix_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_gated_mix_fmt<std::decay_t<decltype(fmt_c)>::value>(
            w, m, q8_qs, q8_ds, xn, out_bf16, qs_o, ds_o, spec, sms, use_l2, stream);
    });
    CUDA_CHECK(cudaGetLastError());
}

void s8tc_silu_q8_fused(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                        float* split_partial, uint32_t* split_done, uint16_t* silu_bf16_out,
                        float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out,
                        const SiluQ8Spec& spec, int sms, bool use_l2, Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && s8tc_supports_format(w.format) &&
                     m >= 1 && m <= 8 && (spec.silu_rows % 32) == 0 && spec.tail_rows >= 0 &&
                     spec.tail_rows <= 32,
                 "dense::s8tc_silu_q8_fused: invalid descriptor");
    const int row_pairs = (w.rows + 31) >> 5;
    const int n_blks = w.cols >> 5;
    const int eff_sms = std::max(1, sms);
    const int max_partial_tiles = 4096 / m;
    const int max_sk = std::min({32, std::max(1, n_blks / 4),
                                 std::max(1, max_partial_tiles / row_pairs)});
    const int target_ctas = eff_sms + (eff_sms >> 2);
    int split_k = 1;
    for (int cand : {32, 16, 8, 4, 2}) {
        if (cand > max_sk) continue;
        if ((n_blks % cand) == 0 && row_pairs * cand <= target_ctas) {
            split_k = cand;
            break;
        }
    }
    if (split_k == 1 && max_sk >= 2) {
        for (int cand : {32, 16, 8, 4, 2}) {
            if (cand <= max_sk && row_pairs * cand <= target_ctas) {
                split_k = cand;
                break;
            }
        }
        if (split_k == 1) split_k = 2;
    }
    const dim3 grid(static_cast<unsigned>(row_pairs), static_cast<unsigned>(split_k));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const bool use_8w = (m == 1) && (n_blks >= split_k * 32);
    dispatch_s8tc_fmt(w.format, "dense::s8tc_silu_q8_fused: unsupported format", [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        if (use_8w) {
            launch_s8tc_silu_q8_cfg<k_fmt, true, 8>(w_bytes, w.rows, w.cols, m, grid, q8_qs, q8_ds,
                                                    split_partial, split_done, silu_bf16_out,
                                                    tail_out, q8_qs_out, q8_ds_out, spec, use_l2,
                                                    stream);
        } else if (m == 1) {
            launch_s8tc_silu_q8_cfg<k_fmt, true, 4>(w_bytes, w.rows, w.cols, m, grid, q8_qs, q8_ds,
                                                    split_partial, split_done, silu_bf16_out,
                                                    tail_out, q8_qs_out, q8_ds_out, spec, use_l2,
                                                    stream);
        } else {
            launch_s8tc_silu_q8_cfg<k_fmt, false, 4>(w_bytes, w.rows, w.cols, m, grid, q8_qs, q8_ds,
                                                     split_partial, split_done, silu_bf16_out,
                                                     tail_out, q8_qs_out, q8_ds_out, spec, use_l2,
                                                     stream);
        }
    });
}

void s8tc_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                    const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                    uint32_t* split_done, uint16_t* out_bf16, int32_t* q8_qs_out,
                    float2* q8_ds_out, bool emit_q8, int sms, bool use_l2, Stream stream) {
    SEPPIA_CHECK(w_gate.layout == weights::DenseLayout::s8tc_16x32 &&
                     w_up.layout == weights::DenseLayout::s8tc_16x32 &&
                     w_gate.format == w_up.format && s8tc_supports_format(w_gate.format) &&
                     m >= 1 && m <= 8 && (w_gate.rows % 32) == 0,
                 "dense::s8tc_swiglu_q8: invalid descriptor");
    const int row_pairs = w_gate.rows >> 5;
    const int n_blks = w_gate.cols >> 5;
    const int eff_sms = std::max(1, sms);
    const int max_partial_tiles = 4096 / m;
    int split_k = 1;
    if (row_pairs <= 64) {
        const int max_sk = std::min({16, std::max(1, n_blks / 4),
                                     std::max(1, max_partial_tiles / (2 * row_pairs))});
        split_k = std::clamp(eff_sms / row_pairs, 1, max_sk);
    }
    const dim3 grid(static_cast<unsigned>(row_pairs), static_cast<unsigned>(split_k));
    const auto* wg = static_cast<const uint8_t*>(w_gate.data);
    const auto* wu = static_cast<const uint8_t*>(w_up.data);
    int32_t* qs_o = emit_q8 ? q8_qs_out : nullptr;
    float2* ds_o = emit_q8 ? q8_ds_out : nullptr;
    dispatch_s8tc_fmt(w_gate.format, "dense::s8tc_swiglu_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_swiglu_q8_fmt<std::decay_t<decltype(fmt_c)>::value>(
            wg, wu, w_gate.rows, w_gate.cols, m, grid, q8_qs, q8_ds, split_partial, split_done,
            out_bf16, qs_o, ds_o, use_l2, stream);
    });
}

}  // namespace detail

namespace {

constexpr int k_s8tc_topk_max_m = 128;
constexpr int k_s8tc_topk_max_k = 64;
constexpr int k_s8tc_topk_max_blocks = 256;

template <bool KBlockMajor>
__global__ void __launch_bounds__(128)
quantize_x_q8_topk_s8tc_kernel(const __nv_bfloat16* __restrict__ x, int m, int cols, int nblocks,
                               int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    if (idx >= m * nblocks) return;
    const int mi = idx / nblocks;
    const int b = idx - mi * nblocks;
    const float xf = __bfloat162float(
        x[static_cast<std::size_t>(mi) * static_cast<std::size_t>(cols) +
          static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(lane)]);
    float amax = fabsf(xf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    const std::size_t dst_idx =
        KBlockMajor ? (static_cast<std::size_t>(b) * static_cast<std::size_t>(m) +
                       static_cast<std::size_t>(mi))
                    : static_cast<std::size_t>(idx);
    if ((lane & 3) == 0) {
        q8_qs[dst_idx * 8u + static_cast<std::size_t>(lane >> 2)] =
            static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) q8_ds[dst_idx] = make_float2(d, 0.0f);
}

template <l2::Evict Evict>
__device__ __forceinline__ RawTile<weights::DenseFormat::q6_k>
fetch_q6k_stream_tile(const void* __restrict__ tile_ptr, int lane, int gid, uint64_t wpol) {
    const auto* t = static_cast<const detail::S8tcTileQ6_K*>(tile_ptr);
    RawTile<weights::DenseFormat::q6_k> rt{};
    rt.ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
    rt.qh = l2::ld_stream_u32<Evict>(&t->qh[lane], wpol);
    rt.sc0 = __ldg(&t->sc[gid]);
    rt.sc1 = __ldg(&t->sc[gid + 8]);
    return rt;
}

template <int BT, l2::Evict Evict>
__global__ void __launch_bounds__(128, (BT >= 8) ? 3 : 4)
s8tc_q6k_argmax_stage1_kernel(const uint8_t* __restrict__ w_tiles, int cols, int valid_vocab,
                              int m_total, const int32_t* __restrict__ q8_qs,
                              const float2* __restrict__ q8_ds, float* __restrict__ stage_vals,
                              int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_m_tile = BT * 8;
    __shared__ float sm_best_v[k_warps][k_m_tile];
    __shared__ int32_t sm_best_i[k_warps][k_m_tile];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * k_m_tile;
    if (m_base >= m_total) return;
    const int m_rem = min(k_m_tile, m_total - m_base);

    for (int i = tid; i < k_warps * k_m_tile; i += 128) {
        const int w = i / k_m_tile;
        const int pm = i - w * k_m_tile;
        sm_best_v[w][pm] = -INFINITY;
        sm_best_i[w][pm] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int nblocks = cols >> 5;
    const int n_tiles = (valid_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x) * k_warps;
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<weights::DenseFormat::q6_k>();
    const uint64_t wpol = l2::policy<Evict>();

    const int32_t* qs_m = q8_qs + static_cast<std::size_t>(m_base) * nblocks * 8u;
    const float2* ds_m = q8_ds + static_cast<std::size_t>(m_base) * nblocks;

    for (int tile_idx = static_cast<int>(blockIdx.x) * k_warps + warp; tile_idx < n_tiles;
         tile_idx += tile_stride) {
        const uint8_t* tile_row =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) * k_tb;
        float acc[BT][4];
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            acc[bt][0] = 0.0f;
            acc[bt][1] = 0.0f;
            acc[bt][2] = 0.0f;
            acc[bt][3] = 0.0f;
        }

        RawTile<weights::DenseFormat::q6_k> cur =
            fetch_q6k_stream_tile<Evict>(tile_row, lane, gid, wpol);
        for (int blk = 0; blk < nblocks; ++blk) {
            RawTile<weights::DenseFormat::q6_k> nxt{};
            if (blk + 1 < nblocks) {
                nxt = fetch_q6k_stream_tile<Evict>(
                    tile_row + static_cast<std::size_t>(blk + 1) * k_tb, lane, gid, wpol);
            }
            mma_raw_tile_step<weights::DenseFormat::q6_k, BT>(cur, qs_m, ds_m, nblocks, blk, m_rem,
                                                              gid, gth, acc);
            cur = nxt;
        }

        const int r0 = tile_idx * 16 + gid;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < valid_vocab);
        const bool ok1 = (r1 < valid_vocab);

#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            const int c0 = bt * 8 + 2 * gth;
            const int c1 = c0 + 1;
            {
                float bv = (c0 < m_rem && ok0) ? acc[bt][0] : -INFINITY;
                int32_t bi = (c0 < m_rem && ok0) ? r0 : 0x7FFFFFFF;
                const float v1 = (c0 < m_rem && ok1) ? acc[bt][2] : -INFINITY;
                const int32_t i1 = (c0 < m_rem && ok1) ? r1 : 0x7FFFFFFF;
                if (common::topk_better(v1, i1, bv, bi)) {
                    bv = v1;
                    bi = i1;
                }
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (common::topk_better(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (gid == 0 && c0 < m_rem &&
                    common::topk_better(bv, bi, sm_best_v[warp][c0], sm_best_i[warp][c0])) {
                    sm_best_v[warp][c0] = bv;
                    sm_best_i[warp][c0] = bi;
                }
            }
            {
                float bv = (c1 < m_rem && ok0) ? acc[bt][1] : -INFINITY;
                int32_t bi = (c1 < m_rem && ok0) ? r0 : 0x7FFFFFFF;
                const float v1 = (c1 < m_rem && ok1) ? acc[bt][3] : -INFINITY;
                const int32_t i1 = (c1 < m_rem && ok1) ? r1 : 0x7FFFFFFF;
                if (common::topk_better(v1, i1, bv, bi)) {
                    bv = v1;
                    bi = i1;
                }
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (common::topk_better(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (gid == 0 && c1 < m_rem &&
                    common::topk_better(bv, bi, sm_best_v[warp][c1], sm_best_i[warp][c1])) {
                    sm_best_v[warp][c1] = bv;
                    sm_best_i[warp][c1] = bi;
                }
            }
        }
    }
    __syncthreads();

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    if (tid < m_rem) {
        float bv = sm_best_v[0][tid];
        int32_t bi = sm_best_i[0][tid];
#pragma unroll
        for (int w = 1; w < k_warps; ++w) {
            if (common::topk_better(sm_best_v[w][tid], sm_best_i[w][tid], bv, bi)) {
                bv = sm_best_v[w][tid];
                bi = sm_best_i[w][tid];
            }
        }
        const std::size_t off =
            static_cast<std::size_t>(m_base + tid) * static_cast<std::size_t>(n_blocks) +
            static_cast<std::size_t>(blk);
        stage_vals[off] = bv;
        stage_ids[off] = bi;
    }
}

__global__ void __launch_bounds__(256)
s8tc_argmax_merge_kernel(const float* __restrict__ stage_vals,
                         const int32_t* __restrict__ stage_ids, int num_chunks,
                         int32_t* __restrict__ ids_out, float* __restrict__ vals_out) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t base = static_cast<std::size_t>(m) * static_cast<std::size_t>(num_chunks);

    float bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    for (int i = tid; i < num_chunks; i += 256) {
        const float v = __ldg(stage_vals + base + i);
        const int32_t id = __ldg(stage_ids + base + i);
        if (common::topk_better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (common::topk_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sm_v[warp] = bv;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sm_v[lane] : -INFINITY;
        int32_t wi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (common::topk_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            ids_out[m] = wi;
            if (vals_out != nullptr) vals_out[m] = wv;
        }
    }
}

template <int MaxK, l2::Evict Evict>
__global__ void __launch_bounds__(256, 3)
s8tc_q6k_topk_b8_8w_kernel(const uint8_t* __restrict__ w_tiles, int cols, int valid_vocab,
                           int m_total, int top_k, const int32_t* __restrict__ q8_qs,
                           const float2* __restrict__ q8_ds, float* __restrict__ stage_vals,
                           int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 8;
    constexpr int k_threads = 256;
    __shared__ int32_t sm_qs[64][8][9];
    __shared__ float sm_d[64][8];
    __shared__ float sm_red[2][k_warps][8][17];
    __shared__ float sm_vals[8][MaxK];
    __shared__ int32_t sm_ids[8][MaxK];
    __shared__ float sm_kth_v[8];
    __shared__ int32_t sm_kth_i[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = cols >> 5;
    for (int i = tid; i < m_total * nblocks * 8; i += k_threads) {
        const int pm = i / (nblocks * 8);
        const int rem = i - pm * (nblocks * 8);
        sm_qs[rem >> 3][pm][rem & 7] = __ldg(q8_qs + i);
    }
    for (int i = tid; i < m_total * nblocks; i += k_threads) {
        const int pm = i / nblocks;
        const int pb = i - pm * nblocks;
        sm_d[pb][pm] = __ldg(&q8_ds[i].x);
    }
    for (int i = tid; i < m_total * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < m_total) {
        sm_kth_v[tid] = -INFINITY;
        sm_kth_i[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int m0 = 2 * gth;
    const int m1 = m0 + 1;
    const int blk0 = (warp * nblocks) >> 3;
    const int blk1 = ((warp + 1) * nblocks) >> 3;
    const int n_tiles = (valid_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x);
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<weights::DenseFormat::q6_k>();
    const uint64_t wpol = l2::policy<Evict>();
    const int mi = tid >> 4;
    const int ri = tid & 15;
    const int half_w = (tid >> 4) & 1;

    int iter = 0;
    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles;
         tile_idx += tile_stride, ++iter) {
        const uint8_t* tile_row =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) * k_tb;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (blk0 < blk1) {
            RawTile<weights::DenseFormat::q6_k> cur = fetch_q6k_stream_tile<Evict>(
                tile_row + static_cast<std::size_t>(blk0) * k_tb, lane, gid, wpol);
            for (int blk = blk0; blk < blk1; ++blk) {
                RawTile<weights::DenseFormat::q6_k> nxt{};
                if (blk + 1 < blk1) {
                    nxt = fetch_q6k_stream_tile<Evict>(
                        tile_row + static_cast<std::size_t>(blk + 1) * k_tb, lane, gid, wpol);
                }
                const uint32_t a0 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.x >> 0) & 0x0F0F0F0Fu) | ((cur.qh << 4) & 0x30303030u)),
                    0x20202020));
                const uint32_t a2 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.x >> 4) & 0x0F0F0F0Fu) | ((cur.qh << 2) & 0x30303030u)),
                    0x20202020));
                const uint32_t a1 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.y >> 0) & 0x0F0F0F0Fu) | ((cur.qh >> 0) & 0x30303030u)),
                    0x20202020));
                const uint32_t a3 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.y >> 4) & 0x0F0F0F0Fu) | ((cur.qh >> 2) & 0x30303030u)),
                    0x20202020));
                const float2 f0 = __half22float2(cur.sc0);
                const float2 f1 = __half22float2(cur.sc1);

                const uint32_t b0 =
                    (gid < m_total) ? static_cast<uint32_t>(sm_qs[blk][gid][gth]) : 0u;
                const uint32_t b1 =
                    (gid < m_total) ? static_cast<uint32_t>(sm_qs[blk][gid][gth + 4]) : 0u;
                int32_t s[4] = {0, 0, 0, 0};
                const uint32_t a_lo[4] = {a0, a1, 0u, 0u};
                mma_m16n8k32_s8(s, a_lo, b0, 0u);
                int32_t h[4] = {0, 0, 0, 0};
                const uint32_t a_hi[4] = {0u, 0u, a2, a3};
                mma_m16n8k32_s8(h, a_hi, 0u, b1);

                const float d0 = (m0 < m_total) ? sm_d[blk][m0] : 0.0f;
                const float d1 = (m1 < m_total) ? sm_d[blk][m1] : 0.0f;
                acc0 = fmaf(d0, fmaf(f0.x, static_cast<float>(s[0]), f0.y * static_cast<float>(h[0])), acc0);
                acc1 = fmaf(d1, fmaf(f0.x, static_cast<float>(s[1]), f0.y * static_cast<float>(h[1])), acc1);
                acc2 = fmaf(d0, fmaf(f1.x, static_cast<float>(s[2]), f1.y * static_cast<float>(h[2])), acc2);
                acc3 = fmaf(d1, fmaf(f1.x, static_cast<float>(s[3]), f1.y * static_cast<float>(h[3])), acc3);
                cur = nxt;
            }
        }

        const int st = iter & 1;
        if (m0 < m_total) {
            sm_red[st][warp][m0][gid] = acc0;
            sm_red[st][warp][m0][gid + 8] = acc2;
        }
        if (m1 < m_total) {
            sm_red[st][warp][m1][gid] = acc1;
            sm_red[st][warp][m1][gid + 8] = acc3;
        }
        __syncthreads();

        if (tid < 128) {
            const int r0 = tile_idx * 16;
            const int row_id = r0 + ri;
            const bool active = (mi < m_total) && (row_id < valid_vocab);
            const float sum =
                active ? round_bf16(((sm_red[st][0][mi][ri] + sm_red[st][1][mi][ri]) +
                                     (sm_red[st][2][mi][ri] + sm_red[st][3][mi][ri])) +
                                    ((sm_red[st][4][mi][ri] + sm_red[st][5][mi][ri]) +
                                     (sm_red[st][6][mi][ri] + sm_red[st][7][mi][ri])))
                       : -INFINITY;
            const bool beat =
                active && common::topk_better(sum, row_id, sm_kth_v[mi], sm_kth_i[mi]);
            const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
            if (hit != 0u) {
                if (active) sm_red[st][0][mi][ri] = sum;
                __syncwarp();
                const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
                if (ri == 0 && m_bits != 0u) {
                    uint32_t bits = m_bits;
                    while (bits != 0u) {
                        const int k = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        common::insert_topk_smem(sm_vals[mi], sm_ids[mi], top_k,
                                                 sm_red[st][0][mi][k], r0 + k);
                    }
                    sm_kth_v[mi] = sm_vals[mi][top_k - 1];
                    sm_kth_i[mi] = sm_ids[mi][top_k - 1];
                }
            }
        }
    }
    __syncthreads();

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < m_total * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[pm][pk];
        stage_ids[off] = sm_ids[pm][pk];
    }
}

template <int BT, int MaxK, l2::Evict Evict>
__global__ void __launch_bounds__(128, (BT >= 8) ? 2 : 4)
s8tc_q6k_topk_stage1_kernel(const uint8_t* __restrict__ w_tiles, int cols, int valid_vocab,
                            int m_total, int top_k, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, float* __restrict__ stage_vals,
                            int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_threads = 128;
    constexpr int k_m_tile = BT * 8;
    __shared__ float sm_red[2][k_warps][8][17];
    __shared__ float sm_vals[k_m_tile][MaxK];
    __shared__ int32_t sm_ids[k_m_tile][MaxK];
    __shared__ float sm_kth_v[k_m_tile];
    __shared__ int32_t sm_kth_i[k_m_tile];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * k_m_tile;
    if (m_base >= m_total) return;
    const int m_rem = min(k_m_tile, m_total - m_base);

    for (int i = tid; i < m_rem * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    for (int i = tid; i < m_rem; i += k_threads) {
        sm_kth_v[i] = -INFINITY;
        sm_kth_i[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int nblocks = cols >> 5;
    const int blk0 = (warp * nblocks) >> 2;
    const int blk1 = ((warp + 1) * nblocks) >> 2;
    const int n_tiles = (valid_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x);
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<weights::DenseFormat::q6_k>();
    const uint64_t wpol = l2::policy<Evict>();

    const int32_t* qs_m = q8_qs + static_cast<std::size_t>(m_base) * nblocks * 8u;
    const float2* ds_m = q8_ds + static_cast<std::size_t>(m_base) * nblocks;

    const int m0 = 2 * gth;
    const int m1 = m0 + 1;
    const int mi = tid >> 4;
    const int ri = tid & 15;
    const int half_w = (tid >> 4) & 1;

    int step_idx = 0;
    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += tile_stride) {
        const uint8_t* tile_row =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) * k_tb;
        float acc[BT][4];
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            acc[bt][0] = 0.0f;
            acc[bt][1] = 0.0f;
            acc[bt][2] = 0.0f;
            acc[bt][3] = 0.0f;
        }

        if (blk0 < blk1) {
            RawTile<weights::DenseFormat::q6_k> cur = fetch_q6k_stream_tile<Evict>(
                tile_row + static_cast<std::size_t>(blk0) * k_tb, lane, gid, wpol);
            for (int blk = blk0; blk < blk1; ++blk) {
                RawTile<weights::DenseFormat::q6_k> nxt{};
                if (blk + 1 < blk1) {
                    nxt = fetch_q6k_stream_tile<Evict>(
                        tile_row + static_cast<std::size_t>(blk + 1) * k_tb, lane, gid, wpol);
                }
                mma_raw_tile_step<weights::DenseFormat::q6_k, BT>(cur, qs_m, ds_m, nblocks, blk,
                                                                  m_rem, gid, gth, acc);
                cur = nxt;
            }
        }

        const int r0 = tile_idx * 16;
        const int row_id = r0 + ri;
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            const int m_off = bt * 8;
            if (m_off >= m_rem) break;
            const int rem = m_rem - m_off;
            const int st = step_idx & 1;
            ++step_idx;
            if (m0 < rem) {
                sm_red[st][warp][m0][gid] = acc[bt][0];
                sm_red[st][warp][m0][gid + 8] = acc[bt][2];
            }
            if (m1 < rem) {
                sm_red[st][warp][m1][gid] = acc[bt][1];
                sm_red[st][warp][m1][gid + 8] = acc[bt][3];
            }
            __syncthreads();

            const int slot = m_off + mi;
            const bool active = (mi < rem) && (row_id < valid_vocab);
            const float sum =
                active ? round_bf16((sm_red[st][0][mi][ri] + sm_red[st][1][mi][ri]) +
                                    (sm_red[st][2][mi][ri] + sm_red[st][3][mi][ri]))
                       : -INFINITY;
            const bool beat =
                active && common::topk_better(sum, row_id, sm_kth_v[slot], sm_kth_i[slot]);
            const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
            if (hit != 0u) {
                if (active) sm_red[st][0][mi][ri] = sum;
                __syncwarp();
                const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
                if (ri == 0 && m_bits != 0u) {
                    uint32_t bits = m_bits;
                    while (bits != 0u) {
                        const int k = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        common::insert_topk_smem(sm_vals[slot], sm_ids[slot], top_k,
                                                 sm_red[st][0][mi][k], r0 + k);
                    }
                    sm_kth_v[slot] = sm_vals[slot][top_k - 1];
                    sm_kth_i[slot] = sm_ids[slot][top_k - 1];
                }
            }
        }
    }
    __syncthreads();

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < m_rem * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(m_base + pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[pm][pk];
        stage_ids[off] = sm_ids[pm][pk];
    }
}

template <int Warps>
struct Q6kPackSmem {
    uint4 a[Warps][32];
    float2 sc[Warps][16];
};

template <int Warps, int BT, int MaxK, bool IsArgmax>
struct TopkWideSmem {
    float vals[Warps][BT * 8][MaxK];
    int32_t ids[Warps][BT * 8][MaxK];
    float kth_v[Warps][BT * 8];
    int32_t kth_i[Warps][BT * 8];
    union {
        Q6kPackSmem<Warps> pack;
        float cand[Warps][8][17];
    } u;
};

template <int Warps, int BT, int MaxK>
struct TopkWideSmem<Warps, BT, MaxK, true> {
    struct {
        Q6kPackSmem<Warps> pack;
    } u;
};

template <int Warps, int BT, int MaxK, bool IsArgmax, l2::Evict Evict>
__global__ void __launch_bounds__(Warps * 32, (Warps == 8 && ((!IsArgmax && (BT * MaxK >= 64)) || (IsArgmax && BT >= 2))) ? 2 : 4)
s8tc_q6k_topk_wide_kernel(const uint8_t* __restrict__ w_tiles, int cols, int valid_vocab,
                          int m_total, int top_k, const int32_t* __restrict__ q8_qs,
                          const float2* __restrict__ q8_ds, float* __restrict__ stage_vals,
                          int32_t* __restrict__ stage_ids) {
    constexpr int k_warp_m = BT * 8;
    constexpr int k_cta_m = Warps * k_warp_m;
    __shared__ __align__(16) TopkWideSmem<Warps, BT, MaxK, IsArgmax> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * k_cta_m;
    if (m_base >= m_total) return;
    const int m_w = m_base + warp * k_warp_m;
    const bool warp_active = (m_w < m_total);
    const int loc_m = warp_active ? min(k_warp_m, m_total - m_w) : 0;

    float best_v[BT][2];
    int32_t best_i[BT][2];
    if constexpr (IsArgmax) {
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            best_v[bt][0] = -INFINITY;
            best_v[bt][1] = -INFINITY;
            best_i[bt][0] = 0x7FFFFFFF;
            best_i[bt][1] = 0x7FFFFFFF;
        }
    } else if (warp_active) {
        for (int i = lane; i < loc_m * top_k; i += 32) {
            const int pm = i / top_k;
            const int pk = i - pm * top_k;
            sm.vals[warp][pm][pk] = -INFINITY;
            sm.ids[warp][pm][pk] = 0x7FFFFFFF;
        }
        if (lane < loc_m) {
            sm.kth_v[warp][lane] = -INFINITY;
            sm.kth_i[warp][lane] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const int nblocks = cols >> 5;
    const int n_tiles = (valid_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x);
    constexpr std::size_t k_tb = detail::s8tc_tile_bytes_ct<weights::DenseFormat::q6_k>();
    const uint64_t wpol = l2::policy<Evict>();

    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += tile_stride) {
        const uint8_t* tile_row =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) * k_tb;
        float acc[BT][4];
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            acc[bt][0] = 0.0f;
            acc[bt][1] = 0.0f;
            acc[bt][2] = 0.0f;
            acc[bt][3] = 0.0f;
        }

        for (int blk_base = 0; blk_base < nblocks; blk_base += Warps) {
            const int my_blk = blk_base + warp;
            if (my_blk < nblocks) {
                const RawTile<weights::DenseFormat::q6_k> cur = fetch_q6k_stream_tile<Evict>(
                    tile_row + static_cast<std::size_t>(my_blk) * k_tb, lane, gid, wpol);
                const uint32_t a0 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.x >> 0) & 0x0F0F0F0Fu) | ((cur.qh << 4) & 0x30303030u)),
                    0x20202020));
                const uint32_t a2 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.x >> 4) & 0x0F0F0F0Fu) | ((cur.qh << 2) & 0x30303030u)),
                    0x20202020));
                const uint32_t a1 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.y >> 0) & 0x0F0F0F0Fu) | ((cur.qh >> 0) & 0x30303030u)),
                    0x20202020));
                const uint32_t a3 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.y >> 4) & 0x0F0F0F0Fu) | ((cur.qh >> 2) & 0x30303030u)),
                    0x20202020));
                sm.u.pack.a[warp][lane] = make_uint4(a0, a1, a2, a3);
                if (gth == 0) {
                    sm.u.pack.sc[warp][gid] = __half22float2(cur.sc0);
                    sm.u.pack.sc[warp][gid + 8] = __half22float2(cur.sc1);
                }
            }
            __syncthreads();

            if (warp_active) {
                const int k_lim = min(Warps, nblocks - blk_base);
#pragma unroll
                for (int ks = 0; ks < Warps; ++ks) {
                    if (ks >= k_lim) break;
                    const uint4 av = sm.u.pack.a[ks][lane];
                    const float2 f0 = sm.u.pack.sc[ks][gid];
                    const float2 f1 = sm.u.pack.sc[ks][gid + 8];
                    const std::size_t bm_off =
                        static_cast<std::size_t>(blk_base + ks) * static_cast<std::size_t>(m_total) +
                        static_cast<std::size_t>(m_w);
                    const int32_t* qs_b = q8_qs + bm_off * 8u;
                    const float2* ds_b = q8_ds + bm_off;
#pragma unroll
                    for (int bt = 0; bt < BT; ++bt) {
                        const int mg = bt * 8 + gid;
                        uint32_t b0 = 0u;
                        uint32_t b1 = 0u;
                        if (mg < loc_m) {
                            b0 = static_cast<uint32_t>(__ldg(qs_b + static_cast<std::size_t>(mg) * 8u +
                                                             static_cast<std::size_t>(gth)));
                            b1 = static_cast<uint32_t>(
                                __ldg(qs_b + static_cast<std::size_t>(mg) * 8u +
                                      static_cast<std::size_t>(gth + 4)));
                        }
                        int32_t s[4] = {0, 0, 0, 0};
                        const uint32_t a_lo[4] = {av.x, av.y, 0u, 0u};
                        mma_m16n8k32_s8(s, a_lo, b0, 0u);
                        int32_t h[4] = {0, 0, 0, 0};
                        const uint32_t a_hi[4] = {0u, 0u, av.z, av.w};
                        mma_m16n8k32_s8(h, a_hi, 0u, b1);

                        const int c0 = bt * 8 + 2 * gth;
                        const int c1 = c0 + 1;
                        const float d0 = (c0 < loc_m) ? __ldg(&ds_b[c0].x) : 0.0f;
                        const float d1 = (c1 < loc_m) ? __ldg(&ds_b[c1].x) : 0.0f;
                        acc[bt][0] = fmaf(
                            d0, fmaf(f0.x, static_cast<float>(s[0]), f0.y * static_cast<float>(h[0])),
                            acc[bt][0]);
                        acc[bt][1] = fmaf(
                            d1, fmaf(f0.x, static_cast<float>(s[1]), f0.y * static_cast<float>(h[1])),
                            acc[bt][1]);
                        acc[bt][2] = fmaf(
                            d0, fmaf(f1.x, static_cast<float>(s[2]), f1.y * static_cast<float>(h[2])),
                            acc[bt][2]);
                        acc[bt][3] = fmaf(
                            d1, fmaf(f1.x, static_cast<float>(s[3]), f1.y * static_cast<float>(h[3])),
                            acc[bt][3]);
                    }
                }
            }
            __syncthreads();
        }

        const int r0 = tile_idx * 16 + gid;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < valid_vocab);
        const bool ok1 = (r1 < valid_vocab);

        if constexpr (IsArgmax) {
            if (warp_active) {
#pragma unroll
                for (int bt = 0; bt < BT; ++bt) {
                    const int c0 = bt * 8 + 2 * gth;
                    const int c1 = c0 + 1;
                    {
                        float bv = (c0 < loc_m && ok0) ? acc[bt][0] : -INFINITY;
                        int32_t bi = (c0 < loc_m && ok0) ? r0 : 0x7FFFFFFF;
                        const float v1 = (c0 < loc_m && ok1) ? acc[bt][2] : -INFINITY;
                        const int32_t i1 = (c0 < loc_m && ok1) ? r1 : 0x7FFFFFFF;
                        if (common::topk_better(v1, i1, bv, bi)) {
                            bv = v1;
                            bi = i1;
                        }
#pragma unroll
                        for (int off = 16; off >= 4; off >>= 1) {
                            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                            if (common::topk_better(ov, oi, bv, bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (gid == 0 && c0 < loc_m &&
                            common::topk_better(bv, bi, best_v[bt][0], best_i[bt][0])) {
                            best_v[bt][0] = bv;
                            best_i[bt][0] = bi;
                        }
                    }
                    {
                        float bv = (c1 < loc_m && ok0) ? acc[bt][1] : -INFINITY;
                        int32_t bi = (c1 < loc_m && ok0) ? r0 : 0x7FFFFFFF;
                        const float v1 = (c1 < loc_m && ok1) ? acc[bt][3] : -INFINITY;
                        const int32_t i1 = (c1 < loc_m && ok1) ? r1 : 0x7FFFFFFF;
                        if (common::topk_better(v1, i1, bv, bi)) {
                            bv = v1;
                            bi = i1;
                        }
#pragma unroll
                        for (int off = 16; off >= 4; off >>= 1) {
                            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                            if (common::topk_better(ov, oi, bv, bi)) {
                                bv = ov;
                                bi = oi;
                            }
                        }
                        if (gid == 0 && c1 < loc_m &&
                            common::topk_better(bv, bi, best_v[bt][1], best_i[bt][1])) {
                            best_v[bt][1] = bv;
                            best_i[bt][1] = bi;
                        }
                    }
                }
            }
        } else {
            if (warp_active) {
#pragma unroll
                for (int bt = 0; bt < BT; ++bt) {
                    const int c0 = bt * 8 + 2 * gth;
                    const int c1 = c0 + 1;
                    const bool a0_ok = (c0 < loc_m);
                    const bool a1_ok = (c1 < loc_m);
                    const float v0 = (a0_ok && ok0) ? round_bf16(acc[bt][0]) : -INFINITY;
                    const float v2 = (a0_ok && ok1) ? round_bf16(acc[bt][2]) : -INFINITY;
                    const float v1 = (a1_ok && ok0) ? round_bf16(acc[bt][1]) : -INFINITY;
                    const float v3 = (a1_ok && ok1) ? round_bf16(acc[bt][3]) : -INFINITY;
                    bool beat = false;
                    if (a0_ok) {
                        const float kv = sm.kth_v[warp][c0];
                        const int32_t ki = sm.kth_i[warp][c0];
                        if ((ok0 && common::topk_better(v0, r0, kv, ki)) ||
                            (ok1 && common::topk_better(v2, r1, kv, ki))) {
                            beat = true;
                        }
                    }
                    if (a1_ok) {
                        const float kv = sm.kth_v[warp][c1];
                        const int32_t ki = sm.kth_i[warp][c1];
                        if ((ok0 && common::topk_better(v1, r0, kv, ki)) ||
                            (ok1 && common::topk_better(v3, r1, kv, ki))) {
                            beat = true;
                        }
                    }
                    if (__any_sync(0xFFFFFFFFu, beat)) {
                        const int t0 = 2 * gth;
                        const int t1 = t0 + 1;
                        sm.u.cand[warp][t0][gid] = v0;
                        sm.u.cand[warp][t0][gid + 8] = v2;
                        sm.u.cand[warp][t1][gid] = v1;
                        sm.u.cand[warp][t1][gid + 8] = v3;
                        __syncwarp();
                        if (lane < 8) {
                            const int cm = bt * 8 + lane;
                            if (cm < loc_m) {
                                const int row_base = tile_idx * 16;
                                float kv = sm.kth_v[warp][cm];
                                int32_t ki = sm.kth_i[warp][cm];
                                for (int k = 0; k < 16; ++k) {
                                    const int row_id = row_base + k;
                                    if (row_id >= valid_vocab) break;
                                    const float sv = sm.u.cand[warp][lane][k];
                                    if (common::topk_better(sv, row_id, kv, ki)) {
                                        common::insert_topk_smem(sm.vals[warp][cm],
                                                                 sm.ids[warp][cm], top_k, sv,
                                                                 row_id);
                                        kv = sm.vals[warp][cm][top_k - 1];
                                        ki = sm.ids[warp][cm][top_k - 1];
                                    }
                                }
                                sm.kth_v[warp][cm] = kv;
                                sm.kth_i[warp][cm] = ki;
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!warp_active) return;
    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    if constexpr (IsArgmax) {
        if (gid == 0) {
#pragma unroll
            for (int bt = 0; bt < BT; ++bt) {
                const int c0 = bt * 8 + 2 * gth;
                const int c1 = c0 + 1;
                if (c0 < loc_m) {
                    const std::size_t off =
                        static_cast<std::size_t>(m_w + c0) * static_cast<std::size_t>(n_blocks) +
                        static_cast<std::size_t>(blk);
                    stage_vals[off] = best_v[bt][0];
                    stage_ids[off] = best_i[bt][0];
                }
                if (c1 < loc_m) {
                    const std::size_t off =
                        static_cast<std::size_t>(m_w + c1) * static_cast<std::size_t>(n_blocks) +
                        static_cast<std::size_t>(blk);
                    stage_vals[off] = best_v[bt][1];
                    stage_ids[off] = best_i[bt][1];
                }
            }
        }
    } else {
        for (int i = lane; i < loc_m * top_k; i += 32) {
            const int pm = i / top_k;
            const int pk = i - pm * top_k;
            const std::size_t off =
                (static_cast<std::size_t>(m_w + pm) * static_cast<std::size_t>(n_blocks) +
                 static_cast<std::size_t>(blk)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(pk);
            stage_vals[off] = sm.vals[warp][pm][pk];
            stage_ids[off] = sm.ids[warp][pm][pk];
        }
    }
}

template <int Warps, int BT, int MaxK, bool IsArgmax>
void launch_s8tc_topk_wide(const uint8_t* w_tiles, int cols, int valid_vocab, int m, int top_k,
                           int n_blocks, const int32_t* q8_qs, const float2* q8_ds,
                           float* stage_vals, int32_t* stage_ids, bool use_l2, Stream stream) {
    constexpr int k_cta_m = Warps * BT * 8;
    const dim3 grid(static_cast<unsigned>(n_blocks),
                    static_cast<unsigned>((m + k_cta_m - 1) / k_cta_m));
    if (use_l2) {
        auto fn = s8tc_q6k_topk_wide_kernel<Warps, BT, MaxK, IsArgmax, l2::Evict::first>;
        if constexpr (!IsArgmax) {
            set_smem_carveout_once(fn, 100);
        }
        fn<<<grid, Warps * 32, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds,
                                            stage_vals, stage_ids);
    } else {
        auto fn = s8tc_q6k_topk_wide_kernel<Warps, BT, MaxK, IsArgmax, l2::Evict::none>;
        if constexpr (!IsArgmax) {
            set_smem_carveout_once(fn, 100);
        }
        fn<<<grid, Warps * 32, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds,
                                            stage_vals, stage_ids);
    }
}

template <int BT>
void launch_s8tc_argmax_bt(const uint8_t* w_tiles, int cols, int valid_vocab, int m, int n_blocks,
                           const int32_t* q8_qs, const float2* q8_ds, float* stage_vals,
                           int32_t* stage_ids, bool use_l2, Stream stream) {
    const dim3 grid(static_cast<unsigned>(n_blocks),
                    static_cast<unsigned>((m + BT * 8 - 1) / (BT * 8)));
    if (use_l2) {
        s8tc_q6k_argmax_stage1_kernel<BT, l2::Evict::first><<<grid, 128, 0, stream>>>(
            w_tiles, cols, valid_vocab, m, q8_qs, q8_ds, stage_vals, stage_ids);
    } else {
        s8tc_q6k_argmax_stage1_kernel<BT, l2::Evict::none><<<grid, 128, 0, stream>>>(
            w_tiles, cols, valid_vocab, m, q8_qs, q8_ds, stage_vals, stage_ids);
    }
}

template <int BT, int MaxK>
void launch_s8tc_topk_cfg(const uint8_t* w_tiles, int cols, int valid_vocab, int m, int top_k,
                          int n_blocks, const int32_t* q8_qs, const float2* q8_ds,
                          float* stage_vals, int32_t* stage_ids, bool use_l2, Stream stream) {
    if constexpr (BT == 1) {
        if ((cols >> 5) <= 64) {
            const dim3 grid(static_cast<unsigned>(n_blocks));
            if (use_l2) {
                auto fn = s8tc_q6k_topk_b8_8w_kernel<MaxK, l2::Evict::first>;
                set_smem_carveout_once(fn, 100);
                fn<<<grid, 256, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds,
                                             stage_vals, stage_ids);
            } else {
                auto fn = s8tc_q6k_topk_b8_8w_kernel<MaxK, l2::Evict::none>;
                set_smem_carveout_once(fn, 100);
                fn<<<grid, 256, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds,
                                             stage_vals, stage_ids);
            }
            return;
        }
    }
    const dim3 grid(static_cast<unsigned>(n_blocks),
                    static_cast<unsigned>((m + BT * 8 - 1) / (BT * 8)));
    if (use_l2) {
        auto fn = s8tc_q6k_topk_stage1_kernel<BT, MaxK, l2::Evict::first>;
        set_smem_carveout_once(fn, 100);
        fn<<<grid, 128, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds, stage_vals,
                                     stage_ids);
    } else {
        auto fn = s8tc_q6k_topk_stage1_kernel<BT, MaxK, l2::Evict::none>;
        set_smem_carveout_once(fn, 100);
        fn<<<grid, 128, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds, stage_vals,
                                     stage_ids);
    }
}

__global__ void __launch_bounds__(256)
s8tc_topk32_merge_bitonic_kernel(const float* __restrict__ stage_vals,
                                 const int32_t* __restrict__ stage_ids, int num_chunks, int top_k,
                                 int32_t* __restrict__ ids_out, float* __restrict__ vals_out) {
    __shared__ float sm_v[8][32];
    __shared__ int32_t sm_i[8][32];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = num_chunks * top_k;
    const std::size_t row_base = static_cast<std::size_t>(m) * static_cast<std::size_t>(total);

    float cur_v = -INFINITY;
    int32_t cur_i = 0x7FFFFFFF;
    for (int base = warp * 32; base < total; base += 256) {
        const int idx = base + lane;
        const bool in_b = idx < total;
        const float in_v = in_b ? __ldg(stage_vals + row_base + idx) : -INFINITY;
        const int32_t in_i = in_b ? __ldg(stage_ids + row_base + idx) : 0x7FFFFFFF;
        const float kth_v = __shfl_sync(0xFFFFFFFFu, cur_v, top_k - 1);
        const int32_t kth_i = __shfl_sync(0xFFFFFFFFu, cur_i, top_k - 1);
        const bool pass =
            in_b && (in_i != 0x7FFFFFFF) && common::topk_better(in_v, in_i, kth_v, kth_i);
        if (__ballot_sync(0xFFFFFFFFu, pass) == 0u) continue;
        float cand_v = pass ? in_v : -INFINITY;
        int32_t cand_i = pass ? in_i : 0x7FFFFFFF;
        common::warp_bitonic_sort32_asc(cand_v, cand_i, lane);
        if (common::topk_better(cand_v, cand_i, cur_v, cur_i)) {
            cur_v = cand_v;
            cur_i = cand_i;
        }
        common::warp_bitonic_merge32_desc(cur_v, cur_i, lane);
        if (lane >= top_k) {
            cur_v = -INFINITY;
            cur_i = 0x7FFFFFFF;
        }
    }
    sm_v[warp][lane] = cur_v;
    sm_i[warp][lane] = cur_i;
    __syncthreads();

    for (int stride = 4; stride >= 1; stride >>= 1) {
        if (warp < stride) {
            const float cand_v = sm_v[warp + stride][31 - lane];
            const int32_t cand_i = sm_i[warp + stride][31 - lane];
            if (common::topk_better(cand_v, cand_i, cur_v, cur_i)) {
                cur_v = cand_v;
                cur_i = cand_i;
            }
            common::warp_bitonic_merge32_desc(cur_v, cur_i, lane);
            if (lane >= top_k) {
                cur_v = -INFINITY;
                cur_i = 0x7FFFFFFF;
            }
            sm_v[warp][lane] = cur_v;
            sm_i[warp][lane] = cur_i;
        }
        __syncthreads();
    }

    if (warp == 0 && lane < top_k) {
        const std::size_t dst =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(lane);
        ids_out[dst] = cur_i;
        vals_out[dst] = cur_v;
    }
}

__global__ void __launch_bounds__(256)
s8tc_topk64_merge_kernel(const float* __restrict__ stage_vals,
                         const int32_t* __restrict__ stage_ids, int num_chunks, int top_k,
                         int32_t* __restrict__ ids_out, float* __restrict__ vals_out) {
    __shared__ float sm_vals[8][k_s8tc_topk_max_k];
    __shared__ int32_t sm_ids[8][k_s8tc_topk_max_k];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = num_chunks * top_k;
    const std::size_t row_base = static_cast<std::size_t>(m) * static_cast<std::size_t>(total);

    for (int k = lane; k < top_k; k += 32) {
        sm_vals[warp][k] = -INFINITY;
        sm_ids[warp][k] = 0x7FFFFFFF;
    }
    __syncwarp();

    for (int base = warp * 32; base < total; base += 256) {
        const int idx = base + lane;
        const bool in_b = idx < total;
        const float v = in_b ? __ldg(stage_vals + row_base + idx) : -INFINITY;
        const int32_t id = in_b ? __ldg(stage_ids + row_base + idx) : 0x7FFFFFFF;
        const bool pass = in_b && (id != 0x7FFFFFFF) &&
                          common::topk_better(v, id, sm_vals[warp][top_k - 1],
                                              sm_ids[warp][top_k - 1]);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask != 0u) {
            const int src = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const float sv = __shfl_sync(0xFFFFFFFFu, v, src);
            const int32_t si = __shfl_sync(0xFFFFFFFFu, id, src);
            if (lane == 0) {
                common::insert_topk_smem(sm_vals[warp], sm_ids[warp], top_k, sv, si);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int w = 1; w < 8; ++w) {
            for (int k = 0; k < top_k; ++k) {
                const int32_t id = sm_ids[w][k];
                if (id != 0x7FFFFFFF) {
                    common::insert_topk_smem(sm_vals[0], sm_ids[0], top_k, sm_vals[w][k], id);
                }
            }
        }
    }
    __syncthreads();

    for (int k = tid; k < top_k; k += 256) {
        const std::size_t dst =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(k);
        ids_out[dst] = sm_ids[0][k];
        vals_out[dst] = sm_vals[0][k];
    }
}

int choose_s8tc_topk_blocks(int valid_vocab, int sms, int mult_cap) noexcept {
    const int max_tiles = (valid_vocab + 15) / 16;
    if (sms <= 0) return std::min(k_s8tc_topk_max_blocks, max_tiles);
    const int mult = std::max(1, std::min(mult_cap, k_s8tc_topk_max_blocks / sms));
    const int wave_cap = std::min(k_s8tc_topk_max_blocks, mult * sms);
    return std::min(wave_cap, max_tiles);
}

}  // namespace

bool supports_s8tc_q6k_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= k_s8tc_topk_max_m && top_k >= 1 && top_k <= k_s8tc_topk_max_k &&
           w.format == weights::DenseFormat::q6_k && w.layout == weights::DenseLayout::s8tc_16x32 &&
           w.rows > 0 && w.cols > 0 && (w.cols % 256) == 0 && w.row_map == nullptr;
}

std::size_t s8tc_q6k_topk_scratch_bytes(int m, int cols, int valid_vocab, int top_k) noexcept {
    if (m <= 0 || cols <= 0 || valid_vocab <= 0 || top_k <= 0) return 0;
    const int nblocks = cols >> 5;
    const int chunks = std::min(k_s8tc_topk_max_blocks, (valid_vocab + 15) / 16);
    const std::size_t qs_b =
        math::align_up(static_cast<std::size_t>(m) * nblocks * 8u * sizeof(int32_t), 256u);
    const std::size_t ds_b =
        math::align_up(static_cast<std::size_t>(m) * nblocks * sizeof(float2), 256u);
    const std::size_t sv_b =
        math::align_up(static_cast<std::size_t>(m) * chunks * top_k * sizeof(float), 256u);
    const std::size_t si_b =
        math::align_up(static_cast<std::size_t>(m) * chunks * top_k * sizeof(int32_t), 256u);
    return qs_b + ds_b + sv_b + si_b;
}

void s8tc_q6k_topk(const void* x_bf16, int m, const weights::Dense& w, int valid_vocab, int top_k,
                   int32_t* ids_out, float* vals_out, void* scratch, std::size_t scratch_bytes,
                   const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && w.data && ids_out && scratch && (top_k == 1 || vals_out != nullptr),
                 "dense::s8tc_q6k_topk: null pointer");
    SEPPIA_CHECK(supports_s8tc_q6k_topk(w, m, top_k) && valid_vocab >= top_k &&
                     valid_vocab <= w.rows,
                 "dense::s8tc_q6k_topk: invalid shape or format");
    const std::size_t need = s8tc_q6k_topk_scratch_bytes(m, w.cols, valid_vocab, top_k);
    SEPPIA_CHECK(scratch_bytes >= need, "dense::s8tc_q6k_topk: scratch too small");

    const int nblocks = w.cols >> 5;
    const int sms = facts.sms;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const bool use_wide = (m > 8);
    const int mult_cap = (top_k == 1 || (top_k <= 32 && m <= 64)) ? 4 : 2;
    const int n_blocks = choose_s8tc_topk_blocks(valid_vocab, sms, mult_cap);

    auto* base = static_cast<uint8_t*>(scratch);
    std::size_t off = 0;
    auto take = [&](std::size_t bytes) -> void* {
        void* p = base + off;
        off += math::align_up(bytes, std::size_t{256});
        return p;
    };
    auto* q8_qs = static_cast<int32_t*>(
        take(static_cast<std::size_t>(m) * nblocks * 8u * sizeof(int32_t)));
    auto* q8_ds = static_cast<float2*>(take(static_cast<std::size_t>(m) * nblocks * sizeof(float2)));
    auto* stage_vals = static_cast<float*>(
        take(static_cast<std::size_t>(m) * n_blocks * top_k * sizeof(float)));
    auto* stage_ids = static_cast<int32_t*>(
        take(static_cast<std::size_t>(m) * n_blocks * top_k * sizeof(int32_t)));

    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    if (use_wide) {
        quantize_x_q8_topk_s8tc_kernel<true><<<qgrid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), m, w.cols, nblocks, q8_qs, q8_ds);
    } else {
        quantize_x_q8_topk_s8tc_kernel<false><<<qgrid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), m, w.cols, nblocks, q8_qs, q8_ds);
    }
    CUDA_CHECK(cudaGetLastError());

    const auto* w_tiles = static_cast<const uint8_t*>(w.data);
    if (top_k == 1) {
        if (!use_wide) {
            launch_s8tc_argmax_bt<1>(w_tiles, w.cols, valid_vocab, m, n_blocks, q8_qs, q8_ds,
                                     stage_vals, stage_ids, use_l2, stream);
        } else if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else if (m <= 64) {
            launch_s8tc_topk_wide<8, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else {
            launch_s8tc_topk_wide<8, 2, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        }
        CUDA_CHECK(cudaGetLastError());
        s8tc_argmax_merge_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, ids_out, vals_out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (top_k <= 32) {
        if (!use_wide) {
            launch_s8tc_topk_cfg<1, 32>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks, q8_qs,
                                        q8_ds, stage_vals, stage_ids, use_l2, stream);
        } else if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 64) {
            launch_s8tc_topk_wide<8, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else {
            launch_s8tc_topk_wide<8, 2, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        }
    } else {
        if (!use_wide) {
            launch_s8tc_topk_cfg<1, 64>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks, q8_qs,
                                        q8_ds, stage_vals, stage_ids, use_l2, stream);
        } else if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else {
            launch_s8tc_topk_wide<8, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (top_k <= 32) {
        s8tc_topk32_merge_bitonic_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, top_k, ids_out, vals_out);
    } else {
        s8tc_topk64_merge_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, top_k, ids_out, vals_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
