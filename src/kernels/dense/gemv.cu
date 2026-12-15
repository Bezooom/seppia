#include "kernels/common/topk.cuh"
#include "kernels/dense/reduce.cuh"
#include "core/memory.h"
#include "kernels/dense/s8tc_tiles.cuh"
#include "kernels/dense/weight_tile.cuh"
#include <array>
#include <atomic>
#include <mutex>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

constexpr int k_mma_u_bf16 = 3;
constexpr int k_mma_u_q = 3;
constexpr int k_mma_u_q_proj = 4;
constexpr int k_proj_splitk = 3;
constexpr int k_conv_splitk = 8;
constexpr int k_head_splitk = 3;

void validate_weight(const weights::Dense& w, int expected_k, bool allow_row_map) {
    SEPPIA_CHECK(w.data != nullptr && w.rows > 0 && w.cols > 0, "dense: empty weight matrix");
    SEPPIA_CHECK(expected_k <= 0 || w.cols == expected_k, "dense: unexpected weight cols");
    SEPPIA_CHECK(allow_row_map || w.row_map == nullptr, "dense: row_map not supported for this op");
    switch (w.format) {
        case weights::DenseFormat::bf16:
            SEPPIA_CHECK(w.scales == nullptr && (w.cols % 8 == 0), "dense bf16: bad layout");
            break;
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::int8:
            SEPPIA_CHECK(w.scales != nullptr && (w.cols % 16 == 0), "dense fp8/int8: bad layout");
            break;
        case weights::DenseFormat::int4:
            SEPPIA_CHECK(w.group_elems == 128 && w.scales != nullptr && (w.cols % 128 == 0),
                         "dense int4: requires group_elems == 128 and cols % 128 == 0");
            break;
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            SEPPIA_CHECK((w.cols % 32) == 0, "dense 32-block quant: cols % 32 != 0");
            break;
        case weights::DenseFormat::q2_k:
        case weights::DenseFormat::q3_k:
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            SEPPIA_CHECK((w.cols % 256) == 0, "dense 256-block quant: cols % 256 != 0");
            break;
        case weights::DenseFormat::exl3:
            SEPPIA_CHECK(w.scales != nullptr && w.zeros != nullptr && w.group_elems == 128 &&
                             (w.rows % 128) == 0 && (w.cols % 128) == 0 && w.row_map == nullptr,
                         "dense exl3: requires suh/svh, 128-aligned shape, and no row_map");
            break;
    }
}

// On sm_90+ PDL, memory-clobber loads keep dependent activation reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_x_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void pdl_fence_and_launch(uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();
}

template <int M>
struct ProjEpi {
    static constexpr int k_inputs = 3;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* xin;
    const int* segments;
    int nseg;
    int rows;
    float* out;

    __device__ __forceinline__ int input_of(int row) const {
        for (int s = 0; s < nseg; ++s) {
            const int b = __ldg(segments + 3 * s);
            const int e = __ldg(segments + 3 * s + 1);
            if (row >= b && row < e) return __ldg(segments + 3 * s + 2);
        }
        return -1;
    }

    __device__ __forceinline__ const __nv_bfloat16* x_of(int i) const {
        return xin + static_cast<std::size_t>(i) * M * k_h;
    }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        out[static_cast<std::size_t>(m) * rows + row] = round_bf16(v);
    }
};

template <int M>
struct HeadEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* x;
    int vocab;
    float* out;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        __stcs(out + static_cast<std::size_t>(m) * vocab + row,
               tanhf(round_bf16(v) / 30.0f) * 30.0f);
    }
};

template <int M>
struct GemvEpi {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = true;
    static constexpr bool k_allow_splitk = true;
    const __nv_bfloat16* x;
    int rows;
    float* out_f32;
    uint16_t* out_bf16;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void store1(int row, int m, float v) const {
        const std::size_t off = static_cast<std::size_t>(m) * rows + row;
        if (out_bf16 != nullptr) out_bf16[off] = f32_to_bf16_bits(v);
        else out_f32[off] = round_bf16(v);
    }
};

template <int M, bool Tree>
struct ConvEpiBase {
    static constexpr int k_inputs = 1;
    static constexpr bool k_scatter = false;
    static constexpr bool k_allow_splitk = false;
    const __nv_bfloat16* x;
    const float* conv_w;
    float* state;
    float* out;
    float* hist;
    const uint8_t* tree_mask;

    __device__ __forceinline__ int input_of(int) const { return 0; }
    __device__ __forceinline__ const __nv_bfloat16* x_of(int) const { return x; }

    __device__ __forceinline__ void load_ext(int c, const float (&acc)[M],
                                             float (&ext)[M + 3]) const {
#pragma unroll
        for (int j = 0; j < 3; ++j) ext[j] = state[j * k_h + c];
#pragma unroll
        for (int m = 0; m < M; ++m) ext[3 + m] = round_bf16(acc[m]);
    }

    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
    __device__ __forceinline__ float pick_ext(int idx, const float (&ext)[M + 3]) const {
        float v = ext[0];
#pragma unroll
        for (int k = 1; k < M + 3; ++k) v = (k == idx) ? ext[k] : v;
        return v;
    }

    __device__ __forceinline__ void emit_token(int c, int m, float4 cw,
                                               const float (&ext)[M + 3]) const {
        float v0 = ext[3 + m];
        float v1, v2, v3;
        if constexpr (Tree) {
            uint32_t anc = static_cast<uint32_t>(__ldg(tree_mask + m)) & ((1u << m) - 1u);
            int i1 = 2, i2 = 1, i3 = 0;
            if (anc != 0u) {
                const int p1 = 31 - __clz(anc);
                i1 = 3 + p1;
                anc ^= (1u << p1);
                if (anc != 0u) {
                    const int p2 = 31 - __clz(anc);
                    i2 = 3 + p2;
                    anc ^= (1u << p2);
                    i3 = (anc != 0u) ? (3 + (31 - __clz(anc))) : 2;
                } else {
                    i2 = 2;
                    i3 = 1;
                }
            }
            v1 = pick_ext(i1, ext);
            v2 = pick_ext(i2, ext);
            v3 = pick_ext(i3, ext);
        } else {
            v3 = ext[m];
            v2 = ext[m + 1];
            v1 = ext[m + 2];
        }
        const float s = cw.x * v3 + cw.y * v2 + cw.z * v1 + cw.w * v0;
        out[static_cast<std::size_t>(m) * k_h + c] = (s + v0) * (1.0f / sqrtf(5.0f));
        if (hist) hist[static_cast<std::size_t>(m) * k_h + c] = v0;
    }

    __device__ __forceinline__ void store(int c, const float (&acc)[M], int gl,
                                          uint32_t mask) const {
        float ext[M + 3];
        load_ext(c, acc, ext);
        const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (gl == m) emit_token(c, m, cw, ext);
        }
        if constexpr (!Tree) {
            __syncwarp(mask);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (gl == j) state[j * k_h + c] = ext[M + j];
            }
        } else {
            (void)mask;
        }
    }

    __device__ __forceinline__ void store_row(int c, const float (&acc)[M]) const {
        float ext[M + 3];
        load_ext(c, acc, ext);
        const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#pragma unroll
        for (int m = 0; m < M; ++m) emit_token(c, m, cw, ext);
        if constexpr (!Tree) {
#pragma unroll
            for (int j = 0; j < 3; ++j) state[j * k_h + c] = ext[M + j];
        }
    }
};

template <int M> using ConvEpi = ConvEpiBase<M, false>;
template <int M> using ConvTreeEpi = ConvEpiBase<M, true>;

template <weights::DenseFormat Fmt>
__device__ __forceinline__ float native_row_scale(const float* scales, std::size_t wrow) {
    if constexpr (Fmt == weights::DenseFormat::bf16) return 1.0f;
    else if constexpr (Fmt == weights::DenseFormat::fp8) return __ldg(scales + wrow);
    else return __ldg(scales + wrow) * k_int8_sm_unit;
}

template <weights::DenseFormat Fmt, bool HasB>
__device__ __forceinline__ void mma_step(float (&c)[4], const uint4& av, const uint4& bv,
                                         const uint4& x0, const uint4& x1) {
    if constexpr (Fmt == weights::DenseFormat::bf16) {
        (void)x1;
        const uint32_t af0[4] = {av.x, HasB ? bv.x : 0u, av.y, HasB ? bv.y : 0u};
        const uint32_t af1[4] = {av.z, HasB ? bv.z : 0u, av.w, HasB ? bv.w : 0u};
        mma_m16n8k16_bf16(c, af0, x0.x, x0.y);
        mma_m16n8k16_bf16(c, af1, x0.z, x0.w);
    } else {
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
        const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        auto lo = [](uint32_t w) {
            return Fmt == weights::DenseFormat::int8 ? i8_sm_lo_to_bf16x2(w)
                                                     : e4m3_lo_to_bf16x2(w);
        };
        auto hi = [](uint32_t w) {
            return Fmt == weights::DenseFormat::int8 ? i8_sm_hi_to_bf16x2(w)
                                                     : e4m3_hi_to_bf16x2(w);
        };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t af[4] = {lo(aw[s]), HasB ? lo(bw[s]) : 0u,
                                    hi(aw[s]), HasB ? hi(bw[s]) : 0u};
            mma_m16n8k16_bf16(c, af, xw[2 * s], xw[2 * s + 1]);
        }
    }
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void mma_load_x_step(float (&c)[4], const uint4& av, const uint4& bv,
                                                const __nv_bfloat16* xp, bool lx) {
    const uint4 x0 = lx ? load_x_u4(xp) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 x1 =
        (Fmt != weights::DenseFormat::bf16 && lx) ? load_x_u4(xp + 8) : make_uint4(0u, 0u, 0u, 0u);
    mma_step<Fmt, true>(c, av, bv, x0, x1);
}

template <l2::Evict Evict>
__device__ __forceinline__ uint4 ld_stream_256b_pred(const void* ptr, bool pred, uint64_t wpol) {
    return pred ? l2::ld_stream_256b<Evict>(ptr, wpol) : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void mma_store_tile_smem(float (&sm)[8][17], const float (&c)[4], int g,
                                                    int t) {
    sm[2 * t][g] = c[0];
    sm[2 * t + 1][g] = c[1];
    sm[2 * t][g + 8] = c[2];
    sm[2 * t + 1][g + 8] = c[3];
}

template <weights::DenseFormat Fmt, int NJ, int U, l2::Evict Evict, bool Pred, bool Use256B>
__device__ __forceinline__ void mma_k_loop(float (&c)[4], const uint8_t* wa, const uint8_t* wb,
                                           const __nv_bfloat16* xp, bool la, bool lb, bool lx,
                                           uint64_t wpol, uint32_t zero_opaque, bool& waited) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_span_bytes = static_cast<std::size_t>(k_span) * k_elem_bytes;

#pragma unroll 1
    for (int jb = 0; jb < NJ; jb += U) {
        uint4 a_vec[U], b_vec[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * k_span_bytes;
            auto ld_w = [&](const void* p) {
                if constexpr (Use256B) return l2::ld_stream_256b<Evict>(p, wpol);
                else return l2::ld_stream<Evict>(p, wpol);
            };
            if constexpr (Pred) {
                a_vec[u] = la ? ld_w(wa + off) : make_uint4(0u, 0u, 0u, 0u);
                b_vec[u] = lb ? ld_w(wb + off) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                a_vec[u] = ld_w(wa + off);
                b_vec[u] = ld_w(wb + off);
            }
        }
        if (!waited) {
            pdl_fence_and_launch(zero_opaque);
            waited = true;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const std::size_t xoff = static_cast<std::size_t>(jb + u) * k_span;
            const uint4 x0 = lx ? load_x_u4(xp + xoff) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = (Fmt != weights::DenseFormat::bf16 && lx)
                                 ? load_x_u4(xp + xoff + 8)
                                 : make_uint4(0u, 0u, 0u, 0u);
            mma_step<Fmt, true>(c, a_vec[u], b_vec[u], x0, x1);
        }
    }
}

template <weights::DenseFormat Fmt, int Epc>
__device__ __forceinline__ void unpack_vec_weights(uint4 wv, float (&wf)[Epc]) {
    if constexpr (Fmt == weights::DenseFormat::fp8) {
        fp8x::unpack_e4m3x16(wv, wf);
    } else if constexpr (Fmt == weights::DenseFormat::int8) {
        unpack_i8_sm_x16(wv, wf);
    } else {
        unpack_bf16x8(wv, wf);
    }
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void unpack_native8(uint32_t w0, uint32_t w1, float (&wf)[8]) {
    static_assert(Fmt == weights::DenseFormat::fp8 || Fmt == weights::DenseFormat::int8);
    if constexpr (Fmt == weights::DenseFormat::fp8) {
        fp8x::unpack_e4m3x4(w0, wf + 0);
        fp8x::unpack_e4m3x4(w1, wf + 4);
    } else {
        const uint32_t b[4] = {i8_sm_lo_to_bf16x2(w0), i8_sm_hi_to_bf16x2(w0),
                               i8_sm_lo_to_bf16x2(w1), i8_sm_hi_to_bf16x2(w1)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[2 * i + 0] = bf16_lo_to_f32(b[i]);
            wf[2 * i + 1] = bf16_hi_to_f32(b[i]);
        }
    }
}

template <int M>
__device__ __forceinline__ void accum_wf8_m(const float (&wf)[8], const __nv_bfloat16* x_base,
                                            int x_stride, int col, float (&acc)[M]) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float xf[8];
        unpack_bf16x8(load_x_u4(x_base + static_cast<std::size_t>(m) * x_stride + col), xf);
        float a = acc[m];
#pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
        acc[m] = a;
    }
}

template <weights::DenseFormat Fmt, int M>
__device__ __forceinline__ void accum_native_u2_m(uint2 wv, const __nv_bfloat16* x_base,
                                                  int x_stride, int col, float (&acc)[M]) {
    static_assert(Fmt != weights::DenseFormat::bf16);
    if constexpr (M == 1 && Fmt == weights::DenseFormat::fp8) {
        const uint4 x0 = load_x_u4(x_base + col);
        acc[0] = fp8x::dot_e4m3x4_bf16(wv.y, x0.z, x0.w,
                                       fp8x::dot_e4m3x4_bf16(wv.x, x0.x, x0.y, acc[0]));
        return;
    }
    float wf[8];
    unpack_native8<Fmt>(wv.x, wv.y, wf);
    accum_wf8_m<M>(wf, x_base, x_stride, col, acc);
}

template <weights::DenseFormat Fmt, int M>
__device__ __forceinline__ void accum_native_u4_m(uint4 wv, const __nv_bfloat16* x_base,
                                                  int x_stride, int col, float (&acc)[M]) {
    if constexpr (Fmt == weights::DenseFormat::bf16) {
        float wf[8];
        unpack_bf16x8(wv, wf);
        accum_wf8_m<M>(wf, x_base, x_stride, col, acc);
    } else {
        accum_native_u2_m<Fmt, M>(make_uint2(wv.x, wv.y), x_base, x_stride, col, acc);
        accum_native_u2_m<Fmt, M>(make_uint2(wv.z, wv.w), x_base, x_stride, col + 8, acc);
    }
}

template <int Epc>
__device__ __forceinline__ float dot_vec_weights(const float (&wf)[Epc], const __nv_bfloat16* xm,
                                                 float acc) {
    if constexpr (Epc == 16) {
        float xf_lo[8], xf_hi[8];
        unpack_bf16x8(load_x_u4(xm), xf_lo);
        unpack_bf16x8(load_x_u4(xm + 8), xf_hi);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = fmaf(wf[j], xf_lo[j], acc);
            acc = fmaf(wf[8 + j], xf_hi[j], acc);
        }
    } else {
        float xf[8];
        unpack_bf16x8(load_x_u4(xm), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(wf[j], xf[j], acc);
    }
    return acc;
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int k_ch, int k_batch, l2::Evict Evict>
__device__ __forceinline__ void vec_k_accum(const uint8_t* wr, const __nv_bfloat16* x, int col_base,
                                            uint64_t wpol, uint32_t zero_opaque, float (&acc)[M],
                                            bool do_pdl = true) {
    static_assert(k_ch % k_batch == 0);
    auto load_w = [&](int s) {
        return l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(s) * Lanes * 16, wpol);
    };
    auto accum_one = [&](uint4 wv, int s) {
        constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
        const int col = col_base + s * Lanes * k_epc;
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890)
        if constexpr (Fmt == weights::DenseFormat::fp8) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const __nv_bfloat16* xm = x + static_cast<std::size_t>(m) * K + col;
                float a = acc[m];
                {
                    const uint4 x0 = load_x_u4(xm);
                    a = fp8x::dot_e4m3x4_bf16(wv.x, x0.x, x0.y, a);
                    a = fp8x::dot_e4m3x4_bf16(wv.y, x0.z, x0.w, a);
                }
                {
                    const uint4 x1 = load_x_u4(xm + 8);
                    a = fp8x::dot_e4m3x4_bf16(wv.z, x1.x, x1.y, a);
                    a = fp8x::dot_e4m3x4_bf16(wv.w, x1.z, x1.w, a);
                }
                acc[m] = a;
            }
        } else
#endif
        {
            float wf[k_epc];
            unpack_vec_weights<Fmt, k_epc>(wv, wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = dot_vec_weights<k_epc>(wf, x + static_cast<std::size_t>(m) * K + col,
                                                acc[m]);
            }
        }
    };
    auto batch_step = [&](int base) {
        uint4 wv[k_batch];
#pragma unroll
        for (int b = 0; b < k_batch; ++b) wv[b] = load_w(base + b);
        if (do_pdl && base == 0) pdl_fence_and_launch(zero_opaque);
#pragma unroll
        for (int b = 0; b < k_batch; ++b) accum_one(wv[b], base + b);
    };
    if constexpr (k_batch == k_ch) {
        batch_step(0);
    } else if constexpr (M == 1) {
        uint4 ring[k_batch];
#pragma unroll
        for (int b = 0; b < k_batch; ++b) ring[b] = load_w(b);
        if (do_pdl) pdl_fence_and_launch(zero_opaque);
#pragma unroll 1
        for (int base = 0; base < k_ch; base += k_batch) {
#pragma unroll
            for (int b = 0; b < k_batch; ++b) {
                const int s = base + b;
                const uint4 wv = ring[b];
                if (s + k_batch < k_ch) ring[b] = load_w(s + k_batch);
                accum_one(wv, s);
            }
        }
    } else {
#pragma unroll 1
        for (int base = 0; base < k_ch; base += k_batch) batch_step(base);
    }
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int k_ch, int k_batch, class Epi,
          bool Gather, l2::Evict Evict>
__device__ __forceinline__ bool gemv_vec_row(const uint8_t* __restrict__ w,
                                             const float* __restrict__ scales, uint32_t zero_opaque,
                                             const Epi& epi, const int32_t* __restrict__ row_map,
                                             int row, int gl, uint64_t wpol, bool do_pdl) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(K) * (Fmt != weights::DenseFormat::bf16 ? 1 : 2);
    const int in = epi.input_of(row);
    if (in < 0) return false;
    const __nv_bfloat16* x = epi.x_of(in);
    const std::size_t wrow =
        Gather ? static_cast<std::size_t>(__ldg(row_map + row)) : static_cast<std::size_t>(row);
    const uint8_t* wr = w + wrow * k_row_bytes + static_cast<std::size_t>(gl) * 16;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    vec_k_accum<Fmt, K, M, Lanes, k_ch, k_batch, Evict>(wr, x, gl * k_epc, wpol, zero_opaque, acc,
                                                        do_pdl);

    const float scale = native_row_scale<Fmt>(scales, wrow);
    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = group_reduce_sum<Lanes>(acc[m]) * scale;
    if constexpr (Epi::k_scatter) {
        if (gl == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
        }
    } else {
        epi.store(row, v, gl, lane_group_mask<Lanes>());
    }
    return true;
}

template <weights::DenseFormat Fmt, int K, int M, int Lanes, int Block, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(Block) gemv_vec_kernel(const uint8_t* __restrict__ w,
                                                         const float* __restrict__ scales, int rows,
                                                         uint32_t zero_opaque, Epi epi,
                                                         const int32_t* __restrict__ row_map) {
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (k_epc * Lanes);
    static_assert(K % (k_epc * Lanes) == 0);
    constexpr int k_batch_step = (k_ch % 4 == 0) ? 4 : ((k_ch % 3 == 0) ? 3 : 2);
    constexpr bool k_split_batch =
        (Fmt != weights::DenseFormat::bf16 && (K % 512) == 0 && k_ch > 4) || (k_ch > 9);
    constexpr int k_batch = (M == 1) ? (k_split_batch ? k_batch_step : k_ch) : 1;
    constexpr int k_rpc = Block / Lanes;

    const int gid = static_cast<int>(threadIdx.x) / Lanes;
    const int gl = static_cast<int>(threadIdx.x) % Lanes;
    const uint64_t wpol = l2::policy<Evict>();

    if constexpr (M == 1) {
        const int grid_x = static_cast<int>(gridDim.x);
        const int stride = k_rpc * grid_x;
        const int row0 = gid * grid_x + static_cast<int>(blockIdx.x);
        bool pdl_pending = true;
#pragma unroll 1
        for (int row = row0; row < rows; row += stride) {
            if (gemv_vec_row<Fmt, K, M, Lanes, k_ch, k_batch, Epi, Gather, Evict>(
                    w, scales, zero_opaque, epi, row_map, row, gl, wpol, pdl_pending)) {
                pdl_pending = false;
            }
        }
    } else {
        const int row = static_cast<int>(blockIdx.x) * k_rpc + gid;
        if (row < rows) {
            gemv_vec_row<Fmt, K, M, Lanes, k_ch, k_batch, Epi, Gather, Evict>(
                w, scales, zero_opaque, epi, row_map, row, gl, wpol, true);
        }
    }
}

template <weights::DenseFormat Fmt, int K, int M, int NJ, int U, class Epi, l2::Evict Evict>
__device__ __forceinline__ bool mma_run_rows(
    float (&c)[4], const uint8_t* w, int rows, int r0, int ia, int ib, int wra, int wrb,
    std::size_t c0, std::size_t c0_bytes, int g, bool lx, uint64_t wpol, uint32_t zero_opaque,
    const Epi& epi) {
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(K) * ((Fmt != weights::DenseFormat::bf16) ? 1 : 2);
    bool waited = false;
    const int in0 = (Epi::k_inputs == 1) ? 0 : __shfl_sync(0xFFFFFFFFu, ia, 0);
    const bool uniform_valid =
        (Epi::k_inputs == 1) ? (r0 + 16 <= rows)
                             : ((in0 >= 0) && __all_sync(0xFFFFFFFFu, ia == in0 && ib == in0));
    if (uniform_valid) {
        const uint8_t* wa = w + static_cast<std::size_t>(wra) * k_row_bytes + c0_bytes;
        const uint8_t* wb = w + static_cast<std::size_t>(wrb) * k_row_bytes + c0_bytes;
        const __nv_bfloat16* xp = epi.x_of(in0) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
        mma_k_loop<Fmt, NJ, U, Evict, false, true>(c, wa, wb, xp, true, true, lx, wpol,
                                                   zero_opaque, waited);
    } else {
        auto run_pred = [&](int cur) {
            const bool la = (ia == cur);
            const bool lb = (ib == cur);
            const uint8_t* wa = w + static_cast<std::size_t>(la ? wra : 0) * k_row_bytes + c0_bytes;
            const uint8_t* wb = w + static_cast<std::size_t>(lb ? wrb : 0) * k_row_bytes + c0_bytes;
            const __nv_bfloat16* xp = epi.x_of(cur) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
            mma_k_loop<Fmt, NJ, U, Evict, true, true>(c, wa, wb, xp, la, lb, lx, wpol,
                                                      zero_opaque, waited);
        };
        if constexpr (Epi::k_inputs == 1) {
            run_pred(0);
        } else {
#pragma unroll 1
            for (int i = 0; i < Epi::k_inputs; ++i) {
                if (__any_sync(0xFFFFFFFFu, ia == i || ib == i)) run_pred(i);
            }
        }
    }
    return uniform_valid;
}

template <weights::DenseFormat Fmt, int K, int M, int WarpsPerCta, int U, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * WarpsPerCta)
gemv_mma_nosync_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                       uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    static_assert(Epi::k_scatter);
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    static_assert(K % (k_span * U) == 0);
    constexpr int k_nj = K / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = (static_cast<int>(blockIdx.x) * WarpsPerCta + warp) * 16;
    if (r0 >= rows) return;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = ra < rows ? epi.input_of(ra) : -1;
    const int ib = rb < rows ? epi.input_of(rb) : -1;
    const std::size_t c0 = static_cast<std::size_t>(t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    const int wra = (Gather && ia >= 0) ? __ldg(row_map + ra) : ra;
    const int wrb = (Gather && ib >= 0) ? __ldg(row_map + rb) : rb;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t wpol = l2::policy<Evict>();
    const bool lx = (g < M);
    mma_run_rows<Fmt, K, M, k_nj, U, Epi, Evict>(c, w, rows, r0, ia, ib, wra, wrb, c0, c0_bytes, g, lx, wpol, zero_opaque, epi);

    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (ia >= 0) {
        const float sa = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wra));
        if (m0 < M) epi.store1(ra, m0, c[0] * sa);
        if (m1 < M) epi.store1(ra, m1, c[1] * sa);
    }
    if (ib >= 0) {
        const float sb = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wrb));
        if (m0 < M) epi.store1(rb, m0, c[2] * sb);
        if (m1 < M) epi.store1(rb, m1, c[3] * sb);
    }
}

template <weights::DenseFormat Fmt, int K, int U, l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
gemv_topk_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                 const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ row_map,
                 int valid_rows, int m, int top_k, uint32_t zero_opaque,
                 float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16 * k_warps;
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    static_assert(K % (k_span * U) == 0);
    constexpr int k_nj = K / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;

    __shared__ float sm_vals[k_max_decode_m][k_gemv_topk_max_k];
    __shared__ int32_t sm_ids[k_max_decode_m][k_gemv_topk_max_k];
    __shared__ float sm_cvals[k_max_decode_m][k_tile_rows];
    __shared__ int32_t sm_cids[k_max_decode_m][k_tile_rows];
    __shared__ int sm_cnt[k_max_decode_m];
    __shared__ float sm_kth_val[k_max_decode_m];
    __shared__ int32_t sm_kth_id[k_max_decode_m];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < m * top_k; i += 32 * k_warps) {
        const int pm = i / top_k;
        const int pk = i % top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < m) {
        sm_cnt[tid] = 0;
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    const bool lx = (g < m);
    const std::size_t c0 = static_cast<std::size_t>(t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const __nv_bfloat16* xp = x + static_cast<std::size_t>(lx ? g : 0) * K + c0;
    const uint64_t wpol = l2::policy<Evict>();
    bool waited = false;

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int tile_r0 = static_cast<int>(blockIdx.x) * k_tile_rows; tile_r0 < valid_rows;
         tile_r0 += stride) {
        const int r0 = tile_r0 + warp * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;
        const bool valid_a = ra < valid_rows;
        const bool valid_b = rb < valid_rows;

        float v0 = -INFINITY;
        float v1 = -INFINITY;
        float v2 = -INFINITY;
        float v3 = -INFINITY;
        if (r0 < valid_rows) {
            const int wra = (row_map && valid_a) ? __ldg(row_map + ra) : ra;
            const int wrb = (row_map && valid_b) ? __ldg(row_map + rb) : rb;
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (r0 + 16 <= valid_rows) {
                const uint8_t* wa = w + static_cast<std::size_t>(wra) * k_row_bytes + c0_bytes;
                const uint8_t* wb = w + static_cast<std::size_t>(wrb) * k_row_bytes + c0_bytes;
                mma_k_loop<Fmt, k_nj, U, Evict, false, true>(c, wa, wb, xp, true, true, lx, wpol,
                                                             zero_opaque, waited);
            } else {
                const uint8_t* wa =
                    w + static_cast<std::size_t>(valid_a ? wra : 0) * k_row_bytes + c0_bytes;
                const uint8_t* wb =
                    w + static_cast<std::size_t>(valid_b ? wrb : 0) * k_row_bytes + c0_bytes;
                mma_k_loop<Fmt, k_nj, U, Evict, true, true>(c, wa, wb, xp, valid_a, valid_b, lx,
                                                            wpol, zero_opaque, waited);
            }
            if (valid_a) {
                const float sa = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wra));
                v0 = round_bf16(c[0] * sa);
                v1 = round_bf16(c[1] * sa);
            }
            if (valid_b) {
                const float sb = native_row_scale<Fmt>(scales, static_cast<std::size_t>(wrb));
                v2 = round_bf16(c[2] * sb);
                v3 = round_bf16(c[3] * sb);
            }
        }

        const bool has_m0 = m0 < m;
        const bool has_m1 = m1 < m;
        const float kth_v0 = has_m0 ? sm_kth_val[m0] : INFINITY;
        const int32_t kth_i0 = has_m0 ? sm_kth_id[m0] : -1;
        const float kth_v1 = has_m1 ? sm_kth_val[m1] : INFINITY;
        const int32_t kth_i1 = has_m1 ? sm_kth_id[m1] : -1;

        const bool p0 = has_m0 && valid_a && common::topk_better(v0, ra, kth_v0, kth_i0);
        const bool p2 = has_m0 && valid_b && common::topk_better(v2, rb, kth_v0, kth_i0);
        const bool p1 = has_m1 && valid_a && common::topk_better(v1, ra, kth_v1, kth_i1);
        const bool p3 = has_m1 && valid_b && common::topk_better(v3, rb, kth_v1, kth_i1);

        if (__syncthreads_or(p0 || p1 || p2 || p3)) {
            if (p0) {
                const int s = atomicAdd(&sm_cnt[m0], 1);
                sm_cvals[m0][s] = v0;
                sm_cids[m0][s] = ra;
            }
            if (p2) {
                const int s = atomicAdd(&sm_cnt[m0], 1);
                sm_cvals[m0][s] = v2;
                sm_cids[m0][s] = rb;
            }
            if (p1) {
                const int s = atomicAdd(&sm_cnt[m1], 1);
                sm_cvals[m1][s] = v1;
                sm_cids[m1][s] = ra;
            }
            if (p3) {
                const int s = atomicAdd(&sm_cnt[m1], 1);
                sm_cvals[m1][s] = v3;
                sm_cids[m1][s] = rb;
            }
            __syncthreads();
            if (tid < m) {
                const int n = sm_cnt[tid];
                for (int i = 0; i < n; ++i) {
                    common::insert_topk_smem(sm_vals[tid], sm_ids[tid], top_k, sm_cvals[tid][i],
                                             sm_cids[tid][i]);
                }
                sm_kth_val[tid] = sm_vals[tid][top_k - 1];
                sm_kth_id[tid] = sm_ids[tid][top_k - 1];
                sm_cnt[tid] = 0;
            }
            __syncthreads();
        }
    }

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < m * top_k; i += 32 * k_warps) {
        const int pm = i / top_k;
        const int pk = i % top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[pm][pk];
        stage_ids[out_idx] = sm_ids[pm][pk];
    }
}

template <weights::DenseFormat Fmt, int K, int M, int SplitK, int U, class Epi, bool Gather,
          l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK, (SplitK <= 4) ? 4 : 1)
gemv_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    // Stride 17 avoids 2-way bank conflicts during MMA store and epilogue coalesced read.
    __shared__ float cs[SplitK][8][17];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const int ia = ra < rows ? epi.input_of(ra) : -1;
    const int ib = rb < rows ? epi.input_of(rb) : -1;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;

    const int wra = (Gather && ia >= 0) ? __ldg(row_map + ra) : ra;
    const int wrb = (Gather && ib >= 0) ? __ldg(row_map + rb) : rb;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t wpol = l2::policy<Evict>();
    const bool lx = (g < M);
    const bool uniform_valid =
        mma_run_rows<Fmt, K, M, k_nj, U, Epi, Evict>(c, w, rows, r0, ia, ib, wra, wrb, c0,
                                                     c0_bytes, g, lx, wpol, zero_opaque, epi);

    cs[warp][2 * t][g] = c[0];
    cs[warp][2 * t + 1][g] = c[1];
    cs[warp][2 * t][g + 8] = c[2];
    cs[warp][2 * t + 1][g + 8] = c[3];
    __syncthreads();

    auto total = [&](int r, int m) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < SplitK; ++k) s += cs[k][m][r];
        return s;
    };
    auto wrow_epi = [&](int r) {
        return Gather ? static_cast<std::size_t>(__ldg(row_map + r)) : static_cast<std::size_t>(r);
    };
    if constexpr (Epi::k_scatter) {
        for (int k = threadIdx.x; k < 16 * M; k += 32 * SplitK) {
            const int m = k >> 4;
            const int r = k & 15;
            const int row = r0 + r;
            if (row < rows && (uniform_valid || epi.input_of(row) >= 0)) {
                epi.store1(row, m, total(r, m) * native_row_scale<Fmt>(scales, wrow_epi(row)));
            }
        }
    } else if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        const int row = r0 + r;
        if (row < rows) {
            const float scale = native_row_scale<Fmt>(scales, wrow_epi(row));
            float y[M];
#pragma unroll
            for (int m = 0; m < M; ++m) y[m] = total(r, m) * scale;
            epi.store_row(row, y);
        }
    }
}

template <weights::DenseFormat Fmt, int K, int Block, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(Block)
gemv_wo_vec_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                   uint32_t zero_opaque, Epi epi) {
    constexpr int k_lanes = 32;
    constexpr int k_wpb = Block >> 5;
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_ch = K / (k_lanes * k_epc);
    static_assert(K % (k_lanes * k_epc) == 0);
    constexpr int k_batch = (k_ch <= 6) ? k_ch : ((k_ch % 3 == 0) ? 3 : 2);
    static_assert(k_ch % k_batch == 0);
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_wpb + warp;
    if (row >= rows) return;

    const uint64_t wpol = l2::policy<Evict>();
    const __nv_bfloat16* x = epi.x_of(0);
    const uint8_t* wr =
        w + static_cast<std::size_t>(row) * k_row_bytes + static_cast<std::size_t>(lane) * 16;
    float acc[1] = {0.0f};
    vec_k_accum<Fmt, K, 1, k_lanes, k_ch, k_batch, Evict>(wr, x, lane * k_epc, wpol, zero_opaque,
                                                          acc);
    const float v =
        warp_reduce_sum(acc[0]) * native_row_scale<Fmt>(scales, static_cast<std::size_t>(row));
    if (lane == 0) {
        const float y[1] = {v};
        epi.store_row(row, y);
    }
}

template <weights::DenseFormat Fmt, int K, int M, int SplitK, int U, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(32 * SplitK, (SplitK <= 4) ? 4 : 1)
gemv_wo_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                   uint32_t zero_opaque, Epi epi) {
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_ks = K / SplitK;
    static_assert(k_ks % (k_span * U) == 0);
    constexpr int k_nj = k_ks / k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;
    // Stride 17 avoids 2-way SMEM bank conflicts during MMA store and epilogue read.
    __shared__ float cs[SplitK][8][17];

    const int b = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(gridDim.x);
    const int r0 = static_cast<int>((static_cast<std::int64_t>(b) * rows) / nb);
    const int r1 = static_cast<int>((static_cast<std::int64_t>(b + 1) * rows) / nb);
    const int cnt = r1 - r0;
    if (cnt <= 0) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const bool la = (g < cnt);
    const bool lb = (g + 8 < cnt);
    const uint8_t* wa = w + static_cast<std::size_t>(r0 + (la ? g : 0)) * k_row_bytes + c0_bytes;
    const uint8_t* wb =
        w + static_cast<std::size_t>(r0 + (lb ? (g + 8) : 0)) * k_row_bytes + c0_bytes;
    const bool lx = (g < M);
    const __nv_bfloat16* xp = epi.x_of(0) + static_cast<std::size_t>(lx ? g : 0) * K + c0;
    const uint64_t wpol = l2::policy<Evict>();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool waited = false;
    if (cnt == 16) {
        mma_k_loop<Fmt, k_nj, U, Evict, false, true>(c, wa, wb, xp, true, true, lx, wpol,
                                                     zero_opaque, waited);
    } else {
        mma_k_loop<Fmt, k_nj, U, Evict, true, true>(c, wa, wb, xp, la, lb, lx, wpol, zero_opaque,
                                                    waited);
    }

    if (la) {
        cs[warp][2 * t][g] = c[0];
        cs[warp][2 * t + 1][g] = c[1];
    }
    if (lb) {
        cs[warp][2 * t][g + 8] = c[2];
        cs[warp][2 * t + 1][g + 8] = c[3];
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < cnt) {
        const int r = static_cast<int>(threadIdx.x);
        const int row = r0 + r;
        const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(row));
        float y[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < SplitK; ++k) s += cs[k][m][r];
            y[m] = s * scale;
        }
        epi.store_row(row, y);
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather>
__global__ void __launch_bounds__(256) gemv_tile_kernel(weights::Dense w, uint32_t zero_opaque,
                                                        Epi epi) {
    using Tile = WeightTile<Fmt>;
    const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= w.rows) return;
    const int in = epi.input_of(row);
    if (in < 0) return;
    const int phys_row = Gather ? __ldg(w.row_map + row) : row;
    const __nv_bfloat16* x_base = epi.x_of(in);
    const int cols = w.cols;

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int col = lane * 8; col < cols; col += 256) {
        const int block_idx = col / Tile::k_block_k;
        const int sub_k = col % Tile::k_block_k;
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, block_idx);
        if constexpr (M == 1) {
            const uint4 xv = load_x_u4(x_base + col);
            const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
            acc[0] += Tile::dot8(st, sub_k, xb);
        } else {
            float wf[8];
            Tile::decode8_f32(st, sub_k, wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = load_x_u4(x_base + static_cast<std::size_t>(m) * cols + col);
                const uint32_t xb[4] = {xv.x, xv.y, xv.z, xv.w};
                acc[m] += detail::dot_f32x8_bf16x2(wf, xb);
            }
        }
    }

    const float scale = Tile::load_row_scale(w, phys_row);
    float v[M];
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]) * scale;
    if constexpr (Epi::k_scatter) {
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
        }
    } else {
        epi.store(row, v, lane, 0xFFFFFFFFu);
    }
}

bool prefer_int8_m1_tc(const gpu::Facts& facts, const gpu::Paths& paths, bool allow_tc_hint) {
    if (paths.dense_m1 == gpu::DenseM1Path::tensor_core) return true;
    if (!allow_tc_hint || facts.cc() < 90 || facts.sms <= 0 || facts.sm_clock_khz <= 0 ||
        facts.mem_bw_gbps == 0) {
        return false;
    }
    const double issue_per_s = 4.0 * static_cast<double>(facts.sms) * facts.sm_clock_khz * 1e3;
    const double bytes_per_s = static_cast<double>(facts.mem_bw_gbps) * 1e9;
    return issue_per_s < bytes_per_s;
}

constexpr int k_q8_max_inputs = 3;
constexpr int k_q8_max_m = 8;
constexpr int k_q8_max_blocks = 512;
constexpr int k_q8_slot_blocks = k_q8_max_m * k_q8_max_blocks;
constexpr int k_q8_splitk = 8;
constexpr int k_q8_splitk_max_tiles = 32;
constexpr int k_silu_splitk_max = 16;

struct Q8ScratchDev {
    int32_t* qs = nullptr;
    float2* ds = nullptr;
    float* split_partial = nullptr;
    uint32_t* split_done = nullptr;
};

inline Q8ScratchDev slot_of(const Q8ScratchDev& q8, int slot) {
    SEPPIA_CHECK(slot >= 0 && slot < k_q8_max_inputs, "dense: invalid q8 scratch slot");
    const std::size_t off = static_cast<std::size_t>(slot) * k_q8_slot_blocks;
    return Q8ScratchDev{q8.qs + off * 8, q8.ds + off, q8.split_partial, q8.split_done};
}

bool dp4a_eligible(const weights::Dense& w) noexcept {
    if (w.data == nullptr || w.rows <= 0 || w.cols <= 0) return false;
    if (!supports_dp4a_format(w.format) || ((w.cols & 255) != 0)) return false;
    if ((w.cols >> 5) > k_q8_max_blocks) return false;
    if (w.format == weights::DenseFormat::q8_0) {
        if ((reinterpret_cast<std::uintptr_t>(w.data) & 7u) != 0u) return false;
        if (w.scales != nullptr && (reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) {
            return false;
        }
        return true;
    }
    return (reinterpret_cast<std::uintptr_t>(w.data) & 3u) == 0u;
}

Q8ScratchDev q8_scratch_for_current_device(cudaStream_t init_stream = nullptr) {
    constexpr std::size_t k_qs_bytes = static_cast<std::size_t>(k_q8_max_inputs) * k_q8_max_m *
                                       k_q8_max_blocks * 8 * sizeof(int32_t);
    constexpr std::size_t k_ds_bytes =
        static_cast<std::size_t>(k_q8_max_inputs) * k_q8_max_m * k_q8_max_blocks * sizeof(float2);
    constexpr std::size_t k_base_partial_bytes =
        static_cast<std::size_t>(k_q8_splitk_max_tiles) * k_q8_splitk * 16 * k_q8_max_m *
        sizeof(float);
    constexpr std::size_t k_silu_partial_bytes =
        static_cast<std::size_t>(k_q8_splitk_max_tiles) * k_silu_splitk_max * 32 * k_q8_max_m *
        sizeof(float);
    constexpr std::size_t k_partial_bytes = k_q8_partial_floats * sizeof(float);
    static_assert(k_base_partial_bytes <= k_partial_bytes);
    static_assert(k_silu_partial_bytes <= k_partial_bytes);
    constexpr std::size_t k_done_bytes =
        static_cast<std::size_t>(k_q8_done_max_tiles) * sizeof(uint32_t);
    static std::mutex mu;
    static std::array<cuda::DeviceBuffer, 16> bufs;
    static std::array<std::atomic<std::byte*>, 16> ptrs{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    SEPPIA_CHECK(dev >= 0 && dev < static_cast<int>(bufs.size()), "dense: invalid CUDA device");
    const auto d = static_cast<std::size_t>(dev);
    std::byte* base = ptrs[d].load(std::memory_order_acquire);
    if (base == nullptr) {
        std::lock_guard<std::mutex> lock(mu);
        base = ptrs[d].load(std::memory_order_relaxed);
        if (base == nullptr) {
            cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
            struct RestoreCaptureMode {
                cudaStreamCaptureMode mode;
                bool active;
                ~RestoreCaptureMode() noexcept {
                    if (active) (void)cudaThreadExchangeStreamCaptureMode(&mode);
                }
            } restore{prev_mode, swapped};
            bufs[d] = cuda::DeviceBuffer(k_qs_bytes + k_ds_bytes + k_partial_bytes + k_done_bytes);
            base = static_cast<std::byte*>(bufs[d].data());
            cudaStream_t zstream = init_stream;
            if (zstream != nullptr) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(zstream, &cap_st) == cudaSuccess &&
                    cap_st != cudaStreamCaptureStatusNone) {
                    zstream = nullptr;
                }
            }
            if (zstream != nullptr) {
                CUDA_CHECK(cudaMemsetAsync(base + k_qs_bytes + k_ds_bytes + k_partial_bytes, 0,
                                           k_done_bytes, zstream));
            } else {
                CUDA_CHECK(cudaMemsetAsync(base + k_qs_bytes + k_ds_bytes + k_partial_bytes, 0,
                                           k_done_bytes, nullptr));
                cuda::sync_setup(nullptr);
            }
            ptrs[d].store(base, std::memory_order_release);
        }
    }
    return Q8ScratchDev{
        reinterpret_cast<int32_t*>(base),
        reinterpret_cast<float2*>(base + k_qs_bytes),
        reinterpret_cast<float*>(base + k_qs_bytes + k_ds_bytes),
        reinterpret_cast<uint32_t*>(base + k_qs_bytes + k_ds_bytes + k_partial_bytes)};
}

template <int M, bool NeedsSum, class Epi>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_kernel(int cols, int nblocks, int32_t* __restrict__ q8_qs,
                       float2* __restrict__ q8_ds, Epi epi) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = M * nblocks;
    if (idx >= total) return;
    const int in = static_cast<int>(blockIdx.y);
    const __nv_bfloat16* x_base = epi.x_of(in);
    if (x_base == nullptr) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    const std::size_t out_idx = static_cast<std::size_t>(in) * total + idx;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x_base + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + out_idx * 8, d, &s, lane);
    if (lane == 0) q8_ds[out_idx] = make_float2(d, s);
}

template <int M, bool NeedsSum>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_flat_kernel(const __nv_bfloat16* __restrict__ x, int cols, int nblocks,
                            int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = M * nblocks;
    if (idx >= total) return;
    const int m = idx / nblocks;
    const int b = idx - m * nblocks;
    float d = 0.0f;
    float s = 0.0f;
    quantize_x32_warp<NeedsSum>(x + static_cast<std::size_t>(m) * cols + b * 32,
                                q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, l2::Evict Evict>
__device__ __forceinline__ void dp4a_row_accum(const weights::Dense& w, int phys_row, int sk,
                                               int nchunks, const int32_t* __restrict__ q8_qs,
                                               const float2* __restrict__ q8_ds, int nblocks,
                                               uint64_t wpol, int lane, float (&acc)[M]) {
    if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const bool use_512 = (w.scales != nullptr) && ((nchunks & 1) == 0) &&
                             ((nchunks >> 1) >= WarpsPerRow) &&
                             ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
        if (use_512) {
            const int nchunks512 = nchunks >> 1;
            for (int cb = sk; cb < nchunks512; cb += WarpsPerRow) {
                dot512_q8_0_split<M, Evict>(w, phys_row, cb, nchunks512, q8_qs, q8_ds, nblocks,
                                            wpol, lane, acc);
            }
            return;
        }
    }
    for (int cb = sk; cb < nchunks; cb += WarpsPerRow) {
        dot256_dp4a<Fmt, M, Evict>(w, phys_row, cb, nchunks, q8_qs, q8_ds, nblocks, wpol, lane,
                                   acc);
    }
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, class Epi, l2::Evict Evict>
__global__ void __launch_bounds__(256, (M <= 3 ? 4 : 3))
gemv_dp4a_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs_base,
                 const float2* __restrict__ q8_ds_base, uint32_t zero_opaque, Epi epi) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4 || WarpsPerRow == 8);
    static_assert(WarpsPerRow == 1 || (Epi::k_inputs == 1 && Epi::k_scatter));
    constexpr int k_rows_per_cta = 8 / WarpsPerRow;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / WarpsPerRow;
    const int sk = warp % WarpsPerRow;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    bool valid = row < w.rows;
    const int in = valid ? epi.input_of(row) : -1;
    if (in < 0) valid = false;
    const int phys_row = (valid && w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int cols = w.cols;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        const std::size_t in_off = static_cast<std::size_t>(in) * M * nblocks;
        const int32_t* q8_qs = q8_qs_base + in_off * 8;
        const float2* q8_ds = q8_ds_base + in_off;
        dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>(w, phys_row, sk, nchunks, q8_qs, q8_ds, nblocks,
                                                   wpol, lane, acc);
    }

    if constexpr (WarpsPerRow == 1) {
        if (!valid) return;
        float v[M];
#pragma unroll
        for (int m = 0; m < M; ++m) v[m] = warp_reduce_sum(acc[m]);
        if constexpr (Epi::k_scatter) {
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) epi.store1(row, m, v[m]);
            }
        } else {
            epi.store(row, v, lane, 0xFFFFFFFFu);
        }
    } else {
        __shared__ float sm_red[k_rows_per_cta][WarpsPerRow][M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[lr][sk][m] = part;
        }
        __syncthreads();
        if (static_cast<int>(threadIdx.x) < k_rows_per_cta) {
            const int r = static_cast<int>(threadIdx.x);
            const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + r;
            if (out_row < w.rows) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float s = 0.0f;
#pragma unroll
                    for (int k = 0; k < WarpsPerRow; ++k) s += sm_red[r][k][m];
                    epi.store1(out_row, m, s);
                }
            }
        }
    }
}

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, l2::Evict Evict>
__global__ void __launch_bounds__(256, ((M <= 2 || (M == 3 && Fmt != weights::DenseFormat::q8_0)) ? 4 : (M <= 5 ? 3 : 2)))
gemv_swiglu_dp4a_kernel(weights::Dense w_gate, weights::Dense w_up,
                        const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
                        uint16_t* __restrict__ out_bf16, uint32_t zero_opaque) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4);
    constexpr int k_rows_per_cta = 4 / WarpsPerRow;
    constexpr int k_wpr2 = 2 * WarpsPerRow;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / k_wpr2;
    const int sub = warp - lr * k_wpr2;
    const int is_up = (sub >= WarpsPerRow) ? 1 : 0;
    const int sk = is_up ? (sub - WarpsPerRow) : sub;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    const bool valid = row < w_gate.rows;
    const int cols = w_gate.cols;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        weights::Dense w = w_gate;
        if (is_up) {
            w.data = w_up.data;
            w.scales = w_up.scales;
        }
        dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>(w, row, sk, nchunks, q8_qs, q8_ds, nblocks,
                                                   wpol, lane, acc);
    }

    __shared__ float sm_red[k_rows_per_cta][2][WarpsPerRow][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[lr][is_up][sk][m] = part;
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < k_rows_per_cta) {
        const int r = static_cast<int>(threadIdx.x);
        const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + r;
        if (out_row < w_gate.rows) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float g = 0.0f;
                float u = 0.0f;
#pragma unroll
                for (int k = 0; k < WarpsPerRow; ++k) {
                    g += sm_red[r][0][k][m];
                    u += sm_red[r][1][k][m];
                }
                const float y = (g / (1.0f + expf(-g))) * u;
                out_bf16[static_cast<std::size_t>(m) * w_gate.rows + out_row] =
                    f32_to_bf16_bits(y);
            }
        }
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_mma_q5q6_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(Fmt == weights::DenseFormat::q5_k || Fmt == weights::DenseFormat::q6_k);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;

    // Row stride 68 (4 mod 32) avoids 8-way SMEM bank conflicts across rg=0..7, t=0..3.
    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            union {
                float2 q5[k_tile_rows][9];
                float q6[k_tile_rows][17];
            } ds;
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < nchunks; ++c) {
        if constexpr (Fmt == weights::DenseFormat::q5_k) {
            uint32_t hdr_r[4];
            uint32_t vl_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                const auto* ptr_u32 =
                    reinterpret_cast<const uint32_t*>(w_bytes + gb * sizeof(BlockQ5_K));
                hdr_r[k] = (lane < 12) ? detail::ld_u32_stream<Evict>(ptr_u32 + lane, wpol) : 0u;
                vl_r[k] = detail::ld_u32_stream<Evict>(ptr_u32 + 12 + lane, wpol);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q5k_to_smem(hdr_r[k], vl_r[k], lane, sm.q.w[r_local], sm.q.ds.q5[r_local]);
            }
        } else {
            uint32_t u0_r[4];
            uint32_t u1_r[4];
            bool odd_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t gb =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                load_q6k_raw_warp<Evict>(w_bytes, gb, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane, sm.q.w[r_local],
                                   sm.q.ds.q6[r_local]);
            }
        }
        __syncthreads();

        const int blk_base = c << 3;
#pragma unroll
        for (int ws = 0; ws < 2; ++ws) {
            const int sb = warp * 2 + ws;
            if constexpr (Fmt == weights::DenseFormat::q5_k) {
                const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + t], sm.q.w[rg + 8][sb * 8 + t],
                                          sm.q.w[rg][sb * 8 + 4 + t],
                                          sm.q.w[rg + 8][sb * 8 + 4 + t]};
                const uint32_t b0 =
                    (rg < M)
                        ? static_cast<uint32_t>(__ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + t))
                        : 0u;
                const uint32_t b1 =
                    (rg < M) ? static_cast<uint32_t>(
                                   __ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + 4 + t))
                             : 0u;
                int32_t d_int[4] = {0, 0, 0, 0};
                mma_m16n8k32_s8(d_int, a_op, b0, b1);
                const float2 dm_a = sm.q.ds.q5[rg][sb];
                const float2 dm_b = sm.q.ds.q5[rg + 8][sb];
                const float2 xd0 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb)
                                               : make_float2(0.0f, 0.0f);
                const float2 xd1 = (2 * t + 1 < M)
                                       ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb)
                                       : make_float2(0.0f, 0.0f);
                acc[0] = fmaf(dm_a.x * xd0.x, static_cast<float>(d_int[0]),
                              fmaf(-dm_a.y, xd0.y, acc[0]));
                acc[1] = fmaf(dm_a.x * xd1.x, static_cast<float>(d_int[1]),
                              fmaf(-dm_a.y, xd1.y, acc[1]));
                acc[2] = fmaf(dm_b.x * xd0.x, static_cast<float>(d_int[2]),
                              fmaf(-dm_b.y, xd0.y, acc[2]));
                acc[3] = fmaf(dm_b.x * xd1.x, static_cast<float>(d_int[3]),
                              fmaf(-dm_b.y, xd1.y, acc[3]));
            } else {
                const float xd0 =
                    (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb).x : 0.0f;
                const float xd1 =
                    (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb).x : 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + p * 4 + t],
                                              sm.q.w[rg + 8][sb * 8 + p * 4 + t], 0u, 0u};
                    const uint32_t bx =
                        (rg < M) ? static_cast<uint32_t>(__ldg(
                                       q8_qs + (rg * nblocks + blk_base + sb) * 8 + p * 4 + t))
                                 : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                    const float ds_a = sm.q.ds.q6[rg][2 * sb + p];
                    const float ds_b = sm.q.ds.q6[rg + 8][2 * sb + p];
                    acc[0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[3]);
                }
            }
        }
        if (c + 1 < nchunks) __syncthreads();
    }

    __syncthreads();
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        sm.red[warp][m0][rg] = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        sm.red[warp][m1][rg] = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float sum =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        epi.store1(r0 + pr, pm, sum);
    }
}

template <int M, int ChunksPerStep, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)
gemv_mma_q5k_cpasync_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(ChunksPerStep == 1 || ChunksPerStep == 2);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = ChunksPerStep * 4;
    constexpr int k_u4_row = ChunksPerStep * 11;
    // Odd uint4 stride (11->44 u32 = 12 mod 32; 23->92 u32 = 28 mod 32) avoids SMEM bank conflicts.
    constexpr int k_stride = (ChunksPerStep == 1) ? 11 : 23;
    union Smem {
        uint4 raw[2][16][k_stride];
        float red[k_warps][M][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const int nsteps = nchunks / ChunksPerStep;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();
    const std::size_t row_bytes = static_cast<std::size_t>(nchunks) * sizeof(BlockQ5_K);
    const std::size_t step_bytes = static_cast<std::size_t>(ChunksPerStep) * sizeof(BlockQ5_K);

    auto resolve_row = [&](int r_local) -> const uint8_t* {
        const int row = r0 + r_local;
        const int phys =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
        return w_bytes + static_cast<std::size_t>(phys) * row_bytes;
    };

    const int r_a = (ChunksPerStep == 2) ? (warp * 2) : (warp * 4 + (lane / k_u4_row));
    const int o_a = (ChunksPerStep == 2) ? lane : (lane % k_u4_row);
    const int r_b = (ChunksPerStep == 2) ? (warp * 2 + 1) : (warp * 4 + ((lane + 32) / k_u4_row));
    const int o_b = (ChunksPerStep == 2) ? lane : ((lane + 32) % k_u4_row);
    const uint8_t* ptr_a = resolve_row(r_a) + o_a * 16;
    const uint8_t* ptr_b = resolve_row(r_b) + o_b * 16;

    auto issue_stage = [&](int step, int st) {
        const std::size_t off = static_cast<std::size_t>(step) * step_bytes;
        if constexpr (ChunksPerStep == 2) {
            if (lane < k_u4_row) {
                l2::cp_async16<Evict>(&sm.raw[st][r_a][lane], ptr_a + off, wpol);
                l2::cp_async16<Evict>(&sm.raw[st][r_b][lane], ptr_b + off, wpol);
            }
        } else {
            l2::cp_async16<Evict>(&sm.raw[st][r_a][o_a], ptr_a + off, wpol);
            if (lane < 12) {
                l2::cp_async16<Evict>(&sm.raw[st][r_b][o_b], ptr_b + off, wpol);
            }
        }
        cp_async_commit();
    };

    if (nsteps > 0) issue_stage(0, 0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int cip = (ChunksPerStep == 2) ? (warp >> 2) : 0;
    const int lw = warp & 3;

    for (int step = 0; step < nsteps; ++step) {
        const int st = step & 1;
        if (step + 1 < nsteps) {
            issue_stage(step + 1, st ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const auto* ra = reinterpret_cast<const uint32_t*>(&sm.raw[st][rg][cip * 11]);
        const auto* rb = reinterpret_cast<const uint32_t*>(&sm.raw[st][rg + 8][cip * 11]);
        mma_q5k_smem_block<M>(ra, rb, lw, rg, t, nblocks, (step * ChunksPerStep + cip) << 3, q8_qs,
                              q8_ds, acc);
        if (step + 2 < nsteps) __syncthreads();
    }

    const float sum = mma_cpasync_reduce_row<M, k_warps>(sm.red, acc, tid, warp, rg, t, r0, w.rows);
    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) epi.store1(r0 + pr, pm, sum);
}

template <int M, int ChunksPerStep, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)
gemv_mma_q6k_cpasync_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, uint32_t zero_opaque, Epi epi) {
    static_assert(ChunksPerStep == 1 || ChunksPerStep == 2);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_warps = ChunksPerStep * 4;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_step_bytes = ChunksPerStep * static_cast<int>(sizeof(BlockQ6_K));
    constexpr int k_u4_row = (k_step_bytes + 14 + 15) / 16;
    // Stride 15 (60 u32 = 28 mod 32) or 29 (116 u32 = 20 mod 32) avoids bank conflicts across rg=0..7.
    constexpr int k_stride = k_u4_row + 1;
    union Smem {
        struct {
            uint4 raw[2][16][k_stride];
            uint8_t off[2][16];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ Smem sm;

    pdl_fence_and_launch(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const int nsteps = nchunks / ChunksPerStep;
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const uint64_t wpol = l2::policy<Evict>();

    const int r_a = tid / k_u4_row;
    const int o_a = tid - r_a * k_u4_row;
    const int row_a = r0 + r_a;
    const int phys_a =
        (row_a < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row_a) : row_a)
                         : 0;

    const int idx_b = tid + k_threads;
    const bool has_b = idx_b < 16 * k_u4_row;
    const int r_b = has_b ? (idx_b / k_u4_row) : 0;
    const int o_b = has_b ? (idx_b - r_b * k_u4_row) : 0;
    const int row_b = r0 + r_b;
    const int phys_b =
        (has_b && row_b < w.rows)
            ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row_b) : row_b)
            : 0;

    const std::size_t row_bytes = static_cast<std::size_t>(nchunks) * sizeof(BlockQ6_K);
    const std::uintptr_t base_a =
        reinterpret_cast<std::uintptr_t>(w_bytes) + static_cast<std::size_t>(phys_a) * row_bytes;
    const std::uintptr_t base_b =
        reinterpret_cast<std::uintptr_t>(w_bytes) + static_cast<std::size_t>(phys_b) * row_bytes;

    auto issue_stage = [&](int step, int st) {
        const std::size_t step_off = static_cast<std::size_t>(step) * k_step_bytes;
        detail::cp_async16_slice<Evict>(&sm.q.raw[st][r_a][o_a], &sm.q.off[st][r_a],
                                        base_a + step_off, k_step_bytes, o_a, wpol);
        if (has_b) {
            detail::cp_async16_slice<Evict>(&sm.q.raw[st][r_b][o_b], &sm.q.off[st][r_b],
                                            base_b + step_off, k_step_bytes, o_b, wpol);
        }
        cp_async_commit();
    };

    if (nsteps > 0) issue_stage(0, 0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int cip = (ChunksPerStep == 2) ? (warp >> 2) : 0;
    const int lw = warp & 3;
    const int half = lw >> 1;
    const int q = lw & 1;

    auto load_xd = [&](int mi, int blk) { return __ldg(q8_ds + mi * nblocks + blk).x; };

    for (int step = 0; step < nsteps; ++step) {
        const int st = step & 1;
        if (step + 1 < nsteps) {
            issue_stage(step + 1, st ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t* pa = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg]) + sm.q.off[st][rg] +
                            cip * sizeof(BlockQ6_K);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg + 8]) +
                            sm.q.off[st][rg + 8] + cip * sizeof(BlockQ6_K);
        const int blk_base = (step * ChunksPerStep + cip) << 3;
        mma_q6k_smem_block<M>(pa, pb, half, q, rg, t, nblocks, blk_base, q8_qs, load_xd, acc);
        if (step + 2 < nsteps) __syncthreads();
    }

    const float sum = mma_cpasync_reduce_row<M, k_warps>(sm.red, acc, tid, warp, rg, t, r0, w.rows);
    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) epi.store1(r0 + pr, pm, sum);
}

// Stride 132 (4 mod 32, 16B aligned) prevents SMEM bank conflicts on STS.128 and MMA loads.
template <int M>
union MmaQ8TileSmem {
    struct alignas(16) {
        uint32_t w[16][132];
        float d[16][17];
    } q;
    float red[4][M][17];
};

template <int M, l2::Evict Evict, bool CheckValid = false>
__device__ __forceinline__ void mma_q8_split_reduce(
    const weights::Dense& w, const int (&phys_rows)[4], int sk, int split_k, int nblocks,
    int nchunks512, const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
    uint64_t wpol, int warp, int lane, MmaQ8TileSmem<M>& sm, bool sync_after_last) {
    const int rg = lane >> 2;
    const int t = lane & 3;
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u32 = reinterpret_cast<const uint32_t*>(w.scales);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = sk; c < nchunks512; c += split_k) {
        uint4 qw[4];
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (CheckValid) {
                if (phys_rows[k] < 0) {
                    qw[k] = make_uint4(0u, 0u, 0u, 0u);
                    dp[k] = 0u;
                    continue;
                }
            }
            const std::size_t gb =
                static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks512) +
                static_cast<std::size_t>(c);
            qw[k] = l2::ld_stream<Evict>(qs_u4 + gb * 32u + static_cast<std::size_t>(lane), wpol);
            dp[k] = (lane < 8) ? detail::ld_u32_stream<Evict>(
                                     ds_u32 + gb * 8u + static_cast<std::size_t>(lane), wpol)
                               : 0u;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r_local = warp * 4 + k;
            *reinterpret_cast<uint4*>(sm.q.w[r_local] + lane * 4) = qw[k];
            if (lane < 8) {
                sm.q.d[r_local][lane * 2] =
                    quant_f16_to_f32(static_cast<uint16_t>(dp[k] & 0xFFFFu));
                sm.q.d[r_local][lane * 2 + 1] =
                    quant_f16_to_f32(static_cast<uint16_t>(dp[k] >> 16));
            }
        }
        __syncthreads();

        const int blk_base = c << 4;
#pragma unroll
        for (int ws = 0; ws < 4; ++ws) {
            const int sb = warp * 4 + ws;
            const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + t], sm.q.w[rg + 8][sb * 8 + t],
                                      sm.q.w[rg][sb * 8 + 4 + t], sm.q.w[rg + 8][sb * 8 + 4 + t]};
            const uint32_t b0 =
                (rg < M)
                    ? static_cast<uint32_t>(__ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + t))
                    : 0u;
            const uint32_t b1 =
                (rg < M) ? static_cast<uint32_t>(
                               __ldg(q8_qs + (rg * nblocks + blk_base + sb) * 8 + 4 + t))
                         : 0u;
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, b0, b1);
            const float d_a = sm.q.d[rg][sb];
            const float d_b = sm.q.d[rg + 8][sb];
            const float xd0 =
                (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb).x : 0.0f;
            const float xd1 =
                (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb).x : 0.0f;
            acc[0] = fmaf(d_a * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(d_a * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(d_b * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(d_b * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
        if (sync_after_last || (c + split_k < nchunks512)) __syncthreads();
    }
    if (!sync_after_last) __syncthreads();

    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        sm.red[warp][m0][rg] = acc[0];
        sm.red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        sm.red[warp][m1][rg] = acc[1];
        sm.red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();
}

template <int M, int SplitK, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(128, 6)
gemv_mma_q8_split_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                         const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                         uint32_t* __restrict__ split_done, uint32_t zero_opaque, Epi epi) {
    static_assert(SplitK == 1 || SplitK == k_q8_splitk);
    static_assert(Epi::k_inputs == 1 && Epi::k_scatter);
    constexpr int k_tile_rows = 16;

    __shared__ MmaQ8TileSmem<M> sm;
    __shared__ bool sm_is_last;

    if constexpr (SplitK == 1) {
        pdl_fence_and_launch(zero_opaque);
    } else {
        pdl_wait_fenced(zero_opaque);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = (SplitK == 1) ? 0 : static_cast<int>(blockIdx.y);
    const int r0 = bx * k_tile_rows;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((Gather && w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : 0;
    }

    mma_q8_split_reduce<M, Evict>(w, phys_rows, sk, SplitK, nblocks, nchunks512, q8_qs, q8_ds,
                                  wpol, warp, lane, sm, false);

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if constexpr (SplitK == 1) {
        if (pm < M && (r0 + pr) < w.rows) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            epi.store1(r0 + pr, pm, sum);
        }
    } else {
        if (pm < M) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            split_partial[(static_cast<std::size_t>(bx) * SplitK + static_cast<std::size_t>(sk)) *
                              16 * M +
                          pm * 16 + pr] = sum;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            sm_is_last = (atomicAdd(split_done + bx, 1u) == static_cast<uint32_t>(SplitK - 1));
        }
        __syncthreads();
        if (!sm_is_last) return;
        if (pm < M && (r0 + pr) < w.rows) {
            float total = 0.0f;
            const std::size_t base_off = static_cast<std::size_t>(bx) * SplitK * 16 * M +
                                         static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
            for (int k = 0; k < SplitK; ++k) {
                total += split_partial[base_off + static_cast<std::size_t>(k) * 16 * M];
            }
            epi.store1(r0 + pr, pm, total);
        }
        __syncthreads();
        if (tid == 0) split_done[bx] = 0u;
    }
}

template <weights::DenseFormat Fmt, int M, int Chunks, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_cpasync(dim3 grid, bool use_pdl, cudaStream_t stream, const weights::Dense& w,
                        const Q8ScratchDev& q8, Epi epi) {
    if constexpr (Fmt == weights::DenseFormat::q5_k) {
        constexpr auto k_fn = gemv_mma_q5k_cpasync_kernel<M, Chunks, Epi, Gather, Evict>;
        set_smem_carveout_once(k_fn, 100);
        launch_dense(k_fn, grid, Chunks * 128, 0, 1, false, use_pdl, stream, w, q8.qs, q8.ds, 0u,
                     epi);
    } else {
        constexpr auto k_fn = gemv_mma_q6k_cpasync_kernel<M, Chunks, Epi, Gather, Evict>;
        set_smem_carveout_once(k_fn, 100);
        launch_dense(k_fn, grid, Chunks * 128, 0, 1, false, use_pdl, stream, w, q8.qs, q8.ds, 0u,
                     epi);
    }
}

template <weights::DenseFormat Fmt, int M, class Epi, bool Gather, l2::Evict Evict>
void launch_mma_q5q6_fmt(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                         cudaStream_t stream, Epi epi) {
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) {
        const int nchunks = w.cols >> 8;
        const bool prefer_1 = (Fmt == weights::DenseFormat::q5_k) && (sms >= 100);
        if (!prefer_1 && (nchunks & 1) == 0 && nchunks >= 2) {
            launch_mma_cpasync<Fmt, M, 2, Epi, Gather, Evict>(grid, use_pdl, stream, w, q8, epi);
        } else {
            launch_mma_cpasync<Fmt, M, 1, Epi, Gather, Evict>(grid, use_pdl, stream, w, q8, epi);
        }
        return;
    }
    launch_dense(gemv_mma_q5q6_kernel<Fmt, M, Epi, Gather, Evict>, grid, 128, 0, 1, false, use_pdl,
                 stream, w, q8.qs, q8.ds, 0u, epi);
}

template <int M, class Epi, bool Gather, l2::Evict Evict>
bool try_launch_mma_q8_split(const weights::Dense& w, const Q8ScratchDev& q8, bool use_pdl,
                             cudaStream_t stream, Epi epi) {
    const int nchunks = w.cols >> 8;
    if (w.scales == nullptr || (nchunks & 1) != 0 ||
        (reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u) {
        return false;
    }
    const int nchunks512 = nchunks >> 1;
    const int n_tiles = (w.rows + 15) / 16;
    if constexpr (Epi::k_allow_splitk && !Gather) {
        if (n_tiles <= k_q8_splitk_max_tiles && nchunks512 >= k_q8_splitk) {
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(k_q8_splitk));
            launch_dense(gemv_mma_q8_split_kernel<M, k_q8_splitk, Epi, Gather, Evict>, grid, 128, 0,
                         1, false, false, stream, w, q8.qs, q8.ds, q8.split_partial, q8.split_done,
                         0u, epi);
            return true;
        }
    }
    if (n_tiles >= 64) {
        const dim3 grid(static_cast<unsigned>(n_tiles));
        launch_dense(gemv_mma_q8_split_kernel<M, 1, Epi, Gather, Evict>, grid, 128, 0, 1, false,
                     use_pdl, stream, w, q8.qs, q8.ds, nullptr, nullptr, 0u, epi);
        return true;
    }
    return false;
}

template <int M, int WarpsPerRow, class Epi, l2::Evict Evict>
void launch_dp4a_gemv_wpr(const weights::Dense& w, const Q8ScratchDev& q8, bool use_pdl,
                          cudaStream_t stream, Epi epi) {
    constexpr int k_rpc = 8 / WarpsPerRow;
    const dim3 grid(static_cast<unsigned>((w.rows + k_rpc - 1) / k_rpc));
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_dp4a_kernel<k_fmt, M, WarpsPerRow, Epi, Evict>, grid, 256, 0, 1, false,
                     use_pdl, stream, w, q8.qs, q8.ds, 0u, epi);
    });
}

template <int M, class Epi, bool Gather, l2::Evict Evict>
void launch_dp4a_gemv_evict(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                            cudaStream_t stream, Epi epi) {
    if constexpr (M >= 2 && Epi::k_inputs == 1 && Epi::k_scatter) {
        if (w.format == weights::DenseFormat::q5_k) {
            launch_mma_q5q6_fmt<weights::DenseFormat::q5_k, M, Epi, Gather, Evict>(
                w, q8, sms, use_pdl, stream, epi);
            return;
        }
        if (w.format == weights::DenseFormat::q6_k) {
            launch_mma_q5q6_fmt<weights::DenseFormat::q6_k, M, Epi, Gather, Evict>(
                w, q8, sms, use_pdl, stream, epi);
            return;
        }
        if (w.format == weights::DenseFormat::q8_0 &&
            try_launch_mma_q8_split<M, Epi, Gather, Evict>(w, q8, use_pdl, stream, epi)) {
            return;
        }
    }
    if constexpr (Epi::k_allow_splitk && !Gather) {
        const int nchunks = w.cols >> 8;
        const int target = (sms > 0 ? sms : 82) * 4;
        if (w.rows <= target && nchunks >= 8) {
            launch_dp4a_gemv_wpr<M, 8, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 2 * target && nchunks >= 4) {
            launch_dp4a_gemv_wpr<M, 4, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
        if (w.rows <= 4 * target && nchunks >= 2) {
            launch_dp4a_gemv_wpr<M, 2, Epi, Evict>(w, q8, use_pdl, stream, epi);
            return;
        }
    }
    launch_dp4a_gemv_wpr<M, 1, Epi, Evict>(w, q8, use_pdl, stream, epi);
}

template <int M, class Epi, bool Gather>
void launch_dp4a_gemv(const weights::Dense& w, const Q8ScratchDev& q8, int sms, bool use_pdl,
                      bool use_l2, cudaStream_t stream, Epi epi) {
    l2::dispatch_evict(Epi::k_allow_splitk && use_l2, [&](auto ev_c) {
        launch_dp4a_gemv_evict<M, Epi, Gather, decltype(ev_c)::value>(w, q8, sms, use_pdl, stream,
                                                                      epi);
    });
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, (M <= 4 ? 6 : 4))
gemv_swiglu_mma_q8_split_kernel(weights::Dense w_gate, weights::Dense w_up,
                                const int32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds,
                                float* __restrict__ split_partial,
                                uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                                uint32_t zero_opaque) {
    constexpr int k_tile_rows = 16;
    constexpr int k_sk = 4;

    __shared__ MmaQ8TileSmem<M> sm;
    __shared__ bool sm_is_last;

    pdl_wait_fenced(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int r0 = bx * k_tile_rows;
    if (r0 >= w_gate.rows) return;

    const int nblocks = w_gate.cols >> 5;
    const int nchunks512 = w_gate.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] = (row < w_gate.rows) ? row : 0;
    }

    auto run_half = [&](const weights::Dense& w, int slot) {
        mma_q8_split_reduce<M, Evict>(w, phys_rows, sk, k_sk, nblocks, nchunks512, q8_qs, q8_ds,
                                      wpol, warp, lane, sm, true);

        const int pm = tid >> 4;
        const int pr = tid & 15;
        if (pm < M) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            split_partial[(static_cast<std::size_t>(bx) * (2 * k_sk) +
                           static_cast<std::size_t>(slot * k_sk + sk)) *
                              16 * M +
                          pm * 16 + pr] = sum;
        }
        __syncthreads();
    };

    run_half(w_gate, 0);
    run_half(w_up, 1);

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last = (atomicAdd(split_done + bx, 1u) == static_cast<uint32_t>(k_sk - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w_gate.rows) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const std::size_t g_base = static_cast<std::size_t>(bx) * (2 * k_sk) * 16 * M +
                                   static_cast<std::size_t>(pm) * 16 + pr;
        const std::size_t u_base = g_base + static_cast<std::size_t>(k_sk) * 16 * M;
#pragma unroll
        for (int k = 0; k < k_sk; ++k) {
            g_sum += split_partial[g_base + static_cast<std::size_t>(k) * 16 * M];
            u_sum += split_partial[u_base + static_cast<std::size_t>(k) * 16 * M];
        }
        const float y = (g_sum / (1.0f + expf(-g_sum))) * u_sum;
        out_bf16[static_cast<std::size_t>(pm) * w_gate.rows + (r0 + pr)] = f32_to_bf16_bits(y);
    }
    __syncthreads();
    if (tid == 0) split_done[bx] = 0u;
}

__device__ __forceinline__ void emit_q8_blk_warp32(uint16_t bf_bits, int32_t* q8_qs_out,
                                                   float2* q8_ds_out, std::size_t blk, int lane) {
    float qd = 0.0f;
    float qs = 0.0f;
    quantize_f32_warp32<true>(bf16_bits_to_f32(bf_bits), q8_qs_out + blk * 8, qd, &qs, lane);
    if (lane == 0) q8_ds_out[blk] = make_float2(qd, qs);
}

template <int M, int Sk>
__device__ __forceinline__ void swiglu_q8_tile_epilogue(
    int bx, int by, int tid, float local_sum, float* __restrict__ split_partial,
    uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out, int rows, bool& sm_is_last) {
    const int pm = tid >> 5;
    const int pr = tid & 31;
    const int r0 = bx * 32;
    if (pm < M) {
        split_partial[((static_cast<std::size_t>(bx) * (2 * Sk) + by) * M + pm) * 32 + pr] =
            local_sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last = (atomicAdd(split_done + bx, 1u) == static_cast<uint32_t>(2 * Sk - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    if (pm < M) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const std::size_t g_base = (static_cast<std::size_t>(bx) * (2 * Sk) * M + pm) * 32 + pr;
        const std::size_t u_base = g_base + static_cast<std::size_t>(Sk) * M * 32;
#pragma unroll
        for (int k = 0; k < Sk; ++k) {
            g_sum += split_partial[g_base + static_cast<std::size_t>(k) * M * 32];
            u_sum += split_partial[u_base + static_cast<std::size_t>(k) * M * 32];
        }
        const float y = (g_sum / (1.0f + expf(-g_sum))) * u_sum;
        const uint16_t bf_bits = f32_to_bf16_bits(y);
        if (out_bf16 != nullptr) {
            out_bf16[static_cast<std::size_t>(pm) * rows + (r0 + pr)] = bf_bits;
        }
        const std::size_t blk = static_cast<std::size_t>(pm) * static_cast<std::size_t>(rows >> 5) + bx;
        emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, pr);
    }
    __syncthreads();
    if (tid == 0) split_done[bx] = 0u;
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_swiglu_q8_mma_split_kernel(const void* g_data, const void* g_scales, const void* u_data,
                                const void* u_scales, int rows, int cols,
                                const int32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds,
                                float* __restrict__ split_partial,
                                uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                                int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out) {
    constexpr int k_sk = 4;
    __shared__ MmaQ8TileSmem<M> sm[2];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = warp >> 2;
    const int lw = warp & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int is_up = by >> 2;
    const int sk = by & 3;
    const int r0 = bx * 32;
    weights::Dense w{};
    w.data = is_up ? u_data : g_data;
    w.scales = is_up ? u_scales : g_scales;
    w.rows = rows;
    w.cols = cols;
    w.format = weights::DenseFormat::q8_0;
    const int nblocks = cols >> 5;
    const int nchunks512 = cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) phys_rows[k] = r0 + wg * 16 + lw * 4 + k;

    mma_q8_split_reduce<M, Evict>(w, phys_rows, sk, k_sk, nblocks, nchunks512, q8_qs, q8_ds,
                                  wpol, lw, lane, sm[wg], false);

    const int pm = tid >> 5;
    const int pr = tid & 31;
    const int hwg = pr >> 4;
    const int hpr = pr & 15;
    const float local_sum = (pm < M)
                                ? (sm[hwg].red[0][pm][hpr] + sm[hwg].red[1][pm][hpr] +
                                   sm[hwg].red[2][pm][hpr] + sm[hwg].red[3][pm][hpr])
                                : 0.0f;
    swiglu_q8_tile_epilogue<M, k_sk>(bx, by, tid, local_sum, split_partial, split_done, out_bf16,
                                     q8_qs_out, q8_ds_out, rows, sm_is_last);
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 3)
gemv_swiglu_q8_dp4a_split_kernel(const void* g_data, const void* g_scales, const void* u_data,
                                 const void* u_scales, int rows, int cols,
                                 const int32_t* __restrict__ q8_qs,
                                 const float2* __restrict__ q8_ds,
                                 float* __restrict__ split_partial,
                                 uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                                 int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out) {
    constexpr int k_sk = 4;
    __shared__ float sm_red[32][M];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int is_up = by >> 2;
    const int sk = by & 3;
    const int r0 = bx * 32;
    weights::Dense w{};
    w.data = is_up ? u_data : g_data;
    w.scales = is_up ? u_scales : g_scales;
    w.rows = rows;
    w.cols = cols;
    w.format = weights::DenseFormat::q8_0;
    const int nblocks = cols >> 5;
    const int nchunks512 = cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rl = warp + i * 8;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        for (int cb = sk; cb < nchunks512; cb += k_sk) {
            dot512_q8_0_split<M, Evict>(w, r0 + rl, cb, nchunks512, q8_qs, q8_ds, nblocks, wpol,
                                        lane, acc);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[rl][m] = part;
        }
    }
    __syncthreads();

    const int pm = tid >> 5;
    const int pr = tid & 31;
    const float local_sum = (pm < M) ? sm_red[pr][pm] : 0.0f;
    swiglu_q8_tile_epilogue<M, k_sk>(bx, by, tid, local_sum, split_partial, split_done, out_bf16,
                                     q8_qs_out, q8_ds_out, rows, sm_is_last);
}

template <int M, l2::Evict Evict>
void launch_swiglu_q8_evict(const weights::Dense& w_gate, const weights::Dense& w_up,
                            const Q8ScratchDev& q8_in, const Q8ScratchDev& q8_out, uint16_t* out_u16,
                            cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(w_gate.rows >> 5), 8u);
    if constexpr (M >= 2) {
        launch_dense(gemv_swiglu_q8_mma_split_kernel<M, Evict>, grid, 256, 0, 1, false, false,
                     stream, w_gate.data, w_gate.scales, w_up.data, w_up.scales, w_gate.rows,
                     w_gate.cols, q8_in.qs, q8_in.ds, q8_in.split_partial, q8_in.split_done,
                     out_u16, q8_out.qs, q8_out.ds);
    } else {
        launch_dense(gemv_swiglu_q8_dp4a_split_kernel<M, Evict>, grid, 256, 0, 1, false, false,
                     stream, w_gate.data, w_gate.scales, w_up.data, w_up.scales, w_gate.rows,
                     w_gate.cols, q8_in.qs, q8_in.ds, q8_in.split_partial, q8_in.split_done,
                     out_u16, q8_out.qs, q8_out.ds);
    }
}

template <int M>
void launch_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up,
                      const Q8ScratchDev& q8_in, const Q8ScratchDev& q8_out, uint16_t* out_u16,
                      bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_swiglu_q8_evict<M, decltype(ev_c)::value>(w_gate, w_up, q8_in, q8_out, out_u16,
                                                         stream);
    });
}

template <int M, int WarpsPerRow, l2::Evict Evict>
void launch_swiglu_dp4a_wpr(const weights::Dense& w_gate, const weights::Dense& w_up,
                            const Q8ScratchDev& q8, uint16_t* out_u16, bool use_pdl,
                            cudaStream_t stream) {
    constexpr int k_rpc = 4 / WarpsPerRow;
    const dim3 grid(static_cast<unsigned>((w_gate.rows + k_rpc - 1) / k_rpc));
    dispatch_dp4a_format(w_gate.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_swiglu_dp4a_kernel<k_fmt, M, WarpsPerRow, Evict>, grid, 256, 0, 1, false,
                     use_pdl, stream, w_gate, w_up, q8.qs, q8.ds, out_u16, 0u);
    });
}

template <int M, l2::Evict Evict>
void launch_swiglu_dp4a_evict(const weights::Dense& w_gate, const weights::Dense& w_up,
                              const Q8ScratchDev& q8, uint16_t* out_u16, int target, int nchunks,
                              bool use_pdl, cudaStream_t stream) {
    if constexpr (M >= 2) {
        const int n_tiles = (w_gate.rows + 15) / 16;
        if (w_gate.format == weights::DenseFormat::q8_0 && w_gate.scales != nullptr &&
            w_up.scales != nullptr && (nchunks & 1) == 0 && (nchunks >> 1) >= 4 &&
            n_tiles <= k_q8_splitk_max_tiles &&
            (reinterpret_cast<std::uintptr_t>(w_gate.data) & 15u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(w_up.data) & 15u) == 0u) {
            const dim3 grid(static_cast<unsigned>(n_tiles), 4u);
            launch_dense(gemv_swiglu_mma_q8_split_kernel<M, Evict>, grid, 128, 0, 1, false, false,
                         stream, w_gate, w_up, q8.qs, q8.ds, q8.split_partial, q8.split_done,
                         out_u16, 0u);
            return;
        }
    }
    if (w_gate.rows <= target && nchunks >= 4) {
        launch_swiglu_dp4a_wpr<M, 4, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    } else if (w_gate.rows <= 2 * target && nchunks >= 2) {
        launch_swiglu_dp4a_wpr<M, 2, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    } else {
        launch_swiglu_dp4a_wpr<M, 1, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    }
}

template <int M>
void launch_swiglu_dp4a(const weights::Dense& w_gate, const weights::Dense& w_up,
                        const Q8ScratchDev& q8, uint16_t* out_u16, int target, int nchunks,
                        bool use_pdl, bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_swiglu_dp4a_evict<M, decltype(ev_c)::value>(w_gate, w_up, q8, out_u16, target,
                                                           nchunks, use_pdl, stream);
    });
}

template <int M, class Epi, bool Gather>
void launch_tile_format(const weights::Dense& w, int sms, bool use_pdl, bool use_l2,
                        cudaStream_t stream, Epi epi) {
    if (dp4a_eligible(w)) {
        const int nblocks = w.cols >> 5;
        const Q8ScratchDev q8 = q8_scratch_for_current_device();
        const dim3 qgrid(static_cast<unsigned>((M * nblocks + 3) / 4),
                         static_cast<unsigned>(Epi::k_inputs));
        const bool needs_sum = q8_1_needs_sum(w.format);
        if (needs_sum) {
            quantize_x_q8_1_kernel<M, true, Epi><<<qgrid, 128, 0, stream>>>(
                w.cols, nblocks, q8.qs, q8.ds, epi);
        } else {
            quantize_x_q8_1_kernel<M, false, Epi><<<qgrid, 128, 0, stream>>>(
                w.cols, nblocks, q8.qs, q8.ds, epi);
        }
        CUDA_CHECK(cudaGetLastError());
        launch_dp4a_gemv<M, Epi, Gather>(w, q8, sms, use_pdl, use_l2, stream, epi);
        return;
    }

    const dim3 grid(static_cast<unsigned>((w.rows + 7) / 8));
    dispatch_quant_format(w.format, "dense: unsupported tile format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_tile_kernel<k_fmt, M, Epi, Gather>, grid, 256, 0, 1, false, use_pdl,
                     stream, w, 0u, epi);
    });
}

template <weights::DenseFormat k_f, int K, class E, l2::Evict k_evict>
void launch_wo_vec(int rows, int sms, bool use_pdl, Stream stream, const uint8_t* wp,
                   const float* sc, E epi) {
    auto launch = [&](auto block_c) {
        constexpr int k_block = decltype(block_c)::value;
        constexpr int k_wpb = k_block >> 5;
        const int blocks = (rows + k_wpb - 1) / k_wpb;
        launch_dense(gemv_wo_vec_kernel<k_f, K, k_block, E, k_evict>,
                     dim3(static_cast<unsigned>(blocks)), k_block, 0, 1, false, use_pdl, stream, wp,
                     sc, rows, 0u, epi);
    };
    if (sms > 0 && (rows % 6) == 0 && ((rows / 6) % sms) == 0) {
        launch(std::integral_constant<int, 192>{});
    } else if (has_high_tail(rows, 4, sms)) {
        launch(std::integral_constant<int, 64>{});
    } else {
        launch(std::integral_constant<int, 128>{});
    }
}

template <weights::DenseFormat k_f, int K, int k_m, int k_sk, int k_u, class E, l2::Evict k_evict>
void launch_wo_mma(int grid_x, int rows, bool use_pdl, Stream stream, const uint8_t* wp,
                   const float* sc, E epi) {
    launch_dense(gemv_wo_mma_kernel<k_f, K, k_m, k_sk, k_u, E, k_evict>,
                 dim3(static_cast<unsigned>(grid_x)), k_sk * 32, 0, 1, false, use_pdl, stream, wp,
                 sc, rows, 0u, epi);
}

template <weights::DenseFormat Fmt, int K, int Block, class Epi, bool Gather, l2::Evict Evict>
__global__ void __launch_bounds__(Block, (Block <= 128) ? 8 : 4)
gemv_row_wide_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                     uint32_t zero_opaque, Epi epi, const int32_t* __restrict__ row_map) {
    static_assert(Epi::k_inputs == 1);
    constexpr int k_warps = Block >> 5;
    constexpr bool k_use_u2 = (Fmt != weights::DenseFormat::bf16) && (K == Block * 8);
    constexpr int k_epc = (Fmt == weights::DenseFormat::bf16 || k_use_u2) ? 8 : 16;
    constexpr int k_step_elems = Block * k_epc;
    static_assert((K % k_step_elems) == 0);
    constexpr int k_steps = K / k_step_elems;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(K) * k_elem_bytes;
    __shared__ float sm_red[k_warps];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int phys_row = (Gather && row_map != nullptr) ? __ldg(row_map + row) : row;
    const uint8_t* wr = w + static_cast<std::size_t>(phys_row) * k_row_bytes;
    const __nv_bfloat16* x = epi.x_of(0);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[1] = {0.0f};
    if constexpr (k_use_u2) {
        const uint2 w0 = l2::ld_stream_u2_256b<Evict>(wr + static_cast<std::size_t>(tid) * 8, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u2_m<Fmt, 1>(w0, x, K, tid * 8, acc);
    } else if constexpr (k_steps == 1) {
        const uint4 w0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u4_m<Fmt, 1>(w0, x, K, tid * k_epc, acc);
    } else {
        uint4 r0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        uint4 r1 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + Block) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
#pragma unroll
        for (int s = 0; s < k_steps; s += 2) {
            const uint4 w0 = r0;
            if (s + 2 < k_steps) {
                r0 = l2::ld_stream_256b<Evict>(
                    wr + static_cast<std::size_t>((s + 2) * Block + tid) * 16, wpol);
            }
            accum_native_u4_m<Fmt, 1>(w0, x, K, (s * Block + tid) * k_epc, acc);
            if (s + 1 < k_steps) {
                const uint4 w1 = r1;
                if (s + 3 < k_steps) {
                    r1 = l2::ld_stream_256b<Evict>(
                        wr + static_cast<std::size_t>((s + 3) * Block + tid) * 16, wpol);
                }
                accum_native_u4_m<Fmt, 1>(w1, x, K, ((s + 1) * Block + tid) * k_epc, acc);
            }
        }
    }

    const float part = warp_reduce_sum(acc[0]);
    if (lane == 0) sm_red[warp] = part;
    __syncthreads();
    pdl_launch_dependents();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < k_warps; ++w_i) tot += sm_red[w_i];
        const float y = tot * native_row_scale<Fmt>(scales, static_cast<std::size_t>(phys_row));
        if constexpr (Epi::k_scatter) {
            epi.store1(row, 0, y);
        } else {
            const float yv[1] = {y};
            epi.store_row(row, yv);
        }
    }
}

template <weights::DenseFormat k_f, int K, int Block, class E, bool Gather, l2::Evict k_evict>
void launch_row_wide(int rows, bool use_pdl, Stream stream, const uint8_t* wp, const float* sc,
                     E epi, const int32_t* rm) {
    launch_dense(gemv_row_wide_kernel<k_f, K, Block, E, Gather, k_evict>,
                 dim3(static_cast<unsigned>(rows)), Block, 0, 1, false, use_pdl, stream, wp, sc,
                 rows, 0u, epi, rm);
}

template <weights::DenseFormat k_f, int K, int k_m, int k_sk, int Uq, class E, bool Gather,
          l2::Evict k_evict>
void launch_mma_sk(int rows, bool use_pdl, Stream stream, const uint8_t* wp, const float* sc, E epi,
                   const int32_t* rm) {
    constexpr int k_span = (k_f == weights::DenseFormat::bf16) ? 32 : 64;
    constexpr int k_u_pref = (k_f == weights::DenseFormat::bf16) ? k_mma_u_bf16 : Uq;
    constexpr int k_ks = K / k_sk;
    constexpr int k_u = (k_ks % (k_span * k_u_pref) == 0) ? k_u_pref
                        : (k_ks % (k_span * 4) == 0)      ? 4
                        : (k_ks % (k_span * 2) == 0)      ? 2
                                                          : 1;
    const dim3 blocks(static_cast<unsigned>((rows + 15) / 16));
    launch_dense(gemv_mma_kernel<k_f, K, k_m, k_sk, k_u, E, Gather, k_evict>, blocks, 32 * k_sk, 0,
                 1, false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
}

template <weights::DenseFormat k_f, int K, int k_m, int k_t, int k_b, class E, bool Gather,
          l2::Evict k_evict>
void launch_vec(int rows, bool use_pdl, Stream stream, const uint8_t* wp, const float* sc, E epi,
                const int32_t* rm, int grid_override = 0) {
    constexpr int k_rpc = k_b / k_t;
    const int nblocks = (grid_override > 0) ? grid_override : ((rows + k_rpc - 1) / k_rpc);
    launch_dense(gemv_vec_kernel<k_f, K, k_m, k_t, k_b, E, Gather, k_evict>,
                 dim3(static_cast<unsigned>(nblocks)), k_b, 0, 1, false, use_pdl, stream, wp, sc,
                 rows, 0u, epi, rm);
}

template <int K, int Block, int SplitK, int Uq, class E, bool Gather, bool AllowInt8TcHint,
          int k_m, l2::Evict k_evict, weights::DenseFormat k_f>
void launch_gemv_native(const weights::Dense& w, const gpu::Facts& facts, const gpu::Paths& paths,
                        Stream stream, E epi) {
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    const int32_t* rm = w.row_map;
    const int rows = w.rows;

    constexpr bool k_is_wo = !Gather && !E::k_scatter && (K == 3072);
    if constexpr (k_is_wo) {
        if constexpr (k_m == 1) {
            launch_wo_vec<k_f, K, E, k_evict>(rows, facts.sms, use_pdl, stream, wp, sc, epi);
            return;
        } else if constexpr (k_m >= 2) {
            const int waves =
                (facts.sms > 0) ? ((rows + 16 * facts.sms - 1) / (16 * facts.sms)) : 1;
            const int grid_x =
                (facts.sms > 0) ? std::min(waves * facts.sms, rows) : ((rows + 15) / 16);
            constexpr int k_u = (k_f == weights::DenseFormat::bf16) ? 3 : 4;
            if (waves == 1 && facts.sms > 0) {
                launch_wo_mma<k_f, K, k_m, 8, 3, E, k_evict>(grid_x, rows, use_pdl, stream, wp, sc,
                                                             epi);
            } else if (facts.sms > 0 && facts.sms < 112) {
                launch_wo_mma<k_f, K, k_m, 2, k_u, E, k_evict>(grid_x, rows, use_pdl, stream, wp,
                                                               sc, epi);
            } else {
                launch_wo_mma<k_f, K, k_m, 4, k_u, E, k_evict>(grid_x, rows, use_pdl, stream, wp,
                                                               sc, epi);
            }
            return;
        }
    }

    constexpr bool k_vec_small_m =
        (k_f != weights::DenseFormat::bf16) && E::k_scatter && (K == 2304) && (Block == 256) &&
        ((k_m == 2) || (E::k_inputs == 1 && k_m >= 2 && k_m <= 4));
    if constexpr (k_vec_small_m) {
        const bool compact_l2 =
            (facts.cc() < 89) || (facts.l2_bytes > 0 && facts.l2_bytes < (32ULL << 20));
        const bool large_single = (E::k_inputs == 1) && (facts.sms > 0) &&
                                  (rows >= facts.sms * 16) && (!compact_l2 || k_m <= 3);
        if (!prefer_int8_m1_tc(facts, paths, AllowInt8TcHint) && (k_m == 2 || large_single)) {
            if constexpr (E::k_inputs > 1) {
                if (facts.cc() < 89) {
                    launch_vec<k_f, K, k_m, 16, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
                } else {
                    launch_vec<k_f, K, k_m, 16, 64, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                        sc, epi, rm);
                }
            } else {
                launch_vec<k_f, K, k_m, 16, 256, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                     epi, rm);
            }
            return;
        }
    }

    constexpr bool k_nosync_mma = E::k_scatter && (E::k_inputs == 1) && (K == 2304) && (k_m >= 2);
    if constexpr (k_nosync_mma) {
        constexpr int k_w = 4;
        constexpr int k_u = (k_f == weights::DenseFormat::bf16) ? 3 : 4;
        const dim3 blocks(static_cast<unsigned>((rows + 16 * k_w - 1) / (16 * k_w)));
        launch_dense(gemv_mma_nosync_kernel<k_f, K, k_m, k_w, k_u, E, Gather, k_evict>, blocks,
                     32 * k_w, 0, 1, false, use_pdl, stream, wp, sc, rows, 0u, epi, rm);
        return;
    }

    auto run_mma = [&]() {
        const int blocks_x = (rows + 15) / 16;
        if constexpr ((K == 2048 && SplitK == 4) || (K == 8192 && SplitK == 8)) {
            if (facts.sms > 0 && blocks_x * SplitK < facts.sms) {
                launch_mma_sk<k_f, K, k_m, 16, Uq, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                       sc, epi, rm);
                return;
            }
        }
        launch_mma_sk<k_f, K, k_m, SplitK, Uq, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                   epi, rm);
    };
    if constexpr (k_m == 1 && Block > 0) {
        const bool force_tc = (paths.dense_m1 == gpu::DenseM1Path::tensor_core);
        const bool use_tc = (k_f == weights::DenseFormat::int8)
                                ? prefer_int8_m1_tc(facts, paths, AllowInt8TcHint)
                                : force_tc;
        if (use_tc) {
            run_mma();
            return;
        }
        constexpr int k_t =
            (k_f == weights::DenseFormat::bf16 || (E::k_inputs == 1 && (K % 512) == 0)) ? 32 : 16;
        if constexpr (k_f != weights::DenseFormat::bf16 && Block == 256 && E::k_inputs > 1) {
            if (facts.cc() < 89 || facts.cc() >= 100) {
                const int grid_x = pick_persistent_grid(rows, 8, facts.sms, 8);
                launch_vec<k_f, K, k_m, k_t, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                      epi, rm, grid_x);
            } else {
                const int grid_x = pick_persistent_grid(rows, 4, facts.sms, 16);
                launch_vec<k_f, K, k_m, k_t, 64, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                     epi, rm, grid_x);
            }
            return;
        }
        if constexpr (Block == 256 && E::k_inputs == 1 && k_t == 32 &&
                      (K == 512 || K == 2048 || K == 4096)) {
            if (facts.sms > 0 && rows < 24 * facts.sms) {
                if constexpr (K == 4096) {
                    launch_row_wide<k_f, K, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                     epi, rm);
                } else if constexpr (K == 2048) {
                    if (rows <= 256) {
                        launch_row_wide<k_f, K, 256, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
                    } else {
                        launch_row_wide<k_f, K, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
                    }
                } else if constexpr (K == 512) {
                    launch_row_wide<k_f, K, 64, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc,
                                                                    epi, rm);
                }
                return;
            }
        }
        if constexpr (Block == 256 && E::k_inputs == 1 && k_t == 32) {
            const int target_ctas = (facts.sms > 0) ? (2 * facts.sms) : 0;
            if (target_ctas > 0 && ((rows + 7) / 8) < target_ctas) {
                if (((rows + 3) / 4) < target_ctas && rows >= 32) {
                    launch_vec<k_f, K, k_m, 32, 64, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                        sc, epi, rm);
                } else {
                    launch_vec<k_f, K, k_m, 32, 128, E, Gather, k_evict>(rows, use_pdl, stream, wp,
                                                                         sc, epi, rm);
                }
                return;
            }
        }
        launch_vec<k_f, K, k_m, k_t, Block, E, Gather, k_evict>(rows, use_pdl, stream, wp, sc, epi,
                                                                rm);
    } else {
        run_mma();
    }
}

template <int K, int Block, int SplitK, int Uq, class E, bool Gather, bool AllowInt8TcHint,
          int k_m>
void dispatch_gemv_m(const weights::Dense& w, const gpu::Facts& facts, const gpu::Paths& paths,
                     Stream stream, E epi) {
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (w.format != weights::DenseFormat::bf16 && w.format != weights::DenseFormat::fp8 &&
        w.format != weights::DenseFormat::int8) {
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        launch_tile_format<k_m, E, Gather>(w, facts.sms, use_pdl, use_l2, stream, epi);
        return;
    }
    l2::dispatch_evict(use_l2, [&](auto evict_tag) {
        constexpr l2::Evict k_evict = decltype(evict_tag)::value;
        if (w.format == weights::DenseFormat::fp8) {
            launch_gemv_native<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m, k_evict,
                               weights::DenseFormat::fp8>(w, facts, paths, stream, epi);
        } else if (w.format == weights::DenseFormat::int8) {
            launch_gemv_native<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m, k_evict,
                               weights::DenseFormat::int8>(w, facts, paths, stream, epi);
        } else {
            launch_gemv_native<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m, k_evict,
                               weights::DenseFormat::bf16>(w, facts, paths, stream, epi);
        }
    });
}

template <int K, int Block, int SplitK, int Uq, template <int> class Epi, bool Gather,
          bool AllowInt8TcHint, class Make>
void dispatch_gemv_impl(const weights::Dense& w, int m, const gpu::Facts& facts,
                        const gpu::Paths& paths, Stream stream, Make make) {
    dispatch_m(m, "dense: m must be in 1..8", [&](auto mc) {
        constexpr int k_m = decltype(mc)::value;
        using E = Epi<k_m>;
        dispatch_gemv_m<K, Block, SplitK, Uq, E, Gather, AllowInt8TcHint, k_m>(
            w, facts, paths, stream, make(mc));
    });
}

template <int K, int Block, int SplitK, int Uq, template <int> class Epi, bool AllowInt8TcHint,
          class Make>
void dispatch_gemv(const weights::Dense& w, int m, const gpu::Facts& facts,
                   const gpu::Paths& paths, Stream stream, Make make) {
    dispatch_bool(w.row_map != nullptr, [&](auto gather_tag) {
        dispatch_gemv_impl<K, Block, SplitK, Uq, Epi, decltype(gather_tag)::value, AllowInt8TcHint>(
            w, m, facts, paths, stream, make);
    });
}

template <weights::DenseFormat Fmt, int K, l2::Evict Evict>
void launch_gemv_topk(const uint8_t* w, const float* scales, const __nv_bfloat16* x,
                      const int32_t* row_map, int valid_rows, int m, int top_k, int n_blocks,
                      bool use_pdl, Stream stream, float* stage_vals, int32_t* stage_ids) {
    constexpr int k_span = (Fmt == weights::DenseFormat::bf16) ? 32 : 64;
    constexpr int k_u_pref = (Fmt == weights::DenseFormat::bf16) ? k_mma_u_bf16 : k_mma_u_q_proj;
    constexpr int k_u = (K % (k_span * k_u_pref) == 0) ? k_u_pref
                        : (K % (k_span * 4) == 0)      ? 4
                        : (K % (k_span * 2) == 0)      ? 2
                                                       : 1;
    launch_dense(gemv_topk_kernel<Fmt, K, k_u, Evict>, dim3(static_cast<unsigned>(n_blocks)), 128,
                 0, 1, false, use_pdl, stream, w, scales, x, row_map, valid_rows, m, top_k, 0u,
                 stage_vals, stage_ids);
}

template <int K, l2::Evict Evict>
void dispatch_gemv_topk_fmt(const weights::Dense& w, const __nv_bfloat16* x, int valid_rows, int m,
                            int top_k, int n_blocks, bool use_pdl, Stream stream,
                            float* stage_vals, int32_t* stage_ids) {
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    switch (w.format) {
        case weights::DenseFormat::bf16:
            launch_gemv_topk<weights::DenseFormat::bf16, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals,
                stage_ids);
            break;
        case weights::DenseFormat::fp8:
            launch_gemv_topk<weights::DenseFormat::fp8, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals,
                stage_ids);
            break;
        case weights::DenseFormat::int8:
            launch_gemv_topk<weights::DenseFormat::int8, K, Evict>(
                wp, sc, x, w.row_map, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals,
                stage_ids);
            break;
        default:
            SEPPIA_CHECK(false, "dense::gemv_topk: unsupported weight format");
    }
}

}  // namespace

void proj(const void* xin_bf16, int m, const weights::Dense& w, const int* segments, int nseg,
          float* out, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(xin_bf16 && segments && out && nseg > 0, "dense::proj: invalid argument");
    validate_weight(w, k_h, true);
    auto make = [&](auto mc) {
        constexpr int k_m = decltype(mc)::value;
        return ProjEpi<k_m>{static_cast<const __nv_bfloat16*>(xin_bf16), segments, nseg, w.rows, out};
    };
    dispatch_gemv<k_h, 256, k_proj_splitk, k_mma_u_q_proj, ProjEpi, true>(w, m, facts, paths,
                                                                          stream, make);
}

void proj_conv(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
               float* conv_state, float* out, float* conv_hist, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && conv_w && conv_state && out, "dense::proj_conv: null argument");
    SEPPIA_CHECK(w.rows == k_h, "dense::proj_conv: w.rows must be 2304");
    validate_weight(w, 3072, false);
    dispatch_gemv_impl<3072, 32, k_conv_splitk, k_mma_u_q, ConvEpi, false, false>(
        w, m, facts, paths, stream, [&](auto mc) {
            constexpr int k_m = decltype(mc)::value;
            return ConvEpi<k_m>{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state, out,
                               conv_hist};
        });
}

void proj_conv_tree(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
                    float* conv_state, float* out, float* conv_hist, const uint8_t* tree_mask,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    if (tree_mask == nullptr || m == 1) {
        proj_conv(x_bf16, m, w, conv_w, conv_state, out, conv_hist, facts, paths, stream);
        return;
    }
    SEPPIA_CHECK(x_bf16 && conv_w && conv_state && out, "dense::proj_conv_tree: null argument");
    SEPPIA_CHECK(w.rows == k_h, "dense::proj_conv_tree: w.rows must be 2304");
    validate_weight(w, 3072, false);
    dispatch_gemv_impl<3072, 32, k_conv_splitk, k_mma_u_q, ConvTreeEpi, false, false>(
        w, m, facts, paths, stream, [&](auto mc) {
            constexpr int k_m = decltype(mc)::value;
            return ConvTreeEpi<k_m>{static_cast<const __nv_bfloat16*>(x_bf16), conv_w, conv_state,
                                   out, conv_hist, tree_mask};
        });
}

void head(const void* x_bf16, int m, const weights::Dense& w, float* out, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && out, "dense::head: null argument");
    validate_weight(w, k_h, true);
    auto make = [&](auto mc) {
        constexpr int k_m = decltype(mc)::value;
        return HeadEpi<k_m>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out};
    };
    dispatch_gemv<k_h, 256, k_head_splitk, k_mma_u_q_proj, HeadEpi, false>(w, m, facts, paths,
                                                                           stream, make);
}

bool supports_gemv(const weights::Dense& w, int rows) noexcept {
    if (w.format == weights::DenseFormat::exl3) {
        return exl3_supports_gemv(w, rows);
    }
    if (rows <= 0 || rows > k_max_decode_m) return false;
    if (!is_native_format(w.format)) return true;
    return w.cols == 256 || w.cols == 512 || w.cols == 2048 || w.cols == 2304 ||
           w.cols == 3072 || w.cols == 4096 || w.cols == 6144 || w.cols == 6912 ||
           w.cols == 8192 || w.cols == 9216 || w.cols == 10240;
}

namespace {

template <int M>
void launch_gemv_tile(const weights::Dense& w, const void* x_bf16, float* out_f32,
                      uint16_t* out_bf16, int sms, bool use_pdl, bool use_l2, cudaStream_t stream) {
    GemvEpi<M> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16};
    if (w.row_map != nullptr) {
        launch_tile_format<M, GemvEpi<M>, true>(w, sms, use_pdl, use_l2, stream, epi);
    } else {
        launch_tile_format<M, GemvEpi<M>, false>(w, sms, use_pdl, use_l2, stream, epi);
    }
}

template <int M>
__device__ __forceinline__ void silu_q8_tile_epilogue(
    int bx, int tid, float total, uint16_t* __restrict__ silu_bf16_out,
    float* __restrict__ tail_out, int32_t* __restrict__ q8_qs_out,
    float2* __restrict__ q8_ds_out, int silu_rows, int tail_rows, int silu_nblocks,
    float pre_scale, float tail_scale) {
    const int pm = tid >> 5;
    const int pr = tid & 31;
    const int r0 = bx * 32;
    if (pm < M) {
        const float scaled = round_bf16(total) * pre_scale;
        if (r0 < silu_rows) {
            const float sv = scaled / (1.0f + expf(-scaled));
            const uint16_t bf_bits = f32_to_bf16_bits(sv);
            if (silu_bf16_out != nullptr) {
                silu_bf16_out[static_cast<std::size_t>(pm) * silu_rows + (r0 + pr)] = bf_bits;
            }
            const std::size_t blk = static_cast<std::size_t>(pm) * silu_nblocks + bx;
            emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, pr);
        } else if (tail_out != nullptr && pr < tail_rows) {
            tail_out[static_cast<std::size_t>(pm) * tail_rows + pr] =
                tail_scale / (1.0f + expf(-scaled));
        }
    }
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t* p, uint32_t val) {
    uint32_t old;
    // Acquire-release GPU atomic orders producer stores before consumer L2 reads without membar.gl.
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(p), "r"(val)
                 : "memory");
    return old;
}

__device__ __forceinline__ uint16_t ld_cg_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, 6)
gemv_silu_q8_mma_part_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                             const float2* __restrict__ q8_ds, float* __restrict__ split_partial) {
    __shared__ MmaQ8TileSmem<M> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int r0 = bx * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : -1;
    }

    mma_q8_split_reduce<M, Evict, true>(w, phys_rows, sk, split_k, nblocks, nchunks512, q8_qs,
                                        q8_ds, wpol, warp, lane, sm, false);

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float local_sum =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        split_partial[(static_cast<std::size_t>(sk) * M + pm) * w.rows + (r0 + pr)] = local_sum;
    }
}

template <int M>
__global__ void __launch_bounds__(256)
silu_q8_reduce_emit_kernel(const float* __restrict__ split_partial, int split_k, int w_rows,
                           uint16_t* __restrict__ silu_bf16_out, float* __restrict__ tail_out,
                           int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                           int silu_rows, int tail_rows, int silu_nblocks, float pre_scale,
                           float tail_scale) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 256 + tid;
    const std::size_t stride = static_cast<std::size_t>(M) * static_cast<std::size_t>(w_rows);

    if (row < silu_rows) {
        const std::size_t base = static_cast<std::size_t>(m) * static_cast<std::size_t>(w_rows) +
                                 static_cast<std::size_t>(row);
        float total = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            total += split_partial[static_cast<std::size_t>(sk) * stride + base];
        }
        const float scaled = round_bf16(total) * pre_scale;
        const float sv = scaled / (1.0f + expf(-scaled));
        const uint16_t bf_bits = f32_to_bf16_bits(sv);
        if (silu_bf16_out != nullptr) {
            silu_bf16_out[static_cast<std::size_t>(m) * silu_rows + row] = bf_bits;
        }
        const int lane = tid & 31;
        const std::size_t blk =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(silu_nblocks) + (row >> 5);
        emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
    }

    if (blockIdx.y == 0 && tail_out != nullptr && tid < tail_rows) {
        const std::size_t base = static_cast<std::size_t>(m) * static_cast<std::size_t>(w_rows) +
                                 static_cast<std::size_t>(silu_rows + tid);
        float total = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            total += split_partial[static_cast<std::size_t>(sk) * stride + base];
        }
        const float scaled = round_bf16(total) * pre_scale;
        tail_out[static_cast<std::size_t>(m) * tail_rows + tid] =
            tail_scale / (1.0f + expf(-scaled));
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_silu_q8_dp4a_1row_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                              const float2* __restrict__ q8_ds, uint16_t* __restrict__ stage_bf,
                              uint32_t* __restrict__ split_done,
                              uint16_t* __restrict__ silu_bf16_out, float* __restrict__ tail_out,
                              int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                              int silu_rows, int tail_rows, int silu_nblocks, float pre_scale,
                              float tail_scale) {
    __shared__ float sm_red[8][M];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= w.rows) return;

    const int phys_row = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u32 = reinterpret_cast<const uint32_t*>(w.scales);
    const int sb = lane >> 1;
    const int half = lane & 1;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (nchunks512 == 16) {
        const std::size_t gb0 = static_cast<std::size_t>(phys_row) * 16u + warp;
        const std::size_t gb1 = gb0 + 8u;
        const uint4 qw0 = l2::ld_stream<Evict>(qs_u4 + gb0 * 32u + lane, wpol);
        const uint4 qw1 = l2::ld_stream<Evict>(qs_u4 + gb1 * 32u + lane, wpol);
        const uint32_t dp0 =
            (lane < 8) ? detail::ld_u32_stream<Evict>(ds_u32 + gb0 * 8u + lane, wpol) : 0u;
        const uint32_t dp1 =
            (lane < 8) ? detail::ld_u32_stream<Evict>(ds_u32 + gb1 * 8u + lane, wpol) : 0u;
        const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, dp0, sb >> 1);
        const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, dp1, sb >> 1);
        const float d0 =
            quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
        const float d1 =
            quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t b0 =
                static_cast<std::size_t>(m) * nblocks + static_cast<std::size_t>(warp << 4) + sb;
            const std::size_t b1 = b0 + 128u;
            const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(q8_qs + b0 * 8u) + half);
            const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(q8_qs + b1 * 8u) + half);
            int32_t p0 = __dp4a(static_cast<int32_t>(qw0.x), static_cast<int32_t>(x0.x), 0);
            p0 = __dp4a(static_cast<int32_t>(qw0.y), static_cast<int32_t>(x0.y), p0);
            p0 = __dp4a(static_cast<int32_t>(qw0.z), static_cast<int32_t>(x0.z), p0);
            p0 = __dp4a(static_cast<int32_t>(qw0.w), static_cast<int32_t>(x0.w), p0);
            int32_t p1 = __dp4a(static_cast<int32_t>(qw1.x), static_cast<int32_t>(x1.x), 0);
            p1 = __dp4a(static_cast<int32_t>(qw1.y), static_cast<int32_t>(x1.y), p1);
            p1 = __dp4a(static_cast<int32_t>(qw1.z), static_cast<int32_t>(x1.z), p1);
            p1 = __dp4a(static_cast<int32_t>(qw1.w), static_cast<int32_t>(x1.w), p1);
            acc[m] = fmaf(d1 * __ldg(q8_ds + b1).x, static_cast<float>(p1),
                          (d0 * __ldg(q8_ds + b0).x) * static_cast<float>(p0));
        }
    } else {
        for (int cb = warp; cb < nchunks512; cb += 8) {
            dot512_q8_0_split<M, Evict>(w, phys_row, cb, nchunks512, q8_qs, q8_ds, nblocks, wpol,
                                        lane, acc);
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[warp][m] = part;
    }
    __syncthreads();

    if (row >= silu_rows) {
        if (tail_out != nullptr && tid < M && (row - silu_rows) < tail_rows) {
            const float tot = (sm_red[0][tid] + sm_red[1][tid]) +
                              (sm_red[2][tid] + sm_red[3][tid]) +
                              (sm_red[4][tid] + sm_red[5][tid]) +
                              (sm_red[6][tid] + sm_red[7][tid]);
            const float scaled = round_bf16(tot) * pre_scale;
            tail_out[static_cast<std::size_t>(tid) * tail_rows + (row - silu_rows)] =
                tail_scale / (1.0f + expf(-scaled));
        }
        return;
    }

    uint16_t* dst_bf = (silu_bf16_out != nullptr) ? silu_bf16_out : stage_bf;
    const int tile32 = row >> 5;
    if (tid < M) {
        const float tot = (sm_red[0][tid] + sm_red[1][tid]) + (sm_red[2][tid] + sm_red[3][tid]) +
                          (sm_red[4][tid] + sm_red[5][tid]) + (sm_red[6][tid] + sm_red[7][tid]);
        const float scaled = round_bf16(tot) * pre_scale;
        const float sv = scaled / (1.0f + expf(-scaled));
        dst_bf[static_cast<std::size_t>(tid) * silu_rows + row] = f32_to_bf16_bits(sv);
    }
    __syncthreads();
    if (tid == 0) {
        sm_is_last = (atom_add_acq_rel_gpu(split_done + tile32, 1u) == 31u);
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int r32 = tile32 * 32;
    if (warp < M) {
        const uint16_t bf_bits =
            ld_cg_u16(dst_bf + static_cast<std::size_t>(warp) * silu_rows + r32 + lane);
        const std::size_t blk = static_cast<std::size_t>(warp) * silu_nblocks + tile32;
        emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
    }
    __syncthreads();
    if (tid == 0) split_done[tile32] = 0u;
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_silu_q8_dp4a_nosplit_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                 const float2* __restrict__ q8_ds,
                                 uint16_t* __restrict__ silu_bf16_out, float* __restrict__ tail_out,
                                 int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                 int silu_rows, int tail_rows, int silu_nblocks, float pre_scale,
                                 float tail_scale) {
    __shared__ float sm_red[32][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int r0 = bx * 32;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rl = warp + i * 8;
        const int row = r0 + rl;
        if (row < w.rows) {
            const int phys_row = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            dp4a_row_accum<Fmt, M, 1, Evict>(w, phys_row, 0, nchunks, q8_qs, q8_ds, nblocks, wpol,
                                             lane, acc);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float part = warp_reduce_sum(acc[m]);
                if (lane == 0) sm_red[rl][m] = part;
            }
        }
    }
    __syncthreads();

    const int pm = tid >> 5;
    const int pr = tid & 31;
    const float local_sum = (pm < M && (r0 + pr) < w.rows) ? sm_red[pr][pm] : 0.0f;
    silu_q8_tile_epilogue<M>(bx, tid, local_sum, silu_bf16_out, tail_out, q8_qs_out, q8_ds_out,
                             silu_rows, tail_rows, silu_nblocks, pre_scale, tail_scale);
}

template <int M, l2::Evict Evict>
void launch_silu_q8_evict(const weights::Dense& w, const Q8ScratchDev& q8_in,
                          const Q8ScratchDev& q8_out, uint16_t* silu_bf16_out, float* tail_out,
                          const SiluQ8Spec& spec, cudaStream_t stream) {
    const int nchunks = w.cols >> 8;
    const bool use_q8_512 = (w.format == weights::DenseFormat::q8_0) && (w.scales != nullptr) &&
                            ((nchunks & 1) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
    const int nchunks512 = nchunks >> 1;
    if constexpr (M >= 2) {
        if (use_q8_512 && nchunks512 > 0) {
            const int row_tiles = (w.rows + 15) / 16;
            const int split_k = std::min(nchunks512, 8);
            const dim3 grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(split_k));
            launch_dense(gemv_silu_q8_mma_part_kernel<M, Evict>, grid, 128, 0, 1, false, false,
                         stream, w, q8_in.qs, q8_in.ds, q8_in.split_partial);
            const dim3 rgrid(static_cast<unsigned>(M),
                             static_cast<unsigned>((spec.silu_rows + 255) / 256));
            silu_q8_reduce_emit_kernel<M><<<rgrid, 256, 0, stream>>>(
                q8_in.split_partial, split_k, w.rows, silu_bf16_out, tail_out, q8_out.qs, q8_out.ds,
                spec.silu_rows, spec.tail_rows, spec.silu_rows >> 5, spec.pre_scale,
                spec.tail_scale);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    } else if (use_q8_512 && nchunks512 >= 8) {
        const dim3 grid(static_cast<unsigned>(w.rows));
        auto* stage_bf = reinterpret_cast<uint16_t*>(q8_in.split_partial);
        launch_dense(gemv_silu_q8_dp4a_1row_kernel<M, Evict>, grid, 256, 0, 1, false, false,
                     stream, w, q8_in.qs, q8_in.ds, stage_bf, q8_in.split_done, silu_bf16_out,
                     tail_out, q8_out.qs, q8_out.ds, spec.silu_rows, spec.tail_rows,
                     spec.silu_rows >> 5, spec.pre_scale, spec.tail_scale);
        return;
    }
    const dim3 grid(static_cast<unsigned>((w.rows + 31) / 32));
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_silu_q8_dp4a_nosplit_kernel<k_fmt, M, Evict>, grid, 256, 0, 1, false,
                     false, stream, w, q8_in.qs, q8_in.ds, silu_bf16_out, tail_out, q8_out.qs,
                     q8_out.ds, spec.silu_rows, spec.tail_rows, spec.silu_rows >> 5, spec.pre_scale,
                     spec.tail_scale);
    });
}

template <int M>
void launch_silu_q8(const weights::Dense& w, const Q8ScratchDev& q8_in,
                    const Q8ScratchDev& q8_out, uint16_t* silu_bf16_out, float* tail_out,
                    const SiluQ8Spec& spec, bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_silu_q8_evict<M, decltype(ev_c)::value>(w, q8_in, q8_out, silu_bf16_out, tail_out,
                                                       spec, stream);
    });
}

template <int M>
__device__ __forceinline__ void gated_mix_tile_epilogue(
    int bx, int g, int groups, int group_dim, int tid, float gate_dot,
    const __nv_bfloat16* __restrict__ xn, float* __restrict__ split_partial,
    uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ tap_out, std::size_t tap_row_elems, std::size_t tap_col_offset,
    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out, bool& sm_is_last) {
    const int pm = tid >> 5;
    const int pr = tid & 31;
    const int d = bx * 32 + pr;
    auto* __restrict__ xs_partial = reinterpret_cast<float2*>(split_partial);
    if (pm < M) {
        const float g_bf = round_bf16(gate_dot);
        const float sig = 1.0f / (1.0f + expf(-g_bf));
        const std::size_t xn_off =
            (static_cast<std::size_t>(pm) * groups + g) * group_dim + d;
        const float x_val = __bfloat162float(xn[xn_off]);
        xs_partial[((static_cast<std::size_t>(bx) * groups + g) * M + pm) * 32 + pr] =
            make_float2(x_val, sig);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last = (atomicAdd(split_done + bx, 1u) == static_cast<uint32_t>(groups - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    if (pm < M) {
        float acc = 0.0f;
        const std::size_t base = (static_cast<std::size_t>(bx) * groups * M + pm) * 32 + pr;
        for (int k = 0; k < groups; ++k) {
            const float2 xs = xs_partial[base + static_cast<std::size_t>(k) * M * 32];
            acc = fmaf(xs.x, xs.y, acc);
        }
        const uint16_t bf_bits = f32_to_bf16_bits(acc / static_cast<float>(groups));
        out_bf16[static_cast<std::size_t>(pm) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(pm) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
        if (q8_qs_out != nullptr) {
            const std::size_t blk =
                static_cast<std::size_t>(pm) * static_cast<std::size_t>(group_dim >> 5) + bx;
            emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, pr);
        }
    }
    __syncthreads();
    if (tid == 0) split_done[bx] = 0u;
}

template <int M, int Parts, int Warps>
__device__ __forceinline__ void gated_mix_pair_emit_q8(
    int bx, int tid, int warp, int lane, int group_dim, const uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ split_done, int32_t* __restrict__ q8_qs_out,
    float2* __restrict__ q8_ds_out, bool& sm_is_last) {
    __syncthreads();
    constexpr int k_shift = (Parts == 2) ? 1 : 2;
    const int tile32 = bx >> k_shift;
    if (tid == 0) {
        sm_is_last =
            (atom_add_acq_rel_gpu(split_done + tile32, 1u) == static_cast<uint32_t>(Parts - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;
    const int r32 = tile32 * 32;
#pragma unroll
    for (int m = warp; m < M; m += Warps) {
        const uint16_t bf_bits =
            ld_cg_u16(out_bf16 + static_cast<std::size_t>(m) * group_dim + r32 + lane);
        const std::size_t blk =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(group_dim >> 5) + tile32;
        emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
    }
    __syncthreads();
    if (tid == 0) split_done[tile32] = 0u;
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_gated_mix_mma_q6k_32col_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                    const float2* __restrict__ q8_ds,
                                    const __nv_bfloat16* __restrict__ xn,
                                    uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                    std::size_t tap_row_elems, std::size_t tap_col_offset,
                                    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                    int group_dim) {
    constexpr int k_groups = 4;
    constexpr int k_grp32_bytes = 32 * static_cast<int>(sizeof(BlockQ6_K));
    constexpr int k_u4_grp32 = (k_grp32_bytes + 14 + 15) / 16;
    union Smem {
        struct {
            uint4 raw[k_groups][k_u4_grp32];
            uint8_t off[k_groups];
        } q;
        float acc[k_groups][M][33];
    };
    __shared__ Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wid_g = warp >> 1;
    const int wid_h = warp & 1;
    const int gtid = tid & 63;
    const int tile32 = static_cast<int>(blockIdx.x);
    const int d0 = tile32 * 32;
    const uint64_t wpol = l2::policy<Evict>();

    const std::size_t byte_off =
        (static_cast<std::size_t>(wid_g) * group_dim + d0) * sizeof(BlockQ6_K);
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(w.data) + byte_off;
#pragma unroll
    for (int o = gtid; o < k_u4_grp32; o += 64) {
        detail::cp_async16_slice<Evict>(&sm.q.raw[wid_g][o], (o == 0) ? &sm.q.off[wid_g] : nullptr,
                                        addr, k_grp32_bytes, o, wpol);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int rg = lane >> 2;
    const int t = lane & 3;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(sm.q.raw[wid_g]) + sm.q.off[wid_g] +
                          static_cast<std::size_t>(wid_h) * 16u * sizeof(BlockQ6_K);
    const uint8_t* pa = base + rg * sizeof(BlockQ6_K);
    const uint8_t* pb = base + (rg + 8) * sizeof(BlockQ6_K);
    const float d_a = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(pa + 208));
    const float d_b = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(pb + 208));

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto run_sub = [&](int sb, uint32_t wa0, uint32_t wb0, uint32_t wa1, uint32_t wb1,
                       uint32_t bx0, uint32_t bx1, float xd0, float xd1) {
        const float dsa0 =
            d_a * static_cast<float>(reinterpret_cast<const int8_t*>(pa + 192)[2 * sb]);
        const float dsb0 =
            d_b * static_cast<float>(reinterpret_cast<const int8_t*>(pb + 192)[2 * sb]);
        const float dsa1 =
            d_a * static_cast<float>(reinterpret_cast<const int8_t*>(pa + 192)[2 * sb + 1]);
        const float dsb1 =
            d_b * static_cast<float>(reinterpret_cast<const int8_t*>(pb + 192)[2 * sb + 1]);
        {
            const uint32_t a_op[4] = {wa0, wb0, 0u, 0u};
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, bx0, 0u);
            acc[0] = fmaf(dsa0 * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(dsa0 * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(dsb0 * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(dsb0 * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
        {
            const uint32_t a_op[4] = {wa1, wb1, 0u, 0u};
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, bx1, 0u);
            acc[0] = fmaf(dsa1 * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(dsa1 * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(dsb1 * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(dsb1 * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
    };

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t qha0 = detail::lds_u32_u16(pa + 128 + half * 32 + t * 4);
        const uint32_t qha1 = detail::lds_u32_u16(pa + 128 + half * 32 + 16 + t * 4);
        const uint32_t qhb0 = detail::lds_u32_u16(pb + 128 + half * 32 + t * 4);
        const uint32_t qhb1 = detail::lds_u32_u16(pb + 128 + half * 32 + 16 + t * 4);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int sb0 = half * 4 + q;
            const int sb1 = sb0 + 2;
            const float xd0_0 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * 8 + sb0).x : 0.0f;
            const float xd1_0 = (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * 8 + sb0).x : 0.0f;
            const float xd0_1 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * 8 + sb1).x : 0.0f;
            const float xd1_1 = (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * 8 + sb1).x : 0.0f;
            const uint32_t xb0_0 =
                (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb0) * 8 + t)) : 0u;
            const uint32_t xb0_1 =
                (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb0) * 8 + 4 + t)) : 0u;
            const uint32_t xb1_0 =
                (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb1) * 8 + t)) : 0u;
            const uint32_t xb1_1 =
                (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb1) * 8 + 4 + t)) : 0u;
            const uint32_t qla0 = detail::lds_u32_u16(pa + half * 64 + q * 32 + t * 4);
            const uint32_t qla1 = detail::lds_u32_u16(pa + half * 64 + q * 32 + 16 + t * 4);
            const uint32_t qlb0 = detail::lds_u32_u16(pb + half * 64 + q * 32 + t * 4);
            const uint32_t qlb1 = detail::lds_u32_u16(pb + half * 64 + q * 32 + 16 + t * 4);
            const int sh_lo = (q == 0) ? 4 : 2;
            run_sub(sb0,
                    q6_sub32_u32((qla0 & 0x0F0F0F0Fu) | ((qha0 << sh_lo) & 0x30303030u)),
                    q6_sub32_u32((qlb0 & 0x0F0F0F0Fu) | ((qhb0 << sh_lo) & 0x30303030u)),
                    q6_sub32_u32((qla1 & 0x0F0F0F0Fu) | ((qha1 << sh_lo) & 0x30303030u)),
                    q6_sub32_u32((qlb1 & 0x0F0F0F0Fu) | ((qhb1 << sh_lo) & 0x30303030u)),
                    xb0_0, xb0_1, xd0_0, xd1_0);
            const uint32_t ha_hi0 = ((q == 0) ? qha0 : (qha0 >> 2)) & 0x30303030u;
            const uint32_t hb_hi0 = ((q == 0) ? qhb0 : (qhb0 >> 2)) & 0x30303030u;
            const uint32_t ha_hi1 = ((q == 0) ? qha1 : (qha1 >> 2)) & 0x30303030u;
            const uint32_t hb_hi1 = ((q == 0) ? qhb1 : (qhb1 >> 2)) & 0x30303030u;
            run_sub(sb1,
                    q6_sub32_u32(((qla0 >> 4) & 0x0F0F0F0Fu) | ha_hi0),
                    q6_sub32_u32(((qlb0 >> 4) & 0x0F0F0F0Fu) | hb_hi0),
                    q6_sub32_u32(((qla1 >> 4) & 0x0F0F0F0Fu) | ha_hi1),
                    q6_sub32_u32(((qlb1 >> 4) & 0x0F0F0F0Fu) | hb_hi1),
                    xb1_0, xb1_1, xd0_1, xd1_1);
        }
    }

    __syncthreads();
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    const int lr0 = wid_h * 16 + rg;
    const int lr1 = lr0 + 8;
    const std::size_t g_off = static_cast<std::size_t>(wid_g) * group_dim + d0;
    if (m0 < M) {
        const std::size_t row0 = static_cast<std::size_t>(m0) * k_groups * group_dim + g_off;
        const float sig0 = 1.0f / (1.0f + expf(-round_bf16(acc[0])));
        const float sig2 = 1.0f / (1.0f + expf(-round_bf16(acc[2])));
        sm.acc[wid_g][m0][lr0] = __bfloat162float(__ldg(xn + row0 + lr0)) * sig0;
        sm.acc[wid_g][m0][lr1] = __bfloat162float(__ldg(xn + row0 + lr1)) * sig2;
    }
    if (m1 < M) {
        const std::size_t row1 = static_cast<std::size_t>(m1) * k_groups * group_dim + g_off;
        const float sig1 = 1.0f / (1.0f + expf(-round_bf16(acc[1])));
        const float sig3 = 1.0f / (1.0f + expf(-round_bf16(acc[3])));
        sm.acc[wid_g][m1][lr0] = __bfloat162float(__ldg(xn + row1 + lr0)) * sig1;
        sm.acc[wid_g][m1][lr1] = __bfloat162float(__ldg(xn + row1 + lr1)) * sig3;
    }
    __syncthreads();

    if (warp < M) {
        const float mix =
            ((sm.acc[0][warp][lane] + sm.acc[1][warp][lane]) + sm.acc[2][warp][lane]) +
            sm.acc[3][warp][lane];
        const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
        const int d = d0 + lane;
        out_bf16[static_cast<std::size_t>(warp) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(warp) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
        if (q8_qs_out != nullptr) {
            const std::size_t blk =
                static_cast<std::size_t>(warp) * static_cast<std::size_t>(group_dim >> 5) + tile32;
            emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
        }
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, 6)
gemv_gated_mix_mma_q8_16col_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                   const float2* __restrict__ q8_ds,
                                   const __nv_bfloat16* __restrict__ xn,
                                   uint32_t* __restrict__ split_done,
                                   uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                   std::size_t tap_row_elems, std::size_t tap_col_offset,
                                   int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                   int group_dim) {
    constexpr int k_groups = 4;
    // Stride 68 (4 mod 32, 16B aligned) enables cp.async.16 writes and conflict-free MMA reads.
    __shared__ alignas(16) uint32_t sm_w[2][16][68];
    __shared__ alignas(16) uint16_t sm_d[2][16][8];
    __shared__ float sm_red[2][4][M][17];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int d0 = bx * 16;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u4 = reinterpret_cast<const uint4*>(w.scales);

    uint32_t xb0[2], xb1[2];
    float xd0[2], xd1[2];
#pragma unroll
    for (int ws = 0; ws < 2; ++ws) {
        const int sb = warp * 2 + ws;
        xb0[ws] = (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb) * 8 + t)) : 0u;
        xb1[ws] = (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb) * 8 + 4 + t)) : 0u;
        xd0[ws] = (2 * t < M) ? __ldg(q8_ds + (2 * t) * 8 + sb).x : 0.0f;
        xd1[ws] = (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * 8 + sb).x : 0.0f;
    }

    const int r_lo = tid >> 4;
    const int c16 = tid & 15;
    auto issue_stage = [&](int st, int g) {
        const std::size_t r0_g = static_cast<std::size_t>(g) * group_dim + d0;
        l2::cp_async16<Evict>(&sm_w[st][r_lo][c16 * 4], qs_u4 + (r0_g + r_lo) * 16u + c16, wpol);
        l2::cp_async16<Evict>(&sm_w[st][r_lo + 8][c16 * 4], qs_u4 + (r0_g + r_lo + 8) * 16u + c16,
                              wpol);
        if (tid < 16) {
            l2::cp_async16<Evict>(&sm_d[st][tid][0], ds_u4 + r0_g + tid, wpol);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);

    const int pm = tid >> 4;
    const int pr = tid & 15;
    const int d = d0 + pr;
    float mix = 0.0f;

#pragma unroll
    for (int g = 0; g < k_groups; ++g) {
        const int st = g & 1;
        if (g < k_groups - 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ws = 0; ws < 2; ++ws) {
            const int sb = warp * 2 + ws;
            const uint32_t a_op[4] = {sm_w[st][rg][sb * 8 + t], sm_w[st][rg + 8][sb * 8 + t],
                                      sm_w[st][rg][sb * 8 + 4 + t],
                                      sm_w[st][rg + 8][sb * 8 + 4 + t]};
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, xb0[ws], xb1[ws]);
            const float d_a = quant_f16_to_f32(sm_d[st][rg][sb]);
            const float d_b = quant_f16_to_f32(sm_d[st][rg + 8][sb]);
            acc[0] = fmaf(d_a * xd0[ws], static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(d_a * xd1[ws], static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(d_b * xd0[ws], static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(d_b * xd1[ws], static_cast<float>(d_int[3]), acc[3]);
        }
        const int m0 = 2 * t;
        const int m1 = 2 * t + 1;
        if (m0 < M) {
            sm_red[st][warp][m0][rg] = acc[0];
            sm_red[st][warp][m0][rg + 8] = acc[2];
        }
        if (m1 < M) {
            sm_red[st][warp][m1][rg] = acc[1];
            sm_red[st][warp][m1][rg + 8] = acc[3];
        }
        __syncthreads();
        if (g + 2 < k_groups) issue_stage(st, g + 2);
        if (pm < M) {
            const float gd = sm_red[st][0][pm][pr] + sm_red[st][1][pm][pr] + sm_red[st][2][pm][pr] +
                             sm_red[st][3][pm][pr];
            const float sig = 1.0f / (1.0f + expf(-round_bf16(gd)));
            const std::size_t xn_off =
                (static_cast<std::size_t>(pm) * k_groups + g) * group_dim + d;
            mix = fmaf(__bfloat162float(__ldg(xn + xn_off)), sig, mix);
        }
    }

    if (pm < M) {
        const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
        out_bf16[static_cast<std::size_t>(pm) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(pm) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
    }
    if (q8_qs_out != nullptr) {
        gated_mix_pair_emit_q8<M, 2, 4>(bx, tid, warp, lane, group_dim, out_bf16, split_done,
                                        q8_qs_out, q8_ds_out, sm_is_last);
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_gated_mix_q8_dp4a_16col_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                    const float2* __restrict__ q8_ds,
                                    const __nv_bfloat16* __restrict__ xn,
                                    uint32_t* __restrict__ split_done,
                                    uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                    std::size_t tap_row_elems, std::size_t tap_col_offset,
                                    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                    int group_dim) {
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int sub = lane & 15;
    const int sb = sub >> 1;
    const int half = sub & 1;
    const int bx = static_cast<int>(blockIdx.x);
    const int d = bx * 16 + warp * 2 + hw;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u32 = reinterpret_cast<const uint32_t*>(w.scales);

    uint4 xq[M];
    float xd[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * 8u + static_cast<std::size_t>(sb);
        xq[m] = __ldg(reinterpret_cast<const uint4*>(q8_qs + b * 8u) + half);
        xd[m] = __ldg(q8_ds + b).x;
    }

    uint4 qw[4];
    uint32_t dp_raw[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::size_t row = static_cast<std::size_t>(g) * group_dim + d;
        qw[g] = l2::ld_stream<Evict>(qs_u4 + row * 16u + sub, wpol);
        dp_raw[g] = (sub < 4) ? detail::ld_u32_stream<Evict>(ds_u32 + row * 4u + sub, wpol) : 0u;
    }
    float mix[M];
#pragma unroll
    for (int m = 0; m < M; ++m) mix[m] = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t d_w = __shfl_sync(0xFFFFFFFFu, dp_raw[g], (hw << 4) | (sb >> 1));
        const float dw =
            quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (d_w >> 16) : (d_w & 0xFFFFu)));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            int32_t dp = __dp4a(static_cast<int32_t>(qw[g].x), static_cast<int32_t>(xq[m].x), 0);
            dp = __dp4a(static_cast<int32_t>(qw[g].y), static_cast<int32_t>(xq[m].y), dp);
            dp = __dp4a(static_cast<int32_t>(qw[g].z), static_cast<int32_t>(xq[m].z), dp);
            dp = __dp4a(static_cast<int32_t>(qw[g].w), static_cast<int32_t>(xq[m].w), dp);
            float v = (dw * xd[m]) * static_cast<float>(dp);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (sub == 0) {
                const float sig = 1.0f / (1.0f + expf(-round_bf16(v)));
                const std::size_t xn_off = (static_cast<std::size_t>(m) * 4u + g) * group_dim + d;
                mix[m] = fmaf(__bfloat162float(__ldg(xn + xn_off)), sig, mix[m]);
            }
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint16_t bf_bits = f32_to_bf16_bits(mix[m] * 0.25f);
            out_bf16[static_cast<std::size_t>(m) * group_dim + d] = bf_bits;
            if (tap_out != nullptr) {
                tap_out[static_cast<std::size_t>(m) * tap_row_elems + tap_col_offset + d] = bf_bits;
            }
        }
    }
    if (q8_qs_out != nullptr) {
        gated_mix_pair_emit_q8<M, 2, 8>(bx, tid, warp, lane, group_dim, out_bf16, split_done,
                                        q8_qs_out, q8_ds_out, sm_is_last);
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_gated_mix_q6k_dp4a_8col_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                    const float2* __restrict__ q8_ds,
                                    const __nv_bfloat16* __restrict__ xn,
                                    uint32_t* __restrict__ split_done,
                                    uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                    std::size_t tap_row_elems, std::size_t tap_col_offset,
                                    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                    int group_dim) {
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int d = bx * 8 + warp;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);

    const int half128 = lane >> 4;
    const int odd_quad = (lane >> 3) & 1;
    const int g_idx = lane & 7;
    const int is = g_idx >> 2;
    const int sc_lo_idx = half128 * 8 + is + 2 * odd_quad;
    const int shift = 8 * (sc_lo_idx & 3);
    const int sb_lo = half128 * 4 + odd_quad;
    const int sb_hi = half128 * 4 + odd_quad + 2;

    int32_t xq_lo[M], xq_hi[M];
    float xd_lo[M], xd_hi[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b_lo = static_cast<std::size_t>(m) * 8u + sb_lo;
        const std::size_t b_hi = static_cast<std::size_t>(m) * 8u + sb_hi;
        xq_lo[m] = __ldg(q8_qs + b_lo * 8u + g_idx);
        xq_hi[m] = __ldg(q8_qs + b_hi * 8u + g_idx);
        xd_lo[m] = __ldg(q8_ds + b_lo).x;
        xd_hi[m] = __ldg(q8_ds + b_hi).x;
    }

    uint32_t u0[4], u1[4];
    bool odd[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::size_t row = static_cast<std::size_t>(g) * group_dim + d;
        load_q6k_raw_warp<Evict>(w_bytes, row, wpol, lane, u0[g], u1[g], odd[g]);
    }
    float mix[M];
#pragma unroll
    for (int m = 0; m < M; ++m) mix[m] = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t u0_next = __shfl_down_sync(0xFFFFFFFFu, u0[g], 1);
        const uint32_t u1_lane0 = __shfl_sync(0xFFFFFFFFu, u1[g], 0);
        const uint32_t u1_next = __shfl_down_sync(0xFFFFFFFFu, u1[g], 1);
        const uint32_t u1_lane20 = __shfl_sync(0xFFFFFFFFu, u1[g], 20);
        const uint32_t vl =
            odd[g] ? __byte_perm(u0[g], (lane == 31) ? u1_lane0 : u0_next, 0x5432u) : u0[g];
        const uint32_t u1a = odd[g] ? __byte_perm(u1[g], u1_next, 0x5432u) : u1[g];
        const float dw = quant_f16_to_f32(
            static_cast<uint16_t>(odd[g] ? (u1_lane20 >> 16) : (u1_lane20 & 0xFFFFu)));
        const uint32_t vh = __shfl_sync(0xFFFFFFFFu, u1a, half128 * 8 + g_idx);
        const uint32_t hi2_lo = (odd_quad == 0 ? (vh << 4) : (vh << 2)) & 0x30303030u;
        const uint32_t hi2_hi = (odd_quad == 0 ? vh : (vh >> 2)) & 0x30303030u;
        const int32_t q_lo = static_cast<int32_t>(q6_sub32_u32((vl & 0x0F0F0F0Fu) | hi2_lo));
        const int32_t q_hi =
            static_cast<int32_t>(q6_sub32_u32(((vl >> 4) & 0x0F0F0F0Fu) | hi2_hi));
        const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, u1a, 16 + (sc_lo_idx >> 2));
        const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, u1a, 17 + (sc_lo_idx >> 2));
        const float ds_lo =
            dw * static_cast<float>(static_cast<int8_t>((sc_lo_w >> shift) & 0xFFu));
        const float ds_hi =
            dw * static_cast<float>(static_cast<int8_t>((sc_hi_w >> shift) & 0xFFu));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int32_t dp_lo = __dp4a(q_lo, xq_lo[m], 0);
            const int32_t dp_hi = __dp4a(q_hi, xq_hi[m], 0);
            float v = fmaf(ds_hi * xd_hi[m], static_cast<float>(dp_hi),
                           (ds_lo * xd_lo[m]) * static_cast<float>(dp_lo));
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float sig = 1.0f / (1.0f + expf(-round_bf16(v)));
                const std::size_t xn_off = (static_cast<std::size_t>(m) * 4u + g) * group_dim + d;
                mix[m] = fmaf(__bfloat162float(__ldg(xn + xn_off)), sig, mix[m]);
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint16_t bf_bits = f32_to_bf16_bits(mix[m] * 0.25f);
            out_bf16[static_cast<std::size_t>(m) * group_dim + d] = bf_bits;
            if (tap_out != nullptr) {
                tap_out[static_cast<std::size_t>(m) * tap_row_elems + tap_col_offset + d] = bf_bits;
            }
        }
    }
    if (q8_qs_out != nullptr) {
        gated_mix_pair_emit_q8<M, 4, 8>(bx, tid, warp, lane, group_dim, out_bf16, split_done,
                                        q8_qs_out, q8_ds_out, sm_is_last);
    }
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_gated_mix_dp4a_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                           const float2* __restrict__ q8_ds, const __nv_bfloat16* __restrict__ xn,
                           float* __restrict__ split_partial, uint32_t* __restrict__ split_done,
                           uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                           std::size_t tap_row_elems, std::size_t tap_col_offset,
                           int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                           int groups, int group_dim) {
    __shared__ float sm_red[32][M];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int r0 = g * group_dim + bx * 32;
    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rl = warp + i * 8;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        dp4a_row_accum<Fmt, M, 1, Evict>(w, r0 + rl, 0, nchunks, q8_qs, q8_ds, nblocks, wpol, lane,
                                         acc);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[rl][m] = part;
        }
    }
    __syncthreads();

    const int pm = tid >> 5;
    const int pr = tid & 31;
    const float gate_dot = (pm < M) ? sm_red[pr][pm] : 0.0f;
    gated_mix_tile_epilogue<M>(bx, g, groups, group_dim, tid, gate_dot, xn, split_partial,
                               split_done, out_bf16, tap_out, tap_row_elems, tap_col_offset,
                               q8_qs_out, q8_ds_out, sm_is_last);
}

template <int M, l2::Evict Evict>
void launch_gated_mix_evict(const weights::Dense& w, const Q8ScratchDev& q8_in,
                            const Q8ScratchDev& q8_out, const __nv_bfloat16* xn,
                            uint16_t* out_bf16, const GatedMixSpec& spec, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(spec.group_dim >> 5), static_cast<unsigned>(spec.groups));
    const dim3 grid16(static_cast<unsigned>(spec.group_dim >> 4));
    const dim3 grid8(static_cast<unsigned>(spec.group_dim >> 3));
    auto* tap_u16 = static_cast<uint16_t*>(spec.tap_out);
    int32_t* q8_qs_out = spec.emit_q8 ? q8_out.qs : nullptr;
    float2* q8_ds_out = spec.emit_q8 ? q8_out.ds : nullptr;
    const bool q8_split_aligned =
        (w.format == weights::DenseFormat::q8_0) && (w.scales != nullptr) &&
        ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u);
    if (spec.groups == 4 && w.cols == 256) {
        if constexpr (M >= 2) {
            if (w.format == weights::DenseFormat::q6_k &&
                (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) {
                const dim3 grid32(static_cast<unsigned>(spec.group_dim >> 5));
                constexpr auto k_fn = gemv_gated_mix_mma_q6k_32col_kernel<M, Evict>;
                set_smem_carveout_once(k_fn, 100);
                launch_dense(k_fn, grid32, 256, 0, 1, false, false, stream, w, q8_in.qs, q8_in.ds,
                             xn, out_bf16, tap_u16, spec.tap_row_elems, spec.tap_col_offset,
                             q8_qs_out, q8_ds_out, spec.group_dim);
                return;
            }
            if (q8_split_aligned) {
                launch_dense(gemv_gated_mix_mma_q8_16col_kernel<M, Evict>, grid16, 128, 0, 1,
                             false, false, stream, w, q8_in.qs, q8_in.ds, xn, q8_in.split_done,
                             out_bf16, tap_u16, spec.tap_row_elems, spec.tap_col_offset, q8_qs_out,
                             q8_ds_out, spec.group_dim);
                return;
            }
        } else {
            if (w.format == weights::DenseFormat::q6_k) {
                launch_dense(gemv_gated_mix_q6k_dp4a_8col_kernel<M, Evict>, grid8, 256, 0, 1, false,
                             false, stream, w, q8_in.qs, q8_in.ds, xn, q8_in.split_done, out_bf16,
                             tap_u16, spec.tap_row_elems, spec.tap_col_offset, q8_qs_out, q8_ds_out,
                             spec.group_dim);
                return;
            }
            if (q8_split_aligned) {
                launch_dense(gemv_gated_mix_q8_dp4a_16col_kernel<M, Evict>, grid16, 256, 0, 1,
                             false, false, stream, w, q8_in.qs, q8_in.ds, xn, q8_in.split_done,
                             out_bf16, tap_u16, spec.tap_row_elems, spec.tap_col_offset, q8_qs_out,
                             q8_ds_out, spec.group_dim);
                return;
            }
        }
    }
    auto launch_dp4a = [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_gated_mix_dp4a_kernel<k_fmt, M, Evict>, grid, 256, 0, 1, false, false,
                     stream, w, q8_in.qs, q8_in.ds, xn, q8_in.split_partial, q8_in.split_done,
                     out_bf16, tap_u16, spec.tap_row_elems, spec.tap_col_offset, q8_qs_out,
                     q8_ds_out, spec.groups, spec.group_dim);
    };
    if (w.format == weights::DenseFormat::q6_k) {
        launch_dp4a(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q6_k>{});
    } else {
        launch_dp4a(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q8_0>{});
    }
}

template <int M>
void launch_gated_mix(const weights::Dense& w, const Q8ScratchDev& q8_in,
                      const Q8ScratchDev& q8_out, const __nv_bfloat16* xn, uint16_t* out_bf16,
                      const GatedMixSpec& spec, bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_gated_mix_evict<M, decltype(ev_c)::value>(w, q8_in, q8_out, xn, out_bf16, spec, stream);
    });
}

template <int M>
void launch_dp4a_gemv_prepared(const weights::Dense& w, const Q8ScratchDev& q8, const void* x_bf16,
                               uint16_t* out_bf16, int sms, bool use_pdl, bool use_l2,
                               cudaStream_t stream) {
    GemvEpi<M> epi{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, nullptr, out_bf16};
    if (w.row_map != nullptr) {
        launch_dp4a_gemv<M, GemvEpi<M>, true>(w, q8, sms, use_pdl, use_l2, stream, epi);
    } else {
        launch_dp4a_gemv<M, GemvEpi<M>, false>(w, q8, sms, use_pdl, use_l2, stream, epi);
    }
}

void run_gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out_f32,
              uint16_t* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && (out_f32 || out_bf16), "dense::gemv: null argument");
    validate_weight(w, k, true);
    SEPPIA_CHECK(w.format != weights::DenseFormat::exl3,
                 "dense::gemv: call exl3_gemv with caller-owned scratch");
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        SEPPIA_CHECK(w.row_map == nullptr && m >= 1 && m <= k_q8_max_m,
                     "dense::gemv: invalid s8tc_16x32 descriptor");
        prepare_q8_1(x_bf16, m, k, q8_1_needs_sum(w.format), stream, 0);
        const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), 0);
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        detail::s8tc_gemv_q8(w, m, q8.qs, q8.ds, out_bf16, out_f32, facts.sms, use_pdl, use_l2,
                             stream, q8.split_partial, q8.split_done);
        return;
    }
    auto make = [&](auto mc) {
        constexpr int k_m = std::decay_t<decltype(mc)>::value;
        return GemvEpi<k_m>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16};
    };
    if (k == 256) {
        dispatch_gemv<256, 256, 2, 2, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 512) {
        dispatch_gemv<512, 256, 2, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 2048) {
        dispatch_gemv<2048, 256, 4, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 2304) {
        dispatch_gemv<2304, 256, k_proj_splitk, k_mma_u_q_proj, GemvEpi, false>(w, m, facts, paths,
                                                                                stream, make);
    } else if (k == 3072) {
        dispatch_gemv<3072, 32, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 4096) {
        dispatch_gemv<4096, 256, 16, k_mma_u_q_proj, GemvEpi, false>(w, m, facts, paths, stream,
                                                                     make);
    } else if (k == 6144) {
        dispatch_gemv<6144, 0, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 6912) {
        dispatch_gemv<6912, 0, 12, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 8192) {
        dispatch_gemv<8192, 0, 8, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 9216) {
        dispatch_gemv<9216, 0, 16, k_mma_u_q, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else if (k == 10240) {
        dispatch_gemv<10240, 0, 8, 4, GemvEpi, false>(w, m, facts, paths, stream, make);
    } else {
        SEPPIA_CHECK(!is_native_format(w.format), "dense::gemv: unsupported native k");
        const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
        const bool use_l2 =
            (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
        dispatch_m(m, "dense::gemv: m must be in 1..8", [&](auto mc) {
            launch_gemv_tile<std::decay_t<decltype(mc)>::value>(w, x_bf16, out_f32, out_bf16,
                                                                facts.sms, use_pdl, use_l2, stream);
        });
    }
}

template <weights::DenseFormat Fmt, int M, int Block, l2::Evict Evict>
__global__ void __launch_bounds__(Block, (Block <= 256) ? 4 : 2)
gemv_silu_native_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                        const int32_t* __restrict__ row_map, int cols,
                        const __nv_bfloat16* __restrict__ x, uint16_t* __restrict__ silu_bf16_out,
                        float* __restrict__ tail_out, int silu_rows, int tail_rows, float pre_scale,
                        float tail_scale, uint32_t zero_opaque) {
    constexpr int k_warps = Block >> 5;
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    __shared__ float sm_red[k_warps][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const int phys_row = (row_map != nullptr) ? __ldg(row_map + row) : row;
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * k_elem_bytes;
    const uint8_t* wr = w + static_cast<std::size_t>(phys_row) * row_bytes;
    const int total_u4 = cols / k_epc;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (total_u4 == Block) {
        const uint4 w0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u4_m<Fmt, M>(w0, x, cols, tid * k_epc, acc);
    } else if (total_u4 == 2 * Block) {
        const uint4 w0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        const uint4 w1 =
            l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + Block) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u4_m<Fmt, M>(w0, x, cols, tid * k_epc, acc);
        accum_native_u4_m<Fmt, M>(w1, x, cols, (tid + Block) * k_epc, acc);
    } else {
        uint4 r0 = (tid < total_u4)
                       ? l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol)
                       : make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = (tid + Block < total_u4)
                       ? l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + Block) * 16,
                                                   wpol)
                       : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_fenced(zero_opaque);
#pragma unroll 1
        for (int off = tid; off < total_u4; off += 2 * Block) {
            const uint4 w0 = r0;
            if (off + 2 * Block < total_u4) {
                r0 = l2::ld_stream_256b<Evict>(
                    wr + static_cast<std::size_t>(off + 2 * Block) * 16, wpol);
            }
            accum_native_u4_m<Fmt, M>(w0, x, cols, off * k_epc, acc);
            if (off + Block < total_u4) {
                const uint4 w1 = r1;
                if (off + 3 * Block < total_u4) {
                    r1 = l2::ld_stream_256b<Evict>(
                        wr + static_cast<std::size_t>(off + 3 * Block) * 16, wpol);
                }
                accum_native_u4_m<Fmt, M>(w1, x, cols, (off + Block) * k_epc, acc);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[warp][m] = part;
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < M) {
        float sum = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < k_warps; ++w_i) sum += sm_red[w_i][tid];
        const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(phys_row));
        const float scaled = round_bf16(sum * scale) * pre_scale;
        if (row < silu_rows) {
            silu_bf16_out[static_cast<std::size_t>(tid) * silu_rows + row] =
                f32_to_bf16_bits(silu_f32(scaled));
        } else if (tail_out != nullptr && (row - silu_rows) < tail_rows) {
            tail_out[static_cast<std::size_t>(tid) * tail_rows + (row - silu_rows)] =
                tail_scale / (1.0f + expf(-scaled));
        }
    }
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_gated_mix_native_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                             const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ xn, uint16_t* __restrict__ out_bf16,
                             uint16_t* __restrict__ tap_out, std::size_t tap_row_elems,
                             std::size_t tap_col_offset, int group_dim, uint32_t zero_opaque) {
    constexpr int k_groups = 4;
    constexpr int k_cols = 256;
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(k_cols) * ((Fmt != weights::DenseFormat::bf16) ? 1 : 2);
    __shared__ float sm_gate[k_groups][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid >> 5;
    const int lane = tid & 31;
    const int d = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<Evict>();
    const std::size_t wrow = static_cast<std::size_t>(c) * group_dim + d;
    const uint8_t* wr = w + wrow * k_row_bytes;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if constexpr (Fmt == weights::DenseFormat::bf16) {
        const uint4 wv = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(lane) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u4_m<Fmt, M>(wv, x, k_cols, lane * 8, acc);
    } else {
        const uint2 wv = l2::ld_stream_u2_256b<Evict>(wr + static_cast<std::size_t>(lane) * 8, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u2_m<Fmt, M>(wv, x, k_cols, lane * 8, acc);
    }

    const float sc = native_row_scale<Fmt>(scales, wrow);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) sm_gate[c][m] = sigmoid_f32(round_bf16(v));
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < M) {
        float mix = 0.0f;
#pragma unroll
        for (int g = 0; g < k_groups; ++g) {
            const std::size_t xn_off =
                (static_cast<std::size_t>(tid) * k_groups + g) * group_dim + d;
            mix = fmaf(__bfloat162float(pdl_ldg_dep_bf16(xn + xn_off)), sm_gate[g][tid], mix);
        }
        const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
        out_bf16[static_cast<std::size_t>(tid) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(tid) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
    }
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_swiglu_native_kernel(const uint8_t* __restrict__ wg, const float* __restrict__ sg,
                          const uint8_t* __restrict__ wu, const float* __restrict__ su, int rows,
                          int cols, const __nv_bfloat16* __restrict__ x,
                          uint16_t* __restrict__ out_bf16, uint32_t zero_opaque) {
    constexpr int k_block = 256;
    constexpr int k_warps = k_block >> 5;
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    __shared__ float sm_red[k_warps][2][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * k_elem_bytes;
    const uint8_t* wgr = wg + static_cast<std::size_t>(row) * row_bytes;
    const uint8_t* wur = wu + static_cast<std::size_t>(row) * row_bytes;
    const uint64_t wpol = l2::policy<Evict>();

    float ag[M];
    float au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        ag[m] = 0.0f;
        au[m] = 0.0f;
    }

    auto accum_u4_pair = [&]() {
        const int total_u4 = cols / k_epc;
        if (total_u4 == k_block) {
            const uint4 wgv =
                l2::ld_stream_256b<Evict>(wgr + static_cast<std::size_t>(tid) * 16, wpol);
            const uint4 wuv =
                l2::ld_stream_256b<Evict>(wur + static_cast<std::size_t>(tid) * 16, wpol);
            pdl_wait_fenced(zero_opaque);
            accum_native_u4_m<Fmt, M>(wgv, x, cols, tid * k_epc, ag);
            accum_native_u4_m<Fmt, M>(wuv, x, cols, tid * k_epc, au);
            return;
        }
        uint4 cg = (tid < total_u4)
                       ? l2::ld_stream_256b<Evict>(wgr + static_cast<std::size_t>(tid) * 16, wpol)
                       : make_uint4(0u, 0u, 0u, 0u);
        uint4 cu = (tid < total_u4)
                       ? l2::ld_stream_256b<Evict>(wur + static_cast<std::size_t>(tid) * 16, wpol)
                       : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_fenced(zero_opaque);
#pragma unroll 1
        for (int off = tid; off < total_u4; off += k_block) {
            const uint4 wgv = cg;
            const uint4 wuv = cu;
            if (off + k_block < total_u4) {
                cg = l2::ld_stream_256b<Evict>(wgr + static_cast<std::size_t>(off + k_block) * 16,
                                               wpol);
                cu = l2::ld_stream_256b<Evict>(wur + static_cast<std::size_t>(off + k_block) * 16,
                                               wpol);
            }
            accum_native_u4_m<Fmt, M>(wgv, x, cols, off * k_epc, ag);
            accum_native_u4_m<Fmt, M>(wuv, x, cols, off * k_epc, au);
        }
    };

    if constexpr (Fmt != weights::DenseFormat::bf16) {
        if (cols == 2048) {
            const uint2 wgv =
                l2::ld_stream_u2_256b<Evict>(wgr + static_cast<std::size_t>(tid) * 8, wpol);
            const uint2 wuv =
                l2::ld_stream_u2_256b<Evict>(wur + static_cast<std::size_t>(tid) * 8, wpol);
            pdl_wait_fenced(zero_opaque);
            accum_native_u2_m<Fmt, M>(wgv, x, cols, tid * 8, ag);
            accum_native_u2_m<Fmt, M>(wuv, x, cols, tid * 8, au);
        } else {
            accum_u4_pair();
        }
    } else {
        accum_u4_pair();
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float pg = warp_reduce_sum(ag[m]);
        const float pu = warp_reduce_sum(au[m]);
        if (lane == 0) {
            sm_red[warp][0][m] = pg;
            sm_red[warp][1][m] = pu;
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < M) {
        float sg_tot = 0.0f;
        float su_tot = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < k_warps; ++w_i) {
            sg_tot += sm_red[w_i][0][tid];
            su_tot += sm_red[w_i][1][tid];
        }
        const float sc_g = native_row_scale<Fmt>(sg, static_cast<std::size_t>(row));
        const float sc_u = native_row_scale<Fmt>(su, static_cast<std::size_t>(row));
        const float gv = round_bf16(sg_tot * sc_g);
        const float uv = round_bf16(su_tot * sc_u);
        out_bf16[static_cast<std::size_t>(tid) * rows + row] = f32_to_bf16_bits(silu_f32(gv) * uv);
    }
}

enum class NativeMmaOp { silu, swiglu };

__device__ __forceinline__ uint32_t splitk_arrive_last_u32(uint32_t* split_done, int tile_idx,
                                                           int arrivals) {
    const uint32_t ticket = atom_add_acq_rel_gpu(split_done + tile_idx, 1u);
    const uint32_t is_last = (ticket == static_cast<uint32_t>(arrivals - 1)) ? 1u : 0u;
    if (is_last != 0u) __stcg(split_done + tile_idx, 0u);
    return is_last;
}

__device__ __forceinline__ float sum_tile_partials_cg(const float* base, int count) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    int k = 0;
    for (; k + 3 < count; k += 4) {
        s0 += __ldcg(base + static_cast<std::size_t>(k + 0) * 128u);
        s1 += __ldcg(base + static_cast<std::size_t>(k + 1) * 128u);
        s2 += __ldcg(base + static_cast<std::size_t>(k + 2) * 128u);
        s3 += __ldcg(base + static_cast<std::size_t>(k + 3) * 128u);
    }
    for (; k < count; ++k) s0 += __ldcg(base + static_cast<std::size_t>(k) * 128u);
    return (s0 + s1) + (s2 + s3);
}

template <weights::DenseFormat Fmt, l2::Evict Evict, NativeMmaOp Op>
__global__ void __launch_bounds__(128, 4)
gemv_native_mma_fused_kernel(const uint8_t* __restrict__ w0, const float* __restrict__ s0,
                             const uint8_t* __restrict__ w1, const float* __restrict__ s1,
                             const int32_t* __restrict__ row_map, int rows, int cols,
                             const __nv_bfloat16* __restrict__ x, int active_m,
                             float* __restrict__ split_partial, uint32_t* __restrict__ split_done,
                             uint16_t* __restrict__ out_bf16, float* __restrict__ tail_out,
                             int silu_rows, int tail_rows, float pre_scale, float tail_scale,
                             uint32_t zero_opaque) {
    constexpr int k_warps = 4;
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_unit = k_warps * k_span;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_unit_bytes = static_cast<std::size_t>(k_unit) * k_elem_bytes;
    // Stride 17 avoids 2-way SMEM bank conflicts between MMA store and 16-row coalesced read.
    __shared__ float cs[k_warps][8][17];
    __shared__ uint32_t s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int r0 = bx * 16;
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int mat = (Op == NativeMmaOp::swiglu) ? static_cast<int>(blockIdx.z) : 0;
    const uint8_t* w = (Op == NativeMmaOp::swiglu && mat != 0) ? w1 : w0;

    const int total_units = cols / k_unit;
    const int u_beg = (total_units * sk) / split_k;
    const int u_end = (total_units * (sk + 1)) / split_k;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool la = (ra < rows);
    const bool lb = (rb < rows);
    const int wra = la ? ((Op == NativeMmaOp::silu && row_map != nullptr) ? __ldg(row_map + ra) : ra) : 0;
    const int wrb = lb ? ((Op == NativeMmaOp::silu && row_map != nullptr) ? __ldg(row_map + rb) : rb) : 0;

    const std::size_t row_bytes = static_cast<std::size_t>(cols) * k_elem_bytes;
    const std::size_t warp_c0 = static_cast<std::size_t>(warp * k_span + t * k_cpl);
    const uint8_t* wa_base = w + static_cast<std::size_t>(wra) * row_bytes + warp_c0 * k_elem_bytes;
    const uint8_t* wb_base = w + static_cast<std::size_t>(wrb) * row_bytes + warp_c0 * k_elem_bytes;
    const bool lx = (g < active_m);
    const __nv_bfloat16* xp_base = x + static_cast<std::size_t>(lx ? g : 0) * cols + warp_c0;
    const uint64_t wpol = l2::policy<Evict>();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool waited = false;
    int u = u_beg;
#pragma unroll 1
    for (; u + 1 < u_end; u += 2) {
        const std::size_t off0 = static_cast<std::size_t>(u) * k_unit_bytes;
        const std::size_t off1 = off0 + k_unit_bytes;
        const uint4 a0 = ld_stream_256b_pred<Evict>(wa_base + off0, la, wpol);
        const uint4 b0 = ld_stream_256b_pred<Evict>(wb_base + off0, lb, wpol);
        const uint4 a1 = ld_stream_256b_pred<Evict>(wa_base + off1, la, wpol);
        const uint4 b1 = ld_stream_256b_pred<Evict>(wb_base + off1, lb, wpol);
        if (!waited) {
            pdl_fence_and_launch(zero_opaque);
            waited = true;
        }
        const std::size_t xoff0 = static_cast<std::size_t>(u) * k_unit;
        mma_load_x_step<Fmt>(c, a0, b0, xp_base + xoff0, lx);
        mma_load_x_step<Fmt>(c, a1, b1, xp_base + xoff0 + k_unit, lx);
    }
    if (u < u_end) {
        const std::size_t off0 = static_cast<std::size_t>(u) * k_unit_bytes;
        const uint4 a0 = ld_stream_256b_pred<Evict>(wa_base + off0, la, wpol);
        const uint4 b0 = ld_stream_256b_pred<Evict>(wb_base + off0, lb, wpol);
        if (!waited) {
            pdl_fence_and_launch(zero_opaque);
            waited = true;
        }
        const std::size_t xoff0 = static_cast<std::size_t>(u) * k_unit;
        mma_load_x_step<Fmt>(c, a0, b0, xp_base + xoff0, lx);
    }
    if (!waited) pdl_fence_and_launch(zero_opaque);

    mma_store_tile_smem(cs[warp], c, g, t);
    __syncthreads();

    const int pm = tid >> 4;
    const int pr = tid & 15;
    const int row = r0 + pr;
    const bool valid_out = (pm < active_m && row < rows);
    const float local_sum =
        valid_out ? (cs[0][pm][pr] + cs[1][pm][pr] + cs[2][pm][pr] + cs[3][pm][pr]) : 0.0f;

    constexpr int k_mats = (Op == NativeMmaOp::swiglu) ? 2 : 1;
    const int arrivals = split_k * k_mats;
    float tot0 = local_sum;
    float tot1 = 0.0f;
    if (arrivals > 1) {
        const std::size_t tile_base = static_cast<std::size_t>(bx) * arrivals * 128u;
        if (valid_out) {
            __stcg(split_partial + tile_base +
                       (static_cast<std::size_t>(mat) * split_k + sk) * 128u + tid,
                   local_sum);
        }
        __syncthreads();
        if (tid == 0) s_last = splitk_arrive_last_u32(split_done, bx, arrivals);
        __syncthreads();
        if (s_last == 0u) return;
        if (valid_out) {
            const float* pbase = split_partial + tile_base + tid;
            tot0 = sum_tile_partials_cg(pbase, split_k);
            if constexpr (Op == NativeMmaOp::swiglu) {
                tot1 = sum_tile_partials_cg(pbase + static_cast<std::size_t>(split_k) * 128u,
                                            split_k);
            }
        }
    }
    if (!valid_out) return;

    if constexpr (Op == NativeMmaOp::silu) {
        (void)s1;
        (void)tot1;
        const int phys_row = (row_map != nullptr) ? __ldg(row_map + row) : row;
        const float scale = native_row_scale<Fmt>(s0, static_cast<std::size_t>(phys_row));
        const float scaled = round_bf16(tot0 * scale) * pre_scale;
        if (row < silu_rows) {
            out_bf16[static_cast<std::size_t>(pm) * silu_rows + row] =
                f32_to_bf16_bits(silu_f32(scaled));
        } else if (tail_out != nullptr && (row - silu_rows) < tail_rows) {
            tail_out[static_cast<std::size_t>(pm) * tail_rows + (row - silu_rows)] =
                tail_scale / (1.0f + expf(-scaled));
        }
    } else {
        (void)tail_out;
        (void)silu_rows;
        (void)tail_rows;
        (void)pre_scale;
        (void)tail_scale;
        const float sc_g = native_row_scale<Fmt>(s0, static_cast<std::size_t>(row));
        const float sc_u = native_row_scale<Fmt>(s1, static_cast<std::size_t>(row));
        const float gv = round_bf16(tot0 * sc_g);
        const float uv = round_bf16(tot1 * sc_u);
        out_bf16[static_cast<std::size_t>(pm) * rows + row] = f32_to_bf16_bits(silu_f32(gv) * uv);
    }
}

template <weights::DenseFormat Fmt, l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
gemv_gated_mix_native_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                                 const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ xn,
                                 uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                 std::size_t tap_row_elems, std::size_t tap_col_offset,
                                 int group_dim, int active_m, uint32_t zero_opaque) {
    constexpr int k_groups = 4;
    constexpr int k_cols = 256;
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_nj = k_cols / k_span;
    constexpr int k_u = 4;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(k_cols) * k_elem_bytes;
    // Stride 17 avoids 2-way SMEM bank conflicts between MMA store and 16-row coalesced read.
    __shared__ float sm[k_groups][8][17];

    const int tid = static_cast<int>(threadIdx.x);
    const int c_grp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int d0 = static_cast<int>(blockIdx.x) * 16;
    const int da = d0 + g;
    const int db = d0 + g + 8;
    const bool la = (da < group_dim);
    const bool lb = (db < group_dim);
    const std::size_t wra = static_cast<std::size_t>(c_grp) * group_dim + (la ? da : 0);
    const std::size_t wrb = static_cast<std::size_t>(c_grp) * group_dim + (lb ? db : 0);
    const std::size_t c0 = static_cast<std::size_t>(t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const uint8_t* wa = w + wra * k_row_bytes + c0_bytes;
    const uint8_t* wb = w + wrb * k_row_bytes + c0_bytes;
    const bool lx = (g < active_m);
    const __nv_bfloat16* xp = x + static_cast<std::size_t>(lx ? g : 0) * k_cols + c0;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool waited = false;
    if (d0 + 16 <= group_dim) {
        mma_k_loop<Fmt, k_nj, k_u, Evict, false, true>(acc, wa, wb, xp, true, true, lx, wpol,
                                                       zero_opaque, waited);
    } else {
        mma_k_loop<Fmt, k_nj, k_u, Evict, true, true>(acc, wa, wb, xp, la, lb, lx, wpol,
                                                      zero_opaque, waited);
    }

    mma_store_tile_smem(sm[c_grp], acc, g, t);
    __syncthreads();

    const int pm = tid >> 4;
    const int pr = tid & 15;
    const int d = d0 + pr;
    if (pm < active_m && d < group_dim) {
        float mix = 0.0f;
#pragma unroll
        for (int grp = 0; grp < k_groups; ++grp) {
            const float sc =
                native_row_scale<Fmt>(scales, static_cast<std::size_t>(grp) * group_dim + d);
            const float gate = sigmoid_f32(round_bf16(sm[grp][pm][pr] * sc));
            const std::size_t xn_off = (static_cast<std::size_t>(pm) * k_groups + grp) * group_dim + d;
            mix = fmaf(__bfloat162float(pdl_ldg_dep_bf16(xn + xn_off)), gate, mix);
        }
        const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
        out_bf16[static_cast<std::size_t>(pm) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(pm) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
    }
}

bool native_fused_weight_ok(const weights::Dense& w, bool allow_row_map) noexcept {
    return is_native_format(w.format) && w.layout == weights::DenseLayout::row_major &&
           w.data != nullptr && (allow_row_map || w.row_map == nullptr) &&
           (w.format == weights::DenseFormat::bf16 || w.scales != nullptr) && w.rows > 0 &&
           w.cols > 0 && (w.cols & 255) == 0;
}

int pick_native_mma_split_k(int rows, int cols, int num_mats, weights::DenseFormat fmt,
                            int sms) noexcept {
    const int k_unit = (fmt != weights::DenseFormat::bf16) ? 256 : 128;
    const int total_units = cols / k_unit;
    const int row_tiles = (rows + 15) / 16;
    if (total_units <= 0 || row_tiles <= 0) return 0;
    if (row_tiles > k_q8_done_max_tiles) return (num_mats == 1) ? 1 : 0;
    const std::size_t per_sk = static_cast<std::size_t>(row_tiles) * num_mats * 128u;
    if (per_sk > k_q8_partial_floats) return (num_mats == 1) ? 1 : 0;
    const int cap_sk = static_cast<int>(std::min<std::size_t>(16, k_q8_partial_floats / per_sk));
    const int max_sk = std::min(total_units, cap_sk);
    const int base_ctas = row_tiles * num_mats;
    const int target = (sms > 0) ? sms : 128;
    int split_k = 1;
    while (split_k * 2 <= max_sk && base_ctas * split_k < target) split_k *= 2;
    return split_k;
}

template <weights::DenseFormat Fmt, class Fn>
void dispatch_native_evict(bool use_l2, Fn&& fn) {
    if (use_l2) {
        fn(std::integral_constant<weights::DenseFormat, Fmt>{},
           std::integral_constant<l2::Evict, l2::Evict::first>{});
    } else {
        fn(std::integral_constant<weights::DenseFormat, Fmt>{},
           std::integral_constant<l2::Evict, l2::Evict::none>{});
    }
}

template <class Fn>
void dispatch_native_mma(weights::DenseFormat fmt, bool use_l2, Fn&& fn) {
    if (fmt == weights::DenseFormat::fp8) {
        dispatch_native_evict<weights::DenseFormat::fp8>(use_l2, std::forward<Fn>(fn));
    } else if (fmt == weights::DenseFormat::int8) {
        dispatch_native_evict<weights::DenseFormat::int8>(use_l2, std::forward<Fn>(fn));
    } else {
        dispatch_native_evict<weights::DenseFormat::bf16>(use_l2, std::forward<Fn>(fn));
    }
}

template <class Fn>
struct DispatchNativeM12 {
    int m;
    Fn& fn;
    template <class Fc, class Ec>
    void operator()(Fc fc, Ec ec) const {
        if (m == 1) fn(fc, std::integral_constant<int, 1>{}, ec);
        else fn(fc, std::integral_constant<int, 2>{}, ec);
    }
};

template <class Fn>
void dispatch_native_m12(weights::DenseFormat fmt, int m, bool use_l2, Fn&& fn) {
    dispatch_native_mma(fmt, use_l2, DispatchNativeM12<Fn>{m, fn});
}

template <weights::DenseFormat Fmt, int M, int Block, l2::Evict Evict>
void launch_silu_native_block(const weights::Dense& w, const __nv_bfloat16* x,
                              uint16_t* silu_bf16_out, float* tail_out, const SiluQ8Spec& spec,
                              bool use_pdl, Stream stream) {
    launch_dense(gemv_silu_native_kernel<Fmt, M, Block, Evict>,
                 dim3(static_cast<unsigned>(w.rows)), Block, 0, 1, false, use_pdl, stream,
                 static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales),
                 w.row_map, w.cols, x, silu_bf16_out, tail_out, spec.silu_rows, spec.tail_rows,
                 spec.pre_scale, spec.tail_scale, 0u);
}

}  // namespace

void gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out,
          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    run_gemv(x_bf16, m, k, w, out, nullptr, facts, paths, stream);
}

void gemv_bf16(const void* x_bf16, int m, int k, const weights::Dense& w, void* out_bf16,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    run_gemv(x_bf16, m, k, w, nullptr, static_cast<uint16_t*>(out_bf16), facts, paths, stream);
}

Q8Scratch q8_1_scratch(int slot) {
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), slot);
    return Q8Scratch{q8.qs, reinterpret_cast<float*>(q8.ds)};
}

void q8_1_prewarm_scratch(Stream stream) {
    (void)q8_scratch_for_current_device(stream);
}

bool can_prepare_q8_1(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= k_q8_max_m && dp4a_eligible(w);
}

void prepare_q8_1(const void* x_bf16, int m, int cols, bool needs_sum, Stream stream, int slot) {
    SEPPIA_CHECK(x_bf16 != nullptr, "dense::prepare_q8_1: null input");
    SEPPIA_CHECK(m >= 1 && m <= k_q8_max_m, "dense::prepare_q8_1: m must be in 1..8");
    SEPPIA_CHECK(cols > 0 && (cols & 255) == 0 && (cols >> 5) <= k_q8_max_blocks,
                 "dense::prepare_q8_1: invalid cols");
    const int nblocks = cols >> 5;
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), slot);
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    dispatch_m(m, "dense::prepare_q8_1: m must be in 1..8", [&](auto mc) {
        constexpr int k_m = std::decay_t<decltype(mc)>::value;
        if (needs_sum) {
            quantize_x_q8_1_flat_kernel<k_m, true>
                <<<qgrid, 128, 0, stream>>>(xp, cols, nblocks, q8.qs, q8.ds);
        } else {
            quantize_x_q8_1_flat_kernel<k_m, false>
                <<<qgrid, 128, 0, stream>>>(xp, cols, nblocks, q8.qs, q8.ds);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void gemv_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w,
                        void* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths,
                        Stream stream, int q8_slot) {
    if (!can_prepare_q8_1(w, m) || w.cols != cols) {
        gemv_bf16(x_bf16, m, cols, w, out_bf16, facts, paths, stream);
        return;
    }
    SEPPIA_CHECK(out_bf16 != nullptr, "dense::gemv_bf16_prepared: null output");
    validate_weight(w, cols, true);
    const Q8ScratchDev q8 = slot_of(q8_scratch_for_current_device(), q8_slot);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        detail::s8tc_gemv_q8(w, m, q8.qs, q8.ds, out_bf16, nullptr, facts.sms, use_pdl, use_l2,
                             stream, q8.split_partial, q8.split_done);
        return;
    }
    dispatch_m(m, "dense::gemv_bf16_prepared: m must be in 1..8", [&](auto mc) {
        launch_dp4a_gemv_prepared<std::decay_t<decltype(mc)>::value>(
            w, q8, x_bf16, static_cast<uint16_t*>(out_bf16), facts.sms, use_pdl, use_l2, stream);
    });
}

bool can_gemv_silu_q8(const weights::Dense& w, int m, int silu_rows, int tail_rows) noexcept {
    if (is_native_format(w.format)) {
        return m >= 1 && m <= k_max_decode_m && native_fused_weight_ok(w, true) && silu_rows > 0 &&
               tail_rows >= 0 && (silu_rows + tail_rows) == w.rows;
    }
    if (!can_prepare_q8_1(w, m)) return false;
    if (silu_rows <= 0 || (silu_rows & 31) != 0 || (silu_rows >> 5) > k_q8_max_blocks) {
        return false;
    }
    if (tail_rows < 0 || tail_rows > 32 || (silu_rows + tail_rows) != w.rows) return false;
    return ((w.rows + 31) >> 5) <= k_q8_splitk_max_tiles;
}

void gemv_silu_q8(const void* x_bf16, int m, int cols, const weights::Dense& w,
                  const SiluQ8Spec& spec, bool x_q8_ready, void* silu_bf16_out, float* tail_out,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(w.cols == cols && can_gemv_silu_q8(w, m, spec.silu_rows, spec.tail_rows),
                 "dense::gemv_silu_q8: invalid spec or weight");
    validate_weight(w, cols, true);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    auto* out_u16 = static_cast<uint16_t*>(silu_bf16_out);
    if (is_native_format(w.format)) {
        SEPPIA_CHECK(x_bf16 != nullptr && out_u16 != nullptr,
                     "dense::gemv_silu_q8: native format requires x_bf16 and silu_bf16_out");
        const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
        if (m <= 2) {
            dispatch_native_m12(w.format, m, use_l2, [&](auto fc, auto mc, auto ec) {
                constexpr weights::DenseFormat k_f = decltype(fc)::value;
                constexpr int k_m = decltype(mc)::value;
                constexpr l2::Evict k_ev = decltype(ec)::value;
                if (w.cols >= 8192) {
                    launch_silu_native_block<k_f, k_m, 512, k_ev>(w, xp, out_u16, tail_out, spec,
                                                                  use_pdl, stream);
                } else {
                    launch_silu_native_block<k_f, k_m, 256, k_ev>(w, xp, out_u16, tail_out, spec,
                                                                  use_pdl, stream);
                }
            });
            return;
        }
        const int split_k = pick_native_mma_split_k(w.rows, w.cols, 1, w.format, facts.sms);
        SEPPIA_CHECK(split_k >= 1, "dense::gemv_silu_q8: native mma split_k scratch overflow");
        const Q8ScratchDev scratch =
            (split_k > 1) ? q8_scratch_for_current_device(stream) : Q8ScratchDev{};
        const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), static_cast<unsigned>(split_k),
                        1u);
        dispatch_native_mma(w.format, use_l2, [&](auto fc, auto ec) {
            launch_dense(gemv_native_mma_fused_kernel<decltype(fc)::value, decltype(ec)::value,
                                                      NativeMmaOp::silu>,
                         grid, 128, 0, 1, false, use_pdl, stream,
                         static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales),
                         static_cast<const uint8_t*>(nullptr), static_cast<const float*>(nullptr),
                         w.row_map, w.rows, w.cols, xp, m, scratch.split_partial,
                         scratch.split_done, out_u16, tail_out, spec.silu_rows, spec.tail_rows,
                         spec.pre_scale, spec.tail_scale, 0u);
        });
        return;
    }
    SEPPIA_CHECK(spec.q8_in_slot != spec.q8_out_slot, "dense::gemv_silu_q8: aliasing q8 slots");
    if (!x_q8_ready) {
        prepare_q8_1(x_bf16, m, cols, q8_1_needs_sum(w.format), stream, spec.q8_in_slot);
    }
    const Q8ScratchDev base_q8 = q8_scratch_for_current_device();
    const Q8ScratchDev q8_in = slot_of(base_q8, spec.q8_in_slot);
    const Q8ScratchDev q8_out = slot_of(base_q8, spec.q8_out_slot);
    if (w.layout == weights::DenseLayout::s8tc_16x32 && s8tc_supports_format(w.format) &&
        w.row_map == nullptr) {
        detail::s8tc_silu_q8_fused(w, m, q8_in.qs, q8_in.ds, q8_in.split_partial, q8_in.split_done,
                                   out_u16, tail_out, q8_out.qs, q8_out.ds, spec, facts.sms,
                                   use_pdl, use_l2, stream);
        return;
    }
    dispatch_m(m, "dense::gemv_silu_q8: m must be in 1..8", [&](auto mc) {
        launch_silu_q8<std::decay_t<decltype(mc)>::value>(w, q8_in, q8_out, out_u16, tail_out,
                                                         spec, use_l2, stream);
    });
}

bool can_gemv_gated_mix(const weights::Dense& w, int m, int groups, int group_dim) noexcept {
    if (is_native_format(w.format)) {
        return m >= 1 && m <= k_max_decode_m && native_fused_weight_ok(w, false) && w.cols == 256 &&
               groups == 4 && group_dim > 0 && groups * group_dim == w.rows;
    }
    if (!can_prepare_q8_1(w, m) || w.row_map != nullptr) return false;
    const bool s8tc_ok = w.layout == weights::DenseLayout::s8tc_16x32 && groups == 4 &&
                         s8tc_supports_format(w.format);
    if (!s8tc_ok && w.format != weights::DenseFormat::q6_k &&
        w.format != weights::DenseFormat::q8_0) {
        return false;
    }
    if (groups <= 0 || group_dim <= 0 || (group_dim & 31) != 0) return false;
    if (groups * group_dim != w.rows) return false;
    if ((group_dim >> 5) > k_q8_max_blocks || (group_dim >> 5) > k_q8_done_max_tiles) {
        return false;
    }
    return static_cast<std::size_t>(w.rows) * k_q8_max_m * sizeof(float2) <=
           k_q8_partial_floats * sizeof(float);
}

void gemv_gated_mix(const void* x_bf16, const void* xn_bf16, int m, int cols,
                    const weights::Dense& w, const GatedMixSpec& spec, bool x_q8_ready,
                    void* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths,
                    Stream stream) {
    SEPPIA_CHECK(xn_bf16 != nullptr && out_bf16 != nullptr, "dense::gemv_gated_mix: null pointer");
    SEPPIA_CHECK(w.cols == cols && can_gemv_gated_mix(w, m, spec.groups, spec.group_dim),
                 "dense::gemv_gated_mix: invalid weight or spec");
    validate_weight(w, cols, false);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    auto* out_u16 = static_cast<uint16_t*>(out_bf16);
    const auto* xn = static_cast<const __nv_bfloat16*>(xn_bf16);
    if (is_native_format(w.format)) {
        SEPPIA_CHECK(x_bf16 != nullptr && !spec.emit_q8,
                     "dense::gemv_gated_mix: native format requires x_bf16 and emit_q8=false");
        const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
        if (m <= 2) {
            dispatch_native_m12(w.format, m, use_l2, [&](auto fc, auto mc, auto ec) {
                launch_dense(gemv_gated_mix_native_kernel<decltype(fc)::value, decltype(mc)::value,
                                                          decltype(ec)::value>,
                             dim3(static_cast<unsigned>(spec.group_dim)), 128, 0, 1, false, use_pdl,
                             stream, static_cast<const uint8_t*>(w.data),
                             static_cast<const float*>(w.scales), xp, xn, out_u16,
                             static_cast<uint16_t*>(spec.tap_out), spec.tap_row_elems,
                             spec.tap_col_offset, spec.group_dim, 0u);
            });
            return;
        }
        const dim3 grid(static_cast<unsigned>((spec.group_dim + 15) / 16));
        dispatch_native_mma(w.format, use_l2, [&](auto fc, auto ec) {
            launch_dense(
                gemv_gated_mix_native_mma_kernel<decltype(fc)::value, decltype(ec)::value>, grid,
                128, 0, 1, false, use_pdl, stream, static_cast<const uint8_t*>(w.data),
                static_cast<const float*>(w.scales), xp, xn, out_u16,
                static_cast<uint16_t*>(spec.tap_out), spec.tap_row_elems, spec.tap_col_offset,
                spec.group_dim, m, 0u);
        });
        return;
    }
    SEPPIA_CHECK(!spec.emit_q8 || spec.q8_in_slot != spec.q8_out_slot,
                 "dense::gemv_gated_mix: aliasing q8 slots");
    if (!x_q8_ready) {
        prepare_q8_1(x_bf16, m, cols, q8_1_needs_sum(w.format), stream, spec.q8_in_slot);
    }
    const Q8ScratchDev base_q8 = q8_scratch_for_current_device();
    const Q8ScratchDev q8_in = slot_of(base_q8, spec.q8_in_slot);
    const Q8ScratchDev q8_out = slot_of(base_q8, spec.q8_out_slot);
    if (w.layout == weights::DenseLayout::s8tc_16x32 && spec.groups == 4) {
        detail::s8tc_gated_mix_q8(w, m, q8_in.qs, q8_in.ds, xn, q8_in.split_partial,
                                  q8_in.split_done, out_u16, q8_out.qs, q8_out.ds, spec, facts.sms,
                                  use_pdl, use_l2, stream);
        return;
    }
    dispatch_m(m, "dense::gemv_gated_mix: m must be in 1..8", [&](auto mc) {
        launch_gated_mix<std::decay_t<decltype(mc)>::value>(w, q8_in, q8_out, xn, out_u16, spec,
                                                            use_l2, stream);
    });
}

bool supports_gemv_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up,
                          int m) noexcept {
    if (is_native_format(w_gate.format)) {
        if (!(m >= 1 && m <= k_max_decode_m && native_fused_weight_ok(w_gate, false) &&
              native_fused_weight_ok(w_up, false) && w_gate.format == w_up.format &&
              w_gate.rows == w_up.rows && w_gate.cols == w_up.cols)) {
            return false;
        }
        const int row_tiles = (w_gate.rows + 15) / 16;
        return m <= 2 ||
               (row_tiles <= k_q8_done_max_tiles &&
                static_cast<std::size_t>(row_tiles) * 256u <= k_q8_partial_floats);
    }
    return m >= 1 && m <= k_q8_max_m && dp4a_eligible(w_gate) && dp4a_eligible(w_up) &&
           w_gate.format == w_up.format && w_gate.rows == w_up.rows && w_gate.cols == w_up.cols &&
           w_gate.row_map == nullptr && w_up.row_map == nullptr;
}

bool can_gemv_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up,
                        int m) noexcept {
    if (!supports_gemv_swiglu(w_gate, w_up, m)) return false;
    if (w_gate.layout == weights::DenseLayout::s8tc_16x32 &&
        w_up.layout == weights::DenseLayout::s8tc_16x32 &&
        s8tc_supports_format(w_gate.format)) {
        return (w_gate.rows & 31) == 0 && (w_gate.rows >> 5) <= k_q8_max_blocks &&
               (w_gate.rows >> 5) <= k_q8_done_max_tiles && (w_gate.cols & 255) == 0;
    }
    if (w_gate.format != weights::DenseFormat::q8_0) return false;
    if (w_gate.layout != weights::DenseLayout::row_major ||
        w_up.layout != weights::DenseLayout::row_major || w_gate.scales == nullptr ||
        w_up.scales == nullptr) {
        return false;
    }
    if ((w_gate.rows & 31) != 0 || (w_gate.rows >> 5) > k_q8_max_blocks ||
        (w_gate.rows >> 5) > k_q8_done_max_tiles) {
        return false;
    }
    if ((w_gate.cols & 511) != 0 || (w_gate.cols >> 9) < 4) return false;
    if ((reinterpret_cast<std::uintptr_t>(w_gate.data) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(w_up.data) & 15u) != 0u) {
        return false;
    }
    return static_cast<std::size_t>(w_gate.rows >> 5) * 8 * k_q8_max_m * 32 * sizeof(float) <=
           k_q8_partial_floats * sizeof(float);
}

bool gemv_swiglu_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w_gate,
                               const weights::Dense& w_up, void* out_bf16, const gpu::Facts& facts,
                               const gpu::Paths& paths, Stream stream, int q8_in_slot,
                               int q8_out_slot) {
    SEPPIA_CHECK(supports_gemv_swiglu(w_gate, w_up, m) && w_gate.cols == cols,
                 "dense::gemv_swiglu_bf16_prepared: unsupported weights");
    validate_weight(w_gate, cols, false);
    validate_weight(w_up, cols, false);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    auto* out_u16 = static_cast<uint16_t*>(out_bf16);
    if (is_native_format(w_gate.format)) {
        SEPPIA_CHECK(x_bf16 != nullptr && out_u16 != nullptr && q8_out_slot < 0,
                     "dense::gemv_swiglu_bf16_prepared: native format requires x_bf16 and out_bf16");
        const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
        if (m <= 2) {
            dispatch_native_m12(w_gate.format, m, use_l2, [&](auto fc, auto mc, auto ec) {
                launch_dense(gemv_swiglu_native_kernel<decltype(fc)::value, decltype(mc)::value,
                                                       decltype(ec)::value>,
                             dim3(static_cast<unsigned>(w_gate.rows)), 256, 0, 1, false, use_pdl,
                             stream, static_cast<const uint8_t*>(w_gate.data),
                             static_cast<const float*>(w_gate.scales),
                             static_cast<const uint8_t*>(w_up.data),
                             static_cast<const float*>(w_up.scales), w_gate.rows, w_gate.cols, xp,
                             out_u16, 0u);
            });
            return false;
        }
        const int split_k =
            pick_native_mma_split_k(w_gate.rows, w_gate.cols, 2, w_gate.format, facts.sms);
        SEPPIA_CHECK(split_k >= 1,
                     "dense::gemv_swiglu_bf16_prepared: native mma split_k scratch overflow");
        const Q8ScratchDev scratch = q8_scratch_for_current_device(stream);
        const dim3 grid(static_cast<unsigned>((w_gate.rows + 15) / 16),
                        static_cast<unsigned>(split_k), 2u);
        dispatch_native_mma(w_gate.format, use_l2, [&](auto fc, auto ec) {
            launch_dense(gemv_native_mma_fused_kernel<decltype(fc)::value, decltype(ec)::value,
                                                      NativeMmaOp::swiglu>,
                         grid, 128, 0, 1, false, use_pdl, stream,
                         static_cast<const uint8_t*>(w_gate.data),
                         static_cast<const float*>(w_gate.scales),
                         static_cast<const uint8_t*>(w_up.data),
                         static_cast<const float*>(w_up.scales),
                         static_cast<const int32_t*>(nullptr), w_gate.rows, w_gate.cols, xp, m,
                         scratch.split_partial, scratch.split_done, out_u16,
                         static_cast<float*>(nullptr), 0, 0, 0.0f, 0.0f, 0u);
        });
        return false;
    }
    const Q8ScratchDev base_q8 = q8_scratch_for_current_device();
    const Q8ScratchDev q8_in = slot_of(base_q8, q8_in_slot);
    if (w_gate.layout == weights::DenseLayout::s8tc_16x32 &&
        w_up.layout == weights::DenseLayout::s8tc_16x32 &&
        s8tc_supports_format(w_gate.format) && (w_gate.rows & 31) == 0) {
        const bool emit = (q8_out_slot >= 0);
        SEPPIA_CHECK(!emit || q8_out_slot != q8_in_slot,
                     "dense::gemv_swiglu_bf16_prepared: aliasing q8 slots");
        const Q8ScratchDev q8_out = emit ? slot_of(base_q8, q8_out_slot) : Q8ScratchDev{};
        detail::s8tc_swiglu_q8(w_gate, w_up, m, q8_in.qs, q8_in.ds, q8_in.split_partial,
                               q8_in.split_done, out_u16, q8_out.qs, q8_out.ds, emit, facts.sms,
                               use_pdl, use_l2, stream);
        return emit;
    }
    if (q8_out_slot >= 0 && can_gemv_swiglu_q8(w_gate, w_up, m)) {
        SEPPIA_CHECK(q8_out_slot != q8_in_slot, "dense::gemv_swiglu_bf16_prepared: aliasing q8 slots");
        const Q8ScratchDev q8_out = slot_of(base_q8, q8_out_slot);
        dispatch_m(m, "dense::gemv_swiglu_bf16_prepared: m must be in 1..8", [&](auto mc) {
            launch_swiglu_q8<std::decay_t<decltype(mc)>::value>(w_gate, w_up, q8_in, q8_out,
                                                              out_u16, use_l2, stream);
        });
        return true;
    }
    SEPPIA_CHECK(out_bf16 != nullptr, "dense::gemv_swiglu_bf16_prepared: null output");
    const int nchunks = cols >> 8;
    const int target = (facts.sms > 0 ? facts.sms : 82) * 4;
    dispatch_m(m, "dense::gemv_swiglu_bf16_prepared: m must be in 1..8", [&](auto mc) {
        launch_swiglu_dp4a<std::decay_t<decltype(mc)>::value>(w_gate, w_up, q8_in, out_u16, target,
                                                              nchunks, use_pdl, use_l2, stream);
    });
    return false;
}

bool supports_gemv_topk(const weights::Dense& w, int m, int top_k) noexcept {
    if (m <= 0 || m > k_max_decode_m) return false;
    if (top_k <= 0 || top_k > k_gemv_topk_max_k) return false;
    return is_native_format(w.format) && (w.cols == k_head_hidden || w.cols == 2048);
}

void gemv_topk(const void* x_bf16, int m, int k, const weights::Dense& w, int valid_rows, int top_k,
               float* stage_vals, int32_t* stage_ids, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && stage_vals && stage_ids, "dense::gemv_topk: null argument");
    SEPPIA_CHECK(supports_gemv_topk(w, m, top_k) && k == w.cols,
                 "dense::gemv_topk: unsupported shape or format");
    SEPPIA_CHECK(valid_rows >= top_k && valid_rows <= w.rows,
                 "dense::gemv_topk: invalid valid_rows");
    validate_weight(w, k, true);
    const int n_blocks = gemv_topk_blocks(valid_rows);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (k == 2048) {
        if (use_l2) {
            dispatch_gemv_topk_fmt<2048, l2::Evict::first>(w, xp, valid_rows, m, top_k, n_blocks,
                                                           use_pdl, stream, stage_vals, stage_ids);
        } else {
            dispatch_gemv_topk_fmt<2048, l2::Evict::none>(w, xp, valid_rows, m, top_k, n_blocks,
                                                          use_pdl, stream, stage_vals, stage_ids);
        }
    } else if (use_l2) {
        dispatch_gemv_topk_fmt<k_head_hidden, l2::Evict::first>(
            w, xp, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals, stage_ids);
    } else {
        dispatch_gemv_topk_fmt<k_head_hidden, l2::Evict::none>(
            w, xp, valid_rows, m, top_k, n_blocks, use_pdl, stream, stage_vals, stage_ids);
    }
}

}  // namespace seppia::kernels::dense
