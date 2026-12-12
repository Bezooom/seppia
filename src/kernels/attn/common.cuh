#pragma once

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/attn.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::detail {

inline constexpr int k_hq = 24;
inline constexpr int k_hkv = 8;
inline constexpr int k_d = 128;
inline constexpr int k_conv_c = k_hkv * k_d;
inline constexpr int k_off_gate = 3072;
inline constexpr int k_off_rel = 6144;
inline constexpr int k_off_sink = 6528;
inline constexpr int k_off_k = 6552;
inline constexpr int k_off_v = 7576;
inline constexpr int k_off_kdyn = 8600;
inline constexpr int k_off_vdyn = 8632;
inline constexpr int k_cs = 16;
inline constexpr int k_nt = 256;
inline constexpr int k_nw = k_nt / 32;
inline constexpr int k_pstr = k_d + 4;

inline constexpr float k_clip_qk = 22.627416997969522f;
inline constexpr float k_clip_rel = 8.0f;
inline constexpr float k_log2e = 1.4426950408889634f;
inline constexpr float k_ln2 = 0.6931471805599453f;
inline constexpr float k_rsqrt_d = 0.08838834764831845f;
inline constexpr float k_q_scale = k_rsqrt_d * k_log2e;
inline constexpr float k_neg_init = -1e30f;
inline constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
inline constexpr float k_inv_3 = 1.0f / 3.0f;

template <class Kernel>
inline int cached_occupancy_blocks(Kernel fn, std::size_t smem_bytes, int threads) {
    set_dynamic_smem_once(fn, smem_bytes);
    int per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, threads, smem_bytes));
    return per_sm > 1 ? per_sm : 1;
}

inline uint64_t pack_strict_path(const uint8_t* path, int m, int path_len, const char* tag,
                                 bool* identity = nullptr) {
    uint64_t pack = 0ULL;
    bool id = true;
    for (int k = 0; k < path_len; ++k) {
        SEPPIA_CHECK(path[k] < m, tag);
        SEPPIA_CHECK(k == 0 || path[k] > path[k - 1], tag);
        if (path[k] != k) id = false;
        pack |= static_cast<uint64_t>(path[k]) << (8 * k);
    }
    if (identity != nullptr) *identity = id;
    return pack;
}

__host__ __device__ constexpr std::size_t part_bytes(int max_m) noexcept {
    return static_cast<std::size_t>(k_hkv) * k_max_splits * k_gqa * max_m * k_pstr * sizeof(float);
}

inline constexpr uint64_t k_sign_lo = math::splitmix64(0x534841444B560001ULL);
inline constexpr uint64_t k_sign_hi = math::splitmix64(0x534841444B560002ULL);

__host__ __device__ __forceinline__ constexpr float fwht_sign(int d) noexcept {
    return (((d < 64 ? k_sign_lo : k_sign_hi) >> (d & 63)) & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void fwht128(float (&x)[4], int lane) {
    const float a = x[0] + x[1];
    const float b = x[0] - x[1];
    const float c = x[2] + x[3];
    const float d = x[2] - x[3];
    x[0] = a + c;
    x[1] = b + d;
    x[2] = a - c;
    x[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool up = (lane & m) != 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, x[e], m);
            x[e] = up ? (o - x[e]) : (x[e] + o);
        }
    }
}

__device__ __forceinline__ void rotate_row(float (&x)[4], int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= fwht_sign(4 * lane + e);
    fwht128(x, lane);
}

__device__ __forceinline__ void unrotate_row(float (&x)[4], int lane) {
    fwht128(x, lane);
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= fwht_sign(4 * lane + e);
}

__device__ __forceinline__ float clip_factor(float ss, float threshold) {
    const float norm = ss > 0.0f ? ss * rsqrtf(ss) : 0.0f;
    return fminf(1.0f, __fdividef(threshold, norm + 1e-6f));
}

__device__ __forceinline__ float log_scale_tau(int pos, bool log_scaling) {
    return log_scaling ? (1.0f + 0.1f * logf(fmaxf(static_cast<float>(pos + 1) * (1.0f / 8192.0f), 1.0f))) : 1.0f;
}

__device__ __forceinline__ void q_post(float (&x)[4], float4 a, float4 s, float tau, bool log_scaling) {
    x[0] = a.x * s.x;
    x[1] = a.y * s.y;
    x[2] = a.z * s.z;
    x[3] = a.w * s.w;
    const float f = clip_factor(warp_reduce_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), k_clip_qk);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        x[e] = round_bf16(x[e] * f);
        if (log_scaling) x[e] = round_bf16(x[e] * tau);
    }
}

__device__ __forceinline__ float rel_post(float r, float tau, bool log_scaling) {
    float y = round_bf16(r * clip_factor(half_warp_reduce_sum(r * r), k_clip_rel));
    if (log_scaling) y = round_bf16(y * tau);
    return y;
}

__device__ __forceinline__ float kv_norm_factor(float ss, bool is_value) {
    return is_value ? rsqrtf(ss / static_cast<float>(k_d) + 1e-6f) : clip_factor(ss, k_clip_qk);
}

template <l2::Evict E>
__device__ __forceinline__ uint2 ld_kv8(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    if constexpr (l2::k_hinted<E>) {
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(ptr), "l"(pol)
                     : "memory");
    } else {
        asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(ptr)
                     : "memory");
    }
    return v;
#else
    (void)pol;
    return *static_cast<const uint2*>(ptr);
#endif
}

// Explicit __fadd_rn / __fmul_rn prevents FMA contraction so conv matches PyTorch bit-for-bit.
__device__ __forceinline__ float conv_tap4_full(const float (&v)[4], const float (&w)[4],
                                                const float (&d)[4]) {
    float o = 0.0f;
#pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
        o = __fadd_rn(o, __fmul_rn(__fadd_rn(w[lag], d[lag]), v[lag]));
    }
    return round_bf16(__fmul_rn(__fadd_rn(o, v[0]), k_inv_3));
}

__device__ __forceinline__ float conv_tap4_sliding(const float (&v)[4], float4 wc) {
    float o = __fmul_rn(wc.x, v[3]);
    o = __fadd_rn(o, __fmul_rn(wc.y, v[2]));
    o = __fadd_rn(o, __fmul_rn(wc.z, v[1]));
    o = __fadd_rn(o, __fmul_rn(wc.w, v[0]));
    return round_bf16(__fmul_rn(__fadd_rn(o, v[0]), k_inv_sqrt5));
}

template <bool Full>
__device__ __forceinline__ float conv_tap4_smem(const float (&v)[4], const float* w,
                                                const float* dyn, int kv, int ch, int m) {
    if constexpr (Full) {
        const float* wk = w + kv * 4 * k_d + ch;
        const float* dk = dyn + (m * 2 + kv) * 4;
        const float wv[4] = {wk[0 * k_d], wk[1 * k_d], wk[2 * k_d], wk[3 * k_d]};
        const float dv[4] = {dk[0], dk[1], dk[2], dk[3]};
        return conv_tap4_full(v, wv, dv);
    } else {
        return conv_tap4_sliding(v, *reinterpret_cast<const float4*>(w + (kv * k_d + ch) * 4));
    }
}

template <int M, bool Full>
__device__ __forceinline__ void owner_conv(const float* st, const float* x, const float* w,
                                           const float* dyn, float* nkf, float* nst, int tid) {
    for (int idx = tid; idx < 2 * k_d; idx += k_nt) {
        const int kv = idx / k_d;
        const int ch = idx % k_d;
        float e[3 + M];
#pragma unroll
        for (int j = 0; j < 3; ++j) e[j] = st[(j * 2 + kv) * k_d + ch];
#pragma unroll
        for (int m = 0; m < M; ++m) e[3 + m] = x[(m * 2 + kv) * k_d + ch];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float v[4] = {e[m + 3], e[m + 2], e[m + 1], e[m]};
            nkf[(kv * M + m) * k_d + ch] = conv_tap4_smem<Full>(v, w, dyn, kv, ch, m);
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) nst[(i * 2 + kv) * k_d + ch] = e[M + i];
    }
}

struct TreePack {
    uint64_t mask_bits = 0xFF7F3F1F0F070301ULL;
    uint64_t delta_bits = 0x0706050403020100ULL;

    template <int M, bool Tree>
    __device__ __forceinline__ static TreePack load(const uint8_t* tree_mask,
                                                    const int8_t* pos_delta) {
        TreePack tp{};
        if constexpr (Tree) {
            tp.mask_bits = 0ULL;
            tp.delta_bits = 0ULL;
#pragma unroll
            for (int i = 0; i < M; ++i) {
                tp.mask_bits |= static_cast<uint64_t>(__ldg(tree_mask + i)) << (8 * i);
                tp.delta_bits |=
                    static_cast<uint64_t>(static_cast<uint8_t>(__ldg(pos_delta + i))) << (8 * i);
            }
        }
        return tp;
    }

    __device__ __forceinline__ uint32_t mask(int idx) const {
        return static_cast<uint32_t>((mask_bits >> (idx * 8)) & 0xFFu);
    }

    template <bool Tree>
    __device__ __forceinline__ int delta(int idx) const {
        if constexpr (Tree) {
            return static_cast<int>(static_cast<int8_t>((delta_bits >> (idx * 8)) & 0xFFu));
        } else {
            return idx;
        }
    }
};

// Reads st/x directly from SMEM (no local tap array) to avoid register spills when indexing by tree ancestors.
template <int M, bool Full>
__device__ __forceinline__ void owner_conv_tree(const float* st, const float* x, const float* w,
                                                const float* dyn, float* nkf, int tid,
                                                uint64_t tmask_pack) {
    for (int idx = tid; idx < 2 * k_d; idx += k_nt) {
        const int kv = idx / k_d;
        const int ch = idx % k_d;
        auto load_e = [&](int s) -> float {
            return (s < 3) ? st[(s * 2 + kv) * k_d + ch]
                           : x[((s - 3) * 2 + kv) * k_d + ch];
        };
#pragma unroll
        for (int m = 0; m < M; ++m) {
            uint32_t anc =
                static_cast<uint32_t>((tmask_pack >> (m * 8)) & 0xFFu) & ((1u << m) - 1u);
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
            const float v[4] = {load_e(3 + m), load_e(i1), load_e(i2), load_e(i3)};
            nkf[(kv * M + m) * k_d + ch] = conv_tap4_smem<Full>(v, w, dyn, kv, ch, m);
        }
    }
}

__device__ __forceinline__ float sigmoid_fast(float x) {
    return 1.0f / (1.0f + ex2_approx_ftz(-x * k_log2e));
}

__device__ __forceinline__ void store_gated_bf16x4(float4 o, float scale, float4 gl,
                                                   __nv_bfloat16* dst) {
    const float y0 = round_bf16(o.x * scale) * sigmoid_fast(gl.x);
    const float y1 = round_bf16(o.y * scale) * sigmoid_fast(gl.y);
    const float y2 = round_bf16(o.z * scale) * sigmoid_fast(gl.z);
    const float y3 = round_bf16(o.w * scale) * sigmoid_fast(gl.w);
    *reinterpret_cast<uint2*>(dst) = make_uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));
}

__device__ __forceinline__ void store_conv_state(const float* nst, float* conv_k, float* conv_v,
                                                 int g, int tid) {
    for (int idx = tid; idx < 3 * 2 * k_d; idx += k_nt) {
        const int i = idx / (2 * k_d);
        const int kv = (idx / k_d) % 2;
        const int ch = idx % k_d;
        (kv ? conv_v : conv_k)[i * k_conv_c + g * k_d + ch] = nst[idx];
    }
}

template <int M, bool Full, bool F8, int Nt, class CacheT>
__device__ __forceinline__ void write_new_kv_rows(const __nv_bfloat16 (*s_nkv)[M][k_d], CacheT* kc,
                                                  CacheT* vc, int g, int p0, int tid) {
    for (int idx = tid; idx < 2 * M * 16; idx += Nt) {
        const int kv = idx / (M * 16);
        const int m = (idx / 16) % M;
        const int c8 = idx % 16;
        const int row = Full ? (p0 + m) : ((p0 + m) & (k_window - 1));
        const uint4 u = reinterpret_cast<const uint4*>(&s_nkv[kv][m][0])[c8];
        CacheT* const dst = (kv ? vc : kc) + (static_cast<std::size_t>(row) * k_hkv + g) * k_d;
        if constexpr (F8) {
            float f[8];
            unpack_bf16x8(u, f);
            reinterpret_cast<uint2*>(dst)[c8] = make_uint2(
                fp8x::f32x4_to_e4m3x4(f[0], f[1], f[2], f[3]),
                fp8x::f32x4_to_e4m3x4(f[4], f[5], f[6], f[7]));
        } else {
            reinterpret_cast<uint4*>(dst)[c8] = u;
        }
    }
}

__device__ __forceinline__ bool split_barrier_last(uint32_t* counter, int splits, int tid,
                                                   uint32_t& s_last) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_last = (atomic_add_acq_rel(counter, 1u) == static_cast<uint32_t>(splits - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return false;
    if (tid == 0) *counter = 0u;
    return true;
}

#if __CUDA_ARCH__ >= 900
template <int Rows>
__device__ __forceinline__ void cluster_reduce_decode(const float* part, const float* s_sink,
                                                      const float* s_gate, __nv_bfloat16* out,
                                                      int g, int rank, int cs, int tid) {
    constexpr int k_od = k_d / k_cs;
    if (tid >= Rows * k_od) return;
    const int row = tid / k_od;
    const int dim = rank * k_od + tid % k_od;
    const float* src = part + static_cast<std::size_t>(g * cs) * Rows * k_pstr + row * k_pstr;
    float2 ml[k_cs];
    float ov[k_cs];
#pragma unroll
    for (int q = 0; q < k_cs; ++q) {
        ml[q] = __ldcg(reinterpret_cast<const float2*>(src + q * Rows * k_pstr + k_d));
        ov[q] = __ldcg(src + q * Rows * k_pstr + dim);
    }
    const float sink = s_sink[row] * k_log2e;
    float mx = sink;
#pragma unroll
    for (int q = 0; q < k_cs; ++q) mx = fmaxf(mx, ml[q].x);
    float l = ex2_approx_ftz(sink - mx);
    float a = 0.0f;
#pragma unroll
    for (int q = 0; q < k_cs; ++q) {
        const float f = ex2_approx_ftz(ml[q].x - mx);
        l += ml[q].y * f;
        a = fmaf(ov[q], f, a);
    }
    const float gate = sigmoid_fast(s_gate[tid]);
    out[static_cast<std::size_t>(row / k_gqa) * k_hq * k_d + (g * k_gqa + row % k_gqa) * k_d + dim] =
        __float2bfloat16_rn(round_bf16(a / l) * gate);
}
#endif

template <int MaxSplits>
__device__ __forceinline__ void merge_split_weights(const float* src, int row_stride, int cs,
                                                    int q, float sink, float* dst_row) {
    static_assert(MaxSplits == 16 || MaxSplits == 32);
    const float2 ql = (q < cs)
                          ? __ldcg(reinterpret_cast<const float2*>(
                                src + static_cast<std::size_t>(q) * row_stride + k_d))
                          : make_float2(k_neg_init, 0.0f);
    float mx = fmaxf(sink, ql.x);
    const uint32_t mask = (MaxSplits == 32) ? 0xFFFFFFFFu : lane_group_mask<16>();
#pragma unroll
    for (int o = MaxSplits / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(mask, mx, o));
    const float f = (q < cs) ? ex2_approx_ftz(ql.x - mx) : 0.0f;
    const float sum_l =
        (MaxSplits == 32) ? warp_reduce_sum(ql.y * f) : group_reduce_sum<16>(ql.y * f);
    const float l = ex2_approx_ftz(sink - mx) + sum_l;
    if (q < cs) dst_row[q] = f * __fdividef(1.0f, l);
}

inline cudaLaunchConfig_t make_attn_launch_config(std::size_t smem, cudaStream_t stream,
                                                  cudaLaunchAttribute* attrs, int cs,
                                                  bool use_cluster, bool use_pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(cs), static_cast<unsigned>(k_hkv));
    cfg.blockDim = dim3(k_nt);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    int n = 0;
    if (use_cluster) {
        attrs[n].id = cudaLaunchAttributeClusterDimension;
        attrs[n].val.clusterDim.x = k_cs;
        attrs[n].val.clusterDim.y = 1;
        attrs[n].val.clusterDim.z = 1;
        ++n;
    }
    if (use_pdl) {
        attrs[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[n].val.programmaticStreamSerializationAllowed = 1;
        ++n;
    }
    cfg.attrs = n > 0 ? attrs : nullptr;
    cfg.numAttrs = n;
    return cfg;
}

struct DecodeBaseParams {
    const float* proj;
    int64_t cap;
    int log_scaling;
    const float* q_scale;
    const float* r_scale;
    const float* rel_proj;
    const float* k_conv;
    const float* v_conv;
    float* conv_k;
    float* conv_v;
    void* k_cache;
    void* v_cache;
    int64_t* kpos;
    const int64_t* pos;
    uint32_t* counters;
    float* part;
    __nv_bfloat16* out;
    uint32_t zero_opaque;
    int cs;
    int use_cluster;
};

template <bool Full>
__device__ __forceinline__ void stage_decode_weights(const DecodeBaseParams& p, int g, int tid,
                                                     bool owner, float* s_qs, float* s_rs,
                                                     float* s_w) {
    for (int i = tid; i < k_gqa * k_d / 4; i += k_nt) {
        cp_async_ca16(s_qs + 4 * i, p.q_scale + g * k_gqa * k_d + 4 * i);
    }
    for (int i = tid; i < k_gqa * k_rel_dim / 4; i += k_nt) {
        cp_async_ca16(s_rs + 4 * i, p.r_scale + g * k_gqa * k_rel_dim + 4 * i);
    }
    if (owner) {
        for (int i = tid; i < 2 * k_d; i += k_nt) {
            const int kv = i / k_d;
            const int q = i % k_d;
            const float* w = kv ? p.v_conv : p.k_conv;
            cp_async_ca16(s_w + 4 * i,
                    Full ? (w + (q / (k_d / 4)) * k_conv_c + g * k_d + 4 * (q % (k_d / 4)))
                         : (w + (g * k_d + q) * 4));
        }
    }
}

template <int M, bool Full>
__device__ __forceinline__ void stage_decode_inputs(const DecodeBaseParams& p, int proj_cols, int g,
                                                    int tid, bool owner, float* s_q, float* s_rel,
                                                    float* s_sink, float* s_st, float* s_x,
                                                    float* s_dyn) {
    constexpr int k_rows = k_gqa * M;
    for (int i = tid; i < M * k_gqa * k_d / 4; i += k_nt) {
        cp_async_ca16(s_q + 4 * i,
                p.proj + static_cast<std::size_t>(i / (k_gqa * k_d / 4)) * proj_cols +
                    g * k_gqa * k_d + 4 * (i % (k_gqa * k_d / 4)));
    }
    for (int i = tid; i < M * k_gqa * k_rel_dim / 4; i += k_nt) {
        cp_async_ca16(s_rel + 4 * i,
                p.proj + static_cast<std::size_t>(i / (k_gqa * k_rel_dim / 4)) * proj_cols +
                    k_off_rel + g * k_gqa * k_rel_dim + 4 * (i % (k_gqa * k_rel_dim / 4)));
    }
    for (int i = tid; i < k_rows; i += k_nt) {
        cp_async4(s_sink + i,
               p.proj + static_cast<std::size_t>(i / k_gqa) * proj_cols + k_off_sink +
                   g * k_gqa + (i % k_gqa));
    }
    if (owner) {
        for (int i = tid; i < 3 * 2 * k_d / 4; i += k_nt) {
            const int j = i / (2 * k_d / 4);
            const int kv = (i / (k_d / 4)) % 2;
            const int q = i % (k_d / 4);
            cp_async_ca16(s_st + 4 * i, (kv ? p.conv_v : p.conv_k) + j * k_conv_c + g * k_d + 4 * q);
        }
        for (int i = tid; i < M * 2 * k_d / 4; i += k_nt) {
            const int m = i / (2 * k_d / 4);
            const int kv = (i / (k_d / 4)) % 2;
            const int q = i % (k_d / 4);
            cp_async_ca16(s_x + 4 * i,
                    p.proj + static_cast<std::size_t>(m) * proj_cols + (kv ? k_off_v : k_off_k) +
                        g * k_d + 4 * q);
        }
        if constexpr (Full) {
            for (int i = tid; i < M * 2; i += k_nt) {
                cp_async_ca16(s_dyn + 4 * i,
                        p.proj + static_cast<std::size_t>(i / 2) * proj_cols +
                            ((i % 2) ? k_off_vdyn : k_off_kdyn) + g * 4);
            }
        }
    }
}

inline void fill_decode_base(DecodeBaseParams& p, const Decode& args, bool full, int cs,
                             bool use_cluster) noexcept {
    p.proj = args.proj;
    p.cap = args.cache_rows;
    p.log_scaling = args.log_scaling ? 1 : 0;
    p.q_scale = args.q_scale;
    p.r_scale = args.r_scale;
    p.rel_proj = args.rel_proj;
    p.k_conv = args.k_conv;
    p.v_conv = args.v_conv;
    p.conv_k = args.conv_k_state;
    p.conv_v = args.conv_v_state;
    p.k_cache = args.k_cache;
    p.v_cache = args.v_cache;
    p.kpos = full ? nullptr : args.kpos;
    p.pos = args.pos;
    p.counters = args.workspace.counters;
    p.part = static_cast<float*>(args.workspace.scratch);
    p.out = static_cast<__nv_bfloat16*>(args.out);
    p.zero_opaque = 0u;
    p.cs = cs;
    p.use_cluster = use_cluster ? 1 : 0;
}

void decode_m1(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void decode_tc(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void decode_lb(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void pack_kv_impl(const PackKv& args, Stream stream);
void prefill_std(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void prefill_lb(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void decode_seal(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void prefill_seal(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);
void pack_seal_kv_impl(const PackKv& args, Stream stream);
void seal_step_impl(const SealStep& args, Stream stream);
void compact_seal_impl(const CompactKv& args, uint64_t path_pack, Stream stream);
void prep_impl(const Prep& args, Stream stream);
void rel_logits_impl(const void* rel_bf16, const float* rel_proj, int tokens, void* out_bf16,
                     Stream stream);
void ring_gather_impl(const void* k_ring_bf16, const void* v_ring_bf16, const int64_t* ring_pos,
                      int pos0, int tokens, void* k_rows_bf16, void* v_rows_bf16, int* kpos,
                      int kpos_rows, Stream stream);
void ring_update_impl(const void* k_rows_bf16, const void* v_rows_bf16, int pos0, int tokens,
                      void* k_ring_bf16, void* v_ring_bf16, int64_t* ring_pos, Stream stream);
void key_tile_bounds_impl(const int* kpos, int kv_len, void* bounds_int4, Stream stream);

}  // namespace seppia::kernels::attn::detail
