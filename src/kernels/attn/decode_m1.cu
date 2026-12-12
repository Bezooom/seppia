#include "kernels/attn/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_od = k_d / k_cs;
constexpr int k_u = 1;
constexpr int k_m1_nt = 128;
constexpr int k_kw = k_m1_nt / 32;

using M1Params = DecodeBaseParams;

struct M1Smem {
    static constexpr int k_rows = k_gqa;
    static constexpr int k_q = 0;
    static constexpr int k_rel = k_q + k_gqa * k_d;
    static constexpr int k_sink = k_rel + k_gqa * k_rel_dim;
    static constexpr int k_nkv = (k_sink + k_rows + 3) & ~3;
    static constexpr int k_relp0 = k_nkv + k_d;
    static constexpr int k_nst = k_relp0 + k_rel_dim;
    static constexpr int k_gate = (k_nst + 3 * 2 * k_d + 3) & ~3;
    static constexpr int k_red_o = (k_gate + k_rows * k_od + 3) & ~3;
    static constexpr int k_red_ml = k_red_o + k_kw * k_gqa * k_d;
    static constexpr int k_wmerge_sz =
        (k_kw * k_gqa * 2 > k_gqa * k_max_splits) ? (k_kw * k_gqa * 2) : (k_gqa * k_max_splits);
    static constexpr int k_end = k_red_ml + k_wmerge_sz;
    static constexpr std::size_t k_bytes = static_cast<std::size_t>(k_end) * sizeof(float);
};

__device__ __forceinline__ void unpack8_kv(uint4 u, float (&f)[8]) {
    unpack_bf16x8(u, f);
}

__device__ __forceinline__ void unpack8_kv(uint2 u, float (&f)[8]) {
    fp8x::unpack_e4m3x4(u.x, f + 0);
    fp8x::unpack_e4m3x4(u.y, f + 4);
}

template <class KvVec>
struct M1Buf {
    KvVec k[k_u];
    KvVec v[k_u];
    int kp[k_u];
    int dp[k_u];
    float rp[k_u];
};

template <bool Full, bool F8, l2::Evict Evict>
__global__ void __launch_bounds__(k_m1_nt, 4) decode_m1_kernel(const M1Params p) {
    static_assert(Full || !F8);
    using CacheT = std::conditional_t<F8, __nv_fp8_storage_t, __nv_bfloat16>;
    using KvVec = std::conditional_t<F8, uint2, uint4>;
    using L = M1Smem;

    extern __shared__ __align__(16) float sm[];
    auto* s_nkv = reinterpret_cast<__nv_bfloat16(*)[1][k_d]>(sm + L::k_nkv);

    const int g = blockIdx.y;
    const int rank = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int c = lane & 15;
    const int p0 = static_cast<int>(pdl_load_dep_i64(p.pos));
    if (Full && p0 + 1 > p.cap) return;
    const int old_end = Full ? p0 : (p0 < k_window ? p0 : k_window);
    constexpr int k_step = k_kw * 2 * k_u;
    constexpr int k_tile = 2 * k_step;
    const int ntiles = (old_end + k_tile - 1) / k_tile;
    const int cs = p.use_cluster ? p.cs : max(1, min(p.cs, ntiles <= 1 ? 1 : ntiles));
    if (rank >= cs) return;
    const bool owner = (rank == 0);
    auto* const kc = static_cast<CacheT*>(p.k_cache);
    auto* const vc = static_cast<CacheT*>(p.v_cache);

    const int stride = cs * k_tile;
    const int tile_rank = (cs > 1) ? (cs - 1 - rank) : 0;
    const int c0 = tile_rank * k_tile;
    const uint64_t kvpol = l2::policy<Evict>();

    auto load_kv = [&](M1Buf<KvVec>& b, int base) {
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            const int j = base + (warp * k_u + u) * 2 + half;
            b.k[u] = KvVec{};
            b.v[u] = KvVec{};
            b.kp[u] = -1;
            if (j < old_end) {
                const std::size_t off = (static_cast<std::size_t>(j) * k_hkv + g) * k_d + c * 8;
                if constexpr (F8) {
                    b.k[u] = ld_kv8<Evict>(kc + off, kvpol);
                    b.v[u] = ld_kv8<Evict>(vc + off, kvpol);
                } else {
                    b.k[u] = l2::ld_kv<Evict>(kc + off, kvpol);
                    b.v[u] = l2::ld_kv<Evict>(vc + off, kvpol);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                b.kp[u] = Full ? j : static_cast<int>(pdl_load_dep_i64(p.kpos + j));
#else
                b.kp[u] = Full ? j : static_cast<int>(__ldg(p.kpos + j));
#endif
            }
        }
    };
    auto load_rp = [&](M1Buf<KvVec>& b, int base) {
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            const int j = base + (warp * k_u + u) * 2 + half;
            b.dp[u] = Full ? (p0 - j) : (1 + ((p0 - 1 - j) & (k_window - 1)));
            b.rp[u] = (j < old_end && b.dp[u] < k_rel_extent)
                          ? __ldg(p.rel_proj + c * k_rel_extent + b.dp[u])
                          : 0.0f;
        }
    };
    auto load_pair = [&](M1Buf<KvVec>& b, int base) {
        load_kv(b, base);
        load_rp(b, base);
    };

    M1Buf<KvVec> buf_a{}, buf_b{};
    if (c0 < old_end) load_kv(buf_a, c0);
    if (c0 + k_step < old_end) load_kv(buf_b, c0 + k_step);
    if (c0 < old_end) load_rp(buf_a, c0);
    if (c0 + k_step < old_end) load_rp(buf_b, c0 + k_step);

    pdl_wait_fenced(p.zero_opaque);

#if __CUDA_ARCH__ >= 900
    if (p.use_cluster) {
        for (int i = tid; i < k_gqa * k_od / 4; i += k_m1_nt) {
            const int row = i / (k_od / 4);
            const int part_i = i % (k_od / 4);
            *reinterpret_cast<float4*>(sm + L::k_gate + 4 * i) = __ldg(reinterpret_cast<const float4*>(
                p.proj + k_off_gate + (g * k_gqa + row) * k_d + rank * k_od + 4 * part_i));
        }
    }
#endif

    if (warp < k_gqa) {
        const float tau = log_scale_tau(p0, p.log_scaling != 0);
        const int i = warp;
        const float4 qa =
            __ldg(reinterpret_cast<const float4*>(p.proj + (g * k_gqa + i) * k_d) + lane);
        const float4 qs =
            __ldg(reinterpret_cast<const float4*>(p.q_scale + (g * k_gqa + i) * k_d) + lane);
        float x[4];
        q_post(x, qa, qs, tau, p.log_scaling != 0);
        reinterpret_cast<float4*>(sm + L::k_q + i * k_d)[lane] =
            make_float4(x[0] * k_q_scale, x[1] * k_q_scale, x[2] * k_q_scale, x[3] * k_q_scale);
        if (lane == 0) sm[L::k_sink + i] = __ldg(p.proj + k_off_sink + g * k_gqa + i);
        const float r = __ldg(p.proj + k_off_rel + (g * k_gqa + i) * k_rel_dim + c);
        const float rs = __ldg(p.r_scale + (g * k_gqa + i) * k_rel_dim + c);
        const float y = rel_post(r * rs, tau, p.log_scaling != 0);
        if (half == 0) sm[L::k_rel + i * k_rel_dim + c] = y;
        if (owner && i == 0 && half == 0) sm[L::k_relp0 + c] = __ldg(p.rel_proj + c * k_rel_extent);
    } else if (owner) {
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
            const float* const conv_st = kv ? p.conv_v : p.conv_k;
            const float* const conv_w = kv ? p.v_conv : p.k_conv;
            const float4 s0 = __ldg(reinterpret_cast<const float4*>(conv_st + 0 * k_conv_c + g * k_d) + lane);
            const float4 s1 = __ldg(reinterpret_cast<const float4*>(conv_st + 1 * k_conv_c + g * k_d) + lane);
            const float4 s2 = __ldg(reinterpret_cast<const float4*>(conv_st + 2 * k_conv_c + g * k_d) + lane);
            const float4 xv =
                __ldg(reinterpret_cast<const float4*>(p.proj + (kv ? k_off_v : k_off_k) + g * k_d) + lane);
            const float t0[4] = {s0.x, s0.y, s0.z, s0.w};
            const float t1[4] = {s1.x, s1.y, s1.z, s1.w};
            const float t2[4] = {s2.x, s2.y, s2.z, s2.w};
            const float t3[4] = {xv.x, xv.y, xv.z, xv.w};
            float dyn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (Full) {
                const float4 dv =
                    __ldg(reinterpret_cast<const float4*>(p.proj + (kv ? k_off_vdyn : k_off_kdyn) + g * 4));
                dyn[0] = dv.x; dyn[1] = dv.y; dyn[2] = dv.z; dyn[3] = dv.w;
            }
            float yf[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ch = 4 * lane + e;
                const float tap[4] = {t3[e], t2[e], t1[e], t0[e]};
                if constexpr (Full) {
                    const float wv[4] = {
                        __ldg(conv_w + 0 * k_conv_c + g * k_d + ch),
                        __ldg(conv_w + 1 * k_conv_c + g * k_d + ch),
                        __ldg(conv_w + 2 * k_conv_c + g * k_d + ch),
                        __ldg(conv_w + 3 * k_conv_c + g * k_d + ch),
                    };
                    yf[e] = conv_tap4_full(tap, wv, dyn);
                } else {
                    yf[e] = conv_tap4_sliding(
                        tap, __ldg(reinterpret_cast<const float4*>(conv_w + (g * k_d + ch) * 4)));
                }
            }
            float* const nst_s = sm + L::k_nst;
            reinterpret_cast<float4*>(nst_s + (0 * 2 + kv) * k_d)[lane] = s1;
            reinterpret_cast<float4*>(nst_s + (1 * 2 + kv) * k_d)[lane] = s2;
            reinterpret_cast<float4*>(nst_s + (2 * 2 + kv) * k_d)[lane] = xv;
            const float ss = warp_reduce_sum(yf[0] * yf[0] + yf[1] * yf[1] + yf[2] * yf[2] + yf[3] * yf[3]);
            const float f = kv_norm_factor(ss, kv == 1);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                yf[e] *= f;
                if constexpr (F8) yf[e] = fp8x::e4m3_round(round_bf16(yf[e]));
            }
            reinterpret_cast<uint2*>(&s_nkv[kv][0][0])[lane] =
                make_uint2(pack_bf16x2(yf[0], yf[1]), pack_bf16x2(yf[2], yf[3]));
        }
    }
    __syncthreads();

    if (owner) {
        for (int idx = tid; idx < 3 * 2 * (k_d / 4); idx += k_m1_nt) {
            const int i = idx / (2 * (k_d / 4));
            const int kv = (idx / (k_d / 4)) % 2;
            const int ch4 = idx % (k_d / 4);
            reinterpret_cast<float4*>((kv ? p.conv_v : p.conv_k) + i * k_conv_c + g * k_d)[ch4] =
                reinterpret_cast<const float4*>(sm + L::k_nst)[idx];
        }
    }

    float qv[k_gqa][8];
    float relv[k_gqa];
#pragma unroll
    for (int i = 0; i < k_gqa; ++i) {
        const auto* qa = reinterpret_cast<const float4*>(sm + L::k_q + i * k_d + c * 8);
        const float4 a0 = qa[0];
        const float4 a1 = qa[1];
        qv[i][0] = a0.x; qv[i][1] = a0.y; qv[i][2] = a0.z; qv[i][3] = a0.w;
        qv[i][4] = a1.x; qv[i][5] = a1.y; qv[i][6] = a1.z; qv[i][7] = a1.w;
        relv[i] = sm[L::k_rel + i * k_rel_dim + c];
    }

    float mrun[k_gqa];
    float lrun[k_gqa];
    float acc[k_gqa][8];
#pragma unroll
    for (int i = 0; i < k_gqa; ++i) {
        mrun[i] = k_neg_init;
        lrun[i] = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;
    }

    auto compute = [&](const auto& b, bool is_new) {
        float s[k_u][k_gqa];
        bool valid[k_u];
        bool need[k_u];
        int dist[k_u];
        bool any_need = false;
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            const int kp = b.kp[u];
            const int d = p0 - kp;
            const bool ok = kp >= 0 && d >= 0 && (is_new || (kp < p0 && (Full || d < k_window)));
            valid[u] = ok;
            need[u] = ok && d < k_rel_extent;
            dist[u] = d;
            any_need |= need[u];
            float kf[8];
            unpack8_kv(b.k[u], kf);
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                float t = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) t = fmaf(qv[i][e], kf[e], t);
                s[u][i] = half_warp_reduce_sum(t);
            }
        }
        if (__any_sync(0xFFFFFFFFu, any_need)) {
#pragma unroll
            for (int u = 0; u < k_u; ++u) {
                float rp = b.rp[u];
                if (need[u] && dist[u] != b.dp[u]) {
                    rp = is_new ? sm[L::k_relp0 + c]
                                : __ldg(p.rel_proj + c * k_rel_extent + dist[u]);
                }
#pragma unroll
                for (int i = 0; i < k_gqa; ++i) {
                    const float bias = half_warp_reduce_sum(relv[i] * rp);
                    if (need[u]) s[u][i] = fmaf(round_bf16(bias), k_log2e, s[u][i]);
                }
            }
        }
        bool any_grow = false;
        float sc[k_gqa];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            float mx = mrun[i];
#pragma unroll
            for (int u = 0; u < k_u; ++u) {
                if (!valid[u]) s[u][i] = -INFINITY;
                mx = fmaxf(mx, s[u][i]);
            }
            const bool grow = mx > mrun[i];
            any_grow |= grow;
            sc[i] = grow ? ex2_approx_ftz(mrun[i] - mx) : 1.0f;
            mrun[i] = mx;
            lrun[i] *= sc[i];
        }
        if (__any_sync(0xFFFFFFFFu, any_grow)) {
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                if (sc[i] != 1.0f) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[i][e] *= sc[i];
                }
            }
        }
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            float vf[8];
            using VecT = std::decay_t<decltype(b.v[0])>;
            unpack8_kv(valid[u] ? b.v[u] : VecT{}, vf);
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                const float pu = ex2_approx_ftz(s[u][i] - mrun[i]);
                lrun[i] += pu;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][e] = fmaf(pu, vf[e], acc[i][e]);
            }
        }
    };

    if (owner && warp == 0) {
        M1Buf<uint4> own{};
#pragma unroll
        for (int u = 0; u < k_u; ++u) {
            const int m2 = u * 2 + half;
            own.k[u] = make_uint4(0u, 0u, 0u, 0u);
            own.v[u] = make_uint4(0u, 0u, 0u, 0u);
            own.kp[u] = -1;
            own.dp[u] = -1;
            own.rp[u] = 0.0f;
            if (m2 == 0) {
                own.k[u] = *reinterpret_cast<const uint4*>(&s_nkv[0][0][c * 8]);
                own.v[u] = *reinterpret_cast<const uint4*>(&s_nkv[1][0][c * 8]);
                own.kp[u] = p0;
            }
        }
        compute(own, true);
    }

    for (int base = c0; base < old_end; base += stride) {
        compute(buf_a, false);
        if (base + stride < old_end) load_pair(buf_a, base + stride);
        if (base + k_step < old_end) {
            compute(buf_b, false);
            if (base + stride + k_step < old_end) load_pair(buf_b, base + stride + k_step);
        }
    }

#pragma unroll
    for (int i = 0; i < k_gqa; ++i) {
        const float mo = __shfl_xor_sync(0xFFFFFFFFu, mrun[i], 16);
        const float lo = __shfl_xor_sync(0xFFFFFFFFu, lrun[i], 16);
        const float mx = fmaxf(mrun[i], mo);
        const float f1 = ex2_approx_ftz(mrun[i] - mx);
        const float f2 = ex2_approx_ftz(mo - mx);
        lrun[i] = lrun[i] * f1 + lo * f2;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc[i][e] = acc[i][e] * f1 + __shfl_xor_sync(0xFFFFFFFFu, acc[i][e], 16) * f2;
        }
        mrun[i] = mx;
    }

    float* red_o = sm + L::k_red_o;
    float* red_ml = sm + L::k_red_ml;
    if (half == 0) {
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            auto* dst = reinterpret_cast<float4*>(red_o + (warp * k_gqa + i) * k_d + c * 8);
            dst[0] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            dst[1] = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            if (c == 0) {
                red_ml[(warp * k_gqa + i) * 2 + 0] = mrun[i];
                red_ml[(warp * k_gqa + i) * 2 + 1] = lrun[i];
            }
        }
    }
    __syncthreads();

    auto owner_writes = [&]() {
        write_new_kv_rows<1, Full, F8, k_m1_nt>(s_nkv, kc, vc, g, p0, tid);
        if (!Full && g == 0 && tid == 0) p.kpos[p0 & (k_window - 1)] = p0;
    };

    auto reduce_warps = [&](int row, int d4, bool has_sink, float mx0, float& out_mx, float& out_l) {
        float mx = mx0;
#pragma unroll
        for (int k = 0; k < k_kw; ++k) mx = fmaxf(mx, red_ml[(k * k_gqa + row) * 2]);
        float l = has_sink ? ex2_approx_ftz(mx0 - mx) : 0.0f;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < k_kw; ++k) {
            const int w = k * k_gqa + row;
            const float f = ex2_approx_ftz(red_ml[w * 2] - mx);
            l += red_ml[w * 2 + 1] * f;
            const float4 a = reinterpret_cast<const float4*>(red_o + w * k_d)[d4];
            o.x = fmaf(a.x, f, o.x);
            o.y = fmaf(a.y, f, o.y);
            o.z = fmaf(a.z, f, o.z);
            o.w = fmaf(a.w, f, o.w);
        }
        out_mx = mx;
        out_l = l;
        return o;
    };

    if (cs == 1) {
        for (int idx = tid; idx < k_gqa * (k_d / 4); idx += k_m1_nt) {
            const int row = idx / (k_d / 4);
            const int d4 = idx % (k_d / 4);
            float mx, l;
            const float4 o = reduce_warps(row, d4, true, sm[L::k_sink + row] * k_log2e, mx, l);
            const int hq = g * k_gqa + row;
            const float4 gl = __ldg(reinterpret_cast<const float4*>(
                p.proj + k_off_gate + hq * k_d + 4 * d4));
            store_gated_bf16x4(o, 1.0f / l, gl, p.out + hq * k_d + 4 * d4);
        }
        owner_writes();
        pdl_launch_dependents();
        return;
    }

    float* part = p.part + static_cast<std::size_t>(g * cs + rank) * k_gqa * k_pstr;
    for (int idx = tid; idx < k_gqa * (k_d / 4); idx += k_m1_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        float mx, l;
        const float4 o = reduce_warps(row, d4, false, k_neg_init, mx, l);
        __stcg(reinterpret_cast<float4*>(part + row * k_pstr) + d4, o);
        if (d4 == 0) __stcg(reinterpret_cast<float2*>(part + row * k_pstr + k_d), make_float2(mx, l));
    }

#if __CUDA_ARCH__ >= 900
    if (p.use_cluster) {
        asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        cluster_reduce_decode<k_gqa>(p.part, sm + L::k_sink, sm + L::k_gate, p.out, g, rank, cs, tid);
        if (owner) owner_writes();
        pdl_launch_dependents();
        return;
    }
#endif

    __shared__ uint32_t s_last;
    if (!split_barrier_last(p.counters + 1 + g, cs, tid, s_last)) {
        if (owner) owner_writes();
        return;
    }

    float* const w_merge = red_ml;
    if (warp < k_gqa) {
        const float* const src = p.part + static_cast<std::size_t>(g * cs) * k_gqa * k_pstr + warp * k_pstr;
        merge_split_weights<k_max_splits>(src, k_gqa * k_pstr, cs, lane, sm[L::k_sink + warp] * k_log2e,
                                          w_merge + warp * k_max_splits);
    }
    __syncthreads();

    if (tid < k_gqa * (k_d / 4)) {
        const int row = tid / (k_d / 4);
        const int d4 = tid % (k_d / 4);
        const float* const wr = w_merge + row * k_max_splits;
        const float* const src = p.part + static_cast<std::size_t>(g * cs) * k_gqa * k_pstr + row * k_pstr;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int q = 0; q < cs; ++q) {
            const float f = wr[q];
            const float4 a = __ldcg(reinterpret_cast<const float4*>(src + q * k_gqa * k_pstr) + d4);
            o.x = fmaf(a.x, f, o.x);
            o.y = fmaf(a.y, f, o.y);
            o.z = fmaf(a.z, f, o.z);
            o.w = fmaf(a.w, f, o.w);
        }
        const int hq = g * k_gqa + row;
        const float4 gl = __ldg(reinterpret_cast<const float4*>(
            p.proj + k_off_gate + hq * k_d + 4 * d4));
        store_gated_bf16x4(o, 1.0f, gl, p.out + hq * k_d + 4 * d4);
    }
    pdl_launch_dependents();
    if (owner) owner_writes();
}

template <bool Full, bool F8, l2::Evict Evict>
void launch_m1(const M1Params& p, bool use_cluster, bool use_pdl, cudaStream_t stream) {
    auto fn = decode_m1_kernel<Full, F8, Evict>;
    set_dynamic_smem_once(fn, M1Smem::k_bytes);
    if (use_cluster) set_non_portable_cluster_once(fn);
    cudaLaunchAttribute attrs[2]{};
    cudaLaunchConfig_t cfg =
        make_attn_launch_config(M1Smem::k_bytes, stream, attrs, p.cs, use_cluster, use_pdl);
    cfg.blockDim = dim3(k_m1_nt);
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, p));
}

}  // namespace

void decode_m1(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    const bool full = (args.window == 0);
    const bool fp8 = (args.format == kv::Format::fp8);
    const bool use_cluster = (paths.attn == gpu::AttnPath::cluster_reduce) && facts.has_clusters;
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;

    M1Params p{};
    const int cs =
        use_cluster ? k_cs : std::clamp(facts.sms > 0 ? ((facts.sms * 2) / k_hkv) : k_cs, k_cs, k_max_splits);
    fill_decode_base(p, args, full, cs, use_cluster);

    if (!full) {
        launch_m1<false, false, l2::Evict::none>(p, use_cluster, use_pdl, stream);
        return;
    }
    dispatch_bool(fp8, [&](auto fp8_c) {
        dispatch_bool(use_l2, [&](auto l2_c) {
            constexpr l2::Evict k_ev = decltype(l2_c)::value ? l2::Evict::first : l2::Evict::none;
            launch_m1<true, decltype(fp8_c)::value, k_ev>(p, use_cluster, use_pdl, stream);
        });
    });
}

}  // namespace seppia::kernels::attn::detail
