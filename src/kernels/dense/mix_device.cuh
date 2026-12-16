#pragma once

#include "kernels/dense/gate_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace seppia::kernels::dense::detail {

constexpr int k_ref_w = k_h / 4 / 32;
constexpr int k_mix_t_pf = k_ref_w * 32;
constexpr int k_mix_t_dec = 192;
constexpr int k_experts = 128;
constexpr int k_l2_nw = 9;
constexpr int k_l2_nt = 32 * k_l2_nw;
constexpr int k_l2_grps = k_l2_nt / 8;
static_assert(k_h % k_l2_nt == 0 && k_h / k_l2_nt == 8);
static_assert(k_ref_w % k_l2_nw == 0 && k_mix_t_pf == 576);

struct MixKernelArgs {
    const float* const* blocks;
    const float* base;
    const float* write;
    edit::Visit visit;
    float* partial;
    const float* queries;
    const float* norm_w;
    __nv_bfloat16* out_bf16;
    float* out_f32;
    __nv_bfloat16* new_bf16;
    int64_t new_bf16_stride;
    __nv_bfloat16* out_copy;
    int64_t out_copy_stride;
    MixRowCopy copies[2];
    int m;
    uint32_t zero_opaque;
};

struct RouterL2Args {
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    const float* bias;
    int* idx;
    float* wts;
    float* ws_logits;
    uint32_t zero_opaque;
};

template <int Red2Slots, int Red3Slots>
struct MixSmem {
    float red1[1];
    float red2[k_ref_w * Red2Slots];
    float red3[k_ref_w * Red3Slots];
};

struct RouterSmem {
    float red[k_l2_nw * 32];
    uint32_t s_last;
};

template <int M>
struct GateSmem {
    __align__(16) float gall[M][k_gate_rank];
    float red[k_l2_nw * 32];
    float s_rinv[M];
    uint32_t s_last;
};

__device__ __forceinline__ float4 u4_to_f4(uint4 u) {
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

// Explicit FMA order matches reference kernel rounding bit-for-bit on output RMS norms.
__device__ __forceinline__ float sumsq4(float4 a) {
    return __fmaf_rn(a.w, a.w, __fmaf_rn(a.z, a.z, __fmaf_rn(a.x, a.x, __fmul_rn(a.y, a.y))));
}

__device__ __forceinline__ float sumsq4_fma(float4 v) {
    return fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)));
}

__device__ __forceinline__ float4 scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

template <int Ns>
__device__ __forceinline__ void softmax_weights(const float* scores, const float (&rinv)[Ns],
                                                float (&pr)[Ns]) {
    constexpr float k_inv_sqrt_h = 1.0f / 48.0f;
    float lg[Ns];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < Ns; ++i) {
        lg[i] = scores[i] * rinv[i] * k_inv_sqrt_h;
        mx = fmaxf(mx, lg[i]);
    }
    float den = 0.0f;
#pragma unroll
    for (int i = 0; i < Ns; ++i) {
        lg[i] = expf(lg[i] - mx);
        den += lg[i];
    }
#pragma unroll
    for (int i = 0; i < Ns; ++i) pr[i] = lg[i] / den;
}

template <int Kw, int N>
__device__ __forceinline__ void mix_sum_part(float (&v)[N], float* scratch, int u) {
    constexpr int k_s = block_sum_slots<N>();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rw = (static_cast<int>(threadIdx.x) >> 5) + u * Kw;
    if constexpr (k_s == N) {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = group_reduce_sum<32>(v[i]);
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < N; ++i) scratch[rw * N + i] = v[i];
        }
    } else {
        scratch[rw * 32 + lane] = reduce_scatter<32, N>(v);
    }
}

template <int N>
__device__ __forceinline__ void mix_sum_total(float (&out)[N], const float* scratch) {
    constexpr int k_s = block_sum_slots<N>();
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float s = 0.0f;
    if (lane < N) {
#pragma unroll
        for (int w = 0; w < k_ref_w; ++w) s += scratch[w * k_s + lane];
    }
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = __shfl_sync(0xFFFFFFFFu, s, i);
}

template <int Threads, int Ns, int Q, bool HasCopies, bool HasEdit, bool HasOutBf16,
          bool WriteNormBf16, bool LaunchDep, bool LocalOut = false>
__device__ __forceinline__ void mix_token(const MixKernelArgs& a, int m, float* red1, float* red2,
                                          float* red3, __nv_bfloat16* norm_bf16_dst = nullptr,
                                          std::size_t norm_bf16_slab_stride = 0,
                                          int norm_bf16_max_q = Q, bool do_global = true,
                                          __nv_bfloat16* local_bf16 = nullptr,
                                          float* local_f32 = nullptr) {
    static_assert(Threads == 192 || Threads == 288);
    constexpr int k_w = Threads / 32;
    constexpr int k_v = k_ref_w / k_w;
    constexpr bool k_skip = (Ns == 1 && Q == 1);
    constexpr int k_nv = Ns + Q * Ns;
    constexpr bool k_prefetch_q = !k_skip && (Threads == 192 || Q == 1);
    constexpr bool k_prefetch_g = HasOutBf16 && (Threads == 192 || Q == 1);
    const int t = static_cast<int>(threadIdx.x);
    const std::size_t row = static_cast<std::size_t>(m) * k_h;
    auto ld4 = [](const float* p) { return *reinterpret_cast<const float4*>(p); };
    auto ldg4 = [](const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); };
    auto ch = [t](int u) { return 4 * (t + u * Threads); };

    const bool has_abl = HasEdit && a.visit.has_ablation() && a.visit.ablation_dir != nullptr;
    const bool has_det = HasEdit && has_abl && a.visit.ablation == edit::AblationKind::detected &&
                         a.visit.ablation_detector != nullptr;
    const bool has_steer = HasEdit && a.visit.has_steer();

    float4 s[Ns][k_v];
    float4 q[k_prefetch_q ? Q : 1][k_prefetch_q ? k_v : 1];
    float4 g4[k_prefetch_g ? Q : 1][k_prefetch_g ? k_v : 1];
    float4 r4[HasEdit ? k_v : 1];
    const float* bp[Ns > 1 ? Ns - 1 : 1];
#pragma unroll
    for (int i = 0; i < Ns - 1; ++i) bp[i] = a.blocks[i];

    float aw = 0.0f, ac = 0.0f, alo = 0.0f, atau = 0.0f;
#pragma unroll
    for (int u = 0; u < k_v; ++u) {
        if constexpr (k_prefetch_q) {
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                q[j][u] = ldg4(a.queries + static_cast<std::size_t>(j) * k_h + ch(u));
            }
        }
        if constexpr (HasEdit) {
            r4[u] = has_abl ? ldg4(a.visit.ablation_dir + ch(u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if constexpr (k_prefetch_g) {
            if (a.out_bf16) {
#pragma unroll
                for (int j = 0; j < Q; ++j) {
                    g4[j][u] = ldg4(a.norm_w + static_cast<std::size_t>(j) * k_h + ch(u));
                }
            }
        }
    }
    if constexpr (HasEdit) {
        if (has_abl) {
            const float4 ap = __ldg(reinterpret_cast<const float4*>(a.visit.ablation_params));
            aw = ap.x;
            ac = ap.y;
            alo = ap.z;
            atau = ap.w;
        }
    }

    pdl_wait_fenced(a.zero_opaque);
    if constexpr (LaunchDep) pdl_launch_dependents();

    constexpr int k_cpt = (Threads == 192) ? 2 : 1;
    uint4 cv[HasCopies ? 2 : 1][HasCopies ? k_cpt : 1];
    if constexpr (HasCopies) {
        if (do_global) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const MixRowCopy& cp = a.copies[c];
                if (!cp.dst) continue;
                const float* src = cp.src + m * cp.src_stride;
#pragma unroll
                for (int j = 0; j < k_cpt; ++j) {
                    if (t + j * Threads < cp.cols / 4) {
                        cv[c][j] = pdl_load_dep_u4(src + 4 * (t + j * Threads));
                    }
                }
            }
        }
    }

    float4 nw[k_v];
    float4 y[k_v];
#pragma unroll
    for (int u = 0; u < k_v; ++u) {
#pragma unroll
        for (int i = 0; i < Ns - 1; ++i) s[i][u] = ld4(bp[i] + row + ch(u));
        nw[u] = a.base ? ld4(a.base + row + ch(u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (a.write) y[u] = ld4(a.write + row + ch(u));
    }

    if constexpr (HasCopies) {
        if (do_global) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const MixRowCopy& cp = a.copies[c];
                if (!cp.dst) continue;
                const auto* src = reinterpret_cast<const float4*>(cp.src + m * cp.src_stride);
                auto* dst = reinterpret_cast<float4*>(cp.dst + m * cp.dst_stride);
#pragma unroll
                for (int j = 0; j < k_cpt; ++j) {
                    if (t + j * Threads < cp.cols / 4) {
                        *reinterpret_cast<uint4*>(dst + t + j * Threads) = cv[c][j];
                    }
                }
                for (int k = t + k_cpt * Threads; k < cp.cols / 4; k += Threads) dst[k] = src[k];
            }
        }
    }

    if (a.write) {
        if constexpr (HasEdit) {
            if (has_abl) {
                float coeff = 0.0f;
                if (has_det) {
#pragma unroll
                    for (int u = 0; u < k_v; ++u) {
                        const float4 dt = ldg4(a.visit.ablation_detector + ch(u));
                        float d[2] = {dot4(y[u], r4[u]), dot4(y[u], dt)};
                        mix_sum_part<k_w>(d, red1, u);
                    }
                    float d[2];
                    mix_sum_total<2>(d, red1);
                    coeff = (d[1] > atau) ? (aw * fmaxf(d[0] - ac, alo)) : 0.0f;
                } else {
#pragma unroll
                    for (int u = 0; u < k_v; ++u) {
                        float d[1] = {dot4(y[u], r4[u])};
                        mix_sum_part<k_w>(d, red1, u);
                    }
                    float d[1];
                    mix_sum_total<1>(d, red1);
                    coeff = aw * fmaxf(d[0] - ac, alo);
                }
#pragma unroll
                for (int u = 0; u < k_v; ++u) {
                    const float4 r = r4[u];
                    y[u] = make_float4(y[u].x - coeff * r.x, y[u].y - coeff * r.y,
                                       y[u].z - coeff * r.z, y[u].w - coeff * r.w);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            if (a.base) {
                nw[u] = make_float4(nw[u].x + y[u].x, nw[u].y + y[u].y,
                                    nw[u].z + y[u].z, nw[u].w + y[u].w);
            } else {
                nw[u] = y[u];
            }
        }
    }

    if constexpr (HasEdit) {
        if (has_steer) {
            const float sa = a.visit.steer_alpha;
#pragma unroll
            for (int u = 0; u < k_v; ++u) {
                const float4 st = ldg4(a.visit.steer_vec + ch(u));
                nw[u] = make_float4(nw[u].x + sa * st.x, nw[u].y + sa * st.y,
                                    nw[u].z + sa * st.z, nw[u].w + sa * st.w);
            }
        }
    }

    if (do_global) {
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            if (a.partial) *reinterpret_cast<float4*>(a.partial + row + ch(u)) = nw[u];
            if (a.new_bf16) store_bf16x4(a.new_bf16 + m * a.new_bf16_stride + ch(u), nw[u]);
        }
    }

    if constexpr (k_skip) {
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            float ss[1] = {sumsq4(nw[u])};
            mix_sum_part<k_w>(ss, red3, u);
        }
        float ss[1];
        mix_sum_total<1>(ss, red3);
        const float rinv = rsqrtf(ss[0] / k_h + k_eps);
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            if (do_global && a.out_f32) *reinterpret_cast<float4*>(a.out_f32 + row + ch(u)) = nw[u];
            if constexpr (LocalOut) {
                if (local_f32) *reinterpret_cast<float4*>(local_f32 + ch(u)) = nw[u];
            }
            if constexpr (HasOutBf16) {
                if (a.out_bf16) {
                    const float4 g =
                        k_prefetch_g ? g4[0][u] : ldg4(a.norm_w + ch(u));
                    const float4 n = scale4(nw[u], rinv);
                    const float4 o = make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w);
                    if (do_global) {
                        store_bf16x4(a.out_bf16 + row + ch(u), o);
                        if (a.out_copy) store_bf16x4(a.out_copy + m * a.out_copy_stride + ch(u), o);
                    }
                    if constexpr (LocalOut) {
                        if (local_bf16) store_bf16x4(local_bf16 + ch(u), o);
                    }
                }
            }
            if constexpr (WriteNormBf16) {
                const float4 n = scale4(nw[u], rinv);
                if constexpr (LocalOut) {
                    if (local_bf16) store_bf16x4(local_bf16 + ch(u), n);
                } else {
                    store_bf16x4(norm_bf16_dst + row + ch(u), n);
                }
            }
        }
        return;
    } else {
#pragma unroll
        for (int u = 0; u < k_v; ++u) {
            s[Ns - 1][u] = nw[u];
            float p[k_nv];
#pragma unroll
            for (int i = 0; i < Ns; ++i) p[i] = dot4(s[i][u], s[i][u]);
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                const float4 qj = k_prefetch_q
                                      ? q[j][u]
                                      : ldg4(a.queries + static_cast<std::size_t>(j) * k_h + ch(u));
#pragma unroll
                for (int i = 0; i < Ns; ++i) p[Ns + j * Ns + i] = dot4(qj, s[i][u]);
            }
            mix_sum_part<k_w>(p, red2, u);
        }
        float v[k_nv];
        mix_sum_total<k_nv>(v, red2);

        float rinv[Ns];
#pragma unroll
        for (int i = 0; i < Ns; ++i) {
            rinv[i] = rsqrtf(v[i] / k_h + k_eps);
#pragma unroll
            for (int u = 0; u < k_v; ++u) s[i][u] = scale4(s[i][u], rinv[i]);
        }
        {
            float4 mixed[Q][k_v];
#pragma unroll
            for (int j = 0; j < Q; ++j) {
                float pr[Ns];
                softmax_weights<Ns>(v + Ns + j * Ns, rinv, pr);
#pragma unroll
                for (int u = 0; u < k_v; ++u) {
                    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int i = 0; i < Ns; ++i) {
                        o = make_float4(o.x + pr[i] * s[i][u].x, o.y + pr[i] * s[i][u].y,
                                        o.z + pr[i] * s[i][u].z, o.w + pr[i] * s[i][u].w);
                    }
                    mixed[j][u] = o;
                }
            }
            if (do_global && a.out_f32) {
#pragma unroll
                for (int j = 0; j < Q; ++j) {
#pragma unroll
                    for (int u = 0; u < k_v; ++u) {
                        *reinterpret_cast<float4*>(a.out_f32 +
                                                   static_cast<std::size_t>(j) * a.m * k_h + row +
                                                   ch(u)) = mixed[j][u];
                    }
                }
            }
            if constexpr (LocalOut) {
                if (local_f32) {
#pragma unroll
                    for (int u = 0; u < k_v; ++u) {
                        *reinterpret_cast<float4*>(local_f32 + ch(u)) = mixed[0][u];
                    }
                }
            }
            if constexpr (HasOutBf16 || WriteNormBf16) {
                if constexpr (HasOutBf16 && !WriteNormBf16) {
                    if (!a.out_bf16) return;
                }
    #pragma unroll
                for (int u = 0; u < k_v; ++u) {
                    float p[Q];
    #pragma unroll
                    for (int j = 0; j < Q; ++j) p[j] = sumsq4(mixed[j][u]);
                    mix_sum_part<k_w>(p, red3, u);
                }
                float ms[Q];
                mix_sum_total<Q>(ms, red3);
    #pragma unroll
                for (int j = 0; j < Q; ++j) {
                    const float r = rsqrtf(ms[j] / k_h + k_eps);
                    if constexpr (HasOutBf16) {
#pragma unroll
                        for (int u = 0; u < k_v; ++u) {
                            const float4 g =
                                k_prefetch_g
                                    ? g4[j][u]
                                    : ldg4(a.norm_w + static_cast<std::size_t>(j) * k_h + ch(u));
                            const float4 n = scale4(mixed[j][u], r);
                            const float4 o = make_float4(n.x * g.x, n.y * g.y, n.z * g.z, n.w * g.w);
                            if (do_global) {
                                store_bf16x4(
                                    a.out_bf16 + static_cast<std::size_t>(j) * a.m * k_h + row + ch(u), o);
                                if (j == 0 && a.out_copy) {
                                    store_bf16x4(a.out_copy + m * a.out_copy_stride + ch(u), o);
                                }
                            }
                            if constexpr (LocalOut) {
                                if (j == 0 && local_bf16) store_bf16x4(local_bf16 + ch(u), o);
                            }
                        }
                    }
                    if constexpr (WriteNormBf16) {
                        if (j < norm_bf16_max_q) {
    #pragma unroll
                            for (int u = 0; u < k_v; ++u) {
                                const float4 n = scale4(mixed[j][u], r);
                                if constexpr (LocalOut) {
                                    if (j == 0 && local_bf16) store_bf16x4(local_bf16 + ch(u), n);
                                } else {
                                    store_bf16x4(norm_bf16_dst +
                                                     static_cast<std::size_t>(j) * norm_bf16_slab_stride +
                                                     row + ch(u),
                                                 n);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int Cl>
__host__ __device__ constexpr int router_counter_slot() noexcept {
    static_assert(Cl == 64 || Cl == 128);
    return (Cl == 128) ? 1 : 2;
}

template <int Cl>
__host__ __device__ constexpr int mix_router_counter_slot() noexcept {
    if constexpr (Cl == 128) return 5;
    return 33;
}

template <int B>
__device__ __forceinline__ bool barrier_arrive_mono(uint32_t* cnt, uint32_t& target) {
    static_assert((B & (B - 1)) == 0);
    __syncthreads();
    bool is_last = false;
    if (threadIdx.x == 0) {
        uint32_t ticket;
        // Release-acquire orders prior CTA writes and identifies the B-th arriver.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt)
                     : "memory");
        target = (ticket & ~static_cast<uint32_t>(B - 1)) + static_cast<uint32_t>(B);
        is_last = (ticket + 1u == target);
    }
    return is_last;
}

__device__ __forceinline__ void barrier_wait(uint32_t* cnt, uint32_t target) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        do {
            // Acquire scope orders subsequent cross-CTA reads after all arrivals.
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(cnt) : "memory");
        } while (static_cast<int32_t>(cur - target) < 0);
    }
    __syncthreads();
}

__device__ __forceinline__ void release_prod_counter(uint32_t* cnt_prod) {
    __syncthreads();
    if (threadIdx.x == 0) {
        // Release atomic flushes producer stores to L2 for downstream L2 consumer CTAs.
        asm volatile("atom.add.release.gpu.global.u32 _, [%0], 1;" :: "l"(cnt_prod) : "memory");
    }
}

__device__ __forceinline__ void round_bf16x8(float4 a, float4 b, float s, float (&out)[8]) {
    out[0] = round_bf16(a.x * s);
    out[1] = round_bf16(a.y * s);
    out[2] = round_bf16(a.z * s);
    out[3] = round_bf16(a.w * s);
    out[4] = round_bf16(b.x * s);
    out[5] = round_bf16(b.y * s);
    out[6] = round_bf16(b.z * s);
    out[7] = round_bf16(b.w * s);
}

__device__ __forceinline__ void wait_producers(uint32_t* cnt_prod, uint32_t expected) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        do {
            // Acquire scope makes all producer stores visible in L2 before consumer loads.
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(cnt_prod) : "memory");
        } while (cur < expected);
    }
    __syncthreads();
}

template <int Cl>
__device__ __forceinline__ bool arrive_last_cta_mono(uint32_t* cnt, uint32_t& s_last) {
    static_assert((Cl & (Cl - 1)) == 0);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t ticket;
        // Acquire-release atomic orders all prior ws_logits stores before last-CTA reads.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt)
                     : "memory");
        s_last = ((ticket & static_cast<uint32_t>(Cl - 1)) == static_cast<uint32_t>(Cl - 1)) ? 1u : 0u;
    }
    __syncthreads();
    return s_last != 0u;
}

__device__ __forceinline__ float dot_f32x8(const float (&a)[8], const float (&b)[8]) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s = fmaf(a[i], b[i], s);
    return s;
}

__device__ __forceinline__ float sum_l2_warps(const float* red, int slot, int stride = 32) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < k_l2_nw; ++w) s += red[w * stride + slot];
    return s;
}

template <int Rpc, l2::Evict Evict>
__device__ __forceinline__ void prefetch_router_weights(const __nv_bfloat16* w, int e0, int col,
                                                        uint64_t wpol, uint4 (&wv)[Rpc]) {
#pragma unroll
    for (int r = 0; r < Rpc; ++r) {
        wv[r] = l2::ld_stream_256b<Evict>(w + static_cast<std::size_t>(e0 + r) * k_h + col, wpol);
    }
}

template <int Cl, int M, bool UseCgX>
__device__ __forceinline__ void router_dot_finish(const RouterL2Args& rt, int rank,
                                                  const __nv_bfloat16* x_src,
                                                  const uint4 (&wv)[k_experts / Cl], float* red,
                                                  uint32_t* cnt_rt, uint32_t& s_last,
                                                  uint32_t* cnt_prod_to_reset) {
    constexpr int k_rpc = k_experts / Cl;
    constexpr int k_n = k_rpc * M;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int col = t * 8;
    const int e0 = rank * k_rpc;

    float acc[k_n];
    if constexpr (M == 1) {
        const auto* xp = reinterpret_cast<const uint4*>(x_src + col);
        const uint4 xv = UseCgX ? __ldcg(xp) : *xp;
        float xf[8];
        unpack_bf16x8(xv, xf);
#pragma unroll
        for (int r = 0; r < k_rpc; ++r) {
            float wf[8];
            unpack_bf16x8(wv[r], wf);
            acc[r] = dot_f32x8(wf, xf);
        }
    } else {
#pragma unroll
        for (int r = 0; r < k_rpc; ++r) {
            float wf[8];
            unpack_bf16x8(wv[r], wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const auto* xp =
                    reinterpret_cast<const uint4*>(x_src + static_cast<std::size_t>(m) * k_h + col);
                const uint4 xv = UseCgX ? __ldcg(xp) : *xp;
                float xf[8];
                unpack_bf16x8(xv, xf);
                acc[r * M + m] = dot_f32x8(wf, xf);
            }
        }
    }

    reduce_to_smem<k_n>(acc, red, warp, lane);
    if (t < k_n) {
        const int r = t / M;
        const int m = t % M;
        __stcg(rt.ws_logits + m * k_experts + e0 + r, sum_l2_warps(red, t));
    }

    if (!arrive_last_cta_mono<Cl>(cnt_rt, s_last)) return;
    if (cnt_prod_to_reset && t == 0) *cnt_prod_to_reset = 0u;
    pdl_launch_dependents();

    if (warp < M) {
        warp_select_top8<true>(warp, rt.ws_logits + warp * k_experts, rt.bias, rt.idx, rt.wts);
    }
}

inline bool has_visit_edit(const edit::Visit& v) noexcept {
    return (v.has_ablation() && v.ablation_dir != nullptr) || v.has_steer();
}

inline bool is_fast_m(int m) noexcept {
    return m == 1 || m == 2 || m == 4 || m == 6 || m == 8;
}

inline RouterL2Args make_router_l2_args(const Router& args) {
    RouterL2Args rt{};
    rt.x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    rt.w = static_cast<const __nv_bfloat16*>(args.w_bf16);
    rt.bias = args.bias;
    rt.idx = args.idx;
    rt.wts = args.wts;
    rt.ws_logits = static_cast<float*>(args.workspace.scratch);
    rt.zero_opaque = 0u;
    return rt;
}

template <class Fn>
void dispatch_ns(int ns, const char* err, Fn&& fn) {
    dispatch_m<1, 6>(ns, err, std::forward<Fn>(fn));
}

template <class Fn>
void dispatch_fast_m(int m, Fn&& fn) {
    switch (m) {
        case 1: fn(std::integral_constant<int, 1>{}); break;
        case 2: fn(std::integral_constant<int, 2>{}); break;
        case 4: fn(std::integral_constant<int, 4>{}); break;
        case 6: fn(std::integral_constant<int, 6>{}); break;
        case 8: fn(std::integral_constant<int, 8>{}); break;
        default: break;
    }
}

MixKernelArgs validate_mix_args(const Mix& p);

}  // namespace seppia::kernels::dense::detail
