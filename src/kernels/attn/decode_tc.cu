#include "kernels/attn/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_od = k_d / k_cs;

struct TcParams : DecodeBaseParams {
    int proj_cols;
    const uint8_t* tree_mask;
    const int8_t* pos_delta;
};

template <int M, bool F8>
struct TcSmem {
    static constexpr int k_rows = k_gqa * M;
    static constexpr int k_q = 0;
    static constexpr int k_qs = k_q + M * k_gqa * k_d;
    static constexpr int k_rel = k_qs + k_gqa * k_d;
    static constexpr int k_rs = k_rel + M * k_gqa * k_rel_dim;
    static constexpr int k_st = k_rs + k_gqa * k_rel_dim;
    static constexpr int k_x = k_st + 3 * 2 * k_d;
    static constexpr int k_w = k_x + M * 2 * k_d;
    static constexpr int k_dyn = k_w + 2 * k_d * 4;
    static constexpr int k_nkf = k_dyn + M * 2 * 4;
    static constexpr int k_stage_end = k_nkf + 2 * M * k_d;

    static constexpr int k_merge_end = k_nw * k_gqa * k_d + k_nw * k_gqa * 2;
    static constexpr int k_union_end = k_stage_end > k_merge_end ? k_stage_end : k_merge_end;

    static constexpr int k_kt = F8 ? 64 : 32;
    static constexpr int k_kvs = (k_union_end + 3) & ~3;
    static constexpr int k_kps = k_kvs + 2 * k_kt * 2 * k_d * (F8 ? 1 : 2) / 4;
    static constexpr int k_srp = k_kps + (!F8 ? 2 * k_kt : 0);
    static constexpr int k_tile_end = k_srp + (!F8 ? 2 * k_rel_dim * (k_kt + k_max_decode_m) : 0);

    static constexpr int k_gate = (k_tile_end + 3) & ~3;
    static constexpr int k_sink = k_gate + k_rows * k_od;
    static constexpr int k_nkv = (k_sink + k_rows + 3) & ~3;
    static constexpr int k_relp0 = k_nkv + M * k_d;
    static constexpr int k_nst = k_relp0 + k_rel_dim * 8;

    static constexpr int k_nrp = ((k_rows + 7) / 8) * 8;
    static constexpr int k_qb = k_nst + 3 * 2 * k_d;
    static constexpr int k_reld = k_qb + k_nrp * k_d / 2;
    static constexpr int k_pstride = k_kt + 8;
    static constexpr int k_ps = k_reld + k_nrp * k_rel_dim;
    static constexpr int k_itm = k_ps + k_nrp * k_pstride;
    static constexpr int k_rf = k_itm + 2 * (k_kt / 16) * k_nrp;
    static constexpr int k_rs3 = k_rf + (k_kt / 16) * k_nrp;
    static constexpr int k_end = k_rs3 + 3 * k_nrp;
    static constexpr std::size_t k_bytes = static_cast<std::size_t>(k_end) * sizeof(float);
};

__device__ __forceinline__ uint32_t clamped_half2(float a, float b) {
    a = fabsf(a) <= 65504.0f ? a : 0.0f;
    b = fabsf(b) <= 65504.0f ? b : 0.0f;
    return pack_f16x2(a, b);
}

__device__ __forceinline__ uint32_t bf16x2_to_clamped_half2(uint32_t w) {
    return clamped_half2(bf16_lo_to_f32(w), bf16_hi_to_f32(w));
}

constexpr int tc_min_blocks(bool full) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    return full ? 1 : 2;
#else
    (void)full;
    return 2;
#endif
}

template <int M, bool Full, bool F8, int Scs, l2::Evict Evict, bool Tree>
__global__ void __launch_bounds__(k_nt, tc_min_blocks(Full)) decode_tc_kernel(const TcParams p) {
    static_assert(M >= 2 && M <= k_max_decode_m);
    static_assert(Full || !F8);
    using CacheT = std::conditional_t<F8, __nv_fp8_storage_t, __nv_bfloat16>;
    using L = TcSmem<M, F8>;
    constexpr int k_rows = L::k_rows;
    constexpr int k_kt = L::k_kt;
    constexpr int k_ne = k_kt + M - 1;
    constexpr int k_nrp = L::k_nrp;
    constexpr int k_ntn = k_nrp / 8;
    constexpr int k_km = k_kt / 16;
    constexpr int k_pstride = L::k_pstride;

    extern __shared__ __align__(16) float sm[];
    auto* s_nkv = reinterpret_cast<__nv_bfloat16(*)[M][k_d]>(sm + L::k_nkv);

    const int g = blockIdx.y;
    const int rank = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int c = lane & 15;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int p0 = static_cast<int>(pdl_load_dep_i64(p.pos));
    if (Full && p0 + M > p.cap) return;
    const int l_old = Full ? p0 : (p0 < k_window ? p0 : k_window);
    const int cs_grid = Full ? p.cs : Scs;
    const int ntiles = (l_old + k_kt - 1) / k_kt;
    const int cs = p.use_cluster ? cs_grid : max(1, min(cs_grid, ntiles <= 2 ? 1 : ntiles));
    if (rank >= cs) return;
    const bool owner = (rank == 0);
    const int tile_rank = (cs > 1) ? (cs - 1 - rank) : 0;
    const int proj_cols = p.proj_cols;
    auto* const kc = static_cast<CacheT*>(p.k_cache);
    auto* const vc = static_cast<CacheT*>(p.v_cache);
    const uint64_t kvpol = l2::policy<Evict>();

    stage_decode_weights<Full>(p, g, tid, owner, sm + L::k_qs, sm + L::k_rs, sm + L::k_w);
    if (owner) {
        for (int i = tid; i < k_rel_dim * 2; i += k_nt) {
            cp_async_ca16(sm + L::k_relp0 + 4 * i, p.rel_proj + (i / 2) * k_rel_extent + 4 * (i % 2));
        }
    }

    auto* kvs = reinterpret_cast<__nv_bfloat16*>(sm + L::k_kvs);
    const auto* qb = reinterpret_cast<const __nv_bfloat16*>(sm + L::k_qb);
    int* kps = reinterpret_cast<int*>(sm + L::k_kps);
    float* srp = sm + L::k_srp;
    auto* ps = reinterpret_cast<__half*>(sm + L::k_ps);

    auto kv_off = [&](int st, int key, int kv, int ch) {
        return ((st * k_kt + key) * 2 + kv) * k_d + ((ch ^ (key & 7)) * 8);
    };
    auto dbase_of = [&](int base) {
        return Full ? (p0 - (base + k_kt - 1)) : (1 + ((p0 - 1 - (base + k_kt - 1)) & (k_window - 1)));
    };
    auto issue_bf16 = [&](int st, int base) {
        for (int i = tid; i < k_kt * 2 * (k_d / 8); i += k_nt) {
            const int key = i / (2 * (k_d / 8));
            const int kv = (i / (k_d / 8)) % 2;
            const int ch = i % (k_d / 8);
            const int j = base + key;
            const bool ok = j < l_old;
            l2::cp_async16<Evict>(
                kvs + kv_off(st, key, kv, ch),
                (kv ? vc : kc) + (static_cast<std::size_t>(ok ? j : 0) * k_hkv + g) * k_d + ch * 8,
                ok ? 16 : 0, kvpol);
        }
        if constexpr (!Full) {
            for (int i = tid; i < k_kt; i += k_nt) {
                const bool ok = (base + i) < l_old;
                cp_async4_z(kps + st * k_kt + i, p.kpos + (ok ? (base + i) : 0), ok);
            }
        }
        const int dbase = dbase_of(base);
        if (dbase < k_rel_extent) {
            for (int i = tid; i < k_rel_dim * k_ne; i += k_nt) {
                const int c2 = i / k_ne;
                const int e = i % k_ne;
                const int d = dbase + e;
                const bool ok = d >= 0 && d < k_rel_extent;
                cp_async4_z(srp + (st * k_rel_dim + c2) * (k_kt + k_max_decode_m) + e,
                         p.rel_proj + c2 * k_rel_extent + (ok ? d : 0), ok);
            }
        }
        cp_async_commit();
    };

    constexpr int k_nraw = 2;
    constexpr int k_rawb = k_kt * 2 * k_d;
    static_assert(!F8 || (k_nraw * k_rawb <= 2 * k_kt * 2 * k_d && k_kt * k_d * 2 <= L::k_union_end * 4));
    char* const raw = reinterpret_cast<char*>(sm + L::k_kvs);
    auto* const wv = reinterpret_cast<__half*>(sm);
    constexpr int k_raw_per_thread = k_kt * 2 * (k_d / 16) / k_nt;
    static_assert(!F8 || k_raw_per_thread * k_nt == k_kt * 2 * (k_d / 16));
    const int rkey0 = tid / (2 * (k_d / 16));
    const int rkv = (tid / (k_d / 16)) % 2;
    const int rch = tid % (k_d / 16);
    const CacheT* const rrow0 = (rkv ? vc : kc) + static_cast<std::size_t>(g) * k_d + rch * 16;
    const int rdst = rkv * k_kt * k_d + rkey0 * k_d + (rkv ? rch : (rch ^ (rkey0 & 7))) * 16;

    auto issue_raw = [&](int t) {
        const int base = tile_rank * k_kt + t * cs * k_kt;
        if (base < l_old) {
            char* const dst = raw + (t % k_nraw) * k_rawb + rdst;
#pragma unroll
            for (int n = 0; n < k_raw_per_thread; ++n) {
                const int j = base + rkey0 + 16 * n;
                const bool ok = j < l_old;
                l2::cp_async16<Evict>(dst + 16 * n * k_d,
                                      rrow0 + static_cast<std::size_t>(ok ? j : 0) * k_hkv * k_d,
                                      ok ? 16 : 0, kvpol);
            }
        }
        cp_async_commit();
    };

    pdl_wait_fenced(p.zero_opaque);

    stage_decode_inputs<M, Full>(p, proj_cols, g, tid, owner, sm + L::k_q, sm + L::k_rel,
                                 sm + L::k_sink, sm + L::k_st, sm + L::k_x, sm + L::k_dyn);
#if __CUDA_ARCH__ >= 900
    if (p.use_cluster) {
        for (int i = tid; i < k_rows * k_od / 4; i += k_nt) {
            const int row = i / (k_od / 4);
            const int part_i = i % (k_od / 4);
            cp_async_ca16(sm + L::k_gate + 4 * i,
                    p.proj + static_cast<std::size_t>(row / k_gqa) * proj_cols + k_off_gate +
                        (g * k_gqa + row % k_gqa) * k_d + rank * k_od + 4 * part_i);
        }
    }
#endif

    if constexpr (F8) {
        cp_async_commit();
#pragma unroll 1
        for (int t = 0; t < k_nraw; ++t) issue_raw(t);
        cp_async_wait<k_nraw>();
        __syncthreads();
    } else {
        cp_async_wait_all();
        __syncthreads();
        if (tile_rank * k_kt < l_old) issue_bf16(0, tile_rank * k_kt);
    }

    const TreePack tree = TreePack::load<M, Tree>(p.tree_mask, p.pos_delta);
    auto tau_of = [&](int t) { return log_scale_tau(p0 + tree.delta<Tree>(t), p.log_scaling != 0); };
#pragma unroll
    for (int k = 0; k < (k_rows + 7) / 8; ++k) {
        const int rq = warp + 8 * k;
        const int row = min(rq, k_rows - 1);
        const int i = row % k_gqa;
        float x[4];
        q_post(x, reinterpret_cast<const float4*>(sm + L::k_q + row * k_d)[lane],
               reinterpret_cast<const float4*>(sm + L::k_qs + i * k_d)[lane],
               tau_of(row / k_gqa), p.log_scaling != 0);
        if (rq < k_rows) {
            auto* qbw = reinterpret_cast<__nv_bfloat16*>(sm + L::k_qb);
            reinterpret_cast<uint2*>(qbw + row * k_d + (((lane >> 1) ^ (row & 7)) * 8) +
                                     (lane & 1) * 4)[0] =
                make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
        }
    }
#pragma unroll
    for (int k = 0; k < (k_rows + 15) / 16; ++k) {
        const int rr = warp * 2 + half + 16 * k;
        const int row = min(rr, k_rows - 1);
        const int i = row % k_gqa;
        const float y = rel_post(sm[L::k_rel + row * k_rel_dim + c] * sm[L::k_rs + i * k_rel_dim + c],
                                 tau_of(row / k_gqa), p.log_scaling != 0);
        if (rr < k_rows) sm[L::k_reld + row * k_rel_dim + c] = y;
    }
    for (int i = tid; i < (k_nrp - k_rows) * k_d / 2; i += k_nt) sm[L::k_qb + k_rows * k_d / 2 + i] = 0.0f;
    for (int i = tid; i < (k_nrp - k_rows) * k_rel_dim; i += k_nt) sm[L::k_reld + k_rows * k_rel_dim + i] = 0.0f;
    if (owner) {
        if constexpr (Tree) {
            owner_conv_tree<M, Full>(sm + L::k_st, sm + L::k_x, sm + L::k_w, sm + L::k_dyn,
                                     sm + L::k_nkf, tid, tree.mask_bits);
        } else {
            owner_conv<M, Full>(sm + L::k_st, sm + L::k_x, sm + L::k_w, sm + L::k_dyn,
                                sm + L::k_nkf, sm + L::k_nst, tid);
        }
    }
    __syncthreads();

    if (owner) {
        float* nkf = sm + L::k_nkf;
        for (int pr = warp; pr < 2 * M; pr += k_nw) {
            const int kv = pr / M;
            const int m = pr % M;
            const float4 x = reinterpret_cast<const float4*>(nkf + pr * k_d)[lane];
            const float ss = warp_reduce_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
            const float f = kv_norm_factor(ss, kv == 1);
            float y[4] = {x.x * f, x.y * f, x.z * f, x.w * f};
            if constexpr (F8) {
#pragma unroll
                for (int e = 0; e < 4; ++e) y[e] = fp8x::e4m3_round(round_bf16(y[e]));
            }
            reinterpret_cast<uint2*>(&s_nkv[kv][m][0])[lane] =
                make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
        }
        __syncthreads();
    }

    // Matches issue_bf16's tid->(key,kv,ch) mapping so cp_async_wait<0>() needs no __syncthreads() before convert_v.
    auto convert_v = [&](int st) {
        for (int i = tid; i < k_kt * 2 * (k_d / 8); i += k_nt) {
            const int key = i / (2 * (k_d / 8));
            const int kv = (i / (k_d / 8)) % 2;
            const int ch = i % (k_d / 8);
            if (kv) {
                auto* q = reinterpret_cast<uint4*>(kvs + kv_off(st, key, 1, ch));
                const uint4 u = *q;
                *q = make_uint4(bf16x2_to_clamped_half2(u.x), bf16x2_to_clamped_half2(u.y),
                                bf16x2_to_clamped_half2(u.z), bf16x2_to_clamped_half2(u.w));
            }
        }
    };
    auto roff = [](int key, int ch8) { return key * k_d + ((ch8 ^ (key & 7)) * 8); };
    auto expand_v = [&](int slot) {
        constexpr int k_nch = k_kt * (k_d / 16) / k_nt;
        static_assert(k_nch * k_nt == k_kt * (k_d / 16));
#pragma unroll
        for (int n = 0; n < k_nch; ++n) {
            const int i = tid + n * k_nt;
            const int key = i / (k_d / 16);
            const int ch = i % (k_d / 16);
            const uint4 r = *reinterpret_cast<const uint4*>(
                raw + slot * k_rawb + k_kt * k_d + key * k_d + ch * 16);
            const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t o[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t pr = (w[2 * h + e / 2] >> (16 * (e % 2))) & 0xFFFFu;
#if __CUDA_ARCH__ >= 890
                    const float2 f = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(pr));
                    o[e] = clamped_half2(f.x, f.y);
#else
                    o[e] = fp8x::e4m3x2_to_f16x2(pr);
#endif
                }
                *reinterpret_cast<uint4*>(wv + roff(key, 2 * ch + h)) =
                    make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
    };

    float oacc[k_ntn][4];
#pragma unroll
    for (int n = 0; n < k_ntn; ++n)
#pragma unroll
        for (int v = 0; v < 4; ++v) oacc[n][v] = 0.0f;
    float* const rf = sm + L::k_rf;
    float* const rsc = sm + L::k_rs3;
    float* const rmax = rsc + k_nrp;
    float* const rsum = rmax + k_nrp;
    for (int r = tid; r < k_nrp; r += k_nt) {
        rmax[r] = k_neg_init;
        rsum[r] = 0.0f;
    }
    auto* itm = reinterpret_cast<float2*>(sm + L::k_itm);

    auto consume = [&](auto kaddr, auto vaddr, auto kraw_t, const char* kraw, int st, int base,
                       bool is_new, auto&& mid) {
        constexpr bool k_raw = decltype(kraw_t)::value;
        const int nk = is_new ? 1 : k_km;
        constexpr int k_npw = (k_ntn + k_nw / k_km - 1) / (k_nw / k_km);
        const int km = warp % nk;
        const int nn0 = warp / nk;
        const int nstep = k_nw / nk;
        float a4[k_npw][4];
#pragma unroll
        for (int j = 0; j < k_npw; ++j) a4[j][0] = a4[j][1] = a4[j][2] = a4[j][3] = 0.0f;
        if (nn0 < k_ntn) {
#pragma unroll
            for (int ks = 0; ks < k_d / 16; ++ks) {
                uint32_t af[4];
                if constexpr (k_raw) {
                    const int key = km * 16 + gid;
                    const char* kr = kraw + key * k_d + ((ks ^ (key & 7)) * 16) + 4 * t4;
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(kr);
                    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(kr + 8 * k_d);
                    af[0] = fp8x::e4m3x2_to_bf16x2(u0);
                    af[1] = fp8x::e4m3x2_to_bf16x2(u1);
                    af[2] = fp8x::e4m3x2_to_bf16x2(u0 >> 16);
                    af[3] = fp8x::e4m3x2_to_bf16x2(u1 >> 16);
                } else {
                    const int q = lane >> 3;
                    const int key = km * 16 + (q & 1) * 8 + (lane & 7);
                    ldmatrix_x4(af, kaddr(key, ks * 2 + (q >> 1)));
                }
#pragma unroll
                for (int j = 0; j < k_npw; ++j) {
                    const int nn = nn0 + j * nstep;
                    if (nn < k_ntn) {
                        uint32_t bfr[2];
                        if constexpr (k_raw) {
                            const int row = nn * 8 + gid;
                            const int ch = 2 * ks + (t4 >> 1);
                            const uint2 q2 = *reinterpret_cast<const uint2*>(
                                qb + row * k_d + ((ch ^ (row & 7)) * 8) + (t4 & 1) * 4);
                            bfr[0] = q2.x;
                            bfr[1] = q2.y;
                        } else {
                            const int row = nn * 8 + (lane & 7);
                            const int ch = ks * 2 + ((lane >> 3) & 1);
                            ldmatrix_x2(bfr, qb + row * k_d + ((ch ^ (row & 7)) * 8));
                        }
                        mma_m16n8k16_bf16(a4[j], af, bfr);
                    }
                }
            }
        }
#pragma unroll
        for (int jt = 0; jt < k_npw; ++jt) {
            const int nn = nn0 + jt * nstep;
            const int r0 = nn * 8 + 2 * t4;
            if (nn >= k_ntn) break;
            const int dbase = dbase_of(base);
            const bool staged = !F8 && !is_new && dbase < k_rel_extent;
            float sv[4];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int key = km * 16 + gid + (v >> 1) * 8;
                const int row = r0 + (v & 1);
                const int t = row / k_gqa;
                const int j = base + key;
                int d;
                bool ok;
                if constexpr (Tree) {
                    const int dt = tree.delta<Tree>(t);
                    if (is_new) {
                        const bool valid_key = (key < M);
                        d = valid_key ? (dt - tree.delta<Tree>(key)) : -1;
                        ok = row < k_rows && valid_key &&
                             (((tree.mask(t) >> key) & 1u) != 0u) && d >= 0;
                    } else {
                        const int kp = j < l_old ? (Full ? j : kps[st * k_kt + key]) : -1;
                        d = p0 + dt - kp;
                        ok = row < k_rows && kp >= 0 && d >= 0 && kp < p0 &&
                             (Full || d < k_window);
                    }
                } else {
                    const int kp = is_new ? (key < M ? p0 + key : -1)
                                          : (j < l_old ? (Full ? j : kps[st * k_kt + key]) : -1);
                    d = p0 + t - kp;
                    ok = row < k_rows && kp >= 0 && d >= 0 &&
                         (is_new || (kp < p0 && (Full || d < k_window)));
                }
                float s = a4[jt][v] * k_q_scale;
                if (ok && d < k_rel_extent) {
                    const float* rl = sm + L::k_reld + row * k_rel_dim;
                    const int e = d - dbase;
                    float b = 0.0f;
                    if (is_new && (!Tree || d < 8)) {
#pragma unroll
                        for (int k = 0; k < k_rel_dim; ++k) b = fmaf(rl[k], sm[L::k_relp0 + k * 8 + d], b);
                    } else if (staged && e >= 0 && e < k_ne) {
#pragma unroll
                        for (int k = 0; k < k_rel_dim; ++k) {
                            b = fmaf(rl[k], srp[(st * k_rel_dim + k) * (k_kt + k_max_decode_m) + e], b);
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < k_rel_dim; ++k) {
                            b = fmaf(rl[k], __ldg(p.rel_proj + k * k_rel_extent + d), b);
                        }
                    }
                    s = fmaf(round_bf16(b), k_log2e, s);
                }
                sv[v] = ok ? s : -INFINITY;
            }
            float mx0 = fmaxf(sv[0], sv[2]);
            float mx1 = fmaxf(sv[1], sv[3]);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, o));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, o));
            }
            mx0 = fmaxf(mx0, k_neg_init);
            mx1 = fmaxf(mx1, k_neg_init);
            float s0 = 0.0f;
            float s1 = 0.0f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int key = km * 16 + gid + (v >> 1) * 8;
                const int row = r0 + (v & 1);
                const float pf = ex2_approx_ftz(sv[v] - ((v & 1) ? mx1 : mx0));
                const __half h = __float2half_rn(pf);
                ps[row * k_pstride + key] = h;
                ps[(k_nrp + row) * k_pstride + key] = __float2half_rn(pf - __half2float(h));
                ((v & 1) ? s1 : s0) += pf;
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, o);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, o);
            }
            if (gid == 0) {
                itm[km * k_nrp + r0] = make_float2(mx0, s0);
                itm[km * k_nrp + r0 + 1] = make_float2(mx1, s1);
            }
        }
        __syncthreads();
        if (tid < k_nrp) {
            const int r = tid;
            float2 it[k_km];
            float mn = rmax[r];
#pragma unroll
            for (int k = 0; k < k_km; ++k) {
                it[k] = k < nk ? itm[k * k_nrp + r] : make_float2(k_neg_init, 0.0f);
                mn = fmaxf(mn, it[k].x);
            }
            const float sc = ex2_approx_ftz(rmax[r] - mn);
            float l = rsum[r] * sc;
#pragma unroll
            for (int k = 0; k < k_km; ++k) {
                const float fk = ex2_approx_ftz(it[k].x - mn);
                rf[k * k_nrp + r] = fk;
                l += it[k].y * fk;
            }
            rsc[r] = sc;
            rmax[r] = mn;
            rsum[r] = l;
        }
        mid();
        __syncthreads();
#pragma unroll
        for (int n = 0; n < k_ntn; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float sc = rsc[n * 8 + 2 * t4 + h];
                oacc[n][h] *= sc;
                oacc[n][h + 2] *= sc;
            }
#pragma unroll
        for (int ks = 0; ks < k_km; ++ks) {
            if (ks >= nk) break;
            uint32_t af[4];
            {
                const int q = lane >> 3;
                const int key = ks * 16 + (q >> 1) * 8 + (lane & 7);
                ldmatrix_x4_trans(af, vaddr(key, warp * 2 + (q & 1)));
            }
#pragma unroll
            for (int n = 0; n < k_ntn; ++n) {
                uint32_t bfr[2];
                float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const __half* pr = ps + (n * 8 + (lane & 7)) * k_pstride + ks * 16 + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(bfr, pr);
                mma_m16n8k16_f16(t, af, bfr);
                ldmatrix_x2(bfr, pr + k_nrp * k_pstride);
                mma_m16n8k16_f16(t, af, bfr);
                const float2 fw = *reinterpret_cast<const float2*>(rf + ks * k_nrp + n * 8 + 2 * t4);
#pragma unroll
                for (int v = 0; v < 4; ++v) oacc[n][v] = fmaf((v & 1) ? fw.y : fw.x, t[v], oacc[n][v]);
            }
        }
    };

    auto nothing = [] {};
    if (owner) {
        for (int i = tid; i < 16 * 2 * (k_d / 8); i += k_nt) {
            const int key = i / (2 * (k_d / 8));
            const int kv = (i / (k_d / 8)) % 2;
            const int ch = i % (k_d / 8);
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (key < M) u = reinterpret_cast<const uint4*>(&s_nkv[kv][key][0])[ch];
            if (kv) {
                u = make_uint4(bf16x2_to_clamped_half2(u.x), bf16x2_to_clamped_half2(u.y),
                               bf16x2_to_clamped_half2(u.z), bf16x2_to_clamped_half2(u.w));
            }
            uint4* dst = F8 ? reinterpret_cast<uint4*>(wv + (kv ? 0 : 32 * k_d) + roff(key, ch))
                            : reinterpret_cast<uint4*>(kvs + kv_off(1, key, kv, ch));
            *dst = u;
        }
        __syncthreads();
        if constexpr (F8) {
            consume([&](int key, int ch) { return reinterpret_cast<const __nv_bfloat16*>(wv + 32 * k_d + roff(key, ch)); },
                    [&](int key, int ch) { return wv + roff(key, ch); }, std::false_type{}, nullptr,
                    0, 0, true, nothing);
        } else {
            consume([&](int key, int ch) { return kvs + kv_off(1, key, 0, ch); },
                    [&](int key, int ch) { return kvs + kv_off(1, key, 1, ch); }, std::false_type{},
                    nullptr, 1, 0, true, nothing);
        }
    }

    if constexpr (F8) {
        int t = 0;
        for (int base = tile_rank * k_kt; base < l_old; base += cs * k_kt, ++t) {
            cp_async_wait<k_nraw - 1>();
            __syncthreads();
            expand_v(t % k_nraw);
            __syncthreads();
            consume([&](int key, int ch) { return kvs + kv_off(0, key, 0, ch); },
                    [&](int key, int ch) { return wv + roff(key, ch); }, std::true_type{},
                    raw + (t % k_nraw) * k_rawb, 0, base, false, [&] { issue_raw(t + k_nraw); });
        }
    } else {
        int st = 0;
        for (int base = tile_rank * k_kt; base < l_old; base += cs * k_kt, st ^= 1) {
            cp_async_wait<0>();
            convert_v(st);
            __syncthreads();
            if (base + cs * k_kt < l_old) issue_bf16(st ^ 1, base + cs * k_kt);
            consume([&](int key, int ch) { return kvs + kv_off(st, key, 0, ch); },
                    [&](int key, int ch) { return kvs + kv_off(st, key, 1, ch); },
                    std::false_type{}, nullptr, st, base, false, nothing);
        }
    }

    auto owner_writes = [&](bool write_rows) {
        if (write_rows) write_new_kv_rows<M, Full, F8, k_nt>(s_nkv, kc, vc, g, p0, tid);
        if constexpr (!Tree) store_conv_state(sm + L::k_nst, p.conv_k, p.conv_v, g, tid);
    };
    auto commit_ring_kpos = [&]() {
        __threadfence();
        if (atomic_add_acq_rel(p.counters, 1u) == static_cast<uint32_t>(k_hkv - 1)) {
            __threadfence();
            for (int m = 0; m < M; ++m) p.kpos[(p0 + m) & (k_window - 1)] = p0 + m;
            p.counters[0] = 0u;
        }
    };

    if (cs == 1) {
#pragma unroll
        for (int n = 0; n < k_ntn; ++n) {
            const int r0 = n * 8 + 2 * t4;
            float f0 = 0.0f, l0 = 1.0f, f1 = 0.0f, l1 = 1.0f;
            if (r0 < k_rows) {
                const float sink0 = sm[L::k_sink + r0] * k_log2e;
                const float mx0 = fmaxf(sink0, rmax[r0]);
                f0 = ex2_approx_ftz(rmax[r0] - mx0);
                l0 = ex2_approx_ftz(sink0 - mx0) + rsum[r0] * f0;
            }
            if (r0 + 1 < k_rows) {
                const float sink1 = sm[L::k_sink + r0 + 1] * k_log2e;
                const float mx1 = fmaxf(sink1, rmax[r0 + 1]);
                f1 = ex2_approx_ftz(rmax[r0 + 1] - mx1);
                l1 = ex2_approx_ftz(sink1 - mx1) + rsum[r0 + 1] * f1;
            }
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int row = r0 + (v & 1);
                const int dim = warp * 16 + gid + (v >> 1) * 8;
                if (row < k_rows) {
                    const float gl = __ldcg(
                        p.proj + static_cast<std::size_t>(row / k_gqa) * proj_cols + k_off_gate +
                        (g * k_gqa + row % k_gqa) * k_d + dim);
                    const float gate = sigmoid_fast(gl);
                    const float a = oacc[n][v] * ((v & 1) ? f1 : f0);
                    const float l = (v & 1) ? l1 : l0;
                    p.out[static_cast<std::size_t>(row / k_gqa) * k_hq * k_d +
                          (g * k_gqa + row % k_gqa) * k_d + dim] =
                        __float2bfloat16_rn(round_bf16(a / l) * gate);
                }
            }
        }
        __syncthreads();
        owner_writes(true);
        if constexpr (!Full) {
            if (p0 + M <= k_window) {
                if (g == 0 && tid == 0) {
                    for (int m = 0; m < M; ++m) p.kpos[p0 + m] = p0 + m;
                }
            } else {
                __syncthreads();
                if (tid == 0) commit_ring_kpos();
                __syncthreads();
            }
        }
        pdl_launch_dependents();
        return;
    }

    static_assert(k_rows * k_d + k_rows * k_cs <= L::k_gate);
    __syncthreads();
    float* part = p.part + static_cast<std::size_t>(g * cs + rank) * k_rows * k_pstr;
#pragma unroll
    for (int n = 0; n < k_ntn; ++n) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int row = n * 8 + 2 * t4 + (v & 1);
            const int dim = warp * 16 + gid + (v >> 1) * 8;
            if (row < k_rows) sm[row * k_d + dim] = oacc[n][v];
        }
        if (warp == 0 && gid == 0) {
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const int row = n * 8 + 2 * t4 + v;
                if (row < k_rows) {
                    __stcg(reinterpret_cast<float2*>(part + row * k_pstr + k_d),
                           make_float2(rmax[row], rsum[row]));
                }
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < k_rows * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        __stcg(reinterpret_cast<float4*>(part + row * k_pstr) + d4,
               reinterpret_cast<const float4*>(sm + row * k_d)[d4]);
    }

#if __CUDA_ARCH__ >= 900
    if (p.use_cluster) {
        asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (!Full && owner && tid == k_nt - 1) commit_ring_kpos();
        cluster_reduce_decode<k_rows>(p.part, sm + L::k_sink, sm + L::k_gate, p.out, g, rank, cs, tid);
        if (owner) owner_writes(true);
        pdl_launch_dependents();
        return;
    }
#endif

    const bool direct_kv_write = Full || (p0 + M <= k_window);
    auto* const stage =
        reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<char*>(p.part) + part_bytes(M)) +
        static_cast<std::size_t>(g) * 2 * M * k_d;
    if (owner && !direct_kv_write) {
        if constexpr (!Full) {
            for (int idx = tid; idx < 2 * M * 16; idx += k_nt) {
                reinterpret_cast<uint4*>(stage)[idx] =
                    reinterpret_cast<const uint4*>(&s_nkv[0][0][0])[idx];
            }
        }
    }
    auto finish_owner_direct = [&]() {
        owner_writes(direct_kv_write);
        if constexpr (!Full) {
            if (direct_kv_write && g == 0 && tid == 0) {
                for (int m = 0; m < M; ++m) p.kpos[p0 + m] = p0 + m;
            }
        }
    };
    __shared__ uint32_t s_last;
    if (!split_barrier_last(p.counters + 1 + g, cs, tid, s_last)) {
        if (owner) finish_owner_direct();
        return;
    }

    float* const w_merge = sm + k_rows * k_d;
    for (int row = tid >> 4; row < k_rows; row += k_nt / 16) {
        const float* const src = p.part + static_cast<std::size_t>(g * cs) * k_rows * k_pstr + row * k_pstr;
        merge_split_weights<k_cs>(src, k_rows * k_pstr, cs, tid & 15, sm[L::k_sink + row] * k_log2e,
                                  w_merge + row * k_cs);
    }
    __syncthreads();

    for (int idx = tid; idx < k_rows * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        const float* const wr = w_merge + row * k_cs;
        const float* const src = p.part + static_cast<std::size_t>(g * cs) * k_rows * k_pstr + row * k_pstr;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int q = 0; q < cs; ++q) {
            const float f = wr[q];
            const float4 a = __ldcg(reinterpret_cast<const float4*>(src + q * k_rows * k_pstr) + d4);
            o.x = fmaf(a.x, f, o.x);
            o.y = fmaf(a.y, f, o.y);
            o.z = fmaf(a.z, f, o.z);
            o.w = fmaf(a.w, f, o.w);
        }
        const int tok = row / k_gqa;
        const int hq = g * k_gqa + row % k_gqa;
        const float4 gl = __ldcg(reinterpret_cast<const float4*>(
            p.proj + static_cast<std::size_t>(tok) * proj_cols + k_off_gate + hq * k_d + 4 * d4));
        store_gated_bf16x4(o, 1.0f, gl,
                           p.out + (static_cast<std::size_t>(tok) * k_hq + hq) * k_d + 4 * d4);
    }
    pdl_launch_dependents();
    if (owner) finish_owner_direct();
    if constexpr (!Full) {
        if (!direct_kv_write) {
            for (int idx = tid; idx < 2 * M * 16; idx += k_nt) {
                const int kv = idx / (M * 16);
                const int m = (idx / 16) % M;
                const int c8 = idx % 16;
                CacheT* const dst = (kv ? vc : kc) +
                                    (static_cast<std::size_t>((p0 + m) & (k_window - 1)) * k_hkv + g) * k_d;
                reinterpret_cast<uint4*>(dst)[c8] = __ldcg(reinterpret_cast<const uint4*>(stage) + idx);
            }
            __syncthreads();
            if (tid == 0) commit_ring_kpos();
        }
    }
}

template <int M, bool Full, bool F8, int Scs, l2::Evict Evict, bool Tree>
void launch_tc_impl(TcParams& p, const gpu::Facts& facts, bool use_cluster, bool use_pdl,
                    cudaStream_t stream) {
    auto fn = decode_tc_kernel<M, Full, F8, Scs, Evict, Tree>;
    constexpr std::size_t k_smem = TcSmem<M, F8>::k_bytes;
    set_dynamic_smem_once(fn, k_smem);
    static const int per_sm_cached = cached_occupancy_blocks(fn, k_smem, k_nt);
    if (use_cluster) set_non_portable_cluster_once(fn);
    if constexpr (Full) {
        p.cs = use_cluster ? k_cs
                           : std::max(1, std::min(k_cs,
                                                  (facts.sms > 0 ? facts.sms : 80) * per_sm_cached / k_hkv));
    } else {
        p.cs = Scs;
    }
    cudaLaunchAttribute attrs[2]{};
    const cudaLaunchConfig_t cfg =
        make_attn_launch_config(k_smem, stream, attrs, p.cs, use_cluster, use_pdl);
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, p));
}

template <class T>
struct Ptr4 {
    T* p[4];
};

constexpr int k_hidden_fast = 2304;
constexpr int k_visits_fast = 48;
constexpr int k_conv_row_f4 = (2 * k_conv_c + 2 * k_hidden_fast) / 4;
constexpr int k_conv_total_f4 = k_visits_fast * k_conv_row_f4;

__global__ void __launch_bounds__(k_nt)
compact_conv_kernel(Ptr4<float> dst, Ptr4<const float> backup, Ptr4<const float> hist, int m,
                    int path_len, uint64_t path_pack) {
    const int i = blockIdx.x * k_nt + threadIdx.x;
    if (i >= 3 * k_conv_total_f4) return;
    const int j = i / k_conv_total_f4;
    const int q = i % k_conv_total_f4;
    const int v = q / k_conv_row_f4;
    const int c = q % k_conv_row_f4;
    constexpr int k_k4 = k_conv_c / 4;
    constexpr int k_h4 = k_hidden_fast / 4;
    int t = 3, col = c - 2 * k_k4 - k_h4, cols = k_h4;
    if (c < k_k4) {
        t = 0; col = c; cols = k_k4;
    } else if (c < 2 * k_k4) {
        t = 1; col = c - k_k4; cols = k_k4;
    } else if (c < 2 * k_k4 + k_h4) {
        t = 2; col = c - 2 * k_k4; cols = k_h4;
    }
    const int src = path_len + j;
    float4 x;
    if (src < 3) {
        x = reinterpret_cast<const float4*>(pick4(backup.p, t))[(static_cast<std::size_t>(v) * 3 + src) * cols + col];
    } else {
        const int slot = static_cast<int>((path_pack >> ((src - 3) * 8)) & 0xFFu);
        x = reinterpret_cast<const float4*>(pick4(hist.p, t))[(static_cast<std::size_t>(v) * m + slot) * cols + col];
    }
    reinterpret_cast<float4*>(pick4(dst.p, t))[(static_cast<std::size_t>(v) * 3 + j) * cols + col] = x;
}

}  // namespace

void decode_tc(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK((args.tree_mask == nullptr) == (args.pos_delta == nullptr),
                 "attn::decode_tc: tree_mask and pos_delta must both be null or both non-null");
    const bool full = (args.window == 0);
    const bool fp8 = (args.format == kv::Format::fp8);
    const bool use_tree = (args.tree_mask != nullptr);
    const bool use_cluster = (paths.attn == gpu::AttnPath::cluster_reduce) && facts.has_clusters;
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;

    TcParams p{};
    fill_decode_base(p, args, full, k_cs, use_cluster);
    p.proj_cols = full ? k_proj_cols_full : k_proj_cols_sliding;
    p.tree_mask = args.tree_mask;
    p.pos_delta = args.pos_delta;

    dispatch_m<2, k_max_decode_m>(args.m, "attn::decode_tc: m must be in 2..8", [&](auto m_c) {
        dispatch_bool(use_tree, [&](auto tree_c) {
            if (!full) {
                dispatch_bool(use_cluster || facts.sms >= k_hkv * k_cs, [&](auto hi_c) {
                    constexpr int k_scs = decltype(hi_c)::value ? k_cs : (k_cs / 2);
                    launch_tc_impl<decltype(m_c)::value, false, false, k_scs, l2::Evict::none,
                                   decltype(tree_c)::value>(p, facts, use_cluster, use_pdl, stream);
                });
                return;
            }
            dispatch_bool(fp8, [&](auto fp8_c) {
                dispatch_bool(use_l2, [&](auto l2_c) {
                    constexpr l2::Evict k_ev = decltype(l2_c)::value ? l2::Evict::first : l2::Evict::none;
                    launch_tc_impl<decltype(m_c)::value, true, decltype(fp8_c)::value, k_cs, k_ev,
                                   decltype(tree_c)::value>(p, facts, use_cluster, use_pdl, stream);
                });
            });
        });
    });
}

}  // namespace seppia::kernels::attn::detail

namespace seppia::kernels::attn {

void compact_conv(const CompactConv& args, Stream stream) {
    SEPPIA_CHECK(args.shape.hidden == detail::k_hidden_fast && args.shape.num_visits == detail::k_visits_fast,
                 "attn::compact_conv: unsupported shape");
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "attn::compact_conv: m out of range");
    SEPPIA_CHECK(args.path_len >= 1 && args.path_len <= args.m,
                 "attn::compact_conv: path_len out of range");
    detail::Ptr4<float> dst{};
    detail::Ptr4<const float> bk{};
    detail::Ptr4<const float> hist{};
    for (int t = 0; t < 4; ++t) {
        SEPPIA_CHECK(args.conv[t] && args.backup[t] && args.hist[t],
                     "attn::compact_conv: null pointer");
        dst.p[t] = args.conv[t];
        bk.p[t] = args.backup[t];
        hist.p[t] = args.hist[t];
    }
    const uint64_t path_pack =
        detail::pack_strict_path(args.path, args.m, args.path_len, "attn::compact_conv: invalid path");
    constexpr int k_items = 3 * detail::k_conv_total_f4;
    const unsigned blocks = static_cast<unsigned>((k_items + detail::k_nt - 1) / detail::k_nt);
    detail::compact_conv_kernel<<<blocks, detail::k_nt, 0, stream>>>(
        dst, bk, hist, args.m, args.path_len, path_pack);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn
