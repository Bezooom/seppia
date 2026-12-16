#pragma once

#include "kernels/attn/seal_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {

struct SealDecodeParams : DecodeBaseParams {
    void* aux_cache;
    uint16_t* k_sink;
    uint16_t* v_sink;
    uint16_t* k_win;
    uint16_t* v_win;
    const uint8_t* tree_mask;
    const int8_t* pos_delta;
};

template <int M>
struct SealDecodeSmem {
    static constexpr int k_rows = k_gqa * M;
    static constexpr int k_nrp = ((k_rows + 7) / 8) * 8;
    static constexpr int k_ntn = k_nrp / 8;

    static constexpr int k_q = 0;
    static constexpr int k_qs = k_q + 4 * M * k_gqa * k_d;
    static constexpr int k_rel = k_qs + 4 * k_gqa * k_d;
    static constexpr int k_rs = k_rel + 4 * M * k_gqa * k_rel_dim;
    static constexpr int k_st = k_rs + 4 * k_gqa * k_rel_dim;
    static constexpr int k_x = k_st + 4 * 3 * 2 * k_d;
    static constexpr int k_w = k_x + 4 * M * 2 * k_d;
    static constexpr int k_dyn = k_w + 4 * 2 * 4 * k_d;
    static constexpr int k_nkf = k_dyn + 4 * M * 2 * 4;
    static constexpr int k_stage_end = k_nkf + 4 * 2 * M * k_d;

    static constexpr int k_red = 0;
    static constexpr int k_red_end = 4 * 4 * k_nrp * k_d;
    static constexpr int k_u_end = ((k_stage_end > k_red_end ? k_stage_end : k_red_end) + 15) & ~15;

    static constexpr int k_qh = k_u_end;
    static constexpr int k_qhs = k_d + 8;
    static constexpr int k_reld = k_qh + 2 * k_nrp * k_qhs;
    static constexpr int k_sink = k_reld + 4 * k_nrp * k_rel_dim;
    static constexpr int k_ml = ((k_sink + 4 * k_rows) + 15) & ~15;
    static constexpr int k_nst = k_ml + 8 * k_nw * k_nrp;
    static constexpr int k_own_k = k_nst + 4 * 3 * 2 * k_d;
    static constexpr int k_own_v = k_own_k + 2 * M * k_d;
    static constexpr int k_dotk = ((k_own_v + 2 * M * k_d) + 15) & ~15;
    static constexpr int k_lut = ((k_dotk + 4 * k_nw * k_nrp) + 15) & ~15;
    static constexpr int k_end = ((k_lut + k_seal_lut_bytes) + 15) & ~15;
    static constexpr std::size_t k_bytes = static_cast<std::size_t>(k_end);
    static_assert(k_bytes <= 101376);
    static_assert(static_cast<std::size_t>(k_rows) * k_max_splits * sizeof(float) <=
                  static_cast<std::size_t>(k_sink - k_qh));
};

template <int M, int B_K, int B_V, bool Tree>
constexpr int seal_min_blocks() {
#if SEPPIA_L2_HINTS
    return ((M == 1 && !(B_K == 4 && B_V == 2)) || (M == 2 && !Tree && B_K <= 3)) ? 2 : 1;
#else
    return ((M == 1 && !(B_K == 4 && B_V == 2) &&
             !(!Tree && ((B_K == 4 && B_V == 4) || (B_K == 2 && B_V == 2)))) ||
            (M == 2 && !Tree && B_K <= 3))
               ? 2
               : 1;
#endif
}

template <int M, int B_K, int B_V, l2::Evict Evict, bool Tree>
__global__ void __launch_bounds__(k_nt, seal_min_blocks<M, B_K, B_V, Tree>())
seal_decode_kernel(const SealDecodeParams p) {
    using L = SealDecodeSmem<M>;
    using Tag = SealTag<B_K, B_V>;
    constexpr int k_rows = L::k_rows;
    constexpr int k_nrp = L::k_nrp;
    constexpr int k_ntn = L::k_ntn;

    extern __shared__ __align__(16) char smc[];
    auto f32 = [&](int off) { return reinterpret_cast<float*>(smc + off); };

    const int g = blockIdx.y;
    const int rank = blockIdx.x;
    const int cs = gridDim.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int p0 = static_cast<int>(pdl_load_dep_i64(p.pos));
    if (p0 + M > p.cap) return;

    const int nb_total = (p0 + k_seal_blk - 1) / k_seal_blk;
    const int active_cs = (nb_total <= 16) ? 1 : min(cs, (nb_total + 7) / 8);
    if (rank >= active_cs) return;
    const bool owner = (rank == 0);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + L::k_lut);
    fill_seal_lut(s_lut, tid, k_nt);

    stage_decode_weights<true>(p, g, tid, owner, f32(L::k_qs), f32(L::k_rs), f32(L::k_w));
    pdl_wait_fenced(p.zero_opaque);
    stage_decode_inputs<M, true>(p, k_proj_cols_full, g, tid, owner, f32(L::k_q), f32(L::k_rel),
                                 f32(L::k_sink), f32(L::k_st), f32(L::k_x), f32(L::k_dyn));
    cp_async_wait_all();
    __syncthreads();

    const TreePack tree = TreePack::load<M, Tree>(p.tree_mask, p.pos_delta);
    auto tau_of = [&](int t) { return log_scale_tau(p0 + tree.delta<Tree>(t), true); };
    auto* const qh = reinterpret_cast<__half*>(smc + L::k_qh);
    for (int row = warp; row < k_nrp; row += k_nw) {
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row < k_rows) {
            q_post(x, reinterpret_cast<const float4*>(f32(L::k_q) + row * k_d)[lane],
                   reinterpret_cast<const float4*>(f32(L::k_qs) + (row % k_gqa) * k_d)[lane],
                   tau_of(row / k_gqa), true);
        }
        rotate_seal(x, lane);
        (void)store_f16_row(x, qh + row * L::k_qhs, lane);
    }
    for (int idx = tid; idx < k_nrp * k_rel_dim; idx += k_nt) {
        const int row = idx / k_rel_dim;
        const int d = idx % k_rel_dim;
        const float r = (row < k_rows)
                            ? (f32(L::k_rel)[row * k_rel_dim + d] *
                               f32(L::k_rs)[(row % k_gqa) * k_rel_dim + d])
                            : 0.0f;
        f32(L::k_reld)[idx] = (row < k_rows) ? rel_post(r, tau_of(row / k_gqa), true) : 0.0f;
    }

    auto own_k = [&]() { return reinterpret_cast<uint16_t*>(smc + L::k_own_k); };
    auto own_v = [&]() { return reinterpret_cast<uint16_t*>(smc + L::k_own_v); };
    if (owner) {
        float* nkf = f32(L::k_nkf);
        if constexpr (Tree) {
            owner_conv_tree<M, true>(f32(L::k_st), f32(L::k_x), f32(L::k_w), f32(L::k_dyn), nkf,
                                     tid, tree.mask_bits);
        } else {
            owner_conv<M, true>(f32(L::k_st), f32(L::k_x), f32(L::k_w), f32(L::k_dyn), nkf,
                                f32(L::k_nst), tid);
        }
        __syncthreads();
        for (int pr = warp; pr < 2 * M; pr += k_nw) {
            const int kv = pr / M;
            const int m = pr % M;
            const float4 xv = reinterpret_cast<const float4*>(nkf + pr * k_d)[lane];
            const float f = kv_norm_factor(
                warp_reduce_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w), kv == 1);
            float y[4] = {round_bf16(xv.x * f), round_bf16(xv.y * f),
                          round_bf16(xv.z * f), round_bf16(xv.w * f)};
            rotate_seal(y, lane);
            store_bf16x4((kv == 0 ? own_k() : own_v()) + m * k_d + 4 * lane, y);
        }
    }
    __syncthreads();

    uint32_t qb[k_ntn == 1 ? 8 : 1][2];
    if constexpr (k_ntn == 1) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qb[ks][0] = *reinterpret_cast<const uint32_t*>(qh + gid * L::k_qhs + 16 * ks + 2 * t4);
            qb[ks][1] = *reinterpret_cast<const uint32_t*>(qh + gid * L::k_qhs + 16 * ks + 2 * t4 + 8);
        }
    }
    auto qfrag = [&](int nn, int ks, int h) {
        if constexpr (k_ntn == 1) return qb[ks][h];
        return *reinterpret_cast<const uint32_t*>(
            qh + (8 * nn + gid) * L::k_qhs + 16 * ks + 2 * t4 + 8 * h);
    };

    SealSoft<k_ntn> st;
    st.init();

    auto fix_score = [&](int key, int row, float sc, int kbase, bool own, bool near) -> float {
        const int t = row / k_gqa;
        int d;
        bool ok;
        if constexpr (Tree) {
            const int dt = tree.delta<Tree>(t);
            if (own) {
                const bool valid_key = (key < M);
                d = valid_key ? (dt - tree.delta<Tree>(key)) : -1;
                ok = row < k_rows && valid_key && (((tree.mask(t) >> key) & 1u) != 0u) && d >= 0;
            } else {
                d = p0 + dt - (kbase + key);
                ok = row < k_rows && (kbase + key < p0);
            }
        } else {
            d = own ? (t - key) : (p0 + t - (kbase + key));
            ok = row < k_rows && (own ? (key <= t) : (kbase + key < p0));
        }
        if (near && ok && d < k_rel_extent) {
            const float* rl = f32(L::k_reld) + row * k_rel_dim;
            float bsum = 0.0f;
#pragma unroll
            for (int k = 0; k < k_rel_dim; ++k) {
                bsum = fmaf(rl[k], ld_ro_weight_f32(p.rel_proj + k * k_rel_extent + d), bsum);
            }
            sc = fmaf(round_bf16(bsum), k_log2e, sc);
        }
        return ok ? sc : -INFINITY;
    };

    const int nb_sink = min(8, nb_total);
    const int m_cut = kv::seal_boundary(p0);
    const int nb_seal_end = max(nb_sink, m_cut / k_seal_blk);
    const int nb_far_raw =
        (p0 > k_rel_extent + k_seal_blk - 1) ? ((p0 - k_rel_extent) / k_seal_blk) : 0;
    const int nb_seal_far = min(nb_seal_end, max(nb_sink, nb_far_raw));
    const int stride = active_cs * k_nw;

    {
        const int nb_tail = nb_total - nb_seal_end;
        const int own_cnt = (owner && warp == k_nw - 1) ? 1 : 0;
        const uint16_t* const ks_g = p.k_sink + static_cast<std::size_t>(g) * k_seal_sink * k_d;
        const uint16_t* const vs_g = p.v_sink + static_cast<std::size_t>(g) * k_seal_sink * k_d;
        const uint16_t* const kw_g = p.k_win + static_cast<std::size_t>(g) * k_seal_ring * k_d;
        const uint16_t* const vw_g = p.v_win + static_cast<std::size_t>(g) * k_seal_ring * k_d;

        int d_idx = rank * k_nw + warp;
        const int n_dense = nb_sink + nb_tail;
#pragma unroll 1
        for (int pass = -own_cnt; pass < 1; ++pass) {
            if (pass < 0) {
                attend_bf16_block<k_ntn>(
                    own_k(), own_v(), M, qfrag,
                    [&](int key, int row, float sc) { return fix_score(key, row, sc, 0, true, true); },
                    st, lane);
                continue;
            }
#pragma unroll 1
            for (; d_idx < n_dense; d_idx += stride) {
                const bool is_sink = (d_idx < nb_sink);
                const int bi = is_sink ? d_idx : (nb_seal_end + (d_idx - nb_sink));
                const int kbase = bi * k_seal_blk;
                const int valid = min(k_seal_blk, p0 - kbase);
                const bool near = !is_sink || (p0 - kbase - (k_seal_blk - 1) < k_rel_extent);
                const uint16_t* kb =
                    is_sink ? (ks_g + kbase * k_d)
                            : (kw_g + ((kbase - k_seal_sink) & (k_seal_ring - 1)) * k_d);
                const uint16_t* vb =
                    is_sink ? (vs_g + kbase * k_d)
                            : (vw_g + ((kbase - k_seal_sink) & (k_seal_ring - 1)) * k_d);
                attend_bf16_block<k_ntn>(
                    kb, vb, valid, qfrag,
                    [&](int key, int row, float sc) {
                        return fix_score(key, row, sc, kbase, false, near);
                    },
                    st, lane);
            }
        }
    }

    const auto* const kc = static_cast<const char*>(p.k_cache);
    const auto* const vc = static_cast<const char*>(p.v_cache);
    const auto* const ac = static_cast<const char*>(p.aux_cache);
    auto blk_k = [&](int b) {
        return kc + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_key_block_bytes;
    };
    auto blk_v = [&](int b) {
        return vc + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_val_block_bytes;
    };
    auto blk_a = [&](int b) {
        return ac + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_aux_block_bytes;
    };
    float* const s_dot_k = f32(L::k_dotk) + warp * k_nrp;
    const uint64_t pol = l2::policy<Evict>();

    int bi = nb_sink + rank * k_nw + warp;
#pragma unroll 1
    for (; bi < nb_seal_far; bi += stride) {
        attend_seal_block_direct<B_K, B_V, k_ntn, Evict>(
            blk_k(bi), blk_v(bi), blk_a(bi), pol, qh, L::k_qhs, k_rows, s_dot_k, s_lut, qfrag,
            [&](int, int row, float sc) {
                return (k_rows == k_nrp || row < k_rows) ? sc : -INFINITY;
            },
            st, lane);
    }

#pragma unroll 1
    for (; bi < nb_seal_end; bi += stride) {
        const int kbase = bi * k_seal_blk;
        attend_seal_block_direct<B_K, B_V, k_ntn, Evict>(
            blk_k(bi), blk_v(bi), blk_a(bi), pol, qh, L::k_qhs, k_rows, s_dot_k, s_lut, qfrag,
            [&](int key, int row, float sc) {
                return fix_score(key, row, sc, kbase, false, true);
            },
            st, lane);
    }

    auto* const ml = reinterpret_cast<float2*>(smc + L::k_ml);
#pragma unroll
    for (int nn = 0; nn < k_ntn; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[nn][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            st.l[nn][h] = l;
            if (gid == 0) ml[warp * k_nrp + 8 * nn + 2 * t4 + h] = make_float2(st.m[nn][h], l);
        }
    }
    __syncthreads();

    float bm[k_ntn][2], bl[k_ntn][2];
#pragma unroll
    for (int nn = 0; nn < k_ntn; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = 8 * nn + 2 * t4 + h;
            float mx = k_neg_init;
#pragma unroll
            for (int w = 0; w < k_nw; ++w) mx = fmaxf(mx, ml[w * k_nrp + row].x);
            float l = 0.0f;
#pragma unroll
            for (int w = 0; w < k_nw; ++w) {
                l += ml[w * k_nrp + row].y * ex2_approx_ftz(ml[w * k_nrp + row].x - mx);
            }
            bm[nn][h] = mx;
            bl[nn][h] = l;
            const float f = ex2_approx_ftz(st.m[nn][h] - mx);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                st.acc[dt][nn][h] *= f;
                st.acc[dt][nn][h + 2] *= f;
            }
        }
    }

    float* const red = f32(L::k_red);
    auto red_at = [&](int buf, int nn, int v, int dt) {
        const int row = 8 * nn + 2 * t4 + (v & 1);
        const int dim = 16 * dt + gid + (v >> 1) * 8;
        return red + (buf * k_nrp + row) * k_d + dim;
    };
#pragma unroll
    for (int h = k_nw / 2; h >= 1; h >>= 1) {
        if (warp >= h && warp < 2 * h) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) *red_at(warp - h, nn, v, dt) = st.acc[dt][nn][v];
        }
        __syncthreads();
        if (warp < h) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) st.acc[dt][nn][v] += *red_at(warp, nn, v, dt);
        }
        __syncthreads();
    }

    auto owner_writes = [&]() {
        for (int m = warp; m < M; m += k_nw) {
            const int pos = p0 + m;
            const uint2 ku = *reinterpret_cast<const uint2*>(own_k() + m * k_d + 4 * lane);
            const uint2 vu = *reinterpret_cast<const uint2*>(own_v() + m * k_d + 4 * lane);
            if (pos < k_seal_sink) {
                const std::size_t off =
                    (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(pos)) *
                        k_d +
                    4 * lane;
                *reinterpret_cast<uint2*>(p.k_sink + off) = ku;
                *reinterpret_cast<uint2*>(p.v_sink + off) = vu;
            } else {
                const std::size_t rslot =
                    static_cast<std::size_t>((pos - k_seal_sink) & (k_seal_ring - 1));
                const std::size_t off =
                    (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_d + 4 * lane;
                *reinterpret_cast<uint2*>(p.k_win + off) = ku;
                *reinterpret_cast<uint2*>(p.v_win + off) = vu;
            }
        }
        if constexpr (!Tree) store_conv_state(f32(L::k_nst), p.conv_k, p.conv_v, g, tid);
    };

    auto write_out = [&]() {
        for (int row = warp; row < k_rows; row += k_nw) {
            float x[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] = red[row * k_d + 4 * lane + e];
            const std::size_t h =
                static_cast<std::size_t>(row / k_gqa) * k_hq + g * k_gqa + (row % k_gqa);
            write_seal_row(
                x, p.out + h * k_d,
                [&](int dim) {
                    return __ldcg(p.proj + static_cast<std::size_t>(row / k_gqa) * k_proj_cols_full +
                                  k_off_gate + (g * k_gqa + (row % k_gqa)) * k_d + dim);
                },
                lane);
        }
    };

    if (active_cs == 1) {
        if (warp == 0) {
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = 8 * nn + 2 * t4 + h;
                    if (row < k_rows) {
                        const float sink = f32(L::k_sink)[row] * k_log2e;
                        const float mx = fmaxf(sink, bm[nn][h]);
                        const float f = ex2_approx_ftz(bm[nn][h] - mx);
                        const float inv_l = 1.0f / (ex2_approx_ftz(sink - mx) + bl[nn][h] * f);
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            red[row * k_d + 16 * dt + gid] = st.acc[dt][nn][h] * f * inv_l;
                            red[row * k_d + 16 * dt + gid + 8] = st.acc[dt][nn][h + 2] * f * inv_l;
                        }
                    }
                }
            }
        }
        __syncthreads();
        write_out();
        pdl_launch_dependents();
        owner_writes();
        return;
    }

    float* part = p.part + static_cast<std::size_t>(g * active_cs + rank) * k_rows * k_pstr;
    if (warp == 0) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt)
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int row = 8 * nn + 2 * t4 + (v & 1);
                    const int dim = 16 * dt + gid + (v >> 1) * 8;
                    if (row < k_rows) red[row * k_d + dim] = st.acc[dt][nn][v];
                }
        if (gid == 0) {
#pragma unroll
            for (int nn = 0; nn < k_ntn; ++nn)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = 8 * nn + 2 * t4 + h;
                    if (row < k_rows) {
                        __stcg(reinterpret_cast<float2*>(part + row * k_pstr + k_d),
                               make_float2(bm[nn][h], bl[nn][h]));
                    }
                }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < k_rows * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        __stcg(reinterpret_cast<float4*>(part + row * k_pstr) + d4,
               reinterpret_cast<const float4*>(red + row * k_d)[d4]);
    }

    __shared__ uint32_t s_last;
    if (!split_barrier_last(p.counters + 1 + g, active_cs, tid, s_last)) {
        if (owner) owner_writes();
        return;
    }

    float* const w_merge = f32(L::k_qh);
    for (int row = warp; row < k_rows; row += k_nw) {
        const float* const src =
            p.part + static_cast<std::size_t>(g * active_cs) * k_rows * k_pstr + row * k_pstr;
        merge_split_weights<k_max_splits>(src, k_rows * k_pstr, active_cs, lane,
                                          f32(L::k_sink)[row] * k_log2e,
                                          w_merge + row * k_max_splits);
    }
    __syncthreads();

    for (int idx = tid; idx < k_rows * (k_d / 4); idx += k_nt) {
        const int row = idx / (k_d / 4);
        const int d4 = idx % (k_d / 4);
        const float* const wr = w_merge + row * k_max_splits;
        const float* const src =
            p.part + static_cast<std::size_t>(g * active_cs) * k_rows * k_pstr + row * k_pstr;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int q = 0; q < active_cs; ++q) {
            const float f = wr[q];
            const float4 v = __ldcg(reinterpret_cast<const float4*>(src + q * k_rows * k_pstr) + d4);
            a.x = fmaf(v.x, f, a.x);
            a.y = fmaf(v.y, f, a.y);
            a.z = fmaf(v.z, f, a.z);
            a.w = fmaf(v.w, f, a.w);
        }
        reinterpret_cast<float4*>(red + row * k_d)[d4] = a;
    }
    __syncthreads();
    write_out();
    pdl_launch_dependents();
    if (owner) owner_writes();
}

template <int M, int B_K, int B_V, l2::Evict Evict, bool Tree>
inline void launch_seal_decode_impl(SealDecodeParams p, const gpu::Facts& facts, bool use_pdl,
                                    Stream stream) {
    constexpr std::size_t k_smem = SealDecodeSmem<M>::k_bytes;
    auto fn = seal_decode_kernel<M, B_K, B_V, Evict, Tree>;
    static const int occ = cached_occupancy_blocks(fn, k_smem, k_nt);
    const int sms = facts.sms > 0 ? facts.sms : 1;
    const int max_grid = (sms * occ) / k_hkv;
    const int cs = std::clamp(max_grid, 1, k_max_splits);
    p.cs = cs;
    const dim3 grid(static_cast<unsigned>(cs), static_cast<unsigned>(k_hkv));
    auto s = static_cast<cudaStream_t>(stream);
    if (use_pdl) {
        CUDA_CHECK(pdl_launch(fn, grid, dim3(k_nt), k_smem, s, true, p));
    } else {
        fn<<<grid, k_nt, k_smem, s>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int B_K, int B_V, int M, bool Tree, bool UseL2>
inline void dispatch_seal_launch(const SealDecodeParams& p, const gpu::Facts& facts, bool use_pdl,
                                 Stream stream) {
    constexpr l2::Evict k_ev = UseL2 ? l2::Evict::first : l2::Evict::none;
    launch_seal_decode_impl<M, B_K, B_V, k_ev, Tree>(p, facts, use_pdl, stream);
}

template <int B_K, int B_V>
inline void dispatch_seal_decode_m(const SealDecodeParams& p, int m, bool use_tree, bool use_l2,
                                   const gpu::Facts& facts, bool use_pdl, Stream stream) {
    dispatch_m<1, k_max_decode_m>(m, "attn::decode_seal: m must be in 1..8", [&](auto m_c) {
        if constexpr (decltype(m_c)::value == 1) {
            SEPPIA_CHECK(!use_tree, "attn::decode_seal: tree_mask requires m > 1");
            dispatch_bool(use_l2, [&](auto l2_c) {
                dispatch_seal_launch<B_K, B_V, 1, false, decltype(l2_c)::value>(
                    p, facts, use_pdl, stream);
            });
        } else {
            dispatch_bool(use_tree, [&](auto tree_c) {
                dispatch_bool(use_l2, [&](auto l2_c) {
                    dispatch_seal_launch<B_K, B_V, decltype(m_c)::value, decltype(tree_c)::value,
                                         decltype(l2_c)::value>(p, facts, use_pdl, stream);
                });
            });
        }
    });
}

void decode_seal_4(const SealDecodeParams& p, kv::Format fmt, int m, bool use_tree, bool use_l2,
                   const gpu::Facts& facts, bool use_pdl, Stream stream);
void decode_seal_23(const SealDecodeParams& p, kv::Format fmt, int m, bool use_tree, bool use_l2,
                    const gpu::Facts& facts, bool use_pdl, Stream stream);

}  // namespace seppia::kernels::attn::detail
