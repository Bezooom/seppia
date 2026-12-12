#include "kernels/attn/seal_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_pf_nt = 256;
constexpr int k_pf_nw = k_pf_nt / 32;
constexpr int k_pf_rows = k_pf_nw * 16;
constexpr int k_pf_stage = 4;

struct alignas(16) DecSealBlk {
    uint4 k_frag[8][32];
    uint4 v_frag[8][32];
    float ak[16];
    float av[16];
    float muk[k_d];
    float muv[k_d];
};

struct alignas(16) DecBf16Blk {
    __half k[k_seal_blk][k_d + 8];
    __half v[k_seal_blk][k_d + 8];
};

static_assert(sizeof(DecBf16Blk) <= sizeof(DecSealBlk));

template <bool FusedRel>
struct PfSealSmem {
    static constexpr int k_qhs = k_d + 8;
    static constexpr int k_qh = 0;
    static constexpr int k_qh_end = 2 * k_pf_nw * 16 * k_qhs;
    static constexpr int k_dec = 0;
    static constexpr int k_dec_end = k_pf_stage * static_cast<int>(sizeof(DecSealBlk));
    static constexpr int k_ob = 0;
    static constexpr int k_ob_end = 4 * k_pf_nw * 8 * k_d;
    static constexpr int k_u_end =
        ((std::max({k_qh_end, k_dec_end, k_ob_end}) + 15) & ~15);

    static constexpr int k_rel = k_u_end;
    static constexpr int k_lut =
        ((k_rel + (FusedRel ? 2 * k_pf_rows * k_rel_dim : 0)) + 15) & ~15;
    static constexpr std::size_t k_bytes = static_cast<std::size_t>(k_lut + k_seal_lut_bytes);
    static_assert(k_bytes <= 49152);
};

template <int B_K, int B_V, bool FusedRel>
__global__ void __launch_bounds__(k_pf_nt, 1) seal_prefill_kernel(const Prefill p) {
    using L = PfSealSmem<FusedRel>;
    using Tag = SealTag<B_K, B_V>;

    extern __shared__ __align__(16) char smc[];
    const int g = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int rows = k_gqa * p.tokens;
    const int r0 = tile * k_pf_rows;
    const int rw = r0 + 16 * warp;

    const auto* const q_ptr = static_cast<const uint16_t*>(p.q);
    const auto* const rel_ptr = static_cast<const uint16_t*>(p.rel);
    auto* const rel_s = reinterpret_cast<uint16_t*>(smc + L::k_rel);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + L::k_lut);
    fill_seal_lut(s_lut, tid, k_pf_nt);

    if constexpr (FusedRel) {
        for (int i = tid; i < k_pf_rows * (k_rel_dim / 8); i += k_pf_nt) {
            const int r = i >> 1;
            const int h8 = i & 1;
            const int row_idx = r0 + r;
            if (row_idx < rows) {
                const std::size_t h_idx =
                    static_cast<std::size_t>(row_idx / k_gqa) * k_hq + g * k_gqa + (row_idx % k_gqa);
                cp_async16(rel_s + r * k_rel_dim + h8 * 8, rel_ptr + h_idx * k_rel_dim + h8 * 8);
            }
        }
        cp_async_commit();
    }

    auto* const qh = reinterpret_cast<__half*>(smc + L::k_qh) + warp * 16 * L::k_qhs;
    for (int r = 0; r < 16; ++r) {
        const int row_idx = rw + r;
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row_idx < rows) {
            load_bf16x4(
                q_ptr +
                    (static_cast<std::size_t>(row_idx / k_gqa) * k_hq + g * k_gqa + (row_idx % k_gqa)) *
                        k_d +
                    4 * lane,
                x);
        }
        rotate_seal(x, lane);
        (void)store_f16_row(x, qh + r * L::k_qhs, lane);
    }
    if constexpr (FusedRel) cp_async_wait<0>();
    __syncthreads();

    uint32_t qb[2][8][2];
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                qb[nn][ks][h] = *reinterpret_cast<const uint32_t*>(
                    qh + (8 * nn + gid) * L::k_qhs + 16 * ks + 2 * t4 + 8 * h);
            }
    __syncthreads();

    SealSoft<2> st;
    st.init();

    const int cta_active = min(k_pf_rows, max(0, rows - r0));
    const int cta_qmax = p.pos0 + max(0, r0 + cta_active - 1) / k_gqa;
    const int cta_kv_lim = min(p.kv_len, cta_qmax + 1);
    const int cta_nb_lim = (cta_kv_lim + k_seal_blk - 1) / k_seal_blk;
    const int m_cut = seal_boundary_dev(p.kv_len);
    const int cta_nb_sink = min(8, cta_nb_lim);
    const int cta_nb_seal_end = min(cta_nb_lim, max(cta_nb_sink, m_cut / k_seal_blk));

    const bool warp_active = (rw < rows);
    const int w_active = warp_active ? min(16, rows - rw) : 0;
    const int qmin = warp_active ? (p.pos0 + rw / k_gqa) : 0;
    const int qmax = warp_active ? (p.pos0 + (rw + w_active - 1) / k_gqa) : 0;
    const int kv_limit = warp_active ? min(p.kv_len, qmax + 1) : 0;
    const int nb_limit = warp_active ? ((kv_limit + k_seal_blk - 1) / k_seal_blk) : 0;
    const int nb_sink = min(8, nb_limit);
    const int nb_seal_end = min(nb_limit, max(nb_sink, m_cut / k_seal_blk));
    const int nb_far_raw =
        (qmin > k_rel_extent + k_seal_blk - 1) ? ((qmin - k_rel_extent) / k_seal_blk) : 0;
    const int nb_seal_far = min(nb_seal_end, max(nb_sink, nb_far_raw));
    const bool real_rows = (rw + 16 <= rows);

    const float* const rp = p.rel_proj;
    auto fix = [&](int kbase, int key, int row, float sc) -> float {
        const int row_idx = rw + row;
        const int t = row_idx / k_gqa;
        const int d = p.pos0 + t - (kbase + key);
        const bool ok = row_idx < rows && d >= 0 && (kbase + key < p.kv_len);
        if (ok && d < k_rel_extent) {
            float rb;
            if constexpr (FusedRel) {
                const uint4* r4 =
                    reinterpret_cast<const uint4*>(rel_s + (warp * 16 + row) * k_rel_dim);
                float acc = 0.0f;
#pragma unroll
                for (int c4 = 0; c4 < 2; ++c4) {
                    const uint4 v = r4[c4];
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float x = (j & 1) ? bf16_hi_to_f32(w[j >> 1])
                                                : bf16_lo_to_f32(w[j >> 1]);
                        acc = fmaf(x, round_bf16(__ldg(rp + (8 * c4 + j) * k_rel_extent + d)), acc);
                    }
                }
                rb = round_bf16(acc);
            } else {
                const std::size_t h_idx =
                    static_cast<std::size_t>(t) * k_hq + g * k_gqa + (row_idx % k_gqa);
                rb = bf16_bits_to_f32(rel_ptr[h_idx * k_rel_extent + d]);
            }
            sc = fmaf(rb, k_log2e, sc);
        }
        return ok ? sc : -INFINITY;
    };

    auto* const dec_bf = reinterpret_cast<DecBf16Blk*>(smc + L::k_dec);
    const int lq = lane >> 3;
    const int lk_row = (lq & 1) * 8 + (lane & 7);
    const int lk_col = (lq >> 1) * 8;
    const int lv_row = (lq >> 1) * 8 + (lane & 7);
    const int lv_col = (lq & 1) * 8;

    auto run_staged_bf16 = [&](int b_begin, int b_end, int w_b_end, auto&& load_kv_row) {
#pragma unroll 1
        for (int b0 = b_begin; b0 < b_end; b0 += k_pf_stage) {
            const int nv = min(k_pf_stage, b_end - b0);
#pragma unroll 1
            for (int r = warp; r < nv * k_seal_blk; r += k_pf_nw) {
                const int bb = r >> 4;
                const int slot = r & 15;
                const int pos = (b0 + bb) * k_seal_blk + slot;
                float xk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (pos < cta_kv_lim) load_kv_row(pos, xk, xv);
                (void)store_f16_row(xk, dec_bf[bb].k[slot], lane);
                (void)store_f16_row(xv, dec_bf[bb].v[slot], lane);
            }
            __syncthreads();

            if (warp_active) {
#pragma unroll 1
                for (int bb = 0; bb < nv; ++bb) {
                    const int bi = b0 + bb;
                    if (bi >= w_b_end) break;
                    const DecBf16Blk& blk = dec_bf[bb];
                    float s[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
                    for (int ks_i = 0; ks_i < 8; ++ks_i) {
                        uint32_t ak[4];
                        ldmatrix_x4(ak, &blk.k[lk_row][16 * ks_i + lk_col]);
                        mma_m16n8k16_f16(s[0], ak, qb[0][ks_i][0], qb[0][ks_i][1]);
                        mma_m16n8k16_f16(s[1], ak, qb[1][ks_i][0], qb[1][ks_i][1]);
                    }

                    const bool is_far = (bi < nb_far_raw);
                    const int kbase = bi * k_seal_blk;
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            const int key = gid + (v >> 1) * 8;
                            const int row = 8 * nn + 2 * t4 + (v & 1);
                            const float sc = s[nn][v] * k_q_scale;
                            if (is_far) {
                                s[nn][v] = (real_rows || rw + row < rows) ? sc : -INFINITY;
                            } else {
                                s[nn][v] = fix(kbase, key, row, sc);
                            }
                        }
                    }

                    st.update_max(s);

                    uint32_t pb[2][2];
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        const float p0 = ex2_approx_ftz(s[nn][0] - st.m[nn][0]);
                        const float p1 = ex2_approx_ftz(s[nn][1] - st.m[nn][1]);
                        const float p2 = ex2_approx_ftz(s[nn][2] - st.m[nn][0]);
                        const float p3 = ex2_approx_ftz(s[nn][3] - st.m[nn][1]);
                        st.l[nn][0] += p0 + p2;
                        st.l[nn][1] += p1 + p3;
                        pb[nn][0] = movmatrix_x1(pack_f16x2(p0, p1));
                        pb[nn][1] = movmatrix_x1(pack_f16x2(p2, p3));
                    }

#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        uint32_t av[4];
                        ldmatrix_x4_trans(av, &blk.v[lv_row][16 * dt + lv_col]);
                        mma_m16n8k16_f16(st.acc[dt][0], av, pb[0][0], pb[0][1]);
                        mma_m16n8k16_f16(st.acc[dt][1], av, pb[1][0], pb[1][1]);
                    }
                }
            }
            __syncthreads();
        }
    };

    if (cta_nb_sink > 0) {
        const uint16_t* const ks_g =
            static_cast<const uint16_t*>(p.k_sink) + static_cast<std::size_t>(g) * k_seal_sink * k_d;
        const uint16_t* const vs_g =
            static_cast<const uint16_t*>(p.v_sink) + static_cast<std::size_t>(g) * k_seal_sink * k_d;
        run_staged_bf16(0, cta_nb_sink, nb_sink, [&](int pos, float (&xk)[4], float (&xv)[4]) {
            load_bf16x4(ks_g + pos * k_d + 4 * lane, xk);
            load_bf16x4(vs_g + pos * k_d + 4 * lane, xv);
        });
    }

    const auto* const kc = static_cast<const char*>(p.k);
    const auto* const vc = static_cast<const char*>(p.v);
    const auto* const ac = static_cast<const char*>(p.aux);
    auto blk_k = [&](int b) {
        return kc + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_key_block_bytes;
    };
    auto blk_v = [&](int b) {
        return vc + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_val_block_bytes;
    };
    auto blk_a = [&](int b) {
        return ac + (static_cast<std::size_t>(b) * k_hkv + g) * Tag::k_aux_block_bytes;
    };

    auto* const dec = reinterpret_cast<DecSealBlk*>(smc + L::k_dec);
    const int dec_bb = warp >> 1;
    const int dec_role = warp & 1;

#pragma unroll 1
    for (int b0 = cta_nb_sink; b0 < cta_nb_seal_end; b0 += k_pf_stage) {
        const int nv = min(k_pf_stage, cta_nb_seal_end - b0);
        if (dec_bb < nv) {
            const int bi = b0 + dec_bb;
            DecSealBlk& dst = dec[dec_bb];
            const char* ab = blk_a(bi);
            if (dec_role == 0) {
                uint32_t k0[B_K], k1[B_K];
                uint32_t ks = 0u;
                load_cptc_half_blk<B_K, l2::Evict::none>(blk_k(bi), k0, k1, ks, lane, 0ULL);
#pragma unroll
                for (int ks_i = 0; ks_i < 8; ++ks_i) {
                    uint32_t a[4];
                    decode_cptc_slice<B_K>(k0, k1, ks_i, s_lut, lane, a);
                    dst.k_frag[ks_i][lane] = make_uint4(a[0], a[1], a[2], a[3]);
                }
                if (t4 == 0) {
                    dst.ak[gid] = bf16_bits_to_f32(static_cast<uint16_t>(ks & 0xFFFFu));
                    dst.ak[gid + 8] = bf16_bits_to_f32(static_cast<uint16_t>(ks >> 16));
                }
                const uint16_t uk = __ldg(reinterpret_cast<const uint16_t*>(ab + 2 * lane));
                const float mk =
                    bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ab + 128)));
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    dst.muk[4 * lane + e] =
                        mk * static_cast<float>(static_cast<int>((uk >> (4 * e)) & 0xFu) - 8);
                }
            } else {
                uint32_t v0[B_V], v1[B_V];
                uint32_t vs = 0u;
                load_cptc_half_blk<B_V, l2::Evict::none>(blk_v(bi), v0, v1, vs, lane, 0ULL);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    uint32_t raw[4];
                    decode_cptc_slice<B_V>(v0, v1, dt, s_lut, lane, raw);
                    dst.v_frag[dt][lane] =
                        make_uint4(movmatrix_x1(raw[0]), movmatrix_x1(raw[2]),
                                   movmatrix_x1(raw[1]), movmatrix_x1(raw[3]));
                }
                if (t4 == 0) {
                    dst.av[gid] = bf16_bits_to_f32(static_cast<uint16_t>(vs & 0xFFFFu));
                    dst.av[gid + 8] = bf16_bits_to_f32(static_cast<uint16_t>(vs >> 16));
                }
                const uint16_t uv = __ldg(reinterpret_cast<const uint16_t*>(ab + 64 + 2 * lane));
                const float mv =
                    bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ab + 130)));
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    dst.muv[4 * lane + e] =
                        mv * static_cast<float>(static_cast<int>((uv >> (4 * e)) & 0xFu) - 8);
                }
            }
        }
        __syncthreads();

        if (warp_active) {
            for (int bb = 0; bb < nv; ++bb) {
                const int bi = b0 + bb;
                if (bi >= nb_seal_end) break;
                const DecSealBlk& src = dec[bb];

                float dot_own[2] = {0.0f, 0.0f};
#pragma unroll
                for (int ks_i = 0; ks_i < 8; ++ks_i) {
                    const int d_a = 16 * ks_i + 2 * t4;
                    const int d_b = d_a + 8;
                    const float2 ma = *reinterpret_cast<const float2*>(src.muk + d_a);
                    const float2 mb = *reinterpret_cast<const float2*>(src.muk + d_b);
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        const float2 q01 = unpack_f16x2(qb[nn][ks_i][0]);
                        const float2 q23 = unpack_f16x2(qb[nn][ks_i][1]);
                        dot_own[nn] = fmaf(
                            q01.x, ma.x,
                            fmaf(q01.y, ma.y, fmaf(q23.x, mb.x, fmaf(q23.y, mb.y, dot_own[nn]))));
                    }
                }
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    dot_own[nn] += __shfl_xor_sync(0xFFFFFFFFu, dot_own[nn], 1);
                    dot_own[nn] += __shfl_xor_sync(0xFFFFFFFFu, dot_own[nn], 2);
                }
                float dot_col[2][2];
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    dot_col[nn][0] = __shfl_sync(0xFFFFFFFFu, dot_own[nn], (2 * t4) * 4);
                    dot_col[nn][1] = __shfl_sync(0xFFFFFFFFu, dot_own[nn], (2 * t4 + 1) * 4);
                }

                float s[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
                for (int ks_i = 0; ks_i < 8; ++ks_i) {
                    const uint4 a = src.k_frag[ks_i][lane];
                    mma_u4_f16(s[0], a, qb[0][ks_i][0], qb[0][ks_i][1]);
                    mma_u4_f16(s[1], a, qb[1][ks_i][0], qb[1][ks_i][1]);
                }

                const float ak0 = src.ak[gid];
                const float ak1 = src.ak[gid + 8];
                const bool is_far = (bi < nb_seal_far);
                const int kbase = bi * k_seal_blk;
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int key = gid + (v >> 1) * 8;
                        const int row = 8 * nn + 2 * t4 + (v & 1);
                        const float sc =
                            fmaf((v >> 1) ? ak1 : ak0, s[nn][v], dot_col[nn][v & 1]) * k_q_scale;
                        if (is_far) {
                            s[nn][v] = (real_rows || rw + row < rows) ? sc : -INFINITY;
                        } else {
                            s[nn][v] = fix(kbase, key, row, sc);
                        }
                    }
                }

                st.update_max(s);

                uint32_t pb[2][2];
                float pj[2][2];
                st.exp_weights_scaled(s, src.av[gid], src.av[gid + 8], pb, pj);

#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const uint4 a = src.v_frag[dt][lane];
                    const float muv0 = src.muv[16 * dt + gid];
                    const float muv1 = src.muv[16 * dt + gid + 8];
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        mma_u4_f16(st.acc[dt][nn], a, pb[nn][0], pb[nn][1]);
                        st.acc[dt][nn][0] = fmaf(pj[nn][0], muv0, st.acc[dt][nn][0]);
                        st.acc[dt][nn][1] = fmaf(pj[nn][1], muv0, st.acc[dt][nn][1]);
                        st.acc[dt][nn][2] = fmaf(pj[nn][0], muv1, st.acc[dt][nn][2]);
                        st.acc[dt][nn][3] = fmaf(pj[nn][1], muv1, st.acc[dt][nn][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (cta_nb_seal_end < cta_nb_lim) {
        const uint16_t* const kw_g =
            static_cast<const uint16_t*>(p.k_win) + static_cast<std::size_t>(g) * k_seal_ring * k_d;
        const uint16_t* const vw_g =
            static_cast<const uint16_t*>(p.v_win) + static_cast<std::size_t>(g) * k_seal_ring * k_d;
        run_staged_bf16(cta_nb_seal_end, cta_nb_lim, nb_limit,
                        [&](int pos, float (&xk)[4], float (&xv)[4]) {
                            const int rslot = (pos - k_seal_sink) & (k_seal_ring - 1);
                            load_bf16x4(kw_g + rslot * k_d + 4 * lane, xk);
                            load_bf16x4(vw_g + rslot * k_d + 4 * lane, xv);
                        });
    }
    __syncthreads();

    if (!warp_active) return;

    auto* const ob = reinterpret_cast<float*>(smc + L::k_ob) + warp * 8 * k_d;
    const auto* const proj = static_cast<const uint16_t*>(p.proj);
#pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[nn][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            const int r = 2 * t4 + h;
            const int row_idx = rw + 8 * nn + r;
            const float den =
                l + (row_idx < rows
                         ? ex2_approx_ftz(
                               bf16_bits_to_f32(
                                   proj[static_cast<std::size_t>(row_idx / k_gqa) * p.proj_ld +
                                        k_off_sink + g * k_gqa + (row_idx % k_gqa)]) *
                                   k_log2e -
                               st.m[nn][h])
                         : 0.0f);
            const float inv = 1.0f / den;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                ob[r * k_d + 16 * dt + gid] = st.acc[dt][nn][h] * inv;
                ob[r * k_d + 16 * dt + gid + 8] = st.acc[dt][nn][h + 2] * inv;
            }
        }
        __syncwarp();
        for (int r = 0; r < 8 && rw + 8 * nn + r < rows; ++r) {
            const int row_idx = rw + 8 * nn + r;
            const int t = row_idx / k_gqa;
            const int hq = g * k_gqa + (row_idx % k_gqa);
            float x[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] = ob[r * k_d + 4 * lane + e];
            write_seal_row(
                x,
                static_cast<__nv_bfloat16*>(p.out) +
                    (static_cast<std::size_t>(t) * k_hq + hq) * k_d,
                [&](int dim) {
                    return bf16_bits_to_f32(proj[static_cast<std::size_t>(t) * p.proj_ld +
                                                 k_off_gate + hq * k_d + dim]);
                },
                lane);
        }
        __syncwarp();
    }
}

template <int B_K, int B_V, bool FusedRel>
void launch_prefill_seal_impl(const Prefill& args, cudaStream_t stream) {
    using L = PfSealSmem<FusedRel>;
    const dim3 grid(static_cast<unsigned>((k_gqa * args.tokens + k_pf_rows - 1) / k_pf_rows),
                    static_cast<unsigned>(k_hkv));
    seal_prefill_kernel<B_K, B_V, FusedRel><<<grid, k_pf_nt, L::k_bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void prefill_seal(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream) {
    (void)facts;
    (void)paths;
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        dispatch_bool(args.rel_proj != nullptr, [&](auto rel_c) {
            launch_prefill_seal_impl<decltype(tag)::k_bk, decltype(tag)::k_bv,
                                     decltype(rel_c)::value>(args, s);
        });
    });
}

}  // namespace seppia::kernels::attn::detail
