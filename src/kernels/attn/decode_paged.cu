#include "kernels/attn/common.cuh"
#include "kernels/attn/kv_codec.cuh"
#include "kernels/attn/seal_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_pg_nt = 128;
constexpr int k_pg_nw = k_pg_nt / 32;
constexpr int k_pg_page = 16;
constexpr int k_pg_max_rows = 16;

inline int64_t attn_default_k_stride(kv::Format fmt) noexcept {
    if (fmt == kv::Format::bf16) return static_cast<int64_t>(k_pg_page) * k_hkv * k_d * 2;
    if (fmt == kv::Format::fp8) return static_cast<int64_t>(k_pg_page) * k_hkv * k_d;
    const kv::Spec sp = kv::spec(fmt, k_d);
    return static_cast<int64_t>(k_hkv) * static_cast<int64_t>(sp.k_block_bytes);
}

inline int64_t attn_default_v_stride(kv::Format fmt) noexcept {
    if (fmt == kv::Format::bf16) return static_cast<int64_t>(k_pg_page) * k_hkv * k_d * 2;
    if (fmt == kv::Format::fp8) return static_cast<int64_t>(k_pg_page) * k_hkv * k_d;
    const kv::Spec sp = kv::spec(fmt, k_d);
    return static_cast<int64_t>(k_hkv) * static_cast<int64_t>(sp.v_block_bytes);
}

inline int64_t attn_default_aux_stride(kv::Format fmt) noexcept {
    const kv::Spec sp = kv::spec(fmt, k_d);
    return static_cast<int64_t>(k_hkv) * static_cast<int64_t>(sp.aux_block_bytes);
}

template <bool Full>
__device__ __forceinline__ void eval_conv_and_norm_step(
    const float* __restrict__ proj_row, const float* __restrict__ conv_w, float4& s0, float4& s1,
    float4& s2, int g, int kv, int lane, float (&out4)[4], float4& xv_out) {
    const float4 xv = pdl_load_gpu_relaxed_f32x4(
        reinterpret_cast<const float4*>(proj_row + (kv ? k_off_v : k_off_k) + g * k_d) + lane);
    xv_out = xv;
    const float t0[4] = {s0.x, s0.y, s0.z, s0.w};
    const float t1[4] = {s1.x, s1.y, s1.z, s1.w};
    const float t2[4] = {s2.x, s2.y, s2.z, s2.w};
    const float t3[4] = {xv.x, xv.y, xv.z, xv.w};
    float dyn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (Full) {
        const float4 dv = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(proj_row + (kv ? k_off_vdyn : k_off_kdyn) + g * 4));
        dyn[0] = dv.x;
        dyn[1] = dv.y;
        dyn[2] = dv.z;
        dyn[3] = dv.w;
    }
    float yf[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int ch = 4 * lane + e;
        const float tap[4] = {t3[e], t2[e], t1[e], t0[e]};
        if constexpr (Full) {
            const float wv[4] = {
                ld_ro_weight_f32(conv_w + 0 * k_conv_c + g * k_d + ch),
                ld_ro_weight_f32(conv_w + 1 * k_conv_c + g * k_d + ch),
                ld_ro_weight_f32(conv_w + 2 * k_conv_c + g * k_d + ch),
                ld_ro_weight_f32(conv_w + 3 * k_conv_c + g * k_d + ch),
            };
            yf[e] = conv_tap4_full(tap, wv, dyn);
        } else {
            yf[e] = conv_tap4_sliding(
                tap, ld_ro_weight_f32x4(reinterpret_cast<const float4*>(conv_w + (g * k_d + ch) * 4)));
        }
    }
    s0 = s1;
    s1 = s2;
    s2 = xv;
    const float ss =
        warp_reduce_sum(yf[0] * yf[0] + yf[1] * yf[1] + yf[2] * yf[2] + yf[3] * yf[3]);
    const float f = kv_norm_factor(ss, kv == 1);
#pragma unroll
    for (int e = 0; e < 4; ++e) out4[e] = yf[e] * f;
}

template <bool Full, bool IsFp8>
__global__ void __launch_bounds__(k_pg_nt, 4)
decode_paged_std_kernel(DecodePaged p, uint32_t zero_opaque) {
    static_assert(Full || !IsFp8);
    __shared__ alignas(16) float s_q[k_gqa][k_d];
    __shared__ alignas(16) float s_rel[k_gqa][k_rel_dim];
    __shared__ float s_sink[k_gqa];
    __shared__ alignas(16) uint16_t s_k_cur[k_pg_max_rows][k_d];
    __shared__ alignas(16) uint16_t s_v_cur[k_pg_max_rows][k_d];
    __shared__ alignas(16) float s_red_o[k_pg_nw][k_gqa][k_d];
    __shared__ float s_red_m[k_pg_nw][k_gqa];
    __shared__ float s_red_l[k_pg_nw][k_gqa];
    __shared__ int s_meta[4];

    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const SlotInput s = p.slots_dev[b];
        s_meta[0] = s.slot_id;
        s_meta[1] = s.seq_tokens;
        s_meta[2] = s.offset_rows;
        s_meta[3] = s.draft_tokens;
    }
    __syncthreads();

    const int slot_id = s_meta[0];
    if (slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int raw_rows = 1 + (s_meta[3] > 0 ? s_meta[3] : 0);
    const int n_rows = raw_rows < k_pg_max_rows ? raw_rows : k_pg_max_rows;
    const int proj_cols = Full ? k_proj_cols_full : k_proj_cols_sliding;
    float* const conv_k = p.conv_k_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    float* const conv_v = p.conv_v_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    const int32_t* const bt =
        Full ? (p.block_tables + static_cast<int64_t>(slot_id) * p.max_pages_per_slot) : nullptr;
    const int64_t kpos_slot_stride =
        p.ring_slot_stride_bytes / static_cast<int64_t>(k_hkv * k_d * sizeof(uint16_t));
    int64_t* const kpos =
        Full ? nullptr : (p.kpos_base + static_cast<int64_t>(slot_id) * kpos_slot_stride);

    if (warp == k_gqa) {
        float4 ks0 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 0 * k_conv_c + g * k_d) + lane);
        float4 ks1 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 1 * k_conv_c + g * k_d) + lane);
        float4 ks2 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 2 * k_conv_c + g * k_d) + lane);
        float4 vs0 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 0 * k_conv_c + g * k_d) + lane);
        float4 vs1 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 1 * k_conv_c + g * k_d) + lane);
        float4 vs2 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 2 * k_conv_c + g * k_d) + lane);
        for (int d = 0; d < n_rows; ++d) {
            const int row = row0 + d;
            const float* const proj_row = p.proj + static_cast<int64_t>(row) * proj_cols;
            float kf[4], vf[4];
            float4 xk, xv;
            eval_conv_and_norm_step<Full>(proj_row, p.k_conv, ks0, ks1, ks2, g, 0, lane, kf, xk);
            eval_conv_and_norm_step<Full>(proj_row, p.v_conv, vs0, vs1, vs2, g, 1, lane, vf, xv);
            if (p.conv_k_stash != nullptr) {
                reinterpret_cast<float4*>(p.conv_k_stash + static_cast<int64_t>(row) * k_conv_c +
                                          g * k_d)[lane] = xk;
            }
            if (p.conv_v_stash != nullptr) {
                reinterpret_cast<float4*>(p.conv_v_stash + static_cast<int64_t>(row) * k_conv_c +
                                          g * k_d)[lane] = xv;
            }
            if constexpr (IsFp8) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kf[e] = fp8x::e4m3_round(round_bf16(kf[e]));
                    vf[e] = fp8x::e4m3_round(round_bf16(vf[e]));
                }
            }
            store_bf16x4(&s_k_cur[d][4 * lane], kf);
            store_bf16x4(&s_v_cur[d][4 * lane], vf);
            if (p.kv_stash != nullptr) {
                auto* const stash = static_cast<uint16_t*>(p.kv_stash);
                const int64_t r = static_cast<int64_t>(row);
                store_bf16x4(stash + ((r * 2 + 0) * k_hkv + g) * k_d + 4 * lane, kf);
                store_bf16x4(stash + ((r * 2 + 1) * k_hkv + g) * k_d + 4 * lane, vf);
            }
        }
        if (!p.read_only_verify) {
            reinterpret_cast<float4*>(conv_k + 0 * k_conv_c + g * k_d)[lane] = ks0;
            reinterpret_cast<float4*>(conv_k + 1 * k_conv_c + g * k_d)[lane] = ks1;
            reinterpret_cast<float4*>(conv_k + 2 * k_conv_c + g * k_d)[lane] = ks2;
            reinterpret_cast<float4*>(conv_v + 0 * k_conv_c + g * k_d)[lane] = vs0;
            reinterpret_cast<float4*>(conv_v + 1 * k_conv_c + g * k_d)[lane] = vs1;
            reinterpret_cast<float4*>(conv_v + 2 * k_conv_c + g * k_d)[lane] = vs2;
        }
    }
    __syncthreads();

    const int n_past = Full ? pos0 : (pos0 < k_window ? pos0 : k_window);

    for (int d = 0; d < n_rows; ++d) {
        const int pos = pos0 + d;
        const int row = row0 + d;
        const float* const proj_row = p.proj + static_cast<int64_t>(row) * proj_cols;

        if (warp < k_gqa) {
            const float tau = log_scale_tau(pos, p.log_scaling);
            const int i = warp;
            const float4 qa = pdl_load_gpu_relaxed_f32x4(
                reinterpret_cast<const float4*>(proj_row + (g * k_gqa + i) * k_d) + lane);
            const float4 qs = ld_ro_weight_f32x4(
                reinterpret_cast<const float4*>(p.q_scale + (g * k_gqa + i) * k_d) + lane);
            float x[4];
            q_post(x, qa, qs, tau, p.log_scaling);
            reinterpret_cast<float4*>(&s_q[i][0])[lane] =
                make_float4(x[0] * k_q_scale, x[1] * k_q_scale, x[2] * k_q_scale, x[3] * k_q_scale);
            if (lane == 0) s_sink[i] = pdl_load_gpu_relaxed_f32(proj_row + k_off_sink + g * k_gqa + i);
            if (lane < k_rel_dim) {
                const float r =
                    pdl_load_gpu_relaxed_f32(proj_row + k_off_rel + (g * k_gqa + i) * k_rel_dim + lane);
                const float rs = ld_ro_weight_f32(p.r_scale + (g * k_gqa + i) * k_rel_dim + lane);
                s_rel[i][lane] = rel_post(r * rs, tau, p.log_scaling);
            }
        }
        __syncthreads();

        float qv[k_gqa][4];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            const float4 a = reinterpret_cast<const float4*>(&s_q[i][0])[lane];
            qv[i][0] = a.x; qv[i][1] = a.y; qv[i][2] = a.z; qv[i][3] = a.w;
        }

        float mrun[k_gqa];
        float lrun[k_gqa];
        float acc[k_gqa][4];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            mrun[i] = k_neg_init;
            lrun[i] = 0.0f;
            acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
        }

        auto attend_kv = [&](int dist, const float (&kf)[4], const float (&vf)[4]) {
            const float rp = (dist < k_rel_extent && lane < k_rel_dim)
                                 ? ld_ro_weight_f32(p.rel_proj + lane * k_rel_extent + dist)
                                 : 0.0f;
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                float sc = warp_reduce_sum(
                    fmaf(qv[i][0], kf[0], fmaf(qv[i][1], kf[1], fmaf(qv[i][2], kf[2], qv[i][3] * kf[3]))));
                if (dist < k_rel_extent) {
                    const float rel_term = (lane < k_rel_dim) ? (s_rel[i][lane] * rp) : 0.0f;
                    const float bias = warp_reduce_sum(rel_term);
                    sc = fmaf(round_bf16(bias), k_log2e, sc);
                }
                const float mn = fmaxf(mrun[i], sc);
                const float alpha = ex2_approx_ftz(mrun[i] - mn);
                const float pu = ex2_approx_ftz(sc - mn);
                lrun[i] = lrun[i] * alpha + pu;
                mrun[i] = mn;
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][e] = fmaf(pu, vf[e], acc[i][e] * alpha);
            }
        };

        for (int idx = warp; idx < n_past; idx += k_pg_nw) {
            int kp = idx;
            float kf[4], vf[4];
            if constexpr (Full) {
                const int lp = idx >> 4;
                const int phys = (lp >= 0 && lp < p.max_pages_per_slot) ? bt[lp] : 0;
                const int64_t sub_off = (static_cast<int64_t>(idx & 15) * k_hkv + g) * k_d;
                if constexpr (IsFp8) {
                    const auto* const kc =
                        reinterpret_cast<const uint8_t*>(static_cast<const char*>(p.k_cache) +
                                                         static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                        sub_off;
                    const auto* const vc =
                        reinterpret_cast<const uint8_t*>(static_cast<const char*>(p.v_cache) +
                                                         static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                        sub_off;
                    fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), kf);
                    fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), vf);
                } else {
                    const auto* const kc =
                        reinterpret_cast<const uint16_t*>(static_cast<const char*>(p.k_cache) +
                                                          static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                        sub_off;
                    const auto* const vc =
                        reinterpret_cast<const uint16_t*>(static_cast<const char*>(p.v_cache) +
                                                          static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                        sub_off;
                    load_bf16x4(kc + 4 * lane, kf);
                    load_bf16x4(vc + 4 * lane, vf);
                }
            } else {
                const int rslot = idx;
                kp = static_cast<int>(pdl_load_gpu_relaxed_i64(kpos + rslot));
                const int dist_check = pos - kp;
                if (kp < 0 || kp >= pos0 || dist_check < 0 || dist_check >= k_window) continue;
                const int64_t sub_off = (static_cast<int64_t>(rslot) * k_hkv + g) * k_d;
                const auto* const kc =
                    reinterpret_cast<const uint16_t*>(static_cast<const char*>(p.k_cache) +
                                                      static_cast<int64_t>(slot_id) * p.ring_slot_stride_bytes) +
                    sub_off;
                const auto* const vc =
                    reinterpret_cast<const uint16_t*>(static_cast<const char*>(p.v_cache) +
                                                      static_cast<int64_t>(slot_id) * p.ring_slot_stride_bytes) +
                    sub_off;
                load_bf16x4(kc + 4 * lane, kf);
                load_bf16x4(vc + 4 * lane, vf);
            }
            attend_kv(pos - kp, kf, vf);
        }

        for (int j = warp; j <= d; j += k_pg_nw) {
            float kf[4], vf[4];
            load_bf16x4(&s_k_cur[j][4 * lane], kf);
            load_bf16x4(&s_v_cur[j][4 * lane], vf);
            attend_kv(d - j, kf, vf);
        }

#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            *reinterpret_cast<float4*>(&s_red_o[warp][i][4 * lane]) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            if (lane == 0) {
                s_red_m[warp][i] = mrun[i];
                s_red_l[warp][i] = lrun[i];
            }
        }
        __syncthreads();

        if (warp < k_gqa) {
            const int i = warp;
            float mx = s_sink[i] * k_log2e;
#pragma unroll
            for (int w = 0; w < k_pg_nw; ++w) mx = fmaxf(mx, s_red_m[w][i]);
            float l = ex2_approx_ftz(s_sink[i] * k_log2e - mx);
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < k_pg_nw; ++w) {
                const float f = ex2_approx_ftz(s_red_m[w][i] - mx);
                l += s_red_l[w][i] * f;
                const float4 a = reinterpret_cast<const float4*>(&s_red_o[w][i][0])[lane];
                o.x = fmaf(a.x, f, o.x);
                o.y = fmaf(a.y, f, o.y);
                o.z = fmaf(a.z, f, o.z);
                o.w = fmaf(a.w, f, o.w);
            }
            const int hq = g * k_gqa + i;
            const float4 gl = pdl_load_gpu_relaxed_f32x4(
                reinterpret_cast<const float4*>(proj_row + k_off_gate + hq * k_d) + lane);
            auto* const out_ptr =
                static_cast<__nv_bfloat16*>(p.out) + (static_cast<int64_t>(row) * k_hq + hq) * k_d;
            store_gated_bf16x4(o, l > 0.0f ? __fdividef(1.0f, l) : 0.0f, gl, out_ptr + 4 * lane);
        }
        if (d + 1 < n_rows) __syncthreads();
    }

    if (!p.read_only_verify) {
        for (int d = warp; d < n_rows; d += k_pg_nw) {
            const int pos = pos0 + d;
            float kf[4], vf[4];
            load_bf16x4(&s_k_cur[d][4 * lane], kf);
            load_bf16x4(&s_v_cur[d][4 * lane], vf);
            if constexpr (Full) {
                const int lp = pos >> 4;
                const int phys = (lp >= 0 && lp < p.max_pages_per_slot) ? bt[lp] : 0;
                const int64_t sub_off = (static_cast<int64_t>(pos & 15) * k_hkv + g) * k_d;
                if constexpr (IsFp8) {
                    auto* const kd =
                        reinterpret_cast<uint8_t*>(static_cast<char*>(p.k_cache) +
                                                   static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                        sub_off;
                    auto* const vd =
                        reinterpret_cast<uint8_t*>(static_cast<char*>(p.v_cache) +
                                                   static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                        sub_off;
                    *reinterpret_cast<uint32_t*>(kd + 4 * lane) =
                        fp8x::f32x4_to_e4m3x4(kf[0], kf[1], kf[2], kf[3]);
                    *reinterpret_cast<uint32_t*>(vd + 4 * lane) =
                        fp8x::f32x4_to_e4m3x4(vf[0], vf[1], vf[2], vf[3]);
                } else {
                    auto* const kd =
                        reinterpret_cast<uint16_t*>(static_cast<char*>(p.k_cache) +
                                                    static_cast<int64_t>(phys) * p.k_page_stride_bytes) +
                        sub_off;
                    auto* const vd =
                        reinterpret_cast<uint16_t*>(static_cast<char*>(p.v_cache) +
                                                    static_cast<int64_t>(phys) * p.v_page_stride_bytes) +
                        sub_off;
                    store_bf16x4(kd + 4 * lane, kf);
                    store_bf16x4(vd + 4 * lane, vf);
                }
            } else {
                const int rslot = pos & (k_window - 1);
                const int64_t sub_off = (static_cast<int64_t>(rslot) * k_hkv + g) * k_d;
                auto* const kd =
                    reinterpret_cast<uint16_t*>(static_cast<char*>(p.k_cache) +
                                                static_cast<int64_t>(slot_id) * p.ring_slot_stride_bytes) +
                    sub_off;
                auto* const vd =
                    reinterpret_cast<uint16_t*>(static_cast<char*>(p.v_cache) +
                                                static_cast<int64_t>(slot_id) * p.ring_slot_stride_bytes) +
                    sub_off;
                store_bf16x4(kd + 4 * lane, kf);
                store_bf16x4(vd + 4 * lane, vf);
                if (g == 0 && lane == 0) kpos[rslot] = pos;
            }
        }
    }
    pdl_launch_dependents();
}

template <class Codec>
__global__ void __launch_bounds__(k_pg_nt, 2)
decode_paged_lb_kernel(DecodePaged p, uint32_t zero_opaque) {
    __shared__ alignas(16) __half s_qh[8][k_d + 8];
    __shared__ alignas(16) float s_qsum[8];
    __shared__ alignas(16) float s_rel[k_gqa][k_rel_dim];
    __shared__ float s_sink[k_gqa];
    __shared__ alignas(16) float s_red_o[k_pg_nw][k_gqa][k_d];
    __shared__ float s_red_m[k_pg_nw][k_gqa];
    __shared__ float s_red_l[k_pg_nw][k_gqa];
    __shared__ alignas(16) char s_kimg[Codec::k_key_block_bytes];
    __shared__ alignas(16) char s_vimg[Codec::k_val_block_bytes];
    __shared__ int s_meta[4];

    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const SlotInput s = p.slots_dev[b];
        s_meta[0] = s.slot_id;
        s_meta[1] = s.seq_tokens;
        s_meta[2] = s.offset_rows;
        s_meta[3] = s.draft_tokens;
    }
    for (int i = tid; i < static_cast<int>(Codec::k_key_block_bytes / 4); i += k_pg_nt) {
        reinterpret_cast<uint32_t*>(s_kimg)[i] = 0u;
    }
    for (int i = tid; i < static_cast<int>(Codec::k_val_block_bytes / 4); i += k_pg_nt) {
        reinterpret_cast<uint32_t*>(s_vimg)[i] = 0u;
    }
    __syncthreads();

    const int slot_id = s_meta[0];
    if (slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int raw_rows = 1 + (s_meta[3] > 0 ? s_meta[3] : 0);
    const int n_rows = raw_rows < k_pg_max_rows ? raw_rows : k_pg_max_rows;
    float* const conv_k = p.conv_k_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    float* const conv_v = p.conv_v_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    const int32_t* const bt =
        p.block_tables + static_cast<int64_t>(slot_id) * p.max_pages_per_slot;

    if (warp == k_gqa) {
        float4 ks0 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 0 * k_conv_c + g * k_d) + lane);
        float4 ks1 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 1 * k_conv_c + g * k_d) + lane);
        float4 ks2 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 2 * k_conv_c + g * k_d) + lane);
        float4 vs0 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 0 * k_conv_c + g * k_d) + lane);
        float4 vs1 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 1 * k_conv_c + g * k_d) + lane);
        float4 vs2 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 2 * k_conv_c + g * k_d) + lane);
        for (int d = 0; d < n_rows; ++d) {
            const int row = row0 + d;
            const float* const proj_row = p.proj + static_cast<int64_t>(row) * k_proj_cols_full;
            float kf[4], vf[4];
            float4 xk, xv;
            eval_conv_and_norm_step<true>(proj_row, p.k_conv, ks0, ks1, ks2, g, 0, lane, kf, xk);
            eval_conv_and_norm_step<true>(proj_row, p.v_conv, vs0, vs1, vs2, g, 1, lane, vf, xv);
            if (p.conv_k_stash != nullptr) {
                reinterpret_cast<float4*>(p.conv_k_stash + static_cast<int64_t>(row) * k_conv_c +
                                          g * k_d)[lane] = xk;
            }
            if (p.conv_v_stash != nullptr) {
                reinterpret_cast<float4*>(p.conv_v_stash + static_cast<int64_t>(row) * k_conv_c +
                                          g * k_d)[lane] = xv;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                kf[e] = round_bf16(kf[e]);
                vf[e] = round_bf16(vf[e]);
            }
            if (p.kv_stash != nullptr) {
                auto* const stash = static_cast<uint16_t*>(p.kv_stash);
                const int64_t r = static_cast<int64_t>(row);
                store_bf16x4(stash + ((r * 2 + 0) * k_hkv + g) * k_d + 4 * lane, kf);
                store_bf16x4(stash + ((r * 2 + 1) * k_hkv + g) * k_d + 4 * lane, vf);
            }
            Codec::pack_k_warp(kf, lane, d, s_kimg);
            Codec::pack_v_warp(vf, lane, d, s_vimg);
        }
        if (!p.read_only_verify) {
            reinterpret_cast<float4*>(conv_k + 0 * k_conv_c + g * k_d)[lane] = ks0;
            reinterpret_cast<float4*>(conv_k + 1 * k_conv_c + g * k_d)[lane] = ks1;
            reinterpret_cast<float4*>(conv_k + 2 * k_conv_c + g * k_d)[lane] = ks2;
            reinterpret_cast<float4*>(conv_v + 0 * k_conv_c + g * k_d)[lane] = vs0;
            reinterpret_cast<float4*>(conv_v + 1 * k_conv_c + g * k_d)[lane] = vs1;
            reinterpret_cast<float4*>(conv_v + 2 * k_conv_c + g * k_d)[lane] = vs2;
        }
    }
    __syncthreads();

    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int nb_past = (pos0 + k_lb_blk - 1) / k_lb_blk;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    for (int d = 0; d < n_rows; ++d) {
        const int pos = pos0 + d;
        const int row = row0 + d;
        const float* const proj_row = p.proj + static_cast<int64_t>(row) * k_proj_cols_full;

        if (warp < k_gqa) {
            const float tau = log_scale_tau(pos, p.log_scaling);
            const int i = warp;
            const float4 qa = pdl_load_gpu_relaxed_f32x4(
                reinterpret_cast<const float4*>(proj_row + (g * k_gqa + i) * k_d) + lane);
            const float4 qs = ld_ro_weight_f32x4(
                reinterpret_cast<const float4*>(p.q_scale + (g * k_gqa + i) * k_d) + lane);
            float x[4];
            q_post(x, qa, qs, tau, p.log_scaling);
            rotate_row(x, lane);
            const float qsum = store_f16_row(x, &s_qh[i][0], lane);
            if (lane == 0) {
                s_qsum[i] = koff_of<Codec>(qsum);
                s_sink[i] = pdl_load_gpu_relaxed_f32(proj_row + k_off_sink + g * k_gqa + i);
            }
            if (lane < k_rel_dim) {
                const float r =
                    pdl_load_gpu_relaxed_f32(proj_row + k_off_rel + (g * k_gqa + i) * k_rel_dim + lane);
                const float rs = ld_ro_weight_f32(p.r_scale + (g * k_gqa + i) * k_rel_dim + lane);
                s_rel[i][lane] = rel_post(r * rs, tau, p.log_scaling);
            }
        } else {
            for (int r = k_gqa; r < 8; ++r) {
                reinterpret_cast<uint2*>(&s_qh[r][0])[lane] = make_uint2(0u, 0u);
                if (lane == 0) s_qsum[r] = 0.0f;
            }
        }
        __syncthreads();

        uint32_t qf[8][2];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const __half* const row_p = &s_qh[gid][kk * 16 + t4 * 2];
            qf[kk][0] = *reinterpret_cast<const uint32_t*>(row_p);
            qf[kk][1] = *reinterpret_cast<const uint32_t*>(row_p + 8);
        }

        LbSoft<1> st;
        st.init([](int) { return 0.0f; }, lane);

        if (warp == 0) {
            typename Codec::BlockRegs own;
            own.template load<false, l2::Evict::first>(s_kimg, s_vimg, lane, 0ull);
            attend_lb_block<Codec, 1>(
                own, [&](int, int kk, int h) { return qf[kk][h]; },
                [&](int key, int qrow, float sc) -> float {
                    if (qrow >= k_gqa || key > d) return -INFINITY;
                    const int dist = d - key;
                    if (dist < k_rel_extent) {
                        float bias = 0.0f;
#pragma unroll
                        for (int rc = 0; rc < k_rel_dim; ++rc) {
                            bias = fmaf(s_rel[qrow][rc],
                                        ld_ro_weight_f32(p.rel_proj + rc * k_rel_extent + dist), bias);
                        }
                        sc = fmaf(round_bf16(bias), k_log2e, sc);
                    }
                    return sc;
                },
                st, lane, s_qsum);
        }

        for (int bi = warp; bi < nb_past; bi += k_pg_nw) {
            const int phys = (bi < p.max_pages_per_slot) ? bt[bi] : 0;
            const char* const kb = static_cast<const char*>(p.k_cache) +
                                   static_cast<int64_t>(phys) * p.k_page_stride_bytes +
                                   static_cast<int64_t>(g) * Codec::k_key_block_bytes;
            const char* const vb = static_cast<const char*>(p.v_cache) +
                                   static_cast<int64_t>(phys) * p.v_page_stride_bytes +
                                   static_cast<int64_t>(g) * Codec::k_val_block_bytes;
            typename Codec::BlockRegs regs;
            regs.template load_k<true, l2::Evict::first>(kb, lane, pol);
            regs.template load_v<true, l2::Evict::first>(vb, lane, pol);
            const int t_base = bi * k_lb_blk;
            attend_lb_block<Codec, 1>(
                regs, [&](int, int kk, int h) { return qf[kk][h]; },
                [&](int key, int qrow, float sc) -> float {
                    if (qrow >= k_gqa) return -INFINITY;
                    const int kp = t_base + key;
                    if (kp >= pos0) return -INFINITY;
                    const int dist = pos - kp;
                    if (dist < k_rel_extent) {
                        float bias = 0.0f;
#pragma unroll
                        for (int rc = 0; rc < k_rel_dim; ++rc) {
                            bias = fmaf(s_rel[qrow][rc],
                                        ld_ro_weight_f32(p.rel_proj + rc * k_rel_extent + dist), bias);
                        }
                        sc = fmaf(round_bf16(bias), k_log2e, sc);
                    }
                    return sc;
                },
                st, lane, s_qsum);
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[0][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            st.l[0][h] = l;
        }

        for (int dt = 0; dt < 8; ++dt) {
            const int r0 = 2 * t4;
            const int r1 = 2 * t4 + 1;
            if (r0 < k_gqa) {
                s_red_o[warp][r0][dt * 16 + gid] = voff_add<Codec>(st.acc[dt][0][0], st.l[0][0]);
                s_red_o[warp][r0][dt * 16 + gid + 8] = voff_add<Codec>(st.acc[dt][0][2], st.l[0][0]);
            }
            if (r1 < k_gqa) {
                s_red_o[warp][r1][dt * 16 + gid] = voff_add<Codec>(st.acc[dt][0][1], st.l[0][1]);
                s_red_o[warp][r1][dt * 16 + gid + 8] = voff_add<Codec>(st.acc[dt][0][3], st.l[0][1]);
            }
        }
        if (gid == 0) {
            for (int h = 0; h < 2; ++h) {
                const int r = 2 * t4 + h;
                if (r < k_gqa) {
                    s_red_m[warp][r] = st.m[0][h];
                    s_red_l[warp][r] = st.l[0][h];
                }
            }
        }
        __syncthreads();

        if (warp < k_gqa) {
            const int i = warp;
            float mx = s_sink[i] * k_log2e;
#pragma unroll
            for (int w = 0; w < k_pg_nw; ++w) mx = fmaxf(mx, s_red_m[w][i]);
            float l = ex2_approx_ftz(s_sink[i] * k_log2e - mx);
            float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < k_pg_nw; ++w) {
                const float f = ex2_approx_ftz(s_red_m[w][i] - mx);
                l += s_red_l[w][i] * f;
                const float4 a = reinterpret_cast<const float4*>(&s_red_o[w][i][0])[lane];
                x[0] = fmaf(a.x, f, x[0]);
                x[1] = fmaf(a.y, f, x[1]);
                x[2] = fmaf(a.z, f, x[2]);
                x[3] = fmaf(a.w, f, x[3]);
            }
            const float inv_l = l > 0.0f ? __fdividef(1.0f, l) : 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] *= inv_l;
            const int hq = g * k_gqa + i;
            auto* const out_ptr =
                static_cast<__nv_bfloat16*>(p.out) + (static_cast<int64_t>(row) * k_hq + hq) * k_d;
            write_lb_row<Codec>(
                x, out_ptr,
                [&](int dim) { return pdl_load_gpu_relaxed_f32(proj_row + k_off_gate + hq * k_d + dim); },
                lane);
        }
        if (d + 1 < n_rows) __syncthreads();
    }

    if (!p.read_only_verify) {
        for (int d = warp; d < n_rows; d += k_pg_nw) {
            const int pos = pos0 + d;
            const int lp = pos >> 4;
            const int phys = (lp >= 0 && lp < p.max_pages_per_slot) ? bt[lp] : 0;
            const int sub = pos & 15;
            char* const k_blk = static_cast<char*>(p.k_cache) +
                                static_cast<int64_t>(phys) * p.k_page_stride_bytes +
                                static_cast<int64_t>(g) * Codec::k_key_block_bytes;
            char* const v_blk = static_cast<char*>(p.v_cache) +
                                static_cast<int64_t>(phys) * p.v_page_stride_bytes +
                                static_cast<int64_t>(g) * Codec::k_val_block_bytes;
            Codec::copy_k_slot(s_kimg, d, k_blk, sub, lane);
            Codec::copy_v_slot(s_vimg, d, v_blk, sub, lane);
        }
    }
    pdl_launch_dependents();
}

template <int BK, int BV>
__global__ void __launch_bounds__(k_pg_nt, 2)
decode_paged_seal_kernel(DecodePaged p, uint32_t zero_opaque) {
    extern __shared__ __align__(16) char smc[];
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc);
    __shared__ alignas(16) float s_q[k_gqa][k_d];
    __shared__ alignas(16) float s_rel[k_gqa][k_rel_dim];
    __shared__ float s_sink[k_gqa];
    __shared__ alignas(16) uint16_t s_k_cur[k_pg_max_rows][k_d];
    __shared__ alignas(16) uint16_t s_v_cur[k_pg_max_rows][k_d];
    __shared__ alignas(16) float s_red_o[k_pg_nw][k_gqa][k_d];
    __shared__ float s_red_m[k_pg_nw][k_gqa];
    __shared__ float s_red_l[k_pg_nw][k_gqa];
    __shared__ int s_meta[4];

    const int b = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) {
        const SlotInput s = p.slots_dev[b];
        s_meta[0] = s.slot_id;
        s_meta[1] = s.seq_tokens;
        s_meta[2] = s.offset_rows;
        s_meta[3] = s.draft_tokens;
    }
    fill_seal_lut(s_lut, tid, k_pg_nt);
    __syncthreads();

    const int slot_id = s_meta[0];
    if (slot_id < 0) {
        pdl_launch_dependents();
        return;
    }

    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int raw_rows = 1 + (s_meta[3] > 0 ? s_meta[3] : 0);
    const int n_rows = raw_rows < k_pg_max_rows ? raw_rows : k_pg_max_rows;
    float* const conv_k = p.conv_k_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    float* const conv_v = p.conv_v_state_base + static_cast<int64_t>(slot_id) * p.conv_slot_stride_elems;
    auto* const k_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(p.k_sink_base) + static_cast<int64_t>(slot_id) * p.sink_slot_stride_bytes);
    auto* const v_sink = reinterpret_cast<uint16_t*>(
        static_cast<char*>(p.v_sink_base) + static_cast<int64_t>(slot_id) * p.sink_slot_stride_bytes);
    auto* const k_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(p.k_win_base) + static_cast<int64_t>(slot_id) * p.win_slot_stride_bytes);
    auto* const v_win = reinterpret_cast<uint16_t*>(
        static_cast<char*>(p.v_win_base) + static_cast<int64_t>(slot_id) * p.win_slot_stride_bytes);

    if (warp == k_gqa) {
        float4 ks0 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 0 * k_conv_c + g * k_d) + lane);
        float4 ks1 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 1 * k_conv_c + g * k_d) + lane);
        float4 ks2 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_k + 2 * k_conv_c + g * k_d) + lane);
        float4 vs0 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 0 * k_conv_c + g * k_d) + lane);
        float4 vs1 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 1 * k_conv_c + g * k_d) + lane);
        float4 vs2 = pdl_load_gpu_relaxed_f32x4(
            reinterpret_cast<const float4*>(conv_v + 2 * k_conv_c + g * k_d) + lane);
        for (int d = 0; d < n_rows; ++d) {
            const int row = row0 + d;
            const float* const proj_row = p.proj + static_cast<int64_t>(row) * k_proj_cols_full;
            float kf[4], vf[4];
            float4 xk, xv;
            eval_conv_and_norm_step<true>(proj_row, p.k_conv, ks0, ks1, ks2, g, 0, lane, kf, xk);
            eval_conv_and_norm_step<true>(proj_row, p.v_conv, vs0, vs1, vs2, g, 1, lane, vf, xv);
            if (p.conv_k_stash != nullptr) {
                reinterpret_cast<float4*>(p.conv_k_stash + static_cast<int64_t>(row) * k_conv_c +
                                          g * k_d)[lane] = xk;
            }
            if (p.conv_v_stash != nullptr) {
                reinterpret_cast<float4*>(p.conv_v_stash + static_cast<int64_t>(row) * k_conv_c +
                                          g * k_d)[lane] = xv;
            }
            rotate_seal(kf, lane);
            rotate_seal(vf, lane);
            store_bf16x4(&s_k_cur[d][4 * lane], kf);
            store_bf16x4(&s_v_cur[d][4 * lane], vf);
            if (p.kv_stash != nullptr) {
                auto* const stash = static_cast<uint16_t*>(p.kv_stash);
                const int64_t r = static_cast<int64_t>(row);
                store_bf16x4(stash + ((r * 2 + 0) * k_hkv + g) * k_d + 4 * lane, kf);
                store_bf16x4(stash + ((r * 2 + 1) * k_hkv + g) * k_d + 4 * lane, vf);
            }
        }
        if (!p.read_only_verify) {
            reinterpret_cast<float4*>(conv_k + 0 * k_conv_c + g * k_d)[lane] = ks0;
            reinterpret_cast<float4*>(conv_k + 1 * k_conv_c + g * k_d)[lane] = ks1;
            reinterpret_cast<float4*>(conv_k + 2 * k_conv_c + g * k_d)[lane] = ks2;
            reinterpret_cast<float4*>(conv_v + 0 * k_conv_c + g * k_d)[lane] = vs0;
            reinterpret_cast<float4*>(conv_v + 1 * k_conv_c + g * k_d)[lane] = vs1;
            reinterpret_cast<float4*>(conv_v + 2 * k_conv_c + g * k_d)[lane] = vs2;
        }
    }
    __syncthreads();

    const int boundary = kv::seal_boundary(pos0);
    const int32_t* const bt =
        p.block_tables + static_cast<int64_t>(slot_id) * p.max_pages_per_slot;
    constexpr std::size_t k_kb = static_cast<std::size_t>(BK * 256 + 32);
    constexpr std::size_t k_vb = static_cast<std::size_t>(BV * 256 + 32);

    for (int d = 0; d < n_rows; ++d) {
        const int pos = pos0 + d;
        const int row = row0 + d;
        const float* const proj_row = p.proj + static_cast<int64_t>(row) * k_proj_cols_full;

        if (warp < k_gqa) {
            const float tau = log_scale_tau(pos, p.log_scaling);
            const int i = warp;
            const float4 qa = pdl_load_gpu_relaxed_f32x4(
                reinterpret_cast<const float4*>(proj_row + (g * k_gqa + i) * k_d) + lane);
            const float4 qs = ld_ro_weight_f32x4(
                reinterpret_cast<const float4*>(p.q_scale + (g * k_gqa + i) * k_d) + lane);
            float x[4];
            q_post(x, qa, qs, tau, p.log_scaling);
            rotate_seal(x, lane);
            reinterpret_cast<float4*>(&s_q[i][0])[lane] =
                make_float4(x[0] * k_q_scale, x[1] * k_q_scale, x[2] * k_q_scale, x[3] * k_q_scale);
            if (lane == 0) s_sink[i] = pdl_load_gpu_relaxed_f32(proj_row + k_off_sink + g * k_gqa + i);
            if (lane < k_rel_dim) {
                const float r =
                    pdl_load_gpu_relaxed_f32(proj_row + k_off_rel + (g * k_gqa + i) * k_rel_dim + lane);
                const float rs = ld_ro_weight_f32(p.r_scale + (g * k_gqa + i) * k_rel_dim + lane);
                s_rel[i][lane] = rel_post(r * rs, tau, p.log_scaling);
            }
        }
        __syncthreads();

        float qv[k_gqa][4];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            const float4 a = reinterpret_cast<const float4*>(&s_q[i][0])[lane];
            qv[i][0] = a.x; qv[i][1] = a.y; qv[i][2] = a.z; qv[i][3] = a.w;
        }

        float mrun[k_gqa];
        float lrun[k_gqa];
        float acc[k_gqa][4];
#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            mrun[i] = k_neg_init;
            lrun[i] = 0.0f;
            acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
        }

        auto attend_kv = [&](int dist, const float (&kf)[4], const float (&vf)[4]) {
            const float rp = (dist < k_rel_extent && lane < k_rel_dim)
                                 ? ld_ro_weight_f32(p.rel_proj + lane * k_rel_extent + dist)
                                 : 0.0f;
#pragma unroll
            for (int i = 0; i < k_gqa; ++i) {
                float sc = warp_reduce_sum(
                    fmaf(qv[i][0], kf[0], fmaf(qv[i][1], kf[1], fmaf(qv[i][2], kf[2], qv[i][3] * kf[3]))));
                if (dist < k_rel_extent) {
                    const float rel_term = (lane < k_rel_dim) ? (s_rel[i][lane] * rp) : 0.0f;
                    const float bias = warp_reduce_sum(rel_term);
                    sc = fmaf(round_bf16(bias), k_log2e, sc);
                }
                const float mn = fmaxf(mrun[i], sc);
                const float alpha = ex2_approx_ftz(mrun[i] - mn);
                const float pu = ex2_approx_ftz(sc - mn);
                lrun[i] = lrun[i] * alpha + pu;
                mrun[i] = mn;
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][e] = fmaf(pu, vf[e], acc[i][e] * alpha);
            }
        };

        for (int tok = warp; tok < pos0; tok += k_pg_nw) {
            float kf[4], vf[4];
            if (tok < k_seal_sink) {
                const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + tok) * k_d;
                load_bf16x4(k_sink + off + 4 * lane, kf);
                load_bf16x4(v_sink + off + 4 * lane, vf);
            } else if (tok >= boundary) {
                const int64_t rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
                const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d;
                load_bf16x4(k_win + off + 4 * lane, kf);
                load_bf16x4(v_win + off + 4 * lane, vf);
            } else {
                const int lp = tok >> 4;
                const int phys = (lp >= 0 && lp < p.max_pages_per_slot) ? bt[lp] : 0;
                const int sub = tok & 15;
                const auto* const kc = static_cast<const char*>(p.k_cache) +
                                       static_cast<int64_t>(phys) * p.k_page_stride_bytes +
                                       static_cast<int64_t>(g) * k_kb;
                const auto* const vc = static_cast<const char*>(p.v_cache) +
                                       static_cast<int64_t>(phys) * p.v_page_stride_bytes +
                                       static_cast<int64_t>(g) * k_vb;
                const auto* const ac = static_cast<const char*>(p.aux_cache) +
                                       static_cast<int64_t>(phys) * p.aux_page_stride_bytes +
                                       static_cast<int64_t>(g) * k_seal_aux_bytes;
                float mu_k[4], mu_v[4];
                decode_seal_half_aux(ac, 0, lane, mu_k);
                decode_seal_half_aux(ac, 1, lane, mu_v);
                constexpr int k_nwk = 4 * BK;
                constexpr int k_nwv = 4 * BV;
                auto dec_bits = [&](const char* blk, int bits, int nw_tok, const float (&mu)[4],
                                    float (&out4)[4]) {
                    const auto* const words = reinterpret_cast<const uint32_t*>(blk + sub * bits * 16);
                    const uint32_t w_lane =
                        (lane < nw_tok) ? pdl_load_gpu_relaxed_u32(words + lane) : 0u;
                    const int bit0 = bits * 4 * lane;
                    const int wi0 = bit0 >> 5;
                    const int rel0 = bit0 & 31;
                    const int wi1 = (wi0 + 1 < nw_tok) ? (wi0 + 1) : 0;
                    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_lane, wi0);
                    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_lane, wi1);
                    uint32_t s2 = 0u;
                    if (bits == 3) {
                        const int wi2 = (wi1 + 1 < nw_tok) ? (wi1 + 1) : 0;
                        s2 = __shfl_sync(0xFFFFFFFFu, w_lane, wi2);
                    }
                    const float a_sc = bf16_bits_to_f32(
                        pdl_load_gpu_relaxed_u16(reinterpret_cast<const uint16_t*>(blk + bits * 256) +
                                                 sub));
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t w10 = (bits == 4) ? extract_w10<4>(s0, s1, s2, rel0 + bits * e)
                                           : ((bits == 3) ? extract_w10<3>(s0, s1, s2, rel0 + bits * e)
                                                          : extract_w10<2>(s0, s1, s2, rel0 + bits * e));
                        const uint16_t h16 = read_seal_lut(s_lut, w10);
                        out4[e] = fmaf(a_sc, __half2float(__ushort_as_half(h16)), mu[e]);
                    }
                };
                dec_bits(kc, BK, k_nwk, mu_k, kf);
                dec_bits(vc, BV, k_nwv, mu_v, vf);
            }
            attend_kv(pos - tok, kf, vf);
        }

        for (int j = warp; j <= d; j += k_pg_nw) {
            float kf[4], vf[4];
            load_bf16x4(&s_k_cur[j][4 * lane], kf);
            load_bf16x4(&s_v_cur[j][4 * lane], vf);
            attend_kv(d - j, kf, vf);
        }

#pragma unroll
        for (int i = 0; i < k_gqa; ++i) {
            *reinterpret_cast<float4*>(&s_red_o[warp][i][4 * lane]) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            if (lane == 0) {
                s_red_m[warp][i] = mrun[i];
                s_red_l[warp][i] = lrun[i];
            }
        }
        __syncthreads();

        if (warp < k_gqa) {
            const int i = warp;
            float mx = s_sink[i] * k_log2e;
#pragma unroll
            for (int w = 0; w < k_pg_nw; ++w) mx = fmaxf(mx, s_red_m[w][i]);
            float l = ex2_approx_ftz(s_sink[i] * k_log2e - mx);
            float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < k_pg_nw; ++w) {
                const float f = ex2_approx_ftz(s_red_m[w][i] - mx);
                l += s_red_l[w][i] * f;
                const float4 a = reinterpret_cast<const float4*>(&s_red_o[w][i][0])[lane];
                x[0] = fmaf(a.x, f, x[0]);
                x[1] = fmaf(a.y, f, x[1]);
                x[2] = fmaf(a.z, f, x[2]);
                x[3] = fmaf(a.w, f, x[3]);
            }
            const float inv_l = l > 0.0f ? __fdividef(1.0f, l) : 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] *= inv_l;
            unrotate_seal(x, lane);
            const int hq = g * k_gqa + i;
            const float4 gl = pdl_load_gpu_relaxed_f32x4(
                reinterpret_cast<const float4*>(proj_row + k_off_gate + hq * k_d) + lane);
            auto* const out_ptr =
                static_cast<__nv_bfloat16*>(p.out) + (static_cast<int64_t>(row) * k_hq + hq) * k_d;
            const float4 ov = make_float4(x[0], x[1], x[2], x[3]);
            store_gated_bf16x4(ov, 1.0f, gl, out_ptr + 4 * lane);
        }
        if (d + 1 < n_rows) __syncthreads();
    }

    if (!p.read_only_verify) {
        for (int d = warp; d < n_rows; d += k_pg_nw) {
            const int pos = pos0 + d;
            const uint2 k4 = reinterpret_cast<const uint2*>(&s_k_cur[d][0])[lane];
            const uint2 v4 = reinterpret_cast<const uint2*>(&s_v_cur[d][0])[lane];
            if (pos < k_seal_sink) {
                const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + pos) * k_d;
                reinterpret_cast<uint2*>(k_sink + off)[lane] = k4;
                reinterpret_cast<uint2*>(v_sink + off)[lane] = v4;
            } else {
                const int64_t rslot = (pos - k_seal_sink) & (k_seal_ring - 1);
                const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_d;
                reinterpret_cast<uint2*>(k_win + off)[lane] = k4;
                reinterpret_cast<uint2*>(v_win + off)[lane] = v4;
            }
        }
    }
    pdl_launch_dependents();
}

}  // namespace

void decode_paged_impl(const DecodePaged& args, const gpu::Facts&, const gpu::Paths&,
                       Stream stream) {
    SEPPIA_CHECK(args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "attn::decode_paged: invalid bucket_slots");
    if (args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.proj && args.slots_dev && args.q_scale && args.r_scale && args.rel_proj &&
                     args.k_conv && args.v_conv && args.conv_k_state_base &&
                     args.conv_v_state_base && args.k_cache && args.v_cache && args.out,
                 "attn::decode_paged: null pointer");
    DecodePaged a = args;
    if (a.k_page_stride_bytes <= 0) a.k_page_stride_bytes = attn_default_k_stride(a.format);
    if (a.v_page_stride_bytes <= 0) a.v_page_stride_bytes = attn_default_v_stride(a.format);
    if (a.aux_page_stride_bytes <= 0) a.aux_page_stride_bytes = attn_default_aux_stride(a.format);
    if (a.ring_slot_stride_bytes <= 0) {
        a.ring_slot_stride_bytes = static_cast<int64_t>(k_window) * k_hkv * k_d * sizeof(uint16_t);
    }

    auto cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(a.bucket_slots), static_cast<unsigned>(k_hkv));
    const bool use_pdl = pdl_device_enabled();

    if (a.window > 0) {
        SEPPIA_CHECK(a.format == kv::Format::bf16 && a.kpos_base != nullptr,
                     "attn::decode_paged: sliding requires bf16 + kpos_base");
        CUDA_CHECK(pdl_launch(decode_paged_std_kernel<false, false>, grid, dim3(k_pg_nt), 0,
                              cu_stream, use_pdl, a, 0u));
        return;
    }

    SEPPIA_CHECK(a.block_tables && a.max_pages_per_slot > 0,
                 "attn::decode_paged: full layer requires block_tables");
    if (a.format == kv::Format::bf16) {
        CUDA_CHECK(pdl_launch(decode_paged_std_kernel<true, false>, grid, dim3(k_pg_nt), 0,
                              cu_stream, use_pdl, a, 0u));
        return;
    }
    if (a.format == kv::Format::fp8) {
        CUDA_CHECK(pdl_launch(decode_paged_std_kernel<true, true>, grid, dim3(k_pg_nt), 0,
                              cu_stream, use_pdl, a, 0u));
        return;
    }
    if (kv::is_sealed(a.format)) {
        SEPPIA_CHECK(a.aux_cache && a.k_sink_base && a.v_sink_base && a.k_win_base && a.v_win_base,
                     "attn::decode_paged: sealed format requires aux/sink/win");
        constexpr std::size_t smem = static_cast<std::size_t>(k_seal_lut_bytes);
        auto run_seal = [&](auto bk_c, auto bv_c) {
            auto fn = decode_paged_seal_kernel<decltype(bk_c)::value, decltype(bv_c)::value>;
            set_dynamic_smem_once(fn, smem);
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_pg_nt), smem, cu_stream, use_pdl, a, 0u));
        };
        if (a.format == kv::Format::seal4) {
            run_seal(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        } else if (a.format == kv::Format::seal42) {
            run_seal(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        } else if (a.format == kv::Format::seal3) {
            run_seal(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
        } else {
            run_seal(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        }
        return;
    }
    dispatch_lb_format(a.format, [&](auto codec) {
        using Codec = decltype(codec);
        CUDA_CHECK(pdl_launch(decode_paged_lb_kernel<Codec>, grid, dim3(k_pg_nt), 0, cu_stream,
                              use_pdl, a, 0u));
    });
}

}  // namespace seppia::kernels::attn::detail
