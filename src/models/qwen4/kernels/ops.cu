#include "models/qwen4/kernels.h"
#include "models/common/hybrid_ops_device.cuh"

#include "core/cuda_check.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/gqa_common.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

constexpr int k_threads = 256;
constexpr int k_idx_threads = 128;

using seppia::kernels::block_reduce_sum;
using seppia::kernels::load_bf16x4;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_ldg_dep_bf16;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_f32x4;
using seppia::kernels::pdl_ldg_dep_i32;
using seppia::kernels::pdl_ldg_dep_u4;
using seppia::kernels::sigmoid_f32;
using seppia::kernels::silu_f32;
using seppia::kernels::sincos_cody_waite;
using seppia::kernels::softplus_f32;
using seppia::kernels::store_bf16x4;
using seppia::models::hybrid_ops::detail::Bf16x8;
using seppia::models::hybrid_ops::detail::emit_q8_1_lane4;
using seppia::models::hybrid_ops::detail::emit_q8_1_warp32;
using seppia::models::hybrid_ops::detail::is_aligned_16;
using seppia::models::hybrid_ops::detail::rmsnorm_neox_rope_head;
using seppia::models::hybrid_ops::detail::u4_to_bf16x8;


template <class VecT>
__global__ void __launch_bounds__(k_threads)
broadcast_hc_init_kernel(const VecT* __restrict__ embed, VecT* __restrict__ hc_state, int tokens,
                         int width, int hc_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * width;
    if (idx >= total) return;
    const std::size_t d = idx % static_cast<std::size_t>(width);
    const std::size_t t = idx / (static_cast<std::size_t>(hc_count) * width);
    seppia::kernels::pdl_wait();
    hc_state[idx] = embed[t * static_cast<std::size_t>(width) + d];
    seppia::kernels::pdl_trigger();
}


__global__ void __launch_bounds__(k_threads)
hc_silu_div_and_inject_kernel(const __nv_bfloat16* __restrict__ src,
                              const __nv_bfloat16* __restrict__ raw_inject,
                              __nv_bfloat16* __restrict__ lo_out, float* __restrict__ inject_out,
                              int lo_dim, int hc_count, bool merged_inject,
                              int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int src_stride = merged_inject ? (lo_dim + hc_count) : lo_dim;
    const std::size_t src_row = static_cast<std::size_t>(t) * src_stride;
    const std::size_t lo_row = static_cast<std::size_t>(t) * lo_dim;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    seppia::kernels::pdl_wait();
    if (q8_qs != nullptr && lo_dim == k_threads) {
        const float v = __bfloat162float(src[src_row + tid]) * inv_hc;
        const __nv_bfloat16 bf = __float2bfloat16_rn(silu_f32(v));
        lo_out[lo_row + tid] = bf;
        const std::size_t blk = static_cast<std::size_t>(t) * 8 + static_cast<std::size_t>(tid >> 5);
        emit_q8_1_warp32(__bfloat162float(bf), q8_qs + blk * 8, q8_ds + blk, tid & 31);
    } else {
        for (int c = tid; c < lo_dim; c += k_threads) {
            const float v = __bfloat162float(src[src_row + c]) * inv_hc;
            lo_out[lo_row + c] = __float2bfloat16_rn(silu_f32(v));
        }
    }
    if (inject_out != nullptr && (merged_inject || raw_inject != nullptr)) {
        const __nv_bfloat16* const inj_src =
            merged_inject ? (src + src_row + lo_dim)
                          : (raw_inject + static_cast<std::size_t>(t) * hc_count);
        for (int j = tid; j < hc_count; j += k_threads) {
            const float v = __bfloat162float(inj_src[j]) * inv_hc;
            inject_out[static_cast<std::size_t>(t) * hc_count + j] = 2.0f * sigmoid_f32(v);
        }
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(64)
hc_pre_mix_wide_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                       __nv_bfloat16* __restrict__ mixed, int hidden, int hc_count,
                       __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                       int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
                            static_cast<std::size_t>(d);
    const std::size_t base =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(hc_count) *
            static_cast<std::size_t>(hidden) +
        static_cast<std::size_t>(d);
    seppia::kernels::pdl_wait();
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * static_cast<std::size_t>(hidden);
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(d);
        taps[tap_off] = out;
    }
    if (q8_qs != nullptr) {
        const std::size_t blk = idx >> 5;
        emit_q8_1_warp32(__bfloat162float(out), q8_qs + blk * 8, q8_ds + blk,
                         static_cast<int>(threadIdx.x) & 31);
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_prefill_hc4_kernel(const Bf16x8* __restrict__ xn, const Bf16x8* __restrict__ gate,
                              Bf16x8* __restrict__ mixed, int n_vec, Bf16x8* __restrict__ taps,
                              int num_taps, int tap_slot) {
    const int vd = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (vd >= n_vec) return;
    const int t = static_cast<int>(blockIdx.y);
    const std::size_t nv = static_cast<std::size_t>(n_vec);
    const std::size_t base = static_cast<std::size_t>(t) * 4u * nv + static_cast<std::size_t>(vd);
    const uint64_t pol_first = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * nv;
        const Bf16x8 xv = u4_to_bf16x8(
            seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(xn + off, pol_first));
        const Bf16x8 gv = u4_to_bf16x8(
            seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(gate + off,
                                                                              pol_first));
        a0 = fmaf(__low2float(xv.p0), sigmoid_f32(__low2float(gv.p0)), a0);
        a1 = fmaf(__high2float(xv.p0), sigmoid_f32(__high2float(gv.p0)), a1);
        a2 = fmaf(__low2float(xv.p1), sigmoid_f32(__low2float(gv.p1)), a2);
        a3 = fmaf(__high2float(xv.p1), sigmoid_f32(__high2float(gv.p1)), a3);
        a4 = fmaf(__low2float(xv.p2), sigmoid_f32(__low2float(gv.p2)), a4);
        a5 = fmaf(__high2float(xv.p2), sigmoid_f32(__high2float(gv.p2)), a5);
        a6 = fmaf(__low2float(xv.p3), sigmoid_f32(__low2float(gv.p3)), a6);
        a7 = fmaf(__high2float(xv.p3), sigmoid_f32(__high2float(gv.p3)), a7);
    }

    Bf16x8 out{};
    out.p0 = __floats2bfloat162_rn(a0 * 0.25f, a1 * 0.25f);
    out.p1 = __floats2bfloat162_rn(a2 * 0.25f, a3 * 0.25f);
    out.p2 = __floats2bfloat162_rn(a4 * 0.25f, a5 * 0.25f);
    out.p3 = __floats2bfloat162_rn(a6 * 0.25f, a7 * 0.25f);
    const std::size_t idx = static_cast<std::size_t>(t) * nv + static_cast<std::size_t>(vd);
    seppia::kernels::l2::st16<seppia::kernels::l2::Evict::none>(mixed + idx, bf16x8_to_u4(out), 0);
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                nv +
            static_cast<std::size_t>(vd);
        seppia::kernels::l2::st16<seppia::kernels::l2::Evict::first>(
            taps + tap_off, bf16x8_to_u4(out), pol_first);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_vec8_kernel(const Bf16x8* __restrict__ xn, const Bf16x8* __restrict__ gate,
                       Bf16x8* __restrict__ mixed, int tokens, int n_vec, int hc_count,
                       Bf16x8* __restrict__ taps, int num_taps, int tap_slot,
                       int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * n_vec;
    if (idx >= total) return;
    const std::size_t t = idx / static_cast<std::size_t>(n_vec);
    const std::size_t vd = idx - t * static_cast<std::size_t>(n_vec);
    const std::size_t base = t * static_cast<std::size_t>(hc_count) * n_vec + vd;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * n_vec;
        const Bf16x8 xv = xn[off];
        const Bf16x8 gv = gate[off];
        a0 = fmaf(__low2float(xv.p0), sigmoid_f32(__low2float(gv.p0)), a0);
        a1 = fmaf(__high2float(xv.p0), sigmoid_f32(__high2float(gv.p0)), a1);
        a2 = fmaf(__low2float(xv.p1), sigmoid_f32(__low2float(gv.p1)), a2);
        a3 = fmaf(__high2float(xv.p1), sigmoid_f32(__high2float(gv.p1)), a3);
        a4 = fmaf(__low2float(xv.p2), sigmoid_f32(__low2float(gv.p2)), a4);
        a5 = fmaf(__high2float(xv.p2), sigmoid_f32(__high2float(gv.p2)), a5);
        a6 = fmaf(__low2float(xv.p3), sigmoid_f32(__low2float(gv.p3)), a6);
        a7 = fmaf(__high2float(xv.p3), sigmoid_f32(__high2float(gv.p3)), a7);
    }
    const float hc_f = static_cast<float>(hc_count);
    Bf16x8 out{};
    out.p0 = __floats2bfloat162_rn(a0 / hc_f, a1 / hc_f);
    out.p1 = __floats2bfloat162_rn(a2 / hc_f, a3 / hc_f);
    out.p2 = __floats2bfloat162_rn(a4 / hc_f, a5 / hc_f);
    out.p3 = __floats2bfloat162_rn(a6 / hc_f, a7 / hc_f);
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (t * static_cast<std::size_t>(num_taps) + static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(n_vec) +
            vd;
        taps[tap_off] = out;
    }
    if (q8_qs != nullptr) {
        const std::size_t blk = idx >> 2;
        emit_q8_1_lane4(out, q8_qs + blk * 8, q8_ds + blk, static_cast<int>(threadIdx.x) & 3);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                  __nv_bfloat16* __restrict__ mixed, int tokens, int hidden, int hc_count,
                  __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx - static_cast<std::size_t>(t) * hidden);
    const std::size_t base = static_cast<std::size_t>(t) * hc_count * hidden + d;
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * hidden;
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(d);
        taps[tap_off] = out;
    }
}


__global__ void __launch_bounds__(k_threads)
ple_gate_value_kernel(const __nv_bfloat16* __restrict__ key_normed,
                      const __nv_bfloat16* __restrict__ query_normed,
                      const __nv_bfloat16* __restrict__ value,
                      __nv_bfloat16* __restrict__ gated_out, int hc_count, int hidden,
                      float inv_sqrt_hidden) {
    __shared__ float smem[k_threads >> 5];
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const std::size_t hc_off = static_cast<std::size_t>(tc) * hidden;
    const std::size_t v_off = static_cast<std::size_t>(t) * hidden;

    seppia::kernels::pdl_wait();
    float dot = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        dot = fmaf(__bfloat162float(key_normed[hc_off + d]),
                   __bfloat162float(query_normed[hc_off + d]), dot);
    }
    const float s = block_reduce_sum(dot, smem) * inv_sqrt_hidden;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sg = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = sigmoid_f32(sg * mag);

    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        gated_out[hc_off + d] = __float2bfloat16_rn(__bfloat162float(value[v_off + d]) * g);
    }
    seppia::kernels::pdl_trigger();
}

// Explicit 9-slot register shift avoids dynamic local-array indexing (zero spills on K=4, D=3).
__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_kernel(const __nv_bfloat16* __restrict__ x_norm,
                             const __nv_bfloat16* __restrict__ gated_val,
                             const float* __restrict__ conv_w, const float* state_in,
                             float* state_out, __nv_bfloat16* __restrict__ hc_state,
                             int tokens, int channels, float* __restrict__ state_snapshots,
                             int commit_tokens, int eff_snap) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    float s0 = state_in ? state_in[0 * C + c] : 0.0f;
    float s1 = state_in ? state_in[1 * C + c] : 0.0f;
    float s2 = state_in ? state_in[2 * C + c] : 0.0f;
    float s3 = state_in ? state_in[3 * C + c] : 0.0f;
    float s4 = state_in ? state_in[4 * C + c] : 0.0f;
    float s5 = state_in ? state_in[5 * C + c] : 0.0f;
    float s6 = state_in ? state_in[6 * C + c] : 0.0f;
    float s7 = state_in ? state_in[7 * C + c] : 0.0f;
    float s8 = state_in ? state_in[8 * C + c] : 0.0f;

    const int commit_at = (commit_tokens >= 0 && commit_tokens <= tokens) ? commit_tokens : tokens;
    seppia::kernels::pdl_wait();
    if (commit_at == 0 && state_out != nullptr && state_out != state_in) {
        state_out[0 * C + c] = s0;
        state_out[1 * C + c] = s1;
        state_out[2 * C + c] = s2;
        state_out[3 * C + c] = s3;
        state_out[4 * C + c] = s4;
        state_out[5 * C + c] = s5;
        state_out[6 * C + c] = s6;
        state_out[7 * C + c] = s7;
        state_out[8 * C + c] = s8;
    }

    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const float xt = __bfloat162float(x_norm[off]);
        const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = s4;
        s4 = s5;
        s5 = s6;
        s6 = s7;
        s7 = s8;
        s8 = xt;

        if (state_snapshots != nullptr && t < eff_snap) {
            float* snap = state_snapshots + static_cast<std::size_t>(t) * 9 * C;
            snap[0 * C + c] = s0;
            snap[1 * C + c] = s1;
            snap[2 * C + c] = s2;
            snap[3 * C + c] = s3;
            snap[4 * C + c] = s4;
            snap[5 * C + c] = s5;
            snap[6 * C + c] = s6;
            snap[7 * C + c] = s7;
            snap[8 * C + c] = s8;
        }
        if (state_out != nullptr && (t + 1) == commit_at) {
            state_out[0 * C + c] = s0;
            state_out[1 * C + c] = s1;
            state_out[2 * C + c] = s2;
            state_out[3 * C + c] = s3;
            state_out[4 * C + c] = s4;
            state_out[5 * C + c] = s5;
            state_out[6 * C + c] = s6;
            state_out[7 * C + c] = s7;
            state_out[8 * C + c] = s8;
        }
    }
    seppia::kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_deferred_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                      const __nv_bfloat16* __restrict__ gated_val,
                                      const float* __restrict__ conv_w,
                                      const float* __restrict__ state_in,
                                      __nv_bfloat16* __restrict__ hc_state,
                                      __nv_bfloat16* __restrict__ conv_in_stash, int tokens,
                                      int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    float s0 = state_in ? state_in[0 * C + c] : 0.0f;
    float s1 = state_in ? state_in[1 * C + c] : 0.0f;
    float s2 = state_in ? state_in[2 * C + c] : 0.0f;
    float s3 = state_in ? state_in[3 * C + c] : 0.0f;
    float s4 = state_in ? state_in[4 * C + c] : 0.0f;
    float s5 = state_in ? state_in[5 * C + c] : 0.0f;
    float s6 = state_in ? state_in[6 * C + c] : 0.0f;
    float s7 = state_in ? state_in[7 * C + c] : 0.0f;
    float s8 = state_in ? state_in[8 * C + c] : 0.0f;

    seppia::kernels::pdl_wait();
    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const __nv_bfloat16 x_raw = x_norm[off];
        if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
        const float xt = __bfloat162float(x_raw);
        const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = s4;
        s4 = s5;
        s5 = s6;
        s6 = s7;
        s7 = s8;
        s8 = xt;
    }
    seppia::kernels::pdl_trigger();
}

__device__ __forceinline__ float fetch_ple_tree_anc(const __nv_bfloat16* __restrict__ x_norm,
                                                    const float* __restrict__ state_in,
                                                    std::size_t C, int c, int idx) {
    if (idx >= 0) return __bfloat162float(x_norm[static_cast<std::size_t>(idx) * C + c]);
    return state_in ? state_in[static_cast<std::size_t>(9 + idx) * C + c] : 0.0f;
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_tree_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                  const __nv_bfloat16* __restrict__ gated_val,
                                  const float* __restrict__ conv_w,
                                  const float* __restrict__ state_in,
                                  __nv_bfloat16* __restrict__ hc_state,
                                  __nv_bfloat16* __restrict__ conv_in_stash, int tokens,
                                  int channels, const kernels::TreeSpec* __restrict__ tree_spec) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    seppia::kernels::pdl_wait();
    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const __nv_bfloat16 x_raw = x_norm[off];
        if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
        const float xt = __bfloat162float(x_raw);
        const float h0 = fetch_ple_tree_anc(x_norm, state_in, C, c, tree_spec->ple_anc[t][0]);
        const float h1 = fetch_ple_tree_anc(x_norm, state_in, C, c, tree_spec->ple_anc[t][1]);
        const float h2 = fetch_ple_tree_anc(x_norm, state_in, C, c, tree_spec->ple_anc[t][2]);
        const float acc = fmaf(w3, xt, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));
    }
    seppia::kernels::pdl_trigger();
}

__device__ __forceinline__ float select_slot9(int slot, float o0, float o1, float o2, float o3,
                                              float o4, float o5, float o6, float o7, float o8) {
    if (slot <= 3) {
        if (slot <= 1) return slot == 0 ? o0 : o1;
        return slot == 2 ? o2 : o3;
    }
    if (slot <= 5) return slot == 4 ? o4 : o5;
    if (slot <= 7) return slot == 6 ? o6 : o7;
    return o8;
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_commit_kernel(const __nv_bfloat16* __restrict__ conv_in_stash,
                                    float* __restrict__ state, int channels,
                                    const kernels::TreeCommit* __restrict__ commit_dev,
                                    int linear_count,
                                    const int32_t* __restrict__ linear_count_dev) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;
    const int n = commit_dev ? commit_dev->count
                             : (linear_count_dev ? *linear_count_dev : linear_count);
    if (n <= 0) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float o0 = state[0 * C + c];
    const float o1 = state[1 * C + c];
    const float o2 = state[2 * C + c];
    const float o3 = state[3 * C + c];
    const float o4 = state[4 * C + c];
    const float o5 = state[5 * C + c];
    const float o6 = state[6 * C + c];
    const float o7 = state[7 * C + c];
    const float o8 = state[8 * C + c];

    auto resolve = [&](int j) -> float {
        const int src_i = n - 9 + j;
        if (src_i < 0) return select_slot9(src_i + 9, o0, o1, o2, o3, o4, o5, o6, o7, o8);
        const int tok = commit_dev ? static_cast<int>(commit_dev->path[src_i]) : src_i;
        return __bfloat162float(conv_in_stash[static_cast<std::size_t>(tok) * C + c]);
    };

    state[0 * C + c] = resolve(0);
    state[1 * C + c] = resolve(1);
    state[2 * C + c] = resolve(2);
    state[3 * C + c] = resolve(3);
    state[4 * C + c] = resolve(4);
    state[5 * C + c] = resolve(5);
    state[6 * C + c] = resolve(6);
    state[7 * C + c] = resolve(7);
    state[8 * C + c] = resolve(8);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_fp8_kernel(const uint8_t* __restrict__ src, float scale, int elems,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(seppia::kernels::fp8x::e4m3x2_to_f32x2(src[idx]).x * scale);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f16_kernel(const __half* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(__half2float(src[idx]));
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f32_kernel(const float* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(src[idx]);
}

template <weights::Storage k_fmt>
__device__ __forceinline__ constexpr int ple_block_bytes() {
    static_assert(k_fmt == weights::Storage::iq4_nl || k_fmt == weights::Storage::q4_1 ||
                  k_fmt == weights::Storage::q8_0 || k_fmt == weights::Storage::fp8_e4m3 ||
                  k_fmt == weights::Storage::bf16);
    if constexpr (k_fmt == weights::Storage::bf16) return 64;
    if constexpr (k_fmt == weights::Storage::fp8_e4m3) return 32;
    if constexpr (k_fmt == weights::Storage::q8_0) return 34;
    if constexpr (k_fmt == weights::Storage::q4_1) return 20;
    return 18;
}

template <weights::Storage k_fmt>
__device__ __forceinline__ __nv_bfloat16 ple_dequant_elem(const uint8_t* bp, int off,
                                                          float fp8_scale = 1.0f) {
    if constexpr (k_fmt == weights::Storage::fp8_e4m3) {
        const float2 v = kernels::fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(bp[off]));
        return __float2bfloat16_rn(v.x * fp8_scale);
    } else if constexpr (k_fmt == weights::Storage::bf16) {
        (void)fp8_scale;
        return __ushort_as_bfloat16(kernels::load_u16_unaligned(bp + off * 2));
    } else {
        (void)fp8_scale;
        const float d = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp));
        if constexpr (k_fmt == weights::Storage::q8_0) {
            return __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>(bp[2 + off])) * d);
        } else if constexpr (k_fmt == weights::Storage::q4_1) {
            const float m = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp + 2));
            const uint8_t qb = bp[4 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(nib) * d + m);
        } else {
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(kernels::iq4nl_value(nib)) * d);
        }
    }
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_q4_1_kernel(const uint8_t* __restrict__ src, int elems,
                        __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    const int blk = idx >> 5;
    const int off = idx & 31;
    const uint8_t* bp = src + static_cast<std::size_t>(blk) * std::size_t{20};
    dst[idx] = ple_dequant_elem<weights::Storage::q4_1>(bp, off);
}


__global__ void __launch_bounds__(k_idx_threads)
qsa_idx_prep_bf16_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                         const float* __restrict__ q_norm_w, __nv_bfloat16* q_out,
                         __nv_bfloat16* __restrict__ k_out, int idx_q_heads, int idx_kv_heads,
                         int q_slots, int total_slots, int head_dim, int rotary_dim, float eps,
                         float neg_2_log_theta_over_d, int64_t pos0,
                         const int64_t* __restrict__ pos_dev,
                         const int8_t* __restrict__ tree_depth_dev) {
    __shared__ float smem[k_idx_threads >> 5];
    __shared__ float s_rot[k_idx_threads];

    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk / total_slots;
    const int slot = blk - token * total_slots;
    const int tid = static_cast<int>(threadIdx.x);

    seppia::kernels::pdl_wait();
    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        if (tid < head_dim) {
            const std::size_t src_off = static_cast<std::size_t>(token) * src_row_stride +
                                        static_cast<std::size_t>(idx_q_heads + kh) * head_dim + tid;
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * idx_kv_heads + kh) * head_dim + tid;
            k_out[dst_off] = qk_src[src_off];
        }
        seppia::kernels::pdl_trigger();
        return;
    }

    const __nv_bfloat16* src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                               static_cast<std::size_t>(slot) * head_dim;
    __nv_bfloat16* dst = q_out + (static_cast<std::size_t>(token) * idx_q_heads + slot) * head_dim;

    const int64_t delta =
        tree_depth_dev != nullptr ? static_cast<int64_t>(tree_depth_dev[token])
                                  : static_cast<int64_t>(token);
    const int64_t pos = pos_dev != nullptr ? (pos_dev[0] + delta) : (pos0 + delta);
    rmsnorm_neox_rope_head<k_idx_threads>(src, q_norm_w, dst, head_dim, rotary_dim, eps,
                                          neg_2_log_theta_over_d, pos, true, smem, s_rot);
    seppia::kernels::pdl_trigger();
}

}  // namespace

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream) {
    if (tokens <= 0) return;
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if ((hidden & 7) == 0 && is_aligned_16(embed) && is_aligned_16(hc_state)) {
        const int n_vec = hidden >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * n_vec;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        CUDA_CHECK(seppia::kernels::pdl_launch(
            broadcast_hc_init_kernel<Bf16x8>, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            reinterpret_cast<const Bf16x8*>(embed), reinterpret_cast<Bf16x8*>(hc_state), tokens,
            n_vec, hc_count));
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        CUDA_CHECK(seppia::kernels::pdl_launch(
            broadcast_hc_init_kernel<__nv_bfloat16>, dim3(grid), dim3(k_threads), 0, stream,
            use_pdl, embed, hc_state, tokens, hidden, hc_count));
    }
}


bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && (lo_dim == k_threads);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(
        hc_silu_div_and_inject_kernel, dim3(static_cast<unsigned>(tokens)), dim3(k_threads), 0,
        stream, use_pdl, src, raw_inject, lo_out, inject_out, lo_dim, hc_count, merged_inject,
        emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr));
    return emit_q8;
}

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps, int num_taps, int tap_slot,
                int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool write_tap = (taps != nullptr) && (num_taps > 0) && (tap_slot >= 0) &&
                           (tap_slot < num_taps);
    const bool tap_aligned = !write_tap || is_aligned_16(taps);
    if (tokens <= 16 && (hidden & 63) == 0) {
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
        const dim3 grid(static_cast<unsigned>(hidden >> 6), static_cast<unsigned>(tokens));
        CUDA_CHECK(seppia::kernels::pdl_launch(
            hc_pre_mix_wide_kernel, grid, dim3(64), 0, stream, pdl_device_enabled(), xn, gate, mixed,
            hidden, hc_count, write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr,
            num_taps, tap_slot, emit_q8 ? q8_qs : nullptr,
            emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr));
        return emit_q8;
    }
    if ((hidden & 7) == 0 && is_aligned_16(xn) && is_aligned_16(gate) && is_aligned_16(mixed) &&
        tap_aligned) {
        const int n_vec = hidden >> 3;
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
        if (hc_count == 4 && !emit_q8 && tokens <= 65535) {
            const dim3 grid(static_cast<unsigned>(math::ceil_div(n_vec, k_threads)),
                            static_cast<unsigned>(tokens));
            hc_pre_mix_prefill_hc4_kernel<<<grid, k_threads, 0, stream>>>(
                reinterpret_cast<const Bf16x8*>(xn), reinterpret_cast<const Bf16x8*>(gate),
                reinterpret_cast<Bf16x8*>(mixed), n_vec,
                write_tap ? reinterpret_cast<Bf16x8*>(taps) : nullptr, num_taps, tap_slot);
            CUDA_CHECK(cudaGetLastError());
            return false;
        }
        const std::size_t total = static_cast<std::size_t>(tokens) * n_vec;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        hc_pre_mix_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(xn), reinterpret_cast<const Bf16x8*>(gate),
            reinterpret_cast<Bf16x8*>(mixed), tokens, n_vec, hc_count,
            write_tap ? reinterpret_cast<Bf16x8*>(taps) : nullptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
        CUDA_CHECK(cudaGetLastError());
        return emit_q8;
    }
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    hc_pre_mix_kernel<<<grid, k_threads, 0, stream>>>(
        xn, gate, mixed, tokens, hidden, hc_count,
        write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr, num_taps, tap_slot);
    CUDA_CHECK(cudaGetLastError());
    return false;
}


void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * hc_count);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hidden));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(ple_gate_value_kernel, dim3(grid), dim3(k_threads), 0,
                                           stream, use_pdl, key_normed, query_normed, value,
                                           gated_out, hc_count, hidden, inv_sqrt_h));
}

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream, float* state_snapshots,
                                 int commit_tokens, int snap_tokens) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4: ple_dilated_conv1d_silu_add requires conv_k=4, dilation=3");
    SEPPIA_CHECK(snap_tokens <= tokens, "qwen4: ple_dilated_conv1d_silu_add snap_tokens > tokens");
    const int eff_snap = snap_tokens < 0 ? tokens : snap_tokens;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(
        ple_dilated_conv_k4d3_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl, x_norm,
        gated_val, conv_w, state_in, state_out, hc_state, tokens, channels, state_snapshots,
        commit_tokens, eff_snap));
}

void ple_dilated_conv1d_silu_add_deferred(const __nv_bfloat16* x_norm,
                                          const __nv_bfloat16* gated_val, const float* conv_w,
                                          const float* state_in, __nv_bfloat16* hc_state,
                                          __nv_bfloat16* conv_in_stash, int tokens, int channels,
                                          int conv_k, int dilation,
                                          const kernels::TreeSpec* tree_spec, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4: ple_dilated_conv1d_silu_add_deferred requires conv_k=4, dilation=3");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if (tree_spec != nullptr) {
        SEPPIA_CHECK(tokens <= kernels::k_max_tree_nodes,
                     "qwen4: ple_dilated_conv1d_silu_add_deferred tree tokens > 8");
        CUDA_CHECK(seppia::kernels::pdl_launch(
            ple_dilated_conv_k4d3_tree_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            x_norm, gated_val, conv_w, state_in, hc_state, conv_in_stash, tokens, channels,
            tree_spec));
    } else {
        CUDA_CHECK(seppia::kernels::pdl_launch(
            ple_dilated_conv_k4d3_deferred_kernel, dim3(grid), dim3(k_threads), 0, stream, use_pdl,
            x_norm, gated_val, conv_w, state_in, hc_state, conv_in_stash, tokens, channels));
    }
}

void ple_dilated_conv1d_commit(const __nv_bfloat16* conv_in_stash, float* state, int channels,
                               const kernels::TreeCommit* commit_dev, int linear_count,
                               cudaStream_t stream, const int32_t* linear_count_dev) {
    if (channels <= 0 ||
        (commit_dev == nullptr && linear_count_dev == nullptr && linear_count <= 0)) {
        return;
    }
    SEPPIA_CHECK(conv_in_stash != nullptr && state != nullptr,
                 "qwen4::ple_dilated_conv1d_commit: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    ple_dilated_conv_k4d3_commit_kernel<<<grid, k_threads, 0, stream>>>(
        conv_in_stash, state, channels, commit_dev, linear_count, linear_count_dev);
    CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ uint64_t ple_hash_row_id(const PleDeviceParams& p,
                                                    const int32_t* __restrict__ tokens,
                                                    const int32_t* __restrict__ prev_tokens,
                                                    const int8_t* __restrict__ tree_parent,
                                                    int tok_idx, int head) {
    const int n_gram = p.ngram_size;
    const int n_prev = n_gram - 1;
    const int target_n = (head / p.heads_per_ngram) + 2;
    const int32_t eos = p.eos_token_id;
    const int32_t cur = tokens[tok_idx];
    const uint64_t c0 = static_cast<uint64_t>(
        cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(p.fallback_token_id));
    uint64_t mixed = c0 * p.multipliers[0];
    bool cut = false;
    int node = tok_idx;
    int prev_back = 0;
    for (int s = 1; s < target_n; ++s) {
        int32_t t = -1;
        if (!cut) {
            if (node >= 0) {
                node = (tree_parent != nullptr) ? static_cast<int>(tree_parent[node]) : (node - 1);
            }
            if (node >= 0) {
                t = tokens[node];
            } else {
                ++prev_back;
                const int pi = n_prev - prev_back;
                if (pi >= 0 && prev_tokens != nullptr) {
                    t = prev_tokens[pi];
                }
            }
        }
        int64_t cs = eos;
        if (cut || t < 0 || t == eos) {
            cut = true;
            cs = eos;
        } else {
            cs = static_cast<int64_t>(t);
        }
        mixed ^= static_cast<uint64_t>(cs) * p.multipliers[s];
    }
    return (mixed % static_cast<uint64_t>(p.head_vocab_sizes[head])) +
           static_cast<uint64_t>(p.head_offsets[head]);
}

constexpr int k_ple_uva_warps = 4;
constexpr int k_ple_uva_threads = k_ple_uva_warps * 32;

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_hd128_kernel(const uint8_t* __restrict__ table_dev, PleDeviceParams params,
                                    const int32_t* __restrict__ tokens_dev,
                                    const int32_t* __restrict__ prev_tokens_dev,
                                    const int8_t* __restrict__ tree_parent_dev, int tokens,
                                    __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();
    constexpr int k_row_bytes = 4 * k_block_bytes;
    constexpr int k_row_u32 = k_row_bytes / 4;
    static_assert(k_row_bytes % 4 == 0);

    __shared__ uint32_t smem_rows[k_ple_uva_warps][k_row_u32];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = tokens * params.n_heads;
    if (row_linear >= total_out_rows) return;

    const int tok_idx = row_linear / params.n_heads;
    const int head = row_linear - tok_idx * params.n_heads;

    seppia::kernels::pdl_wait();
    uint64_t row_id = 0;
    if (lane == 0) {
        row_id = ple_hash_row_id(params, tokens_dev, prev_tokens_dev, tree_parent_dev, tok_idx, head);
    }
    const uint32_t row_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t row_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(row_hi) << 32) | static_cast<uint64_t>(row_lo);
    if (row_id >= params.total_rows) {
        seppia::kernels::pdl_trigger();
        return;
    }

    const auto* src_u32 =
        reinterpret_cast<const uint32_t*>(table_dev + row_id * static_cast<std::size_t>(k_row_bytes));
#pragma unroll
    for (int i = lane; i < k_row_u32; i += 32) {
        smem_rows[warp][i] = src_u32[i];
    }
    __syncwarp();

    const auto* raw = reinterpret_cast<const uint8_t*>(smem_rows[warp]);
    __nv_bfloat16* dst = out_bf16 + static_cast<std::size_t>(row_linear) * std::size_t{128};
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        dst[blk * 32 + lane] =
            ple_dequant_elem<k_fmt>(raw + blk * k_block_bytes, lane, params.fp8_scale);
    }
    seppia::kernels::pdl_trigger();
}

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_generic_kernel(const uint8_t* __restrict__ table_dev, PleDeviceParams params,
                                      const int32_t* __restrict__ tokens_dev,
                                      const int32_t* __restrict__ prev_tokens_dev,
                                      const int8_t* __restrict__ tree_parent_dev, int tokens,
                                      __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();

    __shared__ uint8_t smem_blk[k_ple_uva_warps][k_block_bytes];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = tokens * params.n_heads;
    if (row_linear >= total_out_rows) return;

    const int tok_idx = row_linear / params.n_heads;
    const int head = row_linear - tok_idx * params.n_heads;

    uint64_t row_id = 0;
    if (lane == 0) {
        row_id = ple_hash_row_id(params, tokens_dev, prev_tokens_dev, tree_parent_dev, tok_idx, head);
    }
    const uint32_t row_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t row_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(row_hi) << 32) | static_cast<uint64_t>(row_lo);
    if (row_id >= params.total_rows) return;

    const int n_blocks = params.head_dim / 32;
    const std::size_t row_bytes =
        static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(k_block_bytes);
    const uint8_t* src_row = table_dev + row_id * row_bytes;
    __nv_bfloat16* dst =
        out_bf16 + static_cast<std::size_t>(row_linear) * static_cast<std::size_t>(params.head_dim);

    for (int blk = 0; blk < n_blocks; ++blk) {
#pragma unroll
        for (int i = lane; i < k_block_bytes; i += 32) {
            smem_blk[warp][i] = src_row[static_cast<std::size_t>(blk) * k_block_bytes + i];
        }
        __syncwarp();
        dst[blk * 32 + lane] = ple_dequant_elem<k_fmt>(smem_blk[warp], lane, params.fp8_scale);
        __syncwarp();
    }
}

template <weights::Storage k_fmt>
void launch_ple_uva_gather_dequant(const uint8_t* table_u8, const PleDeviceParams& params,
                                   const int32_t* tokens_dev, const int32_t* prev_tokens_dev,
                                   const int8_t* tree_parent_dev, int tokens,
                                   __nv_bfloat16* out_bf16, cudaStream_t stream) {
    const int total_out_rows = tokens * params.n_heads;
    const unsigned grid =
        static_cast<unsigned>(math::ceil_div(total_out_rows, k_ple_uva_warps));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    if (params.head_dim == 128 && (reinterpret_cast<std::uintptr_t>(table_u8) & 3u) == 0u) {
        auto hd128_fn = ple_uva_gather_dequant_hd128_kernel<k_fmt>;
        CUDA_CHECK(seppia::kernels::pdl_launch(
            hd128_fn, dim3(grid), dim3(k_ple_uva_threads), 0, stream, use_pdl, table_u8, params,
            tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16));
    } else {
        ple_uva_gather_dequant_generic_kernel<k_fmt><<<grid, k_ple_uva_threads, 0, stream>>>(
            table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16);
        CUDA_CHECK(cudaGetLastError());
    }
}

void ple_uva_gather_dequant(weights::Storage storage, const void* table_dev,
                            const PleDeviceParams& params, const int32_t* tokens_dev,
                            const int32_t* prev_tokens_dev, const int8_t* tree_parent_dev,
                            int tokens, __nv_bfloat16* out_bf16, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(table_dev != nullptr && tokens_dev != nullptr && out_bf16 != nullptr,
                 "qwen4::ple_uva_gather_dequant: null pointer");
    SEPPIA_CHECK(params.ngram_size >= 2 && params.ngram_size <= k_max_ple_ngram &&
                     params.n_heads > 0 && params.n_heads <= k_max_ple_heads &&
                     params.heads_per_ngram > 0 && params.head_dim > 0 &&
                     (params.head_dim % 32) == 0,
                 "qwen4::ple_uva_gather_dequant: invalid PleDeviceParams");
    const auto* table_u8 = static_cast<const uint8_t*>(table_dev);
    switch (storage) {
        case weights::Storage::iq4_nl:
            launch_ple_uva_gather_dequant<weights::Storage::iq4_nl>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        case weights::Storage::q4_1:
            launch_ple_uva_gather_dequant<weights::Storage::q4_1>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        case weights::Storage::q8_0:
            launch_ple_uva_gather_dequant<weights::Storage::q8_0>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        case weights::Storage::fp8_e4m3:
            SEPPIA_CHECK(std::isfinite(params.fp8_scale) && params.fp8_scale > 0.0f,
                         "qwen4::ple_uva_gather_dequant: invalid fp8_scale");
            launch_ple_uva_gather_dequant<weights::Storage::fp8_e4m3>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        case weights::Storage::bf16:
            launch_ple_uva_gather_dequant<weights::Storage::bf16>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16,
                stream);
            break;
        default:
            SEPPIA_CHECK(false, "qwen4::ple_uva_gather_dequant: unsupported PLE storage");
    }
}

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream) {
    if (elems <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(elems, k_threads));
    if (storage == weights::Storage::fp8_e4m3) {
        dequant_ple_fp8_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), scale, elems, dst);
    } else if (storage == weights::Storage::f16) {
        dequant_ple_f16_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const __half*>(src), elems, dst);
    } else if (storage == weights::Storage::f32) {
        dequant_ple_f32_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const float*>(src), elems, dst);
    } else if (storage == weights::Storage::q4_1) {
        SEPPIA_CHECK((elems & 31) == 0, "qwen4: q4_1 PLE elems must be a multiple of 32");
        dequant_ple_q4_1_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), elems, dst);
    } else {
        SEPPIA_CHECK(false, "qwen4: unsupported scalar PLE storage");
    }
    CUDA_CHECK(cudaGetLastError());
}


__global__ void __launch_bounds__(k_threads)
mtp_add_broadcast_kernel(const __nv_bfloat16* __restrict__ h_proj,
                         const __nv_bfloat16* __restrict__ e_proj,
                         __nv_bfloat16* __restrict__ out, int total_rows, int hidden,
                         int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx % static_cast<std::size_t>(hidden));
    const int t = row / hc_count;
    seppia::kernels::pdl_wait();
    const float sum = __bfloat162float(h_proj[idx]) +
                      __bfloat162float(e_proj[static_cast<std::size_t>(t) *
                                                  static_cast<std::size_t>(hidden) +
                                              static_cast<std::size_t>(d)]);
    out[idx] = __float2bfloat16_rn(sum);
    seppia::kernels::pdl_trigger();
}

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || hc_count <= 0) return;
    SEPPIA_CHECK(h_proj != nullptr && e_proj != nullptr && out != nullptr,
                 "qwen4::mtp_add_broadcast_bf16: null pointer");
    const int total_rows = tokens * hc_count;
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(mtp_add_broadcast_kernel, dim3(grid), dim3(k_threads), 0,
                                           stream, use_pdl, h_proj, e_proj, out, total_rows, hidden,
                                           hc_count));
}


void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream, const int8_t* tree_depth_dev) {
    if (tokens <= 0) return;
    const int q_slots = prepare_q ? idx_q_heads : 0;
    const int k_slots = copy_k ? idx_kv_heads : 0;
    const int total_slots = q_slots + k_slots;
    if (total_slots <= 0) return;
    SEPPIA_CHECK(qk_src != nullptr && (!prepare_q || q_out != nullptr) &&
                     (!copy_k || k_out != nullptr),
                 "qwen4::qsa_idx_prep_bf16: null pointer");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_idx_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_idx_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!prepare_q || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_idx_prep_bf16: invalid rope_theta");
    const float neg_2_log_theta_over_d =
        (prepare_q && rotary_dim > 0)
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                 static_cast<double>(rotary_dim))
            : 0.0f;
    const unsigned grid = static_cast<unsigned>(tokens * total_slots);
    const bool use_pdl = (tokens <= 16) && pdl_device_enabled();
    CUDA_CHECK(seppia::kernels::pdl_launch(
        qsa_idx_prep_bf16_kernel, dim3(grid), dim3(k_idx_threads), 0, stream, use_pdl, qk_src,
        src_row_stride, q_norm_w, q_out, k_out, idx_q_heads, idx_kv_heads, q_slots, total_slots,
        head_dim, rotary_dim, eps, neg_2_log_theta_over_d, pos0, pos_dev, tree_depth_dev));
}


}  // namespace seppia::models::qwen4::kernels_q4
