#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/fp8_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::kernels::dense::fp8_a16 {

using namespace fp8_detail;

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_sw(uint32_t word, bool high) {
    const uint32_t u = prmt_b32(word, 0u, high ? 0x3424u : 0x1404u);
    const uint32_t raw = (u & 0x80008000u) | ((u >> 1) & 0x3F803F80u);
    const uint32_t scale256 = 0x5C005C00u;
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&raw),
                              *reinterpret_cast<const __half2*>(&scale256));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float2 e4m3x2_word_to_f32x2(uint32_t word, bool high) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t packed = static_cast<uint16_t>(high ? (word >> 16) : (word & 0xFFFFu));
    const uint32_t hbits = fp8x::e4m3x2_to_f16x2(packed);
    return __half22float2(*reinterpret_cast<const __half2*>(&hbits));
#else
    const uint32_t hbits = e4m3x2_to_f16x2_sw(word, high);
    return __half22float2(*reinterpret_cast<const __half2*>(&hbits));
#endif
}

__device__ __forceinline__ float warp_sum2(float v0, float v1, int lane) {
    const bool upper16 = (lane & 16) != 0;
    float s = (upper16 ? v1 : v0) + __shfl_xor_sync(0xFFFFFFFFu, upper16 ? v0 : v1, 16);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    return s;
}

__device__ __forceinline__ float warp_sum4(float v0, float v1, float v2, float v3, int lane) {
    const bool upper16 = (lane & 16) != 0;
    const float p0 = (upper16 ? v2 : v0) + __shfl_xor_sync(0xFFFFFFFFu, upper16 ? v0 : v2, 16);
    const float p1 = (upper16 ? v3 : v1) + __shfl_xor_sync(0xFFFFFFFFu, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    float s = (upper8 ? p1 : p0) + __shfl_xor_sync(0xFFFFFFFFu, upper8 ? p0 : p1, 8);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    return s;
}

struct WeightView {
    const uint8_t* w0 = nullptr;
    const float* s0 = nullptr;
    const uint8_t* w1 = nullptr;
    const float* s1 = nullptr;
    const int32_t* row_map = nullptr;
    int rows = 0;
    int cols = 0;
};

struct StoreBf16 {
    static constexpr bool k_pair = false;
    static constexpr bool k_gated_mix = false;
    uint16_t* dst = nullptr;
    int ld = 0;

    __device__ __forceinline__ void store(int row, int token, float v) const {
        dst[static_cast<std::size_t>(token) * ld + row] = f32_to_bf16_bits(v);
    }
};

struct StoreF32 {
    static constexpr bool k_pair = false;
    static constexpr bool k_gated_mix = false;
    float* dst = nullptr;
    int ld = 0;
    bool round_to_bf16 = false;
    float logit_softcap = 0.0f;

    __device__ __forceinline__ void store(int row, int token, float v) const {
        float out = v;
        if (logit_softcap > 0.0f) {
            out = tanhf(round_bf16(v) / logit_softcap) * logit_softcap;
        } else if (round_to_bf16) {
            out = round_bf16(v);
        }
        dst[static_cast<std::size_t>(token) * ld + row] = out;
    }
};

struct SwiGlu {
    static constexpr bool k_pair = true;
    static constexpr bool k_gated_mix = false;
    uint16_t* dst = nullptr;
    int ld = 0;

    __device__ __forceinline__ void store_pair(int row, int token, float gate, float up) const {
        dst[static_cast<std::size_t>(token) * ld + row] = f32_to_bf16_bits(silu_f32(gate) * up);
    }
};

struct SiluTail {
    static constexpr bool k_pair = false;
    static constexpr bool k_gated_mix = false;
    uint16_t* silu_dst = nullptr;
    float* tail_dst = nullptr;
    int silu_rows = 0;
    int tail_rows = 0;
    float pre_scale = 1.0f;
    float tail_scale = 2.0f;

    __device__ __forceinline__ void store(int row, int token, float v) const {
        const float scaled = v * pre_scale;
        if (row < silu_rows) {
            silu_dst[static_cast<std::size_t>(token) * silu_rows + row] =
                f32_to_bf16_bits(silu_f32(scaled));
        } else if (tail_dst != nullptr && (row - silu_rows) < tail_rows) {
            tail_dst[static_cast<std::size_t>(token) * tail_rows + (row - silu_rows)] =
                tail_scale * sigmoid_f32(scaled);
        }
    }
};

struct SigmoidGateAdd {
    static constexpr bool k_pair = false;
    static constexpr bool k_gated_mix = false;
    void* dst = nullptr;
    const void* gate_logit = nullptr;
    int gate_stride = 1;
    int ld = 0;
    bool dst_is_f32 = true;
    bool gate_is_f32 = true;
    bool add_to_dst = false;

    __device__ __forceinline__ float load_gate(int token) const {
        const std::size_t off = static_cast<std::size_t>(token) * gate_stride;
        float logit = 0.0f;
        if (gate_is_f32) {
            logit = pdl_coherent(static_cast<const float*>(gate_logit))[off];
        } else {
            logit = __bfloat162float(pdl_coherent(static_cast<const __nv_bfloat16*>(gate_logit))[off]);
        }
        return sigmoid_f32(logit);
    }

    __device__ __forceinline__ void store(int row, int token, float v) const {
        const float g = load_gate(token);
        const std::size_t off = static_cast<std::size_t>(token) * ld + row;
        if (dst_is_f32) {
            float* out = pdl_coherent(static_cast<float*>(dst));
            out[off] = add_to_dst ? fmaf(g, v, out[off]) : (g * v);
        } else {
            uint16_t* out = pdl_coherent(static_cast<uint16_t*>(dst));
            const float prev = add_to_dst ? bf16_bits_to_f32(out[off]) : 0.0f;
            out[off] = f32_to_bf16_bits(add_to_dst ? fmaf(g, v, prev) : (g * v));
        }
    }
};

struct GatedMix {
    static constexpr bool k_pair = false;
    static constexpr bool k_gated_mix = true;
    uint16_t* dst = nullptr;
    const __nv_bfloat16* xn = nullptr;
    uint16_t* tap_out = nullptr;
    std::size_t tap_row_elems = 0;
    std::size_t tap_col_offset = 0;
    int group_dim = 0;

    __device__ __forceinline__ float load_xn(int d, int token, int stream_idx) const {
        const std::size_t off =
            (static_cast<std::size_t>(token) * 4u + static_cast<std::size_t>(stream_idx)) *
                group_dim +
            d;
        return __bfloat162float(pdl_coherent(xn)[off]);
    }

    __device__ __forceinline__ void store_mix(int d, int token, float sum) const {
        const uint16_t bits = f32_to_bf16_bits(0.25f * sum);
        dst[static_cast<std::size_t>(token) * group_dim + d] = bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(token) * tap_row_elems + tap_col_offset + d] = bits;
        }
    }
};

template <bool HasAdd, bool HasBias, bool DstIsF32, int Streams = 4>
struct ScaledResidualAdd {
    static constexpr bool k_pair = false;
    static constexpr bool k_gated_mix = false;
    void* dst = nullptr;
    const float* stream_weights = nullptr;
    int rows = 0;
    int stream_count = Streams;
    const __nv_bfloat16* add_bf16 = nullptr;
    const void* add_gate_logit = nullptr;
    bool add_gate_is_f32 = false;
    const float* bias_vec = nullptr;

    __device__ __forceinline__ void store(int row, int token, float v) const {
        float val = v;
        if constexpr (HasAdd) {
            const float logit =
                add_gate_is_f32
                    ? pdl_coherent(static_cast<const float*>(add_gate_logit))[token]
                    : __bfloat162float(
                          pdl_coherent(static_cast<const __nv_bfloat16*>(add_gate_logit))[token]);
            const float g = sigmoid_f32(logit);
            const float add_v =
                __bfloat162float(pdl_coherent(add_bf16)[static_cast<std::size_t>(token) * rows + row]);
            val = DstIsF32 ? fmaf(g, add_v, val) : round_bf16(fmaf(g, add_v, val));
        }
        float bias = 0.0f;
        if constexpr (HasBias) {
            bias = ld_ro_weight_f32(bias_vec + row);
        }
        const float* sw =
            pdl_coherent(stream_weights) + static_cast<std::size_t>(token) * stream_count;
        const std::size_t tok_base =
            static_cast<std::size_t>(token) * static_cast<std::size_t>(stream_count) * rows + row;
        if constexpr (DstIsF32) {
            float* out = pdl_coherent(static_cast<float*>(dst));
            if constexpr (Streams > 0) {
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    const std::size_t off = tok_base + static_cast<std::size_t>(s) * rows;
                    float r = fmaf(sw[s], val, out[off]);
                    if constexpr (HasBias) r += bias;
                    out[off] = r;
                }
            } else {
                for (int s = 0; s < stream_count; ++s) {
                    const std::size_t off = tok_base + static_cast<std::size_t>(s) * rows;
                    float r = fmaf(sw[s], val, out[off]);
                    if constexpr (HasBias) r += bias;
                    out[off] = r;
                }
            }
        } else {
            uint16_t* out = pdl_coherent(static_cast<uint16_t*>(dst));
            if constexpr (Streams > 0) {
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    const std::size_t off = tok_base + static_cast<std::size_t>(s) * rows;
                    float r = fmaf(sw[s], val, bf16_bits_to_f32(out[off]));
                    if constexpr (HasBias) r += bias;
                    out[off] = f32_to_bf16_bits(r);
                }
            } else {
                for (int s = 0; s < stream_count; ++s) {
                    const std::size_t off = tok_base + static_cast<std::size_t>(s) * rows;
                    float r = fmaf(sw[s], val, bf16_bits_to_f32(out[off]));
                    if constexpr (HasBias) r += bias;
                    out[off] = f32_to_bf16_bits(r);
                }
            }
        }
    }
};

template <int Values, int Rows>
__device__ __forceinline__ void accum_m1_codes(const CodePack<Values> (&codes)[Rows],
                                               const __nv_bfloat16* act_ptr,
                                               float (&acc0)[Rows], float (&acc1)[Rows]) {
    uint32_t act_words[Values / 2];
    if constexpr (Values == 8) {
        const uint4 p = *reinterpret_cast<const uint4*>(act_ptr);
        act_words[0] = p.x;
        act_words[1] = p.y;
        act_words[2] = p.z;
        act_words[3] = p.w;
    } else {
        const uint4 p0 = *reinterpret_cast<const uint4*>(act_ptr);
        const uint4 p1 = *reinterpret_cast<const uint4*>(act_ptr + 8);
        act_words[0] = p0.x;
        act_words[1] = p0.y;
        act_words[2] = p0.z;
        act_words[3] = p0.w;
        act_words[4] = p1.x;
        act_words[5] = p1.y;
        act_words[6] = p1.z;
        act_words[7] = p1.w;
    }
#pragma unroll
    for (int pair = 0; pair < Values / 2; ++pair) {
        const float ax = bf16_lo_to_f32(act_words[pair]);
        const float ay = bf16_hi_to_f32(act_words[pair]);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float2 wf = e4m3x2_word_to_f32x2(codes[r].words[pair >> 1], (pair & 1) != 0);
            acc0[r] = fmaf(wf.x, ax, acc0[r]);
            acc1[r] = fmaf(wf.y, ay, acc1[r]);
        }
    }
}

template <class Output>
__device__ __forceinline__ int resolve_out_rows(const Output& output, const WeightView& w) {
    if constexpr (Output::k_gated_mix) {
        return output.group_dim;
    } else {
        return w.rows;
    }
}

template <int RowWarps, int RowsPerWarp, int ValuesPerLane, int KSplit, l2::Evict Evict,
          class Output>
__global__ void __launch_bounds__(RowWarps * KSplit * 32, (RowWarps * KSplit <= 4) ? 4 : 2)
fp8_a16_gemv_kernel(const __nv_bfloat16* __restrict__ x, WeightView w, Output output,
                    uint32_t zero_opaque) {
    constexpr bool k_pair = Output::k_pair;
    constexpr bool k_gated_mix = Output::k_gated_mix;
    constexpr int k_phase_elems = 32 * ValuesPerLane;
    constexpr int k_stored_per_warp =
        k_pair ? (RowsPerWarp / 2) : (k_gated_mix ? 1 : RowsPerWarp);
    constexpr int k_stored_per_cta = RowWarps * k_stored_per_warp;
    static_assert(!k_pair || (RowsPerWarp % 2 == 0));
    static_assert(!k_gated_mix || RowsPerWarp == 4);

    __shared__ float sm_red[KSplit > 1 ? KSplit : 1][RowWarps][RowsPerWarp];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_warp = warp % RowWarps;
    const int k_slice = warp / RowWarps;
    const int out_row_begin =
        static_cast<int>(blockIdx.x) * k_stored_per_cta + row_warp * k_stored_per_warp;
    const int out_rows = resolve_out_rows(output, w);

    const int total_phases = w.cols / k_phase_elems;
    const int p_beg = (total_phases * k_slice) / KSplit;
    const int p_end = (total_phases * (k_slice + 1)) / KSplit;
    const uint64_t wpol = l2::policy<Evict>();
    const std::size_t row_bytes = static_cast<std::size_t>(w.cols);

    const uint8_t* w_ptrs[RowsPerWarp];
    const float* s_ptrs[RowsPerWarp];
    bool row_valid[RowsPerWarp];
#pragma unroll
    for (int lr = 0; lr < RowsPerWarp; ++lr) {
        if constexpr (k_pair) {
            constexpr int k_half = RowsPerWarp / 2;
            const int r = out_row_begin + (lr < k_half ? lr : (lr - k_half));
            row_valid[lr] = (r < out_rows);
            const int sr = row_valid[lr] ? r : 0;
            const bool is_up = (lr >= k_half);
            w_ptrs[lr] = (is_up ? w.w1 : w.w0) + static_cast<std::size_t>(sr) * row_bytes;
            s_ptrs[lr] = (is_up ? w.s1 : w.s0) + sr;
        } else if constexpr (k_gated_mix) {
            const int d = out_row_begin;
            row_valid[lr] = (d < out_rows);
            const int wr = row_valid[lr] ? (lr * out_rows + d) : 0;
            w_ptrs[lr] = w.w0 + static_cast<std::size_t>(wr) * row_bytes;
            s_ptrs[lr] = w.s0 + wr;
        } else {
            const int r = out_row_begin + lr;
            row_valid[lr] = (r < out_rows);
            int wr = 0;
            if (row_valid[lr]) {
                wr = (w.row_map != nullptr) ? ld_ro_weight_i32(w.row_map + r) : r;
            }
            w_ptrs[lr] = w.w0 + static_cast<std::size_t>(wr) * row_bytes;
            s_ptrs[lr] = w.s0 + wr;
        }
    }

    using Pack = CodePack<ValuesPerLane>;
    auto load_phase = [&](int phase, Pack (&dst)[RowsPerWarp]) {
        const std::size_t col_off =
            static_cast<std::size_t>(phase) * k_phase_elems + static_cast<std::size_t>(lane) * ValuesPerLane;
#pragma unroll
        for (int lr = 0; lr < RowsPerWarp; ++lr) {
            dst[lr] = row_valid[lr] ? load_code_pack<Evict, ValuesPerLane>(w_ptrs[lr] + col_off, wpol)
                                    : Pack{};
        }
    };

    float acc0[RowsPerWarp] = {};
    float acc1[RowsPerWarp] = {};

    Pack cur_pack[RowsPerWarp];
    if (p_beg < p_end) load_phase(p_beg, cur_pack);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    const __nv_bfloat16* const act = pdl_coherent(x);
#pragma unroll 1
    for (int phase = p_beg; phase < p_end; ++phase) {
        Pack next_pack[RowsPerWarp];
        if (phase + 1 < p_end) load_phase(phase + 1, next_pack);
        const std::size_t col = static_cast<std::size_t>(phase) * k_phase_elems +
                                static_cast<std::size_t>(lane) * ValuesPerLane;
        accum_m1_codes<ValuesPerLane, RowsPerWarp>(cur_pack, act + col, acc0, acc1);
        if (phase + 1 < p_end) {
#pragma unroll
            for (int lr = 0; lr < RowsPerWarp; ++lr) cur_pack[lr] = next_pack[lr];
        }
    }

    float totals[RowsPerWarp];
    if constexpr (RowsPerWarp == 4) {
        const float sum4 = warp_sum4(acc0[0] + acc1[0], acc0[1] + acc1[1],
                                     acc0[2] + acc1[2], acc0[3] + acc1[3], lane);
        if constexpr (k_gated_mix && KSplit == 1) {
            if (!row_valid[0]) return;
            const int s = lane >> 3;
            float sig = 0.0f;
            float xv = 0.0f;
            if ((lane & 7) == 0) {
                xv = output.load_xn(out_row_begin, 0, s);
                const float sc = (s == 0) ? ld_ro_weight_f32(s_ptrs[0])
                                          : ((s == 1) ? ld_ro_weight_f32(s_ptrs[1])
                                                      : ((s == 2) ? ld_ro_weight_f32(s_ptrs[2])
                                                                  : ld_ro_weight_f32(s_ptrs[3])));
                sig = sigmoid_f32(sum4 * sc);
            }
            const float sig1 = __shfl_down_sync(0xFFFFFFFFu, sig, 8);
            const float x1 = __shfl_down_sync(0xFFFFFFFFu, xv, 8);
            const float sig2 = __shfl_down_sync(0xFFFFFFFFu, sig, 16);
            const float x2 = __shfl_down_sync(0xFFFFFFFFu, xv, 16);
            const float sig3 = __shfl_down_sync(0xFFFFFFFFu, sig, 24);
            const float x3 = __shfl_down_sync(0xFFFFFFFFu, xv, 24);
            if (lane == 0) {
                float mix = sig * xv;
                mix = fmaf(sig1, x1, mix);
                mix = fmaf(sig2, x2, mix);
                mix = fmaf(sig3, x3, mix);
                output.store_mix(out_row_begin, 0, mix);
            }
            return;
        }
        totals[0] = __shfl_sync(0xFFFFFFFFu, sum4, 0);
        totals[1] = __shfl_sync(0xFFFFFFFFu, sum4, 8);
        totals[2] = __shfl_sync(0xFFFFFFFFu, sum4, 16);
        totals[3] = __shfl_sync(0xFFFFFFFFu, sum4, 24);
    } else if constexpr (RowsPerWarp == 2) {
        const float sum2 = warp_sum2(acc0[0] + acc1[0], acc0[1] + acc1[1], lane);
        totals[0] = __shfl_sync(0xFFFFFFFFu, sum2, 0);
        totals[1] = __shfl_sync(0xFFFFFFFFu, sum2, 16);
    } else {
#pragma unroll
        for (int lr = 0; lr < RowsPerWarp; ++lr) {
            totals[lr] = warp_reduce_sum(acc0[lr] + acc1[lr]);
        }
    }

    if constexpr (KSplit > 1) {
        if (lane == 0) {
#pragma unroll
            for (int lr = 0; lr < RowsPerWarp; ++lr) sm_red[k_slice][row_warp][lr] = totals[lr];
        }
        __syncthreads();
        if (k_slice != 0) return;
#pragma unroll
        for (int lr = 0; lr < RowsPerWarp; ++lr) {
            float s = sm_red[0][row_warp][lr];
#pragma unroll
            for (int ks = 1; ks < KSplit; ++ks) s += sm_red[ks][row_warp][lr];
            totals[lr] = s;
        }
    }

    if constexpr (k_pair) {
        constexpr int k_half = RowsPerWarp / 2;
        if (lane < k_half) {
            float gv = totals[0];
            float uv = totals[k_half];
            const float* gs = s_ptrs[0];
            const float* us = s_ptrs[k_half];
            bool ok = row_valid[0];
#pragma unroll
            for (int u = 1; u < k_half; ++u) {
                if (lane == u) {
                    gv = totals[u];
                    uv = totals[k_half + u];
                    gs = s_ptrs[u];
                    us = s_ptrs[k_half + u];
                    ok = row_valid[u];
                }
            }
            if (ok) {
                output.store_pair(out_row_begin + lane, 0, gv * ld_ro_weight_f32(gs),
                                  uv * ld_ro_weight_f32(us));
            }
        }
    } else if constexpr (k_gated_mix) {
        if (lane == 0 && row_valid[0]) {
            float mix = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float g = sigmoid_f32(totals[s] * ld_ro_weight_f32(s_ptrs[s]));
                mix = fmaf(g, output.load_xn(out_row_begin, 0, s), mix);
            }
            output.store_mix(out_row_begin, 0, mix);
        }
    } else {
        if (lane < RowsPerWarp) {
            float v = totals[0];
            const float* sp = s_ptrs[0];
            bool ok = row_valid[0];
#pragma unroll
            for (int u = 1; u < RowsPerWarp; ++u) {
                if (lane == u) {
                    v = totals[u];
                    sp = s_ptrs[u];
                    ok = row_valid[u];
                }
            }
            if (ok) output.store(out_row_begin + lane, 0, v * ld_ro_weight_f32(sp));
        }
    }
}

template <int KWarps, int TokenMmas, l2::Evict Evict, class Output, bool SplitKOut>
__global__ void __launch_bounds__(KWarps * 32,
                                  (KWarps == 8) ? 2 : ((TokenMmas <= 2) ? 4 : ((TokenMmas == 3) ? 3 : 2)))
fp8_a16_ksplit_mma_kernel(const __nv_bfloat16* __restrict__ x, WeightView w, int active_m,
                          float* __restrict__ split_partial, Output output, uint32_t zero_opaque) {
    constexpr bool k_pair = Output::k_pair;
    constexpr bool k_gated_mix = Output::k_gated_mix;
    constexpr int k_tile_k = 64;
    constexpr int k_group_k = KWarps * k_tile_k;
    constexpr int k_tile_tokens = TokenMmas * 8;
    constexpr int k_chunks_per_row = k_group_k / 16;
    constexpr int k_rows_per_warp = 16 / KWarps;
    static_assert(KWarps == 4 || KWarps == 8);
    static_assert(TokenMmas >= 1 && TokenMmas <= 4);
    static_assert(KWarps == 4 || TokenMmas == 1);

    union SharedStorage {
        struct {
            uint8_t codes[2][16][k_group_k];
            __nv_bfloat16 acts[2][KWarps][k_tile_tokens * k_tile_k];
        } staging;
        float partial[KWarps * TokenMmas * 32 * 4];
    };
    __shared__ __align__(16) SharedStorage shared;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = SplitKOut ? static_cast<int>(blockIdx.y) : 0;
    const int split_k = SplitKOut ? static_cast<int>(gridDim.y) : 1;

    const int out_rows = resolve_out_rows(output, w);
    const int row0 = k_pair ? (bx * 8) : (k_gated_mix ? (bx * 4) : (bx * 16));
    const int total_groups = w.cols / k_group_k;
    const int g_beg = SplitKOut ? ((total_groups * sk) / split_k) : 0;
    const int g_end = SplitKOut ? ((total_groups * (sk + 1)) / split_k) : total_groups;
    const uint64_t wpol = l2::policy<Evict>();
    const std::size_t row_bytes = static_cast<std::size_t>(w.cols);

    auto resolve_row = [&](int local_r, const uint8_t*& base_ptr, const float*& scale_ptr) -> bool {
        if constexpr (k_pair) {
            const bool is_up = (local_r >= 8);
            const int r = row0 + (local_r & 7);
            if (r >= out_rows) {
                base_ptr = is_up ? w.w1 : w.w0;
                scale_ptr = is_up ? w.s1 : w.s0;
                return false;
            }
            base_ptr = (is_up ? w.w1 : w.w0) + static_cast<std::size_t>(r) * row_bytes;
            scale_ptr = (is_up ? w.s1 : w.s0) + r;
            return true;
        } else if constexpr (k_gated_mix) {
            const int grp = local_r >> 2;
            const int d = row0 + (local_r & 3);
            if (d >= out_rows) {
                base_ptr = w.w0;
                scale_ptr = w.s0;
                return false;
            }
            const int wr = grp * out_rows + d;
            base_ptr = w.w0 + static_cast<std::size_t>(wr) * row_bytes;
            scale_ptr = w.s0 + wr;
            return true;
        } else {
            const int r = row0 + local_r;
            if (r >= out_rows) {
                base_ptr = w.w0;
                scale_ptr = w.s0;
                return false;
            }
            const int wr = (w.row_map != nullptr) ? ld_ro_weight_i32(w.row_map + r) : r;
            base_ptr = w.w0 + static_cast<std::size_t>(wr) * row_bytes;
            scale_ptr = w.s0 + wr;
            return true;
        }
    };

    const uint8_t* loader_w[2];
    bool loader_valid[2];
    int loader_row[2];
    int loader_chunk[2];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int item = lane + it * 32;
        const int r = warp * k_rows_per_warp + (item / k_chunks_per_row);
        const int chunk = item & (k_chunks_per_row - 1);
        const float* unused_s = nullptr;
        loader_row[it] = r;
        loader_chunk[it] = chunk;
        loader_valid[it] = resolve_row(r, loader_w[it], unused_s);
    }

    auto stage_codes = [&](int stage, int group_k0) {
        auto& code_sm = shared.staging.codes[stage];
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = loader_row[it];
            const int chunk = loader_chunk[it];
            const int swz = chunk ^ (r & 7);
            void* dst = &code_sm[r][swz * 16];
            const void* src = loader_w[it] + static_cast<std::size_t>(group_k0) + chunk * 16;
            if (loader_valid[it]) {
                l2::cp_async16<Evict>(dst, src, wpol);
            } else {
                l2::cp_async16<Evict>(dst, src, 0, wpol);
            }
        }
    };

    auto stage_acts = [&](int stage, int group_k0, const __nv_bfloat16* act_coh) {
        auto& act_sm = shared.staging.acts[stage];
        constexpr int k_items = k_tile_tokens * (k_tile_k / 8);
        for (int item = lane; item < k_items; item += 32) {
            const int tok = item >> 3;
            const int k8 = item & 7;
            void* dst = &act_sm[warp][tok * k_tile_k + shared_col_swizzle_64(tok, k8 * 8)];
            const int src_tok = (tok < active_m) ? tok : 0;
            const void* src = act_coh + static_cast<std::size_t>(src_tok) * w.cols + group_k0 +
                              warp * k_tile_k + k8 * 8;
            cp_async_ca16_zfill(dst, src, (tok < active_m) ? 16 : 0);
        }
    };

    const int b_row = lane & 7;
    const int b_k_off = ((lane >> 3) & 1) << 3;
    const int warp_k0 = warp * k_tile_k;
    float acc[TokenMmas][4] = {};

    auto multiply_group = [&](int stage) {
        const auto& code_sm = shared.staging.codes[stage];
        const auto& act_sm = shared.staging.acts[stage];
#pragma unroll
        for (int k_step = 0; k_step < k_tile_k / 16; ++k_step) {
            const int code_col = k_step * 16 + lid * 2;
            auto load_pair = [&](int r, int c) -> uint32_t {
                const int chunk = (warp_k0 + c) >> 4;
                const int off = (chunk ^ (r & 7)) * 16 + (c & 15);
                return static_cast<uint32_t>(
                    *reinterpret_cast<const uint16_t*>(&code_sm[r][off]));
            };
            const uint32_t a[4] = {
                fp8x::e4m3x2_to_bf16x2(load_pair(gid, code_col)),
                fp8x::e4m3x2_to_bf16x2(load_pair(gid + 8, code_col)),
                fp8x::e4m3x2_to_bf16x2(load_pair(gid, code_col + 8)),
                fp8x::e4m3x2_to_bf16x2(load_pair(gid + 8, code_col + 8)),
            };
#pragma unroll
            for (int tm = 0; tm < TokenMmas; ++tm) {
                uint32_t b[2];
                const int row = tm * 8 + b_row;
                ldmatrix_x2(
                    b, &act_sm[warp][row * k_tile_k +
                                     shared_col_swizzle_64(row, k_step * 16 + b_k_off)]);
                mma_m16n8k16_bf16(acc[tm], a, b[0], b[1]);
            }
        }
    };

    if (g_beg < g_end) stage_codes(0, g_beg * k_group_k);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();
    const __nv_bfloat16* const act_coh = pdl_coherent(x);

    if (g_beg < g_end) {
        stage_acts(0, g_beg * k_group_k, act_coh);
        cp_async_commit();
    }

    const int n_groups = g_end - g_beg;
#pragma unroll 1
    for (int gi = 0; gi < n_groups; ++gi) {
        cp_async_wait<0>();
        __syncthreads();
        const int cur_stage = gi & 1;
        if (gi + 1 < n_groups) {
            const int next_stage = cur_stage ^ 1;
            const int next_k0 = (g_beg + gi + 1) * k_group_k;
            stage_codes(next_stage, next_k0);
            stage_acts(next_stage, next_k0, act_coh);
            cp_async_commit();
        }
        multiply_group(cur_stage);
    }

    __syncthreads();
    float* partial = shared.partial;
    if ((warp & 1) != 0) {
#pragma unroll
        for (int tm = 0; tm < TokenMmas; ++tm) {
            *reinterpret_cast<float4*>(partial + ((warp * TokenMmas + tm) * 32 + lane) * 4) =
                make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
        }
    }
    __syncthreads();
    if ((warp & 1) == 0) {
#pragma unroll
        for (int tm = 0; tm < TokenMmas; ++tm) {
            const float4 p = *reinterpret_cast<const float4*>(
                partial + (((warp + 1) * TokenMmas + tm) * 32 + lane) * 4);
            acc[tm][0] += p.x;
            acc[tm][1] += p.y;
            acc[tm][2] += p.z;
            acc[tm][3] += p.w;
            if (warp != 0) {
                *reinterpret_cast<float4*>(partial + ((warp * TokenMmas + tm) * 32 + lane) * 4) =
                    make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
            }
        }
    }
    __syncthreads();

    if (warp != 0) return;

    if constexpr (SplitKOut) {
        const std::size_t tile_stride = static_cast<std::size_t>(TokenMmas) * 128u;
        float* const dst_tile =
            split_partial + (static_cast<std::size_t>(bx) * split_k + sk) * tile_stride;
#pragma unroll
        for (int tm = 0; tm < TokenMmas; ++tm) {
            float4 sum = make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
#pragma unroll
            for (int sp = 2; sp < KWarps; sp += 2) {
                const float4 p = *reinterpret_cast<const float4*>(
                    partial + ((sp * TokenMmas + tm) * 32 + lane) * 4);
                sum.x += p.x;
                sum.y += p.y;
                sum.z += p.z;
                sum.w += p.w;
            }
            const int t0 = tm * 8 + 2 * lid;
            dst_tile[t0 * 16 + gid] = sum.x;
            dst_tile[(t0 + 1) * 16 + gid] = sum.y;
            dst_tile[t0 * 16 + gid + 8] = sum.z;
            dst_tile[(t0 + 1) * 16 + gid + 8] = sum.w;
        }
        __syncwarp();
        pdl_launch_dependents();
        return;
    }

    const uint8_t* unused_w = nullptr;
    const float* top_s_ptr = nullptr;
    const float* bot_s_ptr = nullptr;
    const bool top_ok = resolve_row(gid, unused_w, top_s_ptr);
    const bool bot_ok = resolve_row(gid + 8, unused_w, bot_s_ptr);
    const float top_scale = top_ok ? ld_ro_weight_f32(top_s_ptr) : 0.0f;
    const float bot_scale = bot_ok ? ld_ro_weight_f32(bot_s_ptr) : 0.0f;

#pragma unroll
    for (int tm = 0; tm < TokenMmas; ++tm) {
        float s0 = acc[tm][0];
        float s1 = acc[tm][1];
        float s2 = acc[tm][2];
        float s3 = acc[tm][3];
#pragma unroll
        for (int sp = 2; sp < KWarps; sp += 2) {
            const float4 p = *reinterpret_cast<const float4*>(
                partial + ((sp * TokenMmas + tm) * 32 + lane) * 4);
            s0 += p.x;
            s1 += p.y;
            s2 += p.z;
            s3 += p.w;
        }
        const int tok0 = tm * 8 + 2 * lid;

        if constexpr (k_pair) {
            if (top_ok) {
                if (tok0 < active_m) output.store_pair(row0 + gid, tok0, s0 * top_scale, s2 * bot_scale);
                if (tok0 + 1 < active_m) {
                    output.store_pair(row0 + gid, tok0 + 1, s1 * top_scale, s3 * bot_scale);
                }
            }
        } else if constexpr (k_gated_mix) {
            // gid in 0..3 owns streams (0, 2); partner lane^16 (gid+4) owns streams (1, 3) for same d & tokens.
            const int d = row0 + (gid & 3);
            const int s_top = gid >> 2;
            const int s_bot = s_top + 2;
            float p_tok0 = 0.0f;
            if (tok0 < active_m && top_ok) {
                p_tok0 = fmaf(sigmoid_f32(s0 * top_scale), output.load_xn(d, tok0, s_top), 0.0f);
                p_tok0 = fmaf(sigmoid_f32(s2 * bot_scale), output.load_xn(d, tok0, s_bot), p_tok0);
            }
            const float partner0 = __shfl_xor_sync(0xFFFFFFFFu, p_tok0, 16);
            if (tok0 < active_m && gid < 4 && top_ok) output.store_mix(d, tok0, p_tok0 + partner0);

            float p_tok1 = 0.0f;
            if (tok0 + 1 < active_m && top_ok) {
                p_tok1 = fmaf(sigmoid_f32(s1 * top_scale), output.load_xn(d, tok0 + 1, s_top), 0.0f);
                p_tok1 = fmaf(sigmoid_f32(s3 * bot_scale), output.load_xn(d, tok0 + 1, s_bot), p_tok1);
            }
            const float partner1 = __shfl_xor_sync(0xFFFFFFFFu, p_tok1, 16);
            if (tok0 + 1 < active_m && gid < 4 && top_ok) {
                output.store_mix(d, tok0 + 1, p_tok1 + partner1);
            }
        } else {
            if (tok0 < active_m) {
                if (top_ok) output.store(row0 + gid, tok0, s0 * top_scale);
                if (bot_ok) output.store(row0 + gid + 8, tok0, s2 * bot_scale);
            }
            if (tok0 + 1 < active_m) {
                if (top_ok) output.store(row0 + gid, tok0 + 1, s1 * top_scale);
                if (bot_ok) output.store(row0 + gid + 8, tok0 + 1, s3 * bot_scale);
            }
        }
    }
    __syncwarp();
    pdl_launch_dependents();
}

template <int TokenMmas, class Output>
__global__ void __launch_bounds__(128, 4)
fp8_a16_splitk_reduce_kernel(const float* __restrict__ split_partial, int split_k, WeightView w,
                             int active_m, Output output) {
    constexpr bool k_pair = Output::k_pair;
    constexpr bool k_gated_mix = Output::k_gated_mix;
    const int bx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int out_rows = resolve_out_rows(output, w);
    const int row0 = k_pair ? (bx * 8) : (k_gated_mix ? (bx * 4) : (bx * 16));
    const std::size_t tile_stride = static_cast<std::size_t>(TokenMmas) * 128u;
    const float* const tile_base =
        pdl_coherent(split_partial) + static_cast<std::size_t>(bx) * split_k * tile_stride;

    pdl_wait();
    if constexpr (k_pair) {
        const int total_items = 8 * active_m;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int tok = idx >> 3;
            const int r_loc = idx & 7;
            const int r = row0 + r_loc;
            if (r >= out_rows) continue;
            const std::size_t g_off = static_cast<std::size_t>(tok) * 16u + r_loc;
            const std::size_t u_off = g_off + 8u;
            float gs = 0.0f;
            float us = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                const float* p = tile_base + static_cast<std::size_t>(sk) * tile_stride;
                gs += p[g_off];
                us += p[u_off];
            }
            output.store_pair(r, tok, gs * ld_ro_weight_f32(w.s0 + r), us * ld_ro_weight_f32(w.s1 + r));
        }
    } else if constexpr (k_gated_mix) {
        const int total_items = 4 * active_m;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int tok = idx >> 2;
            const int d_loc = idx & 3;
            const int d = row0 + d_loc;
            if (d >= out_rows) continue;
            float mix = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const std::size_t off = static_cast<std::size_t>(tok) * 16u + s * 4 + d_loc;
                float sum = 0.0f;
                for (int sk = 0; sk < split_k; ++sk) {
                    sum += tile_base[static_cast<std::size_t>(sk) * tile_stride + off];
                }
                const float sc = ld_ro_weight_f32(w.s0 + static_cast<std::size_t>(s) * out_rows + d);
                mix = fmaf(sigmoid_f32(sum * sc), output.load_xn(d, tok, s), mix);
            }
            output.store_mix(d, tok, mix);
        }
    } else {
        const int total_items = 16 * active_m;
        for (int idx = tid; idx < total_items; idx += 128) {
            const int tok = idx >> 4;
            const int r_loc = idx & 15;
            const int r = row0 + r_loc;
            if (r >= out_rows) continue;
            const int wr = (w.row_map != nullptr) ? ld_ro_weight_i32(w.row_map + r) : r;
            const std::size_t off = static_cast<std::size_t>(tok) * 16u + r_loc;
            float sum = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                sum += tile_base[static_cast<std::size_t>(sk) * tile_stride + off];
            }
            output.store(r, tok, sum * ld_ro_weight_f32(w.s0 + wr));
        }
    }
    pdl_launch_dependents();
}

template <class Output>
__global__ void __launch_bounds__(128, 4)
fp8_a16_simt_fallback_kernel(const __nv_bfloat16* __restrict__ x, WeightView w, int active_m,
                             Output output) {
    constexpr bool k_pair = Output::k_pair;
    constexpr bool k_gated_mix = Output::k_gated_mix;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_rows = resolve_out_rows(output, w);
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= out_rows) return;

    pdl_wait();
    const __nv_bfloat16* const act = pdl_coherent(x);
    const std::size_t row_bytes = static_cast<std::size_t>(w.cols);
    const int col_pairs = w.cols >> 2;

    for (int tok = 0; tok < active_m; ++tok) {
        const __nv_bfloat16* const xt = act + static_cast<std::size_t>(tok) * w.cols;
        if constexpr (k_pair) {
            const uint8_t* wg = w.w0 + static_cast<std::size_t>(r) * row_bytes;
            const uint8_t* wu = w.w1 + static_cast<std::size_t>(r) * row_bytes;
            float ag = 0.0f;
            float au = 0.0f;
            for (int c4 = lane; c4 < col_pairs; c4 += 32) {
                const uint32_t gword = *reinterpret_cast<const uint32_t*>(wg + c4 * 4);
                const uint32_t uword = *reinterpret_cast<const uint32_t*>(wu + c4 * 4);
                const uint2 x2 = *reinterpret_cast<const uint2*>(xt + c4 * 4);
                const float2 g0 = e4m3x2_word_to_f32x2(gword, false);
                const float2 g1 = e4m3x2_word_to_f32x2(gword, true);
                const float2 u0 = e4m3x2_word_to_f32x2(uword, false);
                const float2 u1 = e4m3x2_word_to_f32x2(uword, true);
                const float x0 = bf16_lo_to_f32(x2.x), x1 = bf16_hi_to_f32(x2.x);
                const float x2f = bf16_lo_to_f32(x2.y), x3 = bf16_hi_to_f32(x2.y);
                ag = fmaf(g0.x, x0, fmaf(g0.y, x1, fmaf(g1.x, x2f, fmaf(g1.y, x3, ag))));
                au = fmaf(u0.x, x0, fmaf(u0.y, x1, fmaf(u1.x, x2f, fmaf(u1.y, x3, au))));
            }
            const float sum2 = warp_sum2(ag, au, lane);
            const float gv = __shfl_sync(0xFFFFFFFFu, sum2, 0);
            const float uv = __shfl_sync(0xFFFFFFFFu, sum2, 16);
            if (lane == 0) {
                output.store_pair(r, tok, gv * ld_ro_weight_f32(w.s0 + r), uv * ld_ro_weight_f32(w.s1 + r));
            }
        } else if constexpr (k_gated_mix) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int c4 = lane; c4 < col_pairs; c4 += 32) {
                const uint2 x2 = *reinterpret_cast<const uint2*>(xt + c4 * 4);
                const float x0 = bf16_lo_to_f32(x2.x), x1 = bf16_hi_to_f32(x2.x);
                const float x2f = bf16_lo_to_f32(x2.y), x3 = bf16_hi_to_f32(x2.y);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint8_t* ws =
                        w.w0 + (static_cast<std::size_t>(s) * out_rows + r) * row_bytes;
                    const uint32_t word = *reinterpret_cast<const uint32_t*>(ws + c4 * 4);
                    const float2 f0 = e4m3x2_word_to_f32x2(word, false);
                    const float2 f1 = e4m3x2_word_to_f32x2(word, true);
                    acc[s] = fmaf(f0.x, x0, fmaf(f0.y, x1, fmaf(f1.x, x2f, fmaf(f1.y, x3, acc[s]))));
                }
            }
            const float sum4 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
            const float v0 = __shfl_sync(0xFFFFFFFFu, sum4, 0);
            const float v1 = __shfl_sync(0xFFFFFFFFu, sum4, 8);
            const float v2 = __shfl_sync(0xFFFFFFFFu, sum4, 16);
            const float v3 = __shfl_sync(0xFFFFFFFFu, sum4, 24);
            if (lane == 0) {
                const float vs[4] = {v0, v1, v2, v3};
                float mix = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float sc = ld_ro_weight_f32(w.s0 + static_cast<std::size_t>(s) * out_rows + r);
                    mix = fmaf(sigmoid_f32(vs[s] * sc), output.load_xn(r, tok, s), mix);
                }
                output.store_mix(r, tok, mix);
            }
        } else {
            const int wr = (w.row_map != nullptr) ? ld_ro_weight_i32(w.row_map + r) : r;
            const uint8_t* wrp = w.w0 + static_cast<std::size_t>(wr) * row_bytes;
            float a = 0.0f;
            for (int c4 = lane; c4 < col_pairs; c4 += 32) {
                const uint32_t word = *reinterpret_cast<const uint32_t*>(wrp + c4 * 4);
                const uint2 x2 = *reinterpret_cast<const uint2*>(xt + c4 * 4);
                const float2 f0 = e4m3x2_word_to_f32x2(word, false);
                const float2 f1 = e4m3x2_word_to_f32x2(word, true);
                a = fmaf(f0.x, bf16_lo_to_f32(x2.x),
                         fmaf(f0.y, bf16_hi_to_f32(x2.x),
                              fmaf(f1.x, bf16_lo_to_f32(x2.y), fmaf(f1.y, bf16_hi_to_f32(x2.y), a))));
            }
            const float tot = warp_reduce_sum(a);
            if (lane == 0) output.store(r, tok, tot * ld_ro_weight_f32(w.s0 + wr));
        }
    }
    pdl_launch_dependents();
}

inline int pick_split_k(int out_rows, int cols, int sms, bool pair_rows, bool gated_mix) noexcept {
    if (cols < 512 || (cols % 256) != 0) return 1;
    const int row_tiles = pair_rows ? ((out_rows + 7) / 8)
                                    : (gated_mix ? ((out_rows + 3) / 4) : ((out_rows + 15) / 16));
    const int target = (sms > 0) ? sms : 128;
    if (row_tiles <= 0 || row_tiles >= target) return 1;
    const int total_groups = cols / 256;
    const int max_sk = std::min(total_groups, 16);
    int sk = 1;
    while (sk * 2 <= max_sk && row_tiles * sk < target) sk *= 2;
    return sk;
}

inline std::size_t split_k_bytes(int out_rows, int cols, int m, int sms, bool pair_rows,
                                 bool gated_mix) noexcept {
    if (m <= 1 || m > k_fp8_a16_max_m) return 0;
    const int sk = pick_split_k(out_rows, cols, sms, pair_rows, gated_mix);
    if (sk <= 1) return 0;
    const int row_tiles = pair_rows ? ((out_rows + 7) / 8)
                                    : (gated_mix ? ((out_rows + 3) / 4) : ((out_rows + 15) / 16));
    const int token_mmas = (m + 7) / 8;
    const std::size_t floats = static_cast<std::size_t>(row_tiles) * static_cast<std::size_t>(sk) *
                               static_cast<std::size_t>(token_mmas) * 128u;
    return math::align_up(floats * sizeof(float), std::size_t{256});
}

inline void note_fallback_once(const char* reason) {
    perf::state().note("fp8_a16_fallback", reason);
}

template <l2::Evict Evict, class Output>
void launch_m1_evict(const __nv_bfloat16* x, const WeightView& w, int out_rows, const Output& output,
                     int sms, bool use_pdl, cudaStream_t stream) {
    constexpr bool k_pair = Output::k_pair;
    constexpr bool k_gated_mix = Output::k_gated_mix;
    const int target = (sms > 0) ? sms : 128;

    if constexpr (k_gated_mix) {
        constexpr int k_rw = 4;
        const dim3 grid(static_cast<unsigned>((out_rows + k_rw - 1) / k_rw));
        CUDA_CHECK(pdl_launch(fp8_a16_gemv_kernel<k_rw, 4, 8, 1, Evict, Output>, grid,
                              dim3(k_rw * 32), 0, stream, use_pdl, x, w, output, 0u));
        return;
    } else if constexpr (k_pair) {
        if (w.cols >= 2048 && out_rows <= target * 4 && (w.cols % 1024) == 0) {
            constexpr int k_rw = 2;
            constexpr int k_ks = 4;
            const dim3 grid(static_cast<unsigned>((out_rows + k_rw - 1) / k_rw));
            CUDA_CHECK(pdl_launch(fp8_a16_gemv_kernel<k_rw, 2, 8, k_ks, Evict, Output>, grid,
                                  dim3(k_rw * k_ks * 32), 0, stream, use_pdl, x, w, output, 0u));
            return;
        }
        constexpr int k_rw = 4;
        const dim3 grid(static_cast<unsigned>((out_rows + (k_rw * 2) - 1) / (k_rw * 2)));
        CUDA_CHECK(pdl_launch(fp8_a16_gemv_kernel<k_rw, 4, 8, 1, Evict, Output>, grid,
                              dim3(k_rw * 32), 0, stream, use_pdl, x, w, output, 0u));
        return;
    } else {
        if (w.cols >= 2048 && out_rows <= target * 2 && (w.cols % 2048) == 0) {
            constexpr int k_rw = 1;
            constexpr int k_ks = 8;
            const dim3 grid(static_cast<unsigned>(out_rows));
            CUDA_CHECK(pdl_launch(fp8_a16_gemv_kernel<k_rw, 1, 8, k_ks, Evict, Output>, grid,
                                  dim3(k_rw * k_ks * 32), 0, stream, use_pdl, x, w, output, 0u));
            return;
        }
        if (w.cols >= 1024 && out_rows <= target * 4 && (w.cols % 1024) == 0) {
            constexpr int k_rw = 2;
            constexpr int k_ks = 4;
            const dim3 grid(static_cast<unsigned>((out_rows + (k_rw * 2) - 1) / (k_rw * 2)));
            CUDA_CHECK(pdl_launch(fp8_a16_gemv_kernel<k_rw, 2, 8, k_ks, Evict, Output>, grid,
                                  dim3(k_rw * k_ks * 32), 0, stream, use_pdl, x, w, output, 0u));
            return;
        }
        constexpr int k_rw = 4;
        const dim3 grid(static_cast<unsigned>((out_rows + (k_rw * 2) - 1) / (k_rw * 2)));
        CUDA_CHECK(pdl_launch(fp8_a16_gemv_kernel<k_rw, 2, 8, 1, Evict, Output>, grid,
                              dim3(k_rw * 32), 0, stream, use_pdl, x, w, output, 0u));
    }
}

template <int TokenMmas, l2::Evict Evict, class Output>
void launch_mma_tm_evict(const __nv_bfloat16* x, int m, const WeightView& w, int out_rows,
                         const Output& output, const Fp8A16Workspace& ws, int sms, bool use_pdl,
                         cudaStream_t stream) {
    constexpr bool k_pair = Output::k_pair;
    constexpr bool k_gated_mix = Output::k_gated_mix;
    const int row_tiles = k_pair ? ((out_rows + 7) / 8)
                                 : (k_gated_mix ? ((out_rows + 3) / 4) : ((out_rows + 15) / 16));
    int sk = pick_split_k(out_rows, w.cols, sms, k_pair, k_gated_mix);
    if (sk > 1) {
        const std::size_t need =
            split_k_bytes(out_rows, w.cols, m, sms, k_pair, k_gated_mix);
        if (ws.scratch == nullptr || ws.scratch_bytes < need) {
            if (ws.scratch != nullptr && ws.scratch_bytes < need) {
                note_fallback_once("splitk_workspace_too_small");
            }
            sk = 1;
        }
    }
    if (sk > 1) {
        auto* partial = static_cast<float*>(ws.scratch);
        const dim3 grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(sk), 1u);
        CUDA_CHECK(pdl_launch(fp8_a16_ksplit_mma_kernel<4, TokenMmas, Evict, Output, true>, grid,
                              dim3(128), 0, stream, use_pdl, x, w, m, partial, output, 0u));
        CUDA_CHECK(pdl_launch(fp8_a16_splitk_reduce_kernel<TokenMmas, Output>,
                              dim3(static_cast<unsigned>(row_tiles)), dim3(128), 0, stream, use_pdl,
                              partial, sk, w, m, output));
        return;
    }
    if constexpr (TokenMmas == 1) {
        const int target = (sms > 0) ? sms : 128;
        if (row_tiles < target && (w.cols % 512) == 0) {
            CUDA_CHECK(pdl_launch(fp8_a16_ksplit_mma_kernel<8, 1, Evict, Output, false>,
                                  dim3(static_cast<unsigned>(row_tiles)), dim3(256), 0, stream,
                                  use_pdl, x, w, m, static_cast<float*>(nullptr), output, 0u));
            return;
        }
    }
    CUDA_CHECK(pdl_launch(fp8_a16_ksplit_mma_kernel<4, TokenMmas, Evict, Output, false>,
                          dim3(static_cast<unsigned>(row_tiles)), dim3(128), 0, stream, use_pdl, x,
                          w, m, static_cast<float*>(nullptr), output, 0u));
}

template <l2::Evict Evict, class Output>
void launch_mma_evict(const __nv_bfloat16* x, int m, const WeightView& w, int out_rows,
                      const Output& output, const Fp8A16Workspace& ws, int sms, bool use_pdl,
                      cudaStream_t stream) {
    const int tm = (m + 7) / 8;
    if (tm <= 1) {
        launch_mma_tm_evict<1, Evict, Output>(x, m, w, out_rows, output, ws, sms, use_pdl, stream);
    } else if (tm == 2) {
        launch_mma_tm_evict<2, Evict, Output>(x, m, w, out_rows, output, ws, sms, use_pdl, stream);
    } else if (tm == 3) {
        launch_mma_tm_evict<3, Evict, Output>(x, m, w, out_rows, output, ws, sms, use_pdl, stream);
    } else {
        launch_mma_tm_evict<4, Evict, Output>(x, m, w, out_rows, output, ws, sms, use_pdl, stream);
    }
}

template <class Output>
void launch_epilogue(const __nv_bfloat16* x, int m, const WeightView& w, int out_rows,
                     const Output& output, const Fp8A16Workspace& ws, const gpu::Facts& facts,
                     const gpu::Paths& paths, cudaStream_t stream) {
    SEPPIA_CHECK(x != nullptr && w.w0 != nullptr && w.s0 != nullptr && out_rows > 0 && w.cols > 0 &&
                     (w.cols % 16) == 0 && m >= 1 && m <= k_fp8_a16_max_m,
                 "dense::fp8_a16: invalid launch arguments");
    if constexpr (Output::k_pair) {
        SEPPIA_CHECK(w.w1 != nullptr && w.s1 != nullptr, "dense::fp8_a16: null pair weights");
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const bool aligned = is_aligned_16(x) && is_aligned_16(w.w0) &&
                         (!Output::k_pair || is_aligned_16(w.w1));
    if (!aligned || (w.cols % 256) != 0) {
        note_fallback_once(!aligned ? "unaligned_ptr_simt" : "cols_not_mod256_simt");
        const dim3 grid(static_cast<unsigned>((out_rows + 3) / 4));
        CUDA_CHECK(pdl_launch(fp8_a16_simt_fallback_kernel<Output>, grid, dim3(128), 0, stream,
                              use_pdl, x, w, m, output));
        return;
    }
    if (m == 1) {
        if (use_l2) {
            launch_m1_evict<l2::Evict::first, Output>(x, w, out_rows, output, facts.sms, use_pdl,
                                                      stream);
        } else {
            launch_m1_evict<l2::Evict::none, Output>(x, w, out_rows, output, facts.sms, use_pdl,
                                                     stream);
        }
        return;
    }
    if (use_l2) {
        launch_mma_evict<l2::Evict::first, Output>(x, m, w, out_rows, output, ws, facts.sms,
                                                   use_pdl, stream);
    } else {
        launch_mma_evict<l2::Evict::none, Output>(x, m, w, out_rows, output, ws, facts.sms, use_pdl,
                                                  stream);
    }
}

}  // namespace seppia::kernels::dense::fp8_a16
