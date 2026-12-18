#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/moe/up_fast.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool k_split,
          bool k_loop, bool k_softcap>
__global__ void __launch_bounds__((kH / 128) * 32, 1)
moe_up_generic_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const void* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                      const float2* __restrict__ delta_gu = nullptr, float swiglu_limit = 0.0f) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int chunk = 4 * warp + t;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int, int e, uint64_t mask) {
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);

        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, chunk, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, chunk, a1);

        const auto* xp =
            on ? reinterpret_cast<const uint8_t*>(x + static_cast<std::size_t>(g) * k_k + 32 * chunk)
               : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 qx =
                xp != nullptr ? pdl_load_gpu_relaxed_u4(xp + 16 * v) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t am0[4] = {a0[4 * v + 0], a1[4 * v + 0], a0[4 * v + 1], a1[4 * v + 1]};
            mma_m16n8k16_bf16(d, am0, qx.x, qx.y);
            const uint32_t am1[4] = {a0[4 * v + 2], a1[4 * v + 2], a0[4 * v + 3], a1[4 * v + 3]};
            mma_m16n8k16_bf16(d, am1, qx.z, qx.w);
        }
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d,
                                                             red, tile_out, out, delta_gu,
                                                             swiglu_limit);
        if constexpr (k_loop) __syncthreads();
    });
}

void validate_up_args(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                      const uint16_t* out_bf16, const Shape& shape, const float2* delta_gu) {
    SEPPIA_CHECK(shape.hidden > 0 && shape.inter > 0 && shape.experts > 0 && shape.top_k > 0,
                 "moe::up: invalid MoE shape");
    SEPPIA_CHECK(is_supported_moe_act_layout(expert.gate_up, shape.act),
                 "moe::up: unsupported gate_up layout / activation combination");
    if (expert.gate_up == GateUpLayout::nongated) {
        SEPPIA_CHECK(delta_gu == nullptr, "moe::up: nongated MoE does not support gate_up delta");
    }
    const ExpertFormat fmt = expert.w13_format;
    const bool wide_nvfp4 = (fmt == ExpertFormat::nvfp4) &&
                            (static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) <=
                             static_cast<std::size_t>(k_nvfp4_max_slots));
    const bool wide_mxfp4 = (fmt == ExpertFormat::mxfp4) &&
                            (static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) <=
                             static_cast<std::size_t>(k_mxfp4_max_slots));
    const int max_m = wide_nvfp4 ? k_nvfp4_max_decode_m
                                 : (wide_mxfp4 ? k_mxfp4_max_decode_m : k_max_m);
    SEPPIA_CHECK(m >= 1 && m <= max_m, "moe::up: m out of range");
    SEPPIA_CHECK(x_bf16 != nullptr && idx != nullptr && expert.w13 != nullptr &&
                     out_bf16 != nullptr,
                 "moe::up: null argument");
    SEPPIA_CHECK(fmt != ExpertFormat::exl3, "moe::up: exl3 requires exl3_up_down_slots");
    if (fmt == ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w13_scale != nullptr && expert.w13_factor != nullptr,
                     "moe::up: nvfp4 requires w13_scale and w13_factor");
    } else if (fmt == ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w13_scale != nullptr, "moe::up: mxfp8 requires w13_scale");
    } else if (fmt == ExpertFormat::mxfp8_block32) {
        SEPPIA_CHECK(expert.w13_scale != nullptr, "moe::up: mxfp8_block32 requires w13_scale");
        SEPPIA_CHECK((shape.hidden % 32) == 0 && (shape.inter % 32) == 0,
                     "moe::up: mxfp8_block32 requires hidden and inter divisible by 32");
        SEPPIA_CHECK(expert.gate_up == GateUpLayout::split,
                     "moe::up: mxfp8_block32 requires GateUpLayout::split");
    } else if (fmt == ExpertFormat::fp8_block) {
        SEPPIA_CHECK(expert.w13_scale != nullptr, "moe::up: fp8_block requires w13_scale");
        SEPPIA_CHECK((shape.hidden % 128) == 0 && (shape.inter % 128) == 0,
                     "moe::up: fp8_block requires hidden and inter divisible by 128");
        SEPPIA_CHECK(expert.gate_up == GateUpLayout::split,
                     "moe::up: fp8_block requires GateUpLayout::split");
    }
    SEPPIA_CHECK((shape.hidden % 32) == 0 && (shape.hidden % expert_block_qk(fmt)) == 0,
                 "moe::up: hidden dim must be divisible by 32 and expert block size");
    if (expert.w13_layout == ExpertLayout::s8tc_16x256) {
        SEPPIA_CHECK(supports_moe_s8tc_gate_up(fmt, expert.gate_up, shape.inter, shape.hidden),
                     "moe::up: unsupported s8tc_16x256 format or shape");
    }
}

template <int kH, int kI, int kExperts, bool k_softcap>
void up_impl(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
             const float2* delta_gu, float swiglu_limit) {
    using D = MoeDims<kH, kI, kExperts>;
    const ExpertFormat fmt = expert.w13_format;

    const bool split = expert.gate_up == GateUpLayout::split;
    const bool enable_pdl = policy.pdl;
    const bool evict_first = policy.l2_evict_first;
    const int gy = policy.has_clusters ? m * k_topk : std::max(k_topk, m * k_topk / k_up_slot_div);
    const dim3 grid(2 * kI / k_tile, gy);
    const bool loop = gy < m * k_topk;

#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma && is_fast_expert_format(fmt)) {
        detail::up_120a(x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl,
                        Shape{kH, kI, kExperts, k_topk, k_softcap, swiglu_limit}, stream, delta_gu);
        return;
    }
#endif
    if (is_fast_expert_format(fmt)) {
        dispatch_fast_fmt(fmt, [&](auto fmt_c) {
            launch_up_fast_impl<kH, kI, kExperts, std::decay_t<decltype(fmt_c)>::value, k_softcap>(
                x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl, stream,
                delta_gu, swiglu_limit);
        });
        return;
    }
    if constexpr (kH == 2048 && kI == 512 && kExperts == 256) {
        if (is_kquant_fast_format(fmt) && delta_gu == nullptr && swiglu_limit <= 0.0f) {
            detail::up_kquant(x_bf16, m, idx, expert, out_bf16, policy, split, k_softcap,
                              evict_first, enable_pdl, stream);
            return;
        }
    }
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (is_fast_expert_format(std::decay_t<decltype(fmt_tag)>::value)) {
            SEPPIA_UNREACHABLE();
        } else if constexpr (kH % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            const auto* w = static_cast<const uint8_t*>(expert.w13);
            dispatch_bool(split, [&](auto split_c) {
                dispatch_bool(loop, [&](auto loop_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_generic_kernel<kH, kI, kExperts,
                                              std::decay_t<decltype(fmt_tag)>::value,
                                              std::decay_t<decltype(split_c)>::value,
                                              std::decay_t<decltype(loop_c)>::value, k_softcap>,
                        grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x_bf16, idx, w,
                        expert.w13_scale, expert.w13_factor, m, out_bf16, delta_gu, swiglu_limit));
                });
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

__constant__ float k_e2m1_const[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__global__ void dequant_nvfp4_kernel(const uint8_t* __restrict__ codes,
                                     const __nv_fp8_e4m3* __restrict__ scales,
                                     const float* __restrict__ factor,
                                     const int32_t* __restrict__ experts,
                                     uint16_t* __restrict__ out, int64_t blocks_per_expert,
                                     int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total) return;
    const int64_t slot = b / blocks_per_expert;
    const int64_t within = b % blocks_per_expert;
    const int64_t e = experts[slot];
    const int64_t src = e * blocks_per_expert + within;
    const float scale = static_cast<float>(scales[src]);
    const float f = factor[e];
    const uint2 c = *reinterpret_cast<const uint2*>(codes + src * 8);
    const uint32_t w[2] = {c.x, c.y};
    alignas(16) uint16_t v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t byte = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
        v[2 * i] = f32_to_bf16_bits((k_e2m1_const[byte & 0xFu] * scale) * f);
        v[2 * i + 1] = f32_to_bf16_bits((k_e2m1_const[byte >> 4] * scale) * f);
    }
    auto* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 16);
    dst[0] = reinterpret_cast<const uint4*>(v)[0];
    dst[1] = reinterpret_cast<const uint4*>(v)[1];
}

__global__ void dequant_mxfp8_kernel(const __nv_fp8_e4m3* __restrict__ codes,
                                     const uint8_t* __restrict__ scales,
                                     const int32_t* __restrict__ experts,
                                     uint16_t* __restrict__ out, int64_t blocks_per_expert,
                                     int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total) return;
    const int64_t slot = b / blocks_per_expert;
    const int64_t within = b % blocks_per_expert;
    const int64_t src = static_cast<int64_t>(experts[slot]) * blocks_per_expert + within;
    const float s = seppia::ue8m0_to_f32(scales[src]);
    const auto* c = reinterpret_cast<const uint4*>(codes + src * 32);
    auto* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 32);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint4 raw = c[q];
        const auto* f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        alignas(16) uint16_t v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = f32_to_bf16_bits(static_cast<float>(f[i]) * s);
        dst[2 * q] = reinterpret_cast<const uint4*>(v)[0];
        dst[2 * q + 1] = reinterpret_cast<const uint4*>(v)[1];
    }
}

template <ExpertFormat k_fmt, bool k_s8tc = false>
__global__ void dequant_chunk32_kernel(const uint8_t* __restrict__ codes,
                                       const void* __restrict__ scales,
                                       const float* __restrict__ factor,
                                       const int32_t* __restrict__ experts, int rows, int cols,
                                       uint16_t* __restrict__ out, int64_t total_chunks) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_chunks) return;
    const int chunks_per_row = cols / 32;
    const int64_t chunks_per_expert = static_cast<int64_t>(rows) * chunks_per_row;
    const int64_t slot = idx / chunks_per_expert;
    const int64_t rem = idx % chunks_per_expert;
    const int row = static_cast<int>(rem / chunks_per_row);
    const int chunk = static_cast<int>(rem % chunks_per_row);
    const int e = experts[slot];

    uint32_t packed[16];
    if constexpr (k_s8tc) {
        decode_s8tc_row_chunk32<k_fmt>(codes, e, row, rows, cols, chunk, packed);
    } else {
        const std::size_t global_row = static_cast<std::size_t>(e) * rows + row;
        const std::size_t rb = expert_row_bytes(k_fmt, cols);
        decode_row_chunk32<k_fmt>(codes + global_row * rb, scales, factor, e, global_row, cols,
                                  chunk, packed);
    }
    auto* dst = reinterpret_cast<uint4*>(out + idx * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i] = make_uint4(packed[4 * i], packed[4 * i + 1], packed[4 * i + 2], packed[4 * i + 3]);
    }
}

template <ExpertFormat k_fmt, UpActMode k_act, bool k_s8tc = false>
__global__ void __launch_bounds__(256, 1)
moe_up_runtime_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const void* __restrict__ ws,
                      const float* __restrict__ wfactor, int hidden, int inter, int top_k,
                      uint16_t* __restrict__ out, const float2* __restrict__ delta_gu = nullptr,
                      float swiglu_limit = 0.0f, float act_clamp = 0.0f) {
    constexpr bool k_nongated = (k_act == UpActMode::nongated_sqrelu_tanh);
    constexpr bool k_split =
        (k_act == UpActMode::gated_split || k_act == UpActMode::gated_split_softcap);
    constexpr bool k_softcap = (k_act == UpActMode::gated_interleaved_softcap ||
                                k_act == UpActMode::gated_split_softcap);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = static_cast<int>(blockIdx.x) * 8 + warp;
    if (col >= inter) return;

    pdl_wait();
    const int slot = static_cast<int>(blockIdx.y);
    const int tok = slot / top_k;
    const int e = pdl_load_dep_i32(idx + slot);
    if (e < 0) {
        pdl_trigger();
        return;
    }
    const std::size_t rb = expert_row_bytes(k_fmt, hidden);
    const int local_g = (k_nongated || k_split) ? col : (2 * col);
    const int local_u = k_split ? (inter + col) : (2 * col + 1);
    const std::size_t ebase =
        static_cast<std::size_t>(e) *
        (k_nongated ? static_cast<std::size_t>(inter) : (2u * static_cast<std::size_t>(inter)));
    const std::size_t row_g = ebase + static_cast<std::size_t>(local_g);
    const std::size_t row_u = ebase + static_cast<std::size_t>(local_u);
    const uint16_t* x_row = x + static_cast<std::size_t>(tok) * hidden;
    const int n_chunks = hidden >> 5;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int chunk = lane; chunk < n_chunks; chunk += 32) {
        uint32_t xv[16];
        uint32_t wv[16];
        load_x_chunk<true>(x_row + chunk * 32, xv);
        if constexpr (k_s8tc) {
            decode_s8tc_row_chunk32<k_fmt>(w, e, local_g, 2 * inter, hidden, chunk, wv);
            acc_g += dot_bf16x2_16(wv, xv);
            if constexpr (!k_nongated) {
                decode_s8tc_row_chunk32<k_fmt>(w, e, local_u, 2 * inter, hidden, chunk, wv);
                acc_u += dot_bf16x2_16(wv, xv);
            }
        } else {
            decode_row_chunk32<k_fmt>(w + row_g * rb, ws, wfactor, e, row_g, hidden, chunk, wv);
            acc_g += dot_bf16x2_16(wv, xv);
            if constexpr (!k_nongated) {
                decode_row_chunk32<k_fmt>(w + row_u * rb, ws, wfactor, e, row_u, hidden, chunk, wv);
                acc_u += dot_bf16x2_16(wv, xv);
            }
        }
    }
    float gate = warp_reduce_sum(acc_g);
    float up = 0.0f;
    if constexpr (!k_nongated) up = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const std::size_t oi = static_cast<std::size_t>(slot) * inter + col;
        if constexpr (k_nongated) {
            (void)delta_gu;
            (void)swiglu_limit;
            out[oi] = f32_to_bf16_bits(squared_relu_tanh_act(gate, act_clamp));
        } else {
            (void)act_clamp;
            if (delta_gu != nullptr) {
                const float2 dg = delta_gu[oi];
                gate += dg.x;
                up += dg.y;
            }
            out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up, swiglu_limit));
        }
    }
    pdl_trigger();
}

template <ExpertFormat k_f>
void launch_up_runtime_s8tc(dim3 grid, const uint16_t* x_bf16, const int32_t* idx, const uint8_t* w,
                            UpActMode act_mode, bool enable_pdl, const Shape& shape,
                            uint16_t* out_bf16, const float2* delta_gu, cudaStream_t stream) {
    dispatch_up_act_mode(act_mode, [&](auto act_c) {
        constexpr UpActMode k_mode = std::decay_t<decltype(act_c)>::value;
        if constexpr (k_mode != UpActMode::nongated_sqrelu_tanh) {
            CUDA_CHECK(pdl_launch(
                moe_up_runtime_kernel<k_f, k_mode, true>, grid, dim3(256), 0, stream, enable_pdl,
                x_bf16, idx, w, nullptr, nullptr, shape.hidden, shape.inter, shape.top_k, out_bf16,
                delta_gu, shape.swiglu_limit, shape.act_clamp));
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

void up_runtime(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                uint16_t* out_bf16, const LaunchPolicy& policy, const Shape& shape,
                cudaStream_t stream, const float2* delta_gu) {
    const ExpertFormat fmt = expert.w13_format;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const UpActMode act_mode = resolve_up_act_mode(expert.gate_up, shape);
    const dim3 grid(static_cast<unsigned>(math::ceil_div(shape.inter, 8)),
                    static_cast<unsigned>(m * shape.top_k));
    if (expert.w13_layout == ExpertLayout::s8tc_16x256) {
        dispatch_moe_s8tc_fmt(fmt, [&](auto fmt_tag) {
            launch_up_runtime_s8tc<std::decay_t<decltype(fmt_tag)>::value>(
                grid, x_bf16, idx, w, act_mode, policy.pdl, shape, out_bf16, delta_gu, stream);
        });
        return;
    }
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        dispatch_up_act_mode(act_mode, [&](auto act_c) {
            CUDA_CHECK(pdl_launch(
                moe_up_runtime_kernel<std::decay_t<decltype(fmt_tag)>::value,
                                      std::decay_t<decltype(act_c)>::value, false>,
                grid, dim3(256), 0, stream, policy.pdl, x_bf16, idx, w, expert.w13_scale,
                expert.w13_factor, shape.hidden, shape.inter, shape.top_k, out_bf16, delta_gu,
                shape.swiglu_limit, shape.act_clamp));
        });
    });
}

enum class UpPath : std::uint8_t {
    s8tc,
    nvfp4_bf16tc,
    mxfp4_decode,
    iq_dp4a,
    fast_tile,
    runtime,
};

UpPath pick_up_path(const Expert& expert, int m, const Shape& shape, const float2* delta_gu,
                    const Workspace* ws) noexcept {
    const bool gated_swiglu =
        (expert.gate_up != GateUpLayout::nongated && shape.act == MoeAct::swiglu);
    if (expert.w13_layout == ExpertLayout::s8tc_16x256) {
        return (gated_swiglu && shape.top_k <= 64) ? UpPath::s8tc : UpPath::runtime;
    }
    if (gated_swiglu && expert.w13_format == ExpertFormat::nvfp4 &&
        static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) <=
            static_cast<std::size_t>(k_nvfp4_max_slots) &&
        (shape.hidden % 32) == 0) {
        return UpPath::nvfp4_bf16tc;
    }
    if (detail::supports_mxfp4_up_decode(expert, m, shape, delta_gu)) {
        return UpPath::mxfp4_decode;
    }
    if (detail::supports_iq_dp4a_up_decode(expert, m, shape, delta_gu, ws)) {
        return UpPath::iq_dp4a;
    }
    if (gated_swiglu && shape.has_fast_tile()) {
        return UpPath::fast_tile;
    }
    return UpPath::runtime;
}

}  // namespace

void up(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
        uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
        const Shape& shape, const float2* delta_gu, const Workspace* ws) {
    validate_up_args(x_bf16, m, idx, expert, out_bf16, shape, delta_gu);
    switch (pick_up_path(expert, m, shape, delta_gu, ws)) {
        case UpPath::s8tc:
            detail::up_s8tc(x_bf16, m, idx, expert, out_bf16, policy, stream, shape, delta_gu, ws);
            return;
        case UpPath::nvfp4_bf16tc:
            up_nvfp4_bf16tc(x_bf16, m, idx, expert, out_bf16, ws, policy, stream, shape, delta_gu);
            return;
        case UpPath::mxfp4_decode:
            detail::up_mxfp4_decode(x_bf16, m, idx, expert, out_bf16, policy, stream, shape);
            return;
        case UpPath::iq_dp4a:
            detail::up_iq_dp4a(x_bf16, m, idx, expert, out_bf16, *ws, policy, stream, shape);
            return;
        case UpPath::fast_tile:
            dispatch_tile_spec(shape, "moe::up: unsupported MoE shape", [&](auto dims) {
                using D = decltype(dims);
                dispatch_bool(shape.softcap_act, [&](auto soft_c) {
                    up_impl<D::k_h, D::k_i, D::k_experts, decltype(soft_c)::value>(
                        x_bf16, m, idx, expert, out_bf16, policy, stream, delta_gu,
                        shape.swiglu_limit);
                });
            });
            return;
        case UpPath::runtime:
            if (detail::is_accelerated_decode_moe_fmt(expert.w13_format) && delta_gu == nullptr) {
                perf::state().note("moe_up_runtime_fallback",
                                   "accelerated MoE format fell back to runtime decode kernel");
            }
            up_runtime(x_bf16, m, idx, expert, out_bf16, policy, shape, stream, delta_gu);
            return;
    }
    SEPPIA_UNREACHABLE();
}

void dequant_experts(const void* codes, const void* scales, const float* factor,
                     const int32_t* experts, int n, int rows, int cols,
                     ExpertFormat format, uint16_t* out_bf16, cudaStream_t stream,
                     ExpertLayout layout) {
    SEPPIA_CHECK(n >= 0 && rows > 0 && cols > 0, "moe::dequant_experts: invalid dimensions");
    if (n == 0) return;
    SEPPIA_CHECK(codes != nullptr && experts != nullptr && out_bf16 != nullptr,
                 "moe::dequant_experts: null pointer");
    SEPPIA_CHECK(cols % expert_block_qk(format) == 0,
                 "moe::dequant_experts: cols not divisible by block size");
    constexpr int k_threads = 256;

    if (layout == ExpertLayout::s8tc_16x256) {
        SEPPIA_CHECK(supports_moe_s8tc(format, rows, cols),
                     "moe::dequant_experts: unsupported s8tc_16x256 format or shape");
        const int64_t total_chunks = static_cast<int64_t>(n) * rows * (cols / 32);
        const unsigned grid = static_cast<unsigned>((total_chunks + k_threads - 1) / k_threads);
        const auto* c = static_cast<const uint8_t*>(codes);
        dispatch_moe_s8tc_fmt(format, [&](auto fmt_tag) {
            dequant_chunk32_kernel<std::decay_t<decltype(fmt_tag)>::value, true>
                <<<grid, k_threads, 0, stream>>>(c, nullptr, nullptr, experts, rows, cols, out_bf16,
                                                 total_chunks);
        });
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (format == ExpertFormat::nvfp4) {
        SEPPIA_CHECK(scales != nullptr && factor != nullptr,
                     "moe::dequant_experts: nvfp4 requires scales and factor");
        const int64_t bpe = static_cast<int64_t>(rows) * (cols / 16);
        const int64_t total = static_cast<int64_t>(n) * bpe;
        dequant_nvfp4_kernel<<<static_cast<unsigned>((total + k_threads - 1) / k_threads),
                               k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(codes), static_cast<const __nv_fp8_e4m3*>(scales), factor,
            experts, out_bf16, bpe, total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (format == ExpertFormat::mxfp8) {
        SEPPIA_CHECK(scales != nullptr, "moe::dequant_experts: mxfp8 requires scales");
        const int64_t bpe = static_cast<int64_t>(rows) * (cols / 32);
        const int64_t total = static_cast<int64_t>(n) * bpe;
        dequant_mxfp8_kernel<<<static_cast<unsigned>((total + k_threads - 1) / k_threads),
                               k_threads, 0, stream>>>(
            static_cast<const __nv_fp8_e4m3*>(codes), static_cast<const uint8_t*>(scales), experts,
            out_bf16, bpe, total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (format == ExpertFormat::mxfp8_block32) {
        SEPPIA_CHECK(scales != nullptr, "moe::dequant_experts: mxfp8_block32 requires scales");
        SEPPIA_CHECK((rows % 32) == 0 && (cols % 32) == 0,
                     "moe::dequant_experts: mxfp8_block32 requires rows and cols divisible by 32");
    }
    if (format == ExpertFormat::fp8_block) {
        SEPPIA_CHECK(scales != nullptr, "moe::dequant_experts: fp8_block requires scales");
        SEPPIA_CHECK((rows % 128) == 0 && (cols % 128) == 0,
                     "moe::dequant_experts: fp8_block requires rows and cols divisible by 128");
    }
    SEPPIA_CHECK(cols % 32 == 0, "moe::dequant_experts: cols must be divisible by 32");
    const int64_t total_chunks = static_cast<int64_t>(n) * rows * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_chunks + k_threads - 1) / k_threads);
    const auto* c = static_cast<const uint8_t*>(codes);
    dispatch_expert_format(format, [&](auto fmt_tag) {
        constexpr ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
        if constexpr (k_f != ExpertFormat::nvfp4 && k_f != ExpertFormat::mxfp8) {
            dequant_chunk32_kernel<k_f><<<grid, k_threads, 0, stream>>>(
                c, scales, factor, experts, rows, cols, out_bf16, total_chunks);
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
