#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/q8_quant.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/quant_decode.cuh"
#include "kernels/moe/common.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {
namespace {

constexpr int k_iq_max_slots = 128;

constexpr bool is_iq_dp4a_format(ExpertFormat fmt) noexcept {
    switch (fmt) {
        case ExpertFormat::iq1_s:
        case ExpertFormat::iq1_m:
        case ExpertFormat::iq2_xxs:
        case ExpertFormat::iq2_xs:
        case ExpertFormat::iq2_s:
        case ExpertFormat::iq3_xxs:
        case ExpertFormat::iq3_s:
        case ExpertFormat::q2_k:
            return true;
        default:
            return false;
    }
}

constexpr std::size_t iq_q8_qs_bytes(int rows, int cols) noexcept {
    const std::size_t nblks = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols >> 5);
    return math::align_up(nblks * 32u, k_workspace_align_bytes);
}

constexpr std::size_t iq_q8_total_bytes(int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols & 31) != 0) return 0;
    const std::size_t nblks = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols >> 5);
    return math::align_up(nblks * 32u, k_workspace_align_bytes) +
           math::align_up(nblks * sizeof(float2), k_workspace_align_bytes);
}

template <bool NeedsSum>
__global__ void __launch_bounds__(128)
iq_quantize_bf16_q8_1_kernel(const uint16_t* __restrict__ src, int rows, int cols, int nblocks,
                             int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    if (idx >= rows * nblocks) return;
    const int r = idx / nblocks;
    const int b = idx - r * nblocks;
    const float xf = bf16_bits_to_f32(src[static_cast<std::size_t>(r) * cols + b * 32 + lane]);
    float d = 0.0f;
    float s = 0.0f;
    q8::quantize_f32_warp32<NeedsSum>(xf, q8_qs + static_cast<std::size_t>(idx) * 8, d, &s, lane);
    if (lane == 0) q8_ds[idx] = make_float2(d, s);
}

template <ExpertFormat Fmt, l2::Evict Evict>
__device__ __forceinline__ void dp4a_256_one(const uint8_t* blk, int blk_base,
                                             const int32_t* __restrict__ q8_qs,
                                             const float2* __restrict__ q8_ds, int nblocks,
                                             uint64_t wpol, int lane, float& acc) {
    float a[1] = {acc};
    if constexpr (Fmt == ExpertFormat::iq1_s) {
        qdec::dp4a_256_iq1_s<1>(blk, blk_base, q8_qs, q8_ds, nblocks, lane, a);
    } else if constexpr (Fmt == ExpertFormat::iq1_m) {
        qdec::dp4a_256_iq1_m<1>(blk, blk_base, q8_qs, q8_ds, nblocks, lane, a);
    } else if constexpr (Fmt == ExpertFormat::iq2_xxs) {
        qdec::dp4a_256_iq2_xxs<1>(blk, blk_base, q8_qs, q8_ds, nblocks, lane, a);
    } else if constexpr (Fmt == ExpertFormat::iq2_xs) {
        qdec::dp4a_256_iq2_xs<1>(blk, blk_base, q8_qs, q8_ds, nblocks, lane, a);
    } else if constexpr (Fmt == ExpertFormat::iq2_s) {
        qdec::dp4a_256_iq2_s<1>(blk, blk_base, q8_qs, q8_ds, nblocks, lane, a);
    } else if constexpr (Fmt == ExpertFormat::iq3_xxs) {
        qdec::dp4a_256_iq3_xxs<1>(blk, blk_base, q8_qs, q8_ds, nblocks, lane, a);
    } else if constexpr (Fmt == ExpertFormat::iq3_s) {
        qdec::dp4a_256_iq3_s<1>(blk, blk_base, q8_qs, q8_ds, nblocks, lane, a);
    } else if constexpr (Fmt == ExpertFormat::q2_k) {
        qdec::dp4a_256_q2_k<1, Evict>(blk, blk_base, q8_qs, q8_ds, nblocks, wpol, lane, a);
    }
    acc = a[0];
}

template <UpActMode ActMode>
__device__ __forceinline__ uint16_t eval_iq_up_act(float a, float b, float swiglu_limit,
                                                   float act_clamp) {
    if constexpr (ActMode == UpActMode::nongated_sqrelu_tanh) {
        (void)b;
        (void)swiglu_limit;
        return f32_to_bf16_bits(squared_relu_tanh_act(a, act_clamp));
    } else if constexpr (ActMode == UpActMode::gated_interleaved_softcap ||
                         ActMode == UpActMode::gated_split_softcap) {
        (void)act_clamp;
        return f32_to_bf16_bits(swiglu_act<true>(a, b, swiglu_limit));
    } else {
        (void)act_clamp;
        return f32_to_bf16_bits(swiglu_act<false>(a, b, swiglu_limit));
    }
}

template <ExpertFormat Fmt, UpActMode ActMode, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
moe_up_iq_dp4a_kernel(const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
                      const int32_t* __restrict__ idx, const uint8_t* __restrict__ w, int m,
                      int hidden, int inter, int top_k, uint16_t* __restrict__ out,
                      float swiglu_limit, float act_clamp) {
    constexpr bool k_nongated = (ActMode == UpActMode::nongated_sqrelu_tanh);
    constexpr bool k_split =
        (ActMode == UpActMode::gated_split || ActMode == UpActMode::gated_split_softcap);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = static_cast<int>(blockIdx.x) * 8 + warp;
    if (col >= inter) return;

    const int slot = static_cast<int>(blockIdx.y);
    const int tok = slot / top_k;
    const int e = idx[slot];
    const int nblocks = hidden >> 5;
    const int nchunks = hidden >> 8;
    constexpr std::size_t blk_bytes = expert_row_bytes(Fmt, 256);
    const std::size_t rb = static_cast<std::size_t>(nchunks) * blk_bytes;
    const std::size_t rows_per_e = static_cast<std::size_t>(k_nongated ? inter : (2 * inter));
    const std::size_t ebase = static_cast<std::size_t>(e) * rows_per_e;
    const int row_g = k_nongated ? col : (k_split ? col : (2 * col));
    const int row_u = k_split ? (inter + col) : (2 * col + 1);
    const uint8_t* wg_row = w + (ebase + static_cast<std::size_t>(row_g)) * rb;
    const uint8_t* wu_row =
        k_nongated ? nullptr : (w + (ebase + static_cast<std::size_t>(row_u)) * rb);

    const std::size_t q_off = static_cast<std::size_t>(tok) * nblocks;
    const int32_t* xq = q8_qs + q_off * 8;
    const float2* xd = q8_ds + q_off;
    const uint64_t wpol = l2::policy<Evict>();
    (void)m;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int ch = 0; ch < nchunks; ++ch) {
        dp4a_256_one<Fmt, Evict>(wg_row + static_cast<std::size_t>(ch) * blk_bytes, ch << 3, xq, xd,
                                 nblocks, wpol, lane, acc_g);
        if constexpr (!k_nongated) {
            dp4a_256_one<Fmt, Evict>(wu_row + static_cast<std::size_t>(ch) * blk_bytes, ch << 3, xq,
                                     xd, nblocks, wpol, lane, acc_u);
        }
    }
    const float g_val = warp_reduce_sum(acc_g);
    const float u_val = k_nongated ? 0.0f : warp_reduce_sum(acc_u);
    if (lane == 0) {
        out[static_cast<std::size_t>(slot) * inter + col] =
            eval_iq_up_act<ActMode>(g_val, u_val, swiglu_limit, act_clamp);
    }
}

template <ExpertFormat Fmt, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
moe_down_iq_dp4a_kernel(const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
                        const int32_t* __restrict__ idx, const float* __restrict__ wts,
                        const uint8_t* __restrict__ w, int m, int hidden, int inter, int top_k,
                        float* __restrict__ out_f32) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ch = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ch >= hidden) return;

    const int nblocks = inter >> 5;
    const int nchunks = inter >> 8;
    constexpr std::size_t blk_bytes = expert_row_bytes(Fmt, 256);
    const std::size_t rb = static_cast<std::size_t>(nchunks) * blk_bytes;
    const uint64_t wpol = l2::policy<Evict>();

    for (int mi = 0; mi < m; ++mi) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int slot = mi * top_k + k;
            const int e = idx[slot];
            const float wk = wts[slot];
            const uint8_t* w_row =
                w + (static_cast<std::size_t>(e) * hidden + static_cast<std::size_t>(ch)) * rb;
            const std::size_t q_off = static_cast<std::size_t>(slot) * nblocks;
            const int32_t* aq = q8_qs + q_off * 8;
            const float2* ad = q8_ds + q_off;
            float partial = 0.0f;
            for (int c = 0; c < nchunks; ++c) {
                dp4a_256_one<Fmt, Evict>(w_row + static_cast<std::size_t>(c) * blk_bytes, c << 3,
                                         aq, ad, nblocks, wpol, lane, partial);
            }
            const float dot = warp_reduce_sum(partial);
            if (lane == 0) acc = fmaf(wk, dot, acc);
        }
        if (lane == 0) out_f32[static_cast<std::size_t>(mi) * hidden + ch] = acc;
    }
}

template <class Fn>
void dispatch_iq_dp4a_format(ExpertFormat fmt, Fn&& fn) {
    switch (fmt) {
        case ExpertFormat::iq1_s: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq1_s>{}); break;
        case ExpertFormat::iq1_m: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq1_m>{}); break;
        case ExpertFormat::iq2_xxs: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_xxs>{}); break;
        case ExpertFormat::iq2_xs: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_xs>{}); break;
        case ExpertFormat::iq2_s: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_s>{}); break;
        case ExpertFormat::iq3_xxs: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq3_xxs>{}); break;
        case ExpertFormat::iq3_s: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq3_s>{}); break;
        case ExpertFormat::q2_k: fn(std::integral_constant<ExpertFormat, ExpertFormat::q2_k>{}); break;
        default: SEPPIA_UNREACHABLE();
    }
}

template <ExpertFormat Fmt, l2::Evict Evict>
void launch_iq_up_act(const int32_t* q8_qs, const float2* q8_ds, const int32_t* idx,
                      const uint8_t* w_ptr, int m, const Shape& shape, UpActMode mode,
                      uint16_t* out_bf16, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(math::ceil_div(shape.inter, 8)),
                    static_cast<unsigned>(m * shape.top_k));
    switch (mode) {
        case UpActMode::nongated_sqrelu_tanh:
            moe_up_iq_dp4a_kernel<Fmt, UpActMode::nongated_sqrelu_tanh, Evict>
                <<<grid, 256, 0, stream>>>(q8_qs, q8_ds, idx, w_ptr, m, shape.hidden, shape.inter,
                                           shape.top_k, out_bf16, shape.swiglu_limit,
                                           shape.act_clamp);
            break;
        case UpActMode::gated_interleaved:
            moe_up_iq_dp4a_kernel<Fmt, UpActMode::gated_interleaved, Evict>
                <<<grid, 256, 0, stream>>>(q8_qs, q8_ds, idx, w_ptr, m, shape.hidden, shape.inter,
                                           shape.top_k, out_bf16, shape.swiglu_limit,
                                           shape.act_clamp);
            break;
        case UpActMode::gated_interleaved_softcap:
            moe_up_iq_dp4a_kernel<Fmt, UpActMode::gated_interleaved_softcap, Evict>
                <<<grid, 256, 0, stream>>>(q8_qs, q8_ds, idx, w_ptr, m, shape.hidden, shape.inter,
                                           shape.top_k, out_bf16, shape.swiglu_limit,
                                           shape.act_clamp);
            break;
        case UpActMode::gated_split:
            moe_up_iq_dp4a_kernel<Fmt, UpActMode::gated_split, Evict>
                <<<grid, 256, 0, stream>>>(q8_qs, q8_ds, idx, w_ptr, m, shape.hidden, shape.inter,
                                           shape.top_k, out_bf16, shape.swiglu_limit,
                                           shape.act_clamp);
            break;
        case UpActMode::gated_split_softcap:
            moe_up_iq_dp4a_kernel<Fmt, UpActMode::gated_split_softcap, Evict>
                <<<grid, 256, 0, stream>>>(q8_qs, q8_ds, idx, w_ptr, m, shape.hidden, shape.inter,
                                           shape.top_k, out_bf16, shape.swiglu_limit,
                                           shape.act_clamp);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ExpertFormat Fmt>
void launch_iq_up_fmt(const int32_t* q8_qs, const float2* q8_ds, const int32_t* idx,
                      const uint8_t* w_ptr, int m, const Shape& shape, UpActMode mode,
                      uint16_t* out_bf16, bool use_l2, cudaStream_t stream) {
    if (use_l2) {
        launch_iq_up_act<Fmt, l2::Evict::first>(q8_qs, q8_ds, idx, w_ptr, m, shape, mode, out_bf16,
                                                stream);
    } else {
        launch_iq_up_act<Fmt, l2::Evict::none>(q8_qs, q8_ds, idx, w_ptr, m, shape, mode, out_bf16,
                                               stream);
    }
}

template <ExpertFormat Fmt>
void launch_iq_down_fmt(const int32_t* q8_qs, const float2* q8_ds, const int32_t* idx,
                        const float* wts, const uint8_t* w_ptr, int m, const Shape& shape,
                        float* out_f32, bool use_l2, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(math::ceil_div(shape.hidden, 8)));
    if (use_l2) {
        moe_down_iq_dp4a_kernel<Fmt, l2::Evict::first><<<grid, 256, 0, stream>>>(
            q8_qs, q8_ds, idx, wts, w_ptr, m, shape.hidden, shape.inter, shape.top_k, out_f32);
    } else {
        moe_down_iq_dp4a_kernel<Fmt, l2::Evict::none><<<grid, 256, 0, stream>>>(
            q8_qs, q8_ds, idx, wts, w_ptr, m, shape.hidden, shape.inter, shape.top_k, out_f32);
    }
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_q8_1(const uint16_t* src, int rows, int cols, bool needs_sum,
                        int32_t* q8_qs, float2* q8_ds, cudaStream_t stream) {
    const int nblocks = cols >> 5;
    const unsigned grid = static_cast<unsigned>((rows * nblocks + 3) / 4);
    if (needs_sum) {
        iq_quantize_bf16_q8_1_kernel<true>
            <<<grid, 128, 0, stream>>>(src, rows, cols, nblocks, q8_qs, q8_ds);
    } else {
        iq_quantize_bf16_q8_1_kernel<false>
            <<<grid, 128, 0, stream>>>(src, rows, cols, nblocks, q8_qs, q8_ds);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

bool supports_iq_dp4a_up_decode(const Expert& expert, int m, const Shape& shape,
                                const float2* delta_gu, const Workspace* ws) noexcept {
    if (!is_iq_dp4a_format(expert.w13_format) || expert.w13_layout != ExpertLayout::row_major) {
        return false;
    }
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act)) return false;
    if (delta_gu != nullptr) return false;
    if (m < 1 || m > k_max_decode_m || shape.top_k < 1 || m * shape.top_k > k_iq_max_slots) {
        return false;
    }
    if (shape.hidden <= 0 || shape.inter <= 0 || (shape.hidden % 256) != 0) return false;
    if (ws == nullptr || ws->scratch == nullptr ||
        ws->scratch_bytes < iq_q8_total_bytes(m, shape.hidden)) {
        return false;
    }
    return true;
}

bool supports_iq_dp4a_down_decode(const Expert& expert, int m, const Shape& shape,
                                  const float* conv_w, const Workspace& ws) noexcept {
    if (!is_iq_dp4a_format(expert.w2_format) || expert.w2_layout != ExpertLayout::row_major) {
        return false;
    }
    if (conv_w != nullptr) return false;
    if (m < 1 || m > k_max_decode_m || shape.top_k < 1 || m * shape.top_k > k_iq_max_slots) {
        return false;
    }
    if (shape.hidden <= 0 || shape.inter <= 0 || (shape.inter % 256) != 0) return false;
    return ws.scratch != nullptr &&
           ws.scratch_bytes >= iq_q8_total_bytes(m * shape.top_k, shape.inter);
}

void up_iq_dp4a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                uint16_t* out_bf16, const Workspace& ws, const LaunchPolicy& policy,
                cudaStream_t stream, const Shape& shape) {
    SEPPIA_CHECK(supports_iq_dp4a_up_decode(expert, m, shape, nullptr, &ws),
                 "moe::up_iq_dp4a: unsupported shape or workspace");
    auto* base = static_cast<uint8_t*>(ws.scratch);
    auto* q8_qs = reinterpret_cast<int32_t*>(base);
    auto* q8_ds = reinterpret_cast<float2*>(base + iq_q8_qs_bytes(m, shape.hidden));
    const bool needs_sum = weights::expert_spec(expert.w13_format).needs_q8_sum;
    quantize_bf16_q8_1(x_bf16, m, shape.hidden, needs_sum, q8_qs, q8_ds, stream);
    const UpActMode mode = resolve_up_act_mode(expert.gate_up, shape);
    const auto* w_ptr = static_cast<const uint8_t*>(expert.w13);
    dispatch_iq_dp4a_format(expert.w13_format, [&](auto fmt_tag) {
        launch_iq_up_fmt<std::decay_t<decltype(fmt_tag)>::value>(
            q8_qs, q8_ds, idx, w_ptr, m, shape, mode, out_bf16, policy.l2_evict_first, stream);
    });
}

void down_iq_dp4a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, float* out_f32, const Workspace& ws,
                  const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    SEPPIA_CHECK(supports_iq_dp4a_down_decode(expert, m, shape, nullptr, ws),
                 "moe::down_iq_dp4a: unsupported shape or workspace");
    const int nslots = m * shape.top_k;
    auto* base = static_cast<uint8_t*>(ws.scratch);
    auto* q8_qs = reinterpret_cast<int32_t*>(base);
    auto* q8_ds = reinterpret_cast<float2*>(base + iq_q8_qs_bytes(nslots, shape.inter));
    const bool needs_sum = weights::expert_spec(expert.w2_format).needs_q8_sum;
    quantize_bf16_q8_1(act_bf16, nslots, shape.inter, needs_sum, q8_qs, q8_ds, stream);
    const auto* w_ptr = static_cast<const uint8_t*>(expert.w2);
    dispatch_iq_dp4a_format(expert.w2_format, [&](auto fmt_tag) {
        launch_iq_down_fmt<std::decay_t<decltype(fmt_tag)>::value>(
            q8_qs, q8_ds, idx, wts, w_ptr, m, shape, out_f32, policy.l2_evict_first, stream);
    });
}

}  // namespace seppia::kernels::moe::detail
