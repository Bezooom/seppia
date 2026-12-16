#include "kernels/rope/rope.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::rope {
namespace {

constexpr int k_block_threads = 256;

struct YarnCoeff {
    float neg_2_log_theta_over_d = 0.0f;
    float inv_scale = 1.0f;
    float yarn_low = 0.0f;
    float yarn_inv_span = 0.0f;
};

YarnCoeff compute_yarn_coeff(const Params& p, int rotary_dim) {
    const int half_dim = rotary_dim / 2;
    const double log_theta = std::log(static_cast<double>(p.theta));
    YarnCoeff out{};
    out.neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * log_theta / static_cast<double>(rotary_dim));
    out.inv_scale = 1.0f / p.scale;
    if (p.orig_max_pos > 0 && p.scale > 1.0f) {
        constexpr double k_two_pi = 6.283185307179586476925286766559;
        auto corr_dim = [&](double n_rot) {
            return (static_cast<double>(rotary_dim) *
                    std::log(static_cast<double>(p.orig_max_pos) / (n_rot * k_two_pi))) /
                   (2.0 * log_theta);
        };
        const double lo = std::max(0.0, std::floor(corr_dim(static_cast<double>(p.yarn_beta_fast))));
        const double hi = std::min(static_cast<double>(half_dim - 1),
                                   std::ceil(corr_dim(static_cast<double>(p.yarn_beta_slow))));
        const double span = (hi > lo) ? (hi - lo) : 1e-3;
        out.yarn_low = static_cast<float>(lo);
        out.yarn_inv_span = static_cast<float>(1.0 / span);
    }
    return out;
}

__device__ __forceinline__ float pair_inv_freq(int pair, float neg_2_log_theta_over_d,
                                               float inv_scale, float yarn_low,
                                               float yarn_inv_span) {
    const float base_inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    if (yarn_inv_span > 0.0f) {
        const float ramp =
            1.0f - fminf(fmaxf((static_cast<float>(pair) - yarn_low) * yarn_inv_span, 0.0f), 1.0f);
        return base_inv_freq * fmaf(ramp, 1.0f - inv_scale, inv_scale);
    }
    return base_inv_freq * inv_scale;
}

__global__ void __launch_bounds__(k_block_threads)
neox_rope_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, int q_heads,
                      int total_heads, int head_dim, int half_dim, int rope_offset,
                      int q_row_stride, int k_row_stride, std::int64_t pos_offset,
                      const std::int64_t* __restrict__ positions, int pos_stride,
                      float neg_2_log_theta_over_d, float inv_scale, float yarn_low,
                      float yarn_inv_span, float attn_scale, float sin_sign) {
    const int token = static_cast<int>(blockIdx.x);
    const int idx = static_cast<int>(blockIdx.y) * k_block_threads + static_cast<int>(threadIdx.x);
    const int total_pairs = total_heads * half_dim;
    if (idx >= total_pairs) return;

    const int head = idx / half_dim;
    const int pair = idx - head * half_dim;
    const std::int64_t pos =
        positions ? ((pos_stride != 0 ? positions[token] : (positions[0] + token)) + pos_offset)
                  : (pos_offset + token);

    const float inv_freq =
        pair_inv_freq(pair, neg_2_log_theta_over_d, inv_scale, yarn_low, yarn_inv_span);
    float s = 0.0f;
    float c = 0.0f;
    sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);

    const float ce = c * attn_scale;
    const float se = s * attn_scale * sin_sign;
    __nv_bfloat16* vec =
        ((head < q_heads)
             ? (q + static_cast<std::size_t>(token) * static_cast<std::size_t>(q_row_stride) +
                static_cast<std::size_t>(head) * static_cast<std::size_t>(head_dim))
             : (k + static_cast<std::size_t>(token) * static_cast<std::size_t>(k_row_stride) +
                static_cast<std::size_t>(head - q_heads) * static_cast<std::size_t>(head_dim))) +
        rope_offset;
    const float x0 = __bfloat162float(vec[pair]);
    const float x1 = __bfloat162float(vec[pair + half_dim]);
    vec[pair] = __float2bfloat16_rn(fmaf(x0, ce, -x1 * se));
    vec[pair + half_dim] = __float2bfloat16_rn(fmaf(x0, se, x1 * ce));
}

__global__ void __launch_bounds__(k_block_threads)
interleaved_rope_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                             int q_heads, int total_heads, int head_dim, int half_dim,
                             int rope_offset, int q_row_stride, int k_row_stride,
                             std::int64_t pos_offset, const std::int64_t* __restrict__ positions,
                             int pos_stride, float neg_2_log_theta_over_d, float inv_scale,
                             float yarn_low, float yarn_inv_span, float attn_scale,
                             float sin_sign) {
    const int token = static_cast<int>(blockIdx.x);
    const int idx = static_cast<int>(blockIdx.y) * k_block_threads + static_cast<int>(threadIdx.x);
    const int total_pairs = total_heads * half_dim;
    if (idx >= total_pairs) return;

    const int head = idx / half_dim;
    const int pair = idx - head * half_dim;
    const std::int64_t pos =
        positions ? ((pos_stride != 0 ? positions[token] : (positions[0] + token)) + pos_offset)
                  : (pos_offset + token);

    const float inv_freq =
        pair_inv_freq(pair, neg_2_log_theta_over_d, inv_scale, yarn_low, yarn_inv_span);
    float s = 0.0f;
    float c = 0.0f;
    sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);

    const float ce = c * attn_scale;
    const float se = s * attn_scale * sin_sign;
    __nv_bfloat16* vec =
        ((head < q_heads)
             ? (q + static_cast<std::size_t>(token) * static_cast<std::size_t>(q_row_stride) +
                static_cast<std::size_t>(head) * static_cast<std::size_t>(head_dim))
             : (k + static_cast<std::size_t>(token) * static_cast<std::size_t>(k_row_stride) +
                static_cast<std::size_t>(head - q_heads) * static_cast<std::size_t>(head_dim))) +
        rope_offset;
    const int off = 2 * pair;
    const float x0 = __bfloat162float(vec[off]);
    const float x1 = __bfloat162float(vec[off + 1]);
    vec[off] = __float2bfloat16_rn(fmaf(x0, ce, -x1 * se));
    vec[off + 1] = __float2bfloat16_rn(fmaf(x0, se, x1 * ce));
}

__global__ void __launch_bounds__(k_block_threads)
neox_2d_rope_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                         const std::int32_t* __restrict__ hpos,
                         const std::int32_t* __restrict__ wpos, int q_heads, int total_heads,
                         int head_dim, int q_row_stride, int k_row_stride,
                         float neg_2_log_theta_over_axis) {
    const int token = static_cast<int>(blockIdx.x);
    const int axis_dim = head_dim / 2;
    const int quarter_dim = axis_dim / 2;
    const int half_dim = head_dim / 2;
    const int idx = static_cast<int>(blockIdx.y) * k_block_threads + static_cast<int>(threadIdx.x);
    if (idx >= total_heads * half_dim) return;

    const int head = idx / half_dim;
    const int pair = idx - head * half_dim;
    const bool is_w = pair >= quarter_dim;
    const int local_pair = is_w ? (pair - quarter_dim) : pair;
    const float pos = static_cast<float>(is_w ? wpos[token] : hpos[token]);
    const float inv_freq = expf(static_cast<float>(local_pair) * neg_2_log_theta_over_axis);
    float s = 0.0f;
    float c = 0.0f;
    sincos_cody_waite(pos * inv_freq, s, c);

    __nv_bfloat16* vec =
        ((head < q_heads)
             ? (q + static_cast<std::size_t>(token) * static_cast<std::size_t>(q_row_stride) +
                static_cast<std::size_t>(head) * static_cast<std::size_t>(head_dim))
             : (k + static_cast<std::size_t>(token) * static_cast<std::size_t>(k_row_stride) +
                static_cast<std::size_t>(head - q_heads) * static_cast<std::size_t>(head_dim))) +
        (is_w ? axis_dim : 0);
    const float x0 = __bfloat162float(vec[local_pair]);
    const float x1 = __bfloat162float(vec[local_pair + quarter_dim]);
    vec[local_pair] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    vec[local_pair + quarter_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

void validate_1d_args(const Args& args, const char* tag, int& head_dim, int& rotary_dim,
                      int& active_kv_heads) {
    head_dim = args.params.head_dim;
    rotary_dim = args.params.rotary_dim > 0 ? args.params.rotary_dim : head_dim;
    SEPPIA_CHECK(head_dim > 0 && rotary_dim > 0 && args.rope_offset >= 0 &&
                     args.rope_offset + rotary_dim <= head_dim && (rotary_dim % 2 == 0),
                 std::string(tag) + ": invalid head_dim, rotary_dim, or rope_offset");
    SEPPIA_CHECK(args.params.theta > 1.0f && args.params.scale > 0.0f,
                 std::string(tag) + ": invalid theta or scale");
    SEPPIA_CHECK(args.q != nullptr && args.q_heads > 0, std::string(tag) + ": invalid q");
    active_kv_heads = args.k != nullptr ? args.kv_heads : 0;
    SEPPIA_CHECK(args.k == nullptr || active_kv_heads > 0, std::string(tag) + ": invalid kv_heads");
}

}  // namespace

void apply_neox(const Args& args, cudaStream_t stream) {
    if (args.tokens <= 0) return;
    int head_dim = 0;
    int rotary_dim = 0;
    int active_kv_heads = 0;
    validate_1d_args(args, "rope::apply_neox", head_dim, rotary_dim, active_kv_heads);

    const int half_dim = rotary_dim / 2;
    const int total_heads = args.q_heads + active_kv_heads;
    const int q_stride = args.q_row_stride > 0 ? args.q_row_stride : args.q_heads * head_dim;
    const int k_stride = args.k_row_stride > 0 ? args.k_row_stride : active_kv_heads * head_dim;
    const YarnCoeff yc = compute_yarn_coeff(args.params, rotary_dim);
    const float sin_sign = args.inverse ? -1.0f : 1.0f;

    const unsigned blocks_y = static_cast<unsigned>(
        math::ceil_div(static_cast<std::size_t>(total_heads) * static_cast<std::size_t>(half_dim),
                       static_cast<std::size_t>(k_block_threads)));
    const dim3 grid(static_cast<unsigned>(args.tokens), blocks_y);
    neox_rope_bf16_kernel<<<grid, k_block_threads, 0, stream>>>(
        args.q, args.k, args.q_heads, total_heads, head_dim, half_dim, args.rope_offset, q_stride,
        k_stride, args.pos_offset, args.positions, args.pos_stride, yc.neg_2_log_theta_over_d,
        yc.inv_scale, yc.yarn_low, yc.yarn_inv_span, args.params.yarn_attn_scale, sin_sign);
    CUDA_CHECK(cudaGetLastError());
}

void apply_interleaved(const Args& args, cudaStream_t stream) {
    if (args.tokens <= 0) return;
    int head_dim = 0;
    int rotary_dim = 0;
    int active_kv_heads = 0;
    validate_1d_args(args, "rope::apply_interleaved", head_dim, rotary_dim, active_kv_heads);

    const int half_dim = rotary_dim / 2;
    const int total_heads = args.q_heads + active_kv_heads;
    const int q_stride = args.q_row_stride > 0 ? args.q_row_stride : args.q_heads * head_dim;
    const int k_stride = args.k_row_stride > 0 ? args.k_row_stride : active_kv_heads * head_dim;
    const YarnCoeff yc = compute_yarn_coeff(args.params, rotary_dim);
    const float sin_sign = args.inverse ? -1.0f : 1.0f;

    const unsigned blocks_y = static_cast<unsigned>(
        math::ceil_div(static_cast<std::size_t>(total_heads) * static_cast<std::size_t>(half_dim),
                       static_cast<std::size_t>(k_block_threads)));
    const dim3 grid(static_cast<unsigned>(args.tokens), blocks_y);
    interleaved_rope_bf16_kernel<<<grid, k_block_threads, 0, stream>>>(
        args.q, args.k, args.q_heads, total_heads, head_dim, half_dim, args.rope_offset, q_stride,
        k_stride, args.pos_offset, args.positions, args.pos_stride, yc.neg_2_log_theta_over_d,
        yc.inv_scale, yc.yarn_low, yc.yarn_inv_span, args.params.yarn_attn_scale, sin_sign);
    CUDA_CHECK(cudaGetLastError());
}

void apply_2d_neox(const Args2d& args, cudaStream_t stream) {
    if (args.tokens <= 0) return;
    SEPPIA_CHECK(args.head_dim > 0 && (args.head_dim % 4 == 0),
                 "rope::apply_2d_neox: head_dim must be a positive multiple of 4");
    SEPPIA_CHECK(args.theta > 1.0f, "rope::apply_2d_neox: invalid theta");
    SEPPIA_CHECK(args.q != nullptr && args.q_heads > 0 && args.hpos != nullptr &&
                     args.wpos != nullptr,
                 "rope::apply_2d_neox: null argument");
    const int active_kv_heads = args.k != nullptr ? args.kv_heads : 0;
    SEPPIA_CHECK(args.k == nullptr || active_kv_heads > 0, "rope::apply_2d_neox: invalid kv_heads");

    const int half_dim = args.head_dim / 2;
    const int total_heads = args.q_heads + active_kv_heads;
    const int q_stride = args.q_row_stride > 0 ? args.q_row_stride : args.q_heads * args.head_dim;
    const int k_stride =
        args.k_row_stride > 0 ? args.k_row_stride : active_kv_heads * args.head_dim;
    const float neg_2_log_theta_over_axis = static_cast<float>(
        -2.0 * std::log(static_cast<double>(args.theta)) / static_cast<double>(half_dim));

    const unsigned blocks_y = static_cast<unsigned>(
        math::ceil_div(static_cast<std::size_t>(total_heads) * static_cast<std::size_t>(half_dim),
                       static_cast<std::size_t>(k_block_threads)));
    const dim3 grid(static_cast<unsigned>(args.tokens), blocks_y);
    neox_2d_rope_bf16_kernel<<<grid, k_block_threads, 0, stream>>>(
        args.q, args.k, args.hpos, args.wpos, args.q_heads, total_heads, args.head_dim, q_stride,
        k_stride, neg_2_log_theta_over_axis);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::rope
