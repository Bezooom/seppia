#include "kernels/dense/reduce.cuh"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

// Explicit __fadd_rn/__fmul_rn and ATen BW = 512 / last_pow2(M) tree preserve bit-exact embed RMS norm.
template <int Bw>
__global__ void __launch_bounds__(Bw) embed_bf16_kernel(const int64_t* __restrict__ tokens,
                                                        const __nv_bfloat16* __restrict__ table,
                                                        const float* __restrict__ norm_w,
                                                        float* __restrict__ out) {
    constexpr int k_nv = k_h / 4;
    constexpr int k_per = (k_nv + Bw - 1) / Bw;
    __shared__ float part[Bw];
    __shared__ float rinv_s;
    const int m = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    float4 g[k_per];
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) g[k] = *reinterpret_cast<const float4*>(norm_w + 4 * (t + k * Bw));
    }
    pdl_wait();
    pdl_launch_dependents();
    const int64_t tok = pdl_load_dep_i64(tokens + m);
    const __nv_bfloat16* row = table + static_cast<std::size_t>(tok) * k_h;
    float4 v[k_per];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) {
            const uint2 u = *reinterpret_cast<const uint2*>(row + 4 * (t + k * Bw));
            v[k] = make_float4(bf16_lo_to_f32(u.x), bf16_hi_to_f32(u.x),
                               bf16_lo_to_f32(u.y), bf16_hi_to_f32(u.y));
            acc[0] = __fadd_rn(acc[0], __fmul_rn(v[k].x, v[k].x));
            acc[1] = __fadd_rn(acc[1], __fmul_rn(v[k].y, v[k].y));
            acc[2] = __fadd_rn(acc[2], __fmul_rn(v[k].z, v[k].z));
            acc[3] = __fadd_rn(acc[3], __fmul_rn(v[k].w, v[k].w));
        }
    }
    float s = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
    if constexpr (Bw > 32) {
        part[t] = s;
#pragma unroll
        for (int o = Bw / 2; o >= 32; o >>= 1) {
            __syncthreads();
            if (t < o) {
                s = __fadd_rn(s, part[t + o]);
                part[t] = s;
            }
        }
        __syncthreads();
    }
    if (t < 32) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xFFFFFFFFu, s, o));
        if (t == 0) rinv_s = rsqrtf(__fadd_rn(__fmul_rn(s, 1.0f / k_h), k_eps));
    }
    __syncthreads();
    const float rinv = rinv_s;
    float* o = out + static_cast<std::size_t>(m) * k_h;
#pragma unroll
    for (int k = 0; k < k_per; ++k) {
        if (t + k * Bw < k_nv) {
            const float4 x = v[k];
            const float4 w = g[k];
            *reinterpret_cast<float4*>(o + 4 * (t + k * Bw)) = make_float4(
                round_bf16(__fmul_rn(__fmul_rn(x.x, rinv), w.x)),
                round_bf16(__fmul_rn(__fmul_rn(x.y, rinv), w.y)),
                round_bf16(__fmul_rn(__fmul_rn(x.z, rinv), w.z)),
                round_bf16(__fmul_rn(__fmul_rn(x.w, rinv), w.w)));
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256) embed_quant_kernel(const int64_t* __restrict__ tokens,
                                                          weights::Dense table,
                                                          const float* __restrict__ norm_w,
                                                          float* __restrict__ out) {
    using Tile = WeightTile<Fmt>;
    __shared__ float row_buf[k_h];
    __shared__ float warp_ss[8];
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    pdl_wait();
    pdl_launch_dependents();
    const int tok = static_cast<int>(pdl_load_dep_i64(tokens + m));
    const float rscale = Tile::load_row_scale(table, tok);

    float ss = 0.0f;
    for (int col = tid * 8; col < k_h; col += 256 * 8) {
        const typename Tile::BlockState st =
            Tile::load_block(table, tok, col / Tile::k_block_k);
        float w[8];
        Tile::decode8_f32(st, col % Tile::k_block_k, w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = round_bf16(w[j] * rscale);
            row_buf[col + j] = val;
            ss = __fadd_rn(ss, __fmul_rn(val, val));
        }
    }
    const float total_ss =
        rsqrtf(__fadd_rn(__fmul_rn(block_reduce_sum_256(ss, warp_ss), 1.0f / k_h), k_eps));
    float* dst = out + static_cast<std::size_t>(m) * k_h;
    for (int col = tid * 4; col < k_h; col += 256 * 4) {
        const float4 x = *reinterpret_cast<const float4*>(row_buf + col);
        const float4 nw = *reinterpret_cast<const float4*>(norm_w + col);
        *reinterpret_cast<float4*>(dst + col) = make_float4(
            round_bf16(__fmul_rn(__fmul_rn(x.x, total_ss), nw.x)),
            round_bf16(__fmul_rn(__fmul_rn(x.y, total_ss), nw.y)),
            round_bf16(__fmul_rn(__fmul_rn(x.z, total_ss), nw.z)),
            round_bf16(__fmul_rn(__fmul_rn(x.w, total_ss), nw.w)));
    }
}

__global__ void __launch_bounds__(256)
embed_bf16_generic_kernel(const int64_t* __restrict__ tokens,
                          const __nv_bfloat16* __restrict__ table,
                          const float* __restrict__ norm_w, int hidden,
                          float* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t tok = tokens[row];
    const __nv_bfloat16* src = table + static_cast<std::size_t>(tok) * hidden;
    float* dst = out + static_cast<std::size_t>(row) * hidden;

    float ss = 0.0f;
    for (int i = tid; i < hidden; i += 256) {
        const float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    __shared__ float sm[8];
    const float inv = rsqrtf(block_reduce_sum_256(ss, sm) / static_cast<float>(hidden) + k_eps);
    for (int i = tid; i < hidden; i += 256) {
        dst[i] = __bfloat162float(src[i]) * inv * norm_w[i];
    }
}

}  // namespace

void embed(const int64_t* tokens, int m, const void* table_bf16, const float* norm_w, float* out,
           const gpu::Paths& paths, Stream stream, int hidden) {
    SEPPIA_CHECK(m >= 1 && hidden > 0 && tokens && table_bf16 && norm_w && out,
                 "dense::embed: invalid argument");
    const auto* tbl = static_cast<const __nv_bfloat16*>(table_bf16);
    if (hidden != k_h) {
        embed_bf16_generic_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            tokens, tbl, norm_w, hidden, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    auto go = [&](auto bw_c) {
        constexpr int k_bw = decltype(bw_c)::value;
        launch_dense(embed_bf16_kernel<k_bw>, dim3(static_cast<unsigned>(m)), k_bw, 0, 1, false,
                     use_pdl, stream, tokens, tbl, norm_w, out);
    };
    if (m == 1) go(std::integral_constant<int, 512>{});
    else if (m < 4) go(std::integral_constant<int, 256>{});
    else if (m < 8) go(std::integral_constant<int, 128>{});
    else go(std::integral_constant<int, 64>{});
}

void embed(const int64_t* tokens, int m, const weights::Dense& table, const float* norm_w,
           float* out, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(m >= 1 && tokens && table.data && table.cols == k_h && norm_w && out,
                 "dense::embed(Dense): invalid argument");
    if (table.format == weights::DenseFormat::bf16) {
        embed(tokens, m, table.data, norm_w, out, paths, stream);
        return;
    }
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on);
    const dim3 grid(static_cast<unsigned>(m));
    dispatch_dense_format(table.format, "dense::embed(Dense): unsupported format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        if constexpr (k_fmt != weights::DenseFormat::bf16) {
            if constexpr (k_fmt == weights::DenseFormat::int4) {
                SEPPIA_CHECK(table.group_elems == 128 && table.scales != nullptr,
                             "dense::embed int4: requires group_elems == 128");
            }
            launch_dense(embed_quant_kernel<k_fmt>, grid, 256, 0, 1, false, use_pdl, stream, tokens,
                         table, norm_w, out);
        }
    });
}

}  // namespace seppia::kernels::dense
