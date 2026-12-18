#include "core/arena.h"
#include "core/convert.h"
#include "core/memory.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "l0_common.h"
#include "models/common/graph.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "kernels/moe/nvfp4_decode.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

std::vector<__nv_bfloat16> rand_bf16(Rng& rng, std::size_t n, double scale = 0.5) {
    std::vector<__nv_bfloat16> out(n);
    for (auto& v : out) v = __float2bfloat16_rn(static_cast<float>(scale * rng.normal()));
    return out;
}

std::vector<__half> rand_f16(Rng& rng, std::size_t n, double scale = 0.5) {
    std::vector<__half> out(n);
    for (auto& v : out) v = __float2half_rn(static_cast<float>(scale * rng.normal()));
    return out;
}

std::vector<float> rand_f32(Rng& rng, std::size_t n, double scale = 0.5) {
    std::vector<float> out(n);
    for (auto& v : out) v = static_cast<float>(scale * rng.normal());
    return out;
}

template <class X, class W = float>
std::vector<double> cpu_norm_ref(const std::vector<X>& x, int rows, int cols, float eps,
                                 bool center_mean, const std::vector<W>* w = nullptr,
                                 const std::vector<W>* b = nullptr) {
    std::vector<double> ref(std::size_t(rows) * std::size_t(cols));
    for (int r = 0; r < rows; ++r) {
        const std::size_t base = std::size_t(r) * std::size_t(cols);
        double mean = 0.0;
        if (center_mean) {
            for (int c = 0; c < cols; ++c) mean += to_f64(x[base + std::size_t(c)]);
            mean /= static_cast<double>(cols);
        }
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double d = to_f64(x[base + std::size_t(c)]) - mean;
            ss += d * d;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(cols) + static_cast<double>(eps));
        for (int c = 0; c < cols; ++c) {
            const std::size_t idx = base + std::size_t(c);
            double v = (to_f64(x[idx]) - mean) * inv * (w ? to_f64((*w)[std::size_t(c)]) : 1.0);
            if (b) v += to_f64((*b)[std::size_t(c)]);
            ref[idx] = v;
        }
    }
    return ref;
}

std::vector<double> cpu_gemm_ref(const std::vector<__nv_bfloat16>& x,
                                 const std::vector<__nv_bfloat16>& w, int m, int n, int k,
                                 const std::vector<__nv_bfloat16>* bias = nullptr) {
    std::vector<double> out(std::size_t(m) * std::size_t(n), 0.0);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            double acc = bias ? to_f64((*bias)[std::size_t(c)]) : 0.0;
            for (int j = 0; j < k; ++j) {
                acc += to_f64(x[std::size_t(r) * k + std::size_t(j)]) *
                       to_f64(w[std::size_t(c) * k + std::size_t(j)]);
            }
            out[std::size_t(r) * n + std::size_t(c)] = acc;
        }
    }
    return out;
}

double ref_gelu_tanh(double x) {
    constexpr double k_sqrt_2_over_pi = 0.7978845608028654;
    return 0.5 * x * (1.0 + std::tanh(k_sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
}

double ref_gelu_exact(double x) {
    constexpr double k_inv_sqrt2 = 0.7071067811865475;
    return 0.5 * x * (1.0 + std::erf(x * k_inv_sqrt2));
}

void test_rms_and_layer_norm(Rng& rng, const GpuContext& gpu) {
    constexpr int k_rows = 17;
    constexpr int k_cols = 313;
    constexpr float k_eps = 1e-5f;

    const auto x_bf = rand_bf16(rng, std::size_t(k_rows) * k_cols);
    const auto x_f16 = rand_f16(rng, std::size_t(k_rows) * k_cols);
    const auto x_f32 = rand_f32(rng, std::size_t(k_rows) * k_cols);
    const auto w_bf = rand_bf16(rng, k_cols, 1.0);
    const auto b_bf = rand_bf16(rng, k_cols, 0.2);
    const auto w_f16 = rand_f16(rng, k_cols, 1.0);
    const auto b_f16 = rand_f16(rng, k_cols, 0.2);
    const auto w_f32 = rand_f32(rng, k_cols, 1.0);
    const auto b_f32 = rand_f32(rng, k_cols, 0.2);

    DeviceArray<__nv_bfloat16> d_x_bf(x_bf), d_w_bf(w_bf), d_b_bf(b_bf);
    DeviceArray<__half> d_x_f16(x_f16), d_w_f16(w_f16), d_b_f16(b_f16);
    DeviceArray<float> d_x_f32(x_f32), d_w_f32(w_f32), d_b_f32(b_f32);

    cuda::Arena scratch(std::size_t{4} << 20);
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

    auto run_rms = [&](auto norm, auto& d_x, const auto& h_x, const auto* h_w, double tol) {
        auto s = c.scope();
        using ActT = std::remove_pointer_t<decltype(d_x.get())>;
        const auto y = norm(c, nn::Tensor<const ActT>{d_x.get(), k_rows, k_cols});
        gpu.sync();
        std::vector<ActT> got(y.numel());
        CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
        const auto ref = cpu_norm_ref(h_x, k_rows, k_cols, k_eps, false, h_w);
        SEPPIA_TEST_CHECK(max_abs(got, ref) < tol);
    };

    run_rms(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.get(), k_eps}, d_x_bf, x_bf, &w_bf, 3e-2);
    run_rms(nn::RmsNorm<__nv_bfloat16, float>{d_w_f32.get(), k_eps}, d_x_bf, x_bf, &w_f32, 3e-2);
    run_rms(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{nullptr, k_eps}, d_x_bf, x_bf,
            static_cast<const std::vector<__nv_bfloat16>*>(nullptr), 3e-2);
    run_rms(nn::RmsNorm<__half, __half>{d_w_f16.get(), k_eps}, d_x_f16, x_f16, &w_f16, 1e-2);
    run_rms(nn::RmsNorm<__half, float>{d_w_f32.get(), k_eps}, d_x_f16, x_f16, &w_f32, 1e-2);

    auto run_ln = [&](auto norm, auto& d_x, const auto& h_x, const auto* h_w, const auto* h_b,
                      double tol) {
        auto s = c.scope();
        using ActT = std::remove_pointer_t<decltype(d_x.get())>;
        const auto y = norm(c, nn::Tensor<const ActT>{d_x.get(), k_rows, k_cols});
        gpu.sync();
        std::vector<ActT> got(y.numel());
        CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
        const auto ref = cpu_norm_ref(h_x, k_rows, k_cols, k_eps, true, h_w, h_b);
        SEPPIA_TEST_CHECK(max_abs(got, ref) < tol);
    };

    run_ln(nn::LayerNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}, d_x_bf,
           x_bf, &w_bf, &b_bf, 4e-2);
    run_ln(nn::LayerNorm<__nv_bfloat16, float>{d_w_f32.get(), d_b_f32.get(), k_eps}, d_x_bf, x_bf,
           &w_f32, &b_f32, 4e-2);
    run_ln(nn::LayerNorm<__half, __half>{d_w_f16.get(), d_b_f16.get(), k_eps}, d_x_f16, x_f16, &w_f16,
           &b_f16, 1e-2);
    run_ln(nn::LayerNorm<float, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}, d_x_f32, x_f32,
           &w_bf, &b_bf, 2e-5);
    run_ln(nn::LayerNorm<float, float>{d_w_f32.get(), d_b_f32.get(), k_eps}, d_x_f32, x_f32, &w_f32,
           &b_f32, 2e-5);
}

void test_add_inplace_and_activations(Rng& rng, const GpuContext& gpu) {
    for (const int count : {512, 513}) {
        const auto a = rand_bf16(rng, count);
        const auto b = rand_bf16(rng, count);
        DeviceArray<__nv_bfloat16> d_a(a), d_b(b);
        cuda::Arena scratch(4096);
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        nn::add_inplace(c, {d_a.get(), 1, count}, {d_b.get(), 1, count});
        gpu.sync();
        std::vector<double> ref(count);
        for (int i = 0; i < count; ++i) ref[i] = to_f64(a[i]) + to_f64(b[i]);
        SEPPIA_TEST_CHECK(max_abs(d_a.download(), ref) < 3e-2);
    }

    constexpr int k_n = 1029;
    const auto x_f32 = rand_f32(rng, k_n, 2.0);
    const auto x_bf = rand_bf16(rng, k_n, 2.0);

    auto check_act = [&](auto gpu_f32, auto gpu_bf16, auto cpu_fn, double tol_f32, double tol_bf) {
        DeviceArray<float> d_f32(x_f32);
        DeviceArray<__nv_bfloat16> d_bf(x_bf);
        gpu_f32(d_f32.get(), k_n, gpu.stream.get());
        gpu_bf16(d_bf.get(), k_n, gpu.stream.get());
        gpu.sync();
        std::vector<double> ref_f32(k_n), ref_bf(k_n);
        for (int i = 0; i < k_n; ++i) {
            ref_f32[i] = cpu_fn(to_f64(x_f32[i]));
            ref_bf[i] = cpu_fn(to_f64(x_bf[i]));
        }
        SEPPIA_TEST_CHECK(max_abs(d_f32.download(), ref_f32) < tol_f32);
        SEPPIA_TEST_CHECK(max_abs(d_bf.download(), ref_bf) < tol_bf);
    };

    check_act(
        [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_tanh(p, n, s); },
        [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_tanh(p, n, s); },
        ref_gelu_tanh, 1e-5, 6e-2);
    check_act(
        [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_exact(p, n, s); },
        [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_exact(p, n, s); },
        ref_gelu_exact, 1e-5, 6e-2);
    check_act(
        [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::silu(p, n, s); },
        [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::silu(p, n, s); },
        silu_f64, 1e-5, 6e-2);

    constexpr int k_sw_rows = 11;
    constexpr int k_sw_cols = 137;
    const auto sw_f32 = rand_f32(rng, std::size_t(k_sw_rows) * 2 * k_sw_cols, 2.0);
    const auto sw_bf = rand_bf16(rng, std::size_t(k_sw_rows) * 2 * k_sw_cols, 2.0);
    DeviceArray<float> d_sw_in_f32(sw_f32), d_sw_out_f32(std::size_t(k_sw_rows) * k_sw_cols);
    DeviceArray<__nv_bfloat16> d_sw_in_bf(sw_bf), d_sw_out_bf(std::size_t(k_sw_rows) * k_sw_cols);
    kernels::norm::swiglu(d_sw_in_f32.get(), d_sw_out_f32.get(), k_sw_rows, k_sw_cols,
                          gpu.stream.get());
    kernels::norm::swiglu(d_sw_in_bf.get(), d_sw_out_bf.get(), k_sw_rows, k_sw_cols,
                          gpu.stream.get());
    gpu.sync();

    std::vector<double> ref_sw_f32(std::size_t(k_sw_rows) * k_sw_cols);
    std::vector<double> ref_sw_bf(std::size_t(k_sw_rows) * k_sw_cols);
    for (int r = 0; r < k_sw_rows; ++r) {
        for (int col = 0; col < k_sw_cols; ++col) {
            const std::size_t dst = std::size_t(r) * k_sw_cols + std::size_t(col);
            const std::size_t base = std::size_t(r) * 2 * k_sw_cols + std::size_t(col);
            ref_sw_f32[dst] = silu_f64(to_f64(sw_f32[base])) * to_f64(sw_f32[base + k_sw_cols]);
            ref_sw_bf[dst] = silu_f64(to_f64(sw_bf[base])) * to_f64(sw_bf[base + k_sw_cols]);
        }
    }
    SEPPIA_TEST_CHECK(max_abs(d_sw_out_f32.download(), ref_sw_f32) < 1e-5);
    SEPPIA_TEST_CHECK(max_abs(d_sw_out_bf.download(), ref_sw_bf) < 8e-2);
}

void test_linear(Rng& rng, const GpuContext& gpu) {
    {
        constexpr int k_m = 19;
        constexpr int k_n = 128;
        constexpr int k_k = 96;
        const auto x = rand_bf16(rng, std::size_t(k_m) * k_k, 0.35);
        const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.25);
        const auto bias = rand_bf16(rng, k_n, 0.15);
        const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_n, 0.3);

        DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_bias(bias), d_y(std::size_t(k_m) * k_n), d_h(h0);
        nn::Linear lin{};
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::DenseFormat::bf16};
        lin.bias = d_bias.get();
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

        lin.forward(c, {d_x.get(), k_m, k_k}, {d_y.get(), k_m, k_n});
        lin.add_to(c, {d_x.get(), k_m, k_k}, {d_h.get(), k_m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w, k_m, k_n, k_k, &bias);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 1e-2);
        std::vector<double> ref_h(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
        SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 1e-2);
    }

    {
        constexpr int k_m = 4;
        constexpr int k_n = 64;
        constexpr int k_k = 2304;
        const auto x = rand_bf16(rng, std::size_t(k_m) * k_k, 0.15);
        const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.15);
        const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_n, 0.25);

        DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_y(std::size_t(k_m) * k_n), d_h(h0);
        nn::Linear lin{};
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::DenseFormat::bf16};
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        SEPPIA_TEST_CHECK(mc.total_bytes() < (std::size_t{1} << 20));
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

        lin.forward(c, {d_x.get(), k_m, k_k}, {d_y.get(), k_m, k_n});
        lin.add_to(c, {d_x.get(), k_m, k_k}, {d_h.get(), k_m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w, k_m, k_n, k_k);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 1e-2);
        std::vector<double> ref_h(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
        SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 1e-2);
    }

    {
        constexpr int k_m = 70;
        constexpr int k_n = 260;
        constexpr int k_k = 256;
        const auto x = rand_bf16(rng, std::size_t(k_m) * k_k, 0.25);
        const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.2);
        const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_n, 0.25);

        DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_y(std::size_t(k_m) * k_n), d_h(h0);
        nn::Linear lin{};
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::DenseFormat::bf16};
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

        lin.forward(c, {d_x.get(), k_m, k_k}, {d_y.get(), k_m, k_n});
        lin.add_to(c, {d_x.get(), k_m, k_k}, {d_h.get(), k_m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w, k_m, k_n, k_k);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 1e-2);
        std::vector<double> ref_h(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
        SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 1e-2);
    }

    if (gpu.facts.has_fp8) {
        constexpr int k_n = 128;
        constexpr int k_k = 256;
        const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.2);
        DeviceArray<__nv_bfloat16> d_w_bf16(w);
        DeviceArray<uint8_t> d_w_fp8(std::size_t(k_n) * k_k);
        DeviceArray<float> d_w_scales(k_n);
        kernels::dense::quantize_fp8_rows(d_w_bf16.get(), k_n, k_k, d_w_fp8.get(), d_w_scales.get(),
                                          gpu.stream.get());
        gpu.sync();

        nn::Linear lin{};
        lin.w = {.data = d_w_fp8.get(),
                 .scales = d_w_scales.get(),
                 .rows = k_n,
                 .cols = k_k,
                 .format = weights::DenseFormat::fp8};
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        for (int m : {64, 70}) {
            const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
            const auto h0 = rand_bf16(rng, std::size_t(m) * k_n, 0.25);
            DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_n), d_h(h0);

            nn::Ctx mc = nn::Ctx::measure();
            lin.forward(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
            lin.add_to(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
            cuda::Arena scratch(mc.total_bytes());
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

            lin.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, k_n});
            lin.add_to(c, {d_x.get(), m, k_k}, {d_h.get(), m, k_n});
            gpu.sync();

            const auto ref = cpu_gemm_ref(x, w, m, k_n, k_k);
            SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 6e-2);
            std::vector<double> ref_h(ref.size());
            for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
            SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 6e-2);
        }

        {
            constexpr int k_pad_n = 260;
            const auto wp = rand_bf16(rng, std::size_t(k_pad_n) * k_k, 0.2);
            DeviceArray<__nv_bfloat16> d_wp_bf16(wp);
            DeviceArray<uint8_t> d_wp_fp8(std::size_t(k_pad_n) * k_k);
            DeviceArray<float> d_wp_scales(k_pad_n);
            kernels::dense::quantize_fp8_rows(d_wp_bf16.get(), k_pad_n, k_k, d_wp_fp8.get(),
                                              d_wp_scales.get(), gpu.stream.get());
            gpu.sync();

            nn::Linear lin_p{};
            lin_p.w = {.data = d_wp_fp8.get(),
                       .scales = d_wp_scales.get(),
                       .rows = k_pad_n,
                       .cols = k_k,
                       .format = weights::DenseFormat::fp8};
            lin_p.facts = &gpu.facts;
            lin_p.paths = &gpu.paths;
            lin_p.blas_workspace_bytes = std::size_t{4} << 20;

            for (const int m : {24, 70}) {
                const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
                const auto h0 = rand_bf16(rng, std::size_t(m) * k_pad_n, 0.25);
                DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_pad_n), d_h(h0);

                nn::Ctx mc = nn::Ctx::measure();
                lin_p.forward(mc, {nullptr, m, k_k}, {nullptr, m, k_pad_n});
                lin_p.add_to(mc, {nullptr, m, k_k}, {nullptr, m, k_pad_n});
                cuda::Arena scratch(mc.total_bytes());
                nn::Ctx c =
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

                lin_p.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, k_pad_n});
                lin_p.add_to(c, {d_x.get(), m, k_k}, {d_h.get(), m, k_pad_n});
                gpu.sync();

                const auto ref = cpu_gemm_ref(x, wp, m, k_pad_n, k_k);
                SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 6e-2);
                std::vector<double> ref_h(ref.size());
                for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
                SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 6e-2);
            }
        }

        {
            constexpr int k_bm = 128;
            constexpr int k_bn = 256;
            constexpr int k_bk = 1024;
            const auto x = rand_bf16(rng, std::size_t(k_bm) * k_bk, 0.15);
            const auto wb = rand_bf16(rng, std::size_t(k_bn) * k_bk, 0.15);
            DeviceArray<__nv_bfloat16> d_x(x), d_wb_bf16(wb), d_y(std::size_t(k_bm) * k_bn);
            DeviceArray<uint8_t> d_wb_fp8(std::size_t(k_bn) * k_bk);
            DeviceArray<float> d_wb_scales(k_bn);
            kernels::dense::quantize_fp8_rows(d_wb_bf16.get(), k_bn, k_bk, d_wb_fp8.get(),
                                              d_wb_scales.get(), gpu.stream.get());
            gpu.sync();

            nn::Linear lin_b{};
            lin_b.w = {.data = d_wb_fp8.get(),
                       .scales = d_wb_scales.get(),
                       .rows = k_bn,
                       .cols = k_bk,
                       .format = weights::DenseFormat::fp8};
            lin_b.facts = &gpu.facts;
            lin_b.paths = &gpu.paths;
            lin_b.blas_workspace_bytes = std::size_t{4} << 20;

            nn::Ctx mc = nn::Ctx::measure();
            lin_b.forward(mc, {nullptr, k_bm, k_bk}, {nullptr, k_bm, k_bn});
            cuda::Arena scratch(mc.total_bytes());
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            lin_b.forward(c, {d_x.get(), k_bm, k_bk}, {d_y.get(), k_bm, k_bn});
            gpu.sync();

            const auto ref = cpu_gemm_ref(x, wb, k_bm, k_bn, k_bk);
            SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 6e-2);
        }
    }

    if (gpu.facts.cc_major >= 8) {
        constexpr int k_k = 1024;
        for (const int n_out : {512, 524}) {
            const auto w = rand_bf16(rng, std::size_t(n_out) * k_k, 0.2);
            const auto bias = rand_bf16(rng, n_out, 0.15);
            DeviceArray<__nv_bfloat16> d_w_bf16(w), d_bias(bias);
            DeviceArray<uint8_t> d_w_i8(std::size_t(n_out) * k_k);
            DeviceArray<float> d_w_scales(n_out);
            kernels::dense::quantize_int8_rows(d_w_bf16.get(), n_out, k_k, d_w_i8.get(),
                                               d_w_scales.get(), gpu.stream.get());
            gpu.sync();

            nn::Linear lin_i8{};
            lin_i8.w = {.data = d_w_i8.get(),
                        .scales = d_w_scales.get(),
                        .rows = n_out,
                        .cols = k_k,
                        .format = weights::DenseFormat::int8};
            lin_i8.bias = d_bias.get();
            lin_i8.facts = &gpu.facts;
            lin_i8.paths = &gpu.paths;

            for (const int m : {128, 137}) {
                const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
                const auto h0 = rand_bf16(rng, std::size_t(m) * n_out, 0.25);
                DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * n_out), d_h(h0);

                nn::Ctx mc = nn::Ctx::measure();
                lin_i8.forward(mc, {nullptr, m, k_k}, {nullptr, m, n_out});
                lin_i8.add_to(mc, {nullptr, m, k_k}, {nullptr, m, n_out});
                SEPPIA_TEST_CHECK(mc.total_bytes() < (std::size_t{1} << 20));
                cuda::Arena scratch(mc.total_bytes());
                nn::Ctx c =
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

                lin_i8.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, n_out});
                lin_i8.add_to(c, {d_x.get(), m, k_k}, {d_h.get(), m, n_out});
                gpu.sync();

                const auto ref = cpu_gemm_ref(x, w, m, n_out, k_k, &bias);
                SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 2e-2);
                std::vector<double> ref_h(ref.size());
                for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
                SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 2e-2);
            }
        }
    }
}

void test_dense_quant_and_scale_prefill_shapes(Rng& rng, const GpuContext& gpu) {
    constexpr int k_rows = 73;
    constexpr int k_stride = 80;
    for (const int cols : {256, 512, 2048, 8192}) {
        const auto x = rand_bf16(rng, std::size_t(k_rows) * cols, 0.75);
        DeviceArray<__nv_bfloat16> d_x(x);
        DeviceArray<int8_t> d_i8(std::size_t(k_stride) * cols);
        DeviceArray<float> d_scales(k_stride);
        kernels::dense::quantize_act_int8(d_x.get(), 1, k_rows, k_stride, cols, d_i8.get(),
                                          d_scales.get(), gpu.stream.get());
        gpu.sync();

        const auto got_q = d_i8.download();
        const auto got_s = d_scales.download();
        double max_err = 0.0;
        for (int r = 0; r < k_stride; ++r) {
            if (r >= k_rows) {
                SEPPIA_TEST_CHECK(got_s[r] == 0.0f);
                for (int c = 0; c < cols; ++c) {
                    SEPPIA_TEST_CHECK(got_q[std::size_t(r) * cols + c] == 0);
                }
                continue;
            }
            double amax = 0.0;
            for (int c = 0; c < cols; ++c) {
                amax = std::max(amax, std::fabs(to_f64(x[std::size_t(r) * cols + c])));
            }
            const double ref_s = amax / 127.0;
            SEPPIA_TEST_CHECK(std::fabs(static_cast<double>(got_s[r]) - ref_s) < 1e-5);
            for (int c = 0; c < cols; ++c) {
                const double deq = static_cast<double>(got_q[std::size_t(r) * cols + c]) * got_s[r];
                max_err = std::max(max_err, std::fabs(deq - to_f64(x[std::size_t(r) * cols + c])));
            }
        }
        SEPPIA_TEST_CHECK(max_err < 4e-2);

        if (gpu.facts.has_fp8) {
            DeviceArray<uint8_t> d_fp8(std::size_t(k_rows) * cols);
            DeviceArray<float> d_fscales(k_rows);
            kernels::dense::quantize_act_fp8(d_x.get(), k_rows, cols, d_fp8.get(),
                                             d_fscales.get(), gpu.stream.get());
            gpu.sync();
            const auto got_fs = d_fscales.download();
            for (int r = 0; r < k_rows; ++r) {
                double amax = 0.0;
                for (int c = 0; c < cols; ++c) {
                    amax = std::max(amax, std::fabs(to_f64(x[std::size_t(r) * cols + c])));
                }
                SEPPIA_TEST_CHECK(std::fabs(static_cast<double>(got_fs[r]) - amax / 448.0) < 1e-5);
            }
        }

        const auto rs = rand_f32(rng, k_rows, 0.5);
        const auto cs = rand_f32(rng, cols, 0.5);
        DeviceArray<__nv_bfloat16> d_y(x);
        DeviceArray<float> d_rs(rs), d_cs(cs);
        kernels::dense::scale_bf16_rows_cols(d_y.get(), cols, d_rs.get(), d_cs.get(), k_rows, cols,
                                             gpu.stream.get());
        gpu.sync();
        const auto got_y = d_y.download();
        std::vector<double> ref_y(std::size_t(k_rows) * cols);
        for (int r = 0; r < k_rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                ref_y[std::size_t(r) * cols + c] =
                    to_f64(x[std::size_t(r) * cols + c]) * rs[r] * cs[c];
            }
        }
        SEPPIA_TEST_CHECK(max_abs(got_y, ref_y) < 3e-2);
    }
}

void test_mlp(Rng& rng, const GpuContext& gpu) {
    constexpr int k_m = 16;
    constexpr int k_in = 64;
    constexpr int k_hid = 96;
    constexpr int k_out = 64;

    const auto x = rand_bf16(rng, std::size_t(k_m) * k_in, 0.35);
    const auto w_gate = rand_bf16(rng, std::size_t(k_hid) * k_in, 0.25);
    const auto w_up = rand_bf16(rng, std::size_t(k_hid) * k_in, 0.25);
    const auto w_down = rand_bf16(rng, std::size_t(k_out) * k_hid, 0.25);
    std::vector<__nv_bfloat16> w_fc1_fused;
    w_fc1_fused.reserve(w_gate.size() + w_up.size());
    w_fc1_fused.insert(w_fc1_fused.end(), w_gate.begin(), w_gate.end());
    w_fc1_fused.insert(w_fc1_fused.end(), w_up.begin(), w_up.end());

    DeviceArray<__nv_bfloat16> d_x(x), d_w_gate(w_gate), d_w_up(w_up), d_w_fused(w_fc1_fused),
        d_w_down(w_down);

    auto make_lin = [&](const __nv_bfloat16* w_ptr, int out_f, int in_f) {
        nn::Linear l{};
        l.w = {.data = w_ptr, .rows = out_f, .cols = in_f, .format = weights::DenseFormat::bf16};
        l.facts = &gpu.facts;
        l.paths = &gpu.paths;
        l.blas_workspace_bytes = std::size_t{4} << 20;
        return l;
    };

    const nn::Mlp fused_swiglu{
          .fc1 = make_lin(d_w_fused.get(), 2 * k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = nn::Activation::swiglu,
    };
    const nn::Mlp split_swiglu{
          .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
          .up = make_lin(d_w_up.get(), k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = nn::Activation::swiglu,
    };
    const nn::Mlp gelu_mlp{
          .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = nn::Activation::gelu_tanh,
    };

    nn::Ctx mc = nn::Ctx::measure();
    (void)fused_swiglu(mc, {nullptr, k_m, k_in});
    (void)split_swiglu(mc, {nullptr, k_m, k_in});
    (void)gelu_mlp(mc, {nullptr, k_m, k_in});
    cuda::Arena scratch(mc.total_bytes());

    DeviceArray<__nv_bfloat16> d_y_fused(std::size_t(k_m) * k_out);
    DeviceArray<__nv_bfloat16> d_y_split(std::size_t(k_m) * k_out);
    DeviceArray<__nv_bfloat16> d_y_gelu(std::size_t(k_m) * k_out);
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        fused_swiglu.forward(c, {d_x.get(), k_m, k_in}, {d_y_fused.get(), k_m, k_out});
        split_swiglu.forward(c, {d_x.get(), k_m, k_in}, {d_y_split.get(), k_m, k_out});
        gelu_mlp.forward(c, {d_x.get(), k_m, k_in}, {d_y_gelu.get(), k_m, k_out});
    }
    gpu.sync();

    const auto g_ref = cpu_gemm_ref(x, w_gate, k_m, k_hid, k_in);
    const auto u_ref = cpu_gemm_ref(x, w_up, k_m, k_hid, k_in);
    std::vector<__nv_bfloat16> sw_act_bf(std::size_t(k_m) * k_hid);
    std::vector<__nv_bfloat16> ge_act_bf(std::size_t(k_m) * k_hid);
    for (std::size_t i = 0; i < sw_act_bf.size(); ++i) {
        sw_act_bf[i] = __float2bfloat16_rn(static_cast<float>(silu_f64(g_ref[i]) * u_ref[i]));
        ge_act_bf[i] = __float2bfloat16_rn(static_cast<float>(ref_gelu_tanh(g_ref[i])));
    }
    const auto ref_swiglu = cpu_gemm_ref(sw_act_bf, w_down, k_m, k_out, k_hid);
    const auto ref_gelu = cpu_gemm_ref(ge_act_bf, w_down, k_m, k_out, k_hid);

    SEPPIA_TEST_CHECK(rel_l2(d_y_fused.download(), ref_swiglu) < 2e-2);
    SEPPIA_TEST_CHECK(rel_l2(d_y_split.download(), ref_swiglu) < 2e-2);
    SEPPIA_TEST_CHECK(rel_l2(d_y_gelu.download(), ref_gelu) < 2e-2);
}

void test_nemochonk_squared_relu_tanh_and_nongated_moe(Rng& rng, const GpuContext& gpu) {
    constexpr int k_m = 8;
    constexpr int k_h = 128;
    constexpr int k_inter = 64;
    constexpr float k_clamp = 16.0f;

    const auto x = rand_bf16(rng, std::size_t(k_m) * k_h, 0.8);
    const auto w_up = rand_bf16(rng, std::size_t(k_inter) * k_h, 0.6);
    const auto w_down = rand_bf16(rng, std::size_t(k_h) * k_inter, 0.25);
    DeviceArray<__nv_bfloat16> d_x(x), d_w_up(w_up), d_w_down(w_down), d_y(std::size_t(k_m) * k_h);

    auto make_lin = [&](const __nv_bfloat16* p, int out_f, int in_f) {
        nn::Linear l{};
        l.w = {.data = p, .rows = out_f, .cols = in_f, .format = weights::DenseFormat::bf16};
        l.facts = &gpu.facts;
        l.paths = &gpu.paths;
        l.blas_workspace_bytes = std::size_t{4} << 20;
        return l;
    };
    const nn::Mlp sq_mlp{
        .fc1 = make_lin(d_w_up.get(), k_inter, k_h),
        .fc2 = make_lin(d_w_down.get(), k_h, k_inter),
        .act = nn::Activation::squared_relu_tanh,
        .act_clamp = k_clamp,
    };

    nn::Ctx mc = nn::Ctx::measure();
    (void)sq_mlp(mc, {nullptr, k_m, k_h});
    cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        sq_mlp.forward(c, {d_x.get(), k_m, k_h}, {d_y.get(), k_m, k_h});
    }
    gpu.sync();

    auto sq_relu_tanh = [&](double v) {
        const double t = static_cast<double>(k_clamp) * std::tanh(v / static_cast<double>(k_clamp));
        const double r = t > 0.0 ? t : 0.0;
        return r * r;
    };
    const auto u_ref = cpu_gemm_ref(x, w_up, k_m, k_inter, k_h);
    std::vector<__nv_bfloat16> act_bf(u_ref.size());
    for (std::size_t i = 0; i < u_ref.size(); ++i) {
        act_bf[i] = __float2bfloat16_rn(static_cast<float>(sq_relu_tanh(u_ref[i])));
    }
    const auto mlp_ref = cpu_gemm_ref(act_bf, w_down, k_m, k_h, k_inter);
    SEPPIA_TEST_CHECK(rel_l2(d_y.download(), mlp_ref) < 2.5e-2);

    constexpr int k_experts = 8;
    constexpr int k_topk = 2;
    constexpr float k_scale = 3.16f;
    const auto ew13 = rand_bf16(rng, std::size_t(k_experts) * k_inter * k_h, 0.35);
    const auto ew2 = rand_bf16(rng, std::size_t(k_experts) * k_h * k_inter, 0.2);
    const auto rlog = rand_f32(rng, std::size_t(k_m) * k_experts, 0.8);
    const auto rbias = rand_f32(rng, k_experts, 0.3);

    DeviceArray<__nv_bfloat16> d_ew13(ew13), d_ew2(ew2);
    DeviceArray<float> d_rlog(rlog), d_rbias(rbias);

    weights::Expert ex{};
    ex.w13 = d_ew13.get();
    ex.w2 = d_ew2.get();
    ex.w13_format = weights::ExpertFormat::bf16;
    ex.w2_format = weights::ExpertFormat::bf16;
    ex.gate_up = weights::GateUpLayout::nongated;

    kernels::moe::Shape sh{};
    sh.hidden = k_h;
    sh.inter = k_inter;
    sh.experts = k_experts;
    sh.top_k = k_topk;
    sh.act = kernels::moe::MoeAct::squared_relu_tanh;
    sh.act_clamp = k_clamp;

    for (const RouterScore score_mode :
         {RouterScore::normalized_sigmoid_score_bias, RouterScore::normalized_sigmoid_logit_bias}) {
        nn::MoE moe{ex, nullptr, d_rbias.get(), &gpu.facts, &gpu.paths, sh};
        moe.router_score = score_mode;
        moe.routed_scaling_factor = k_scale;
        const auto wb = moe.workspace_bytes(k_m, k_m);
        const std::size_t ws_bytes = std::max<std::size_t>(wb.scratch_bytes, 256);
        const std::size_t cnt_elems = std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 1u);
        DeviceArray<uint8_t> d_ws(ws_bytes);
        DeviceArray<uint32_t> d_cnt(cnt_elems);
        const kernels::moe::Workspace mws{d_ws.get(), ws_bytes, d_cnt.get(),
                                          cnt_elems * sizeof(uint32_t)};
        DeviceArray<__nv_bfloat16> d_out(std::size_t(k_m) * k_h);

        nn::Ctx mcm = nn::Ctx::measure();
        moe.prefill(mcm, {nullptr, k_m, k_h}, d_rlog.get(), {nullptr, k_m, k_h}, mws);
        cuda::Arena sc_moe(std::max<std::size_t>(mcm.total_bytes(), 256));
        {
            nn::Ctx cm = nn::Ctx::over(sc_moe.at(0), sc_moe.capacity_bytes(), gpu.stream.get());
            moe.prefill(cm, {d_x.get(), k_m, k_h}, d_rlog.get(), {d_out.get(), k_m, k_h}, mws);
        }
        gpu.sync();

        std::vector<double> ref(std::size_t(k_m) * k_h, 0.0);
        for (int t = 0; t < k_m; ++t) {
            std::vector<std::pair<double, int>> cand;
            std::vector<double> sig(k_experts);
            for (int e = 0; e < k_experts; ++e) {
                const double z = static_cast<double>(rlog[std::size_t(t) * k_experts + e]);
                const double b = static_cast<double>(rbias[e]);
                sig[e] = sigmoid_f64(z);
                if (score_mode == RouterScore::normalized_sigmoid_logit_bias) {
                    cand.emplace_back(z + b, e);
                } else {
                    cand.emplace_back(sig[e] + b, e);
                }
            }
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            double wsum = 0.0;
            for (int k = 0; k < k_topk; ++k) wsum += sig[cand[k].second];
            for (int k = 0; k < k_topk; ++k) {
                const int e = cand[k].second;
                const double wt = (wsum > 0.0 ? sig[e] / wsum : 0.0) * static_cast<double>(k_scale);
                std::vector<double> hid(k_inter, 0.0);
                for (int j = 0; j < k_inter; ++j) {
                    double acc = 0.0;
                    const std::size_t w_off = (std::size_t(e) * k_inter + j) * k_h;
                    for (int i = 0; i < k_h; ++i) {
                        acc += to_f64(x[std::size_t(t) * k_h + i]) * to_f64(ew13[w_off + i]);
                    }
                    hid[j] = sq_relu_tanh(acc);
                }
                for (int o = 0; o < k_h; ++o) {
                    double acc = 0.0;
                    const std::size_t w_off = (std::size_t(e) * k_h + o) * k_inter;
                    for (int j = 0; j < k_inter; ++j) {
                        acc += hid[j] * to_f64(ew2[w_off + j]);
                    }
                    ref[std::size_t(t) * k_h + o] += wt * acc;
                }
            }
        }
        SEPPIA_TEST_CHECK(rel_l2(d_out.download(), ref) < 3.5e-2);
    }
}

void test_embedding(Rng& rng, const GpuContext& gpu) {
    constexpr int k_vocab = 64;
    constexpr int k_dim = 128;
    const auto table = rand_bf16(rng, std::size_t(k_vocab) * k_dim, 0.8);
    const auto norm_w = rand_f32(rng, k_dim, 1.0);
    const std::vector<std::int32_t> ids{5, 0, 63, 17, 5};
    const int tokens = static_cast<int>(ids.size());

    DeviceArray<__nv_bfloat16> d_table(table);
    DeviceArray<float> d_norm_w(norm_w);
    DeviceArray<std::int32_t> d_ids(ids);
    DeviceArray<__nv_bfloat16> d_out_dev(std::size_t(tokens) * k_dim);
    DeviceArray<__nv_bfloat16> d_out_host(std::size_t(tokens) * k_dim);

    cuda::Arena scratch(4096);
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

    nn::Embedding emb_dev{};
    emb_dev.table = {.data = d_table.get(), .rows = k_vocab, .cols = k_dim,
                       .format = weights::DenseFormat::bf16};
    emb_dev.forward(c, d_ids.get(), tokens, {d_out_dev.get(), tokens, k_dim});

    nn::Embedding emb_host{};
    emb_host.table = {.data = table.data(), .rows = k_vocab, .cols = k_dim,
                        .format = weights::DenseFormat::bf16};
    emb_host.norm_w = d_norm_w.get();
    emb_host.forward_host(c, ids, {d_out_host.get(), tokens, k_dim});
    gpu.sync();

    std::vector<__nv_bfloat16> gathered(std::size_t(tokens) * k_dim);
    std::vector<double> ref_plain(std::size_t(tokens) * k_dim);
    for (int t = 0; t < tokens; ++t) {
        const int id = ids[static_cast<std::size_t>(t)];
        for (int j = 0; j < k_dim; ++j) {
            const __nv_bfloat16 v = table[std::size_t(id) * k_dim + std::size_t(j)];
            gathered[std::size_t(t) * k_dim + std::size_t(j)] = v;
            ref_plain[std::size_t(t) * k_dim + std::size_t(j)] = to_f64(v);
        }
    }
    SEPPIA_TEST_CHECK(max_abs(d_out_dev.download(), ref_plain) == 0.0);

    const auto ref_norm = cpu_norm_ref(gathered, tokens, k_dim, 1e-6f, false, &norm_w);
    SEPPIA_TEST_CHECK(max_abs(d_out_host.download(), ref_norm) < 3e-2);
}

void test_ctx_and_graph_cache(Rng& rng, const GpuContext& gpu) {
    constexpr int k_rows = 32;
    constexpr int k_cols = 256;
    constexpr float k_eps = 1e-5f;

    const auto h_init = rand_bf16(rng, std::size_t(k_rows) * k_cols, 0.7);
    const auto w1 = rand_bf16(rng, k_cols, 0.9);
    const auto w2 = rand_bf16(rng, k_cols, 0.9);
    const auto b2 = rand_bf16(rng, k_cols, 0.1);

    DeviceArray<__nv_bfloat16> d_w1(w1), d_w2(w2), d_b2(b2);
    const nn::RmsNorm<__nv_bfloat16> rms{d_w1.get(), k_eps};
    const nn::LayerNorm<__nv_bfloat16> ln{d_w2.get(), d_b2.get(), k_eps};

    auto run_body = [&](nn::Ctx& c, __nv_bfloat16* h_ptr) {
        nn::Tensor<__nv_bfloat16> h{h_ptr, k_rows, k_cols};
        {
            auto s = c.scope();
            const auto y = rms(c, h);
            nn::add_inplace(c, h, y);
        }
        {
            auto s = c.scope();
            const auto y = ln(c, h);
            nn::add_inplace(c, h, y);
        }
    };

    nn::Ctx mc = nn::Ctx::measure();
    run_body(mc, nullptr);
    const std::size_t ws_bytes = mc.total_bytes();
    SEPPIA_TEST_CHECK(ws_bytes >= std::size_t(k_rows) * k_cols * sizeof(__nv_bfloat16));

    cuda::Arena scratch(ws_bytes);
    DeviceArray<__nv_bfloat16> d_eager(h_init), d_graph(h_init);
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        run_body(c, d_eager.get());
    }
    gpu.sync();
    const auto eager_out = d_eager.download();

    model::GraphCache<int, int, 2> cache;
    const auto r1 = model::capture_or_replay(
        cache, 1, gpu.stream.get(),
        [&] {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            run_body(c, d_graph.get());
        },
        [] { return 42; });
    SEPPIA_TEST_EQ(r1.status, model::GraphReplay::captured);
    SEPPIA_TEST_CHECK(cache.contains(1));
    gpu.sync();
    const auto graph_out_1 = d_graph.download();

    for (std::size_t i = 0; i < eager_out.size(); ++i) {
        SEPPIA_TEST_CHECK(__bfloat162float(eager_out[i]) == __bfloat162float(graph_out_1[i]));
    }

    d_graph.upload(h_init);
    const auto r2 = model::capture_or_replay(
        cache, 1, gpu.stream.get(), [&] { throw std::logic_error("must hit cache"); },
        [] { return 99; });
    SEPPIA_TEST_EQ(r2.status, model::GraphReplay::hit);
    gpu.sync();
    const auto graph_out_2 = d_graph.download();
    for (std::size_t i = 0; i < eager_out.size(); ++i) {
        SEPPIA_TEST_CHECK(__bfloat162float(eager_out[i]) == __bfloat162float(graph_out_2[i]));
    }

    for (const int key : {2, 3}) {
        const auto res = model::capture_or_replay(cache, key, gpu.stream.get(), [&] {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            run_body(c, d_graph.get());
        });
        SEPPIA_TEST_EQ(res.status, model::GraphReplay::captured);
    }
    gpu.sync();
    SEPPIA_TEST_CHECK(!cache.contains(1));
    SEPPIA_TEST_CHECK(cache.contains(2));
    SEPPIA_TEST_CHECK(cache.contains(3));

    cache.clear();
    SEPPIA_TEST_CHECK(cache.entries.empty());
}

void test_bf16_gemm_odd_m_shapes(Rng& rng, const GpuContext& gpu) {
    constexpr int k_n = 64;
    constexpr int k_k = 4608;
    cuda::DeviceBuffer workspace(kernels::blas::k_default_workspace_bytes);
    const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.15);
    DeviceArray<__nv_bfloat16> d_w(w);

    for (const int m : {23, 63}) {
        const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.15);
        DeviceArray<__nv_bfloat16> d_x(x);
        DeviceArray<__nv_bfloat16> d_y(std::size_t(m) * k_n);
        const auto ref = cpu_gemm_ref(x, w, m, k_n, k_k);

        for (const bool with_workspace : {true, false}) {
            void* const ws_ptr = with_workspace ? workspace.data() : nullptr;
            const std::size_t ws_bytes = with_workspace ? workspace.bytes() : std::size_t{0};
            kernels::blas::bf16_gemm(d_x.get(), k_k, d_w.get(), k_k, d_y.get(), k_n, false, m, k_n,
                                     k_k, ws_ptr, ws_bytes, gpu.stream.get(),
                                     gpu::PrefillGemmPath::heuristic, gpu.facts.sms);
            gpu.sync();

            const auto got = d_y.download();
            SEPPIA_TEST_CHECK(rel_l2(got, ref) < 5e-3);
            SEPPIA_TEST_CHECK(max_abs(got, ref) < 5e-2);
        }
    }
}

void test_large_int8_linear(Rng& rng, const GpuContext& gpu) {
    if (gpu.facts.cc_major < 8) return;
    constexpr int k_n = 512;
    constexpr int k_k = 512;
    const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.2);
    DeviceArray<__nv_bfloat16> d_w_bf16(w);
    DeviceArray<uint8_t> d_w_i8(std::size_t(k_n) * k_k);
    DeviceArray<float> d_w_scales(k_n);
    kernels::dense::quantize_int8_rows(d_w_bf16.get(), k_n, k_k, d_w_i8.get(), d_w_scales.get(),
                                       gpu.stream.get());
    gpu.sync();

    nn::Linear lin_i8{};
    lin_i8.w = {.data = d_w_i8.get(),
                .scales = d_w_scales.get(),
                .rows = k_n,
                .cols = k_k,
                .format = weights::DenseFormat::int8};
    lin_i8.facts = &gpu.facts;
    lin_i8.paths = &gpu.paths;

    for (const int m : {256, 1024}) {
        const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
        DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_n);
        nn::Ctx mc = nn::Ctx::measure();
        lin_i8.forward(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        lin_i8.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w, m, k_n, k_k);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 2e-2);
    }
}

void test_linear_and_mlp_mx_paths(Rng& rng, const GpuContext& gpu) {
    constexpr int k_in = 256;
    constexpr int k_hid = 128;
    constexpr int k_out = 128;
    constexpr uint8_t k_e4m3_vals[8] = {0x38u, 0x3Cu, 0x40u, 0x44u, 0xB8u, 0xBCu, 0xC0u, 0xC4u};
    auto make_mxfp8_dev = [&](int rows, int cols, DeviceArray<uint8_t>& d_q,
                              DeviceArray<uint8_t>& d_sc, std::vector<__nv_bfloat16>& w_bf16_ref) {
        std::vector<uint8_t> q_h(std::size_t(rows) * cols);
        std::vector<uint8_t> sc_h(std::size_t(rows) * (cols / 32));
        w_bf16_ref.resize(std::size_t(rows) * cols);
        for (uint8_t& c : q_h) c = k_e4m3_vals[rng.next() & 7u];
        for (uint8_t& s : sc_h) s = static_cast<uint8_t>(123 + (rng.next() & 3u));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = fp8_e4m3_to_f32(q_h[std::size_t(r) * cols + c]) *
                                seppia::ue8m0_to_f32(sc_h[std::size_t(r) * (cols / 32) + (c >> 5)]);
                w_bf16_ref[std::size_t(r) * cols + c] = __float2bfloat16_rn(v);
            }
        }
        d_q = DeviceArray<uint8_t>(q_h);
        d_sc = DeviceArray<uint8_t>(sc_h);
    };

    DeviceArray<uint8_t> d_wg_q, d_wg_s, d_wu_q, d_wu_s, d_wd_q, d_wd_s;
    std::vector<__nv_bfloat16> wg_ref, wu_ref, wd_ref;
    make_mxfp8_dev(k_hid, k_in, d_wg_q, d_wg_s, wg_ref);
    make_mxfp8_dev(k_hid, k_in, d_wu_q, d_wu_s, wu_ref);
    make_mxfp8_dev(k_out, k_hid, d_wd_q, d_wd_s, wd_ref);

    auto make_lin = [&](const uint8_t* q, const uint8_t* sc, int r, int c, const gpu::Paths* p) {
        nn::Linear l{};
        l.w = {.data = q, .scales = sc, .rows = r, .cols = c, .format = weights::DenseFormat::mxfp8};
        l.facts = &gpu.facts;
        l.paths = p;
        l.blas_workspace_bytes = std::size_t{4} << 20;
        return l;
    };

    gpu::Paths mx_paths = gpu.paths;
    mx_paths.dense_m1 = gpu::DenseM1Path::auto_pick;
    const nn::Linear lin_mx = make_lin(d_wg_q.get(), d_wg_s.get(), k_hid, k_in, &mx_paths);
    const nn::Mlp mlp_mx{
        .fc1 = lin_mx,
        .up = make_lin(d_wu_q.get(), d_wu_s.get(), k_hid, k_in, &mx_paths),
        .fc2 = make_lin(d_wd_q.get(), d_wd_s.get(), k_out, k_hid, &mx_paths),
        .act = nn::Activation::swiglu,
    };

    for (int m : {1, 4, 8, 32}) {
        const auto x = rand_bf16(rng, std::size_t(m) * k_in, 0.35);
        DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_hid),
            d_mlp(std::size_t(m) * k_out);
        perf::state().reset_request();
        nn::Ctx mc = nn::Ctx::measure();
        lin_mx.forward(mc, {nullptr, m, k_in}, {nullptr, m, k_hid});
        mlp_mx.forward(mc, {nullptr, m, k_in}, {nullptr, m, k_out});
        SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());

        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        lin_mx.forward(c, {d_x.get(), m, k_in}, {d_y.get(), m, k_hid});
        mlp_mx.forward(c, {d_x.get(), m, k_in}, {d_mlp.get(), m, k_out});
        gpu.sync();
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), cpu_gemm_ref(x, wg_ref, m, k_hid, k_in)) < 1e-2);
        const auto g_ref = cpu_gemm_ref(x, wg_ref, m, k_hid, k_in);
        const auto u_ref = cpu_gemm_ref(x, wu_ref, m, k_hid, k_in);
        std::vector<__nv_bfloat16> act_ref(std::size_t(m) * k_hid);
        for (std::size_t i = 0; i < act_ref.size(); ++i) {
            act_ref[i] = __float2bfloat16_rn(static_cast<float>(silu_f64(g_ref[i]) * u_ref[i]));
        }
        SEPPIA_TEST_CHECK(
            rel_l2(d_mlp.download(), cpu_gemm_ref(act_ref, wd_ref, m, k_out, k_hid)) < 2e-2);
    }

    gpu::Paths fb_paths = gpu.paths;
    fb_paths.dense_m1 = gpu::DenseM1Path::cuda_core;
    const nn::Linear lin_fb = make_lin(d_wg_q.get(), d_wg_s.get(), k_hid, k_in, &fb_paths);
    const auto x1 = rand_bf16(rng, k_in, 0.35);
    DeviceArray<__nv_bfloat16> d_x1(x1), d_y1(k_hid);
    perf::state().reset_request();
    nn::Ctx mc_fb = nn::Ctx::measure();
    lin_fb.forward(mc_fb, {nullptr, 1, k_in}, {nullptr, 1, k_hid});
    SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());
    cuda::Arena scratch_fb(mc_fb.total_bytes());
    nn::Ctx c_fb = nn::Ctx::over(scratch_fb.at(0), scratch_fb.capacity_bytes(), gpu.stream.get());
    lin_fb.forward(c_fb, {d_x1.get(), 1, k_in}, {d_y1.get(), 1, k_hid});
    gpu.sync();
    SEPPIA_TEST_CHECK(perf::state().format_warnings().find("dense_dequant_fallback") != std::string::npos);
    SEPPIA_TEST_CHECK(rel_l2(d_y1.download(), cpu_gemm_ref(x1, wg_ref, 1, k_hid, k_in)) < 1e-2);

    gpu::Facts sm120_facts = gpu.facts;
    sm120_facts.has_block_scaled_mma = true;
    gpu::Paths non_mx_paths = gpu.paths;
    non_mx_paths.dense_mma = gpu::DenseMmaPath::bf16_dequant;
    DeviceArray<uint8_t> d_w8(std::vector<uint8_t>(std::size_t(k_hid) * k_in, uint8_t{1}));
    DeviceArray<float> d_s8(std::vector<float>(k_hid, 1.0f));
    DeviceArray<__nv_bfloat16> d_x16(rand_bf16(rng, std::size_t(16) * k_in, 0.25)), d_y16(std::size_t(16) * k_hid);
    for (weights::DenseFormat fmt : {weights::DenseFormat::int8, weights::DenseFormat::fp8}) {
        nn::Linear l8{{.data = d_w8.get(), .scales = d_s8.get(), .rows = k_hid, .cols = k_in, .format = fmt},
                      nullptr, &sm120_facts, &non_mx_paths, 4096, std::size_t{4} << 20};
        perf::state().reset_request();
        nn::Ctx mc8 = nn::Ctx::measure();
        l8.forward(mc8, {nullptr, 16, k_in}, {nullptr, 16, k_hid});
        cuda::Arena sc8(std::max<std::size_t>(mc8.total_bytes(), 256));
        nn::Ctx c8 = nn::Ctx::over(sc8.at(0), sc8.capacity_bytes(), gpu.stream.get());
        l8.forward(c8, {d_x16.get(), 16, k_in}, {d_y16.get(), 16, k_hid});
        gpu.sync();
        SEPPIA_TEST_CHECK(perf::state().format_warnings().find("dense_dequant_fallback") == std::string::npos);
    }
}

void test_lm_head_wide_no_dequant_fallback(Rng& rng, const GpuContext& gpu) {
    constexpr int k_vocab = 1024;
    constexpr int k_hidden = 2048;

    const auto w_bf = rand_bf16(rng, std::size_t(k_vocab) * k_hidden, 0.25);
    DeviceArray<__nv_bfloat16> d_w_bf(w_bf);
    DeviceArray<uint8_t> d_wi8(std::size_t(k_vocab) * k_hidden);
    DeviceArray<uint8_t> d_wfp8(std::size_t(k_vocab) * k_hidden);
    DeviceArray<float> d_sci8(k_vocab), d_scfp8(k_vocab);
    kernels::dense::quantize_int8_rows(d_w_bf.get(), k_vocab, k_hidden, d_wi8.get(), d_sci8.get(),
                                       gpu.stream.get());
    kernels::dense::quantize_fp8_rows(d_w_bf.get(), k_vocab, k_hidden, d_wfp8.get(), d_scfp8.get(),
                                      gpu.stream.get());
    gpu.sync();

    const std::array<weights::Dense, 2> cases{{
        weights::Dense{d_wi8.get(), d_sci8.get(), nullptr, nullptr, k_vocab, k_hidden, 0,
                       weights::DenseFormat::int8},
        weights::Dense{d_wfp8.get(), d_scfp8.get(), nullptr, nullptr, k_vocab, k_hidden, 0,
                       weights::DenseFormat::fp8},
    }};

    for (const weights::Dense& w_desc : cases) {
        const nn::LmHead head{w_desc, &gpu.facts, &gpu.paths, std::size_t{4} << 20};
        for (int m : {1, 8, 16, 20, 32, 48, 64}) {
            const auto x = rand_bf16(rng, std::size_t(m) * k_hidden, 0.35);
            DeviceArray<__nv_bfloat16> d_x(x);
            DeviceArray<float> d_logits(std::size_t(m) * k_vocab);

            perf::state().reset_request();
            nn::Ctx mc = nn::Ctx::measure();
            head.forward(mc, {nullptr, m, k_hidden}, {nullptr, m, k_vocab});
            SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());
            if (w_desc.format == weights::DenseFormat::fp8 &&
                m <= kernels::dense::k_fp8_a16_max_m) {
                SEPPIA_TEST_EQ(mc.total_bytes(),
                               kernels::dense::fp8_a16_scratch_bytes(k_vocab, k_hidden, m,
                                                                     gpu.facts));
            }
            SEPPIA_TEST_CHECK(mc.total_bytes() < std::size_t(k_vocab) * k_hidden * sizeof(__nv_bfloat16));

            cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            head.forward(c, {d_x.get(), m, k_hidden}, {d_logits.get(), m, k_vocab});
            gpu.sync();

            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("head_dequant_fallback") ==
                              std::string::npos);
            const auto got = d_logits.download();
            const auto ref = cpu_gemm_ref(x, w_bf, m, k_vocab, k_hidden);
            SEPPIA_TEST_CHECK(rel_l2(got, ref) < 3e-2);
        }
    }
}

void test_native_wide_linear(Rng& rng, const GpuContext& gpu) {
    struct Shape {
        int out;
        int in;
    };
    const std::array<Shape, 3> shapes{{{64, 2048}, {512, 2048}, {2560, 2048}}};

    gpu::Facts no_fp8_facts = gpu.facts;
    no_fp8_facts.has_fp8 = false;
    gpu::Paths no_fp8_paths = gpu.paths;
    no_fp8_paths.dense_mma = gpu::DenseMmaPath::bf16_dequant;

    for (const Shape sh : shapes) {
        const auto w_bf = rand_bf16(rng, std::size_t(sh.out) * sh.in, 0.25);
        const auto bias = rand_bf16(rng, static_cast<std::size_t>(sh.out), 0.15);
        DeviceArray<__nv_bfloat16> d_w_bf(w_bf), d_bias(bias);
        DeviceArray<uint8_t> d_wi8(std::size_t(sh.out) * sh.in);
        DeviceArray<uint8_t> d_wfp8(std::size_t(sh.out) * sh.in);
        DeviceArray<float> d_sci8(sh.out), d_scfp8(sh.out);
        kernels::dense::quantize_int8_rows(d_w_bf.get(), sh.out, sh.in, d_wi8.get(), d_sci8.get(),
                                           gpu.stream.get());
        kernels::dense::quantize_fp8_rows(d_w_bf.get(), sh.out, sh.in, d_wfp8.get(), d_scfp8.get(),
                                          gpu.stream.get());
        gpu.sync();

        struct Case {
            weights::Dense w;
            const gpu::Facts* facts;
            const gpu::Paths* paths;
            double tol;
        };
        const std::array<Case, 2> cases{{
            {weights::Dense{d_wi8.get(), d_sci8.get(), nullptr, nullptr, sh.out, sh.in, 0,
                            weights::DenseFormat::int8},
             &gpu.facts, &gpu.paths, 1.5e-2},
            {weights::Dense{d_wfp8.get(), d_scfp8.get(), nullptr, nullptr, sh.out, sh.in, 0,
                            weights::DenseFormat::fp8},
             &no_fp8_facts, &no_fp8_paths, 3.0e-2},
        }};

        for (const Case& cs : cases) {
            const nn::Linear lin{cs.w, nullptr, cs.facts, cs.paths, 4096, std::size_t{4} << 20};
            const nn::Linear lin_b{cs.w, d_bias.get(), cs.facts, cs.paths, 4096, std::size_t{4} << 20};
            for (int m : {9, 16, 20, 24, 32}) {
                const auto x = rand_bf16(rng, std::size_t(m) * sh.in, 0.35);
                const auto base = rand_bf16(rng, std::size_t(m) * sh.out, 0.25);
                DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * sh.out), d_acc(base);

                perf::state().reset_request();
                nn::Ctx mc = nn::Ctx::measure();
                lin.forward(mc, {nullptr, m, sh.in}, {nullptr, m, sh.out});
                const std::size_t expect_bytes =
                    (cs.w.format == weights::DenseFormat::fp8)
                        ? kernels::dense::fp8_a16_scratch_bytes(sh.out, sh.in, m, *cs.facts)
                        : 0;
                SEPPIA_TEST_EQ(mc.total_bytes(), expect_bytes);
                SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());

                cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
                nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
                lin.forward(c, {d_x.get(), m, sh.in}, {d_y.get(), m, sh.out});
                gpu.sync();
                SEPPIA_TEST_CHECK(perf::state().format_warnings().find("dense_dequant_fallback") ==
                                  std::string::npos);

                const auto ref = cpu_gemm_ref(x, w_bf, m, sh.out, sh.in);
                SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < cs.tol);

                nn::Ctx cb = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
                lin_b.forward(cb, {d_x.get(), m, sh.in}, {d_y.get(), m, sh.out});
                gpu.sync();
                auto ref_b = ref;
                for (int r = 0; r < m; ++r) {
                    for (int col = 0; col < sh.out; ++col) {
                        ref_b[std::size_t(r) * sh.out + col] +=
                            __bfloat162float(bias[static_cast<std::size_t>(col)]);
                    }
                }
                SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref_b) < cs.tol);

                nn::Ctx mca = nn::Ctx::measure();
                lin.add_to(mca, {nullptr, m, sh.in}, {nullptr, m, sh.out});
                cuda::Arena scratch_a(std::max<std::size_t>(mca.total_bytes(), 256));
                nn::Ctx ca = nn::Ctx::over(scratch_a.at(0), scratch_a.capacity_bytes(), gpu.stream.get());
                lin.add_to(ca, {d_x.get(), m, sh.in}, {d_acc.get(), m, sh.out});
                gpu.sync();
                auto ref_acc = ref;
                for (std::size_t i = 0; i < ref_acc.size(); ++i) {
                    ref_acc[i] += __bfloat162float(base[i]);
                }
                SEPPIA_TEST_CHECK(rel_l2(d_acc.download(), ref_acc) < cs.tol);
            }
        }
    }
}

void test_moe_nvfp4_fp16tc_outlier_and_batch_r32(Rng& rng, const GpuContext& gpu) {
    const kernels::moe::Shape shape{
        .hidden = 256,
        .inter = 128,
        .experts = 8,
        .top_k = 2,
    };
    const std::size_t w13_bytes = std::size_t(shape.experts) * (2 * shape.inter) * (shape.hidden / 2);
    const std::size_t w13_sc_bytes =
        std::size_t(shape.experts) * (2 * shape.inter) * (shape.hidden / 16);
    const std::size_t w2_bytes = std::size_t(shape.experts) * shape.hidden * (shape.inter / 2);
    const std::size_t w2_sc_bytes = std::size_t(shape.experts) * shape.hidden * (shape.inter / 16);

    std::vector<uint8_t> w13_q(w13_bytes, uint8_t{0x77});
    std::vector<uint8_t> w13_s(w13_sc_bytes, f32_to_fp8_e4m3(1.0f));
    std::vector<float> w13_f(shape.experts, 1.0f);
    std::vector<uint8_t> w2_q(w2_bytes, uint8_t{0x22});
    std::vector<uint8_t> w2_s(w2_sc_bytes, f32_to_fp8_e4m3(0.5f));
    std::vector<float> w2_f(shape.experts, 0.01f);

    std::vector<float> router_logits_host(std::size_t(32) * shape.experts, -10.0f);
    for (int t = 0; t < 32; ++t) {
        router_logits_host[std::size_t(t) * shape.experts + (t % shape.experts)] = 2.0f;
        router_logits_host[std::size_t(t) * shape.experts + ((t + 3) % shape.experts)] = 1.5f;
    }

    DeviceArray<uint8_t> d_w13(w13_q), d_w13s(w13_s), d_w2(w2_q), d_w2s(w2_s);
    DeviceArray<float> d_w13f(w13_f), d_w2f(w2_f), d_rlog(router_logits_host);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w13_scale = d_w13s.get();
    ex.w13_factor = d_w13f.get();
    ex.w2 = d_w2.get();
    ex.w2_scale = d_w2s.get();
    ex.w2_factor = d_w2f.get();
    ex.w13_format = weights::ExpertFormat::nvfp4;
    ex.w2_format = weights::ExpertFormat::nvfp4;
    ex.gate_up = weights::GateUpLayout::interleaved;

    const nn::MoE moe{ex, nullptr, nullptr, &gpu.facts, &gpu.paths, shape};
    const auto wb = moe.workspace_bytes(32, 32);
    SEPPIA_TEST_CHECK(wb.scratch_bytes >= kernels::moe::nvfp4_bf16tc_scratch_bytes(32, shape));
    DeviceArray<uint8_t> d_ws(wb.scratch_bytes);
    DeviceArray<uint32_t> d_cnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 1u));
    const kernels::moe::Workspace mws{d_ws.get(), wb.scratch_bytes, d_cnt.get(), wb.counter_bytes};

    for (int r : {1, 8, 16, 24, 32}) {
        std::vector<__nv_bfloat16> x(std::size_t(r) * shape.hidden);
        for (int i = 0; i < r * shape.hidden; ++i) {
            x[static_cast<std::size_t>(i)] =
                __float2bfloat16_rn(1.0f + 0.02f * static_cast<float>(rng.normal()));
        }
        DeviceArray<__nv_bfloat16> d_x(x), d_out(std::size_t(r) * shape.hidden);

        nn::Ctx mc = nn::Ctx::measure();
        moe.prefill(mc, {nullptr, r, shape.hidden}, d_rlog.get(), {nullptr, r, shape.hidden}, mws,
                    nullptr, RouterScore::softmax);
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        moe.prefill(c, {d_x.get(), r, shape.hidden}, d_rlog.get(), {d_out.get(), r, shape.hidden},
                    mws, nullptr, RouterScore::softmax);
        gpu.sync();

        const auto got = d_out.download();
        for (const __nv_bfloat16 v : got) {
            const float f = __bfloat162float(v);
            SEPPIA_TEST_CHECK(std::isfinite(f));
            SEPPIA_TEST_CHECK(f > 0.0f);
        }
    }
}

}

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("nn_primitives", [] {
        Rng rng{20261204};
        GpuContext gpu;
        test_rms_and_layer_norm(rng, gpu);
        test_add_inplace_and_activations(rng, gpu);
        test_linear(rng, gpu);
        test_dense_quant_and_scale_prefill_shapes(rng, gpu);
        test_bf16_gemm_odd_m_shapes(rng, gpu);
        test_large_int8_linear(rng, gpu);
        test_linear_and_mlp_mx_paths(rng, gpu);
        test_lm_head_wide_no_dequant_fallback(rng, gpu);
        test_native_wide_linear(rng, gpu);
        test_moe_nvfp4_fp16tc_outlier_and_batch_r32(rng, gpu);
        test_mlp(rng, gpu);
        test_nemochonk_squared_relu_tanh_and_nongated_moe(rng, gpu);
        test_embedding(rng, gpu);
        test_ctx_and_graph_cache(rng, gpu);
    });
}
