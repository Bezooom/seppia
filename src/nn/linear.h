#pragma once

#include "kernels/blas/blas.h"
#include "nn/ctx.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <type_traits>

namespace seppia::nn {

enum class QuantActKind : uint8_t { none = 0, mxfp8, fp8, int8, q8_small, q8_tc };

struct QuantAct {
    QuantActKind kind = QuantActKind::none;
    const void* data = nullptr;
    const void* scales = nullptr;
    std::size_t ws_bytes = 0;
    int rows = 0;
    int cols = 0;
    bool has_sum = false;
    bool source_valid = true;

    constexpr bool valid() const noexcept { return kind != QuantActKind::none; }
};
static_assert(std::is_trivially_copyable_v<QuantAct>);
static_assert(!std::is_polymorphic_v<QuantAct>);

QuantActKind preferred_quant_act_kind(const weights::Dense& w, int rows, const gpu::Facts& facts,
                                      const gpu::Paths& paths) noexcept;

QuantAct prepare_quant_act(Ctx& c, Tensor<const __nv_bfloat16> x,
                           std::span<const weights::Dense* const> ws, const gpu::Facts& facts,
                           const gpu::Paths& paths);

inline QuantAct prepare_quant_act(Ctx& c, Tensor<const __nv_bfloat16> x,
                                  std::initializer_list<const weights::Dense*> ws,
                                  const gpu::Facts& facts, const gpu::Paths& paths) {
    return prepare_quant_act(c, x, std::span<const weights::Dense* const>(ws.begin(), ws.size()),
                             facts, paths);
}

struct Linear {
    weights::Dense w{};
    const __nv_bfloat16* bias = nullptr;
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    int chunk_rows = 4096;
    std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

    constexpr int out_features() const noexcept { return w.rows; }
    constexpr int in_features() const noexcept { return w.cols; }
    constexpr bool has_bias() const noexcept { return bias != nullptr; }

    Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x,
                                     const QuantAct* prefill_act = nullptr) const {
        auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
        forward(c, x, y, prefill_act);
        return y;
    }
    void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
                 const QuantAct* prefill_act = nullptr) const;

    Tensor<__nv_bfloat16> operator()(Ctx& c, const RmsNorm<__nv_bfloat16>& norm,
                                     Tensor<const __nv_bfloat16> x) const {
        auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
        forward(c, norm, x, y);
        return y;
    }
    void forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                 Tensor<__nv_bfloat16> y) const;

    Tensor<__nv_bfloat16> operator()(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                                     Tensor<const __nv_bfloat16> x) const {
        auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
        forward(c, norm, x, y);
        return y;
    }
    void forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<const __nv_bfloat16> x,
                 Tensor<__nv_bfloat16> y) const;

    void add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h,
                const QuantAct* prefill_act = nullptr) const;
    void add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                Tensor<__nv_bfloat16> h) const;
    void add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<const __nv_bfloat16> x,
                Tensor<__nv_bfloat16> h) const;
};

static_assert(std::is_trivially_copyable_v<Linear>);
static_assert(!std::is_polymorphic_v<Linear>);

}  // namespace seppia::nn
