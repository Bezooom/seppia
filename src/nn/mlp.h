#pragma once

#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cstdint>
#include <type_traits>

namespace seppia::nn {

enum class Activation : std::uint8_t { swiglu, gelu_tanh, gelu_exact, silu, squared_relu_tanh };

struct Mlp {
    Linear fc1{};
    Linear up{};
    Linear fc2{};
    Activation act = Activation::swiglu;
    int chunk_rows = 4096;
    float act_clamp = 0.0f;

    constexpr bool is_split_gate() const noexcept { return up.out_features() > 0; }
    constexpr int in_features() const noexcept { return fc1.in_features(); }
    constexpr int hidden_features() const noexcept { return fc2.in_features(); }
    constexpr int out_features() const noexcept { return fc2.out_features(); }

    Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x) const {
        auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
        forward(c, x, y);
        return y;
    }
    void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const;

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

    void add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const;
    void add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h) const;
    void add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<__nv_bfloat16> h) const;
};

static_assert(std::is_trivially_copyable_v<Mlp>);
static_assert(!std::is_polymorphic_v<Mlp>);

}
