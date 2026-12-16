#pragma once

#include "seppia/types.h"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::norm::mhc {

struct Params {
    int hidden = 5120;
    int hc_count = 4;
    int sinkhorn_iters = 20;
    float rms_eps = 1e-20f;
    float sinkhorn_eps = 1e-6f;
};

static_assert(std::is_trivially_copyable_v<Params>);
static_assert(!std::is_polymorphic_v<Params>);

void compute_mixes(const void* x_bf16, int tokens, const void* hc_fn_bf16,
                   const float* hc_alpha_f32, const float* hc_bias_f32, float* pre_out_f32,
                   float* post_out_f32, float* comb_out_f32, const Params& params, Stream stream);

void pre_collapse(const void* x_bf16, const float* pre_mix_f32, int tokens, int hidden,
                  int hc_count, void* out_bf16, Stream stream);

void post_expand(const void* sub_bf16, const void* res_bf16, const float* post_mix_f32,
                 const float* comb_f32, int tokens, int hidden, int hc_count, void* out_bf16,
                 Stream stream);

void mean_streams(const void* x_bf16, int tokens, int hidden, int hc_count, void* out_bf16,
                  Stream stream);

}  // namespace seppia::kernels::norm::mhc
