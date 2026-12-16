#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::rope {

struct Params {
    float theta = 10000.0f;
    int head_dim = 0;
    int rotary_dim = 0;
    float scale = 1.0f;
    float yarn_attn_scale = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int orig_max_pos = 0;
};

struct Args {
    __nv_bfloat16* q = nullptr;
    __nv_bfloat16* k = nullptr;
    int tokens = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int q_row_stride = 0;
    int k_row_stride = 0;
    std::int64_t pos_offset = 0;
    const std::int64_t* positions = nullptr;
    int pos_stride = 1;
    int rope_offset = 0;
    bool inverse = false;
    Params params{};
};

struct Args2d {
    __nv_bfloat16* q = nullptr;
    __nv_bfloat16* k = nullptr;
    const std::int32_t* hpos = nullptr;
    const std::int32_t* wpos = nullptr;
    int tokens = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int q_row_stride = 0;
    int k_row_stride = 0;
    float theta = 10000.0f;
};

static_assert(std::is_trivially_copyable_v<Params>);
static_assert(!std::is_polymorphic_v<Params>);
static_assert(std::is_trivially_copyable_v<Args>);
static_assert(!std::is_polymorphic_v<Args>);
static_assert(std::is_trivially_copyable_v<Args2d>);
static_assert(!std::is_polymorphic_v<Args2d>);

void apply_neox(const Args& args, cudaStream_t stream);
void apply_interleaved(const Args& args, cudaStream_t stream);
void apply_2d_neox(const Args2d& args, cudaStream_t stream);

}
