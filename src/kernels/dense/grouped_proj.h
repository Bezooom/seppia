#pragma once

#include "seppia/types.h"
#include "seppia/weights.h"

#include <type_traits>

namespace seppia::kernels::dense {

struct GroupedProjArgs {
    const void* x_bf16 = nullptr;
    void* out_bf16 = nullptr;
    const void* weight = nullptr;
    const void* scales = nullptr;
    int tokens = 0;
    int groups = 0;
    int group_out = 0;
    int group_in = 0;
    weights::DenseFormat format = weights::DenseFormat::bf16;
    float global_scale = 1.0f;
};

static_assert(std::is_trivially_copyable_v<GroupedProjArgs>);
static_assert(!std::is_polymorphic_v<GroupedProjArgs>);

void grouped_proj(const GroupedProjArgs& args, Stream stream);

}  // namespace seppia::kernels::dense
