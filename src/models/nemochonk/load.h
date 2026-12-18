#pragma once

#include "core/checkpoint.h"
#include "models/nemochonk/internal.h"

#include <cstddef>
#include <memory>

namespace seppia::models::nemochonk {

inline std::size_t tensor_numel(const checkpoint::TensorInfo& ti) noexcept {
    if (ti.shape.empty()) return 0;
    std::size_t n = 1;
    for (int64_t d : ti.shape) n *= static_cast<std::size_t>(d);
    return n;
}

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

bool can_stack_same_storage(const weights::Dense& a, const weights::Dense& b) noexcept;

StackedProjGroup build_stacked_proj_group(
    cuda::Heap& heap, const std::vector<std::pair<weights::Dense, bool>>& items,
    const std::vector<std::vector<uint8_t>>& mxfp8_linear_scales, Stream stream);

}  // namespace seppia::models::nemochonk
