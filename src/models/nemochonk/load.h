#pragma once

#include "models/nemochonk/internal.h"

#include <memory>

namespace seppia::models::nemochonk {

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream);

bool can_stack_same_storage(const weights::Dense& a, const weights::Dense& b) noexcept;

StackedProjGroup build_stacked_proj_group(
    cuda::Heap& heap, std::size_t& offset,
    const std::vector<std::pair<weights::Dense, bool>>& items,
    const std::vector<std::vector<uint8_t>>& mxfp8_linear_scales, Stream stream);

}  // namespace seppia::models::nemochonk
