#pragma once

#include "engine/options.h"
#include "models/common/model.h"

#include <cstddef>
#include <optional>

namespace seppia {

void register_builtin_models();

models::RuntimeConfig make_runtime_config(const ResolvedOptions& resolved, const gpu::Facts& facts,
                                          bool allow_pruned_unembed, bool enable_spec);

std::size_t free_vram_bytes();

int fit_ctx_or_throw(const ResolvedOptions& resolved, std::size_t margin_bytes, const char* caller,
                     const ModelConfig& model = ModelConfig::inkling2_mini(),
                     std::optional<kv::Format> kv_override = std::nullopt);

}  // namespace seppia
