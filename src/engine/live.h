#pragma once

#include "engine/options.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "seppia/memory_plan.h"

namespace seppia {

void register_builtin_models();

models::RuntimeConfig make_runtime_config(const ResolvedOptions& resolved, const gpu::Facts& facts,
                                          const gpu::MemoryPlan& memory_plan,
                                          bool allow_pruned_unembed, bool enable_spec);

gpu::MemoryPlan plan_engine_memory(const Options& options, bool enable_spec,
                                   ResolvedOptions* resolved_out = nullptr,
                                   gpu::Facts* facts_out = nullptr,
                                   models::DetectedModel* detected_out = nullptr);

}  // namespace seppia
