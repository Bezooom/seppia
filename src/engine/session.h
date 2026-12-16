#pragma once

#include "engine/options.h"
#include "models/common/model.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "seppia/tier.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia {

void register_builtin_models();

models::RuntimeConfig make_runtime_config(const ResolvedOptions& resolved, const gpu::Facts& facts,
                                          const gpu::MemoryPlan& memory_plan,
                                          bool allow_pruned_unembed, bool enable_spec);

gpu::MemoryPlan plan_engine_memory(const Options& options, bool enable_spec,
                                   ResolvedOptions* resolved_out = nullptr,
                                   gpu::Facts* facts_out = nullptr,
                                   models::DetectedModel* detected_out = nullptr);

class Session {
  public:
    struct PrefillOutcome {
        const float* last_logits_dev = nullptr;
        int reused_tokens = 0;
        int cache_created_tokens = 0;
        ReuseMode reuse = ReuseMode::none;
        bool cancelled = false;
    };

    Session(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
            int min_park_tokens) noexcept;
    ~Session() noexcept = default;

    PrefillOutcome prepare_and_prefill(const Prompt& prompt, CancelToken cancel);
    void note_decoded(std::span<const int32_t> materialized_tokens, bool drafter_synced);
    void forget_state() noexcept;
    void clear_caches(tier::TierMask mask = tier::TierMask::all) noexcept;
    bool park_checkpoint(bool warmed_prefix = false, uint64_t protected_id = 0);

    int used_ctx_tokens() const noexcept { return static_cast<int>(tokens_in_state_.size()); }

  private:
    void reset_all();

    models::ModelRuntime& runtime_;
    draft::Drafter* drafter_ = nullptr;
    tier::Store* store_ = nullptr;
    int min_park_tokens_ = 256;

    std::vector<int32_t> tokens_in_state_;
    std::vector<int32_t> checkpoint_ids_;
    uint64_t active_tenant_ns_ = 0;
    uint64_t checkpoint_tenant_ns_ = 0;
    bool has_checkpoint_ = false;
    bool checkpoint_parked_ = false;
    bool drafter_in_step_ = true;
};

}
