#pragma once

#include "engine/kv_pool.h"
#include "models/common/batch.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::models {
class ModelRuntime;
}

namespace seppia::plan {

struct PoolPlanInput {
    models::BatchSpec spec{};
    draft::SlotCaps draft_caps{};
    int requested_max_batch_slots = 0;
    int target_ctx_tokens = 0;
    std::size_t free_vram_bytes = 0;
    std::size_t vram_reserve_bytes = std::size_t{320} << 20;
    std::size_t host_ram_available_bytes = 0;
    std::size_t host_ram_headroom_bytes = std::size_t{512} << 20;
    bool kv_grow = true;
    bool use_multi_slot_spec = true;
    int kv_initial_mapped_pages = 0;
    int requested_checkpoint_slots = 0;
};

struct PoolPlanResult {
    models::PoolConfig pool{};
    int fitted_neural_slots = 0;
    int fitted_suffix_slots = 0;
    bool spec_verify_vram_clamped = false;
    bool suffix_slots_ram_clamped = false;
};
static_assert(std::is_trivially_copyable_v<PoolPlanInput>);
static_assert(std::is_trivially_copyable_v<PoolPlanResult>);

struct RuntimePoolOptions {
    int requested_max_batch_slots = 0;
    int plan_recommended_max_slots = 0;
    int target_ctx_tokens = 0;
    std::size_t free_vram_bytes = 0;
    std::size_t vram_floor_bytes = 0;
    std::size_t host_ram_available_bytes = 0;
    bool kv_grow = true;
    bool use_multi_slot_spec = true;
    int kv_initial_mapped_pages = 0;
};
static_assert(std::is_trivially_copyable_v<RuntimePoolOptions>);

PoolPlanResult pool(const PoolPlanInput& in) noexcept;

PoolPlanResult init_runtime_pool(models::ModelRuntime& runtime, draft::Drafter* drafter,
                                 const RuntimePoolOptions& opts);

void validate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
              int max_ctx_tokens, int prefill_chunk_tokens, bool has_vision,
              const image::GridSpec& vision_grid, bool supports_logprobs,
              bool allow_sliced_vision = false);

bool can_admit(const KvPoolStats& stats, int page_tokens, int unmatched_tokens,
               int headroom_tokens = 256, double max_active_kv_ratio = 0.92) noexcept;

int32_t slot(int max_slots, std::span<const bool> slot_occupied) noexcept;

struct ChunkInput {
    int start_pos = 0;
    int prompt_tokens = 0;
    int prefill_chunk_tokens = 2048;
    int active_decode_slots = 0;
    int itl_target_ms = 0;
    double measured_prefill_tok_s = 0.0;
    image::GridSpec vision_grid{};
    std::span<const PromptImage> images{};
    bool allow_sliced_vision = false;
};

int chunk_tokens(const ChunkInput& in) noexcept;

bool should_yield(int active_remaining_tokens, int waiting_min_tokens, int yields_so_far,
                  int max_yields = 2) noexcept;

int32_t victim(std::span<const KvSlotSnapshot> active_slots) noexcept;

std::vector<int32_t> resume_penalties(std::span<const int32_t> prompt_ids,
                                      std::span<const int32_t> committed_gen,
                                      int repeat_last_n);

}  // namespace seppia::plan
