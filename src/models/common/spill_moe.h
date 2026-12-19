#pragma once

#include "kernels/common/expert_types.h"
#include "models/common/spill_moe_host.h"
#include "seppia/engine.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::cuda {
class VmmReservoir;
}

namespace seppia::models {

struct PrefillSpanPlan {
    int span_tokens = 0;
    int chunk_tokens = 0;
    int chunks_per_span = 0;
    std::size_t state_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<PrefillSpanPlan>);

struct ContiguousRun {
    std::size_t dst_offset = 0;
    std::size_t src_offset = 0;
    std::size_t count = 0;
};
static_assert(std::is_trivially_copyable_v<ContiguousRun>);

constexpr PrefillSpanPlan plan_prefill_span(int prompt_tokens, int chunk_tokens,
                                            std::size_t per_token_state_bytes,
                                            std::size_t available_span_bytes) noexcept {
    PrefillSpanPlan plan{};
    if (prompt_tokens <= 0 || chunk_tokens <= 0) return plan;
    const int base_chunk = std::min(prompt_tokens, chunk_tokens);
    plan.chunk_tokens = base_chunk;
    if (prompt_tokens <= base_chunk || per_token_state_bytes == 0 || available_span_bytes == 0) {
        plan.span_tokens = base_chunk;
        plan.chunks_per_span = 1;
        return plan;
    }
    const std::size_t fit_raw = available_span_bytes / per_token_state_bytes;
    const int fit_tokens =
        fit_raw >= static_cast<std::size_t>(prompt_tokens) ? prompt_tokens
                                                           : static_cast<int>(fit_raw);
    if (fit_tokens <= base_chunk) {
        plan.span_tokens = base_chunk;
        plan.chunks_per_span = 1;
        return plan;
    }
    const int passes = (prompt_tokens + fit_tokens - 1) / fit_tokens;
    const int balanced = (prompt_tokens + passes - 1) / passes;
    const int aligned_up = ((balanced + base_chunk - 1) / base_chunk) * base_chunk;
    const int chosen =
        (aligned_up <= fit_tokens) ? std::min(prompt_tokens, aligned_up) : balanced;
    plan.span_tokens = std::clamp(chosen, base_chunk, prompt_tokens);
    plan.chunks_per_span = (plan.span_tokens + base_chunk - 1) / base_chunk;
    plan.state_bytes = (plan.chunks_per_span >= 2)
                           ? (static_cast<std::size_t>(plan.span_tokens) * per_token_state_bytes)
                           : std::size_t{0};
    return plan;
}

template <class Fn>
void for_each_contiguous_run(std::span<const int32_t> ids, Fn&& fn) {
    std::size_t i = 0;
    while (i < ids.size()) {
        const int32_t start_id = ids[i];
        std::size_t run = 1;
        while (i + run < ids.size() &&
               static_cast<int64_t>(ids[i + run]) ==
                   static_cast<int64_t>(start_id) + static_cast<int64_t>(run)) {
            ++run;
        }
        fn(ContiguousRun{
            .dst_offset = i,
            .src_offset = static_cast<std::size_t>(start_id),
            .count = run,
        });
        i += run;
    }
}

struct SpillMoeLayerDesc {
    int layer = 0;
    int vram_slots = 0;
    float slot_weight = 1.0f;
    std::size_t w13_stride_bytes = 0;
    std::size_t w2_stride_bytes = 0;
    kernels::Expert host_experts{};
    kernels::MoeShape shape{};
    bool is_host_unpinned = false;
};

struct SpillMoeConfig {
    int device_id = 0;
    int max_decode_rows = 32;
    bool is_wddm = false;
    bool use_l2_prefetch = true;
    bool use_vmm = true;
    LruPolicyConfig policy{};
    std::vector<SpillMoeLayerDesc> layers;
    std::vector<std::shared_ptr<const void>> host_owners;
};

class SpillMoe {
  public:
    class PrefillGuard {
      public:
        PrefillGuard() noexcept = default;
        ~PrefillGuard() noexcept;
        PrefillGuard(PrefillGuard&& other) noexcept;
        PrefillGuard& operator=(PrefillGuard&& other) noexcept;
        PrefillGuard(const PrefillGuard&) = delete;
        PrefillGuard& operator=(const PrefillGuard&) = delete;

        bool is_staged() const noexcept { return is_staged_; }
        const PrefillSpanPlan& span_plan() const noexcept { return span_plan_; }
        kernels::PrefillMissStage stage_layer(int layer_index, Stream compute_stream);
        void prefetch_pass_start(Stream compute_stream);
        void record_pe128(int layer_index, int tokens, const int32_t* ids_dev,
                          Stream compute_stream);

      private:
        friend class SpillMoe;
        PrefillGuard(SpillMoe* owner, Stream stream, bool is_staged,
                     PrefillSpanPlan span_plan = {}) noexcept
            : owner_(owner), stream_(stream), is_staged_(is_staged), span_plan_(span_plan) {}

        SpillMoe* owner_ = nullptr;
        Stream stream_ = nullptr;
        bool is_staged_ = false;
        PrefillSpanPlan span_plan_{};
    };

    SpillMoe() noexcept;
    ~SpillMoe() noexcept;
    SpillMoe(const SpillMoe&) = delete;
    SpillMoe& operator=(const SpillMoe&) = delete;

    static std::unique_ptr<SpillMoe> create(const SpillMoeConfig& cfg, const gpu::Facts& facts,
                                            Stream setup_stream,
                                            cuda::VmmReservoir* reservoir = nullptr);

    kernels::Expert layer_gpu_view(int layer_index) const noexcept;
    void begin_window(Stream compute_stream);
    void record_layer_ring(int layer_index, int rows, const int32_t* ids_dev,
                           int32_t* remapped_ids_dev, const uint16_t* x_bf16_dev,
                           Stream moe_stream, bool enable_pdl);
    void record_layer_merge(int layer_index, int rows, const int32_t* ids_dev, const float* wts_dev,
                            float* out_f32_dev, bool is_per_slot_output,
                            const void* next_dense_weight, std::size_t next_dense_bytes,
                            Stream moe_stream, bool enable_pdl);
    void after_graph_launch(Stream compute_stream);
    void settle_accepted(int accepted_rows);
    PrefillGuard begin_prefill(int prompt_tokens, std::size_t need_scratch_bytes,
                               Stream compute_stream, int chunk_tokens = 0,
                               std::size_t per_token_state_bytes = 0);
    void abort() noexcept;
    void recover(Stream compute_stream);

    std::size_t set_kv_lend_bytes(std::size_t target_lent_bytes, Stream compute_stream);
    void set_reservoir(cuda::VmmReservoir* reservoir) noexcept;
    SpillStats stats() const noexcept;

    int layer_count() const noexcept;
    int live_slots(int layer_index) const noexcept;
    int max_slots(int layer_index) const noexcept;
    int crossover_tokens() const noexcept;
    std::size_t lent_bytes() const noexcept;
    bool is_fallback_vmm() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

static_assert(!std::is_polymorphic_v<SpillMoe>);

}  // namespace seppia::models
