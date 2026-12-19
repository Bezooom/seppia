#pragma once

#include "kernels/common/expert_types.h"
#include "models/common/spill_moe_host.h"
#include "seppia/engine.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace seppia::cuda {
class VmmReservoir;
}

namespace seppia::models {

struct SpillMoeLayerDesc {
    int layer = 0;
    int vram_slots = 0;
    float slot_weight = 1.0f;
    std::size_t w13_stride_bytes = 0;
    std::size_t w2_stride_bytes = 0;
    kernels::Expert host_experts{};
    kernels::MoeShape shape{};
};

struct SpillMoeConfig {
    int device_id = 0;
    int max_decode_rows = 32;
    bool is_wddm = false;
    bool use_l2_prefetch = true;
    bool use_side_stream = false;
    bool use_vmm = true;
    LruPolicyConfig policy{};
    std::vector<SpillMoeLayerDesc> layers;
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
        kernels::PrefillMissStage stage_layer(int layer_index, bool hold_stage,
                                              Stream compute_stream);
        void record_pe128(int layer_index, int tokens, const int32_t* ids_dev,
                          Stream compute_stream);

      private:
        friend class SpillMoe;
        PrefillGuard(SpillMoe* owner, Stream stream, bool is_staged) noexcept
            : owner_(owner), stream_(stream), is_staged_(is_staged) {}

        SpillMoe* owner_ = nullptr;
        Stream stream_ = nullptr;
        bool is_staged_ = false;
    };

    class SideStreamGuard {
      public:
        SideStreamGuard(SpillMoe& owner, Stream main_stream);
        ~SideStreamGuard() noexcept;
        SideStreamGuard(const SideStreamGuard&) = delete;
        SideStreamGuard& operator=(const SideStreamGuard&) = delete;

        Stream stream() const noexcept { return active_stream_; }

      private:
        SpillMoe* owner_ = nullptr;
        Stream main_stream_ = nullptr;
        Stream active_stream_ = nullptr;
        bool is_active_ = false;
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
                               Stream compute_stream);
    void abort() noexcept;
    void recover(Stream compute_stream);

    std::size_t set_kv_lend_bytes(std::size_t target_lent_bytes, Stream compute_stream);
    void set_reservoir(cuda::VmmReservoir* reservoir) noexcept;
    SpillStats stats(bool reset_request_counters = false) noexcept;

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
