#pragma once

#include "core/dma_batch.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/stream.h"
#include "kernels/moe/cache.h"
#include "models/common/expert_tier_policy.h"
#include "seppia/memory_plan.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models {

struct ExpertPlaneDesc {
    std::size_t stride_bytes = 0;
    const std::byte* host_src = nullptr;
    const os::MappedFile* nvme_file = nullptr;
    std::size_t nvme_offset_bytes = 0;
    const os::MappedFile* nvme_file_hi = nullptr;
    std::size_t nvme_offset_hi_bytes = 0;
};

struct ExpertFetchItem {
    int expert_id = 0;
    int phys_slot = 0;
};

struct ExpertLayerDesc {
    int layer = 0;
    int experts = 0;
    int fetch_scratch_slots = 0;
    int lru_slots = 0;
    int peer_device_id = -1;
    int peer_vram_slots = 0;
    int ram_slots = 0;
    int nvme_slots = 0;
    bool supports_p2p = false;
    std::array<ExpertPlaneDesc, kernels::moe::cache::k_max_planes> planes{};
    int plane_count = 0;
};

struct ExpertSwapJob {
    int layer = 0;
    int plane = 0;
    int promote_expert = 0;
    int demote_expert = 0;
    int dst_slot = 0;
};

struct LentVmmBatch {
    struct Entry {
        std::size_t layer_index = 0;
        int plane_index = 0;
        std::vector<cuda::VmmChunk> chunks;
    };
    std::vector<Entry> entries;
    std::size_t total_bytes = 0;
};

class ExpertTier {
  public:
    ExpertTier() = default;
    ~ExpertTier() noexcept;

    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;

    void init(int primary_device_id, std::span<const ExpertLayerDesc> layers,
              std::size_t ram_budget_bytes, uint64_t model_hash, Stream compute_stream,
              std::function<void()> on_clear_graphs = {});

    bool supports_in_graph_fill() const noexcept { return supports_in_graph_fill_; }
    int primary_device_id() const noexcept { return primary_device_id_; }
    std::size_t layer_count() const noexcept { return layers_.size(); }
    int live_slots(std::size_t layer_index) const noexcept;
    int max_lru_slots(std::size_t layer_index) const noexcept;
    int fetch_scratch_slots(std::size_t layer_index) const noexcept;
    const kernels::moe::cache::Table& table(std::size_t layer_index) const;
    kernels::moe::cache::Table& table(std::size_t layer_index);
    ExpertTierPolicy& policy() noexcept { return policy_; }
    const ExpertTierPolicy& policy() const noexcept { return policy_; }
    Stream copy_stream() const noexcept { return copy_stream_.get(); }

    void fetch_nvme_expert_to_slot(std::size_t layer_index, int plane_index, int expert_id,
                                   int phys_slot, Stream compute_stream);
    void fetch_nvme_experts_batch(std::size_t layer_index, std::span<const ExpertFetchItem> items,
                                  Stream compute_stream);
    void resolve_and_fetch_nvme(std::size_t layer_index, std::span<const int32_t> expert_ids,
                                std::span<int32_t> out_slots, Stream compute_stream);
    void seed_lru_experts(std::size_t layer_index, std::span<const int32_t> preferred_experts,
                          Stream compute_stream);
    void seed_ram_from_nvme(std::size_t layer_index, std::span<const int32_t> ram_experts);
    void* plane_gpu_base(std::size_t layer_index, int plane_index) const noexcept;
    void fetch_peer_expert_to_slot(std::size_t layer_index, int plane_index, int expert_id,
                                   int phys_slot, Stream compute_stream);

    bool begin_async_swap(const ExpertSwapJob& job, Stream compute_stream);
    SwapState step_async_swap(Stream compute_stream);
    void unwind_active_swap(Stream compute_stream) noexcept;

    LentVmmBatch release_vmm_chunks(std::size_t max_detach_bytes, Stream compute_stream);
    void reclaim_vmm_chunks(LentVmmBatch&& batch, Stream compute_stream);
    bool set_cache_slots(int target_live_slots, Stream compute_stream);

    void release() noexcept;

  private:
    struct PlaneRuntime {
        std::size_t stride_bytes = 0;
        cuda::Heap vmm_heap;
        cuda::DeviceBuffer fallback_buf;
        cuda::DeviceBuffer peer_buf;
        cuda::DeviceBuffer swap_stage_dev;
        cuda::PinnedHost ram_pinned;
        std::vector<std::byte> ram_pageable;
        const std::byte* external_host_src = nullptr;
        const os::MappedFile* nvme_file = nullptr;
        std::size_t nvme_offset_bytes = 0;
        const os::MappedFile* nvme_file_hi = nullptr;
        std::size_t nvme_offset_hi_bytes = 0;
        int peer_device_id = -1;
        bool supports_p2p = false;

        std::byte* gpu_dst_base() const noexcept {
            if (vmm_heap.base() != nullptr) return static_cast<std::byte*>(vmm_heap.base());
            return static_cast<std::byte*>(fallback_buf.data());
        }
    };

    struct LayerRuntime {
        int layer = 0;
        int experts = 0;
        int fetch_scratch_slots = 0;
        int max_lru_slots = 0;
        int live_lru_slots = 0;
        int ram_slots = 0;
        int nvme_slots = 0;
        int peer_device_id = -1;
        int peer_vram_slots = 0;
        cuda::DeviceBuffer table_buf;
        kernels::moe::cache::Table table{};
        std::array<PlaneRuntime, kernels::moe::cache::k_max_planes> planes{};
        int plane_count = 0;
        std::vector<int32_t> host_expert_to_slot;
        std::vector<int32_t> host_slot_to_expert;
        std::vector<uint64_t> host_slot_stamp;
        uint64_t host_lru_clock = 0;
        std::vector<int32_t> ram_expert_to_slot;
    };

    enum class PlaneSourceKind : uint8_t {
        none,
        external_host,
        nvme_file,
        ram_pinned,
        ram_pageable,
        peer_vram,
    };

    void ensure_nvme_staging(std::size_t min_bytes);
    const std::byte* stage_nvme_expert(const PlaneRuntime& pr, int expert_id);
    PlaneSourceKind select_promote_source(const LayerRuntime& lr, const PlaneRuntime& pr,
                                          int expert_id) const noexcept;
    void drain_streams_noexcept(Stream compute_stream) noexcept;
    void sync_layer_live_slots(LayerRuntime& lr, int next_live, Stream compute_stream);

    int primary_device_id_ = 0;
    bool supports_in_graph_fill_ = true;
    bool non_p2p_noted_ = false;
    std::function<void()> on_clear_graphs_;

    cuda::OwnedStream copy_stream_;
    cuda::Event compute_done_ev_;
    cuda::Event copy_done_ev_;
    cuda::DmaBatch dma_batch_;
    ExpertTierPolicy policy_;

    cuda::PinnedHost nvme_stage_pinned_;
    std::vector<std::byte> nvme_stage_fallback_;
    std::size_t nvme_stage_align_bytes_ = 4096;
    bool nvme_stage_in_flight_ = false;

    std::vector<LayerRuntime> layers_;
    std::optional<ExpertSwapJob> active_swap_;
};

}  // namespace seppia::models
