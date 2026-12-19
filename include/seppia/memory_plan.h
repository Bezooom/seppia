#pragma once

#include "seppia/gpu.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/tier.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace seppia::gpu {

inline constexpr std::size_t k_cublas_prewarm_bytes = std::size_t{180} << 20;
inline constexpr std::size_t k_dense_fp8_repack_reserve_bytes = std::size_t{564} << 20;

enum class ExpertBacking : uint8_t {
    none = 0,
    pinned_ram = 1,
    file_mmap = 2,
};

inline constexpr auto k_expert_backing_names =
    seppia_to_array<std::pair<std::string_view, ExpertBacking>>({
        {"none", ExpertBacking::none},
        {"pinned_ram", ExpertBacking::pinned_ram},
        {"file_mmap", ExpertBacking::file_mmap},
    });

constexpr std::string_view name_of(ExpertBacking backing) noexcept {
    return lookup_name(k_expert_backing_names, backing);
}

struct DeviceSnapshot {
    int device_id = 0;
    Facts facts{};
    std::size_t cuda_free_bytes = 0;
    std::size_t nvml_free_bytes = 0;
    bool has_nvml_free = false;
    std::size_t total_vram_bytes = 0;
    bool is_wddm = false;
    bool is_unified_memory = false;
    bool supports_p2p_to_primary = false;
    bool is_blas_prewarmed = false;
};

struct HostSnapshot {
    HostMemInfo mem{};
    std::size_t pinned_bytes = 0;
    std::size_t pin_limit_bytes = 0;
    std::size_t pin_headroom_bytes = 0;
    std::size_t page_bytes = 4096;
    bool has_pin_limit_override = false;
    bool is_windows = false;
    bool supports_avx2 = false;
    int usable_physical_cores = 1;
};

struct KvFormatFootprint {
    int page_tokens = 0;
    std::size_t bytes_per_page = 0;
    std::size_t fixed_bytes = 0;
};

struct LayerExpertFootprint {
    int layer = 0;
    int experts = 0;
    int top_k = 0;
    std::size_t expert_slab_bytes = 0;
    uint16_t size_class_id = 0;
    float slot_weight = 1.0f;
    bool is_resident_preferred = false;
};

struct ModelFootprint {
    std::size_t static_dense_bytes = 0;
    std::size_t embed_bytes = 0;
    std::size_t lm_head_bytes = 0;
    std::size_t lm_head_q6_bytes = 0;
    std::size_t pruned_unembed_bytes = 0;
    std::size_t vision_bytes = 0;
    std::size_t vision_dynamic_peak_bytes = 0;
    std::size_t drafter_bytes = 0;
    std::size_t lora_bytes = 0;
    std::size_t aux_pinned_ram_bytes = 0;
    std::size_t aux_mmap_bytes = 0;
    std::vector<LayerExpertFootprint> moe_layers;
    std::array<KvFormatFootprint, kv::k_format_count> kv_by_format{};
    kv::Format default_kv_format = kv::Format::fp8;
    bool prefer_default_kv_format = false;
    std::array<kv::Format, kv::k_format_count> kv_fallback{};
    bool has_slot_checkpoints = false;
    std::size_t bytes_per_slot_state = 0;
    std::size_t bytes_per_checkpoint = 0;
    std::size_t prefill_peak_bytes = 0;
    std::size_t decode_scratch_bytes = 0;
    std::size_t graph_overhead_bytes = 0;
    std::size_t vmm_plane_overhead_per_layer_bytes = 0;
    bool has_lowbit_gguf_dense = false;
    bool has_gguf_quant_dense = false;
    std::size_t dense_fp8_repack_delta_bytes = 0;
    bool supports_nvme_experts = false;
    bool supports_mmap_experts = false;
    bool supports_cpu_miss_compute = false;
};

struct PlanRequest {
    CtxLimit ctx{};
    int max_batch_slots = 1;
    int max_decode_m = 1;
    kv::Format kv_format = kv::Format::fp8;
    bool is_kv_format_explicit = false;
    bool kv_grow = true;
    std::optional<int> kv_pool_tokens;
    int kv_pool_floor_tokens = 0;
    tier::HostMode kv_host_mode = tier::HostMode::auto_size;
    std::size_t kv_host_budget_bytes = 0;
    std::optional<std::size_t> vram_budget_bytes;
    std::optional<std::size_t> vram_reserve_bytes;
    std::optional<std::size_t> moe_host_bytes;
    std::optional<bool> is_embed_host;
    VisionMode vision_mode = VisionMode::off;
    bool has_drafter = false;
    DenseRepackMode dense_repack = DenseRepackMode::auto_pick;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    std::optional<std::size_t> ple_cache_bytes;
    std::vector<int> peer_gpu_ids;
    std::vector<std::pair<int, std::size_t>> reclaim_bytes;
    SpillMode spill_mode = SpillMode::auto_pick;
    bool has_dynamic_moe_lora = false;
    bool lm_head_q6 = false;
};

struct LayerExpertPlan {
    int layer = 0;
    int fetch_scratch_slots = 0;
    int primary_vram_slots = 0;
    int peer_device_id = -1;
    int peer_vram_slots = 0;
    int ram_slots = 0;
    int nvme_slots = 0;
};

struct CardAllocation {
    int device_id = 0;
    std::size_t vram_floor_bytes = 0;
    std::size_t static_weights_bytes = 0;
    std::size_t expert_vram_bytes = 0;
    std::size_t kv_reserved_bytes = 0;
    std::size_t kv_initial_mapped_bytes = 0;
    std::size_t scratch_and_graph_bytes = 0;
    std::size_t estimated_free_vram_bytes = 0;
    int expert_slots_total = 0;
};

struct MemoryPlan {
    bool is_feasible = false;
    std::string reject_reason;
    kv::Format resolved_kv_format = kv::Format::fp8;
    bool is_embed_host = false;
    bool dense_fp8_repack = false;
    std::size_t dense_fp8_repack_bytes = 0;
    VisionMode vision_mode = VisionMode::off;
    int fitted_ctx_tokens = 0;
    std::vector<CardAllocation> cards;
    std::vector<LayerExpertPlan> expert_layers;
    std::size_t expert_ram_bytes = 0;
    std::size_t expert_mmap_bytes = 0;
    std::size_t expert_disjoint_host_bytes = 0;
    ExpertBacking expert_backing = ExpertBacking::none;
    bool lm_head_q6 = false;
    PleIoPreference resolved_ple_io = PleIoPreference::auto_pick;
    std::size_t ple_host_ram_bytes = 0;
    int kv_reserved_pages = 0;
    int kv_initial_mapped_pages = 0;
    int kv_floor_pages = 0;
    std::size_t kv_elastic_reclaimable_bytes = 0;
    int checkpoint_slots = 0;
    int recommended_max_slots = 1;
    std::size_t host_kv_budget_bytes = 0;
    SpillMode resolved_spill_mode = SpillMode::gpu;
    bool has_spilled_experts = false;
    std::string spill_mode_fallback_reason;
    std::array<int, kv::k_format_count> max_startable_ctx_by_fmt{};
};

DeviceSnapshot snapshot_device(int device_id, int primary_device_id = 0,
                               bool is_blas_prewarmed = false);

int largest_context(std::size_t avail_bytes, const KvFormatFootprint& kvf,
                    int cap_tokens = 512000) noexcept;

MemoryPlan plan_memory(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
                       const ModelFootprint& footprint, const PlanRequest& req);

std::string format_plan(const MemoryPlan& plan, bool as_json = false);

}  // namespace seppia::gpu
