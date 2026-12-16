#include "models/common/expert_tier.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models {
namespace {

constexpr std::size_t k_nvme_align_fallback_bytes = 4096;
constexpr std::size_t k_nvme_coalesce_gap_bytes = std::size_t{64} << 10;
constexpr std::size_t k_nvme_coalesce_max_bytes = std::size_t{4} << 20;

struct NvmeSeg {
    const os::MappedFile* file = nullptr;
    std::size_t file_off = 0;
    std::size_t len = 0;
    std::byte* dst_ptr = nullptr;
    std::size_t slab_off = 0;
};

struct CoalescedRead {
    const os::MappedFile* file = nullptr;
    std::size_t aligned_off = 0;
    std::size_t aligned_len = 0;
    std::size_t slab_base = 0;
};

void coalesce_and_read_segments(std::vector<NvmeSeg>& segs, std::size_t& out_align,
                                std::size_t& out_total_slab,
                                const std::function<std::byte*(std::size_t, std::size_t)>& alloc_slab) {
    if (segs.empty()) {
        out_total_slab = 0;
        return;
    }
    std::sort(segs.begin(), segs.end(), [](const NvmeSeg& a, const NvmeSeg& b) noexcept {
        if (a.file != b.file) return a.file < b.file;
        return a.file_off < b.file_off;
    });

    std::size_t max_align = k_nvme_align_fallback_bytes;
    for (const NvmeSeg& s : segs) {
        max_align = std::max(max_align, s.file->direct_align_bytes());
    }
    out_align = max_align;

    std::vector<CoalescedRead> runs;
    runs.reserve(segs.size());
    std::size_t slab_cursor = 0;

    std::size_t i = 0;
    while (i < segs.size()) {
        const os::MappedFile* f = segs[i].file;
        const std::size_t f_align = std::max(f->direct_align_bytes(), k_nvme_align_fallback_bytes);
        const std::size_t run_off = (segs[i].file_off / f_align) * f_align;
        std::size_t run_end = math::align_up(segs[i].file_off + segs[i].len, f_align);
        std::size_t j = i + 1;
        while (j < segs.size() && segs[j].file == f) {
            const std::size_t next_off = (segs[j].file_off / f_align) * f_align;
            const std::size_t next_end = math::align_up(segs[j].file_off + segs[j].len, f_align);
            const std::size_t merged_end = std::max(run_end, next_end);
            if (next_off <= run_end + k_nvme_coalesce_gap_bytes &&
                merged_end - run_off <= k_nvme_coalesce_max_bytes) {
                run_end = merged_end;
                ++j;
            } else {
                break;
            }
        }
        const std::size_t aligned_len = run_end - run_off;
        slab_cursor = math::align_up(slab_cursor, max_align);
        runs.push_back(CoalescedRead{f, run_off, aligned_len, slab_cursor});
        for (std::size_t k = i; k < j; ++k) {
            segs[k].slab_off = slab_cursor + (segs[k].file_off - run_off);
        }
        slab_cursor += aligned_len;
        i = j;
    }

    out_total_slab = slab_cursor;
    std::byte* slab_base = alloc_slab(slab_cursor, max_align);

    std::size_t r = 0;
    while (r < runs.size()) {
        const os::MappedFile* f = runs[r].file;
        std::vector<os::DirectReadOp> ops;
        while (r < runs.size() && runs[r].file == f) {
            ops.push_back(os::DirectReadOp{runs[r].aligned_off, slab_base + runs[r].slab_base,
                                           runs[r].aligned_len});
            ++r;
        }
        f->read_direct_batch(ops);
    }
}

}  // namespace

ExpertTier::~ExpertTier() noexcept { release(); }

void ExpertTier::init(int primary_device_id, std::span<const ExpertLayerDesc> layers,
                      std::size_t ram_budget_bytes, uint64_t model_hash, Stream compute_stream,
                      std::function<void()> on_clear_graphs) {
    release();
    primary_device_id_ = primary_device_id;
    on_clear_graphs_ = std::move(on_clear_graphs);
    supports_in_graph_fill_ = true;
    non_p2p_noted_ = false;
    nvme_stage_in_flight_ = false;

    cuda::DeviceGuard primary_guard(primary_device_id_);
    copy_stream_ = cuda::OwnedStream::create();
    compute_done_ev_ = cuda::Event::create();
    copy_done_ev_ = cuda::Event::create();

    std::vector<int> experts_per_layer;
    experts_per_layer.reserve(layers.size());
    for (const ExpertLayerDesc& desc : layers) {
        SEPPIA_CHECK(desc.experts > 0, "ExpertTier::init: experts must be positive");
        SEPPIA_CHECK(desc.plane_count >= 0 && desc.plane_count <= kernels::moe::cache::k_max_planes,
                     "ExpertTier::init: plane_count out of range");
        experts_per_layer.push_back(desc.experts);
    }
    policy_.reset(experts_per_layer, model_hash);

    layers_.resize(layers.size());
    std::size_t ram_used_bytes = 0;
    bool pin_failed = false;

    for (std::size_t i = 0; i < layers.size(); ++i) {
        const ExpertLayerDesc& desc = layers[i];
        LayerRuntime& lr = layers_[i];
        lr.layer = desc.layer;
        lr.experts = desc.experts;
        lr.fetch_scratch_slots = desc.fetch_scratch_slots;
        lr.max_lru_slots = desc.lru_slots;
        lr.live_lru_slots = desc.lru_slots;
        lr.ram_slots = desc.ram_slots;
        lr.nvme_slots = desc.nvme_slots;
        lr.peer_device_id = desc.peer_device_id;
        lr.peer_vram_slots = desc.peer_vram_slots;
        lr.plane_count = desc.plane_count;

        const bool has_nvme = desc.nvme_slots > 0;
        const bool has_non_p2p_peer = desc.peer_vram_slots > 0 && !desc.supports_p2p;
        if (has_nvme || has_non_p2p_peer) supports_in_graph_fill_ = false;
        if (has_non_p2p_peer && !non_p2p_noted_) {
            non_p2p_noted_ = true;
            perf::state().note_engine(
                "peer_non_p2p_bounce",
                "peer GPU lacks P2P to primary; expert transfers bounce through host staging");
        }

        const int total_primary_slots = lr.fetch_scratch_slots + lr.max_lru_slots;
        lr.host_expert_to_slot.assign(static_cast<std::size_t>(lr.experts), -1);
        lr.host_slot_to_expert.assign(static_cast<std::size_t>(std::max(0, total_primary_slots)), -1);
        lr.host_slot_stamp.assign(static_cast<std::size_t>(std::max(0, total_primary_slots)), 0);
        lr.host_lru_clock = 0;
        lr.ram_expert_to_slot.assign(static_cast<std::size_t>(lr.experts), -1);
        const bool has_cache_table = total_primary_slots > 0 && total_primary_slots < lr.experts;
        if (has_cache_table) {
            const std::size_t tbl_bytes =
                kernels::moe::cache::bytes(lr.experts, lr.max_lru_slots, lr.fetch_scratch_slots);
            lr.table_buf = cuda::DeviceBuffer(tbl_bytes);
            lr.table = kernels::moe::cache::bind(lr.table_buf.data(), lr.experts, lr.max_lru_slots,
                                                 lr.fetch_scratch_slots);
        }

        for (int p = 0; p < desc.plane_count; ++p) {
            const ExpertPlaneDesc& pd = desc.planes[static_cast<std::size_t>(p)];
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            pr.stride_bytes = pd.stride_bytes;
            pr.external_host_src = pd.host_src;
            pr.nvme_file = pd.nvme_file;
            pr.nvme_offset_bytes = pd.nvme_offset_bytes;
            pr.nvme_file_hi = pd.nvme_file_hi;
            pr.nvme_offset_hi_bytes = pd.nvme_offset_hi_bytes;
            pr.peer_device_id = desc.peer_device_id;
            pr.supports_p2p = desc.supports_p2p;

            if (desc.peer_vram_slots > 0 && desc.peer_device_id >= 0 && pd.stride_bytes > 0) {
                cuda::DeviceGuard peer_guard(desc.peer_device_id);
                const std::size_t peer_bytes =
                    static_cast<std::size_t>(desc.peer_vram_slots) * pd.stride_bytes;
                pr.peer_buf = cuda::DeviceBuffer(peer_bytes);
                if (pd.host_src != nullptr) {
                    pr.peer_buf.copy_from_host_async(pd.host_src, peer_bytes, copy_stream_.get());
                }
            }

            if (desc.ram_slots > 0 && pd.stride_bytes > 0 && pd.host_src == nullptr) {
                const std::size_t need =
                    static_cast<std::size_t>(desc.ram_slots) * pd.stride_bytes;
                if (!pin_failed && ram_used_bytes <= ram_budget_bytes &&
                    need <= ram_budget_bytes - ram_used_bytes) {
                    if (auto pinned = cuda::try_pin(need)) {
                        pr.ram_pinned = std::move(*pinned);
                        ram_used_bytes += need;
                    } else {
                        pin_failed = true;
                        supports_in_graph_fill_ = false;
                        if (desc.nvme_slots == 0) {
                            pr.ram_pageable.resize(need);
                            perf::state().note_engine(
                                "expert_tier_ram_pageable",
                                "Tier-2 expert RAM fell back to pageable buffer");
                        } else {
                            lr.ram_slots = 0;
                            perf::state().note_engine(
                                "expert_tier_ram_clamped",
                                "Tier-2 expert pin exhausted; cold experts stay on NVMe");
                        }
                    }
                } else if (desc.nvme_slots == 0) {
                    pr.ram_pageable.resize(need);
                    supports_in_graph_fill_ = false;
                } else {
                    lr.ram_slots = 0;
                }
            }

            if (total_primary_slots > 0 && pd.stride_bytes > 0) {
                const std::size_t pool_bytes =
                    static_cast<std::size_t>(total_primary_slots) * pd.stride_bytes;
                if (cuda::vmm_supported(primary_device_id_)) {
                    pr.vmm_heap.reserve(pool_bytes);
                    const std::size_t gran = pr.vmm_heap.granularity_bytes();
                    pr.vmm_heap.grow(pool_bytes, gran);
                } else {
                    pr.fallback_buf = cuda::DeviceBuffer(pool_bytes);
                }
                pr.swap_stage_dev = cuda::DeviceBuffer(pd.stride_bytes);
            }

            if (has_cache_table && pd.stride_bytes > 0) {
                const std::byte* uva_src = nullptr;
                if (pr.ram_pinned && pr.ram_pinned.device_ptr() != nullptr) {
                    uva_src = static_cast<const std::byte*>(pr.ram_pinned.device_ptr());
                } else if (pr.external_host_src != nullptr) {
                    uva_src = pr.external_host_src;
                } else if (pr.peer_buf && pr.supports_p2p) {
                    uva_src = static_cast<const std::byte*>(pr.peer_buf.data());
                }
                if (uva_src != nullptr) {
                    lr.table.planes[static_cast<std::size_t>(lr.table.plane_count++)] =
                        kernels::moe::cache::Plane{uva_src, pr.gpu_dst_base(), pd.stride_bytes};
                }
            }
        }

        if (has_cache_table && lr.table.plane_count > 0) {
            kernels::moe::cache::seed(lr.table, compute_stream);
        }
    }

    if (!supports_in_graph_fill_) {
        perf::state().note_engine(
            "decode_graph_off_offload_tier",
            "decode graph disabled: Tier-3 NVMe or non-P2P/pageable expert offload active");
    }
    cuda::sync_setup(compute_stream);
    cuda::sync_setup(copy_stream_.get());
}

int ExpertTier::live_slots(std::size_t layer_index) const noexcept {
    return layer_index < layers_.size() ? layers_[layer_index].live_lru_slots : 0;
}

int ExpertTier::max_lru_slots(std::size_t layer_index) const noexcept {
    return layer_index < layers_.size() ? layers_[layer_index].max_lru_slots : 0;
}

int ExpertTier::fetch_scratch_slots(std::size_t layer_index) const noexcept {
    return layer_index < layers_.size() ? layers_[layer_index].fetch_scratch_slots : 0;
}

const kernels::moe::cache::Table& ExpertTier::table(std::size_t layer_index) const {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::table: layer_index out of range");
    return layers_[layer_index].table;
}

kernels::moe::cache::Table& ExpertTier::table(std::size_t layer_index) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::table: layer_index out of range");
    return layers_[layer_index].table;
}

void ExpertTier::ensure_nvme_staging(std::size_t min_bytes) {
    const std::size_t need = math::align_up(min_bytes, nvme_stage_align_bytes_);
    if (nvme_stage_pinned_ && nvme_stage_pinned_.bytes() >= need) return;
    if (nvme_stage_fallback_.size() >= need) return;
    if (auto pinned = cuda::try_pin(need)) {
        nvme_stage_pinned_ = std::move(*pinned);
        nvme_stage_fallback_.clear();
    } else {
        nvme_stage_fallback_.resize(need);
        perf::state().note_engine("nvme_stage_pageable",
                                  "NVMe expert staging fell back to pageable buffer");
    }
}

const std::byte* ExpertTier::stage_nvme_expert(const PlaneRuntime& pr, int expert_id) {
    SEPPIA_CHECK(pr.nvme_file != nullptr && pr.stride_bytes > 0,
                 "ExpertTier::stage_nvme_expert: plane has no NVMe file");
    if (nvme_stage_in_flight_) {
        cuda::sync_stage(copy_done_ev_);
        nvme_stage_in_flight_ = false;
    }
    const std::size_t align =
        std::max(pr.nvme_file->direct_align_bytes(), k_nvme_align_fallback_bytes);
    nvme_stage_align_bytes_ = align;
    const std::size_t raw_off =
        pr.nvme_offset_bytes + static_cast<std::size_t>(expert_id) * pr.stride_bytes;
    const std::size_t aligned_off = (raw_off / align) * align;
    const std::size_t lead = raw_off - aligned_off;
    const std::size_t aligned_len = math::align_up(lead + pr.stride_bytes, align);
    ensure_nvme_staging(aligned_len);

    std::byte* stage_base =
        nvme_stage_pinned_ ? nvme_stage_pinned_.data() : nvme_stage_fallback_.data();
    const os::DirectReadOp op{aligned_off, stage_base, aligned_len};
    pr.nvme_file->read_direct_batch(std::span<const os::DirectReadOp>(&op, 1));
    return stage_base + lead;
}

ExpertTier::PlaneSourceKind ExpertTier::select_promote_source(const LayerRuntime& lr,
                                                              const PlaneRuntime& pr,
                                                              int expert_id) const noexcept {
    if (expert_id < 0 || expert_id >= lr.experts || pr.stride_bytes == 0) {
        return PlaneSourceKind::none;
    }
    const std::size_t end_bytes = static_cast<std::size_t>(expert_id + 1) * pr.stride_bytes;
    if (pr.external_host_src != nullptr) return PlaneSourceKind::external_host;
    if (pr.nvme_file != nullptr) return PlaneSourceKind::nvme_file;
    if (pr.ram_pinned && end_bytes <= pr.ram_pinned.bytes()) return PlaneSourceKind::ram_pinned;
    if (!pr.ram_pageable.empty() && end_bytes <= pr.ram_pageable.size()) {
        return PlaneSourceKind::ram_pageable;
    }
    if (pr.peer_buf && pr.peer_device_id >= 0 && expert_id < lr.peer_vram_slots) {
        return PlaneSourceKind::peer_vram;
    }
    return PlaneSourceKind::none;
}

void ExpertTier::fetch_nvme_expert_to_slot(std::size_t layer_index, int plane_index, int expert_id,
                                           int phys_slot, Stream compute_stream) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::fetch_nvme: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    SEPPIA_CHECK(plane_index >= 0 && plane_index < lr.plane_count,
                 "ExpertTier::fetch_nvme: plane out of range");
    SEPPIA_CHECK(expert_id >= 0 && expert_id < lr.experts,
                 "ExpertTier::fetch_nvme: expert_id out of range");
    SEPPIA_CHECK(phys_slot >= 0 && phys_slot < lr.fetch_scratch_slots + lr.max_lru_slots,
                 "ExpertTier::fetch_nvme: phys_slot out of range");

    PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(plane_index)];
    const std::byte* staged = stage_nvme_expert(pr, expert_id);

    cuda::DeviceGuard guard(primary_device_id_);
    compute_done_ev_.record(compute_stream);
    compute_done_ev_.wait(copy_stream_.get());
    std::byte* dst = pr.gpu_dst_base() + static_cast<std::size_t>(phys_slot) * pr.stride_bytes;
    const cuda::DmaCopy copy{dst, staged, pr.stride_bytes};
    dma_batch_.copy_async(std::span<const cuda::DmaCopy>(&copy, 1), copy_stream_.get());
    copy_done_ev_.record(copy_stream_.get());
    nvme_stage_in_flight_ = true;
    copy_done_ev_.wait(compute_stream);
}

void* ExpertTier::plane_gpu_base(std::size_t layer_index, int plane_index) const noexcept {
    if (layer_index >= layers_.size()) return nullptr;
    const LayerRuntime& lr = layers_[layer_index];
    if (plane_index < 0 || plane_index >= lr.plane_count) return nullptr;
    return lr.planes[static_cast<std::size_t>(plane_index)].gpu_dst_base();
}

void ExpertTier::seed_ram_from_nvme(std::size_t layer_index,
                                    std::span<const int32_t> ram_experts) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::seed_ram_from_nvme: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    if (lr.ram_slots <= 0 || ram_experts.empty()) return;
    if (nvme_stage_in_flight_) {
        cuda::sync_stage(copy_done_ev_);
        nvme_stage_in_flight_ = false;
    }

    const int take = std::min(lr.ram_slots, static_cast<int>(ram_experts.size()));
    std::vector<NvmeSeg> segs;
    segs.reserve(static_cast<std::size_t>(take) * static_cast<std::size_t>(lr.plane_count) * 2u);
    for (int slot = 0; slot < take; ++slot) {
        const int eid = ram_experts[static_cast<std::size_t>(slot)];
        SEPPIA_CHECK(eid >= 0 && eid < lr.experts,
                     "ExpertTier::seed_ram_from_nvme: expert_id out of range");
        lr.ram_expert_to_slot[static_cast<std::size_t>(eid)] = slot;
        for (int p = 0; p < lr.plane_count; ++p) {
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.stride_bytes == 0 || pr.nvme_file == nullptr) continue;
            std::byte* ram_base =
                pr.ram_pinned ? pr.ram_pinned.data()
                              : (!pr.ram_pageable.empty() ? pr.ram_pageable.data() : nullptr);
            if (ram_base == nullptr) continue;
            std::byte* dst = ram_base + static_cast<std::size_t>(slot) * pr.stride_bytes;
            if (pr.nvme_file_hi != nullptr) {
                const std::size_t half = pr.stride_bytes / 2u;
                segs.push_back(NvmeSeg{pr.nvme_file,
                                       pr.nvme_offset_bytes + static_cast<std::size_t>(eid) * half,
                                       half, dst, 0});
                segs.push_back(NvmeSeg{pr.nvme_file_hi,
                                       pr.nvme_offset_hi_bytes + static_cast<std::size_t>(eid) * half,
                                       half, dst + half, 0});
            } else {
                segs.push_back(NvmeSeg{
                    pr.nvme_file,
                    pr.nvme_offset_bytes + static_cast<std::size_t>(eid) * pr.stride_bytes,
                    pr.stride_bytes, dst, 0});
            }
        }
    }
    if (segs.empty()) return;

    std::size_t align = k_nvme_align_fallback_bytes;
    std::size_t total_slab = 0;
    std::byte* slab_ptr = nullptr;
    coalesce_and_read_segments(
        segs, align, total_slab, [&](std::size_t need, std::size_t req_align) -> std::byte* {
            nvme_stage_align_bytes_ = req_align;
            ensure_nvme_staging(need);
            slab_ptr = nvme_stage_pinned_ ? nvme_stage_pinned_.data() : nvme_stage_fallback_.data();
            return slab_ptr;
        });
    for (const NvmeSeg& s : segs) {
        std::memcpy(s.dst_ptr, slab_ptr + s.slab_off, s.len);
    }
}

void ExpertTier::fetch_nvme_experts_batch(std::size_t layer_index,
                                          std::span<const ExpertFetchItem> items,
                                          Stream compute_stream) {
    if (items.empty()) return;
    SEPPIA_CHECK(layer_index < layers_.size(),
                 "ExpertTier::fetch_nvme_experts_batch: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    const int total_slots = lr.fetch_scratch_slots + lr.max_lru_slots;

    std::vector<cuda::DmaCopy> direct_copies;
    std::vector<NvmeSeg> nvme_segs;
    direct_copies.reserve(items.size() * static_cast<std::size_t>(lr.plane_count));
    nvme_segs.reserve(items.size() * static_cast<std::size_t>(lr.plane_count) * 2u);

    for (const ExpertFetchItem& item : items) {
        SEPPIA_CHECK(item.expert_id >= 0 && item.expert_id < lr.experts,
                     "ExpertTier::fetch_nvme_experts_batch: expert_id out of range");
        SEPPIA_CHECK(item.phys_slot >= 0 && item.phys_slot < total_slots,
                     "ExpertTier::fetch_nvme_experts_batch: phys_slot out of range");
        const int ram_slot = lr.ram_expert_to_slot[static_cast<std::size_t>(item.expert_id)];
        for (int p = 0; p < lr.plane_count; ++p) {
            const PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.stride_bytes == 0) continue;
            std::byte* dst =
                pr.gpu_dst_base() + static_cast<std::size_t>(item.phys_slot) * pr.stride_bytes;
            if (ram_slot >= 0 && pr.ram_pinned &&
                static_cast<std::size_t>(ram_slot + 1) * pr.stride_bytes <= pr.ram_pinned.bytes()) {
                direct_copies.push_back(cuda::DmaCopy{
                    dst, pr.ram_pinned.data() + static_cast<std::size_t>(ram_slot) * pr.stride_bytes,
                    pr.stride_bytes});
                continue;
            }
            if (ram_slot >= 0 && !pr.ram_pageable.empty() &&
                static_cast<std::size_t>(ram_slot + 1) * pr.stride_bytes <=
                    pr.ram_pageable.size()) {
                direct_copies.push_back(cuda::DmaCopy{
                    dst,
                    pr.ram_pageable.data() + static_cast<std::size_t>(ram_slot) * pr.stride_bytes,
                    pr.stride_bytes});
                continue;
            }
            if (pr.external_host_src != nullptr) {
                direct_copies.push_back(cuda::DmaCopy{
                    dst,
                    pr.external_host_src +
                        static_cast<std::size_t>(item.expert_id) * pr.stride_bytes,
                    pr.stride_bytes});
                continue;
            }
            SEPPIA_CHECK(pr.nvme_file != nullptr,
                         "ExpertTier::fetch_nvme_experts_batch: plane has no backing source");
            if (pr.nvme_file_hi != nullptr) {
                const std::size_t half = pr.stride_bytes / 2u;
                nvme_segs.push_back(NvmeSeg{
                    pr.nvme_file,
                    pr.nvme_offset_bytes + static_cast<std::size_t>(item.expert_id) * half, half,
                    dst, 0});
                nvme_segs.push_back(NvmeSeg{
                    pr.nvme_file_hi,
                    pr.nvme_offset_hi_bytes + static_cast<std::size_t>(item.expert_id) * half, half,
                    dst + half, 0});
            } else {
                nvme_segs.push_back(NvmeSeg{
                    pr.nvme_file,
                    pr.nvme_offset_bytes +
                        static_cast<std::size_t>(item.expert_id) * pr.stride_bytes,
                    pr.stride_bytes, dst, 0});
            }
        }
    }

    std::byte* slab_ptr = nullptr;
    if (!nvme_segs.empty()) {
        if (nvme_stage_in_flight_) {
            cuda::sync_stage(copy_done_ev_);
            nvme_stage_in_flight_ = false;
        }
        std::size_t align = k_nvme_align_fallback_bytes;
        std::size_t total_slab = 0;
        coalesce_and_read_segments(
            nvme_segs, align, total_slab,
            [&](std::size_t need, std::size_t req_align) -> std::byte* {
                nvme_stage_align_bytes_ = req_align;
                ensure_nvme_staging(need);
                slab_ptr =
                    nvme_stage_pinned_ ? nvme_stage_pinned_.data() : nvme_stage_fallback_.data();
                return slab_ptr;
            });
        for (const NvmeSeg& s : nvme_segs) {
            direct_copies.push_back(cuda::DmaCopy{s.dst_ptr, slab_ptr + s.slab_off, s.len});
        }
    }

    if (direct_copies.empty()) return;
    cuda::DeviceGuard guard(primary_device_id_);
    compute_done_ev_.record(compute_stream);
    compute_done_ev_.wait(copy_stream_.get());
    dma_batch_.copy_async(direct_copies, copy_stream_.get());
    copy_done_ev_.record(copy_stream_.get());
    if (!nvme_segs.empty()) nvme_stage_in_flight_ = true;
    copy_done_ev_.wait(compute_stream);
}

void ExpertTier::resolve_and_fetch_nvme(std::size_t layer_index,
                                        std::span<const int32_t> expert_ids,
                                        std::span<int32_t> out_slots, Stream compute_stream) {
    SEPPIA_CHECK(layer_index < layers_.size(),
                 "ExpertTier::resolve_and_fetch_nvme: layer out of range");
    SEPPIA_CHECK(out_slots.size() >= expert_ids.size(),
                 "ExpertTier::resolve_and_fetch_nvme: out_slots too small");
    if (expert_ids.empty()) return;

    LayerRuntime& lr = layers_[layer_index];
    const int avail_slots = lr.fetch_scratch_slots + lr.live_lru_slots;
    SEPPIA_CHECK(avail_slots > 0, "ExpertTier::resolve_and_fetch_nvme: no primary slots");

    const uint64_t step_stamp = ++lr.host_lru_clock;
    std::vector<ExpertFetchItem> misses;
    misses.reserve(expert_ids.size());

    for (std::size_t i = 0; i < expert_ids.size(); ++i) {
        const int32_t eid = expert_ids[i];
        SEPPIA_CHECK(eid >= 0 && eid < lr.experts,
                     "ExpertTier::resolve_and_fetch_nvme: expert_id out of range");
        int32_t slot = lr.host_expert_to_slot[static_cast<std::size_t>(eid)];
        if (slot >= 0 && slot < avail_slots) {
            lr.host_slot_stamp[static_cast<std::size_t>(slot)] = step_stamp;
            out_slots[i] = slot;
            continue;
        }
        int victim = -1;
        uint64_t best_stamp = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < avail_slots; ++s) {
            const uint64_t st = lr.host_slot_stamp[static_cast<std::size_t>(s)];
            if (st == step_stamp) continue;
            if (lr.host_slot_to_expert[static_cast<std::size_t>(s)] < 0) {
                victim = s;
                break;
            }
            if (st < best_stamp) {
                best_stamp = st;
                victim = s;
            }
        }
        SEPPIA_CHECK(victim >= 0,
                     "ExpertTier::resolve_and_fetch_nvme: active experts exceed primary slots");
        const int32_t old_e = lr.host_slot_to_expert[static_cast<std::size_t>(victim)];
        if (old_e >= 0 && old_e < lr.experts) {
            lr.host_expert_to_slot[static_cast<std::size_t>(old_e)] = -1;
        }
        lr.host_slot_to_expert[static_cast<std::size_t>(victim)] = eid;
        lr.host_expert_to_slot[static_cast<std::size_t>(eid)] = victim;
        lr.host_slot_stamp[static_cast<std::size_t>(victim)] = step_stamp;
        out_slots[i] = victim;
        misses.push_back(ExpertFetchItem{eid, victim});
    }

    if (!misses.empty()) {
        fetch_nvme_experts_batch(layer_index, misses, compute_stream);
    }
}

void ExpertTier::seed_lru_experts(std::size_t layer_index,
                                  std::span<const int32_t> preferred_experts,
                                  Stream compute_stream) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::seed_lru_experts: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    const int avail_slots = lr.fetch_scratch_slots + lr.live_lru_slots;
    if (avail_slots <= 0 || preferred_experts.empty()) return;

    const int take = std::min(avail_slots, static_cast<int>(preferred_experts.size()));
    std::vector<int32_t> unique_ids;
    unique_ids.reserve(static_cast<std::size_t>(take));
    for (int32_t eid : preferred_experts) {
        if (eid < 0 || eid >= lr.experts) continue;
        if (std::find(unique_ids.begin(), unique_ids.end(), eid) == unique_ids.end()) {
            unique_ids.push_back(eid);
            if (static_cast<int>(unique_ids.size()) >= take) break;
        }
    }
    if (unique_ids.empty()) return;
    std::vector<int32_t> dummy_slots(unique_ids.size(), -1);
    resolve_and_fetch_nvme(layer_index, unique_ids, dummy_slots, compute_stream);
}

void ExpertTier::fetch_peer_expert_to_slot(std::size_t layer_index, int plane_index, int expert_id,
                                           int phys_slot, Stream compute_stream) {
    SEPPIA_CHECK(layer_index < layers_.size(), "ExpertTier::fetch_peer: layer out of range");
    LayerRuntime& lr = layers_[layer_index];
    SEPPIA_CHECK(plane_index >= 0 && plane_index < lr.plane_count,
                 "ExpertTier::fetch_peer: plane out of range");
    PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(plane_index)];
    SEPPIA_CHECK(pr.peer_buf && pr.peer_device_id >= 0 && pr.stride_bytes > 0,
                 "ExpertTier::fetch_peer: plane has no peer buffer");
    SEPPIA_CHECK(expert_id >= 0 && expert_id < lr.peer_vram_slots,
                 "ExpertTier::fetch_peer: expert_id out of range");
    SEPPIA_CHECK(phys_slot >= 0 && phys_slot < lr.fetch_scratch_slots + lr.max_lru_slots,
                 "ExpertTier::fetch_peer: phys_slot out of range");

    cuda::DeviceGuard guard(primary_device_id_);
    compute_done_ev_.record(compute_stream);
    compute_done_ev_.wait(copy_stream_.get());
    std::byte* dst = pr.gpu_dst_base() + static_cast<std::size_t>(phys_slot) * pr.stride_bytes;
    const std::byte* src =
        static_cast<const std::byte*>(pr.peer_buf.data()) +
        static_cast<std::size_t>(expert_id) * pr.stride_bytes;
    CUDA_CHECK(cudaMemcpyPeerAsync(dst, primary_device_id_, src, pr.peer_device_id, pr.stride_bytes,
                                   copy_stream_.get()));
    copy_done_ev_.record(copy_stream_.get());
    copy_done_ev_.wait(compute_stream);
}

bool ExpertTier::begin_async_swap(const ExpertSwapJob& job, Stream compute_stream) {
    if (job.layer < 0 || static_cast<std::size_t>(job.layer) >= layers_.size()) return false;
    const LayerRuntime& lr = layers_[static_cast<std::size_t>(job.layer)];
    if (job.plane < 0 || job.plane >= lr.plane_count) return false;
    if (job.promote_expert < 0 || job.promote_expert >= lr.experts) return false;
    if (job.dst_slot < 0 || job.dst_slot >= lr.fetch_scratch_slots + lr.live_lru_slots) return false;
    if (!policy_.try_begin_swap()) return false;

    active_swap_ = job;
    cuda::DeviceGuard guard(primary_device_id_);
    compute_done_ev_.record(compute_stream);
    compute_done_ev_.wait(copy_stream_.get());
    return true;
}

SwapState ExpertTier::step_async_swap(Stream compute_stream) {
    const SwapState st = policy_.swap_state();
    if (st == SwapState::idle || !active_swap_.has_value()) return SwapState::idle;

    const ExpertSwapJob job = *active_swap_;
    LayerRuntime& lr = layers_[static_cast<std::size_t>(job.layer)];
    PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(job.plane)];
    cuda::DeviceGuard guard(primary_device_id_);

    try {
        if (st == SwapState::usage_in_flight) {
            if (!policy_.advance_swap(SwapState::usage_in_flight, SwapState::demote_copy)) {
                return policy_.swap_state();
            }
            return SwapState::demote_copy;
        }
        if (st == SwapState::demote_copy) {
            if (!policy_.advance_swap(SwapState::demote_copy, SwapState::promote_copy)) {
                return policy_.swap_state();
            }
            SEPPIA_CHECK(pr.swap_stage_dev && pr.stride_bytes > 0,
                         "ExpertTier::step_async_swap: plane missing swap staging buffer");
            const std::size_t expert_off =
                static_cast<std::size_t>(job.promote_expert) * pr.stride_bytes;
            const PlaneSourceKind src_kind = select_promote_source(lr, pr, job.promote_expert);
            SEPPIA_CHECK(src_kind != PlaneSourceKind::none,
                         "ExpertTier::step_async_swap: no backing source for promote_expert");
            switch (src_kind) {
                case PlaneSourceKind::external_host: {
                    const cuda::DmaCopy copy{pr.swap_stage_dev.data(),
                                             pr.external_host_src + expert_off, pr.stride_bytes};
                    dma_batch_.copy_async(std::span<const cuda::DmaCopy>(&copy, 1),
                                          copy_stream_.get());
                    break;
                }
                case PlaneSourceKind::nvme_file: {
                    const std::byte* staged = stage_nvme_expert(pr, job.promote_expert);
                    const cuda::DmaCopy copy{pr.swap_stage_dev.data(), staged, pr.stride_bytes};
                    dma_batch_.copy_async(std::span<const cuda::DmaCopy>(&copy, 1),
                                          copy_stream_.get());
                    nvme_stage_in_flight_ = true;
                    break;
                }
                case PlaneSourceKind::ram_pinned: {
                    const cuda::DmaCopy copy{pr.swap_stage_dev.data(),
                                             pr.ram_pinned.data() + expert_off, pr.stride_bytes};
                    dma_batch_.copy_async(std::span<const cuda::DmaCopy>(&copy, 1),
                                          copy_stream_.get());
                    break;
                }
                case PlaneSourceKind::ram_pageable: {
                    const cuda::DmaCopy copy{pr.swap_stage_dev.data(),
                                             pr.ram_pageable.data() + expert_off, pr.stride_bytes};
                    dma_batch_.copy_async(std::span<const cuda::DmaCopy>(&copy, 1),
                                          copy_stream_.get());
                    break;
                }
                case PlaneSourceKind::peer_vram: {
                    const std::byte* peer_src =
                        static_cast<const std::byte*>(pr.peer_buf.data()) + expert_off;
                    CUDA_CHECK(cudaMemcpyPeerAsync(pr.swap_stage_dev.data(), primary_device_id_,
                                                   peer_src, pr.peer_device_id, pr.stride_bytes,
                                                   copy_stream_.get()));
                    break;
                }
                case PlaneSourceKind::none:
                    break;
            }
            copy_done_ev_.record(copy_stream_.get());
            return SwapState::promote_copy;
        }
        if (st == SwapState::promote_copy) {
            if (!policy_.advance_swap(SwapState::promote_copy, SwapState::finalize)) {
                return policy_.swap_state();
            }
            return SwapState::finalize;
        }
        if (st == SwapState::finalize) {
            SEPPIA_CHECK(pr.swap_stage_dev && pr.gpu_dst_base() != nullptr && pr.stride_bytes > 0,
                         "ExpertTier::step_async_swap: plane missing destination pool");
            copy_done_ev_.wait(compute_stream);
            std::byte* dst =
                pr.gpu_dst_base() + static_cast<std::size_t>(job.dst_slot) * pr.stride_bytes;
            const cuda::DmaCopy commit_copy{dst, pr.swap_stage_dev.data(), pr.stride_bytes};
            dma_batch_.copy_async(std::span<const cuda::DmaCopy>(&commit_copy, 1), compute_stream);
            compute_done_ev_.record(compute_stream);
            active_swap_.reset();
            policy_.unwind_swap();
            return SwapState::idle;
        }
    } catch (...) {
        unwind_active_swap(compute_stream);
        throw;
    }
    return policy_.swap_state();
}

void ExpertTier::unwind_active_swap(Stream compute_stream) noexcept {
    drain_streams_noexcept(compute_stream);
    active_swap_.reset();
    policy_.unwind_swap();
}

void ExpertTier::sync_layer_live_slots(LayerRuntime& lr, int next_live, Stream compute_stream) {
    if (lr.live_lru_slots == next_live) return;
    if (lr.table.is_backed() && lr.table.plane_count > 0) {
        kernels::moe::cache::resize(lr.table, next_live, compute_stream);
    }
    const int new_avail = lr.fetch_scratch_slots + next_live;
    for (int s = new_avail; s < static_cast<int>(lr.host_slot_to_expert.size()); ++s) {
        const int32_t eid = lr.host_slot_to_expert[static_cast<std::size_t>(s)];
        if (eid >= 0 && eid < lr.experts) {
            lr.host_expert_to_slot[static_cast<std::size_t>(eid)] = -1;
        }
        lr.host_slot_to_expert[static_cast<std::size_t>(s)] = -1;
        lr.host_slot_stamp[static_cast<std::size_t>(s)] = 0;
    }
    lr.live_lru_slots = next_live;
}

LentVmmBatch ExpertTier::release_vmm_chunks(std::size_t max_detach_bytes, Stream compute_stream) {
    LentVmmBatch batch{};
    if (max_detach_bytes == 0 || layers_.empty()) return batch;
    if (!policy_.begin_vmm_reclaim()) return batch;

    struct ReclaimScope {
        ExpertTierPolicy* p = nullptr;
        ~ReclaimScope() noexcept {
            if (p != nullptr) p->end_vmm_reclaim();
        }
    } scope{&policy_};

    cuda::DeviceGuard guard(primary_device_id_);
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    if (copy_stream_) cuda::sync_setup(copy_stream_.get());
    nvme_stage_in_flight_ = false;
    active_swap_.reset();
    if (on_clear_graphs_) on_clear_graphs_();

    std::size_t remaining = max_detach_bytes;
    for (std::size_t li = 0; li < layers_.size() && remaining > 0; ++li) {
        LayerRuntime& lr = layers_[li];
        if (lr.live_lru_slots <= 0) continue;

        int min_remaining_live = lr.live_lru_slots;
        std::vector<std::pair<int, std::size_t>> plane_keep_floors;
        plane_keep_floors.reserve(static_cast<std::size_t>(lr.plane_count));
        for (int p = 0; p < lr.plane_count; ++p) {
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.vmm_heap.is_fallback() || pr.vmm_heap.mapped_bytes() == 0 || pr.stride_bytes == 0) {
                continue;
            }
            const std::size_t fs_bytes =
                static_cast<std::size_t>(lr.fetch_scratch_slots) * pr.stride_bytes;
            const std::size_t gran = pr.vmm_heap.granularity_bytes();
            const std::size_t floor_bytes =
                fs_bytes > 0 ? math::align_up(fs_bytes, gran) : gran;
            const std::size_t mapped = pr.vmm_heap.mapped_bytes();
            if (mapped <= floor_bytes) continue;
            const std::size_t can_detach = std::min(remaining, mapped - floor_bytes);
            const std::size_t aligned_detach = (can_detach / gran) * gran;
            if (aligned_detach == 0) continue;
            const std::size_t after_mapped = mapped - aligned_detach;
            const std::size_t avail_for_lru =
                after_mapped > fs_bytes ? (after_mapped - fs_bytes) : std::size_t{0};
            const int plane_live = std::min(lr.live_lru_slots,
                                            static_cast<int>(avail_for_lru / pr.stride_bytes));
            min_remaining_live = std::min(min_remaining_live, plane_live);
            plane_keep_floors.emplace_back(p, floor_bytes);
        }

        if (plane_keep_floors.empty()) continue;
        const int min_allowed_live = lr.fetch_scratch_slots > 0 ? 0 : 1;
        const int target_live = std::max(min_allowed_live, min_remaining_live);
        sync_layer_live_slots(lr, target_live, compute_stream);
        if (compute_stream != nullptr) cuda::sync_setup(compute_stream);

        for (const auto& [p, floor_bytes] : plane_keep_floors) {
            if (remaining == 0) break;
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            const std::size_t live_need =
                static_cast<std::size_t>(lr.fetch_scratch_slots + lr.live_lru_slots) *
                pr.stride_bytes;
            const std::size_t keep_bytes = std::max(floor_bytes, live_need);
            std::vector<cuda::VmmChunk> chunks = pr.vmm_heap.detach_tail_chunks(keep_bytes, remaining);
            if (!chunks.empty()) {
                std::size_t got = 0;
                for (const cuda::VmmChunk& c : chunks) got += c.bytes;
                remaining = remaining > got ? remaining - got : 0;
                batch.total_bytes += got;
                batch.entries.push_back(LentVmmBatch::Entry{li, p, std::move(chunks)});
            }
        }
    }
    return batch;
}

void ExpertTier::reclaim_vmm_chunks(LentVmmBatch&& batch, Stream compute_stream) {
    if (batch.entries.empty()) return;
    cuda::DeviceGuard guard(primary_device_id_);
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    if (copy_stream_) cuda::sync_setup(copy_stream_.get());
    nvme_stage_in_flight_ = false;

    std::vector<bool> touched(layers_.size(), false);
    for (LentVmmBatch::Entry& entry : batch.entries) {
        if (entry.layer_index >= layers_.size()) continue;
        LayerRuntime& lr = layers_[entry.layer_index];
        if (entry.plane_index < 0 || entry.plane_index >= lr.plane_count) continue;
        PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(entry.plane_index)];
        pr.vmm_heap.attach_tail_chunks(std::move(entry.chunks));
        touched[entry.layer_index] = true;
    }

    bool any_resized = false;
    for (std::size_t li = 0; li < layers_.size(); ++li) {
        if (!touched[li]) continue;
        LayerRuntime& lr = layers_[li];
        int cap_live = lr.max_lru_slots;
        for (int p = 0; p < lr.plane_count; ++p) {
            const PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.vmm_heap.mapped_bytes() == 0 || pr.stride_bytes == 0) continue;
            const std::size_t fs_bytes =
                static_cast<std::size_t>(lr.fetch_scratch_slots) * pr.stride_bytes;
            const std::size_t mapped = pr.vmm_heap.mapped_bytes();
            const std::size_t lru_bytes = mapped > fs_bytes ? (mapped - fs_bytes) : 0;
            cap_live = std::min(cap_live, static_cast<int>(lru_bytes / pr.stride_bytes));
        }
        if (cap_live != lr.live_lru_slots) {
            sync_layer_live_slots(lr, cap_live, compute_stream);
            any_resized = true;
        }
    }
    if (any_resized) {
        if (on_clear_graphs_) on_clear_graphs_();
        if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    }
    batch.entries.clear();
    batch.total_bytes = 0;
}

bool ExpertTier::set_cache_slots(int target_live_slots, Stream compute_stream) {
    cuda::DeviceGuard guard(primary_device_id_);
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
    if (copy_stream_) cuda::sync_setup(copy_stream_.get());
    nvme_stage_in_flight_ = false;
    active_swap_.reset();
    policy_.unwind_swap();

    bool changed = false;
    for (LayerRuntime& lr : layers_) {
        if (lr.max_lru_slots <= 0) continue;
        const int min_live = lr.fetch_scratch_slots > 0 ? 0 : 1;
        const int clamped = std::clamp(target_live_slots, min_live, lr.max_lru_slots);
        if (clamped == lr.live_lru_slots) continue;

        if (clamped < lr.live_lru_slots) {
            sync_layer_live_slots(lr, clamped, compute_stream);
            if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
            for (int p = 0; p < lr.plane_count; ++p) {
                PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
                if (!pr.vmm_heap.is_fallback() && pr.stride_bytes > 0) {
                    const std::size_t keep =
                        static_cast<std::size_t>(lr.fetch_scratch_slots + clamped) * pr.stride_bytes;
                    pr.vmm_heap.shrink(keep);
                }
            }
        } else {
            for (int p = 0; p < lr.plane_count; ++p) {
                PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
                if (!pr.vmm_heap.is_fallback() && pr.stride_bytes > 0) {
                    const std::size_t need =
                        static_cast<std::size_t>(lr.fetch_scratch_slots + clamped) * pr.stride_bytes;
                    pr.vmm_heap.grow(need, pr.vmm_heap.granularity_bytes());
                }
            }
            sync_layer_live_slots(lr, clamped, compute_stream);
            if (compute_stream != nullptr) cuda::sync_setup(compute_stream);
        }
        changed = true;
    }
    if (changed && on_clear_graphs_) on_clear_graphs_();
    return changed;
}

void ExpertTier::drain_streams_noexcept(Stream compute_stream) noexcept {
    cuda::NothrowDeviceGuard guard(primary_device_id_);
    if (compute_stream != nullptr) cuda::drain_teardown(compute_stream);
    if (copy_stream_) cuda::drain_teardown(copy_stream_.get());
    nvme_stage_in_flight_ = false;
}

void ExpertTier::release() noexcept {
    drain_streams_noexcept(nullptr);
    active_swap_.reset();
    policy_.unwind_swap();
    cuda::NothrowDeviceGuard primary_guard(primary_device_id_);
    for (LayerRuntime& lr : layers_) {
        for (int p = 0; p < lr.plane_count; ++p) {
            PlaneRuntime& pr = lr.planes[static_cast<std::size_t>(p)];
            if (pr.peer_buf && pr.peer_device_id >= 0) {
                cuda::NothrowDeviceGuard peer_guard(pr.peer_device_id);
                pr.peer_buf.reset();
            }
            pr.swap_stage_dev.reset();
            pr.fallback_buf.reset();
            pr.vmm_heap.release();
            pr.ram_pinned.reset();
            pr.ram_pageable.clear();
        }
        lr.table_buf.reset();
    }
    layers_.clear();
    nvme_stage_pinned_.reset();
    nvme_stage_fallback_.clear();
    copy_done_ev_.reset();
    compute_done_ev_.reset();
    copy_stream_.reset();
    on_clear_graphs_ = nullptr;
}

}  // namespace seppia::models
