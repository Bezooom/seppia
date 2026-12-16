#pragma once

#include "core/arena.h"
#include "core/graph.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/mla.h"
#include "models/common/host_table.h"
#include "models/common/pruned_head.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/probe.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <vector>

namespace seppia::models::deepseek {

struct GraphCache {
    std::unordered_map<uint64_t, cuda::Graph> entries;

    void clear() noexcept { entries.clear(); }

    template <class Fn>
    bool replay_or_capture(uint64_t key, Stream stream, Fn&& body) {
        auto it = entries.find(key);
        if (it != entries.end() && it->second.is_ready()) {
            it->second.launch(stream);
            return true;
        }
        cuda::Graph g;
        g.capture(stream, std::forward<Fn>(body));
        g.instantiate(stream);
        g.launch(stream);
        entries[key] = std::move(g);
        return true;
    }
};

struct GraphKey {
    int width = 1;
    int pos_mode = 0;
    int kv_format = 0;
    int head_mode = 0;
    int pruned_top_k = 0;
    bool sparse_indexer_active = false;
    bool level2_active = false;
    bool record_taps = false;
    int spec_mode = 0;
    uint64_t active_lora_hash = 0;
    uint64_t edit_plan_hash = 0;
    int max_active_experts = 0;
    bool has_images = false;
    int device_index = 0;
    int island = -1;

    bool operator==(const GraphKey& o) const noexcept {
        return width == o.width && pos_mode == o.pos_mode && kv_format == o.kv_format &&
               head_mode == o.head_mode && pruned_top_k == o.pruned_top_k &&
               sparse_indexer_active == o.sparse_indexer_active &&
               level2_active == o.level2_active && record_taps == o.record_taps &&
               spec_mode == o.spec_mode && active_lora_hash == o.active_lora_hash &&
               edit_plan_hash == o.edit_plan_hash &&
               max_active_experts == o.max_active_experts && has_images == o.has_images &&
               device_index == o.device_index && island == o.island;
    }

    uint64_t hash() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(width));
        mix(static_cast<uint64_t>(pos_mode));
        mix(static_cast<uint64_t>(kv_format));
        mix(static_cast<uint64_t>(head_mode));
        mix(static_cast<uint64_t>(pruned_top_k));
        mix(static_cast<uint64_t>(sparse_indexer_active));
        mix(static_cast<uint64_t>(level2_active));
        mix(static_cast<uint64_t>(record_taps));
        mix(static_cast<uint64_t>(spec_mode));
        mix(active_lora_hash);
        mix(edit_plan_hash);
        mix(static_cast<uint64_t>(max_active_experts));
        mix(static_cast<uint64_t>(has_images));
        mix(static_cast<uint64_t>(device_index));
        mix(static_cast<uint64_t>(island));
        return h;
    }
};

struct KvSourceCache {
    int layer_id = -1;
    int ratio = 2;
    int max_comp_rows = 0;
    int compress_len = 0;
    cuda::DeviceBuffer compressed_kv;
    cuda::DeviceBuffer indexer_k;
    cuda::DeviceBuffer state_kv;
    cuda::DeviceBuffer state_score;
    cuda::DeviceBuffer state_valid;
    cuda::DeviceBuffer scratch_kv;
    cuda::DeviceBuffer scratch_score;
    cuda::DeviceBuffer scratch_valid;
    cuda::DeviceBuffer verify_hist_kv;
    cuda::DeviceBuffer verify_hist_score;
    int verify_hist_cap = 0;
    cuda::DeviceBuffer compress_len_dev;
    cuda::DeviceBuffer post_compress_len_dev;
    cuda::DeviceBuffer comp_pos_i64_dev;

    kernels::attn::mla::CompressState compress_state(int dim,
                                                     bool record_verify = false) noexcept {
        return kernels::attn::mla::CompressState{
            .state_kv = static_cast<float*>(state_kv.data()),
            .state_score = static_cast<float*>(state_score.data()),
            .state_valid = static_cast<int32_t*>(state_valid.data()),
            .dim = dim,
            .verify_hist_kv = record_verify ? static_cast<float*>(verify_hist_kv.data()) : nullptr,
            .verify_hist_score =
                record_verify ? static_cast<float*>(verify_hist_score.data()) : nullptr,
            .verify_hist_cap = record_verify ? verify_hist_cap : 0,
        };
    }
};

struct DraftCheckpoint {
    int start_pos = 0;
    int saved_count = 0;
    std::vector<int32_t> saved_recent_tokens;
    std::vector<int> saved_compress_lens;
    bool active = false;
};

struct ParkedState {
    int pos = 0;
    std::vector<int32_t> recent_tokens;
    std::vector<std::vector<std::byte>> window_rings;
    struct SourceSnap {
        int compress_len = 0;
        std::vector<std::byte> compressed_kv;
        std::vector<std::byte> indexer_k;
        std::vector<std::byte> state_kv;
        std::vector<std::byte> state_score;
        std::vector<std::byte> state_valid;
    };
    std::vector<SourceSnap> sources;
};

struct RuntimeState {
    ModelConfig cfg{};
    Schedule schedule{};
    kernels::attn::mla::LatentKvFormat kv_fmt = kernels::attn::mla::LatentKvFormat::fp8_fp4;
    int max_ctx = 0;
    int max_batch = 8;
    int pos = 0;
    int ring_slots = k_window_ring_slots;

    std::vector<cuda::DeviceBuffer> window_rings;
    std::vector<KvSourceCache> kv_sources;
    std::vector<EngramStageBuffer> engram_stages;

    cuda::OwnedStream side_stream;
    cuda::Event fork_ev;
    cuda::Event join_ev;
    cuda::Event shared_fork_ev;
    cuda::OwnedStream engram_copy_stream;
    std::array<cuda::Event, 2> engram_ready_ev;
    HostTablePrefetchWorker engram_worker;

    cuda::Arena scratch;
    cuda::DeviceBuffer pos_dev;
    cuda::DeviceBuffer pos_i64_dev;
    cuda::DeviceBuffer tok_dev;
    cuda::DeviceBuffer image_mask_dev;
    cuda::DeviceBuffer taps_dev;
    cuda::DeviceBuffer logits_dev;
    cuda::DeviceBuffer argmax_dev;
    cuda::DeviceBuffer carry_x_dev;
    cuda::DeviceBuffer carry_pre_dev;
    cuda::DeviceBuffer l20_block_mask_dev;
    int l20_block_mask_stride = 0;
    cuda::DeviceBuffer draft_win_backup;
    DraftCheckpoint draft_ckpt{};
    cuda::PinnedHost host_top_idx_pinned;
    std::vector<int32_t> host_top_idx_fallback;
    cuda::PinnedHost host_slot_idx_pinned;
    std::vector<int32_t> host_slot_idx_fallback;
    cuda::DeviceBuffer nvme_slot_idx_dev;
    GraphCache graphs;
    model::PrunedHead pruned_head;

    std::vector<int32_t> recent_tokens;
    Stream main_stream = nullptr;
    bool kv_fallback_noted = false;

    RuntimeState(const ModelConfig& cfg, const Schedule& sched, kv::Format req_fmt, int max_ctx,
                 int max_batch, std::size_t scratch_bytes, Stream main_stream);
    ~RuntimeState() noexcept;
    RuntimeState(const RuntimeState&) = delete;
    RuntimeState& operator=(const RuntimeState&) = delete;

    void reserve_engram_stages(std::span<const std::size_t> row_bytes_per_table);
    void save_draft_checkpoint(int start_pos, int count, Stream stream);
    void rollback_draft_checkpoint(int start_pos, int total_verified, int n_accepted, Stream stream);
    int32_t* host_top_idx_buf(std::size_t count);
    int32_t* host_slot_idx_buf(std::size_t count);

    void reset(Stream stream);
    void clear_graphs() noexcept { graphs.clear(); }
    ParkedState park(Stream stream);
    void restore(const ParkedState& snap, Stream stream);
};

}  // namespace seppia::models::deepseek
