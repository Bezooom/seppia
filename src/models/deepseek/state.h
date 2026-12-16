#pragma once

#include "core/arena.h"
#include "core/graph.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/mla.h"
#include "models/common/pruned_head.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/probe.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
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

    bool operator==(const GraphKey& o) const noexcept {
        return width == o.width && pos_mode == o.pos_mode && kv_format == o.kv_format &&
               head_mode == o.head_mode && pruned_top_k == o.pruned_top_k &&
               sparse_indexer_active == o.sparse_indexer_active &&
               level2_active == o.level2_active && record_taps == o.record_taps &&
               spec_mode == o.spec_mode && active_lora_hash == o.active_lora_hash &&
               edit_plan_hash == o.edit_plan_hash &&
               max_active_experts == o.max_active_experts && has_images == o.has_images &&
               device_index == o.device_index;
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
    cuda::DeviceBuffer compress_len_dev;

    kernels::attn::mla::CompressState compress_state(int dim) noexcept {
        return kernels::attn::mla::CompressState{
            .state_kv = static_cast<float*>(state_kv.data()),
            .state_score = static_cast<float*>(state_score.data()),
            .state_valid = static_cast<int32_t*>(state_valid.data()),
            .dim = dim,
        };
    }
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
    int pos = 0;
    int ring_slots = k_window_ring_slots;

    std::vector<cuda::DeviceBuffer> window_rings;
    std::vector<KvSourceCache> kv_sources;
    std::vector<EngramStageBuffer> engram_stages;

    cuda::OwnedStream side_stream;
    cuda::Event fork_ev;
    cuda::Event join_ev;

    cuda::Arena scratch;
    cuda::DeviceBuffer pos_dev;
    cuda::DeviceBuffer tok_dev;
    cuda::DeviceBuffer image_mask_dev;
    cuda::DeviceBuffer taps_dev;
    cuda::DeviceBuffer logits_dev;
    cuda::DeviceBuffer argmax_dev;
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

    void reset(Stream stream);
    void clear_graphs() noexcept { graphs.clear(); }
    ParkedState park(Stream stream);
    void restore(const ParkedState& snap, Stream stream);
};

}  // namespace seppia::models::deepseek
