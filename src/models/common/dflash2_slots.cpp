#include "models/common/dflash2.h"
#include "models/common/spec_helpers.h"
#include "models/common/spec_policy.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace seppia::dflash2 {
namespace {

constexpr int pick_commit_proj_bucket(int rows, int max_rows) noexcept {
    constexpr std::array<int, 9> k_buckets = {4, 8, 12, 16, 20, 24, 32, 48, 64};
    for (int b : k_buckets) {
        if (rows <= b && b <= max_rows) return b;
    }
    return max_rows;
}

}  // namespace

std::byte* DFlash2::slot_ring_base(int32_t slot_id) const noexcept {
    if (slot_id == 0) return kv_ring_base_;
    return static_cast<std::byte*>(extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].data());
}

__nv_bfloat16* DFlash2::slot_layer_k_ring(int32_t slot_id, int layer) const noexcept {
    const std::size_t layer_kv_bytes =
        kv_ring_bytes_ / (2u * static_cast<std::size_t>(std::max(1, cfg_.num_layers)));
    const std::size_t offset_bytes = static_cast<std::size_t>(layer) * 2u * layer_kv_bytes;
    return reinterpret_cast<__nv_bfloat16*>(slot_ring_base(slot_id) + offset_bytes);
}

__nv_bfloat16* DFlash2::slot_layer_v_ring(int32_t slot_id, int layer) const noexcept {
    const std::size_t layer_kv_bytes =
        kv_ring_bytes_ / (2u * static_cast<std::size_t>(std::max(1, cfg_.num_layers)));
    const std::size_t offset_bytes =
        static_cast<std::size_t>(layer) * 2u * layer_kv_bytes + layer_kv_bytes;
    return reinterpret_cast<__nv_bfloat16*>(slot_ring_base(slot_id) + offset_bytes);
}

draft::SlotCaps DFlash2::slot_caps() const noexcept {
    draft::SlotCaps caps{};
    caps.max_neural_slots = slots_initialized_ ? slot_count_ : k_max_batch_draft_slots;
    caps.max_suffix_slots = 0;
    caps.neural_slot_bytes = kv_ring_bytes_;
    return caps;
}

void DFlash2::init_slots(int neural_slots, int suffix_slots, Stream stream) {
    (void)suffix_slots;
    last_stream_ = stream;
    batch_draft_graphs_.clear(stream);
    batch_commit_graphs_.clear(stream);
    extra_kv_rings_.clear();
    slot_count_ = std::clamp(neural_slots, 1, k_max_batch_draft_slots);
    slots_initialized_ = true;
    batch_pending_slots_ = 0;
    reset_staged_embed_anchors(stream);

    if (slot_count_ > 1) {
        extra_kv_rings_.reserve(static_cast<std::size_t>(slot_count_ - 1));
        for (int slot_idx = 1; slot_idx < slot_count_; ++slot_idx) {
            cuda::DeviceBuffer ring_buf(kv_ring_bytes_);
            ring_buf.zero_async(stream);
            extra_kv_rings_.push_back(std::move(ring_buf));
        }
    }

    auto pinned = cuda::try_pin(sizeof(BatchDeviceParams));
    if (!pinned) {
        perf::state().note("unpinned_host", "dflash2: batch params buffer fell back to pageable");
    }
    batch_io_pinned_ =
        pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(sizeof(BatchDeviceParams));

    if (embed_on_host_) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const std::size_t stage_bytes = static_cast<std::size_t>(k_max_batch_draft_rows) * row_bytes;
        auto embed_pinned = cuda::try_pin(stage_bytes);
        if (!embed_pinned) {
            perf::state().note("unpinned_host",
                               "dflash2: batch embed stage fell back to pageable host RAM");
        }
        batch_embed_host_stage_ = embed_pinned ? std::move(*embed_pinned)
                                               : cuda::PinnedHost::unpinned(stage_bytes);
        const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                               static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        auto* host_stage = batch_embed_host_stage_.data();
        for (int row = 0; row < k_max_batch_draft_rows; ++row) {
            std::memcpy(host_stage + static_cast<std::size_t>(row) * row_bytes, mask_row,
                        row_bytes);
        }
    } else {
        batch_embed_host_stage_.reset();
    }

    if (!batch_draft_done_) batch_draft_done_ = cuda::Event::create();
}

void DFlash2::warm_slots(std::span<const int> slot_counts, int verify_row_cap, Stream stream,
                         std::size_t vram_floor_bytes) {
    last_stream_ = stream;
    if (!use_cuda_graphs_ || cfg_.num_layers > k_max_batch_layers || slot_counts.empty()) return;
    if (batch_io_pinned_.data() == nullptr || !batch_draft_done_) {
        init_slots(slot_count_, 0, stream);
    }

    kernels::prewarm_topk_attributes();
    sync_active_shortlist(stream);

    constexpr std::size_t k_graph_warm_min_free_bytes = std::size_t{256} << 20;
    const std::size_t stop_floor_bytes = std::max(vram_floor_bytes, k_graph_warm_min_free_bytes);
    auto has_warm_headroom = [&]() -> bool {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (free_bytes < stop_floor_bytes) {
            perf::state().note("graph_warm_clamped",
                               "dflash2: stopped boot slot graph pre-warm at VRAM floor");
            return false;
        }
        return true;
    };

    auto* host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
    const int tier_count = std::max(1, num_tiers_);
    bool warmed_any = false;
    bool clamped = false;

    std::array<int, 8> bucket_list{};
    int bucket_count = 0;
    auto push_bucket = [&](int raw_slots) {
        const int b = bucket_batch_slots(raw_slots, slot_count_);
        if (b <= 0 || b > slot_count_) return;
        for (int i = 0; i < bucket_count; ++i) {
            if (bucket_list[static_cast<std::size_t>(i)] == b) return;
        }
        if (bucket_count < static_cast<int>(bucket_list.size())) {
            bucket_list[static_cast<std::size_t>(bucket_count++)] = b;
        }
    };
    for (int base_b : {2, 4, 8}) {
        if (base_b <= slot_count_) push_bucket(base_b);
    }
    for (int active_slot_count : slot_counts) {
        if (active_slot_count > 0 && active_slot_count <= slot_count_) {
            push_bucket(active_slot_count);
        }
    }

    for (int bi = 0; bi < bucket_count; ++bi) {
        if (clamped) break;
        const int active_slot_count = bucket_list[static_cast<std::size_t>(bi)];
        const int slot_row_cap =
            (active_slot_count >= 5 && verify_row_cap > 32) ? 32 : verify_row_cap;
        const int lin_block = batch_block_size(active_slot_count, slot_row_cap, cfg_.block_size);
        const int tree_block =
            supports_tree_mode()
                ? draft::batch_tree_nodes(active_slot_count, slot_row_cap, cfg_.block_size - 1)
                : 0;
        std::array<std::pair<int, bool>, 5> configs{};
        int config_count = 0;
        configs[static_cast<std::size_t>(config_count++)] = {lin_block, false};
        if (tree_block >= 4) {
            std::array<int, 4> tree_cands{};
            std::array<int, 4> tree_buckets{};
            int tc = 0;
            for (const int k : {4, 5, 6, 8}) {
                if (k < 4 || k > tree_block || active_slot_count * k > 32) continue;
                const int b = models::pick_verify_bucket_rows(active_slot_count * k);
                if (tc > 0 && tree_buckets[static_cast<std::size_t>(tc - 1)] == b) {
                    tree_cands[static_cast<std::size_t>(tc - 1)] = k;
                } else if (tc == 0 || tree_cands[static_cast<std::size_t>(tc - 1)] != k) {
                    tree_cands[static_cast<std::size_t>(tc)] = k;
                    tree_buckets[static_cast<std::size_t>(tc)] = b;
                    ++tc;
                }
            }
            for (int i = 0; i < tc; ++i) {
                configs[static_cast<std::size_t>(config_count++)] = {
                    tree_cands[static_cast<std::size_t>(i)], true};
            }
        }
        for (int ci = 0; ci < config_count; ++ci) {
            const auto [block_tokens, is_tree] = configs[static_cast<std::size_t>(ci)];
            if (clamped) break;
            if (block_tokens < 2 || active_slot_count * block_tokens > k_max_batch_draft_rows) {
                continue;
            }
            bool need_any_tier = false;
            for (int tier = 0; tier < tier_count; ++tier) {
                if (!batch_draft_graphs_.contains(
                        BatchGraphKey{active_slot_count, block_tokens, tier, is_tree})) {
                    need_any_tier = true;
                    break;
                }
            }
            if (!need_any_tier) continue;

            BatchDeviceInputs& host_in = host_params->in;
            host_in = {};
            host_in.num_slots = active_slot_count;
            host_in.block_size = block_tokens;
            for (int batch_idx = 0; batch_idx < active_slot_count; ++batch_idx) {
                host_in.anchor_tokens[batch_idx] = cfg_.mask_token_id;
                host_in.prefix_lens[batch_idx] = 0;
                host_in.temperatures[batch_idx] = 0.0f;
                host_in.rng_seeds[batch_idx] = 0;
                host_in.rng_counters[batch_idx] = 0;
                host_in.has_gumbel[batch_idx] = 0;
                for (int pos = 0; pos < block_tokens; ++pos) {
                    host_in.block_ids[batch_idx * block_tokens + pos] = cfg_.mask_token_id;
                }
                for (int layer = 0; layer < cfg_.num_layers; ++layer) {
                    host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(batch_idx, layer);
                    host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(batch_idx, layer);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_in, sizeof(BatchDeviceInputs),
                                       cudaMemcpyHostToDevice, stream));

            for (int tier = 0; tier < tier_count; ++tier) {
                const BatchGraphKey key{active_slot_count, block_tokens, tier, is_tree};
                if (batch_draft_graphs_.contains(key)) continue;
                if (!has_warm_headroom()) {
                    clamped = true;
                    break;
                }
                auto run_pass = [&]() {
                    nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
                    run_draft_pass(ctx, tier, is_tree, active_slot_count, block_tokens);
                };
                run_pass();
                cuda::sync_setup(stream);
                const auto replay = model::capture_only(batch_draft_graphs_, key, stream, run_pass);
                if (replay.status == model::GraphReplay::fallback) {
                    perf::state().note("graph_warm_capture_failed",
                                       replay.error ? replay.error : "dflash2: boot capture fallback");
                }
                warmed_any = true;
            }
        }
    }

    if (warmed_any) {
        CUDA_CHECK(cudaMemsetAsync(batch_params_dev_, 0, sizeof(BatchDeviceParams), stream));
        cuda::sync_setup(stream);
    }

    if (!clamped && ctx_kv_proj_dev_ != nullptr && commit_taps_stage_dev_ != nullptr) {
        const int stage_rows = std::min(ctx_kv_proj_max_rows_, k_max_batch_draft_rows);
        const std::size_t stage_bytes = static_cast<std::size_t>(stage_rows) *
                                        static_cast<std::size_t>(cfg_.num_taps()) *
                                        static_cast<std::size_t>(cfg_.hidden_size) *
                                        sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemsetAsync(commit_taps_stage_dev_, 0, stage_bytes, stream));
        if (batch_params_dev_ != nullptr && cfg_.num_layers <= k_max_batch_layers) {
            CUDA_CHECK(cudaMemsetAsync(batch_params_dev_->commit_rings, 0,
                                       sizeof(batch_params_dev_->commit_rings), stream));
        }
        for (bool include_proj : {false, true}) {
            for (int b : {4, 8, 12, 16, 20, 24, 32, 48}) {
                if (b > stage_rows) break;
                const BatchCommitGraphKey key{b, include_proj};
                if (batch_commit_graphs_.contains(key)) continue;
                if (!has_warm_headroom()) break;
                auto run_commit_graph = [&]() {
                    if (include_proj) {
                        nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
                        run_commit_proj(ctx, commit_taps_stage_dev_, b);
                    }
                    if (batch_params_dev_ != nullptr && cfg_.num_layers <= k_max_batch_layers) {
                        for (int l = 0; l < cfg_.num_layers; ++l) {
                            const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
                            const __nv_bfloat16* kv =
                                ctx_kv_proj_dev_ +
                                static_cast<std::size_t>(l) *
                                    static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                            kernels::fused_kv_norm_rope_store_dev(
                                kv, ly.k_norm.weight, &batch_params_dev_->commit_rings[l], b,
                                cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps,
                                cfg_.rope_theta, ring_slots_, stream);
                        }
                    }
                };
                if (include_proj) {
                    run_commit_graph();
                    cuda::sync_setup(stream);
                }
                const auto replay =
                    model::capture_only(batch_commit_graphs_, key, stream, run_commit_graph);
                if (replay.status == model::GraphReplay::fallback) {
                    perf::state().note("graph_warm_capture_failed",
                                       replay.error ? replay.error
                                                    : "dflash2: batch commit graph capture fallback");
                }
            }
        }
    }
}

void DFlash2::reset_slot(int32_t slot_id, Stream stream) {
    last_stream_ = stream;
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    if (slot_id < 0 || slot_id >= slot_count_) return;
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        batch_draft_done_.wait(stream);
    }
    if (slot_id == 0) {
        reset(stream);
        return;
    }
    extra_kv_rings_[static_cast<std::size_t>(slot_id - 1)].zero_async(stream);
}

void DFlash2::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    last_stream_ = stream;
    if (slot_id == 0) length_ = std::max(0, prefix_tokens);
}

void DFlash2::observe_slot(int32_t slot_id, int start_token_pos, std::span<const int32_t> tokens,
                           const uint16_t* taps_bf16_dev, Stream stream) {
    last_stream_ = stream;
    if (slot_id < 0 || slot_id >= slot_count_ || tokens.empty() || taps_bf16_dev == nullptr) return;
    if (slot_id == 0) {
        note_prompt(tokens, taps_bf16_dev, start_token_pos, stream);
        return;
    }
    observe_tokens(tokens);
    const int total_rows = static_cast<int>(tokens.size());
    const int skip_rows = total_rows > ring_slots_ ? (total_rows - ring_slots_) : 0;
    const std::size_t tap_stride_elems =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
    const auto* taps_base = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    for (int row_offset = skip_rows; row_offset < total_rows; row_offset += k_ctx_chunk_rows) {
        const int chunk_rows = std::min(k_ctx_chunk_rows, total_rows - row_offset);
        const BatchCommitSegment segment{
            slot_id, 0, chunk_rows, static_cast<int64_t>(start_token_pos + row_offset)};
        nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_commit(ctx, taps_base + static_cast<std::size_t>(row_offset) * tap_stride_elems,
                   chunk_rows, &segment, 1);
    }
}

void DFlash2::observe_slots(std::span<const draft::ObserveSlot> slots,
                            std::span<const int32_t> accepted_token_ids,
                            const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                            Stream stream) {
    last_stream_ = stream;
    const uint16_t* const preproj_taps = preprojected_taps_dev_;
    const int preproj_rows = preprojected_rows_;
    preprojected_taps_dev_ = nullptr;
    preprojected_rows_ = 0;
    preprojected_row_index_count_ = 0;
    if (slots.empty() || taps_bf16_dev == nullptr || tap_row_stride_elems <= 0) return;

    const int tap_cols = cfg_.num_taps() * cfg_.hidden_size;
    std::array<BatchCommitSegment, k_max_batch_draft_slots> segments{};
    std::array<BatchCommitSegment, k_max_batch_draft_slots> sparse_segments{};
    std::array<int, k_max_batch_draft_slots> source_row_offsets{};
    std::array<uint8_t, k_max_batch_draft_slots> seg_has_tree{};
    std::array<std::array<int8_t, seppia::kernels::k_max_tree_nodes>, k_max_batch_draft_slots>
        seg_tree_paths{};
    int segment_count = 0;
    int total_rows = 0;
    int max_row_end = 0;
    bool is_contiguous = (tap_row_stride_elems == tap_cols);
    bool overflow = false;

    for (const draft::ObserveSlot& slot : slots) {
        if (slot.slot_id < 0 || slot.slot_id >= slot_count_ || slot.accepted_tokens <= 0) continue;
        const auto row_offset = static_cast<std::size_t>(slot.offset_rows);
        const auto token_count = static_cast<std::size_t>(slot.accepted_tokens);
        if (row_offset + token_count > accepted_token_ids.size()) continue;
        if (segment_count >= k_max_batch_draft_slots) {
            overflow = true;
            break;
        }
        if (slot.offset_rows != total_rows) is_contiguous = false;
        const int64_t commit_start = static_cast<int64_t>(std::max(0, slot.start_pos - 1));
        const auto seg_u = static_cast<std::size_t>(segment_count);
        segments[seg_u] =
            BatchCommitSegment{slot.slot_id, total_rows, slot.accepted_tokens, commit_start};
        sparse_segments[seg_u] =
            BatchCommitSegment{slot.slot_id, slot.offset_rows, slot.accepted_tokens, commit_start};
        source_row_offsets[seg_u] = slot.offset_rows;
        int slot_max_end = slot.offset_rows + slot.accepted_tokens;
        if (slot.has_tree_path && slot.accepted_tokens <= seppia::kernels::k_max_tree_nodes) {
            bool non_contig = false;
            for (int j = 0; j < slot.accepted_tokens; ++j) {
                const int8_t p = slot.tree_path[static_cast<std::size_t>(j)];
                sparse_segments[seg_u].tree_path[j] = p;
                seg_tree_paths[seg_u][static_cast<std::size_t>(j)] = p;
                if (static_cast<int>(p) != j) non_contig = true;
                slot_max_end = std::max(slot_max_end, slot.offset_rows + static_cast<int>(p) + 1);
            }
            if (non_contig) {
                sparse_segments[seg_u].has_tree_path = 1u;
                seg_has_tree[seg_u] = 1u;
                is_contiguous = false;
            }
        }
        total_rows += slot.accepted_tokens;
        max_row_end = std::max(max_row_end, slot_max_end);
        ++segment_count;
    }
    if (segment_count == 0 || total_rows == 0) return;

    auto run_graphed_commit_store =
        [&](const std::array<BatchCommitSegment, k_max_batch_draft_slots>& segs, int rows,
            bool include_proj) -> bool {
        if (!use_cuda_graphs_ || batch_params_dev_ == nullptr ||
            batch_io_pinned_.data() == nullptr || cfg_.num_layers > k_max_batch_layers ||
            ctx_kv_proj_dev_ == nullptr || rows > ctx_kv_proj_max_rows_ ||
            rows > k_max_batch_draft_rows) {
            return false;
        }
        auto* host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
        for (int l = 0; l < cfg_.num_layers; ++l) {
            BatchCommitRings& rings = host_params->commit_rings[l];
            rings.segment_count = segment_count;
            for (int i = 0; i < segment_count; ++i) {
                rings.segments[i] = segs[static_cast<std::size_t>(i)];
                rings.k_rings[i] = slot_layer_k_ring(rings.segments[i].slot_id, l);
                rings.v_rings[i] = slot_layer_v_ring(rings.segments[i].slot_id, l);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            batch_params_dev_->commit_rings, host_params->commit_rings,
            static_cast<std::size_t>(cfg_.num_layers) * sizeof(BatchCommitRings),
            cudaMemcpyHostToDevice, stream));
        const int row_bucket = pick_commit_proj_bucket(
            rows, std::min(ctx_kv_proj_max_rows_, k_max_batch_draft_rows));
        auto emit_commit = [&]() {
            if (include_proj) {
                nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
                run_commit_proj(ctx, commit_taps_stage_dev_, row_bucket);
            }
            for (int l = 0; l < cfg_.num_layers; ++l) {
                const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
                const __nv_bfloat16* kv =
                    ctx_kv_proj_dev_ +
                    static_cast<std::size_t>(l) *
                        static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
                kernels::fused_kv_norm_rope_store_dev(
                    kv, ly.k_norm.weight, &batch_params_dev_->commit_rings[l], row_bucket,
                    cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps, cfg_.rope_theta,
                    ring_slots_, stream);
            }
        };
        const BatchCommitGraphKey key{row_bucket, include_proj};
        const auto replay =
            model::capture_or_replay(batch_commit_graphs_, key, stream, emit_commit);
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("dflash2_batch_commit_graph_fallback",
                               replay.error ? replay.error : "capture_fallback");
            emit_commit();
        }
        return true;
    };

    if (!overflow && preproj_taps == taps_bf16_dev && preproj_rows >= max_row_end &&
        max_row_end > 0 && ctx_kv_proj_dev_ != nullptr) {
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const BatchCommitSegment& segment = sparse_segments[static_cast<std::size_t>(seg_idx)];
            observe_tokens(accepted_token_ids.subspan(
                static_cast<std::size_t>(segment.row_offset),
                static_cast<std::size_t>(segment.row_count)));
            if (segment.slot_id == 0) {
                length_ = static_cast<int>(segment.start_pos) + segment.row_count;
            }
        }
        if (run_graphed_commit_store(sparse_segments, max_row_end, false)) return;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
            BatchCommitRings rings{};
            rings.segment_count = segment_count;
            for (int i = 0; i < segment_count; ++i) {
                rings.segments[i] = sparse_segments[static_cast<std::size_t>(i)];
                rings.k_rings[i] = slot_layer_k_ring(rings.segments[i].slot_id, l);
                rings.v_rings[i] = slot_layer_v_ring(rings.segments[i].slot_id, l);
            }
            const __nv_bfloat16* kv =
                ctx_kv_proj_dev_ +
                static_cast<std::size_t>(l) *
                    static_cast<std::size_t>(ctx_kv_proj_layer_stride_elems_);
            kernels::fused_kv_norm_rope_store(kv, ly.k_norm.weight, rings, max_row_end,
                                              cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps,
                                              cfg_.rope_theta, ring_slots_, stream);
        }
        return;
    }

    const int stage_rows = std::max(cfg_.block_size, k_max_batch_draft_rows);
    const bool can_pack =
        !overflow && total_rows <= k_ctx_chunk_rows &&
        (is_contiguous || (total_rows <= stage_rows && commit_taps_stage_dev_ != nullptr));
    if (!can_pack) {
        for (const draft::ObserveSlot& slot : slots) {
            if (slot.slot_id < 0 || slot.slot_id >= slot_count_ || slot.accepted_tokens <= 0) {
                continue;
            }
            const auto row_offset = static_cast<std::size_t>(slot.offset_rows);
            const auto token_count = static_cast<std::size_t>(slot.accepted_tokens);
            if (row_offset + token_count > accepted_token_ids.size()) continue;
            const uint16_t* slot_taps =
                taps_bf16_dev + static_cast<int64_t>(slot.offset_rows) * tap_row_stride_elems;
            observe_slot(slot.slot_id, std::max(0, slot.start_pos - 1),
                         accepted_token_ids.subspan(row_offset, token_count), slot_taps, stream);
        }
        return;
    }

    for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
        const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
        observe_tokens(accepted_token_ids.subspan(
            static_cast<std::size_t>(source_row_offsets[static_cast<std::size_t>(seg_idx)]),
            static_cast<std::size_t>(segment.row_count)));
    }

    const __nv_bfloat16* commit_ptr = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    if (!is_contiguous) {
        const auto* src_taps = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
        const std::size_t row_bytes = static_cast<std::size_t>(tap_cols) * sizeof(__nv_bfloat16);
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const auto seg_u = static_cast<std::size_t>(seg_idx);
            const BatchCommitSegment& segment = segments[seg_u];
            const int src_row = source_row_offsets[seg_u];
            __nv_bfloat16* dst_ptr = commit_taps_stage_dev_ +
                                     static_cast<std::size_t>(segment.row_offset) *
                                         static_cast<std::size_t>(tap_cols);
            if (seg_has_tree[seg_u] != 0u) {
                for (int j = 0; j < segment.row_count; ++j) {
                    const int s_row =
                        src_row + static_cast<int>(seg_tree_paths[seg_u][static_cast<std::size_t>(j)]);
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst_ptr + static_cast<std::size_t>(j) * static_cast<std::size_t>(tap_cols),
                        src_taps + static_cast<std::size_t>(s_row) *
                                       static_cast<std::size_t>(tap_row_stride_elems),
                        row_bytes, cudaMemcpyDeviceToDevice, stream));
                }
            } else if (tap_row_stride_elems == tap_cols) {
                CUDA_CHECK(cudaMemcpyAsync(
                    dst_ptr,
                    src_taps + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(tap_cols),
                    static_cast<std::size_t>(segment.row_count) * row_bytes,
                    cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    dst_ptr, row_bytes,
                    src_taps + static_cast<std::size_t>(src_row) *
                                   static_cast<std::size_t>(tap_row_stride_elems),
                    static_cast<std::size_t>(tap_row_stride_elems) * sizeof(__nv_bfloat16),
                    row_bytes, static_cast<std::size_t>(segment.row_count),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        commit_ptr = commit_taps_stage_dev_;
    }

    if (segment_count == 1 && segments[0].slot_id == 0 && total_rows <= cfg_.block_size &&
        total_rows <= ring_slots_ && use_cuda_graphs_ && graph_ready_) {
        if (commit_ptr != commit_taps_stage_dev_) {
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_, commit_ptr,
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(tap_cols) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }
        kernels::set_commit_pos(params_dev_, segments[0].start_pos, stream);
        commit_graphs_[static_cast<std::size_t>(total_rows - 1)].launch(stream);
        length_ = static_cast<int>(segments[0].start_pos) + total_rows;
        return;
    }

    if (use_cuda_graphs_ && ctx_kv_proj_dev_ != nullptr && commit_taps_stage_dev_ != nullptr &&
        total_rows <= ctx_kv_proj_max_rows_ && total_rows <= k_max_batch_draft_rows) {
        if (commit_ptr != commit_taps_stage_dev_) {
            CUDA_CHECK(cudaMemcpyAsync(
                commit_taps_stage_dev_, commit_ptr,
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(tap_cols) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }
        if (!run_graphed_commit_store(segments, total_rows, true)) {
            nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_commit(ctx, commit_taps_stage_dev_, total_rows, segments.data(), segment_count);
        }
        for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
            const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
            if (segment.slot_id == 0) {
                length_ = static_cast<int>(segment.start_pos) + segment.row_count;
            }
        }
        return;
    }

    nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
    run_commit(ctx, commit_ptr, total_rows, segments.data(), segment_count);
    for (int seg_idx = 0; seg_idx < segment_count; ++seg_idx) {
        const BatchCommitSegment& segment = segments[static_cast<std::size_t>(seg_idx)];
        if (segment.slot_id == 0) length_ = static_cast<int>(segment.start_pos) + segment.row_count;
    }
}

draft::BatchProposeHandle DFlash2::propose_slots_begin(draft::Source source,
                                                       std::span<const draft::ProposeSlot> slots,
                                                       int verify_row_cap, Stream stream) {
    last_stream_ = stream;
    if (batch_pending_slots_ > 0 && batch_draft_done_) {
        cuda::sync_download(batch_draft_done_);
    }
    batch_pending_slots_ = 0;
    if (source != draft::Source::neural || slots.empty() || cfg_.num_layers > k_max_batch_layers) {
        return {};
    }
    if (batch_io_pinned_.data() == nullptr || !batch_draft_done_) {
        init_slots(slot_count_, 0, stream);
    }

    std::array<int, k_max_batch_draft_slots> valid_indices{};
    int active_slot_count = 0;
    for (std::size_t i = 0; i < slots.size() && active_slot_count < k_max_batch_draft_slots; ++i) {
        const draft::ProposeSlot& req = slots[i];
        if (req.slot_id < 0 || req.slot_id >= slot_count_ || req.max_draft_tokens <= 0) continue;
        valid_indices[static_cast<std::size_t>(active_slot_count++)] = static_cast<int>(i);
    }
    if (active_slot_count == 0) return {};

    std::sort(valid_indices.begin(), valid_indices.begin() + active_slot_count,
              [&](int lhs, int rhs) {
                  return slots[static_cast<std::size_t>(lhs)].slot_id <
                         slots[static_cast<std::size_t>(rhs)].slot_id;
              });

    const int exec_slots = bucket_batch_slots(active_slot_count, slot_count_);
    bool want_tree = supports_tree_mode() && exec_slots <= seppia::kernels::k_max_batch_tree_slots;
    int min_req_nodes = std::min(seppia::kernels::k_max_tree_nodes, cfg_.block_size);
    for (int batch_idx = 0; want_tree && batch_idx < active_slot_count; ++batch_idx) {
        const draft::ProposeSlot& req =
            slots[static_cast<std::size_t>(valid_indices[static_cast<std::size_t>(batch_idx)])];
        if (!req.want_tree) {
            want_tree = false;
            break;
        }
        min_req_nodes = std::min(min_req_nodes, req.max_draft_tokens + 1);
    }
    if (want_tree && (min_req_nodes < 4 || exec_slots * min_req_nodes > k_max_batch_draft_rows)) {
        want_tree = false;
    }
    const int block_tokens =
        want_tree ? min_req_nodes : batch_block_size(exec_slots, verify_row_cap, cfg_.block_size);
    auto* host_params = reinterpret_cast<BatchDeviceParams*>(batch_io_pinned_.data());
    BatchDeviceInputs& host_in = host_params->in;
    host_in.num_slots = exec_slots;
    host_in.block_size = block_tokens;

    for (int batch_idx = 0; batch_idx < active_slot_count; ++batch_idx) {
        const int request_idx = valid_indices[static_cast<std::size_t>(batch_idx)];
        const draft::ProposeSlot& req = slots[static_cast<std::size_t>(request_idx)];
        const int32_t safe_anchor = draft::sanitize_token_id(req.anchor_token_id, cfg_.mask_token_id);
        const std::array<int32_t, 1> anchor_token_arr{safe_anchor};
        observe_tokens(anchor_token_arr);

        host_in.anchor_tokens[batch_idx] = safe_anchor;
        host_in.prefix_lens[batch_idx] = static_cast<int64_t>(req.token_pos);
        const bool use_gumbel = req.has_gumbel_coupling && (req.temperature > 0.0f);
        host_in.temperatures[batch_idx] =
            use_gumbel ? req.temperature
                       : (req.temperature > 0.0f ? (req.temperature * k_draft_temp_scale) : 0.0f);
        host_in.rng_seeds[batch_idx] = req.rng_seed;
        host_in.rng_counters[batch_idx] = req.rng_counter;
        host_in.has_gumbel[batch_idx] = use_gumbel ? uint8_t{1} : uint8_t{0};
        host_in.block_ids[batch_idx * block_tokens] = safe_anchor;
        for (int pos = 1; pos < block_tokens; ++pos) {
            host_in.block_ids[batch_idx * block_tokens + pos] = cfg_.mask_token_id;
        }
        for (int layer = 0; layer < cfg_.num_layers; ++layer) {
            host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(req.slot_id, layer);
            host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(req.slot_id, layer);
        }
        batch_request_indices_[static_cast<std::size_t>(batch_idx)] = request_idx;
        batch_max_draft_tokens_[static_cast<std::size_t>(batch_idx)] =
            std::min({req.max_draft_tokens, max_tokens_, block_tokens - 1});
    }
    for (int batch_idx = active_slot_count; batch_idx < exec_slots; ++batch_idx) {
        host_in.anchor_tokens[batch_idx] = cfg_.mask_token_id;
        host_in.prefix_lens[batch_idx] = 0;
        host_in.temperatures[batch_idx] = 0.0f;
        host_in.rng_seeds[batch_idx] = 0;
        host_in.rng_counters[batch_idx] = 0;
        host_in.has_gumbel[batch_idx] = 0;
        for (int pos = 0; pos < block_tokens; ++pos) {
            host_in.block_ids[batch_idx * block_tokens + pos] = cfg_.mask_token_id;
        }
        for (int layer = 0; layer < cfg_.num_layers; ++layer) {
            host_in.k_rings[layer][batch_idx] = slot_layer_k_ring(0, layer);
            host_in.v_rings[layer][batch_idx] = slot_layer_v_ring(0, layer);
        }
    }

    if (embed_on_host_) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const auto* embed_base = static_cast<const std::byte*>(shared_.embed.data);
        const auto* mask_row = embed_base + static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        const int total_rows = exec_slots * block_tokens;
        auto* host_stage = batch_embed_host_stage_.data();
        if (host_stage != nullptr && total_rows <= k_max_batch_draft_rows) {
            const bool need_mask_fill = (staged_embed_block_tokens_ != block_tokens ||
                                         staged_embed_slot_count_ < exec_slots);
            for (int batch_idx = 0; batch_idx < exec_slots; ++batch_idx) {
                const int row_base = batch_idx * block_tokens;
                const std::byte* anchor_row =
                    embed_base +
                    static_cast<std::size_t>(host_in.anchor_tokens[batch_idx]) * row_bytes;
                std::memcpy(host_stage + static_cast<std::size_t>(row_base) * row_bytes, anchor_row,
                            row_bytes);
                if (need_mask_fill) {
                    for (int pos = 1; pos < block_tokens; ++pos) {
                        std::memcpy(host_stage + static_cast<std::size_t>(row_base + pos) * row_bytes,
                                    mask_row, row_bytes);
                    }
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(embed_stage_dev_, host_stage,
                                       static_cast<std::size_t>(total_rows) * row_bytes,
                                       cudaMemcpyHostToDevice, stream));
        } else {
            if (staged_embed_block_tokens_ != block_tokens) reset_staged_embed_anchors(stream);
            auto* dst_base = reinterpret_cast<std::byte*>(embed_stage_dev_);
            for (int batch_idx = 0; batch_idx < exec_slots; ++batch_idx) {
                const std::byte* anchor_row =
                    embed_base +
                    static_cast<std::size_t>(host_in.anchor_tokens[batch_idx]) * row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(
                    dst_base + static_cast<std::size_t>(batch_idx * block_tokens) * row_bytes,
                    anchor_row, row_bytes, cudaMemcpyHostToDevice, stream));
            }
        }
        staged_embed_block_tokens_ = block_tokens;
        staged_embed_slot_count_ = exec_slots;
    }

    sync_active_shortlist(stream);
    CUDA_CHECK(cudaMemcpyAsync(&batch_params_dev_->in, &host_in, sizeof(BatchDeviceInputs),
                               cudaMemcpyHostToDevice, stream));

    auto run_pass = [&]() {
        nn::Ctx ctx = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_draft_pass(ctx, active_tier_, want_tree, exec_slots, block_tokens);
    };
    if (use_cuda_graphs_) {
        kernels::prewarm_topk_attributes();
        const BatchGraphKey key{exec_slots, block_tokens, active_tier_, want_tree};
        const auto replay = model::capture_or_replay(batch_draft_graphs_, key, stream, run_pass);
        if (replay.status == model::GraphReplay::fallback) {
            perf::state().note("dflash2_batch_graph_fallback",
                               replay.error ? replay.error : "capture_fallback");
            run_pass();
        }
    } else {
        run_pass();
    }

    CUDA_CHECK(cudaMemcpyAsync(&host_params->out, &batch_params_dev_->out,
                               sizeof(BatchDeviceOutputs), cudaMemcpyDeviceToHost, stream));
    batch_draft_done_.record(stream);
    batch_pending_slots_ = active_slot_count;
    draft::BatchProposeHandle handle{};
    handle.slot_count = active_slot_count;
    handle.max_draft_tokens = block_tokens - 1;
    handle.pending = true;
    handle.has_slot_trees = want_tree;
    handle.tree_nodes = want_tree ? block_tokens : 0;
    handle.draft_tokens_dev = batch_params_dev_->out.draft_tokens;
    handle.slot_trees_dev = want_tree ? batch_params_dev_->out.slot_trees : nullptr;
    handle.draft_stride_tokens = k_max_block_size;
    handle.request_to_batch_idx.fill(-1);
    for (int batch_idx = 0; batch_idx < active_slot_count; ++batch_idx) {
        const int req_idx = batch_request_indices_[static_cast<std::size_t>(batch_idx)];
        if (req_idx >= 0 && req_idx < draft::k_max_handle_slots) {
            handle.request_to_batch_idx[static_cast<std::size_t>(req_idx)] =
                static_cast<int8_t>(batch_idx);
        }
    }
    return handle;
}

void DFlash2::consume_pending_device_draft(const draft::BatchProposeHandle& handle, Stream stream) {
    (void)stream;
    if (!handle.pending) return;
    batch_pending_slots_ = 0;
}

void DFlash2::propose_slots_end(const draft::BatchProposeHandle& handle,
                                std::span<int32_t> out_tokens, std::span<float> out_confs,
                                std::span<int32_t> out_counts, int slot_stride_tokens,
                                Stream stream) {
    (void)stream;
    std::fill(out_counts.begin(), out_counts.end(), 0);
    if (!handle.pending || batch_pending_slots_ <= 0 || slot_stride_tokens <= 0) return;

    cuda::sync_download(batch_draft_done_);
    const BatchDeviceOutputs& host_out =
        reinterpret_cast<const BatchDeviceParams*>(batch_io_pinned_.data())->out;
    for (int batch_idx = 0; batch_idx < batch_pending_slots_; ++batch_idx) {
        const auto request_idx =
            static_cast<std::size_t>(batch_request_indices_[static_cast<std::size_t>(batch_idx)]);
        if (request_idx >= out_counts.size()) continue;
        const int copy_tokens = std::clamp(
            host_out.draft_counts[batch_idx], 0,
            std::min(batch_max_draft_tokens_[static_cast<std::size_t>(batch_idx)],
                     slot_stride_tokens));
        if (copy_tokens <= 0) continue;
        const std::size_t dst_offset = request_idx * static_cast<std::size_t>(slot_stride_tokens);
        const int32_t* draft_tokens = host_out.draft_tokens + batch_idx * k_max_block_size;
        const float* draft_confs = host_out.draft_confidences + batch_idx * k_max_block_size;
        for (int tok_idx = 0; tok_idx < copy_tokens; ++tok_idx) {
            const std::size_t dst_idx = dst_offset + static_cast<std::size_t>(tok_idx);
            if (dst_idx < out_tokens.size()) out_tokens[dst_idx] = draft_tokens[tok_idx];
            if (dst_idx < out_confs.size()) out_confs[dst_idx] = draft_confs[tok_idx];
        }
        out_counts[request_idx] = copy_tokens;
    }
    batch_pending_slots_ = 0;
}

}
