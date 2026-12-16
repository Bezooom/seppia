#include "models/deepseek/state.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/sparse_indexer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace seppia::models::deepseek {
namespace {

kernels::attn::mla::LatentKvFormat resolve_kv_fmt(kv::Format req, bool& noted) {
    if (req == kv::Format::bf16) return kernels::attn::mla::LatentKvFormat::fp16;
    if (req != kv::Format::fp8 && req != kv::Format::fp4 && !noted) {
        perf::state().note("kv_format_fallback", "unsupported KV preset clamped to fp8_fp4");
        noted = true;
    }
    return kernels::attn::mla::LatentKvFormat::fp8_fp4;
}

}  // namespace

RuntimeState::RuntimeState(const ModelConfig& c, const Schedule& sched, kv::Format req_fmt,
                           int ctx_tokens, int max_b, std::size_t scratch_bytes,
                           Stream main_st)
    : cfg(c),
      schedule(sched),
      max_ctx(ctx_tokens),
      max_batch(max_b),
      ring_slots(k_window_ring_slots),
      scratch(scratch_bytes),
      main_stream(main_st) {
    kv_fmt = resolve_kv_fmt(req_fmt, kv_fallback_noted);
    SEPPIA_CHECK(ctx_tokens > 0 && max_batch > 0, "deepseek::RuntimeState: invalid dims");
    side_stream = cuda::OwnedStream::create();
    fork_ev = cuda::Event::create();
    join_ev = cuda::Event::create();
    shared_fork_ev = cuda::Event::create();
    engram_copy_stream = cuda::OwnedStream::create();
    engram_ready_ev[0] = cuda::Event::create();
    engram_ready_ev[1] = cuda::Event::create();

    const std::size_t win_row_b = kernels::attn::mla::window_row_bytes(kv_fmt);
    const std::size_t win_bytes = static_cast<std::size_t>(ring_slots) * win_row_b;
    window_rings.resize(static_cast<std::size_t>(cfg.num_layers));
    for (auto& buf : window_rings) {
        buf = cuda::DeviceBuffer(win_bytes);
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0, win_bytes, main_stream));
    }
    draft_win_backup = cuda::DeviceBuffer(static_cast<std::size_t>(cfg.num_layers) *
                                          static_cast<std::size_t>(max_batch) * win_row_b);

    const std::size_t comp_rbytes = kernels::attn::mla::compressed_row_bytes(kv_fmt);
    const std::size_t idx_rbytes = kernels::attn::sparse_indexer::row_bytes(kv_fmt);
    int max_comp_any = 1;
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (!schedule.is_kv_source(l)) continue;
        KvSourceCache src{};
        src.layer_id = l;
        src.ratio = schedule.compress_ratio_of(l);
        src.max_comp_rows = std::max(1, (max_ctx + src.ratio - 1) / src.ratio);
        max_comp_any = std::max(max_comp_any, src.max_comp_rows);
        src.compressed_kv = cuda::DeviceBuffer(static_cast<std::size_t>(src.max_comp_rows) * comp_rbytes);
        src.indexer_k = cuda::DeviceBuffer(static_cast<std::size_t>(src.max_comp_rows) * idx_rbytes);
        src.state_kv = cuda::DeviceBuffer(static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.state_score = cuda::DeviceBuffer(static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.state_valid = cuda::DeviceBuffer(sizeof(int32_t));
        src.scratch_kv = cuda::DeviceBuffer(static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.scratch_score = cuda::DeviceBuffer(static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.scratch_valid = cuda::DeviceBuffer(sizeof(int32_t));
        src.verify_hist_kv = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) *
                                                static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.verify_hist_score = cuda::DeviceBuffer(
            static_cast<std::size_t>(max_batch) * static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.verify_hist_cap = max_batch;
        src.compress_len_dev = cuda::DeviceBuffer(sizeof(int32_t));
        src.post_compress_len_dev = cuda::DeviceBuffer(sizeof(int32_t));
        src.comp_pos_i64_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) * sizeof(int64_t));
        kv_sources.push_back(std::move(src));
    }

    const int block_sz = cfg.candidate_block_size > 0 ? cfg.candidate_block_size : k_candidate_block_size;
    l20_block_mask_stride = std::max(1, (max_comp_any + block_sz - 1) / block_sz);
    l20_block_mask_dev = cuda::DeviceBuffer(static_cast<std::size_t>(std::max(max_batch, 256)) *
                                            static_cast<std::size_t>(l20_block_mask_stride));
    CUDA_CHECK(cudaMemsetAsync(l20_block_mask_dev.data(), 1, l20_block_mask_dev.bytes(), main_stream));

    const int hc = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    carry_x_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) *
                                     static_cast<std::size_t>(hc) *
                                     static_cast<std::size_t>(cfg.hidden) * sizeof(uint16_t));
    carry_pre_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) *
                                       static_cast<std::size_t>(hc) * sizeof(float));

    const std::size_t nvme_idx_elems = static_cast<std::size_t>(256) *
                                       static_cast<std::size_t>(std::max(1, cfg.top_k));
    const std::size_t nvme_idx_bytes = nvme_idx_elems * sizeof(int32_t);
    nvme_slot_idx_dev = cuda::DeviceBuffer(nvme_idx_bytes);
    if (auto p = cuda::try_pin(nvme_idx_bytes); p.has_value()) {
        host_top_idx_pinned = std::move(*p);
    }
    if (auto p = cuda::try_pin(nvme_idx_bytes); p.has_value()) {
        host_slot_idx_pinned = std::move(*p);
    }

    engram_stages.resize(schedule.engram_layer_ids.size());
    pos_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) * sizeof(int32_t));
    pos_i64_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) * sizeof(int64_t));
    tok_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) * sizeof(int64_t));
    image_mask_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch));
    taps_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) * 3u *
                                  static_cast<std::size_t>(cfg.hidden) * sizeof(uint16_t));
    logits_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) *
                                    static_cast<std::size_t>(cfg.vocab_size) * sizeof(float));
    argmax_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) * sizeof(int32_t));

    reset(main_stream);
}

RuntimeState::~RuntimeState() noexcept {
    engram_worker.shutdown();
    if (main_stream != nullptr) cuda::drain_teardown(main_stream);
    if (side_stream.get() != nullptr) cuda::drain_teardown(side_stream.get());
    if (engram_copy_stream.get() != nullptr) cuda::drain_teardown(engram_copy_stream.get());
}

void RuntimeState::reserve_engram_stages(std::span<const std::size_t> row_bytes_per_table) {
    const std::size_t n = std::min(engram_stages.size(), row_bytes_per_table.size());
    const std::size_t min_tokens = static_cast<std::size_t>(std::max(max_batch, 256));
    for (std::size_t i = 0; i < n; ++i) {
        if (row_bytes_per_table[i] == 0) continue;
        const std::size_t bytes =
            min_tokens * static_cast<std::size_t>(k_engram_total_heads) * row_bytes_per_table[i];
        engram_stages[i].reserve(bytes);
    }
}

void RuntimeState::save_draft_checkpoint(int start_pos, int count, Stream stream) {
    SEPPIA_CHECK(count > 0 && count <= max_batch,
                 "deepseek::save_draft_checkpoint: count out of range");
    draft_ckpt.start_pos = start_pos;
    draft_ckpt.saved_count = count;
    draft_ckpt.saved_recent_tokens = recent_tokens;
    draft_ckpt.saved_compress_lens.resize(kv_sources.size());
    draft_ckpt.active = true;

    const std::size_t win_row_b = kernels::attn::mla::window_row_bytes(kv_fmt);
    auto* bak_base = static_cast<std::byte*>(draft_win_backup.data());
    for (std::size_t l = 0; l < window_rings.size(); ++l) {
        const auto* ring = static_cast<const std::byte*>(window_rings[l].data());
        for (int i = 0; i < count; ++i) {
            const int slot = (start_pos + i) % ring_slots;
            std::byte* dst =
                bak_base + (l * static_cast<std::size_t>(max_batch) + static_cast<std::size_t>(i)) *
                               win_row_b;
            CUDA_CHECK(cudaMemcpyAsync(dst, ring + static_cast<std::size_t>(slot) * win_row_b,
                                       win_row_b, cudaMemcpyDeviceToDevice, stream));
        }
    }

    for (std::size_t i = 0; i < kv_sources.size(); ++i) {
        auto& s = kv_sources[i];
        draft_ckpt.saved_compress_lens[i] = s.compress_len;
        CUDA_CHECK(cudaMemcpyAsync(s.scratch_kv.data(), s.state_kv.data(), s.state_kv.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.scratch_score.data(), s.state_score.data(),
                                   s.state_score.bytes(), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.scratch_valid.data(), s.state_valid.data(),
                                   s.state_valid.bytes(), cudaMemcpyDeviceToDevice, stream));
    }
}

void RuntimeState::rollback_draft_checkpoint(int start_pos, int total_verified, int n_accepted,
                                             Stream stream) {
    SEPPIA_CHECK(draft_ckpt.active && draft_ckpt.start_pos == start_pos &&
                     total_verified <= draft_ckpt.saved_count && n_accepted >= 0 &&
                     n_accepted <= total_verified,
                 "deepseek::rollback_draft_checkpoint: invalid checkpoint state");
    draft_ckpt.active = false;
    if (n_accepted == total_verified) return;

    const std::size_t win_row_b = kernels::attn::mla::window_row_bytes(kv_fmt);
    const auto* bak_base = static_cast<const std::byte*>(draft_win_backup.data());
    for (std::size_t l = 0; l < window_rings.size(); ++l) {
        auto* ring = static_cast<std::byte*>(window_rings[l].data());
        for (int i = n_accepted; i < total_verified; ++i) {
            const int slot = (start_pos + i) % ring_slots;
            const std::byte* src =
                bak_base + (l * static_cast<std::size_t>(max_batch) + static_cast<std::size_t>(i)) *
                               win_row_b;
            CUDA_CHECK(cudaMemcpyAsync(ring + static_cast<std::size_t>(slot) * win_row_b, src,
                                       win_row_b, cudaMemcpyDeviceToDevice, stream));
        }
    }

    static constexpr int32_t k_valid_one = 1;
    const std::size_t dim_bytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
    for (std::size_t i = 0; i < kv_sources.size(); ++i) {
        auto& s = kv_sources[i];
        const int saved_len = draft_ckpt.saved_compress_lens[i];
        if (s.ratio == 1) {
            s.compress_len = saved_len + n_accepted;
            CUDA_CHECK(cudaMemsetAsync(s.state_valid.data(), 0, sizeof(int32_t), stream));
        } else {
            const int prev_valid = start_pos & 1;
            s.compress_len = saved_len + (prev_valid + n_accepted) / 2;
            const int new_valid = (prev_valid + n_accepted) & 1;
            if (new_valid == 0) {
                CUDA_CHECK(cudaMemsetAsync(s.state_valid.data(), 0, sizeof(int32_t), stream));
            } else if (n_accepted == 0) {
                CUDA_CHECK(cudaMemcpyAsync(s.state_kv.data(), s.scratch_kv.data(), dim_bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.state_score.data(), s.scratch_score.data(), dim_bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.state_valid.data(), s.scratch_valid.data(),
                                           sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            } else {
                const std::size_t tok_off =
                    static_cast<std::size_t>(n_accepted - 1) * static_cast<std::size_t>(cfg.head_dim);
                const auto* hk = static_cast<const float*>(s.verify_hist_kv.data()) + tok_off;
                const auto* hs = static_cast<const float*>(s.verify_hist_score.data()) + tok_off;
                CUDA_CHECK(cudaMemcpyAsync(s.state_kv.data(), hk, dim_bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.state_score.data(), hs, dim_bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.state_valid.data(), &k_valid_one, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(s.compress_len_dev.data(), &s.compress_len, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.post_compress_len_dev.data(), &s.compress_len, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }

    recent_tokens = draft_ckpt.saved_recent_tokens;
    pos = start_pos + n_accepted;
}

int32_t* RuntimeState::host_top_idx_buf(std::size_t count) {
    const std::size_t bytes = count * sizeof(int32_t);
    if (host_top_idx_pinned && host_top_idx_pinned.bytes() >= bytes) {
        return reinterpret_cast<int32_t*>(host_top_idx_pinned.data());
    }
    if (host_top_idx_fallback.size() < count) host_top_idx_fallback.resize(count);
    return host_top_idx_fallback.data();
}

int32_t* RuntimeState::host_slot_idx_buf(std::size_t count) {
    const std::size_t bytes = count * sizeof(int32_t);
    if (host_slot_idx_pinned && host_slot_idx_pinned.bytes() >= bytes) {
        return reinterpret_cast<int32_t*>(host_slot_idx_pinned.data());
    }
    if (host_slot_idx_fallback.size() < count) host_slot_idx_fallback.resize(count);
    return host_slot_idx_fallback.data();
}

void RuntimeState::reset(Stream stream) {
    pos = 0;
    recent_tokens.clear();
    for (auto& src : kv_sources) {
        src.compress_len = 0;
        CUDA_CHECK(cudaMemsetAsync(src.state_valid.data(), 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(src.compress_len_dev.data(), 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(src.post_compress_len_dev.data(), 0, sizeof(int32_t), stream));
    }
    graphs.clear();
}

ParkedState RuntimeState::park(Stream stream) {
    ParkedState snap{};
    snap.pos = pos;
    snap.recent_tokens = recent_tokens;
    snap.window_rings.resize(window_rings.size());
    for (std::size_t i = 0; i < window_rings.size(); ++i) {
        snap.window_rings[i].resize(window_rings[i].bytes());
        CUDA_CHECK(cudaMemcpyAsync(snap.window_rings[i].data(), window_rings[i].data(),
                                   window_rings[i].bytes(), cudaMemcpyDeviceToHost, stream));
    }
    snap.sources.resize(kv_sources.size());
    const std::size_t comp_rbytes = kernels::attn::mla::compressed_row_bytes(kv_fmt);
    const std::size_t idx_rbytes = kernels::attn::sparse_indexer::row_bytes(kv_fmt);
    for (std::size_t i = 0; i < kv_sources.size(); ++i) {
        auto& s = kv_sources[i];
        auto& d = snap.sources[i];
        d.compress_len = s.compress_len;
        const std::size_t cb = static_cast<std::size_t>(s.compress_len) * comp_rbytes;
        const std::size_t ib = static_cast<std::size_t>(s.compress_len) * idx_rbytes;
        if (cb > 0) {
            d.compressed_kv.resize(cb);
            CUDA_CHECK(cudaMemcpyAsync(d.compressed_kv.data(), s.compressed_kv.data(), cb,
                                       cudaMemcpyDeviceToHost, stream));
        }
        if (ib > 0) {
            d.indexer_k.resize(ib);
            CUDA_CHECK(cudaMemcpyAsync(d.indexer_k.data(), s.indexer_k.data(), ib,
                                       cudaMemcpyDeviceToHost, stream));
        }
        d.state_kv.resize(s.state_kv.bytes());
        d.state_score.resize(s.state_score.bytes());
        d.state_valid.resize(s.state_valid.bytes());
        CUDA_CHECK(cudaMemcpyAsync(d.state_kv.data(), s.state_kv.data(), d.state_kv.size(),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(d.state_score.data(), s.state_score.data(), d.state_score.size(),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(d.state_valid.data(), s.state_valid.data(), d.state_valid.size(),
                                   cudaMemcpyDeviceToHost, stream));
    }
    cuda::sync_download(stream);
    return snap;
}

void RuntimeState::restore(const ParkedState& snap, Stream stream) {
    SEPPIA_CHECK(snap.window_rings.size() == window_rings.size() &&
                     snap.sources.size() == kv_sources.size(),
                 "deepseek::restore: snapshot shape mismatch");
    pos = snap.pos;
    recent_tokens = snap.recent_tokens;
    for (std::size_t i = 0; i < window_rings.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(window_rings[i].data(), snap.window_rings[i].data(),
                                   snap.window_rings[i].size(), cudaMemcpyHostToDevice, stream));
    }
    for (std::size_t i = 0; i < kv_sources.size(); ++i) {
        auto& s = kv_sources[i];
        const auto& d = snap.sources[i];
        s.compress_len = d.compress_len;
        if (!d.compressed_kv.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(s.compressed_kv.data(), d.compressed_kv.data(),
                                       d.compressed_kv.size(), cudaMemcpyHostToDevice, stream));
        }
        if (!d.indexer_k.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(s.indexer_k.data(), d.indexer_k.data(), d.indexer_k.size(),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(s.state_kv.data(), d.state_kv.data(), d.state_kv.size(),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.state_score.data(), d.state_score.data(), d.state_score.size(),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.state_valid.data(), d.state_valid.data(), d.state_valid.size(),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.compress_len_dev.data(), &s.compress_len, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.post_compress_len_dev.data(), &s.compress_len, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    graphs.clear();
}

}  // namespace seppia::models::deepseek
