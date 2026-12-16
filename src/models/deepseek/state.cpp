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
                           int ctx_tokens, int max_batch, std::size_t scratch_bytes,
                           Stream main_st)
    : cfg(c),
      schedule(sched),
      max_ctx(ctx_tokens),
      ring_slots(k_window_ring_slots),
      scratch(scratch_bytes),
      main_stream(main_st) {
    kv_fmt = resolve_kv_fmt(req_fmt, kv_fallback_noted);
    SEPPIA_CHECK(ctx_tokens > 0 && max_batch > 0, "deepseek::RuntimeState: invalid dims");
    side_stream = cuda::OwnedStream::create();
    fork_ev = cuda::Event::create();
    join_ev = cuda::Event::create();

    const std::size_t win_bytes =
        static_cast<std::size_t>(ring_slots) * kernels::attn::mla::window_row_bytes(kv_fmt);
    window_rings.resize(static_cast<std::size_t>(cfg.num_layers));
    for (auto& buf : window_rings) {
        buf = cuda::DeviceBuffer(win_bytes);
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0, win_bytes, main_stream));
    }

    const std::size_t comp_rbytes = kernels::attn::mla::compressed_row_bytes(kv_fmt);
    const std::size_t idx_rbytes = kernels::attn::sparse_indexer::row_bytes(kv_fmt);
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (!schedule.is_kv_source(l)) continue;
        KvSourceCache src{};
        src.layer_id = l;
        src.ratio = schedule.compress_ratio_of(l);
        src.max_comp_rows = std::max(1, (max_ctx + src.ratio - 1) / src.ratio);
        src.compressed_kv = cuda::DeviceBuffer(static_cast<std::size_t>(src.max_comp_rows) * comp_rbytes);
        src.indexer_k = cuda::DeviceBuffer(static_cast<std::size_t>(src.max_comp_rows) * idx_rbytes);
        src.state_kv = cuda::DeviceBuffer(static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.state_score = cuda::DeviceBuffer(sizeof(float));
        src.state_valid = cuda::DeviceBuffer(sizeof(int32_t));
        src.scratch_kv = cuda::DeviceBuffer(static_cast<std::size_t>(cfg.head_dim) * sizeof(float));
        src.scratch_score = cuda::DeviceBuffer(sizeof(float));
        src.scratch_valid = cuda::DeviceBuffer(sizeof(int32_t));
        src.compress_len_dev = cuda::DeviceBuffer(sizeof(int32_t));
        kv_sources.push_back(std::move(src));
    }

    engram_stages.resize(schedule.engram_layer_ids.size());
    pos_dev = cuda::DeviceBuffer(static_cast<std::size_t>(max_batch) * sizeof(int32_t));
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
    if (main_stream != nullptr) cuda::drain_teardown(main_stream);
    if (side_stream.get() != nullptr) cuda::drain_teardown(side_stream.get());
}

void RuntimeState::reset(Stream stream) {
    pos = 0;
    recent_tokens.clear();
    for (auto& src : kv_sources) {
        src.compress_len = 0;
        CUDA_CHECK(cudaMemsetAsync(src.state_valid.data(), 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(src.compress_len_dev.data(), 0, sizeof(int32_t), stream));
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
    }
    graphs.clear();
}

}  // namespace seppia::models::deepseek
