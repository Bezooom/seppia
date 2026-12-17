#pragma once

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "kernels/head/pruned_unembed.h"
#include "seppia/gpu_facts.h"
#include "seppia/vram.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <utility>

namespace seppia::model {

struct PrunedHead {
    cuda::DeviceBuffer index_buf;
    cuda::DeviceBuffer ws_buf;
    kernels::head::pruned::Index index{};
    kernels::head::pruned::Workspace ws{};
    weights::Dense weights{};
    bool ready = false;

    PrunedHead() = default;
    PrunedHead(const PrunedHead&) = delete;
    PrunedHead& operator=(const PrunedHead&) = delete;
    PrunedHead(PrunedHead&&) = delete;
    PrunedHead& operator=(PrunedHead&&) = delete;

    void reset() noexcept {
        ready = false;
        index = {};
        ws = {};
        weights = {};
        index_buf.reset();
        ws_buf.reset();
    }

    kernels::head::pruned::Handle handle() const noexcept {
        return kernels::head::pruned::Handle{index, ws, weights, ready};
    }

    static constexpr bool supports(const weights::Dense& w) noexcept {
        return kernels::head::pruned::supports_weights(w);
    }

    std::size_t reserve_bytes(const weights::Dense& w, int vocab_rows) const noexcept {
        if (ready || !supports(w)) return 0;
        return kernels::head::pruned::reserve_bytes(std::min(w.rows, vocab_rows), w.cols);
    }

    bool init(const weights::Dense& w, int vocab_rows, const gpu::Facts& facts, Stream stream,
              std::size_t headroom_bytes, const char* oom_msg, std::size_t vram_floor_bytes = 0) {
        if (ready || !supports(w)) return ready;
        const int rows = std::min(w.rows, vocab_rows);
        if (rows <= 0) return false;
        const std::size_t idx_bytes =
            kernels::head::pruned::index_bytes(rows, w.cols).total_bytes;
        const std::size_t ws_bytes =
            kernels::head::pruned::workspace_bytes(kernels::head::pruned::k_max_rows, rows);
        const std::size_t usable_vram = vram::usable_bytes_above_floor(-1, vram_floor_bytes);
        if (idx_bytes == 0 || ws_bytes == 0 ||
            usable_vram < idx_bytes + ws_bytes + headroom_bytes) {
            perf::state().note("pruned_unembed_oom", oom_msg);
            return false;
        }
        cuda::DeviceBuffer next_idx(idx_bytes);
        cuda::DeviceBuffer next_ws(ws_bytes);
        const kernels::head::pruned::Index next_index = kernels::head::pruned::bind_index(
            next_idx.data(), idx_bytes, rows, w.cols, facts.sms,
            kernels::head::pruned::default_mma_mode(facts.cc_major));
        const kernels::head::pruned::Workspace next_workspace{next_ws.data(), ws_bytes};
        weights::Dense sliced = w;
        sliced.rows = rows;
        kernels::head::pruned::build(sliced, next_index, stream);
        index_buf = std::move(next_idx);
        ws_buf = std::move(next_ws);
        index = next_index;
        ws = next_workspace;
        weights = sliced;
        ready = true;
        return true;
    }
};

}  // namespace seppia::model
