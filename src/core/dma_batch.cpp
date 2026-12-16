#include "core/dma_batch.h"

#include "core/cuda_check.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::cuda {

void DmaBatch::copy_per_op_async(std::span<const DmaCopy> ops, Stream stream) {
    for (const DmaCopy& op : ops) {
        if (op.bytes == 0) continue;
        CUDA_CHECK(cudaMemcpyAsync(op.dst, op.src, op.bytes, cudaMemcpyDefault, stream));
    }
}

void DmaBatch::copy_async(std::span<const DmaCopy> ops, Stream stream) {
    if (ops.empty()) return;
    bool has_nonzero = false;
    for (const DmaCopy& op : ops) {
        if (op.bytes == 0) continue;
        if (op.dst == nullptr || op.src == nullptr) {
            throw std::invalid_argument("cuda::DmaBatch::copy_async: null pointer");
        }
        has_nonzero = true;
    }
    if (!has_nonzero) return;

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess) {
        (void)cudaGetLastError();
        capture_status = cudaStreamCaptureStatusNone;
    }
    if (capture_status != cudaStreamCaptureStatusNone || batch_disabled_) {
        copy_per_op_async(ops, stream);
        return;
    }

#if CUDART_VERSION >= 13000
    std::array<void*, k_max_wave_ops> dsts{};
    std::array<const void*, k_max_wave_ops> srcs{};
    std::array<std::size_t, k_max_wave_ops> sizes{};
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
    std::size_t attr_idx = 0;

    std::size_t offset = 0;
    while (offset < ops.size()) {
        const std::size_t wave_start = offset;
        std::size_t count = 0;
        while (offset < ops.size() && count < k_max_wave_ops) {
            const DmaCopy& op = ops[offset++];
            if (op.bytes == 0) continue;
            dsts[count] = op.dst;
            srcs[count] = op.src;
            sizes[count] = op.bytes;
            ++count;
        }
        if (count == 0) break;
        cudaError_t err = force_fail_
                              ? cudaErrorNotSupported
                              : cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), count,
                                                     &attr, &attr_idx, 1, stream);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            if (!batch_disabled_) {
                batch_disabled_ = true;
                perf::state().note_engine(
                    "dma_batch_fallback",
                    "cudaMemcpyBatchAsync unavailable; latched per-op cudaMemcpyAsync");
            }
            copy_per_op_async(ops.subspan(wave_start), stream);
            return;
        }
    }
#else
    copy_per_op_async(ops, stream);
#endif
}

std::size_t total_segment_bytes(std::span<const DeviceSegment> segments) noexcept {
    std::size_t total = 0;
    for (const DeviceSegment& seg : segments) total += seg.bytes;
    return total;
}

std::size_t pack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                                 void* stage_dev, std::size_t stage_bytes, std::size_t byte_offset,
                                 Stream stream) {
    const std::size_t total = total_segment_bytes(segments);
    if (stage_dev == nullptr || stage_bytes == 0 || byte_offset >= total) return 0;
    const std::size_t want = std::min(stage_bytes, total - byte_offset);
    const std::size_t win_end = byte_offset + want;

    std::vector<DmaCopy> ops;
    ops.reserve(std::min<std::size_t>(segments.size(), 256u));
    std::size_t seg_pos = 0;
    auto* stage_bytes_ptr = static_cast<std::byte*>(stage_dev);
    for (const DeviceSegment& seg : segments) {
        const std::size_t seg_end = seg_pos + seg.bytes;
        if (seg.bytes > 0 && seg_end > byte_offset && seg_pos < win_end) {
            if (seg.ptr == nullptr) {
                throw std::invalid_argument("cuda::pack_segments_window: null segment pointer");
            }
            const std::size_t lo = std::max(seg_pos, byte_offset);
            const std::size_t hi = std::min(seg_end, win_end);
            ops.push_back(DmaCopy{
                stage_bytes_ptr + (lo - byte_offset),
                static_cast<const std::byte*>(seg.ptr) + (lo - seg_pos),
                hi - lo,
            });
        }
        seg_pos = seg_end;
        if (seg_pos >= win_end) break;
    }
    batch.copy_async(ops, stream);
    return want;
}

void unpack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                            const void* stage_dev, std::size_t chunk_bytes, std::size_t byte_offset,
                            Stream stream) {
    if (chunk_bytes == 0) return;
    const std::size_t total = total_segment_bytes(segments);
    if (stage_dev == nullptr || byte_offset > total || chunk_bytes > total - byte_offset) {
        throw std::invalid_argument("cuda::unpack_segments_window: invalid stage or range");
    }
    const std::size_t win_end = byte_offset + chunk_bytes;

    std::vector<DmaCopy> ops;
    ops.reserve(std::min<std::size_t>(segments.size(), 256u));
    std::size_t seg_pos = 0;
    const auto* stage_bytes_ptr = static_cast<const std::byte*>(stage_dev);
    for (const DeviceSegment& seg : segments) {
        const std::size_t seg_end = seg_pos + seg.bytes;
        if (seg.bytes > 0 && seg_end > byte_offset && seg_pos < win_end) {
            if (seg.ptr == nullptr) {
                throw std::invalid_argument("cuda::unpack_segments_window: null segment pointer");
            }
            const std::size_t lo = std::max(seg_pos, byte_offset);
            const std::size_t hi = std::min(seg_end, win_end);
            ops.push_back(DmaCopy{
                static_cast<std::byte*>(seg.ptr) + (lo - seg_pos),
                stage_bytes_ptr + (lo - byte_offset),
                hi - lo,
            });
        }
        seg_pos = seg_end;
        if (seg_pos >= win_end) break;
    }
    batch.copy_async(ops, stream);
}

}  // namespace seppia::cuda
