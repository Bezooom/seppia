#include "core/dma_batch.h"

#include "core/cuda_check.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace seppia::cuda {

void DmaBatch::copy_per_op_async(std::span<const DmaCopy> ops, Stream stream) {
    for (const DmaCopy& op : ops) {
        CUDA_CHECK(cudaMemcpyAsync(op.dst, op.src, op.bytes, cudaMemcpyDefault, stream));
    }
}

void DmaBatch::copy_async(std::span<const DmaCopy> ops, Stream stream) {
    if (ops.empty()) return;
    for (const DmaCopy& op : ops) {
        if (op.dst == nullptr || op.src == nullptr) {
            throw std::invalid_argument("cuda::DmaBatch::copy_async: null pointer");
        }
        if (op.bytes == 0) {
            throw std::invalid_argument("cuda::DmaBatch::copy_async: zero byte copy");
        }
    }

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
        const std::size_t count = std::min(k_max_wave_ops, ops.size() - offset);
        for (std::size_t i = 0; i < count; ++i) {
            dsts[i] = ops[offset + i].dst;
            srcs[i] = ops[offset + i].src;
            sizes[i] = ops[offset + i].bytes;
        }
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
            copy_per_op_async(ops.subspan(offset), stream);
            return;
        }
        offset += count;
    }
#else
    if (force_fail_) {
        if (!batch_disabled_) {
            batch_disabled_ = true;
            perf::state().note_engine(
                "dma_batch_fallback",
                "cudaMemcpyBatchAsync forced fallback; latched per-op cudaMemcpyAsync");
        }
    }
    copy_per_op_async(ops, stream);
#endif
}

}  // namespace seppia::cuda
