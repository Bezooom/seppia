#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <span>

namespace seppia::cuda {

struct DmaCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    std::size_t bytes = 0;
};

struct DeviceSegment {
    void* ptr = nullptr;
    std::size_t bytes = 0;
};

class DmaBatch {
  public:
    static constexpr std::size_t k_max_wave_ops = 128;

    DmaBatch() noexcept = default;
    ~DmaBatch() noexcept = default;

    DmaBatch(const DmaBatch&) = delete;
    DmaBatch& operator=(const DmaBatch&) = delete;
    DmaBatch(DmaBatch&& other) noexcept = default;
    DmaBatch& operator=(DmaBatch&& other) noexcept = default;

    void copy_async(std::span<const DmaCopy> ops, Stream stream);

    bool is_batch_disabled() const noexcept { return batch_disabled_; }
    void force_batch_failure_for_test(bool enable) noexcept { force_fail_ = enable; }

  private:
    void copy_per_op_async(std::span<const DmaCopy> ops, Stream stream);

    bool batch_disabled_ = false;
    bool force_fail_ = false;
};

std::size_t total_segment_bytes(std::span<const DeviceSegment> segments) noexcept;

std::size_t pack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                                 void* stage_dev, std::size_t stage_bytes, std::size_t byte_offset,
                                 Stream stream);

void unpack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                            const void* stage_dev, std::size_t chunk_bytes, std::size_t byte_offset,
                            Stream stream);

}  // namespace seppia::cuda
