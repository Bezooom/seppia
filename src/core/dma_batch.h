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

}  // namespace seppia::cuda
