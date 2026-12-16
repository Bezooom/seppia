#pragma once

#include "core/heap.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace seppia::cuda {

struct VmmReservoirStats {
    std::size_t cached_bytes = 0;
    std::size_t chunk_count = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t deposits = 0;
};

class VmmReservoir {
  public:
    explicit VmmReservoir(std::size_t max_bytes = 0) noexcept : max_bytes_(max_bytes) {}
    ~VmmReservoir() noexcept { clear(); }

    VmmReservoir(const VmmReservoir&) = delete;
    VmmReservoir& operator=(const VmmReservoir&) = delete;

    void set_max_bytes(std::size_t max_bytes) noexcept;
    void deposit(std::vector<VmmChunk> chunks) noexcept;
    std::vector<VmmChunk> acquire(int device, std::size_t target_bytes,
                                  std::size_t granularity_bytes);
    std::size_t trim(std::size_t target_bytes = 0) noexcept;
    void clear() noexcept;

    std::size_t cached_bytes() const noexcept;
    std::size_t chunk_count() const noexcept;
    std::size_t max_bytes() const noexcept;
    VmmReservoirStats stats() const noexcept;

  private:
    void trim_locked(std::size_t target_bytes) noexcept;

    mutable std::mutex mu_;
    std::size_t max_bytes_ = 0;
    std::size_t cached_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t deposits_ = 0;
    std::vector<VmmChunk> pool_;
};

using KvReservoir = VmmReservoir;

void vmm_grow_elastic(Heap& heap, std::size_t target_bytes, VmmReservoir* reservoir = nullptr,
                      std::size_t chunk_bytes = 0);

std::size_t vmm_shrink_elastic(Heap& heap, std::size_t target_bytes, Stream drain_stream,
                               VmmReservoir* reservoir = nullptr);

}  // namespace seppia::cuda
