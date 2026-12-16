#include "core/vmm.h"

#include "core/cuda_check.h"
#include "core/math.h"

#include <algorithm>
#include <utility>

namespace seppia::cuda {

void VmmReservoir::set_max_bytes(std::size_t max_bytes) noexcept {
    std::lock_guard lock(mu_);
    max_bytes_ = max_bytes;
    if (max_bytes_ > 0 && cached_bytes_ > max_bytes_) {
        trim_locked(max_bytes_);
    }
}

void VmmReservoir::deposit(std::vector<VmmChunk> chunks) noexcept {
    std::lock_guard lock(mu_);
    for (VmmChunk& chunk : chunks) {
        if (!chunk || chunk.bytes == 0) continue;
        if (max_bytes_ > 0 && chunk.bytes > max_bytes_) {
            chunk.reset();
            continue;
        }
        cached_bytes_ += chunk.bytes;
        pool_.push_back(std::move(chunk));
        ++deposits_;
    }
    if (max_bytes_ > 0 && cached_bytes_ > max_bytes_) {
        trim_locked(max_bytes_);
    }
}

std::vector<VmmChunk> VmmReservoir::acquire(int device, std::size_t target_bytes,
                                            std::size_t granularity_bytes) {
    std::vector<VmmChunk> out;
    if (target_bytes == 0 || granularity_bytes == 0) return out;

    std::lock_guard lock(mu_);
    std::size_t remaining = target_bytes;
    for (std::size_t i = pool_.size(); i > 0 && remaining > 0; --i) {
        VmmChunk& cand = pool_[i - 1];
        if (!cand || cand.device != device || cand.bytes == 0) continue;
        if ((cand.bytes % granularity_bytes) != 0 || cand.bytes > remaining) continue;
        remaining -= cand.bytes;
        cached_bytes_ -= cand.bytes;
        out.push_back(std::move(cand));
        pool_.erase(pool_.begin() + static_cast<std::ptrdiff_t>(i - 1));
        ++hits_;
    }
    if (out.empty()) ++misses_;
    return out;
}

void VmmReservoir::trim_locked(std::size_t target_bytes) noexcept {
    std::size_t erase_n = 0;
    while (erase_n < pool_.size() && cached_bytes_ > target_bytes) {
        cached_bytes_ -= pool_[erase_n].bytes;
        pool_[erase_n].reset();
        ++erase_n;
    }
    if (erase_n > 0) {
        pool_.erase(pool_.begin(), pool_.begin() + static_cast<std::ptrdiff_t>(erase_n));
    }
}

std::size_t VmmReservoir::trim(std::size_t target_bytes) noexcept {
    std::lock_guard lock(mu_);
    const std::size_t before = cached_bytes_;
    trim_locked(target_bytes);
    return before - cached_bytes_;
}

void VmmReservoir::clear() noexcept { (void)trim(0); }

std::size_t VmmReservoir::cached_bytes() const noexcept {
    std::lock_guard lock(mu_);
    return cached_bytes_;
}

std::size_t VmmReservoir::chunk_count() const noexcept {
    std::lock_guard lock(mu_);
    return pool_.size();
}

std::size_t VmmReservoir::max_bytes() const noexcept {
    std::lock_guard lock(mu_);
    return max_bytes_;
}

VmmReservoirStats VmmReservoir::stats() const noexcept {
    std::lock_guard lock(mu_);
    return VmmReservoirStats{cached_bytes_, pool_.size(), hits_, misses_, deposits_};
}

void vmm_grow_elastic(Heap& heap, std::size_t target_bytes, VmmReservoir* reservoir,
                      std::size_t chunk_bytes) {
    if (target_bytes <= heap.mapped_bytes()) return;
    if (reservoir != nullptr && !heap.is_fallback() && heap.base() != nullptr &&
        heap.granularity_bytes() > 0 && target_bytes <= heap.reserved_bytes()) {
        const std::size_t gran = heap.granularity_bytes();
        const std::size_t aligned_target = math::align_up(target_bytes, gran);
        if (aligned_target > heap.mapped_bytes()) {
            const std::size_t need = aligned_target - heap.mapped_bytes();
            std::vector<VmmChunk> warm = reservoir->acquire(heap.device(), need, gran);
            if (!warm.empty()) {
                try {
                    heap.attach_tail_chunks(std::move(warm));
                } catch (...) {
                    reservoir->deposit(std::move(warm));
                    throw;
                }
            }
        }
    }
    if (target_bytes > heap.mapped_bytes()) {
        heap.grow(target_bytes, chunk_bytes);
    }
}

std::size_t vmm_shrink_elastic(Heap& heap, std::size_t target_bytes, Stream drain_stream,
                               VmmReservoir* reservoir) {
    const std::size_t before = heap.mapped_bytes();
    const std::size_t floor_bytes = std::max(target_bytes, heap.used_bytes());
    if (heap.is_fallback() || before <= floor_bytes) return 0;

    if (drain_stream != nullptr) cuda::sync_setup(drain_stream);
    if (reservoir != nullptr && heap.base() != nullptr) {
        std::vector<VmmChunk> detached = heap.detach_tail_chunks(floor_bytes, before - floor_bytes);
        if (!detached.empty()) {
            reservoir->deposit(std::move(detached));
            return before - heap.mapped_bytes();
        }
    }
    heap.shrink(floor_bytes);
    return before - heap.mapped_bytes();
}

}  // namespace seppia::cuda
