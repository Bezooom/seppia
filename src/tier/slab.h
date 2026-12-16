#pragma once

#include "seppia/tier.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::tier {

struct SlabAllocation {
    uint64_t id = 0;
    std::size_t offset_bytes = 0;
    std::size_t payload_bytes = 0;
    std::size_t aligned_bytes = 0;
    std::shared_ptr<const Meta> meta;
};

struct SlabEvicted {
    uint64_t id = 0;
    std::size_t offset_bytes = 0;
    std::size_t payload_bytes = 0;
    std::size_t aligned_bytes = 0;
    std::shared_ptr<const Meta> meta;
    bool superseded = false;
};

class Slab {
  public:
    explicit Slab(std::size_t budget_bytes, std::size_t align_bytes = 256);

    std::optional<SlabAllocation> alloc(Entry& entry, std::size_t payload_bytes,
                                        std::vector<SlabEvicted>* evicted_out = nullptr,
                                        uint64_t protected_id = 0);
    std::optional<SlabAllocation> alloc(Entry&& entry, std::size_t payload_bytes,
                                        std::vector<SlabEvicted>* evicted_out = nullptr,
                                        uint64_t protected_id = 0) {
        return alloc(entry, payload_bytes, evicted_out, protected_id);
    }
    std::optional<SlabEvicted> free(uint64_t id);
    std::optional<SlabEvicted> evict_lru(uint64_t protected_id = 0);
    std::vector<SlabEvicted> clear();

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const;
    std::optional<SlabAllocation> lookup(uint64_t id) const;
    std::vector<SlabAllocation> list_mru() const;
    std::shared_ptr<const Meta> meta(uint64_t id) const;
    void touch(uint64_t id);

    Usage usage() const noexcept;
    std::size_t budget_bytes() const noexcept { return budget_bytes_; }
    std::size_t align_bytes() const noexcept { return align_bytes_; }

  private:
    struct Slot {
        uint64_t id = 0;
        std::size_t offset_bytes = 0;
        std::size_t aligned_bytes = 0;
        uint64_t last_used_tick = 0;
        std::shared_ptr<const Meta> meta;
    };

    std::size_t align_size(std::size_t bytes) const noexcept;
    std::optional<std::size_t> find_gap(std::size_t need_bytes) const;
    SlabEvicted erase_at(std::size_t index, bool superseded);

    std::size_t budget_bytes_ = 0;
    std::size_t align_bytes_ = 256;
    std::size_t used_bytes_ = 0;
    uint64_t next_id_ = 1;
    uint64_t clock_ = 0;
    std::vector<Slot> slots_;
};

}  // namespace seppia::tier
