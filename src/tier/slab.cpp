#include "tier/slab.h"

#include "core/math.h"
#include "tier/prefix.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace seppia::tier {

Slab::Slab(std::size_t budget_bytes, std::size_t align_bytes)
    : budget_bytes_(budget_bytes), align_bytes_(align_bytes) {
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("tier::Slab: alignment must be a power of two");
    }
}

std::size_t Slab::align_size(std::size_t bytes) const noexcept {
    if (bytes == 0) return 0;
    if (bytes > std::size_t(-1) - (align_bytes_ - 1)) return std::size_t(-1);
    return math::align_up(bytes, align_bytes_);
}

std::optional<std::size_t> Slab::find_gap(std::size_t need_bytes) const {
    if (need_bytes == 0) return std::size_t{0};
    if (need_bytes > budget_bytes_) return std::nullopt;

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(slots_.size());
    for (const Slot& s : slots_) {
        if (s.aligned_bytes > 0) spans.emplace_back(s.offset_bytes, s.aligned_bytes);
    }
    std::sort(spans.begin(), spans.end());

    std::size_t cursor = 0;
    for (const auto& [off, len] : spans) {
        if (off >= cursor && off - cursor >= need_bytes) return cursor;
        cursor = std::max(cursor, off + len);
    }
    if (budget_bytes_ >= cursor && budget_bytes_ - cursor >= need_bytes) return cursor;
    return std::nullopt;
}

SlabEvicted Slab::erase_at(std::size_t index, bool superseded) {
    Slot s = std::move(slots_[index]);
    slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(index));
    used_bytes_ -= s.aligned_bytes;
    return SlabEvicted{
        s.id,
        s.offset_bytes,
        s.meta ? s.meta->payload_bytes : 0,
        s.aligned_bytes,
        std::move(s.meta),
        superseded,
    };
}

std::optional<SlabAllocation> Slab::alloc(Entry& entry, std::size_t payload_bytes,
                                          std::vector<SlabEvicted>* evicted_out,
                                          uint64_t protected_id) {
    const std::size_t need_bytes = align_size(payload_bytes);
    if (need_bytes > budget_bytes_) return std::nullopt;
    if (protected_id != 0) {
        for (const Slot& s : slots_) {
            if (s.id == protected_id) {
                const std::size_t after = budget_bytes_ - (s.offset_bytes + s.aligned_bytes);
                if (std::max(s.offset_bytes, after) < need_bytes) return std::nullopt;
                break;
            }
        }
    }

    for (std::size_t i = slots_.size(); i > 0; --i) {
        const std::size_t idx = i - 1;
        if (slots_[idx].id == protected_id) continue;
        if (is_superseded_by(slots_[idx].meta->entry, entry)) {
            SlabEvicted ev = erase_at(idx, true);
            if (evicted_out) evicted_out->push_back(std::move(ev));
        }
    }

    std::optional<std::size_t> gap = find_gap(need_bytes);
    while (!gap) {
        auto ev = evict_lru(protected_id);
        if (!ev) return std::nullopt;
        if (evicted_out) evicted_out->push_back(std::move(*ev));
        gap = find_gap(need_bytes);
    }

    const uint64_t id = next_id_++;
    auto meta = std::make_shared<const Meta>(Meta{
        id,
        std::move(entry),
        payload_bytes,
        Location::host_ram,
    });
    slots_.push_back(Slot{id, *gap, need_bytes, ++clock_, meta});
    used_bytes_ += need_bytes;
    return SlabAllocation{id, *gap, payload_bytes, need_bytes, std::move(meta)};
}

std::optional<SlabEvicted> Slab::free(uint64_t id) {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == id) return erase_at(i, false);
    }
    return std::nullopt;
}

std::optional<SlabEvicted> Slab::evict_lru(uint64_t protected_id) {
    std::size_t best = slots_.size();
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == protected_id) continue;
        if (best == slots_.size() || slots_[i].last_used_tick < slots_[best].last_used_tick) {
            best = i;
        }
    }
    if (best == slots_.size()) return std::nullopt;
    return erase_at(best, false);
}

std::vector<SlabEvicted> Slab::clear() {
    std::vector<SlabEvicted> out;
    out.reserve(slots_.size());
    for (Slot& s : slots_) {
        out.push_back(SlabEvicted{
            s.id,
            s.offset_bytes,
            s.meta ? s.meta->payload_bytes : 0,
            s.aligned_bytes,
            std::move(s.meta),
            false,
        });
    }
    slots_.clear();
    used_bytes_ = 0;
    return out;
}

std::optional<PrefixMatch> Slab::find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                             uint64_t tenant_ns,
                                             std::span<const ImageDigest> images) const {
    return find_longest_prefix(slots_, prompt, min_tokens, Location::host_ram, true, tenant_ns,
                               images);
}

std::optional<SlabAllocation> Slab::lookup(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id == id) {
            return SlabAllocation{
                s.id,
                s.offset_bytes,
                s.meta ? s.meta->payload_bytes : 0,
                s.aligned_bytes,
                s.meta,
            };
        }
    }
    return std::nullopt;
}

std::vector<SlabAllocation> Slab::list_mru() const {
    std::vector<const Slot*> ordered;
    ordered.reserve(slots_.size());
    for (const Slot& s : slots_) ordered.push_back(&s);
    std::sort(ordered.begin(), ordered.end(), [](const Slot* a, const Slot* b) noexcept {
        return a->last_used_tick > b->last_used_tick;
    });
    std::vector<SlabAllocation> out;
    out.reserve(ordered.size());
    for (const Slot* s : ordered) {
        out.push_back(SlabAllocation{
            s->id,
            s->offset_bytes,
            s->meta ? s->meta->payload_bytes : 0,
            s->aligned_bytes,
            s->meta,
        });
    }
    return out;
}

std::shared_ptr<const Meta> Slab::meta(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id == id) return s.meta;
    }
    return nullptr;
}

void Slab::touch(uint64_t id) {
    for (Slot& s : slots_) {
        if (s.id == id) {
            s.last_used_tick = ++clock_;
            return;
        }
    }
}

Usage Slab::usage() const noexcept {
    return Usage{static_cast<int>(slots_.size()), used_bytes_, budget_bytes_};
}

}  // namespace seppia::tier
