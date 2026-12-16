#include "seppia/tier.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/stream.h"
#include "core/perf.h"
#include "tier/internal.h"
#include "tier/slab.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::tier {
namespace {

constexpr uint64_t k_spill_id_bit = uint64_t{1} << 63;

constexpr bool is_spill_id(uint64_t id) noexcept { return (id & k_spill_id_bit) != 0; }
constexpr uint64_t wrap_spill_id(uint64_t id) noexcept { return id | k_spill_id_bit; }
constexpr uint64_t unwrap_spill_id(uint64_t id) noexcept { return id & ~k_spill_id_bit; }

class HostRam final : public Store {
  public:
    HostRam(cuda::PinnedHost pinned, std::unique_ptr<Store> spill_tier)
        : pinned_(std::move(pinned)),
          slab_(pinned_.bytes()),
          spill_tier_(std::move(spill_tier)) {}

    ~HostRam() noexcept override {
        std::lock_guard lock(mu_);
        for (auto& [id, ev] : events_) cuda::drain_teardown(ev);
        events_.clear();
    }

    Kind kind() const noexcept override {
        return spill_tier_ ? Kind::host_and_disk : Kind::host_ram;
    }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const override {
        std::lock_guard lock(mu_);
        std::optional<PrefixMatch> best = slab_.find_prefix(prompt, min_tokens, tenant_ns, images);
        if (spill_tier_) {
            if (auto disk = spill_tier_->find_prefix(prompt, min_tokens, tenant_ns, images)) {
                disk->id = wrap_spill_id(disk->id);
                if (!best || disk->matched_tokens > best->matched_tokens) {
                    best = disk;
                }
            }
        }
        return best;
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            if (!spill_tier_) return nullptr;
            auto m = spill_tier_->meta(unwrap_spill_id(id));
            if (!m) return nullptr;
            auto tagged = std::make_shared<Meta>(*m);
            tagged->id = id;
            return tagged;
        }
        return slab_.meta(id);
    }

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream, uint64_t protected_id = 0) override {
        const std::size_t total_bytes = validate_spans(src, "HostRam", "park");
        std::lock_guard lock(mu_);

        const uint64_t host_protected = is_spill_id(protected_id) ? 0 : protected_id;
        const uint64_t disk_protected = is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
        std::vector<SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, total_bytes, &evicted, host_protected);
        drain_and_spill_locked(evicted, disk_protected);
        if (!alloc) {
            if (spill_tier_) {
                if (auto disk_id =
                        spill_tier_->park(std::move(entry), src, stream, disk_protected)) {
                    return wrap_spill_id(*disk_id);
                }
            }
            return std::nullopt;
        }

        copy_spans_d2h(pinned_.data() + alloc->offset_bytes, src, stream);

        cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
        ev.record(stream);
        events_[alloc->id] = std::move(ev);
        return alloc->id;
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "HostRam", "restore");
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            if (!spill_tier_) return false;
            const uint64_t disk_id = unwrap_spill_id(id);
            const auto disk_meta = spill_tier_->meta(disk_id);
            if (!disk_meta) return false;
            if (dst_bytes != disk_meta->payload_bytes) {
                throw std::invalid_argument(
                    "tier::HostRam::restore: dst bytes mismatch payload_bytes");
            }
            Entry promoted = disk_meta->entry;
            std::vector<SlabEvicted> evicted;
            auto alloc = slab_.alloc(promoted, dst_bytes, &evicted, 0);
            drain_and_spill_locked(evicted, disk_id);
            if (alloc) {
                const std::span<std::byte> slot_buf(pinned_.data() + alloc->offset_bytes,
                                                    dst_bytes);
                if (!spill_tier_->restore_bytes(disk_id, slot_buf)) {
                    (void)slab_.free(alloc->id);
                    return false;
                }
                copy_spans_h2d(slot_buf.data(), dst, stream);
                cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
                ev.record(stream);
                events_[alloc->id] = std::move(ev);
                return true;
            }
            return spill_tier_->restore(disk_id, dst, stream);
        }
        const auto alloc = slab_.lookup(id);
        if (!alloc) return false;
        if (dst_bytes != alloc->payload_bytes) {
            throw std::invalid_argument("tier::HostRam::restore: dst bytes mismatch payload_bytes");
        }

        auto ev_it = events_.find(id);
        if (ev_it != events_.end()) {
            ev_it->second.wait(stream);
        }

        copy_spans_h2d(pinned_.data() + alloc->offset_bytes, dst, stream);

        if (ev_it == events_.end()) {
            cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
            ev.record(stream);
            events_[id] = std::move(ev);
        } else {
            ev_it->second.record(stream);
        }
        slab_.touch(id);
        return true;
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        std::lock_guard lock(mu_);
        const uint64_t host_protected = is_spill_id(protected_id) ? 0 : protected_id;
        const uint64_t disk_protected = is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
        std::vector<SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, blob.size(), &evicted, host_protected);
        drain_and_spill_locked(evicted, disk_protected);
        if (!alloc) {
            if (spill_tier_) {
                if (auto disk_id =
                        spill_tier_->park_bytes(std::move(entry), blob, disk_protected)) {
                    return wrap_spill_id(*disk_id);
                }
            }
            return std::nullopt;
        }
        if (!blob.empty()) {
            std::memcpy(pinned_.data() + alloc->offset_bytes, blob.data(), blob.size());
        }
        return alloc->id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            return spill_tier_ ? spill_tier_->restore_bytes(unwrap_spill_id(id), out_blob) : false;
        }
        const auto alloc = slab_.lookup(id);
        if (!alloc) return false;
        if (out_blob.size() != alloc->payload_bytes) {
            throw std::invalid_argument(
                "tier::HostRam::restore_bytes: out_blob size mismatch payload_bytes");
        }
        if (auto it = events_.find(id); it != events_.end()) {
            cuda::sync_download(it->second);
        }
        if (alloc->payload_bytes > 0) {
            std::memcpy(out_blob.data(), pinned_.data() + alloc->offset_bytes,
                        alloc->payload_bytes);
        }
        slab_.touch(id);
        return true;
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            if (spill_tier_) spill_tier_->remove(unwrap_spill_id(id));
            return;
        }
        if (auto it = events_.find(id); it != events_.end()) {
            cuda::drain_teardown(it->second);
            events_.erase(it);
        }
        (void)slab_.free(id);
    }

    void clear(TierMask mask = TierMask::all) override {
        std::lock_guard lock(mu_);
        if (has_tier(mask, TierMask::l2_ram)) {
            for (auto& [id, ev] : events_) cuda::drain_teardown(ev);
            events_.clear();
            (void)slab_.clear();
        }
        if (spill_tier_ && has_tier(mask, TierMask::l3_disk)) spill_tier_->clear(mask);
    }

    Stats stats() const override {
        std::lock_guard lock(mu_);
        Stats s{};
        s.host = slab_.usage();
        if (spill_tier_) s.disk = spill_tier_->stats().disk;
        return s;
    }

    std::vector<std::shared_ptr<const Meta>> list_entries() const override {
        std::lock_guard lock(mu_);
        std::vector<std::shared_ptr<const Meta>> out;
        for (const SlabAllocation& a : slab_.list_mru()) {
            if (a.meta) out.push_back(a.meta);
        }
        if (spill_tier_) {
            for (const auto& m : spill_tier_->list_entries()) {
                if (!m) continue;
                auto tagged = std::make_shared<Meta>(*m);
                tagged->id = wrap_spill_id(m->id);
                out.push_back(std::move(tagged));
            }
        }
        return out;
    }

    std::size_t flush_to_disk() override {
        std::lock_guard lock(mu_);
        if (!spill_tier_) return 0;
        std::size_t persisted = 0;
        for (const SlabAllocation& a : slab_.list_mru()) {
            if (!a.meta) continue;
            if (auto it = events_.find(a.id); it != events_.end()) {
                cuda::sync_download(it->second);
            }
            const std::span<const std::byte> slice(pinned_.data() + a.offset_bytes,
                                                   a.payload_bytes);
            if (spill_tier_->park_bytes(a.meta->entry, slice).has_value()) {
                ++persisted;
            }
        }
        return persisted;
    }

  private:
    void drain_and_spill_locked(const std::vector<SlabEvicted>& evicted,
                                uint64_t disk_protected = 0) {
        for (const SlabEvicted& ev : evicted) {
            if (auto it = events_.find(ev.id); it != events_.end()) {
                cuda::drain_teardown(it->second);
                events_.erase(it);
            }
            if (!ev.superseded) {
                perf::state().note("tier_lru_evict", "host KV parking evicted LRU conversation");
                if (spill_tier_ && ev.meta) {
                    const std::span<const std::byte> slice(pinned_.data() + ev.offset_bytes,
                                                           ev.payload_bytes);
                    (void)spill_tier_->park_bytes(ev.meta->entry, slice, disk_protected);
                }
            }
        }
    }

    mutable std::mutex mu_;
    cuda::PinnedHost pinned_;
    Slab slab_;
    std::unordered_map<uint64_t, cuda::Event> events_;
    std::unique_ptr<Store> spill_tier_;
};

}  // namespace

cuda::PinnedHost pin_host(std::size_t budget_bytes) {
    std::string pin_err;
    auto pinned =
        cuda::try_pin(budget_bytes, cuda::k_default_pin_headroom_bytes, &pin_err, nullptr);
    if (!pinned) {
        std::string msg = "tier::HostRam: failed to allocate " + std::to_string(budget_bytes) +
                          " bytes within RAM budget";
        if (!pin_err.empty()) msg += ": " + pin_err;
        throw std::runtime_error(msg);
    }
    return std::move(*pinned);
}

std::unique_ptr<Store> open_host(cuda::PinnedHost pinned, std::unique_ptr<Store> spill_tier) {
    return std::make_unique<HostRam>(std::move(pinned), std::move(spill_tier));
}

}  // namespace seppia::tier
