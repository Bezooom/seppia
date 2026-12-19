#include "engine/loop.h"

#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace seppia::engine {
namespace {

constexpr std::size_t k_max_bg_park_bytes = std::size_t{256} << 20;
constexpr std::size_t k_force_park_max_branches = 8;

uint64_t park_entry_key_hash(const tier::Entry& entry) noexcept {
    uint64_t h = math::fnv1a64(entry.tokens.data(), entry.tokens.size() * sizeof(int32_t));
    h = math::hash_combine(h, entry.tenant_ns);
    h = math::hash_combine(h, entry.warmed_prefix ? 1ULL : 0ULL);
    for (const tier::ImageDigest& img : entry.image_digests) {
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(img.start_token)));
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(img.token_count)));
        for (uint64_t w : img.sha256) h = math::hash_combine(h, w);
    }
    return h;
}

}  // namespace

void Loop::reload_tier_index() {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return;
    const auto entries = store_->list_entries();
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        const auto& m = *it;
        if (!m || m->id == 0 || m->entry.tokens.empty()) continue;
        (void)kv_pool_.attach_tier_entry(m->entry.tokens, m->entry.image_digests,
                                         m->entry.tenant_ns, m->id);
    }
}

std::size_t Loop::force_park_to_disk() {
    if (store_ == nullptr) return 0;
    auto cmd = std::make_shared<ControlCmd>();
    cmd->kind = ControlCmd::Kind::force_park;
    {
        std::lock_guard lock(mu_);
        if (stopping_) return 0;
        control_cmds_.push_back(cmd);
    }
    cv_.notify_one();
    std::unique_lock lk(cmd->mu);
    cmd->cv.wait(lk, [&] { return cmd->done; });
    if (cmd->error) std::rethrow_exception(cmd->error);
    return cmd->parked_count;
}

bool Loop::park_snapshot_to_tier(tier::Entry entry, std::span<const int32_t> page_ids,
                                 std::optional<models::SlotRef> state_slot, bool sync_disk) {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return false;
    if (page_ids.empty() || entry.tokens.empty()) return false;

    if (!sync_disk) {
        const uint64_t existing_id =
            kv_pool_.find_tier_entry_id(entry.tokens, entry.image_digests, entry.tenant_ns);
        if (existing_id != 0) {
            if (store_->meta(existing_id) != nullptr) return true;
            kv_pool_.detach_tier_entry(existing_id);
        }
    }

    const bool use_bg_disk =
        !sync_disk &&
        (store_->kind() == tier::Kind::disk || store_->kind() == tier::Kind::host_and_disk) &&
        ops_.snapshot_pages_to_bytes != nullptr && bg_park_worker_.joinable();
    if (use_bg_disk) {
        std::vector<std::byte> blob;
        if (!ops_.snapshot_pages_to_bytes(page_ids, state_slot, blob)) return false;
        enqueue_bg_park(std::move(entry), std::move(blob));
        return true;
    }

    if (ops_.park_pages == nullptr) return false;
    uint64_t store_id = 0;
    if (!ops_.park_pages(entry, page_ids, state_slot, 0, store_id) || store_id == 0) {
        return false;
    }
    (void)kv_pool_.attach_tier_entry(entry.tokens, entry.image_digests, entry.tenant_ns, store_id);
    return true;
}

void Loop::park_evicted_checkpoint(const KvEvictedCheckpoint& evicted) {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return;
    if (evicted.checkpoint_slot < 0 || evicted.matched_tokens < cfg_.min_park_tokens) return;
    if (evicted.page_ids.empty() || evicted.tokens.empty()) return;

    tier::Entry entry{};
    entry.tokens = evicted.tokens;
    entry.tenant_ns = tier::effective_tenant_ns(cfg_.cache_isolation, evicted.tenant_ns);
    entry.image_digests = evicted.image_digests;
    (void)park_snapshot_to_tier(
        std::move(entry), evicted.page_ids,
        models::SlotRef{evicted.checkpoint_slot, models::SlotKind::checkpoint}, false);
}

bool Loop::park_active_to_tier(const ActiveReq& ar, bool warmed_prefix) {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return false;
    const int page_tokens = kv_pool_.config().page_tokens;
    const int align = std::max(page_tokens, kv_pool_.config().min_prefix_align_tokens);
    const int raw_kv = (ar.is_prefilling || ar.req->committed_gen.empty())
                           ? ar.seq_tokens
                           : std::max(0, ar.seq_tokens - 1);
    const int kv_tokens = std::clamp(raw_kv, 0, static_cast<int>(ar.all_tokens.size()));
    const bool parks_slot_state = batch_spec_.branch_mode == models::BranchMode::checkpointed;
    const bool is_slot_on_boundary = (kv_tokens % align) == 0;
    const int state_tokens =
        (parks_slot_state && !is_slot_on_boundary) ? ar.highest_saved_split : kv_tokens;
    const int aligned_tokens = (state_tokens / align) * align;
    const int min_tokens = warmed_prefix ? align : std::max(align, cfg_.min_park_tokens);
    if (aligned_tokens < min_tokens || (parks_slot_state && aligned_tokens != state_tokens)) {
        return false;
    }

    const int need_pages = aligned_tokens / page_tokens;
    const std::vector<int32_t> slot_pids = kv_pool_.slot_pages(ar.slot_id);
    if (static_cast<int>(slot_pids.size()) < need_pages) return false;

    tier::Entry entry{};
    entry.tokens.assign(ar.all_tokens.begin(),
                        ar.all_tokens.begin() + static_cast<std::ptrdiff_t>(aligned_tokens));
    entry.warmed_prefix = warmed_prefix;
    entry.tenant_ns = tier::effective_tenant_ns(cfg_.cache_isolation, ar.req->tenant_ns);
    for (const tier::ImageDigest& img : ar.req->image_digests) {
        if (img.start_token < aligned_tokens) entry.image_digests.push_back(img);
    }

    std::optional<models::SlotRef> state_slot;
    if (parks_slot_state && is_slot_on_boundary) {
        state_slot = models::SlotRef{ar.slot_id, models::SlotKind::active};
    } else if (parks_slot_state) {
        const int32_t checkpoint_slot =
            kv_pool_.find_checkpoint_slot(entry.tokens, entry.image_digests, entry.tenant_ns);
        if (checkpoint_slot < 0) return false;
        state_slot = models::SlotRef{checkpoint_slot, models::SlotKind::checkpoint};
    }
    const std::span<const int32_t> park_pids(slot_pids.data(),
                                             static_cast<std::size_t>(need_pages));
    const bool ok = park_snapshot_to_tier(std::move(entry), park_pids, state_slot, warmed_prefix);
    if (ok && warmed_prefix) {
        drain_bg_park();
        (void)store_->flush_to_disk();
    }
    return ok;
}

std::size_t Loop::run_force_park_on_worker() {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return 0;
    drain_bg_park();
    std::size_t parked = 0;
    const auto branches =
        kv_pool_.recent_unparked_branches(cfg_.min_park_tokens, k_force_park_max_branches);
    for (const KvCachedBranch& br : branches) {
        tier::Entry entry{};
        entry.tokens = br.tokens;
        entry.tenant_ns = tier::effective_tenant_ns(cfg_.cache_isolation, br.tenant_ns);
        entry.image_digests = br.image_digests;
        const std::optional<models::SlotRef> state_slot =
            br.checkpoint_slot >= 0
                ? std::optional<models::SlotRef>(
                      models::SlotRef{br.checkpoint_slot, models::SlotKind::checkpoint})
                : std::nullopt;
        if (park_snapshot_to_tier(std::move(entry), br.page_ids, state_slot, true)) {
            ++parked;
        }
    }
    drain_bg_park();
    const std::size_t flushed = store_->flush_to_disk();
    return std::max(parked, flushed);
}

void Loop::enqueue_bg_park(tier::Entry entry, std::vector<std::byte> blob) {
    const uint64_t key = park_entry_key_hash(entry);
    std::unique_lock lock(bg_park_mu_);
    if (bg_park_stopping_) return;
    for (auto it = bg_park_queue_.begin(); it != bg_park_queue_.end(); ++it) {
        if (it->key_hash == key && it->entry.tenant_ns == entry.tenant_ns &&
            it->entry.tokens == entry.tokens && it->entry.image_digests == entry.image_digests) {
            bg_park_queued_bytes_ -= it->blob.size();
            bg_park_queue_.erase(it);
            break;
        }
    }
    while (!bg_park_queue_.empty() &&
           bg_park_queued_bytes_ + blob.size() > k_max_bg_park_bytes) {
        bg_park_queued_bytes_ -= bg_park_queue_.front().blob.size();
        bg_park_queue_.pop_front();
        perf::state().note("tier_bg_park_coalesce",
                           "background KV disk park queue dropped stale entry under budget cap");
    }
    bg_park_queued_bytes_ += blob.size();
    bg_park_queue_.push_back(BgParkJob{std::move(entry), std::move(blob), key});
    lock.unlock();
    bg_park_cv_.notify_one();
}

void Loop::cancel_bg_park() noexcept {
    {
        std::lock_guard lock(bg_park_mu_);
        bg_park_stopping_ = true;
        bg_park_queue_.clear();
        bg_park_queued_bytes_ = 0;
    }
    bg_park_cv_.notify_all();
    bg_park_idle_cv_.notify_all();
}

void Loop::drain_bg_park() noexcept {
    if (!bg_park_worker_.joinable()) return;
    std::unique_lock lock(bg_park_mu_);
    bg_park_idle_cv_.wait(
        lock, [&] { return (bg_park_stopping_ || bg_park_queue_.empty()) && !bg_park_busy_; });
}

void Loop::stop_bg_park() noexcept {
    cancel_bg_park();
    if (bg_park_worker_.joinable()) bg_park_worker_.join();
}

void Loop::bg_park_main() noexcept {
    for (;;) {
        BgParkJob job{};
        {
            std::unique_lock lock(bg_park_mu_);
            bg_park_cv_.wait(lock, [&] { return bg_park_stopping_ || !bg_park_queue_.empty(); });
            if (bg_park_stopping_) {
                bg_park_queue_.clear();
                bg_park_queued_bytes_ = 0;
                bg_park_idle_cv_.notify_all();
                return;
            }
            if (bg_park_queue_.empty()) {
                bg_park_idle_cv_.notify_all();
                continue;
            }
            job = std::move(bg_park_queue_.front());
            bg_park_queue_.pop_front();
            bg_park_queued_bytes_ -= job.blob.size();
            bg_park_busy_ = true;
        }
        try {
            if (store_ != nullptr) {
                const auto id = store_->park_bytes(job.entry, job.blob);
                if (id.has_value() && *id != 0) {
                    (void)kv_pool_.attach_tier_entry(job.entry.tokens, job.entry.image_digests,
                                                     job.entry.tenant_ns, *id);
                }
            }
        } catch (const std::exception& e) {
            perf::state().note("tier_bg_park_failed", e.what());
        } catch (...) {
            perf::state().note("tier_bg_park_failed",
                               "background KV tier park threw an unknown exception");
        }
        {
            std::lock_guard lock(bg_park_mu_);
            bg_park_busy_ = false;
            if (bg_park_stopping_) {
                bg_park_queue_.clear();
                bg_park_queued_bytes_ = 0;
                bg_park_idle_cv_.notify_all();
                return;
            }
            if (bg_park_queue_.empty()) bg_park_idle_cv_.notify_all();
        }
    }
}

}  // namespace seppia::engine
