#pragma once

#include "models/common/batch.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/tier.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <unordered_map>
#include <vector>

namespace seppia {

struct KvPoolConfig {
    int page_tokens = 16;
    int min_prefix_align_tokens = 16;
    int max_slots = 1;
    int reserved_max_pages = 0;
    int mapped_pages = 0;
    int grow_step_pages = 512;
    int checkpoint_slots = 0;
    models::BranchMode branch_mode = models::BranchMode::any_page;
    tier::CacheIsolation isolation = tier::CacheIsolation::global;
    kv::Format kv_format = kv::Format::fp8;
};

struct KvMatchResult {
    int reused_tokens = 0;
    int32_t checkpoint_slot = -1;
    uint64_t tier_store_id = 0;
    std::vector<int32_t> page_ids;
    std::vector<int32_t> checkpoint_tail_pages;
};

struct KvStepReserveRequest {
    int32_t slot_id = -1;
    int32_t extra_pages = 0;
};

struct KvStepAllocation {
    int32_t slot_id = -1;
    int32_t logical_page_idx = -1;
    int32_t page_id = -1;
};

struct KvSealResult {
    int newly_sealed_pages = 0;
    int deduplicated_pages = 0;
};

struct KvCowResult {
    int32_t old_page_id = -1;
    int32_t new_page_id = -1;
    bool is_copied = false;
    bool is_ok = false;
};

struct KvEvictedCheckpoint {
    int32_t checkpoint_slot = -1;
    uint64_t tenant_ns = 0;
    int matched_tokens = 0;
    std::vector<int32_t> page_ids;
    std::vector<int32_t> tokens;
    std::vector<tier::ImageDigest> image_digests;
};

struct KvCachedBranch {
    int32_t checkpoint_slot = -1;
    uint64_t tenant_ns = 0;
    uint64_t last_used_tick = 0;
    std::vector<int32_t> page_ids;
    std::vector<int32_t> tokens;
    std::vector<tier::ImageDigest> image_digests;
};

struct KvCheckpointResult {
    int32_t checkpoint_slot = -1;
    bool is_newly_attached = false;
    std::optional<KvEvictedCheckpoint> evicted;
    std::vector<int32_t> tail_src_pages;
    std::vector<int32_t> tail_dst_pages;
};

struct KvPreemptedSlot {
    int32_t slot_id = -1;
    uint64_t request_id = 0;
    int freed_pages = 0;
};

struct KvSlotSnapshot {
    int32_t slot_id = -1;
    uint64_t request_id = 0;
    uint64_t admit_order = 0;
    int32_t page_count = 0;
};

struct KvPoolStats {
    int reserved_max_pages = 0;
    int mapped_pages = 0;
    int free_pages = 0;
    int active_pages = 0;
    int cached_unpinned_pages = 0;
    int active_slots = 0;
    int max_slots = 0;
    int checkpoint_slots_used = 0;
    int checkpoint_slots_total = 0;
    int radix_nodes = 0;
    uint64_t prefix_queries = 0;
    uint64_t prefix_hit_tokens = 0;
    uint64_t prefix_query_tokens = 0;
    uint64_t evictions = 0;
    uint64_t preemptions = 0;
};

std::array<uint64_t, 4> sha256_bytes(std::span<const uint8_t> data) noexcept;

std::vector<tier::ImageDigest> compute_image_digests(std::span<const PromptImage> images,
                                                     const image::GridSpec& grid);

std::array<uint64_t, 4> compute_page_image_digest(int page_start_token, int page_tokens,
                                                  std::span<const tier::ImageDigest> images,
                                                  bool& has_image_out) noexcept;

uint64_t kv_page_chain_hash(uint64_t parent_hash, uint64_t tenant_ns, bool has_image,
                            const std::array<uint64_t, 4>& image_digest,
                            std::span<const int32_t> tokens) noexcept;

class KvPool {
  public:
    explicit KvPool(const KvPoolConfig& config);
    KvPool(const KvPool&) = delete;
    KvPool& operator=(const KvPool&) = delete;

    KvMatchResult match_prefix(std::span<const int32_t> prompt,
                               std::span<const tier::ImageDigest> images = {},
                               uint64_t tenant_ns = 0);

    int32_t admit_slot(uint64_t request_id, const KvMatchResult& match, int initial_extra_pages,
                       uint64_t tenant_ns = 0, int32_t preferred_slot_id = -1);

    void rebind_slot_request(int32_t slot_id, uint64_t request_id);

    bool try_reserve_step(std::span<const KvStepReserveRequest> requests,
                          std::vector<KvStepAllocation>& out_allocs);

    bool reserve_slot_pages(int32_t slot_id, int32_t extra_pages,
                            std::vector<int32_t>& out_new_pages);

    void trim_tail_pages(int32_t slot_id, int32_t keep_pages);

    KvCowResult cow_page(int32_t slot_id, int32_t logical_page_idx);

    KvSealResult seal_pages(int32_t slot_id, std::span<const int32_t> all_tokens,
                            std::span<const tier::ImageDigest> images = {},
                            bool force_seal_tail = false);

    KvCheckpointResult attach_checkpoint(int32_t slot_id, std::span<const int32_t> prefix_tokens,
                                         std::span<const tier::ImageDigest> images = {},
                                         bool is_intermediate = false);

    bool attach_tier_entry(std::span<const int32_t> prefix_tokens,
                           std::span<const tier::ImageDigest> images, uint64_t tenant_ns,
                           uint64_t tier_store_id);

    uint64_t find_tier_entry_id(std::span<const int32_t> prefix_tokens,
                                std::span<const tier::ImageDigest> images,
                                uint64_t tenant_ns) const noexcept;

    int32_t find_checkpoint_slot(std::span<const int32_t> prefix_tokens,
                                 std::span<const tier::ImageDigest> images,
                                 uint64_t tenant_ns) const noexcept;

    void detach_tier_entry(uint64_t tier_store_id);
    void clear_tier_entries();

    std::vector<KvCachedBranch> recent_unparked_branches(int min_tokens,
                                                         std::size_t max_branches = 8) const;

    std::optional<KvPreemptedSlot> preempt_slot(int32_t slot_id);
    void release_slot(int32_t slot_id);

    std::vector<int32_t> slot_pages(int32_t slot_id) const;
    std::vector<KvSlotSnapshot> active_slot_snapshots() const;
    bool is_slot_active(int32_t slot_id) const;
    int32_t page_refcount(int32_t page_id) const;

    int grow_mapped(int new_mapped_pages);
    int highest_live_page_id() const;
    int evict_cached_above(int page_limit);
    int shrink_mapped(int desired_mapped_pages);

    KvPoolStats stats() const;
    const KvPoolConfig& config() const noexcept { return cfg_; }
    void verify_invariants() const;

  private:
    static constexpr int32_t k_invalid_node = -1;

    struct PageSlot {
        int32_t refcount = 0;
        int32_t radix_node = k_invalid_node;
        int32_t checkpoint_slot = -1;
        bool is_in_free_heap = false;
    };

    struct SealCheckpoint {
        bool is_alive = false;
        bool is_intermediate = false;
        uint64_t tenant_ns = 0;
        uint64_t last_used_tick = 0;
        int32_t sealed_node_id = k_invalid_node;
        int32_t sealed_pages = 0;
        std::vector<int32_t> tokens;
        std::vector<tier::ImageDigest> images;
        std::vector<int32_t> tail_pages;
    };

    struct RadixNode {
        int32_t parent = k_invalid_node;
        int32_t hash_next = k_invalid_node;
        int32_t child_count = 0;
        int32_t self_pin_count = 0;
        int32_t checkpoint_slot = -1;
        uint64_t tenant_ns = 0;
        uint64_t tier_store_id = 0;
        uint64_t last_used_tick = 0;
        bool is_alive = false;
        bool is_in_evict_queue = false;
        bool is_intermediate_checkpoint = false;
        bool has_any_image = false;
        std::vector<int32_t> pages;
        std::vector<int32_t> tokens;
        std::vector<uint64_t> page_chain_hashes;
        std::vector<uint8_t> page_has_image;
        std::vector<std::array<uint64_t, 4>> page_image_digests;
        std::vector<tier::ImageDigest> checkpoint_images;
        std::unordered_map<uint64_t, int32_t> children;
    };

    struct TierNode {
        int32_t parent = k_invalid_node;
        uint64_t tenant_ns = 0;
        uint64_t chain_hash = 0;
        uint64_t tier_store_id = 0;
        bool has_image = false;
        std::array<uint64_t, 4> image_digest{};
        std::vector<int32_t> tokens;
        std::unordered_map<uint64_t, std::vector<int32_t>> children;
    };

    struct ActiveSlot {
        bool is_active = false;
        uint64_t request_id = 0;
        uint64_t admit_order = 0;
        uint64_t tenant_ns = 0;
        int32_t sealed_pages = 0;
        std::vector<int32_t> pages;
    };

    struct EvictEntry {
        uint64_t tick = 0;
        int32_t node_id = k_invalid_node;

        bool operator>(const EvictEntry& other) const noexcept {
            if (tick != other.tick) return tick > other.tick;
            return node_id > other.node_id;
        }
    };

    uint64_t effective_tenant(uint64_t tenant_ns) const noexcept;
    int32_t align_down_tokens(int32_t tokens, int32_t align) const noexcept;
    int32_t align_down_pages(int32_t page_count) const noexcept;

    int32_t alloc_node_locked();
    void free_node_locked(int32_t node_id);
    void link_child_locked(int32_t parent_id, int32_t child_id);
    void unlink_child_locked(int32_t parent_id, int32_t child_id);
    int32_t find_child_at_page_locked(int32_t parent_id, uint64_t parent_hash, uint64_t tenant_ns,
                                      int32_t tok_off, std::span<const int32_t> tokens,
                                      std::span<const tier::ImageDigest> images) const noexcept;
    int32_t match_edge_pages_locked(const RadixNode& child, int32_t tok_off, int32_t edge_limit,
                                    std::span<const int32_t> tokens,
                                    std::span<const tier::ImageDigest> images) const noexcept;
    static bool images_match_prefix(int32_t prefix_tokens,
                                    std::span<const tier::ImageDigest> expected,
                                    std::span<const tier::ImageDigest> actual) noexcept;
    void release_checkpoint_locked(RadixNode& node) noexcept;
    void release_seal_checkpoint_locked(int32_t ckpt_id);
    void release_seal_checkpoints_for_node_locked(int32_t node_id);
    int32_t node_depth_tokens_locked(int32_t node_id) const noexcept;
    bool is_strict_ancestor_node_locked(int32_t ancestor_id, int32_t descendant_id) const noexcept;
    int32_t node_lca_depth_tokens_locked(int32_t a, int32_t b) const;
    int evict_one_checkpoint_leaf_locked(int need_pages);
    int evict_one_seal_checkpoint_locked(int32_t protected_ckpt);
    KvCheckpointResult attach_seal_checkpoint_locked(int32_t slot_id,
                                                     std::span<const int32_t> prefix_tokens,
                                                     std::span<const tier::ImageDigest> images,
                                                     bool is_intermediate);
    int32_t split_node_locked(int32_t node_id, int32_t split_pages);
    void schedule_evict_if_eligible_locked(int32_t node_id);
    void pin_page_locked(int32_t page_id);
    void unpin_page_locked(int32_t page_id);
    int32_t pop_free_page_locked();
    int32_t pop_free_checkpoint_page_locked(int32_t ckpt_id);
    void push_free_page_locked(int32_t page_id);
    int evict_pages_locked(int need_pages, int32_t protected_ckpt = -1);
    void evict_leaf_node_locked(int32_t node_id);
    void trim_leaf_tail_locked(int32_t node_id, int32_t trim_pages);
    void rebuild_free_heap_locked();
    int32_t find_or_split_node_at_prefix_locked(std::span<const int32_t> prefix_tokens,
                                                std::span<const tier::ImageDigest> images,
                                                uint64_t tenant_ns);
    std::vector<int32_t> collect_path_pages_locked(int32_t node_id) const;
    std::vector<int32_t> collect_path_tokens_locked(int32_t node_id) const;
    std::pair<int32_t, uint64_t> match_tier_prefix_locked(
        std::span<const int32_t> prompt, std::span<const tier::ImageDigest> images,
        uint64_t eff_tenant, int32_t max_match_pages) const noexcept;
    void release_slot_locked(int32_t slot_id);
    int highest_live_page_id_locked() const noexcept;
    bool has_free_slot_locked() const noexcept;
    int32_t alloc_slot_id_locked(int32_t preferred_slot_id) const noexcept;
    void check_slot_active_locked(int32_t slot_id, const char* caller) const;
    void verify_pages_locked() const;
    void verify_nodes_locked() const;

    KvPoolConfig cfg_{};
    mutable std::mutex mu_;
    int mapped_pages_ = 0;
    int free_page_count_ = 0;
    int active_page_count_ = 0;
    int cached_unpinned_page_count_ = 0;
    int active_slot_count_ = 0;
    int alive_radix_nodes_ = 0;
    uint64_t lru_clock_ = 0;
    uint64_t admit_clock_ = 0;
    uint64_t prefix_queries_ = 0;
    uint64_t prefix_hit_tokens_ = 0;
    uint64_t prefix_query_tokens_ = 0;
    uint64_t evictions_ = 0;
    uint64_t preemptions_ = 0;

    std::vector<PageSlot> pages_;
    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> free_pages_;
    std::vector<ActiveSlot> slots_;
    std::vector<RadixNode> nodes_;
    std::vector<int32_t> free_nodes_;
    std::priority_queue<EvictEntry, std::vector<EvictEntry>, std::greater<EvictEntry>> evict_heap_;
    std::vector<int32_t> free_checkpoint_slots_;
    std::vector<int32_t> checkpoint_owner_node_;
    std::vector<SealCheckpoint> seal_checkpoints_;
    std::vector<TierNode> tier_nodes_;
};

}  // namespace seppia
