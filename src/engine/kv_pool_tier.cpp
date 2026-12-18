#include "engine/kv_pool.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace seppia {

std::vector<int32_t> KvPool::collect_path_tokens_locked(int32_t node_id) const {
    std::vector<int32_t> chain;
    for (int32_t n = node_id; n > 0; n = nodes_[static_cast<std::size_t>(n)].parent) {
        chain.push_back(n);
    }
    std::vector<int32_t> tokens;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const RadixNode& node = nodes_[static_cast<std::size_t>(*it)];
        tokens.insert(tokens.end(), node.tokens.begin(), node.tokens.end());
    }
    return tokens;
}

bool KvPool::attach_tier_entry(std::span<const int32_t> prefix_tokens,
                               std::span<const tier::ImageDigest> images, uint64_t tenant_ns,
                               uint64_t tier_store_id) {
    if (tier_store_id == 0) return false;
    std::lock_guard lock(mu_);
    if (cfg_.isolation == tier::CacheIsolation::off) return false;
    const int32_t aligned_tokens =
        align_down_tokens(static_cast<int32_t>(prefix_tokens.size()), cfg_.min_prefix_align_tokens);
    if (aligned_tokens <= 0) return false;

    const uint64_t eff_tenant = effective_tenant(tenant_ns);
    const std::span<const int32_t> aligned_prefix =
        prefix_tokens.subspan(0, static_cast<std::size_t>(aligned_tokens));
    const int32_t total_pages = aligned_tokens / cfg_.page_tokens;

    if (tier_nodes_.empty()) tier_nodes_.emplace_back();

    int32_t cur = 0;
    uint64_t cur_hash = 0;
    for (int32_t p = 0; p < total_pages; ++p) {
        const int32_t tok_off = p * cfg_.page_tokens;
        const std::span<const int32_t> page_toks =
            aligned_prefix.subspan(static_cast<std::size_t>(tok_off),
                                   static_cast<std::size_t>(cfg_.page_tokens));
        bool has_img = false;
        const std::array<uint64_t, 4> img_dig =
            compute_page_image_digest(tok_off, cfg_.page_tokens, images, has_img);
        const uint64_t h = kv_page_chain_hash(cur_hash, eff_tenant, has_img, img_dig, page_toks);

        int32_t next_id = k_invalid_node;
        const auto it = tier_nodes_[static_cast<std::size_t>(cur)].children.find(h);
        if (it != tier_nodes_[static_cast<std::size_t>(cur)].children.end()) {
            for (int32_t cid : it->second) {
                const TierNode& c = tier_nodes_[static_cast<std::size_t>(cid)];
                if (c.tenant_ns == eff_tenant && c.has_image == has_img &&
                    (!has_img || c.image_digest == img_dig) &&
                    static_cast<int32_t>(c.tokens.size()) == cfg_.page_tokens &&
                    std::equal(c.tokens.begin(), c.tokens.end(), page_toks.begin())) {
                    next_id = cid;
                    break;
                }
            }
        }
        if (next_id == k_invalid_node) {
            next_id = static_cast<int32_t>(tier_nodes_.size());
            TierNode node{};
            node.parent = cur;
            node.tenant_ns = eff_tenant;
            node.chain_hash = h;
            node.has_image = has_img;
            node.image_digest = img_dig;
            node.tokens.assign(page_toks.begin(), page_toks.end());
            tier_nodes_.push_back(std::move(node));
            tier_nodes_[static_cast<std::size_t>(cur)].children[h].push_back(next_id);
        }
        cur = next_id;
        cur_hash = h;
    }
    tier_nodes_[static_cast<std::size_t>(cur)].tier_store_id = tier_store_id;

    const int32_t l1_id = find_or_split_node_at_prefix_locked(aligned_prefix, images, eff_tenant);
    if (l1_id > 0) {
        RadixNode& node = nodes_[static_cast<std::size_t>(l1_id)];
        node.tier_store_id = tier_store_id;
        node.last_used_tick = ++lru_clock_;
    }
    return true;
}

uint64_t KvPool::find_tier_entry_id(std::span<const int32_t> prefix_tokens,
                                    std::span<const tier::ImageDigest> images,
                                    uint64_t tenant_ns) const noexcept {
    std::lock_guard lock(mu_);
    if (cfg_.isolation == tier::CacheIsolation::off) return 0;
    const int32_t aligned_tokens =
        align_down_tokens(static_cast<int32_t>(prefix_tokens.size()), cfg_.min_prefix_align_tokens);
    if (aligned_tokens <= 0) return 0;
    const int32_t need_pages = aligned_tokens / cfg_.page_tokens;
    const auto [matched_pages, store_id] = match_tier_prefix_locked(
        prefix_tokens.subspan(0, static_cast<std::size_t>(aligned_tokens)), images,
        effective_tenant(tenant_ns), need_pages);
    return (matched_pages == need_pages) ? store_id : 0;
}

int32_t KvPool::find_checkpoint_slot(std::span<const int32_t> prefix_tokens,
                                     std::span<const tier::ImageDigest> images,
                                     uint64_t tenant_ns) const noexcept {
    std::lock_guard lock(mu_);
    const int32_t prefix_len = static_cast<int32_t>(prefix_tokens.size());
    if (cfg_.isolation == tier::CacheIsolation::off || prefix_len == 0 ||
        (prefix_len % cfg_.page_tokens) != 0) {
        return -1;
    }
    const uint64_t eff_tenant = effective_tenant(tenant_ns);
    if (kv::is_sealed(cfg_.kv_format)) {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const SealCheckpoint& ckpt = seal_checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_alive || ckpt.tenant_ns != eff_tenant) continue;
            if (static_cast<int32_t>(ckpt.tokens.size()) != prefix_len) continue;
            if (!std::equal(ckpt.tokens.begin(), ckpt.tokens.end(), prefix_tokens.begin())) {
                continue;
            }
            if (!images_match_prefix(prefix_len, ckpt.images, images)) continue;
            return c;
        }
        return -1;
    }
    const int32_t total_pages = prefix_len / cfg_.page_tokens;
    int32_t cur = 0;
    uint64_t cur_hash = 0;
    int32_t page_idx = 0;
    while (page_idx < total_pages) {
        const int32_t tok_off = page_idx * cfg_.page_tokens;
        const int32_t child_id =
            find_child_at_page_locked(cur, cur_hash, eff_tenant, tok_off, prefix_tokens, images);
        if (child_id == k_invalid_node) return -1;
        const RadixNode& child = nodes_[static_cast<std::size_t>(child_id)];
        const int32_t child_pages = static_cast<int32_t>(child.pages.size());
        if (child_pages > total_pages - page_idx ||
            match_edge_pages_locked(child, tok_off, child_pages, prefix_tokens, images) <
                child_pages) {
            return -1;
        }
        page_idx += child_pages;
        cur = child_id;
        cur_hash = child.page_chain_hashes.back();
    }
    return nodes_[static_cast<std::size_t>(cur)].checkpoint_slot;
}

void KvPool::detach_tier_entry(uint64_t tier_store_id) {
    if (tier_store_id == 0) return;
    std::lock_guard lock(mu_);
    for (RadixNode& node : nodes_) {
        if (node.is_alive && node.tier_store_id == tier_store_id) node.tier_store_id = 0;
    }
    for (TierNode& tnode : tier_nodes_) {
        if (tnode.tier_store_id == tier_store_id) tnode.tier_store_id = 0;
    }
}

void KvPool::clear_tier_entries() {
    std::lock_guard lock(mu_);
    for (RadixNode& node : nodes_) {
        if (node.is_alive) node.tier_store_id = 0;
    }
    tier_nodes_.clear();
    tier_nodes_.emplace_back();
}

std::pair<int32_t, uint64_t> KvPool::match_tier_prefix_locked(
    std::span<const int32_t> prompt, std::span<const tier::ImageDigest> images, uint64_t eff_tenant,
    int32_t max_match_pages) const noexcept {
    if (tier_nodes_.size() <= 1 || max_match_pages <= 0) return {0, 0};

    int32_t cur = 0;
    uint64_t cur_hash = 0;
    int32_t best_pages = 0;
    uint64_t best_id = 0;

    for (int32_t p = 0; p < max_match_pages; ++p) {
        const int32_t tok_off = p * cfg_.page_tokens;
        const std::span<const int32_t> page_toks =
            prompt.subspan(static_cast<std::size_t>(tok_off),
                           static_cast<std::size_t>(cfg_.page_tokens));
        bool has_img = false;
        const std::array<uint64_t, 4> img_dig =
            compute_page_image_digest(tok_off, cfg_.page_tokens, images, has_img);
        const uint64_t h = kv_page_chain_hash(cur_hash, eff_tenant, has_img, img_dig, page_toks);

        const auto it = tier_nodes_[static_cast<std::size_t>(cur)].children.find(h);
        if (it == tier_nodes_[static_cast<std::size_t>(cur)].children.end()) break;

        int32_t next_id = k_invalid_node;
        for (int32_t cid : it->second) {
            const TierNode& c = tier_nodes_[static_cast<std::size_t>(cid)];
            if (c.tenant_ns == eff_tenant && c.has_image == has_img &&
                (!has_img || c.image_digest == img_dig) &&
                static_cast<int32_t>(c.tokens.size()) == cfg_.page_tokens &&
                std::equal(c.tokens.begin(), c.tokens.end(), page_toks.begin())) {
                next_id = cid;
                break;
            }
        }
        if (next_id == k_invalid_node) break;

        cur = next_id;
        cur_hash = h;
        const TierNode& node = tier_nodes_[static_cast<std::size_t>(cur)];
        const int32_t matched_pages = p + 1;
        if (node.tier_store_id != 0 &&
            ((matched_pages * cfg_.page_tokens) % cfg_.min_prefix_align_tokens) == 0) {
            best_pages = matched_pages;
            best_id = node.tier_store_id;
        }
    }
    return {best_pages, best_id};
}

std::vector<KvCachedBranch> KvPool::recent_unparked_branches(int min_tokens,
                                                             std::size_t max_branches) const {
    std::lock_guard lock(mu_);
    std::vector<KvCachedBranch> out;
    if (cfg_.isolation == tier::CacheIsolation::off || max_branches == 0) return out;

    const int floor_tokens = std::max(cfg_.min_prefix_align_tokens, min_tokens);
    if (kv::is_sealed(cfg_.kv_format) && cfg_.branch_mode == models::BranchMode::checkpointed) {
        for (int32_t c = 0; c < cfg_.checkpoint_slots; ++c) {
            const SealCheckpoint& ckpt = seal_checkpoints_[static_cast<std::size_t>(c)];
            if (!ckpt.is_alive) continue;
            const int tok_count = static_cast<int>(ckpt.tokens.size());
            if (tok_count < floor_tokens) continue;
            const int32_t need_pages = tok_count / cfg_.page_tokens;
            const auto [matched_pages, tier_id] =
                match_tier_prefix_locked(ckpt.tokens, ckpt.images, ckpt.tenant_ns, need_pages);
            if (matched_pages == need_pages && tier_id != 0) continue;
            std::vector<int32_t> pages = ckpt.sealed_node_id > 0
                                             ? collect_path_pages_locked(ckpt.sealed_node_id)
                                             : std::vector<int32_t>{};
            pages.insert(pages.end(), ckpt.tail_pages.begin(), ckpt.tail_pages.end());
            KvCachedBranch branch{};
            branch.checkpoint_slot = c;
            branch.tenant_ns = ckpt.tenant_ns;
            branch.last_used_tick = ckpt.last_used_tick;
            branch.page_ids = std::move(pages);
            branch.tokens = ckpt.tokens;
            branch.image_digests = ckpt.images;
            out.push_back(std::move(branch));
        }
    } else {
        for (int32_t nid = 1; nid < static_cast<int32_t>(nodes_.size()); ++nid) {
            const RadixNode& node = nodes_[static_cast<std::size_t>(nid)];
            if (!node.is_alive || node.tier_store_id != 0) continue;
            if (cfg_.branch_mode == models::BranchMode::checkpointed) {
                if (node.checkpoint_slot < 0) continue;
            } else {
                if (node.child_count > 0) continue;
            }
            std::vector<int32_t> pages = collect_path_pages_locked(nid);
            const int tok_count = static_cast<int>(pages.size()) * cfg_.page_tokens;
            if (tok_count < floor_tokens) continue;
            KvCachedBranch branch{};
            branch.checkpoint_slot = node.checkpoint_slot;
            branch.tenant_ns = node.tenant_ns;
            branch.last_used_tick = node.last_used_tick;
            branch.page_ids = std::move(pages);
            branch.tokens = collect_path_tokens_locked(nid);
            branch.image_digests = node.checkpoint_images;
            out.push_back(std::move(branch));
        }
    }
    std::sort(out.begin(), out.end(), [](const KvCachedBranch& a, const KvCachedBranch& b) noexcept {
        return a.last_used_tick > b.last_used_tick;
    });
    if (out.size() > max_branches) out.resize(max_branches);
    return out;
}

}  // namespace seppia
