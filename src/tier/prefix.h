#pragma once

#include "seppia/tier.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace seppia::tier {

inline bool is_superseded_by(const Entry& existing, const Entry& incoming) noexcept {
    if (existing.tenant_ns != incoming.tenant_ns) return false;
    if (existing.image_digests != incoming.image_digests) return false;
    if (existing.tokens.size() > incoming.tokens.size()) return false;
    return std::equal(existing.tokens.begin(), existing.tokens.end(), incoming.tokens.begin());
}

inline bool image_digests_match_prefix(std::span<const ImageDigest> stored,
                                       std::span<const ImageDigest> query,
                                       int64_t prefix_tokens) noexcept {
    std::size_t si = 0;
    std::size_t qi = 0;
    while (si < stored.size() && stored[si].start_token < prefix_tokens) {
        if (qi >= query.size()) return false;
        if (!(stored[si] == query[qi])) return false;
        ++si;
        ++qi;
    }
    if (qi < query.size() && query[qi].start_token < prefix_tokens) return false;
    return true;
}

template <class SlotT>
std::optional<PrefixMatch> find_longest_prefix(
    const std::vector<SlotT>& slots, std::span<const int32_t> prompt, int min_tokens, Location loc,
    bool allow_equal = false, uint64_t tenant_ns = 0,
    std::span<const ImageDigest> image_digests = {}) noexcept {
    const std::size_t min_len = min_tokens > 0 ? static_cast<std::size_t>(min_tokens) : 0;
    const SlotT* best = nullptr;
    for (const SlotT& s : slots) {
        if constexpr (requires { s.is_restorable; }) {
            if (!s.is_restorable) continue;
        }
        const Entry& entry = s.meta->entry;
        if (entry.tenant_ns != tenant_ns) continue;
        const auto& toks = entry.tokens;
        if (toks.size() < min_len ||
            (allow_equal ? toks.size() > prompt.size() : toks.size() >= prompt.size())) {
            continue;
        }
        if (best && toks.size() <= best->meta->entry.tokens.size()) continue;
        if (!image_digests_match_prefix(entry.image_digests, image_digests,
                                        static_cast<int64_t>(toks.size()))) {
            continue;
        }
        if (std::equal(toks.begin(), toks.end(), prompt.begin())) {
            best = &s;
        }
    }
    if (!best) return std::nullopt;
    return PrefixMatch{best->id, static_cast<int>(best->meta->entry.tokens.size()), loc};
}

}  // namespace seppia::tier
