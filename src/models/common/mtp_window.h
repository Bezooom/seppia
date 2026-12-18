#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <ranges>
#include <span>

namespace seppia::models {

struct MtpWindow {
    int max_ctx = 0;
    int pos_base = 0;

    int cell_of(int abs_pos) const noexcept { return abs_pos - pos_base; }

    bool contains(int abs_pos) const noexcept {
        const int c = abs_pos - pos_base;
        return c >= 0 && c < max_ctx;
    }

    int remaining_from(int abs_pos) const noexcept {
        const int c = abs_pos - pos_base;
        return (c >= 0 && c < max_ctx) ? (max_ctx - c) : 0;
    }

    void reset() noexcept { pos_base = 0; }

    int reanchor_for_prompt(int start_token_pos, int count) noexcept {
        if (max_ctx <= 0 || count <= 0) return 0;
        const int end_pos = start_token_pos + count - 1;
        if (start_token_pos >= pos_base && end_pos < pos_base + max_ctx) return 0;
        if (count <= max_ctx) {
            pos_base = std::max(0, start_token_pos);
            return 0;
        }
        const int keep = std::max(1, max_ctx / 2);
        const int skip = count - keep;
        pos_base = std::max(0, start_token_pos + skip);
        return skip;
    }

    void reanchor_at(int abs_pos) noexcept { pos_base = std::max(0, abs_pos); }

    std::array<int32_t, 2> encode_meta(int pending_hidden_pos) const noexcept {
        return {pending_hidden_pos, pos_base};
    }

    bool can_adopt_meta(std::span<const int32_t> meta) const noexcept {
        if (max_ctx <= 0 || meta.size() != 2) return false;
        const int pos = meta[0];
        const int base = meta[1];
        if (base < 0) return false;
        if (pos == -1) return base == 0;
        return pos >= base && (pos - base) < max_ctx;
    }

    bool decode_meta(std::span<const int32_t> meta, int& out_pos, int& out_base) const noexcept {
        if (!can_adopt_meta(meta)) return false;
        out_pos = meta[0];
        out_base = meta[1];
        return true;
    }
};

constexpr auto mtp_kv_scratch_probe_tokens(int chunk_cap) noexcept {
    return std::views::iota(1, std::max(0, chunk_cap) + 1);
}

}  // namespace seppia::models
