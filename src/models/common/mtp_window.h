#pragma once

#include "core/math.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>

namespace seppia::models {

inline constexpr int k_mtp_max_batch_slots = 16;

enum class MtpGraphMode : uint8_t {
    advance_full = 0,
    propose_full = 1,
    advance_d1 = 2,
    propose_d1 = 3,
    tail_after_d1 = 4,
    commit_kv = 5,
    batch_propose = 6,
};

struct MtpGraphKey {
    MtpGraphMode mode = MtpGraphMode::advance_full;
    int accepted = 0;
    int steps = 0;
    int draft_vocab = 0;
    const void* taps_ptr = nullptr;
    int exec_slots = 1;
    bool stochastic = false;
    bool operator==(const MtpGraphKey&) const noexcept = default;
};

constexpr int bucket_mtp_batch_slots(int active) noexcept {
    if (active <= 1) return 1;
    if (active <= 2) return 2;
    if (active <= 4) return 4;
    if (active <= 8) return 8;
    if (active <= 12) return 12;
    return k_mtp_max_batch_slots;
}

constexpr std::size_t mtp_slot_caps_bytes(std::size_t per_k, std::size_t per_v,
                                          std::size_t per_aux, std::size_t hidden_bytes,
                                          std::size_t align) noexcept {
    return math::align_up(per_k, align) + math::align_up(per_v, align) +
           (per_aux > 0 ? math::align_up(per_aux, align) : std::size_t{0}) +
           math::align_up(hidden_bytes, align);
}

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
