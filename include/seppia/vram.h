#pragma once

#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>

namespace seppia::vram {

inline constexpr std::size_t k_ctx_overhead_bytes = std::size_t{450} << 20;
inline constexpr std::size_t k_min_safety_bytes = std::size_t{128} << 20;
inline constexpr std::size_t k_max_safety_bytes = std::size_t{512} << 20;

constexpr std::size_t sat_add(std::size_t a, std::size_t b) noexcept {
    return a > std::numeric_limits<std::size_t>::max() - b
               ? std::numeric_limits<std::size_t>::max()
               : a + b;
}

constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept {
    return a > b ? a - b : std::size_t{0};
}

constexpr std::size_t mul_div_floor(std::size_t val, std::size_t num, std::size_t den) noexcept {
    if (den == 0 || val == 0 || num == 0) return 0;
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    const std::size_t q = val / den;
    const std::size_t r = val % den;
    if (q > k_max / num) return k_max;
    const std::size_t high = q * num;
    std::size_t rem_div = 0;
    if (r <= k_max / num) {
        rem_div = (r * num) / den;
    } else {
        std::size_t acc_q = 0;
        std::size_t acc_r = 0;
        std::size_t cur_q = 0;
        std::size_t cur_r = r;
        std::size_t m = num;
        while (m > 0) {
            if ((m & 1u) != 0u) {
                acc_q = sat_add(acc_q, cur_q);
                if (acc_r >= den - cur_r) {
                    acc_q = sat_add(acc_q, 1);
                    acc_r -= (den - cur_r);
                } else {
                    acc_r += cur_r;
                }
            }
            m >>= 1;
            if (m > 0) {
                cur_q = sat_add(cur_q, cur_q);
                if (cur_r >= den - cur_r) {
                    cur_q = sat_add(cur_q, 1);
                    cur_r -= (den - cur_r);
                } else {
                    cur_r += cur_r;
                }
            }
        }
        rem_div = acc_q;
    }
    return sat_add(high, rem_div);
}

constexpr std::size_t safety_bytes(std::size_t raw_bytes) noexcept {
    return std::clamp(raw_bytes / 16, k_min_safety_bytes, k_max_safety_bytes);
}

constexpr std::size_t budget_from_raw(std::size_t raw_bytes) noexcept {
    return sat_sub(raw_bytes, safety_bytes(raw_bytes));
}

constexpr std::size_t budget_floor_bytes(std::size_t initial_free_bytes,
                                         std::size_t budget_bytes) noexcept {
    if (budget_bytes == 0) return 0;
    return sat_sub(initial_free_bytes, sat_sub(budget_bytes, k_ctx_overhead_bytes));
}

constexpr std::size_t effective_floor_bytes(std::size_t os_floor_bytes,
                                            std::size_t initial_free_bytes,
                                            std::size_t budget_bytes) noexcept {
    return std::max(os_floor_bytes, budget_floor_bytes(initial_free_bytes, budget_bytes));
}

constexpr std::size_t usable_above_floor(std::size_t cuda_free_bytes, std::size_t nvml_free_bytes,
                                         bool has_nvml_free, std::size_t floor_bytes) noexcept {
    const std::size_t free_bytes =
        has_nvml_free ? std::min(cuda_free_bytes, nvml_free_bytes) : cuda_free_bytes;
    return sat_sub(free_bytes, std::max(safety_bytes(free_bytes), floor_bytes));
}

constexpr std::size_t usable_from_free(std::size_t cuda_free_bytes, std::size_t nvml_free_bytes,
                                       bool has_nvml_free, std::size_t owned_bytes,
                                       std::size_t cap_bytes,
                                       std::size_t fixed_bytes = 0) noexcept {
    const std::size_t free_bytes =
        has_nvml_free ? std::min(cuda_free_bytes, nvml_free_bytes) : cuda_free_bytes;
    const std::size_t hw_bytes = sat_add(free_bytes, owned_bytes);
    const std::size_t raw_bytes =
        cap_bytes > 0 ? std::min(hw_bytes, sat_sub(cap_bytes, k_ctx_overhead_bytes)) : hw_bytes;
    return sat_sub(budget_from_raw(raw_bytes), fixed_bytes);
}

inline constexpr int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                                  std::span<const std::size_t> extra_block_bytes = {}) noexcept {
    std::size_t acc_bytes = 0;
    int resident = 0;
    for (std::size_t i = 0; i < block_bytes.size(); ++i) {
        const std::size_t extra = i < extra_block_bytes.size() ? extra_block_bytes[i] : 0;
        const std::size_t need_bytes = sat_add(block_bytes[i], extra);
        const std::size_t next_bytes = sat_add(acc_bytes, need_bytes);
        if (next_bytes > avail_bytes) break;
        acc_bytes = next_bytes;
        resident = static_cast<int>(i) + 1;
    }
    return resident;
}

constexpr std::size_t probe_host_budget(const HostMemInfo& mem, std::size_t pinned_bytes,
                                        std::size_t pin_limit_bytes, std::size_t pin_headroom_bytes,
                                        bool has_pin_limit_override, bool is_windows,
                                        bool is_unified_memory) noexcept {
    if (is_unified_memory) return 0;
    const std::size_t pin_rem_bytes = sat_sub(pin_limit_bytes, pinned_bytes);
    if (is_windows) {
        constexpr std::size_t k_win_min_headroom_bytes = std::size_t{2} << 30;
        constexpr std::size_t k_win_max_headroom_bytes = std::size_t{8} << 30;
        constexpr std::size_t k_win_commit_cap_bytes = std::size_t{4352} << 20;
        constexpr std::size_t k_win_48_gib = std::size_t{48} << 30;
        constexpr std::size_t k_win_16_gib = std::size_t{16} << 30;

        const std::size_t avail_headroom_bytes =
            std::max(pin_headroom_bytes,
                     std::clamp(mem.total_bytes / 4, k_win_min_headroom_bytes,
                                k_win_max_headroom_bytes));
        const std::size_t commit_headroom_bytes =
            std::min(k_win_commit_cap_bytes, mem.total_bytes / 4);
        const std::size_t avail_cap_bytes =
            std::min(sat_sub(mem.available_bytes, avail_headroom_bytes),
                     sat_sub(mem.commit_available_bytes, commit_headroom_bytes));
        const std::size_t ratio_cap_bytes =
            has_pin_limit_override
                ? pin_rem_bytes
                : (mem.total_bytes <= k_win_48_gib
                       ? std::min(k_win_16_gib, mul_div_floor(mem.available_bytes, 35, 100))
                       : sat_sub(mem.total_bytes / 2, pinned_bytes));
        return std::min({avail_cap_bytes, ratio_cap_bytes, pin_rem_bytes});
    }
    constexpr std::size_t k_linux_min_headroom_bytes = std::size_t{1} << 30;
    constexpr std::size_t k_linux_max_headroom_bytes = std::size_t{4352} << 20;
    const std::size_t ram_headroom_bytes =
        std::max(pin_headroom_bytes,
                 std::clamp(mem.total_bytes / 8, k_linux_min_headroom_bytes,
                            k_linux_max_headroom_bytes));
    return std::min(pin_rem_bytes, sat_sub(mem.effective_available_bytes(), ram_headroom_bytes));
}

std::size_t usable_bytes(int device_id, std::size_t owned_bytes, std::size_t cap_bytes,
                         std::size_t fixed_bytes = 0);

std::size_t usable_bytes_above_floor(int device_id, std::size_t floor_bytes);

}  // namespace seppia::vram
