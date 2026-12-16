#pragma once

#include "core/math.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <limits>
#include <string>

namespace seppia::tier::detail {

constexpr std::size_t align_down_pages(std::size_t bytes, std::size_t page_bytes) noexcept {
    if (page_bytes == 0) return bytes;
    return (bytes / page_bytes) * page_bytes;
}

constexpr std::size_t step_auto_host_bytes(std::size_t current_bytes,
                                           std::size_t full_snapshot_bytes,
                                           std::size_t page_bytes) noexcept {
    if (current_bytes == 0) return 0;
    const std::size_t min_bytes =
        full_snapshot_bytes > 0
            ? (page_bytes > 0 && full_snapshot_bytes <=
                                     std::numeric_limits<std::size_t>::max() - (page_bytes - 1)
                   ? math::align_up(full_snapshot_bytes, page_bytes)
                   : full_snapshot_bytes)
            : page_bytes;
    if (current_bytes <= min_bytes) return 0;
    const std::size_t stepped = align_down_pages((current_bytes / 4) * 3, page_bytes);
    if (stepped >= current_bytes) return 0;
    if (stepped < min_bytes) return min_bytes;
    return stepped;
}

template <class TryFn>
auto retry_auto_host(std::size_t initial_budget_bytes, std::size_t full_snapshot_bytes,
                     std::size_t page_bytes, TryFn&& try_alloc,
                     std::size_t* chosen_budget_bytes = nullptr,
                     std::string* last_error = nullptr)
    -> decltype(try_alloc(initial_budget_bytes)) {
    if (last_error) last_error->clear();
    std::size_t budget_bytes = align_down_pages(initial_budget_bytes, page_bytes);
    while (budget_bytes > 0) {
        try {
            auto result = try_alloc(budget_bytes);
            if (chosen_budget_bytes) *chosen_budget_bytes = budget_bytes;
            return result;
        } catch (const std::exception& e) {
            if (last_error) *last_error = e.what();
        }
        budget_bytes = step_auto_host_bytes(budget_bytes, full_snapshot_bytes, page_bytes);
    }
    if (chosen_budget_bytes) *chosen_budget_bytes = 0;
    return {};
}

}  // namespace seppia::tier::detail
