#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

struct CUstream_st;

// Work around nvcc 12.4 + libstdc++ 13 rejecting constexpr seppia_to_array on braced lists
// ("attempt to access expired storage"). Equivalent element-wise copy.
template <class T, std::size_t N>
constexpr std::array<T, N> seppia_to_array(const T (&src)[N]) noexcept {
    std::array<T, N> out{};
    for (std::size_t i = 0; i < N; ++i) out[i] = src[i];
    return out;
}

namespace seppia {

using Stream = CUstream_st*;

struct HostMemInfo {
    std::size_t total_bytes = 0;
    std::size_t available_bytes = 0;
    std::size_t commit_available_bytes = 0;
    std::size_t reclaimable_ws_bytes = 0;

    constexpr std::size_t effective_available_bytes() const noexcept {
        return total_bytes > 0 ? std::min(available_bytes, commit_available_bytes) : std::size_t{0};
    }
};

static_assert(std::is_trivially_copyable_v<HostMemInfo>);

constexpr std::size_t default_host_pin_limit_bytes(std::size_t total_bytes,
                                                   bool is_windows) noexcept {
    if (total_bytes == 0) return 0;
    constexpr std::size_t k_os_reserve_bytes = std::size_t{4} << 30;
    const std::size_t frac_bytes =
        is_windows ? (total_bytes / 2)
                   : (total_bytes > k_os_reserve_bytes
                          ? ((total_bytes / 4) * 3 + ((total_bytes % 4) * 3) / 4)
                          : (total_bytes / 2));
    return total_bytes > k_os_reserve_bytes ? std::min(frac_bytes, total_bytes - k_os_reserve_bytes)
                                            : frac_bytes;
}

template <class Ptr>
struct BasicDeviceSpan {
    Ptr ptr = nullptr;
    std::size_t row_bytes = 0;
    std::size_t stride_bytes = 0;
    std::size_t rows = 0;

    constexpr std::size_t effective_stride_bytes() const noexcept {
        return stride_bytes == 0 ? row_bytes : stride_bytes;
    }

    constexpr std::size_t packed_bytes() const noexcept { return row_bytes * rows; }

    template <class OtherPtr>
        requires(std::is_same_v<Ptr, const void*> && std::is_same_v<OtherPtr, void*>)
    constexpr BasicDeviceSpan(BasicDeviceSpan<OtherPtr> other) noexcept
        : ptr(other.ptr),
          row_bytes(other.row_bytes),
          stride_bytes(other.stride_bytes),
          rows(other.rows) {}

    constexpr BasicDeviceSpan() noexcept = default;
    constexpr BasicDeviceSpan(Ptr p, std::size_t rb, std::size_t sb = 0, std::size_t r = 1) noexcept
        : ptr(p), row_bytes(rb), stride_bytes(sb), rows(r) {}
};

using DeviceSpan = BasicDeviceSpan<void*>;
using ConstDeviceSpan = BasicDeviceSpan<const void*>;

static_assert(std::is_trivially_copyable_v<DeviceSpan>);
static_assert(std::is_trivially_copyable_v<ConstDeviceSpan>);

template <class Enum, std::size_t N>
constexpr std::string_view lookup_name(
    const std::array<std::pair<std::string_view, Enum>, N>& table, Enum val) noexcept {
    for (const auto& [name, entry] : table) {
        if (entry == val) return name;
    }
    return "unknown";
}

template <class Enum, std::size_t N>
constexpr std::optional<Enum> lookup_value(
    const std::array<std::pair<std::string_view, Enum>, N>& table, std::string_view key) noexcept {
    for (const auto& [name, entry] : table) {
        if (name == key) return entry;
    }
    return std::nullopt;
}

enum class PleIoPreference : uint8_t {
    auto_pick,
    direct,
    mmap,
    ram,
};

inline constexpr auto k_ple_io_names =
    seppia_to_array<std::pair<std::string_view, PleIoPreference>>({
        {"auto", PleIoPreference::auto_pick},
        {"direct", PleIoPreference::direct},
        {"mmap", PleIoPreference::mmap},
        {"ram", PleIoPreference::ram},
    });

constexpr std::string_view name_of(PleIoPreference p) noexcept {
    return lookup_name(k_ple_io_names, p);
}

enum class SpillMode : uint8_t {
    auto_pick = 0,
    hybrid = 1,
    gpu = 2,
};

inline constexpr auto k_spill_mode_names =
    seppia_to_array<std::pair<std::string_view, SpillMode>>({
        {"auto", SpillMode::auto_pick},
        {"hybrid", SpillMode::hybrid},
        {"gpu", SpillMode::gpu},
    });

constexpr std::string_view name_of(SpillMode m) noexcept {
    return lookup_name(k_spill_mode_names, m);
}

constexpr std::optional<SpillMode> parse_spill_mode(std::string_view s) noexcept {
    return lookup_value(k_spill_mode_names, s);
}

}  // namespace seppia
