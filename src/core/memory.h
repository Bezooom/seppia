#pragma once

#include "core/math.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>

namespace seppia::cuda {

inline constexpr std::size_t k_default_pin_headroom_bytes = std::size_t{512} << 20;

bool has_driver() noexcept;

class DeviceGuard {
  public:
    explicit DeviceGuard(int device);
    ~DeviceGuard() noexcept;

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

  private:
    int prev_ = -1;
    bool switched_ = false;
};

class NothrowDeviceGuard {
  public:
    explicit NothrowDeviceGuard(int device) noexcept;
    ~NothrowDeviceGuard() noexcept;

    NothrowDeviceGuard(const NothrowDeviceGuard&) = delete;
    NothrowDeviceGuard& operator=(const NothrowDeviceGuard&) = delete;

  private:
    int prev_ = -1;
    bool switched_ = false;
};

class DeviceBuffer {
  public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(std::size_t bytes);
    ~DeviceBuffer() noexcept;

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void zero_async(Stream stream);
    void copy_from_host_async(const void* src, std::size_t count_bytes, Stream stream,
                              std::size_t offset_bytes = 0);

    void* data() const noexcept { return data_; }
    std::size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    void require_range(std::size_t offset_bytes, std::size_t count_bytes, const char* op) const;

    void* data_ = nullptr;
    std::size_t bytes_ = 0;
};

class PinnedHost {
  public:
    PinnedHost() noexcept = default;
    explicit PinnedHost(std::size_t bytes, std::size_t headroom_bytes = 0);
    ~PinnedHost() noexcept;

    PinnedHost(const PinnedHost&) = delete;
    PinnedHost& operator=(const PinnedHost&) = delete;
    PinnedHost(PinnedHost&& other) noexcept;
    PinnedHost& operator=(PinnedHost&& other) noexcept;

    static PinnedHost unpinned(std::size_t bytes);
    static std::size_t total_pinned_bytes() noexcept;

    bool pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes = 0,
             const char* perf_key = "host_pin_pageable", std::string* error_out = nullptr);
    void unpin() noexcept;

    std::byte* data() const noexcept { return data_; }
    void* device_ptr() const noexcept;
    void* device_ptr(std::string* error_out) const;
    std::size_t bytes() const noexcept { return bytes_; }
    bool is_pinned() const noexcept { return is_pinned_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    struct UnpinnedTag {};

    PinnedHost(std::size_t bytes, UnpinnedTag);

    std::byte* data_ = nullptr;
    std::byte* pinned_base_ = nullptr;
    void* device_ptr_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t pinned_bytes_ = 0;
    bool is_pinned_ = false;
};

class MappedHost {
  public:
    MappedHost() noexcept = default;
    explicit MappedHost(std::size_t bytes);
    ~MappedHost() noexcept;

    MappedHost(const MappedHost&) = delete;
    MappedHost& operator=(const MappedHost&) = delete;
    MappedHost(MappedHost&& other) noexcept;
    MappedHost& operator=(MappedHost&& other) noexcept;

    void* data() const noexcept { return data_; }
    void* device_ptr() const noexcept { return device_ptr_; }
    std::size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    void reset() noexcept;

  private:
    void* data_ = nullptr;
    void* device_ptr_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t reserved_bytes_ = 0;
};

namespace detail {

inline std::string format_mib(std::size_t bytes) {
    char buf[32];
    const double mib = static_cast<double>(bytes) / static_cast<double>(std::size_t{1} << 20);
    std::snprintf(buf, sizeof(buf), "%.1f", mib);
    return buf;
}

constexpr std::optional<std::size_t> align_pin_bytes(std::size_t bytes,
                                                     std::size_t page_bytes) noexcept {
    if (bytes == 0 || page_bytes == 0) return std::nullopt;
    if (bytes > std::numeric_limits<std::size_t>::max() - (page_bytes - 1)) return std::nullopt;
    return math::align_up(bytes, page_bytes);
}

constexpr bool fits_pin_quota(std::size_t bytes, std::size_t pinned_bytes, std::size_t limit_bytes,
                              std::size_t page_bytes) noexcept {
    const auto span = align_pin_bytes(bytes, page_bytes);
    return span.has_value() && *span <= limit_bytes && pinned_bytes <= limit_bytes - *span;
}

inline std::string format_pin_quota_error(std::size_t span_bytes, std::size_t pinned_bytes,
                                          std::size_t limit_bytes) {
    return "requested " + format_mib(span_bytes) + " MiB + currently pinned " +
           format_mib(pinned_bytes) + " MiB exceeds host pin limit " + format_mib(limit_bytes) +
           " MiB (override via SEPPIA_HOST_PIN_LIMIT_MB)";
}

inline bool fits_ram_headroom(std::optional<std::size_t> avail_bytes, std::size_t span_bytes,
                              std::size_t headroom_bytes, std::string* error_out) {
    if (span_bytes == 0) {
        if (error_out) *error_out = "requested 0 bytes";
        return false;
    }
    if (!avail_bytes.has_value()) return true;
    const std::size_t avail = *avail_bytes;
    if (span_bytes > avail || headroom_bytes > avail - span_bytes) {
        if (error_out) {
            *error_out = "requested " + format_mib(span_bytes) +
                         " MiB exceeds available host RAM " + format_mib(avail) +
                         " MiB (headroom " + format_mib(headroom_bytes) + " MiB)";
        }
        return false;
    }
    return true;
}

enum class PinCheckResult : uint8_t {
    ok,
    low_host_ram,
    pin_quota,
};

template <typename MeasureAvailFn, typename TrimFn>
PinCheckResult check_pin_headroom_with_trim(std::size_t span_bytes, std::size_t headroom_bytes,
                                            std::size_t pinned_bytes, std::size_t pin_limit_bytes,
                                            std::size_t page_bytes,
                                            MeasureAvailFn&& measure_avail_bytes, TrimFn&& trim_fn,
                                            std::string* error_out = nullptr) {
    if (error_out) error_out->clear();
    if (span_bytes == 0) {
        if (error_out) *error_out = "requested 0 bytes";
        return PinCheckResult::low_host_ram;
    }
    const bool quota_ok = fits_pin_quota(span_bytes, pinned_bytes, pin_limit_bytes, page_bytes);
    if (fits_ram_headroom(measure_avail_bytes(), span_bytes, headroom_bytes, error_out)) {
        if (!quota_ok) {
            if (error_out) {
                *error_out = format_pin_quota_error(span_bytes, pinned_bytes, pin_limit_bytes);
            }
            return PinCheckResult::pin_quota;
        }
        return PinCheckResult::ok;
    }
    if (!quota_ok) return PinCheckResult::low_host_ram;
    trim_fn();
    if (fits_ram_headroom(measure_avail_bytes(), span_bytes, headroom_bytes, error_out)) {
        if (error_out) error_out->clear();
        return PinCheckResult::ok;
    }
    return PinCheckResult::low_host_ram;
}

}  // namespace detail

std::optional<PinnedHost> try_pin(std::size_t bytes,
                                  std::size_t headroom_bytes = k_default_pin_headroom_bytes,
                                  std::string* error_out = nullptr,
                                  const char* perf_key = "host_pin_pageable");
std::optional<MappedHost> try_map(std::size_t bytes,
                                  std::size_t headroom_bytes = k_default_pin_headroom_bytes);

}  // namespace seppia::cuda
