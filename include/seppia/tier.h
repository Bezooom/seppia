#pragma once

#include "seppia/kv.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::tier {

enum class Kind : uint8_t {
    host_ram,
    disk,
    host_and_disk,
};

enum class Location : uint8_t {
    host_ram,
    disk,
};

enum class HostMode : uint8_t {
    auto_size,
    fixed_bytes,
    disabled,
};

enum class CacheIsolation : uint8_t {
    global = 0,
    tenant = 1,
    off = 2,
};

inline constexpr auto k_cache_isolation_names =
    std::to_array<std::pair<std::string_view, CacheIsolation>>({
        {"global", CacheIsolation::global},
        {"tenant", CacheIsolation::tenant},
        {"off", CacheIsolation::off},
    });

constexpr std::string_view name_of(CacheIsolation mode) noexcept {
    return lookup_name(k_cache_isolation_names, mode);
}

constexpr std::optional<CacheIsolation> parse_cache_isolation(std::string_view text) noexcept {
    return lookup_value(k_cache_isolation_names, text);
}

enum class RecurrentStateDtype : uint8_t {
    fp32 = 0,
    fp16 = 1,
    bf16 = 2,
};

inline constexpr auto k_recurrent_state_dtype_names =
    std::to_array<std::pair<std::string_view, RecurrentStateDtype>>({
        {"fp32", RecurrentStateDtype::fp32},
        {"fp16", RecurrentStateDtype::fp16},
        {"bf16", RecurrentStateDtype::bf16},
    });

constexpr std::string_view name_of(RecurrentStateDtype dtype) noexcept {
    return lookup_name(k_recurrent_state_dtype_names, dtype);
}

struct ImageDigest {
    int32_t start_token = 0;
    int32_t token_count = 0;
    std::array<uint64_t, 4> sha256{};

    constexpr bool operator==(const ImageDigest&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<ImageDigest>);
static_assert(!std::is_polymorphic_v<ImageDigest>);

struct Fingerprint {
    uint64_t model_hash = 0;
    uint64_t policy_hash = 0;
    uint64_t edit_hash = 0;
    uint64_t drafter_hash = 0;
    kv::Format kv_format = kv::Format::int8;
    uint32_t layout_version = 4;
    uint32_t kv_page_tokens = 16;
    RecurrentStateDtype recurrent_state_dtype = RecurrentStateDtype::fp32;

    constexpr bool operator==(const Fingerprint&) const noexcept = default;
};

struct Entry {
    std::vector<int32_t> tokens;
    std::vector<int32_t> drafter_context;
    std::vector<int32_t> runtime_metadata;
    bool warmed_prefix = false;
    uint64_t tenant_ns = 0;
    std::vector<ImageDigest> image_digests;
};

struct Meta {
    uint64_t id = 0;
    Entry entry;
    std::size_t payload_bytes = 0;
    Location resident = Location::host_ram;
};

struct PrefixMatch {
    uint64_t id = 0;
    int matched_tokens = 0;
    Location resident = Location::host_ram;
};

struct Usage {
    int slots_used = 0;
    std::size_t used_bytes = 0;
    std::size_t budget_bytes = 0;
};

struct Stats {
    std::optional<Usage> host;
    std::optional<Usage> disk;
};

struct Settings {
    HostMode host_mode = HostMode::auto_size;
    std::size_t host_budget_bytes = 0;
    std::optional<std::filesystem::path> disk_dir;
    std::optional<std::size_t> disk_budget_bytes;
    int min_park_tokens = 256;
};

class Store {
  public:
    virtual ~Store() = default;

    virtual Kind kind() const noexcept = 0;
    virtual std::optional<PrefixMatch> find_prefix(
        std::span<const int32_t> prompt, int min_tokens, uint64_t tenant_ns = 0,
        std::span<const ImageDigest> images = {}) const = 0;
    virtual std::shared_ptr<const Meta> meta(uint64_t id) const = 0;

    virtual std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                         Stream stream, uint64_t protected_id = 0) = 0;
    virtual bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) = 0;

    virtual std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                               uint64_t protected_id = 0) = 0;
    virtual bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) = 0;

    virtual void remove(uint64_t id) = 0;
    virtual void clear() = 0;
    virtual Stats stats() const = 0;
};

inline constexpr std::size_t k_default_disk_budget_bytes = std::size_t{16} << 30;

std::unique_ptr<Store> make(const Settings& settings, const Fingerprint& fingerprint,
                            std::size_t full_snapshot_bytes);

}  // namespace seppia::tier
