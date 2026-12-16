#pragma once

#include "seppia/kv.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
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

struct Fingerprint {
    uint64_t model_hash = 0;
    uint64_t policy_hash = 0;
    uint64_t edit_hash = 0;
    uint64_t drafter_hash = 0;
    kv::Format kv_format = kv::Format::int8;
    uint32_t layout_version = 4;

    constexpr bool operator==(const Fingerprint&) const noexcept = default;
};

struct Entry {
    std::vector<int32_t> tokens;
    std::vector<int32_t> drafter_context;
    std::vector<int32_t> runtime_metadata;
    bool warmed_prefix = false;
    uint64_t tenant_ns = 0;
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
    std::optional<std::size_t> planned_host_budget_bytes;
    std::optional<std::filesystem::path> disk_dir;
    std::optional<std::size_t> disk_budget_bytes;
    int min_park_tokens = 256;
};

class Store {
  public:
    virtual ~Store() = default;

    virtual Kind kind() const noexcept = 0;
    virtual std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                                   int min_tokens,
                                                   uint64_t tenant_ns = 0) const = 0;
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
