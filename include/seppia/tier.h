#pragma once

#include "seppia/kv.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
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
    seppia_to_array<std::pair<std::string_view, CacheIsolation>>({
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

constexpr uint64_t effective_tenant_ns(CacheIsolation mode, uint64_t tenant_ns) noexcept {
    return mode == CacheIsolation::off ? 0ULL : tenant_ns;
}

enum class RecurrentStateDtype : uint8_t {
    fp32 = 0,
    fp16 = 1,
    bf16 = 2,
};

inline constexpr auto k_recurrent_state_dtype_names =
    seppia_to_array<std::pair<std::string_view, RecurrentStateDtype>>({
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

enum class TierMask : uint8_t {
    none = 0,
    l1_vram = 1u << 0,
    l2_ram = 1u << 1,
    l3_disk = 1u << 2,
    all = l1_vram | l2_ram | l3_disk,
};

constexpr TierMask operator|(TierMask a, TierMask b) noexcept {
    return static_cast<TierMask>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

constexpr TierMask operator&(TierMask a, TierMask b) noexcept {
    return static_cast<TierMask>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

constexpr bool has_tier(TierMask mask, TierMask bit) noexcept {
    return (static_cast<uint8_t>(mask) & static_cast<uint8_t>(bit)) != 0;
}

constexpr std::optional<TierMask> parse_tier_mask(std::string_view name) noexcept {
    if (name == "all") return TierMask::all;
    if (name == "l1" || name == "l1_vram") return TierMask::l1_vram;
    if (name == "l2" || name == "l2_ram") return TierMask::l2_ram;
    if (name == "l3" || name == "l3_disk") return TierMask::l3_disk;
    return std::nullopt;
}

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
    std::optional<std::size_t> planned_host_budget_bytes;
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

    using ChunkWriter =
        std::function<bool(std::size_t offset_bytes, std::size_t chunk_bytes, std::byte* host_dst,
                           bool host_is_pinned, Stream stream)>;
    using ChunkReader =
        std::function<bool(std::size_t offset_bytes, std::size_t chunk_bytes,
                           const std::byte* host_src, bool host_is_pinned, Stream stream)>;

    virtual std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                         Stream stream, uint64_t protected_id = 0) = 0;
    virtual bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) = 0;

    virtual std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                               uint64_t protected_id = 0) = 0;
    virtual bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) = 0;

    virtual std::optional<uint64_t> park_chunked(Entry entry, std::size_t total_bytes,
                                                 const ChunkWriter& write_chunk, Stream stream,
                                                 uint64_t protected_id = 0) {
        std::vector<std::byte> blob(total_bytes);
        if (total_bytes > 0 && !write_chunk(0, total_bytes, blob.data(), false, stream)) {
            return std::nullopt;
        }
        return park_bytes(std::move(entry), blob, protected_id);
    }

    virtual bool restore_chunked(uint64_t id, std::size_t total_bytes,
                                 const ChunkReader& read_chunk, Stream stream) {
        std::vector<std::byte> blob(total_bytes);
        if (!restore_bytes(id, blob)) return false;
        return total_bytes == 0 || read_chunk(0, total_bytes, blob.data(), false, stream);
    }

    virtual void remove(uint64_t id) = 0;
    virtual void clear(TierMask mask = TierMask::all) = 0;
    virtual Stats stats() const = 0;
    virtual std::vector<std::shared_ptr<const Meta>> list_entries() const { return {}; }
    virtual std::size_t flush_to_disk() { return 0; }
};

inline constexpr std::size_t k_default_disk_budget_bytes = std::size_t{16} << 30;

std::unique_ptr<Store> make(const Settings& settings, const Fingerprint& fingerprint,
                            std::size_t full_snapshot_bytes);

}  // namespace seppia::tier
