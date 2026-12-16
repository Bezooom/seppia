#pragma once

#include "core/os.h"
#include "core/string_map.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::pack {

inline constexpr std::size_t k_header_bytes = std::size_t{64} << 10;
inline constexpr uint64_t k_section_align_bytes = uint64_t{2} << 20;
inline constexpr uint32_t k_version_v3 = 3;
inline constexpr uint32_t k_version_v2 = 2;
inline constexpr uint8_t k_max_parts = 99;
inline constexpr uint32_t k_max_sections = 511;

using Sha256Digest = std::array<uint8_t, 32>;

enum class Magic : uint8_t { seppia_mf = 0, basalt_mf = 1 };

struct Section {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    Sha256Digest sha256{};
    uint8_t part = 0;
    const os::MappedFile* mapped = nullptr;
    const std::byte* data = nullptr;
};

class Sha256 {
  public:
    Sha256() noexcept;
    void update(const void* data, std::size_t bytes) noexcept;
    Sha256Digest finalize() const noexcept;
    static Sha256Digest hash(const void* data, std::size_t bytes) noexcept;

  private:
    void compress_block(const uint8_t block[64]) noexcept;

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t total_bytes_ = 0;
    std::size_t buf_len_ = 0;
};

bool is_pack_file(const std::filesystem::path& path) noexcept;

class PackFile {
  public:
    explicit PackFile(const std::filesystem::path& part1_path);
    PackFile(const PackFile&) = delete;
    PackFile& operator=(const PackFile&) = delete;
    PackFile(PackFile&&) noexcept = default;
    PackFile& operator=(PackFile&&) noexcept = default;

    Magic magic() const noexcept { return magic_; }
    uint32_t version() const noexcept { return version_; }
    const Sha256Digest& pack_id() const noexcept { return pack_id_; }
    uint8_t part_count() const noexcept { return static_cast<uint8_t>(parts_.size()); }
    const os::MappedFile& part_file(uint8_t part_0based) const;
    const std::vector<Section>& sections() const noexcept { return sections_; }
    const Section* find_section(std::string_view name) const noexcept;
    const Section& require_section(std::string_view name) const;
    bool verify_section(std::string_view name) const;
    bool verify_all() const;

  private:
    Magic magic_ = Magic::seppia_mf;
    uint32_t version_ = k_version_v3;
    Sha256Digest pack_id_{};
    std::vector<std::unique_ptr<os::MappedFile>> parts_;
    std::vector<Section> sections_;
    seppia::StringMap<std::size_t> section_index_;
};

}  // namespace seppia::pack
