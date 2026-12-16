#pragma once

#include "core/os.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace seppia::qcache {

inline constexpr std::array<char, 4> k_magic = {'S', 'P', 'Q', 'C'};
inline constexpr uint32_t k_version = 1;
inline constexpr std::size_t k_blob_align_bytes = 64;
inline constexpr uint32_t k_max_entries = 4096;

struct Config {
    bool enabled = true;
    std::filesystem::path dir;
};

struct Header {
    std::array<char, 4> magic = k_magic;
    uint32_t version = k_version;
    uint32_t header_bytes = sizeof(Header);
    uint32_t entry_bytes = 56;
    uint64_t cache_key = 0;
    uint64_t total_file_bytes = 0;
    uint32_t entry_count = 0;
    uint32_t flags = 0;
};

struct EntryRecord {
    uint32_t role = 0;
    int32_t layer = -1;
    uint32_t format = 0;
    uint32_t reserved = 0;
    int32_t rows = 0;
    int32_t cols = 0;
    uint64_t data_offset_bytes = 0;
    uint64_t data_bytes = 0;
    uint64_t scales_offset_bytes = 0;
    uint64_t scales_bytes = 0;
};

static_assert(sizeof(Header) == 40);
static_assert(sizeof(EntryRecord) == 56);

struct EntryView {
    uint32_t role = 0;
    int32_t layer = -1;
    weights::DenseFormat format = weights::DenseFormat::int8;
    int32_t rows = 0;
    int32_t cols = 0;
    const std::byte* data = nullptr;
    uint64_t data_offset_bytes = 0;
    std::size_t data_bytes = 0;
    const std::byte* scales = nullptr;
    uint64_t scales_offset_bytes = 0;
    std::size_t scales_bytes = 0;
};

struct TensorBlob {
    uint32_t role = 0;
    int32_t layer = -1;
    weights::DenseFormat format = weights::DenseFormat::int8;
    int32_t rows = 0;
    int32_t cols = 0;
    std::span<const std::byte> data;
    std::span<const std::byte> scales;
};

class Archive {
  public:
    Archive() noexcept = default;
    Archive(os::MappedFile file, uint64_t cache_key, std::vector<EntryView> entries,
            std::unordered_map<uint64_t, std::size_t> index) noexcept;

    const EntryView* find(uint32_t role, int32_t layer) const noexcept;
    const std::filesystem::path& path() const noexcept { return file_.path(); }
    const os::MappedFile* mapped_file() const noexcept { return &file_; }
    uint64_t cache_key() const noexcept { return cache_key_; }
    std::size_t size() const noexcept { return entries_.size(); }
    std::span<const EntryView> entries() const noexcept { return entries_; }

  private:
    os::MappedFile file_;
    uint64_t cache_key_ = 0;
    std::vector<EntryView> entries_;
    std::unordered_map<uint64_t, std::size_t> index_;
};

std::filesystem::path default_dir();
Config config();
void configure(Config cfg);

uint64_t fingerprint(const std::filesystem::path& model_path,
                     std::span<const std::filesystem::path> extra_weights = {});
uint64_t key(uint64_t model_fingerprint, weights::DenseFormat format) noexcept;
uint64_t key(uint64_t model_fingerprint, uint64_t policy_hash) noexcept;
std::filesystem::path path(const std::filesystem::path& dir, uint64_t cache_key);

std::optional<Archive> load(const std::filesystem::path& file_path, uint64_t expected_key);
bool save(const std::filesystem::path& file_path, uint64_t cache_key,
          std::span<const TensorBlob> blobs);

}
