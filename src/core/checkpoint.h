#pragma once

#include "core/gguf.h"
#include "core/safetensors.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::pack {
class PackFile;
}  // namespace seppia::pack

namespace seppia::checkpoint {

bool is_gguf_file(const std::filesystem::path& path);
bool is_checkpoint_file(const std::filesystem::path& path) noexcept;
std::filesystem::path resolve_model_path(const std::filesystem::path& path);

struct PrimaryGguf {
    std::unique_ptr<pack::PackFile> pack;
    std::unique_ptr<gguf::File> gguf;

    PrimaryGguf() noexcept;
    ~PrimaryGguf() noexcept;
    PrimaryGguf(const PrimaryGguf&) = delete;
    PrimaryGguf& operator=(const PrimaryGguf&) = delete;
    PrimaryGguf(PrimaryGguf&&) noexcept;
    PrimaryGguf& operator=(PrimaryGguf&&) noexcept;

    explicit operator bool() const noexcept { return gguf != nullptr; }
    const gguf::File& operator*() const { return *gguf; }
    const gguf::File* operator->() const noexcept { return gguf.get(); }
};

PrimaryGguf open_primary_gguf(const std::filesystem::path& resolved);

std::optional<std::string> read_optional_meta_text(const std::filesystem::path& resolved,
                                                   std::string_view filename);

struct FingerprintSources {
    std::vector<std::filesystem::path> files;
    std::vector<std::array<uint8_t, 32>> pack_ids;
};

FingerprintSources collect_fingerprint_sources(const std::filesystem::path& model_path);

struct TensorInfo {
    std::string name;
    weights::Storage storage = weights::Storage::bf16;
    weights::Container source_container = weights::Container::safetensors;
    std::vector<int64_t> shape;
    const std::byte* data = nullptr;
    uint64_t file_offset = 0;
    std::size_t bytes = 0;
    std::filesystem::path file_path;
    const os::MappedFile* mapped = nullptr;
    bool external = false;
};

struct BundleOptions {
    bool allow_override = false;
};

class Bundle {
  public:
    explicit Bundle(const std::filesystem::path& path);
    Bundle(const std::filesystem::path& path, const std::filesystem::path& extra_path);
    Bundle(const std::filesystem::path& path, std::span<const std::filesystem::path> extra_paths,
           BundleOptions options = {});
    ~Bundle() noexcept;
    Bundle(const Bundle&) = delete;
    Bundle& operator=(const Bundle&) = delete;
    Bundle(Bundle&&) noexcept;
    Bundle& operator=(Bundle&&) noexcept;

    weights::Container container() const noexcept { return container_; }
    const std::filesystem::path& path() const noexcept { return path_; }
    std::size_t size() const noexcept { return tensors_.size(); }
    std::vector<std::string_view> names() const;

    const TensorInfo* find(std::string_view name) const noexcept;
    const TensorInfo& require(std::string_view name) const;
    bool contains(std::string_view name) const noexcept { return find(name) != nullptr; }

    void read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const;
    std::vector<std::byte> read_bytes(std::string_view name) const;
    std::vector<float> read_f32(std::string_view name) const;

    const gguf::File* gguf() const noexcept {
        return container_ == weights::Container::gguf && !gguf_files_.empty()
                   ? gguf_files_.front().get()
                   : nullptr;
    }
    const gguf::File* gguf_of(std::string_view tensor_name) const noexcept;
    const std::vector<std::unique_ptr<gguf::File>>& gguf_files() const noexcept {
        return gguf_files_;
    }
    const safetensors::Bundle* safetensors() const noexcept {
        return safetensors_bundles_.empty() ? nullptr : safetensors_bundles_.front().get();
    }
    const pack::PackFile* pack() const noexcept {
        return packs_.empty() ? nullptr : packs_.front().get();
    }
    bool verify_all_packs() const;
    std::vector<std::array<uint8_t, 32>> pack_ids() const;

  private:
    void add_source(const std::filesystem::path& source_path, bool is_primary, bool external,
                    bool allow_override);
    void register_gguf(std::unique_ptr<gguf::File> gf, bool external, bool allow_override,
                       std::vector<std::string_view>& source_seen);
    void register_safetensors(std::unique_ptr<safetensors::Bundle> sb, bool external,
                              bool allow_override);

    std::filesystem::path path_;
    weights::Container container_ = weights::Container::safetensors;
    std::vector<std::unique_ptr<pack::PackFile>> packs_;
    std::vector<std::unique_ptr<safetensors::Bundle>> safetensors_bundles_;
    std::vector<std::unique_ptr<gguf::File>> gguf_files_;
    std::vector<TensorInfo> tensors_;
    std::vector<const gguf::File*> tensor_gguf_owner_;
    safetensors::StringMap<std::size_t> index_;
};

}  // namespace seppia::checkpoint
