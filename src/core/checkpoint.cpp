#include "core/os.h"
#include "core/checkpoint.h"

#include "core/log.h"
#include "core/parse.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace seppia::checkpoint {

namespace {

constexpr std::size_t k_max_gguf_shards = 256;

bool has_gguf_extension(const std::filesystem::path& path) {
    return parse::ascii_lower(os::path_utf8(path.extension())) == ".gguf";
}

bool parse_decimal(std::string_view sv, std::size_t& out) noexcept {
    if (sv.empty() || sv.size() > 5) return false;
    std::size_t v = 0;
    for (const char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + static_cast<std::size_t>(ch - '0');
    }
    out = v;
    return true;
}

std::filesystem::path canonical_key(const std::filesystem::path& p) {
    std::error_code ec;
    auto c = std::filesystem::weakly_canonical(p, ec);
    if (!ec) return c;
    return std::filesystem::absolute(p, ec).lexically_normal();
}

struct SplitShardInfo {
    std::string prefix;
    std::size_t idx = 0;
    std::size_t total = 0;
    std::string total_str;
    std::size_t width = 0;
};

std::string split_key(const SplitShardInfo& info) {
    return parse::ascii_lower(info.prefix) + "|" + info.total_str;
}

bool is_sidecar_gguf(std::string_view lower_filename) noexcept {
    return lower_filename.starts_with("mmproj") || lower_filename.starts_with("dspark") ||
           lower_filename == "ple.gguf" || lower_filename.starts_with("ple-") ||
           lower_filename.starts_with("ple_");
}

std::optional<SplitShardInfo> parse_split_gguf_shard(const std::filesystem::path& path) {
    if (!has_gguf_extension(path)) return std::nullopt;
    const std::string stem = os::path_utf8(path.stem());
    const std::size_t of_pos = stem.rfind("-of-");
    if (of_pos == std::string::npos || of_pos < 2) return std::nullopt;

    const std::string_view total_sv(stem.data() + of_pos + 4, stem.size() - (of_pos + 4));
    std::size_t total = 0;
    if (!parse_decimal(total_sv, total) || total < 2 || total > k_max_gguf_shards) {
        return std::nullopt;
    }

    const std::size_t width = total_sv.size();
    if (of_pos < width + 1 || stem[of_pos - width - 1] != '-') return std::nullopt;
    const std::string_view idx_sv(stem.data() + of_pos - width, width);
    std::size_t idx = 0;
    if (!parse_decimal(idx_sv, idx) || idx < 1 || idx > total) return std::nullopt;

    return SplitShardInfo{
        .prefix = stem.substr(0, of_pos - width - 1),
        .idx = idx,
        .total = total,
        .total_str = std::string(total_sv),
        .width = width,
    };
}

std::vector<std::filesystem::path> discover_split_gguf_siblings(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    const auto shard_info = parse_split_gguf_shard(path);
    if (!shard_info || shard_info->idx != 1) return {};

    const std::string ext = os::path_utf8(path.extension());
    const fs::path parent = path.parent_path();

    std::vector<fs::path> siblings;
    for (std::size_t shard = 2; shard <= shard_info->total; ++shard) {
        std::string num = std::to_string(shard);
        if (num.size() < shard_info->width) num.insert(0, shard_info->width - num.size(), '0');
        fs::path cand = parent / os::path_from_utf8(shard_info->prefix + "-" + num + "-of-" +
                                                    shard_info->total_str + ext);
        std::error_code ec;
        if (fs::is_regular_file(cand, ec)) siblings.push_back(std::move(cand));
    }
    return siblings;
}

std::vector<std::filesystem::path> find_primary_ggufs_in_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> ggufs;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code f_ec;
        if (!it->is_regular_file(f_ec) || !has_gguf_extension(it->path())) continue;
        if (is_sidecar_gguf(parse::ascii_lower(os::path_utf8(it->path().filename())))) continue;
        ggufs.push_back(it->path());
    }
    if (ggufs.empty()) return {};

    std::unordered_set<std::string> first_shard_keys;
    for (const fs::path& p : ggufs) {
        if (const auto info = parse_split_gguf_shard(p); info && info->idx == 1) {
            first_shard_keys.insert(split_key(*info));
        }
    }

    std::vector<fs::path> primary;
    primary.reserve(ggufs.size());
    for (const fs::path& p : ggufs) {
        if (const auto info = parse_split_gguf_shard(p); info && info->idx > 1) {
            if (first_shard_keys.contains(split_key(*info))) continue;
        }
        primary.push_back(p);
    }
    std::sort(primary.begin(), primary.end(), [](const fs::path& a, const fs::path& b) {
        return os::path_utf8(a.filename()) < os::path_utf8(b.filename());
    });
    return primary;
}

[[noreturn]] void throw_ambiguous_gguf(const std::filesystem::path& root,
                                       std::vector<std::filesystem::path>& choices,
                                       std::string_view hint) {
    namespace fs = std::filesystem;
    std::sort(choices.begin(), choices.end(), [](const fs::path& a, const fs::path& b) {
        return os::path_utf8(a) < os::path_utf8(b);
    });
    std::string list;
    for (std::size_t i = 0; i < choices.size(); ++i) {
        if (i > 0) list += ", ";
        std::error_code ec;
        const fs::path rel = fs::relative(choices[i], root, ec);
        list += os::path_utf8(ec || rel.empty() ? choices[i].filename() : rel);
    }
    throw std::runtime_error("ambiguous model directory " + os::path_utf8(root) +
                             ": found multiple GGUF checkpoints (" + list + "); " +
                             std::string(hint));
}

}  // namespace

bool is_gguf_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    if (has_gguf_extension(path)) return true;
    std::ifstream in(path, std::ios::binary);
    char magic[4]{};
    return in.read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0;
}

std::filesystem::path resolve_model_path(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (path.empty()) throw std::invalid_argument("model path is empty");
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        throw std::runtime_error("model path does not exist: " + os::path_utf8(path));
    }
    if (fs::is_regular_file(path, ec)) return path;
    if (!fs::is_directory(path, ec)) {
        throw std::runtime_error("model path is not a regular file or directory: " +
                                 os::path_utf8(path));
    }
    if (fs::is_regular_file(path / "config.json", ec)) return path;

    std::vector<fs::path> direct = find_primary_ggufs_in_dir(path);
    if (direct.size() == 1) return direct.front();
    if (direct.size() > 1) {
        throw_ambiguous_gguf(path, direct, "pass the desired .gguf file directly");
    }

    std::vector<fs::path> nested;
    for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code d_ec;
        if (!it->is_directory(d_ec)) continue;
        const std::string name = os::path_utf8(it->path().filename());
        if (name.empty() || name.front() == '.') continue;
        std::vector<fs::path> sub = find_primary_ggufs_in_dir(it->path());
        nested.insert(nested.end(), std::make_move_iterator(sub.begin()),
                      std::make_move_iterator(sub.end()));
    }
    if (nested.size() == 1) return nested.front();
    if (nested.size() > 1) {
        throw_ambiguous_gguf(path, nested, "pass the desired .gguf file or subdirectory directly");
    }
    return path;
}

Bundle::Bundle(const std::filesystem::path& path)
    : Bundle(path, std::span<const std::filesystem::path>{}) {}

Bundle::Bundle(const std::filesystem::path& path, const std::filesystem::path& extra_path)
    : Bundle(path, extra_path.empty() ? std::span<const std::filesystem::path>{}
                                      : std::span<const std::filesystem::path>(&extra_path, 1)) {}

Bundle::Bundle(const std::filesystem::path& path, std::span<const std::filesystem::path> extra_paths)
    : path_(resolve_model_path(path)) {
    if (is_gguf_file(path_)) {
        container_ = weights::Container::gguf;
        std::vector<std::filesystem::path> loaded;
        const auto add_unique = [&](const std::filesystem::path& p, bool external) {
            const auto key = canonical_key(p);
            if (std::find(loaded.begin(), loaded.end(), key) != loaded.end()) return;
            add_gguf_file(p, external);
            loaded.push_back(key);
        };
        add_unique(path_, false);
        for (const auto& sib : discover_split_gguf_siblings(path_)) add_unique(sib, true);
        for (const auto& extra : extra_paths) {
            if (!extra.empty()) add_unique(extra, true);
        }
        return;
    }

    for (const auto& extra : extra_paths) {
        if (!extra.empty()) {
            throw std::runtime_error("checkpoint " + os::path_utf8(path_) +
                                     ": extra GGUF paths require a GGUF checkpoint");
        }
    }

    container_ = weights::Container::safetensors;
    safetensors_ = std::make_unique<safetensors::Bundle>(path_);
    const std::vector<std::string> all_names = safetensors_->names();
    tensors_.reserve(all_names.size());
    index_.reserve(all_names.size());
    StringMap<std::size_t> skipped_dtypes;
    for (const std::string& name : all_names) {
        const safetensors::Entry entry = safetensors_->require(name);
        if (!entry->storage) {
            ++skipped_dtypes[entry->dtype_name];
            continue;
        }
        TensorInfo info{
            .name = entry->name,
            .storage = *entry->storage,
            .shape = entry->shape,
            .data = entry->data,
            .file_offset = entry->file_offset,
            .bytes = entry->bytes,
            .file_path = entry.file->path(),
            .mapped = entry.file->mapped_file(),
            .external = false,
        };
        index_.emplace(info.name, tensors_.size());
        tensors_.push_back(std::move(info));
    }
    if (!skipped_dtypes.empty()) {
        std::vector<std::string_view> dtypes;
        dtypes.reserve(skipped_dtypes.size());
        for (const auto& [dtype, count] : skipped_dtypes) {
            (void)count;
            dtypes.push_back(dtype);
        }
        std::sort(dtypes.begin(), dtypes.end());
        for (const std::string_view dtype : dtypes) {
            const std::size_t count = skipped_dtypes.find(dtype)->second;
            log::warn("checkpoint " + os::path_utf8(path_) + ": skipped " + std::to_string(count) +
                      " tensor(s) with unsupported safetensors dtype " + std::string(dtype));
        }
    }
}

void Bundle::add_gguf_file(const std::filesystem::path& file_path, bool external) {
    auto gf = std::make_unique<gguf::File>(file_path);
    tensors_.reserve(tensors_.size() + gf->tensors().size());
    tensor_gguf_.reserve(tensor_gguf_.size() + gf->tensors().size());
    index_.reserve(index_.size() + gf->tensors().size());
    for (const gguf::TensorInfo& t : gf->tensors()) {
        if (index_.contains(t.name)) {
            throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": duplicate tensor " +
                                     t.name);
        }
        TensorInfo info{
            .name = t.name,
            .storage = t.storage,
            .shape = t.ne,
            .data = t.data,
            .file_offset = t.file_offset,
            .bytes = t.bytes,
            .file_path = gf->path(),
            .mapped = gf->mapped_file(),
            .external = external,
        };
        index_.emplace(info.name, tensors_.size());
        tensors_.push_back(std::move(info));
        tensor_gguf_.push_back(gf.get());
    }
    gguf_files_.push_back(std::move(gf));
}

std::vector<std::string_view> Bundle::names() const {
    std::vector<std::string_view> out;
    out.reserve(tensors_.size());
    for (const TensorInfo& t : tensors_) out.push_back(t.name);
    return out;
}

const TensorInfo* Bundle::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& Bundle::require(std::string_view name) const {
    const TensorInfo* t = find(name);
    if (!t) {
        throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": missing tensor " +
                                 std::string(name));
    }
    return *t;
}

void Bundle::read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const TensorInfo& t = require(name);
    if (dst_bytes != t.bytes) {
        throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": tensor " + std::string(name) +
                                 " size mismatch (got " + std::to_string(dst_bytes) + ", need " +
                                 std::to_string(t.bytes) + ")");
    }
    if (t.bytes > 0) std::memcpy(dst, t.data, t.bytes);
}

std::vector<std::byte> Bundle::read_bytes(std::string_view name) const {
    const TensorInfo& t = require(name);
    std::vector<std::byte> out(t.bytes);
    if (t.bytes > 0) std::memcpy(out.data(), t.data, t.bytes);
    return out;
}

std::vector<float> Bundle::read_f32(std::string_view name) const {
    if (!gguf_files_.empty()) {
        const auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": missing tensor " +
                                     std::string(name));
        }
        return tensor_gguf_[it->second]->read_f32(name);
    }
    return safetensors_->read_f32(name);
}

}  // namespace seppia::checkpoint
