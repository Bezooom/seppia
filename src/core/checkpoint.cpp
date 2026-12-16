#include "core/os.h"
#include "core/checkpoint.h"

#include "core/convert.h"
#include "core/log.h"
#include "core/pack_v3.h"
#include "core/parse.h"
#include "core/perf.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace seppia::checkpoint {
namespace {

std::filesystem::path canonical_file_key(const std::filesystem::path& p) {
    std::error_code ec;
    const auto c = std::filesystem::weakly_canonical(p, ec);
    if (!ec) return c;
    return std::filesystem::absolute(p, ec).lexically_normal();
}

bool has_gguf_extension(const std::filesystem::path& path) {
    return parse::ascii_lower(os::path_utf8(path.extension())) == ".gguf";
}

bool has_safetensors_extension(const std::filesystem::path& path) {
    return parse::ascii_lower(os::path_utf8(path.extension())) == ".safetensors";
}

bool has_pack_extension(const std::filesystem::path& path) {
    const std::string ext = parse::ascii_lower(os::path_utf8(path.extension()));
    return ext == ".seppia" || ext == ".basalt";
}

bool is_non_part1_pack_stem(const std::filesystem::path& path) {
    const std::string stem = os::path_utf8(path.stem());
    if (stem.size() < 4 || stem[stem.size() - 3] != '-') return false;
    const char d0 = stem[stem.size() - 2];
    const char d1 = stem[stem.size() - 1];
    if (d0 < '0' || d0 > '9' || d1 < '0' || d1 > '9') return false;
    return !(d0 == '0' && d1 == '1');
}

bool is_sidecar_gguf(std::string_view lower_filename) noexcept {
    return lower_filename.starts_with("mmproj") || lower_filename.starts_with("dspark") ||
           lower_filename == "ple.gguf" || lower_filename.starts_with("ple-") ||
           lower_filename.starts_with("ple_");
}

std::filesystem::path make_gguf_shard_path(const std::filesystem::path& sample_path,
                                           const parse::NumberedShard& shard, uint32_t idx_1based) {
    return sample_path.parent_path() /
           os::path_from_utf8(
               parse::format_numbered_shard(shard, idx_1based, os::path_utf8(sample_path.extension())));
}

std::vector<std::filesystem::path> discover_split_gguf_all(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    const std::string fname = os::path_utf8(path.filename());
    const auto shard = parse::numbered_shard(fname, ".gguf");
    if (!shard || shard->total <= 1) return {path};

    std::vector<fs::path> all;
    all.reserve(shard->total);
    for (uint32_t k = 1; k <= shard->total; ++k) {
        const fs::path cand = make_gguf_shard_path(path, *shard, k);
        std::error_code ec;
        if (!fs::is_regular_file(cand, ec)) {
            throw std::runtime_error("missing split GGUF shard " + std::to_string(k) + " of " +
                                     std::to_string(shard->total) + ": " + os::path_utf8(cand));
        }
        all.push_back(cand);
    }
    return all;
}

std::string split_key(const parse::NumberedShard& info) {
    return parse::ascii_lower(info.prefix) + "|" + std::to_string(info.total) + "|" +
           std::to_string(info.width);
}

void check_shard_headroom(std::size_t shard_count) {
    if (shard_count <= 32) return;
    const os::HeadroomCheck chk = os::check_fd_vma_headroom(shard_count, os::fd_limit_info());
    if (chk.status == os::HeadroomStatus::insufficient) {
        throw std::runtime_error(chk.message);
    }
    if (chk.status == os::HeadroomStatus::low_warning) {
        log::warn(chk.message);
        perf::state().note_engine("loader_fd_headroom_low", chk.message.c_str());
    }
}

std::vector<std::filesystem::path> find_primary_checkpoints_in_dir(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> ggufs;
    std::vector<fs::path> packs;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code f_ec;
        if (!it->is_regular_file(f_ec)) continue;
        const fs::path p = it->path();
        if (has_gguf_extension(p)) {
            if (is_sidecar_gguf(parse::ascii_lower(os::path_utf8(p.filename())))) continue;
            ggufs.push_back(p);
        } else if (has_pack_extension(p)) {
            if (is_non_part1_pack_stem(p)) continue;
            if (pack::is_pack_file(p)) packs.push_back(p);
        }
    }

    std::unordered_set<std::string> first_shard_keys;
    for (const fs::path& p : ggufs) {
        if (const auto info = parse::numbered_shard(os::path_utf8(p.filename()), ".gguf");
            info && info->total > 1 && info->index == 1) {
            first_shard_keys.insert(split_key(*info));
        }
    }

    std::vector<fs::path> primary;
    primary.reserve(ggufs.size() + packs.size());
    for (const fs::path& p : ggufs) {
        if (const auto info = parse::numbered_shard(os::path_utf8(p.filename()), ".gguf");
            info && info->total > 1 && info->index > 1) {
            if (first_shard_keys.contains(split_key(*info))) continue;
        }
        primary.push_back(p);
    }
    for (const fs::path& p : packs) {
        primary.push_back(p);
    }
    std::sort(primary.begin(), primary.end(), [](const fs::path& a, const fs::path& b) {
        return os::path_utf8(a.filename()) < os::path_utf8(b.filename());
    });
    return primary;
}

[[noreturn]] void throw_ambiguous_checkpoint(const std::filesystem::path& root,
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
                             ": found multiple checkpoints (" + list + "); " + std::string(hint));
}

bool section_has_gguf_magic(const pack::Section& sec) noexcept {
    return sec.bytes >= 4 && sec.data != nullptr && std::memcmp(sec.data, "GGUF", 4) == 0;
}

std::size_t checked_numel(const std::vector<int64_t>& shape, const std::string& name) {
    std::size_t n = 1;
    for (const int64_t d : shape) {
        if (d <= 0) throw std::runtime_error("checkpoint: non-positive dimension in " + name);
        const auto u = static_cast<std::size_t>(d);
        if (n > std::numeric_limits<std::size_t>::max() / u) {
            throw std::overflow_error("checkpoint: element count overflow in " + name);
        }
        n *= u;
    }
    return n;
}

void validate_split_gguf_metadata(const std::vector<const gguf::File*>& shards) {
    if (shards.size() <= 1) return;
    const uint64_t expected_count = static_cast<uint64_t>(shards.size());
    uint64_t total_tensors = 0;
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const gguf::File& gf = *shards[i];
        total_tensors += static_cast<uint64_t>(gf.tensors().size());
        if (const auto sc = gf.kv_u64("split.count")) {
            if (*sc > std::numeric_limits<uint32_t>::max() || *sc != expected_count) {
                throw std::runtime_error("split GGUF " + os::path_utf8(gf.path()) +
                                         ": split.count mismatch (expected " +
                                         std::to_string(expected_count) + ", got " +
                                         std::to_string(*sc) + ")");
            }
        }
        if (const auto sn = gf.kv_u64("split.no")) {
            if (*sn > std::numeric_limits<uint32_t>::max() || *sn != static_cast<uint64_t>(i)) {
                throw std::runtime_error("split GGUF " + os::path_utf8(gf.path()) +
                                         ": split.no mismatch (expected " + std::to_string(i) +
                                         ", got " + std::to_string(*sn) + ")");
            }
        }
    }
    if (const auto tc = shards.front()->kv_u64("split.tensors.count")) {
        if (*tc > std::numeric_limits<uint32_t>::max() || *tc != total_tensors) {
            throw std::runtime_error("split GGUF " + os::path_utf8(shards.front()->path()) +
                                     ": split.tensors.count mismatch (expected " +
                                     std::to_string(total_tensors) + ", got " +
                                     std::to_string(*tc) + ")");
        }
    }
}

}  // namespace

PrimaryGguf::PrimaryGguf() noexcept = default;
PrimaryGguf::~PrimaryGguf() noexcept = default;
PrimaryGguf::PrimaryGguf(PrimaryGguf&&) noexcept = default;
PrimaryGguf& PrimaryGguf::operator=(PrimaryGguf&&) noexcept = default;

bool is_gguf_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    if (has_gguf_extension(path)) return true;
    try {
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || sz < 4) return false;
        const os::FileHandle fh = os::open_readonly(path);
        std::array<std::byte, 4> magic{};
        try {
            os::pread_all(fh, 0, magic.size(), magic.data());
        } catch (...) {
            os::close_file(fh);
            return false;
        }
        os::close_file(fh);
        return std::memcmp(magic.data(), "GGUF", 4) == 0;
    } catch (...) {
        return false;
    }
}

bool is_checkpoint_file(const std::filesystem::path& path) noexcept {
    try {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        if (has_safetensors_extension(path)) return true;
        if (pack::is_pack_file(path)) return true;
        return is_gguf_file(path);
    } catch (...) {
        return false;
    }
}

std::filesystem::path resolve_model_path(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (path.empty()) throw std::invalid_argument("model path is empty");
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        throw std::runtime_error("model path does not exist: " + os::path_utf8(path));
    }
    if (fs::is_regular_file(path, ec)) {
        if (is_gguf_file(path)) {
            if (const auto shard = parse::numbered_shard(os::path_utf8(path.filename()), ".gguf");
                shard && shard->total > 1) {
                const fs::path shard1 = make_gguf_shard_path(path, *shard, 1);
                if (!fs::is_regular_file(shard1, ec)) {
                    throw std::runtime_error("missing split GGUF shard 1 of " +
                                             std::to_string(shard->total) + ": " +
                                             os::path_utf8(shard1));
                }
                return shard1;
            }
        }
        return path;
    }
    if (!fs::is_directory(path, ec)) {
        throw std::runtime_error("model path is not a regular file or directory: " +
                                 os::path_utf8(path));
    }
    if (fs::is_regular_file(path / "config.json", ec)) return path;

    std::vector<fs::path> direct = find_primary_checkpoints_in_dir(path);
    if (direct.size() == 1) return direct.front();
    if (direct.size() > 1) {
        throw_ambiguous_checkpoint(path, direct, "pass the desired checkpoint file directly");
    }

    std::vector<fs::path> nested;
    for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code d_ec;
        if (!it->is_directory(d_ec)) continue;
        const std::string name = os::path_utf8(it->path().filename());
        if (name.empty() || name.front() == '.') continue;
        std::vector<fs::path> sub = find_primary_checkpoints_in_dir(it->path());
        nested.insert(nested.end(), std::make_move_iterator(sub.begin()),
                      std::make_move_iterator(sub.end()));
    }
    if (nested.size() == 1) return nested.front();
    if (nested.size() > 1) {
        throw_ambiguous_checkpoint(path, nested,
                                   "pass the desired checkpoint file or subdirectory directly");
    }
    return path;
}

PrimaryGguf open_primary_gguf(const std::filesystem::path& resolved) {
    PrimaryGguf out;
    if (pack::is_pack_file(resolved)) {
        auto pf = std::make_unique<pack::PackFile>(resolved);
        if (const pack::Section* gsec = pf->find_section("gguf");
            gsec != nullptr && section_has_gguf_magic(*gsec)) {
            out.pack = std::move(pf);
            out.gguf = std::make_unique<gguf::File>(
                gguf::File::open_slice(gsec->mapped, gsec->offset, gsec->bytes));
        }
        return out;
    }
    if (is_gguf_file(resolved)) {
        out.gguf = std::make_unique<gguf::File>(resolved);
    }
    return out;
}

std::optional<std::string> read_optional_meta_text(const std::filesystem::path& resolved,
                                                   std::string_view filename) {
    namespace fs = std::filesystem;
    if (pack::is_pack_file(resolved)) {
        const pack::PackFile pf(resolved);
        const pack::Section* sec = pf.find_section(filename);
        if (sec == nullptr) {
            sec = pf.find_section("tokenizer/" + std::string(filename));
        }
        if (sec != nullptr) {
            return std::string(reinterpret_cast<const char*>(sec->data),
                               static_cast<std::size_t>(sec->bytes));
        }
    }
    std::error_code ec;
    const fs::path dir = fs::is_directory(resolved, ec) ? resolved : resolved.parent_path();
    const fs::path candidate = dir / os::path_from_utf8(filename);
    if (fs::is_regular_file(candidate, ec)) {
        return os::read_text(candidate);
    }
    return std::nullopt;
}

FingerprintSources collect_fingerprint_sources(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    FingerprintSources out;
    std::error_code ec;
    fs::path resolved = model_path;
    if (fs::exists(model_path, ec)) {
        resolved = resolve_model_path(model_path);
    }
    if (pack::is_pack_file(resolved)) {
        const pack::PackFile pf(resolved);
        out.pack_ids.push_back(pf.pack_id());
        for (uint8_t p = 0; p < pf.part_count(); ++p) {
            out.files.push_back(pf.part_file(p).path());
        }
        return out;
    }
    if (is_gguf_file(resolved)) {
        out.files = discover_split_gguf_all(resolved);
        return out;
    }
    if (fs::is_regular_file(resolved, ec)) {
        if (has_safetensors_extension(resolved)) {
            if (const auto shard =
                    parse::numbered_shard(os::path_utf8(resolved.filename()), ".safetensors");
                shard && shard->total > 1) {
                const safetensors::Bundle sb(resolved);
                for (const auto& f : sb.files()) out.files.push_back(f->path());
                return out;
            }
        }
        out.files.push_back(resolved);
        return out;
    }
    if (fs::is_directory(resolved, ec)) {
        std::vector<fs::path> shards;
        std::vector<fs::path> fallback;
        for (const auto& entry : fs::directory_iterator(resolved, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string ext = parse::ascii_lower(os::path_utf8(entry.path().extension()));
            if (ext == ".safetensors") {
                shards.push_back(entry.path());
            } else if (!os::path_utf8(entry.path().filename()).starts_with('.')) {
                fallback.push_back(entry.path());
            }
        }
        out.files = shards.empty() ? std::move(fallback) : std::move(shards);
        std::sort(out.files.begin(), out.files.end(), [](const fs::path& a, const fs::path& b) {
            return os::path_utf8(a.filename()) < os::path_utf8(b.filename());
        });
    }
    return out;
}

Bundle::Bundle(const std::filesystem::path& path)
    : Bundle(path, std::span<const std::filesystem::path>{}, BundleOptions{}) {}

Bundle::Bundle(const std::filesystem::path& path, const std::filesystem::path& extra_path)
    : Bundle(path,
             extra_path.empty() ? std::span<const std::filesystem::path>{}
                                : std::span<const std::filesystem::path>(&extra_path, 1),
             BundleOptions{}) {}

Bundle::Bundle(const std::filesystem::path& path, std::span<const std::filesystem::path> extra_paths,
               BundleOptions options)
    : path_(resolve_model_path(path)) {
    std::vector<std::filesystem::path> loaded_sources;
    auto add_once = [&](const std::filesystem::path& p, bool is_primary, bool external,
                        bool allow_override) {
        const std::filesystem::path key = canonical_file_key(p);
        if (std::find(loaded_sources.begin(), loaded_sources.end(), key) != loaded_sources.end()) {
            return;
        }
        add_source(p, is_primary, external, allow_override);
        loaded_sources.push_back(key);
    };
    add_once(path_, true, false, false);
    for (const std::filesystem::path& extra : extra_paths) {
        if (extra.empty()) continue;
        add_once(resolve_model_path(extra), false, true, options.allow_override);
    }
}

Bundle::~Bundle() noexcept = default;
Bundle::Bundle(Bundle&&) noexcept = default;
Bundle& Bundle::operator=(Bundle&&) noexcept = default;

void Bundle::add_source(const std::filesystem::path& source_path, bool is_primary, bool external,
                        bool allow_override) {
    if (pack::is_pack_file(source_path)) {
        auto pf = std::make_unique<pack::PackFile>(source_path);
        const pack::Section* gsec = pf->find_section("gguf");
        const bool has_gguf = (gsec != nullptr && section_has_gguf_magic(*gsec));
        if (is_primary) {
            container_ = has_gguf ? weights::Container::gguf : weights::Container::safetensors;
        }
        packs_.push_back(std::move(pf));
        if (has_gguf) {
            auto gf = std::make_unique<gguf::File>(
                gguf::File::open_slice(gsec->mapped, gsec->offset, gsec->bytes));
            std::vector<std::string_view> seen;
            register_gguf(std::move(gf), external, allow_override, seen);
        }
        return;
    }

    if (is_gguf_file(source_path)) {
        if (is_primary) container_ = weights::Container::gguf;
        const std::vector<std::filesystem::path> shards = discover_split_gguf_all(source_path);
        check_shard_headroom(shards.size());
        std::vector<const gguf::File*> opened;
        opened.reserve(shards.size());
        std::vector<std::string_view> seen;
        for (std::size_t i = 0; i < shards.size(); ++i) {
            auto gf = std::make_unique<gguf::File>(shards[i]);
            opened.push_back(gf.get());
            register_gguf(std::move(gf), external || i > 0, allow_override, seen);
        }
        validate_split_gguf_metadata(opened);
        return;
    }

    if (is_primary) container_ = weights::Container::safetensors;
    register_safetensors(std::make_unique<safetensors::Bundle>(source_path), external,
                         allow_override);
}

void Bundle::register_gguf(std::unique_ptr<gguf::File> gf, bool external, bool allow_override,
                           std::vector<std::string_view>& source_seen) {
    std::unordered_set<std::string_view> seen_set(source_seen.begin(), source_seen.end());
    tensors_.reserve(tensors_.size() + gf->tensors().size());
    tensor_gguf_owner_.reserve(tensor_gguf_owner_.size() + gf->tensors().size());
    index_.reserve(index_.size() + gf->tensors().size());

    const gguf::File* raw_gf = gf.get();
    for (const gguf::TensorInfo& t : gf->tensors()) {
        if (!seen_set.insert(t.name).second) {
            throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": duplicate tensor " +
                                     t.name);
        }
        TensorInfo info{
            .name = t.name,
            .storage = t.storage,
            .source_container = weights::Container::gguf,
            .shape = t.ne,
            .data = t.data,
            .file_offset = t.file_offset,
            .bytes = t.bytes,
            .file_path = gf->path(),
            .mapped = gf->mapped_file(),
            .external = external,
        };
        if (const auto it = index_.find(info.name); it != index_.end()) {
            if (!allow_override) {
                throw std::runtime_error("checkpoint " + os::path_utf8(path_) +
                                         ": duplicate tensor " + info.name);
            }
            tensors_[it->second] = std::move(info);
            tensor_gguf_owner_[it->second] = raw_gf;
        } else {
            index_.emplace(info.name, tensors_.size());
            tensors_.push_back(std::move(info));
            tensor_gguf_owner_.push_back(raw_gf);
        }
        source_seen.push_back(t.name);
    }
    gguf_files_.push_back(std::move(gf));
}

void Bundle::register_safetensors(std::unique_ptr<safetensors::Bundle> sb, bool external,
                                  bool allow_override) {
    const std::vector<std::string> all_names = sb->names();
    tensors_.reserve(tensors_.size() + all_names.size());
    tensor_gguf_owner_.reserve(tensor_gguf_owner_.size() + all_names.size());
    index_.reserve(index_.size() + all_names.size());

    StringMap<std::size_t> skipped_dtypes;
    for (const std::string& name : all_names) {
        const safetensors::Entry entry = sb->require(name);
        if (!entry->storage) {
            ++skipped_dtypes[entry->dtype_name];
            continue;
        }
        TensorInfo info{
            .name = entry->name,
            .storage = *entry->storage,
            .source_container = weights::Container::safetensors,
            .shape = entry->shape,
            .data = entry->data,
            .file_offset = entry->file_offset,
            .bytes = entry->bytes,
            .file_path = entry.file->path(),
            .mapped = entry.file->mapped_file(),
            .external = external,
        };
        if (const auto it = index_.find(info.name); it != index_.end()) {
            if (!allow_override) {
                throw std::runtime_error("checkpoint " + os::path_utf8(path_) +
                                         ": duplicate tensor " + info.name);
            }
            tensors_[it->second] = std::move(info);
            tensor_gguf_owner_[it->second] = nullptr;
        } else {
            index_.emplace(info.name, tensors_.size());
            tensors_.push_back(std::move(info));
            tensor_gguf_owner_.push_back(nullptr);
        }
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
    safetensors_bundles_.push_back(std::move(sb));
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

const gguf::File* Bundle::gguf_of(std::string_view tensor_name) const noexcept {
    const auto it = index_.find(tensor_name);
    return it == index_.end() ? nullptr : tensor_gguf_owner_[it->second];
}

bool Bundle::verify_all_packs() const {
    for (const auto& pf : packs_) {
        if (!pf->verify_all()) return false;
    }
    return true;
}

std::vector<std::array<uint8_t, 32>> Bundle::pack_ids() const {
    std::vector<std::array<uint8_t, 32>> out;
    out.reserve(packs_.size());
    for (const auto& pf : packs_) {
        out.push_back(pf->pack_id());
    }
    return out;
}

void Bundle::read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const TensorInfo& t = require(name);
    if (dst_bytes != t.bytes) {
        throw std::runtime_error("checkpoint " + os::path_utf8(path_) + ": tensor " +
                                 std::string(name) + " size mismatch (got " +
                                 std::to_string(dst_bytes) + ", need " + std::to_string(t.bytes) +
                                 ")");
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
    const TensorInfo& t = require(name);
    const std::size_t numel = checked_numel(t.shape, t.name);
    return decode_scalar_f32(t.storage, t.data, t.bytes, numel,
                             "checkpoint " + os::path_utf8(path_) + ": tensor " + t.name,
                             t.source_container == weights::Container::safetensors);
}

}  // namespace seppia::checkpoint
