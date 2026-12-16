#include "core/os.h"
#include "core/safetensors.h"

#include "core/convert.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>

namespace seppia::safetensors {
namespace {

constexpr uint64_t k_max_header_bytes = uint64_t{100} << 20;

[[noreturn]] void fail(const std::filesystem::path& path, std::string_view what) {
    throw std::runtime_error("safetensors " + os::path_utf8(path) + ": " + std::string(what));
}

std::optional<std::size_t> dtype_elem_bytes(std::string_view dtype) noexcept {
    if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3" ||
        dtype == "F8_E5M2" || dtype == "F8_E8M0") {
        return std::size_t{1};
    }
    if (dtype == "I16" || dtype == "U16" || dtype == "F16" || dtype == "BF16") {
        return std::size_t{2};
    }
    if (dtype == "I32" || dtype == "U32" || dtype == "F32") {
        return std::size_t{4};
    }
    if (dtype == "I64" || dtype == "U64" || dtype == "F64") {
        return std::size_t{8};
    }
    return std::nullopt;
}

bool checked_byte_size(std::span<const int64_t> shape, std::size_t elem_bytes, std::size_t& out) noexcept {
    std::size_t total = elem_bytes;
    for (int64_t d : shape) {
        if (d < 0) return false;
        const auto u = static_cast<std::size_t>(d);
        if (u != 0 && total > std::numeric_limits<std::size_t>::max() / u) return false;
        total *= u;
    }
    out = total;
    return true;
}

std::vector<float> decode_tensor_f32(const TensorInfo& t) {
    return decode_scalar_f32(t.require_storage(), t.data, t.bytes, t.numel(),
                             "safetensors: tensor " + t.name + " dtype " + t.dtype_name, true);
}

}  // namespace

std::optional<weights::Storage> parse_dtype(std::string_view dtype_name) noexcept {
    if (dtype_name == "F32") return weights::Storage::f32;
    if (dtype_name == "F16") return weights::Storage::f16;
    if (dtype_name == "BF16") return weights::Storage::bf16;
    if (dtype_name == "F8_E4M3") return weights::Storage::fp8_e4m3;
    if (dtype_name == "U8") return weights::Storage::u8;
    if (dtype_name == "I8") return weights::Storage::i8;
    if (dtype_name == "I16") return weights::Storage::i16;
    if (dtype_name == "I32") return weights::Storage::i32;
    if (dtype_name == "I64") return weights::Storage::i64;
    return std::nullopt;
}

std::string_view dtype_name_of(weights::Storage storage) {
    switch (storage) {
        case weights::Storage::f32:      return "F32";
        case weights::Storage::f16:      return "F16";
        case weights::Storage::bf16:     return "BF16";
        case weights::Storage::fp8_e4m3: return "F8_E4M3";
        case weights::Storage::u8:       return "U8";
        case weights::Storage::i8:       return "I8";
        case weights::Storage::i16:      return "I16";
        case weights::Storage::i32:      return "I32";
        case weights::Storage::i64:      return "I64";
        default:
            throw std::invalid_argument("safetensors: storage type has no safetensors dtype");
    }
}

std::size_t TensorInfo::numel() const {
    std::size_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) throw std::runtime_error("safetensors: negative dimension in " + name);
        const auto u = static_cast<std::size_t>(d);
        if (u != 0 && n > std::numeric_limits<std::size_t>::max() / u) {
            throw std::overflow_error("safetensors: element count overflow in " + name);
        }
        n *= u;
    }
    return n;
}

weights::Storage TensorInfo::require_storage() const {
    if (!storage) {
        throw std::runtime_error("safetensors: unsupported dtype " + dtype_name + " for " + name);
    }
    return *storage;
}

File::File(const std::filesystem::path& path) : mapped_(path) {
    if (mapped_.size() < 8) fail(path, "file shorter than 8-byte header length");

    const std::byte* base = mapped_.data();
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; --i) {
        header_len = (header_len << 8) | static_cast<uint8_t>(base[i]);
    }
    if (header_len > k_max_header_bytes || header_len > mapped_.size() - 8) {
        fail(path, "invalid header length " + std::to_string(header_len));
    }

    data_offset_ = 8 + header_len;
    const std::byte* data_base = base + data_offset_;
    const std::size_t data_bytes = mapped_.size() - static_cast<std::size_t>(data_offset_);

    nlohmann::ordered_json header;
    try {
        header = nlohmann::ordered_json::parse(
            reinterpret_cast<const char*>(base + 8),
            reinterpret_cast<const char*>(data_base));
    } catch (const nlohmann::json::exception& e) {
        fail(path, std::string("malformed JSON header: ") + e.what());
    }
    if (!header.is_object()) fail(path, "header is not a JSON object");

    for (const auto& [name, entry] : header.items()) {
        if (name == "__metadata__") {
            if (!entry.is_object()) fail(path, "__metadata__ is not an object");
            for (const auto& [k, v] : entry.items()) {
                if (v.is_string()) {
                    metadata_.emplace(k, v.get<std::string>());
                } else if (v.is_number() || v.is_boolean()) {
                    metadata_.emplace(k, v.dump());
                }
            }
            continue;
        }

        if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") ||
            !entry.contains("data_offsets") || !entry["dtype"].is_string() ||
            !entry["shape"].is_array() || !entry["data_offsets"].is_array() ||
            entry["data_offsets"].size() != 2) {
            fail(path, "malformed entry for tensor " + name);
        }

        TensorInfo info;
        info.name = name;
        info.dtype_name = entry["dtype"].get<std::string>();
        info.storage = parse_dtype(info.dtype_name);

        for (const auto& dim : entry["shape"]) {
            if (!dim.is_number_unsigned()) {
                fail(path, "tensor " + name + " has invalid shape dimension");
            }
            const uint64_t u = dim.get<uint64_t>();
            if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                fail(path, "tensor " + name + " dimension overflows int64");
            }
            info.shape.push_back(static_cast<int64_t>(u));
        }

        const auto& offs = entry["data_offsets"];
        if (!offs[0].is_number_unsigned() || !offs[1].is_number_unsigned()) {
            fail(path, "tensor " + name + " has invalid data_offsets");
        }
        const uint64_t begin = offs[0].get<uint64_t>();
        const uint64_t end = offs[1].get<uint64_t>();
        if (begin > end || end > data_bytes) {
            fail(path, "tensor " + name + " data_offsets out of bounds");
        }

        info.file_offset = data_offset_ + begin;
        info.bytes = static_cast<std::size_t>(end - begin);
        info.data = data_base + begin;

        if (const auto elem_bytes = dtype_elem_bytes(info.dtype_name)) {
            std::size_t expected = 0;
            if (!checked_byte_size(info.shape, *elem_bytes, expected) || info.bytes != expected) {
                fail(path, "tensor " + name + " byte size mismatches shape and dtype");
            }
        }

        tensors_.push_back(std::move(info));
    }

    std::sort(tensors_.begin(), tensors_.end(), [](const TensorInfo& a, const TensorInfo& b) {
        return a.file_offset != b.file_offset ? a.file_offset < b.file_offset : a.name < b.name;
    });

    index_.reserve(tensors_.size());
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
        index_.emplace(tensors_[i].name, i);
    }
}

std::vector<std::string> File::names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const TensorInfo& t : tensors_) out.push_back(t.name);
    return out;
}

const TensorInfo* File::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& File::require(std::string_view name) const {
    const TensorInfo* t = find(name);
    if (!t) fail(mapped_.path(), "missing tensor " + std::string(name));
    return *t;
}

void File::read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const TensorInfo& t = require(name);
    if (dst_bytes != t.bytes) {
        fail(mapped_.path(), "tensor " + std::string(name) + " size mismatch (got " +
                                 std::to_string(dst_bytes) + ", need " + std::to_string(t.bytes) + ")");
    }
    if (t.bytes > 0) std::memcpy(dst, t.data, t.bytes);
}

std::vector<std::byte> File::read_bytes(std::string_view name) const {
    const TensorInfo& t = require(name);
    std::vector<std::byte> out(t.bytes);
    if (t.bytes > 0) std::memcpy(out.data(), t.data, t.bytes);
    return out;
}

std::vector<float> File::read_f32(std::string_view name) const {
    return decode_tensor_f32(require(name));
}

namespace {

void validate_lexical_relative_shard(const std::filesystem::path& index_path,
                                     const std::string& shard_name) {
    if (shard_name.empty()) {
        fail(index_path, "weight_map contains empty shard path");
    }
    if (shard_name.find('\\') != std::string::npos) {
        fail(index_path, "weight_map shard path contains forbidden backslash: " + shard_name);
    }
    if (shard_name.size() >= 2 &&
        std::isalpha(static_cast<unsigned char>(shard_name[0])) != 0 && shard_name[1] == ':') {
        fail(index_path, "weight_map shard path contains drive prefix: " + shard_name);
    }
    if (shard_name.front() == '/') {
        fail(index_path, "weight_map shard path must be relative: " + shard_name);
    }
    const std::filesystem::path rel = os::path_from_utf8(shard_name);
    if (rel.is_absolute() || rel.has_root_path() || rel.has_root_name() ||
        rel.has_root_directory()) {
        fail(index_path, "weight_map shard path must be relative: " + shard_name);
    }
    for (const auto& part : rel) {
        if (part == "..") {
            fail(index_path, "weight_map shard path escapes directory: " + shard_name);
        }
    }
    const std::filesystem::path norm = rel.lexically_normal();
    if (norm.empty() || norm == ".") {
        fail(index_path, "weight_map shard path is empty after normalization: " + shard_name);
    }
    for (const auto& part : norm) {
        if (part == "..") {
            fail(index_path, "weight_map shard path escapes directory: " + shard_name);
        }
    }
}

std::optional<uint32_t> parse_consolidated_shard_index(std::string_view filename) noexcept {
    constexpr std::string_view k_prefix = "consolidated.";
    constexpr std::string_view k_suffix = ".safetensors";
    if (filename.size() <= k_prefix.size() + k_suffix.size()) return std::nullopt;
    if (!parse::starts_with_icase(filename, k_prefix) ||
        !parse::ends_with_icase(filename, k_suffix)) {
        return std::nullopt;
    }
    const std::string_view digits =
        filename.substr(k_prefix.size(), filename.size() - k_prefix.size() - k_suffix.size());
    if (digits.size() < 2 || digits.size() > 5) return std::nullopt;
    uint32_t idx = 0;
    for (const char ch : digits) {
        if (ch < '0' || ch > '9') return std::nullopt;
        idx = idx * 10u + static_cast<uint32_t>(ch - '0');
    }
    return idx;
}

std::vector<std::filesystem::path> discover_numbered_safetensors_siblings(
    const std::filesystem::path& path, const parse::NumberedShard& shard) {
    namespace fs = std::filesystem;
    const fs::path parent = path.parent_path();
    const std::string ext = os::path_utf8(path.extension());

    std::vector<fs::path> out;
    out.reserve(shard.total);
    for (uint32_t k = 1; k <= shard.total; ++k) {
        const fs::path cand =
            parent / os::path_from_utf8(parse::format_numbered_shard(shard, k, ext));
        std::error_code ec;
        if (!fs::is_regular_file(cand, ec)) {
            fail(path, "missing safetensors shard " + std::to_string(k) + " of " +
                           std::to_string(shard.total) + ": " + os::path_utf8(cand));
        }
        out.push_back(cand);
    }
    return out;
}

void verify_safetensors_fd_headroom(std::size_t shard_count) {
    if (shard_count <= 32) return;
    const os::HeadroomCheck chk = os::check_fd_vma_headroom(shard_count, os::fd_limit_info());
    if (chk.status == os::HeadroomStatus::insufficient) throw std::runtime_error(chk.message);
    if (chk.status == os::HeadroomStatus::low_warning) {
        log::warn(chk.message);
        perf::state().note_engine("loader_fd_headroom_low", chk.message.c_str());
    }
}

}  // namespace

Bundle::Bundle(const std::filesystem::path& path) : path_(path) {
    namespace fs = std::filesystem;
    fs::path index_path;
    std::vector<fs::path> shard_paths;

    auto index_files = [&](const std::vector<fs::path>& paths) {
        verify_safetensors_fd_headroom(paths.size());
        files_.reserve(paths.size());
        std::size_t total_tensors = 0;
        for (const fs::path& p : paths) {
            files_.push_back(std::make_unique<File>(p));
            total_tensors += files_.back()->tensors().size();
        }
        index_.reserve(total_tensors);
        for (const auto& fp : files_) {
            const File& f = *fp;
            for (const TensorInfo& t : f.tensors()) {
                if (!index_.emplace(t.name, Entry{&f, &t}).second) {
                    fail(path_, "duplicate tensor name across safetensors shards: " + t.name);
                }
            }
        }
    };

    if (fs::is_directory(path)) {
        std::error_code ec;
        const fs::path default_index = path / "model.safetensors.index.json";
        if (fs::is_regular_file(default_index, ec)) {
            index_path = default_index;
        } else {
            std::vector<fs::path> index_candidates;
            std::vector<fs::path> all_st;
            for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
                std::error_code f_ec;
                if (!it->is_regular_file(f_ec)) continue;
                const std::string fname = os::path_utf8(it->path().filename());
                if (parse::ends_with_icase(fname, ".safetensors.index.json")) {
                    index_candidates.push_back(it->path());
                } else if (parse::ends_with_icase(fname, ".safetensors")) {
                    all_st.push_back(it->path());
                }
            }
            auto sort_by_name = [](std::vector<fs::path>& v) {
                std::sort(v.begin(), v.end(), [](const fs::path& a, const fs::path& b) {
                    return os::path_utf8(a.filename()) < os::path_utf8(b.filename());
                });
            };
            sort_by_name(index_candidates);
            sort_by_name(all_st);

            if (index_candidates.size() == 1) {
                index_path = index_candidates.front();
            } else if (index_candidates.size() > 1) {
                std::string list;
                for (std::size_t i = 0; i < index_candidates.size(); ++i) {
                    if (i > 0) list += ", ";
                    list += os::path_utf8(index_candidates[i].filename());
                }
                fail(path, "ambiguous safetensors index files: " + list);
            } else if (fs::is_regular_file(path / "model.safetensors", ec)) {
                shard_paths.push_back(path / "model.safetensors");
            } else {
                struct NumberedItem {
                    fs::path path;
                    parse::NumberedShard info;
                };
                std::vector<NumberedItem> numbered;
                std::vector<std::pair<uint32_t, fs::path>> consolidated;
                for (const fs::path& st : all_st) {
                    const std::string fname = os::path_utf8(st.filename());
                    if (auto n = parse::numbered_shard(fname, ".safetensors")) {
                        numbered.push_back(NumberedItem{st, std::move(*n)});
                    } else if (auto c = parse_consolidated_shard_index(fname)) {
                        consolidated.emplace_back(*c, st);
                    }
                }

                if (!numbered.empty()) {
                    const std::string& prefix = numbered.front().info.prefix;
                    const uint32_t total = numbered.front().info.total;
                    std::map<uint32_t, fs::path> by_idx;
                    for (const NumberedItem& item : numbered) {
                        if (item.info.prefix != prefix) {
                            fail(path, "ambiguous numbered safetensors prefixes: '" + prefix +
                                           "' vs '" + item.info.prefix + "'");
                        }
                        if (item.info.total != total) {
                            fail(path, "mismatched shard total in " +
                                           os::path_utf8(item.path.filename()) + " (expected " +
                                           std::to_string(total) + ", got " +
                                           std::to_string(item.info.total) + ")");
                        }
                        if (!by_idx.emplace(item.info.index, item.path).second) {
                            fail(path, "duplicate safetensors shard index " +
                                           std::to_string(item.info.index));
                        }
                    }
                    const std::string ext = os::path_utf8(numbered.front().path.extension());
                    shard_paths.reserve(total);
                    for (uint32_t k = 1; k <= total; ++k) {
                        const auto it = by_idx.find(k);
                        if (it == by_idx.end()) {
                            const std::string missing =
                                parse::format_numbered_shard(numbered.front().info, k, ext);
                            fail(path, "missing safetensors shard " + std::to_string(k) + " of " +
                                           std::to_string(total) + ": " +
                                           os::path_utf8(path / os::path_from_utf8(missing)));
                        }
                        shard_paths.push_back(it->second);
                    }
                } else if (!consolidated.empty()) {
                    std::map<uint32_t, fs::path> by_idx;
                    for (const auto& [idx, p] : consolidated) {
                        if (!by_idx.emplace(idx, p).second) {
                            fail(path, "duplicate consolidated safetensors shard index " +
                                           std::to_string(idx));
                        }
                    }
                    const uint32_t first_idx = by_idx.begin()->first;
                    if (first_idx != 0u && first_idx != 1u) {
                        fail(path, "consolidated safetensors shards must start at 0 or 1 (got " +
                                       std::to_string(first_idx) + ")");
                    }
                    shard_paths.reserve(by_idx.size());
                    uint32_t expected = first_idx;
                    for (const auto& [idx, p] : by_idx) {
                        if (idx != expected) {
                            fail(path, "gap in consolidated safetensors shards: missing index " +
                                           std::to_string(expected));
                        }
                        shard_paths.push_back(p);
                        ++expected;
                    }
                } else if (all_st.size() == 1) {
                    shard_paths.push_back(all_st.front());
                } else if (all_st.size() > 1) {
                    std::string list;
                    for (std::size_t i = 0; i < all_st.size(); ++i) {
                        if (i > 0) list += ", ";
                        list += os::path_utf8(all_st[i].filename());
                    }
                    fail(path, "ambiguous safetensors files in directory: " + list);
                } else {
                    fail(path, "no safetensors weights found in " + os::path_utf8(path));
                }
            }
        }
    } else if (parse::ends_with_icase(os::path_utf8(path.filename()), ".json")) {
        index_path = path;
    } else if (parse::ends_with_icase(os::path_utf8(path.filename()), ".safetensors")) {
        const std::string fname = os::path_utf8(path.filename());
        if (const auto shard = parse::numbered_shard(fname, ".safetensors");
            shard && shard->total > 1) {
            shard_paths = discover_numbered_safetensors_siblings(path, *shard);
        } else {
            shard_paths.push_back(path);
        }
    } else {
        shard_paths.push_back(path);
    }

    if (!shard_paths.empty()) {
        index_files(shard_paths);
        return;
    }

    const std::string raw = os::read_text(index_path);
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(raw);
    } catch (const nlohmann::json::exception& e) {
        fail(index_path, std::string("invalid JSON: ") + e.what());
    }
    if (!j.is_object() || !j.contains("weight_map") || !j["weight_map"].is_object()) {
        fail(index_path, "missing weight_map object");
    }

    const fs::path dir = index_path.parent_path();
    const auto& weight_map = j["weight_map"];

    std::vector<std::string> unique_shard_names;
    std::unordered_set<std::string> seen_shards;
    for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
        if (!it.value().is_string()) {
            fail(index_path, "weight_map entry " + it.key() + " is not a string");
        }
        const std::string shard_name = it.value().get<std::string>();
        validate_lexical_relative_shard(index_path, shard_name);
        if (seen_shards.insert(shard_name).second) {
            unique_shard_names.push_back(shard_name);
        }
    }
    verify_safetensors_fd_headroom(unique_shard_names.size());

    StringMap<const File*> shards;
    shards.reserve(unique_shard_names.size());
    files_.reserve(unique_shard_names.size());
    for (const std::string& shard_name : unique_shard_names) {
        files_.push_back(std::make_unique<File>(dir / os::path_from_utf8(shard_name)));
        shards.emplace(shard_name, files_.back().get());
    }

    index_.reserve(weight_map.size());
    for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
        const std::string shard_name = it.value().get<std::string>();
        const File* sf = shards.find(shard_name)->second;
        const TensorInfo* info = sf->find(it.key());
        if (!info) {
            fail(index_path, "tensor " + it.key() + " not found in shard " + shard_name);
        }
        if (!index_.emplace(it.key(), Entry{sf, info}).second) {
            fail(index_path, "duplicate tensor name in weight_map: " + it.key());
        }
    }
}

std::vector<std::string> Bundle::names() const {
    std::vector<std::string> out;
    out.reserve(index_.size());
    for (const auto& [name, entry] : index_) {
        (void)entry;
        out.push_back(name);
    }
    std::sort(out.begin(), out.end());
    return out;
}

Entry Bundle::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    return it == index_.end() ? Entry{} : it->second;
}

Entry Bundle::require(std::string_view name) const {
    const Entry e = find(name);
    if (!e) fail(path_, "missing tensor " + std::string(name));
    return e;
}

void Bundle::read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const Entry e = require(name);
    if (dst_bytes != e->bytes) {
        fail(path_, "tensor " + std::string(name) + " size mismatch (got " +
                        std::to_string(dst_bytes) + ", need " + std::to_string(e->bytes) + ")");
    }
    if (e->bytes > 0) std::memcpy(dst, e->data, e->bytes);
}

std::vector<std::byte> Bundle::read_bytes(std::string_view name) const {
    const Entry e = require(name);
    std::vector<std::byte> out(e->bytes);
    if (e->bytes > 0) std::memcpy(out.data(), e->data, e->bytes);
    return out;
}

std::vector<float> Bundle::read_f32(std::string_view name) const {
    return decode_tensor_f32(*require(name));
}

void write_file(const std::filesystem::path& path,
                std::span<const WriteTensor> tensors,
                const StringMap<std::string>& metadata) {
    nlohmann::ordered_json header = nlohmann::ordered_json::object();
    if (!metadata.empty()) {
        nlohmann::ordered_json meta = nlohmann::ordered_json::object();
        for (const auto& [k, v] : metadata) meta[k] = v;
        header["__metadata__"] = std::move(meta);
    }

    uint64_t offset = 0;
    for (const WriteTensor& t : tensors) {
        const std::string_view dtype = dtype_name_of(t.storage);
        const std::size_t elem_bytes = dtype_elem_bytes(dtype).value();
        std::size_t expected = 0;
        if (!checked_byte_size(t.shape, elem_bytes, expected) || t.data.size() != expected) {
            fail(path, "write tensor " + t.name + " byte size mismatches shape and dtype");
        }
        header[t.name] = {
            {"dtype", std::string(dtype)},
            {"shape", t.shape},
            {"data_offsets", {offset, offset + t.data.size()}},
        };
        offset += t.data.size();
    }

    std::string text = header.dump();
    text.resize((text.size() + 7) / 8 * 8, ' ');

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) fail(path, "cannot open for writing");

    uint64_t header_len = static_cast<uint64_t>(text.size());
    unsigned char len_le[8];
    for (int i = 0; i < 8; ++i) {
        len_le[i] = static_cast<unsigned char>((header_len >> (i * 8)) & 0xFFu);
    }
    out.write(reinterpret_cast<const char*>(len_le), 8);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    for (const WriteTensor& t : tensors) {
        if (!t.data.empty()) {
            out.write(reinterpret_cast<const char*>(t.data.data()),
                      static_cast<std::streamsize>(t.data.size()));
        }
    }
    out.close();
    if (!out) fail(path, "write failed");
}

}  // namespace seppia::safetensors
