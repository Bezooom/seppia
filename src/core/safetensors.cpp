#include "core/os.h"
#include "core/safetensors.h"

#include "core/convert.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace seppia::safetensors {
namespace {

constexpr uint64_t k_max_header_bytes = uint64_t{100} << 20;

struct DtypeEntry {
    std::string_view name;
    std::size_t elem_bytes;
    std::optional<weights::Storage> storage;
};

constexpr auto k_dtype_table = std::to_array<DtypeEntry>({
    {"BOOL", 1, std::nullopt},
    {"U8", 1, weights::Storage::u8},
    {"I8", 1, weights::Storage::i8},
    {"F8_E4M3", 1, weights::Storage::fp8_e4m3},
    {"F8_E5M2", 1, weights::Storage::fp8_e5m2},
    {"F8_E8M0", 1, weights::Storage::fp8_e8m0},
    {"U16", 2, std::nullopt},
    {"I16", 2, weights::Storage::i16},
    {"F16", 2, weights::Storage::f16},
    {"BF16", 2, weights::Storage::bf16},
    {"U32", 4, std::nullopt},
    {"I32", 4, weights::Storage::i32},
    {"F32", 4, weights::Storage::f32},
    {"U64", 8, std::nullopt},
    {"I64", 8, weights::Storage::i64},
    {"F64", 8, std::nullopt},
});

[[noreturn]] void fail(const std::filesystem::path& path, std::string_view what) {
    throw std::runtime_error("safetensors " + os::path_utf8(path) + ": " + std::string(what));
}

constexpr std::optional<std::size_t> dtype_elem_bytes(std::string_view dtype) noexcept {
    for (const DtypeEntry& entry : k_dtype_table) {
        if (entry.name == dtype) return entry.elem_bytes;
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
    for (const DtypeEntry& entry : k_dtype_table) {
        if (entry.name == dtype_name) return entry.storage;
    }
    return std::nullopt;
}

std::string_view dtype_name_of(weights::Storage storage) {
    for (const DtypeEntry& entry : k_dtype_table) {
        if (entry.storage && *entry.storage == storage) return entry.name;
    }
    throw std::invalid_argument("safetensors: storage type has no safetensors dtype");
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

Bundle::Bundle(const std::filesystem::path& path) : path_(path) {
    namespace fs = std::filesystem;
    fs::path index_path;
    fs::path single;

    if (fs::is_directory(path)) {
        if (fs::exists(path / "model.safetensors.index.json")) {
            index_path = path / "model.safetensors.index.json";
        } else if (fs::exists(path / "model.safetensors")) {
            single = path / "model.safetensors";
        } else {
            fail(path, "directory contains neither model.safetensors.index.json nor model.safetensors");
        }
    } else if (path.extension() == ".json") {
        index_path = path;
    } else {
        single = path;
    }

    if (!single.empty()) {
        files_.push_back(std::make_unique<File>(single));
        const File& f = *files_.back();
        index_.reserve(f.tensors().size());
        for (const TensorInfo& t : f.tensors()) {
            index_.emplace(t.name, Entry{&f, &t});
        }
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
    StringMap<const File*> shards;
    const auto& weight_map = j["weight_map"];
    index_.reserve(weight_map.size());

    for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
        if (!it.value().is_string()) {
            fail(index_path, "weight_map entry " + it.key() + " is not a string");
        }
        const std::string shard_name = it.value().get<std::string>();
        auto shard_it = shards.find(shard_name);
        if (shard_it == shards.end()) {
            files_.push_back(std::make_unique<File>(dir / shard_name));
            shard_it = shards.emplace(shard_name, files_.back().get()).first;
        }
        const TensorInfo* info = shard_it->second->find(it.key());
        if (!info) {
            fail(index_path, "tensor " + it.key() + " not found in shard " + shard_name);
        }
        index_.emplace(it.key(), Entry{shard_it->second, info});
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
