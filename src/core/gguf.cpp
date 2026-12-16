#include "core/os.h"
#include "core/gguf.h"

#include "core/check.h"
#include "core/convert.h"
#include "core/math.h"

#include <cstring>
#include <limits>
#include <stdexcept>

namespace seppia::gguf {
namespace {

constexpr int k_max_array_depth = 8;

[[noreturn]] void fail(const std::filesystem::path& path, std::string_view what) {
    throw std::runtime_error("gguf " + os::path_utf8(path) + ": " + std::string(what));
}

struct Cursor {
    const std::byte* base = nullptr;
    std::size_t size = 0;
    std::size_t pos = 0;
    const std::filesystem::path* path = nullptr;

    std::size_t remaining() const noexcept { return size - pos; }

    void need(std::size_t n) const {
        if (n > remaining()) fail(*path, "unexpected end of file");
    }

    template <class T>
    T read_pod() {
        need(sizeof(T));
        T v{};
        std::memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }

    bool read_bool() {
        const uint8_t b = read_pod<uint8_t>();
        if (b > 1) fail(*path, "invalid boolean KV value");
        return b != 0;
    }

    std::string read_string() {
        const uint64_t len = read_pod<uint64_t>();
        if (len > remaining()) fail(*path, "string length exceeds file size");
        std::string s(reinterpret_cast<const char*>(base + pos), static_cast<std::size_t>(len));
        pos += static_cast<std::size_t>(len);
        return s;
    }
};

std::size_t min_elem_bytes(ValueType t) noexcept {
    switch (t) {
        case ValueType::uint8:
        case ValueType::int8:
        case ValueType::bool_:   return 1;
        case ValueType::uint16:
        case ValueType::int16:   return 2;
        case ValueType::uint32:
        case ValueType::int32:
        case ValueType::float32: return 4;
        case ValueType::uint64:
        case ValueType::int64:
        case ValueType::float64:
        case ValueType::string:  return 8;
        case ValueType::array:   return 12;
    }
    SEPPIA_UNREACHABLE();
}

ValueType parse_value_type(Cursor& c, uint32_t raw) {
    if (raw > static_cast<uint32_t>(ValueType::float64)) {
        fail(*c.path, "unknown KV value type " + std::to_string(raw));
    }
    return static_cast<ValueType>(raw);
}

template <class T>
std::vector<T> read_pod_vec(Cursor& c, std::size_t count) {
    if (count > c.remaining() / sizeof(T)) fail(*c.path, "array exceeds file size");
    std::vector<T> out(count);
    if (count > 0) {
        std::memcpy(out.data(), c.base + c.pos, count * sizeof(T));
        c.pos += count * sizeof(T);
    }
    return out;
}

Array read_array(Cursor& c, int depth) {
    if (depth > k_max_array_depth) fail(*c.path, "nested array depth exceeded");
    const ValueType elem_type = parse_value_type(c, c.read_pod<uint32_t>());
    const uint64_t count_u64 = c.read_pod<uint64_t>();
    const std::size_t min_bytes = min_elem_bytes(elem_type);
    if (count_u64 > c.remaining() / min_bytes) fail(*c.path, "array count exceeds file size");
    const auto count = static_cast<std::size_t>(count_u64);

    Array arr;
    arr.elem_type = elem_type;
    switch (elem_type) {
        case ValueType::uint8:   arr.data = read_pod_vec<uint8_t>(c, count); break;
        case ValueType::int8:    arr.data = read_pod_vec<int8_t>(c, count); break;
        case ValueType::uint16:  arr.data = read_pod_vec<uint16_t>(c, count); break;
        case ValueType::int16:   arr.data = read_pod_vec<int16_t>(c, count); break;
        case ValueType::uint32:  arr.data = read_pod_vec<uint32_t>(c, count); break;
        case ValueType::int32:   arr.data = read_pod_vec<int32_t>(c, count); break;
        case ValueType::float32: arr.data = read_pod_vec<float>(c, count); break;
        case ValueType::bool_: {
            std::vector<bool> out;
            out.reserve(count);
            for (std::size_t i = 0; i < count; ++i) out.push_back(c.read_bool());
            arr.data = std::move(out);
            break;
        }
        case ValueType::string: {
            std::vector<std::string> out;
            out.reserve(count);
            for (std::size_t i = 0; i < count; ++i) out.push_back(c.read_string());
            arr.data = std::move(out);
            break;
        }
        case ValueType::uint64:  arr.data = read_pod_vec<uint64_t>(c, count); break;
        case ValueType::int64:   arr.data = read_pod_vec<int64_t>(c, count); break;
        case ValueType::float64: arr.data = read_pod_vec<double>(c, count); break;
        case ValueType::array: {
            std::vector<Array> out;
            out.reserve(count);
            for (std::size_t i = 0; i < count; ++i) out.push_back(read_array(c, depth + 1));
            arr.data = std::move(out);
            break;
        }
    }
    return arr;
}

Value read_value(Cursor& c) {
    const ValueType type = parse_value_type(c, c.read_pod<uint32_t>());
    Value v;
    v.type = type;
    switch (type) {
        case ValueType::uint8:   v.data = c.read_pod<uint8_t>(); break;
        case ValueType::int8:    v.data = c.read_pod<int8_t>(); break;
        case ValueType::uint16:  v.data = c.read_pod<uint16_t>(); break;
        case ValueType::int16:   v.data = c.read_pod<int16_t>(); break;
        case ValueType::uint32:  v.data = c.read_pod<uint32_t>(); break;
        case ValueType::int32:   v.data = c.read_pod<int32_t>(); break;
        case ValueType::float32: v.data = c.read_pod<float>(); break;
        case ValueType::bool_:   v.data = c.read_bool(); break;
        case ValueType::string:  v.data = c.read_string(); break;
        case ValueType::array:   v.data = read_array(c, 1); break;
        case ValueType::uint64:  v.data = c.read_pod<uint64_t>(); break;
        case ValueType::int64:   v.data = c.read_pod<int64_t>(); break;
        case ValueType::float64: v.data = c.read_pod<double>(); break;
    }
    return v;
}

}  // namespace

std::size_t Array::size() const noexcept {
    return std::visit([](const auto& vec) noexcept { return vec.size(); }, data);
}

std::optional<weights::Storage> storage_from_ggml_type(uint32_t ggml_type) noexcept {
    switch (ggml_type) {
        case 0:  return weights::Storage::f32;
        case 1:  return weights::Storage::f16;
        case 2:  return weights::Storage::q4_0;
        case 3:  return weights::Storage::q4_1;
        case 6:  return weights::Storage::q5_0;
        case 7:  return weights::Storage::q5_1;
        case 8:  return weights::Storage::q8_0;
        case 10: return weights::Storage::q2_k;
        case 11: return weights::Storage::q3_k;
        case 12: return weights::Storage::q4_k;
        case 13: return weights::Storage::q5_k;
        case 14: return weights::Storage::q6_k;
        case 16: return weights::Storage::iq2_xxs;
        case 17: return weights::Storage::iq2_xs;
        case 18: return weights::Storage::iq3_xxs;
        case 19: return weights::Storage::iq1_s;
        case 20: return weights::Storage::iq4_nl;
        case 21: return weights::Storage::iq3_s;
        case 22: return weights::Storage::iq2_s;
        case 23: return weights::Storage::iq4_xs;
        case 24: return weights::Storage::i8;
        case 25: return weights::Storage::i16;
        case 26: return weights::Storage::i32;
        case 27: return weights::Storage::i64;
        case 29: return weights::Storage::iq1_m;
        case 30: return weights::Storage::bf16;
        case 39: return weights::Storage::mxfp4;
        case 40: return weights::Storage::nvfp4_ggml;
        case 42: return weights::Storage::q2_0;
        case 43: return weights::Storage::fp8_e4m3;
        case 46: return weights::Storage::mxfp8_ggml;
        default: return std::nullopt;
    }
}

std::size_t TensorInfo::numel() const {
    std::size_t n = 1;
    for (int64_t d : ne) {
        if (d <= 0) throw std::runtime_error("gguf: non-positive dimension in " + name);
        const auto u = static_cast<std::size_t>(d);
        if (n > std::numeric_limits<std::size_t>::max() / u) {
            throw std::overflow_error("gguf: element count overflow in " + name);
        }
        n *= u;
    }
    return n;
}

File::File(const std::filesystem::path& path)
    : File(os::MappedFile(path), nullptr, 0, 0) {}

File File::open_slice(const os::MappedFile* backing, uint64_t base_offset, uint64_t slice_bytes) {
    if (backing == nullptr || backing->data() == nullptr) {
        throw std::invalid_argument("gguf::File::open_slice: null backing MappedFile");
    }
    const uint64_t backing_size = static_cast<uint64_t>(backing->size());
    if (base_offset > backing_size || slice_bytes > backing_size - base_offset) {
        throw std::out_of_range("gguf::File::open_slice: slice range exceeds backing file");
    }
    if (slice_bytes < 24) {
        fail(backing->path(), "slice shorter than GGUF v3 header");
    }
    return File(os::MappedFile{}, backing, base_offset, slice_bytes);
}

File::File(os::MappedFile owned, const os::MappedFile* external,
           uint64_t base_offset, uint64_t slice_bytes)
    : owned_mapped_(std::move(owned)),
      external_mapped_(external),
      base_offset_(base_offset),
      slice_bytes_(external != nullptr ? slice_bytes
                                       : static_cast<uint64_t>(owned_mapped_.size())) {
    parse_header_and_tensors();
}

void File::parse_header_and_tensors() {
    const os::MappedFile* backing = mapped_file();
    const std::filesystem::path& file_path = backing->path();
    if (slice_bytes_ < 24) fail(file_path, "file shorter than GGUF v3 header");

    Cursor cur{backing->data() + base_offset_, static_cast<std::size_t>(slice_bytes_), 0,
               &file_path};
    char magic[4];
    std::memcpy(magic, cur.base, 4);
    cur.pos = 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) fail(file_path, "invalid magic (expected GGUF)");

    version_ = cur.read_pod<uint32_t>();
    if (version_ != k_version_v3) {
        fail(file_path, "unsupported GGUF version " + std::to_string(version_) + " (expected 3)");
    }

    const uint64_t tensor_count = cur.read_pod<uint64_t>();
    const uint64_t kv_count = cur.read_pod<uint64_t>();
    if (kv_count > cur.remaining() / 12) fail(file_path, "kv_count exceeds file size");
    if (tensor_count > cur.remaining() / 16) fail(file_path, "tensor_count exceeds file size");

    kv_.reserve(static_cast<std::size_t>(kv_count));
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key = cur.read_string();
        Value val = read_value(cur);
        kv_.insert_or_assign(std::move(key), std::move(val));
    }

    if (const auto align_opt = kv_u64("general.alignment")) {
        if (*align_opt == 0 || !math::is_pow2(static_cast<std::size_t>(*align_opt))) {
            fail(file_path, "general.alignment must be a positive power of two");
        }
        alignment_ = static_cast<std::size_t>(*align_opt);
    }

    tensors_.reserve(static_cast<std::size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        TensorInfo info;
        info.name = cur.read_string();
        const uint32_t ndim = cur.read_pod<uint32_t>();
        if (ndim == 0 || ndim > 4) {
            fail(file_path, "tensor " + info.name + " has unsupported ndim " + std::to_string(ndim));
        }
        info.ne.reserve(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            const uint64_t dim = cur.read_pod<uint64_t>();
            if (dim == 0 || dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                fail(file_path, "tensor " + info.name + " has invalid dimension");
            }
            info.ne.push_back(static_cast<int64_t>(dim));
        }
        info.ggml_type = cur.read_pod<uint32_t>();
        const auto storage = storage_from_ggml_type(info.ggml_type);
        if (!storage) {
            fail(file_path, "tensor " + info.name + " has unsupported ggml_type " +
                                std::to_string(info.ggml_type));
        }
        info.storage = *storage;
        info.rel_offset = cur.read_pod<uint64_t>();
        tensors_.push_back(std::move(info));
    }

    const uint64_t aligned =
        math::align_up(static_cast<uint64_t>(cur.pos), static_cast<uint64_t>(alignment_));
    if (aligned <= slice_bytes_) {
        data_offset_ = aligned;
    } else if (tensors_.empty()) {
        data_offset_ = static_cast<uint64_t>(cur.pos);
    } else {
        fail(file_path, "aligned tensor data offset exceeds file size");
    }

    const uint64_t data_size = slice_bytes_ - data_offset_;
    index_.reserve(tensors_.size());
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
        TensorInfo& t = tensors_[i];
        std::size_t rows = 1;
        for (std::size_t d = 1; d < t.ne.size(); ++d) {
            const auto dim = static_cast<std::size_t>(t.ne[d]);
            if (rows > std::numeric_limits<std::size_t>::max() / dim) {
                fail(file_path, "tensor " + t.name + " row count overflow");
            }
            rows *= dim;
        }
        const auto bytes = weights::storage_bytes(t.storage, static_cast<std::size_t>(t.ne[0]), rows);
        if (!bytes) {
            fail(file_path, "tensor " + t.name + " row width " + std::to_string(t.ne[0]) +
                                " incompatible with ggml_type " + std::to_string(t.ggml_type));
        }
        if (t.rel_offset > data_size || *bytes > data_size - t.rel_offset) {
            fail(file_path, "tensor " + t.name + " byte range exceeds file size");
        }
        t.bytes = *bytes;
        t.file_offset = base_offset_ + data_offset_ + t.rel_offset;
        t.data = backing->data() + t.file_offset;

        if (!index_.emplace(t.name, i).second) {
            fail(file_path, "duplicate tensor name " + t.name);
        }
    }
}

const Value* File::find_kv(std::string_view key) const noexcept {
    const auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

std::optional<std::string_view> File::kv_string(std::string_view key) const noexcept {
    const Value* v = find_kv(key);
    if (!v) return std::nullopt;
    if (const auto* s = std::get_if<std::string>(&v->data)) return std::string_view(*s);
    return std::nullopt;
}

std::optional<uint64_t> File::kv_u64(std::string_view key) const noexcept {
    const Value* v = find_kv(key);
    if (!v) return std::nullopt;
    if (const auto* x = std::get_if<uint64_t>(&v->data)) return *x;
    if (const auto* x = std::get_if<uint32_t>(&v->data)) return static_cast<uint64_t>(*x);
    if (const auto* x = std::get_if<uint16_t>(&v->data)) return static_cast<uint64_t>(*x);
    if (const auto* x = std::get_if<uint8_t>(&v->data)) return static_cast<uint64_t>(*x);
    if (const auto* x = std::get_if<int64_t>(&v->data); x && *x >= 0) return static_cast<uint64_t>(*x);
    if (const auto* x = std::get_if<int32_t>(&v->data); x && *x >= 0) return static_cast<uint64_t>(*x);
    return std::nullopt;
}

std::optional<int64_t> File::kv_i64(std::string_view key) const noexcept {
    const Value* v = find_kv(key);
    if (!v) return std::nullopt;
    if (const auto* x = std::get_if<int64_t>(&v->data)) return *x;
    if (const auto* x = std::get_if<int32_t>(&v->data)) return static_cast<int64_t>(*x);
    if (const auto* x = std::get_if<int16_t>(&v->data)) return static_cast<int64_t>(*x);
    if (const auto* x = std::get_if<int8_t>(&v->data)) return static_cast<int64_t>(*x);
    if (const auto* x = std::get_if<uint32_t>(&v->data)) return static_cast<int64_t>(*x);
    if (const auto* x = std::get_if<uint16_t>(&v->data)) return static_cast<int64_t>(*x);
    if (const auto* x = std::get_if<uint8_t>(&v->data)) return static_cast<int64_t>(*x);
    if (const auto* x = std::get_if<uint64_t>(&v->data);
        x && *x <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return static_cast<int64_t>(*x);
    }
    return std::nullopt;
}

std::optional<double> File::kv_f64(std::string_view key) const noexcept {
    const Value* v = find_kv(key);
    if (!v) return std::nullopt;
    if (const auto* x = std::get_if<double>(&v->data)) return *x;
    if (const auto* x = std::get_if<float>(&v->data)) return static_cast<double>(*x);
    return std::nullopt;
}

std::optional<bool> File::kv_bool(std::string_view key) const noexcept {
    const Value* v = find_kv(key);
    if (!v) return std::nullopt;
    if (const auto* x = std::get_if<bool>(&v->data)) return *x;
    return std::nullopt;
}

const Array* File::kv_array(std::string_view key) const noexcept {
    const Value* v = find_kv(key);
    if (!v) return nullptr;
    return std::get_if<Array>(&v->data);
}

const std::vector<std::string>* File::kv_string_array(std::string_view key) const noexcept {
    const Array* a = kv_array(key);
    return a ? std::get_if<std::vector<std::string>>(&a->data) : nullptr;
}

const std::vector<int32_t>* File::kv_i32_array(std::string_view key) const noexcept {
    const Array* a = kv_array(key);
    return a ? std::get_if<std::vector<int32_t>>(&a->data) : nullptr;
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
    if (!t) fail(path(), "missing tensor " + std::string(name));
    return *t;
}

void File::read_bytes(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const TensorInfo& t = require(name);
    if (dst_bytes != t.bytes) {
        fail(path(), "tensor " + std::string(name) + " size mismatch (got " +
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
    const TensorInfo& t = require(name);
    return decode_scalar_f32(t.storage, t.data, t.bytes, t.numel(),
                             "gguf " + os::path_utf8(path()) + ": tensor " + t.name, false);
}

}  // namespace seppia::gguf
