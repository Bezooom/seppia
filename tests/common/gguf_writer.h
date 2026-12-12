#pragma once

#include "core/gguf.h"
#include "core/math.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test {

struct GgufWriter {
    std::vector<std::byte> buf;

    template <class T>
    void pod(T v) {
        const std::size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }

    void raw(const void* p, std::size_t n) {
        const std::size_t off = buf.size();
        buf.resize(off + n);
        if (n > 0) std::memcpy(buf.data() + off, p, n);
    }

    void str(std::string_view s) {
        pod<uint64_t>(static_cast<uint64_t>(s.size()));
        raw(s.data(), s.size());
    }

    void header(uint64_t tensor_count, uint64_t kv_count, uint32_t version = 3) {
        raw("GGUF", 4);
        pod<uint32_t>(version);
        pod<uint64_t>(tensor_count);
        pod<uint64_t>(kv_count);
    }

    void kv_header(std::string_view key, gguf::ValueType type) {
        str(key);
        pod<uint32_t>(static_cast<uint32_t>(type));
    }

    void kv_str(std::string_view key, std::string_view val) {
        kv_header(key, gguf::ValueType::string);
        str(val);
    }

    void kv_u32(std::string_view key, uint32_t val) {
        kv_header(key, gguf::ValueType::uint32);
        pod<uint32_t>(val);
    }

    void kv_i32(std::string_view key, int32_t val) {
        kv_header(key, gguf::ValueType::int32);
        pod<int32_t>(val);
    }

    void kv_f32(std::string_view key, float val) {
        kv_header(key, gguf::ValueType::float32);
        pod<float>(val);
    }

    void kv_u32_array(std::string_view key, std::span<const uint32_t> vals) {
        kv_header(key, gguf::ValueType::array);
        pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::uint32));
        pod<uint64_t>(static_cast<uint64_t>(vals.size()));
        for (uint32_t v : vals) pod<uint32_t>(v);
    }

    void kv_i32_array(std::string_view key, std::span<const int32_t> vals) {
        kv_header(key, gguf::ValueType::array);
        pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::int32));
        pod<uint64_t>(static_cast<uint64_t>(vals.size()));
        for (int32_t v : vals) pod<int32_t>(v);
    }

    void kv_str_array(std::string_view key, std::span<const std::string> vals) {
        kv_header(key, gguf::ValueType::array);
        pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::string));
        pod<uint64_t>(static_cast<uint64_t>(vals.size()));
        for (const std::string& v : vals) str(v);
    }

    void pad_to(std::size_t alignment = 32) {
        buf.resize(math::align_up(buf.size(), alignment), std::byte{0});
    }

    void write_to(const std::filesystem::path& path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));
        if (!out.good()) {
            throw std::runtime_error("GgufWriter: failed to write " + path.string());
        }
    }
};

}  // namespace seppia::test
