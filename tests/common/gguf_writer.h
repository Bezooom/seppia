#pragma once

#include "core/convert.h"
#include "core/gguf.h"
#include "core/math.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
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

    static constexpr uint32_t k_ggml_f32 = 0u;
    static constexpr uint32_t k_ggml_bf16 = 30u;

    struct PendingTensor {
        std::string name;
        std::vector<uint64_t> ne;
        uint32_t ggml_type = 0;
        std::vector<std::byte> payload;
    };

    std::vector<PendingTensor> tensors;

    static std::size_t ne_elems(std::initializer_list<uint64_t> ne) noexcept {
        std::size_t n = 1;
        for (uint64_t d : ne) n *= static_cast<std::size_t>(d);
        return n;
    }

    void add_tensor(std::string_view name, std::span<const uint64_t> ne, uint32_t ggml_type,
                    std::span<const std::byte> data) {
        PendingTensor t;
        t.name = std::string(name);
        t.ne.assign(ne.begin(), ne.end());
        t.ggml_type = ggml_type;
        t.payload.assign(data.begin(), data.end());
        tensors.push_back(std::move(t));
    }

    void add_f32_tensor(std::string_view name, std::initializer_list<uint64_t> ne,
                        std::span<const float> vals) {
        if (vals.size() != ne_elems(ne)) {
            throw std::invalid_argument("GgufWriter: f32 tensor size mismatch for " + std::string(name));
        }
        add_tensor(name, std::span<const uint64_t>(ne.begin(), ne.size()), k_ggml_f32,
                   std::as_bytes(vals));
    }

    void add_bf16_tensor(std::string_view name, std::initializer_list<uint64_t> ne,
                         std::span<const uint16_t> vals) {
        if (vals.size() != ne_elems(ne)) {
            throw std::invalid_argument("GgufWriter: bf16 tensor size mismatch for " + std::string(name));
        }
        add_tensor(name, std::span<const uint64_t>(ne.begin(), ne.size()), k_ggml_bf16,
                   std::as_bytes(vals));
    }

    static float det_unit_f32(uint64_t& seed) noexcept {
        seed = math::splitmix64(seed);
        return static_cast<float>(static_cast<int32_t>(seed >> 40) - (1 << 23)) *
               (1.0f / static_cast<float>(1 << 23));
    }

    void add_det_f32_tensor(std::string_view name, std::initializer_list<uint64_t> ne,
                            uint64_t& seed, float scale, float offset = 0.0f) {
        std::vector<float> vals(ne_elems(ne));
        for (float& v : vals) v = det_unit_f32(seed) * scale + offset;
        add_f32_tensor(name, ne, vals);
    }

    void add_det_bf16_tensor(std::string_view name, std::initializer_list<uint64_t> ne,
                             uint64_t& seed, float scale, float offset = 0.0f) {
        std::vector<uint16_t> vals(ne_elems(ne));
        for (uint16_t& v : vals) v = f32_to_bf16(det_unit_f32(seed) * scale + offset);
        add_bf16_tensor(name, ne, vals);
    }

    void emit_tensors(std::size_t alignment = 32) {
        if (buf.size() >= 24) {
            const uint64_t count = static_cast<uint64_t>(tensors.size());
            std::memcpy(buf.data() + 8, &count, sizeof(count));
        }
        uint64_t rel_off = 0;
        for (const PendingTensor& t : tensors) {
            str(t.name);
            pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) pod<uint64_t>(d);
            pod<uint32_t>(t.ggml_type);
            pod<uint64_t>(rel_off);
            rel_off = static_cast<uint64_t>(
                math::align_up(static_cast<std::size_t>(rel_off) + t.payload.size(), alignment));
        }
        pad_to(alignment);
        for (const PendingTensor& t : tensors) {
            raw(t.payload.data(), t.payload.size());
            pad_to(alignment);
        }
        tensors.clear();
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
