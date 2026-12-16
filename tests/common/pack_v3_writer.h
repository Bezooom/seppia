#pragma once

#include "core/math.h"
#include "core/os.h"
#include "core/pack_v3.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test {

struct PackSectionSpec {
    std::string name;
    std::vector<std::byte> payload;
    uint8_t part = 0;
};

struct PackWriteOptions {
    pack::Magic magic = pack::Magic::seppia_mf;
    uint32_t version = pack::k_version_v3;
    bool zero_pack_id_single = true;
    bool write_subset_tables = true;
};

namespace detail {

inline void put_le32(std::byte* p, uint32_t v) noexcept {
    p[0] = static_cast<std::byte>(v & 0xFFu);
    p[1] = static_cast<std::byte>((v >> 8u) & 0xFFu);
    p[2] = static_cast<std::byte>((v >> 16u) & 0xFFu);
    p[3] = static_cast<std::byte>((v >> 24u) & 0xFFu);
}

inline void put_le64(std::byte* p, uint64_t v) noexcept {
    put_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    put_le32(p + 4, static_cast<uint32_t>(v >> 32u));
}

inline void write_bytes_file(const std::filesystem::path& path, const std::vector<std::byte>& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out.good()) {
        throw std::runtime_error("pack_v3_writer: failed to write " + os::path_utf8(path));
    }
}

inline void encode_section_entry(std::byte* dst, const std::string& name, uint64_t offset,
                                 uint64_t bytes, const pack::Sha256Digest& sha, uint8_t part) {
    if (name.size() > 64) {
        throw std::invalid_argument("pack_v3_writer: section name exceeds 64 bytes");
    }
    std::memset(dst, 0, 128);
    std::memcpy(dst, name.data(), name.size());
    put_le64(dst + 64, offset);
    put_le64(dst + 72, bytes);
    std::memcpy(dst + 80, sha.data(), 32);
    dst[112] = static_cast<std::byte>(part);
}

inline void encode_file_header(std::byte* dst, pack::Magic magic, uint32_t version,
                               uint32_t n_sections, uint64_t file_bytes, uint8_t part,
                               uint8_t extra_parts, const pack::Sha256Digest& pack_id) {
    std::memset(dst, 0, 64);
    const char* m = (magic == pack::Magic::basalt_mf) ? "BASALTMF" : "SEPPIAMF";
    std::memcpy(dst, m, 8);
    put_le32(dst + 8, version);
    put_le32(dst + 12, n_sections);
    put_le64(dst + 16, file_bytes);
    dst[24] = static_cast<std::byte>(part);
    dst[25] = static_cast<std::byte>(extra_parts);
    std::memcpy(dst + 32, pack_id.data(), 32);
}

}  // namespace detail

inline std::vector<std::filesystem::path> write_pack_v3_fixture(
    const std::filesystem::path& part1_path, const std::vector<PackSectionSpec>& sections,
    const PackWriteOptions& opts = {}) {
    uint8_t max_part = 0;
    for (const PackSectionSpec& s : sections) {
        if (s.part > max_part) max_part = s.part;
    }
    const uint8_t extra_parts = max_part;
    const uint32_t total_parts = static_cast<uint32_t>(extra_parts) + 1u;

    std::vector<std::vector<std::byte>> part_bufs(total_parts);
    for (uint32_t p = 0; p < total_parts; ++p) {
        part_bufs[p].resize(pack::k_header_bytes, std::byte{0});
    }

    struct LaidOut {
        std::string name;
        uint8_t part = 0;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        pack::Sha256Digest sha{};
    };
    std::vector<LaidOut> laid;
    laid.reserve(sections.size());

    for (const PackSectionSpec& s : sections) {
        auto& buf = part_bufs[s.part];
        const uint64_t off =
            math::align_up(static_cast<uint64_t>(buf.size()), pack::k_section_align_bytes);
        buf.resize(static_cast<std::size_t>(off), std::byte{0});
        const std::size_t bytes = s.payload.size();
        if (bytes > 0) {
            const std::size_t old_sz = buf.size();
            buf.resize(old_sz + bytes);
            std::memcpy(buf.data() + old_sz, s.payload.data(), bytes);
        }
        const pack::Sha256Digest sha =
            pack::Sha256::hash(s.payload.empty() ? nullptr : s.payload.data(), bytes);
        laid.push_back(LaidOut{s.name, s.part, off, static_cast<uint64_t>(bytes), sha});
    }

    pack::Sha256 id_hash;
    for (const LaidOut& e : laid) {
        id_hash.update(e.name.data(), e.name.size());
        const uint8_t nul = 0;
        id_hash.update(&nul, 1);
        id_hash.update(&e.part, 1);
        std::byte le[16];
        detail::put_le64(le, e.offset);
        detail::put_le64(le + 8, e.bytes);
        id_hash.update(le, sizeof(le));
        id_hash.update(e.sha.data(), e.sha.size());
    }
    const pack::Sha256Digest pack_id =
        (extra_parts == 0 && opts.zero_pack_id_single) ? pack::Sha256Digest{} : id_hash.finalize();

    detail::encode_file_header(part_bufs[0].data(), opts.magic, opts.version,
                               static_cast<uint32_t>(laid.size()),
                               static_cast<uint64_t>(part_bufs[0].size()), 0, extra_parts, pack_id);
    for (std::size_t i = 0; i < laid.size(); ++i) {
        detail::encode_section_entry(part_bufs[0].data() + 64 + i * 128, laid[i].name,
                                     laid[i].offset, laid[i].bytes, laid[i].sha, laid[i].part);
    }
    const std::size_t part_table_off = 64 + laid.size() * 128;
    for (uint32_t j = 0; j < extra_parts; ++j) {
        std::byte* pe = part_bufs[0].data() + part_table_off + j * 40;
        detail::put_le64(pe, static_cast<uint64_t>(part_bufs[j + 1u].size()));
        std::memcpy(pe + 8, pack_id.data(), 32);
    }

    std::vector<std::filesystem::path> out_paths;
    out_paths.reserve(total_parts);
    out_paths.push_back(part1_path);
    detail::write_bytes_file(part1_path, part_bufs[0]);

    if (extra_parts > 0) {
        const std::string stem = os::path_utf8(part1_path.stem());
        if (stem.size() < 4 || stem.compare(stem.size() - 3, 3, "-01") != 0) {
            throw std::invalid_argument("pack_v3_writer: multi-part part1 stem must end with -01");
        }
        const std::string ext = os::path_utf8(part1_path.extension());
        for (uint32_t p = 1; p < total_parts; ++p) {
            std::vector<const LaidOut*> sub;
            if (opts.write_subset_tables) {
                for (const LaidOut& e : laid) {
                    if (e.part == p) sub.push_back(&e);
                }
            }
            detail::encode_file_header(part_bufs[p].data(), opts.magic, opts.version,
                                       static_cast<uint32_t>(sub.size()),
                                       static_cast<uint64_t>(part_bufs[p].size()),
                                       static_cast<uint8_t>(p), extra_parts, pack_id);
            for (std::size_t s = 0; s < sub.size(); ++s) {
                detail::encode_section_entry(part_bufs[p].data() + 64 + s * 128, sub[s]->name,
                                             sub[s]->offset, sub[s]->bytes, sub[s]->sha,
                                             sub[s]->part);
            }
            char suf[8]{};
            std::snprintf(suf, sizeof(suf), "-%02u", p + 1u);
            const std::filesystem::path pp =
                part1_path.parent_path() /
                os::path_from_utf8(stem.substr(0, stem.size() - 3) + suf + ext);
            detail::write_bytes_file(pp, part_bufs[p]);
            out_paths.push_back(pp);
        }
    }
    return out_paths;
}

}  // namespace seppia::test
