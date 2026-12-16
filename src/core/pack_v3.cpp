#include "core/pack_v3.h"

#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::pack {
namespace {

constexpr std::size_t k_file_header_bytes = 64;
constexpr std::size_t k_section_entry_bytes = 128;
constexpr std::size_t k_part_entry_bytes = 40;
constexpr std::size_t k_section_name_bytes = 64;
constexpr std::size_t k_verify_chunk_bytes = std::size_t{4} << 20;

constexpr std::array<uint32_t, 64> k_sha256_k = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u,
};

constexpr uint32_t rotr32(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }

uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) | (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) | static_cast<uint32_t>(p[3]);
}

void write_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v >> 24u);
    p[1] = static_cast<uint8_t>(v >> 16u);
    p[2] = static_cast<uint8_t>(v >> 8u);
    p[3] = static_cast<uint8_t>(v);
}

void write_be64(uint8_t* p, uint64_t v) noexcept {
    write_be32(p, static_cast<uint32_t>(v >> 32u));
    write_be32(p + 4, static_cast<uint32_t>(v));
}

uint32_t read_le32(const std::byte* p) noexcept {
    const auto* b = reinterpret_cast<const uint8_t*>(p);
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8u) |
           (static_cast<uint32_t>(b[2]) << 16u) | (static_cast<uint32_t>(b[3]) << 24u);
}

uint64_t read_le64(const std::byte* p) noexcept {
    return static_cast<uint64_t>(read_le32(p)) | (static_cast<uint64_t>(read_le32(p + 4)) << 32u);
}

void write_le64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

bool all_zero(const std::byte* p, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] != std::byte{0}) return false;
    }
    return true;
}

bool is_all_zero_digest(const Sha256Digest& d) noexcept {
    for (const uint8_t b : d) {
        if (b != 0) return false;
    }
    return true;
}

struct ParsedHeader {
    Magic magic = Magic::seppia_mf;
    uint32_t version = 0;
    uint32_t n_sections = 0;
    uint64_t file_bytes = 0;
    uint8_t part = 0;
    uint8_t extra_parts = 0;
    Sha256Digest pack_id{};
};

struct ParsedPartEntry {
    uint64_t bytes = 0;
    Sha256Digest pack_id{};
};

[[noreturn]] void fail_pack(const std::filesystem::path& p, const std::string& msg) {
    throw std::runtime_error(os::path_utf8(p.filename()) + ": " + msg);
}

ParsedHeader parse_header(const std::byte* base, const std::filesystem::path& path) {
    ParsedHeader h{};
    if (std::memcmp(base, "SEPPIAMF", 8) == 0) {
        h.magic = Magic::seppia_mf;
    } else if (std::memcmp(base, "BASALTMF", 8) == 0) {
        h.magic = Magic::basalt_mf;
    } else {
        fail_pack(path, "invalid pack magic");
    }

    h.version = read_le32(base + 8);
    h.n_sections = read_le32(base + 12);
    h.file_bytes = read_le64(base + 16);
    h.part = static_cast<uint8_t>(base[24]);
    h.extra_parts = static_cast<uint8_t>(base[25]);
    if (!all_zero(base + 26, 6)) {
        fail_pack(path, "non-zero reserved bytes in file header");
    }
    std::memcpy(h.pack_id.data(), base + 32, 32);

    const bool version_ok =
        (h.version == k_version_v3) || (h.version == k_version_v2 && h.extra_parts == 0);
    if (!version_ok) {
        fail_pack(path, "unsupported pack version " + std::to_string(h.version) +
                            " with extra_parts=" + std::to_string(h.extra_parts));
    }
    if (static_cast<uint32_t>(h.extra_parts) + 1u > k_max_parts) {
        fail_pack(path, "part count exceeds maximum (" + std::to_string(k_max_parts) + ")");
    }
    return h;
}

Section parse_section_entry(const std::byte* raw, const std::filesystem::path& path,
                            uint32_t total_parts) {
    const auto* name_bytes = reinterpret_cast<const uint8_t*>(raw);
    std::size_t name_len = 0;
    while (name_len < k_section_name_bytes && name_bytes[name_len] != 0) ++name_len;
    for (std::size_t i = name_len; i < k_section_name_bytes; ++i) {
        if (name_bytes[i] != 0) {
            fail_pack(path, "non-NUL trailing padding in section name");
        }
    }
    if (name_len == 0) fail_pack(path, "empty section name");

    std::string name(reinterpret_cast<const char*>(raw), name_len);
    if (name.front() == '/' || name.back() == '/' || name.find("..") != std::string::npos ||
        name.find('\\') != std::string::npos) {
        fail_pack(path, "invalid section name '" + name + "'");
    }
    for (const char ch : name) {
        const auto uch = static_cast<unsigned char>(ch);
        if (uch < 0x20u || uch == 0x7Fu) {
            fail_pack(path, "non-printable character in section name");
        }
    }

    if (!all_zero(raw + 113, 15)) {
        fail_pack(path, "non-zero reserved bytes in section entry '" + name + "'");
    }

    Section sec{};
    sec.name = std::move(name);
    sec.offset = read_le64(raw + 64);
    sec.bytes = read_le64(raw + 72);
    std::memcpy(sec.sha256.data(), raw + 80, 32);
    sec.part = static_cast<uint8_t>(raw[112]);

    if (sec.part >= total_parts) {
        fail_pack(path, "section '" + sec.name + "' references out-of-range part " +
                            std::to_string(sec.part));
    }
    if (sec.offset < k_header_bytes || (sec.offset % k_section_align_bytes) != 0) {
        fail_pack(path, "section '" + sec.name + "' has unaligned or invalid offset " +
                            std::to_string(sec.offset));
    }
    return sec;
}

ParsedPartEntry parse_part_entry(const std::byte* raw) noexcept {
    ParsedPartEntry pe{};
    pe.bytes = read_le64(raw);
    std::memcpy(pe.pack_id.data(), raw + 8, 32);
    return pe;
}

Sha256Digest compute_canonical_pack_id(const std::vector<Section>& sections) noexcept {
    Sha256 h;
    for (const Section& sec : sections) {
        h.update(sec.name.data(), sec.name.size());
        const uint8_t nul = 0;
        h.update(&nul, 1);
        h.update(&sec.part, 1);
        uint8_t le[16];
        write_le64(le, sec.offset);
        write_le64(le + 8, sec.bytes);
        h.update(le, sizeof(le));
        h.update(sec.sha256.data(), sec.sha256.size());
    }
    return h.finalize();
}

std::filesystem::path sibling_part_path(const std::filesystem::path& part1_path,
                                        uint32_t part_1based) {
    const std::string stem = os::path_utf8(part1_path.stem());
    if (stem.size() < 4 || stem.compare(stem.size() - 3, 3, "-01") != 0) {
        fail_pack(part1_path, "multi-part pack part 1 stem must end with '-01'");
    }
    char suffix[8]{};
    std::snprintf(suffix, sizeof(suffix), "-%02u", part_1based);
    const std::string ext = os::path_utf8(part1_path.extension());
    return part1_path.parent_path() /
           os::path_from_utf8(stem.substr(0, stem.size() - 3) + suffix + ext);
}

struct AlignedBufferGuard {
    void* ptr = nullptr;
    AlignedBufferGuard(std::size_t bytes, std::size_t align)
        : ptr(os::alloc_aligned(bytes, align)) {}
    ~AlignedBufferGuard() noexcept { os::free_aligned(ptr); }
    AlignedBufferGuard(const AlignedBufferGuard&) = delete;
    AlignedBufferGuard& operator=(const AlignedBufferGuard&) = delete;
};

struct FileHandleGuard {
    os::FileHandle handle = os::k_invalid_file;
    explicit FileHandleGuard(os::FileHandle h) noexcept : handle(h) {}
    ~FileHandleGuard() noexcept {
        if (handle != os::k_invalid_file) os::close_file(handle);
    }
    FileHandleGuard(const FileHandleGuard&) = delete;
    FileHandleGuard& operator=(const FileHandleGuard&) = delete;
};

}  // namespace

Sha256::Sha256() noexcept
    : state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}

void Sha256::compress_block(const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = read_be32(block + static_cast<std::size_t>(i) * 4);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + k_sha256_k[static_cast<std::size_t>(i)] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const void* data, std::size_t bytes) noexcept {
    if (data == nullptr || bytes == 0) return;
    const auto* src = static_cast<const uint8_t*>(data);
    total_bytes_ += static_cast<uint64_t>(bytes);

    if (buf_len_ > 0) {
        const std::size_t take = std::min(bytes, 64 - buf_len_);
        std::memcpy(buf_.data() + buf_len_, src, take);
        buf_len_ += take;
        src += take;
        bytes -= take;
        if (buf_len_ == 64) {
            compress_block(buf_.data());
            buf_len_ = 0;
        }
    }
    while (bytes >= 64) {
        compress_block(src);
        src += 64;
        bytes -= 64;
    }
    if (bytes > 0) {
        std::memcpy(buf_.data(), src, bytes);
        buf_len_ = bytes;
    }
}

Sha256Digest Sha256::finalize() const noexcept {
    Sha256 copy = *this;
    const uint64_t bit_len = copy.total_bytes_ * 8ULL;

    const uint8_t pad_one = 0x80u;
    copy.update(&pad_one, 1);

    const std::size_t zero_bytes = (copy.buf_len_ <= 56) ? (56 - copy.buf_len_) : (120 - copy.buf_len_);
    std::array<uint8_t, 64> zeros{};
    std::size_t rem = zero_bytes;
    while (rem > 0) {
        const std::size_t chunk = std::min(rem, zeros.size());
        copy.update(zeros.data(), chunk);
        rem -= chunk;
    }

    uint8_t len_be[8];
    write_be64(len_be, bit_len);
    copy.update(len_be, sizeof(len_be));

    Sha256Digest out{};
    for (std::size_t i = 0; i < 8; ++i) {
        write_be32(out.data() + i * 4, copy.state_[i]);
    }
    return out;
}

Sha256Digest Sha256::hash(const void* data, std::size_t bytes) noexcept {
    Sha256 h;
    h.update(data, bytes);
    return h.finalize();
}

bool is_pack_file(const std::filesystem::path& path) noexcept {
    try {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || sz < 8) return false;
        FileHandleGuard fh(os::open_readonly(path));
        std::array<std::byte, 8> magic{};
        os::pread_all(fh.handle, 0, magic.size(), magic.data());
        return std::memcmp(magic.data(), "SEPPIAMF", 8) == 0 ||
               std::memcmp(magic.data(), "BASALTMF", 8) == 0;
    } catch (...) {
        return false;
    }
}

PackFile::PackFile(const std::filesystem::path& part1_path) {
    auto p1 = std::make_unique<os::MappedFile>(part1_path);
    if (p1->size() < k_header_bytes) {
        fail_pack(part1_path, "truncated (shorter than 64 KiB header)");
    }

    const ParsedHeader h = parse_header(p1->data(), part1_path);
    if (h.part != 0) {
        fail_pack(part1_path, "not part 1 (got part " +
                                  std::to_string(static_cast<unsigned>(h.part) + 1u) +
                                  "); pass part 1 instead");
    }
    if (p1->size() < h.file_bytes) {
        fail_pack(part1_path, "truncated (expected " + std::to_string(h.file_bytes) +
                                  " bytes, got " + std::to_string(p1->size()) + ")");
    }
    if (p1->size() > h.file_bytes) {
        fail_pack(part1_path, "trailing bytes / size mismatch (expected " +
                                  std::to_string(h.file_bytes) + " bytes, got " +
                                  std::to_string(p1->size()) + ")");
    }
    if (h.n_sections == 0 || h.n_sections > k_max_sections) {
        fail_pack(part1_path, "invalid section count " + std::to_string(h.n_sections));
    }

    const uint64_t sections_bytes = static_cast<uint64_t>(h.n_sections) * k_section_entry_bytes;
    const uint64_t parts_table_bytes = static_cast<uint64_t>(h.extra_parts) * k_part_entry_bytes;
    if (k_file_header_bytes + sections_bytes + parts_table_bytes > k_header_bytes) {
        fail_pack(part1_path, "section and part tables exceed 64 KiB header");
    }

    const uint32_t total_parts = static_cast<uint32_t>(h.extra_parts) + 1u;
    if (total_parts > 32u) {
        const os::HeadroomCheck chk = os::check_fd_vma_headroom(total_parts, os::fd_limit_info());
        if (chk.status == os::HeadroomStatus::insufficient) {
            throw std::runtime_error(chk.message);
        }
        if (chk.status == os::HeadroomStatus::low_warning) {
            log::warn(chk.message);
            perf::state().note_engine("loader_fd_headroom_low", chk.message.c_str());
        }
    }

    sections_.reserve(h.n_sections);
    section_index_.reserve(h.n_sections);
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        const std::byte* raw = p1->data() + k_file_header_bytes +
                               static_cast<std::size_t>(i) * k_section_entry_bytes;
        Section sec = parse_section_entry(raw, part1_path, total_parts);
        if (!section_index_.emplace(sec.name, sections_.size()).second) {
            fail_pack(part1_path, "duplicate section name '" + sec.name + "'");
        }
        sections_.push_back(std::move(sec));
    }

    const Sha256Digest canonical_id = compute_canonical_pack_id(sections_);
    if (h.extra_parts == 0) {
        if (!is_all_zero_digest(h.pack_id) && h.pack_id != canonical_id) {
            fail_pack(part1_path, "invalid single-file pack_id");
        }
    } else {
        if (is_all_zero_digest(h.pack_id) || h.pack_id != canonical_id) {
            fail_pack(part1_path, "multi-part pack_id mismatch");
        }
    }

    std::vector<uint64_t> part_bytes(total_parts, 0);
    part_bytes[0] = h.file_bytes;

    std::vector<ParsedPartEntry> part_entries;
    part_entries.reserve(h.extra_parts);
    const std::size_t part_table_off =
        k_file_header_bytes + static_cast<std::size_t>(h.n_sections) * k_section_entry_bytes;
    for (uint32_t j = 0; j < h.extra_parts; ++j) {
        const ParsedPartEntry pe = parse_part_entry(p1->data() + part_table_off + j * k_part_entry_bytes);
        if (pe.pack_id != h.pack_id) {
            fail_pack(part1_path, "part entry " + std::to_string(j + 2u) + " pack_id mismatch");
        }
        part_bytes[j + 1u] = pe.bytes;
        part_entries.push_back(pe);
    }

    parts_.reserve(total_parts);
    parts_.push_back(std::move(p1));

    for (uint32_t i = 1; i < total_parts; ++i) {
        const std::filesystem::path part_path = sibling_part_path(part1_path, i + 1u);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(part_path, ec)) {
            fail_pack(part_path, "missing part " + std::to_string(i + 1u) + " of " +
                                     std::to_string(total_parts));
        }

        auto pi = std::make_unique<os::MappedFile>(part_path);
        if (pi->size() < k_header_bytes) {
            fail_pack(part_path, "truncated (shorter than 64 KiB header)");
        }

        const ParsedHeader x = parse_header(pi->data(), part_path);
        const ParsedPartEntry& pe = part_entries[i - 1u];
        if (x.magic != h.magic || x.version != k_version_v3 || x.part != i ||
            x.extra_parts != h.extra_parts || x.pack_id != h.pack_id) {
            fail_pack(part_path, "not this pack");
        }
        if (x.file_bytes != pe.bytes) {
            fail_pack(part_path, "not this pack (part byte size mismatch)");
        }
        if (pi->size() < pe.bytes) {
            fail_pack(part_path, "truncated (expected " + std::to_string(pe.bytes) +
                                     " bytes, got " + std::to_string(pi->size()) + ")");
        }
        if (pi->size() > pe.bytes) {
            fail_pack(part_path, "trailing bytes / size mismatch (expected " +
                                     std::to_string(pe.bytes) + " bytes, got " +
                                     std::to_string(pi->size()) + ")");
        }
        if (x.n_sections > 0) {
            if (x.n_sections > k_max_sections ||
                k_file_header_bytes + static_cast<uint64_t>(x.n_sections) * k_section_entry_bytes >
                    k_header_bytes) {
                fail_pack(part_path, "invalid subset section count " + std::to_string(x.n_sections));
            }
            std::unordered_set<std::string> seen;
            seen.reserve(x.n_sections);
            for (uint32_t s = 0; s < x.n_sections; ++s) {
                const std::byte* raw = pi->data() + k_file_header_bytes +
                                       static_cast<std::size_t>(s) * k_section_entry_bytes;
                const Section sub = parse_section_entry(raw, part_path, total_parts);
                if (!seen.insert(sub.name).second) {
                    fail_pack(part_path, "duplicate subset section '" + sub.name + "'");
                }
                if (sub.part != i) {
                    fail_pack(part_path, "subset section '" + sub.name + "' belongs to part " +
                                             std::to_string(sub.part));
                }
                const auto it = section_index_.find(sub.name);
                if (it == section_index_.end()) {
                    fail_pack(part_path, "subset section '" + sub.name + "' missing from part 1");
                }
                const Section& ref = sections_[it->second];
                if (ref.part != sub.part || ref.offset != sub.offset || ref.bytes != sub.bytes ||
                    ref.sha256 != sub.sha256) {
                    fail_pack(part_path, "subset section '" + sub.name + "' disagrees with part 1");
                }
            }
        }
        parts_.push_back(std::move(pi));
    }

    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> ranges_by_part(total_parts);
    for (Section& sec : sections_) {
        const uint64_t limit = part_bytes[sec.part];
        if (sec.offset > limit || sec.bytes > limit - sec.offset) {
            fail_pack(part1_path, "section '" + sec.name + "' exceeds part " +
                                      std::to_string(static_cast<unsigned>(sec.part) + 1u) +
                                      " size");
        }
        if (sec.bytes > 0) {
            ranges_by_part[sec.part].emplace_back(sec.offset, sec.offset + sec.bytes);
        }
        sec.mapped = parts_[sec.part].get();
        sec.data = sec.mapped->data() + sec.offset;
    }

    for (uint32_t p = 0; p < total_parts; ++p) {
        auto& ranges = ranges_by_part[p];
        std::sort(ranges.begin(), ranges.end());
        for (std::size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first < ranges[i - 1].second) {
                fail_pack(part1_path, "overlapping sections in part " + std::to_string(p + 1u));
            }
        }
    }

    magic_ = h.magic;
    version_ = h.version;
    pack_id_ = h.pack_id;
}

const os::MappedFile& PackFile::part_file(uint8_t part_0based) const {
    if (part_0based >= parts_.size()) {
        throw std::out_of_range("PackFile::part_file: part index out of range");
    }
    return *parts_[part_0based];
}

const Section* PackFile::find_section(std::string_view name) const noexcept {
    const auto it = section_index_.find(name);
    return it == section_index_.end() ? nullptr : &sections_[it->second];
}

const Section& PackFile::require_section(std::string_view name) const {
    const Section* sec = find_section(name);
    if (!sec) {
        throw std::runtime_error("pack: missing section '" + std::string(name) + "'");
    }
    return *sec;
}

bool PackFile::verify_section(std::string_view name) const {
    const Section& sec = require_section(name);
    if (sec.bytes == 0) {
        return Sha256::hash(nullptr, 0) == sec.sha256;
    }

    const std::size_t direct_align = sec.mapped->direct_align_bytes();
    const bool use_direct = direct_align > 0 && direct_align <= k_verify_chunk_bytes &&
                            (k_verify_chunk_bytes % direct_align) == 0 &&
                            (sec.offset % direct_align) == 0;

    AlignedBufferGuard buf(k_verify_chunk_bytes, std::max<std::size_t>(4096, direct_align));
    Sha256 hasher;

    if (use_direct) {
        uint64_t done = 0;
        while (done < sec.bytes) {
            const std::size_t chunk =
                static_cast<std::size_t>(std::min<uint64_t>(k_verify_chunk_bytes, sec.bytes - done));
            const std::size_t aligned_req = math::align_up(chunk, direct_align);
            sec.mapped->read_direct(static_cast<std::size_t>(sec.offset + done), buf.ptr, aligned_req);
            hasher.update(buf.ptr, chunk);
            done += chunk;
        }
    } else {
        FileHandleGuard fh(os::open_readonly(sec.mapped->path()));
        uint64_t done = 0;
        while (done < sec.bytes) {
            const std::size_t chunk =
                static_cast<std::size_t>(std::min<uint64_t>(k_verify_chunk_bytes, sec.bytes - done));
            os::pread_all(fh.handle, sec.offset + done, chunk, static_cast<std::byte*>(buf.ptr));
            hasher.update(buf.ptr, chunk);
            done += chunk;
        }
    }

    return hasher.finalize() == sec.sha256;
}

bool PackFile::verify_all() const {
    for (const Section& sec : sections_) {
        if (!verify_section(sec.name)) return false;
    }
    return true;
}

}  // namespace seppia::pack
