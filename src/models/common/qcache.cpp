#include "core/os.h"
#include "models/common/qcache.h"

#include "core/checkpoint.h"
#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

namespace seppia::qcache {
namespace {

std::mutex g_cfg_mu;
std::optional<Config> g_cfg;

constexpr uint64_t entry_id(uint32_t role, int32_t layer) noexcept {
    return (static_cast<uint64_t>(role) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(layer));
}

bool is_row_quant_format(weights::DenseFormat fmt) noexcept {
    return fmt == weights::DenseFormat::int8 || fmt == weights::DenseFormat::fp8;
}

uint64_t hash_file_meta(uint64_t h, const std::filesystem::path& p) {
    std::error_code ec;
    const uint64_t sz = std::filesystem::file_size(p, ec);
    const auto mtime = std::filesystem::last_write_time(p, ec);
    const auto ticks = static_cast<uint64_t>(mtime.time_since_epoch().count());
    h = math::hash_combine(h, math::fnv1a64(os::path_utf8(p.filename())));
    h = math::hash_combine(h, sz);
    h = math::hash_combine(h, ticks);
    return h;
}

bool write_zeros(std::ofstream& out, std::size_t count) {
    if (count == 0) return true;
    static constexpr std::array<char, 64> k_zero{};
    while (count > 0) {
        const std::size_t chunk = std::min(count, k_zero.size());
        out.write(k_zero.data(), static_cast<std::streamsize>(chunk));
        if (!out.good()) return false;
        count -= chunk;
    }
    return true;
}

bool range_within(uint64_t offset, uint64_t len, uint64_t min_offset, uint64_t limit) noexcept {
    return offset >= min_offset && offset <= limit && len <= limit - offset;
}

}

Archive::Archive(os::MappedFile file, uint64_t cache_key, std::vector<EntryView> entries,
                 std::unordered_map<uint64_t, std::size_t> index) noexcept
    : file_(std::move(file)),
      cache_key_(cache_key),
      entries_(std::move(entries)),
      index_(std::move(index)) {}

const EntryView* Archive::find(uint32_t role, int32_t layer) const noexcept {
    const auto it = index_.find(entry_id(role, layer));
    return it == index_.end() ? nullptr : &entries_[it->second];
}

std::filesystem::path default_dir() {
    if (const std::string custom = env::str("SEPPIA_QCACHE_DIR"); !custom.empty()) {
        return os::path_from_utf8(custom);
    }
    if (const std::filesystem::path home = os::home_dir(); !home.empty()) {
        return home / ".cache" / "seppia" / "qcache";
    }
    return {};
}

Config config() {
    std::lock_guard lock(g_cfg_mu);
    if (g_cfg.has_value()) return *g_cfg;
    Config cfg{};
    cfg.enabled = !env::flag("SEPPIA_NO_QCACHE").value_or(false);
    cfg.dir = default_dir();
    return cfg;
}

void configure(Config cfg) {
    std::lock_guard lock(g_cfg_mu);
    g_cfg = std::move(cfg);
}

uint64_t fingerprint(const std::filesystem::path& model_path,
                     std::span<const std::filesystem::path> extra_weights) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path normalized = model_path;
    if (fs::exists(model_path, ec)) {
        normalized = checkpoint::resolve_model_path(model_path);
    }
    const fs::path canonical = fs::weakly_canonical(normalized, ec);
    const fs::path& base = ec ? normalized : canonical;
    uint64_t h = math::fnv1a64(os::path_utf8(base.filename()));

    const checkpoint::FingerprintSources src = checkpoint::collect_fingerprint_sources(normalized);
    h = math::hash_combine(h, static_cast<uint64_t>(src.files.size()));
    for (const fs::path& f : src.files) {
        h = hash_file_meta(h, f);
    }
    for (const auto& pid : src.pack_ids) {
        h = math::fnv1a64(pid.data(), pid.size(), h);
    }
    for (const fs::path& extra : extra_weights) {
        if (extra.empty()) continue;
        const checkpoint::FingerprintSources esrc = checkpoint::collect_fingerprint_sources(extra);
        h = math::hash_combine(h, static_cast<uint64_t>(esrc.files.size()));
        for (const fs::path& ef : esrc.files) {
            h = hash_file_meta(h, ef);
        }
        for (const auto& pid : esrc.pack_ids) {
            h = math::fnv1a64(pid.data(), pid.size(), h);
        }
    }
    return h;
}

uint64_t key(uint64_t model_fingerprint, weights::DenseFormat format) noexcept {
    return key(model_fingerprint, static_cast<uint64_t>(format));
}

uint64_t key(uint64_t model_fingerprint, uint64_t policy_hash) noexcept {
    uint64_t h = math::hash_combine(model_fingerprint, policy_hash);
    h = math::hash_combine(h, static_cast<uint64_t>(k_version));
    return math::hash_combine(h, sizeof(Header));
}

std::filesystem::path path(const std::filesystem::path& dir, uint64_t cache_key) {
    return dir / (os::hex_u64(cache_key) + ".qcache");
}

std::optional<Archive> load(const std::filesystem::path& file_path, uint64_t expected_key) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file_path, ec)) return std::nullopt;

    os::MappedFile mapped;
    try {
        mapped = os::MappedFile(file_path);
    } catch (const std::exception&) {
        return std::nullopt;
    }

    const std::size_t file_bytes = mapped.size();
    if (file_bytes < sizeof(Header)) return std::nullopt;

    Header hdr{};
    std::memcpy(&hdr, mapped.data(), sizeof(Header));
    if (hdr.magic != k_magic || hdr.version != k_version || hdr.header_bytes != sizeof(Header) ||
        hdr.entry_bytes != sizeof(EntryRecord) || hdr.cache_key != expected_key ||
        hdr.total_file_bytes != file_bytes || hdr.entry_count > k_max_entries) {
        return std::nullopt;
    }

    const uint64_t table_bytes = static_cast<uint64_t>(hdr.entry_count) * sizeof(EntryRecord);
    const uint64_t table_end = sizeof(Header) + table_bytes;
    const uint64_t data_start = math::align_up(table_end, k_blob_align_bytes);
    if (table_end > file_bytes || data_start > file_bytes) return std::nullopt;

    std::vector<EntryView> entries;
    entries.reserve(hdr.entry_count);
    std::unordered_map<uint64_t, std::size_t> index;
    index.reserve(hdr.entry_count);

    for (uint32_t i = 0; i < hdr.entry_count; ++i) {
        EntryRecord rec{};
        std::memcpy(&rec, mapped.data() + sizeof(Header) + static_cast<std::size_t>(i) * sizeof(EntryRecord),
                    sizeof(EntryRecord));

        const auto fmt = static_cast<weights::DenseFormat>(rec.format);
        if (!is_row_quant_format(fmt) || rec.rows <= 0 || rec.cols <= 0) return std::nullopt;

        const uint64_t expect_data = static_cast<uint64_t>(rec.rows) * static_cast<uint64_t>(rec.cols);
        const uint64_t expect_scales = static_cast<uint64_t>(rec.rows) * sizeof(float);
        if (rec.data_bytes != expect_data || rec.scales_bytes != expect_scales) return std::nullopt;
        if (!range_within(rec.data_offset_bytes, rec.data_bytes, data_start, file_bytes)) {
            return std::nullopt;
        }
        if (!range_within(rec.scales_offset_bytes, rec.scales_bytes, data_start, file_bytes)) {
            return std::nullopt;
        }

        const uint64_t id = entry_id(rec.role, rec.layer);
        if (index.contains(id)) return std::nullopt;

        EntryView view{};
        view.role = rec.role;
        view.layer = rec.layer;
        view.format = fmt;
        view.rows = rec.rows;
        view.cols = rec.cols;
        view.data = mapped.data() + rec.data_offset_bytes;
        view.data_offset_bytes = rec.data_offset_bytes;
        view.data_bytes = static_cast<std::size_t>(rec.data_bytes);
        view.scales = mapped.data() + rec.scales_offset_bytes;
        view.scales_offset_bytes = rec.scales_offset_bytes;
        view.scales_bytes = static_cast<std::size_t>(rec.scales_bytes);

        index.emplace(id, entries.size());
        entries.push_back(view);
    }

    return Archive(std::move(mapped), hdr.cache_key, std::move(entries), std::move(index));
}

bool save(const std::filesystem::path& file_path, uint64_t cache_key,
          std::span<const TensorBlob> blobs) {
    if (file_path.empty() || blobs.size() > k_max_entries) return false;

    const std::filesystem::path parent = file_path.parent_path();
    std::error_code ec;
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            log::warn("qcache: unable to create directory " + os::path_utf8(parent) + ": " + ec.message());
            return false;
        }
    }

    std::vector<EntryRecord> records;
    records.reserve(blobs.size());
    std::unordered_map<uint64_t, std::size_t> seen;
    seen.reserve(blobs.size());
    uint64_t cursor = math::align_up(
        static_cast<uint64_t>(sizeof(Header)) + static_cast<uint64_t>(blobs.size()) * sizeof(EntryRecord),
        static_cast<uint64_t>(k_blob_align_bytes));

    for (const TensorBlob& b : blobs) {
        if (!is_row_quant_format(b.format) || b.rows <= 0 || b.cols <= 0) return false;
        if (!seen.emplace(entry_id(b.role, b.layer), records.size()).second) return false;
        const uint64_t expect_data = static_cast<uint64_t>(b.rows) * static_cast<uint64_t>(b.cols);
        const uint64_t expect_scales = static_cast<uint64_t>(b.rows) * sizeof(float);
        if (b.data.size() != expect_data || b.scales.size() != expect_scales) return false;

        EntryRecord rec{};
        rec.role = b.role;
        rec.layer = b.layer;
        rec.format = static_cast<uint32_t>(b.format);
        rec.rows = b.rows;
        rec.cols = b.cols;
        rec.data_offset_bytes = cursor;
        rec.data_bytes = expect_data;
        cursor = math::align_up(cursor + expect_data, static_cast<uint64_t>(k_blob_align_bytes));
        rec.scales_offset_bytes = cursor;
        rec.scales_bytes = expect_scales;
        cursor = math::align_up(cursor + expect_scales, static_cast<uint64_t>(k_blob_align_bytes));
        records.push_back(rec);
    }

    Header hdr{};
    hdr.magic = k_magic;
    hdr.version = k_version;
    hdr.header_bytes = sizeof(Header);
    hdr.entry_bytes = sizeof(EntryRecord);
    hdr.cache_key = cache_key;
    hdr.total_file_bytes = cursor;
    hdr.entry_count = static_cast<uint32_t>(records.size());

    const std::filesystem::path tmp_path = os::unique_temp_path(file_path);

    auto fail_write = [&](std::string_view detail) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        log::warn("qcache: " + std::string(detail) + " " + os::path_utf8(file_path));
        return false;
    };

    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        log::warn("qcache: unable to write " + os::path_utf8(file_path));
        return false;
    }

    out.write(reinterpret_cast<const char*>(&hdr), sizeof(Header));
    if (!records.empty()) {
        out.write(reinterpret_cast<const char*>(records.data()),
                  static_cast<std::streamsize>(records.size() * sizeof(EntryRecord)));
    }
    uint64_t written = sizeof(Header) + static_cast<uint64_t>(records.size()) * sizeof(EntryRecord);

    for (std::size_t i = 0; i < blobs.size(); ++i) {
        if (!write_zeros(out, static_cast<std::size_t>(records[i].data_offset_bytes - written))) {
            return fail_write("write failed for");
        }
        out.write(reinterpret_cast<const char*>(blobs[i].data.data()),
                  static_cast<std::streamsize>(blobs[i].data.size()));
        written = records[i].data_offset_bytes + blobs[i].data.size();

        if (!write_zeros(out, static_cast<std::size_t>(records[i].scales_offset_bytes - written))) {
            return fail_write("write failed for");
        }
        out.write(reinterpret_cast<const char*>(blobs[i].scales.data()),
                  static_cast<std::streamsize>(blobs[i].scales.size()));
        written = records[i].scales_offset_bytes + blobs[i].scales.size();
    }

    if (!write_zeros(out, static_cast<std::size_t>(hdr.total_file_bytes - written)) || !out.good()) {
        return fail_write("write failed for");
    }

    out.flush();
    out.close();
    if (!out.good()) return fail_write("flush failed for");

    try {
        os::atomic_replace(tmp_path, file_path, true);
    } catch (const std::exception& ex) {
        return fail_write(std::string("rename failed (") + ex.what() + ") for");
    }
    return true;
}

}
