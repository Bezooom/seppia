#include "tier/disk.h"

#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "tier/prefix.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::tier::disk {
namespace {

constexpr std::array<char, 4> k_magic = {'S', 'P', 'K', 'V'};
constexpr uint32_t k_version = 4;
constexpr std::size_t k_header_bytes = 112;
static_assert(k_header_bytes == 112);
constexpr std::size_t k_image_digest_bytes = 40;
constexpr char k_warm_prefix_suffix[] = ".warm.kv";
constexpr uint64_t k_max_tokens = uint64_t{1} << 22;
constexpr uint64_t k_max_drafter_context_tokens = uint64_t{1} << 20;
constexpr uint64_t k_max_runtime_metadata = uint64_t{1} << 20;
constexpr uint64_t k_max_image_digests = uint64_t{1} << 16;
constexpr std::size_t k_direct_io_min_bytes = std::size_t{64} << 10;
constexpr std::size_t k_direct_io_chunk_bytes = std::size_t{4} << 20;

struct FileHeader {
    Fingerprint fingerprint{};
    uint64_t token_count = 0;
    uint64_t drafter_context_count = 0;
    uint64_t runtime_metadata_count = 0;
    uint64_t image_digest_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t last_used_tick = 0;
    uint64_t tenant_ns = 0;
};

template <class T>
void write_le(std::byte* dst, T v) noexcept {
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        dst[i] = static_cast<std::byte>((v >> (i * 8)) & 0xFFu);
    }
}

template <class T>
T read_le(const std::byte* src) noexcept {
    T v = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        v |= static_cast<T>(std::to_integer<uint8_t>(src[i])) << (i * 8);
    }
    return v;
}

std::array<std::byte, k_header_bytes> encode_header(const FileHeader& h) noexcept {
    std::array<std::byte, k_header_bytes> buf{};
    std::memcpy(buf.data(), k_magic.data(), 4);
    write_le<uint32_t>(buf.data() + 4, k_version);
    write_le<uint64_t>(buf.data() + 8, h.fingerprint.model_hash);
    write_le<uint64_t>(buf.data() + 16, h.fingerprint.policy_hash);
    write_le<uint64_t>(buf.data() + 24, h.fingerprint.edit_hash);
    write_le<uint64_t>(buf.data() + 32, h.fingerprint.drafter_hash);
    write_le<uint32_t>(buf.data() + 40, static_cast<uint32_t>(h.fingerprint.kv_format));
    write_le<uint32_t>(buf.data() + 44, h.fingerprint.layout_version);
    write_le<uint32_t>(buf.data() + 48, h.fingerprint.kv_page_tokens);
    write_le<uint32_t>(buf.data() + 52, static_cast<uint32_t>(h.fingerprint.recurrent_state_dtype));
    write_le<uint64_t>(buf.data() + 56, h.token_count);
    write_le<uint64_t>(buf.data() + 64, h.drafter_context_count);
    write_le<uint64_t>(buf.data() + 72, h.runtime_metadata_count);
    write_le<uint64_t>(buf.data() + 80, h.image_digest_count);
    write_le<uint64_t>(buf.data() + 88, h.payload_bytes);
    write_le<uint64_t>(buf.data() + 96, h.last_used_tick);
    write_le<uint64_t>(buf.data() + 104, h.tenant_ns);
    return buf;
}

std::optional<FileHeader> decode_header(std::span<const std::byte, k_header_bytes> buf) noexcept {
    if (std::memcmp(buf.data(), k_magic.data(), 4) != 0) return std::nullopt;
    if (read_le<uint32_t>(buf.data() + 4) != k_version) return std::nullopt;

    FileHeader h{};
    h.fingerprint.model_hash = read_le<uint64_t>(buf.data() + 8);
    h.fingerprint.policy_hash = read_le<uint64_t>(buf.data() + 16);
    h.fingerprint.edit_hash = read_le<uint64_t>(buf.data() + 24);
    h.fingerprint.drafter_hash = read_le<uint64_t>(buf.data() + 32);
    h.fingerprint.kv_format = static_cast<kv::Format>(read_le<uint32_t>(buf.data() + 40));
    h.fingerprint.layout_version = read_le<uint32_t>(buf.data() + 44);
    h.fingerprint.kv_page_tokens = read_le<uint32_t>(buf.data() + 48);
    h.fingerprint.recurrent_state_dtype =
        static_cast<RecurrentStateDtype>(read_le<uint32_t>(buf.data() + 52));
    h.token_count = read_le<uint64_t>(buf.data() + 56);
    h.drafter_context_count = read_le<uint64_t>(buf.data() + 64);
    h.runtime_metadata_count = read_le<uint64_t>(buf.data() + 72);
    h.image_digest_count = read_le<uint64_t>(buf.data() + 80);
    h.payload_bytes = read_le<uint64_t>(buf.data() + 88);
    h.last_used_tick = read_le<uint64_t>(buf.data() + 96);
    h.tenant_ns = read_le<uint64_t>(buf.data() + 104);
    return h;
}

uint64_t hash_entry_key(std::span<const int32_t> tokens, uint64_t tenant_ns,
                        std::span<const ImageDigest> images) noexcept {
    uint64_t h = math::fnv1a64(tokens.data(), tokens.size() * sizeof(int32_t));
    h = math::hash_combine(h, static_cast<uint64_t>(tokens.size()));
    if (tenant_ns != 0) h = math::hash_combine(h, tenant_ns);
    for (const ImageDigest& img : images) {
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(img.start_token)));
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(img.token_count)));
        for (uint64_t w : img.sha256) h = math::hash_combine(h, w);
    }
    return h;
}

std::array<std::byte, k_image_digest_bytes> encode_image_digest(const ImageDigest& img) noexcept {
    std::array<std::byte, k_image_digest_bytes> buf{};
    write_le<uint32_t>(buf.data() + 0, static_cast<uint32_t>(img.start_token));
    write_le<uint32_t>(buf.data() + 4, static_cast<uint32_t>(img.token_count));
    for (std::size_t i = 0; i < 4; ++i) {
        write_le<uint64_t>(buf.data() + 8 + i * 8, img.sha256[i]);
    }
    return buf;
}

ImageDigest decode_image_digest(std::span<const std::byte, k_image_digest_bytes> buf) noexcept {
    ImageDigest img{};
    img.start_token = static_cast<int32_t>(read_le<uint32_t>(buf.data() + 0));
    img.token_count = static_cast<int32_t>(read_le<uint32_t>(buf.data() + 4));
    for (std::size_t i = 0; i < 4; ++i) {
        img.sha256[i] = read_le<uint64_t>(buf.data() + 8 + i * 8);
    }
    return img;
}

struct HostBufGuard {
    std::byte* ptr = nullptr;
    std::size_t bytes = 0;
    ~HostBufGuard() noexcept {
        if (ptr != nullptr) os::free_host(ptr, bytes);
    }
};

struct FileHandleGuard {
    os::FileHandle handle = os::k_invalid_file;
    ~FileHandleGuard() noexcept {
        if (handle != os::k_invalid_file) os::close_file(handle);
    }
};

std::vector<std::byte> serialize_meta_prefix(const FileHeader& hdr, const Entry& entry) {
    const std::size_t tok_b = entry.tokens.size() * sizeof(int32_t);
    const std::size_t draft_b = entry.drafter_context.size() * sizeof(int32_t);
    const std::size_t rt_b = entry.runtime_metadata.size() * sizeof(int32_t);
    const std::size_t img_b = entry.image_digests.size() * k_image_digest_bytes;
    std::vector<std::byte> out(k_header_bytes + tok_b + draft_b + rt_b + img_b);

    std::size_t off = 0;
    const auto raw_hdr = encode_header(hdr);
    std::memcpy(out.data() + off, raw_hdr.data(), raw_hdr.size());
    off += raw_hdr.size();
    if (tok_b > 0) {
        std::memcpy(out.data() + off, entry.tokens.data(), tok_b);
        off += tok_b;
    }
    if (draft_b > 0) {
        std::memcpy(out.data() + off, entry.drafter_context.data(), draft_b);
        off += draft_b;
    }
    if (rt_b > 0) {
        std::memcpy(out.data() + off, entry.runtime_metadata.data(), rt_b);
        off += rt_b;
    }
    for (const ImageDigest& img : entry.image_digests) {
        const auto raw_img = encode_image_digest(img);
        std::memcpy(out.data() + off, raw_img.data(), raw_img.size());
        off += raw_img.size();
    }
    return out;
}

bool write_direct_file(const std::filesystem::path& tmp_path,
                       std::span<const std::byte> meta_prefix,
                       std::span<const std::byte> blob) {
    const std::size_t total_bytes = meta_prefix.size() + blob.size();
    if (total_bytes == 0) return false;
    const std::size_t align = os::DirectWriter::k_align_bytes;
    const std::size_t prealloc = math::align_up(total_bytes, align);
    const std::size_t buf_bytes = std::min(prealloc, k_direct_io_chunk_bytes);

    os::DirectWriter writer(tmp_path, prealloc);
    HostBufGuard buf{static_cast<std::byte*>(os::alloc_host(buf_bytes)), buf_bytes};
    if (buf.ptr == nullptr) return false;

    std::size_t pos = 0;
    while (pos < total_bytes) {
        const std::size_t take = std::min(buf_bytes, total_bytes - pos);
        std::size_t filled = 0;
        if (pos < meta_prefix.size()) {
            const std::size_t m_take = std::min(take, meta_prefix.size() - pos);
            std::memcpy(buf.ptr, meta_prefix.data() + pos, m_take);
            filled += m_take;
        }
        if (filled < take) {
            const std::size_t b_off = (pos + filled) - meta_prefix.size();
            const std::size_t b_take = take - filled;
            std::memcpy(buf.ptr + filled, blob.data() + b_off, b_take);
        }
        const std::size_t aligned_take = math::align_up(take, align);
        if (aligned_take > take) {
            std::memset(buf.ptr + take, 0, aligned_take - take);
        }
        writer.write_at(pos, buf.ptr, aligned_take);
        writer.flush_range(pos, aligned_take);
        pos += take;
    }
    writer.truncate_and_close(total_bytes);
    return true;
}

bool write_buffered_file(const std::filesystem::path& tmp_path,
                         std::span<const std::byte> meta_prefix,
                         std::span<const std::byte> blob) {
    std::FILE* fp = os::open_file_write(tmp_path);
    if (fp == nullptr) return false;
    bool ok = true;
    if (!meta_prefix.empty()) {
        ok = (std::fwrite(meta_prefix.data(), 1, meta_prefix.size(), fp) == meta_prefix.size());
    }
    if (ok && !blob.empty()) {
        ok = (std::fwrite(blob.data(), 1, blob.size(), fp) == blob.size());
    }
    if (ok) ok = (std::fflush(fp) == 0);
    if (std::fclose(fp) != 0) ok = false;
    return ok;
}

bool write_atomic(const std::filesystem::path& file_path, const FileHeader& hdr,
                  const Entry& entry, std::span<const std::byte> blob) {
    const std::filesystem::path tmp_path = os::unique_temp_path(file_path);

    auto cleanup = [&]() noexcept {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };

    const std::vector<std::byte> meta_prefix = serialize_meta_prefix(hdr, entry);
    const std::size_t total_bytes = meta_prefix.size() + blob.size();

    bool wrote = false;
    if (total_bytes >= k_direct_io_min_bytes) {
        try {
            wrote = write_direct_file(tmp_path, meta_prefix, blob);
        } catch (const std::exception&) {
            cleanup();
            wrote = false;
        }
    }
    if (!wrote && !write_buffered_file(tmp_path, meta_prefix, blob)) {
        cleanup();
        return false;
    }

    try {
        os::atomic_replace(tmp_path, file_path, false);
    } catch (const std::exception&) {
        cleanup();
        return false;
    }
    return true;
}

bool read_payload_direct(const std::filesystem::path& path, uint64_t offset_bytes,
                         std::span<std::byte> out) {
    os::MappedFile mf(path);
    if (offset_bytes > mf.size() || out.size() > mf.size() - offset_bytes) return false;
    const std::size_t align = std::max<std::size_t>(mf.direct_align_bytes(), 4096u);
    const std::size_t aligned_start =
        (static_cast<std::size_t>(offset_bytes) / align) * align;
    const std::size_t end_bytes = static_cast<std::size_t>(offset_bytes) + out.size();
    const std::size_t aligned_end = std::min(mf.size(), math::align_up(end_bytes, align));
    const std::size_t total_aligned = aligned_end - aligned_start;
    const std::size_t buf_bytes =
        math::align_up(std::min(total_aligned, k_direct_io_chunk_bytes), align);

    HostBufGuard buf{static_cast<std::byte*>(os::alloc_host(buf_bytes)), buf_bytes};
    if (buf.ptr == nullptr) return false;

    std::size_t file_pos = aligned_start;
    std::size_t out_pos = 0;
    while (out_pos < out.size()) {
        const std::size_t rem_file = mf.size() - file_pos;
        const std::size_t req = std::min(buf_bytes, rem_file);
        const std::size_t aligned_req =
            (req < align || (req % align) != 0) ? math::align_up(req, align) : req;
        mf.read_direct(file_pos, buf.ptr, std::min(aligned_req, buf_bytes));
        const std::size_t skip =
            file_pos < offset_bytes ? static_cast<std::size_t>(offset_bytes - file_pos) : 0u;
        const std::size_t avail = req > skip ? (req - skip) : 0u;
        const std::size_t copy_n = std::min(avail, out.size() - out_pos);
        if (copy_n == 0) return false;
        std::memcpy(out.data() + out_pos, buf.ptr + skip, copy_n);
        out_pos += copy_n;
        file_pos += req;
    }
    return true;
}

bool read_payload(const std::filesystem::path& path, uint64_t offset_bytes,
                  std::span<std::byte> out) {
    if (out.empty()) return true;
    if (out.size() >= k_direct_io_min_bytes) {
        try {
            if (read_payload_direct(path, offset_bytes, out)) return true;
        } catch (const std::exception&) {
        }
    }
    try {
        FileHandleGuard fh{os::open_readonly(path)};
        os::pread_all(fh.handle, offset_bytes, out.size(), out.data());
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

class DiskStore final : public Store {
  public:
    DiskStore(std::filesystem::path dir, std::size_t budget_bytes, Fingerprint fingerprint)
        : dir_(std::move(dir)), budget_bytes_(budget_bytes), fingerprint_(fingerprint) {
        if (dir_.empty()) {
            throw std::invalid_argument("tier::disk::open: directory path must not be empty");
        }
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            throw std::runtime_error("tier::disk::open: failed to create directory " +
                                     os::path_utf8(dir_) + ": " + ec.message());
        }
        scan_existing();
    }

    Kind kind() const noexcept override { return Kind::disk; }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const override {
        std::lock_guard lock(mu_);
        return find_longest_prefix(slots_, prompt, min_tokens, Location::disk, true, tenant_ns,
                                   images);
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        for (const Slot& s : slots_) {
            if (s.id == id && s.is_restorable) return s.meta;
        }
        return nullptr;
    }

    std::optional<uint64_t> park(Entry, std::span<const ConstDeviceSpan>, Stream,
                                 uint64_t = 0) override {
        throw std::runtime_error("tier::disk::park: CUDA device transfer requires CUDA tier wrapper");
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override {
        throw std::runtime_error("tier::disk::restore: CUDA device transfer requires CUDA tier wrapper");
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        std::lock_guard lock(mu_);
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        if (blob.size() > budget_bytes_) return std::nullopt;
        const std::size_t remaining_bytes = budget_bytes_ - blob.size();

        const std::filesystem::path target =
            entry_path(entry.tokens, entry.tenant_ns, entry.image_digests, entry.warmed_prefix);
        std::size_t pinned_bytes = 0;
        for (const Slot& slot : slots_) {
            const bool is_prot = (protected_id != 0 && slot.id == protected_id);
            const bool is_warm = !entry.warmed_prefix && slot.is_restorable &&
                                 slot.meta->entry.warmed_prefix;
            const bool same_key = slot.meta->entry.tenant_ns == entry.tenant_ns &&
                                  slot.meta->entry.image_digests == entry.image_digests &&
                                  slot.meta->entry.tokens == entry.tokens;
            if (is_prot) {
                if (same_key && (!entry.warmed_prefix || slot.meta->entry.warmed_prefix)) {
                    return slot.id;
                }
                if (slot.file_path == target) return std::nullopt;
                pinned_bytes += slot.meta->payload_bytes;
            } else if (is_warm) {
                if (same_key) return slot.id;
                pinned_bytes += slot.meta->payload_bytes;
            }
        }
        if (pinned_bytes > remaining_bytes) return std::nullopt;

        const auto replaced_bytes =
            prepare_admission_locked(entry, target, remaining_bytes, protected_id);
        if (!replaced_bytes.has_value()) return std::nullopt;

        const uint64_t tick = ++clock_;
        FileHeader hdr{};
        hdr.fingerprint = fingerprint_;
        hdr.token_count = static_cast<uint64_t>(entry.tokens.size());
        hdr.drafter_context_count = static_cast<uint64_t>(entry.drafter_context.size());
        hdr.runtime_metadata_count = static_cast<uint64_t>(entry.runtime_metadata.size());
        hdr.image_digest_count = static_cast<uint64_t>(entry.image_digests.size());
        hdr.payload_bytes = static_cast<uint64_t>(blob.size());
        hdr.last_used_tick = tick;
        hdr.tenant_ns = entry.tenant_ns;

        const uint64_t payload_offset =
            k_header_bytes + entry.tokens.size() * sizeof(int32_t) +
            entry.drafter_context.size() * sizeof(int32_t) +
            entry.runtime_metadata.size() * sizeof(int32_t) +
            entry.image_digests.size() * k_image_digest_bytes;
        const uint64_t id = next_id_;
        auto m = std::make_shared<const Meta>(Meta{id, std::move(entry), blob.size(), Location::disk});
        Slot next{id, target, payload_offset, tick, std::move(m)};
        if (!write_atomic(target, hdr, next.meta->entry, blob)) return std::nullopt;

        const auto replaced = std::find_if(slots_.begin(), slots_.end(),
                                           [&](const Slot& s) { return s.file_path == target; });
        if (replaced == slots_.end()) slots_.push_back(std::move(next));
        else *replaced = std::move(next);
        used_bytes_ = used_bytes_ - *replaced_bytes + blob.size();
        ++next_id_;
        return id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        const auto it = std::find_if(slots_.begin(), slots_.end(),
                                     [id](const Slot& s) { return s.id == id; });
        if (it == slots_.end() || !it->is_restorable) return false;
        if (out_blob.size() != it->meta->payload_bytes) {
            throw std::invalid_argument(
                "tier::disk::restore_bytes: out_blob size mismatch payload_bytes");
        }

        if (!out_blob.empty() && !read_payload(it->file_path, it->payload_offset_bytes, out_blob)) {
            discard_at_locked(static_cast<std::size_t>(it - slots_.begin()));
            return false;
        }

        it->last_used_tick = ++clock_;
        std::error_code ec;
        std::filesystem::last_write_time(
            it->file_path, std::filesystem::file_time_type::clock::now(), ec);
        return true;
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].id == id) {
                erase_at_locked(i);
                return;
            }
        }
    }

    void clear(TierMask mask = TierMask::all) override {
        if (!has_tier(mask, TierMask::l3_disk)) return;
        std::lock_guard lock(mu_);
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        for (std::size_t i = slots_.size(); i > 0; --i) {
            discard_at_locked(i - 1);
        }
    }

    Stats stats() const override {
        std::lock_guard lock(mu_);
        int live_slots = 0;
        for (const Slot& s : slots_) {
            if (s.is_restorable) ++live_slots;
        }
        Stats s{};
        s.disk = Usage{live_slots, used_bytes_, budget_bytes_};
        return s;
    }

    std::vector<std::shared_ptr<const Meta>> list_entries() const override {
        std::lock_guard lock(mu_);
        std::vector<const Slot*> ordered;
        ordered.reserve(slots_.size());
        for (const Slot& s : slots_) {
            if (s.is_restorable && s.meta) ordered.push_back(&s);
        }
        std::sort(ordered.begin(), ordered.end(), [](const Slot* a, const Slot* b) noexcept {
            return a->last_used_tick > b->last_used_tick;
        });
        std::vector<std::shared_ptr<const Meta>> out;
        out.reserve(ordered.size());
        for (const Slot* s : ordered) out.push_back(s->meta);
        return out;
    }

    std::size_t flush_to_disk() override {
        std::lock_guard lock(mu_);
        std::size_t live = 0;
        for (const Slot& s : slots_) {
            if (s.is_restorable) ++live;
        }
        return live;
    }

  private:
    struct Slot {
        uint64_t id = 0;
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        uint64_t last_used_tick = 0;
        std::shared_ptr<const Meta> meta;
        bool is_restorable = true;
    };

    struct LoadedEntry {
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        std::size_t payload_bytes = 0;
        uint64_t header_tick = 0;
        int64_t mtime_ticks = 0;
        Entry entry;
    };

    std::filesystem::path entry_path(std::span<const int32_t> tokens, uint64_t tenant_ns,
                                     std::span<const ImageDigest> images,
                                     bool warmed_prefix) const {
        const char* suffix = warmed_prefix ? k_warm_prefix_suffix : ".kv";
        return dir_ / (os::hex_u64(fingerprint_.model_hash) + "_" +
                       os::hex_u64(hash_entry_key(tokens, tenant_ns, images)) + suffix);
    }

    std::optional<std::size_t> prepare_admission_locked(const Entry& entry,
                                                        const std::filesystem::path& target,
                                                        std::size_t remaining_bytes,
                                                        uint64_t protected_id) {
        std::size_t replaced_bytes = 0;
        for (std::size_t i = slots_.size(); i > 0; --i) {
            const std::size_t idx = i - 1;
            const Slot& slot = slots_[idx];
            if (slot.id == protected_id) continue;
            if (slot.file_path == target) {
                replaced_bytes = slot.meta->payload_bytes;
                continue;
            }
            const Entry& stored = slot.meta->entry;
            const bool superseded = !stored.warmed_prefix && is_superseded_by(stored, entry);
            if (superseded && !erase_at_locked(idx)) return std::nullopt;
        }
        while (used_bytes_ - replaced_bytes > remaining_bytes) {
            if (!evict_lru_locked(entry.warmed_prefix, target, protected_id)) return std::nullopt;
        }
        return replaced_bytes;
    }

    bool erase_at_locked(std::size_t idx) {
        const Slot& slot = slots_[idx];
        std::error_code ec;
        std::filesystem::remove(slot.file_path, ec);
        if (ec) return false;
        used_bytes_ -= slot.meta->payload_bytes;
        slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(idx));
        return true;
    }

    void discard_at_locked(std::size_t idx) {
        if (!erase_at_locked(idx)) slots_[idx].is_restorable = false;
    }

    bool evict_lru_locked(bool allow_warmed_prefix,
                          const std::filesystem::path& protected_path = {},
                          uint64_t protected_id = 0) {
        const auto priority = [](const Slot& slot) {
            return std::pair{slot.is_restorable && slot.meta->entry.warmed_prefix,
                             slot.last_used_tick};
        };
        std::size_t best = slots_.size();
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const Slot& slot = slots_[i];
            if (slot.id == protected_id || slot.file_path == protected_path ||
                (!allow_warmed_prefix && priority(slot).first)) continue;
            if (best == slots_.size() || priority(slot) < priority(slots_[best])) {
                best = i;
            }
        }
        if (best == slots_.size() || !erase_at_locked(best)) return false;
        perf::state().note("tier_disk_lru_evict", "disk KV parking evicted LRU conversation");
        return true;
    }

    std::optional<LoadedEntry> inspect_file(const std::filesystem::path& p) const {
        std::error_code ec;
        const uint64_t file_bytes = std::filesystem::file_size(p, ec);
        if (ec || file_bytes < k_header_bytes) return std::nullopt;

        try {
            FileHandleGuard fh{os::open_readonly(p)};
            std::array<std::byte, k_header_bytes> raw_hdr{};
            os::pread_all(fh.handle, 0, raw_hdr.size(), raw_hdr.data());

            const auto hdr = decode_header(raw_hdr);
            if (!hdr.has_value() || hdr->fingerprint != fingerprint_) return std::nullopt;
            if (hdr->token_count > k_max_tokens ||
                hdr->drafter_context_count > k_max_drafter_context_tokens ||
                hdr->runtime_metadata_count > k_max_runtime_metadata ||
                hdr->image_digest_count > k_max_image_digests) {
                return std::nullopt;
            }

            const uint64_t tok_bytes = hdr->token_count * sizeof(int32_t);
            const uint64_t draft_bytes = hdr->drafter_context_count * sizeof(int32_t);
            const uint64_t rt_bytes = hdr->runtime_metadata_count * sizeof(int32_t);
            const uint64_t img_bytes = hdr->image_digest_count * k_image_digest_bytes;
            const uint64_t payload_offset =
                k_header_bytes + tok_bytes + draft_bytes + rt_bytes + img_bytes;
            if (payload_offset > file_bytes || hdr->payload_bytes != file_bytes - payload_offset) {
                return std::nullopt;
            }

            const uint64_t meta_bytes = payload_offset - k_header_bytes;
            std::vector<std::byte> meta_buf(static_cast<std::size_t>(meta_bytes));
            if (meta_bytes > 0) {
                os::pread_all(fh.handle, k_header_bytes, meta_buf.size(), meta_buf.data());
            }

            Entry entry{};
            entry.warmed_prefix = os::path_utf8(p.filename()).ends_with(k_warm_prefix_suffix);
            entry.tenant_ns = hdr->tenant_ns;
            std::size_t off = 0;
            entry.tokens.resize(static_cast<std::size_t>(hdr->token_count));
            if (tok_bytes > 0) {
                std::memcpy(entry.tokens.data(), meta_buf.data() + off,
                            static_cast<std::size_t>(tok_bytes));
                off += static_cast<std::size_t>(tok_bytes);
            }
            entry.drafter_context.resize(static_cast<std::size_t>(hdr->drafter_context_count));
            if (draft_bytes > 0) {
                std::memcpy(entry.drafter_context.data(), meta_buf.data() + off,
                            static_cast<std::size_t>(draft_bytes));
                off += static_cast<std::size_t>(draft_bytes);
            }
            entry.runtime_metadata.resize(static_cast<std::size_t>(hdr->runtime_metadata_count));
            if (rt_bytes > 0) {
                std::memcpy(entry.runtime_metadata.data(), meta_buf.data() + off,
                            static_cast<std::size_t>(rt_bytes));
                off += static_cast<std::size_t>(rt_bytes);
            }
            entry.image_digests.resize(static_cast<std::size_t>(hdr->image_digest_count));
            for (uint64_t i = 0; i < hdr->image_digest_count; ++i) {
                std::span<const std::byte, k_image_digest_bytes> raw_img(
                    meta_buf.data() + off, k_image_digest_bytes);
                entry.image_digests[static_cast<std::size_t>(i)] = decode_image_digest(raw_img);
                off += k_image_digest_bytes;
            }

            const auto mtime = std::filesystem::last_write_time(p, ec);
            const int64_t mtime_ticks =
                ec ? 0 : static_cast<int64_t>(mtime.time_since_epoch().count());

            return LoadedEntry{
                p,
                payload_offset,
                static_cast<std::size_t>(hdr->payload_bytes),
                hdr->last_used_tick,
                mtime_ticks,
                std::move(entry),
            };
        } catch (const std::exception&) {
            return std::nullopt;
        }
    }

    void remove_duplicates(std::vector<LoadedEntry>& found) {
        std::unordered_map<std::string, const LoadedEntry*> warmed;
        for (const LoadedEntry& item : found) {
            if (!item.entry.warmed_prefix) continue;
            warmed.emplace(
                os::path_utf8(entry_path(item.entry.tokens, item.entry.tenant_ns,
                                         item.entry.image_digests, false)
                                  .filename()),
                &item);
        }
        for (LoadedEntry& item : found) {
            if (item.entry.warmed_prefix) continue;
            const auto match = warmed.find(os::path_utf8(item.file_path.filename()));
            if (match == warmed.end() ||
                match->second->entry.tenant_ns != item.entry.tenant_ns ||
                match->second->entry.image_digests != item.entry.image_digests ||
                match->second->entry.tokens != item.entry.tokens) {
                continue;
            }
            std::error_code ec;
            std::filesystem::remove(item.file_path, ec);
            if (!ec) item.file_path.clear();
        }
    }

    void scan_existing() {
        const auto dir_lock = os::DirLock::lock_exclusive(dir_);
        std::error_code ec;
        std::vector<LoadedEntry> found;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::filesystem::path p = entry.path();
            const std::string name = os::path_utf8(p.filename());
            if (name.find(".tmp.") != std::string::npos) {
                std::filesystem::remove(p, ec);
                continue;
            }
            if (p.extension() != ".kv") continue;
            if (auto item = inspect_file(p)) found.push_back(std::move(*item));
        }

        remove_duplicates(found);
        std::sort(found.begin(), found.end(), [](const LoadedEntry& a, const LoadedEntry& b) {
            if (a.mtime_ticks != b.mtime_ticks) return a.mtime_ticks < b.mtime_ticks;
            if (a.header_tick != b.header_tick) return a.header_tick < b.header_tick;
            return os::path_utf8(a.file_path.filename()) < os::path_utf8(b.file_path.filename());
        });

        for (LoadedEntry& item : found) {
            if (item.file_path.empty()) continue;
            const uint64_t id = next_id_++;
            const uint64_t tick = ++clock_;
            auto m = std::make_shared<const Meta>(Meta{
                id,
                std::move(item.entry),
                item.payload_bytes,
                Location::disk,
            });
            used_bytes_ += item.payload_bytes;
            slots_.push_back(Slot{id, std::move(item.file_path), item.payload_offset_bytes, tick,
                                  std::move(m)});
        }

        while (used_bytes_ > budget_bytes_) {
            if (!evict_lru_locked(true)) break;
        }
    }

    mutable std::mutex mu_;
    std::filesystem::path dir_;
    std::size_t budget_bytes_ = 0;
    Fingerprint fingerprint_{};
    std::size_t used_bytes_ = 0;
    uint64_t next_id_ = 1;
    uint64_t clock_ = 0;
    std::vector<Slot> slots_;
};

}

std::unique_ptr<Store> open(const std::filesystem::path& dir, std::size_t budget_bytes,
                            const Fingerprint& fingerprint) {
    return std::make_unique<DiskStore>(dir, budget_bytes, fingerprint);
}

std::optional<uint64_t> put(Store& store, Entry entry, std::span<const std::byte> blob) {
    return store.park_bytes(std::move(entry), blob);
}

bool get(Store& store, uint64_t id, std::span<std::byte> out_blob) {
    return store.restore_bytes(id, out_blob);
}

void evict(Store& store, uint64_t id) {
    store.remove(id);
}

}
