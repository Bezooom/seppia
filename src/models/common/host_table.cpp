#include "models/common/host_table.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace seppia::models {
namespace {

constexpr std::size_t k_direct_fallback_align_bytes = 4096;
constexpr std::size_t k_auto_cache_max_bytes = std::size_t{2} << 30;
constexpr std::size_t k_auto_cache_min_bytes = std::size_t{64} << 20;
constexpr std::size_t k_min_cache_slots = 1024;
constexpr std::size_t k_cache_ways = 8;
constexpr std::size_t k_cache_shards = 64;
constexpr std::size_t k_direct_batch_max_ops = 64;
constexpr std::size_t k_direct_coalesce_max_bytes = std::size_t{64} << 10;
constexpr double k_mib_bytes = 1048576.0;

struct DirectMiss {
    uint64_t row_id = 0;
    std::size_t out_idx = 0;
};

struct UniqueDirectMiss {
    std::size_t file_index = 0;
    std::size_t file_offset = 0;
    uint64_t row_id = 0;
    std::size_t miss_begin = 0;
    std::size_t miss_end = 0;
    std::size_t slab_offset = 0;
};

struct DirectBounce {
    std::byte* data = nullptr;
    std::size_t capacity_bytes = 0;
    std::size_t align_bytes = 0;

    DirectBounce() noexcept = default;
    ~DirectBounce() noexcept { os::free_aligned(data); }
    DirectBounce(const DirectBounce&) = delete;
    DirectBounce& operator=(const DirectBounce&) = delete;

    std::byte* ensure(std::size_t need_bytes, std::size_t need_align_bytes) {
        if (data == nullptr || capacity_bytes < need_bytes || align_bytes < need_align_bytes) {
            std::byte* fresh =
                static_cast<std::byte*>(os::alloc_aligned(need_bytes, need_align_bytes));
            os::free_aligned(data);
            data = fresh;
            capacity_bytes = need_bytes;
            align_bytes = need_align_bytes;
        }
        return data;
    }
};

struct DirectGatherScratch {
    std::vector<DirectMiss> misses;
    std::vector<UniqueDirectMiss> unique;
    std::vector<os::DirectReadOp> ops;
    DirectBounce slab;
};

void sort_misses_by_row(std::vector<DirectMiss>& misses) noexcept {
    const std::size_t n = misses.size();
    if (n <= 1) return;
    if (n <= 32) {
        for (std::size_t i = 1; i < n; ++i) {
            const DirectMiss key = misses[i];
            std::size_t j = i;
            while (j > 0 && misses[j - 1].row_id > key.row_id) {
                misses[j] = misses[j - 1];
                --j;
            }
            misses[j] = key;
        }
        return;
    }
    std::sort(misses.begin(), misses.end(),
              [](const DirectMiss& a, const DirectMiss& b) noexcept { return a.row_id < b.row_id; });
}

template <class Fn>
void dispatch_range(std::size_t count, Fn&& fn, std::size_t min_parallel = 1024,
                    std::size_t max_threads = 4) {
    if (count < min_parallel) {
        fn(0, count);
        return;
    }
    const std::size_t threads = std::min<std::size_t>(
        max_threads, std::max<std::size_t>(1, std::thread::hardware_concurrency()));
    if (threads <= 1) {
        fn(0, count);
        return;
    }
    const std::size_t chunk = (count + threads - 1) / threads;
    std::mutex err_mu;
    std::exception_ptr err_ptr;
    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    try {
        for (std::size_t t = 1; t < threads; ++t) {
            const std::size_t b = t * chunk;
            const std::size_t e = std::min(count, b + chunk);
            if (b < e) {
                workers.emplace_back([&, b, e] {
                    try {
                        fn(b, e);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!err_ptr) err_ptr = std::current_exception();
                    }
                });
            }
        }
        fn(0, std::min(count, chunk));
    } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err_ptr) err_ptr = std::current_exception();
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    if (err_ptr) std::rethrow_exception(err_ptr);
}

inline void touch_row(const std::byte* src, std::size_t rb) noexcept {
    const auto* p = reinterpret_cast<const volatile std::byte*>(src);
    (void)p[0];
    if (rb > 1) (void)p[rb - 1];
}

}  // namespace

std::size_t host_table_ram_headroom_bytes(const os::HostMemInfo& mem) noexcept {
    if (mem.total_bytes == 0) return 0;
    return std::clamp(mem.total_bytes / 8, std::size_t{1} << 30, std::size_t{4} << 30);
}

HostTableIoMode select_host_table_io_mode(std::size_t table_bytes) noexcept {
    if (table_bytes == 0) return HostTableIoMode::mmap;
    const os::HostMemInfo mem = os::host_mem_info();
    if (mem.total_bytes == 0) return HostTableIoMode::mmap;
    return os::has_ram_headroom(table_bytes, host_table_ram_headroom_bytes(mem))
               ? HostTableIoMode::mmap
               : HostTableIoMode::direct;
}

std::size_t select_host_table_cache_bytes(std::size_t table_bytes,
                                          std::optional<std::size_t> requested,
                                          const char* clamp_note_key, const char* label) {
    if (table_bytes == 0) return 0;
    if (requested.has_value() && *requested == 0) return 0;
    const os::HostMemInfo mem = os::host_mem_info();
    const std::size_t reserve_bytes = host_table_ram_headroom_bytes(mem);
    const std::size_t avail_bytes = mem.effective_available_bytes();
    const std::size_t spare_bytes = avail_bytes > reserve_bytes ? avail_bytes - reserve_bytes : 0;

    if (requested.has_value()) {
        std::size_t budget_bytes = std::min(*requested, table_bytes);
        if (mem.total_bytes > 0 && budget_bytes > spare_bytes) {
            const std::size_t before_bytes = budget_bytes;
            budget_bytes = spare_bytes;
            const std::string reason =
                std::string(label) + ": host cache clamped to available RAM headroom";
            perf::state().note(clamp_note_key, reason.c_str());
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "%s: host cache clamped from %.0f MiB to %.0f MiB (host RAM headroom)",
                          label, static_cast<double>(before_bytes) / k_mib_bytes,
                          static_cast<double>(budget_bytes) / k_mib_bytes);
            log::info(msg);
        }
        return budget_bytes;
    }

    if (mem.total_bytes == 0) return 0;
    const std::size_t budget_bytes =
        std::min({spare_bytes / 4, k_auto_cache_max_bytes, table_bytes / 4});
    return budget_bytes >= k_auto_cache_min_bytes ? budget_bytes : 0;
}

struct HostTable::RamCache {
    struct ShardLock {
        mutable std::mutex mu;
    };

    std::array<ShardLock, k_cache_shards> shards{};
    uint32_t* tags = nullptr;
    std::byte* vals = nullptr;
    std::vector<uint32_t> set_lru;
    std::size_t tag_bytes = 0;
    std::size_t val_bytes = 0;
    std::size_t set_count = 0;
    std::size_t slot_count = 0;
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
    std::atomic<uint64_t> dedup_hits{0};
    std::atomic<uint64_t> disk_reads{0};

    RamCache() noexcept = default;
    ~RamCache() noexcept { free_storage(); }
    RamCache(const RamCache&) = delete;
    RamCache& operator=(const RamCache&) = delete;

    void free_storage() noexcept {
        os::free_host(vals, val_bytes);
        os::free_host(tags, tag_bytes);
        vals = nullptr;
        tags = nullptr;
        set_lru.clear();
        val_bytes = 0;
        tag_bytes = 0;
        set_count = 0;
        slot_count = 0;
    }

    static constexpr uint32_t k_init_lru =
        (0u << 0) | (1u << 3) | (2u << 6) | (3u << 9) |
        (4u << 12) | (5u << 15) | (6u << 18) | (7u << 21);

    static uint32_t promote_way(uint32_t order, uint32_t way) noexcept {
        uint32_t out = way;
        uint32_t shift = 3;
        for (uint32_t pos = 0; pos < k_cache_ways; ++pos) {
            const uint32_t w = (order >> (pos * 3)) & 7u;
            if (w != way) {
                out |= (w << shift);
                shift += 3;
            }
        }
        return out;
    }

    std::size_t set_of(uint64_t row_id) const noexcept {
        const uint64_t h = math::splitmix64(row_id);
        return static_cast<std::size_t>(h % set_count);
    }

    bool lookup_set(uint64_t row_id, std::size_t rb, std::byte* dst) noexcept {
        const std::size_t set = set_of(row_id);
        ShardLock& lk_obj = shards[set & (k_cache_shards - 1)];
        std::lock_guard<std::mutex> lk(lk_obj.mu);
        const std::size_t base = set * k_cache_ways;
        const uint32_t want = static_cast<uint32_t>(row_id) + 1u;
        for (std::size_t w = 0; w < k_cache_ways; ++w) {
            if (tags[base + w] == want) {
                set_lru[set] = promote_way(set_lru[set], static_cast<uint32_t>(w));
                if (dst != nullptr) {
                    std::memcpy(dst, vals + (base + w) * rb, rb);
                }
                return true;
            }
        }
        return false;
    }

    void insert_set(uint64_t row_id, std::size_t rb, const std::byte* src) noexcept {
        const std::size_t set = set_of(row_id);
        ShardLock& lk_obj = shards[set & (k_cache_shards - 1)];
        std::lock_guard<std::mutex> lk(lk_obj.mu);
        const std::size_t base = set * k_cache_ways;
        const uint32_t want = static_cast<uint32_t>(row_id) + 1u;
        uint32_t victim = (set_lru[set] >> ((k_cache_ways - 1) * 3)) & 7u;
        for (std::size_t w = 0; w < k_cache_ways; ++w) {
            if (tags[base + w] == want || tags[base + w] == 0u) {
                victim = static_cast<uint32_t>(w);
                break;
            }
        }
        std::memcpy(vals + (base + victim) * rb, src, rb);
        tags[base + victim] = want;
        set_lru[set] = promote_way(set_lru[set], victim);
    }
};

HostTable::HostTable() noexcept = default;

HostTable::~HostTable() noexcept { prefaulter_.stop(); }

HostTable::HostTable(HostTable&& other) noexcept
    : row_bytes_(other.row_bytes_),
      total_rows_(other.total_rows_),
      file_index_by_path_(std::move(other.file_index_by_path_)),
      owned_files_(std::move(other.owned_files_)),
      shards_(std::move(other.shards_)),
      direct_align_bytes_(std::move(other.direct_align_bytes_)),
      max_direct_align_bytes_(other.max_direct_align_bytes_),
      io_mode_(other.io_mode_),
      is_unbuffered_direct_(other.is_unbuffered_direct_),
      ram_cache_(std::move(other.ram_cache_)),
      prefaulter_(std::move(other.prefaulter_)) {
    other.row_bytes_ = 0;
    other.total_rows_ = 0;
    other.max_direct_align_bytes_ = 0;
    other.io_mode_ = HostTableIoMode::mmap;
    other.is_unbuffered_direct_ = false;
}

HostTable& HostTable::operator=(HostTable&& other) noexcept {
    if (this != &other) {
        reset();
        row_bytes_ = other.row_bytes_;
        total_rows_ = other.total_rows_;
        file_index_by_path_ = std::move(other.file_index_by_path_);
        owned_files_ = std::move(other.owned_files_);
        shards_ = std::move(other.shards_);
        direct_align_bytes_ = std::move(other.direct_align_bytes_);
        max_direct_align_bytes_ = other.max_direct_align_bytes_;
        io_mode_ = other.io_mode_;
        is_unbuffered_direct_ = other.is_unbuffered_direct_;
        ram_cache_ = std::move(other.ram_cache_);
        prefaulter_ = std::move(other.prefaulter_);
        other.row_bytes_ = 0;
        other.total_rows_ = 0;
        other.max_direct_align_bytes_ = 0;
        other.io_mode_ = HostTableIoMode::mmap;
        other.is_unbuffered_direct_ = false;
    }
    return *this;
}

void HostTable::reset() noexcept {
    prefaulter_.stop();
    ram_cache_.reset();
    shards_.clear();
    file_index_by_path_.clear();
    owned_files_.clear();
    direct_align_bytes_.clear();
    row_bytes_ = 0;
    total_rows_ = 0;
    max_direct_align_bytes_ = 0;
    io_mode_ = HostTableIoMode::mmap;
    is_unbuffered_direct_ = false;
}

void HostTable::set_row_bytes(std::size_t row_bytes) {
    SEPPIA_CHECK(row_bytes > 0, "host_table: row_bytes must be > 0");
    if (row_bytes_ == 0) {
        row_bytes_ = row_bytes;
    } else {
        SEPPIA_CHECK(row_bytes_ == row_bytes, "host_table: inconsistent shard row_bytes");
    }
}

std::size_t HostTable::map_or_reuse_file(const std::filesystem::path& path) {
    const std::string key = os::path_utf8(path);
    if (auto it = file_index_by_path_.find(key); it != file_index_by_path_.end()) {
        return it->second;
    }
    owned_files_.emplace_back(path);
    const std::size_t idx = owned_files_.size() - 1;
    file_index_by_path_.emplace(key, idx);
    return idx;
}

void HostTable::append_mapped_shard(const std::filesystem::path& file_path, std::size_t file_offset,
                                    uint64_t row_count) {
    SEPPIA_CHECK(row_bytes_ > 0, "host_table: call set_row_bytes before append_mapped_shard");
    SEPPIA_CHECK(row_count > 0, "host_table: shard row_count must be > 0");
    SEPPIA_CHECK(row_count <= std::numeric_limits<std::size_t>::max() / row_bytes_,
                 "host_table: shard byte size overflow");
    const std::size_t shard_bytes = static_cast<std::size_t>(row_count) * row_bytes_;
    const std::size_t fidx = map_or_reuse_file(file_path);
    const os::MappedFile& mf = owned_files_[fidx];
    SEPPIA_CHECK(file_offset <= mf.size() && shard_bytes <= mf.size() - file_offset,
                 "host_table: shard out of bounds of mapped file");
    shards_.push_back(Shard{mf.data() + file_offset, total_rows_, row_count, fidx, file_offset});
    total_rows_ += row_count;
}

void HostTable::set_memory_view(const std::byte* data, uint64_t row_count, std::size_t row_bytes) {
    reset();
    SEPPIA_CHECK(data != nullptr && row_count > 0 && row_bytes > 0,
                 "host_table: invalid memory view");
    row_bytes_ = row_bytes;
    total_rows_ = row_count;
    shards_.push_back(Shard{data, 0, row_count, 0, 0});
    io_mode_ = HostTableIoMode::ram;
}

void HostTable::copy_all_shards_to(std::byte* dst) {
    SEPPIA_CHECK(dst != nullptr && !shards_.empty() && row_bytes_ > 0 && total_rows_ > 0,
                 "host_table: copy_all_shards_to requires loaded table and non-null destination");
    prefaulter_.stop();
    if (shards_.size() == 1) {
        const Shard& sh = shards_[0];
        const std::size_t total = static_cast<std::size_t>(sh.row_count) * row_bytes_;
        constexpr std::size_t k_window_bytes = std::size_t{256} << 20;
        for (std::size_t off = 0; off < total; off += k_window_bytes) {
            const std::size_t win = std::min(k_window_bytes, total - off);
            constexpr std::size_t k_chunk_bytes = std::size_t{4} << 20;
            const std::size_t n_chunks = (win + k_chunk_bytes - 1) / k_chunk_bytes;
            dispatch_range(
                n_chunks,
                [&](std::size_t cb, std::size_t ce) {
                    const std::size_t b = cb * k_chunk_bytes;
                    const std::size_t len = std::min(win, ce * k_chunk_bytes) - b;
                    std::memcpy(dst + off + b, sh.data + off + b, len);
                },
                2, 8);
            if (sh.file_index < owned_files_.size()) {
                owned_files_[sh.file_index].advise_dontneed(sh.file_offset + off, win);
            }
        }
        return;
    }
    dispatch_range(
        shards_.size(),
        [&](std::size_t sb, std::size_t se) {
            for (std::size_t i = sb; i < se; ++i) {
                const Shard& sh = shards_[i];
                const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
                std::memcpy(dst + static_cast<std::size_t>(sh.row_begin) * row_bytes_, sh.data,
                            bytes);
                if (sh.file_index < owned_files_.size()) {
                    owned_files_[sh.file_index].advise_dontneed(sh.file_offset, bytes);
                }
            }
        },
        2, 8);
}

void HostTable::adopt_external_contiguous(const std::byte* data) noexcept {
    prefaulter_.stop();
    if (data == nullptr || shards_.empty() || total_rows_ == 0) return;
    for (const Shard& sh : shards_) {
        if (sh.file_index < owned_files_.size()) {
            const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
            owned_files_[sh.file_index].advise_dontneed(sh.file_offset, bytes);
        }
    }
    shards_[0] = Shard{data, 0, total_rows_, 0, 0};
    shards_.resize(1);
    ram_cache_.reset();
    file_index_by_path_.clear();
    owned_files_.clear();
    direct_align_bytes_.clear();
    max_direct_align_bytes_ = 0;
    io_mode_ = HostTableIoMode::ram;
    is_unbuffered_direct_ = false;
}

bool HostTable::enable_direct_io(std::size_t cache_bytes, const char* alloc_fail_note) noexcept {
    prefaulter_.stop();
    ram_cache_.reset();
    if (shards_.empty() || owned_files_.empty()) return false;
    try {
        direct_align_bytes_.assign(owned_files_.size(), k_direct_fallback_align_bytes);
        auto cache = std::make_unique<RamCache>();
        const std::size_t slot_stride_bytes = row_bytes_ + sizeof(uint32_t);
        if (cache_bytes > 0 && row_bytes_ > 0 && total_rows_ > 0 &&
            total_rows_ < std::numeric_limits<uint32_t>::max()) {
            const std::size_t raw_slots = cache_bytes / slot_stride_bytes;
            const std::size_t sets = raw_slots / k_cache_ways;
            const std::size_t slots = sets * k_cache_ways;
            if (slots >= k_min_cache_slots && sets > 0) {
                const std::size_t t_bytes = slots * sizeof(uint32_t);
                const std::size_t v_bytes = slots * row_bytes_;
                try {
                    cache->tags = static_cast<uint32_t*>(os::alloc_host(t_bytes));
                    cache->tag_bytes = t_bytes;
                    cache->vals = static_cast<std::byte*>(os::alloc_host(v_bytes));
                    cache->val_bytes = v_bytes;
                    cache->set_lru.assign(sets, RamCache::k_init_lru);
                    cache->set_count = sets;
                    cache->slot_count = slots;
                } catch (...) {
                    cache->free_storage();
                    perf::state().note(alloc_fail_note,
                                       "host_table: RAM cache allocation failed; continuing uncached");
                }
            }
        }
        ram_cache_ = std::move(cache);
    } catch (...) {
        return false;
    }
    std::size_t max_align = k_direct_fallback_align_bytes;
    bool all_unbuffered = true;
    for (std::size_t f = 0; f < owned_files_.size(); ++f) {
        const std::size_t a = owned_files_[f].direct_align_bytes();
        if (a > 0 && math::is_pow2(a)) {
            direct_align_bytes_[f] = a;
            max_align = std::max(max_align, a);
        } else {
            all_unbuffered = false;
        }
    }
    for (const Shard& sh : shards_) {
        const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
        owned_files_[sh.file_index].advise_dontneed(sh.file_offset, bytes);
    }
    max_direct_align_bytes_ = max_align;
    io_mode_ = HostTableIoMode::direct;
    is_unbuffered_direct_ = all_unbuffered;
    return all_unbuffered;
}

bool HostTable::has_ram_cache() const noexcept {
    return ram_cache_ != nullptr && ram_cache_->slot_count > 0;
}

std::size_t HostTable::ram_cache_bytes() const noexcept {
    if (!has_ram_cache()) return 0;
    return ram_cache_->tag_bytes + ram_cache_->val_bytes;
}

std::size_t HostTable::ram_cache_slots() const noexcept {
    return has_ram_cache() ? ram_cache_->slot_count : 0;
}

HostTableCacheStats HostTable::cache_stats() const noexcept {
    if (!ram_cache_) return {};
    return HostTableCacheStats{
        ram_cache_->hits.load(std::memory_order_relaxed),
        ram_cache_->misses.load(std::memory_order_relaxed),
        ram_cache_->dedup_hits.load(std::memory_order_relaxed),
        ram_cache_->disk_reads.load(std::memory_order_relaxed),
    };
}

void HostTable::start_prefault(std::optional<bool> override_flag) {
    if (io_mode_ != HostTableIoMode::mmap) return;
    if (shards_.empty() || row_bytes_ == 0 || total_rows_ == 0) return;
    if (owned_files_.empty()) return;
    std::size_t total_b = 0;
    std::vector<os::PrefaultRange> ranges;
    ranges.reserve(shards_.size());
    for (const Shard& sh : shards_) {
        const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
        ranges.push_back(os::PrefaultRange{sh.data, bytes});
        total_b += bytes;
    }
    bool should_prefault = true;
    if (override_flag.has_value()) {
        should_prefault = *override_flag;
    } else {
        const os::HostMemInfo mem = os::host_mem_info();
        if (mem.total_bytes > 0) {
            should_prefault = os::has_ram_headroom(total_b, host_table_ram_headroom_bytes(mem));
        }
    }
    if (!should_prefault) {
        for (const Shard& sh : shards_) {
            const std::size_t bytes = static_cast<std::size_t>(sh.row_count) * row_bytes_;
            owned_files_[sh.file_index].advise_random(sh.file_offset, bytes);
        }
        return;
    }
    prefaulter_.start(std::move(ranges));
}

const HostTable::Shard* HostTable::find_shard(uint64_t row) const noexcept {
    if (shards_.size() == 1) {
        return row < shards_[0].row_count ? &shards_[0] : nullptr;
    }
    auto it = std::upper_bound(
        shards_.begin(), shards_.end(), row,
        [](uint64_t r, const Shard& sh) noexcept { return r < sh.row_begin + sh.row_count; });
    if (it == shards_.end() || row < it->row_begin || row >= it->row_begin + it->row_count) {
        return nullptr;
    }
    return &*it;
}

void HostTable::gather_rows_direct(std::span<const uint64_t> row_ids, std::byte* dst) const {
    const std::size_t rb = row_bytes_;
    const std::size_t n = row_ids.size();
    for (std::size_t i = 0; i < n; ++i) {
        SEPPIA_CHECK(row_ids[i] < total_rows_, "host_table: row index out of range");
    }

    thread_local DirectGatherScratch scratch;
    scratch.misses.clear();
    const bool cached = has_ram_cache();
    if (cached) {
        uint64_t local_hits = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const uint64_t rid = row_ids[i];
            std::byte* out_ptr = dst != nullptr ? (dst + i * rb) : nullptr;
            if (ram_cache_->lookup_set(rid, rb, out_ptr)) {
                ++local_hits;
            } else {
                scratch.misses.push_back(DirectMiss{rid, i});
            }
        }
        if (local_hits > 0) ram_cache_->hits.fetch_add(local_hits, std::memory_order_relaxed);
        if (!scratch.misses.empty()) {
            ram_cache_->misses.fetch_add(static_cast<uint64_t>(scratch.misses.size()),
                                         std::memory_order_relaxed);
        }
        if (scratch.misses.empty()) return;
    } else {
        scratch.misses.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            scratch.misses[i] = DirectMiss{row_ids[i], i};
        }
        if (ram_cache_) {
            ram_cache_->misses.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
        }
    }

    sort_misses_by_row(scratch.misses);

    scratch.unique.clear();
    for (std::size_t b = 0; b < scratch.misses.size();) {
        const uint64_t rid = scratch.misses[b].row_id;
        std::size_t e = b + 1;
        while (e < scratch.misses.size() && scratch.misses[e].row_id == rid) ++e;
        const Shard* sh = find_shard(rid);
        SEPPIA_CHECK(sh != nullptr, "host_table: shard lookup failed");
        const std::size_t foff =
            sh->file_offset + static_cast<std::size_t>(rid - sh->row_begin) * rb;
        scratch.unique.push_back(UniqueDirectMiss{sh->file_index, foff, rid, b, e, 0});
        b = e;
    }
    const uint64_t dedup = static_cast<uint64_t>(scratch.misses.size() - scratch.unique.size());
    if (ram_cache_ && dedup > 0) {
        ram_cache_->dedup_hits.fetch_add(dedup, std::memory_order_relaxed);
    }
    if (shards_.size() > 1) {
        std::sort(scratch.unique.begin(), scratch.unique.end(),
                  [](const UniqueDirectMiss& a, const UniqueDirectMiss& b) noexcept {
                      if (a.file_index != b.file_index) return a.file_index < b.file_index;
                      return a.file_offset < b.file_offset;
                  });
    }

    const std::size_t max_align =
        max_direct_align_bytes_ > 0 ? max_direct_align_bytes_ : k_direct_fallback_align_bytes;
    std::array<std::size_t, k_direct_batch_max_ops> op_slab_offs{};
    uint64_t local_reads = 0;

    for (std::size_t u_idx = 0; u_idx < scratch.unique.size();) {
        const std::size_t fi = scratch.unique[u_idx].file_index;
        const std::size_t align = direct_align_bytes_[fi];
        const std::size_t chunk_begin = u_idx;
        scratch.ops.clear();
        std::size_t slab_cursor = 0;

        while (u_idx < scratch.unique.size() && scratch.unique[u_idx].file_index == fi) {
            UniqueDirectMiss& um = scratch.unique[u_idx];
            const std::size_t req_off = um.file_offset & ~(align - 1);
            const std::size_t req_end = math::align_up(um.file_offset + rb, align);

            if (!scratch.ops.empty()) {
                os::DirectReadOp& prev = scratch.ops.back();
                const std::size_t prev_end = prev.aligned_offset_bytes + prev.aligned_bytes;
                if (um.file_offset + rb <= prev_end) {
                    um.slab_offset = op_slab_offs[scratch.ops.size() - 1] +
                                     (um.file_offset - prev.aligned_offset_bytes);
                    ++u_idx;
                    continue;
                }
                if (req_off <= prev_end &&
                    req_end - prev.aligned_offset_bytes <= k_direct_coalesce_max_bytes) {
                    const std::size_t add_bytes = req_end - prev_end;
                    prev.aligned_bytes += add_bytes;
                    slab_cursor += add_bytes;
                    um.slab_offset = op_slab_offs[scratch.ops.size() - 1] +
                                     (um.file_offset - prev.aligned_offset_bytes);
                    ++u_idx;
                    continue;
                }
            }
            if (scratch.ops.size() == k_direct_batch_max_ops) break;
            slab_cursor = math::align_up(slab_cursor, align);
            const std::size_t op_off = slab_cursor;
            op_slab_offs[scratch.ops.size()] = op_off;
            scratch.ops.push_back(os::DirectReadOp{req_off, nullptr, req_end - req_off});
            slab_cursor += (req_end - req_off);
            um.slab_offset = op_off + (um.file_offset - req_off);
            ++u_idx;
        }
        const std::size_t chunk_end = u_idx;

        std::byte* slab = scratch.slab.ensure(slab_cursor, max_align);
        for (std::size_t k = 0; k < scratch.ops.size(); ++k) {
            scratch.ops[k].aligned_dst = slab + op_slab_offs[k];
        }
        owned_files_[fi].read_direct_batch(scratch.ops);
        local_reads += static_cast<uint64_t>(scratch.ops.size());

        if (dst != nullptr) {
            for (std::size_t u = chunk_begin; u < chunk_end; ++u) {
                const UniqueDirectMiss& um = scratch.unique[u];
                const std::byte* src = slab + um.slab_offset;
                for (std::size_t m = um.miss_begin; m < um.miss_end; ++m) {
                    std::memcpy(dst + scratch.misses[m].out_idx * rb, src, rb);
                }
            }
        }
        if (cached) {
            for (std::size_t u = chunk_begin; u < chunk_end; ++u) {
                const UniqueDirectMiss& um = scratch.unique[u];
                ram_cache_->insert_set(um.row_id, rb, slab + um.slab_offset);
            }
        }
    }
    if (ram_cache_ && local_reads > 0) {
        ram_cache_->disk_reads.fetch_add(local_reads, std::memory_order_relaxed);
    }
}

void HostTable::gather_rows_u64(std::span<const uint64_t> row_ids, std::byte* dst) const {
    if (row_ids.empty() || shards_.empty()) return;
    if (io_mode_ == HostTableIoMode::direct) {
        if (dst == nullptr && !has_ram_cache()) return;
        gather_rows_direct(row_ids, dst);
        return;
    }
    const std::size_t rb = row_bytes_;
    const std::size_t n = row_ids.size();
    constexpr std::size_t k_prefetch_dist = 8;

    auto gather_range = [&](std::size_t begin, std::size_t end) {
        if (shards_.size() == 1) {
            const Shard& sh = shards_[0];
            for (std::size_t i = begin; i < end; ++i) {
                if (i + k_prefetch_dist < end) {
                    const uint64_t pr = row_ids[i + k_prefetch_dist];
                    if (pr < sh.row_count) os::prefetch_read(sh.data + pr * rb);
                }
                const uint64_t r = row_ids[i];
                SEPPIA_CHECK(r < sh.row_count, "host_table: row index out of range");
                const std::byte* src = sh.data + r * rb;
                if (dst != nullptr) {
                    std::memcpy(dst + i * rb, src, rb);
                } else {
                    touch_row(src, rb);
                }
            }
            return;
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (i + k_prefetch_dist < end) {
                const uint64_t pr = row_ids[i + k_prefetch_dist];
                if (pr < total_rows_) {
                    if (const Shard* psh = find_shard(pr); psh != nullptr) {
                        os::prefetch_read(psh->data + (pr - psh->row_begin) * rb);
                    }
                }
            }
            const uint64_t r = row_ids[i];
            SEPPIA_CHECK(r < total_rows_, "host_table: sharded row index out of range");
            const Shard* sh = find_shard(r);
            SEPPIA_CHECK(sh != nullptr, "host_table: shard lookup failed");
            const std::byte* src = sh->data + (r - sh->row_begin) * rb;
            if (dst != nullptr) {
                std::memcpy(dst + i * rb, src, rb);
            } else {
                touch_row(src, rb);
            }
        }
    };

    dispatch_range(n, gather_range);
}

void HostTable::gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const {
    if (row_ids.empty() || shards_.empty()) return;
    thread_local std::vector<uint64_t> wide;
    wide.resize(row_ids.size());
    for (std::size_t i = 0; i < row_ids.size(); ++i) {
        SEPPIA_CHECK(row_ids[i] >= 0, "host_table: negative row index");
        wide[i] = static_cast<uint64_t>(row_ids[i]);
    }
    gather_rows_u64(wide, dst);
}

void HostTablePrefetchWorker::run_loop() noexcept {
    for (;;) {
        QueueItem item{};
        bool skip_for_err = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            work_cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            item = std::move(queue_.front());
            queue_.pop_front();
            skip_for_err = (err_ != nullptr);
        }

        const auto slot = static_cast<std::size_t>(item.job.slot);
        std::exception_ptr step_err;
        if (!skip_for_err) {
            try {
                if (item.job.before_gather) item.job.before_gather();
                if (item.job.table != nullptr) {
                    if (!item.job.row_ids_u64.empty()) {
                        item.job.table->gather_rows_u64(item.job.row_ids_u64, item.job.host_dst);
                    } else if (!item.job.row_ids.empty()) {
                        item.job.table->gather_rows_raw(item.job.row_ids, item.job.host_dst);
                    }
                }
                if (item.job.after_gather) item.job.after_gather();
            } catch (...) {
                step_err = std::current_exception();
            }
        }
        item.job = {};
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (step_err && !err_) err_ = step_err;
            completed_seq_[slot] = item.seq;
        }
        done_cv_.notify_all();
    }
}

void HostTablePrefetchWorker::drop_pending_unlocked() noexcept {
    std::deque<QueueItem> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const QueueItem& item : queue_) {
            completed_seq_[static_cast<std::size_t>(item.job.slot)] = item.seq;
        }
        dropped.swap(queue_);
    }
    done_cv_.notify_all();
    dropped.clear();
}

void HostTablePrefetchWorker::submit(HostTablePrefetchJob job) {
    SEPPIA_CHECK(job.slot == 0 || job.slot == 1, "host_table_prefetch: slot must be 0 or 1");
    const auto slot = static_cast<std::size_t>(job.slot);
    {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return stop_ || completed_seq_[slot] == submitted_seq_[slot]; });
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
        if (stop_) return;
        if (!thread_.joinable()) {
            thread_ = std::thread(&HostTablePrefetchWorker::run_loop, this);
        }
        const uint64_t seq = next_seq_ + 1;
        queue_.push_back(QueueItem{seq, std::move(job)});
        next_seq_ = seq;
        submitted_seq_[slot] = seq;
    }
    work_cv_.notify_one();
}

void HostTablePrefetchWorker::wait_slot(int slot) {
    SEPPIA_CHECK(slot == 0 || slot == 1, "host_table_prefetch: slot must be 0 or 1");
    const auto idx = static_cast<std::size_t>(slot);
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return stop_ || completed_seq_[idx] == submitted_seq_[idx]; });
    if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
}

void HostTablePrefetchWorker::cancel_pending() {
    drop_pending_unlocked();
    drain();
}

void HostTablePrefetchWorker::drain() {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] {
        return completed_seq_[0] == submitted_seq_[0] && completed_seq_[1] == submitted_seq_[1];
    });
    if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
}

void HostTablePrefetchWorker::cancel_noexcept() noexcept {
    drop_pending_unlocked();
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] {
        return completed_seq_[0] == submitted_seq_[0] && completed_seq_[1] == submitted_seq_[1];
    });
    err_ = nullptr;
}

void HostTablePrefetchWorker::shutdown() noexcept {
    std::deque<QueueItem> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        for (const QueueItem& item : queue_) {
            completed_seq_[static_cast<std::size_t>(item.job.slot)] = item.seq;
        }
        dropped.swap(queue_);
    }
    work_cv_.notify_all();
    done_cv_.notify_all();
    dropped.clear();
    if (thread_.joinable()) thread_.join();
    err_ = nullptr;
}

}  // namespace seppia::models
