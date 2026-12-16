#pragma once

#include "core/os.h"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace seppia::models {

enum class HostTableIoMode : uint8_t {
    mmap,
    direct,
    ram,
};

struct HostTableCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t dedup_hits = 0;
    uint64_t disk_reads = 0;
};

std::size_t host_table_ram_headroom_bytes(const os::HostMemInfo& mem) noexcept;
HostTableIoMode select_host_table_io_mode(std::size_t table_bytes) noexcept;
std::size_t select_host_table_cache_bytes(std::size_t table_bytes,
                                          std::optional<std::size_t> requested,
                                          const char* clamp_note_key = "host_table_cache_clamped",
                                          const char* label = "host_table");

class HostTable {
  public:
    HostTable() noexcept;
    ~HostTable() noexcept;
    HostTable(const HostTable&) = delete;
    HostTable& operator=(const HostTable&) = delete;
    HostTable(HostTable&& other) noexcept;
    HostTable& operator=(HostTable&& other) noexcept;

    void reset() noexcept;
    void set_row_bytes(std::size_t row_bytes);
    void append_mapped_shard(const std::filesystem::path& file_path, std::size_t file_offset,
                             uint64_t row_count);
    void set_memory_view(const std::byte* data, uint64_t row_count, std::size_t row_bytes);

    bool loaded() const noexcept { return !shards_.empty(); }
    bool is_single_shard() const noexcept { return shards_.size() == 1; }
    HostTableIoMode io_mode() const noexcept { return io_mode_; }
    bool is_unbuffered_direct() const noexcept {
        return io_mode_ == HostTableIoMode::direct && is_unbuffered_direct_;
    }
    std::size_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t total_rows() const noexcept { return total_rows_; }
    std::size_t total_bytes() const noexcept {
        return static_cast<std::size_t>(total_rows_) * row_bytes_;
    }

    void copy_all_shards_to(std::byte* dst);
    void adopt_external_contiguous(const std::byte* data) noexcept;
    bool enable_direct_io(std::size_t cache_bytes = 0,
                          const char* alloc_fail_note = "host_table_cache_alloc_failed") noexcept;
    bool has_ram_cache() const noexcept;
    std::size_t ram_cache_bytes() const noexcept;
    std::size_t ram_cache_slots() const noexcept;
    HostTableCacheStats cache_stats() const noexcept;

    void start_prefault(std::optional<bool> override_flag = std::nullopt);
    bool prefault_done() const noexcept { return prefaulter_.finished(); }
    std::size_t prefaulted_bytes() const noexcept { return prefaulter_.prefaulted_bytes(); }
    void stop_prefault() noexcept { prefaulter_.stop(); }

    void gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const;
    void gather_rows_u64(std::span<const uint64_t> row_ids, std::byte* dst) const;

  private:
    struct Shard {
        const std::byte* data = nullptr;
        uint64_t row_begin = 0;
        uint64_t row_count = 0;
        std::size_t file_index = 0;
        std::size_t file_offset = 0;
    };

    struct RamCache;
    std::size_t map_or_reuse_file(const std::filesystem::path& path);
    const Shard* find_shard(uint64_t row) const noexcept;
    void gather_rows_direct(std::span<const uint64_t> row_ids, std::byte* dst) const;

    std::size_t row_bytes_ = 0;
    uint64_t total_rows_ = 0;
    std::unordered_map<std::string, std::size_t> file_index_by_path_;
    std::vector<os::MappedFile> owned_files_;
    std::vector<Shard> shards_;
    std::vector<std::size_t> direct_align_bytes_;
    std::size_t max_direct_align_bytes_ = 0;
    HostTableIoMode io_mode_ = HostTableIoMode::mmap;
    bool is_unbuffered_direct_ = false;
    std::unique_ptr<RamCache> ram_cache_;
    os::AsyncPrefaulter prefaulter_;
};

struct HostTablePrefetchJob {
    int slot = 0;
    const HostTable* table = nullptr;
    std::vector<int32_t> row_ids;
    std::vector<uint64_t> row_ids_u64;
    std::byte* host_dst = nullptr;
    std::function<void()> before_gather;
    std::function<void()> after_gather;
};

class HostTablePrefetchWorker {
  public:
    HostTablePrefetchWorker() = default;
    ~HostTablePrefetchWorker() noexcept { shutdown(); }
    HostTablePrefetchWorker(const HostTablePrefetchWorker&) = delete;
    HostTablePrefetchWorker& operator=(const HostTablePrefetchWorker&) = delete;

    void submit(HostTablePrefetchJob job);
    void wait_slot(int slot);
    void cancel_pending();
    void drain();
    void cancel_noexcept() noexcept;
    void shutdown() noexcept;

  private:
    struct QueueItem {
        uint64_t seq = 0;
        HostTablePrefetchJob job{};
    };

    void run_loop() noexcept;
    void drop_pending_unlocked() noexcept;

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::deque<QueueItem> queue_;
    std::array<uint64_t, 2> submitted_seq_{0, 0};
    std::array<uint64_t, 2> completed_seq_{0, 0};
    uint64_t next_seq_ = 0;
    bool stop_ = false;
    std::exception_ptr err_;
};

}  // namespace seppia::models
