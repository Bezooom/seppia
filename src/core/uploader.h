#pragma once

#include "core/load_plan.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/stream.h"
#include "seppia/types.h"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace seppia::cuda {

struct UploadSlice {
    const os::MappedFile* file = nullptr;
    uint64_t file_offset_bytes = 0;
    std::size_t size_bytes = 0;
    void* dst_dev = nullptr;
    const std::byte* host_src = nullptr;
};

struct HostReadSlice {
    const os::MappedFile* file = nullptr;
    uint64_t file_offset_bytes = 0;
    std::size_t size_bytes = 0;
    void* dst_host = nullptr;
    const std::byte* host_src = nullptr;
};

struct UploadStats {
    std::size_t bytes = 0;
    double elapsed_s = 0.0;
};

struct DeviceStream {
    int device_id = 0;
    Stream stream{};
};

struct LoadPlanResult {
    UploadStats upload{};
    load::LoadPlanStats plan{};
    bool used_direct_io = false;
    bool fell_back_to_buffered = false;
};

class Uploader {
  public:
    static constexpr int k_bounce_count = 2;
    static constexpr std::size_t k_bounce_bytes = std::size_t{64} << 20;
    static constexpr std::size_t k_min_chunk_bytes = std::size_t{256} << 10;
    static constexpr std::size_t k_parallel_min_bytes = std::size_t{4} << 20;
    static constexpr std::size_t k_headroom_bytes = std::size_t{512} << 20;
    static constexpr std::size_t k_direct_align_bytes = 4096;
    static constexpr std::size_t k_coalesce_gap_bytes = std::size_t{64} << 10;
    static constexpr std::size_t k_host_bounce_bytes = std::size_t{16} << 20;
    static constexpr int k_reader_threads = 8;

    explicit Uploader(std::size_t bounce_bytes = k_bounce_bytes,
                      int reader_threads = k_reader_threads);
    ~Uploader() noexcept;

    Uploader(const Uploader&) = delete;
    Uploader& operator=(const Uploader&) = delete;

    LoadPlanResult execute(const load::CompiledLoadPlan& compiled,
                           std::span<const DeviceStream> device_streams,
                           bool release_pages = true,
                           bool release_staging_after = false);
    LoadPlanResult execute(const load::LoadPlan& plan, Stream stream, int device_id = 0,
                           bool release_pages = true, bool release_staging_after = false);

    UploadStats upload(std::span<const UploadSlice> slices, Stream stream);
    void read_host(void* dst_host, const os::MappedFile* file, uint64_t file_offset_bytes,
                   std::size_t size_bytes, const std::byte* host_src = nullptr);
    void read_host_batch(std::span<const HostReadSlice> copies);
    void drain() noexcept;
    void release_gpu() noexcept;

  private:
    enum class JobKind : uint8_t { copy_warm, read_direct, read_cached };

    struct FilePlan {
        JobKind kind = JobKind::copy_warm;
        std::size_t align = 0;
        bool is_cold = false;
    };

    struct Job {
        JobKind kind = JobKind::copy_warm;
        std::byte* dst = nullptr;
        const std::byte* src = nullptr;
        const os::MappedFile* file = nullptr;
        std::size_t file_off = 0;
        std::size_t bytes = 0;
        std::size_t align = 64;
    };

    struct FillResult {
        std::size_t base_off = 0;
        bool used_direct = false;
        bool fell_back_buffered = false;
    };

    static FilePlan plan_read(const os::MappedFile* file, std::size_t file_off,
                              std::size_t bytes) noexcept;
    bool ensure_gpu();
    std::byte* ensure_host_bounce();
    FillResult fill_from_file(std::byte* dst, const os::MappedFile* file, std::size_t span_start,
                              std::size_t span_bytes, FilePlan plan, bool release_pages);
    void run_copy(std::byte* dst, const std::byte* src, std::size_t bytes);
    void run_direct(std::byte* dst, const os::MappedFile* file, std::size_t file_off,
                    std::size_t bytes, std::size_t align);
    void run_cached(std::byte* dst, const os::MappedFile* file, std::size_t file_off,
                    std::size_t bytes);
    static void run_slice(const Job& j, int tid, int nthreads);
    void run_job(const Job& job);
    void worker_loop(int tid);
    void clear_gpu_buffers() noexcept;
    void stop_workers() noexcept;

    std::size_t bounce_bytes_ = k_bounce_bytes;
    int threads_ = k_reader_threads;
    std::array<PinnedHost, k_bounce_count> buf_{};
    bool gpu_init_attempted_ = false;
    bool ready_ = false;

    std::byte* host_bounce_ = nullptr;
    std::size_t host_bounce_alloc_bytes_ = 0;

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    Job job_{};
    std::exception_ptr job_err_;
    uint64_t gen_ = 0;
    int pending_ = 0;
    bool stop_ = false;
};

}  // namespace seppia::cuda
