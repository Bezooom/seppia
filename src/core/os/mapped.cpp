#include "core/os/direct_io_internal.h"

#include "core/math.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

#ifdef _WIN32
constexpr std::size_t k_cached_probe_min_bytes = std::size_t{256} << 10;
#endif

}  // namespace

struct MappedFile::DirectState {
    std::once_flag open_once;
    std::atomic<std::size_t> align_bytes{0};
#ifdef _WIN32
    std::once_flag cached_open_once;
    void* direct_handle = nullptr;
    void* cached_handle = nullptr;
    std::once_flag cache_once;
    bool warm_cached = false;
#else
    int direct_fd = -1;
#ifdef __linux__
    std::once_flag cached_open_once;
    std::atomic<int> cached_fd{-1};
    std::once_flag cache_fit_once;
    bool cold_use_cached = false;
#endif
#endif
    ~DirectState() noexcept {
#ifdef _WIN32
        if (direct_handle && direct_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(static_cast<HANDLE>(direct_handle));
        }
        if (cached_handle && cached_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(static_cast<HANDLE>(cached_handle));
        }
#else
        if (direct_fd >= 0) ::close(direct_fd);
#ifdef __linux__
        const int cfd = cached_fd.load(std::memory_order_acquire);
        if (cfd >= 0) ::close(cfd);
#endif
#endif
    }
};

MappedFile::MappedFile() noexcept = default;

MappedFile::MappedFile(const fs::path& path) : path_(path) {
    auto direct = std::make_unique<DirectState>();
#ifdef _WIN32
    HANDLE file =
        CreateFileW(path.c_str(), GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(path_utf8(path) + ": cannot open (win32 error " +
                                 std::to_string(GetLastError()) + ")");
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(file, &info) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
        GetFileType(file) != FILE_TYPE_DISK) {
        CloseHandle(file);
        throw std::runtime_error(path_utf8(path) + ": not a regular file");
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(file, &li) || li.QuadPart < 0) {
        const DWORD err = GetLastError();
        CloseHandle(file);
        throw std::runtime_error(path_utf8(path) + ": cannot stat (win32 error " +
                                 std::to_string(err) + ")");
    }
    size_ = static_cast<std::size_t>(li.QuadPart);
    if (size_ == 0) {
        CloseHandle(file);
        return;
    }
    HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map) {
        const DWORD err = GetLastError();
        CloseHandle(file);
        size_ = 0;
        throw std::runtime_error(path_utf8(path) + ": CreateFileMappingW failed (win32 error " +
                                 std::to_string(err) + ")");
    }
    void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        const DWORD err = GetLastError();
        CloseHandle(map);
        CloseHandle(file);
        size_ = 0;
        throw std::runtime_error(path_utf8(path) + ": MapViewOfFile failed (win32 error " +
                                 std::to_string(err) + ")");
    }
    data_ = static_cast<const std::byte*>(view);
    file_handle_ = file;
    map_handle_ = map;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(path_utf8(path) + ": cannot open: " +
                                 std::generic_category().message(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error(path_utf8(path) + ": cannot stat: " +
                                 std::generic_category().message(err));
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error(path_utf8(path) + ": not a regular file");
    }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ == 0) {
        ::close(fd);
        return;
    }
    void* view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int err = errno;
    ::close(fd);
    if (view == MAP_FAILED) {
        size_ = 0;
        throw std::runtime_error(path_utf8(path) + ": mmap failed: " +
                                 std::generic_category().message(err));
    }
    data_ = static_cast<const std::byte*>(view);
#endif
    direct_ = std::move(direct);
}

MappedFile::~MappedFile() noexcept { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr)),
#endif
      direct_(std::move(other.direct_)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
        file_handle_ = std::exchange(other.file_handle_, nullptr);
        map_handle_ = std::exchange(other.map_handle_, nullptr);
#endif
        direct_ = std::move(other.direct_);
    }
    return *this;
}

void MappedFile::close() noexcept {
    direct_.reset();
#ifdef _WIN32
    if (data_ != nullptr) {
        (void)UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (map_handle_ != nullptr) {
        (void)CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        (void)CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ != nullptr) {
        ::munmap(const_cast<std::byte*>(data_), size_);
        data_ = nullptr;
    }
#endif
    size_ = 0;
    path_.clear();
}

void MappedFile::advise_sequential() const noexcept {
#ifndef _WIN32
    if (data_ != nullptr && size_ > 0) {
        ::madvise(const_cast<std::byte*>(data_), size_, MADV_SEQUENTIAL);
    }
#endif
}

void MappedFile::advise_random(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
    (void)offset;
    (void)bytes;
#else
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t pg = page_size_bytes();
    const std::size_t begin = offset & ~(pg - 1u);
    const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
    if (begin < end) {
        (void)::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_RANDOM);
    }
#endif
}

void MappedFile::advise_willneed(std::size_t offset, std::size_t bytes) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t len = (bytes == 0 || bytes > size_ - offset) ? (size_ - offset) : bytes;
    detail::advise_willneed_ptr(data_ + offset, len);
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
    if (offset == 0 && bytes == 0) trim_working_set(std::size_t{256} << 20);
#else
    if (data_ == nullptr || size_ == 0 || offset >= size_) return;
    const std::size_t pg = page_size_bytes();
    const std::size_t begin = math::align_up(offset, pg);
    const std::size_t raw_end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
    const std::size_t end = (raw_end < size_) ? ((raw_end / pg) * pg) : raw_end;
    if (begin < end) {
        ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
#ifdef __linux__
        if (direct_ && !path_.empty()) {
            const int existing = direct_->cached_fd.load(std::memory_order_acquire);
            if (existing >= 0) {
                (void)::posix_fadvise(existing, static_cast<off_t>(begin),
                                      static_cast<off_t>(end - begin), POSIX_FADV_DONTNEED);
            } else {
                const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd >= 0) {
                    (void)::posix_fadvise(fd, static_cast<off_t>(begin),
                                          static_cast<off_t>(end - begin), POSIX_FADV_DONTNEED);
                    ::close(fd);
                }
            }
        }
#endif
    }
#endif
}

void MappedFile::advise_dontneed_range(const std::byte* ptr, std::size_t bytes) const noexcept {
    if (size_ == 0) return;
    if (ptr == nullptr) {
        advise_dontneed();
        return;
    }
    if (ptr < data_ || ptr >= data_ + size_) return;
    advise_dontneed(static_cast<std::size_t>(ptr - data_), bytes);
}

std::size_t MappedFile::resident_bytes(std::size_t offset, std::size_t bytes) const noexcept {
    if (data_ == nullptr || size_ == 0 || offset >= size_) return 0;
    const std::size_t len = (bytes == 0 || bytes > size_ - offset) ? (size_ - offset) : bytes;
#if defined(__linux__) || defined(__APPLE__)
    const std::size_t pg = page_size_bytes();
    const std::size_t first_pg = offset / pg;
    const std::size_t last_pg = (offset + len - 1) / pg;
    const std::size_t total_pgs = last_pg - first_pg + 1;
    constexpr std::size_t k_batch = 1024;
#ifdef __linux__
    unsigned char vec[k_batch];
#else
    char vec[k_batch];
#endif
    std::size_t resident_pgs = 0;
    for (std::size_t p = 0; p < total_pgs; p += k_batch) {
        const std::size_t n = std::min(k_batch, total_pgs - p);
        if (::mincore(const_cast<std::byte*>(data_) + (first_pg + p) * pg, n * pg, vec) != 0) {
            break;
        }
        for (std::size_t i = 0; i < n; ++i) {
            resident_pgs += static_cast<std::size_t>(vec[i] & 1u);
        }
    }
    return std::min(resident_pgs * pg, len);
#else
    (void)len;
    return 0;
#endif
}

std::optional<std::size_t> MappedFile::offset_of(const void* ptr,
                                                 std::size_t bytes) const noexcept {
    if (!data_ || size_ == 0 || !ptr) return std::nullopt;
    const auto base = reinterpret_cast<std::uintptr_t>(data_);
    const auto p = reinterpret_cast<std::uintptr_t>(ptr);
    if (p < base) return std::nullopt;
    const std::size_t off = static_cast<std::size_t>(p - base);
    if (off > size_ || bytes > size_ - off) return std::nullopt;
    return off;
}

bool MappedFile::is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept {
    if (!data_ || size_ == 0 || offset_bytes >= size_) return false;
#ifdef _WIN32
    (void)offset_bytes;
    (void)bytes;
    if (!direct_) return false;
    if (size_ < k_cached_probe_min_bytes) return true;
    std::call_once(direct_->cache_once, [&] {
        try {
            const std::size_t probe_off = size_ / 2;
            const std::size_t probe_bytes =
                std::min<std::size_t>(std::size_t{1} << 20, size_ - probe_off);
            std::vector<std::byte> scratch(probe_bytes);
            const auto t0 = std::chrono::steady_clock::now();
            std::memcpy(scratch.data(), data_ + probe_off, probe_bytes);
            volatile std::uint64_t sink = 0;
            std::uint64_t acc = 0;
            for (std::size_t i = 0; i < probe_bytes; i += 4096) {
                acc ^= static_cast<std::uint64_t>(scratch[i]);
            }
            sink = acc;
            (void)sink;
            const auto elapsed_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count());
            direct_->warm_cached = elapsed_ns * (std::size_t{1} << 20) < 250000ULL * probe_bytes;
        } catch (...) {
            direct_->warm_cached = false;
        }
    });
    return direct_->warm_cached;
#elif defined(__linux__)
    const std::size_t len =
        (bytes == 0 || bytes > size_ - offset_bytes) ? (size_ - offset_bytes) : bytes;
    const std::size_t pg = page_size_bytes();
    const std::size_t first_pg = offset_bytes / pg;
    const std::size_t last_pg = (offset_bytes + len - 1) / pg;
    const std::size_t total_pgs = last_pg - first_pg + 1;
    constexpr std::size_t k_samples = 16;
    if (total_pgs <= k_samples) {
        unsigned char vec[k_samples] = {};
        if (::mincore(const_cast<std::byte*>(data_) + first_pg * pg, total_pgs * pg, vec) != 0) {
            return true;
        }
        std::size_t resident = 0;
        for (std::size_t i = 0; i < total_pgs; ++i) resident += (vec[i] & 1u);
        return resident * 2 >= total_pgs;
    }
    std::size_t resident = 0;
    for (std::size_t i = 0; i < k_samples; ++i) {
        const std::size_t p = first_pg + (i * (total_pgs - 1)) / (k_samples - 1);
        unsigned char v = 0;
        if (::mincore(const_cast<std::byte*>(data_) + p * pg, pg, &v) != 0) return true;
        resident += (v & 1u);
    }
    return resident * 2 >= k_samples;
#else
    (void)offset_bytes;
    (void)bytes;
    return true;
#endif
}

std::size_t MappedFile::direct_align_bytes() const noexcept {
    if (!direct_ || size_ == 0 || path_.empty()) return 0;
    std::call_once(direct_->open_once, [&] {
#ifdef _WIN32
        HANDLE h = CreateFileW(path_.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                               OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
                               nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            std::size_t align = detail::k_direct_align_min_bytes;
            FILE_STORAGE_INFO storage{};
            if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage)) &&
                storage.LogicalBytesPerSector > align) {
                const std::size_t sector = static_cast<std::size_t>(storage.LogicalBytesPerSector);
                if (math::is_pow2(sector)) align = sector;
            }
            direct_->direct_handle = h;
            direct_->align_bytes.store(align, std::memory_order_release);
        }
#elif defined(O_DIRECT)
        const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd >= 0) {
            direct_->direct_fd = fd;
            direct_->align_bytes.store(detail::k_direct_align_min_bytes, std::memory_order_release);
        }
#endif
    });
    return direct_->align_bytes.load(std::memory_order_acquire);
}

void MappedFile::read_direct(std::size_t aligned_offset_bytes, void* aligned_dst,
                             std::size_t aligned_bytes) const {
    if (aligned_bytes == 0) return;
    if (!aligned_dst) throw std::invalid_argument("MappedFile::read_direct: null dst");
    if (!data_ || size_ == 0 || aligned_offset_bytes >= size_) {
        throw std::out_of_range("MappedFile::read_direct: offset past end");
    }

    const std::size_t expected = std::min(aligned_bytes, size_ - aligned_offset_bytes);
    auto fallback_copy = [&](std::size_t done) {
        if (done < expected) {
            copy_stream(static_cast<std::byte*>(aligned_dst) + done,
                        data_ + aligned_offset_bytes + done, expected - done);
        }
    };

    const std::size_t align = direct_align_bytes();
    if (align == 0 || (aligned_offset_bytes & (align - 1)) != 0 ||
        (aligned_bytes & (align - 1)) != 0 ||
        (reinterpret_cast<std::uintptr_t>(aligned_dst) & (align - 1)) != 0) {
        fallback_copy(0);
        return;
    }

#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(direct_->direct_handle);
    if (!h || h == INVALID_HANDLE_VALUE) {
        fallback_copy(0);
        return;
    }
    bool invalid_param = false;
    const std::size_t done =
        detail::read_overlapped(h, path_utf8(path_), "NO_BUFFERING", aligned_offset_bytes,
                                aligned_dst, aligned_bytes, expected, align, &invalid_param);
    if (invalid_param) direct_->align_bytes.store(0, std::memory_order_release);
    if (invalid_param || done < expected) fallback_copy(done);
#else
    const int fd = direct_->direct_fd;
    if (fd < 0) {
        fallback_copy(0);
        return;
    }
    const std::size_t max_req = std::size_t{0x7ffff000ULL} & ~(align - 1);
    std::size_t done = 0;
    while (done < expected) {
        const std::size_t req = std::min(aligned_bytes - done, max_req);
        const ssize_t n = ::pread(fd, static_cast<std::byte*>(aligned_dst) + done, req,
                                  static_cast<off_t>(aligned_offset_bytes + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            if (done < expected && (done & (align - 1)) != 0) {
                fallback_copy(done);
                return;
            }
            continue;
        }
        if (n == 0) throw std::runtime_error(path_utf8(path_) + ": unexpected EOF in read_direct");
        if (errno == EINTR) continue;
        if (errno == EINVAL) {
            direct_->align_bytes.store(0, std::memory_order_release);
            fallback_copy(done);
            return;
        }
        throw std::runtime_error(path_utf8(path_) + ": pread O_DIRECT failed: " +
                                 std::generic_category().message(errno));
    }
#endif
}

void MappedFile::read_direct_batch(std::span<const DirectReadOp> ops) const {
    if (ops.empty()) return;
    if (ops.size() == 1) {
        read_direct(ops[0].aligned_offset_bytes, ops[0].aligned_dst, ops[0].aligned_bytes);
        return;
    }
    for (const DirectReadOp& op : ops) {
        if (op.aligned_bytes == 0) continue;
        if (!op.aligned_dst) throw std::invalid_argument("MappedFile::read_direct_batch: null dst");
        if (!data_ || size_ == 0 || op.aligned_offset_bytes >= size_) {
            throw std::out_of_range("MappedFile::read_direct_batch: offset past end");
        }
    }

    auto fallback_all = [&] {
        for (const DirectReadOp& op : ops) {
            read_direct(op.aligned_offset_bytes, op.aligned_dst, op.aligned_bytes);
        }
    };

    const std::size_t align = direct_align_bytes();
    if (align == 0) {
        fallback_all();
        return;
    }

    auto fallback_one = [](const void* ctx, const DirectReadOp& op) {
        static_cast<const MappedFile*>(ctx)->read_direct(op.aligned_offset_bytes, op.aligned_dst,
                                                         op.aligned_bytes);
    };

#ifdef _WIN32
    void* h = direct_->direct_handle;
    if (!h || h == INVALID_HANDLE_VALUE) {
        fallback_all();
        return;
    }
    detail::read_direct_batch_async(h, size_, align, ops, fallback_one, this);
#else
    const int fd = direct_->direct_fd;
    if (fd < 0) {
        fallback_all();
        return;
    }
    detail::read_direct_batch_async(fd, size_, align, ops, fallback_one, this);
#endif
}

bool MappedFile::prefers_file_backed_tail(std::size_t need_bytes) noexcept {
#ifdef _WIN32
    (void)need_bytes;
    return true;
#else
    const HostMemInfo mem = host_mem_info();
    if (mem.total_bytes == 0) return false;
    const std::size_t reserve = std::min(
        mem.total_bytes / 4,
        std::clamp(mem.total_bytes / 8, std::size_t{512} << 20, std::size_t{4} << 30));
    const std::size_t avail = mem.effective_available_bytes();
    return avail <= reserve || need_bytes > avail - reserve;
#endif
}

bool MappedFile::prefers_cached_read() const noexcept {
#if defined(_WIN32) || defined(__linux__)
    return direct_ && size_ > 0 && !path_.empty();
#else
    return false;
#endif
}

bool MappedFile::prefers_cached_read_cold() const noexcept {
#ifdef __linux__
    if (!direct_ || size_ == 0 || path_.empty()) return false;
    std::call_once(direct_->cache_fit_once, [&] {
        const HostMemInfo mem = host_mem_info();
        if (mem.total_bytes == 0) {
            direct_->cold_use_cached = false;
            return;
        }
        const std::size_t headroom =
            std::clamp(mem.total_bytes / 8, std::size_t{2} << 30, std::size_t{8} << 30);
        const std::size_t avail = mem.effective_available_bytes();
        direct_->cold_use_cached = avail > headroom && size_ <= (avail - headroom);
    });
    return direct_->cold_use_cached;
#else
    return false;
#endif
}

void MappedFile::read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const {
    if (bytes == 0) return;
    if (!dst) throw std::invalid_argument("MappedFile::read_cached: null dst");
    if (!data_ || size_ == 0 || offset_bytes > size_ || bytes > size_ - offset_bytes) {
        throw std::out_of_range("MappedFile::read_cached: range past end");
    }
#ifdef _WIN32
    if (direct_ && file_handle_ != nullptr) {
        std::call_once(direct_->cached_open_once, [&] {
            HANDLE h = ReOpenFile(static_cast<HANDLE>(file_handle_), GENERIC_READ,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN);
            if (h != INVALID_HANDLE_VALUE) direct_->cached_handle = h;
        });
        HANDLE h = static_cast<HANDLE>(direct_->cached_handle ? direct_->cached_handle
                                                              : file_handle_);
        if (h && h != INVALID_HANDLE_VALUE) {
            (void)detail::read_overlapped(h, path_utf8(path_), "SEQUENTIAL_SCAN", offset_bytes,
                                          dst, bytes, bytes, 0, nullptr);
            return;
        }
    }
#elif defined(__linux__)
    if (direct_ && !path_.empty()) {
        std::call_once(direct_->cached_open_once, [&] {
            const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                direct_->cached_fd.store(fd, std::memory_order_release);
            }
        });
        const int fd = direct_->cached_fd.load(std::memory_order_acquire);
        if (fd >= 0) {
            auto* out = static_cast<std::byte*>(dst);
            std::size_t rem = bytes;
            std::size_t off = offset_bytes;
            while (rem > 0) {
                const std::size_t want = std::min<std::size_t>(rem, std::size_t{1} << 30);
                const ssize_t got = ::pread(fd, out, want, static_cast<off_t>(off));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error(path_utf8(path_) + ": pread cached failed: " +
                                             std::generic_category().message(errno));
                }
                if (got == 0) {
                    throw std::runtime_error(path_utf8(path_) + ": unexpected EOF in read_cached");
                }
                out += got;
                off += static_cast<std::size_t>(got);
                rem -= static_cast<std::size_t>(got);
            }
            return;
        }
    }
#endif
    copy_stream(dst, data_ + offset_bytes, bytes);
}

}  // namespace seppia::os
