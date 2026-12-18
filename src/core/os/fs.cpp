#include "core/os/direct_io_internal.h"

#include "core/math.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

template <class Out>
Out read_stream(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error(path_utf8(path) + ": cannot open");
    const std::streamoff sz = in.tellg();
    if (sz < 0) throw std::runtime_error(path_utf8(path) + ": cannot determine size");
    Out out(static_cast<std::size_t>(sz), typename Out::value_type{});
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error(path_utf8(path) + ": read failed");
    }
    return out;
}

}  // namespace

namespace detail {

void advise_willneed_ptr(const std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#ifdef _WIN32
    struct WinMemRange {
        PVOID virtual_address;
        SIZE_T number_of_bytes;
    };
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, WinMemRange*, ULONG);
    static const PrefetchFn prefetch_vm = []() noexcept -> PrefetchFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory"))
                   : nullptr;
    }();
    if (prefetch_vm) {
        WinMemRange entry{const_cast<std::byte*>(ptr), bytes};
        (void)prefetch_vm(GetCurrentProcess(), 1, &entry, 0);
    }
#else
    const std::size_t pg = page_size_bytes();
    const auto raw = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t aligned = raw & ~(static_cast<std::uintptr_t>(pg) - 1u);
    const std::size_t len = bytes + static_cast<std::size_t>(raw - aligned);
#ifdef MADV_POPULATE_READ
    if (::madvise(reinterpret_cast<void*>(aligned), len, MADV_POPULATE_READ) == 0) return;
#endif
    (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
#endif
}

}  // namespace detail

struct AsyncPrefaulter::State {
    std::atomic<bool> stop{false};
    std::atomic<bool> finished{false};
    std::atomic<std::size_t> active_workers{0};
    std::atomic<std::size_t> prefaulted_bytes{0};
    std::vector<std::thread> workers;

    ~State() noexcept {
        stop.store(true, std::memory_order_release);
        for (std::thread& t : workers) {
            if (t.joinable()) t.join();
        }
    }
};

AsyncPrefaulter::AsyncPrefaulter() noexcept = default;
AsyncPrefaulter::~AsyncPrefaulter() noexcept { stop(); }
AsyncPrefaulter::AsyncPrefaulter(AsyncPrefaulter&& other) noexcept = default;

AsyncPrefaulter& AsyncPrefaulter::operator=(AsyncPrefaulter&& other) noexcept {
    if (this != &other) {
        stop();
        state_ = std::move(other.state_);
    }
    return *this;
}

void AsyncPrefaulter::stop() noexcept { state_.reset(); }

bool AsyncPrefaulter::active() const noexcept {
    return state_ != nullptr && !state_->finished.load(std::memory_order_acquire) &&
           !state_->stop.load(std::memory_order_acquire);
}

bool AsyncPrefaulter::finished() const noexcept {
    return state_ != nullptr && state_->finished.load(std::memory_order_acquire);
}

std::size_t AsyncPrefaulter::prefaulted_bytes() const noexcept {
    return state_ != nullptr ? state_->prefaulted_bytes.load(std::memory_order_relaxed) : 0;
}

void AsyncPrefaulter::start(std::vector<PrefaultRange> ranges) {
    stop();
    std::vector<PrefaultRange> valid;
    valid.reserve(ranges.size());
    std::size_t total_bytes = 0;
    for (const PrefaultRange& r : ranges) {
        if (r.data != nullptr && r.bytes > 0) {
            valid.push_back(r);
            total_bytes += r.bytes;
        }
    }
    if (valid.empty()) return;

    auto st = std::make_unique<State>();
    constexpr std::size_t k_parallel_min_bytes = std::size_t{256} << 20;
    const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t n_workers =
        total_bytes >= k_parallel_min_bytes ? std::clamp<std::size_t>(hw / 4, 1, 4) : 1;
    const std::size_t pg = page_size_bytes();

    std::vector<std::vector<PrefaultRange>> shards(n_workers);
    const std::size_t stripe_bytes = math::align_up(math::ceil_div(total_bytes, n_workers), pg);
    std::size_t worker_idx = 0;
    std::size_t worker_rem = stripe_bytes;
    for (const PrefaultRange& r : valid) {
        std::size_t off = 0;
        while (off < r.bytes) {
            if (worker_rem == 0 && worker_idx + 1 < n_workers) {
                ++worker_idx;
                worker_rem = stripe_bytes;
            }
            const std::size_t take = (worker_idx + 1 < n_workers)
                                         ? std::min(r.bytes - off, worker_rem)
                                         : (r.bytes - off);
            shards[worker_idx].push_back(PrefaultRange{r.data + off, take});
            off += take;
            worker_rem = take <= worker_rem ? (worker_rem - take) : 0;
        }
    }

    std::size_t launched = 0;
    for (const auto& s : shards) {
        if (!s.empty()) ++launched;
    }
    st->active_workers.store(launched, std::memory_order_release);
    st->workers.reserve(launched);

    State* const raw_st = st.get();
    for (std::size_t w = 0; w < n_workers; ++w) {
        if (shards[w].empty()) continue;
        st->workers.emplace_back([raw_st, pg, work = std::move(shards[w])]() noexcept {
            constexpr std::size_t k_chunk = std::size_t{16} << 20;
            volatile std::uint8_t sink = 0;
            std::uint8_t acc = 0;
            for (const PrefaultRange& r : work) {
                if (raw_st->stop.load(std::memory_order_acquire)) break;
                for (std::size_t off = 0; off < r.bytes; off += k_chunk) {
                    if (raw_st->stop.load(std::memory_order_acquire)) break;
                    const std::size_t len = std::min(k_chunk, r.bytes - off);
                    if (off == 0) detail::advise_willneed_ptr(r.data, len);
                    if (off + len < r.bytes) {
                        const std::size_t next_len = std::min(k_chunk, r.bytes - (off + len));
                        detail::advise_willneed_ptr(r.data + off + len, next_len);
                    }
                    const auto* base = reinterpret_cast<const volatile std::uint8_t*>(r.data + off);
                    std::size_t touched = 0;
                    std::size_t pages_since_check = 0;
                    for (std::size_t p = 0; p < len; p += pg) {
                        acc ^= base[p];
                        touched += std::min(pg, len - p);
                        if (++pages_since_check >= 256) {
                            pages_since_check = 0;
                            raw_st->prefaulted_bytes.fetch_add(touched, std::memory_order_relaxed);
                            touched = 0;
                            if (raw_st->stop.load(std::memory_order_relaxed)) break;
                        }
                    }
                    if (touched > 0) {
                        raw_st->prefaulted_bytes.fetch_add(touched, std::memory_order_relaxed);
                    }
                }
            }
            sink = acc;
            (void)sink;
            if (raw_st->active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
                !raw_st->stop.load(std::memory_order_acquire)) {
                raw_st->finished.store(true, std::memory_order_release);
            }
        });
    }
    state_ = std::move(st);
}

std::vector<std::byte> read_file(const fs::path& path) {
    return read_stream<std::vector<std::byte>>(path);
}

std::string read_text(const fs::path& path) { return read_stream<std::string>(path); }

std::FILE* open_file_write(const fs::path& path) noexcept {
#ifdef _WIN32
    return ::_wfopen(path.c_str(), L"wb");
#else
    return std::fopen(path.c_str(), "wb");
#endif
}

void sync_file(std::FILE* fp, const fs::path& path) {
    if (!fp) throw std::runtime_error(path_utf8(path) + ": null file handle");
#ifdef _WIN32
    const int fd = ::_fileno(fp);
    if (fd < 0 || ::_commit(fd) != 0) throw std::runtime_error(path_utf8(path) + ": _commit failed");
#else
    const int fd = ::fileno(fp);
    if (fd < 0 || ::fsync(fd) != 0) throw std::runtime_error(path_utf8(path) + ": fsync failed");
#endif
}

FileHandle open_readonly(const fs::path& path) {
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("os::open_readonly: cannot open " + path_utf8(path) +
                                 " (win32 error " + std::to_string(GetLastError()) + ")");
    }
    return reinterpret_cast<FileHandle>(h);
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("os::open_readonly: cannot open " + path_utf8(path) + ": " +
                                 std::generic_category().message(errno));
    }
    return static_cast<FileHandle>(fd);
#endif
}

void close_file(FileHandle handle) noexcept {
    if (handle == k_invalid_file) return;
#ifdef _WIN32
    (void)CloseHandle(reinterpret_cast<HANDLE>(handle));
#else
    (void)::close(static_cast<int>(handle));
#endif
}

void pread_all(FileHandle handle, uint64_t offset_bytes, std::size_t size_bytes, std::byte* dst) {
    if (size_bytes == 0) return;
    if (handle == k_invalid_file || dst == nullptr) {
        throw std::invalid_argument("os::pread_all: invalid handle or destination");
    }
#ifdef _WIN32
    void* file = reinterpret_cast<void*>(handle);
    const std::size_t done =
        detail::read_overlapped(file, "os::pread_all", "OVERLAPPED",
                                static_cast<std::size_t>(offset_bytes), dst, size_bytes,
                                size_bytes, 0, nullptr);
    if (done < size_bytes) throw std::runtime_error("os::pread_all: unexpected EOF");
#else
    const int fd = static_cast<int>(handle);
    while (size_bytes > 0) {
        const std::size_t want = std::min<std::size_t>(size_bytes, std::size_t{1} << 30);
        const ssize_t got = ::pread(fd, dst, want, static_cast<off_t>(offset_bytes));
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("os::pread_all: pread failed: ") +
                                     std::generic_category().message(errno));
        }
        if (got == 0) throw std::runtime_error("os::pread_all: unexpected EOF");
        dst += got;
        offset_bytes += static_cast<uint64_t>(got);
        size_bytes -= static_cast<std::size_t>(got);
    }
#endif
}

void atomic_replace(const fs::path& tmp, const fs::path& final_path,
                    bool accept_existing_on_race) {
#ifdef _WIN32
    DWORD err = ERROR_SUCCESS;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (::MoveFileExW(tmp.c_str(), final_path.c_str(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return;
        }
        err = ::GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
        if (attempt + 1 < 4) ::Sleep(static_cast<DWORD>(25 * (attempt + 1)));
    }
    std::error_code ec;
    const bool race_err = err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION ||
                          err == ERROR_ALREADY_EXISTS;
    if (accept_existing_on_race && race_err && fs::is_regular_file(final_path, ec) &&
        fs::file_size(final_path, ec) >= 8 && !ec) {
        fs::remove(tmp, ec);
        return;
    }
    throw std::runtime_error(path_utf8(tmp) + ": MoveFileExW failed (win32 error " +
                             std::to_string(err) + ")");
#else
    (void)accept_existing_on_race;
    std::error_code ec;
    fs::rename(tmp, final_path, ec);
    if (ec) throw std::runtime_error(path_utf8(tmp) + ": rename failed: " + ec.message());
#endif
}

fs::path unique_temp_path(const fs::path& target) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t tag = seq.fetch_add(1, std::memory_order_relaxed);
    fs::path out = target;
    out += ".tmp." + std::to_string(process_id()) + "." + std::to_string(tag);
    return out;
}

DirLock::~DirLock() noexcept { unlock(); }

DirLock::DirLock(DirLock&& other) noexcept
#ifdef _WIN32
    : handle_(std::exchange(other.handle_, nullptr)) {}
#else
    : fd_(std::exchange(other.fd_, -1)) {}
#endif

DirLock& DirLock::operator=(DirLock&& other) noexcept {
    if (this != &other) {
        unlock();
#ifdef _WIN32
        handle_ = std::exchange(other.handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
    }
    return *this;
}

bool DirLock::is_locked() const noexcept {
#ifdef _WIN32
    return handle_ != nullptr;
#else
    return fd_ >= 0;
#endif
}

void DirLock::unlock() noexcept {
#ifdef _WIN32
    if (handle_ != nullptr) {
        (void)ReleaseMutex(static_cast<HANDLE>(handle_));
        (void)CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        (void)::flock(fd_, LOCK_UN);
        (void)::close(fd_);
        fd_ = -1;
    }
#endif
}

std::optional<DirLock> DirLock::acquire(const fs::path& dir, bool blocking) {
    if (dir.empty()) throw std::invalid_argument("os::DirLock: directory path is empty");
#ifdef _WIN32
    std::error_code ec;
    const fs::path canon = fs::weakly_canonical(dir, ec);
    const std::string key = path_utf8(ec ? dir : canon);
    const std::string suffix = hex_u64(math::fnv1a64(key.data(), key.size()));
    std::wstring name = L"Local\\seppia_dir_";
    name.reserve(name.size() + suffix.size());
    for (char c : suffix) name.push_back(static_cast<wchar_t>(c));
    HANDLE h = CreateMutexW(nullptr, FALSE, name.c_str());
    if (h == nullptr) {
        throw std::runtime_error("os::DirLock: CreateMutexW failed (win32 error " +
                                 std::to_string(GetLastError()) + ")");
    }
    const DWORD wait_res = WaitForSingleObject(h, blocking ? INFINITE : 0);
    if (wait_res == WAIT_OBJECT_0 || wait_res == WAIT_ABANDONED) {
        return DirLock(static_cast<void*>(h));
    }
    (void)CloseHandle(h);
    if (!blocking && wait_res == WAIT_TIMEOUT) return std::nullopt;
    throw std::runtime_error("os::DirLock: WaitForSingleObject failed (win32 error " +
                             std::to_string(GetLastError()) + ")");
#else
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("os::DirLock: cannot open directory " + path_utf8(dir) + ": " +
                                 std::generic_category().message(errno));
    }
    const int op = blocking ? LOCK_EX : (LOCK_EX | LOCK_NB);
    for (;;) {
        if (::flock(fd, op) == 0) return DirLock(fd);
        if (errno == EINTR) continue;
        const int err = errno;
        (void)::close(fd);
        if (!blocking && (err == EWOULDBLOCK || err == EAGAIN)) return std::nullopt;
        throw std::runtime_error("os::DirLock: flock failed on " + path_utf8(dir) + ": " +
                                 std::generic_category().message(err));
    }
#endif
}

DirLock DirLock::lock_exclusive(const fs::path& dir) {
    auto lk = acquire(dir, true);
    if (!lk.has_value()) throw std::runtime_error("os::DirLock: failed to acquire lock");
    return std::move(*lk);
}

std::optional<DirLock> DirLock::try_lock_exclusive(const fs::path& dir) {
    return acquire(dir, false);
}

}  // namespace seppia::os
