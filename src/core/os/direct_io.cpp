#include "core/os/direct_io_internal.h"

#include "core/math.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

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
#include <unistd.h>
#if defined(__linux__) && defined(O_DIRECT)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

#ifdef _WIN32
constexpr std::size_t k_max_win_read_bytes = std::size_t{64} << 20;

struct WinBatchEvents {
    std::array<HANDLE, detail::k_direct_batch_max_ops> handles{};

    ~WinBatchEvents() noexcept {
        for (HANDLE ev : handles) {
            if (ev) CloseHandle(ev);
        }
    }

    bool ensure(std::size_t count) noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            if (!handles[i]) {
                handles[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!handles[i]) return false;
            }
        }
        return true;
    }
};

HANDLE thread_overlapped_event() {
    struct ThreadEvent {
        HANDLE handle = nullptr;
        ~ThreadEvent() noexcept {
            if (handle) CloseHandle(handle);
        }
    };
    thread_local ThreadEvent ev{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    if (!ev.handle) ev.handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    return ev.handle;
}

bool is_aligned_direct_op(const DirectReadOp& op, std::size_t align,
                          std::size_t max_bytes) noexcept {
    return op.aligned_bytes > 0 && op.aligned_bytes <= max_bytes &&
           (op.aligned_offset_bytes & (align - 1)) == 0 &&
           (op.aligned_bytes & (align - 1)) == 0 &&
           (reinterpret_cast<std::uintptr_t>(op.aligned_dst) & (align - 1)) == 0;
}
#elif defined(__linux__) && defined(O_DIRECT) && defined(__NR_io_uring_setup) && \
    defined(__NR_io_uring_enter)
std::atomic<bool> g_uring_disabled{false};

bool is_aligned_direct_op(const DirectReadOp& op, std::size_t align,
                          std::size_t max_bytes) noexcept {
    return op.aligned_bytes > 0 && op.aligned_bytes <= max_bytes &&
           (op.aligned_offset_bytes & (align - 1)) == 0 &&
           (op.aligned_bytes & (align - 1)) == 0 &&
           (reinterpret_cast<std::uintptr_t>(op.aligned_dst) & (align - 1)) == 0;
}

template <class T>
T* ring_ptr(void* base, uint32_t off_bytes) noexcept {
    return reinterpret_cast<T*>(static_cast<std::byte*>(base) + off_bytes);
}

struct DirectUring {
    int ring_fd = -1;
    void* sq_ring = nullptr;
    std::size_t sq_ring_bytes = 0;
    void* cq_ring = nullptr;
    std::size_t cq_ring_bytes = 0;
    struct io_uring_sqe* sqes = nullptr;
    std::size_t sqes_bytes = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_ring_mask = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_ring_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;
    uint32_t max_batch = 0;
    bool attempted = false;

    DirectUring() noexcept = default;
    ~DirectUring() noexcept { close(); }
    DirectUring(const DirectUring&) = delete;
    DirectUring& operator=(const DirectUring&) = delete;

    void close() noexcept {
        if (sqes != nullptr) {
            ::munmap(sqes, sqes_bytes);
            sqes = nullptr;
        }
        if (cq_ring != nullptr && cq_ring != sq_ring) {
            ::munmap(cq_ring, cq_ring_bytes);
        }
        cq_ring = nullptr;
        if (sq_ring != nullptr) {
            ::munmap(sq_ring, sq_ring_bytes);
            sq_ring = nullptr;
        }
        if (ring_fd >= 0) {
            ::close(ring_fd);
            ring_fd = -1;
        }
        sq_head = nullptr;
        sq_tail = nullptr;
        sq_ring_mask = nullptr;
        sq_array = nullptr;
        cq_head = nullptr;
        cq_tail = nullptr;
        cq_ring_mask = nullptr;
        cqes = nullptr;
        sq_ring_bytes = 0;
        cq_ring_bytes = 0;
        sqes_bytes = 0;
        max_batch = 0;
    }

    bool ensure_open() noexcept {
        if (ring_fd >= 0) return true;
        if (attempted || g_uring_disabled.load(std::memory_order_acquire)) return false;
        attempted = true;

        struct io_uring_params params{};
        const long fd = ::syscall(__NR_io_uring_setup,
                                  static_cast<unsigned int>(detail::k_direct_batch_max_ops),
                                  &params);
        if (fd < 0) {
            if (errno == ENOSYS || errno == EPERM || errno == EACCES) {
                g_uring_disabled.store(true, std::memory_order_release);
            }
            return false;
        }
        if (params.sq_entries == 0 || params.cq_entries == 0) {
            ::close(static_cast<int>(fd));
            return false;
        }
        ring_fd = static_cast<int>(fd);

        sq_ring_bytes = static_cast<std::size_t>(params.sq_off.array) +
                        static_cast<std::size_t>(params.sq_entries) * sizeof(uint32_t);
        cq_ring_bytes = static_cast<std::size_t>(params.cq_off.cqes) +
                        static_cast<std::size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);
        const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap) {
            sq_ring_bytes = std::max(sq_ring_bytes, cq_ring_bytes);
            cq_ring_bytes = sq_ring_bytes;
        }
        sq_ring = ::mmap(nullptr, sq_ring_bytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring == MAP_FAILED) {
            sq_ring = nullptr;
            close();
            return false;
        }
        if (single_mmap) {
            cq_ring = sq_ring;
        } else {
            cq_ring = ::mmap(nullptr, cq_ring_bytes, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring == MAP_FAILED) {
                cq_ring = nullptr;
                close();
                return false;
            }
        }
        sqes_bytes = static_cast<std::size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
        void* sqe_map = ::mmap(nullptr, sqes_bytes, PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) {
            close();
            return false;
        }
        sqes = static_cast<struct io_uring_sqe*>(sqe_map);
        sq_head = ring_ptr<uint32_t>(sq_ring, params.sq_off.head);
        sq_tail = ring_ptr<uint32_t>(sq_ring, params.sq_off.tail);
        sq_ring_mask = ring_ptr<uint32_t>(sq_ring, params.sq_off.ring_mask);
        sq_array = ring_ptr<uint32_t>(sq_ring, params.sq_off.array);
        cq_head = ring_ptr<uint32_t>(cq_ring, params.cq_off.head);
        cq_tail = ring_ptr<uint32_t>(cq_ring, params.cq_off.tail);
        cq_ring_mask = ring_ptr<uint32_t>(cq_ring, params.cq_off.ring_mask);
        cqes = ring_ptr<struct io_uring_cqe>(cq_ring, params.cq_off.cqes);
        max_batch = std::min(params.sq_entries, params.cq_entries);
        return true;
    }

    bool submit_chunk(int fd, std::size_t file_size, std::span<const DirectReadOp> batch,
                      std::span<bool> ok_out) noexcept {
        const uint32_t count = static_cast<uint32_t>(batch.size());
        const uint32_t sq_mask = *sq_ring_mask;
        const uint32_t cq_mask = *cq_ring_mask;
        uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t idx = tail & sq_mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_READ;
            sqe.fd = fd;
            sqe.off = static_cast<uint64_t>(batch[i].aligned_offset_bytes);
            sqe.addr = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(batch[i].aligned_dst));
            sqe.len = static_cast<uint32_t>(batch[i].aligned_bytes);
            sqe.user_data = static_cast<uint64_t>(i);
            sq_array[idx] = idx;
            ok_out[i] = false;
            ++tail;
        }
        // Release barrier publishes SQEs and sq_array before kernel reads sq_tail.
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

        uint32_t to_submit = count;
        uint32_t completed = 0;
        int transient_retries = 0;
        while (completed < count) {
            const uint32_t min_complete = count - completed;
            const long ret = ::syscall(__NR_io_uring_enter, static_cast<unsigned int>(ring_fd),
                                       to_submit, min_complete,
                                       static_cast<unsigned int>(IORING_ENTER_GETEVENTS), nullptr,
                                       std::size_t{0});
            const int err = ret < 0 ? errno : 0;
            if (ret < 0 && err != EINTR && err != EAGAIN && err != EBUSY) {
                close();
                return false;
            }
            const uint32_t sq_h = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            to_submit = tail - sq_h;

            uint32_t c_head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            // Acquire barrier pairs with kernel CQE writes before reading cqes.
            const uint32_t c_tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            const uint32_t prev_completed = completed;
            while (c_head != c_tail) {
                const struct io_uring_cqe& cqe = cqes[c_head & cq_mask];
                const uint64_t ud = cqe.user_data;
                if (ud < count) {
                    const std::size_t expected = std::min(
                        batch[ud].aligned_bytes, file_size - batch[ud].aligned_offset_bytes);
                    if (cqe.res >= 0 && static_cast<std::size_t>(cqe.res) >= expected) {
                        ok_out[ud] = true;
                    }
                }
                ++c_head;
                ++completed;
            }
            __atomic_store_n(cq_head, c_head, __ATOMIC_RELEASE);

            if (ret >= 0 || completed > prev_completed) {
                transient_retries = 0;
            } else if (err != EINTR && ++transient_retries > 64) {
                close();
                return false;
            }
        }
        return true;
    }
};
#endif

}  // namespace

namespace detail {

#ifdef _WIN32
std::size_t read_overlapped(void* handle, const std::string& label, const char* tag,
                            std::size_t offset_bytes, void* dst, std::size_t req_bytes,
                            std::size_t expected_bytes, std::size_t align,
                            bool* invalid_param_out) {
    HANDLE h = static_cast<HANDLE>(handle);
    HANDLE ev = thread_overlapped_event();
    if (!ev) throw std::runtime_error(label + ": CreateEventW failed");
    std::size_t done = 0;
    while (done < expected_bytes) {
        const std::size_t req = std::min(req_bytes - done, k_max_win_read_bytes);
        ResetEvent(ev);
        OVERLAPPED ov{};
        const std::uint64_t pos = static_cast<std::uint64_t>(offset_bytes + done);
        ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        ov.hEvent = ev;
        DWORD got = 0;
        // Win32 async OVERLAPPED: lpNumberOfBytesRead must be nullptr (UB on pending I/O).
        const BOOL ok = ReadFile(h, static_cast<std::byte*>(dst) + done, static_cast<DWORD>(req),
                                 nullptr, &ov);
        DWORD err = ok ? ERROR_SUCCESS : GetLastError();
        if (ok || err == ERROR_IO_PENDING) {
            err = GetOverlappedResult(h, &ov, &got, TRUE) ? ERROR_SUCCESS : GetLastError();
        }
        if (err != ERROR_SUCCESS) {
            if (err == ERROR_HANDLE_EOF && done + got >= expected_bytes) {
                done += got;
                break;
            }
            if (err == ERROR_INVALID_PARAMETER && invalid_param_out) {
                *invalid_param_out = true;
                return done;
            }
            throw std::runtime_error(label + ": ReadFile " + tag + " failed (win32 error " +
                                     std::to_string(err) + ")");
        }
        if (got == 0) throw std::runtime_error(label + ": unexpected short read in " + tag);
        done += got;
        if (align > 0 && done < expected_bytes && (done & (align - 1)) != 0) return done;
    }
    return done;
}

void read_direct_batch_async(void* handle, std::size_t file_size, std::size_t align,
                             std::span<const DirectReadOp> ops, DirectFallbackFn fallback,
                             const void* ctx) {
    static_assert(k_direct_batch_max_ops <= MAXIMUM_WAIT_OBJECTS);
    HANDLE h = static_cast<HANDLE>(handle);
    thread_local WinBatchEvents events;
    const std::size_t chunk_cap = std::min<std::size_t>(k_direct_batch_max_ops, ops.size());
    if (!events.ensure(chunk_cap)) {
        for (const DirectReadOp& op : ops) fallback(ctx, op);
        return;
    }
    for (std::size_t base = 0; base < ops.size(); base += k_direct_batch_max_ops) {
        const std::size_t n = std::min<std::size_t>(k_direct_batch_max_ops, ops.size() - base);
        std::array<OVERLAPPED, k_direct_batch_max_ops> ovs{};
        std::array<HANDLE, k_direct_batch_max_ops> wait_handles{};
        std::array<std::size_t, k_direct_batch_max_ops> pending_slot{};
        std::array<bool, k_direct_batch_max_ops> ok_mask{};
        std::size_t pending = 0;

        for (std::size_t i = 0; i < n; ++i) {
            const DirectReadOp& op = ops[base + i];
            if (op.aligned_bytes == 0) {
                ok_mask[i] = true;
                continue;
            }
            if (!is_aligned_direct_op(op, align, k_max_win_read_bytes)) continue;
            HANDLE ev = events.handles[i];
            if (!ResetEvent(ev)) continue;
            const std::uint64_t pos = static_cast<std::uint64_t>(op.aligned_offset_bytes);
            ovs[i].Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
            ovs[i].OffsetHigh = static_cast<DWORD>(pos >> 32);
            ovs[i].hEvent = ev;
            // Win32 async OVERLAPPED: lpNumberOfBytesRead must be nullptr (UB on pending I/O).
            const BOOL ok = ReadFile(h, op.aligned_dst, static_cast<DWORD>(op.aligned_bytes),
                                     nullptr, &ovs[i]);
            const DWORD err = ok ? ERROR_SUCCESS : GetLastError();
            if (ok || err == ERROR_IO_PENDING) {
                wait_handles[pending] = ev;
                pending_slot[pending] = i;
                ++pending;
            }
        }
        if (pending > 0) {
            const DWORD wait_rc = WaitForMultipleObjects(static_cast<DWORD>(pending),
                                                         wait_handles.data(), TRUE, INFINITE);
            if (wait_rc == WAIT_FAILED) {
                for (std::size_t p = 0; p < pending; ++p) {
                    (void)CancelIoEx(h, &ovs[pending_slot[p]]);
                }
            }
            for (std::size_t p = 0; p < pending; ++p) {
                const std::size_t slot = pending_slot[p];
                const DirectReadOp& op = ops[base + slot];
                const std::size_t expected =
                    std::min(op.aligned_bytes, file_size - op.aligned_offset_bytes);
                DWORD got = 0;
                const BOOL res = GetOverlappedResult(h, &ovs[slot], &got, TRUE);
                const DWORD err = res ? ERROR_SUCCESS : GetLastError();
                if ((err == ERROR_SUCCESS || err == ERROR_HANDLE_EOF) &&
                    static_cast<std::size_t>(got) >= expected) {
                    ok_mask[slot] = true;
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (!ok_mask[i]) fallback(ctx, ops[base + i]);
        }
    }
}
#elif defined(__linux__) && defined(O_DIRECT) && defined(__NR_io_uring_setup) && \
    defined(__NR_io_uring_enter)
void read_direct_batch_async(int fd, std::size_t file_size, std::size_t align,
                             std::span<const DirectReadOp> ops, DirectFallbackFn fallback,
                             const void* ctx) {
    thread_local DirectUring uring;
    if (!uring.ensure_open()) {
        for (const DirectReadOp& op : ops) fallback(ctx, op);
        return;
    }
    const std::size_t max_req = std::size_t{0x7ffff000ULL} & ~(align - 1);
    const std::size_t max_chunk = std::min<std::size_t>(k_direct_batch_max_ops, uring.max_batch);
    std::array<DirectReadOp, k_direct_batch_max_ops> chunk{};
    std::array<bool, k_direct_batch_max_ops> ok_mask{};

    std::size_t idx = 0;
    while (idx < ops.size()) {
        std::size_t n_chunk = 0;
        while (idx < ops.size() && n_chunk < max_chunk) {
            const DirectReadOp& op = ops[idx++];
            if (op.aligned_bytes == 0) continue;
            if (!is_aligned_direct_op(op, align, max_req)) {
                fallback(ctx, op);
                continue;
            }
            chunk[n_chunk++] = op;
        }
        if (n_chunk == 0) continue;
        if (!uring.submit_chunk(fd, file_size, std::span<const DirectReadOp>(chunk.data(), n_chunk),
                                std::span<bool>(ok_mask.data(), n_chunk))) {
            for (std::size_t k = 0; k < n_chunk; ++k) fallback(ctx, chunk[k]);
            for (std::size_t i = idx; i < ops.size(); ++i) fallback(ctx, ops[i]);
            return;
        }
        for (std::size_t k = 0; k < n_chunk; ++k) {
            if (!ok_mask[k]) fallback(ctx, chunk[k]);
        }
    }
}
#else
void read_direct_batch_async(int fd, std::size_t file_size, std::size_t align,
                             std::span<const DirectReadOp> ops, DirectFallbackFn fallback,
                             const void* ctx) {
    (void)fd;
    (void)file_size;
    (void)align;
    for (const DirectReadOp& op : ops) fallback(ctx, op);
}
#endif

}  // namespace detail

DirectWriter::DirectWriter(const fs::path& path, std::size_t preallocate_bytes) : path_(path) {
    if (preallocate_bytes == 0 || (preallocate_bytes & (k_align_bytes - 1)) != 0) {
        throw std::invalid_argument(
            "DirectWriter: preallocate_bytes must be a positive 4096B multiple");
    }
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING, nullptr);
    const bool direct = (h != INVALID_HANDLE_VALUE);
    if (!direct && GetLastError() == ERROR_INVALID_PARAMETER) {
        h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("DirectWriter: cannot create " + path_utf8(path) +
                                 " (win32 error " + std::to_string(GetLastError()) + ")");
    }
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(preallocate_bytes);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
        const DWORD err = GetLastError();
        CloseHandle(h);
        throw std::runtime_error("DirectWriter: resize failed for " + path_utf8(path) +
                                 " (win32 error " + std::to_string(err) + ")");
    }
    handle_ = h;
    is_direct_.store(direct, std::memory_order_release);
#else
    int fd = -1;
#ifdef __linux__
    fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC | O_DIRECT, 0600);
    if (fd >= 0) {
        is_direct_.store(true, std::memory_order_release);
    } else if (errno == EINVAL || errno == EOPNOTSUPP) {
        fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0600);
        is_direct_.store(false, std::memory_order_release);
    }
#else
    fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0600);
    is_direct_.store(false, std::memory_order_release);
#endif
    if (fd < 0) {
        throw std::runtime_error("DirectWriter: cannot create " + path_utf8(path) + ": " +
                                 std::generic_category().message(errno));
    }
    if (::ftruncate(fd, static_cast<off_t>(preallocate_bytes)) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("DirectWriter: ftruncate failed for " + path_utf8(path) + ": " +
                                 std::generic_category().message(err));
    }
    fd_ = fd;
#endif
}

DirectWriter::~DirectWriter() noexcept { close(); }

DirectWriter::DirectWriter(DirectWriter&& other) noexcept
    : path_(std::move(other.path_)),
#ifdef _WIN32
      handle_(std::exchange(other.handle_, nullptr)),
#else
      fd_(std::exchange(other.fd_, -1)),
#endif
      is_direct_(other.is_direct_.exchange(false, std::memory_order_acq_rel)) {}

DirectWriter& DirectWriter::operator=(DirectWriter&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
#ifdef _WIN32
        handle_ = std::exchange(other.handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
        is_direct_.store(other.is_direct_.exchange(false, std::memory_order_acq_rel),
                         std::memory_order_release);
    }
    return *this;
}

void DirectWriter::truncate_and_close(std::size_t exact_bytes) {
#ifdef _WIN32
    if (handle_ == nullptr) return;
    close();
    HANDLE h = CreateFileW(path_.c_str(), GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("DirectWriter::truncate_and_close: cannot reopen " +
                                 path_utf8(path_) + " (win32 error " +
                                 std::to_string(GetLastError()) + ")");
    }
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(exact_bytes);
    const bool ok =
        SetFilePointerEx(h, li, nullptr, FILE_BEGIN) != 0 && SetEndOfFile(h) != 0;
    const DWORD err = ok ? ERROR_SUCCESS : GetLastError();
    (void)CloseHandle(h);
    if (!ok) {
        throw std::runtime_error("DirectWriter::truncate_and_close: SetEndOfFile failed for " +
                                 path_utf8(path_) + " (win32 error " + std::to_string(err) + ")");
    }
#else
    if (fd_ < 0) return;
    const int fd = fd_;
    fd_ = -1;
    is_direct_.store(false, std::memory_order_release);
    const bool ok = (::ftruncate(fd, static_cast<off_t>(exact_bytes)) == 0);
    const int err = ok ? 0 : errno;
    (void)::close(fd);
    if (!ok) {
        throw std::runtime_error("DirectWriter::truncate_and_close: ftruncate failed for " +
                                 path_utf8(path_) + ": " +
                                 std::generic_category().message(err));
    }
#endif
}

void DirectWriter::close() noexcept {
#ifdef _WIN32
    if (handle_ != nullptr) {
        (void)CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    is_direct_.store(false, std::memory_order_release);
}

void DirectWriter::pwrite_aligned(std::size_t aligned_offset, const void* aligned_buf,
                                  std::size_t aligned_bytes) {
    if (aligned_bytes == 0) return;
    const auto* p = static_cast<const std::byte*>(aligned_buf);
#ifdef _WIN32
    std::size_t done = 0;
    while (done < aligned_bytes) {
        const DWORD req = static_cast<DWORD>(
            std::min<std::size_t>(aligned_bytes - done, std::size_t{64} << 20));
        OVERLAPPED ov{};
        const std::uint64_t pos = static_cast<std::uint64_t>(aligned_offset + done);
        ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD wrote = 0;
        if (!WriteFile(static_cast<HANDLE>(handle_), p + done, req, &wrote, &ov) || wrote == 0) {
            throw std::runtime_error("DirectWriter: write failed for " + path_utf8(path_) +
                                     " (win32 error " + std::to_string(GetLastError()) + ")");
        }
        done += wrote;
    }
#else
    constexpr std::size_t k_max_req = std::size_t{64} << 20;
    std::size_t done = 0;
    while (done < aligned_bytes) {
        const std::size_t req = std::min(aligned_bytes - done, k_max_req);
        const ssize_t n = ::pwrite(fd_, p + done, req, static_cast<off_t>(aligned_offset + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
#ifdef __linux__
        if (n < 0 && errno == EINVAL && is_direct_.exchange(false, std::memory_order_acq_rel)) {
            const int flags = ::fcntl(fd_, F_GETFL);
            if (flags >= 0) (void)::fcntl(fd_, F_SETFL, flags & ~O_DIRECT);
            continue;
        }
#endif
        const int err = n < 0 ? errno : EIO;
        throw std::runtime_error("DirectWriter: pwrite failed for " + path_utf8(path_) + ": " +
                                 std::generic_category().message(err));
    }
#endif
}

void DirectWriter::write_at(std::size_t aligned_offset, const void* src, std::size_t bytes) {
    if (bytes == 0) return;
    if (!src) throw std::invalid_argument("DirectWriter::write_at: null src");
    if ((aligned_offset & (k_align_bytes - 1)) != 0) {
        throw std::invalid_argument("DirectWriter::write_at: offset must be 4096B aligned");
    }
    const auto* p = static_cast<const std::byte*>(src);
    const bool src_aligned = (reinterpret_cast<std::uintptr_t>(p) & (k_align_bytes - 1)) == 0;
    if (src_aligned || !is_direct_.load(std::memory_order_acquire)) {
        const std::size_t full = bytes & ~(k_align_bytes - 1);
        if (full > 0) pwrite_aligned(aligned_offset, p, full);
        const std::size_t rem = bytes - full;
        if (rem > 0) {
            alignas(k_align_bytes) std::byte tail[k_align_bytes]{};
            std::memcpy(tail, p + full, rem);
            pwrite_aligned(aligned_offset + full, tail, k_align_bytes);
        }
        return;
    }
    constexpr std::size_t k_bounce = std::size_t{4} << 20;
    const std::size_t buf_bytes = std::min(math::align_up(bytes, k_align_bytes), k_bounce);
    auto* bounce = static_cast<std::byte*>(alloc_host(buf_bytes));
    struct FreeGuard {
        std::byte* ptr;
        std::size_t n;
        ~FreeGuard() noexcept { free_host(ptr, n); }
    } guard{bounce, buf_bytes};
    for (std::size_t off = 0; off < bytes; off += buf_bytes) {
        const std::size_t chunk = std::min(buf_bytes, bytes - off);
        const std::size_t aligned_chunk = math::align_up(chunk, k_align_bytes);
        std::memcpy(bounce, p + off, chunk);
        if (aligned_chunk > chunk) std::memset(bounce + chunk, 0, aligned_chunk - chunk);
        pwrite_aligned(aligned_offset + off, bounce, aligned_chunk);
    }
}

void DirectWriter::flush_range(std::size_t aligned_offset, std::size_t aligned_bytes) noexcept {
    if (is_direct_.load(std::memory_order_acquire) || aligned_bytes == 0) return;
#ifdef _WIN32
    (void)aligned_offset;
    trim_working_set(std::size_t{256} << 20);
#elif defined(__linux__)
    if (fd_ >= 0) {
        (void)::sync_file_range(fd_, static_cast<off64_t>(aligned_offset),
                                static_cast<off64_t>(aligned_bytes),
                                SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
        (void)::posix_fadvise(fd_, static_cast<off_t>(aligned_offset),
                              static_cast<off_t>(aligned_bytes), POSIX_FADV_DONTNEED);
    }
#else
    (void)aligned_offset;
#endif
}

}  // namespace seppia::os
