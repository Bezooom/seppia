#pragma once

#include "seppia/types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

namespace seppia::os {

#ifdef _WIN32
inline constexpr bool k_is_windows = true;
#else
inline constexpr bool k_is_windows = false;
#endif

using FileHandle = std::intptr_t;
inline constexpr FileHandle k_invalid_file = -1;

using seppia::HostMemInfo;

using SocketHandle = std::intptr_t;
inline constexpr SocketHandle k_invalid_socket = -1;

enum class NetEventMask : uint8_t {
    none = 0,
    readable = 1,
    writable = 2,
    hangup = 4,
    error = 8,
};

constexpr NetEventMask operator|(NetEventMask a, NetEventMask b) noexcept {
    return static_cast<NetEventMask>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

constexpr NetEventMask operator&(NetEventMask a, NetEventMask b) noexcept {
    return static_cast<NetEventMask>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

constexpr bool has_mask(NetEventMask value, NetEventMask bit) noexcept {
    return (static_cast<uint8_t>(value) & static_cast<uint8_t>(bit)) != 0;
}

struct NetEvent {
    SocketHandle fd = k_invalid_socket;
    uint64_t tag = 0;
    NetEventMask mask = NetEventMask::none;
};

struct ResolvedAddr {
    bool is_ipv6 = false;
    std::array<uint8_t, 16> bytes{};
    std::string literal;
};

SocketHandle listen_tcp(std::string_view host, int port, int backlog, int& bound_port_out);
SocketHandle accept_nonblock(SocketHandle listen_fd);
int64_t recv_nonblock(SocketHandle fd, std::span<std::byte> dst, bool& would_block);
int64_t send_nonblock(SocketHandle fd, std::span<const std::byte> src, bool& would_block);
void close_socket(SocketHandle fd) noexcept;
void set_tcp_options(SocketHandle fd, int keepalive_idle_s = 10, int keepalive_interval_s = 3,
                     int keepalive_probes = 3, int user_timeout_ms = 15000) noexcept;
std::optional<ResolvedAddr> parse_ip_literal(std::string_view text) noexcept;
std::vector<ResolvedAddr> resolve_host(std::string_view host, uint16_t port);
bool wait_socket(SocketHandle fd, bool want_read, bool want_write, int timeout_ms) noexcept;
SocketHandle connect_tcp_ip(std::string_view ip_literal, uint16_t port, int timeout_ms);
int recommended_reactor_shards() noexcept;

class TlsStream {
  public:
    TlsStream() noexcept;
    ~TlsStream() noexcept;

    TlsStream(const TlsStream&) = delete;
    TlsStream& operator=(const TlsStream&) = delete;
    TlsStream(TlsStream&& other) noexcept;
    TlsStream& operator=(TlsStream&& other) noexcept;

    static TlsStream connect(SocketHandle fd, std::string_view server_name, bool is_ip_host,
                             int timeout_ms);

    void write_all(std::span<const std::byte> data, int timeout_ms);
    int64_t read_some(std::span<std::byte> dst, int timeout_ms);
    void close() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class NetReactor {
  public:
    NetReactor();
    ~NetReactor() noexcept;

    NetReactor(const NetReactor&) = delete;
    NetReactor& operator=(const NetReactor&) = delete;
    NetReactor(NetReactor&& other) noexcept;
    NetReactor& operator=(NetReactor&& other) noexcept;

    bool add(SocketHandle fd, uint64_t tag, NetEventMask mask);
    bool modify(SocketHandle fd, uint64_t tag, NetEventMask mask);
    void remove(SocketHandle fd) noexcept;
    int wait(std::span<NetEvent> out, int timeout_ms);
    void wake() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class SignalWaiter {
  public:
    SignalWaiter();
    ~SignalWaiter() noexcept;

    SignalWaiter(const SignalWaiter&) = delete;
    SignalWaiter& operator=(const SignalWaiter&) = delete;
    SignalWaiter(SignalWaiter&& other) noexcept;
    SignalWaiter& operator=(SignalWaiter&& other) noexcept;

    bool wait(int timeout_ms) noexcept;
    bool is_signaled() const noexcept;
    void trigger() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool supports_vmm_ram_parking() noexcept;

struct DirectReadOp {
    std::size_t aligned_offset_bytes = 0;
    void* aligned_dst = nullptr;
    std::size_t aligned_bytes = 0;
};

class MappedFile {
  public:
    MappedFile() noexcept;
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile() noexcept;

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    const std::byte* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    const std::filesystem::path& path() const noexcept { return path_; }

    void advise_sequential() const noexcept;
    void advise_random(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_willneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
    void advise_dontneed_range(const std::byte* ptr, std::size_t bytes = 0) const noexcept;
    std::size_t resident_bytes(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;

    std::optional<std::size_t> offset_of(const void* ptr, std::size_t bytes) const noexcept;
    bool is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept;
    static bool prefers_file_backed_tail(std::size_t need_bytes) noexcept;
    bool prefers_cached_read() const noexcept;
    bool prefers_cached_read_cold() const noexcept;
    std::size_t direct_align_bytes() const noexcept;
    void read_direct(std::size_t aligned_offset_bytes, void* aligned_dst,
                     std::size_t aligned_bytes) const;
    void read_direct_batch(std::span<const DirectReadOp> ops) const;
    void read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const;

  private:
    struct DirectState;
    void close() noexcept;

    std::filesystem::path path_;
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#endif
    std::unique_ptr<DirectState> direct_;
};

class DirectWriter {
  public:
    static constexpr std::size_t k_align_bytes = 4096;

    DirectWriter() noexcept = default;
    DirectWriter(const std::filesystem::path& path, std::size_t preallocate_bytes);
    ~DirectWriter() noexcept;

    DirectWriter(const DirectWriter&) = delete;
    DirectWriter& operator=(const DirectWriter&) = delete;
    DirectWriter(DirectWriter&& other) noexcept;
    DirectWriter& operator=(DirectWriter&& other) noexcept;

    void write_at(std::size_t aligned_offset, const void* src, std::size_t bytes);
    void flush_range(std::size_t aligned_offset, std::size_t aligned_bytes) noexcept;
    void truncate_and_close(std::size_t exact_bytes);
    void close() noexcept;
    bool is_direct() const noexcept { return is_direct_.load(std::memory_order_acquire); }

  private:
    void pwrite_aligned(std::size_t aligned_offset, const void* aligned_buf,
                        std::size_t aligned_bytes);

    std::filesystem::path path_;
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    std::atomic<bool> is_direct_{false};
};

struct PrefaultRange {
    const std::byte* data = nullptr;
    std::size_t bytes = 0;
};

class AsyncPrefaulter {
  public:
    AsyncPrefaulter() noexcept;
    ~AsyncPrefaulter() noexcept;

    AsyncPrefaulter(const AsyncPrefaulter&) = delete;
    AsyncPrefaulter& operator=(const AsyncPrefaulter&) = delete;
    AsyncPrefaulter(AsyncPrefaulter&& other) noexcept;
    AsyncPrefaulter& operator=(AsyncPrefaulter&& other) noexcept;

    void start(std::vector<PrefaultRange> ranges);
    void stop() noexcept;
    bool active() const noexcept;
    bool finished() const noexcept;
    std::size_t prefaulted_bytes() const noexcept;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

std::vector<std::byte> read_file(const std::filesystem::path& path);
std::string read_text(const std::filesystem::path& path);

std::FILE* open_file_write(const std::filesystem::path& path) noexcept;
void sync_file(std::FILE* fp, const std::filesystem::path& path);

FileHandle open_readonly(const std::filesystem::path& path);
void close_file(FileHandle handle) noexcept;
void pread_all(FileHandle handle, uint64_t offset_bytes, std::size_t size_bytes, std::byte* dst);

void atomic_replace(const std::filesystem::path& tmp, const std::filesystem::path& final_path,
                    bool accept_existing_on_race = false);

class DirLock {
  public:
    DirLock() noexcept = default;
    ~DirLock() noexcept;

    DirLock(const DirLock&) = delete;
    DirLock& operator=(const DirLock&) = delete;
    DirLock(DirLock&& other) noexcept;
    DirLock& operator=(DirLock&& other) noexcept;

    static DirLock lock_exclusive(const std::filesystem::path& dir);
    static std::optional<DirLock> try_lock_exclusive(const std::filesystem::path& dir);

    void unlock() noexcept;
    bool is_locked() const noexcept;

  private:
#ifdef _WIN32
    explicit DirLock(void* handle) noexcept : handle_(handle) {}
    void* handle_ = nullptr;
#else
    explicit DirLock(int fd) noexcept : fd_(fd) {}
    int fd_ = -1;
#endif
    static std::optional<DirLock> acquire(const std::filesystem::path& dir, bool blocking);
};

void* open_library(std::initializer_list<const char*> names) noexcept;
void* library_symbol(void* lib, const char* symbol) noexcept;
void* open_cuda_driver_library() noexcept;
void* load_nvml_library() noexcept;

void* alloc_aligned(std::size_t bytes, std::size_t align_bytes = 64);
void free_aligned(void* ptr) noexcept;

void* alloc_host(std::size_t bytes);
void* alloc_host_huge(std::size_t bytes);
void free_host(void* ptr, std::size_t bytes) noexcept;
void* reserve_host(std::size_t bytes);
void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes);
void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept;
void release_host(void* ptr, std::size_t bytes) noexcept;
void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept;

void prefetch_read(const void* ptr) noexcept;
std::size_t page_size_bytes() noexcept;

HostMemInfo host_mem_info() noexcept;
std::size_t host_pin_limit_bytes() noexcept;
bool has_host_pin_limit_override() noexcept;
std::size_t host_pin_headroom_bytes() noexcept;
void trim_working_set(std::size_t min_reclaimable_bytes = 0) noexcept;
void trim_heap() noexcept;

namespace detail {

struct CgroupMemCap {
    std::size_t limit_bytes = std::numeric_limits<std::size_t>::max();
    std::size_t available_bytes = std::numeric_limits<std::size_t>::max();
};

CgroupMemCap read_cgroup_mem(const std::filesystem::path& proc_cgroup_path,
                             const std::filesystem::path& cgroup_root) noexcept;
CgroupMemCap read_cgroup_v1_mem(
    const std::filesystem::path& proc_cgroup_path, const std::filesystem::path& cgroup_root,
    std::size_t host_total_bytes = std::numeric_limits<std::size_t>::max()) noexcept;
HostMemInfo clamp_cgroup_mem(HostMemInfo info, const CgroupMemCap& cg) noexcept;

inline constexpr std::size_t k_pagefile_reserve_bytes = std::size_t{4} << 30;

struct Pagefile {
    std::size_t size_bytes = 0;
    std::size_t max_bytes = 0;
    std::size_t drive_free_bytes = 0;
    wchar_t drive = 0;
};

std::optional<wchar_t> pagefile_drive(std::wstring_view nt_path) noexcept;
std::size_t pagefile_growth_bytes(std::span<const Pagefile> files) noexcept;

}  // namespace detail

bool within_pin_limit(std::size_t bytes) noexcept;
bool has_ram_headroom(std::size_t bytes, std::size_t headroom_bytes) noexcept;

inline constexpr std::size_t k_max_checkpoint_shards = 4096;

struct FdLimitInfo {
    uint64_t soft_limit = 0;
    uint64_t open_fds = 0;
    uint64_t max_map_count = 0;
    uint64_t current_map_count = 0;

    uint64_t fd_headroom() const noexcept {
        return (soft_limit > open_fds) ? (soft_limit - open_fds) : 0;
    }
    uint64_t map_headroom() const noexcept {
        return (max_map_count > current_map_count) ? (max_map_count - current_map_count) : 0;
    }
};

enum class HeadroomStatus : uint8_t { ok = 0, low_warning = 1, insufficient = 2 };

struct HeadroomCheck {
    HeadroomStatus status = HeadroomStatus::ok;
    std::string message;
};

FdLimitInfo fd_limit_info() noexcept;
HeadroomCheck check_fd_vma_headroom(std::size_t shard_count, const FdLimitInfo& info) noexcept;

struct CpuFeatures {
    bool has_avx2 = false;
    bool has_f16c = false;
    bool has_fma = false;
    bool has_avx512f = false;
    bool has_avx512bw = false;
    bool has_avx512vl = false;
    bool has_avx512dq = false;
    bool has_avx512_vnni = false;
    bool has_avx512_vbmi = false;
    bool has_avx512_bf16 = false;
};

struct CpuL3Group {
    int numa_node = 0;
    std::vector<int> physical_cpu_ids;
    std::size_t l3_size_bytes = 0;
};

struct CpuTopology {
    int logical_cpus = 1;
    int physical_cores = 1;
    int perf_cores = 0;
    int eff_cores = 0;
    int usable_physical_cores = 1;
    int cgroup_cpu_quota = 0;
    int numa_node_count = 1;
    std::vector<CpuL3Group> l3_groups;
};

CpuFeatures probe_cpu_features() noexcept;
CpuTopology probe_cpu_topology() noexcept;
int pci_device_numa_node(std::string_view pci_bus_id) noexcept;
std::size_t numa_node_free_bytes(int numa_node) noexcept;
bool is_numa_node_allowed(int numa_node) noexcept;
bool pin_current_thread(std::span<const int> cpu_ids) noexcept;

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
    _mm_pause();
#else
    __builtin_ia32_pause();
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
    __yield();
#else
    asm volatile("yield" ::: "memory");
#endif
#endif
}

struct CpuTicks {
    uint64_t total = 0;
    uint64_t idle = 0;
    bool valid = false;
};

struct SwapInfo {
    uint64_t total_bytes = 0;
    uint64_t used_bytes = 0;
};

std::size_t ram_total_bytes() noexcept;
std::size_t ram_available_bytes() noexcept;
SwapInfo swap_info() noexcept;
std::string cpu_name();
CpuTicks cpu_ticks() noexcept;

bool is_tty(int fd) noexcept;
bool is_tty_stdout() noexcept;
int terminal_cols() noexcept;
bool enable_vt_output() noexcept;
bool enable_utf8_output() noexcept;

std::filesystem::path home_dir();

std::string env_var(const char* name);
void set_env(const char* name, const char* value);
void unset_env(const char* name);

uint64_t process_id() noexcept;
std::string hex_u64(uint64_t value);
std::string local_time_hms_ms();
std::string utc_time_iso8601_ms();
std::filesystem::path unique_temp_path(const std::filesystem::path& target);

inline std::string path_utf8(const std::filesystem::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

inline std::filesystem::path path_from_utf8(std::string_view s) {
    return std::filesystem::path(
        std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

}  // namespace seppia::os

namespace seppia::env {

inline std::string str(const char* name) { return os::env_var(name); }

inline std::optional<int> integer(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    char* end = nullptr;
    const long parsed = std::strtol(v.c_str(), &end, 10);
    if (end == v.c_str() || *end != 0) return std::nullopt;
    return static_cast<int>(parsed);
}

inline int integer_or(const char* name, int fallback) {
    return integer(name).value_or(fallback);
}

inline std::optional<float> floating(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    char* end = nullptr;
    const float parsed = std::strtof(v.c_str(), &end);
    if (end == v.c_str() || *end != 0) return std::nullopt;
    return parsed;
}

inline float floating_or(const char* name, float fallback) {
    return floating(name).value_or(fallback);
}

inline std::optional<bool> flag(const char* name) {
    const std::string v = os::env_var(name);
    if (v.empty()) return std::nullopt;
    if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON" || v == "yes" ||
        v == "YES") {
        return true;
    }
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF" || v == "no" ||
        v == "NO") {
        return false;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v.c_str(), &end, 10);
    if (end != v.c_str() && *end == 0) return parsed != 0;
    return std::nullopt;
}

}  // namespace seppia::env
