#include "core/os.h"

#include "core/math.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_stream_min_bytes = std::size_t{256} << 10;
constexpr std::size_t k_huge_page_bytes = std::size_t{2} << 20;

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
[[gnu::noinline, gnu::target("avx2")]]
#endif
void copy_nt_avx2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
    const std::size_t head =
        (32u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 31u)) & 31u;
    if (head > 0) {
        std::memcpy(d, s, head);
        d += head;
        s += head;
        n -= head;
    }
    while (n >= 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96), v3);
        d += 128;
        s += 128;
        n -= 128;
    }
    while (n >= 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v);
        d += 32;
        s += 32;
        n -= 32;
    }
    if (n > 0) std::memcpy(d, s, n);
    // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
    _mm_sfence();
}

void copy_nt_sse2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
    const std::size_t head =
        (16u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 15u)) & 15u;
    if (head > 0) {
        std::memcpy(d, s, head);
        d += head;
        s += head;
        n -= head;
    }
    while (n >= 64) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d), v0);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16), v1);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32), v2);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48), v3);
        d += 64;
        s += 64;
        n -= 64;
    }
    while (n >= 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d), v);
        d += 16;
        s += 16;
        n -= 16;
    }
    if (n > 0) std::memcpy(d, s, n);
    // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
    _mm_sfence();
}
#endif

#ifndef _WIN32
std::size_t round_up_page(std::size_t bytes) noexcept {
    return math::align_up(bytes, page_size_bytes());
}

std::size_t round_up_page_checked(std::size_t bytes) {
    const std::size_t pg = page_size_bytes();
    if (bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
    return math::align_up(bytes, pg);
}
#endif

std::optional<std::size_t> parse_u64(std::string_view sv) noexcept {
    sv = parse::trim_ascii(sv);
    if (sv.empty() || sv.front() < '0' || sv.front() > '9') return std::nullopt;
    std::size_t val = 0;
    const char* end = sv.data() + sv.size();
    const auto [ptr, ec] = std::from_chars(sv.data(), end, val);
    if (ec != std::errc{} || ptr != end) return std::nullopt;
    return val;
}

std::optional<std::size_t> read_cgroup_u64(const fs::path& path) noexcept {
    try {
        std::ifstream in(path);
        std::string line;
        if (!std::getline(in, line)) return std::nullopt;
        for (std::string extra; std::getline(in, extra);) {
            if (!parse::trim_ascii(extra).empty()) return std::nullopt;
        }
        return parse_u64(line);
    } catch (...) {
        return std::nullopt;
    }
}

std::size_t read_cgroup_stat_field(const fs::path& path, std::string_view field) noexcept {
    try {
        std::ifstream in(path);
        for (std::string line; std::getline(in, line);) {
            const std::string_view sv = parse::trim_ascii(line);
            const std::size_t sp = sv.find_first_of(" \t");
            if (sp != std::string_view::npos && sv.substr(0, sp) == field) {
                return parse_u64(sv.substr(sp + 1)).value_or(0);
            }
        }
    } catch (...) {
    }
    return 0;
}

std::size_t saturating_add_bytes(std::size_t a, std::size_t b) noexcept {
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    return a <= k_max - b ? a + b : k_max;
}

std::size_t reclaimable_file_bytes(std::size_t inactive_file, std::size_t active_file,
                                   std::size_t dirty, std::size_t writeback) noexcept {
    const std::size_t file_cache = saturating_add_bytes(inactive_file, active_file);
    const std::size_t unreclaim = saturating_add_bytes(dirty, writeback);
    return file_cache > unreclaim ? file_cache - unreclaim : std::size_t{0};
}

std::size_t read_cgroup_v1_reclaimable_file(const fs::path& path) noexcept {
    try {
        std::ifstream in(path);
        std::optional<std::size_t> total_inactive;
        std::optional<std::size_t> total_active;
        std::optional<std::size_t> total_dirty;
        std::optional<std::size_t> total_wb;
        std::size_t local_inactive = 0;
        std::size_t local_active = 0;
        std::size_t local_dirty = 0;
        std::size_t local_wb = 0;
        for (std::string line; std::getline(in, line);) {
            const std::string_view sv = parse::trim_ascii(line);
            const std::size_t sp = sv.find_first_of(" \t");
            if (sp == std::string_view::npos) continue;
            const std::string_view key = sv.substr(0, sp);
            const std::size_t val = parse_u64(sv.substr(sp + 1)).value_or(0);
            if (key == "total_inactive_file") {
                total_inactive = val;
            } else if (key == "total_active_file") {
                total_active = val;
            } else if (key == "total_dirty") {
                total_dirty = val;
            } else if (key == "total_writeback") {
                total_wb = val;
            } else if (key == "inactive_file") {
                local_inactive = val;
            } else if (key == "active_file") {
                local_active = val;
            } else if (key == "dirty") {
                local_dirty = val;
            } else if (key == "writeback") {
                local_wb = val;
            }
        }
        return reclaimable_file_bytes(total_inactive.value_or(local_inactive),
                                      total_active.value_or(local_active),
                                      total_dirty.value_or(local_dirty),
                                      total_wb.value_or(local_wb));
    } catch (...) {
    }
    return 0;
}

bool cgroup_controllers_has_memory(std::string_view controllers) noexcept {
    while (!controllers.empty()) {
        const std::size_t comma = controllers.find(',');
        const std::string_view tok =
            (comma == std::string_view::npos) ? controllers : controllers.substr(0, comma);
        if (tok == "memory") return true;
        if (comma == std::string_view::npos) break;
        controllers.remove_prefix(comma + 1);
    }
    return false;
}

std::optional<std::size_t> parse_env_mib(const char* name) noexcept {
    const std::string raw = env_var(name);
    if (raw.empty()) return std::nullopt;
    char* end = nullptr;
    const long long mb = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != 0) return std::nullopt;
    if (mb <= 0) return std::size_t{0};
    constexpr std::size_t k_max_mb = std::numeric_limits<std::size_t>::max() >> 20;
    if (static_cast<std::size_t>(mb) >= k_max_mb) {
        return std::numeric_limits<std::size_t>::max();
    }
    return static_cast<std::size_t>(mb) << 20;
}

std::size_t ram_override_bytes() noexcept {
    return parse_env_mib("SEPPIA_HOST_RAM_MB").value_or(0);
}

#if !defined(_WIN32) && !defined(__APPLE__)
struct ProcMemInfo {
    std::size_t total = 0;
    std::size_t available = 0;
    uint64_t swap_total = 0;
    uint64_t swap_free = 0;
};

ProcMemInfo read_proc_meminfo() noexcept {
    ProcMemInfo info;
    try {
        std::ifstream in("/proc/meminfo");
        std::size_t mem_free = 0;
        bool has_avail = false;
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("MemTotal:", 0) == 0) {
                info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
                has_avail = true;
            } else if (line.rfind("MemFree:", 0) == 0) {
                mem_free = std::strtoull(line.c_str() + 8, nullptr, 10) * 1024ULL;
            } else if (line.rfind("SwapTotal:", 0) == 0) {
                info.swap_total = std::strtoull(line.c_str() + 10, nullptr, 10) * 1024ULL;
            } else if (line.rfind("SwapFree:", 0) == 0) {
                info.swap_free = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
            }
        }
        if (!has_avail) info.available = mem_free;
    } catch (...) {
    }
    return info;
}

#if defined(__linux__) && defined(MADV_HUGEPAGE)
std::size_t free_huge_buddy_bytes() noexcept {
    const std::size_t pg = page_size_bytes();
    if (pg == 0 || pg > k_huge_page_bytes) return 0;
    std::size_t huge_order = 0;
    while ((pg << huge_order) < k_huge_page_bytes) ++huge_order;
    std::size_t total = 0;
    try {
        std::ifstream in("/proc/buddyinfo");
        for (std::string line; std::getline(in, line);) {
            const std::size_t z = line.find("zone");
            if (z == std::string::npos) continue;
            const char* p = line.c_str() + z + 4;
            while (*p == ' ' || *p == '\t') ++p;
            if (std::strncmp(p, "DMA", 3) == 0 && (p[3] == ' ' || p[3] == '\t')) continue;
            while (*p && *p != ' ' && *p != '\t') ++p;
            for (std::size_t order = 0; *p; ++order) {
                char* end = nullptr;
                const unsigned long long cnt = std::strtoull(p, &end, 10);
                if (end == p) break;
                if (order >= huge_order && cnt > 0) {
                    if (order >= sizeof(std::size_t) * 8 ||
                        pg > (std::numeric_limits<std::size_t>::max() >> order)) {
                        return std::numeric_limits<std::size_t>::max();
                    }
                    const std::size_t blk = pg << order;
                    if (static_cast<std::size_t>(cnt) >
                        (std::numeric_limits<std::size_t>::max() - total) / blk) {
                        return std::numeric_limits<std::size_t>::max();
                    }
                    total += static_cast<std::size_t>(cnt) * blk;
                }
                p = end;
            }
        }
    } catch (...) {
    }
    return total;
}
#endif
#endif

#ifdef _WIN32
// NT ProcessVmCounters (3) VM_COUNTERS_EX2 ABI layout (x64 sizeof == 112).
struct VmCountersEx2 {
    SIZE_T peak_virtual_size;
    SIZE_T virtual_size;
    ULONG page_fault_count;
    SIZE_T peak_working_set_size;
    SIZE_T working_set_size;
    SIZE_T quota_peak_paged_pool_usage;
    SIZE_T quota_paged_pool_usage;
    SIZE_T quota_peak_non_paged_pool_usage;
    SIZE_T quota_non_paged_pool_usage;
    SIZE_T pagefile_usage;
    SIZE_T peak_pagefile_usage;
    SIZE_T private_usage;
    SIZE_T private_working_set_size;
    ULONGLONG shared_commit_usage;
};
#if defined(_M_X64) || defined(__x86_64__)
static_assert(sizeof(VmCountersEx2) == 112);
static_assert(offsetof(VmCountersEx2, working_set_size) == 32);
static_assert(offsetof(VmCountersEx2, private_working_set_size) == 96);
#endif

struct ProcessMemoryCountersEx {
    DWORD cb;
    DWORD page_fault_count;
    SIZE_T peak_working_set_size;
    SIZE_T working_set_size;
    SIZE_T quota_peak_paged_pool_usage;
    SIZE_T quota_paged_pool_usage;
    SIZE_T quota_peak_non_paged_pool_usage;
    SIZE_T quota_non_paged_pool_usage;
    SIZE_T pagefile_usage;
    SIZE_T peak_pagefile_usage;
    SIZE_T private_usage;
};

std::size_t query_reclaimable_ws_bytes() noexcept {
    constexpr std::size_t k_dll_allowance_bytes = std::size_t{64} << 20;
    auto reclaim_above = [](std::size_t ws, std::size_t priv) noexcept -> std::size_t {
        const std::size_t shared = ws > priv ? (ws - priv) : 0;
        return shared > k_dll_allowance_bytes ? (shared - k_dll_allowance_bytes) : 0;
    };
    using NtQueryInfoProcFn = LONG(WINAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    static const NtQueryInfoProcFn nt_query = []() noexcept -> NtQueryInfoProcFn {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        return ntdll ? reinterpret_cast<NtQueryInfoProcFn>(
                           GetProcAddress(ntdll, "NtQueryInformationProcess"))
                     : nullptr;
    }();
    if (nt_query) {
        VmCountersEx2 vm{};
        ULONG ret_len = 0;
        const LONG status =
            nt_query(GetCurrentProcess(), 3UL, &vm, static_cast<ULONG>(sizeof(vm)), &ret_len);
        if (status >= 0 &&
            ret_len >= offsetof(VmCountersEx2, private_working_set_size) + sizeof(SIZE_T)) {
            return reclaim_above(vm.working_set_size, vm.private_working_set_size);
        }
    }
    using K32GetMemInfoFn = BOOL(WINAPI*)(HANDLE, void*, DWORD);
    static const K32GetMemInfoFn k32_mem = []() noexcept -> K32GetMemInfoFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<K32GetMemInfoFn>(
                         GetProcAddress(k32, "K32GetProcessMemoryInfo"))
                   : nullptr;
    }();
    if (k32_mem) {
        ProcessMemoryCountersEx pmc{};
        pmc.cb = static_cast<DWORD>(sizeof(pmc));
        if (k32_mem(GetCurrentProcess(), &pmc, pmc.cb)) {
            return reclaim_above(pmc.working_set_size, pmc.private_usage);
        }
    }
    return 0;
}

// NT SystemPageFileInformationEx (144) SYSTEM_PAGEFILE_INFORMATION_EX ABI layout
// (x64 sizeof == 40); sizes in pages.
struct PagefileInfoEx {
    ULONG next_entry_offset;
    ULONG total_size;
    ULONG total_in_use;
    ULONG peak_usage;
    USHORT name_length;
    USHORT name_maximum_length;
    PWSTR name_buffer;
    ULONG minimum_size;
    ULONG maximum_size;
};
#ifdef _WIN64
static_assert(sizeof(PagefileInfoEx) == 40 && offsetof(PagefileInfoEx, name_buffer) == 24 &&
              offsetof(PagefileInfoEx, maximum_size) == 36);
#endif

constexpr ULONG k_system_pagefile_information_ex = 144;
constexpr std::size_t k_pagefile_info_bytes = 4096;
constexpr std::size_t k_max_pagefiles = 16;

std::optional<detail::Pagefile> parse_pagefile(const PagefileInfoEx& e, const std::byte* buf,
                                               std::size_t buf_bytes) noexcept {
    const auto name_at = reinterpret_cast<std::uintptr_t>(e.name_buffer);
    const auto buf_at = reinterpret_cast<std::uintptr_t>(buf);
    if (name_at < buf_at || name_at - buf_at > buf_bytes ||
        e.name_length > buf_bytes - (name_at - buf_at)) {
        return std::nullopt;
    }
    const std::optional<wchar_t> drive =
        detail::pagefile_drive(std::wstring_view(e.name_buffer, e.name_length / sizeof(wchar_t)));
    if (!drive) return std::nullopt;
    const wchar_t root[] = {*drive, L':', L'\\', L'\0'};
    ULARGE_INTEGER free_bytes{};
    if (!GetDiskFreeSpaceExW(root, nullptr, nullptr, &free_bytes)) return std::nullopt;
    const std::size_t pg = page_size_bytes();
    return detail::Pagefile{static_cast<std::size_t>(e.total_size) * pg,
                            static_cast<std::size_t>(e.maximum_size) * pg,
                            static_cast<std::size_t>(free_bytes.QuadPart), *drive};
}

bool job_limits_memory() noexcept {
    BOOL in_job = FALSE;
    if (!IsProcessInJob(GetCurrentProcess(), nullptr, &in_job)) return true;
    if (!in_job) return false;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    if (!QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &limits,
                                   static_cast<DWORD>(sizeof(limits)), nullptr)) {
        return true;
    }
    return (limits.BasicLimitInformation.LimitFlags &
            (JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY)) != 0;
}

std::size_t query_pagefile_growth_bytes() noexcept {
    if (job_limits_memory()) return 0;
    using NtQuerySysInfoFn = LONG(WINAPI*)(ULONG, PVOID, ULONG, PULONG);
    static const NtQuerySysInfoFn nt_query = []() noexcept -> NtQuerySysInfoFn {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        return ntdll ? reinterpret_cast<NtQuerySysInfoFn>(
                           GetProcAddress(ntdll, "NtQuerySystemInformation"))
                     : nullptr;
    }();
    if (!nt_query) return 0;
    alignas(8) std::byte buf[k_pagefile_info_bytes];
    ULONG ret_len = 0;
    const LONG status = nt_query(k_system_pagefile_information_ex, buf,
                                 static_cast<ULONG>(sizeof(buf)), &ret_len);
    if (status < 0 || ret_len > sizeof(buf)) return 0;
    std::array<detail::Pagefile, k_max_pagefiles> files{};
    std::size_t count = 0;
    for (std::size_t off = 0; count < files.size() && off + sizeof(PagefileInfoEx) <= ret_len;) {
        PagefileInfoEx e{};
        std::memcpy(&e, buf + off, sizeof(e));
        if (const auto file = parse_pagefile(e, buf, ret_len)) files[count++] = *file;
        if (e.next_entry_offset == 0) break;
        off += e.next_entry_offset;
    }
    return detail::pagefile_growth_bytes(std::span(files.data(), count));
}

std::string win_alloc_error(const char* fn, std::size_t bytes) {
    const DWORD err = GetLastError();
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    const std::uint64_t avail_commit =
        GlobalMemoryStatusEx(&st) ? static_cast<std::uint64_t>(st.ullAvailPageFile) : 0;
    return std::string(fn) + ": VirtualAlloc of " + std::to_string(bytes) +
           " bytes failed (win32 error " + std::to_string(err) +
           ", avail_commit=" + std::to_string(avail_commit) + ")";
}
#endif

}  // namespace

void prefetch_read(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#elif defined(_MSC_VER)
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T1);
#else
    (void)ptr;
#endif
}

void* alloc_aligned(std::size_t bytes, std::size_t align_bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_aligned: size must be nonzero");
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("os::alloc_aligned: align_bytes must be a power of two");
    }
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, align_bytes);
    if (!ptr) throw std::bad_alloc();
    return ptr;
#else
    const std::size_t align = std::max(align_bytes, sizeof(void*));
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, align, bytes) != 0 || ptr == nullptr) throw std::bad_alloc();
    return ptr;
#endif
}

void free_aligned(void* ptr) noexcept {
    if (ptr == nullptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void* alloc_host(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_host: size must be nonzero");
#ifdef _WIN32
    void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!ptr) throw std::runtime_error(win_alloc_error("os::alloc_host", bytes));
    return ptr;
#else
    const std::size_t mapped = round_up_page_checked(bytes);
    void* ptr = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (ptr == MAP_FAILED) {
        throw std::runtime_error("os::alloc_host: mmap of " + std::to_string(mapped) +
                                 " bytes failed");
    }
#ifdef MADV_NOHUGEPAGE
    // Explicit opt-out prevents Linux THP compaction stalls under [madvise] and [always].
    ::madvise(ptr, mapped, MADV_NOHUGEPAGE);
#endif
    return ptr;
#endif
}

void* alloc_host_huge(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("os::alloc_host_huge: size must be nonzero");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const std::size_t mapped = round_up_page_checked(bytes);
    if (mapped < k_huge_page_bytes ||
        mapped > std::numeric_limits<std::size_t>::max() - k_huge_page_bytes) {
        return alloc_host(mapped);
    }
    const std::size_t span = mapped + k_huge_page_bytes;
    void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) return alloc_host(mapped);
    const auto base = reinterpret_cast<std::uintptr_t>(raw);
    const auto start = math::align_up(base, k_huge_page_bytes);
    if (start > base) ::munmap(raw, start - base);
    if (base + span > start + mapped) {
        ::munmap(reinterpret_cast<void*>(start + mapped), (base + span) - (start + mapped));
    }
    void* ptr = reinterpret_cast<void*>(start);
    // Gate MADV_HUGEPAGE on free >=2 MiB buddy blocks so THP defrag=[madvise] never stalls.
    constexpr std::size_t k_buddy_headroom_bytes = std::size_t{512} << 20;
    const bool use_huge =
        mapped <= std::numeric_limits<std::size_t>::max() - k_buddy_headroom_bytes &&
        free_huge_buddy_bytes() >= mapped + k_buddy_headroom_bytes;
#ifdef MADV_NOHUGEPAGE
    ::madvise(ptr, mapped, use_huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
    if (use_huge) ::madvise(ptr, mapped, MADV_HUGEPAGE);
#endif
    return ptr;
#else
    return alloc_host(bytes);
#endif
}

void free_host(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr) return;
#ifdef _WIN32
    (void)bytes;
    (void)VirtualFree(ptr, 0, MEM_RELEASE);
#else
    if (bytes == 0) return;
    ::munmap(ptr, round_up_page(bytes));
#endif
}

void* reserve_host(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("os::reserve_host: size must be nonzero");
#ifdef _WIN32
    void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
    if (!ptr) throw std::runtime_error(win_alloc_error("os::reserve_host", bytes));
    return ptr;
#else
    return alloc_host(bytes);
#endif
}

void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes) {
    if (!base || bytes == 0) return;
#ifdef _WIN32
    const std::size_t pg = page_size_bytes();
    const std::size_t start = (offset_bytes / pg) * pg;
    if (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes) throw std::bad_alloc();
    const std::size_t raw_end = offset_bytes + bytes;
    if (raw_end > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
    const std::size_t end = ((raw_end + pg - 1) / pg) * pg;
    if (!VirtualAlloc(static_cast<std::byte*>(base) + start, end - start, MEM_COMMIT,
                      PAGE_READWRITE)) {
        throw std::runtime_error(win_alloc_error("os::commit_host", end - start));
    }
#else
    (void)base;
    (void)offset_bytes;
    (void)bytes;
#endif
}

void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept {
    if (!base || bytes == 0) return;
    const std::size_t pg = page_size_bytes();
    if (offset_bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) return;
    const std::size_t begin = ((offset_bytes + pg - 1) / pg) * pg;
    const std::size_t raw_end = (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes)
                                    ? std::numeric_limits<std::size_t>::max()
                                    : (offset_bytes + bytes);
    const std::size_t end = (raw_end / pg) * pg;
    if (begin >= end) return;
#ifdef _WIN32
    (void)VirtualFree(static_cast<std::byte*>(base) + begin, end - begin, MEM_DECOMMIT);
#else
    (void)::madvise(static_cast<std::byte*>(base) + begin, end - begin, MADV_DONTNEED);
#endif
}

void release_host(void* ptr, std::size_t bytes) noexcept { free_host(ptr, bytes); }

void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept {
    if (bytes == 0 || dst == src) return;
    if (bytes < k_stream_min_bytes) {
        std::memcpy(dst, src, bytes);
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = probe_cpu_features().has_avx2;
    auto* d = static_cast<std::byte*>(dst);
    const auto* s = static_cast<const std::byte*>(src);
    if (has_avx2) copy_nt_avx2(d, s, bytes);
    else copy_nt_sse2(d, s, bytes);
#else
    std::memcpy(dst, src, bytes);
#endif
}

std::size_t page_size_bytes() noexcept {
    static const std::size_t pg = [] {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return info.dwPageSize > 0 ? static_cast<std::size_t>(info.dwPageSize) : std::size_t{4096};
#else
        const long sz = ::sysconf(_SC_PAGESIZE);
        return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t{4096};
#endif
    }();
    return pg;
}

HostMemInfo host_mem_info() noexcept {
    HostMemInfo info{};
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        info.total_bytes = static_cast<std::size_t>(st.ullTotalPhys);
        info.commit_available_bytes =
            static_cast<std::size_t>(st.ullAvailPageFile) + query_pagefile_growth_bytes();
        const std::size_t raw_avail = static_cast<std::size_t>(st.ullAvailPhys);
        const std::size_t reclaim = query_reclaimable_ws_bytes();
        const std::size_t capped_reclaim =
            info.total_bytes > raw_avail ? std::min(reclaim, info.total_bytes - raw_avail) : 0;
        info.reclaimable_ws_bytes = capped_reclaim;
        info.available_bytes = raw_avail + capped_reclaim;
    }
#elif defined(__APPLE__)
    uint64_t mem = 0;
    std::size_t len = sizeof(mem);
    if (::sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
        info.total_bytes = static_cast<std::size_t>(mem);
    }
    vm_size_t pg = 0;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    if (host_page_size(host, &pg) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) ==
            KERN_SUCCESS) {
        const uint64_t pages = static_cast<uint64_t>(vm.free_count) +
                               static_cast<uint64_t>(vm.inactive_count) +
                               static_cast<uint64_t>(vm.speculative_count);
        info.available_bytes = static_cast<std::size_t>(pages * static_cast<uint64_t>(pg));
        info.commit_available_bytes = info.available_bytes;
    }
#else
    const ProcMemInfo lm = read_proc_meminfo();
    info.total_bytes = lm.total;
    info.available_bytes = lm.available;
    info.commit_available_bytes = lm.available;
    info.reclaimable_ws_bytes = 0;
#ifdef __linux__
    detail::CgroupMemCap cg = detail::read_cgroup_mem("/proc/self/cgroup", "/sys/fs/cgroup");
    if (cg.limit_bytes == std::numeric_limits<std::size_t>::max()) {
        const std::size_t host_total =
            info.total_bytes > 0 ? info.total_bytes : std::numeric_limits<std::size_t>::max();
        cg = detail::read_cgroup_v1_mem("/proc/self/cgroup", "/sys/fs/cgroup", host_total);
    }
    info = detail::clamp_cgroup_mem(info, cg);
#endif
#endif
    if (const std::size_t over = ram_override_bytes(); over > 0) {
        info.total_bytes = over;
        info.available_bytes =
            info.available_bytes > 0 ? std::min(info.available_bytes, over) : over;
        info.commit_available_bytes =
            info.commit_available_bytes > 0 ? std::min(info.commit_available_bytes, over) : over;
        info.reclaimable_ws_bytes = std::min(info.reclaimable_ws_bytes, info.available_bytes);
    }
    return info;
}

namespace detail {

CgroupMemCap read_cgroup_mem(const fs::path& proc_cgroup_path,
                             const fs::path& cgroup_root) noexcept {
    CgroupMemCap cap;
    try {
        std::ifstream cg(proc_cgroup_path);
        if (!cg) return cap;
        std::string rel;
        bool found = false;
        for (std::string line; std::getline(cg, line);) {
            if (line.rfind("0::", 0) == 0) {
                rel = line.substr(3);
                found = true;
                break;
            }
        }
        if (!found) return cap;
        while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n' || rel.back() == '/')) {
            rel.pop_back();
        }
        constexpr std::size_t k_max_depth = 64;
        std::vector<fs::path> dirs;
        dirs.push_back(cgroup_root);
        std::size_t pos = 0;
        while (pos < rel.size()) {
            const std::size_t slash = rel.find('/', pos);
            const std::string_view part =
                slash == std::string_view::npos ? std::string_view(rel).substr(pos)
                                                : std::string_view(rel).substr(pos, slash - pos);
            if (!part.empty() && part != ".") {
                if (part == ".." || dirs.size() >= k_max_depth) return cap;
                dirs.push_back(dirs.back() / part);
            }
            if (slash == std::string_view::npos) break;
            pos = slash + 1;
        }
        for (std::size_t i = dirs.size(); i > 0; --i) {
            const fs::path& dir = dirs[i - 1];
            if (const auto lim = read_cgroup_u64(dir / "memory.max")) {
                cap.limit_bytes = std::min(cap.limit_bytes, *lim);
                const std::size_t cur = read_cgroup_u64(dir / "memory.current").value_or(0);
                const fs::path stat_path = dir / "memory.stat";
                const std::size_t inactive_file = read_cgroup_stat_field(stat_path, "inactive_file");
                const std::size_t active_file = read_cgroup_stat_field(stat_path, "active_file");
                const std::size_t file_dirty = read_cgroup_stat_field(stat_path, "file_dirty");
                const std::size_t file_wb = read_cgroup_stat_field(stat_path, "file_writeback");
                const std::size_t reclaim_file =
                    reclaimable_file_bytes(inactive_file, active_file, file_dirty, file_wb);
                const std::size_t used =
                    cur > reclaim_file ? cur - reclaim_file : std::size_t{0};
                const std::size_t avail = *lim > used ? *lim - used : std::size_t{0};
                cap.available_bytes = std::min(cap.available_bytes, avail);
            }
        }
    } catch (...) {
    }
    return cap;
}

CgroupMemCap read_cgroup_v1_mem(const fs::path& proc_cgroup_path, const fs::path& cgroup_root,
                                std::size_t host_total_bytes) noexcept {
    CgroupMemCap cap;
    constexpr std::size_t k_unlimited_sentinel = std::size_t{1} << 60;
    try {
        std::ifstream cg(proc_cgroup_path);
        if (!cg) return cap;
        std::string rel;
        bool found = false;
        for (std::string line; std::getline(cg, line);) {
            const std::size_t c1 = line.find(':');
            if (c1 == std::string::npos) continue;
            const std::size_t c2 = line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            const std::string_view ctrls(line.data() + c1 + 1, c2 - c1 - 1);
            if (cgroup_controllers_has_memory(ctrls)) {
                rel = line.substr(c2 + 1);
                found = true;
                break;
            }
        }
        if (!found) return cap;
        while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n' || rel.back() == '/')) {
            rel.pop_back();
        }
        std::error_code ec;
        fs::path root_dir = cgroup_root / "memory";
        if (!fs::is_directory(root_dir, ec) || ec) root_dir = cgroup_root;
        constexpr std::size_t k_max_depth = 64;
        std::vector<fs::path> dirs;
        dirs.push_back(root_dir);
        std::size_t pos = 0;
        while (pos < rel.size()) {
            const std::size_t slash = rel.find('/', pos);
            const std::string_view part =
                slash == std::string_view::npos ? std::string_view(rel).substr(pos)
                                                : std::string_view(rel).substr(pos, slash - pos);
            if (!part.empty() && part != ".") {
                if (part == ".." || dirs.size() >= k_max_depth) return cap;
                dirs.push_back(dirs.back() / part);
            }
            if (slash == std::string_view::npos) break;
            pos = slash + 1;
        }
        for (std::size_t i = dirs.size(); i > 0; --i) {
            const fs::path& dir = dirs[i - 1];
            if (const auto lim = read_cgroup_u64(dir / "memory.limit_in_bytes")) {
                if (*lim > 0 && *lim < k_unlimited_sentinel && *lim < host_total_bytes) {
                    cap.limit_bytes = std::min(cap.limit_bytes, *lim);
                    const std::size_t cur =
                        read_cgroup_u64(dir / "memory.usage_in_bytes").value_or(0);
                    const std::size_t reclaim_file =
                        read_cgroup_v1_reclaimable_file(dir / "memory.stat");
                    const std::size_t used =
                        cur > reclaim_file ? cur - reclaim_file : std::size_t{0};
                    const std::size_t avail = *lim > used ? *lim - used : std::size_t{0};
                    cap.available_bytes = std::min(cap.available_bytes, avail);
                }
            }
        }
    } catch (...) {
    }
    return cap;
}

HostMemInfo clamp_cgroup_mem(HostMemInfo info, const CgroupMemCap& cg) noexcept {
    if (cg.limit_bytes < std::numeric_limits<std::size_t>::max()) {
        info.total_bytes =
            info.total_bytes > 0 ? std::min(info.total_bytes, cg.limit_bytes) : cg.limit_bytes;
        const std::size_t max_avail = std::min(info.total_bytes, cg.available_bytes);
        info.available_bytes = std::min(info.available_bytes, max_avail);
        info.commit_available_bytes = std::min(info.commit_available_bytes, max_avail);
        info.reclaimable_ws_bytes = std::min(info.reclaimable_ws_bytes, info.available_bytes);
    }
    return info;
}

std::optional<wchar_t> pagefile_drive(std::wstring_view nt_path) noexcept {
    const std::size_t colon = nt_path.find(L":\\");
    if (colon == std::wstring_view::npos || colon == 0) return std::nullopt;
    if (colon >= 2 && nt_path[colon - 2] != L'\\') return std::nullopt;
    const wchar_t letter = nt_path[colon - 1];
    if (letter >= L'a' && letter <= L'z') return static_cast<wchar_t>(letter - L'a' + L'A');
    if (letter >= L'A' && letter <= L'Z') return letter;
    return std::nullopt;
}

std::size_t pagefile_growth_bytes(std::span<const Pagefile> files) noexcept {
    std::size_t growth = 0;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const wchar_t drive = files[i].drive;
        auto on_drive = [drive](const Pagefile& f) noexcept { return f.drive == drive; };
        const std::span<const Pagefile> earlier = files.first(i);
        if (std::any_of(earlier.begin(), earlier.end(), on_drive)) continue;
        std::size_t room = 0;
        for (const Pagefile& f : files.subspan(i)) {
            if (on_drive(f) && f.max_bytes > f.size_bytes) room += f.max_bytes - f.size_bytes;
        }
        const std::size_t free_bytes = files[i].drive_free_bytes;
        const std::size_t usable_bytes =
            free_bytes > k_pagefile_reserve_bytes ? free_bytes - k_pagefile_reserve_bytes : 0;
        growth += std::min(room, usable_bytes);
    }
    return growth;
}

}  // namespace detail

bool has_host_pin_limit_override() noexcept {
    return parse_env_mib("SEPPIA_HOST_PIN_LIMIT_MB").has_value();
}

std::size_t host_pin_limit_bytes() noexcept {
    if (const auto bytes = parse_env_mib("SEPPIA_HOST_PIN_LIMIT_MB")) return *bytes;
    const std::size_t total = ram_total_bytes();
    if (total == 0) return std::numeric_limits<std::size_t>::max();
    return seppia::default_host_pin_limit_bytes(total, k_is_windows);
}

std::size_t host_pin_headroom_bytes() noexcept {
    if (const auto bytes = parse_env_mib("SEPPIA_HOST_PIN_HEADROOM_MB")) return *bytes;
    const std::size_t total = ram_total_bytes();
    if (total == 0) return 0;
    constexpr std::size_t k_small_host_bytes = std::size_t{4} << 30;
    if (total < k_small_host_bytes) return total / 4;
#ifdef _WIN32
    return std::clamp(total / 8, std::size_t{2} << 30, std::size_t{4} << 30);
#else
    return std::clamp(total / 16, std::size_t{1} << 30, std::size_t{2} << 30);
#endif
}

void trim_working_set(std::size_t min_reclaimable_bytes) noexcept {
#ifdef _WIN32
    if (min_reclaimable_bytes > 0 && query_reclaimable_ws_bytes() < min_reclaimable_bytes) return;
    (void)::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1),
                                     static_cast<SIZE_T>(-1));
#else
    (void)min_reclaimable_bytes;
#endif
}

void trim_heap() noexcept {
#if defined(__linux__) && defined(__GLIBC__)
    (void)::malloc_trim(0);
#endif
}

bool within_pin_limit(std::size_t bytes) noexcept { return bytes <= host_pin_limit_bytes(); }

bool has_ram_headroom(std::size_t bytes, std::size_t headroom_bytes) noexcept {
    if (bytes == 0) return false;
    const HostMemInfo mem = host_mem_info();
    if (mem.total_bytes == 0) return true;
    const std::size_t avail = mem.effective_available_bytes();
    return bytes <= avail && (avail - bytes) >= headroom_bytes;
}

std::size_t ram_total_bytes() noexcept { return host_mem_info().total_bytes; }

std::size_t ram_available_bytes() noexcept { return host_mem_info().available_bytes; }

SwapInfo swap_info() noexcept {
#if !defined(_WIN32) && !defined(__APPLE__)
    const ProcMemInfo lm = read_proc_meminfo();
    return SwapInfo{lm.swap_total, lm.swap_total > lm.swap_free ? lm.swap_total - lm.swap_free : 0};
#else
    return {};
#endif
}

bool supports_vmm_ram_parking() noexcept {
#if defined(__linux__)
    return true;
#else
    return false;
#endif
}

}  // namespace seppia::os
