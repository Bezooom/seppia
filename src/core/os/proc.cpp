#include "core/os.h"

#include "core/parse.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_AMD64))
#include <intrin.h>
#endif
#else
#include <dlfcn.h>
#include <sys/resource.h>
#include <unistd.h>
#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#endif

namespace seppia::os {
namespace {

namespace fs = std::filesystem;

#ifdef _WIN32
std::wstring win_utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n =
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<std::size_t>(n), L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n) <= 0) {
        return {};
    }
    return out;
}

std::string win_wide_to_utf8(std::wstring_view s) {
    if (s.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0,
                                      nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<std::size_t>(n), '\0');
    if (WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n,
                            nullptr, nullptr) <= 0) {
        return {};
    }
    return out;
}

std::wstring win_env_wide(const wchar_t* name) {
    DWORD cap = GetEnvironmentVariableW(name, nullptr, 0);
    while (cap > 0) {
        std::wstring out(static_cast<std::size_t>(cap), L'\0');
        const DWORD got = GetEnvironmentVariableW(name, out.data(), cap);
        if (got == 0) return {};
        if (got < cap) {
            out.resize(got);
            return out;
        }
        cap = got;
    }
    return {};
}
#endif

}  // namespace

void* open_library(std::initializer_list<const char*> names) noexcept {
    for (const char* name : names) {
        if (!name || !*name) continue;
#ifdef _WIN32
        try {
            const std::wstring w = win_utf8_to_wide(name);
            if (!w.empty()) {
                if (HMODULE lib = LoadLibraryW(w.c_str())) return reinterpret_cast<void*>(lib);
            }
        } catch (...) {
        }
#else
        if (void* lib = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL)) return lib;
#endif
    }
    return nullptr;
}

void* library_symbol(void* lib, const char* symbol) noexcept {
    if (!lib || !symbol || !*symbol) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), symbol));
#else
    return ::dlsym(lib, symbol);
#endif
}

FdLimitInfo fd_limit_info() noexcept {
    FdLimitInfo info;
#if defined(_WIN32)
    DWORD count = 0;
    if (GetProcessHandleCount(GetCurrentProcess(), &count)) {
        info.open_fds = static_cast<uint64_t>(count);
    }
    info.soft_limit = 16711680ULL;
    info.max_map_count = 0;
#else
    rlimit rl{};
    if (::getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        info.soft_limit = (rl.rlim_cur == RLIM_INFINITY) ? 0ULL : static_cast<uint64_t>(rl.rlim_cur);
    }
#if defined(__linux__)
    if (DIR* dir = ::opendir("/proc/self/fd")) {
        uint64_t count = 0;
        while (const dirent* ent = ::readdir(dir)) {
            if (ent->d_name[0] == '.' &&
                (ent->d_name[1] == '\0' || (ent->d_name[1] == '.' && ent->d_name[2] == '\0'))) {
                continue;
            }
            ++count;
        }
        ::closedir(dir);
        info.open_fds = count > 0 ? (count - 1) : 0;
    }
    {
        const int fd = ::open("/proc/sys/vm/max_map_count", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[64]{};
            const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
            ::close(fd);
            if (n > 0) {
                uint64_t val = 0;
                bool any = false;
                for (ssize_t i = 0; i < n; ++i) {
                    if (buf[i] >= '0' && buf[i] <= '9') {
                        val = val * 10ULL + static_cast<uint64_t>(buf[i] - '0');
                        any = true;
                    } else if (any) {
                        break;
                    }
                }
                if (any) info.max_map_count = val;
            }
        }
    }
    {
        const int fd = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[16384];
            uint64_t lines = 0;
            for (;;) {
                const ssize_t n = ::read(fd, buf, sizeof(buf));
                if (n <= 0) break;
                for (ssize_t i = 0; i < n; ++i) {
                    if (buf[i] == '\n') ++lines;
                }
            }
            ::close(fd);
            info.current_map_count = lines;
        }
    }
#endif
#endif
    return info;
}

HeadroomCheck check_fd_vma_headroom(std::size_t shard_count, const FdLimitInfo& info) noexcept {
    constexpr std::size_t k_bypass_shards = 32;
    if (shard_count > k_max_checkpoint_shards) {
        try {
            return HeadroomCheck{
                HeadroomStatus::insufficient,
                "checkpoint shard count " + std::to_string(shard_count) +
                    " exceeds maximum supported limit (" + std::to_string(k_max_checkpoint_shards) +
                    ")",
            };
        } catch (...) {
            return HeadroomCheck{HeadroomStatus::insufficient, {}};
        }
    }
    if (shard_count <= k_bypass_shards) {
        return HeadroomCheck{HeadroomStatus::ok, {}};
    }

    const uint64_t need_fds = static_cast<uint64_t>(shard_count) * 2ULL + 64ULL;
    const uint64_t need_maps = static_cast<uint64_t>(shard_count) * 2ULL + 256ULL;
    const uint64_t fd_avail = info.fd_headroom();
    const uint64_t map_avail = info.map_headroom();

    if (info.soft_limit > 0 && fd_avail < need_fds) {
        try {
            return HeadroomCheck{
                HeadroomStatus::insufficient,
                "insufficient file descriptor headroom for " + std::to_string(shard_count) +
                    " shards (open=" + std::to_string(info.open_fds) +
                    ", soft_limit=" + std::to_string(info.soft_limit) +
                    ", headroom=" + std::to_string(fd_avail) +
                    ", need=" + std::to_string(need_fds) +
                    "); raise the limit with 'ulimit -n " +
                    std::to_string(info.open_fds + need_fds * 2ULL) + "'",
            };
        } catch (...) {
            return HeadroomCheck{HeadroomStatus::insufficient, {}};
        }
    }

    if (info.max_map_count > 0 && map_avail < need_maps) {
        try {
            return HeadroomCheck{
                HeadroomStatus::insufficient,
                "insufficient VMA map headroom for " + std::to_string(shard_count) +
                    " shards (maps=" + std::to_string(info.current_map_count) +
                    ", max_map_count=" + std::to_string(info.max_map_count) +
                    ", headroom=" + std::to_string(map_avail) +
                    ", need=" + std::to_string(need_maps) +
                    "); raise with 'sysctl -w vm.max_map_count=" +
                    std::to_string(info.current_map_count + need_maps * 2ULL) + "'",
            };
        } catch (...) {
            return HeadroomCheck{HeadroomStatus::insufficient, {}};
        }
    }

    const bool fd_low = (info.soft_limit > 0 && fd_avail < need_fds * 2ULL);
    const bool map_low = (info.max_map_count > 0 && map_avail < need_maps * 2ULL);
    if (fd_low || map_low) {
        try {
            std::string msg = "low OS resource headroom for " + std::to_string(shard_count) + " shards";
            if (fd_low) {
                msg += " (fd headroom=" + std::to_string(fd_avail) +
                       ", open=" + std::to_string(info.open_fds) +
                       ", soft_limit=" + std::to_string(info.soft_limit) +
                       "; consider 'ulimit -n')";
            }
            if (map_low) {
                msg += " (map headroom=" + std::to_string(map_avail) +
                       ", maps=" + std::to_string(info.current_map_count) +
                       ", max_map_count=" + std::to_string(info.max_map_count) +
                       "; consider 'sysctl -w vm.max_map_count')";
            }
            return HeadroomCheck{HeadroomStatus::low_warning, std::move(msg)};
        } catch (...) {
            return HeadroomCheck{HeadroomStatus::low_warning, {}};
        }
    }

    return HeadroomCheck{HeadroomStatus::ok, {}};
}

std::string cpu_name() {
#if defined(__linux__)
    std::ifstream in("/proc/cpuinfo");
    if (!in) return {};
    std::string line;
    std::string fallback;
    while (std::getline(in, line)) {
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string_view key = parse::trim_ascii(std::string_view(line).substr(0, colon));
        if (key == "model name") {
            return std::string(parse::trim_ascii(std::string_view(line).substr(colon + 1)));
        }
        if (fallback.empty() && (key == "Hardware" || key == "cpu model" || key == "Model Name")) {
            fallback = std::string(parse::trim_ascii(std::string_view(line).substr(colon + 1)));
        }
    }
    return fallback;
#elif defined(_WIN32)
#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
    int info[4]{};
    __cpuid(info, static_cast<int>(0x80000000U));
    if (static_cast<unsigned int>(info[0]) >= 0x80000004U) {
        std::array<char, 49> brand{};
        for (int i = 0; i < 3; ++i) {
            int regs[4]{};
            __cpuid(regs, static_cast<int>(0x80000002U + static_cast<unsigned int>(i)));
            std::memcpy(brand.data() + static_cast<std::size_t>(i) * 16, regs, 16);
        }
        return std::string(parse::trim_ascii(brand.data()));
    }
#endif
    return std::string(parse::trim_ascii(env_var("PROCESSOR_IDENTIFIER")));
#elif defined(__APPLE__)
    char buf[256]{};
    std::size_t len = sizeof(buf);
    if (::sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && len > 0) {
        return std::string(parse::trim_ascii(std::string_view(buf, strnlen(buf, sizeof(buf)))));
    }
    return {};
#else
    return {};
#endif
}

CpuTicks cpu_ticks() noexcept {
#if defined(__linux__)
    try {
        std::ifstream in("/proc/stat");
        if (!in) return {};
        std::string line;
        if (!std::getline(in, line)) return {};
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag != "cpu") return {};
        uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        if (!(iss >> user >> nice >> sys >> idle)) return {};
        iss >> iowait >> irq >> softirq >> steal;
        const uint64_t idle_all = idle + iowait;
        const uint64_t total = user + nice + sys + idle_all + irq + softirq + steal;
        return CpuTicks{total, idle_all, total > 0};
    } catch (...) {
        return {};
    }
#elif defined(_WIN32)
    auto to_u64 = [](const FILETIME& ft) noexcept {
        return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) |
               static_cast<uint64_t>(ft.dwLowDateTime);
    };
    FILETIME ft_idle{}, ft_kernel{}, ft_user{};
    if (!GetSystemTimes(&ft_idle, &ft_kernel, &ft_user)) return {};
    const uint64_t idle = to_u64(ft_idle);
    const uint64_t total = to_u64(ft_kernel) + to_u64(ft_user);
    return CpuTicks{total, idle, total > 0};
#else
    return {};
#endif
}

fs::path home_dir() {
#ifdef _WIN32
    if (const std::wstring home = win_env_wide(L"HOME"); !home.empty()) return fs::path(home);
    if (const std::wstring prof = win_env_wide(L"USERPROFILE"); !prof.empty()) {
        return fs::path(prof);
    }
    const std::wstring drive = win_env_wide(L"HOMEDRIVE");
    const std::wstring path = win_env_wide(L"HOMEPATH");
    if (!drive.empty() && !path.empty()) return fs::path(drive + path);
    return {};
#else
    if (const std::string home = env_var("HOME"); !home.empty()) return path_from_utf8(home);
    return {};
#endif
}

std::string env_var(const char* name) {
    if (!name || !*name) return {};
#ifdef _WIN32
    const std::wstring wname = win_utf8_to_wide(name);
    if (wname.empty()) return {};
    wchar_t* buf = nullptr;
    std::size_t len = 0;
    if (_wdupenv_s(&buf, &len, wname.c_str()) != 0 || !buf) return {};
    struct FreeGuard {
        wchar_t* ptr = nullptr;
        ~FreeGuard() noexcept { std::free(ptr); }
    } guard{buf};
    return win_wide_to_utf8(guard.ptr);
#else
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string{};
#endif
}

void set_env(const char* name, const char* value) {
    if (!name || !*name) return;
#ifdef _WIN32
    const std::wstring wname = win_utf8_to_wide(name);
    if (wname.empty()) return;
    const std::wstring wval = value ? win_utf8_to_wide(value) : std::wstring{};
    _wputenv_s(wname.c_str(), wval.c_str());
#else
    if (value != nullptr) {
        ::setenv(name, value, 1);
    } else {
        ::unsetenv(name);
    }
#endif
}

void unset_env(const char* name) {
    if (!name || !*name) return;
#ifdef _WIN32
    const std::wstring wname = win_utf8_to_wide(name);
    if (wname.empty()) return;
    _wputenv_s(wname.c_str(), L"");
#else
    ::unsetenv(name);
#endif
}

uint64_t process_id() noexcept {
#ifdef _WIN32
    return static_cast<uint64_t>(GetCurrentProcessId());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

std::string hex_u64(uint64_t value) {
    char buf[17]{};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(value));
    return std::string(buf, 16);
}

std::string local_time_hms_ms() {
    const auto now = std::chrono::system_clock::now();
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d", tm_buf.tm_hour,
                                tm_buf.tm_min, tm_buf.tm_sec, static_cast<int>(ms.count()));
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : std::string();
}

}  // namespace seppia::os
