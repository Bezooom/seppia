#include "serve/telemetry.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::serve::telemetry {
namespace {

constexpr int k_nvml_err_not_supported = 3;
constexpr unsigned int k_nvml_ecc_corrected = 0;
constexpr unsigned int k_nvml_ecc_uncorrected = 1;
constexpr unsigned int k_nvml_volatile_ecc = 0;

std::optional<double> sample_cpu_pct() noexcept {
    static std::mutex mu;
    static os::CpuTicks prev{};
    static double last_pct = 0.0;
    const os::CpuTicks cur = os::cpu_ticks();
    if (!cur.valid) return std::nullopt;
    std::lock_guard lk(mu);
    if (!prev.valid) {
        prev = cur;
        return std::nullopt;
    }
    if (cur.total > prev.total && cur.idle >= prev.idle) {
        const uint64_t dt = cur.total - prev.total;
        const uint64_t di = cur.idle - prev.idle;
        const uint64_t busy = dt > di ? dt - di : 0;
        last_pct = std::clamp(100.0 * static_cast<double>(busy) / static_cast<double>(dt), 0.0, 100.0);
        prev = cur;
    }
    return last_pct;
}

struct NvmlUtilization {
    unsigned int gpu = 0;
    unsigned int memory = 0;
};

struct NvmlMemory {
    unsigned long long total = 0;
    unsigned long long free = 0;
    unsigned long long used = 0;
};

struct NvmlApi {
    std::array<void*, k_max_gpus> devices{};
    int device_count = 0;
    int (*get_util)(void*, NvmlUtilization*) = nullptr;
    int (*get_power)(void*, unsigned int*) = nullptr;
    int (*get_power_limit)(void*, unsigned int*) = nullptr;
    int (*get_temp)(void*, unsigned int, unsigned int*) = nullptr;
    int (*get_memory)(void*, NvmlMemory*) = nullptr;
    int (*get_ecc)(void*, unsigned int, unsigned int, unsigned long long*) = nullptr;
    int (*get_throttle)(void*, unsigned long long*) = nullptr;
    mutable std::array<std::atomic<bool>, k_max_gpus> ecc_unsupported{};
    mutable std::array<std::atomic<bool>, k_max_gpus> throttle_unsupported{};
    bool ready = false;
};

void warn_nvml_unavailable() noexcept {
    static std::once_flag once;
    std::call_once(once, [] {
        try {
            log::warn("telemetry: NVML unavailable; GPU telemetry metrics disabled");
        } catch (...) {
        }
    });
}

const NvmlApi& nvml_api() noexcept {
    static const std::unique_ptr<NvmlApi> api = [] {
        auto ptr = std::make_unique<NvmlApi>();
        NvmlApi& out = *ptr;
        void* lib = os::open_library({"libnvidia-ml.so.1", "libnvidia-ml.so", "nvml.dll"});
        if (!lib) {
            warn_nvml_unavailable();
            return ptr;
        }
        auto load = [&](auto& fn, const char* sym) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(os::library_symbol(lib, sym));
            return fn != nullptr;
        };
        int (*init)() = nullptr;
        if (!load(init, "nvmlInit_v2") && !load(init, "nvmlInit")) {
            warn_nvml_unavailable();
            return ptr;
        }
        if (init() != 0) {
            warn_nvml_unavailable();
            return ptr;
        }

        int (*by_index)(unsigned int, void**) = nullptr;
        int (*by_uuid)(const char*, void**) = nullptr;
        int (*get_count)(unsigned int*) = nullptr;
        if (!load(by_index, "nvmlDeviceGetHandleByIndex_v2") &&
            !load(by_index, "nvmlDeviceGetHandleByIndex")) {
            warn_nvml_unavailable();
            return ptr;
        }
        (void)load(by_uuid, "nvmlDeviceGetHandleByUUID");
        if (!load(get_count, "nvmlDeviceGetCount_v2")) {
            (void)load(get_count, "nvmlDeviceGetCount");
        }

        const std::string visible = seppia::env::str("CUDA_VISIBLE_DEVICES");
        const std::vector<VisibleDevice> parsed = parse_visible_devices(visible);
        if (!parsed.empty()) {
            for (const VisibleDevice& dev : parsed) {
                if (out.device_count >= k_max_gpus) break;
                void* handle = nullptr;
                bool ok = false;
                if (dev.is_uuid && by_uuid) {
                    ok = by_uuid(dev.uuid.c_str(), &handle) == 0 && handle != nullptr;
                } else if (!dev.is_uuid) {
                    ok = by_index(dev.index, &handle) == 0 && handle != nullptr;
                }
                if (ok) {
                    out.devices[static_cast<std::size_t>(out.device_count++)] = handle;
                }
            }
        } else if (visible.empty()) {
            unsigned int count = 0;
            if (get_count && get_count(&count) == 0) {
                const unsigned int capped =
                    std::min<unsigned int>(count, static_cast<unsigned int>(k_max_gpus));
                for (unsigned int i = 0; i < capped; ++i) {
                    void* handle = nullptr;
                    if (by_index(i, &handle) == 0 && handle != nullptr) {
                        out.devices[static_cast<std::size_t>(out.device_count++)] = handle;
                    }
                }
            } else {
                void* handle = nullptr;
                if (by_index(0, &handle) == 0 && handle != nullptr) {
                    out.devices[0] = handle;
                    out.device_count = 1;
                }
            }
        }

        if (out.device_count == 0) return ptr;

        (void)load(out.get_util, "nvmlDeviceGetUtilizationRates");
        (void)load(out.get_power, "nvmlDeviceGetPowerUsage");
        if (!load(out.get_power_limit, "nvmlDeviceGetEnforcedPowerLimit")) {
            (void)load(out.get_power_limit, "nvmlDeviceGetPowerManagementLimit");
        }
        (void)load(out.get_temp, "nvmlDeviceGetTemperature");
        (void)load(out.get_memory, "nvmlDeviceGetMemoryInfo");
        (void)load(out.get_ecc, "nvmlDeviceGetTotalEccErrors");
        (void)load(out.get_throttle, "nvmlDeviceGetCurrentClocksThrottleReasons");
        out.ready = true;
        return ptr;
    }();
    return *api;
}

SystemMetrics sample_system() {
    static const std::string cpu = os::cpu_name();
    SystemMetrics out{};
    out.cpu_name = cpu;
    out.cpu_pct = sample_cpu_pct();
    out.ram_total_bytes = os::ram_total_bytes();
    const std::size_t avail = os::ram_available_bytes();
    out.ram_used_bytes = out.ram_total_bytes > avail ? out.ram_total_bytes - avail : 0;
    const os::SwapInfo swap = os::swap_info();
    out.swap_total_bytes = swap.total_bytes;
    out.swap_used_bytes = swap.used_bytes;
    return out;
}

}  // namespace

void decode_throttle_mask(uint64_t mask, GpuMetrics& out) noexcept {
    out.throttle_reasons_mask = mask;
    out.throttle_power = (mask & 0x04ULL) != 0;
    out.throttle_hw_slowdown = (mask & 0x08ULL) != 0;
    out.throttle_sw_thermal = (mask & 0x20ULL) != 0;
    out.throttle_thermal = (mask & 0x40ULL) != 0;
}

std::vector<VisibleDevice> parse_visible_devices(std::string_view env_value) {
    std::vector<VisibleDevice> out;
    const std::string_view trimmed = parse::trim_ascii(env_value);
    if (trimmed.empty()) return out;
    std::size_t pos = 0;
    while (pos <= trimmed.size() && static_cast<int>(out.size()) < k_max_gpus) {
        const std::size_t comma = trimmed.find(',', pos);
        const std::string_view tok = parse::trim_ascii(
            comma == std::string_view::npos ? trimmed.substr(pos) : trimmed.substr(pos, comma - pos));
        if (!tok.empty()) {
            if (tok.starts_with("GPU-") || tok.starts_with("MIG-")) {
                out.push_back(VisibleDevice{true, 0, std::string(tok)});
            } else {
                int parsed_idx = -1;
                const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), parsed_idx);
                if (ec == std::errc{} && ptr == tok.data() + tok.size() && parsed_idx >= 0) {
                    out.push_back(VisibleDevice{false, static_cast<unsigned int>(parsed_idx), {}});
                }
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

GpuMetrics sample_gpu(int device_index) noexcept {
    GpuMetrics out{};
    if (device_index < 0 || device_index >= k_max_gpus) return out;
    const NvmlApi& nvml = nvml_api();
    if (!nvml.ready || device_index >= nvml.device_count) return out;
    const auto idx = static_cast<std::size_t>(device_index);
    void* dev = nvml.devices[idx];
    if (!dev) return out;

    if (nvml.get_util) {
        NvmlUtilization u{};
        if (nvml.get_util(dev, &u) == 0) {
            out.util_pct = static_cast<int>(std::min(u.gpu, 100U));
            out.mem_util_pct = static_cast<int>(std::min(u.memory, 100U));
        }
    }
    if (nvml.get_power) {
        unsigned int mw = 0;
        if (nvml.get_power(dev, &mw) == 0) out.power_w = static_cast<double>(mw) / 1000.0;
    }
    if (nvml.get_power_limit) {
        unsigned int mw = 0;
        if (nvml.get_power_limit(dev, &mw) == 0) out.power_limit_w = static_cast<double>(mw) / 1000.0;
    }
    if (nvml.get_temp) {
        unsigned int temp = 0;
        if (nvml.get_temp(dev, 0, &temp) == 0) out.temp_c = static_cast<int>(temp);
    }
    if (nvml.get_memory) {
        NvmlMemory mem{};
        if (nvml.get_memory(dev, &mem) == 0) {
            out.vram_used_bytes = static_cast<uint64_t>(mem.used);
            out.vram_total_bytes = static_cast<uint64_t>(mem.total);
        }
    }
    if (nvml.get_ecc && !nvml.ecc_unsupported[idx].load(std::memory_order_acquire)) {
        unsigned long long corr = 0;
        unsigned long long uncorr = 0;
        const int rc_c = nvml.get_ecc(dev, k_nvml_ecc_corrected, k_nvml_volatile_ecc, &corr);
        const int rc_u = nvml.get_ecc(dev, k_nvml_ecc_uncorrected, k_nvml_volatile_ecc, &uncorr);
        if (rc_c == k_nvml_err_not_supported && rc_u == k_nvml_err_not_supported) {
            nvml.ecc_unsupported[idx].store(true, std::memory_order_release);
        } else {
            if (rc_c == 0) out.ecc_corrected = static_cast<uint64_t>(corr);
            if (rc_u == 0) out.ecc_uncorrected = static_cast<uint64_t>(uncorr);
        }
    }
    if (nvml.get_throttle && !nvml.throttle_unsupported[idx].load(std::memory_order_acquire)) {
        unsigned long long mask = 0;
        const int rc = nvml.get_throttle(dev, &mask);
        if (rc == 0) {
            decode_throttle_mask(static_cast<uint64_t>(mask), out);
        } else if (rc == k_nvml_err_not_supported) {
            nvml.throttle_unsupported[idx].store(true, std::memory_order_release);
        }
    }
    return out;
}

Snapshot sample(int device_index) {
    return Snapshot{sample_gpu(device_index), sample_system()};
}

}  // namespace seppia::serve::telemetry
