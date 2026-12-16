#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::serve::telemetry {

inline constexpr int k_max_gpus = 16;

struct VisibleDevice {
    bool is_uuid = false;
    unsigned int index = 0;
    std::string uuid;
};

struct GpuMetrics {
    std::optional<int> util_pct;
    std::optional<double> power_w;
    std::optional<double> power_limit_w;
    std::optional<int> temp_c;
    std::optional<uint64_t> vram_used_bytes;
    std::optional<uint64_t> vram_total_bytes;
};

struct SystemMetrics {
    std::string cpu_name;
    std::optional<double> cpu_pct;
    uint64_t ram_used_bytes = 0;
    uint64_t ram_total_bytes = 0;
    uint64_t swap_used_bytes = 0;
    uint64_t swap_total_bytes = 0;
};

struct Snapshot {
    GpuMetrics gpu;
    SystemMetrics system;
};

std::vector<VisibleDevice> parse_visible_devices(std::string_view env_value);
GpuMetrics sample_gpu(int device_index = 0) noexcept;
Snapshot sample(int device_index = 0);

}  // namespace seppia::serve::telemetry
