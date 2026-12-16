#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "seppia/tier.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <mutex>
#include <string>

namespace {

using namespace seppia;

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_full_snapshot_bytes = 64 * k_mib;

void test_refused_parking_pins_leave_no_pageable_note() {
    if (cuda::has_driver()) {
        int devices = 0;
        SEPPIA_TEST_CHECK(cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0);
        (void)cudaGetLastError();
    }

    test::ScopedEnv ram_env("SEPPIA_HOST_RAM_MB", "1024");
    test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
    SEPPIA_TEST_EQ(os::host_mem_info().effective_available_bytes(), 1024 * k_mib);

    perf::state().reset();
    tier::Settings settings{};
    settings.host_mode = tier::HostMode::auto_size;
    settings.planned_host_budget_bytes = 256 * k_mib;
    const auto store = tier::make(settings, tier::Fingerprint{}, k_full_snapshot_bytes);
    SEPPIA_TEST_CHECK(store == nullptr);
    SEPPIA_TEST_EQ(test::perf_engine_note_count("tier_host_disabled"), std::size_t{1});
    SEPPIA_TEST_CHECK(test::perf_engine_note_reason("tier_host_disabled").find("cudaHostRegister") !=
                      std::string::npos);
    SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});

    perf::state().reset();
    tier::Settings zero_planned{};
    zero_planned.host_mode = tier::HostMode::auto_size;
    zero_planned.planned_host_budget_bytes = 0;
    const auto zero_store = tier::make(zero_planned, tier::Fingerprint{}, k_full_snapshot_bytes);
    SEPPIA_TEST_CHECK(zero_store == nullptr);
    SEPPIA_TEST_EQ(test::perf_engine_note_count("tier_host_disabled"), std::size_t{1});
    SEPPIA_TEST_EQ(test::perf_note_count("host_pin_pageable"), std::size_t{0});
}

}  // namespace

int main() {
    os::set_env("CUDA_VISIBLE_DEVICES", "-1");
    return test::run("tier_auto_pin_note",
                     [] { test_refused_parking_pins_leave_no_pageable_note(); });
}
