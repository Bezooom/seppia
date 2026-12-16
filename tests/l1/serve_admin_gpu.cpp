#include "serve/telemetry.h"
#include "test_support.h"

namespace {

void test_gpu_telemetry_live_sample() {
    const auto snap = seppia::serve::telemetry::sample();
    SEPPIA_TEST_CHECK(snap.system.ram_total_bytes > 0);
    if (snap.gpu.util_pct.has_value()) {
        SEPPIA_TEST_CHECK(*snap.gpu.util_pct >= 0 && *snap.gpu.util_pct <= 100);
    }
    if (snap.gpu.temp_c.has_value()) {
        SEPPIA_TEST_CHECK(*snap.gpu.temp_c > 0 && *snap.gpu.temp_c < 130);
    }
}

}  // namespace

int main() {
    return seppia::test::run("serve_admin_gpu", [] { test_gpu_telemetry_live_sample(); });
}
