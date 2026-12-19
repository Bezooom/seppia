#include "cli/commands.h"
#include "cli/plan_core.h"

#include "core/memory.h"
#include "core/os.h"
#include "kernels/blas/blas.h"
#include "seppia/memory_plan.h"

namespace seppia::cli {
namespace {

PlanHardware probe_live_hardware(const Options& opt) {
    kernels::blas::prewarm(opt.device_index);
    PlanHardware hw{};
    hw.devices.reserve(1 + opt.peer_gpu_ids.size());
    hw.devices.push_back(gpu::snapshot_device(opt.device_index, opt.device_index, true));
    for (int pid : opt.peer_gpu_ids) {
        hw.devices.push_back(gpu::snapshot_device(pid, opt.device_index, false));
    }
    const os::CpuFeatures cpu_feat = os::probe_cpu_features();
    const os::CpuTopology cpu_topo = os::probe_cpu_topology();
    hw.host = gpu::HostSnapshot{
        .mem = os::host_mem_info(),
        .pinned_bytes = cuda::PinnedHost::total_pinned_bytes(),
        .pin_limit_bytes = os::host_pin_limit_bytes(),
        .pin_headroom_bytes = os::host_pin_headroom_bytes(),
        .page_bytes = os::page_size_bytes(),
        .has_pin_limit_override = os::has_host_pin_limit_override(),
        .is_windows = os::k_is_windows,
        .supports_avx2 = cpu_feat.has_avx2 && cpu_feat.has_fma && cpu_feat.has_f16c,
        .usable_physical_cores = cpu_topo.usable_physical_cores,
    };
    return hw;
}

}  // namespace

int run_gpu_plan_dry_run(const Options& options, bool as_json) {
    return run_plan_options(options, as_json, &probe_live_hardware);
}

int plan(int argc, char** argv) { return run_plan(argc, argv, &probe_live_hardware); }

}  // namespace seppia::cli
