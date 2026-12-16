#pragma once

#include "seppia/engine.h"
#include "seppia/memory_plan.h"

#include <functional>
#include <iostream>
#include <vector>

namespace seppia::cli {

struct PlanHardware {
    std::vector<gpu::DeviceSnapshot> devices;
    gpu::HostSnapshot host{};
};

using PlanHardwareProbe = std::function<PlanHardware(const Options&)>;

int run_plan_options(const Options& options, bool as_json, const PlanHardwareProbe& probe_hw,
                     std::ostream& out = std::cout, std::ostream& err = std::cerr);

int run_plan(int argc, char** argv, PlanHardwareProbe probe_hw, std::ostream& out = std::cout,
             std::ostream& err = std::cerr);

}  // namespace seppia::cli
