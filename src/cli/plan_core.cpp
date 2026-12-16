#include "cli/plan_core.h"

#include "cli/args.h"
#include "engine/options.h"
#include "models/common/registry.h"

#include <exception>
#include <string>

namespace seppia::cli {

int run_plan_options(const Options& options, bool as_json, const PlanHardwareProbe& probe_hw,
                     std::ostream& out, std::ostream& err) {
    try {
        validate_options(options);
        if (options.model_path.empty()) {
            err << "seppia plan: error: MODEL path is required\n";
            return 2;
        }
        if (!probe_hw) {
            err << "seppia plan: error: hardware probe unavailable\n";
            return 2;
        }
        const PlanHardware hw = probe_hw(options);
        if (hw.devices.empty()) {
            err << "seppia plan: error: no GPU devices detected\n";
            return 2;
        }
        const ResolvedOptions resolved = resolve_options(options, hw.devices[0].facts);
        const models::DetectedModel detected = models::detect_model(options.model_path);
        const bool has_drafter = resolved.profile.drafter != draft::Kind::none;
        std::vector<std::pair<std::filesystem::path, float>> probe_loras;
        probe_loras.reserve(options.loras.size());
        for (const LoraAdapterSpec& lora : options.loras) {
            probe_loras.emplace_back(lora.path, lora.strength);
        }
        const models::FootprintProbeInput probe_in{
            .model_path = options.model_path,
            .vision_path = options.vision_path,
            .ple_path = options.ple_path,
            .loras = std::move(probe_loras),
            .config = detected.config,
            .profile = resolved.profile,
            .has_drafter = has_drafter,
        };
        const gpu::ModelFootprint footprint = models::probe_footprint(detected, probe_in);
        const gpu::PlanRequest req = build_plan_request(resolved, has_drafter);
        const gpu::MemoryPlan plan = gpu::plan_memory(hw.devices, hw.host, footprint, req);
        out << gpu::format_plan(plan, as_json) << "\n";
        if (!plan.is_feasible) {
            if (!as_json) err << "seppia plan: infeasible: " << plan.reject_reason << "\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        err << "seppia plan: error: " << e.what() << "\n";
        return 2;
    }
}

int run_plan(int argc, char** argv, PlanHardwareProbe probe_hw, std::ostream& out,
             std::ostream& err) {
    EngineFlags ef;
    bool as_json = false;
    ArgParser ap("seppia plan",
                 "Dry-run GPU/RAM/NVMe memory planner (reads checkpoint headers only).");
    add_engine_flags(ap, ef);
    ap.section("plan options");
    ap.flag("--json", "emit machine-readable JSON memory plan", &as_json);
    try {
        ap.parse_or_throw(argc, argv);
    } catch (const HelpRequested& h) {
        out << ap.help(h.all);
        return 0;
    } catch (const ArgError& e) {
        err << ap.usage() << "seppia plan: error: " << e.what() << "\n";
        return 2;
    }
    try {
        const Options opt = build_engine_options(ap, ef);
        return run_plan_options(opt, as_json, probe_hw, out, err);
    } catch (const std::exception& e) {
        err << "seppia plan: error: " << e.what() << "\n";
        return 2;
    }
}

}  // namespace seppia::cli
