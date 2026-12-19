#pragma once

#include "cli/args.h"
#include "cli/sampling_defaults.h"
#include "seppia/tier.h"
#include "serve/router.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli {

struct PresetEntry {
    std::string key;
    std::string value;
};

struct PresetSection {
    std::string name;
    std::vector<PresetEntry> entries;
};

struct PresetFile {
    PresetSection global;
    std::vector<PresetSection> models;
};

struct PresetModel {
    std::string id;
    std::string model;
    std::vector<int> cards;
    std::vector<std::string> tokens;
};

struct PresetPlan {
    std::vector<PresetModel> models;
    std::string load_on_startup;
    std::optional<tier::CacheIsolation> cache_isolation;
};

struct ResolvedSampling {
    sampling::Defaults model;
    Sampling values;
    bool cli = false;
};

PresetFile parse_preset_ini(std::string_view text);
PresetFile load_preset_file(const std::filesystem::path& path);
PresetPlan resolve_preset(const PresetFile& file, const ArgParser& cli);
std::vector<std::string> strip_catalog_args(int argc, char** argv);
ResolvedSampling resolve_sampling(const ArgParser& ap, const ServeFlags& f, const Options& opts);
void apply_zdr(Options& opts);
std::vector<serve::ModelSpec> build_preset_specs(const PresetPlan& plan, const ArgParser& cli,
                                                 const std::vector<std::string>& cli_tokens, bool zdr);

}  // namespace seppia::cli
