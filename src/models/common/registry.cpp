#include "core/os.h"
#include "models/common/registry.h"

#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/parse.h"
#include "models/common/footprint_helpers.h"
#include "models/common/probe_helpers.h"
#include "models/inkling2/probe.h"
#include "models/qwen4/probe.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <array>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models {
namespace {

void standard_transformer_json(const JsonProbeView& view, ModelConfig& cfg) {
    finalize_standard_transformer(&view, cfg);
}

void standard_transformer_gguf(const gguf::File&, std::string_view, ModelConfig& cfg) {
    finalize_standard_transformer(nullptr, cfg);
}

std::string resolve_json_arch(const nlohmann::json& root, const nlohmann::json& text) {
    std::string arch_str;
    if (auto it = root.find("model_type"); it != root.end() && it->is_string()) {
        arch_str = it->get<std::string>();
    }
    if (probe_family(arch_str) == nullptr) {
        if (auto it = text.find("model_type"); it != text.end() && it->is_string()) {
            const std::string sub = it->get<std::string>();
            if (probe_family(sub) != nullptr) arch_str = sub;
        }
    }
    if (probe_family(arch_str) == nullptr) {
        if (auto it = root.find("architectures");
            it != root.end() && it->is_array() && !it->empty() && (*it)[0].is_string()) {
            arch_str = (*it)[0].get<std::string>();
        }
    }
    return arch_str;
}

void parse_json_config(const nlohmann::json& root, DetectedModel& out) {
    const nlohmann::json& text =
        (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"] : root;
    const JsonProbeView view{root, text};

    out.arch_name = resolve_json_arch(root, text);
    const Family* fam = probe_family(out.arch_name);
    out.family = fam != nullptr ? fam->id : ArchFamily::unknown;

    ModelConfig cfg = (fam != nullptr && fam->default_config != nullptr) ? fam->default_config() : ModelConfig{};
    parse_common_json(view, cfg);
    if (fam == nullptr) {
        finalize_standard_transformer(&view, cfg);
    } else if (fam->parse_json != nullptr) {
        fam->parse_json(view, cfg);
    }
    out.config = cfg;
}

void parse_gguf_config(const std::filesystem::path& gguf_path, DetectedModel& out) {
    const gguf::File file(gguf_path);
    const std::string arch(file.kv_string("general.architecture").value_or(""));
    out.arch_name = arch;
    const Family* fam = probe_family(arch);
    out.family = fam != nullptr ? fam->id : ArchFamily::unknown;

    ModelConfig cfg = (fam != nullptr && fam->default_config != nullptr) ? fam->default_config() : ModelConfig{};
    const std::string pfx = arch.empty() ? std::string() : arch + ".";
    parse_common_gguf(file, pfx, cfg);
    if (fam == nullptr) {
        finalize_standard_transformer(nullptr, cfg);
    } else if (fam->parse_gguf != nullptr) {
        fam->parse_gguf(file, pfx, cfg);
    }
    out.config = cfg;
}

std::vector<text::ChatDialect> registered_dialects(ArchFamily preferred) {
    std::vector<text::ChatDialect> out;
    if (const Family* fam = find_family(preferred); fam != nullptr && fam->chat_dialect != nullptr) {
        out.push_back(fam->chat_dialect());
    }
    for (const Family& fam : families()) {
        if (fam.id == preferred || fam.chat_dialect == nullptr) continue;
        out.push_back(fam.chat_dialect());
    }
    return out;
}

struct RegistryState {
    std::mutex mu;
    std::array<RuntimeFactory, 8> factories{};
};

RegistryState& registry_state() {
    static RegistryState state;
    return state;
}

}

std::span<const Family> families() noexcept {
    static const Family k_families[] = {
        inkling2::family(),
        qwen4::family(),
        Family{
            .id = ArchFamily::qwen3,
            .name = "qwen3",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("qwen3") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
        Family{
            .id = ArchFamily::llama,
            .name = "llama",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("llama") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
        Family{
            .id = ArchFamily::gemma,
            .name = "gemma",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("gemma") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
        Family{
            .id = ArchFamily::deepseek,
            .name = "deepseek",
            .matches_arch = +[](std::string_view s) noexcept { return s.find("deepseek") != std::string_view::npos; },
            .default_config = nullptr,
            .parse_json = &standard_transformer_json,
            .parse_gguf = &standard_transformer_gguf,
        },
    };
    return k_families;
}

const Family* find_family(ArchFamily id) noexcept {
    for (const Family& fam : families()) {
        if (fam.id == id) return &fam;
    }
    return nullptr;
}

const Family* probe_family(std::string_view arch_name) noexcept {
    if (arch_name.empty()) return nullptr;
    const std::string low = parse::ascii_lower(arch_name);
    for (const Family& fam : families()) {
        if (fam.matches_arch != nullptr && fam.matches_arch(low)) return &fam;
    }
    return nullptr;
}

ArchFamily classify_arch(std::string_view name) noexcept {
    const Family* fam = probe_family(name);
    return fam != nullptr ? fam->id : ArchFamily::unknown;
}

DetectedModel detect_model(const std::filesystem::path& model_path) {
    DetectedModel out{};
    if (model_path.empty()) {
        throw std::invalid_argument("models::detect_model: empty model_path");
    }

    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    if (checkpoint::is_gguf_file(resolved)) {
        parse_gguf_config(resolved, out);
        return out;
    }

    const std::filesystem::path dir =
        std::filesystem::is_directory(resolved) ? resolved : resolved.parent_path();
    const std::filesystem::path cfg_path = dir / "config.json";
    if (std::filesystem::is_regular_file(cfg_path)) {
        std::ifstream f(cfg_path);
        if (!f) throw std::runtime_error("models::detect_model: cannot open " + os::path_utf8(cfg_path));
        nlohmann::json j = nlohmann::json::parse(f);
        parse_json_config(j, out);
        return out;
    }

    if (const Family* def = find_family(ArchFamily::inkling2)) {
        out.family = def->id;
        out.arch_name = std::string(def->name);
        if (def->default_config != nullptr) out.config = def->default_config();
    }
    return out;
}

gpu::ModelFootprint probe_footprint(const DetectedModel& detected, const FootprintProbeInput& in) {
    FootprintProbeInput eff = in;
    if (eff.config.hidden == 0) eff.config = detected.config;
    if (const Family* fam = find_family(detected.family);
        fam != nullptr && fam->probe_footprint != nullptr) {
        return fam->probe_footprint(eff);
    }
    return probe_standard_footprint(eff.model_path, eff.config, eff.profile, eff.loras,
                                    eff.vision_path, eff.ple_path);
}

text::ChatFormat load_chat_format(const std::filesystem::path& model_path) {
    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    ArchFamily preferred = ArchFamily::unknown;
    try {
        preferred = detect_model(resolved).family;
    } catch (...) {
    }
    const std::vector<text::ChatDialect> dialects = registered_dialects(preferred);
    return text::ChatFormat::load(resolved, dialects);
}

void register_factory(ArchFamily family, RuntimeFactory factory) {
    const auto idx = static_cast<std::size_t>(family);
    auto& st = registry_state();
    std::lock_guard lock(st.mu);
    if (idx < st.factories.size()) st.factories[idx] = factory;
}

std::unique_ptr<ModelRuntime> open_model(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    const DetectedModel detected = detect_model(cfg.model_path);
    RuntimeFactory fn = nullptr;
    {
        const auto idx = static_cast<std::size_t>(detected.family);
        auto& st = registry_state();
        std::lock_guard lock(st.mu);
        if (idx < st.factories.size()) fn = st.factories[idx];
    }
    if (fn == nullptr) {
        const std::string label =
            detected.arch_name.empty() ? std::string(name_of(detected.family)) : detected.arch_name;
        throw std::runtime_error("models::open_model: unsupported model architecture '" + label + "'");
    }
    RuntimeConfig effective = cfg;
    if (effective.model.hidden == 0) effective.model = detected.config;
    return fn(effective, std::move(edit_plan));
}

}
