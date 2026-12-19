#include "engine/options.h"

#include "core/os.h"
#include "core/parse.h"
#include "models/common/dflash2.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace seppia {
namespace {

constexpr int k_default_auto_ctx_cap_tokens = 512000;
constexpr int k_min_ctx_tokens = 16;
constexpr int k_max_draft_tokens = 16;
constexpr std::size_t k_max_vram_budget_bytes = std::size_t{1024} << 30;

constexpr std::pair<std::string_view, gpu::L2HintMode> k_l2_hint_names[] = {
    {"off", gpu::L2HintMode::off},
    {"evict_first", gpu::L2HintMode::evict_first},
};

constexpr std::pair<std::string_view, gpu::PdlMode> k_pdl_names[] = {
    {"off", gpu::PdlMode::off},
    {"on", gpu::PdlMode::on},
};

constexpr std::pair<std::string_view, gpu::MoeMmaPath> k_moe_mma_names[] = {
    {"bf16_dequant", gpu::MoeMmaPath::bf16_dequant},
    {"block_scaled_120a", gpu::MoeMmaPath::block_scaled_120a},
};

constexpr std::array<std::pair<std::string_view, weights::DenseFormat>, 3> k_drafter_quant_names{{
    {"int4", weights::DenseFormat::int4},
    {"int8", weights::DenseFormat::int8},
    {"bf16", weights::DenseFormat::bf16},
}};

std::size_t parse_unit_bytes(std::string_view key, std::string_view spec, bool allow_off) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty size");
    if (allow_off && (lower == "off" || lower == "none" || lower == "0")) return 0;
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail(key, spec,
                    allow_off ? "explicit unit suffix required (e.g. 512M, 4G, 16GiB, or off)"
                              : "explicit unit suffix required (e.g. 512M, 4G, 16GiB)");
    }
    return parse::bytes(key, spec);
}

std::optional<std::size_t> parse_unit_auto_off_bytes(std::string_view key, std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty budget");
    if (lower == "auto") return std::nullopt;
    if (lower == "off" || lower == "none" || lower == "0") return std::size_t{0};
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail(key, spec, "explicit unit suffix required (e.g. 512M, 4G, 16GiB, auto, or off)");
    }
    return parse::bytes(key, spec);
}

void apply_quant_spec(std::string_view key, std::string_view raw, gpu::Overrides& overrides) {
    for (const std::string_view item : parse::split(raw, ',')) {
        const std::string_view part = parse::trim_ascii(item);
        if (part.empty()) parse::fail(key, raw, "empty entry in quantization spec");
        const std::size_t eq = part.find('=');
        if (eq == std::string_view::npos) {
            parse::fail(key, raw,
                        "expected component=format (dense, exl3-dense, drafter, kv, vision)");
        }
        std::string comp = parse::ascii_lower(parse::trim_ascii(part.substr(0, eq)));
        std::replace(comp.begin(), comp.end(), '_', '-');
        const std::string fmt = parse::ascii_lower(parse::trim_ascii(part.substr(eq + 1)));
        if (comp == "dense") {
            if (fmt == "native") {
                overrides.dense.reset();
                overrides.dense_repack = gpu::DenseRepackMode::native;
            } else if (fmt == "auto") {
                overrides.dense.reset();
                overrides.dense_repack = gpu::DenseRepackMode::auto_pick;
            } else {
                const weights::DenseFormat df =
                    parse::named(key, raw, weights::k_dense_names, fmt);
                overrides.dense = df;
                overrides.dense_repack = (df == weights::DenseFormat::fp8)
                                             ? gpu::DenseRepackMode::fp8
                                             : gpu::DenseRepackMode::native;
            }
        } else if (comp == "exl3-dense") {
            overrides.exl3_dense = parse::named(key, raw, weights::k_exl3_dense_names, fmt);
        } else if (comp == "drafter" || comp == "draft") {
            overrides.draft = parse::named(key, raw, k_drafter_quant_names, fmt);
        } else if (comp == "kv") {
            overrides.kv = parse::named(key, raw, kv::k_format_names, fmt);
        } else if (comp == "vision") {
            overrides.vision = parse::named(key, raw, gpu::k_vision_format_names, fmt);
        } else {
            parse::fail(key, raw,
                        "unknown component '" + comp +
                            "' (expected dense, exl3-dense, drafter, kv, vision)");
        }
    }
}

bool parse_env_bool(const char* name) {
    const std::optional<bool> parsed = env::flag(name);
    if (!parsed.has_value()) {
        parse::fail(name, env::str(name), "expected boolean (0/1, true/false, on/off, yes/no)");
    }
    return *parsed;
}

template <class Target, class ParseFn>
void apply_env_enum(const char* name, Target& dst, ParseFn parse_fn, std::string_view err_msg) {
    if (const std::string v = env::str(name); !v.empty()) {
        const auto parsed = parse_fn(parse::ascii_lower(parse::trim_ascii(v)));
        if (!parsed.has_value()) parse::fail(name, v, err_msg);
        dst = *parsed;
    }
}

template <class Target, class Table>
void apply_env_named(const char* name, Target& dst, const Table& table) {
    if (const std::string v = env::str(name); !v.empty()) {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(v));
        dst = parse::named(name, v, table, lower);
    }
}

std::string first_non_empty_env(const char* a, const char* b) {
    if (std::string v = env::str(a); !v.empty()) return v;
    return env::str(b);
}

std::optional<std::size_t> parse_auto_off_mib_bytes(std::string_view key, std::string_view spec,
                                                    std::string_view empty_label) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, empty_label);
    if (lower == "auto") return std::nullopt;
    if (lower == "off" || lower == "none" || lower == "0") return std::size_t{0};
    const bool is_mib = std::isdigit(static_cast<unsigned char>(lower.back())) != 0;
    const std::optional<std::size_t> bytes = parse::try_bytes(is_mib ? lower + "mb" : lower);
    if (!bytes.has_value()) {
        parse::fail(key, spec, "wanted auto, off, MiB, or a size with a unit (e.g. 512, 1gb)");
    }
    return *bytes;
}

}  // namespace

gpu::CtxLimit parse_ctx_limit(std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail("ctx", spec, "empty context limit");
    if (lower == "auto") {
        return gpu::CtxLimit{gpu::CtxMode::auto_fit, k_default_auto_ctx_cap_tokens};
    }
    if (lower.starts_with("auto:")) {
        const std::string_view cap_str = std::string_view(lower).substr(5);
        const int cap = parse::number<int>("ctx", spec, cap_str);
        if (cap <= 0) parse::fail("ctx", spec, "auto cap must be positive");
        return gpu::CtxLimit{gpu::CtxMode::auto_fit, cap};
    }
    const int tokens = parse::number<int>("ctx", spec, lower);
    if (tokens <= 0) parse::fail("ctx", spec, "must be positive or 'auto'");
    return gpu::CtxLimit{gpu::CtxMode::fixed, tokens};
}

void parse_host_budget(std::string_view spec, tier::Settings& tier) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail("--kv-host-budget", spec, "empty budget");
    if (lower == "auto") {
        tier.host_mode = tier::HostMode::auto_size;
        tier.host_budget_bytes = 0;
        return;
    }
    if (lower == "off" || lower == "none" || lower == "0") {
        tier.host_mode = tier::HostMode::disabled;
        tier.host_budget_bytes = 0;
        return;
    }
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail("--kv-host-budget", spec,
                    "explicit unit suffix required (e.g. 512M, 4G, 16GiB, auto, or off)");
    }
    const std::size_t bytes = parse::bytes("--kv-host-budget", spec);
    if (bytes == 0) {
        tier.host_mode = tier::HostMode::disabled;
        tier.host_budget_bytes = 0;
        return;
    }
    tier.host_mode = tier::HostMode::fixed_bytes;
    tier.host_budget_bytes = bytes;
}

std::size_t parse_vram_budget(std::string_view key, std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty VRAM budget");
    if (lower == "auto" || lower == "off" || lower == "none" || lower == "0") return 0;
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail(key, spec, "wanted auto or a size with a unit (e.g. 8gb, 12gb, 16gb, 12288mb)");
    }
    const std::optional<std::size_t> bytes = parse::try_bytes(lower);
    if (!bytes.has_value() || *bytes == 0 || *bytes > k_max_vram_budget_bytes) {
        parse::fail(key, spec, "wanted auto or a size in (0, 1024gb] (e.g. 8gb, 12gb, 16gb, 12288mb)");
    }
    return *bytes;
}

std::size_t parse_vram_reserve(std::string_view key, std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty VRAM reserve");
    if (lower == "0" || lower == "off" || lower == "none") return 0;
    const bool is_mib = std::isdigit(static_cast<unsigned char>(lower.back())) != 0;
    const std::optional<std::size_t> bytes = parse::try_bytes(is_mib ? lower + "mb" : lower);
    if (!bytes.has_value() || *bytes > k_max_vram_budget_bytes) {
        parse::fail(key, spec, "wanted MiB integer or size in [0, 1024gb]");
    }
    return *bytes;
}

std::optional<std::size_t> parse_moe_host(std::string_view key, std::string_view spec) {
    return parse_auto_off_mib_bytes(key, spec, "empty MoE host budget");
}

std::vector<int> parse_peer_gpus(std::string_view key, std::string_view spec) {
    const std::string_view trimmed = parse::trim_ascii(spec);
    if (trimmed.empty()) parse::fail(key, spec, "empty peer GPU list");
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower == "none" || lower == "off") return {};
    std::vector<int> out;
    std::unordered_set<int> seen;
    for (const std::string_view item : parse::split(trimmed, ',')) {
        const std::string_view tok = parse::trim_ascii(item);
        if (tok.empty()) parse::fail(key, spec, "empty entry in peer GPU list");
        const int id = parse::number<int>(key, spec, tok);
        if (id < 0) parse::fail(key, spec, "peer GPU index must be non-negative");
        if (!seen.insert(id).second) parse::fail(key, spec, "duplicate peer GPU index");
        out.push_back(id);
    }
    return out;
}

std::pair<int, std::size_t> parse_plan_reclaim(std::string_view key, std::string_view spec) {
    const std::string_view trimmed = parse::trim_ascii(spec);
    const std::size_t colon = trimmed.find(':');
    if (colon == std::string_view::npos ||
        trimmed.find(':', colon + 1) != std::string_view::npos) {
        parse::fail(key, spec, "expected CARD:MIB (e.g. 0:2048)");
    }
    const int card = parse::number<int>(key, spec, parse::trim_ascii(trimmed.substr(0, colon)));
    if (card < 0) parse::fail(key, spec, "card index must be non-negative");
    const std::size_t bytes =
        parse_vram_reserve(key, parse::trim_ascii(trimmed.substr(colon + 1)));
    return {card, bytes};
}

void parse_vision_spec(std::string_view key, std::string_view spec,
                       std::optional<gpu::VisionMode>& mode_out,
                       std::optional<std::filesystem::path>& path_out) {
    const std::string_view trimmed = parse::trim_ascii(spec);
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower.empty()) parse::fail(key, spec, "empty vision specification");
    if (lower == "auto") {
        mode_out.reset();
        return;
    }
    if (lower == "off" || lower == "0" || lower == "false" || lower == "no") {
        mode_out = gpu::VisionMode::off;
        return;
    }
    if (lower == "on" || lower == "1" || lower == "true" || lower == "yes" ||
        lower == "resident") {
        mode_out = gpu::VisionMode::resident;
        return;
    }
    if (lower == "dynamic") {
        mode_out = gpu::VisionMode::dynamic;
        return;
    }
    path_out = os::path_from_utf8(trimmed);
    if (!mode_out.has_value() || *mode_out == gpu::VisionMode::off) {
        mode_out = gpu::VisionMode::resident;
    }
}

PleIoPreference parse_ple_io(std::string_view key, std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty PLE I/O mode");
    return parse::named(key, spec, k_ple_io_names, lower);
}

std::optional<std::size_t> parse_ple_cache(std::string_view key, std::string_view spec) {
    return parse_auto_off_mib_bytes(key, spec, "empty PLE cache budget");
}

edit::ControlVector parse_control_vector_item(std::string_view key, std::string_view raw,
                                              bool require_scale) {
    const std::string_view part = parse::trim_ascii(raw);
    if (part.empty()) parse::fail(key, raw, "empty control vector entry");
    const std::size_t colon = part.rfind(':');
    bool has_scale = false;
    if (colon != std::string_view::npos) {
        const bool is_drive =
            colon == 1 && std::isalpha(static_cast<unsigned char>(part[0])) != 0;
        const std::string_view tail = part.substr(colon + 1);
        const bool has_sep = tail.find('/') != std::string_view::npos ||
                             tail.find('\\') != std::string_view::npos;
        has_scale = !is_drive && !has_sep;
    }
    if (has_scale) {
        const std::string_view path_sv = parse::trim_ascii(part.substr(0, colon));
        const std::string_view scale_sv = parse::trim_ascii(part.substr(colon + 1));
        if (path_sv.empty()) parse::fail(key, raw, "empty control vector path");
        const float scale = parse::number<float>(key, raw, scale_sv);
        return edit::ControlVector{os::path_from_utf8(path_sv), scale};
    }
    if (require_scale) parse::fail(key, raw, "expected PATH:SCALE");
    return edit::ControlVector{os::path_from_utf8(part), 1.0f};
}

void append_control_vectors(std::string_view key, std::string_view spec,
                            std::vector<edit::ControlVector>& out, bool require_scale) {
    for (const std::string_view item : parse::split(spec, ',')) {
        out.push_back(parse_control_vector_item(key, item, require_scale));
    }
}

std::pair<int, int> parse_control_layer_range(std::string_view key, std::string_view spec) {
    const std::string_view trimmed = parse::trim_ascii(spec);
    const std::size_t colon = trimmed.find(':');
    if (colon == std::string_view::npos ||
        trimmed.find(':', colon + 1) != std::string_view::npos) {
        parse::fail(key, spec, "expected START:END (e.g. 1:39 or 10:25)");
    }
    const int start = parse::number<int>(key, spec, trimmed.substr(0, colon));
    const int end = parse::number<int>(key, spec, trimmed.substr(colon + 1));
    if (start > 0 && end > 0 && start > end) {
        parse::fail(key, spec, "start layer must be <= end layer");
    }
    return {start, end};
}

Options options_from_env(Options base) {
    if (base.model_path.empty()) {
        const std::string model = first_non_empty_env("SEPPIA_MODEL", "SEPPIA_MODEL_PATH");
        if (!model.empty()) base.model_path = os::path_from_utf8(model);
    }
    if (!base.vision_path.has_value()) {
        if (const std::string v = env::str("SEPPIA_VISION_PATH"); !v.empty()) {
            base.vision_path = os::path_from_utf8(v);
        }
    }
    if (!base.ple_path.has_value()) {
        if (const std::string v = env::str("SEPPIA_PLE_PATH"); !v.empty()) {
            base.ple_path = os::path_from_utf8(v);
        }
    }
    if (const std::string v = env::str("SEPPIA_PLE_IO"); !v.empty()) {
        base.ple_io = parse_ple_io("SEPPIA_PLE_IO", v);
    }
    if (const std::string v = env::str("SEPPIA_PLE_CACHE"); !v.empty()) {
        base.ple_cache_bytes = parse_ple_cache("SEPPIA_PLE_CACHE", v);
    }
    if (const std::string v = env::str("SEPPIA_DEVICE"); !v.empty()) {
        base.device_index = parse::number<int>("SEPPIA_DEVICE", v, v);
    }
    apply_env_enum("SEPPIA_PROFILE", base.preset, gpu::parse,
                   "must be one of auto, 3090, 4090, 5090, none");
    if (const std::string v = env::str("SEPPIA_QUANT"); !v.empty()) {
        apply_quant_spec("SEPPIA_QUANT", v, base.overrides);
    }
    if (const std::string v = env::str("SEPPIA_DENSE"); !v.empty()) {
        const std::string lo = parse::ascii_lower(parse::trim_ascii(v));
        if (lo == "native") {
            base.overrides.dense.reset();
            base.overrides.dense_repack = gpu::DenseRepackMode::native;
        } else if (lo == "auto") {
            base.overrides.dense.reset();
            base.overrides.dense_repack = gpu::DenseRepackMode::auto_pick;
        } else {
            const auto parsed = weights::parse_dense(lo);
            if (!parsed.has_value()) parse::fail("SEPPIA_DENSE", v, "unknown dense weight format");
            base.overrides.dense = *parsed;
            base.overrides.dense_repack = (*parsed == weights::DenseFormat::fp8)
                                              ? gpu::DenseRepackMode::fp8
                                              : gpu::DenseRepackMode::native;
        }
    }
    apply_env_named("SEPPIA_EXL3_DENSE", base.overrides.exl3_dense, weights::k_exl3_dense_names);
    apply_env_named("SEPPIA_DRAFT_QUANT", base.overrides.draft, k_drafter_quant_names);
    apply_env_named("SEPPIA_DRAFTER_QUANT", base.overrides.draft, k_drafter_quant_names);
    apply_env_enum("SEPPIA_KV", base.overrides.kv, kv::parse, "unknown KV format");
    apply_env_enum("SEPPIA_VISION_QUANT", base.overrides.vision, gpu::parse_vision,
                   "unknown vision format");
    if (const std::string v = env::str("SEPPIA_CTX"); !v.empty()) {
        base.overrides.ctx = parse_ctx_limit(v);
    }
    if (const std::string v = env::str("SEPPIA_PREFILL_CHUNK"); !v.empty()) {
        base.overrides.prefill_chunk_tokens = parse::number<int>("SEPPIA_PREFILL_CHUNK", v, v);
    }
    if (const std::string v = env::str("SEPPIA_DRAFTER"); !v.empty()) {
        if (parse::ascii_lower(v) == "auto") {
            base.overrides.drafter.reset();
        } else {
            const auto parsed = draft::parse(v);
            if (!parsed.has_value()) {
                parse::fail("SEPPIA_DRAFTER", v,
                            "must be one of auto, none, dspark, dflash2, mtp, suffix, hybrid");
            }
            base.overrides.drafter = *parsed;
        }
    }
    if (const std::string v = env::str("SEPPIA_DRAFTER_PATH"); !v.empty()) {
        base.drafter.weights_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_SHORTLIST"); !v.empty()) {
        base.drafter.shortlist_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_SUFFIX_CORPUS"); !v.empty()) {
        base.drafter.suffix_corpus_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_MIN_CONFIDENCE"); !v.empty()) {
        base.drafter.min_confidence = parse::number<float>("SEPPIA_MIN_CONFIDENCE", v, v);
        base.drafter.min_confidence_explicit = true;
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_TOKENS"); !v.empty()) {
        base.drafter.max_tokens = parse::number<int>("SEPPIA_DRAFT_TOKENS", v, v);
        base.drafter.max_tokens_explicit = true;
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_EXPERTS"); !v.empty()) {
        base.drafter.max_active_experts = parse::number<int>("SEPPIA_DRAFT_EXPERTS", v, v);
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_PROFILE"); !v.empty()) {
        base.drafter.expert_profile_path = os::path_from_utf8(v);
    }
    if (!env::str("SEPPIA_PROMPT_SKIP").empty()) {
        base.allow_prompt_skip = parse_env_bool("SEPPIA_PROMPT_SKIP");
    }
    if (const std::string v = env::str("SEPPIA_DFLASH2_HOST_CODEBOOKS"); !v.empty()) {
        if (parse::ascii_lower(parse::trim_ascii(v)) == "auto") {
            base.drafter.host_codebooks.reset();
        } else {
            base.drafter.host_codebooks = parse_env_bool("SEPPIA_DFLASH2_HOST_CODEBOOKS");
        }
    }
    if (!env::str("SEPPIA_DFLASH2_SUFFIX").empty()) {
        base.drafter.has_dflash2_suffix = parse_env_bool("SEPPIA_DFLASH2_SUFFIX");
    }
    if (const std::string v = env::str("SEPPIA_EMBED_HOST"); !v.empty()) {
        if (parse::ascii_lower(v) == "auto") {
            base.overrides.is_embed_host.reset();
        } else {
            base.overrides.is_embed_host = parse_env_bool("SEPPIA_EMBED_HOST");
        }
    }
    if (const std::string v = env::str("SEPPIA_VISION"); !v.empty()) {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(v));
        if (lower == "auto") {
            base.overrides.vision_mode.reset();
        } else if (lower == "resident") {
            base.overrides.vision_mode = gpu::VisionMode::resident;
        } else if (lower == "dynamic") {
            base.overrides.vision_mode = gpu::VisionMode::dynamic;
        } else {
            base.overrides.vision_mode =
                parse_env_bool("SEPPIA_VISION") ? gpu::VisionMode::resident : gpu::VisionMode::off;
        }
    }
    if (const std::string v = env::str("SEPPIA_VRAM_BUDGET"); !v.empty()) {
        base.vram_budget_bytes = parse_vram_budget("SEPPIA_VRAM_BUDGET", v);
    }
    if (const std::string v = env::str("SEPPIA_VRAM_RESERVE_MIB"); !v.empty()) {
        base.vram_reserve_bytes = parse_vram_reserve("SEPPIA_VRAM_RESERVE_MIB", v);
    }
    if (const std::string v = env::str("SEPPIA_VRAM_RESERVE"); !v.empty()) {
        const std::size_t bytes = parse_unit_bytes("SEPPIA_VRAM_RESERVE", v, true);
        if (bytes > k_max_vram_budget_bytes) {
            parse::fail("SEPPIA_VRAM_RESERVE", v, "wanted size in [0, 1024gb]");
        }
        base.vram_reserve_bytes = bytes;
    }
    if (const std::string v = env::str("SEPPIA_MOE_HOST_MB"); !v.empty()) {
        base.moe_host_bytes = parse_moe_host("SEPPIA_MOE_HOST_MB", v);
    }
    if (const std::string v = env::str("SEPPIA_MOE_HOST_BUDGET"); !v.empty()) {
        base.moe_host_bytes = parse_unit_auto_off_bytes("SEPPIA_MOE_HOST_BUDGET", v);
    }
    apply_env_named("SEPPIA_SPILL_MODE", base.spill_mode, k_spill_mode_names);
    if (!env::str("SEPPIA_LM_HEAD_Q6").empty()) {
        base.lm_head_q6 = parse_env_bool("SEPPIA_LM_HEAD_Q6");
    }
    if (const std::string v = env::str("SEPPIA_LAYER_POLICY"); !v.empty()) {
        auto saved_dir = base.weight_overrides.quant_override_dir;
        base.weight_overrides = weights::parse_overrides(v);
        if (!base.weight_overrides.quant_override_dir.has_value()) {
            base.weight_overrides.quant_override_dir = std::move(saved_dir);
        }
    }
    if (const std::string v = env::str("SEPPIA_QUANT_OVERRIDE_DIR"); !v.empty()) {
        base.weight_overrides.quant_override_dir = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_ABLATE"); !v.empty()) {
        base.edit.ablation_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_STEER"); !v.empty()) {
        base.edit.steer_path = os::path_from_utf8(v);
    }
    if (const std::string v = env::str("SEPPIA_STEER_SCALE"); !v.empty()) {
        base.edit.steer_scale = parse::number<float>("SEPPIA_STEER_SCALE", v, v);
    }
    if (const std::string v = env::str("SEPPIA_CONTROL_VECTOR"); !v.empty()) {
        append_control_vectors("SEPPIA_CONTROL_VECTOR", v, base.edit.control_vectors);
    }
    if (const std::string v = env::str("SEPPIA_CONTROL_VECTOR_LAYER_RANGE"); !v.empty()) {
        const auto [lo, hi] = parse_control_layer_range("SEPPIA_CONTROL_VECTOR_LAYER_RANGE", v);
        base.edit.control_layer_start = lo;
        base.edit.control_layer_end = hi;
    }
    if (const std::string v = env::str("SEPPIA_KV_HOST_BUDGET"); !v.empty()) {
        parse_host_budget(v, base.tier);
    }
    if (const std::string v = env::str("SEPPIA_KV_DISK_DIR"); !v.empty()) {
        const std::string lo = parse::ascii_lower(v);
        if (lo == "off") {
            base.tier.disk_dir.reset();
            base.tier.disk_budget_bytes.reset();
        } else if (lo == "auto") {
            base.tier.disk_dir = os::home_dir() / ".cache" / "seppia" / "kv";
        } else {
            base.tier.disk_dir = os::path_from_utf8(v);
        }
    }
    if (const std::string v = env::str("SEPPIA_KV_DISK_BUDGET"); !v.empty()) {
        base.tier.disk_budget_bytes = parse_unit_bytes("SEPPIA_KV_DISK_BUDGET", v, false);
    }
    if (const std::string v = env::str("SEPPIA_MIN_PARK_TOKENS"); !v.empty()) {
        base.tier.min_park_tokens = parse::number<int>("SEPPIA_MIN_PARK_TOKENS", v, v);
    }
    if (!env::str("SEPPIA_CUDA_GRAPHS").empty()) {
        base.use_cuda_graphs = parse_env_bool("SEPPIA_CUDA_GRAPHS");
    }
    if (!env::str("SEPPIA_STRICT_FASTPATH").empty()) {
        base.strict_fastpath = parse_env_bool("SEPPIA_STRICT_FASTPATH");
    }
    if (!env::str("SEPPIA_MULTI_SLOT_SPEC").empty()) {
        base.use_multi_slot_spec = parse_env_bool("SEPPIA_MULTI_SLOT_SPEC");
    }
    if (!env::str("SEPPIA_KV_GROW").empty()) {
        base.kv_grow = parse_env_bool("SEPPIA_KV_GROW");
    }
    if (!env::str("SEPPIA_PRUNED_UNEMBED").empty()) {
        base.use_pruned_unembed = parse_env_bool("SEPPIA_PRUNED_UNEMBED");
    }
    if (const std::string v = env::str("SEPPIA_MAX_BATCH"); !v.empty()) {
        if (parse::ascii_lower(parse::trim_ascii(v)) == "auto") {
            base.max_batch_slots = 0;
        } else {
            base.max_batch_slots = parse::number<int>("SEPPIA_MAX_BATCH", v, v);
        }
    }
    if (const std::string v = env::str("SEPPIA_CACHE_ISOLATION"); !v.empty()) {
        const auto parsed = tier::parse_cache_isolation(parse::ascii_lower(parse::trim_ascii(v)));
        if (!parsed.has_value()) {
            throw std::invalid_argument("SEPPIA_CACHE_ISOLATION must be global, tenant, or off");
        }
        base.cache_isolation = *parsed;
    }
    if (const std::string v = env::str("SEPPIA_ITL_TARGET_MS"); !v.empty()) {
        base.itl_target_ms = parse::number<int>("SEPPIA_ITL_TARGET_MS", v, v);
    }
    apply_env_named("SEPPIA_L2_HINTS", base.overrides.paths.l2_hints, k_l2_hint_names);
    apply_env_named("SEPPIA_PDL", base.overrides.paths.pdl, k_pdl_names);
    apply_env_named("SEPPIA_MOE_MMA", base.overrides.paths.moe_mma, k_moe_mma_names);
    return base;
}

void validate_options(const Options& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("--device must be non-negative");
    }
    if (options.max_batch_slots < 0 || options.max_batch_slots > 64) {
        throw std::invalid_argument("--max-batch must be in [0, 64] (0 = auto)");
    }
    if (options.itl_target_ms < 0) {
        throw std::invalid_argument("--itl-target-ms must be non-negative");
    }
    if (options.cache_isolation != tier::CacheIsolation::global &&
        options.cache_isolation != tier::CacheIsolation::tenant &&
        options.cache_isolation != tier::CacheIsolation::off) {
        throw std::invalid_argument("--cache-isolation must be global, tenant, or off");
    }
    if (options.vram_reserve_bytes.has_value() &&
        *options.vram_reserve_bytes > k_max_vram_budget_bytes) {
        throw std::invalid_argument("--vram-reserve exceeds maximum allowed bound");
    }
    std::unordered_set<int> peer_seen;
    for (int pid : options.peer_gpu_ids) {
        if (pid < 0) throw std::invalid_argument("--peer-gpus indices must be non-negative");
        if (pid == options.device_index) {
            throw std::invalid_argument("--peer-gpus must not include primary --device");
        }
        if (!peer_seen.insert(pid).second) {
            throw std::invalid_argument("--peer-gpus contains duplicate device id");
        }
    }
    std::unordered_set<int> reclaim_seen;
    for (const auto& [card, bytes] : options.plan_reclaim_bytes) {
        if (card < 0) throw std::invalid_argument("--plan-reclaim card index must be non-negative");
        if (bytes > k_max_vram_budget_bytes) {
            throw std::invalid_argument("--plan-reclaim exceeds maximum allowed bound");
        }
        if (!reclaim_seen.insert(card).second) {
            throw std::invalid_argument("--plan-reclaim contains duplicate card index");
        }
    }
    if (options.kv_pool_tokens.has_value() && *options.kv_pool_tokens < k_min_ctx_tokens) {
        throw std::invalid_argument("kv_pool_tokens must be >= 16");
    }
    if (options.kv_pool_floor_tokens < 0) {
        throw std::invalid_argument("kv_pool_floor_tokens must be non-negative");
    }
    if (options.kv_pool_tokens.has_value() &&
        options.kv_pool_floor_tokens > *options.kv_pool_tokens) {
        throw std::invalid_argument("kv_pool_floor_tokens must be <= kv_pool_tokens");
    }
    if (options.overrides.ctx.has_value() && options.overrides.ctx->tokens <= 0) {
        throw std::invalid_argument("--ctx tokens must be positive");
    }
    if (options.overrides.prefill_chunk_tokens.has_value() &&
        *options.overrides.prefill_chunk_tokens <= 0) {
        throw std::invalid_argument("--prefill-chunk must be positive");
    }
    if (options.overrides.draft.has_value()) {
        const weights::DenseFormat df = *options.overrides.draft;
        if (df != weights::DenseFormat::int4 && df != weights::DenseFormat::int8 &&
            df != weights::DenseFormat::bf16) {
            throw std::invalid_argument("--quant drafter=... must be int4, int8, or bf16");
        }
    }
    if (options.drafter.weights_path.has_value()) {
        const auto& p = *options.drafter.weights_path;
        if (options.overrides.drafter == draft::Kind::none) {
            throw std::invalid_argument("--drafter-path cannot be used with --drafter none");
        }
        std::error_code ec;
        if (p.empty() || !std::filesystem::exists(p, ec)) {
            throw std::invalid_argument("--drafter-path does not exist: " + os::path_utf8(p));
        }
    }
    if (!std::isfinite(options.drafter.min_confidence) ||
        options.drafter.min_confidence < 0.0f || options.drafter.min_confidence > 1.0f) {
        throw std::invalid_argument("--min-confidence must be in [0, 1]");
    }
    if (options.drafter.max_tokens < 1 || options.drafter.max_tokens > k_max_draft_tokens) {
        throw std::invalid_argument("--draft-tokens must be in [1, 16]");
    }
    if (options.drafter.max_active_experts != 0 &&
        (options.drafter.max_active_experts < 3 || options.drafter.max_active_experts > 128)) {
        throw std::invalid_argument("--draft-experts must be 0 or in [3, 128]");
    }
    if (options.drafter.expert_profile_path.has_value()) {
        const auto& p = *options.drafter.expert_profile_path;
        std::error_code ec;
        if (p.empty() || !std::filesystem::is_regular_file(p, ec)) {
            throw std::invalid_argument("--draft-profile does not exist: " + os::path_utf8(p));
        }
        std::ifstream f(p);
        if (!f) {
            throw std::invalid_argument("--draft-profile cannot be opened: " + os::path_utf8(p));
        }
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::string_view trimmed = parse::trim_ascii(content);
        if (trimmed.empty()) {
            throw std::invalid_argument("--draft-profile is empty");
        }
        std::vector<int> ids;
        if (trimmed.front() == '[' || trimmed.front() == '{') {
            nlohmann::json j;
            try {
                j = nlohmann::json::parse(trimmed);
            } catch (const std::exception& e) {
                throw std::invalid_argument(std::string("--draft-profile invalid JSON: ") +
                                            e.what());
            }
            const nlohmann::json* arr = nullptr;
            if (j.is_array()) {
                arr = &j;
            } else if (j.is_object() && j.contains("experts") && j["experts"].is_array()) {
                arr = &j["experts"];
            }
            if (arr == nullptr || arr->empty()) {
                throw std::invalid_argument("--draft-profile missing expert ID list");
            }
            for (const auto& elem : *arr) {
                if (!elem.is_number_integer()) {
                    throw std::invalid_argument("--draft-profile non-integer expert ID");
                }
                ids.push_back(elem.get<int>());
            }
        } else {
            std::size_t pos = 0;
            while (pos < trimmed.size()) {
                while (pos < trimmed.size() &&
                       (trimmed[pos] == ' ' || trimmed[pos] == '\t' || trimmed[pos] == '\r' ||
                        trimmed[pos] == '\n' || trimmed[pos] == ',')) {
                    ++pos;
                }
                if (pos >= trimmed.size()) break;
                std::size_t end = pos;
                while (end < trimmed.size() && trimmed[end] != ' ' && trimmed[end] != '\t' &&
                       trimmed[end] != '\r' && trimmed[end] != '\n' && trimmed[end] != ',') {
                    ++end;
                }
                ids.push_back(parse::number<int>("--draft-profile",
                                                 trimmed.substr(pos, end - pos),
                                                 trimmed.substr(pos, end - pos)));
                pos = end;
            }
        }
        if (ids.empty()) {
            throw std::invalid_argument("--draft-profile contains no expert IDs");
        }
        std::unordered_set<int> seen;
        seen.reserve(ids.size());
        for (int id : ids) {
            if (id < 0 || id >= 128) {
                throw std::invalid_argument("--draft-profile expert ID out of range [0, 128)");
            }
            if (!seen.insert(id).second) {
                throw std::invalid_argument("--draft-profile contains duplicate expert ID");
            }
        }
        if (options.drafter.max_active_experts > 0 &&
            static_cast<int>(ids.size()) < options.drafter.max_active_experts) {
            throw std::invalid_argument("--draft-profile has fewer IDs than --draft-experts");
        }
    }
    if (options.tier.min_park_tokens < 0) {
        throw std::invalid_argument("--min-park-tokens must be non-negative");
    }
    if (options.tier.host_mode == tier::HostMode::fixed_bytes &&
        options.tier.host_budget_bytes == 0) {
        throw std::invalid_argument("--kv-host-budget must be positive for fixed_bytes mode");
    }
    if (options.tier.disk_budget_bytes.has_value() && *options.tier.disk_budget_bytes == 0) {
        throw std::invalid_argument("--kv-disk-budget must be positive when set");
    }
    if (!std::isfinite(options.edit.steer_scale)) {
        throw std::invalid_argument("--steer-scale must be finite");
    }
    for (const edit::ControlVector& cv : options.edit.control_vectors) {
        if (cv.path.empty()) {
            throw std::invalid_argument("--control-vector: path must be non-empty");
        }
        if (!std::isfinite(cv.scale)) {
            throw std::invalid_argument("--control-vector: scale must be finite");
        }
    }
    if (options.edit.control_layer_start > 0 && options.edit.control_layer_end > 0 &&
        options.edit.control_layer_start > options.edit.control_layer_end) {
        throw std::invalid_argument("--control-vector-layer-range start layer must be <= end layer");
    }
    for (const LoraAdapterSpec& lora : options.loras) {
        if (lora.path.empty()) {
            throw std::invalid_argument("--lora path must be non-empty");
        }
        if (!std::isfinite(lora.strength)) {
            throw std::invalid_argument("--lora scale must be finite");
        }
    }
    for (const std::filesystem::path& extra : options.extra_weights) {
        if (extra.empty()) {
            throw std::invalid_argument("--extra-weights path must be non-empty");
        }
        std::error_code ec;
        if (!std::filesystem::exists(extra, ec)) {
            throw std::invalid_argument("--extra-weights path does not exist: " +
                                        os::path_utf8(extra));
        }
    }
}

ResolvedOptions resolve_options(const Options& options, const gpu::Facts& facts,
                                const ModelConfig& model) {
    validate_options(options);
    const gpu::Profile profile = gpu::pick(facts, options.preset, options.overrides, model);
    if (options.drafter.suffix_corpus_path.has_value() && profile.drafter == draft::Kind::none) {
        throw std::invalid_argument(
            "--suffix-corpus needs a drafter: use --drafter auto|suffix|hybrid|dflash2, "
            "not --drafter none or --profile none");
    }
    weights::LayerOverrides eff_overrides = options.weight_overrides;
    if (options.lm_head_q6 && !eff_overrides.head.has_value()) {
        eff_overrides.head = weights::DenseFormat::q6_k;
    }
    const weights::Policy policy =
        weights::resolve(profile.precision.dense, profile.is_embed_host, eff_overrides);
    return ResolvedOptions{options, profile, policy};
}

models::FootprintProbeInput build_footprint_probe_input(const ResolvedOptions& resolved,
                                                        const models::DetectedModel& detected,
                                                        bool has_drafter) {
    const Options& options = resolved.options;
    std::optional<std::filesystem::path> drafter_path = options.drafter.weights_path;
    if (has_drafter && !drafter_path.has_value() &&
        (!options.overrides.drafter.has_value() ||
         *options.overrides.drafter == draft::Kind::dflash2 ||
         *options.overrides.drafter == draft::Kind::hybrid)) {
        drafter_path = dflash2::discover_checkpoint(options.model_path);
    }
    std::vector<std::pair<std::filesystem::path, float>> probe_loras;
    probe_loras.reserve(options.loras.size());
    for (const LoraAdapterSpec& lora : options.loras) {
        probe_loras.emplace_back(lora.path, lora.strength);
    }
    return models::FootprintProbeInput{
        .model_path = options.model_path,
        .vision_path = options.vision_path,
        .ple_path = options.ple_path,
        .drafter_path = std::move(drafter_path),
        .extra_weights = options.extra_weights,
        .loras = std::move(probe_loras),
        .config = detected.config,
        .profile = resolved.profile,
        .has_drafter = has_drafter,
        .use_pruned_unembed = options.use_pruned_unembed,
    };
}

gpu::PlanRequest build_plan_request(const ResolvedOptions& resolved, bool has_drafter) {
    gpu::PlanRequest req{};
    req.ctx = resolved.profile.ctx;
    req.max_batch_slots =
        resolved.options.max_batch_slots > 0 ? resolved.options.max_batch_slots : 64;
    req.max_decode_m = has_drafter ? 8 : 1;
    req.kv_format = resolved.profile.precision.kv;
    req.is_kv_format_explicit = resolved.options.overrides.kv.has_value();
    req.kv_grow = resolved.options.kv_grow;
    req.kv_pool_tokens = resolved.options.kv_pool_tokens;
    req.kv_pool_floor_tokens = resolved.options.kv_pool_floor_tokens;
    req.kv_host_mode = resolved.options.tier.host_mode;
    req.kv_host_budget_bytes = resolved.options.tier.host_budget_bytes;
    if (resolved.options.vram_budget_bytes > 0) {
        req.vram_budget_bytes = resolved.options.vram_budget_bytes;
    }
    req.vram_reserve_bytes = resolved.options.vram_reserve_bytes;
    req.moe_host_bytes = resolved.options.moe_host_bytes;
    req.spill_mode = resolved.options.spill_mode;
    req.lm_head_q6 = resolved.options.lm_head_q6 &&
                     resolved.weight_policy.head == weights::DenseFormat::q6_k;
    req.has_dynamic_moe_lora = std::any_of(
        resolved.options.loras.begin(), resolved.options.loras.end(),
        [](const LoraAdapterSpec& l) noexcept { return l.mode == LoraMode::dynamic; });
    req.is_embed_host = resolved.options.overrides.is_embed_host;
    req.vision_mode = resolved.profile.vision_mode;
    req.has_drafter = has_drafter;
    req.dense_repack = resolved.options.overrides.dense_repack;
    req.ple_io = resolved.options.ple_io;
    req.ple_cache_bytes = resolved.options.ple_cache_bytes;
    req.peer_gpu_ids = resolved.options.peer_gpu_ids;
    req.reclaim_bytes = resolved.options.plan_reclaim_bytes;
    return req;
}

}  // namespace seppia
