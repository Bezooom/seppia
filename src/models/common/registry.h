#pragma once

#include "seppia/memory_plan.h"
#include "models/common/model.h"

#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>

namespace seppia::gguf {
class File;
}

namespace seppia::text {
struct ChatDialect;
class ChatFormat;
}

namespace seppia::models {

struct JsonProbeView;

enum class EmbedResidency : uint8_t {
    vram = 0,
    mapped_host = 1,
    pinned_host = 2,
};

constexpr bool embed_needs_host_stage(EmbedResidency residency) noexcept {
    return residency == EmbedResidency::pinned_host;
}

struct FootprintProbeInput {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    std::optional<std::filesystem::path> drafter_path;
    std::vector<std::filesystem::path> extra_weights;
    std::vector<std::pair<std::filesystem::path, float>> loras;
    ModelConfig config{};
    gpu::Profile profile{};
    bool has_drafter = false;
    bool use_pruned_unembed = true;
    gpu::Facts facts{};
};

using RuntimeFactory = std::unique_ptr<ModelRuntime> (*)(const RuntimeConfig&, edit::Plan);

struct Family {
    ArchFamily id = ArchFamily::unknown;
    std::string_view name;
    bool (*matches_arch)(std::string_view lower_arch) noexcept = nullptr;
    ModelConfig (*default_config)() noexcept = nullptr;
    void (*parse_json)(const JsonProbeView& view, ModelConfig& cfg) = nullptr;
    void (*parse_gguf)(const gguf::File& file, std::string_view prefix, ModelConfig& cfg) = nullptr;
    const text::ChatDialect& (*chat_dialect)() noexcept = nullptr;
    gpu::ModelFootprint (*probe_footprint)(const FootprintProbeInput& in) = nullptr;
    bool (*matches_json)(const JsonProbeView& view) noexcept = nullptr;
    Sampling (*default_sampling)() = nullptr;
};

static_assert(std::is_trivially_copyable_v<Family>);
static_assert(!std::is_polymorphic_v<Family>);

std::span<const Family> families() noexcept;
const Family* find_family(ArchFamily id) noexcept;
const Family* probe_family(std::string_view arch_name) noexcept;

ArchFamily classify_arch(std::string_view name) noexcept;
DetectedModel detect_model(const std::filesystem::path& model_path);
gpu::ModelFootprint probe_footprint(const DetectedModel& detected, const FootprintProbeInput& in);
text::ChatFormat load_chat_format(const std::filesystem::path& model_path);

void register_factory(ArchFamily family, RuntimeFactory factory);

std::unique_ptr<ModelRuntime> open_model(const RuntimeConfig& cfg, edit::Plan edit_plan);

}
