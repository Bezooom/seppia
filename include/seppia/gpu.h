#pragma once

#include "seppia/draft.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace seppia::gpu {

enum class Support : uint8_t {
    tested,
    untested,
};

enum class Preset : uint8_t {
    auto_pick,
    rtx_3090,
    rtx_4090,
    rtx_5090,
    none,
};

inline constexpr auto k_preset_names = std::to_array<std::pair<std::string_view, Preset>>({
    {"auto", Preset::auto_pick},
    {"3090", Preset::rtx_3090},
    {"4090", Preset::rtx_4090},
    {"5090", Preset::rtx_5090},
    {"none", Preset::none},
});

inline constexpr auto k_vision_format_names =
    std::to_array<std::pair<std::string_view, VisionFormat>>({
        {"auto", VisionFormat::auto_pick},
        {"bf16", VisionFormat::bf16},
        {"fp8", VisionFormat::fp8},
        {"int8", VisionFormat::int8},
        {"int4", VisionFormat::int4},
        {"w4a8", VisionFormat::int4},
    });

enum class VisionMode : uint8_t {
    off = 0,
    resident,
    dynamic,
};

inline constexpr auto k_vision_mode_names = std::to_array<std::pair<std::string_view, VisionMode>>({
    {"off", VisionMode::off},
    {"resident", VisionMode::resident},
    {"dynamic", VisionMode::dynamic},
});

enum class CtxMode : uint8_t {
    fixed,
    auto_fit,
};

struct CtxLimit {
    CtxMode mode = CtxMode::fixed;
    int tokens = 65536;

    constexpr bool operator==(const CtxLimit&) const noexcept = default;
};

struct PathOverrides {
    std::optional<AttnPath> attn;
    std::optional<DenseM1Path> dense_m1;
    std::optional<DenseMmaPath> dense_mma;
    std::optional<MoeDownPath> moe_down_nvfp4;
    std::optional<MoeDownPath> moe_down_mxfp8;
    std::optional<MoeMmaPath> moe_mma;
    std::optional<PrefillGemmPath> prefill_gemm;
    std::optional<SlidingPrefillPath> sliding_prefill;
    std::optional<GatesRouterPath> gates_router;
    std::optional<L2HintMode> l2_hints;
    std::optional<PdlMode> pdl;
};

struct Precision {
    weights::DenseFormat dense = weights::DenseFormat::bf16;
    weights::ExpertFormat w13_expert = weights::ExpertFormat::nvfp4;
    weights::ExpertFormat w2_expert = weights::ExpertFormat::nvfp4;
    kv::Format kv = kv::Format::int8;
    VisionFormat vision = VisionFormat::auto_pick;
    weights::Exl3DenseMode exl3_dense = weights::Exl3DenseMode::native;
    Paths paths{};

    constexpr bool operator==(const Precision&) const noexcept = default;
};

struct Overrides {
    std::optional<weights::DenseFormat> dense;
    std::optional<weights::DenseFormat> draft;
    std::optional<kv::Format> kv;
    std::optional<VisionFormat> vision;
    std::optional<weights::Exl3DenseMode> exl3_dense;
    std::optional<CtxLimit> ctx;
    std::optional<int> prefill_chunk_tokens;
    std::optional<draft::Kind> drafter;
    std::optional<bool> is_embed_host;
    std::optional<VisionMode> vision_mode;
    PathOverrides paths{};
};

struct Profile {
    Support support = Support::untested;
    Precision precision{};
    CtxLimit ctx{};
    int prefill_chunk_tokens = 2048;
    draft::Kind drafter = draft::Kind::none;
    bool is_embed_host = false;
    bool has_vision = true;
    VisionMode vision_mode = VisionMode::resident;
};

Facts read(int device_index = 0);

bool is_supported(kv::Format fmt, const Facts& facts) noexcept;
bool is_supported(weights::DenseFormat fmt, const Facts& facts) noexcept;
bool is_supported(weights::ExpertFormat fmt, const Facts& facts) noexcept;
bool is_supported(VisionFormat fmt, const Facts& facts) noexcept;
bool is_supported(const Paths& paths, const Facts& facts) noexcept;

Profile pick(const Facts& facts, Preset preset, const Overrides& overrides = {},
             const ModelConfig& model = ModelConfig::inkling2_mini());
std::string format_cuda_version(int version);
std::string l2_hints_build_off_reason(int cuda_toolkit_version);
std::string l2_hints_off_reason(const Facts& facts);
std::string describe(const Precision& p);
int fit_ctx(std::size_t free_vram_bytes, std::size_t margin_bytes, kv::Format kv,
            int cap_tokens = 512000,
            const ModelConfig& model = ModelConfig::inkling2_mini()) noexcept;

constexpr std::string_view name_of(Preset preset) noexcept { return lookup_name(k_preset_names, preset); }
constexpr std::optional<Preset> parse(std::string_view s) noexcept { return lookup_value(k_preset_names, s); }
constexpr std::string_view name_of(VisionFormat fmt) noexcept { return lookup_name(k_vision_format_names, fmt); }
constexpr std::optional<VisionFormat> parse_vision(std::string_view s) noexcept {
    return lookup_value(k_vision_format_names, s);
}
constexpr std::string_view name_of(VisionMode mode) noexcept {
    return lookup_name(k_vision_mode_names, mode);
}
constexpr std::optional<VisionMode> parse_vision_mode(std::string_view s) noexcept {
    return lookup_value(k_vision_mode_names, s);
}

}  // namespace seppia::gpu
