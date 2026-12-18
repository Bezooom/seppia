#pragma once

#include <cstdint>
#include <type_traits>

namespace seppia::kernels {

enum class ExpertFormat : uint8_t {
    nvfp4,
    mxfp8,
    bf16,
    fp8,
    fp8_block,
    int8,
    q4_0,
    q5_0,
    q8_0,
    q2_k,
    q3_k,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
    exl3,
    q4_1,
    q5_1,
    q2_0,
    iq1_s,
    iq1_m,
    iq2_xxs,
    iq2_xs,
    iq2_s,
    iq3_xxs,
    iq3_s,
    mxfp8_block32,
};

enum class Exl3Codebook : uint8_t {
    inst3 = 0,
    mcg = 1,
    mul1 = 2,
};

inline constexpr uint32_t k_exl3_mcg_mult = 0xCBAC1FEDu;
inline constexpr uint8_t k_exl3_flag_strips = 1u << 0;
inline constexpr uint8_t k_exl3_flag_shared_w13_suh = 1u << 1;
inline constexpr uint8_t k_exl3_flag_moe_strips = 1u << 2;
static_assert((k_exl3_flag_strips & k_exl3_flag_shared_w13_suh) == 0u);
static_assert((k_exl3_flag_strips & k_exl3_flag_moe_strips) == 0u);
static_assert((k_exl3_flag_shared_w13_suh & k_exl3_flag_moe_strips) == 0u);

enum class GateUpLayout : uint8_t {
    interleaved,
    split,
    nongated,
};

constexpr int w13_rows(GateUpLayout layout, int inter) noexcept {
    return layout == GateUpLayout::nongated ? inter : (2 * inter);
}

enum class ExpertLayout : uint8_t {
    row_major = 0,
    s8tc_16x256 = 1,
};

enum class MoeAct : uint8_t {
    swiglu = 0,
    squared_relu_tanh = 1,
};

enum class UpActMode : uint8_t {
    nongated_sqrelu_tanh = 0,
    gated_interleaved = 1,
    gated_interleaved_softcap = 2,
    gated_split = 3,
    gated_split_softcap = 4,
};

enum class MoeTileSpec : uint8_t {
    generic = 0,
    h2304_i1152_e128,
    h2048_i512_e256,
};

constexpr bool is_supported_moe_act_layout(GateUpLayout layout, MoeAct act) noexcept {
    return (layout == GateUpLayout::nongated && act == MoeAct::squared_relu_tanh) ||
           (layout != GateUpLayout::nongated && act == MoeAct::swiglu);
}

struct MoeShape {
    int hidden = 2304;
    int inter = 1152;
    int experts = 128;
    int top_k = 8;
    bool softcap_act = true;
    float swiglu_limit = 0.0f;
    MoeAct act = MoeAct::swiglu;
    float act_clamp = 0.0f;

    constexpr bool matches(int h, int i, int e, int k = 8) const noexcept {
        return hidden == h && inter == i && experts == e && top_k == k;
    }

    constexpr MoeTileSpec tile_spec() const noexcept {
        if (act != MoeAct::swiglu) return MoeTileSpec::generic;
        if (matches(2304, 1152, 128)) return MoeTileSpec::h2304_i1152_e128;
        if (matches(2048, 512, 256)) return MoeTileSpec::h2048_i512_e256;
        return MoeTileSpec::generic;
    }

    constexpr bool has_fast_tile() const noexcept {
        return tile_spec() != MoeTileSpec::generic;
    }
};

constexpr UpActMode resolve_up_act_mode(GateUpLayout layout, const MoeShape& shape) noexcept {
    if (layout == GateUpLayout::nongated) return UpActMode::nongated_sqrelu_tanh;
    if (layout == GateUpLayout::split) {
        return shape.softcap_act ? UpActMode::gated_split_softcap : UpActMode::gated_split;
    }
    return shape.softcap_act ? UpActMode::gated_interleaved_softcap : UpActMode::gated_interleaved;
}

struct Expert {
    const void* w13 = nullptr;
    const void* w13_scale = nullptr;
    const float* w13_factor = nullptr;
    const void* w2 = nullptr;
    const void* w2_scale = nullptr;
    const float* w2_factor = nullptr;
    ExpertFormat w13_format = ExpertFormat::nvfp4;
    ExpertFormat w2_format = ExpertFormat::nvfp4;
    GateUpLayout gate_up = GateUpLayout::interleaved;
    ExpertLayout w13_layout = ExpertLayout::row_major;
    ExpertLayout w2_layout = ExpertLayout::row_major;
    uint8_t exl3_w13_bits = 0;
    uint8_t exl3_w2_bits = 0;
    uint8_t exl3_codebook = 0;
    uint8_t exl3_flags = 0;
    const void* w13_svh = nullptr;
    const void* w2_svh = nullptr;
};

struct PrefillMissStage {
    Expert staged_experts{};
    const int32_t* slot_table_dev = nullptr;
    const int32_t* miss_slot_map_dev = nullptr;
};

static_assert(std::is_trivially_copyable_v<MoeShape>);
static_assert(std::is_trivially_copyable_v<Expert>);
static_assert(std::is_trivially_copyable_v<PrefillMissStage>);

}  // namespace seppia::kernels
