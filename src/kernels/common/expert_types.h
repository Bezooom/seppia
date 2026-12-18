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

static_assert(std::is_trivially_copyable_v<Expert>);

}  // namespace seppia::kernels
