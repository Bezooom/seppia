#include "core/safetensors.h"
#include "kernels/common/iq_grids.h"
#include "models/common/nvfp4_reorder.h"
#include "test_support.h"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::model;

void check_bits_eq(float a, float b, int line) {
    const uint32_t ua = std::bit_cast<uint32_t>(a);
    const uint32_t ub = std::bit_cast<uint32_t>(b);
    if (ua != ub) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "bit mismatch 0x%08x (%.8g) != 0x%08x (%.8g)", ua, a, ub, b);
        seppia::test::fail_at(__FILE__, line, msg);
    }
}

void store_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>(v >> 8);
}

void store_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

constexpr uint16_t k_f16_1_0 = 0x3C00;
constexpr uint16_t k_f16_0_5 = 0x3800;
constexpr uint16_t k_f16_0_25 = 0x3400;
constexpr uint16_t k_f16_0_125 = 0x3000;

BlockNvfp4Ggml make_pattern_block(uint32_t seed) {
    BlockNvfp4Ggml blk{};
    const uint8_t sample_scales[8] = {0x00, 0x01, 0x07, 0x38, 0x40, 0x5A, 0x7E, 0x7F};
    for (int sb = 0; sb < 4; ++sb) {
        blk.d[sb] = sample_scales[(seed + static_cast<uint32_t>(sb)) & 7u];
    }
    for (int i = 0; i < 32; ++i) {
        const uint8_t lo = static_cast<uint8_t>((seed * 3u + static_cast<uint32_t>(i)) & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((seed * 5u + static_cast<uint32_t>(i) + 7u) & 0x0Fu);
        blk.qs[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    return blk;
}

void test_nvfp4_row_bit_exact() {
    for (int cols : {64, 128, 1152, 2304}) {
        const int nb = cols / 64;
        std::vector<BlockNvfp4Ggml> blocks(static_cast<std::size_t>(nb));
        for (int b = 0; b < nb; ++b) {
            blocks[static_cast<std::size_t>(b)] = make_pattern_block(static_cast<uint32_t>(b * 13 + cols));
        }

        std::vector<uint8_t> native_codes(static_cast<std::size_t>(cols / 2));
        std::vector<uint8_t> native_scales(static_cast<std::size_t>(cols / 16));
        reorder_nvfp4_row(blocks.data(), cols, native_codes.data(), native_scales.data());

        for (float factor : {1.0f, 0.125f, 3.75f}) {
            std::vector<float> ref(static_cast<std::size_t>(cols));
            std::vector<float> got(static_cast<std::size_t>(cols));
            dequant_row_f32(weights::Storage::nvfp4_ggml, blocks.data(), cols, ref.data(), factor);
            dequant_nvfp4_native_row_f32(native_codes.data(), native_scales.data(), cols, got.data(), factor);
            for (int i = 0; i < cols; ++i) {
                check_bits_eq(got[static_cast<std::size_t>(i)], ref[static_cast<std::size_t>(i)], __LINE__);
            }
        }
    }
}

void test_nvfp4_gate_up_interleave_and_down() {
    constexpr int k_experts = 3;
    constexpr int k_inter = 4;
    constexpr int k_hidden = 128;
    constexpr int k_blocks_per_row = k_hidden / 64;
    constexpr int k_rows_per_expert = 2 * k_inter;

    std::vector<BlockNvfp4Ggml> src(static_cast<std::size_t>(k_experts * k_rows_per_expert * k_blocks_per_row));
    for (std::size_t i = 0; i < src.size(); ++i) {
        src[i] = make_pattern_block(static_cast<uint32_t>(i + 1));
    }

    std::vector<uint8_t> codes(static_cast<std::size_t>(k_experts * k_rows_per_expert * (k_hidden / 2)));
    std::vector<uint8_t> scales(static_cast<std::size_t>(k_experts * k_rows_per_expert * (k_hidden / 16)));
    reorder_nvfp4_gate_up_experts(src.data(), k_experts, k_inter, k_hidden, codes.data(), scales.data());

    const float expert_factors[k_experts] = {0.5f, 1.25f, 2.5f};
    std::vector<float> resolved(k_experts, 0.0f);
    resolve_nvfp4_factors(expert_factors, k_experts, resolved);
    for (int e = 0; e < k_experts; ++e) check_bits_eq(resolved[static_cast<std::size_t>(e)], expert_factors[e], __LINE__);

    std::vector<float> ref(k_hidden);
    std::vector<float> got(k_hidden);
    for (int e = 0; e < k_experts; ++e) {
        for (int r = 0; r < k_inter; ++r) {
            const std::size_t src_gate = static_cast<std::size_t>(e * k_rows_per_expert + r);
            const std::size_t src_up = static_cast<std::size_t>(e * k_rows_per_expert + k_inter + r);
            const std::size_t dst_gate = static_cast<std::size_t>(e * k_rows_per_expert + 2 * r);
            const std::size_t dst_up = dst_gate + 1;

            dequant_row_f32(weights::Storage::nvfp4_ggml, &src[src_gate * k_blocks_per_row], k_hidden,
                            ref.data(), resolved[static_cast<std::size_t>(e)]);
            dequant_nvfp4_native_row_f32(&codes[dst_gate * (k_hidden / 2)],
                                         &scales[dst_gate * (k_hidden / 16)], k_hidden, got.data(),
                                         resolved[static_cast<std::size_t>(e)]);
            for (int c = 0; c < k_hidden; ++c) {
                check_bits_eq(got[static_cast<std::size_t>(c)], ref[static_cast<std::size_t>(c)], __LINE__);
            }

            dequant_row_f32(weights::Storage::nvfp4_ggml, &src[src_up * k_blocks_per_row], k_hidden,
                            ref.data(), resolved[static_cast<std::size_t>(e)]);
            dequant_nvfp4_native_row_f32(&codes[dst_up * (k_hidden / 2)],
                                         &scales[dst_up * (k_hidden / 16)], k_hidden, got.data(),
                                         resolved[static_cast<std::size_t>(e)]);
            for (int c = 0; c < k_hidden; ++c) {
                check_bits_eq(got[static_cast<std::size_t>(c)], ref[static_cast<std::size_t>(c)], __LINE__);
            }
        }
    }

    std::vector<uint8_t> down_codes(codes.size());
    std::vector<uint8_t> down_scales(scales.size());
    reorder_nvfp4_down_experts(src.data(), k_experts, k_rows_per_expert, k_hidden, down_codes.data(),
                               down_scales.data());
    for (int row = 0; row < k_experts * k_rows_per_expert; ++row) {
        dequant_row_f32(weights::Storage::nvfp4_ggml, &src[static_cast<std::size_t>(row * k_blocks_per_row)],
                        k_hidden, ref.data(), 1.0f);
        dequant_nvfp4_native_row_f32(&down_codes[static_cast<std::size_t>(row * (k_hidden / 2))],
                                     &down_scales[static_cast<std::size_t>(row * (k_hidden / 16))], k_hidden,
                                     got.data(), 1.0f);
        for (int c = 0; c < k_hidden; ++c) {
            check_bits_eq(got[static_cast<std::size_t>(c)], ref[static_cast<std::size_t>(c)], __LINE__);
        }
    }

    resolve_nvfp4_factors({}, k_experts, resolved);
    for (float v : resolved) check_bits_eq(v, 1.0f, __LINE__);
    const float scalar[1] = {0.75f};
    resolve_nvfp4_factors(scalar, k_experts, resolved);
    for (float v : resolved) check_bits_eq(v, 0.75f, __LINE__);
}

void test_dequant_q4_0() {
    uint8_t blk[18]{};
    store_u16_le(blk, k_f16_0_5);
    for (int j = 0; j < 16; ++j) {
        blk[2 + j] = static_cast<uint8_t>(j | ((15 - j) << 4));
    }
    float out[32]{};
    dequant_row_f32(weights::Storage::q4_0, blk, 32, out);
    for (int j = 0; j < 16; ++j) {
        SEPPIA_TEST_NEAR(out[j], static_cast<float>(j - 8) * 0.5f, 0.0f);
        SEPPIA_TEST_NEAR(out[j + 16], static_cast<float>((15 - j) - 8) * 0.5f, 0.0f);
    }
}

void test_dequant_q4_1() {
    uint8_t blk[20]{};
    constexpr uint16_t k_f16_neg_1_5 = 0xBE00u;
    store_u16_le(blk, k_f16_0_5);
    store_u16_le(blk + 2, k_f16_neg_1_5);
    for (int j = 0; j < 16; ++j) {
        blk[4 + j] = static_cast<uint8_t>(j | ((15 - j) << 4));
    }
    float out[32]{};
    dequant_row_f32(weights::Storage::q4_1, blk, 32, out);
    for (int j = 0; j < 16; ++j) {
        SEPPIA_TEST_NEAR(out[j], static_cast<float>(j) * 0.5f - 1.5f, 0.0f);
        SEPPIA_TEST_NEAR(out[j + 16], static_cast<float>(15 - j) * 0.5f - 1.5f, 0.0f);
    }
}

void test_dequant_q5_0() {
    uint8_t blk[22]{};
    store_u16_le(blk, k_f16_0_25);
    const uint32_t qh = 0xA5A55A5Au;
    store_u32_le(blk + 2, qh);
    for (int j = 0; j < 16; ++j) {
        blk[6 + j] = static_cast<uint8_t>((j & 0x0F) | (((j + 3) & 0x0F) << 4));
    }
    float out[32]{};
    dequant_row_f32(weights::Storage::q5_0, blk, 32, out);
    for (int j = 0; j < 16; ++j) {
        const int h0 = static_cast<int>((qh >> j) & 1u) << 4;
        const int h1 = static_cast<int>((qh >> (j + 16)) & 1u) << 4;
        SEPPIA_TEST_NEAR(out[j], static_cast<float>((j | h0) - 16) * 0.25f, 0.0f);
        SEPPIA_TEST_NEAR(out[j + 16], static_cast<float>((((j + 3) & 0x0F) | h1) - 16) * 0.25f, 0.0f);
    }
}

void test_dequant_q8_0() {
    uint8_t blk[34]{};
    store_u16_le(blk, k_f16_0_125);
    for (int j = 0; j < 32; ++j) {
        blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(j * 7 - 110));
    }
    float out[32]{};
    dequant_row_f32(weights::Storage::q8_0, blk, 32, out);
    for (int j = 0; j < 32; ++j) {
        SEPPIA_TEST_NEAR(out[j], static_cast<float>(j * 7 - 110) * 0.125f, 0.0f);
    }
}

void pack_k4_scales(uint8_t scales[12], const uint8_t sc[8], const uint8_t mn[8]) {
    std::memset(scales, 0, 12);
    for (int j = 0; j < 4; ++j) {
        scales[j] = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        scales[j + 4] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
        scales[j + 8] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
    }
}

void test_dequant_q4_k() {
    uint8_t blk[144]{};
    store_u16_le(blk + 0, k_f16_0_5);
    store_u16_le(blk + 2, k_f16_0_25);
    const uint8_t sc[8] = {1, 5, 12, 63, 17, 33, 48, 62};
    const uint8_t mn[8] = {2, 0, 15, 31, 18, 41, 55, 60};
    pack_k4_scales(blk + 4, sc, mn);
    for (int i = 0; i < 128; ++i) {
        blk[16 + i] = static_cast<uint8_t>((i & 0x0F) | (((15 - (i & 0x0F)) & 0x0F) << 4));
    }
    float out[256]{};
    dequant_row_f32(weights::Storage::q4_k, blk, 256, out);
    for (int g = 0; g < 4; ++g) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t byte = blk[16 + g * 32 + l];
            const float want_lo = (0.5f * sc[2 * g]) * static_cast<float>(byte & 0x0Fu) - (0.25f * mn[2 * g]);
            const float want_hi = (0.5f * sc[2 * g + 1]) * static_cast<float>(byte >> 4) - (0.25f * mn[2 * g + 1]);
            SEPPIA_TEST_NEAR(out[g * 64 + l], want_lo, 0.0f);
            SEPPIA_TEST_NEAR(out[g * 64 + 32 + l], want_hi, 0.0f);
        }
    }
}

void test_dequant_q5_k() {
    uint8_t blk[176]{};
    store_u16_le(blk + 0, k_f16_0_5);
    store_u16_le(blk + 2, k_f16_0_25);
    const uint8_t sc[8] = {3, 7, 19, 44, 21, 37, 50, 61};
    const uint8_t mn[8] = {1, 4, 9, 16, 25, 36, 49, 63};
    pack_k4_scales(blk + 4, sc, mn);
    for (int l = 0; l < 32; ++l) blk[16 + l] = static_cast<uint8_t>((l * 37 + 11) & 0xFFu);
    for (int i = 0; i < 128; ++i) blk[48 + i] = static_cast<uint8_t>((i * 5 + 3) & 0xFFu);

    float out[256]{};
    dequant_row_f32(weights::Storage::q5_k, blk, 256, out);
    for (int g = 0; g < 4; ++g) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t byte = blk[48 + g * 32 + l];
            const int hi0 = ((blk[16 + l] >> (2 * g)) & 1u) ? 16 : 0;
            const int hi1 = ((blk[16 + l] >> (2 * g + 1)) & 1u) ? 16 : 0;
            const float want_lo = (0.5f * sc[2 * g]) * static_cast<float>((byte & 0x0Fu) + hi0) - (0.25f * mn[2 * g]);
            const float want_hi = (0.5f * sc[2 * g + 1]) * static_cast<float>((byte >> 4) + hi1) - (0.25f * mn[2 * g + 1]);
            SEPPIA_TEST_NEAR(out[g * 64 + l], want_lo, 0.0f);
            SEPPIA_TEST_NEAR(out[g * 64 + 32 + l], want_hi, 0.0f);
        }
    }
}

void test_dequant_q6_k() {
    uint8_t blk[210]{};
    for (int i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>((i * 17 + 5) & 0xFFu);
    for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>((i * 29 + 3) & 0xFFu);
    for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 8));
    store_u16_le(blk + 208, k_f16_0_25);

    float out[256]{};
    dequant_row_f32(weights::Storage::q6_k, blk, 256, out);
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            SEPPIA_TEST_NEAR(out[half * 128 + l + 0], 0.25f * sc[is + 0] * q1, 0.0f);
            SEPPIA_TEST_NEAR(out[half * 128 + l + 32], 0.25f * sc[is + 2] * q2, 0.0f);
            SEPPIA_TEST_NEAR(out[half * 128 + l + 64], 0.25f * sc[is + 4] * q3, 0.0f);
            SEPPIA_TEST_NEAR(out[half * 128 + l + 96], 0.25f * sc[is + 6] * q4, 0.0f);
        }
    }
}

void test_dequant_iq4_nl_and_xs() {
    uint8_t nl[18]{};
    store_u16_le(nl, k_f16_0_5);
    for (int j = 0; j < 16; ++j) {
        nl[2 + j] = static_cast<uint8_t>(j | ((15 - j) << 4));
    }
    float out_nl[32]{};
    dequant_row_f32(weights::Storage::iq4_nl, nl, 32, out_nl);
    for (int j = 0; j < 16; ++j) {
        SEPPIA_TEST_NEAR(out_nl[j], 0.5f * k_iq4nl_values[static_cast<std::size_t>(j)], 0.0f);
        SEPPIA_TEST_NEAR(out_nl[j + 16], 0.5f * k_iq4nl_values[static_cast<std::size_t>(15 - j)], 0.0f);
    }

    uint8_t xs[136]{};
    store_u16_le(xs, k_f16_0_25);
    const int ls_vals[8] = {0, 15, 31, 32, 33, 47, 55, 63};
    uint16_t sh = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t lo = static_cast<uint8_t>(ls_vals[ib] & 0x0F);
        const uint8_t hi = static_cast<uint8_t>((ls_vals[ib] >> 4) & 0x03);
        xs[4 + ib / 2] |= static_cast<uint8_t>(lo << (4 * (ib % 2)));
        sh |= static_cast<uint16_t>(hi << (2 * ib));
    }
    store_u16_le(xs + 2, sh);
    for (int i = 0; i < 128; ++i) {
        xs[8 + i] = static_cast<uint8_t>((i & 0x0F) | (((i + 5) & 0x0F) << 4));
    }
    float out_xs[256]{};
    dequant_row_f32(weights::Storage::iq4_xs, xs, 256, out_xs);
    for (int ib = 0; ib < 8; ++ib) {
        const float dl = 0.25f * static_cast<float>(ls_vals[ib] - 32);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = xs[8 + ib * 16 + j];
            SEPPIA_TEST_NEAR(out_xs[ib * 32 + j], dl * k_iq4nl_values[q & 0x0Fu], 0.0f);
            SEPPIA_TEST_NEAR(out_xs[ib * 32 + j + 16], dl * k_iq4nl_values[q >> 4], 0.0f);
        }
    }
}

void test_dequant_mxfp4() {
    uint8_t raw[34]{};
    raw[0] = 127;
    raw[17] = 128;
    for (int j = 0; j < 16; ++j) {
        raw[1 + j] = static_cast<uint8_t>(j | ((15 - j) << 4));
        raw[18 + j] = static_cast<uint8_t>(((j + 4) & 0x0F) | (((j + 9) & 0x0F) << 4));
    }
    float out[64]{};
    dequant_row_f32(weights::Storage::mxfp4, raw, 64, out);
    for (int j = 0; j < 16; ++j) {
        SEPPIA_TEST_NEAR(out[j], k_mxfp4_values[static_cast<std::size_t>(j)] * 0.5f, 0.0f);
        SEPPIA_TEST_NEAR(out[j + 16], k_mxfp4_values[static_cast<std::size_t>(15 - j)] * 0.5f, 0.0f);
        SEPPIA_TEST_NEAR(out[32 + j], k_mxfp4_values[static_cast<std::size_t>((j + 4) & 0x0F)] * 1.0f, 0.0f);
        SEPPIA_TEST_NEAR(out[32 + j + 16], k_mxfp4_values[static_cast<std::size_t>((j + 9) & 0x0F)] * 1.0f, 0.0f);
    }
    SEPPIA_TEST_NEAR(seppia::ue8m0_to_f32_half(0), std::ldexp(1.0f, -128), 0.0f);
    SEPPIA_TEST_NEAR(seppia::ue8m0_to_f32_half(1), std::ldexp(1.0f, -127), 0.0f);
    SEPPIA_TEST_NEAR(seppia::ue8m0_to_f32_half(2), std::ldexp(1.0f, -126), 0.0f);
    SEPPIA_TEST_NEAR(f16_to_f32(k_f16_1_0), 1.0f, 0.0f);
}

uint64_t fnv64_bytes(const void* data, std::size_t n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    const auto* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

void test_iq_codebook_hashes() {
    namespace iq = seppia::kernels::iq_tables;
    SEPPIA_TEST_EQ(fnv64_bytes(iq::k_kmask_iq2xs, sizeof(iq::k_kmask_iq2xs)),
                   uint64_t{0x0AF7003A53C25E16ULL});
    SEPPIA_TEST_EQ(fnv64_bytes(iq::k_ksigns_iq2xs, sizeof(iq::k_ksigns_iq2xs)),
                   uint64_t{0xF19BA8F8C3292BA5ULL});
    SEPPIA_TEST_EQ(fnv64_bytes(iq::k_iq2xxs_grid, sizeof(iq::k_iq2xxs_grid)),
                   uint64_t{0xBB4EE025B5AC6E8EULL});
    SEPPIA_TEST_EQ(fnv64_bytes(iq::k_iq2xs_grid, sizeof(iq::k_iq2xs_grid)),
                   uint64_t{0xC9B1EE61E79909BDULL});
    SEPPIA_TEST_EQ(fnv64_bytes(iq::k_iq2s_grid, sizeof(iq::k_iq2s_grid)),
                   uint64_t{0x123EDD38A3B62B90ULL});
    SEPPIA_TEST_EQ(fnv64_bytes(iq::k_iq3xxs_grid, sizeof(iq::k_iq3xxs_grid)),
                   uint64_t{0xDFA5DC83D6A155D5ULL});
    SEPPIA_TEST_EQ(fnv64_bytes(iq::k_iq3s_grid, sizeof(iq::k_iq3s_grid)),
                   uint64_t{0xFA37020C25B44829ULL});
    SEPPIA_TEST_EQ(fnv64_bytes(iq::k_iq1s_grid, sizeof(iq::k_iq1s_grid)),
                   uint64_t{0xA66110DEE694D927ULL});
}

void test_dequant_all_new_gguf_and_mxfp8_ggml() {
    for (int e = 0; e < 256; ++e) {
        const auto eb = static_cast<uint8_t>(e);
        const float f = seppia::ue8m0_to_f32(eb);
        const float fh = seppia::ue8m0_to_f32_half(eb);
        if (e == 0xFF) {
            SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(f), uint32_t{0x7FC00000u});
            SEPPIA_TEST_EQ(std::bit_cast<uint32_t>(fh), uint32_t{0x7FC00000u});
        } else if (e == 0) {
            SEPPIA_TEST_EQ(f, std::ldexp(1.0f, -127));
            SEPPIA_TEST_EQ(fh, std::ldexp(1.0f, -128));
        } else {
            SEPPIA_TEST_EQ(f, std::ldexp(1.0f, e - 127));
            SEPPIA_TEST_EQ(fh, std::ldexp(1.0f, e - 128));
        }
    }

    {
        uint8_t blk[24]{};
        store_u16_le(blk + 0, k_f16_0_5);
        store_u16_le(blk + 2, k_f16_0_25);
        store_u32_le(blk + 4, 0x00010005u);
        blk[8] = 0x32u;
        blk[9] = 0x10u;
        blk[10] = 0x0Fu;
        float out[32]{};
        dequant_row_f32(weights::Storage::q5_1, blk, 32, out);
        SEPPIA_TEST_EQ(out[0], 0.5f * (2.0f + 16.0f) + 0.25f);
        SEPPIA_TEST_EQ(out[1], 0.5f * 0.0f + 0.25f);
        SEPPIA_TEST_EQ(out[2], 0.5f * (15.0f + 16.0f) + 0.25f);
        SEPPIA_TEST_EQ(out[16], 0.5f * (3.0f + 16.0f) + 0.25f);
        SEPPIA_TEST_EQ(out[17], 0.5f * 1.0f + 0.25f);
    }

    {
        uint8_t blk[18]{};
        store_u16_le(blk + 0, k_f16_0_5);
        blk[2] = 0xE4u;
        blk[3] = 0xFFu;
        float out[64]{};
        dequant_row_f32(weights::Storage::q2_0, blk, 64, out);
        SEPPIA_TEST_EQ(out[0], -0.5f);
        SEPPIA_TEST_EQ(out[1], 0.0f);
        SEPPIA_TEST_EQ(out[2], 0.5f);
        SEPPIA_TEST_EQ(out[3], 1.0f);
        for (int j = 4; j < 8; ++j) SEPPIA_TEST_EQ(out[j], 1.0f);
    }

    {
        uint8_t blk[50]{};
        store_u16_le(blk + 0, k_f16_1_0);
        blk[2] = 0u;
        store_u16_le(blk + 34, 0x0000u);
        store_u16_le(blk + 36, 0x9000u);
        float out[256]{};
        dequant_row_f32(weights::Storage::iq1_s, blk, 256, out);
        for (int j = 0; j < 8; ++j) SEPPIA_TEST_EQ(out[j], -1.0f + 0.125f);
        for (int j = 32; j < 40; ++j) SEPPIA_TEST_EQ(out[j], 3.0f * (-1.0f - 0.125f));
    }

    {
        uint8_t blk[56]{};
        blk[32] = 0x80u;
        const uint16_t d_bits = k_f16_1_0;
        store_u16_le(blk + 48, static_cast<uint16_t>((d_bits & 0x000Fu) << 12));
        store_u16_le(blk + 50, static_cast<uint16_t>((d_bits & 0x00F0u) << 8));
        store_u16_le(blk + 52, static_cast<uint16_t>((d_bits & 0x0F00u) << 4));
        store_u16_le(blk + 54, static_cast<uint16_t>(d_bits & 0xF000u));
        float out[256]{};
        dequant_row_f32(weights::Storage::iq1_m, blk, 256, out);
        for (int j = 0; j < 8; ++j) SEPPIA_TEST_EQ(out[j], -1.0f + 0.125f);
        for (int j = 8; j < 16; ++j) SEPPIA_TEST_EQ(out[j], -1.0f - 0.125f);
    }

    {
        uint8_t blk[66]{};
        store_u16_le(blk + 0, k_f16_1_0);
        store_u32_le(blk + 2, 0x00000001u);
        store_u32_le(blk + 6, 0x20000001u);
        float out[256]{};
        dequant_row_f32(weights::Storage::iq2_xxs, blk, 256, out);
        const float db = 1.0f * (0.5f + 2.0f) * 0.25f;
        SEPPIA_TEST_EQ(out[0], -db * 43.0f);
        SEPPIA_TEST_EQ(out[1], db * 8.0f);
        SEPPIA_TEST_EQ(out[7], -db * 8.0f);
    }

    {
        uint8_t blk[74]{};
        store_u16_le(blk + 0, k_f16_1_0);
        store_u16_le(blk + 2, static_cast<uint16_t>(1u | (1u << 9)));
        blk[66] = 0x31u;
        float out[256]{};
        dequant_row_f32(weights::Storage::iq2_xs, blk, 256, out);
        const float db0 = 1.0f * (0.5f + 1.0f) * 0.25f;
        const float db2 = 1.0f * (0.5f + 3.0f) * 0.25f;
        SEPPIA_TEST_EQ(out[0], -db0 * 43.0f);
        SEPPIA_TEST_EQ(out[1], db0 * 8.0f);
        SEPPIA_TEST_EQ(out[7], -db0 * 8.0f);
        SEPPIA_TEST_EQ(out[16], db2 * 8.0f);
    }

    {
        uint8_t blk[82]{};
        store_u16_le(blk + 0, k_f16_1_0);
        blk[2] = 1u;
        blk[34] = 0x05u;
        blk[74] = 0x20u;
        float out[256]{};
        dequant_row_f32(weights::Storage::iq2_s, blk, 256, out);
        const float db0 = 1.0f * 0.5f * 0.25f;
        SEPPIA_TEST_EQ(out[0], -db0 * 43.0f);
        SEPPIA_TEST_EQ(out[1], db0 * 8.0f);
        SEPPIA_TEST_EQ(out[2], -db0 * 8.0f);
    }

    {
        uint8_t blk[98]{};
        store_u16_le(blk + 0, k_f16_1_0);
        blk[2] = 1u;
        blk[3] = 0u;
        store_u32_le(blk + 66, 0x10000001u);
        float out[256]{};
        dequant_row_f32(weights::Storage::iq3_xxs, blk, 256, out);
        const float db = 1.0f * (0.5f + 1.0f) * 0.5f;
        SEPPIA_TEST_EQ(out[0], -db * 20.0f);
        SEPPIA_TEST_EQ(out[1], db * 4.0f);
        SEPPIA_TEST_EQ(out[7], -db * 4.0f);
    }

    {
        uint8_t blk[110]{};
        store_u16_le(blk + 0, k_f16_0_5);
        blk[2] = 1u;
        blk[3] = 2u;
        blk[74] = 0x11u;
        blk[106] = 0x21u;
        float out[256]{};
        dequant_row_f32(weights::Storage::iq3_s, blk, 256, out);
        const float db0 = 0.5f * 3.0f;
        SEPPIA_TEST_EQ(out[0], -db0 * 3.0f);
        SEPPIA_TEST_EQ(out[1], db0 * 1.0f);
        SEPPIA_TEST_EQ(out[4], -db0 * 5.0f);
        SEPPIA_TEST_EQ(out[5], db0 * 1.0f);
    }

    {
        uint8_t blk[132]{};
        blk[0] = 127u;
        blk[1] = 128u;
        blk[2] = 126u;
        blk[3] = 127u;
        for (int j = 0; j < 128; ++j) {
            blk[4 + j] = (j & 1) ? 0x38u : 0xB8u;
        }
        float out[128]{};
        dequant_row_f32(weights::Storage::mxfp8_ggml, blk, 128, out);
        SEPPIA_TEST_EQ(out[0], -1.0f);
        SEPPIA_TEST_EQ(out[1], 1.0f);
        SEPPIA_TEST_EQ(out[32], -2.0f);
        SEPPIA_TEST_EQ(out[33], 2.0f);
        SEPPIA_TEST_EQ(out[64], -0.5f);
        SEPPIA_TEST_EQ(out[65], 0.5f);

        uint8_t codes[128]{};
        uint8_t scales[4]{};
        unpack_mxfp8_ggml_row(blk, 128, codes, scales);
        SEPPIA_TEST_EQ(scales[0], uint8_t{127u});
        SEPPIA_TEST_EQ(scales[1], uint8_t{128u});
        SEPPIA_TEST_EQ(scales[2], uint8_t{126u});
        SEPPIA_TEST_EQ(scales[3], uint8_t{127u});
        SEPPIA_TEST_EQ(codes[0], uint8_t{0xB8u});
        SEPPIA_TEST_EQ(codes[1], uint8_t{0x38u});
        SEPPIA_TEST_THROWS(unpack_mxfp8_ggml_row(blk, 64, codes, scales), std::invalid_argument);
        SEPPIA_TEST_THROWS(unpack_mxfp8_ggml_row(nullptr, 128, codes, scales), std::invalid_argument);
    }
}

void test_f32_to_fp8_e4m3_exhaustive() {
    for (int bits = 0; bits < 127; ++bits) {
        const auto pos = static_cast<uint8_t>(bits);
        const float v = seppia::fp8_e4m3_to_f32(pos);
        SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(v), pos);
        const auto neg = static_cast<uint8_t>(bits | 0x80u);
        SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(-v), neg);
    }
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(0.0f), uint8_t{0x00u});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(-0.0f), uint8_t{0x80u});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(std::ldexp(1.0f, -10)), uint8_t{0x00u});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(std::ldexp(1.0f, -10) * 1.01f), uint8_t{0x01u});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(std::ldexp(3.0f, -10)), uint8_t{0x02u});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(std::ldexp(15.0f, -10)), uint8_t{0x08u});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(1.0625f), uint8_t{0x38u});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(1.1875f), uint8_t{0x3Au});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(447.9f), uint8_t{0x7Eu});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(500.0f), uint8_t{0x7Eu});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(-500.0f), uint8_t{0xFEu});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(std::numeric_limits<float>::infinity()), uint8_t{0x7Eu});
    SEPPIA_TEST_EQ(seppia::f32_to_fp8_e4m3(-std::numeric_limits<float>::infinity()), uint8_t{0xFEu});
    SEPPIA_TEST_EQ(static_cast<uint8_t>(seppia::f32_to_fp8_e4m3(std::numeric_limits<float>::quiet_NaN()) & 0x7Fu),
                   uint8_t{0x7Fu});
}

void test_modelopt_nvfp4_planes_and_detection() {
    const Nvfp4ExpertPlanes q4 = nvfp4_expert_planes(256, 512, 2048);
    SEPPIA_TEST_EQ(q4.gate_w_bytes, std::size_t{512} * 1024u);
    SEPPIA_TEST_EQ(q4.gate_sc_bytes, std::size_t{512} * 128u);
    SEPPIA_TEST_EQ(q4.down_w_bytes, std::size_t{2048} * 256u);
    SEPPIA_TEST_EQ(q4.down_sc_bytes, std::size_t{2048} * 32u);
    SEPPIA_TEST_EQ(q4.w13_total_bytes, std::size_t{256} * 2u * q4.gate_w_bytes);
    SEPPIA_TEST_EQ(q4.w13_scale_total_bytes, std::size_t{256} * 2u * q4.gate_sc_bytes);
    SEPPIA_TEST_EQ(q4.w2_total_bytes, std::size_t{256} * q4.down_w_bytes);
    SEPPIA_TEST_EQ(q4.w2_scale_total_bytes, std::size_t{256} * q4.down_sc_bytes);
    SEPPIA_TEST_EQ(q4.factor_total_bytes, std::size_t{256} * sizeof(float));
    SEPPIA_TEST_EQ(q4.aligned_total_bytes(),
                   q4.w13_total_bytes + q4.w13_scale_total_bytes + q4.w2_total_bytes +
                       q4.w2_scale_total_bytes + 2u * q4.factor_total_bytes);

    SEPPIA_TEST_EQ(nvfp4_expert_planes(256, 12, 2048).aligned_total_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(nvfp4_expert_planes(256, 512, 2040).aligned_total_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(nvfp4_expert_planes(0, 512, 2048).aligned_total_bytes(), std::size_t{0});

    auto as_bytes = [](const void* p, std::size_t n) {
        return std::span<const std::byte>(static_cast<const std::byte*>(p), n);
    };

    test::TempDir tmp("seppia_modelopt_nvfp4");
    const std::vector<uint8_t> codes(16 * 8, 0x21u);
    const std::vector<uint8_t> scales(16 * 1, 0x38u);
    const float s2 = 0.00025f;
    const std::vector<uint8_t> fp8_w(16 * 16, 0x38u);
    const float fp8_sc = 1.0f;

    const std::vector<safetensors::WriteTensor> tensors = {
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
         weights::Storage::u8, {16, 8}, as_bytes(codes.data(), codes.size())},
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale",
         weights::Storage::fp8_e4m3, {16, 1}, as_bytes(scales.data(), scales.size())},
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
         weights::Storage::f32, {}, as_bytes(&s2, sizeof(s2))},
        {"model.layers.1.mlp.experts.0.gate_proj.weight",
         weights::Storage::u8, {16, 8}, as_bytes(codes.data(), codes.size())},
        {"model.layers.1.mlp.experts.0.gate_proj.weight_scale",
         weights::Storage::fp8_e4m3, {16, 1}, as_bytes(scales.data(), scales.size())},
        {"model.layers.1.mlp.experts.0.gate_proj.weight_scale_2",
         weights::Storage::f32, {1}, as_bytes(&s2, sizeof(s2))},
        {"model.layers.2.mlp.experts.0.gate_proj.weight",
         weights::Storage::fp8_e4m3, {16, 16}, as_bytes(fp8_w.data(), fp8_w.size())},
        {"model.layers.2.mlp.experts.0.gate_proj.weight_scale_inv",
         weights::Storage::f32, {1, 1}, as_bytes(&fp8_sc, sizeof(fp8_sc))},
        {"model.layers.3.mlp.experts.0.gate_proj.weight",
         weights::Storage::u8, {16, 8}, as_bytes(codes.data(), codes.size())},
        {"model.layers.3.mlp.experts.0.gate_proj.weight_scale",
         weights::Storage::fp8_e4m3, {16, 1}, as_bytes(scales.data(), scales.size())},
    };
    safetensors::write_file(tmp.child("model.safetensors"), tensors);
    checkpoint::Bundle bundle(tmp.path());

    SEPPIA_TEST_CHECK(
        has_modelopt_nvfp4_experts(bundle, "model.language_model.layers.0.mlp.experts."));
    SEPPIA_TEST_CHECK(has_modelopt_nvfp4_experts(bundle, "model.layers.1.mlp.experts."));
    SEPPIA_TEST_CHECK(!has_modelopt_nvfp4_experts(bundle, "model.layers.2.mlp.experts."));
    SEPPIA_TEST_CHECK(!has_modelopt_nvfp4_experts(bundle, "model.layers.3.mlp.experts."));
    SEPPIA_TEST_CHECK(!has_modelopt_nvfp4_experts(bundle, "model.layers.99.mlp.experts."));
}

void test_modelopt_nvfp4_pack_roundtrip() {
    constexpr int k_experts = 20;
    constexpr int k_inter = 16;
    constexpr int k_hidden = 64;
    const std::size_t exp_w = static_cast<std::size_t>(k_inter) * (k_hidden / 2);
    const std::size_t exp_s = static_cast<std::size_t>(k_inter) * (k_hidden / 16);

    std::vector<uint8_t> g_codes(static_cast<std::size_t>(k_experts) * exp_w);
    std::vector<uint8_t> g_scales(static_cast<std::size_t>(k_experts) * exp_s);
    std::vector<uint8_t> u_codes(static_cast<std::size_t>(k_experts) * exp_w);
    std::vector<uint8_t> u_scales(static_cast<std::size_t>(k_experts) * exp_s);
    std::vector<float> g_s2(k_experts);
    std::vector<float> u_s2(k_experts);

    const uint8_t valid_sc[8] = {0x38, 0x40, 0x48, 0x52, 0x5A, 0x64, 0x6C, 0x74};
    for (std::size_t i = 0; i < g_codes.size(); ++i) {
        g_codes[i] = static_cast<uint8_t>(((i * 7u + 3u) & 0x0Fu) | (((i * 11u + 5u) & 0x0Fu) << 4));
        u_codes[i] = static_cast<uint8_t>(((i * 5u + 9u) & 0x0Fu) | (((i * 13u + 1u) & 0x0Fu) << 4));
    }
    for (std::size_t i = 0; i < g_scales.size(); ++i) {
        g_scales[i] = valid_sc[(i * 3u + 1u) & 7u];
        u_scales[i] = valid_sc[(i * 5u + 2u) & 7u];
    }
    for (int e = 0; e < k_experts; ++e) {
        const float base = 0.0002f * static_cast<float>(e + 1);
        if (e == 0) {
            g_s2[static_cast<std::size_t>(e)] = 0.0f;
            u_s2[static_cast<std::size_t>(e)] = 0.0f;
        } else if (e == 1) {
            g_s2[static_cast<std::size_t>(e)] = 0.0f;
            u_s2[static_cast<std::size_t>(e)] = base;
            g_scales[exp_s] = 0x7Fu;
        } else if ((e % 3) == 1) {
            g_s2[static_cast<std::size_t>(e)] = base;
            u_s2[static_cast<std::size_t>(e)] = base;
        } else if ((e % 3) == 2) {
            g_s2[static_cast<std::size_t>(e)] = base;
            u_s2[static_cast<std::size_t>(e)] = base * 0.625f;
        } else {
            g_s2[static_cast<std::size_t>(e)] = base * 0.5f;
            u_s2[static_cast<std::size_t>(e)] = base;
        }
    }

    std::vector<uint8_t> out_codes(static_cast<std::size_t>(k_experts) * 2u * exp_w);
    std::vector<uint8_t> out_scales(static_cast<std::size_t>(k_experts) * 2u * exp_s);
    std::vector<float> out_factors(k_experts, -1.0f);
    pack_modelopt_nvfp4_gate_up_batch(g_codes.data(), g_scales.data(), g_s2, u_codes.data(),
                                      u_scales.data(), u_s2, k_experts, k_inter, k_hidden,
                                      out_codes.data(), out_scales.data(), out_factors);

    std::vector<float> ref(k_hidden);
    std::vector<float> got(k_hidden);
    for (int e = 0; e < k_experts; ++e) {
        const auto eu = static_cast<std::size_t>(e);
        const float expect_f = std::max(g_s2[eu], u_s2[eu]);
        check_bits_eq(out_factors[eu], expect_f, __LINE__);
        const bool same_s2 = (g_s2[eu] == u_s2[eu]);
        for (int r = 0; r < k_inter; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            const std::size_t dst_g = eu * (2u * k_inter) + 2u * ru;
            const std::size_t dst_u = dst_g + 1u;

            if (g_s2[eu] == 0.0f && u_s2[eu] > 0.0f) {
                for (std::size_t b = 0; b < static_cast<std::size_t>(k_hidden / 16); ++b) {
                    SEPPIA_TEST_EQ(out_scales[dst_g * (k_hidden / 16) + b], uint8_t{0u});
                }
            } else {
                dequant_nvfp4_native_row_f32(&g_codes[eu * exp_w + ru * (k_hidden / 2)],
                                             &g_scales[eu * exp_s + ru * (k_hidden / 16)], k_hidden,
                                             ref.data(), g_s2[eu]);
                dequant_nvfp4_native_row_f32(&out_codes[dst_g * (k_hidden / 2)],
                                             &out_scales[dst_g * (k_hidden / 16)], k_hidden,
                                             got.data(), out_factors[eu]);
                for (int c = 0; c < k_hidden; ++c) {
                    if (same_s2 || g_s2[eu] >= u_s2[eu]) {
                        check_bits_eq(got[static_cast<std::size_t>(c)],
                                      ref[static_cast<std::size_t>(c)], __LINE__);
                    } else {
                        const float tol =
                            std::fabs(ref[static_cast<std::size_t>(c)]) * 0.08f + 1e-6f;
                        SEPPIA_TEST_NEAR(got[static_cast<std::size_t>(c)],
                                         ref[static_cast<std::size_t>(c)], tol);
                    }
                }
            }

            dequant_nvfp4_native_row_f32(&u_codes[eu * exp_w + ru * (k_hidden / 2)],
                                         &u_scales[eu * exp_s + ru * (k_hidden / 16)], k_hidden,
                                         ref.data(), u_s2[eu]);
            dequant_nvfp4_native_row_f32(&out_codes[dst_u * (k_hidden / 2)],
                                         &out_scales[dst_u * (k_hidden / 16)], k_hidden, got.data(),
                                         out_factors[eu]);
            for (int c = 0; c < k_hidden; ++c) {
                if (same_s2 || u_s2[eu] >= g_s2[eu]) {
                    check_bits_eq(got[static_cast<std::size_t>(c)], ref[static_cast<std::size_t>(c)],
                                  __LINE__);
                } else {
                    const float tol = std::fabs(ref[static_cast<std::size_t>(c)]) * 0.08f + 1e-6f;
                    SEPPIA_TEST_NEAR(got[static_cast<std::size_t>(c)],
                                     ref[static_cast<std::size_t>(c)], tol);
                }
            }
        }
    }
}

void test_error_paths() {
    uint8_t buf[64]{};
    float out[64]{};
    SEPPIA_TEST_THROWS(dequant_row_f32(weights::Storage::q4_0, nullptr, 32, out);, std::invalid_argument);
    SEPPIA_TEST_THROWS(dequant_row_f32(weights::Storage::q4_0, buf, 30, out);, std::invalid_argument);
    SEPPIA_TEST_THROWS(dequant_row_f32(weights::Storage::q4_1, buf, 30, out);, std::invalid_argument);
    SEPPIA_TEST_THROWS(dequant_row_f32(weights::Storage::q4_k, buf, 128, out);, std::invalid_argument);
    SEPPIA_TEST_THROWS(dequant_row_f32(weights::Storage::bf16, buf, 32, out);, std::invalid_argument);
    SEPPIA_TEST_THROWS(reorder_nvfp4_row(buf, 32, buf, buf);, std::invalid_argument);
    SEPPIA_TEST_THROWS(reorder_nvfp4_row(nullptr, 64, buf, buf);, std::invalid_argument);
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_expert(nullptr, buf, 1.0f, buf, buf, 1.0f, 1,
                                                          16, buf, buf);,
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_expert(buf, buf, -1.0f, buf, buf, 1.0f, 1, 16,
                                                          buf, buf);,
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_expert(buf, buf, 1.0f, buf, buf,
                                                          std::numeric_limits<float>::quiet_NaN(),
                                                          1, 16, buf, buf);,
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_expert(buf, buf,
                                                          std::numeric_limits<float>::infinity(),
                                                          buf, buf, 1.0f, 1, 16, buf, buf);,
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_expert(buf, buf, 1.0f, buf, buf, 1.0f, 0, 16,
                                                          buf, buf);,
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_expert(buf, buf, 1.0f, buf, buf, 1.0f, 1, 12,
                                                          buf, buf);,
                       std::invalid_argument);
    float bad_scales[2] = {1.0f, 2.0f};
    float dst_factors[3]{};
    SEPPIA_TEST_THROWS(resolve_nvfp4_factors(bad_scales, 3, dst_factors);, std::invalid_argument);
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_batch(buf, buf, bad_scales, buf, buf, bad_scales,
                                                         3, 1, 16, buf, buf, dst_factors);,
                       std::invalid_argument);
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_batch(buf, buf, {}, buf, buf, {}, 0, 1, 16, buf,
                                                         buf, {});,
                       std::invalid_argument);
    std::vector<uint8_t> par_w(20 * 8, 0);
    std::vector<uint8_t> par_s(20 * 1, 0);
    std::vector<uint8_t> par_ow(20 * 16, 0);
    std::vector<uint8_t> par_os(20 * 2, 0);
    std::vector<float> par_g2(20, 1.0f);
    std::vector<float> par_u2(20, 1.0f);
    std::vector<float> par_out(20, 0.0f);
    par_u2[17] = -0.5f;
    SEPPIA_TEST_THROWS(pack_modelopt_nvfp4_gate_up_batch(par_w.data(), par_s.data(), par_g2,
                                                         par_w.data(), par_s.data(), par_u2, 20, 1,
                                                         16, par_ow.data(), par_os.data(), par_out);,
                       std::invalid_argument);
}

}  // namespace

int main() {
    return seppia::test::run("model_nvfp4_reorder", [] {
        test_nvfp4_row_bit_exact();
        test_nvfp4_gate_up_interleave_and_down();
        test_f32_to_fp8_e4m3_exhaustive();
        test_modelopt_nvfp4_planes_and_detection();
        test_modelopt_nvfp4_pack_roundtrip();
        test_dequant_q4_0();
        test_dequant_q4_1();
        test_dequant_q5_0();
        test_dequant_q8_0();
        test_dequant_q4_k();
        test_dequant_q5_k();
        test_dequant_q6_k();
        test_dequant_iq4_nl_and_xs();
        test_dequant_mxfp4();
        test_iq_codebook_hashes();
        test_dequant_all_new_gguf_and_mxfp8_ggml();
        test_error_paths();
    });
}
