#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/dense/dense.h"
#include "models/common/weight_helpers.h"
#include "seppia/weights_policy.h"
#include "test_support.h"
#include "weights/repack_moe.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    return seppia::test::run("weights_policy", [] {
    using namespace seppia;
    using namespace seppia::weights;

    {
        const LayerOverrides empty = parse_overrides("   ");
        const Policy p = resolve(DenseFormat::int8, false, empty);
        for (int i = 0; i < ModelConfig::inkling2_mini().num_layers; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == DenseFormat::int8);
            SEPPIA_TEST_CHECK(p.wo[i] == DenseFormat::int8);
            SEPPIA_TEST_CHECK(p.w13_expert[i] == ExpertFormat::nvfp4);
            SEPPIA_TEST_CHECK(p.w2_expert[i] == ExpertFormat::nvfp4);
        }
        SEPPIA_TEST_CHECK(p.head == DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.embed == DenseFormat::bf16);
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(summarize(p) == "int8");
    }

    {
        const LayerOverrides ov =
            parse_overrides("L0-5:bf16,L6-17:int8,head:bf16,embed:int8,wproj0-5:fp8,wo0-5:int4");
        const Policy p = resolve(DenseFormat::q4_k, true, ov);
        for (int i = 0; i <= 5; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == DenseFormat::fp8);
            SEPPIA_TEST_CHECK(p.wo[i] == DenseFormat::int4);
        }
        for (int i = 6; i <= 17; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == DenseFormat::int8);
            SEPPIA_TEST_CHECK(p.wo[i] == DenseFormat::int8);
        }
        for (int i = 18; i < ModelConfig::inkling2_mini().num_layers; ++i) {
            SEPPIA_TEST_CHECK(p.wproj[i] == DenseFormat::q4_k);
            SEPPIA_TEST_CHECK(p.wo[i] == DenseFormat::q4_k);
        }
        SEPPIA_TEST_CHECK(p.head == DenseFormat::bf16);
        SEPPIA_TEST_CHECK(p.embed == DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.is_embed_host);

        const std::string s = summarize(p);
        SEPPIA_TEST_CHECK(s.find("wproj0-5:fp8") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("wo0-5:int4") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("head:bf16") != std::string::npos);
        SEPPIA_TEST_CHECK(s.find("embed:int8") != std::string::npos);
    }

    {
        const LayerOverrides ov = parse_overrides("all:int4,L3:fp8");
        const Policy p = resolve(DenseFormat::bf16, false, ov);
        SEPPIA_TEST_CHECK(p.wproj[3] == DenseFormat::fp8);
        SEPPIA_TEST_CHECK(p.wo[3] == DenseFormat::fp8);
        SEPPIA_TEST_CHECK(p.wproj[0] == DenseFormat::int4);
        SEPPIA_TEST_CHECK(p.head == DenseFormat::int4);
        SEPPIA_TEST_CHECK(p.embed == DenseFormat::bf16);
    }

    {
        LayerOverrides ov = parse_overrides("L0-5:bf16,L6-17:int8");
        const Policy host_off = resolve(DenseFormat::fp8, false, ov);
        const Policy host_on = resolve(DenseFormat::fp8, true, ov);
        SEPPIA_TEST_CHECK(hash(host_off) == hash(host_on));

        Policy diff_wo = host_off;
        diff_wo.wo[0] = DenseFormat::int4;
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_wo));

        Policy diff_expert = host_off;
        diff_expert.w2_expert[12] = ExpertFormat::q6_k;
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_expert));

        Policy diff_dir = host_off;
        diff_dir.quant_override_dir = "/tmp/gptq_int4";
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_dir));

        Policy diff_repack = host_off;
        diff_repack.dense_fp8_repack = true;
        SEPPIA_TEST_CHECK(hash(host_off) != hash(diff_repack));
        SEPPIA_TEST_CHECK(summarize(diff_repack).find("dense_fp8_repack") != std::string::npos);
        SEPPIA_TEST_CHECK(summarize(host_off).find("dense_fp8_repack") == std::string::npos);
    }

    SEPPIA_TEST_THROWS((void)parse_overrides("L0-24:bf16");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L5-2:bf16");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:bogus");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("foo:bf16");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:");, std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_overrides("L0:bf16,");, std::invalid_argument);

    {
        ModelConfig llama32{};
        llama32.num_layers = 32;
        const LayerOverrides ov = parse_overrides("L0-3:bf16,L28-31:fp8", llama32);
        const Policy p = resolve(DenseFormat::int8, false, ov, llama32);
        SEPPIA_TEST_EQ(p.num_layers(), 32);
        SEPPIA_TEST_CHECK(p.wproj[0] == DenseFormat::bf16);
        SEPPIA_TEST_CHECK(p.wproj[15] == DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.wproj[31] == DenseFormat::fp8);
        SEPPIA_TEST_THROWS((void)parse_overrides("L32:bf16", llama32);, std::invalid_argument);
    }

    {
        static_assert(storage_bytes(Storage::nvfp4_ggml, 64, 1) == 36);
        static_assert(storage_bytes(Storage::q4_k, 2304, 2304) == 9ULL * 144 * 2304);
        static_assert(!storage_bytes(Storage::q4_k, ModelConfig::inkling2_mini().inter_size, 128 * 2304).has_value());
        static_assert(storage_bytes(Storage::q4_k, 256, 0) == 0);
        static_assert(!storage_bytes(Storage::f32, std::numeric_limits<std::size_t>::max() / 2, 2).has_value());
        static_assert(!storage_bytes(static_cast<Storage>(255), 64, 1).has_value());
        static_assert(storage_bytes(Storage::q4_1, 32, 1) == 20);
        static_assert(!storage_bytes(Storage::q4_1, 48, 1).has_value());
        static_assert(storage_bytes(Storage::q5_0, ModelConfig::inkling2_mini().inter_size, 1).has_value());
        static_assert(storage_bytes(Storage::q8_0, ModelConfig::inkling2_mini().inter_size, 1).has_value());

        SEPPIA_TEST_EQ(storage_bytes(Storage::i16, 128, 4).value(), std::size_t{1024});
        SEPPIA_TEST_CHECK(parse_dense("exl3") == DenseFormat::exl3);
        SEPPIA_TEST_CHECK(parse_expert("exl3") == ExpertFormat::exl3);
        SEPPIA_TEST_CHECK(parse_exl3_dense("native") == Exl3DenseMode::native);
        SEPPIA_TEST_CHECK(parse_exl3_dense("q8_0") == Exl3DenseMode::q8_0);
        SEPPIA_TEST_CHECK(!parse_exl3_dense("q8q6").has_value());
        SEPPIA_TEST_CHECK(!parse_exl3_dense("q8_hc6").has_value());
        SEPPIA_TEST_EQ(name_of(Exl3DenseMode::native), std::string_view("native"));
        SEPPIA_TEST_EQ(name_of(Exl3DenseMode::q8_0), std::string_view("q8_0"));

        static_assert(storage_bytes(Storage::fp8_e5m2, 16, 4) == 64);
        static_assert(storage_bytes(Storage::fp8_e8m0, 16, 4) == 64);
        static_assert(is_e8m0_scale_storage(Storage::fp8_e8m0));
        static_assert(is_e8m0_scale_storage(Storage::u8));
        static_assert(!is_e8m0_scale_storage(Storage::fp8_e4m3));

        static_assert(dense_spec(DenseFormat::q5_0).needs_q8_sum == false);
        static_assert(dense_spec(DenseFormat::q2_k).needs_q8_sum == false);
        static_assert(dense_spec(DenseFormat::q4_k).needs_q8_sum == true);
        static_assert(dense_spec(DenseFormat::mxfp8).qk == 32);
        static_assert(dense_spec(DenseFormat::mxfp8).needs_scales == true);
        static_assert(dense_spec(DenseFormat::mxfp8_block32).group_rows == 32);
        static_assert(dense_spec(DenseFormat::mxfp8_block32).allows_tail_cols == true);
        static_assert(dense_spec(DenseFormat::nvfp4).qk == 16);
        static_assert(dense_spec(DenseFormat::fp8_block).group_rows == 128);
        static_assert(dense_spec(DenseFormat::fp8_block).allows_tail_cols == true);
        static_assert(expert_spec(ExpertFormat::fp8_block).group_rows == 128);

        for (const auto& [name, fmt] : k_dense_names) {
            SEPPIA_TEST_CHECK(parse_dense(name) == fmt);
            SEPPIA_TEST_EQ(name_of(fmt), name);
        }
        for (const auto& [name, fmt] : k_expert_names) {
            SEPPIA_TEST_CHECK(parse_expert(name) == fmt);
            SEPPIA_TEST_EQ(name_of(fmt), name);
        }

        const uint8_t dummy_buf[64]{};
        const float dummy_sc = 1.0f;
        Dense ok_mxfp8{};
        ok_mxfp8.data = dummy_buf;
        ok_mxfp8.scales = dummy_buf;
        ok_mxfp8.rows = 32;
        ok_mxfp8.cols = 64;
        ok_mxfp8.format = DenseFormat::mxfp8;
        validate_dense(ok_mxfp8, 64);

        Dense bad_scale = ok_mxfp8;
        bad_scale.scales = nullptr;
        SEPPIA_TEST_THROWS(validate_dense(bad_scale), std::runtime_error);

        Dense bad_gs = ok_mxfp8;
        bad_gs.global_scale = 2.0f;
        SEPPIA_TEST_THROWS(validate_dense(bad_gs), std::runtime_error);

        Dense ok_nvfp4 = ok_mxfp8;
        ok_nvfp4.format = DenseFormat::nvfp4;
        ok_nvfp4.global_scale = 0.5f;
        validate_dense(ok_nvfp4);
        ok_nvfp4.global_scale = std::numeric_limits<float>::quiet_NaN();
        SEPPIA_TEST_THROWS(validate_dense(ok_nvfp4), std::runtime_error);
        ok_nvfp4.global_scale = -1.0f;
        SEPPIA_TEST_THROWS(validate_dense(ok_nvfp4), std::runtime_error);

        Dense ok_blk32 = ok_mxfp8;
        ok_blk32.format = DenseFormat::mxfp8_block32;
        ok_blk32.rows = 33;
        ok_blk32.cols = 48;
        validate_dense(ok_blk32);

        gpu::Facts sm120_facts{};
        sm120_facts.has_block_scaled_mma = true;
        sm120_facts.sms = 170;
        gpu::Facts pro6000_facts = sm120_facts;
        pro6000_facts.sms = 188;
        gpu::Facts non_sm120_facts{};
        non_sm120_facts.has_block_scaled_mma = false;
        Dense lt_mxfp8{};
        lt_mxfp8.data = dummy_buf;
        lt_mxfp8.scales = dummy_buf;
        lt_mxfp8.swizzled_scales = dummy_buf;
        lt_mxfp8.rows = 2048;
        lt_mxfp8.cols = 2048;
        lt_mxfp8.format = DenseFormat::mxfp8;
        static_assert(kernels::dense::k_mxfp8_lt_min_m == 16);
        static_assert(kernels::dense::k_mxfp8_lt_mid_min_m == 48);
        static_assert(kernels::dense::k_mxfp8_lt_wide_min_m == 96);
        for (const gpu::Facts& f : {sm120_facts, pro6000_facts}) {
            SEPPIA_TEST_EQ(kernels::dense::mxfp8_cublaslt_min_m(lt_mxfp8, f), 16);
            for (int m : {1, 8, 9, 12, 15}) {
                SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(lt_mxfp8, m, f));
            }
            for (int m : {16, 20, 24, 32, 48, 64}) {
                SEPPIA_TEST_CHECK(kernels::dense::supports_mxfp8_cublaslt_shape(lt_mxfp8, m, f));
                SEPPIA_TEST_CHECK(
                    !kernels::dense::supports_mxfp8_cublaslt_shape(lt_mxfp8, m, non_sm120_facts));
            }
            Dense mid_n = lt_mxfp8;
            mid_n.rows = 9216;
            SEPPIA_TEST_EQ(kernels::dense::mxfp8_cublaslt_min_m(mid_n, f), 48);
            for (int m : {16, 24, 32, 47}) {
                SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(mid_n, m, f));
            }
            for (int m : {48, 64, 128}) {
                SEPPIA_TEST_CHECK(kernels::dense::supports_mxfp8_cublaslt_shape(mid_n, m, f));
            }
            Dense wide_n = lt_mxfp8;
            wide_n.rows = 12288;
            SEPPIA_TEST_EQ(kernels::dense::mxfp8_cublaslt_min_m(wide_n, f), 96);
            for (int m : {16, 24, 32, 48, 64, 95}) {
                SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(wide_n, m, f));
            }
            for (int m : {96, 128, 512}) {
                SEPPIA_TEST_CHECK(kernels::dense::supports_mxfp8_cublaslt_shape(wide_n, m, f));
            }
        }
        Dense no_swz = lt_mxfp8;
        no_swz.swizzled_scales = nullptr;
        SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(no_swz, 16, sm120_facts));
        Dense narrow_k = lt_mxfp8;
        narrow_k.cols = 128;
        SEPPIA_TEST_CHECK(
            !kernels::dense::supports_mxfp8_cublaslt_shape(narrow_k, 16, sm120_facts));
        Dense short_n = lt_mxfp8;
        short_n.rows = 48;
        SEPPIA_TEST_CHECK(!kernels::dense::supports_mxfp8_cublaslt_shape(short_n, 16, sm120_facts));

        Expert ok_ex{};
        ok_ex.w13 = dummy_buf;
        ok_ex.w13_scale = &dummy_sc;
        ok_ex.w2 = dummy_buf;
        ok_ex.w2_scale = &dummy_sc;
        ok_ex.w13_format = ExpertFormat::fp8_block;
        ok_ex.w2_format = ExpertFormat::fp8_block;
        ok_ex.gate_up = GateUpLayout::split;
        validate_expert(ok_ex, 256, 256, 8, 2);

        Expert bad_ex = ok_ex;
        bad_ex.gate_up = GateUpLayout::interleaved;
        SEPPIA_TEST_THROWS(validate_expert(bad_ex, 256, 256, 8, 2), std::runtime_error);
        bad_ex = ok_ex;
        bad_ex.w13_scale = nullptr;
        SEPPIA_TEST_THROWS(validate_expert(bad_ex, 256, 256, 8, 2), std::runtime_error);
    }

    {
        using kernels::MoeS8tcTileIQ4_XS;
        using kernels::MoeS8tcTileQ4_K;
        using kernels::supports_moe_s8tc;
        using kernels::supports_moe_s8tc_gate_up;

        static_assert(supports_moe_s8tc(ExpertFormat::iq4_xs, 512, 2048));
        static_assert(supports_moe_s8tc(ExpertFormat::q4_k, 2304, 2304));
        static_assert(supports_moe_s8tc(ExpertFormat::q2_k, 512, 2048));
        static_assert(supports_moe_s8tc(ExpertFormat::q3_k, 2048, 512));
        static_assert(supports_moe_s8tc_gate_up(ExpertFormat::q2_k, GateUpLayout::split, 512, 2048));
        static_assert(supports_moe_s8tc_gate_up(ExpertFormat::q3_k, GateUpLayout::split, 512, 2048));
        static_assert(supports_moe_s8tc(ExpertFormat::iq4_xs, 16, 4096));
        static_assert(supports_moe_s8tc(ExpertFormat::iq4_xs, 16, 5120));
        static_assert(supports_moe_s8tc(ExpertFormat::iq4_xs, 16, 8192));
        static_assert(!supports_moe_s8tc(ExpertFormat::iq4_xs, 16, 8448));
        static_assert(!supports_moe_s8tc(ExpertFormat::q4_k, 2304, 1152));
        static_assert(!supports_moe_s8tc(ExpertFormat::iq4_xs, 24, 256));
        static_assert(!supports_moe_s8tc(ExpertFormat::q5_k, 512, 2048));
        static_assert(!supports_moe_s8tc(ExpertFormat::q6_k, 512, 2048));
        static_assert(!supports_moe_s8tc(ExpertFormat::iq4_xs, 0, 256));
        static_assert(!supports_moe_s8tc(ExpertFormat::q4_k, 16, 0));

        static_assert(supports_moe_s8tc_gate_up(ExpertFormat::iq4_xs, GateUpLayout::split, 512, 2048));
        static_assert(supports_moe_s8tc_gate_up(ExpertFormat::q4_k, GateUpLayout::split, 1152, 2304));
        static_assert(!supports_moe_s8tc_gate_up(ExpertFormat::iq4_xs, GateUpLayout::split, 24, 256));
        static_assert(supports_moe_s8tc_gate_up(ExpertFormat::iq4_xs, GateUpLayout::interleaved, 8, 256));
        static_assert(!supports_moe_s8tc_gate_up(ExpertFormat::q4_k, GateUpLayout::interleaved, 4, 256));

        auto verify_host_roundtrip = [](ExpertFormat fmt, int experts, int rows, int cols) {
            const std::size_t blk_b = kernels::moe_s8tc_block_bytes(fmt);
            const int n_sb = cols / 256;
            const std::size_t row_b = static_cast<std::size_t>(n_sb) * blk_b;
            const std::size_t total_b = static_cast<std::size_t>(experts) * rows * row_b;
            std::vector<uint8_t> orig(total_b);
            uint32_t state = 0x12345678u ^ static_cast<uint32_t>(cols * 17 + rows);
            for (uint8_t& b : orig) {
                state = state * 1664525u + 1013904223u;
                b = static_cast<uint8_t>(state >> 24);
            }
            std::vector<uint8_t> packed = orig;
            repack_moe_s8tc_host_inplace(packed.data(), experts, rows, cols, fmt);

            const int n_strips = rows / 16;
            const std::size_t tile_b = kernels::moe_s8tc_tile_bytes(fmt);
            const std::size_t strip_b = static_cast<std::size_t>(n_sb) * tile_b;

            for (int e = 0; e < experts; ++e) {
                for (int st = 0; st < n_strips; ++st) {
                    const std::size_t strip_idx = static_cast<std::size_t>(e) * n_strips + st;
                    const uint8_t* p_strip = packed.data() + strip_idx * strip_b;
                    const uint8_t* o_strip = orig.data() + strip_idx * strip_b;
                    for (int sb = 0; sb < n_sb; ++sb) {
                        const uint8_t* tile_ptr = p_strip + static_cast<std::size_t>(sb) * tile_b;
                        if (fmt == ExpertFormat::iq4_xs) {
                            MoeS8tcTileIQ4_XS tile{};
                            std::memcpy(&tile, tile_ptr, sizeof(tile));
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* o_blk = o_strip + r * row_b + sb * blk_b;
                                uint32_t h0 = 0, h1 = 0;
                                std::memcpy(&h0, o_blk, 4);
                                std::memcpy(&h1, o_blk + 4, 4);
                                SEPPIA_TEST_EQ(tile.hdr[r].x, h0);
                                SEPPIA_TEST_EQ(tile.hdr[r].y, h1);
                                const int gid = r & 7;
                                const bool hi = r >= 8;
                                for (int sub = 0; sub < 8; ++sub) {
                                    for (int gth = 0; gth < 4; ++gth) {
                                        const kernels::S8tcU32x2 lp =
                                            kernels::moe_s8tc_ql_sub(tile.ql, sub, gid * 4 + gth);
                                        const uint32_t got = hi ? lp.y : lp.x;
                                        uint32_t exp = 0;
                                        std::memcpy(&exp, o_blk + 8 + sub * 16 + gth * 4, 4);
                                        SEPPIA_TEST_EQ(got, exp);
                                    }
                                }
                            }
                        } else if (fmt == ExpertFormat::q4_k) {
                            MoeS8tcTileQ4_K tile{};
                            std::memcpy(&tile, tile_ptr, sizeof(tile));
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* o_blk = o_strip + r * row_b + sb * blk_b;
                                uint32_t h[4]{};
                                std::memcpy(h, o_blk, 16);
                                SEPPIA_TEST_EQ(tile.hdr[r].x, h[0]);
                                SEPPIA_TEST_EQ(tile.hdr[r].y, h[1]);
                                SEPPIA_TEST_EQ(tile.hdr[r].z, h[2]);
                                SEPPIA_TEST_EQ(tile.hdr[r].w, h[3]);
                                const int gid = r & 7;
                                const bool hi = r >= 8;
                                for (int sub = 0; sub < 8; ++sub) {
                                    const int grp = sub >> 1;
                                    const int sh = (sub & 1) * 4;
                                    for (int gth = 0; gth < 4; ++gth) {
                                        const kernels::S8tcU32x2 lp =
                                            kernels::moe_s8tc_ql_sub(tile.ql, sub, gid * 4 + gth);
                                        const uint32_t got = hi ? lp.y : lp.x;
                                        uint32_t w_lo = 0, w_hi = 0;
                                        std::memcpy(&w_lo, o_blk + 16 + grp * 32 + gth * 4, 4);
                                        std::memcpy(&w_hi, o_blk + 16 + grp * 32 + 16 + gth * 4, 4);
                                        const uint32_t exp =
                                            ((w_lo >> sh) & 0x0F0F0F0Fu) |
                                            (((w_hi >> sh) & 0x0F0F0F0Fu) << 4);
                                        SEPPIA_TEST_EQ(got, exp);
                                    }
                                }
                            }
                        } else if (fmt == ExpertFormat::q2_k) {
                            kernels::MoeS8tcTileQ2_K tile{};
                            std::memcpy(&tile, tile_ptr, sizeof(tile));
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* o_blk = o_strip + r * row_b + sb * blk_b;
                                uint32_t sc[4]{}, dm = 0;
                                std::memcpy(sc, o_blk, 16);
                                std::memcpy(&dm, o_blk + 80, 4);
                                SEPPIA_TEST_EQ(tile.sc[r].x, sc[0]);
                                SEPPIA_TEST_EQ(tile.sc[r].y, sc[1]);
                                SEPPIA_TEST_EQ(tile.sc[r].z, sc[2]);
                                SEPPIA_TEST_EQ(tile.sc[r].w, sc[3]);
                                SEPPIA_TEST_EQ(tile.dm[r], dm);
                                const int gid = r & 7;
                                const bool hi = r >= 8;
                                for (int n = 0; n < 2; ++n) {
                                    for (int gth = 0; gth < 4; ++gth) {
                                        const kernels::S8tcU32x4 qp = tile.qs[n][gid * 4 + gth];
                                        uint32_t e_lo = 0, e_hi = 0;
                                        std::memcpy(&e_lo, o_blk + 16 + n * 32 + gth * 4, 4);
                                        std::memcpy(&e_hi, o_blk + 16 + n * 32 + 16 + gth * 4, 4);
                                        SEPPIA_TEST_EQ(hi ? qp.y : qp.x, e_lo);
                                        SEPPIA_TEST_EQ(hi ? qp.w : qp.z, e_hi);
                                    }
                                }
                            }
                        } else {
                            kernels::MoeS8tcTileQ3_K tile{};
                            std::memcpy(&tile, tile_ptr, sizeof(tile));
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t* o_blk = o_strip + r * row_b + sb * blk_b;
                                uint32_t sc[3]{};
                                uint16_t d = 0;
                                std::memcpy(sc, o_blk + 96, 12);
                                std::memcpy(&d, o_blk + 108, 2);
                                SEPPIA_TEST_EQ(tile.sc[r][0], sc[0]);
                                SEPPIA_TEST_EQ(tile.sc[r][1], sc[1]);
                                SEPPIA_TEST_EQ(tile.sc[r][2], sc[2]);
                                SEPPIA_TEST_EQ(tile.d[r], d);
                                const int gid = r & 7;
                                const bool hi = r >= 8;
                                for (int gth = 0; gth < 4; ++gth) {
                                    const kernels::S8tcU32x4 hp = tile.hm[gid * 4 + gth];
                                    uint32_t h_lo = 0, h_hi = 0;
                                    std::memcpy(&h_lo, o_blk + gth * 4, 4);
                                    std::memcpy(&h_hi, o_blk + 16 + gth * 4, 4);
                                    SEPPIA_TEST_EQ(hi ? hp.y : hp.x, h_lo);
                                    SEPPIA_TEST_EQ(hi ? hp.w : hp.z, h_hi);
                                    for (int n = 0; n < 2; ++n) {
                                        const kernels::S8tcU32x4 qp = tile.qs[n][gid * 4 + gth];
                                        uint32_t e_lo = 0, e_hi = 0;
                                        std::memcpy(&e_lo, o_blk + 32 + n * 32 + gth * 4, 4);
                                        std::memcpy(&e_hi, o_blk + 32 + n * 32 + 16 + gth * 4, 4);
                                        SEPPIA_TEST_EQ(hi ? qp.y : qp.x, e_lo);
                                        SEPPIA_TEST_EQ(hi ? qp.w : qp.z, e_hi);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };

        verify_host_roundtrip(ExpertFormat::iq4_xs, 2, 32, 256);
        verify_host_roundtrip(ExpertFormat::q4_k, 2, 32, 512);
        verify_host_roundtrip(ExpertFormat::iq4_xs, 1, 32, 2048);
        verify_host_roundtrip(ExpertFormat::q4_k, 1, 32, 2304);
        verify_host_roundtrip(ExpertFormat::iq4_xs, 1, 16, 4096);
        verify_host_roundtrip(ExpertFormat::q2_k, 2, 32, 2048);
        verify_host_roundtrip(ExpertFormat::q3_k, 2, 32, 512);
        verify_host_roundtrip(ExpertFormat::q2_k, 1, 16, 512);
        verify_host_roundtrip(ExpertFormat::q3_k, 1, 16, 2048);

        {
            std::vector<uint8_t> b0(2u * 32u * 136u, 0x5Au);
            std::vector<uint8_t> b1(2u * 32u * 144u, 0xA5u);
            std::vector<uint8_t> r0 = b0;
            std::vector<uint8_t> r1 = b1;
            repack_moe_s8tc_host_inplace(r0.data(), 2, 32, 256, ExpertFormat::iq4_xs);
            repack_moe_s8tc_host_inplace(r1.data(), 2, 32, 256, ExpertFormat::q4_k);
            const std::vector<MoeS8tcHostJob> jobs = {
                {b0.data(), 2, 32, 256, ExpertFormat::iq4_xs},
                {b1.data(), 2, 32, 256, ExpertFormat::q4_k},
            };
            repack_moe_s8tc_host_batch(jobs);
            SEPPIA_TEST_CHECK(b0 == r0);
            SEPPIA_TEST_CHECK(b1 == r1);
        }

        uint8_t dummy[16]{};
        SEPPIA_TEST_THROWS(
            repack_moe_s8tc_host_inplace(nullptr, 1, 16, 256, ExpertFormat::iq4_xs);,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            repack_moe_s8tc_host_inplace(dummy, 0, 16, 256, ExpertFormat::iq4_xs);,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            repack_moe_s8tc_host_inplace(dummy, 1, 16, 1152, ExpertFormat::q4_k);,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            repack_moe_s8tc_host_inplace(dummy, 1, 16, 256, ExpertFormat::q5_k);,
            std::runtime_error);
    }

    {
        static_assert(k_dense_names.size() == 30);
        static_assert(k_expert_names.size() == 29);
        static_assert(static_cast<uint8_t>(DenseFormat::exl3) == 15);
        static_assert(static_cast<uint8_t>(ExpertFormat::exl3) == 17);
        static_assert(static_cast<uint8_t>(Storage::nvfp4_ggml) == 21);

        static_assert(kernels::dense::q8_1_needs_sum(DenseFormat::q4_1));
        static_assert(kernels::dense::q8_1_needs_sum(DenseFormat::q5_1));
        static_assert(kernels::dense::q8_1_needs_sum(DenseFormat::iq1_s));
        static_assert(!kernels::dense::q8_1_needs_sum(DenseFormat::iq1_m));
        static_assert(!kernels::dense::q8_1_needs_sum(DenseFormat::q2_0));
        static_assert(!kernels::dense::q8_1_needs_sum(DenseFormat::iq3_s));

        static_assert(kernels::dense::s8tc_tile_bytes(DenseFormat::iq3_xxs) == 256);
        static_assert(kernels::dense::s8tc_tile_bytes(DenseFormat::iq3_s) == 288);
        static_assert(kernels::dense::s8tc_matrix_bytes(DenseFormat::iq3_xxs, 16, 256) == 8u * 256u);
        static_assert(kernels::dense::s8tc_matrix_bytes(DenseFormat::iq3_s, 16, 256) == 8u * 288u);
        static_assert(kernels::dense::s8tc_matrix_bytes(DenseFormat::iq3_xxs, 16, 288) == 0);
        static_assert(kernels::dense::s8tc_matrix_bytes(DenseFormat::iq3_s, 16, 288) == 0);
        static_assert(kernels::dense::s8tc_matrix_bytes(
                          DenseFormat::iq3_s, std::numeric_limits<int>::max(), 256) == 0 ||
                      kernels::dense::s8tc_matrix_bytes(DenseFormat::iq3_s, 16, 256) == 2304);

        SEPPIA_TEST_CHECK(!model::storage_to_dense(Storage::nvfp4_ggml).has_value());
        SEPPIA_TEST_CHECK(!model::storage_to_dense(Storage::mxfp8_ggml).has_value());
        SEPPIA_TEST_CHECK(!model::storage_to_expert(Storage::nvfp4_ggml).has_value());
        SEPPIA_TEST_CHECK(!model::storage_to_expert(Storage::mxfp8_ggml).has_value());
        SEPPIA_TEST_CHECK(model::storage_to_dense(Storage::q2_0) == DenseFormat::q2_0);
        SEPPIA_TEST_CHECK(model::storage_to_expert(Storage::q2_0) == ExpertFormat::q2_0);
        SEPPIA_TEST_CHECK(model::storage_to_dense(Storage::iq1_s) == DenseFormat::iq1_s);
        SEPPIA_TEST_CHECK(model::storage_to_expert(Storage::iq3_s) == ExpertFormat::iq3_s);

        std::set<uint64_t> hashes;
        for (DenseFormat df : {DenseFormat::q4_1, DenseFormat::q5_1, DenseFormat::q2_0,
                               DenseFormat::iq1_s, DenseFormat::iq1_m, DenseFormat::iq2_xxs,
                               DenseFormat::iq2_xs, DenseFormat::iq2_s, DenseFormat::iq3_xxs,
                               DenseFormat::iq3_s}) {
            const Policy p = resolve(df, false, {});
            SEPPIA_TEST_CHECK(hashes.insert(hash(p)).second);
        }

        const uint8_t buf[1024]{};
        Dense d{};
        d.data = buf;
        d.rows = 8;
        d.cols = 256;
        d.format = DenseFormat::iq1_s;
        validate_dense(d, 256);
        const auto sl = slice_rows(d, 2, 3);
        SEPPIA_TEST_CHECK(sl.has_value());
        SEPPIA_TEST_EQ(sl->rows, 3);
        SEPPIA_TEST_EQ(static_cast<const uint8_t*>(sl->data) - buf, std::ptrdiff_t{2 * 50});
        SEPPIA_TEST_CHECK(!slice_rows(d, 6, 4).has_value());
        Dense dm = d;
        dm.format = DenseFormat::mxfp8_block32;
        dm.scales = buf;
        SEPPIA_TEST_CHECK(!slice_rows(dm, 1, 2).has_value());

        Expert ex_m32{};
        ex_m32.w13 = buf;
        ex_m32.w13_scale = buf;
        ex_m32.w2 = buf;
        ex_m32.w2_scale = buf;
        ex_m32.w13_format = ExpertFormat::mxfp8_block32;
        ex_m32.w2_format = ExpertFormat::mxfp8_block32;
        ex_m32.gate_up = GateUpLayout::split;
        validate_expert(ex_m32, 64, 64, 4, 2);

        Expert bad_m32 = ex_m32;
        bad_m32.gate_up = GateUpLayout::interleaved;
        SEPPIA_TEST_THROWS(validate_expert(bad_m32, 64, 64, 4, 2), std::runtime_error);
        bad_m32 = ex_m32;
        bad_m32.w13_scale = nullptr;
        SEPPIA_TEST_THROWS(validate_expert(bad_m32, 64, 64, 4, 2), std::runtime_error);
        SEPPIA_TEST_THROWS(validate_expert(ex_m32, 48, 64, 4, 2), std::runtime_error);

        static_assert(can_repack_dense_to_fp8(Storage::bf16));
        static_assert(can_repack_dense_to_fp8(Storage::f16));
        static_assert(can_repack_dense_to_fp8(Storage::f32));
        static_assert(can_repack_dense_to_fp8(Storage::q8_0));
        static_assert(!can_repack_dense_to_fp8(Storage::q6_k));
        static_assert(!can_repack_dense_to_fp8(Storage::q5_k));
        static_assert(!can_repack_dense_to_fp8(Storage::q4_k));
        static_assert(!can_repack_dense_to_fp8(Storage::q4_0));
        static_assert(!can_repack_dense_to_fp8(Storage::iq4_xs));
        static_assert(!can_repack_dense_to_fp8(Storage::fp8_e4m3));

        static_assert(can_repack_dense_to_fp8(DenseFormat::bf16));
        static_assert(can_repack_dense_to_fp8(DenseFormat::q8_0));
        static_assert(!can_repack_dense_to_fp8(DenseFormat::q6_k));
        static_assert(!can_repack_dense_to_fp8(DenseFormat::q5_k));
        static_assert(!can_repack_dense_to_fp8(DenseFormat::q4_k));
        static_assert(!can_repack_dense_to_fp8(DenseFormat::fp8));
        static_assert(!can_repack_dense_to_fp8(DenseFormat::int4));
    }

    });
}
