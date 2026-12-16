#include "l0_common.h"

#include "core/perf.h"
#include "kernels/rope/rope.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::models::deepseek;
using namespace seppia::test::l0;

namespace {

void test_engram_gate_and_image_mask(GpuContext& ctx, bool fast) {
    const int tokens = fast ? 3 : 6;
    const int hc = 4;
    const int hidden = fast ? 256 : 5120;
    const float eps = 1e-6f;

    Rng rng(5001ULL);
    std::vector<float> x_init(static_cast<std::size_t>(tokens) * hc * hidden);
    for (auto& v : x_init) v = static_cast<float>(rng.normal() * 0.5);

    std::vector<uint16_t> kv_bf(static_cast<std::size_t>(tokens) * (hc + 1) * hidden);
    std::vector<float> kv_f32(kv_bf.size());
    for (std::size_t i = 0; i < kv_bf.size(); ++i) {
        kv_bf[i] = f32_to_bf16(static_cast<float>(rng.normal() * 0.4));
        kv_f32[i] = bf16_to_f32(kv_bf[i]);
    }
    std::vector<float> wg(static_cast<std::size_t>(hc) * hidden);
    for (auto& v : wg) v = static_cast<float>(0.5 + 0.5 * rng.uniform());

    std::vector<uint8_t> img_mask(static_cast<std::size_t>(tokens), 0u);
    img_mask[1] = 1u;

    DeviceArray<float> x_dev(x_init);
    DeviceArray<uint16_t> kv_dev(kv_bf);
    DeviceArray<float> wg_dev(wg);
    DeviceArray<uint8_t> mask_dev(img_mask);

    ek::fuse_gate(x_dev.get(), kv_dev.get(), wg_dev.get(), mask_dev.get(), tokens, hc, hidden, eps,
                  ctx.stream.get());
    ctx.sync();
    const auto got = x_dev.download();

    double max_abs = 0.0;
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < hc; ++c) {
            const std::size_t x_off = (static_cast<std::size_t>(t) * hc + c) * hidden;
            if (img_mask[static_cast<std::size_t>(t)] != 0u) {
                for (int d = 0; d < hidden; ++d) {
                    SEPPIA_TEST_EQ(got[x_off + d], x_init[x_off + d]);
                }
                continue;
            }
            const std::size_t kv_stride = static_cast<std::size_t>(hc + 1) * hidden;
            const std::size_t k_off = static_cast<std::size_t>(t) * kv_stride +
                                      static_cast<std::size_t>(c) * hidden;
            const std::size_t v_off = static_cast<std::size_t>(t) * kv_stride +
                                      static_cast<std::size_t>(hc) * hidden;
            double sx = 0.0;
            double sk = 0.0;
            double sdot = 0.0;
            for (int d = 0; d < hidden; ++d) {
                const double xv = x_init[x_off + d];
                const double kv = kv_f32[k_off + d];
                const double wv = wg[static_cast<std::size_t>(c) * hidden + d];
                sx += xv * xv;
                sk += kv * kv;
                sdot += xv * wv * kv;
            }
            const double inv_h = 1.0 / static_cast<double>(hidden);
            const double rx = 1.0 / std::sqrt(sx * inv_h + eps);
            const double rk = 1.0 / std::sqrt(sk * inv_h + eps);
            const double dot_c = rx * rk * std::sqrt(inv_h) * sdot;
            const double ssqrt = std::copysign(std::sqrt(std::max(std::abs(dot_c), 1e-6)), dot_c);
            const double gate = 1.0 / (1.0 + std::exp(-ssqrt));
            for (int d = 0; d < hidden; ++d) {
                const double ref = x_init[x_off + d] + gate * kv_f32[v_off + d];
                max_abs = std::max(max_abs, std::abs(static_cast<double>(got[x_off + d]) - ref));
            }
        }
    }
    SEPPIA_TEST_CHECK(max_abs < 1e-4);

    EngramStageBuffer stage;
    stage.reserve(4096u);
    std::vector<uint8_t> raw(4096u, 0x3Cu);
    std::memcpy(stage.host_data(), raw.data(), raw.size());
    stage.upload_async(raw.size(), ctx.stream.get());
    ctx.sync();
}

void test_vit_2d_rope_aligner_and_geometry(GpuContext& ctx) {
    const int t1 = k_vision_grid.tokens(1, 1);
    SEPPIA_TEST_CHECK(t1 > 0 && t1 <= k_vision_grid.max_tokens);
    const int t2 = k_vision_grid.tokens(4096, 14);
    SEPPIA_TEST_CHECK(t2 > 0 && t2 <= k_vision_grid.max_tokens);
    const int t3 = k_vision_grid.tokens(14, 4096);
    SEPPIA_TEST_CHECK(t3 > 0 && t3 <= k_vision_grid.max_tokens);
    SEPPIA_TEST_EQ(k_vision_grid.tokens(0, 0), 0);

    const int n_tok = 9;
    const int heads = 4;
    const int hd = 64;
    Rng rng(6002ULL);
    std::vector<uint16_t> q_bf(static_cast<std::size_t>(n_tok) * heads * hd);
    for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal()));
    std::vector<int32_t> hpos(static_cast<std::size_t>(n_tok));
    std::vector<int32_t> wpos(static_cast<std::size_t>(n_tok));
    for (int i = 0; i < n_tok; ++i) {
        hpos[static_cast<std::size_t>(i)] = i / 3;
        wpos[static_cast<std::size_t>(i)] = i % 3;
    }
    DeviceArray<uint16_t> q_dev(q_bf);
    DeviceArray<int32_t> hp_dev(hpos);
    DeviceArray<int32_t> wp_dev(wpos);
    kernels::rope::Args2d r2d{
        .q = reinterpret_cast<__nv_bfloat16*>(q_dev.get()),
        .k = nullptr,
        .hpos = hp_dev.get(),
        .wpos = wp_dev.get(),
        .tokens = n_tok,
        .q_heads = heads,
        .kv_heads = 0,
        .head_dim = hd,
        .q_row_stride = heads * hd,
        .k_row_stride = 0,
        .theta = 10000.0f,
    };
    kernels::rope::apply_2d_neox(r2d, ctx.stream.get());
    ctx.sync();
    const auto q_rot = q_dev.download();
    SEPPIA_TEST_CHECK(q_rot != q_bf);

    const int grid_h = 3;
    const int grid_w = 3;
    const int vit_h = 16;
    const int merge = 3;
    std::vector<uint16_t> vit_out(static_cast<std::size_t>(grid_h) * grid_w * vit_h);
    for (std::size_t i = 0; i < vit_out.size(); ++i) {
        vit_out[i] = f32_to_bf16(static_cast<float>(i % 13) * 0.125f);
    }
    DeviceArray<uint16_t> vit_dev(vit_out);
    DeviceArray<uint16_t> merged_dev(static_cast<std::size_t>(merge * merge * vit_h));
    vk::vit_spatial_merge_3x3(vit_dev.get(), grid_h, grid_w, vit_h, merged_dev.get(),
                              ctx.stream.get());
    ctx.sync();
    const auto merged = merged_dev.download();
    SEPPIA_TEST_EQ(merged.size(), vit_out.size());
    for (std::size_t i = 0; i < merged.size(); ++i) {
        SEPPIA_TEST_EQ(merged[i], vit_out[i]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return 0;
    GpuContext ctx;
    VramScope vram;
    test_engram_gate_and_image_mask(ctx, fast);
    test_vit_2d_rope_aligner_and_geometry(ctx);
    vram.check_clean("kernels_deepseek_engram_vision");
    std::printf("[PASS] kernels_deepseek_engram_vision\n");
    return 0;
}
