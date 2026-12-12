#include "l0_common.h"
#include "core/arena.h"
#include "kernels/moe/moe.h"
#include "nn/ctx.h"
#include "nn/moe.h"

#include <random>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;

float swiglu_ref(float gate, float up, bool softcap) {
    float g = gate;
    if (softcap) g = 15.0f * std::tanh(g / 15.0f);
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (g * sig) * up;
}

void run_moe_lora_case(const GpuContext& ctx, bool broadcast, bool softcap, bool with_conv,
                       bool with_tree, int m_dec, int prefill_tokens) {
    constexpr int kH = 2304;
    constexpr int kI = 1152;
    constexpr int kE = 128;
    constexpr int kK = 8;
    constexpr int kR = 32;
    const moe::Shape shape{kH, kI, kE, kK, softcap};
    const cudaStream_t stream = ctx.stream.get();

    std::mt19937 rng(broadcast ? 101u : 202u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> small(-0.08f, 0.08f);

    const std::size_t w13_code_bytes = std::size_t{kE} * (2 * kI) * (kH / 2);
    const std::size_t w13_sc_bytes = std::size_t{kE} * (2 * kI) * (kH / 16);
    const std::size_t w2_code_bytes = std::size_t{kE} * kH * (kI / 2);
    const std::size_t w2_sc_bytes = std::size_t{kE} * kH * (kI / 16);

    std::vector<uint8_t> w13_codes(w13_code_bytes, 0x22u);
    std::vector<uint8_t> w13_scales(w13_sc_bytes, 0x38u);
    std::vector<float> w13_fac(kE, 0.005f);
    std::vector<uint8_t> w2_codes(w2_code_bytes, 0x22u);
    std::vector<uint8_t> w2_scales(w2_sc_bytes, 0x38u);
    std::vector<float> w2_fac(kE, 0.005f);

    for (int e = 0; e < kE; ++e) {
        w13_fac[e] = 0.004f + 0.0001f * static_cast<float>(e % 17);
        w2_fac[e] = 0.004f + 0.0001f * static_cast<float>((e + 5) % 13);
    }

    DeviceArray<uint8_t> d_w13_c(w13_codes), d_w13_s(w13_scales);
    DeviceArray<float> d_w13_f(w13_fac);
    DeviceArray<uint8_t> d_w2_c(w2_codes), d_w2_s(w2_scales);
    DeviceArray<float> d_w2_f(w2_fac);

    weights::Expert expert{};
    expert.w13 = d_w13_c.get();
    expert.w13_scale = d_w13_s.get();
    expert.w13_factor = d_w13_f.get();
    expert.w2 = d_w2_c.get();
    expert.w2_scale = d_w2_s.get();
    expert.w2_factor = d_w2_f.get();
    expert.w13_format = weights::ExpertFormat::nvfp4;
    expert.w2_format = weights::ExpertFormat::nvfp4;
    expert.gate_up = weights::GateUpLayout::interleaved;

    const int ea_up = broadcast ? 1 : kE;
    const int eb_up = kE;
    const int ea_dn = kE;
    const int eb_dn = broadcast ? 1 : kE;

    auto make_bf16 = [&](std::size_t n) {
        std::vector<uint16_t> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(small(rng));
        return v;
    };

    const std::vector<uint16_t> w1_a = make_bf16(std::size_t(ea_up) * kR * kH);
    const std::vector<uint16_t> w1_b = make_bf16(std::size_t(eb_up) * kI * kR);
    const std::vector<uint16_t> w3_a = make_bf16(std::size_t(ea_up) * kR * kH);
    const std::vector<uint16_t> w3_b = make_bf16(std::size_t(eb_up) * kI * kR);
    const std::vector<uint16_t> w2_a = make_bf16(std::size_t(ea_dn) * kR * kI);
    const std::vector<uint16_t> w2_b = make_bf16(std::size_t(eb_dn) * kH * kR);

    DeviceArray<uint16_t> d_w1_a(w1_a), d_w1_b(w1_b), d_w3_a(w3_a), d_w3_b(w3_b), d_w2_a(w2_a),
        d_w2_b(w2_b);

    const float sc1 = 0.75f;
    const float sc3 = 0.65f;
    const float sc2 = 0.85f;
    moe::ExpertLora lora{};
    lora.w1[0] = moe::LoraProj{d_w1_a.get(), d_w1_b.get(), ea_up, eb_up, kR, sc1};
    lora.n_w1 = 1;
    lora.w3[0] = moe::LoraProj{d_w3_a.get(), d_w3_b.get(), ea_up, eb_up, kR, sc3};
    lora.n_w3 = 1;
    lora.w2[0] = moe::LoraProj{d_w2_a.get(), d_w2_b.get(), ea_dn, eb_dn, kR, sc2};
    lora.n_w2 = 1;

    nn::MoE mod{};
    mod.experts = expert;
    mod.lora = &lora;
    mod.facts = &ctx.facts;
    mod.paths = &ctx.paths;
    mod.shape = shape;

    auto cpu_moe_tokens = [&](const std::vector<uint16_t>& x_bf16, int toks,
                              const std::vector<int32_t>& idx, const std::vector<float>& wts) {
        std::vector<float> out(std::size_t(toks) * kH, 0.0f);
        for (int t = 0; t < toks; ++t) {
            double xsum = 0.0;
            for (int c = 0; c < kH; ++c) xsum += bf16_to_f32(x_bf16[std::size_t(t) * kH + c]);
            for (int k = 0; k < kK; ++k) {
                const int e = idx[std::size_t(t) * kK + k];
                const float wt = wts[std::size_t(t) * kK + k];
                const int ea1 = ea_up == 1 ? 0 : e;
                const int eb1 = eb_up == 1 ? 0 : e;
                const int ea2 = ea_dn == 1 ? 0 : e;
                const int eb2 = eb_dn == 1 ? 0 : e;

                std::vector<double> z1(kR, 0.0), z3(kR, 0.0);
                for (int r = 0; r < kR; ++r) {
                    double s1 = 0.0, s3 = 0.0;
                    for (int c = 0; c < kH; ++c) {
                        const double xv = bf16_to_f32(x_bf16[std::size_t(t) * kH + c]);
                        s1 += bf16_to_f32(w1_a[(std::size_t(ea1) * kR + r) * kH + c]) * xv;
                        s3 += bf16_to_f32(w3_a[(std::size_t(ea1) * kR + r) * kH + c]) * xv;
                    }
                    z1[r] = s1;
                    z3[r] = s3;
                }
                const double base_gu = xsum * static_cast<double>(w13_fac[e]);
                std::vector<float> act(kI);
                double asum = 0.0;
                for (int i = 0; i < kI; ++i) {
                    double dg = 0.0, du = 0.0;
                    for (int r = 0; r < kR; ++r) {
                        dg += bf16_to_f32(w1_b[(std::size_t(eb1) * kI + i) * kR + r]) * z1[r];
                        du += bf16_to_f32(w3_b[(std::size_t(eb1) * kI + i) * kR + r]) * z3[r];
                    }
                    const float g = static_cast<float>(base_gu + dg * sc1);
                    const float u = static_cast<float>(base_gu + du * sc3);
                    act[i] = round_bf16_f32(swiglu_ref(g, u, softcap));
                    asum += act[i];
                }
                std::vector<double> z2(kR, 0.0);
                for (int r = 0; r < kR; ++r) {
                    double s2 = 0.0;
                    for (int i = 0; i < kI; ++i) {
                        s2 += bf16_to_f32(w2_a[(std::size_t(ea2) * kR + r) * kI + i]) * act[i];
                    }
                    z2[r] = s2;
                }
                const double base_dn = asum * static_cast<double>(w2_fac[e]);
                for (int h = 0; h < kH; ++h) {
                    double dd = 0.0;
                    for (int r = 0; r < kR; ++r) {
                        dd += bf16_to_f32(w2_b[(std::size_t(eb2) * kH + h) * kR + r]) * z2[r];
                    }
                    out[std::size_t(t) * kH + h] += wt * static_cast<float>(base_dn + dd * sc2);
                }
            }
        }
        return out;
    };

    {
        std::vector<uint16_t> x_h(std::size_t(m_dec) * kH);
        for (auto& v : x_h) v = f32_to_bf16(dist(rng));
        std::vector<int32_t> idx_h(std::size_t(m_dec) * kK);
        std::vector<float> wts_h(std::size_t(m_dec) * kK);
        for (int t = 0; t < m_dec; ++t) {
            for (int k = 0; k < kK; ++k) {
                idx_h[std::size_t(t) * kK + k] = (t * 13 + k * 7) % kE;
                wts_h[std::size_t(t) * kK + k] = 0.1f + 0.05f * static_cast<float>(k);
            }
        }
        std::vector<float> conv_w_h(4 * kH, 0.0f);
        std::vector<float> conv_st_h(3 * kH, 0.0f);
        std::vector<uint8_t> tree_h(m_dec, 0u);
        if (with_conv) {
            for (auto& v : conv_w_h) v = small(rng);
            for (auto& v : conv_st_h) v = small(rng);
        }
        if (with_tree) {
            for (int t = 1; t < m_dec; ++t) tree_h[t] = static_cast<uint8_t>((1u << t) - 1u);
        }

        DeviceArray<uint16_t> d_x(x_h);
        DeviceArray<int32_t> d_idx(idx_h);
        DeviceArray<float> d_wts(wts_h), d_cw(conv_w_h), d_cs(conv_st_h);
        DeviceArray<uint8_t> d_tree(tree_h);
        DeviceArray<float> d_out(std::size_t(m_dec) * kH);

        const auto wb = mod.workspace_bytes(m_dec, 0);
        DeviceArray<uint32_t> d_cnt(std::max<std::size_t>(wb.counter_bytes, 256u) / sizeof(uint32_t));
        moe::Workspace mws{};
        mws.counters = d_cnt.get();
        mws.counter_bytes = d_cnt.bytes();

        nn::Ctx measure = nn::Ctx::measure();
        mod.decode(measure, nn::Tensor<const __nv_bfloat16>{nullptr, m_dec, kH}, nullptr, nullptr,
                   with_conv ? d_cw.get() : nullptr, with_conv ? d_cs.get() : nullptr, nullptr,
                   nullptr, with_tree ? d_tree.get() : nullptr, mws);
        cuda::DeviceBuffer arena_buf(std::max<std::size_t>(measure.peak_bytes, 256u));
        nn::Ctx run_ctx = nn::Ctx::over(arena_buf.data(), arena_buf.bytes(), stream);
        mod.decode(run_ctx,
                   nn::Tensor<const __nv_bfloat16>{
                       reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m_dec, kH},
                   d_idx.get(), d_wts.get(), with_conv ? d_cw.get() : nullptr,
                   with_conv ? d_cs.get() : nullptr, d_out.get(), nullptr,
                   with_tree ? d_tree.get() : nullptr, mws);
        ctx.sync();

        const std::vector<float> got = d_out.download();
        std::vector<float> ref = cpu_moe_tokens(x_h, m_dec, idx_h, wts_h);
        if (with_conv) {
            std::vector<float> conv_ref(std::size_t(m_dec) * kH, 0.0f);
            for (int ch = 0; ch < kH; ++ch) {
                const float w0 = conv_w_h[4 * ch + 0];
                const float w1 = conv_w_h[4 * ch + 1];
                const float w2 = conv_w_h[4 * ch + 2];
                const float w3 = conv_w_h[4 * ch + 3];
                std::vector<float> ext(3 + m_dec);
                ext[0] = conv_st_h[ch];
                ext[1] = conv_st_h[kH + ch];
                ext[2] = conv_st_h[2 * kH + ch];
                for (int mm = 0; mm < m_dec; ++mm) ext[3 + mm] = ref[std::size_t(mm) * kH + ch];
                for (int mm = 0; mm < m_dec; ++mm) {
                    const float y = (ext[mm] * w0 + ext[mm + 1] * w1 + ext[mm + 2] * w2 +
                                     ext[mm + 3] * (1.0f + w3)) /
                                    std::sqrt(5.0f);
                    conv_ref[std::size_t(mm) * kH + ch] = y;
                }
            }
            ref = std::move(conv_ref);
        }

        float max_abs = 0.0f;
        float max_ref = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
            max_ref = std::max(max_ref, std::abs(ref[i]));
        }
        std::printf("  decode bcast=%d softcap=%d conv=%d tree=%d m=%d: max_abs=%.5f peak=%.4f\n",
                    int(broadcast), int(softcap), int(with_conv), int(with_tree), m_dec, max_abs,
                    max_ref);
        SEPPIA_TEST_CHECK(max_abs < std::max(0.05f, 0.03f * max_ref));
    }

    if (prefill_tokens > 0) {
        std::vector<uint16_t> x_h(std::size_t(prefill_tokens) * kH);
        for (auto& v : x_h) v = f32_to_bf16(dist(rng));
        std::vector<float> rlog_h(std::size_t(prefill_tokens) * kE);
        for (int t = 0; t < prefill_tokens; ++t) {
            for (int e = 0; e < kE; ++e) {
                rlog_h[std::size_t(t) * kE + e] = -5.0f;
            }
            for (int k = 0; k < kK; ++k) {
                const int e = (t * 11 + k * 5) % kE;
                rlog_h[std::size_t(t) * kE + e] = 2.0f + 0.1f * static_cast<float>(k);
            }
        }
        std::vector<float> rbias_h(kE, 0.0f);

        DeviceArray<uint16_t> d_x(x_h);
        DeviceArray<float> d_rl(rlog_h), d_rb(rbias_h);
        DeviceArray<uint16_t> d_out(std::size_t(prefill_tokens) * kH);
        DeviceArray<int32_t> d_idx_chk(std::size_t(prefill_tokens) * kK);
        DeviceArray<float> d_wts_chk(std::size_t(prefill_tokens) * kK);

        mod.router_bias = d_rb.get();
        nn::Ctx measure = nn::Ctx::measure();
        mod.prefill(measure, nn::Tensor<const __nv_bfloat16>{nullptr, prefill_tokens, kH},
                    d_rl.get(), nn::Tensor<__nv_bfloat16>{nullptr, prefill_tokens, kH});
        cuda::DeviceBuffer arena_buf(std::max<std::size_t>(measure.peak_bytes, 256u));
        nn::Ctx run_ctx = nn::Ctx::over(arena_buf.data(), arena_buf.bytes(), stream);
        mod.prefill(run_ctx,
                    nn::Tensor<const __nv_bfloat16>{
                        reinterpret_cast<const __nv_bfloat16*>(d_x.get()), prefill_tokens, kH},
                    d_rl.get(),
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                              prefill_tokens, kH});

        moe::topk(d_rl.get(), d_rb.get(), prefill_tokens, d_idx_chk.get(), d_wts_chk.get(), nullptr,
                  stream, shape, false);
        ctx.sync();
        const auto idx_h = d_idx_chk.download();
        const auto wts_h = d_wts_chk.download();
        const auto got_u16 = d_out.download();
        const std::vector<float> ref = cpu_moe_tokens(x_h, prefill_tokens, idx_h, wts_h);

        float max_abs = 0.0f;
        float max_ref = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const float g = bf16_to_f32(got_u16[i]);
            max_abs = std::max(max_abs, std::abs(g - ref[i]));
            max_ref = std::max(max_ref, std::abs(ref[i]));
        }
        std::printf("  prefill bcast=%d softcap=%d toks=%d: max_abs=%.5f peak=%.4f\n",
                    int(broadcast), int(softcap), prefill_tokens, max_abs, max_ref);
        SEPPIA_TEST_CHECK(max_abs < std::max(0.06f, 0.04f * max_ref));
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_lora", [] {
        GpuContext ctx;
        run_moe_lora_case(ctx, true, true, true, false, 1, 19);
        run_moe_lora_case(ctx, true, true, true, true, 4, 0);
        run_moe_lora_case(ctx, false, false, false, false, 4, 11);
    });
}
