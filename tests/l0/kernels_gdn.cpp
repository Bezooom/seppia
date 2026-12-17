#include "l0_common.h"

#include "core/l2_window.h"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace gdn = seppia::kernels::gdn;

namespace {

double softplus_f64(double x) noexcept { return x > 20.0 ? x : std::log1p(std::exp(x)); }

struct ConvRef {
    std::vector<double> out;
    std::vector<double> state;
};

ConvRef conv1d_silu_ref(const std::vector<float>& x, const std::vector<float>& w,
                        const std::vector<float>* state_in, int tokens, int channels, int conv_k) {
    ConvRef r;
    r.out.resize(static_cast<std::size_t>(tokens) * channels);
    r.state.assign(static_cast<std::size_t>(conv_k - 1) * channels, 0.0);
    std::vector<double> hist(static_cast<std::size_t>(conv_k - 1) * channels, 0.0);
    if (state_in) {
        for (std::size_t i = 0; i < hist.size(); ++i) hist[i] = static_cast<double>((*state_in)[i]);
    }
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < channels; ++c) {
            const double xt = static_cast<double>(x[static_cast<std::size_t>(t) * channels + c]);
            double acc = 0.0;
            for (int j = 0; j < conv_k - 1; ++j) {
                acc += static_cast<double>(w[static_cast<std::size_t>(c) * conv_k + j]) *
                       hist[static_cast<std::size_t>(j) * channels + c];
            }
            acc += static_cast<double>(w[static_cast<std::size_t>(c) * conv_k + (conv_k - 1)]) * xt;
            r.out[static_cast<std::size_t>(t) * channels + c] = silu_f64(acc);
            for (int j = 0; j < conv_k - 2; ++j) {
                hist[static_cast<std::size_t>(j) * channels + c] =
                    hist[static_cast<std::size_t>(j + 1) * channels + c];
            }
            hist[static_cast<std::size_t>(conv_k - 2) * channels + c] = xt;
        }
    }
    r.state = std::move(hist);
    return r;
}

struct DeltaRef {
    std::vector<double> out;
    std::vector<double> state;
};

DeltaRef delta_rule_ref(const gdn::Shape& s, const std::vector<float>& qkv, int stride,
                        int q_off, int k_off, int v_off, const std::vector<float>& g,
                        const std::vector<float>& beta, const std::vector<float>* state_in,
                        int tokens) {
    const int d = s.head_dim;
    const int hv = s.v_heads;
    const int hk_count = s.k_heads;
    const int v_per_k = s.v_per_k();
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));

    DeltaRef r;
    r.out.resize(static_cast<std::size_t>(tokens) * hv * d, 0.0);
    r.state.assign(s.recurrent_state_elems(), 0.0);
    if (state_in) {
        for (std::size_t i = 0; i < r.state.size(); ++i) r.state[i] = static_cast<double>((*state_in)[i]);
    }

    std::vector<double> q_norm(static_cast<std::size_t>(hk_count) * d);
    std::vector<double> k_norm(static_cast<std::size_t>(hk_count) * d);

    for (int t = 0; t < tokens; ++t) {
        const std::size_t row = static_cast<std::size_t>(t) * stride;
        for (int hk = 0; hk < hk_count; ++hk) {
            double qss = 0.0;
            double kss = 0.0;
            for (int i = 0; i < d; ++i) {
                const double qv = static_cast<double>(qkv[row + q_off + hk * d + i]);
                const double kv = static_cast<double>(qkv[row + k_off + hk * d + i]);
                qss += qv * qv;
                kss += kv * kv;
            }
            const double qinv = inv_sqrt_d / std::sqrt(qss + static_cast<double>(s.rms_eps));
            const double kinv = 1.0 / std::sqrt(kss + static_cast<double>(s.rms_eps));
            for (int i = 0; i < d; ++i) {
                q_norm[static_cast<std::size_t>(hk) * d + i] =
                    static_cast<double>(qkv[row + q_off + hk * d + i]) * qinv;
                k_norm[static_cast<std::size_t>(hk) * d + i] =
                    static_cast<double>(qkv[row + k_off + hk * d + i]) * kinv;
            }
        }

        for (int h = 0; h < hv; ++h) {
            const int hk = (s.head_map == gdn::HeadMap::tiled) ? (h % hk_count) : (h / v_per_k);
            const double decay = std::exp(static_cast<double>(g[static_cast<std::size_t>(t) * hv + h]));
            const double bt = static_cast<double>(beta[static_cast<std::size_t>(t) * hv + h]);
            const std::size_t sh = static_cast<std::size_t>(h) * d * d;
            for (int j = 0; j < d; ++j) {
                const std::size_t sj = sh + static_cast<std::size_t>(j) * d;
                double kv_mem = 0.0;
                for (int i = 0; i < d; ++i) {
                    r.state[sj + i] *= decay;
                    kv_mem += r.state[sj + i] * k_norm[static_cast<std::size_t>(hk) * d + i];
                }
                const double vj = static_cast<double>(qkv[row + v_off + h * d + j]);
                const double delta = (vj - kv_mem) * bt;
                double o_val = 0.0;
                for (int i = 0; i < d; ++i) {
                    r.state[sj + i] += k_norm[static_cast<std::size_t>(hk) * d + i] * delta;
                    o_val += r.state[sj + i] * q_norm[static_cast<std::size_t>(hk) * d + i];
                }
                r.out[(static_cast<std::size_t>(t) * hv + h) * d + j] = o_val;
            }
        }
    }
    return r;
}

bool test_conv1d(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_tokens = 37;
    constexpr int k_channels = 8192;
    constexpr int k_conv = 4;

    const std::vector<float> x_f32 = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_channels, 0.7);
    const std::vector<float> w_f32 = randn(rng, static_cast<std::size_t>(k_channels) * k_conv, 0.5);
    const std::vector<float> s0_f32 = randn(rng, static_cast<std::size_t>(k_conv - 1) * k_channels, 0.6);

    const ConvRef ref = conv1d_silu_ref(x_f32, w_f32, &s0_f32, k_tokens, k_channels, k_conv);

    DeviceArray<uint16_t> d_x(to_bf16(x_f32));
    DeviceArray<float> d_w(w_f32);
    DeviceArray<float> d_s_prefill(s0_f32);
    DeviceArray<uint16_t> d_out_prefill(x_f32.size());

    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()), d_w.get(),
                     d_s_prefill.get(), d_s_prefill.get(),
                     reinterpret_cast<__nv_bfloat16*>(d_out_prefill.get()), k_tokens, k_channels,
                     k_conv, ctx.stream.get());
    ctx.sync();

    const std::vector<uint16_t> h_out_prefill_u16 = d_out_prefill.download();
    const std::vector<float> h_s_prefill = d_s_prefill.download();
    ok &= OracleCheck{"conv1d prefill T=37 out", 1.2e-2, 1.5e-2, 1.0}(
        bf16_to_f32_vec(h_out_prefill_u16), ref.out);
    ok &= OracleCheck{"conv1d prefill T=37 state", 1e-5, 1e-5, 1.0}(h_s_prefill, ref.state);

    DeviceArray<float> d_s_dec(s0_f32);
    DeviceArray<uint16_t> d_out_dec(x_f32.size());
    for (int t = 0; t < k_tokens; ++t) {
        gdn::conv1d_silu(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get() + static_cast<std::size_t>(t) * k_channels),
            d_w.get(), d_s_dec.get(), d_s_dec.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_dec.get() + static_cast<std::size_t>(t) * k_channels),
            1, k_channels, k_conv, ctx.stream.get());
    }
    ctx.sync();

    const std::vector<uint16_t> h_out_dec_u16 = d_out_dec.download();
    const std::vector<float> h_s_dec = d_s_dec.download();
    const bool out_exact = (h_out_dec_u16 == h_out_prefill_u16);
    const bool state_exact = (std::memcmp(h_s_dec.data(), h_s_prefill.data(),
                                          h_s_dec.size() * sizeof(float)) == 0);
    std::printf("%s conv1d decode M=1 vs prefill bit-exact: out=%d state=%d\n",
                (out_exact && state_exact) ? "PASS" : "FAIL", int(out_exact), int(state_exact));
    ok &= out_exact && state_exact;

    constexpr int k_spec_m = 8;
    constexpr int k_commit = 3;
    DeviceArray<float> d_s_spec(s0_f32);
    DeviceArray<uint16_t> d_out_spec(static_cast<std::size_t>(k_spec_m) * k_channels);
    DeviceArray<float> d_snaps(static_cast<std::size_t>(k_spec_m) * (k_conv - 1) * k_channels);

    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()), d_w.get(), d_s_spec.get(),
                     d_s_spec.get(), reinterpret_cast<__nv_bfloat16*>(d_out_spec.get()), k_spec_m,
                     k_channels, k_conv, ctx.stream.get(), d_snaps.get(), k_commit);
    ctx.sync();

    const std::vector<uint16_t> h_out_spec = d_out_spec.download();
    const std::vector<float> h_s_commit = d_s_spec.download();
    const std::vector<float> h_snaps = d_snaps.download();
    const bool spec_out_exact = std::equal(h_out_spec.begin(), h_out_spec.end(),
                                           h_out_prefill_u16.begin());
    const std::size_t s_elems = static_cast<std::size_t>(k_conv - 1) * k_channels;
    const bool snap_commit_exact =
        std::memcmp(h_s_commit.data(), h_snaps.data() + (k_commit - 1) * s_elems,
                    s_elems * sizeof(float)) == 0;
    const ConvRef ref_c3 = conv1d_silu_ref(x_f32, w_f32, &s0_f32, k_commit, k_channels, k_conv);
    ok &= OracleCheck{"conv1d spec M=8 commit=3 state", 1e-5, 1e-5, 1.0}(h_s_commit, ref_c3.state);
    std::printf("%s conv1d spec M=8 bit-exact: out=%d snap_commit=%d\n",
                (spec_out_exact && snap_commit_exact) ? "PASS" : "FAIL", int(spec_out_exact),
                int(snap_commit_exact));
    ok &= spec_out_exact && snap_commit_exact;

    const std::vector<float> w_bf16_f32 = randn_bf16(rng, w_f32.size(), 0.5);
    const ConvRef ref_bf16 = conv1d_silu_ref(x_f32, w_bf16_f32, nullptr, k_tokens, k_channels, k_conv);
    DeviceArray<uint16_t> d_w_bf16(to_bf16(w_bf16_f32));
    DeviceArray<float> d_s_bf16(s_elems);
    DeviceArray<uint16_t> d_out_bf16(x_f32.size());
    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                     reinterpret_cast<const __nv_bfloat16*>(d_w_bf16.get()), nullptr,
                     d_s_bf16.get(), reinterpret_cast<__nv_bfloat16*>(d_out_bf16.get()), k_tokens,
                     k_channels, k_conv, ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"conv1d bf16 weight zero-init T=37", 1.2e-2, 1.5e-2, 1.0}(
        bf16_download(d_out_bf16), ref_bf16.out);
    return ok;
}

std::vector<uint16_t> to_f16_bits(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const __half_raw r = __float2half_rn(v[i]);
        out[i] = r.x;
    }
    return out;
}

std::vector<float> from_f16_bits(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        __half_raw r{};
        r.x = v[i];
        out[i] = __half2float(__half(r));
    }
    return out;
}

struct GdnRecurrentInputs {
    std::vector<float> qkv_f32;
    std::vector<float> a_f32;
    std::vector<float> b_f32;
    std::vector<float> a_log;
    std::vector<float> dt_bias;
    std::vector<double> g_ref;
    std::vector<double> beta_ref;
    std::vector<float> g_f32;
    std::vector<float> beta_f32;
};

GdnRecurrentInputs make_recurrent_inputs(Rng& rng, const gdn::Shape& s, int tokens) {
    GdnRecurrentInputs in;
    in.qkv_f32 = randn_bf16(rng, static_cast<std::size_t>(tokens) * s.qkv_dim(), 0.5);
    in.a_f32 = randn_bf16(rng, static_cast<std::size_t>(tokens) * s.v_heads, 0.8);
    in.b_f32 = randn_bf16(rng, static_cast<std::size_t>(tokens) * s.v_heads, 1.0);
    in.a_log = randn(rng, s.v_heads, 0.7, -1.0);
    in.dt_bias = randn(rng, s.v_heads, 0.5, 0.2);
    const std::size_t n_gates = static_cast<std::size_t>(tokens) * s.v_heads;
    in.g_ref.resize(n_gates);
    in.beta_ref.resize(n_gates);
    in.g_f32.resize(n_gates);
    in.beta_f32.resize(n_gates);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < s.v_heads; ++h) {
            const std::size_t i = static_cast<std::size_t>(t) * s.v_heads + h;
            in.g_ref[i] = -std::exp(static_cast<double>(in.a_log[h])) *
                          softplus_f64(static_cast<double>(in.a_f32[i]) + static_cast<double>(in.dt_bias[h]));
            in.beta_ref[i] = sigmoid_f64(static_cast<double>(in.b_f32[i]));
            in.g_f32[i] = static_cast<float>(in.g_ref[i]);
            in.beta_f32[i] = static_cast<float>(in.beta_ref[i]);
        }
    }
    return in;
}

bool test_gates_and_recurrent(GpuContext& ctx, Rng& rng, gdn::HeadMap head_map, bool fp16_strided) {
    bool ok = true;
    gdn::Shape s{};
    s.head_map = head_map;
    const char* map_tag = (head_map == gdn::HeadMap::tiled) ? "tiled" : "grouped";
    constexpr int k_tokens = 8;
    constexpr int k_commit = 3;

    const GdnRecurrentInputs in = make_recurrent_inputs(rng, s, k_tokens);
    const std::vector<float> s0_raw = randn(rng, s.recurrent_state_elems(), 0.2);
    const std::vector<uint16_t> s0_f16 = fp16_strided ? to_f16_bits(s0_raw) : std::vector<uint16_t>{};
    const std::vector<float> s0 = fp16_strided ? from_f16_bits(s0_f16) : s0_raw;

    const DeltaRef ref = delta_rule_ref(s, in.qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                        in.g_f32, in.beta_f32, &s0, k_tokens);
    const DeltaRef ref_c3 = delta_rule_ref(s, in.qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                           in.g_f32, in.beta_f32, &s0, k_commit);

    DeviceArray<uint16_t> d_qkv(to_bf16(in.qkv_f32));
    DeviceArray<float> d_a_log(in.a_log);
    DeviceArray<float> d_dt(in.dt_bias);
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();

    if (fp16_strided) {
        std::vector<uint16_t> ba_merged(static_cast<std::size_t>(k_tokens) * 2 * s.v_heads);
        for (int t = 0; t < k_tokens; ++t) {
            for (int h = 0; h < s.v_heads; ++h) {
                const std::size_t i = static_cast<std::size_t>(t) * s.v_heads + h;
                ba_merged[static_cast<std::size_t>(t) * 2 * s.v_heads + h] = f32_to_bf16(in.b_f32[i]);
                ba_merged[static_cast<std::size_t>(t) * 2 * s.v_heads + s.v_heads + h] =
                    f32_to_bf16(in.a_f32[i]);
            }
        }
        DeviceArray<uint16_t> d_ba(ba_merged);
        DeviceArray<uint16_t> d_s_f16(s0_f16);
        DeviceArray<float> d_out(static_cast<std::size_t>(k_tokens) * s.value_dim());
        DeviceArray<uint16_t> d_snaps(static_cast<std::size_t>(k_tokens) * s.recurrent_state_elems());
        const auto* ba_ptr = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

        gdn::recurrent_step_fused_snap16(
            s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr,
            d_a_log.get(), d_dt.get(), false, reinterpret_cast<const __half*>(d_s_f16.get()),
            reinterpret_cast<__half*>(d_s_f16.get()), d_out.get(), k_tokens, ctx.stream.get(),
            reinterpret_cast<__half*>(d_snaps.get()), k_commit, k_tokens - 1, 2 * s.v_heads);
        ctx.sync();
        ok &= OracleCheck{"recurrent fp16+strided_ba M=8 out", 2e-4, 2e-4, 1.0}(d_out.download(), ref.out);
        ok &= OracleCheck{"recurrent fp16+strided_ba commit=3 state", 2e-3, 1e-3, 1.0}(
            from_f16_bits(d_s_f16.download()), ref_c3.state);
        return ok;
    }

    DeviceArray<uint16_t> d_a(to_bf16(in.a_f32));
    DeviceArray<uint16_t> d_b(to_bf16(in.b_f32));
    DeviceArray<float> d_g(in.g_ref.size());
    DeviceArray<float> d_beta(in.beta_ref.size());

    gdn::compute_gates(reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                       reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(), d_dt.get(),
                       k_tokens, s.v_heads, d_g.get(), d_beta.get(), ctx.stream.get(), false);
    ctx.sync();
    ok &= OracleCheck{"compute_gates g", 1e-5, 1e-5, 1.0}(d_g.download(), in.g_ref);
    ok &= OracleCheck{"compute_gates beta", 1e-5, 1e-5, 1.0}(d_beta.download(), in.beta_ref);

    std::vector<float> neg_exp_a(s.v_heads);
    for (int h = 0; h < s.v_heads; ++h) neg_exp_a[h] = -std::exp(in.a_log[h]);
    DeviceArray<float> d_neg_exp_a(neg_exp_a);
    DeviceArray<float> d_g_gguf(in.g_ref.size());
    DeviceArray<float> d_beta_gguf(in.beta_ref.size());
    gdn::compute_gates(reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                       reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_neg_exp_a.get(),
                       d_dt.get(), k_tokens, s.v_heads, d_g_gguf.get(), d_beta_gguf.get(),
                       ctx.stream.get(), true);
    ctx.sync();
    ok &= OracleCheck{"compute_gates gguf neg_exp g", 1e-5, 1e-5, 1.0}(d_g_gguf.download(), in.g_ref);

    DeviceArray<float> d_s_seq(s0);
    DeviceArray<float> d_out_seq(static_cast<std::size_t>(k_tokens) * s.value_dim());
    for (int t = 0; t < k_tokens; ++t) {
        const std::size_t row_off = static_cast<std::size_t>(t) * s.qkv_dim();
        gdn::recurrent_step(s, q_ptr + row_off, k_ptr + row_off, v_ptr + row_off, s.qkv_dim(),
                            s.qkv_dim(), s.qkv_dim(), d_g.get() + t * s.v_heads,
                            d_beta.get() + t * s.v_heads, d_s_seq.get(), d_s_seq.get(),
                            d_out_seq.get() + static_cast<std::size_t>(t) * s.value_dim(), 1,
                            ctx.stream.get());
    }
    ctx.sync();
    std::printf("checking recurrent M=1 (%s)\n", map_tag);
    ok &= OracleCheck{"recurrent M=1 out", 1e-4, 1e-4, 1.0}(d_out_seq.download(), ref.out);
    ok &= OracleCheck{"recurrent M=1 state", 1e-4, 1e-4, 1.0}(d_s_seq.download(), ref.state);

    DeviceArray<float> d_s_batch(s0);
    DeviceArray<float> d_out_batch(static_cast<std::size_t>(k_tokens) * s.value_dim());
    DeviceArray<float> d_snaps(static_cast<std::size_t>(k_tokens) * s.recurrent_state_elems());
    gdn::recurrent_step_fused(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
                              reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                              reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(),
                              d_dt.get(), false, d_s_batch.get(), d_s_batch.get(),
                              d_out_batch.get(), k_tokens, ctx.stream.get(), d_snaps.get(),
                              k_commit);
    ctx.sync();

    ok &= OracleCheck{"recurrent_fused M=8 out", 1e-4, 1e-4, 1.0}(d_out_batch.download(), ref.out);
    const std::vector<float> h_snaps = d_snaps.download();
    const std::vector<float> h_s_commit = d_s_batch.download();
    const std::size_t st_elems = s.recurrent_state_elems();
    const std::vector<float> h_snap_last(h_snaps.begin() + (k_tokens - 1) * st_elems, h_snaps.end());
    ok &= OracleCheck{"recurrent_fused M=8 last snap", 1e-4, 1e-4, 1.0}(h_snap_last, ref.state);
    ok &= OracleCheck{"recurrent_fused M=8 commit=3 state", 1e-4, 1e-4, 1.0}(h_s_commit, ref_c3.state);

    std::vector<uint16_t> h_snap16_init(static_cast<std::size_t>(k_tokens) * st_elems, 0x7C00u);
    DeviceArray<uint16_t> d_snaps16(h_snap16_init);
    DeviceArray<float> d_s_batch16(s0);
    DeviceArray<float> d_out_batch16(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::recurrent_step_fused_snap16(
        s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
        reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(), d_dt.get(), false,
        d_s_batch16.get(), d_s_batch16.get(), d_out_batch16.get(), k_tokens, ctx.stream.get(),
        reinterpret_cast<__half*>(d_snaps16.get()), -1, k_tokens - 1);
    ctx.sync();
    const std::vector<uint16_t> h_snap16 = d_snaps16.download();
    const std::vector<uint16_t> h_snap16_c3_bits(h_snap16.begin() + (k_commit - 1) * st_elems,
                                                 h_snap16.begin() + k_commit * st_elems);
    ok &= OracleCheck{"recurrent_fused_snap16 commit=3 snap", 2e-3, 1e-3, 1.0}(
        from_f16_bits(h_snap16_c3_bits), ref_c3.state);
    bool skipped_last = true;
    for (std::size_t i = 0; i < st_elems; ++i) {
        if (h_snap16[(k_tokens - 1) * st_elems + i] != 0x7C00u) {
            skipped_last = false;
            break;
        }
    }
    SEPPIA_TEST_CHECK(skipped_last);
    return ok;
}

bool test_prefill(GpuContext& ctx, Rng& rng, gdn::HeadMap head_map, bool fp16_state) {
    bool ok = true;
    gdn::Shape s{};
    s.head_map = head_map;
    const char* map_tag = (head_map == gdn::HeadMap::tiled) ? "tiled" : "grouped";
    constexpr int k_tokens = 130;

    const std::vector<float> qkv_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.qkv_dim(), 0.5);
    std::vector<float> g_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<float> beta_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    for (std::size_t i = 0; i < g_f32.size(); ++i) {
        g_f32[i] = static_cast<float>(-rng.uniform(0.01, 0.35));
        beta_f32[i] = static_cast<float>(rng.uniform(0.05, 0.95));
    }
    const std::vector<float> s0_raw = randn(rng, s.recurrent_state_elems(), 0.15);
    const std::vector<uint16_t> s0_f16 = fp16_state ? to_f16_bits(s0_raw) : std::vector<uint16_t>{};
    const std::vector<float> s0 = fp16_state ? from_f16_bits(s0_f16) : s0_raw;

    DeviceArray<uint16_t> d_qkv(to_bf16(qkv_f32));
    DeviceArray<float> d_g(g_f32);
    DeviceArray<float> d_beta(beta_f32);
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();

    if (fp16_state) {
        const DeltaRef ref = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(),
                                            2 * s.key_dim(), g_f32, beta_f32, &s0, k_tokens);
        DeviceArray<uint16_t> d_s_f16(s0_f16);
        DeviceArray<float> d_out(static_cast<std::size_t>(k_tokens) * s.value_dim());
        const std::size_t ws_bytes = gdn::prefill_workspace_bytes(s, k_tokens);
        DeviceArray<uint8_t> d_ws(ws_bytes);
        gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                     d_beta.get(), reinterpret_cast<const __half*>(d_s_f16.get()),
                     reinterpret_cast<__half*>(d_s_f16.get()), d_out.get(), k_tokens,
                     ctx.stream.get(), d_ws.get(), ws_bytes);
        ctx.sync();
        ok &= OracleCheck{"prefill 2-stage fp16 T=130 out", 1.5e-3, 1.5e-3, 1.0}(d_out.download(), ref.out);
        ok &= OracleCheck{"prefill 2-stage fp16 T=130 state", 3e-3, 2e-3, 1.0}(
            from_f16_bits(d_s_f16.download()), ref.state);
        return ok;
    }

    DeviceArray<float> d_s_seq(s0);
    DeviceArray<float> d_out_seq(static_cast<std::size_t>(k_tokens) * s.value_dim());
    for (int t = 0; t < k_tokens; ++t) {
        const std::size_t row_off = static_cast<std::size_t>(t) * s.qkv_dim();
        gdn::recurrent_step(s, q_ptr + row_off, k_ptr + row_off, v_ptr + row_off, s.qkv_dim(),
                            s.qkv_dim(), s.qkv_dim(), d_g.get() + t * s.v_heads,
                            d_beta.get() + t * s.v_heads, d_s_seq.get(), d_s_seq.get(),
                            d_out_seq.get() + static_cast<std::size_t>(t) * s.value_dim(), 1,
                            ctx.stream.get());
    }

    DeviceArray<float> d_s_pre(s0);
    DeviceArray<float> d_out_pre(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                 d_beta.get(), d_s_pre.get(), d_s_pre.get(), d_out_pre.get(), k_tokens,
                 ctx.stream.get());
    ctx.sync();

    const std::vector<float> h_out_seq = d_out_seq.download();
    const std::vector<float> h_s_seq = d_s_seq.download();
    const std::vector<float> h_out_pre = d_out_pre.download();
    const std::vector<float> h_s_pre = d_s_pre.download();
    const std::vector<double> out_seq_f64 = to_f64(h_out_seq);
    const std::vector<double> s_seq_f64 = to_f64(h_s_seq);

    std::printf("checking prefill T=130 (%s)\n", map_tag);
    ok &= OracleCheck{"prefill T=130 vs seq M=1 out", 1e-3, 1e-3, 1.0}(h_out_pre, out_seq_f64);
    ok &= OracleCheck{"prefill T=130 vs seq M=1 state", 1e-3, 1e-3, 1.0}(h_s_pre, s_seq_f64);

    if (head_map == gdn::HeadMap::grouped) {
        const DeltaRef ref = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(),
                                            2 * s.key_dim(), g_f32, beta_f32, &s0, k_tokens);
        ok &= OracleCheck{"prefill T=130 vs f64 out", 1e-3, 1e-3, 1.0}(h_out_pre, ref.out);
        ok &= OracleCheck{"prefill T=130 vs f64 state", 1e-3, 1e-3, 1.0}(h_s_pre, ref.state);
    }

    DeviceArray<float> d_s_pre_bf16(s0);
    DeviceArray<uint16_t> d_out_pre_bf16(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                 d_beta.get(), d_s_pre_bf16.get(), d_s_pre_bf16.get(),
                 reinterpret_cast<__nv_bfloat16*>(d_out_pre_bf16.get()), k_tokens,
                 ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"prefill T=130 bf16 out", 1.5e-2, 1.5e-2, 1.0}(
        bf16_download(d_out_pre_bf16), out_seq_f64);

    constexpr int k_prod_tokens = 2048;
    const std::vector<float> qkv_p =
        randn_bf16(rng, static_cast<std::size_t>(k_prod_tokens) * s.qkv_dim(), 0.5);
    std::vector<float> g_p(static_cast<std::size_t>(k_prod_tokens) * s.v_heads);
    std::vector<float> b_p(static_cast<std::size_t>(k_prod_tokens) * s.v_heads);
    for (std::size_t i = 0; i < g_p.size(); ++i) {
        g_p[i] = static_cast<float>(-rng.uniform(0.01, 0.25));
        b_p[i] = static_cast<float>(rng.uniform(0.05, 0.95));
    }
    DeviceArray<uint16_t> d_qkv_p(to_bf16(qkv_p));
    DeviceArray<float> d_g_p(g_p);
    DeviceArray<float> d_b_p(b_p);
    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(d_qkv_p.get());
    const auto* kp = qp + s.key_dim();
    const auto* vp = qp + 2 * s.key_dim();
    const std::size_t ws_p = gdn::prefill_workspace_bytes(s, k_prod_tokens);
    DeviceArray<uint8_t> d_ws_p(ws_p);

    DeviceArray<float> d_s1(s0);
    DeviceArray<float> d_s2(s0);
    DeviceArray<float> d_o1(static_cast<std::size_t>(k_prod_tokens) * s.value_dim());
    DeviceArray<float> d_o2(static_cast<std::size_t>(k_prod_tokens) * s.value_dim());
    gdn::prefill(s, qp, kp, vp, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g_p.get(), d_b_p.get(),
                 d_s1.get(), d_s1.get(), d_o1.get(), k_prod_tokens, ctx.stream.get());
    gdn::prefill(s, qp, kp, vp, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g_p.get(), d_b_p.get(),
                 d_s2.get(), d_s2.get(), d_o2.get(), k_prod_tokens, ctx.stream.get(), d_ws_p.get(),
                 ws_p);
    ctx.sync();
    ok &= OracleCheck{"prefill 2-stage vs 1-stage T=2048 f32 out", 2e-3, 2e-3, 1.0}(
        d_o2.download(), to_f64(d_o1.download()));
    ok &= OracleCheck{"prefill 2-stage vs 1-stage T=2048 f32 state", 2e-3, 2e-3, 1.0}(
        d_s2.download(), to_f64(d_s1.download()));

    DeviceArray<float> d_s2_bf(s0);
    DeviceArray<uint16_t> d_o2_bf(static_cast<std::size_t>(k_prod_tokens) * s.value_dim());
    gdn::prefill(s, qp, kp, vp, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g_p.get(), d_b_p.get(),
                 d_s2_bf.get(), d_s2_bf.get(), reinterpret_cast<__nv_bfloat16*>(d_o2_bf.get()),
                 k_prod_tokens, ctx.stream.get(), d_ws_p.get(), ws_p);
    ctx.sync();
    ok &= OracleCheck{"prefill 2-stage vs 1-stage T=2048 bf16 out", 1.5e-2, 1.5e-2, 1.0}(
        bf16_download(d_o2_bf), to_f64(d_o1.download()));

    for (int t_case : {233, 1784}) {
        const std::vector<float> qkv_c =
            randn_bf16(rng, static_cast<std::size_t>(t_case) * s.qkv_dim(), 2.5);
        std::vector<float> g_c(static_cast<std::size_t>(t_case) * s.v_heads);
        std::vector<float> b_c(static_cast<std::size_t>(t_case) * s.v_heads);
        for (std::size_t i = 0; i < g_c.size(); ++i) {
            g_c[i] = (i % 7 == 0) ? static_cast<float>(-rng.uniform(3.0, 12.0))
                                  : static_cast<float>(-rng.uniform(0.0001, 0.4));
            b_c[i] = static_cast<float>(rng.uniform(0.01, 0.99));
        }
        DeviceArray<uint16_t> d_qkv_c(to_bf16(qkv_c));
        DeviceArray<float> d_g_c(g_c);
        DeviceArray<float> d_b_c(b_c);
        const auto* qc = reinterpret_cast<const __nv_bfloat16*>(d_qkv_c.get());
        const auto* kc = qc + s.key_dim();
        const auto* vc = qc + 2 * s.key_dim();
        const std::size_t ws_c = gdn::prefill_workspace_bytes(s, t_case);
        DeviceArray<uint8_t> d_ws_c(ws_c);

        std::vector<float> z0(s.recurrent_state_elems(), 0.0f);
        DeviceArray<float> d_sz1(z0);
        DeviceArray<float> d_sz2(z0);
        DeviceArray<uint16_t> d_oz1(static_cast<std::size_t>(t_case) * s.value_dim());
        DeviceArray<uint16_t> d_oz2(static_cast<std::size_t>(t_case) * s.value_dim());
        gdn::prefill(s, qc, kc, vc, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g_c.get(), d_b_c.get(),
                     d_sz1.get(), d_sz1.get(), reinterpret_cast<__nv_bfloat16*>(d_oz1.get()), t_case,
                     ctx.stream.get());
        gdn::prefill(s, qc, kc, vc, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g_c.get(), d_b_c.get(),
                     d_sz2.get(), d_sz2.get(), reinterpret_cast<__nv_bfloat16*>(d_oz2.get()), t_case,
                     ctx.stream.get(), d_ws_c.get(), ws_c);
        ctx.sync();
        ok &= OracleCheck{"prefill 2-stage vs 1-stage zero-init bf16 out", 1.5e-2, 1.5e-2, 1.0}(
            bf16_download(d_oz2), to_f64(bf16_download(d_oz1)));
        ok &= OracleCheck{"prefill 2-stage vs 1-stage zero-init f32 state", 2e-3, 2e-3, 1.0}(
            d_sz2.download(), to_f64(d_sz1.download()));
    }
    return ok;
}

bool test_rms_norm_gated_sigmoid(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_rows = 8 * 32;
    constexpr int k_head_dim = 128;
    constexpr float k_eps = 1e-6f;

    const std::vector<float> x_f32 = randn(rng, static_cast<std::size_t>(k_rows) * k_head_dim, 0.8);
    const std::vector<float> z_f32 = randn_bf16(rng, static_cast<std::size_t>(k_rows) * k_head_dim, 1.5);
    const std::vector<float> w_f32 = randn(rng, k_head_dim, 0.4, 1.0);

    std::vector<double> ref(x_f32.size());
    for (int r = 0; r < k_rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < k_head_dim; ++d) {
            const double v = static_cast<double>(x_f32[static_cast<std::size_t>(r) * k_head_dim + d]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / k_head_dim + static_cast<double>(k_eps));
        for (int d = 0; d < k_head_dim; ++d) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_head_dim + d;
            ref[idx] = static_cast<double>(x_f32[idx]) * inv * static_cast<double>(w_f32[d]) *
                       sigmoid_f64(static_cast<double>(z_f32[idx]));
        }
    }

    DeviceArray<float> d_x(x_f32);
    DeviceArray<uint16_t> d_z(to_bf16(z_f32));
    DeviceArray<float> d_w(w_f32);
    DeviceArray<uint16_t> d_out(x_f32.size());

    gdn::rms_norm_gated_sigmoid(d_x.get(), reinterpret_cast<const __nv_bfloat16*>(d_z.get()),
                                d_w.get(), k_rows, k_head_dim, k_eps,
                                reinterpret_cast<__nv_bfloat16*>(d_out.get()), ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"rms_norm_gated_sigmoid f32", 1.2e-2, 1.2e-2, 1.0}(bf16_download(d_out), ref);

    const std::vector<float> x_bf16 = randn_bf16(rng, x_f32.size(), 0.8);
    const std::vector<float> w_bf16 = randn_bf16(rng, k_head_dim, 0.4);
    std::vector<double> ref_bf16(x_f32.size());
    for (int r = 0; r < k_rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < k_head_dim; ++d) {
            const double v = static_cast<double>(x_bf16[static_cast<std::size_t>(r) * k_head_dim + d]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / k_head_dim + static_cast<double>(k_eps));
        for (int d = 0; d < k_head_dim; ++d) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_head_dim + d;
            ref_bf16[idx] = static_cast<double>(x_bf16[idx]) * inv *
                            static_cast<double>(w_bf16[d]) *
                            sigmoid_f64(static_cast<double>(z_f32[idx]));
        }
    }
    DeviceArray<uint16_t> d_x_bf16(to_bf16(x_bf16));
    DeviceArray<uint16_t> d_w_bf16(to_bf16(w_bf16));
    gdn::rms_norm_gated_sigmoid(reinterpret_cast<const __nv_bfloat16*>(d_x_bf16.get()),
                                reinterpret_cast<const __nv_bfloat16*>(d_z.get()),
                                reinterpret_cast<const __nv_bfloat16*>(d_w_bf16.get()), k_rows,
                                k_head_dim, k_eps, reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"rms_norm_gated_sigmoid bf16", 1.2e-2, 1.2e-2, 1.0}(
        bf16_download(d_out), ref_bf16);
    return ok;
}


bool test_strided_and_fused_norm_gated(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    gdn::Shape s{};
    const int ch = s.qkv_dim();
    const int val_dim = s.value_dim();
    const int qkvz_stride = ch + val_dim;

    {
        constexpr int k_tok = 8;
        const std::vector<float> x_strided = randn_bf16(rng, static_cast<std::size_t>(k_tok) * qkvz_stride, 0.7);
        std::vector<float> x_contig(static_cast<std::size_t>(k_tok) * ch);
        for (int t = 0; t < k_tok; ++t) {
            std::copy_n(x_strided.data() + static_cast<std::size_t>(t) * qkvz_stride, ch,
                        x_contig.data() + static_cast<std::size_t>(t) * ch);
        }
        const std::vector<float> w = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.4);
        const std::vector<float> st = randn(rng, static_cast<std::size_t>(s.conv_k - 1) * ch, 0.5);

        DeviceArray<uint16_t> d_xs(to_bf16(x_strided));
        DeviceArray<uint16_t> d_xc(to_bf16(x_contig));
        DeviceArray<float> d_w(w);
        DeviceArray<float> d_st_a(st);
        DeviceArray<float> d_st_b(st);
        DeviceArray<uint16_t> d_out_a(static_cast<std::size_t>(k_tok) * ch);
        DeviceArray<uint16_t> d_out_b(static_cast<std::size_t>(k_tok) * ch);
        const std::size_t snap_elems = static_cast<std::size_t>(k_tok - 1) * (s.conv_k - 1) * ch;
        DeviceArray<float> d_snap_a(snap_elems);
        DeviceArray<float> d_snap_b(snap_elems);

        gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_xc.get()), d_w.get(), d_st_a.get(),
                         d_st_a.get(), reinterpret_cast<__nv_bfloat16*>(d_out_a.get()), k_tok, ch,
                         s.conv_k, ctx.stream.get(), d_snap_a.get(), -1, k_tok - 1);
        gdn::conv1d_silu_strided(reinterpret_cast<const __nv_bfloat16*>(d_xs.get()), qkvz_stride,
                                 d_w.get(), d_st_b.get(), d_st_b.get(),
                                 reinterpret_cast<__nv_bfloat16*>(d_out_b.get()), k_tok, ch,
                                 s.conv_k, ctx.stream.get(), d_snap_b.get(), -1, k_tok - 1);
        ctx.sync();
        const bool out_eq = (d_out_a.download() == d_out_b.download());
        const bool st_eq = (d_st_a.download() == d_st_b.download());
        const bool sn_eq = (d_snap_a.download() == d_snap_b.download());
        std::printf("%s conv1d_silu_strided M=8 snap7 bit-exact: out=%d state=%d snap=%d\n",
                    (out_eq && st_eq && sn_eq) ? "PASS" : "FAIL", out_eq, st_eq, sn_eq);
        ok &= out_eq && st_eq && sn_eq;
    }

    for (int tok : {1, 8, 32}) {
        const int rows = tok * s.v_heads;
        const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(rows) * s.head_dim, 0.8);
        const std::vector<float> z_full = randn_bf16(rng, static_cast<std::size_t>(tok) * qkvz_stride, 1.2);
        std::vector<float> z_contig(static_cast<std::size_t>(rows) * s.head_dim);
        for (int t = 0; t < tok; ++t) {
            std::copy_n(z_full.data() + static_cast<std::size_t>(t) * qkvz_stride + ch, val_dim,
                        z_contig.data() + static_cast<std::size_t>(t) * val_dim);
        }
        const std::vector<float> w = randn(rng, s.head_dim, 0.4, 1.0);

        DeviceArray<uint16_t> d_x(to_bf16(x));
        DeviceArray<uint16_t> d_zf(to_bf16(z_full));
        DeviceArray<uint16_t> d_zc(to_bf16(z_contig));
        DeviceArray<float> d_w(w);
        DeviceArray<uint16_t> d_out_a(x.size());
        DeviceArray<uint16_t> d_out_b(x.size());
        const std::size_t q8_blks = static_cast<std::size_t>(rows) * 4;
        DeviceArray<int32_t> d_qs_a(q8_blks * 8);
        DeviceArray<float> d_ds_a(q8_blks * 2);
        DeviceArray<int32_t> d_qs_b(q8_blks * 8);
        DeviceArray<float> d_ds_b(q8_blks * 2);

        const bool q_a = gdn::rms_norm_gated_sigmoid_q8(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_zc.get()), d_w.get(), rows, s.head_dim,
            s.rms_eps, reinterpret_cast<__nv_bfloat16*>(d_out_a.get()), d_qs_a.get(), d_ds_a.get(),
            ctx.stream.get());
        const bool q_b = gdn::rms_norm_gated_sigmoid_strided_q8(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_zf.get()) + ch, qkvz_stride, d_w.get(), tok,
            s.v_heads, s.head_dim, s.rms_eps, reinterpret_cast<__nv_bfloat16*>(d_out_b.get()),
            d_qs_b.get(), d_ds_b.get(), ctx.stream.get());
        ctx.sync();
        const bool exact = q_a && q_b && (d_out_a.download() == d_out_b.download()) &&
                           (d_qs_a.download() == d_qs_b.download()) &&
                           (d_ds_a.download() == d_ds_b.download());
        std::printf("%s rms_norm_gated_sigmoid_strided_q8 T=%d bit-exact=%d\n",
                    exact ? "PASS" : "FAIL", tok, exact);
        ok &= exact;
    }

    for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
        s.head_map = hm;
        for (int tok : {1, 8}) {
            const std::vector<float> qkv = randn_bf16(rng, static_cast<std::size_t>(tok) * ch, 0.5);
            const std::vector<float> ba = randn_bf16(rng, static_cast<std::size_t>(tok) * 2 * s.v_heads, 0.5);
            const std::vector<float> a_log = randn(rng, s.v_heads, 0.3, -1.0);
            const std::vector<float> dt = randn(rng, s.v_heads, 0.3, 0.0);
            const std::vector<float> z_full = randn_bf16(rng, static_cast<std::size_t>(tok) * qkvz_stride, 1.0);
            const std::vector<float> norm_w = randn(rng, s.head_dim, 0.4, 1.0);
            const std::vector<float> state0 = randn(rng, s.recurrent_state_elems(), 0.2);

            DeviceArray<uint16_t> d_qkv(to_bf16(qkv));
            DeviceArray<uint16_t> d_ba(to_bf16(ba));
            DeviceArray<float> d_a_log(a_log);
            DeviceArray<float> d_dt(dt);
            DeviceArray<uint16_t> d_zf(to_bf16(z_full));
            DeviceArray<float> d_nw(norm_w);

            DeviceArray<float> d_s_ref(state0);
            DeviceArray<float> d_s_fus(state0);
            const int snap_tok = tok > 1 ? tok - 1 : 0;
            const std::size_t snap_elems = std::max<std::size_t>(1, snap_tok) * s.recurrent_state_elems();
            DeviceArray<uint16_t> d_sn_ref(snap_elems);
            DeviceArray<uint16_t> d_sn_fus(snap_elems);
            DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(tok) * val_dim);
            DeviceArray<uint16_t> d_out_fus(static_cast<std::size_t>(tok) * val_dim);
            const std::size_t q8_blks = static_cast<std::size_t>(tok) * s.v_heads * 4;
            DeviceArray<int32_t> d_qs_ref(q8_blks * 8);
            DeviceArray<float> d_ds_ref(q8_blks * 2);
            DeviceArray<int32_t> d_qs_fus(q8_blks * 8);
            DeviceArray<float> d_ds_fus(q8_blks * 2);
            std::vector<int32_t> zeros(static_cast<std::size_t>(tok) * s.v_heads, 0);
            DeviceArray<int32_t> d_cnt(zeros);

            const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
            const auto* k_ptr = q_ptr + s.key_dim();
            const auto* v_ptr = q_ptr + 2 * s.key_dim();
            const auto* b_ptr = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
            const auto* a_ptr = b_ptr + s.v_heads;
            const auto* z_ptr = reinterpret_cast<const __nv_bfloat16*>(d_zf.get()) + ch;
            __half* sn_ref = snap_tok > 0 ? reinterpret_cast<__half*>(d_sn_ref.get()) : nullptr;
            __half* sn_fus = snap_tok > 0 ? reinterpret_cast<__half*>(d_sn_fus.get()) : nullptr;

            for (int iter = 0; iter < 2; ++iter) {
                gdn::recurrent_step_fused_snap16(
                    s, q_ptr, k_ptr, v_ptr, ch, ch, ch, a_ptr, b_ptr, d_a_log.get(), d_dt.get(),
                    true, d_s_ref.get(), d_s_ref.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), tok, ctx.stream.get(),
                    sn_ref, -1, snap_tok, 2 * s.v_heads);
                gdn::rms_norm_gated_sigmoid_strided_q8(
                    reinterpret_cast<const __nv_bfloat16*>(d_out_ref.get()), z_ptr, qkvz_stride,
                    d_nw.get(), tok, s.v_heads, s.head_dim, s.rms_eps,
                    reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), d_qs_ref.get(),
                    d_ds_ref.get(), ctx.stream.get());

                const bool fused_ok = gdn::recurrent_step_fused_norm_gated_q8(
                    s, q_ptr, k_ptr, v_ptr, ch, ch, ch, a_ptr, b_ptr, d_a_log.get(), d_dt.get(),
                    true, d_s_fus.get(), d_s_fus.get(), z_ptr, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                    d_ds_fus.get(), d_cnt.get(), tok, ctx.stream.get(), sn_fus, -1, snap_tok,
                    2 * s.v_heads);
                ctx.sync();
                const bool exact = fused_ok && (d_out_ref.download() == d_out_fus.download()) &&
                                   (d_qs_ref.download() == d_qs_fus.download()) &&
                                   (d_ds_ref.download() == d_ds_fus.download()) &&
                                   (d_s_ref.download() == d_s_fus.download()) &&
                                   (snap_tok == 0 || d_sn_ref.download() == d_sn_fus.download()) &&
                                   (d_cnt.download() == zeros);
                std::printf("%s recurrent_step_fused_norm_gated_q8 %s M=%d iter=%d bit-exact=%d\n",
                            exact ? "PASS" : "FAIL",
                            hm == gdn::HeadMap::tiled ? "tiled" : "grouped", tok, iter, exact);
                ok &= exact;
            }
            if (tok == 1) {
                const std::vector<float> conv_w = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.4);
                const std::vector<float> conv_s0 =
                    randn(rng, static_cast<std::size_t>(s.conv_k - 1) * ch, 0.3);
                DeviceArray<float> d_cw(conv_w);
                DeviceArray<float> d_cs_ref(conv_s0);
                DeviceArray<float> d_cs_fus(conv_s0);
                DeviceArray<uint16_t> d_qkv_conv(ch);
                DeviceArray<float> d_sr_ref(state0);
                DeviceArray<float> d_sr_fus(state0);
                const auto* q_conv = reinterpret_cast<const __nv_bfloat16*>(d_qkv_conv.get());
                const auto* k_conv = q_conv + s.key_dim();
                const auto* v_conv = q_conv + 2 * s.key_dim();
                for (int iter = 0; iter < 2; ++iter) {
                    gdn::conv1d_silu_strided(
                        q_ptr, ch, d_cw.get(), d_cs_ref.get(), d_cs_ref.get(),
                        reinterpret_cast<__nv_bfloat16*>(d_qkv_conv.get()), 1, ch, s.conv_k,
                        ctx.stream.get(), nullptr, -1, 0);
                    const bool ref_ok = gdn::recurrent_step_fused_norm_gated_q8(
                        s, q_conv, k_conv, v_conv, ch, ch, ch, a_ptr, b_ptr, d_a_log.get(),
                        d_dt.get(), true, d_sr_ref.get(), d_sr_ref.get(), z_ptr, qkvz_stride,
                        d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()),
                        d_qs_ref.get(), d_ds_ref.get(), d_cnt.get(), 1, ctx.stream.get(), nullptr,
                        -1, 0, 2 * s.v_heads);
                    const bool conv_ok = gdn::recurrent_step_conv_norm_gated_q8(
                        s, q_ptr, d_cw.get(), d_cs_fus.get(), a_ptr, b_ptr, d_a_log.get(),
                        d_dt.get(), true, d_sr_fus.get(), d_sr_fus.get(), z_ptr, d_nw.get(),
                        reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                        d_ds_fus.get(), d_cnt.get(), ctx.stream.get());
                    ctx.sync();
                    const bool exact =
                        ref_ok && conv_ok && (d_out_ref.download() == d_out_fus.download()) &&
                        (d_qs_ref.download() == d_qs_fus.download()) &&
                        (d_ds_ref.download() == d_ds_fus.download()) &&
                        (d_sr_ref.download() == d_sr_fus.download()) &&
                        (d_cs_ref.download() == d_cs_fus.download()) &&
                        (d_cnt.download() == zeros);
                    std::printf("%s recurrent_step_conv_norm_gated_q8 %s iter=%d bit-exact=%d\n",
                                exact ? "PASS" : "FAIL",
                                hm == gdn::HeadMap::tiled ? "tiled" : "grouped", iter, exact);
                    ok &= exact;
                }
                gdn::Shape s_l2 = s;
                s_l2.persist_state_l2 = true;
                DeviceArray<float> d_cs_l2(conv_s0);
                DeviceArray<float> d_sr_l2(state0);
                DeviceArray<uint16_t> d_out_l2(static_cast<std::size_t>(tok) * val_dim);
                DeviceArray<int32_t> d_qs_l2(q8_blks * 8);
                DeviceArray<float> d_ds_l2(q8_blks * 2);
                DeviceArray<float> d_cs_ev(conv_s0);
                DeviceArray<float> d_sr_ev(state0);
                const bool ev_ok = gdn::recurrent_step_conv_norm_gated_q8(
                    s, q_ptr, d_cw.get(), d_cs_ev.get(), a_ptr, b_ptr, d_a_log.get(), d_dt.get(),
                    true, d_sr_ev.get(), d_sr_ev.get(), z_ptr, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                    d_ds_fus.get(), d_cnt.get(), ctx.stream.get());
                const bool l2_ok = gdn::recurrent_step_conv_norm_gated_q8(
                    s_l2, q_ptr, d_cw.get(), d_cs_l2.get(), a_ptr, b_ptr, d_a_log.get(),
                    d_dt.get(), true, d_sr_l2.get(), d_sr_l2.get(), z_ptr, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_l2.get()), d_qs_l2.get(), d_ds_l2.get(),
                    d_cnt.get(), ctx.stream.get());
                ctx.sync();
                const bool l2_exact =
                    ev_ok && l2_ok && (d_out_fus.download() == d_out_l2.download()) &&
                    (d_qs_fus.download() == d_qs_l2.download()) &&
                    (d_ds_fus.download() == d_ds_l2.download()) &&
                    (d_sr_ev.download() == d_sr_l2.download()) &&
                    (d_cs_ev.download() == d_cs_l2.download()) &&
                    (d_cnt.download() == zeros);
                std::printf("%s recurrent_step_conv_norm_gated_q8 persist_state_l2 %s bit-exact=%d\n",
                            l2_exact ? "PASS" : "FAIL",
                            hm == gdn::HeadMap::tiled ? "tiled" : "grouped", l2_exact);
                ok &= l2_exact;
            }
        }
    }
    return ok;
}

bool test_commit_all_layers_dev_count(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_layers = 3;
    constexpr int k_bucket = 32;
    const std::vector<int> keeps = {1, 7, 16, 32};

    for (int hd : {128, 64}) {
        for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
            gdn::Shape s{};
            s.k_heads = 4;
            s.v_heads = 8;
            s.head_dim = hd;
            s.conv_k = 4;
            s.head_map = hm;
            const int qkv_dim = s.qkv_dim();
            const std::size_t conv_elems = s.conv_state_elems();
            const std::size_t rec_elems = s.recurrent_state_elems();

            std::vector<DeviceArray<uint16_t>> d_qkv_in;
            std::vector<DeviceArray<uint16_t>> d_qkv_conv;
            std::vector<DeviceArray<uint16_t>> d_conv_in;
            std::vector<DeviceArray<uint16_t>> d_ba;
            std::vector<DeviceArray<float>> d_cw;
            std::vector<DeviceArray<float>> d_alog;
            std::vector<DeviceArray<float>> d_dt;
            std::vector<DeviceArray<float>> d_cs_ref;
            std::vector<DeviceArray<float>> d_cs_dev;
            std::vector<DeviceArray<float>> d_rs_ref;
            std::vector<DeviceArray<float>> d_rs_dev;
            std::vector<gdn::CommitLayerDesc> h_descs(k_layers);

            for (int l = 0; l < k_layers; ++l) {
                d_qkv_in.emplace_back(to_bf16(randn_bf16(rng, std::size_t{k_bucket} * qkv_dim, 0.5)));
                d_qkv_conv.emplace_back(std::size_t{k_bucket} * qkv_dim);
                d_conv_in.emplace_back(std::size_t{k_bucket} * qkv_dim);
                d_ba.emplace_back(to_bf16(randn_bf16(rng, std::size_t{k_bucket} * 2 * s.v_heads, 0.4)));
                d_cw.emplace_back(randn(rng, static_cast<std::size_t>(qkv_dim) * s.conv_k, 0.3));
                d_alog.emplace_back(randn(rng, s.v_heads, 0.2));
                d_dt.emplace_back(randn(rng, s.v_heads, 0.2));
                const auto cs0 = randn(rng, conv_elems, 0.3);
                const auto rs0 = randn(rng, rec_elems, 0.1);
                d_cs_ref.emplace_back(cs0);
                d_cs_dev.emplace_back(cs0);
                d_rs_ref.emplace_back(rs0);
                d_rs_dev.emplace_back(rs0);

                gdn::CommitLayerDesc d{};
                d.qkv_conv = reinterpret_cast<const __nv_bfloat16*>(d_qkv_conv[l].get());
                d.conv_in = reinterpret_cast<const __nv_bfloat16*>(d_conv_in[l].get());
                d.b = reinterpret_cast<const __nv_bfloat16*>(d_ba[l].get());
                d.a = d.b + s.v_heads;
                d.a_log = d_alog[l].get();
                d.dt_bias = d_dt[l].get();
                d.conv_state = d_cs_dev[l].get();
                d.rec_state = d_rs_dev[l].get();
                d.qkv_stride = qkv_dim;
                d.ba_stride = 2 * s.v_heads;
                d.a_is_neg_exp = false;
                h_descs[l] = d;
            }
            DeviceArray<gdn::CommitLayerDesc> d_descs(h_descs);
            DeviceArray<int32_t> d_keep(std::vector<int32_t>{0});
            DeviceArray<uint16_t> d_out_tmp(std::size_t{k_bucket} * s.value_dim());
            DeviceArray<uint16_t> d_qkv_ref(std::size_t{k_bucket} * qkv_dim);

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeThreadLocal));
            gdn::commit_all_layers(s, d_descs.get(), k_layers, nullptr, 0, ctx.stream.get(),
                                   d_keep.get());
            CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

            for (int keep : keeps) {
                for (int l = 0; l < k_layers; ++l) {
                    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv_in[l].get());
                    gdn::conv1d_silu_deferred(
                        x_ptr, qkv_dim, d_cw[l].get(), d_cs_dev[l].get(),
                        reinterpret_cast<__nv_bfloat16*>(d_qkv_conv[l].get()),
                        reinterpret_cast<__nv_bfloat16*>(d_conv_in[l].get()), k_bucket, qkv_dim,
                        s.conv_k, nullptr, ctx.stream.get());

                    gdn::conv1d_silu(x_ptr, d_cw[l].get(), d_cs_ref[l].get(), d_cs_ref[l].get(),
                                     reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()), keep,
                                     qkv_dim, s.conv_k, ctx.stream.get());
                    const auto* q_r = reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get());
                    const auto* ba_r = reinterpret_cast<const __nv_bfloat16*>(d_ba[l].get());
                    gdn::recurrent_step_fused(
                        s, q_r, q_r + s.key_dim(), q_r + 2 * s.key_dim(), qkv_dim, qkv_dim, qkv_dim,
                        ba_r + s.v_heads, ba_r, d_alog[l].get(), d_dt[l].get(), false,
                        d_rs_ref[l].get(), d_rs_ref[l].get(),
                        reinterpret_cast<__nv_bfloat16*>(d_out_tmp.get()), keep, ctx.stream.get(),
                        nullptr, -1, 0, 2 * s.v_heads);
                }
                const int32_t keep32 = keep;
                CUDA_CHECK(cudaMemcpyAsync(d_keep.get(), &keep32, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
                ctx.sync();

                for (int l = 0; l < k_layers; ++l) {
                    const auto cs_r = d_cs_ref[l].download();
                    const auto cs_d = d_cs_dev[l].download();
                    const auto rs_r = d_rs_ref[l].download();
                    const auto rs_d = d_rs_dev[l].download();
                    if (cs_r != cs_d) ok = false;
                    float max_diff = 0.0f;
                    for (std::size_t i = 0; i < rs_r.size(); ++i) {
                        max_diff = std::max(max_diff, std::fabs(rs_r[i] - rs_d[i]));
                    }
                    if (max_diff > 1e-5f) ok = false;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            std::printf("%s commit_all_layers_dev_count hd=%d %s\n", ok ? "PASS" : "FAIL", hd,
                        hm == gdn::HeadMap::tiled ? "tiled" : "grouped");
        }
    }
    return ok;
}

bool test_deferred_commit_fold_slots(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_slots = 4;
    for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
        for (bool persist_l2 : {false, true}) {
            gdn::Shape s{};
            s.k_heads = 4;
            s.v_heads = 8;
            s.head_dim = 128;
            s.conv_k = 4;
            s.head_map = hm;
            s.persist_state_l2 = persist_l2;
            const int ch = s.qkv_dim();
            const int val_dim = s.value_dim();
            const int qkvz_stride = ch + val_dim;
            const std::size_t conv_stride = s.conv_state_elems();
            const std::size_t rec_stride = s.recurrent_state_elems();

            const std::vector<float> cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.3);
            const std::vector<float> a_log = randn(rng, s.v_heads, 0.2, -1.0);
            const std::vector<float> dt = randn(rng, s.v_heads, 0.2, 0.0);
            const std::vector<float> norm_w = randn(rng, s.head_dim, 0.3, 1.0);
            const std::vector<float> cs0 = randn(rng, static_cast<std::size_t>(k_slots) * conv_stride, 0.3);
            const std::vector<float> rs0 = randn(rng, static_cast<std::size_t>(k_slots) * rec_stride, 0.15);

            DeviceArray<float> d_cw(cw), d_alog(a_log), d_dt(dt), d_nw(norm_w);
            DeviceArray<float> d_cs_ref(cs0), d_cs_fus(cs0), d_rs_ref(rs0), d_rs_fus(rs0);

            struct RoundData {
                std::vector<int32_t> counts;
                std::vector<int32_t> accepted;
                int total_rows = 0;
            };
            const RoundData rounds[3] = {
                {{4, 3, 2, 1}, {3, 0, 2, 1}, 10},
                {{5, 4, 4, 3}, {1, 4, 1, 2}, 16},
                {{3, 2, 3, 2}, {2, 2, 0, 1}, 10},
            };

            DeviceArray<uint16_t> d_prev_qkv_conv(std::size_t{16} * ch);
            DeviceArray<uint16_t> d_prev_conv_in(std::size_t{16} * ch);
            DeviceArray<uint16_t> d_prev_ba(std::size_t{16} * 2 * s.v_heads);
            DeviceArray<int32_t> d_prev_offs(k_slots);
            DeviceArray<int32_t> d_prev_acc(k_slots);
            DeviceArray<kernels::SlotInput> d_prev_slots(k_slots);

            for (int r = 0; r < 3; ++r) {
                const int total_rows = rounds[r].total_rows;
                std::vector<int32_t> offs(k_slots);
                std::vector<kernels::SlotInput> slots(k_slots);
                int off = 0;
                for (int sl = 0; sl < k_slots; ++sl) {
                    offs[sl] = off;
                    slots[sl].slot_id = sl;
                    slots[sl].offset_rows = off;
                    slots[sl].draft_tokens = rounds[r].counts[sl] - 1;
                    off += rounds[r].counts[sl];
                }
                DeviceArray<kernels::SlotInput> d_slots(slots);
                DeviceArray<uint16_t> d_qkvz(
                    to_bf16(randn_bf16(rng, static_cast<std::size_t>(total_rows) * qkvz_stride, 0.5)));
                DeviceArray<uint16_t> d_ba(
                    to_bf16(randn_bf16(rng, static_cast<std::size_t>(total_rows) * 2 * s.v_heads, 0.4)));
                DeviceArray<uint16_t> d_qkv_ref(static_cast<std::size_t>(total_rows) * ch);
                DeviceArray<uint16_t> d_qkv_fus(static_cast<std::size_t>(total_rows) * ch);
                DeviceArray<uint16_t> d_cin_ref(static_cast<std::size_t>(total_rows) * ch);
                DeviceArray<uint16_t> d_cin_fus(static_cast<std::size_t>(total_rows) * ch);
                DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(total_rows) * val_dim);
                DeviceArray<uint16_t> d_out_fus(static_cast<std::size_t>(total_rows) * val_dim);
                const std::size_t q8_blks = static_cast<std::size_t>(total_rows) * s.v_heads * 4;
                DeviceArray<int32_t> d_qs_ref(q8_blks * 8), d_qs_fus(q8_blks * 8);
                DeviceArray<float> d_ds_ref(q8_blks * 2), d_ds_fus(q8_blks * 2);
                const std::vector<int32_t> zeros(static_cast<std::size_t>(total_rows) * s.v_heads, 0);
                DeviceArray<int32_t> d_cnt_ref(zeros), d_cnt_fus(zeros);

                const auto* qkvz_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
                const auto* z_p = qkvz_p + ch;
                const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

                if (r > 0) {
                    gdn::CommitLayerDesc desc{};
                    desc.qkv_conv = reinterpret_cast<const __nv_bfloat16*>(d_prev_qkv_conv.get());
                    desc.conv_in = reinterpret_cast<const __nv_bfloat16*>(d_prev_conv_in.get());
                    desc.b = reinterpret_cast<const __nv_bfloat16*>(d_prev_ba.get());
                    desc.a = desc.b + s.v_heads;
                    desc.a_log = d_alog.get();
                    desc.dt_bias = d_dt.get();
                    desc.conv_state = d_cs_ref.get();
                    desc.rec_state = d_rs_ref.get();
                    desc.qkv_stride = ch;
                    desc.ba_stride = 2 * s.v_heads;
                    desc.a_is_neg_exp = false;
                    desc.conv_slot_stride_elems = static_cast<int64_t>(conv_stride);
                    desc.rec_slot_stride_elems = static_cast<int64_t>(rec_stride);
                    DeviceArray<gdn::CommitLayerDesc> d_desc(std::vector<gdn::CommitLayerDesc>{desc});
                    gdn::commit_all_layers_slots(s, d_desc.get(), 1, d_prev_slots.get(),
                                                 d_prev_acc.get(), k_slots, ctx.stream.get());
                }

                gdn::conv1d_silu_deferred_slots(
                    qkvz_p, qkvz_stride, d_cw.get(), d_cs_ref.get(),
                    static_cast<int64_t>(conv_stride),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_cin_ref.get()), d_slots.get(), k_slots, ch,
                    s.conv_k, ctx.stream.get());
                const auto* qr_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get());
                const bool ref_ok = gdn::recurrent_step_deferred_norm_gated_slots(
                    s, qr_p, qr_p + s.key_dim(), qr_p + 2 * s.key_dim(), ch, ch, ch,
                    ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), false, d_rs_ref.get(),
                    static_cast<int64_t>(rec_stride), z_p, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), d_qs_ref.get(), d_ds_ref.get(),
                    d_cnt_ref.get(), d_slots.get(), k_slots, total_rows, ctx.stream.get(),
                    2 * s.v_heads);

                gdn::DeferredCommitInputs prev{};
                if (r > 0) {
                    prev.prev_qkv = reinterpret_cast<const __nv_bfloat16*>(d_prev_qkv_conv.get());
                    prev.prev_b = reinterpret_cast<const __nv_bfloat16*>(d_prev_ba.get());
                    prev.prev_a = prev.prev_b + s.v_heads;
                    prev.prev_slot_offsets = d_prev_offs.get();
                    prev.prev_slot_accepted = d_prev_acc.get();
                    prev.prev_qkv_stride = ch;
                    prev.prev_ba_stride = 2 * s.v_heads;
                }
                gdn::conv1d_silu_deferred_slots(
                    qkvz_p, qkvz_stride, d_cw.get(), d_cs_fus.get(),
                    static_cast<int64_t>(conv_stride),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv_fus.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_cin_fus.get()), d_slots.get(), k_slots, ch,
                    s.conv_k,
                    r > 0 ? reinterpret_cast<const __nv_bfloat16*>(d_prev_conv_in.get()) : nullptr,
                    r > 0 ? d_prev_offs.get() : nullptr, r > 0 ? d_prev_acc.get() : nullptr,
                    ctx.stream.get());
                const auto* qf_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_fus.get());
                const bool fus_ok = gdn::recurrent_step_deferred_norm_gated_slots(
                    s, qf_p, qf_p + s.key_dim(), qf_p + 2 * s.key_dim(), ch, ch, ch,
                    ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), false, d_rs_fus.get(),
                    static_cast<int64_t>(rec_stride), z_p, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(), d_ds_fus.get(),
                    d_cnt_fus.get(), d_slots.get(), k_slots, total_rows, ctx.stream.get(),
                    2 * s.v_heads, prev);
                ctx.sync();

                const bool exact =
                    ref_ok && fus_ok && (d_qkv_ref.download() == d_qkv_fus.download()) &&
                    (d_cin_ref.download() == d_cin_fus.download()) &&
                    (d_cs_ref.download() == d_cs_fus.download()) &&
                    (d_rs_ref.download() == d_rs_fus.download()) &&
                    (d_out_ref.download() == d_out_fus.download()) &&
                    (d_qs_ref.download() == d_qs_fus.download()) &&
                    (d_ds_ref.download() == d_ds_fus.download()) &&
                    (d_cnt_ref.download() == zeros) && (d_cnt_fus.download() == zeros);
                std::printf("%s deferred_commit_fold %s l2=%d round=%d rows=%d bit-exact=%d\n",
                            exact ? "PASS" : "FAIL",
                            hm == gdn::HeadMap::tiled ? "tiled" : "grouped", int(persist_l2), r,
                            total_rows, int(exact));
                ok &= exact;

                CUDA_CHECK(cudaMemcpyAsync(d_prev_qkv_conv.get(), d_qkv_fus.get(), d_qkv_fus.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(d_prev_conv_in.get(), d_cin_fus.get(), d_cin_fus.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(d_prev_ba.get(), d_ba.get(), d_ba.bytes(),
                                           cudaMemcpyDeviceToDevice, ctx.stream.get()));
                d_prev_offs.upload(offs);
                d_prev_acc.upload(rounds[r].accepted);
                d_prev_slots.upload(slots);
                ctx.sync();
            }
        }
    }
    return ok;
}

bool test_conv1d_recurrent_deferred_norm_gated_q8(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    auto make_branch_tree = [](int num_nodes) {
        kernels::TreeSpec ts = kernels::make_linear_tree_spec(num_nodes);
        if (num_nodes >= 4) {
            ts.parent[2] = 0;
            ts.depth[2] = 1;
            ts.load_slot[2] = 0;
            ts.save_slot[0] = 0;
            ts.gdn_anc[2][0] = -2;
            ts.gdn_anc[2][1] = -1;
            ts.gdn_anc[2][2] = 0;
            ts.parent[3] = 2;
            ts.depth[3] = 2;
            ts.gdn_anc[3][0] = -1;
            ts.gdn_anc[3][1] = 0;
            ts.gdn_anc[3][2] = 2;
        }
        if (num_nodes == 8) {
            ts.parent[4] = 1;
            ts.depth[4] = 2;
            ts.load_slot[4] = 1;
            ts.save_slot[1] = 1;
            ts.gdn_anc[4][0] = -1;
            ts.gdn_anc[4][1] = 0;
            ts.gdn_anc[4][2] = 1;
            ts.parent[5] = 4;
            ts.depth[5] = 3;
            ts.gdn_anc[5][0] = 0;
            ts.gdn_anc[5][1] = 1;
            ts.gdn_anc[5][2] = 4;
            ts.parent[6] = 2;
            ts.depth[6] = 2;
            ts.load_slot[6] = 2;
            ts.save_slot[2] = 2;
            ts.gdn_anc[6][0] = -1;
            ts.gdn_anc[6][1] = 0;
            ts.gdn_anc[6][2] = 2;
            ts.parent[7] = 6;
            ts.depth[7] = 3;
            ts.gdn_anc[7][0] = 0;
            ts.gdn_anc[7][1] = 2;
            ts.gdn_anc[7][2] = 6;
        }
        return ts;
    };

    for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
        for (bool persist_l2 : {false, true}) {
            gdn::Shape s{};
            s.k_heads = 4;
            s.v_heads = 8;
            s.head_dim = 128;
            s.conv_k = 4;
            s.head_map = hm;
            s.persist_state_l2 = persist_l2;
            const int ch = s.qkv_dim();
            const int val_dim = s.value_dim();
            const int qkvz_stride = ch + val_dim;

            const std::vector<float> cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.35);
            const std::vector<float> cs0 = randn(rng, s.conv_state_elems(), 0.3);
            const std::vector<float> rs0 = randn(rng, s.recurrent_state_elems(), 0.15);
            const std::vector<float> a_log = randn(rng, s.v_heads, 0.2, -1.0);
            const std::vector<float> dt = randn(rng, s.v_heads, 0.2, 0.0);
            const std::vector<float> nw = randn(rng, s.head_dim, 0.3, 1.0);
            DeviceArray<float> d_cw(cw), d_cs(cs0), d_rs(rs0), d_alog(a_log), d_dt(dt), d_nw(nw);

            for (int tok : {1, 4, 8, 16}) {
                const std::vector<float> qkvz_f =
                    randn_bf16(rng, static_cast<std::size_t>(tok) * qkvz_stride, 0.5);
                const std::vector<float> ba_f =
                    randn_bf16(rng, static_cast<std::size_t>(tok) * 2 * s.v_heads, 0.4);
                DeviceArray<uint16_t> d_qkvz(to_bf16(qkvz_f));
                DeviceArray<uint16_t> d_ba(to_bf16(ba_f));
                DeviceArray<uint16_t> d_qkv_ref(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_qkv_fus(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_cin_ref(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_cin_fus(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(tok) * val_dim);
                DeviceArray<uint16_t> d_out_fus(static_cast<std::size_t>(tok) * val_dim);
                DeviceArray<uint16_t> d_out_nostash(static_cast<std::size_t>(tok) * val_dim);
                const std::size_t q8_blks = static_cast<std::size_t>(tok) * s.v_heads * 4;
                DeviceArray<int32_t> d_qs_ref(q8_blks * 8), d_qs_fus(q8_blks * 8);
                DeviceArray<float> d_ds_ref(q8_blks * 2), d_ds_fus(q8_blks * 2);
                const std::vector<int32_t> zeros(s.v_heads, 0);
                DeviceArray<int32_t> d_cnt(zeros);

                const auto* qkvz_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
                const auto* z_p = qkvz_p + ch;
                const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

                gdn::conv1d_silu_deferred(
                    qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_cin_ref.get()), tok, ch, s.conv_k, nullptr,
                    ctx.stream.get());
                const auto* qr_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get());
                const bool ref_ok = gdn::recurrent_step_deferred_norm_gated_q8(
                    s, qr_p, qr_p + s.key_dim(), qr_p + 2 * s.key_dim(), ch, ch, ch,
                    ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), true, d_rs.get(), z_p,
                    qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()),
                    d_qs_ref.get(), d_ds_ref.get(), d_cnt.get(), tok, nullptr, ctx.stream.get(),
                    2 * s.v_heads);

                const bool fus_ok = gdn::conv1d_recurrent_deferred_norm_gated_q8(
                    s, qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv_fus.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_cin_fus.get()), ba_p + s.v_heads, ba_p,
                    d_alog.get(), d_dt.get(), true, d_rs.get(), z_p, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                    d_ds_fus.get(), d_cnt.get(), tok, nullptr, ctx.stream.get(), 2 * s.v_heads);

                const bool nostash_ok = !gdn::conv1d_recurrent_deferred_norm_gated_q8(
                    s, qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(), nullptr, nullptr,
                    ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), true, d_rs.get(), z_p,
                    qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_nostash.get()),
                    nullptr, nullptr, d_cnt.get(), tok, nullptr, ctx.stream.get(), 2 * s.v_heads);

                DeviceArray<uint16_t> d_out_gt(static_cast<std::size_t>(tok) * val_dim);
                DeviceArray<int32_t> d_qs_gt(q8_blks * 8);
                DeviceArray<float> d_ds_gt(q8_blks * 2);
                gdn::recurrent_step_fused_snap16(
                    s, qr_p, qr_p + s.key_dim(), qr_p + 2 * s.key_dim(), ch, ch, ch,
                    ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), true, d_rs.get(),
                    static_cast<float*>(nullptr), reinterpret_cast<__nv_bfloat16*>(d_out_gt.get()),
                    tok, ctx.stream.get(), nullptr, 0, 0, 2 * s.v_heads);
                const bool gt_ok = gdn::rms_norm_gated_sigmoid_strided_q8(
                    reinterpret_cast<const __nv_bfloat16*>(d_out_gt.get()), z_p, qkvz_stride,
                    d_nw.get(), tok, s.v_heads, s.head_dim, s.rms_eps,
                    reinterpret_cast<__nv_bfloat16*>(d_out_gt.get()), d_qs_gt.get(), d_ds_gt.get(),
                    ctx.stream.get());
                ctx.sync();

                const bool exact =
                    ref_ok && fus_ok && nostash_ok && gt_ok &&
                    (d_qkv_ref.download() == d_qkv_fus.download()) &&
                    (d_cin_ref.download() == d_cin_fus.download()) &&
                    (d_out_ref.download() == d_out_fus.download()) &&
                    (d_out_ref.download() == d_out_nostash.download()) &&
                    (d_out_gt.download() == d_out_fus.download()) &&
                    (d_qs_ref.download() == d_qs_fus.download()) &&
                    (d_qs_gt.download() == d_qs_fus.download()) &&
                    (d_ds_ref.download() == d_ds_fus.download()) &&
                    (d_ds_gt.download() == d_ds_fus.download()) &&
                    (d_cs.download() == cs0) && (d_rs.download() == rs0) &&
                    (d_cnt.download() == zeros);
                std::printf("%s conv1d_rec_deferred linear %s l2=%d M=%d bit-exact=%d\n",
                            exact ? "PASS" : "FAIL",
                            hm == gdn::HeadMap::tiled ? "tiled" : "grouped", int(persist_l2), tok,
                            int(exact));
                ok &= exact;
            }

            for (int tok : {4, 8}) {
                const kernels::TreeSpec h_tree = make_branch_tree(tok);
                DeviceArray<kernels::TreeSpec> d_tree(std::vector<kernels::TreeSpec>{h_tree});
                const std::vector<float> qkvz_f =
                    randn_bf16(rng, static_cast<std::size_t>(tok) * qkvz_stride, 0.5);
                const std::vector<float> ba_f =
                    randn_bf16(rng, static_cast<std::size_t>(tok) * 2 * s.v_heads, 0.4);
                DeviceArray<uint16_t> d_qkvz(to_bf16(qkvz_f));
                DeviceArray<uint16_t> d_ba(to_bf16(ba_f));
                DeviceArray<uint16_t> d_qkv_ref(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_qkv_fus(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_cin_ref(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_cin_fus(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(tok) * val_dim);
                DeviceArray<uint16_t> d_out_fus(static_cast<std::size_t>(tok) * val_dim);
                const std::size_t q8_blks = static_cast<std::size_t>(tok) * s.v_heads * 4;
                DeviceArray<int32_t> d_qs_ref(q8_blks * 8), d_qs_fus(q8_blks * 8);
                DeviceArray<float> d_ds_ref(q8_blks * 2), d_ds_fus(q8_blks * 2);
                const std::vector<int32_t> zeros(s.v_heads, 0);
                DeviceArray<int32_t> d_cnt(zeros);

                const auto* qkvz_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
                const auto* z_p = qkvz_p + ch;
                const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

                gdn::conv1d_silu_deferred(
                    qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_cin_ref.get()), tok, ch, s.conv_k,
                    d_tree.get(), ctx.stream.get());
                const auto* qr_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get());
                const bool ref_ok = gdn::recurrent_step_deferred_norm_gated_q8(
                    s, qr_p, qr_p + s.key_dim(), qr_p + 2 * s.key_dim(), ch, ch, ch,
                    ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), false, d_rs.get(), z_p,
                    qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()),
                    d_qs_ref.get(), d_ds_ref.get(), d_cnt.get(), tok, d_tree.get(),
                    ctx.stream.get(), 2 * s.v_heads);

                const bool fus_ok = gdn::conv1d_recurrent_deferred_norm_gated_q8(
                    s, qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv_fus.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_cin_fus.get()), ba_p + s.v_heads, ba_p,
                    d_alog.get(), d_dt.get(), false, d_rs.get(), z_p, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                    d_ds_fus.get(), d_cnt.get(), tok, d_tree.get(), ctx.stream.get(),
                    2 * s.v_heads);
                ctx.sync();

                const auto h_qkvz_u16 = d_qkvz.download();
                const auto h_ba_u16 = d_ba.download();
                const auto h_out_fus = d_out_fus.download();
                bool path_exact = true;
                for (int leaf : (tok == 8 ? std::vector<int>{3, 5, 7} : std::vector<int>{1, 3})) {
                    std::vector<int> path;
                    for (int cur = leaf; cur >= 0; cur = h_tree.parent[cur]) path.push_back(cur);
                    std::reverse(path.begin(), path.end());
                    const int plen = static_cast<int>(path.size());
                    std::vector<uint16_t> p_qkvz(static_cast<std::size_t>(plen) * qkvz_stride);
                    std::vector<uint16_t> p_ba(static_cast<std::size_t>(plen) * 2 * s.v_heads);
                    for (int pi = 0; pi < plen; ++pi) {
                        const int nid = path[static_cast<std::size_t>(pi)];
                        std::copy_n(h_qkvz_u16.data() + static_cast<std::size_t>(nid) * qkvz_stride,
                                    qkvz_stride,
                                    p_qkvz.data() + static_cast<std::size_t>(pi) * qkvz_stride);
                        std::copy_n(
                            h_ba_u16.data() + static_cast<std::size_t>(nid) * 2 * s.v_heads,
                            2 * s.v_heads,
                            p_ba.data() + static_cast<std::size_t>(pi) * 2 * s.v_heads);
                    }
                    DeviceArray<uint16_t> dp_qkvz(p_qkvz), dp_ba(p_ba);
                    DeviceArray<uint16_t> dp_qkv_conv(static_cast<std::size_t>(plen) * ch);
                    DeviceArray<uint16_t> dp_out(static_cast<std::size_t>(plen) * val_dim);
                    const auto* pq_in = reinterpret_cast<const __nv_bfloat16*>(dp_qkvz.get());
                    const auto* pz_in = pq_in + ch;
                    const auto* pba_in = reinterpret_cast<const __nv_bfloat16*>(dp_ba.get());
                    gdn::conv1d_silu_strided(
                        pq_in, qkvz_stride, d_cw.get(), d_cs.get(), nullptr,
                        reinterpret_cast<__nv_bfloat16*>(dp_qkv_conv.get()), plen, ch, s.conv_k,
                        ctx.stream.get(), nullptr, 0, 0);
                    const auto* pqc = reinterpret_cast<const __nv_bfloat16*>(dp_qkv_conv.get());
                    gdn::recurrent_step_fused_snap16(
                        s, pqc, pqc + s.key_dim(), pqc + 2 * s.key_dim(), ch, ch, ch,
                        pba_in + s.v_heads, pba_in, d_alog.get(), d_dt.get(), false, d_rs.get(),
                        static_cast<float*>(nullptr),
                        reinterpret_cast<__nv_bfloat16*>(dp_out.get()), plen, ctx.stream.get(),
                        nullptr, 0, 0, 2 * s.v_heads);
                    gdn::rms_norm_gated_sigmoid_strided(
                        reinterpret_cast<const __nv_bfloat16*>(dp_out.get()), pz_in, qkvz_stride,
                        d_nw.get(), plen, s.v_heads, s.head_dim, s.rms_eps,
                        reinterpret_cast<__nv_bfloat16*>(dp_out.get()), ctx.stream.get());
                    ctx.sync();
                    const auto hp_out = dp_out.download();
                    for (int pi = 0; pi < plen; ++pi) {
                        const int nid = path[static_cast<std::size_t>(pi)];
                        path_exact &= std::equal(
                            hp_out.begin() + static_cast<std::size_t>(pi) * val_dim,
                            hp_out.begin() + static_cast<std::size_t>(pi + 1) * val_dim,
                            h_out_fus.begin() + static_cast<std::size_t>(nid) * val_dim);
                    }
                }

                const bool exact =
                    ref_ok && fus_ok && path_exact &&
                    (d_qkv_ref.download() == d_qkv_fus.download()) &&
                    (d_cin_ref.download() == d_cin_fus.download()) &&
                    (d_out_ref.download() == h_out_fus) &&
                    (d_qs_ref.download() == d_qs_fus.download()) &&
                    (d_ds_ref.download() == d_ds_fus.download()) &&
                    (d_cs.download() == cs0) && (d_rs.download() == rs0) &&
                    (d_cnt.download() == zeros);
                std::printf("%s conv1d_rec_deferred tree %s l2=%d M=%d bit-exact=%d\n",
                            exact ? "PASS" : "FAIL",
                            hm == gdn::HeadMap::tiled ? "tiled" : "grouped", int(persist_l2), tok,
                            int(exact));
                ok &= exact;
            }
        }
    }

    {
        gdn::Shape s{};
        s.k_heads = 2;
        s.v_heads = 4;
        s.head_dim = 128;
        s.conv_k = 4;
        const int ch = s.qkv_dim();
        const int val_dim = s.value_dim();
        constexpr int k_tok = 4;
        DeviceArray<uint16_t> d_qkv(to_bf16(randn_bf16(rng, std::size_t{k_tok} * ch, 0.5)));
        DeviceArray<uint16_t> d_z(to_bf16(randn_bf16(rng, std::size_t{k_tok} * val_dim, 0.5)));
        DeviceArray<uint16_t> d_ba(
            to_bf16(randn_bf16(rng, std::size_t{k_tok} * 2 * s.v_heads, 0.4)));
        DeviceArray<float> d_cw(randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.3));
        DeviceArray<float> d_alog(randn(rng, s.v_heads, 0.2, -1.0));
        DeviceArray<float> d_dt(randn(rng, s.v_heads, 0.2));
        DeviceArray<float> d_nw(randn(rng, s.head_dim, 0.3, 1.0));
        DeviceArray<uint16_t> d_qkv_ref(std::size_t{k_tok} * ch);
        DeviceArray<uint16_t> d_out_ref(std::size_t{k_tok} * val_dim);
        DeviceArray<uint16_t> d_out_fus(std::size_t{k_tok} * val_dim);
        DeviceArray<int32_t> d_cnt(std::vector<int32_t>(s.v_heads, 0));
        const auto* qkv_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
        const auto* z_p = reinterpret_cast<const __nv_bfloat16*>(d_z.get());
        const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

        const bool noop_ret = gdn::conv1d_recurrent_deferred_norm_gated_q8(
            s, nullptr, ch, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            false, nullptr, nullptr, val_dim, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
            nullptr, ctx.stream.get());
        gdn::conv1d_silu_deferred(qkv_p, ch, d_cw.get(), nullptr,
                                  reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()), nullptr, k_tok,
                                  ch, s.conv_k, nullptr, ctx.stream.get());
        const auto* qr_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get());
        gdn::recurrent_step_deferred_norm_gated_q8(
            s, qr_p, qr_p + s.key_dim(), qr_p + 2 * s.key_dim(), ch, ch, ch, ba_p + s.v_heads, ba_p,
            d_alog.get(), d_dt.get(), false, nullptr, z_p, val_dim, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), nullptr, nullptr, d_cnt.get(), k_tok,
            nullptr, ctx.stream.get(), 2 * s.v_heads);
        gdn::conv1d_recurrent_deferred_norm_gated_q8(
            s, qkv_p, ch, d_cw.get(), nullptr, nullptr, nullptr, ba_p + s.v_heads, ba_p,
            d_alog.get(), d_dt.get(), false, nullptr, z_p, val_dim, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), nullptr, nullptr, d_cnt.get(), k_tok,
            nullptr, ctx.stream.get(), 2 * s.v_heads);
        ctx.sync();
        const bool edge_ok = !noop_ret && (d_out_ref.download() == d_out_fus.download());
        std::printf("%s conv1d_rec_deferred edge zero-init/noop=%d\n", edge_ok ? "PASS" : "FAIL",
                    int(edge_ok));
        ok &= edge_ok;
    }
    return ok;
}

bool test_conv1d_recurrent_deferred_norm_gated_slots(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    struct SlotCase {
        const char* name;
        std::vector<int> slot_ids;
        std::vector<int> counts;
    };
    const SlotCase cases[] = {
        {"B4_M5", {0, 1, 2, 3}, {5, 5, 5, 5}},
        {"B8_M4", {0, 1, 2, 3, 4, 5, 6, 7}, {4, 4, 4, 4, 4, 4, 4, 4}},
        {"mixed_gt8_inactive", {2, -1, 0, 1}, {10, 1, 3, 1}},
    };

    for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
        gdn::Shape s{};
        s.k_heads = 4;
        s.v_heads = 8;
        s.head_dim = 128;
        s.conv_k = 4;
        s.head_map = hm;
        const int ch = s.qkv_dim();
        const int val_dim = s.value_dim();
        const int qkvz_stride = ch + val_dim;
        const std::size_t conv_stride = s.conv_state_elems();
        const std::size_t rec_stride = s.recurrent_state_elems();
        constexpr int k_pool_slots = 8;

        const std::vector<float> cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.3);
        const std::vector<float> a_log = randn(rng, s.v_heads, 0.2, -1.0);
        const std::vector<float> dt = randn(rng, s.v_heads, 0.2, 0.0);
        const std::vector<float> nw = randn(rng, s.head_dim, 0.3, 1.0);
        const std::vector<float> cs0 =
            randn(rng, static_cast<std::size_t>(k_pool_slots) * conv_stride, 0.3);
        const std::vector<float> rs0 =
            randn(rng, static_cast<std::size_t>(k_pool_slots) * rec_stride, 0.15);
        DeviceArray<float> d_cw(cw), d_alog(a_log), d_dt(dt), d_nw(nw), d_cs(cs0), d_rs(rs0);

        for (const SlotCase& sc : cases) {
            const int bs = static_cast<int>(sc.slot_ids.size());
            std::vector<kernels::SlotInput> slots(static_cast<std::size_t>(bs));
            int total_rows = 0;
            for (int i = 0; i < bs; ++i) {
                slots[static_cast<std::size_t>(i)].slot_id = sc.slot_ids[static_cast<std::size_t>(i)];
                slots[static_cast<std::size_t>(i)].offset_rows = total_rows;
                slots[static_cast<std::size_t>(i)].draft_tokens =
                    sc.counts[static_cast<std::size_t>(i)] - 1;
                total_rows += sc.counts[static_cast<std::size_t>(i)];
            }
            DeviceArray<kernels::SlotInput> d_slots(slots);
            DeviceArray<uint16_t> d_qkvz(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(total_rows) * qkvz_stride, 0.5)));
            DeviceArray<uint16_t> d_ba(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(total_rows) * 2 * s.v_heads, 0.4)));
            const std::vector<uint16_t> init_qkv(static_cast<std::size_t>(total_rows) * ch, 0);
            const std::vector<uint16_t> init_out(static_cast<std::size_t>(total_rows) * val_dim, 0);
            DeviceArray<uint16_t> d_qkv_ref(init_qkv), d_qkv_fus(init_qkv);
            DeviceArray<uint16_t> d_cin_ref(init_qkv), d_cin_fus(init_qkv);
            DeviceArray<uint16_t> d_out_ref(init_out), d_out_fus(init_out), d_out_nostash(init_out);
            const std::size_t q8_blks = static_cast<std::size_t>(total_rows) * s.v_heads * 4;
            DeviceArray<int32_t> d_qs_ref(std::vector<int32_t>(q8_blks * 8, 0));
            DeviceArray<int32_t> d_qs_fus(std::vector<int32_t>(q8_blks * 8, 0));
            DeviceArray<float> d_ds_ref(std::vector<float>(q8_blks * 2, 0.0f));
            DeviceArray<float> d_ds_fus(std::vector<float>(q8_blks * 2, 0.0f));

            const auto* qkvz_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
            const auto* z_p = qkvz_p + ch;
            const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

            gdn::conv1d_silu_deferred_slots(
                qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(), static_cast<int64_t>(conv_stride),
                reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()),
                reinterpret_cast<__nv_bfloat16*>(d_cin_ref.get()), d_slots.get(), bs, ch, s.conv_k,
                ctx.stream.get());
            const auto* qr_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get());
            const bool ref_ok = gdn::recurrent_step_deferred_norm_gated_slots(
                s, qr_p, qr_p + s.key_dim(), qr_p + 2 * s.key_dim(), ch, ch, ch, ba_p + s.v_heads,
                ba_p, d_alog.get(), d_dt.get(), true, d_rs.get(), static_cast<int64_t>(rec_stride),
                z_p, qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()),
                d_qs_ref.get(), d_ds_ref.get(), nullptr, d_slots.get(), bs, total_rows,
                ctx.stream.get(), 2 * s.v_heads);

            const bool fus_ok = gdn::conv1d_recurrent_deferred_norm_gated_slots(
                s, qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(), static_cast<int64_t>(conv_stride),
                reinterpret_cast<__nv_bfloat16*>(d_qkv_fus.get()),
                reinterpret_cast<__nv_bfloat16*>(d_cin_fus.get()), ba_p + s.v_heads, ba_p,
                d_alog.get(), d_dt.get(), true, d_rs.get(), static_cast<int64_t>(rec_stride), z_p,
                qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()),
                d_qs_fus.get(), d_ds_fus.get(), nullptr, d_slots.get(), bs, total_rows,
                ctx.stream.get(), 2 * s.v_heads);

            const bool nostash_ok = !gdn::conv1d_recurrent_deferred_norm_gated_slots(
                s, qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(), static_cast<int64_t>(conv_stride),
                nullptr, nullptr, ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), true,
                d_rs.get(), static_cast<int64_t>(rec_stride), z_p, qkvz_stride, d_nw.get(),
                reinterpret_cast<__nv_bfloat16*>(d_out_nostash.get()), nullptr, nullptr, nullptr,
                d_slots.get(), bs, total_rows, ctx.stream.get(), 2 * s.v_heads);
            ctx.sync();

            const auto h_out_fus = d_out_fus.download();
            const auto h_qs_fus = d_qs_fus.download();
            const auto h_ds_fus = d_ds_fus.download();
            bool slot_gt_exact = true;
            for (int bi = 0; bi < bs; ++bi) {
                const int sid = sc.slot_ids[static_cast<std::size_t>(bi)];
                if (sid < 0) continue;
                const int n_tok = sc.counts[static_cast<std::size_t>(bi)];
                const int r0 = slots[static_cast<std::size_t>(bi)].offset_rows;
                DeviceArray<uint16_t> d_sqkv(static_cast<std::size_t>(n_tok) * ch);
                DeviceArray<uint16_t> d_sout(static_cast<std::size_t>(n_tok) * val_dim);
                const std::size_t s_q8 = static_cast<std::size_t>(n_tok) * s.v_heads * 4;
                DeviceArray<int32_t> d_sqs(s_q8 * 8);
                DeviceArray<float> d_sds(s_q8 * 2);
                const auto* sq_in = qkvz_p + static_cast<std::size_t>(r0) * qkvz_stride;
                const auto* sz_in = sq_in + ch;
                const auto* sba_in = ba_p + static_cast<std::size_t>(r0) * 2 * s.v_heads;
                gdn::conv1d_silu_strided(
                    sq_in, qkvz_stride, d_cw.get(),
                    d_cs.get() + static_cast<std::size_t>(sid) * conv_stride, nullptr,
                    reinterpret_cast<__nv_bfloat16*>(d_sqkv.get()), n_tok, ch, s.conv_k,
                    ctx.stream.get(), nullptr, 0, 0);
                const auto* sqc = reinterpret_cast<const __nv_bfloat16*>(d_sqkv.get());
                gdn::recurrent_step_fused_snap16(
                    s, sqc, sqc + s.key_dim(), sqc + 2 * s.key_dim(), ch, ch, ch,
                    sba_in + s.v_heads, sba_in, d_alog.get(), d_dt.get(), true,
                    d_rs.get() + static_cast<std::size_t>(sid) * rec_stride,
                    static_cast<float*>(nullptr), reinterpret_cast<__nv_bfloat16*>(d_sout.get()),
                    n_tok, ctx.stream.get(), nullptr, 0, 0, 2 * s.v_heads);
                const bool sq8_ok = gdn::rms_norm_gated_sigmoid_strided_q8(
                    reinterpret_cast<const __nv_bfloat16*>(d_sout.get()), sz_in, qkvz_stride,
                    d_nw.get(), n_tok, s.v_heads, s.head_dim, s.rms_eps,
                    reinterpret_cast<__nv_bfloat16*>(d_sout.get()), d_sqs.get(), d_sds.get(),
                    ctx.stream.get());
                ctx.sync();
                const auto hs_out = d_sout.download();
                const auto hs_qs = d_sqs.download();
                const auto hs_ds = d_sds.download();
                slot_gt_exact &= sq8_ok;
                slot_gt_exact &= std::equal(
                    hs_out.begin(), hs_out.end(),
                    h_out_fus.begin() + static_cast<std::size_t>(r0) * val_dim);
                slot_gt_exact &= std::equal(
                    hs_qs.begin(), hs_qs.end(),
                    h_qs_fus.begin() + static_cast<std::size_t>(r0) * s.v_heads * 32);
                slot_gt_exact &= std::equal(
                    hs_ds.begin(), hs_ds.end(),
                    h_ds_fus.begin() + static_cast<std::size_t>(r0) * s.v_heads * 8);
            }

            const bool exact =
                ref_ok && fus_ok && nostash_ok && slot_gt_exact &&
                (d_qkv_ref.download() == d_qkv_fus.download()) &&
                (d_cin_ref.download() == d_cin_fus.download()) &&
                (d_out_ref.download() == h_out_fus) &&
                (d_out_ref.download() == d_out_nostash.download()) &&
                (d_qs_ref.download() == h_qs_fus) &&
                (d_ds_ref.download() == h_ds_fus) &&
                (d_cs.download() == cs0) && (d_rs.download() == rs0);
            std::printf("%s conv1d_rec_deferred_slots %s %s bit-exact=%d\n",
                        exact ? "PASS" : "FAIL", sc.name,
                        hm == gdn::HeadMap::tiled ? "tiled" : "grouped", int(exact));
            ok &= exact;
        }

        {
            constexpr int k_bs = 4;
            std::vector<kernels::SlotInput> slots(k_bs);
            const int ids[k_bs] = {3, -1, 0, 2};
            for (int i = 0; i < k_bs; ++i) {
                slots[static_cast<std::size_t>(i)].slot_id = ids[i];
                slots[static_cast<std::size_t>(i)].offset_rows = i;
                slots[static_cast<std::size_t>(i)].draft_tokens = 0;
            }
            DeviceArray<kernels::SlotInput> d_slots(slots);
            DeviceArray<uint16_t> d_qkvz(
                to_bf16(randn_bf16(rng, std::size_t{k_bs} * qkvz_stride, 0.5)));
            DeviceArray<uint16_t> d_ba(
                to_bf16(randn_bf16(rng, std::size_t{k_bs} * 2 * s.v_heads, 0.4)));
            DeviceArray<float> d_rs_ref(rs0), d_rs_fus(rs0);
            const std::vector<uint16_t> init_out(std::size_t{k_bs} * val_dim, 0);
            DeviceArray<uint16_t> d_out_ref(init_out), d_out_fus(init_out);
            const std::size_t q8_blks = std::size_t{k_bs} * s.v_heads * 4;
            DeviceArray<int32_t> d_qs_ref(std::vector<int32_t>(q8_blks * 8, 0));
            DeviceArray<int32_t> d_qs_fus(std::vector<int32_t>(q8_blks * 8, 0));
            DeviceArray<float> d_ds_ref(std::vector<float>(q8_blks * 2, 0.0f));
            DeviceArray<float> d_ds_fus(std::vector<float>(q8_blks * 2, 0.0f));
            const auto* qkvz_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
            const auto* z_p = qkvz_p + ch;
            const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

            gdn::recurrent_step_slots(
                s, qkvz_p, qkvz_p + s.key_dim(), qkvz_p + 2 * s.key_dim(), qkvz_stride, qkvz_stride,
                qkvz_stride, ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), true, d_rs_ref.get(),
                static_cast<int64_t>(rec_stride),
                reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), d_slots.get(), k_bs,
                ctx.stream.get(), 2 * s.v_heads);
            const bool ref_q8 = gdn::rms_norm_gated_sigmoid_strided_q8(
                reinterpret_cast<const __nv_bfloat16*>(d_out_ref.get()), z_p, qkvz_stride,
                d_nw.get(), k_bs, s.v_heads, s.head_dim, s.rms_eps,
                reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), d_qs_ref.get(), d_ds_ref.get(),
                ctx.stream.get());
            const bool fus_q8 = gdn::recurrent_step_fused_norm_gated_slots(
                s, qkvz_p, qkvz_p + s.key_dim(), qkvz_p + 2 * s.key_dim(), qkvz_stride, qkvz_stride,
                qkvz_stride, ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), true, d_rs_fus.get(),
                static_cast<int64_t>(rec_stride), z_p, qkvz_stride, d_nw.get(),
                reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(), d_ds_fus.get(),
                nullptr, d_slots.get(), k_bs, ctx.stream.get(), 2 * s.v_heads);
            ctx.sync();
            const auto out_r = d_out_ref.download();
            const auto out_f = d_out_fus.download();
            const auto qs_r = d_qs_ref.download();
            const auto qs_f = d_qs_fus.download();
            const auto ds_r = d_ds_ref.download();
            const auto ds_f = d_ds_fus.download();
            bool active_exact = ref_q8 && fus_q8 && (d_rs_ref.download() == d_rs_fus.download());
            for (int bi = 0; bi < k_bs; ++bi) {
                if (ids[bi] < 0) continue;
                const std::size_t o0 = static_cast<std::size_t>(bi) * val_dim;
                const std::size_t q0 = static_cast<std::size_t>(bi) * s.v_heads * 4 * 8;
                const std::size_t d0 = static_cast<std::size_t>(bi) * s.v_heads * 4 * 2;
                active_exact &= std::equal(out_r.begin() + o0, out_r.begin() + o0 + val_dim,
                                           out_f.begin() + o0);
                active_exact &= std::equal(qs_r.begin() + q0,
                                           qs_r.begin() + q0 + static_cast<std::size_t>(s.v_heads) * 32,
                                           qs_f.begin() + q0);
                active_exact &= std::equal(ds_r.begin() + d0,
                                           ds_r.begin() + d0 + static_cast<std::size_t>(s.v_heads) * 8,
                                           ds_f.begin() + d0);
            }
            std::printf("%s recurrent_step_fused_norm_gated_slots v128 %s bit-exact=%d\n",
                        active_exact ? "PASS" : "FAIL",
                        hm == gdn::HeadMap::tiled ? "tiled" : "grouped", int(active_exact));
            ok &= active_exact;
        }
    }
    return ok;
}

bool test_l2_persist_raii(const GpuContext& ctx) {
    bool ok = true;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const std::size_t req_bytes = std::min<std::size_t>(4u << 20, ctx.facts.persisting_l2_max_bytes);
    {
        cuda::L2PersistPartition p1(req_bytes, dev);
        if (req_bytes > 0) {
            ok &= p1.active();
            ok &= (cuda::L2PersistPartition::refcount(dev) == 1);
            std::size_t lim = 0;
            CUDA_CHECK(cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize));
            ok &= (lim >= p1.bytes() && lim <= ctx.facts.persisting_l2_max_bytes);
            {
                cuda::L2PersistPartition p2(req_bytes, dev);
                ok &= p2.active();
                ok &= (cuda::L2PersistPartition::refcount(dev) == 2);
                cuda::L2PersistPartition p3 = std::move(p2);
                ok &= (!p2.active() && p3.active());
                ok &= (cuda::L2PersistPartition::refcount(dev) == 2);
            }
            ok &= (cuda::L2PersistPartition::refcount(dev) == 1);

            DeviceArray<uint8_t> d_buf(1u << 20);
            cuda::L2WindowSpec spec{};
            spec.base_ptr = d_buf.get();
            spec.num_bytes =
                std::min<std::size_t>(d_buf.bytes(), ctx.facts.access_policy_max_window_bytes);
            spec.hit_ratio = 1.0f;
            if (spec.num_bytes > 0) {
                const bool applied = cuda::apply_l2_access_window(ctx.stream.get(), spec);
                cudaStreamAttrValue cur{};
                CUDA_CHECK(cudaStreamGetAttribute(
                    ctx.stream.get(), cudaStreamAttributeAccessPolicyWindow, &cur));
                const std::size_t applied_bytes = cur.accessPolicyWindow.num_bytes;
                if (!applied || applied_bytes == 0) {
                    std::printf("  l2_persist_raii: applied=%d applied_bytes=%zu\n",
                                int(applied), applied_bytes);
                }
                ok &= applied && (applied_bytes > 0);
                {
                    cuda::L2PersistSuspendGuard guard(ctx.stream.get());
                    cudaStreamAttrValue susp{};
                    CUDA_CHECK(cudaStreamGetAttribute(
                        ctx.stream.get(), cudaStreamAttributeAccessPolicyWindow, &susp));
                    ok &= (susp.accessPolicyWindow.num_bytes == 0);
                }
                cudaStreamAttrValue rest{};
                CUDA_CHECK(cudaStreamGetAttribute(
                    ctx.stream.get(), cudaStreamAttributeAccessPolicyWindow, &rest));
                ok &= (rest.accessPolicyWindow.num_bytes == applied_bytes);

                try {
                    cuda::L2PersistSuspendGuard guard(ctx.stream.get());
                    throw 1;
                } catch (int) {
                }
                CUDA_CHECK(cudaStreamGetAttribute(
                    ctx.stream.get(), cudaStreamAttributeAccessPolicyWindow, &rest));
                ok &= (rest.accessPolicyWindow.num_bytes == applied_bytes);

                cudaGraph_t g = nullptr;
                CUDA_CHECK(
                    cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeThreadLocal));
                {
                    cuda::L2PersistSuspendGuard guard(ctx.stream.get());
                }
                CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &g));
                CUDA_CHECK(cudaGraphDestroy(g));
                cuda::clear_l2_access_window(ctx.stream.get());
                CUDA_CHECK(cudaStreamGetAttribute(
                    ctx.stream.get(), cudaStreamAttributeAccessPolicyWindow, &rest));
                ok &= (rest.accessPolicyWindow.num_bytes == 0);
            }
        } else {
            ok &= !p1.active();
        }
    }
    ok &= (cuda::L2PersistPartition::refcount(dev) == 0);
    if (req_bytes > 0) {
        std::size_t lim_after = 1;
        CUDA_CHECK(cudaDeviceGetLimit(&lim_after, cudaLimitPersistingL2CacheSize));
        if (lim_after != 0) {
            std::printf("  l2_persist_raii: lim_after=%zu\n", lim_after);
        }
        ok &= (lim_after == 0);
    }
    std::printf("%s l2_persist_raii\n", ok ? "PASS" : "FAIL");
    return ok;
}

void run_bench(GpuContext& ctx) {
    gdn::Shape s{};
    constexpr int k_layers = 30;
    constexpr int k_iters = 20;
    const std::size_t st_elems = s.recurrent_state_elems();

    auto time_ms = [&](auto fn) {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        for (int i = 0; i < 4; ++i) fn();
        ctx.sync();
        CUDA_CHECK(cudaEventRecord(t0, ctx.stream.get()));
        for (int i = 0; i < k_iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(t1, ctx.stream.get()));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        return static_cast<double>(ms) / k_iters;
    };

    DeviceArray<uint16_t> d_qkv(std::size_t{2048} * s.qkv_dim());
    DeviceArray<uint16_t> d_ba(std::size_t{8} * 2 * s.v_heads);
    DeviceArray<float> d_a_log(s.v_heads);
    DeviceArray<float> d_dt(s.v_heads);
    DeviceArray<float> d_g(std::size_t{2048} * s.v_heads);
    DeviceArray<float> d_beta(std::size_t{2048} * s.v_heads);
    DeviceArray<uint16_t> d_out(std::size_t{2048} * s.value_dim());
    DeviceArray<float> d_s_f32(std::size_t{k_layers} * st_elems);
    DeviceArray<uint16_t> d_s_f16(std::size_t{k_layers} * st_elems);
    DeviceArray<uint16_t> d_snaps(std::size_t{k_layers} * 7 * st_elems);

    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();
    const auto* ba_ptr = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(d_out.get());
    auto* snaps_ptr = reinterpret_cast<__half*>(d_snaps.get());

    const double m1_f32 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* sl = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 1, ctx.stream.get(),
                                             nullptr, -1, 0, 2 * s.v_heads);
        }
    });
    const double m1_f16 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            auto* sl = reinterpret_cast<__half*>(d_s_f16.get()) +
                       static_cast<std::size_t>(l) * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 1, ctx.stream.get(),
                                             nullptr, -1, 0, 2 * s.v_heads);
        }
    });
    const double m8_f32 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* sl = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
            __half* sn = snaps_ptr + static_cast<std::size_t>(l) * 7 * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 8, ctx.stream.get(),
                                             sn, -1, 7, 2 * s.v_heads);
        }
    });
    const double m8_f16 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            auto* sl = reinterpret_cast<__half*>(d_s_f16.get()) +
                       static_cast<std::size_t>(l) * st_elems;
            __half* sn = snaps_ptr + static_cast<std::size_t>(l) * 7 * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 8, ctx.stream.get(),
                                             sn, -1, 7, 2 * s.v_heads);
        }
    });
    std::printf("BENCH recurrent 30L: M=1 f32=%.3f ms (%.1f GB/s) f16=%.3f ms (%.1f GB/s) | "
                "M=8+snap7 f32=%.3f ms f16=%.3f ms\n",
                m1_f32, 125.829 / m1_f32, m1_f16, 62.915 / m1_f16, m8_f32, m8_f16);

    DeviceArray<float> d_conv_w(std::size_t{k_layers} * s.qkv_dim() * s.conv_k);
    DeviceArray<float> d_conv_s(std::size_t{k_layers} * s.conv_state_elems());
    DeviceArray<uint16_t> d_qkv_out(std::size_t{8} * s.qkv_dim());
    DeviceArray<uint16_t> d_z(std::size_t{8} * s.value_dim());
    DeviceArray<float> d_nw(s.head_dim);
    DeviceArray<int32_t> d_qs(std::size_t{8} * s.v_heads * 4 * 8);
    DeviceArray<float> d_ds(std::size_t{8} * s.v_heads * 4 * 2);
    DeviceArray<int32_t> d_cnt(std::vector<int32_t>(std::size_t{8} * s.v_heads, 0));
    const auto* z_ptr = reinterpret_cast<const __nv_bfloat16*>(d_z.get());
    auto* qkv_out_ptr = reinterpret_cast<__nv_bfloat16*>(d_qkv_out.get());

    const double conv_m1 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* cs = d_conv_s.get() + static_cast<std::size_t>(l) * s.conv_state_elems();
            const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * s.qkv_dim() * s.conv_k;
            gdn::conv1d_silu(q_ptr, cw, cs, cs, qkv_out_ptr, 1, s.qkv_dim(), s.conv_k,
                             ctx.stream.get());
        }
    });
    const double norm_m1 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            gdn::rms_norm_gated_sigmoid_q8(out_ptr, z_ptr, d_nw.get(), s.v_heads, s.head_dim,
                                           s.rms_eps, out_ptr, d_qs.get(), d_ds.get(),
                                           ctx.stream.get());
        }
    });
    const double sep_m1 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* sl = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 1, ctx.stream.get(),
                                             nullptr, -1, 0, 2 * s.v_heads);
            gdn::rms_norm_gated_sigmoid_q8(out_ptr, z_ptr, d_nw.get(), s.v_heads, s.head_dim,
                                           s.rms_eps, out_ptr, d_qs.get(), d_ds.get(),
                                           ctx.stream.get());
        }
    });
    const double fus_m1 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* sl = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
            gdn::recurrent_step_fused_norm_gated_q8(
                s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), ba_ptr + s.v_heads,
                ba_ptr, d_a_log.get(), d_dt.get(), true, sl, sl, z_ptr, s.value_dim(), d_nw.get(),
                out_ptr, d_qs.get(), d_ds.get(), d_cnt.get(), 1, ctx.stream.get(), nullptr, -1, 0,
                2 * s.v_heads);
        }
    });
    const double sep_m8 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* sl = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
            __half* sn = snaps_ptr + static_cast<std::size_t>(l) * 7 * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 8, ctx.stream.get(),
                                             sn, -1, 7, 2 * s.v_heads);
            gdn::rms_norm_gated_sigmoid_strided_q8(out_ptr, z_ptr, s.value_dim(), d_nw.get(), 8,
                                                   s.v_heads, s.head_dim, s.rms_eps, out_ptr,
                                                   d_qs.get(), d_ds.get(), ctx.stream.get());
        }
    });
    const double fus_m8 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* sl = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
            __half* sn = snaps_ptr + static_cast<std::size_t>(l) * 7 * st_elems;
            gdn::recurrent_step_fused_norm_gated_q8(
                s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), ba_ptr + s.v_heads,
                ba_ptr, d_a_log.get(), d_dt.get(), true, sl, sl, z_ptr, s.value_dim(), d_nw.get(),
                out_ptr, d_qs.get(), d_ds.get(), d_cnt.get(), 8, ctx.stream.get(), sn, -1, 7,
                2 * s.v_heads);
        }
    });
    std::printf("BENCH gdn_aux 30L: conv1d_m1=%.1f us | norm_q8_m1=%.1f us | "
                "rec+norm M=1 sep=%.1f us fus=%.1f us (%.1f us) | "
                "M=8 sep=%.1f us fus=%.1f us (%.1f us)\n",
                conv_m1 * 1e3, norm_m1 * 1e3, sep_m1 * 1e3, fus_m1 * 1e3, (fus_m1 - sep_m1) * 1e3,
                sep_m8 * 1e3, fus_m8 * 1e3, (fus_m8 - sep_m8) * 1e3);

    auto time_graph_us = [&](auto fn) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeThreadLocal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i < 10; ++i) CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
        ctx.sync();
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        constexpr int k_rep = 50;
        CUDA_CHECK(cudaEventRecord(t0, ctx.stream.get()));
        for (int i = 0; i < k_rep; ++i) CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
        CUDA_CHECK(cudaEventRecord(t1, ctx.stream.get()));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        return static_cast<double>(ms) * 1e3 / k_rep;
    };

    const int qkv_dim = s.qkv_dim();
    const int val_dim = s.value_dim();
    const int key_dim = s.key_dim();
    DeviceArray<uint16_t> d_cin_stash(std::size_t{32} * qkv_dim);
    DeviceArray<uint16_t> d_qkv_b(std::size_t{32} * qkv_dim);
    DeviceArray<uint16_t> d_qkv_conv_b(std::size_t{32} * qkv_dim);
    DeviceArray<uint16_t> d_ba_b(std::size_t{32} * 2 * s.v_heads);
    DeviceArray<uint16_t> d_z_b(std::size_t{32} * val_dim);
    DeviceArray<uint16_t> d_out_b(std::size_t{32} * val_dim);
    DeviceArray<int32_t> d_qs_b(std::size_t{32} * s.v_heads * 4 * 8);
    DeviceArray<float> d_ds_b(std::size_t{32} * s.v_heads * 4 * 2);
    DeviceArray<int32_t> d_cnt_b(std::vector<int32_t>(std::size_t{8} * s.v_heads, 0));

    kernels::TreeSpec h_tree = kernels::make_linear_tree_spec(8);
    h_tree.parent[4] = 1;
    h_tree.depth[4] = 2;
    h_tree.load_slot[4] = 0;
    h_tree.save_slot[1] = 0;
    h_tree.gdn_anc[4][0] = -1;
    h_tree.gdn_anc[4][1] = 0;
    h_tree.gdn_anc[4][2] = 1;
    h_tree.parent[5] = 4;
    h_tree.depth[5] = 3;
    h_tree.gdn_anc[5][0] = 0;
    h_tree.gdn_anc[5][1] = 1;
    h_tree.gdn_anc[5][2] = 4;
    h_tree.parent[6] = 2;
    h_tree.depth[6] = 3;
    h_tree.load_slot[6] = 1;
    h_tree.save_slot[2] = 1;
    h_tree.gdn_anc[6][0] = 0;
    h_tree.gdn_anc[6][1] = 1;
    h_tree.gdn_anc[6][2] = 2;
    h_tree.parent[7] = 6;
    h_tree.depth[7] = 4;
    h_tree.gdn_anc[7][0] = 1;
    h_tree.gdn_anc[7][1] = 2;
    h_tree.gdn_anc[7][2] = 6;
    DeviceArray<kernels::TreeSpec> d_tree(std::vector<kernels::TreeSpec>{h_tree});

    const auto* qkv_raw_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_b.get());
    auto* qkv_conv_p = reinterpret_cast<__nv_bfloat16*>(d_qkv_conv_b.get());
    auto* cin_p = reinterpret_cast<__nv_bfloat16*>(d_cin_stash.get());
    const auto* ba_b_p = reinterpret_cast<const __nv_bfloat16*>(d_ba_b.get());
    const auto* z_b_p = reinterpret_cast<const __nv_bfloat16*>(d_z_b.get());
    auto* out_b_p = reinterpret_cast<__nv_bfloat16*>(d_out_b.get());

    for (bool persist_l2 : {false, true}) {
        gdn::Shape sl = s;
        sl.persist_state_l2 = persist_l2;
        const double solo_m1_rec = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::recurrent_step_deferred_norm_gated_q8(
                    sl, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                    qkv_dim, qkv_dim, ba_b_p + sl.v_heads, ba_b_p, d_a_log.get(), d_dt.get(), true,
                    rs, z_b_p, val_dim, d_nw.get(), out_b_p, d_qs_b.get(), d_ds_b.get(),
                    d_cnt_b.get(), 1, nullptr, ctx.stream.get(), 2 * sl.v_heads);
            }
        });
        const double solo_m1_2k = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* cs = d_conv_s.get() + static_cast<std::size_t>(l) * sl.conv_state_elems();
                const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * sl.conv_k;
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::conv1d_silu_deferred(qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, 1, qkv_dim,
                                          sl.conv_k, nullptr, ctx.stream.get());
                gdn::recurrent_step_deferred_norm_gated_q8(
                    sl, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                    qkv_dim, qkv_dim, ba_b_p + sl.v_heads, ba_b_p, d_a_log.get(), d_dt.get(), true,
                    rs, z_b_p, val_dim, d_nw.get(), out_b_p, d_qs_b.get(), d_ds_b.get(),
                    d_cnt_b.get(), 1, nullptr, ctx.stream.get(), 2 * sl.v_heads);
            }
        });
        const double solo_m8_lin_rec = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::recurrent_step_deferred_norm_gated_q8(
                    sl, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                    qkv_dim, qkv_dim, ba_b_p + sl.v_heads, ba_b_p, d_a_log.get(), d_dt.get(), true,
                    rs, z_b_p, val_dim, d_nw.get(), out_b_p, d_qs_b.get(), d_ds_b.get(),
                    d_cnt_b.get(), 8, nullptr, ctx.stream.get(), 2 * sl.v_heads);
            }
        });
        const double solo_m8_lin_2k = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* cs = d_conv_s.get() + static_cast<std::size_t>(l) * sl.conv_state_elems();
                const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * sl.conv_k;
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::conv1d_silu_deferred(qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, 8, qkv_dim,
                                          sl.conv_k, nullptr, ctx.stream.get());
                gdn::recurrent_step_deferred_norm_gated_q8(
                    sl, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                    qkv_dim, qkv_dim, ba_b_p + sl.v_heads, ba_b_p, d_a_log.get(), d_dt.get(), true,
                    rs, z_b_p, val_dim, d_nw.get(), out_b_p, d_qs_b.get(), d_ds_b.get(),
                    d_cnt_b.get(), 8, nullptr, ctx.stream.get(), 2 * sl.v_heads);
            }
        });
        const double solo_m8_tree_rec = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::recurrent_step_deferred_norm_gated_q8(
                    sl, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                    qkv_dim, qkv_dim, ba_b_p + sl.v_heads, ba_b_p, d_a_log.get(), d_dt.get(), true,
                    rs, z_b_p, val_dim, d_nw.get(), out_b_p, d_qs_b.get(), d_ds_b.get(),
                    d_cnt_b.get(), 8, d_tree.get(), ctx.stream.get(), 2 * sl.v_heads);
            }
        });
        const double solo_m8_tree_2k = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* cs = d_conv_s.get() + static_cast<std::size_t>(l) * sl.conv_state_elems();
                const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * sl.conv_k;
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::conv1d_silu_deferred(qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, 8, qkv_dim,
                                          sl.conv_k, d_tree.get(), ctx.stream.get());
                gdn::recurrent_step_deferred_norm_gated_q8(
                    sl, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                    qkv_dim, qkv_dim, ba_b_p + sl.v_heads, ba_b_p, d_a_log.get(), d_dt.get(), true,
                    rs, z_b_p, val_dim, d_nw.get(), out_b_p, d_qs_b.get(), d_ds_b.get(),
                    d_cnt_b.get(), 8, d_tree.get(), ctx.stream.get(), 2 * sl.v_heads);
            }
        });
        const double solo_m1_fus = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* cs = d_conv_s.get() + static_cast<std::size_t>(l) * sl.conv_state_elems();
                const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * sl.conv_k;
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::conv1d_recurrent_deferred_norm_gated_q8(
                    sl, qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, ba_b_p + sl.v_heads, ba_b_p,
                    d_a_log.get(), d_dt.get(), true, rs, z_b_p, val_dim, d_nw.get(), out_b_p,
                    d_qs_b.get(), d_ds_b.get(), d_cnt_b.get(), 1, nullptr, ctx.stream.get(),
                    2 * sl.v_heads);
            }
        });
        const double solo_m8_lin_fus = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* cs = d_conv_s.get() + static_cast<std::size_t>(l) * sl.conv_state_elems();
                const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * sl.conv_k;
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::conv1d_recurrent_deferred_norm_gated_q8(
                    sl, qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, ba_b_p + sl.v_heads, ba_b_p,
                    d_a_log.get(), d_dt.get(), true, rs, z_b_p, val_dim, d_nw.get(), out_b_p,
                    d_qs_b.get(), d_ds_b.get(), d_cnt_b.get(), 8, nullptr, ctx.stream.get(),
                    2 * sl.v_heads);
            }
        });
        const double solo_m8_tree_fus = time_graph_us([&] {
            for (int l = 0; l < k_layers; ++l) {
                const float* cs = d_conv_s.get() + static_cast<std::size_t>(l) * sl.conv_state_elems();
                const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * sl.conv_k;
                const float* rs = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
                gdn::conv1d_recurrent_deferred_norm_gated_q8(
                    sl, qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, ba_b_p + sl.v_heads, ba_b_p,
                    d_a_log.get(), d_dt.get(), true, rs, z_b_p, val_dim, d_nw.get(), out_b_p,
                    d_qs_b.get(), d_ds_b.get(), d_cnt_b.get(), 8, d_tree.get(), ctx.stream.get(),
                    2 * sl.v_heads);
            }
        });
        std::printf("BENCH graph30L solo (l2=%d): M=1 rec=%.1f us 2k=%.1f us fus=%.1f us | "
                    "M=8 lin rec=%.1f us 2k=%.1f us fus=%.1f us | "
                    "M=8 tree rec=%.1f us 2k=%.1f us fus=%.1f us\n",
                    int(persist_l2), solo_m1_rec, solo_m1_2k, solo_m1_fus, solo_m8_lin_rec,
                    solo_m8_lin_2k, solo_m8_lin_fus, solo_m8_tree_rec, solo_m8_tree_2k,
                    solo_m8_tree_fus);
    }

    {
        constexpr int k_max_b = 8;
        DeviceArray<float> d_rec_slots(std::size_t{k_layers} * k_max_b * st_elems);
        DeviceArray<float> d_conv_slots(std::size_t{k_layers} * k_max_b * s.conv_state_elems());
        const std::pair<int, int> cases[] = {{4, 5}, {8, 4}};
        for (auto [bs, ms] : cases) {
            const int total_rows = bs * ms;
            std::vector<kernels::SlotInput> h_slots(static_cast<std::size_t>(bs));
            for (int bi = 0; bi < bs; ++bi) {
                h_slots[static_cast<std::size_t>(bi)].slot_id = bi;
                h_slots[static_cast<std::size_t>(bi)].offset_rows = bi * ms;
                h_slots[static_cast<std::size_t>(bi)].draft_tokens = ms - 1;
            }
            DeviceArray<kernels::SlotInput> d_slots(h_slots);
            const double slot_rec = time_graph_us([&] {
                for (int l = 0; l < k_layers; ++l) {
                    const float* rs =
                        d_rec_slots.get() + static_cast<std::size_t>(l) * k_max_b * st_elems;
                    gdn::recurrent_step_deferred_norm_gated_slots(
                        s, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                        qkv_dim, qkv_dim, ba_b_p + s.v_heads, ba_b_p, d_a_log.get(), d_dt.get(),
                        true, rs, static_cast<int64_t>(st_elems), z_b_p, val_dim, d_nw.get(),
                        out_b_p, d_qs_b.get(), d_ds_b.get(), d_cnt_b.get(), d_slots.get(), bs,
                        total_rows, ctx.stream.get(), 2 * s.v_heads);
                }
            });
            const double slot_2k = time_graph_us([&] {
                for (int l = 0; l < k_layers; ++l) {
                    const float* cs = d_conv_slots.get() +
                                      static_cast<std::size_t>(l) * k_max_b * s.conv_state_elems();
                    const float* cw =
                        d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * s.conv_k;
                    const float* rs =
                        d_rec_slots.get() + static_cast<std::size_t>(l) * k_max_b * st_elems;
                    gdn::conv1d_silu_deferred_slots(
                        qkv_raw_p, qkv_dim, cw, cs, static_cast<int64_t>(s.conv_state_elems()),
                        qkv_conv_p, cin_p, d_slots.get(), bs, qkv_dim, s.conv_k, ctx.stream.get());
                    gdn::recurrent_step_deferred_norm_gated_slots(
                        s, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                        qkv_dim, qkv_dim, ba_b_p + s.v_heads, ba_b_p, d_a_log.get(), d_dt.get(),
                        true, rs, static_cast<int64_t>(st_elems), z_b_p, val_dim, d_nw.get(),
                        out_b_p, d_qs_b.get(), d_ds_b.get(), d_cnt_b.get(), d_slots.get(), bs,
                        total_rows, ctx.stream.get(), 2 * s.v_heads);
                }
            });
            const double slot_m1 = time_graph_us([&] {
                for (int l = 0; l < k_layers; ++l) {
                    float* rs =
                        d_rec_slots.get() + static_cast<std::size_t>(l) * k_max_b * st_elems;
                    gdn::recurrent_step_fused_norm_gated_slots(
                        s, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim,
                        qkv_dim, qkv_dim, ba_b_p + s.v_heads, ba_b_p, d_a_log.get(), d_dt.get(),
                        true, rs, static_cast<int64_t>(st_elems), z_b_p, val_dim, d_nw.get(),
                        out_b_p, d_qs_b.get(), d_ds_b.get(), d_cnt_b.get(), d_slots.get(), bs,
                        ctx.stream.get(), 2 * s.v_heads);
                }
            });
            const double slot_fus = time_graph_us([&] {
                for (int l = 0; l < k_layers; ++l) {
                    const float* cs = d_conv_slots.get() +
                                      static_cast<std::size_t>(l) * k_max_b * s.conv_state_elems();
                    const float* cw =
                        d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * s.conv_k;
                    const float* rs =
                        d_rec_slots.get() + static_cast<std::size_t>(l) * k_max_b * st_elems;
                    gdn::conv1d_recurrent_deferred_norm_gated_slots(
                        s, qkv_raw_p, qkv_dim, cw, cs, static_cast<int64_t>(s.conv_state_elems()),
                        qkv_conv_p, cin_p, ba_b_p + s.v_heads, ba_b_p, d_a_log.get(), d_dt.get(),
                        true, rs, static_cast<int64_t>(st_elems), z_b_p, val_dim, d_nw.get(),
                        out_b_p, d_qs_b.get(), d_ds_b.get(), d_cnt_b.get(), d_slots.get(), bs,
                        total_rows, ctx.stream.get(), 2 * s.v_heads);
                }
            });
            std::printf("BENCH graph30L slots B=%d M=%d (R=%d): rec=%.1f us 2k=%.1f us "
                        "fus=%.1f us | M=1 fused_slots=%.1f us\n",
                        bs, ms, total_rows, slot_rec, slot_2k, slot_fus, slot_m1);
        }
    }

    const std::size_t max_ws = gdn::prefill_workspace_bytes(s, 2048);
    DeviceArray<uint8_t> d_ws(max_ws);
    for (int tok : {512, 1024, 2048}) {
        const double pf1_ms = time_ms([&] {
            for (int l = 0; l < k_layers; ++l) {
                auto* sl = reinterpret_cast<__half*>(d_s_f16.get()) +
                           static_cast<std::size_t>(l) * st_elems;
                gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
                             d_g.get(), d_beta.get(), sl, sl, out_ptr, tok, ctx.stream.get());
            }
        });
        const double pf2_ms = time_ms([&] {
            for (int l = 0; l < k_layers; ++l) {
                auto* sl = reinterpret_cast<__half*>(d_s_f16.get()) +
                           static_cast<std::size_t>(l) * st_elems;
                gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
                             d_g.get(), d_beta.get(), sl, sl, out_ptr, tok, ctx.stream.get(),
                             d_ws.get(), max_ws);
            }
        });
        std::printf("BENCH prefill 30L T=%d: 1-stage=%.3f ms (%.3f/L) | 2-stage=%.3f ms (%.3f/L) speedup=%.2fx\n",
                    tok, pf1_ms, pf1_ms / k_layers, pf2_ms, pf2_ms / k_layers, pf1_ms / pf2_ms);
    }
}

void run_gdn_roofline_matrix(const GpuContext& ctx) {
    auto bench_avg_us = [&](int warmup, int reps, auto&& fn, bool use_graph) {
        cudaEvent_t t0 = nullptr, t1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        float ms = 0.0f;
        if (use_graph) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < reps; ++i) fn(i);
            CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            for (int w = 0; w < std::max(1, warmup / std::max(1, reps)); ++w) {
                CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
            }
            ctx.sync();
            CUDA_CHECK(cudaEventRecord(t0, ctx.stream.get()));
            CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
            CUDA_CHECK(cudaEventRecord(t1, ctx.stream.get()));
            CUDA_CHECK(cudaEventSynchronize(t1));
            CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            for (int i = 0; i < warmup; ++i) fn(i);
            ctx.sync();
            CUDA_CHECK(cudaEventRecord(t0, ctx.stream.get()));
            for (int i = 0; i < reps; ++i) fn(i);
            CUDA_CHECK(cudaEventRecord(t1, ctx.stream.get()));
            CUDA_CHECK(cudaEventSynchronize(t1));
            CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        }
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        return static_cast<double>(ms) * 1e3 / static_cast<double>(reps);
    };

    constexpr std::size_t k_copy_bytes = 256ull << 20;
    DeviceArray<uint8_t> ca(k_copy_bytes), cb(k_copy_bytes);
    ca.poison(0x3c, ctx.stream.get());
    cb.poison(0x3c, ctx.stream.get());
    const double d2d_us = bench_avg_us(
        20, 30,
        [&](int) {
            CUDA_CHECK(cudaMemcpyAsync(cb.get(), ca.get(), k_copy_bytes, cudaMemcpyDeviceToDevice,
                                       ctx.stream.get()));
        },
        false);
    const double d2d_gbps = (2.0 * static_cast<double>(k_copy_bytes)) / (d2d_us * 1e3);
    std::printf("HBM D2D peak (256MiB R+W): %.2f us -> %.1f GB/s (sms=%d sm=%d.%d l2=%.1f MiB)\n\n",
                d2d_us, d2d_gbps, ctx.facts.sms, ctx.facts.cc_major, ctx.facts.cc_minor,
                static_cast<double>(ctx.facts.l2_bytes) / (1024.0 * 1024.0));
    std::printf("%-42s | %8s | %7s | %8s | %7s\n", "GDN Cold-L2 Graph (30L Qwen4 35B-A3B)",
                "30L us", "1L us", "GB/s", "%D2D");

    constexpr int k_layers = 30;
    gdn::Shape s{};
    s.k_heads = 16;
    s.v_heads = 32;
    s.head_dim = 128;
    s.conv_k = 4;
    s.head_map = gdn::HeadMap::tiled;
    s.persist_state_l2 = false;

    const std::size_t st_elems = s.recurrent_state_elems();
    const std::size_t cs_elems = s.conv_state_elems();
    const int qkv_dim = s.qkv_dim();
    const int val_dim = s.value_dim();
    const int key_dim = s.key_dim();
    const std::size_t layer_state_bytes = st_elems * sizeof(float);
    const std::size_t solo_30l_bytes = static_cast<std::size_t>(k_layers) * layer_state_bytes;

    const std::size_t cold_target = std::max<std::size_t>(160ull << 20, 3 * ctx.facts.l2_bytes);
    const int solo_sets = static_cast<int>(
        std::max<std::size_t>(2, (cold_target + solo_30l_bytes - 1) / solo_30l_bytes));

    DeviceArray<float> d_rec_solo(static_cast<std::size_t>(solo_sets) * k_layers * st_elems);
    DeviceArray<float> d_conv_solo(static_cast<std::size_t>(solo_sets) * k_layers * cs_elems);
    DeviceArray<float> d_conv_w(std::size_t{k_layers} * qkv_dim * s.conv_k);
    DeviceArray<float> d_a_log(s.v_heads), d_dt(s.v_heads), d_nw(s.head_dim);
    DeviceArray<uint16_t> d_qkv_raw(std::size_t{32} * qkv_dim);
    DeviceArray<uint16_t> d_qkv_conv(std::size_t{32} * qkv_dim);
    DeviceArray<uint16_t> d_cin_stash(std::size_t{32} * qkv_dim);
    DeviceArray<uint16_t> d_ba(std::size_t{32} * 2 * s.v_heads);
    DeviceArray<uint16_t> d_z(std::size_t{32} * val_dim);
    DeviceArray<uint16_t> d_out(std::size_t{32} * val_dim);
    DeviceArray<int32_t> d_qs(std::size_t{32} * s.v_heads * 4 * 8);
    DeviceArray<float> d_ds(std::size_t{32} * s.v_heads * 4 * 2);
    DeviceArray<int32_t> d_cnt(std::vector<int32_t>(std::size_t{8} * s.v_heads, 0));

    d_rec_solo.zero(ctx.stream.get());
    d_conv_solo.zero(ctx.stream.get());
    d_conv_w.zero(ctx.stream.get());
    d_a_log.zero(ctx.stream.get());
    d_dt.zero(ctx.stream.get());
    d_nw.zero(ctx.stream.get());
    d_qkv_raw.poison(0x3c, ctx.stream.get());
    d_qkv_conv.poison(0x3c, ctx.stream.get());
    d_ba.poison(0x3c, ctx.stream.get());
    d_z.poison(0x3c, ctx.stream.get());

    kernels::TreeSpec h_tree = kernels::make_linear_tree_spec(8);
    h_tree.parent[4] = 1;
    h_tree.depth[4] = 2;
    h_tree.load_slot[4] = 0;
    h_tree.save_slot[1] = 0;
    h_tree.gdn_anc[4][0] = -1;
    h_tree.gdn_anc[4][1] = 0;
    h_tree.gdn_anc[4][2] = 1;
    h_tree.parent[5] = 4;
    h_tree.depth[5] = 3;
    h_tree.gdn_anc[5][0] = 0;
    h_tree.gdn_anc[5][1] = 1;
    h_tree.gdn_anc[5][2] = 4;
    h_tree.parent[6] = 2;
    h_tree.depth[6] = 3;
    h_tree.load_slot[6] = 1;
    h_tree.save_slot[2] = 1;
    h_tree.gdn_anc[6][0] = 0;
    h_tree.gdn_anc[6][1] = 1;
    h_tree.gdn_anc[6][2] = 2;
    h_tree.parent[7] = 6;
    h_tree.depth[7] = 4;
    h_tree.gdn_anc[7][0] = 1;
    h_tree.gdn_anc[7][1] = 2;
    h_tree.gdn_anc[7][2] = 6;
    DeviceArray<kernels::TreeSpec> d_tree(std::vector<kernels::TreeSpec>{h_tree});

    const auto* qkv_raw_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_raw.get());
    auto* qkv_conv_p = reinterpret_cast<__nv_bfloat16*>(d_qkv_conv.get());
    auto* cin_p = reinterpret_cast<__nv_bfloat16*>(d_cin_stash.get());
    const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
    const auto* z_p = reinterpret_cast<const __nv_bfloat16*>(d_z.get());
    auto* out_p = reinterpret_cast<__nv_bfloat16*>(d_out.get());

    auto report = [&](const char* label, std::size_t state_bytes_30l, int n_sets, auto&& fn) {
        const double us =
            bench_avg_us(n_sets * 2, n_sets * 8, [&](int it) { fn(it % n_sets); }, true);
        const double gbps = static_cast<double>(state_bytes_30l) / (us * 1e3);
        std::printf("%-42s | %8.1f | %7.2f | %8.1f | %6.1f%%\n", label, us, us / k_layers, gbps,
                    100.0 * gbps / d2d_gbps);
    };

    report("Solo M=1 conv1d+rec+norm (fused)", solo_30l_bytes, solo_sets, [&](int set_i) {
        for (int l = 0; l < k_layers; ++l) {
            const std::size_t idx_l = static_cast<std::size_t>(set_i) * k_layers + l;
            const float* cs = d_conv_solo.get() + idx_l * cs_elems;
            const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * s.conv_k;
            const float* rs = d_rec_solo.get() + idx_l * st_elems;
            gdn::conv1d_recurrent_deferred_norm_gated_q8(
                s, qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, ba_p + s.v_heads, ba_p,
                d_a_log.get(), d_dt.get(), true, rs, z_p, val_dim, d_nw.get(), out_p, d_qs.get(),
                d_ds.get(), d_cnt.get(), 1, nullptr, ctx.stream.get(), 2 * s.v_heads);
        }
    });
    report("Solo M=8 lin conv1d+rec+norm (fused)", solo_30l_bytes, solo_sets, [&](int set_i) {
        for (int l = 0; l < k_layers; ++l) {
            const std::size_t idx_l = static_cast<std::size_t>(set_i) * k_layers + l;
            const float* cs = d_conv_solo.get() + idx_l * cs_elems;
            const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * s.conv_k;
            const float* rs = d_rec_solo.get() + idx_l * st_elems;
            gdn::conv1d_recurrent_deferred_norm_gated_q8(
                s, qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, ba_p + s.v_heads, ba_p,
                d_a_log.get(), d_dt.get(), true, rs, z_p, val_dim, d_nw.get(), out_p, d_qs.get(),
                d_ds.get(), d_cnt.get(), 8, nullptr, ctx.stream.get(), 2 * s.v_heads);
        }
    });
    report("Solo M=8 tree conv1d+rec+norm (fused)", solo_30l_bytes, solo_sets, [&](int set_i) {
        for (int l = 0; l < k_layers; ++l) {
            const std::size_t idx_l = static_cast<std::size_t>(set_i) * k_layers + l;
            const float* cs = d_conv_solo.get() + idx_l * cs_elems;
            const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * s.conv_k;
            const float* rs = d_rec_solo.get() + idx_l * st_elems;
            gdn::conv1d_recurrent_deferred_norm_gated_q8(
                s, qkv_raw_p, qkv_dim, cw, cs, qkv_conv_p, cin_p, ba_p + s.v_heads, ba_p,
                d_a_log.get(), d_dt.get(), true, rs, z_p, val_dim, d_nw.get(), out_p, d_qs.get(),
                d_ds.get(), d_cnt.get(), 8, d_tree.get(), ctx.stream.get(), 2 * s.v_heads);
        }
    });

    constexpr int k_b = 4;
    constexpr int k_m = 5;
    constexpr int k_r = k_b * k_m;
    const std::size_t b4_30l_bytes = static_cast<std::size_t>(k_b) * solo_30l_bytes;
    const int b4_sets = static_cast<int>(
        std::max<std::size_t>(2, (cold_target + b4_30l_bytes - 1) / b4_30l_bytes));
    DeviceArray<float> d_rec_b4(static_cast<std::size_t>(b4_sets) * k_layers * k_b * st_elems);
    DeviceArray<float> d_conv_b4(static_cast<std::size_t>(b4_sets) * k_layers * k_b * cs_elems);
    d_rec_b4.zero(ctx.stream.get());
    d_conv_b4.zero(ctx.stream.get());

    std::vector<kernels::SlotInput> h_slots(k_b);
    for (int bi = 0; bi < k_b; ++bi) {
        h_slots[static_cast<std::size_t>(bi)].slot_id = bi;
        h_slots[static_cast<std::size_t>(bi)].offset_rows = bi * k_m;
        h_slots[static_cast<std::size_t>(bi)].draft_tokens = k_m - 1;
    }
    DeviceArray<kernels::SlotInput> d_slots(h_slots);

    report("Slots B=4 M=5 (R=20) conv+rec (hc!=null)", b4_30l_bytes, b4_sets, [&](int set_i) {
        for (int l = 0; l < k_layers; ++l) {
            const std::size_t idx_l = static_cast<std::size_t>(set_i) * k_layers + l;
            const float* cs = d_conv_b4.get() + idx_l * k_b * cs_elems;
            const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * s.conv_k;
            const float* rs = d_rec_b4.get() + idx_l * k_b * st_elems;
            gdn::conv1d_recurrent_deferred_norm_gated_slots(
                s, qkv_raw_p, qkv_dim, cw, cs, static_cast<int64_t>(cs_elems), qkv_conv_p, cin_p,
                ba_p + s.v_heads, ba_p, d_a_log.get(), d_dt.get(), true, rs,
                static_cast<int64_t>(st_elems), z_p, val_dim, d_nw.get(), out_p, d_qs.get(),
                d_ds.get(), d_cnt.get(), d_slots.get(), k_b, k_r, ctx.stream.get(), 2 * s.v_heads);
        }
    });
    report("Slots B=4 M=5 (R=20) conv+rec (hc==null)", b4_30l_bytes, b4_sets, [&](int set_i) {
        for (int l = 0; l < k_layers; ++l) {
            const std::size_t idx_l = static_cast<std::size_t>(set_i) * k_layers + l;
            const float* cs = d_conv_b4.get() + idx_l * k_b * cs_elems;
            const float* cw = d_conv_w.get() + static_cast<std::size_t>(l) * qkv_dim * s.conv_k;
            const float* rs = d_rec_b4.get() + idx_l * k_b * st_elems;
            gdn::conv1d_recurrent_deferred_norm_gated_slots(
                s, qkv_raw_p, qkv_dim, cw, cs, static_cast<int64_t>(cs_elems), qkv_conv_p, cin_p,
                ba_p + s.v_heads, ba_p, d_a_log.get(), d_dt.get(), true, rs,
                static_cast<int64_t>(st_elems), z_p, val_dim, d_nw.get(), out_p, d_qs.get(),
                d_ds.get(), nullptr, d_slots.get(), k_b, k_r, ctx.stream.get(), 2 * s.v_heads);
        }
    });
    report("Slots B=4 M=1 fused_slots (R+W, hc!=null)", 2 * b4_30l_bytes, b4_sets, [&](int set_i) {
        for (int l = 0; l < k_layers; ++l) {
            const std::size_t idx_l = static_cast<std::size_t>(set_i) * k_layers + l;
            float* rs = d_rec_b4.get() + idx_l * k_b * st_elems;
            gdn::recurrent_step_fused_norm_gated_slots(
                s, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim, qkv_dim,
                qkv_dim, ba_p + s.v_heads, ba_p, d_a_log.get(), d_dt.get(), true, rs,
                static_cast<int64_t>(st_elems), z_p, val_dim, d_nw.get(), out_p, d_qs.get(),
                d_ds.get(), d_cnt.get(), d_slots.get(), k_b, ctx.stream.get(), 2 * s.v_heads);
        }
    });
    report("Slots B=4 M=1 fused_slots (R+W, hc==null)", 2 * b4_30l_bytes, b4_sets, [&](int set_i) {
        for (int l = 0; l < k_layers; ++l) {
            const std::size_t idx_l = static_cast<std::size_t>(set_i) * k_layers + l;
            float* rs = d_rec_b4.get() + idx_l * k_b * st_elems;
            gdn::recurrent_step_fused_norm_gated_slots(
                s, qkv_conv_p, qkv_conv_p + key_dim, qkv_conv_p + 2 * key_dim, qkv_dim, qkv_dim,
                qkv_dim, ba_p + s.v_heads, ba_p, d_a_log.get(), d_dt.get(), true, rs,
                static_cast<int64_t>(st_elems), z_p, val_dim, d_nw.get(), out_p, d_qs.get(),
                d_ds.get(), nullptr, d_slots.get(), k_b, ctx.stream.get(), 2 * s.v_heads);
        }
    });
}

kernels::TreeSpec build_dfs_tree_spec(const std::vector<int8_t>& parent) {
    const int n = static_cast<int>(parent.size());
    kernels::TreeSpec ts{};
    ts.num_nodes = n;
    for (int i = 0; i < kernels::k_max_tree_nodes; ++i) {
        ts.parent[i] = -1;
        ts.load_slot[i] = -1;
        ts.save_slot[i] = -1;
    }
    std::array<int, kernels::k_max_tree_nodes> rem{};
    for (int i = 0; i < n; ++i) {
        ts.parent[i] = parent[static_cast<std::size_t>(i)];
        if (i == 0) {
            ts.depth[0] = 0;
            ts.attn_mask[0] = 1u;
        } else {
            const int p = ts.parent[i];
            ts.depth[i] = static_cast<int8_t>(ts.depth[p] + 1);
            ts.attn_mask[i] = static_cast<uint8_t>(ts.attn_mask[p] | (1u << i));
            ts.child_mask[p] |= static_cast<uint8_t>(1u << i);
            ++rem[static_cast<std::size_t>(p)];
        }
        int cur = i;
        int prev_cnt = 0;
        for (int k = 2; k >= 0; --k) {
            if (cur >= 0) cur = ts.parent[cur];
            if (cur >= 0) {
                ts.gdn_anc[i][k] = static_cast<int8_t>(cur);
            } else {
                ++prev_cnt;
                ts.gdn_anc[i][k] = static_cast<int8_t>(-prev_cnt);
            }
        }
    }
    std::array<int, kernels::k_max_tree_stack> stack_node{};
    std::array<int, kernels::k_max_tree_stack> stack_rem{};
    int sp = 0;
    for (int c = 0; c < n; ++c) {
        if (c > 0 && ts.parent[c] != c - 1) {
            int slot = sp - 1;
            while (slot >= 0 && stack_node[static_cast<std::size_t>(slot)] != ts.parent[c]) --slot;
            ts.load_slot[c] = static_cast<int8_t>(slot);
            if (--stack_rem[static_cast<std::size_t>(slot)] == 0) sp = slot;
        }
        if (rem[static_cast<std::size_t>(c)] > 1) {
            ts.save_slot[c] = static_cast<int8_t>(sp);
            stack_node[static_cast<std::size_t>(sp)] = c;
            stack_rem[static_cast<std::size_t>(sp)] = rem[static_cast<std::size_t>(c)] - 1;
            ++sp;
        }
    }
    return ts;
}

bool test_conv1d_recurrent_deferred_norm_gated_slots_tree(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    double max_err = 0.0;

    const std::vector<int8_t> p4a = {-1, 0, 1, 0};
    const std::vector<int8_t> p4b = {-1, 0, 0, 2};
    const std::vector<int8_t> p6a = {-1, 0, 1, 2, 1, 0};
    const std::vector<int8_t> p6b = {-1, 0, 1, 0, 3, 3};
    const std::vector<int8_t> p8a = {-1, 0, 1, 2, 3, 2, 1, 0};
    const std::vector<int8_t> p8b = {-1, 0, 1, 2, 1, 0, 5, 6};

    struct TreeCase {
        int slots;
        int nodes;
        std::vector<kernels::TreeSpec> trees;
    };
    const std::vector<TreeCase> cases = {
        {4, 6, {build_dfs_tree_spec(p6a), build_dfs_tree_spec(p6b),
                build_dfs_tree_spec(p6a), build_dfs_tree_spec(p6b)}},
        {4, 8, {build_dfs_tree_spec(p8a), build_dfs_tree_spec(p8b),
                build_dfs_tree_spec(p8a), build_dfs_tree_spec(p8b)}},
        {8, 4, {build_dfs_tree_spec(p4a), build_dfs_tree_spec(p4b),
                build_dfs_tree_spec(p4a), build_dfs_tree_spec(p4b),
                build_dfs_tree_spec(p4a), build_dfs_tree_spec(p4b),
                build_dfs_tree_spec(p4a), build_dfs_tree_spec(p4b)}},
    };

    for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
        gdn::Shape s{};
        s.k_heads = 4;
        s.v_heads = 8;
        s.head_dim = 128;
        s.conv_k = 4;
        s.head_map = hm;
        const int ch = s.qkv_dim();
        const int val_dim = s.value_dim();
        const int qkvz_stride = ch + val_dim;
        const std::size_t conv_stride = s.conv_state_elems();
        const std::size_t rec_stride = s.recurrent_state_elems();
        constexpr int k_pool_slots = 8;

        const std::vector<float> cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.3);
        const std::vector<float> a_log = randn(rng, s.v_heads, 0.2, -1.0);
        const std::vector<float> dt = randn(rng, s.v_heads, 0.2, 0.0);
        const std::vector<float> nw = randn(rng, s.head_dim, 0.3, 1.0);
        DeviceArray<float> d_cw(cw), d_alog(a_log), d_dt(dt), d_nw(nw);

        for (const TreeCase& tc : cases) {
            const int bs = tc.slots;
            const int total_rows = tc.slots * tc.nodes;
            const std::vector<float> cs0 =
                randn(rng, static_cast<std::size_t>(k_pool_slots) * conv_stride, 0.3);
            const std::vector<float> rs0 =
                randn(rng, static_cast<std::size_t>(k_pool_slots) * rec_stride, 0.15);

            std::vector<kernels::SlotInput> slots(static_cast<std::size_t>(bs));
            for (int b = 0; b < bs; ++b) {
                slots[static_cast<std::size_t>(b)].slot_id = b;
                slots[static_cast<std::size_t>(b)].offset_rows = b * tc.nodes;
                slots[static_cast<std::size_t>(b)].draft_tokens = tc.nodes - 1;
            }
            DeviceArray<kernels::SlotInput> d_slots(slots);
            DeviceArray<kernels::TreeSpec> d_trees(tc.trees);

            const std::vector<float> r1_qkvz =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * qkvz_stride, 0.5);
            const std::vector<float> r1_ba =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * 2 * s.v_heads, 0.4);
            const std::vector<float> r2_qkvz =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * qkvz_stride, 0.5);
            const std::vector<float> r2_ba =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * 2 * s.v_heads, 0.4);
            DeviceArray<uint16_t> d_r1_qkvz(to_bf16(r1_qkvz)), d_r1_ba(to_bf16(r1_ba));
            DeviceArray<uint16_t> d_r2_qkvz(to_bf16(r2_qkvz)), d_r2_ba(to_bf16(r2_ba));

            DeviceArray<float> d_cs0(cs0), d_cs1(cs0), d_rs(rs0);
            DeviceArray<uint16_t> d_qkv0(static_cast<std::size_t>(total_rows) * ch);
            DeviceArray<uint16_t> d_qkv1(static_cast<std::size_t>(total_rows) * ch);
            DeviceArray<uint16_t> d_cin0(static_cast<std::size_t>(total_rows) * ch);
            DeviceArray<uint16_t> d_cin1(static_cast<std::size_t>(total_rows) * ch);
            DeviceArray<uint16_t> d_a0(static_cast<std::size_t>(total_rows) * s.v_heads);
            DeviceArray<uint16_t> d_a1(static_cast<std::size_t>(total_rows) * s.v_heads);
            DeviceArray<uint16_t> d_b0(static_cast<std::size_t>(total_rows) * s.v_heads);
            DeviceArray<uint16_t> d_b1(static_cast<std::size_t>(total_rows) * s.v_heads);
            DeviceArray<uint16_t> d_out1(static_cast<std::size_t>(total_rows) * val_dim);
            DeviceArray<uint16_t> d_out2(static_cast<std::size_t>(total_rows) * val_dim);

            std::vector<int32_t> h_prev_off(k_pool_slots, 0), h_prev_acc(k_pool_slots, 0);
            std::vector<kernels::SlotTreeCommit> h_prev_commits(k_pool_slots);
            DeviceArray<int32_t> d_bank(std::vector<int32_t>{0});
            DeviceArray<int32_t> d_prev_off(h_prev_off), d_prev_acc(h_prev_acc);
            DeviceArray<kernels::SlotTreeCommit> d_prev_commits(h_prev_commits);

            gdn::DeferredBanks banks{};
            banks.conv_state[0] = d_cs0.get();
            banks.conv_state[1] = d_cs1.get();
            banks.qkv_conv[0] = reinterpret_cast<__nv_bfloat16*>(d_qkv0.get());
            banks.qkv_conv[1] = reinterpret_cast<__nv_bfloat16*>(d_qkv1.get());
            banks.conv_in[0] = reinterpret_cast<__nv_bfloat16*>(d_cin0.get());
            banks.conv_in[1] = reinterpret_cast<__nv_bfloat16*>(d_cin1.get());
            banks.a[0] = reinterpret_cast<__nv_bfloat16*>(d_a0.get());
            banks.a[1] = reinterpret_cast<__nv_bfloat16*>(d_a1.get());
            banks.b[0] = reinterpret_cast<__nv_bfloat16*>(d_b0.get());
            banks.b[1] = reinterpret_cast<__nv_bfloat16*>(d_b1.get());
            banks.cur_bank_dev = d_bank.get();
            banks.prev_slot_offsets = d_prev_off.get();
            banks.prev_slot_accepted = d_prev_acc.get();
            banks.prev_slot_commits = d_prev_commits.get();

            const auto* r1q = reinterpret_cast<const __nv_bfloat16*>(d_r1_qkvz.get());
            const auto* r1b = reinterpret_cast<const __nv_bfloat16*>(d_r1_ba.get());
            gdn::conv1d_recurrent_deferred_norm_gated_slots(
                s, r1q, qkvz_stride, d_cw.get(), static_cast<int64_t>(conv_stride), r1b + s.v_heads,
                r1b, d_alog.get(), d_dt.get(), true, d_rs.get(), static_cast<int64_t>(rec_stride),
                r1q + ch, qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out1.get()),
                nullptr, nullptr, nullptr, d_slots.get(), bs, total_rows, banks, ctx.stream.get(),
                2 * s.v_heads, d_trees.get());
            ctx.sync();
            const auto h_out1 = bf16_download(d_out1);

            std::vector<float> cs_after_r1 = cs0;
            std::vector<float> rs_after_r1 = rs0;
            auto run_path_ref = [&](const std::vector<float>& qkvz_src,
                                    const std::vector<float>& ba_src, int row0,
                                    const std::vector<int>& path, const float* cs_in,
                                    const float* rs_in, std::vector<float>& out_last,
                                    std::vector<float>* cs_out, std::vector<float>* rs_out) {
                const int plen = static_cast<int>(path.size());
                std::vector<float> px(static_cast<std::size_t>(plen) * ch);
                std::vector<float> pg(static_cast<std::size_t>(plen) * s.v_heads);
                std::vector<float> pb(static_cast<std::size_t>(plen) * s.v_heads);
                for (int i = 0; i < plen; ++i) {
                    const int r = row0 + path[static_cast<std::size_t>(i)];
                    std::copy_n(qkvz_src.data() + static_cast<std::size_t>(r) * qkvz_stride, ch,
                                px.data() + static_cast<std::size_t>(i) * ch);
                    for (int h = 0; h < s.v_heads; ++h) {
                        const float av = ba_src[static_cast<std::size_t>(r) * 2 * s.v_heads + s.v_heads + h];
                        const float bv = ba_src[static_cast<std::size_t>(r) * 2 * s.v_heads + h];
                        pg[static_cast<std::size_t>(i) * s.v_heads + h] =
                            static_cast<float>(static_cast<double>(a_log[static_cast<std::size_t>(h)]) *
                                               softplus_f64(static_cast<double>(av) +
                                                            static_cast<double>(dt[static_cast<std::size_t>(h)])));
                        pb[static_cast<std::size_t>(i) * s.v_heads + h] =
                            static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(bv))));
                    }
                }
                const std::vector<float> cs_v(cs_in, cs_in + conv_stride);
                const std::vector<float> rs_v(rs_in, rs_in + rec_stride);
                const ConvRef cr = conv1d_silu_ref(px, cw, &cs_v, plen, ch, s.conv_k);
                std::vector<float> cr_bf16(cr.out.size());
                for (std::size_t i = 0; i < cr.out.size(); ++i) {
                    cr_bf16[i] = __bfloat162float(__float2bfloat16_rn(static_cast<float>(cr.out[i])));
                }
                const DeltaRef dr = delta_rule_ref(s, cr_bf16, ch, 0, s.key_dim(), 2 * s.key_dim(),
                                                   pg, pb, &rs_v, plen);
                const int last_r = row0 + path.back();
                out_last.resize(static_cast<std::size_t>(val_dim));
                for (int h = 0; h < s.v_heads; ++h) {
                    double ss = 0.0;
                    for (int d = 0; d < s.head_dim; ++d) {
                        const double v =
                            dr.out[(static_cast<std::size_t>(plen - 1) * s.v_heads + h) * s.head_dim + d];
                        ss += v * v;
                    }
                    const double inv = 1.0 / std::sqrt(ss / s.head_dim + s.rms_eps);
                    for (int d = 0; d < s.head_dim; ++d) {
                        const std::size_t hd = static_cast<std::size_t>(h) * s.head_dim + d;
                        const double v =
                            dr.out[(static_cast<std::size_t>(plen - 1) * s.v_heads + h) * s.head_dim + d];
                        const double zv = qkvz_src[static_cast<std::size_t>(last_r) * qkvz_stride + ch + hd];
                        out_last[hd] = static_cast<float>(
                            v * inv * static_cast<double>(nw[static_cast<std::size_t>(d)]) *
                            (1.0 / (1.0 + std::exp(-zv))));
                    }
                }
                if (cs_out != nullptr) {
                    cs_out->resize(conv_stride);
                    for (std::size_t i = 0; i < conv_stride; ++i) (*cs_out)[i] = static_cast<float>(cr.state[i]);
                }
                if (rs_out != nullptr) {
                    rs_out->resize(rec_stride);
                    for (std::size_t i = 0; i < rec_stride; ++i) (*rs_out)[i] = static_cast<float>(dr.state[i]);
                }
            };

            for (int b = 0; b < bs; ++b) {
                const auto& ts = tc.trees[static_cast<std::size_t>(b)];
                const int r0 = slots[static_cast<std::size_t>(b)].offset_rows;
                for (int node = 0; node < tc.nodes; ++node) {
                    std::vector<int> path;
                    for (int cur = node; cur >= 0; cur = ts.parent[cur]) path.push_back(cur);
                    std::reverse(path.begin(), path.end());
                    std::vector<float> ref_y;
                    run_path_ref(r1_qkvz, r1_ba, r0, path, cs0.data() + b * conv_stride,
                                 rs0.data() + b * rec_stride, ref_y, nullptr, nullptr);
                    const float* got_y = h_out1.data() + static_cast<std::size_t>(r0 + node) * val_dim;
                    for (int i = 0; i < val_dim; ++i) {
                        max_err = std::max(max_err, std::fabs(static_cast<double>(got_y[i]) -
                                                              static_cast<double>(ref_y[static_cast<std::size_t>(i)])));
                    }
                }
                const int leaf = tc.nodes - 1;
                std::vector<int> commit_path;
                for (int cur = leaf; cur >= 0; cur = ts.parent[cur]) commit_path.push_back(cur);
                std::reverse(commit_path.begin(), commit_path.end());
                h_prev_off[static_cast<std::size_t>(b)] = r0;
                h_prev_acc[static_cast<std::size_t>(b)] = static_cast<int32_t>(commit_path.size());
                h_prev_commits[static_cast<std::size_t>(b)] = {};
                h_prev_commits[static_cast<std::size_t>(b)].count =
                    static_cast<int8_t>(commit_path.size());
                for (std::size_t i = 0; i < commit_path.size(); ++i) {
                    h_prev_commits[static_cast<std::size_t>(b)].path[i] =
                        static_cast<int8_t>(commit_path[i]);
                }
                std::vector<float> dummy_y, cs_next, rs_next;
                run_path_ref(r1_qkvz, r1_ba, r0, commit_path, cs0.data() + b * conv_stride,
                             rs0.data() + b * rec_stride, dummy_y, &cs_next, &rs_next);
                std::copy(cs_next.begin(), cs_next.end(), cs_after_r1.data() + b * conv_stride);
                std::copy(rs_next.begin(), rs_next.end(), rs_after_r1.data() + b * rec_stride);
            }

            d_bank.upload(std::vector<int32_t>{1});
            d_prev_off.upload(h_prev_off);
            d_prev_acc.upload(h_prev_acc);
            d_prev_commits.upload(h_prev_commits);
            const auto* r2q = reinterpret_cast<const __nv_bfloat16*>(d_r2_qkvz.get());
            const auto* r2b = reinterpret_cast<const __nv_bfloat16*>(d_r2_ba.get());
            gdn::conv1d_recurrent_deferred_norm_gated_slots(
                s, r2q, qkvz_stride, d_cw.get(), static_cast<int64_t>(conv_stride), r2b + s.v_heads,
                r2b, d_alog.get(), d_dt.get(), true, d_rs.get(), static_cast<int64_t>(rec_stride),
                r2q + ch, qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out2.get()),
                nullptr, nullptr, nullptr, d_slots.get(), bs, total_rows, banks, ctx.stream.get(),
                2 * s.v_heads, d_trees.get());
            ctx.sync();
            const auto h_out2 = bf16_download(d_out2);
            for (int b = 0; b < bs; ++b) {
                const auto& ts = tc.trees[static_cast<std::size_t>(b)];
                const int r0 = slots[static_cast<std::size_t>(b)].offset_rows;
                for (int node = 0; node < tc.nodes; ++node) {
                    std::vector<int> path;
                    for (int cur = node; cur >= 0; cur = ts.parent[cur]) path.push_back(cur);
                    std::reverse(path.begin(), path.end());
                    std::vector<float> ref_y;
                    run_path_ref(r2_qkvz, r2_ba, r0, path, cs_after_r1.data() + b * conv_stride,
                                 rs_after_r1.data() + b * rec_stride, ref_y, nullptr, nullptr);
                    const float* got_y = h_out2.data() + static_cast<std::size_t>(r0 + node) * val_dim;
                    for (int i = 0; i < val_dim; ++i) {
                        max_err = std::max(max_err, std::fabs(static_cast<double>(got_y[i]) -
                                                              static_cast<double>(ref_y[static_cast<std::size_t>(i)])));
                    }
                }
            }
        }
    }
    ok &= (max_err < 2e-2);
    std::printf("%s conv1d_recurrent_deferred_norm_gated_slots_tree (max_err=%.2e)\n",
                ok ? "PASS" : "FAIL", max_err);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    return seppia::test::run("kernels_gdn", [bench] {
        GpuContext ctx;
        const char* mat = std::getenv("SEPPIA_GDN_ROOFLINE_MATRIX");
        if (mat && mat[0] != '\0' && mat[0] != '0') {
            run_gdn_roofline_matrix(ctx);
            return;
        }
        Rng rng(20261204);
        bool ok = true;
        ok &= test_conv1d(ctx, rng);
        for (bool fp16 : {false, true}) {
            for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
                ok &= test_gates_and_recurrent(ctx, rng, hm, fp16);
                ok &= test_prefill(ctx, rng, hm, fp16);
            }
        }
        ok &= test_rms_norm_gated_sigmoid(ctx, rng);
        ok &= test_strided_and_fused_norm_gated(ctx, rng);
        ok &= test_commit_all_layers_dev_count(ctx, rng);
        ok &= test_deferred_commit_fold_slots(ctx, rng);
        ok &= test_conv1d_recurrent_deferred_norm_gated_q8(ctx, rng);
        ok &= test_conv1d_recurrent_deferred_norm_gated_slots(ctx, rng);
        ok &= test_conv1d_recurrent_deferred_norm_gated_slots_tree(ctx, rng);
        ok &= test_l2_persist_raii(ctx);
        SEPPIA_TEST_CHECK(ok);
        if (bench) run_bench(ctx);
    });
}
