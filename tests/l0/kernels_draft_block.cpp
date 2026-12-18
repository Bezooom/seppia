#include "l0_common.h"

#include "models/inkling2/internal.h"
#include "models/inkling2/kernels/draft/draft.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace kd = seppia::kernels::draft;

namespace {

constexpr int k_h = kd::k_hidden;
constexpr int k_d = kd::k_head_dim;

std::vector<double> rms_row_f64(const float* x, int n, const float* w) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const double rs = 1.0 / std::sqrt(ss / n + kd::k_eps);
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) y[i] = rbf(x[i] * rs * w[i]);
    return y;
}

std::vector<double> rope_f64(const std::vector<double>& y, int pos) {
    std::vector<double> o(k_d);
    for (int i = 0; i < k_d / 2; ++i) {
        const double inv = std::pow(static_cast<double>(kd::k_rope_theta), (-2.0 * i) / k_d);
        const double ang = static_cast<double>(pos) * inv;
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        o[i] = rbf(y[i] * c - y[i + k_d / 2] * s);
        o[i + k_d / 2] = rbf(y[i + k_d / 2] * c + y[i] * s);
    }
    return o;
}

std::vector<double> norm_rope_f64(const float* x, const float* w, int pos) {
    return rope_f64(rms_row_f64(x, k_d, w), pos);
}

void set_params(const GpuContext& ctx, kd::Params* p, int anchor, int pos, float temp, int start,
                uint64_t seed) {
    kd::set_seed(p, seed, ctx.stream.get());
    kd::set_inputs(p, anchor, pos, temp, ctx.stream.get());
    kd::set_commit_start(p, start, ctx.stream.get());
    ctx.sync();
}

bool test_mix_rmsnorm(const GpuContext& ctx, Rng& rng) {
    const int rows = 5;
    const auto feats = randn_bf16(rng, static_cast<std::size_t>(rows) * 4 * k_h, 1.0);
    const auto alpha = randn_bf16(rng, 4, 0.5);
    const auto w = randn_bf16(rng, k_h, 0.3);
    DeviceArray<uint16_t> d_feats(to_bf16(feats)), d_alpha(to_bf16(alpha)), d_w(to_bf16(w)),
        d_out(static_cast<std::size_t>(rows) * k_h);

    kd::mix_rmsnorm(d_feats.get(), rows, d_alpha.get(), d_w.get(), d_out.get(), ctx.stream.get());
    ctx.sync();

    std::vector<double> ref;
    for (int i = 0; i < rows; ++i) {
        std::vector<float> m(k_h);
        const float* fr = feats.data() + static_cast<std::size_t>(i) * 4 * k_h;
        for (int d = 0; d < k_h; ++d) {
            m[d] = ((fr[d] * alpha[0] + fr[k_h + d] * alpha[1]) + fr[2 * k_h + d] * alpha[2]) +
                   fr[3 * k_h + d] * alpha[3];
        }
        auto y = rms_row_f64(m.data(), k_h, w.data());
        ref.insert(ref.end(), y.begin(), y.end());
    }
    return OracleCheck{"draft::mix_rmsnorm", 1.0 / 64.0, 2e-3, 0.02}(bf16_download(d_out), ref, &ref);
}

bool test_qkv_rope(const GpuContext& ctx, Rng& rng) {
    const int p_pos = 37;
    const int ctx_slots = 64;
    const auto qkv = randn_bf16(rng, static_cast<std::size_t>(kd::k_block_tokens) * kd::k_qkv_rows, 1.0);
    const auto qn = randn_bf16(rng, k_d, 0.5);
    const auto kn = randn_bf16(rng, k_d, 0.5);
    DeviceArray<float> d_qkv(qkv);
    DeviceArray<uint16_t> d_qn(to_bf16(qn)), d_kn(to_bf16(kn)),
        d_q(static_cast<std::size_t>(kd::k_block_tokens) * kd::k_q_dim);
    DeviceArray<kd::Params> p(1);
    set_params(ctx, p.get(), 0, p_pos, 0.0f, 0, 1);

    bool ok = true;
    struct Case {
        bool local;
        bool fp8;
        const char* label;
    };
    for (const Case cs : {Case{true, false, "local bf16"}, Case{false, false, "global bf16"},
                          Case{false, true, "global fp8"}}) {
        const int slots = cs.local ? (kd::k_window + kd::k_block_tokens) : ctx_slots;
        DeviceArray<uint8_t> dk(static_cast<std::size_t>(slots) * kd::k_kv_dim * (cs.fp8 ? 1 : 2));
        DeviceArray<uint8_t> dv(static_cast<std::size_t>(slots) * kd::k_kv_dim * (cs.fp8 ? 1 : 2));
        kd::qkv_rope(d_qkv.get(), d_qn.get(), d_kn.get(), p.get(), d_q.get(), dk.get(), dv.get(),
                     cs.fp8, cs.local, ctx_slots, ctx.stream.get());
        ctx.sync();

        std::vector<double> ref_q(static_cast<std::size_t>(kd::k_block_tokens) * kd::k_q_dim);
        std::vector<double> ref_k(static_cast<std::size_t>(slots) * kd::k_kv_dim, 0.0);
        std::vector<double> ref_v(static_cast<std::size_t>(slots) * kd::k_kv_dim, 0.0);
        for (int i = 0; i < kd::k_block_tokens; ++i) {
            const float* row = qkv.data() + static_cast<std::size_t>(i) * kd::k_qkv_rows;
            for (int h = 0; h < kd::k_q_heads; ++h) {
                auto q = norm_rope_f64(row + h * k_d, qn.data(), p_pos + i);
                std::copy(q.begin(), q.end(), ref_q.begin() + (static_cast<std::size_t>(i) * kd::k_q_heads + h) * k_d);
            }
            const int slot = cs.local ? (kd::k_window + i) : ((p_pos + i) % ctx_slots);
            for (int g = 0; g < kd::k_kv_heads; ++g) {
                auto k = norm_rope_f64(row + kd::k_q_dim + g * k_d, kn.data(), p_pos + i);
                for (int d = 0; d < k_d; ++d) {
                    const std::size_t at = (static_cast<std::size_t>(slot) * kd::k_kv_heads + g) * k_d + d;
                    ref_k[at] = cs.fp8 ? fp8_e4m3_to_f32(f32_to_e4m3(static_cast<float>(k[d]))) : k[d];
                    const float vv = row[kd::k_q_dim + kd::k_kv_dim + g * k_d + d];
                    ref_v[at] = cs.fp8 ? fp8_e4m3_to_f32(f32_to_e4m3(vv)) : vv;
                }
            }
        }
        auto decode_buf = [&](const DeviceArray<uint8_t>& buf) {
            const auto raw = buf.download();
            std::vector<float> out(cs.fp8 ? raw.size() : raw.size() / 2);
            for (std::size_t i = 0; i < out.size(); ++i) {
                if (cs.fp8) out[i] = fp8_e4m3_to_f32(raw[i]);
                else {
                    uint16_t b = 0;
                    std::memcpy(&b, &raw[2 * i], 2);
                    out[i] = bf16_to_f32(b);
                }
            }
            return out;
        };
        const double k_tol_rel = cs.fp8 ? (1.0 / 8.0) : (1.0 / 64.0);
        ok &= OracleCheck{cs.label, k_tol_rel, 2e-2, 0.03}(bf16_download(d_q), ref_q);
        ok &= OracleCheck{cs.label, k_tol_rel, 2e-2, 0.03}(decode_buf(dk), ref_k);
        ok &= OracleCheck{cs.label, cs.fp8 ? (1.0 / 8.0) : 0.0, 1e-6, 0.01}(decode_buf(dv), ref_v);
    }
    return ok;
}

bool test_block_attention(const GpuContext& ctx, Rng& rng) {
    struct Case {
        bool local;
        int nkeys;
        int p_pos;
        bool fp8;
        const char* name;
    };
    const Case cases[] = {
        {true, kd::k_window + kd::k_block_tokens, 1500, false, "block_attention local wrapped"},
        {true, kd::k_window + kd::k_block_tokens, 0, false, "block_attention local empty"},
        {false, 1536, 1300, false, "block_attention global bf16"},
        {false, 8192, 7000, false, "block_attention global 8k bf16"},
        {false, 1536, 1300, true, "block_attention global fp8"},
    };
    DeviceArray<kd::Params> p(1);
    bool ok = true;
    for (const Case& c : cases) {
        set_params(ctx, p.get(), 0, c.p_pos, 0.0f, 0, 1);
        const auto q = randn_bf16(rng, static_cast<std::size_t>(kd::k_block_tokens) * kd::k_q_dim, 1.0);
        auto kf = randn_bf16(rng, static_cast<std::size_t>(c.nkeys) * kd::k_kv_dim, 1.0);
        auto vf = randn_bf16(rng, static_cast<std::size_t>(c.nkeys) * kd::k_kv_dim, 1.0);
        auto encode_kv = [&](std::vector<float>& vals) {
            std::vector<uint8_t> raw(vals.size() * (c.fp8 ? 1 : 2));
            for (std::size_t i = 0; i < vals.size(); ++i) {
                if (c.fp8) {
                    raw[i] = f32_to_e4m3(vals[i]);
                    vals[i] = fp8_e4m3_to_f32(raw[i]);
                } else {
                    const uint16_t b = f32_to_bf16(vals[i]);
                    std::memcpy(&raw[2 * i], &b, 2);
                }
            }
            return raw;
        };
        const auto kb = encode_kv(kf);
        const auto vb = encode_kv(vf);
        std::vector<int32_t> cpos(kd::k_window);
        for (int j = 0; j < kd::k_window; ++j) {
            const int pos = (c.p_pos - 1) - (((c.p_pos - 1 - j) % kd::k_window + kd::k_window) % kd::k_window);
            cpos[j] = (pos >= 0 && rng.uniform() > 0.05) ? pos : -1;
        }
        DeviceArray<uint16_t> dq(to_bf16(q)), dout(static_cast<std::size_t>(kd::k_block_tokens) * kd::k_q_dim);
        DeviceArray<uint8_t> dk(kb), dv(vb);
        DeviceArray<int32_t> dcpos(cpos);
        DeviceArray<float> ws(kd::attention_workspace_floats(c.nkeys));

        kd::block_attention(dq.get(), dk.get(), dv.get(), c.nkeys, c.local ? dcpos.get() : nullptr,
                            c.fp8, p.get(), ws.get(), dout.get(), ctx.stream.get());
        ctx.sync();

        const auto got = bf16_download(dout);
        double worst = 0.0;
        for (int h = 0; h < kd::k_q_heads; ++h) {
            const int g = h / 3;
            for (int i = 0; i < kd::k_block_tokens; ++i) {
                std::vector<double> s(c.nkeys, -INFINITY);
                double m = -INFINITY;
                for (int j = 0; j < c.nkeys; ++j) {
                    const bool valid = c.local
                                           ? (j >= kd::k_window || (cpos[j] >= 0 && cpos[j] < c.p_pos && cpos[j] >= c.p_pos - kd::k_window))
                                           : (j < c.p_pos + kd::k_block_tokens);
                    if (!valid) continue;
                    double dot = 0.0;
                    for (int d = 0; d < k_d; ++d) {
                        dot += static_cast<double>(q[(static_cast<std::size_t>(i) * kd::k_q_heads + h) * k_d + d]) *
                               kf[(static_cast<std::size_t>(j) * kd::k_kv_heads + g) * k_d + d];
                    }
                    s[j] = dot / std::sqrt(static_cast<double>(k_d));
                    m = std::max(m, s[j]);
                }
                double l = 0.0;
                std::vector<double> o(k_d, 0.0), oa(k_d, 0.0);
                for (int j = 0; j < c.nkeys; ++j) {
                    if (s[j] == -INFINITY) continue;
                    const double e = std::exp(s[j] - m);
                    l += e;
                    for (int d = 0; d < k_d; ++d) {
                        const double v = vf[(static_cast<std::size_t>(j) * kd::k_kv_heads + g) * k_d + d];
                        o[d] += e * v;
                        oa[d] += e * std::fabs(v);
                    }
                }
                for (int d = 0; d < k_d; ++d) {
                    const double ref = rbf(o[d] / l);
                    const double tol = std::ldexp(oa[d] / l, -8) + std::ldexp(std::fabs(ref), -7) + 1e-6;
                    const std::size_t idx = static_cast<std::size_t>(i) * kd::k_q_dim + h * k_d + d;
                    worst = std::max(worst, std::fabs(got[idx] - ref) / tol);
                }
            }
        }
        const bool pass = (worst <= 1.0);
        std::printf("%s %s: worst=%.3f\n", pass ? "PASS" : "FAIL", c.name, worst);
        ok &= pass;
    }
    return ok;
}

bool test_markov_decode(const GpuContext& ctx, Rng& rng) {
    const int v_len = 2048;
    const auto rnn_w = randn_bf16(rng, static_cast<std::size_t>(kd::k_rnn_out) * kd::k_rnn_in, 0.02);
    const auto rnn_b = randn_bf16(rng, kd::k_rnn_out, 0.5);
    const auto w1 = randn_bf16(rng, static_cast<std::size_t>(v_len) * kd::k_rank, 1.0);
    const auto fold_w = randn_bf16(rng, static_cast<std::size_t>(v_len) * kd::k_rank, 0.2);
    const auto fold_b = randn_bf16(rng, v_len, 1.0);
    const auto h = randn_bf16(rng, static_cast<std::size_t>(kd::k_gamma) * k_h, 1.0);
    const auto f_rnn = randn_bf16(rng, k_h, 1.0);
    std::vector<float> base(static_cast<std::size_t>(kd::k_gamma) * v_len);
    for (float& x : base) x = round_bf16_f32(static_cast<float>(rng.normal() * 5.0));

    DeviceArray<uint16_t> d_rnn_w(to_bf16(rnn_w)), d_rnn_b(to_bf16(rnn_b)), d_w1(to_bf16(w1)),
        d_fw(to_bf16(fold_w)), d_fb(to_bf16(fold_b)), d_h(to_bf16(h)), d_f(to_bf16(f_rnn)),
        d_state(static_cast<std::size_t>(kd::k_gamma + 1) * kd::k_rank), d_latent(kd::k_rank);
    DeviceArray<float> d_base(base), d_val(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates),
        d_part(static_cast<std::size_t>(kd::k_gamma) * kd::k_rnn_out),
        d_logits(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates),
        d_draft(std::vector<float>(static_cast<std::size_t>(kd::k_gamma) * v_len, -INFINITY)),
        d_conf(kd::k_gamma), d_qstats(2 * kd::k_gamma);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates),
        d_row(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates),
        d_prev(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates), d_tokens(kd::k_gamma);
    DeviceArray<uint64_t> d_picks(kd::k_gamma);
    DeviceArray<uint32_t> d_bar(kd::k_markov_barrier_u32s);
    DeviceArray<kd::Params> p(1);
    DeviceArray<uint8_t> topk_ws(kd::topk_workspace_bytes(kd::k_gamma));

    kd::topk_candidates(d_base.get(), kd::k_gamma, v_len, nullptr, d_val.get(), d_idx.get(),
                        d_row.get(), topk_ws.get(), ctx.stream.get());
    kd::markov_pre(d_rnn_w.get(), d_h.get(), d_f.get(), d_part.get(), ctx.stream.get());
    ctx.sync();

    const auto cand_val = d_val.download();
    const auto cand_idx = d_idx.download();
    const auto part = d_part.download();

    std::vector<uint8_t> fq_bytes(static_cast<std::size_t>(v_len) * kd::k_rank);
    std::vector<float> fs(v_len), fq_vals(static_cast<std::size_t>(v_len) * kd::k_rank);
    for (int r = 0; r < v_len; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < kd::k_rank; ++c) {
            amax = std::max(amax, std::fabs(fold_w[static_cast<std::size_t>(r) * kd::k_rank + c]));
        }
        fs[r] = amax / 127.0f;
        for (int c = 0; c < kd::k_rank; c += 4) {
            int q[4];
            for (int j = 0; j < 4; ++j) {
                q[j] = fs[r] > 0.0f
                           ? std::clamp(static_cast<int>(std::nearbyint(
                                            fold_w[static_cast<std::size_t>(r) * kd::k_rank + c + j] / fs[r])),
                                        -127, 127)
                           : 0;
                fq_vals[static_cast<std::size_t>(r) * kd::k_rank + c + j] = static_cast<float>(q[j]);
            }
            pack_int8_sm(q, &fq_bytes[static_cast<std::size_t>(r) * kd::k_rank + c]);
        }
    }
    DeviceArray<uint8_t> d_fq(fq_bytes);
    DeviceArray<float> d_fs(fs);

    const int anchor = 123;
    const int grid_ctas = 32;
    bool ok = true;
    for (const bool use_int8 : {false, true}) {
        for (const float temp : {0.0f, 0.7f}) {
            set_params(ctx, p.get(), anchor, 100, temp, 0, 42);
            d_state.zero(ctx.stream.get());
            d_prev.zero(ctx.stream.get());
            d_bar.zero(ctx.stream.get());
            kd::fill_f32(d_draft.get(), static_cast<std::size_t>(kd::k_gamma) * v_len, -INFINITY,
                         ctx.stream.get());
            kd::markov_decode(
                d_rnn_w.get(), d_rnn_b.get(), d_w1.get(), d_w1.get(), nullptr, d_part.get(),
                use_int8 ? static_cast<const void*>(d_fq.get()) : static_cast<const void*>(d_fw.get()),
                use_int8 ? d_fs.get() : nullptr, d_fb.get(), d_val.get(), d_idx.get(), d_row.get(),
                d_state.get(), d_latent.get(), d_logits.get(), d_picks.get(), d_prev.get(),
                d_draft.get(), v_len, d_tokens.get(), d_conf.get(), d_qstats.get(), p.get(),
                d_bar.get(), grid_ctas, ctx.stream.get());
            ctx.sync();

            const auto logits = d_logits.download();
            const auto tokens = d_tokens.download();
            const auto conf = d_conf.download();
            std::vector<float> cur_state(kd::k_rank, 0.0f);
            for (int i = 0; i < kd::k_gamma; ++i) {
                const int prev_tok = (i == 0) ? anchor : tokens[static_cast<std::size_t>(i - 1)];
                std::vector<float> next_state(kd::k_rank, 0.0f), lat(kd::k_rank, 0.0f);
                for (int r = 0; r < kd::k_rank; ++r) {
                    float raw[3];
                    for (int g = 0; g < 3; ++g) {
                        const int row = g * kd::k_rank + r;
                        double acc = 0.0;
                        const std::size_t woff = static_cast<std::size_t>(row) * kd::k_rnn_in;
                        for (int e = 0; e < kd::k_rank; ++e) {
                            acc += static_cast<double>(rnn_w[woff + e]) * cur_state[e] +
                                   static_cast<double>(rnn_w[woff + kd::k_rank + e]) *
                                       w1[static_cast<std::size_t>(prev_tok) * kd::k_rank + e];
                        }
                        const float sum = round_bf16_f32(
                            static_cast<float>(acc) + part[static_cast<std::size_t>(i) * kd::k_rnn_out + row]);
                        raw[g] = round_bf16_f32(sum + rnn_b[row]);
                    }
                    const float gate = round_bf16_f32(1.0f / (1.0f + std::exp(-raw[0])));
                    const float cell = round_bf16_f32(std::tanh(raw[1]));
                    const float gs = round_bf16_f32(gate * cur_state[r]);
                    const float oc = round_bf16_f32(round_bf16_f32(1.0f - gate) * cell);
                    next_state[r] = round_bf16_f32(gs + oc);
                    lat[r] = round_bf16_f32(std::tanh(raw[2]));
                }
                cur_state = std::move(next_state);

                std::vector<double> ref(kd::k_candidates);
                std::vector<float> got(kd::k_candidates);
                int best_k = 0;
                double best_l = -INFINITY;
                for (int k = 0; k < kd::k_candidates; ++k) {
                    const int c = cand_idx[static_cast<std::size_t>(i) * kd::k_candidates + k];
                    double dot = 0.0;
                    for (int e = 0; e < kd::k_rank; ++e) {
                        const double wv =
                            use_int8 ? static_cast<double>(fq_vals[static_cast<std::size_t>(c) * kd::k_rank + e])
                                     : static_cast<double>(fold_w[static_cast<std::size_t>(c) * kd::k_rank + e]);
                        dot += wv * lat[e];
                    }
                    const float scaled_dot = use_int8 ? static_cast<float>(dot * fs[c]) : static_cast<float>(dot);
                    const float b = round_bf16_f32(fold_b[c] + round_bf16_f32(scaled_dot));
                    const float t = round_bf16_f32(cand_val[static_cast<std::size_t>(i) * kd::k_candidates + k] + b);
                    ref[k] = rbf(30.0 * std::tanh(t / 30.0));
                    got[k] = logits[static_cast<std::size_t>(i) * kd::k_candidates + k];
                    if (ref[k] > best_l) {
                        best_l = ref[k];
                        best_k = k;
                    }
                }
                if (temp > 0.0f || i == kd::k_gamma - 1) {
                    const char* label = use_int8 ? "markov_decode int8" : "markov_decode bf16";
                    ok &= OracleCheck{label, 1.0 / 64.0, 2e-2, 0.04}(got, ref, &ref);
                }
                if (temp <= 0.0f) {
                    const int ref_tok = cand_idx[static_cast<std::size_t>(i) * kd::k_candidates + best_k];
                    ok &= (tokens[static_cast<std::size_t>(i)] == ref_tok);
                }
                ok &= (conf[static_cast<std::size_t>(i)] > 0.0f && conf[static_cast<std::size_t>(i)] <= 1.0f);
            }
        }
    }
    return ok;
}

bool test_compact_tree_full_identity_updates_conv(const GpuContext& ctx) {
    namespace m2 = seppia::models::inkling2;
    constexpr int k_m = 8;
    auto st = m2::State::create(64, kv::Format::bf16, ctx.stream.get());
    st->map_ctx(64, ctx.stream.get());
    auto bk_buf_k = DeviceArray<float>(static_cast<std::size_t>(m2::k_visits) * 3 * m2::k_kv_dim);
    auto bk_buf_v = DeviceArray<float>(static_cast<std::size_t>(m2::k_visits) * 3 * m2::k_kv_dim);
    auto bk_buf_a = DeviceArray<float>(static_cast<std::size_t>(m2::k_visits) * 3 * m2::k_hidden);
    auto bk_buf_m = DeviceArray<float>(static_cast<std::size_t>(m2::k_visits) * 3 * m2::k_hidden);
    auto bk_ring_k = DeviceArray<uint16_t>(static_cast<std::size_t>(m2::k_sliding_visits) * 8 * m2::k_kv_dim);
    auto bk_ring_v = DeviceArray<uint16_t>(static_cast<std::size_t>(m2::k_sliding_visits) * 8 * m2::k_kv_dim);
    auto bk_ring_pos = DeviceArray<int64_t>(static_cast<std::size_t>(m2::k_sliding_visits) * 8);

    std::vector<float> hk(static_cast<std::size_t>(m2::k_visits) * k_m * m2::k_kv_dim);
    std::vector<float> hv(static_cast<std::size_t>(m2::k_visits) * k_m * m2::k_kv_dim);
    std::vector<float> ha(static_cast<std::size_t>(m2::k_visits) * k_m * m2::k_hidden);
    std::vector<float> hm(static_cast<std::size_t>(m2::k_visits) * k_m * m2::k_hidden);
    for (int v = 0; v < m2::k_visits; ++v) {
        for (int t = 0; t < k_m; ++t) {
            const float base = static_cast<float>(v * 16 + t + 1);
            for (int c = 0; c < m2::k_kv_dim; ++c) {
                hk[(static_cast<std::size_t>(v) * k_m + t) * m2::k_kv_dim + c] = base + 0.01f * c;
                hv[(static_cast<std::size_t>(v) * k_m + t) * m2::k_kv_dim + c] = -base - 0.01f * c;
            }
            for (int c = 0; c < m2::k_hidden; ++c) {
                ha[(static_cast<std::size_t>(v) * k_m + t) * m2::k_hidden + c] = base + 0.001f * c;
                hm[(static_cast<std::size_t>(v) * k_m + t) * m2::k_hidden + c] = -base - 0.001f * c;
            }
        }
    }
    DeviceArray<float> d_hk(hk), d_hv(hv), d_ha(ha), d_hm(hm);
    kernels::control::VerifyBackup bk{};
    bk.conv[0] = bk_buf_k.get();
    bk.conv[1] = bk_buf_v.get();
    bk.conv[2] = bk_buf_a.get();
    bk.conv[3] = bk_buf_m.get();
    bk.k = bk_ring_k.get();
    bk.v = bk_ring_v.get();
    bk.pos = bk_ring_pos.get();
    const float* hist[4] = {d_hk.get(), d_hv.get(), d_ha.get(), d_hm.get()};
    const uint8_t path[k_m] = {0, 1, 2, 3, 4, 5, 6, 7};

    st->compact_tree(0, k_m, path, k_m, bk, hist, ctx.stream.get());
    ctx.sync();

    std::vector<float> got_k(static_cast<std::size_t>(m2::k_visits) * 3 * m2::k_kv_dim);
    std::vector<float> got_m(static_cast<std::size_t>(m2::k_visits) * 3 * m2::k_hidden);
    CUDA_CHECK(cudaMemcpy(got_k.data(), st->conv_k, got_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_m.data(), st->conv_mlp, got_m.size() * sizeof(float), cudaMemcpyDeviceToHost));

    bool ok = true;
    for (int v = 0; v < m2::k_visits; ++v) {
        for (int j = 0; j < 3; ++j) {
            const int src_t = k_m - 3 + j;
            const float exp_k = hk[(static_cast<std::size_t>(v) * k_m + src_t) * m2::k_kv_dim + 7];
            const float exp_m = hm[(static_cast<std::size_t>(v) * k_m + src_t) * m2::k_hidden + 19];
            ok &= (got_k[(static_cast<std::size_t>(v) * 3 + j) * m2::k_kv_dim + 7] == exp_k);
            ok &= (got_m[(static_cast<std::size_t>(v) * 3 + j) * m2::k_hidden + 19] == exp_m);
        }
    }
    std::printf("%s State::compact_tree full identity updates conv state\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_draft_block", [] {
        GpuContext ctx;
        Rng rng(999);
        bool ok = true;
        ok &= test_mix_rmsnorm(ctx, rng);
        ok &= test_qkv_rope(ctx, rng);
        ok &= test_block_attention(ctx, rng);
        ok &= test_markov_decode(ctx, rng);
        ok &= test_compact_tree_full_identity_updates_conv(ctx);
        {
            kd::TreeProposal host_tp{};
            host_tp.tokens[0] = 42;
            host_tp.mask[0] = 1u;
            host_tp.pos_delta[0] = 0;
            host_tp.parent[0] = -1;
            host_tp.reach_prob[0] = 1.0f;
            for (int i = 1; i < kd::k_block_tokens; ++i) {
                host_tp.tokens[i] = 100 + i;
                host_tp.mask[i] = static_cast<uint8_t>((1u << (i + 1)) - 1u);
                host_tp.pos_delta[i] = static_cast<int8_t>(i);
                host_tp.parent[i] = static_cast<int8_t>(i - 1);
                host_tp.reach_prob[i] = 0.5f;
            }
            host_tp.selected_m = 2;
            host_tp.is_tree = 0;

            kd::SuffixGraft sg{};
            sg.tokens[0] = 101;
            sg.tokens[1] = 500;
            sg.tokens[2] = 501;
            sg.tokens[3] = 502;
            sg.tokens[4] = 503;
            sg.tokens[5] = 504;
            sg.count = 6;
            sg.match_len = 8;
            sg.strong_upgrade = 1;

            DeviceArray<kd::TreeProposal> dtp(std::vector<kd::TreeProposal>{host_tp});
            kd::tree_graft_suffix(dtp.get(), sg, ctx.stream.get(), false);
            ctx.sync();
            const kd::TreeProposal got = dtp.download()[0];
            int32_t scratch[kd::k_gamma]{};
            const bool ref_ok = kd::graft_suffix_plan(host_tp, sg, scratch);
            ok &= ref_ok && (got.selected_m == 8) && (got.is_tree == 1) &&
                  (got.tokens[1] == 101) && (got.tokens[2] == 102) &&
                  (got.tokens[3] == 500) && (got.parent[3] == 1) &&
                  (got.pos_delta[3] == 2) && (got.mask[3] == static_cast<uint8_t>((1u << 0) | (1u << 1) | (1u << 3)));
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
