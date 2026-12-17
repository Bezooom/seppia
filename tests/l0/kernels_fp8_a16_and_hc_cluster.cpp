#include "l0_quant_helpers.h"

#include "core/convert.h"
#include "core/graph.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace dense = seppia::kernels::dense;
namespace q4 = seppia::models::qwen4;
namespace q4k = seppia::models::qwen4::kernels_q4;

namespace {

constexpr double k_max_rel_l2 = 2e-3;

double sig_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double silu_f64(double x) {
    return x * sig_f64(x);
}

bool check_rel_l2(const char* what, const std::vector<float>& got, const std::vector<double>& ref,
                  double bar = k_max_rel_l2) {
    const double l2 = rel_l2(got, ref);
    const bool ok = std::isfinite(l2) && l2 <= bar;
    std::printf("%s %s: n=%zu rel_l2=%.6f (bar=%.4f)\n", ok ? "PASS" : "FAIL", what, got.size(), l2,
                bar);
    return ok;
}

std::vector<double> dense_ref(const DenseMat& w, const std::vector<float>& x, int m,
                              const std::vector<int32_t>* row_map = nullptr) {
    const int out_rows = row_map ? static_cast<int>(row_map->size()) : w.rows;
    std::vector<double> ref(sz(m, out_rows));
    for (int t = 0; t < m; ++t) {
        for (int r = 0; r < out_rows; ++r) {
            const int wr = row_map ? (*row_map)[sz(r)] : r;
            ref[sz(t, out_rows) + sz(r)] = w.dot(wr, &x[sz(t, w.cols)]);
        }
    }
    return ref;
}

dense::Fp8A16Workspace make_ws(DeviceArray<uint8_t>& buf, int rows, int cols, int m,
                               const gpu::Facts& facts, bool pair = false) {
    const std::size_t need = dense::fp8_a16_scratch_bytes(rows, cols, m, facts, pair);
    if (need == 0) return {};
    if (buf.bytes() < need) buf = DeviceArray<uint8_t>(need);
    return {buf.get(), buf.bytes()};
}

bool test_store_bf16_and_f32(const GpuContext& ctx, Rng& rng, DeviceArray<uint8_t>& ws_buf) {
    bool ok = true;
    const std::vector<int> ms = {1, 2, 8, 16, 24, 32, 33};
    const std::vector<std::pair<int, int>> shapes = {
        {256, 8192},
        {512, 2048},
        {2048, 2048},
        {260, 2048},
        {70, 512},
    };
    for (int m : ms) {
        for (const auto& [rows, cols] : shapes) {
            if (m == 33 && rows != 512) continue;
            const DenseMat w = make_dense(rng, rows, cols, weights::DenseFormat::fp8, 0.04);
            const auto x = randn_bf16(rng, sz(m, cols), 1.0);
            DeviceArray<uint16_t> dx(to_bf16(x));
            DeviceArray<uint16_t> dy_bf(sz(m, rows));
            DeviceArray<float> dy_f32(sz(m, rows));
            const auto ws = make_ws(ws_buf, rows, cols, m, ctx.facts);

            SEPPIA_TEST_CHECK(dense::supports_fp8_a16(w.desc(), m) == (m <= dense::k_fp8_a16_max_m));
            if (m == 33) {
                perf::state().reset_request();
                dense::fp8_a16_bf16(dx.get(), m, w.desc(), dy_bf.get(), rows, ws, ctx.facts,
                                    ctx.paths, ctx.stream.get());
                const std::string warns = perf::state().format_warnings();
                SEPPIA_TEST_CHECK(warns.find("fp8_a16_fallback") != std::string::npos);
            } else {
                dense::fp8_a16_bf16(dx.get(), m, w.desc(), dy_bf.get(), rows, ws, ctx.facts,
                                    ctx.paths, ctx.stream.get());
            }
            dense::fp8_a16_f32(dx.get(), m, w.desc(), dy_f32.get(), rows, false, 0.0f, ws,
                               ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();

            const auto ref = dense_ref(w, x, m);
            char label[96];
            std::snprintf(label, sizeof(label), "fp8_a16_bf16 M=%d [%d,%d]", m, rows, cols);
            ok &= check_rel_l2(label, bf16_download(dy_bf), ref);
            std::snprintf(label, sizeof(label), "fp8_a16_f32  M=%d [%d,%d]", m, rows, cols);
            ok &= check_rel_l2(label, dy_f32.download(), ref, 1e-3);
        }
    }

    // Gather row_map + softcap + cols % 256 != 0 SIMT fallback check.
    {
        const int m = 8, src_rows = 300, mapped = 195, cols = 384;
        DenseMat w = make_dense(rng, src_rows, cols, weights::DenseFormat::fp8, 0.05);
        std::vector<int32_t> rmap(sz(mapped));
        for (int i = 0; i < mapped; ++i) rmap[sz(i)] = static_cast<int32_t>(rng.next() % src_rows);
        DeviceArray<int32_t> d_rmap(rmap);
        w.row_map = d_rmap.get();
        const auto x = randn_bf16(rng, sz(m, cols), 1.0);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<float> dy(sz(m, mapped));
        perf::state().reset_request();
        dense::fp8_a16_f32(dx.get(), m, w.desc(mapped), dy.get(), mapped, false, 30.0f, {},
                           ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(perf::state().format_warnings().find("fp8_a16_fallback") !=
                          std::string::npos);
        auto ref = dense_ref(w, x, m, &rmap);
        for (double& v : ref) v = std::tanh(rbf(v) / 30.0) * 30.0;
        ok &= check_rel_l2("fp8_a16_f32 row_map+softcap+fallback", dy.download(), ref);
    }
    return ok;
}

bool test_swiglu_and_silu_tail(const GpuContext& ctx, Rng& rng, DeviceArray<uint8_t>& ws_buf) {
    bool ok = true;
    for (int m : {1, 2, 8, 16, 24, 32}) {
        const int rows = 512, cols = 2048;
        const DenseMat wg = make_dense(rng, rows, cols, weights::DenseFormat::fp8, 0.03);
        const DenseMat wu = make_dense(rng, rows, cols, weights::DenseFormat::fp8, 0.03);
        const auto x = randn_bf16(rng, sz(m, cols), 1.0);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<uint16_t> out(sz(m, rows));
        const auto ws = make_ws(ws_buf, rows, cols, m, ctx.facts, true);
        dense::fp8_a16_swiglu_bf16(dx.get(), m, wg.desc(), wu.desc(), out.get(), rows, ws,
                                   ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto ref_g = dense_ref(wg, x, m);
        const auto ref_u = dense_ref(wu, x, m);
        std::vector<double> ref(sz(m, rows));
        for (std::size_t i = 0; i < ref.size(); ++i) ref[i] = silu_f64(ref_g[i]) * ref_u[i];
        char label[96];
        std::snprintf(label, sizeof(label), "fp8_a16_swiglu M=%d [%d,%d]", m, rows, cols);
        ok &= check_rel_l2(label, bf16_download(out), ref);
    }

    // Stacked [2*N, K] SwiGLU.
    {
        const int m = 8, half = 256, cols = 2048;
        const DenseMat wgu = make_dense(rng, 2 * half, cols, weights::DenseFormat::fp8, 0.03);
        const auto x = randn_bf16(rng, sz(m, cols), 1.0);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<uint16_t> out(sz(m, half));
        const auto ws = make_ws(ws_buf, half, cols, m, ctx.facts, true);
        weights::Dense empty{};
        dense::fp8_a16_swiglu_bf16(dx.get(), m, wgu.desc(), empty, out.get(), half, ws, ctx.facts,
                                   ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto ref_all = dense_ref(wgu, x, m);
        std::vector<double> ref(sz(m, half));
        for (int t = 0; t < m; ++t) {
            for (int r = 0; r < half; ++r) {
                const double g = ref_all[sz(t, 2 * half) + sz(r)];
                const double u = ref_all[sz(t, 2 * half) + sz(half + r)];
                ref[sz(t, half) + sz(r)] = silu_f64(g) * u;
            }
        }
        ok &= check_rel_l2("fp8_a16_swiglu stacked M=8", bf16_download(out), ref);
    }

    // SiluTail (256 silu + 4 inject tail, cols = 8192).
    for (int m : {1, 8, 16, 32}) {
        const int silu_rows = 256, tail_rows = 4, cols = 8192;
        const DenseMat w = make_dense(rng, silu_rows + tail_rows, cols, weights::DenseFormat::fp8, 0.02);
        const auto x = randn_bf16(rng, sz(m, cols), 1.0);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<uint16_t> out_silu(sz(m, silu_rows));
        DeviceArray<float> out_tail(sz(m, tail_rows));
        dense::SiluQ8Spec spec{};
        spec.silu_rows = silu_rows;
        spec.tail_rows = tail_rows;
        spec.pre_scale = 0.25f;
        spec.tail_scale = 2.0f;
        const auto ws = make_ws(ws_buf, silu_rows + tail_rows, cols, m, ctx.facts);
        dense::fp8_a16_silu_tail(dx.get(), m, w.desc(), spec, out_silu.get(), out_tail.get(), ws,
                                 ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto ref_all = dense_ref(w, x, m);
        std::vector<double> ref_s(sz(m, silu_rows)), ref_t(sz(m, tail_rows));
        for (int t = 0; t < m; ++t) {
            for (int r = 0; r < silu_rows; ++r) {
                ref_s[sz(t, silu_rows) + sz(r)] =
                    silu_f64(ref_all[sz(t, silu_rows + tail_rows) + sz(r)] * 0.25);
            }
            for (int r = 0; r < tail_rows; ++r) {
                ref_t[sz(t, tail_rows) + sz(r)] =
                    2.0 * sig_f64(ref_all[sz(t, silu_rows + tail_rows) + sz(silu_rows + r)] * 0.25);
            }
        }
        char label[96];
        std::snprintf(label, sizeof(label), "fp8_a16_silu_tail silu M=%d", m);
        ok &= check_rel_l2(label, bf16_download(out_silu), ref_s);
        std::snprintf(label, sizeof(label), "fp8_a16_silu_tail tail M=%d", m);
        ok &= check_rel_l2(label, out_tail.download(), ref_t, 1e-3);
    }
    return ok;
}

bool test_sigmoid_gate_gated_mix_and_residual(const GpuContext& ctx, Rng& rng,
                                              DeviceArray<uint8_t>& ws_buf) {
    bool ok = true;
    // SigmoidGateAdd (store + add, FP32 & BF16 gate).
    for (int m : {1, 8, 24, 32}) {
        const int rows = 512, cols = 2048;
        const DenseMat w = make_dense(rng, rows, cols, weights::DenseFormat::fp8, 0.03);
        const auto x = randn_bf16(rng, sz(m, cols), 1.0);
        const auto gate = randn(rng, sz(m), 1.0);
        const auto init = randn(rng, sz(m, rows), 0.5);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<float> dgate(gate);
        DeviceArray<float> dst(init);
        dense::SigmoidGateSpec spec{};
        spec.dst = dst.get();
        spec.gate_logit = dgate.get();
        spec.gate_stride = 1;
        spec.ld = rows;
        spec.dst_is_f32 = true;
        spec.gate_is_f32 = true;
        spec.add_to_dst = true;
        const auto ws = make_ws(ws_buf, rows, cols, m, ctx.facts);
        dense::fp8_a16_sigmoid_gate_add(dx.get(), m, w.desc(), spec, ws, ctx.facts, ctx.paths,
                                        ctx.stream.get());
        ctx.sync();
        const auto ref_mm = dense_ref(w, x, m);
        std::vector<double> ref(sz(m, rows));
        for (int t = 0; t < m; ++t) {
            const double g = sig_f64(gate[sz(t)]);
            for (int r = 0; r < rows; ++r) {
                ref[sz(t, rows) + sz(r)] = init[sz(t, rows) + sz(r)] + g * ref_mm[sz(t, rows) + sz(r)];
            }
        }
        char label[96];
        std::snprintf(label, sizeof(label), "fp8_a16_sigmoid_gate_add M=%d", m);
        ok &= check_rel_l2(label, dst.download(), ref, 1e-3);
    }

    // GatedMix (4 streams, group_dim = 2048, cols = 256, with tap_out).
    for (int m : {1, 2, 8, 16, 24, 32}) {
        const int groups = 4, group_dim = 2048, cols = 256;
        const DenseMat w = make_dense(rng, groups * group_dim, cols, weights::DenseFormat::fp8, 0.05);
        const auto x = randn_bf16(rng, sz(m, cols), 1.0);
        const auto xn = randn_bf16(rng, sz(m, groups * group_dim), 1.0);
        DeviceArray<uint16_t> dx(to_bf16(x)), dxn(to_bf16(xn));
        DeviceArray<uint16_t> out(sz(m, group_dim)), tap(sz(m, 2 * group_dim));
        tap.zero(ctx.stream.get());
        dense::GatedMixSpec spec{};
        spec.groups = groups;
        spec.group_dim = group_dim;
        spec.tap_out = tap.get();
        spec.tap_row_elems = sz(2 * group_dim);
        spec.tap_col_offset = sz(group_dim);
        dense::fp8_a16_gated_mix(dx.get(), dxn.get(), m, w.desc(), spec, out.get(), {}, ctx.facts,
                                 ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto ref_gate = dense_ref(w, x, m);
        std::vector<double> ref(sz(m, group_dim));
        for (int t = 0; t < m; ++t) {
            for (int d = 0; d < group_dim; ++d) {
                double sum = 0.0;
                for (int s = 0; s < groups; ++s) {
                    const double gv = ref_gate[sz(t, groups * group_dim) + sz(s * group_dim + d)];
                    const double xv = xn[sz(t, groups * group_dim) + sz(s * group_dim + d)];
                    sum += sig_f64(gv) * xv;
                }
                ref[sz(t, group_dim) + sz(d)] = 0.25 * sum;
            }
        }
        char label[96];
        std::snprintf(label, sizeof(label), "fp8_a16_gated_mix M=%d", m);
        const auto got = bf16_download(out);
        ok &= check_rel_l2(label, got, ref);
        const auto got_tap = bf16_download(tap);
        for (int t = 0; t < m; ++t) {
            for (int d = 0; d < group_dim; ++d) {
                SEPPIA_TEST_CHECK(got_tap[sz(t, 2 * group_dim) + sz(group_dim + d)] ==
                                  got[sz(t, group_dim) + sz(d)]);
            }
        }
    }

    // ScaledResidualAdd (stream_count = 1 & 4, BF16 & FP32 dst, optional add + bias_vec).
    for (int m : {1, 8, 24, 32}) {
        for (bool dst_f32 : {false, true}) {
            const int rows = 2048, cols = 512, streams = 4;
            const DenseMat w = make_dense(rng, rows, cols, weights::DenseFormat::fp8, 0.03);
            const auto x = randn_bf16(rng, sz(m, cols), 1.0);
            const auto init = randn_bf16(rng, sz(m, streams * rows), 0.5);
            const auto sw = randn(rng, sz(m, streams), 0.8);
            const auto add_h = randn_bf16(rng, sz(m, rows), 0.5);
            const auto gl_h = randn_bf16(rng, sz(m), 1.0);
            const auto bias_h = randn(rng, sz(rows), 0.2);

            DeviceArray<uint16_t> dx(to_bf16(x)), dadd(to_bf16(add_h)), dgl(to_bf16(gl_h));
            DeviceArray<float> dsw(sw), dbias(bias_h);
            DeviceArray<uint16_t> dst_bf(to_bf16(init));
            DeviceArray<float> dst_f(init);

            dense::ResidualSpec spec{};
            spec.dst = dst_f32 ? static_cast<void*>(dst_f.get()) : static_cast<void*>(dst_bf.get());
            spec.stream_weights = dsw.get();
            spec.stream_count = streams;
            spec.dst_is_f32 = dst_f32;
            spec.add_bf16 = dadd.get();
            spec.add_gate_logit = dgl.get();
            spec.add_gate_is_f32 = false;
            spec.bias_vec = dbias.get();

            const auto ws = make_ws(ws_buf, rows, cols, m, ctx.facts);
            dense::fp8_a16_scaled_residual_add(dx.get(), m, w.desc(), spec, ws, ctx.facts,
                                               ctx.paths, ctx.stream.get());
            ctx.sync();
            const auto ref_mm = dense_ref(w, x, m);
            std::vector<double> ref(sz(m, streams * rows));
            for (int t = 0; t < m; ++t) {
                const double g = sig_f64(gl_h[sz(t)]);
                for (int r = 0; r < rows; ++r) {
                    double v = ref_mm[sz(t, rows) + sz(r)] + g * add_h[sz(t, rows) + sz(r)];
                    if (!dst_f32) v = rbf(v);
                    for (int s = 0; s < streams; ++s) {
                        const std::size_t off = sz(t, streams * rows) + sz(s * rows + r);
                        ref[off] = init[off] + sw[sz(t, streams) + sz(s)] * v + bias_h[sz(r)];
                    }
                }
            }
            char label[96];
            std::snprintf(label, sizeof(label), "fp8_a16_scaled_residual_add M=%d %s", m,
                          dst_f32 ? "f32" : "bf16");
            ok &= check_rel_l2(label, dst_f32 ? dst_f.download() : bf16_download(dst_bf), ref);
        }
    }
    return ok;
}

bool test_qwen4_hc_cluster_and_adapters(const GpuContext& ctx, Rng& rng,
                                        DeviceArray<uint8_t>& ws_buf) {
    bool ok = true;
    constexpr int k_h = q4::k_hidden;
    constexpr int k_s = q4::k_hc_count;
    constexpr int k_w = k_h * k_s;
    constexpr int k_lo = q4::k_hc_lowrank;
    constexpr float k_eps = 1e-6f;

    auto verify_hc_norm_down = [&](const char* tag, int m, bool merged, bool separate_bf16,
                                   bool separate_fp8, bool separate_int8, bool want_inj) {
        const auto hc_state_h = randn_bf16(rng, sz(m, k_w), 1.0);
        const auto hc_norm_h = randn(rng, sz(k_w), 0.5);
        const DenseMat down_m = make_dense(rng, merged ? (k_lo + k_s) : k_lo, k_w,
                                           weights::DenseFormat::fp8, 0.02);
        std::optional<DenseMat> inj_m;
        if (separate_bf16) {
            inj_m.emplace(make_dense(rng, k_s, k_w, weights::DenseFormat::bf16, 0.02));
        } else if (separate_fp8) {
            inj_m.emplace(make_dense(rng, k_s, k_w, weights::DenseFormat::fp8, 0.02));
        } else if (separate_int8) {
            inj_m.emplace(make_dense(rng, k_s, k_w, weights::DenseFormat::int8, 0.02));
        }
        DeviceArray<uint16_t> d_hc(to_bf16(hc_state_h));
        DeviceArray<float> d_norm(hc_norm_h);
        DeviceArray<uint16_t> d_xn(sz(m, k_w));
        DeviceArray<uint16_t> d_lo(sz(m, k_lo));
        DeviceArray<float> d_inj(sz(m, k_s));
        d_xn.zero(ctx.stream.get());
        d_lo.zero(ctx.stream.get());
        d_inj.zero(ctx.stream.get());

        const weights::Dense down_d = down_m.desc();
        const weights::Dense inj_d = inj_m ? inj_m->desc() : weights::Dense{};
        const weights::Dense* inj_p = inj_m ? &inj_d : nullptr;
        const auto ws = make_ws(ws_buf, down_d.rows, down_d.cols, std::min(m, 32), ctx.facts);

        q4k::hc_norm_down_fp8(reinterpret_cast<const __nv_bfloat16*>(d_hc.get()), m, k_h, k_lo,
                              d_norm.get(), down_d, inj_p, k_eps,
                              reinterpret_cast<__nv_bfloat16*>(d_xn.get()),
                              reinterpret_cast<__nv_bfloat16*>(d_lo.get()),
                              want_inj ? d_inj.get() : nullptr, ws, ctx.facts, ctx.paths,
                              ctx.stream.get());
        ctx.sync();

        // FP64 reference (matching exact BF16-rounded Xn).
        std::vector<double> ref_xn(sz(m, k_w));
        std::vector<float> xn_bf16_f(sz(m, k_w));
        for (int t = 0; t < m; ++t) {
            for (int s = 0; s < k_s; ++s) {
                double ss = 0.0;
                for (int d = 0; d < k_h; ++d) {
                    const double v = hc_state_h[sz(t, k_w) + sz(s * k_h + d)];
                    ss += v * v;
                }
                const double rs = 1.0 / std::sqrt(ss / k_h + k_eps);
                for (int d = 0; d < k_h; ++d) {
                    const std::size_t off = sz(t, k_w) + sz(s * k_h + d);
                    const double y = hc_state_h[off] * rs * hc_norm_h[sz(s * k_h + d)];
                    ref_xn[off] = y;
                    xn_bf16_f[off] = static_cast<float>(rbf(y));
                }
            }
        }
        std::vector<double> ref_lo(sz(m, k_lo));
        std::vector<double> ref_inj(sz(m, k_s));
        for (int t = 0; t < m; ++t) {
            for (int r = 0; r < k_lo; ++r) {
                ref_lo[sz(t, k_lo) + sz(r)] = silu_f64(down_m.dot(r, &xn_bf16_f[sz(t, k_w)]) * 0.25);
            }
            if (want_inj) {
                for (int q = 0; q < k_s; ++q) {
                    const double dot = merged ? down_m.dot(k_lo + q, &xn_bf16_f[sz(t, k_w)])
                                              : inj_m->dot(q, &xn_bf16_f[sz(t, k_w)]);
                    ref_inj[sz(t, k_s) + sz(q)] = 2.0 * sig_f64(dot * 0.25);
                }
            }
        }
        char label[128];
        std::snprintf(label, sizeof(label), "hc_norm_down_fp8 %s M=%d xn", tag, m);
        ok &= check_rel_l2(label, bf16_download(d_xn), ref_xn);
        std::snprintf(label, sizeof(label), "hc_norm_down_fp8 %s M=%d lo", tag, m);
        ok &= check_rel_l2(label, bf16_download(d_lo), ref_lo);
        if (want_inj) {
            std::snprintf(label, sizeof(label), "hc_norm_down_fp8 %s M=%d inj", tag, m);
            ok &= check_rel_l2(label, d_inj.download(), ref_inj, 2e-3);
        }
    };

    for (int m : {1, 2, 4, 8, 12, 16, 20}) {
        verify_hc_norm_down("merged_fp8", m, true, false, false, false, true);
    }
    verify_hc_norm_down("no_inject", 8, false, false, false, false, false);
    verify_hc_norm_down("sep_bf16_inject", 8, false, true, false, false, true);
    verify_hc_norm_down("sep_fp8_inject", 8, false, false, true, false, true);
    verify_hc_norm_down("lora_split_int8_fallback", 8, false, false, false, true, true);

    // HcMix & HcWrite (with shared_out + shared_gate_logit + cvec_dir).
    for (int m : {1, 8, 16, 24, 32}) {
        const DenseMat w_up = make_dense(rng, k_w, k_lo, weights::DenseFormat::fp8, 0.04);
        const auto lo = randn_bf16(rng, sz(m, k_lo), 1.0);
        const auto xn = randn_bf16(rng, sz(m, k_w), 1.0);
        DeviceArray<uint16_t> d_lo(to_bf16(lo)), d_xn(to_bf16(xn)), d_mix(sz(m, k_h));
        q4k::hc_mix_fp8(reinterpret_cast<const __nv_bfloat16*>(d_lo.get()),
                        reinterpret_cast<const __nv_bfloat16*>(d_xn.get()), m, w_up.desc(),
                        reinterpret_cast<__nv_bfloat16*>(d_mix.get()), {}, ctx.facts, ctx.paths,
                        ctx.stream.get());
        ctx.sync();
        const auto ref_g = dense_ref(w_up, lo, m);
        std::vector<double> ref_mix(sz(m, k_h));
        for (int t = 0; t < m; ++t) {
            for (int d = 0; d < k_h; ++d) {
                double sum = 0.0;
                for (int s = 0; s < k_s; ++s) {
                    sum += sig_f64(ref_g[sz(t, k_w) + sz(s * k_h + d)]) *
                           xn[sz(t, k_w) + sz(s * k_h + d)];
                }
                ref_mix[sz(t, k_h) + sz(d)] = 0.25 * sum;
            }
        }
        char label[96];
        std::snprintf(label, sizeof(label), "hc_mix_fp8 M=%d", m);
        ok &= check_rel_l2(label, bf16_download(d_mix), ref_mix);

        const DenseMat w_out = make_dense(rng, k_h, k_h, weights::DenseFormat::fp8, 0.03);
        const auto x_in = randn_bf16(rng, sz(m, k_h), 1.0);
        const auto hc_init = randn_bf16(rng, sz(m, k_w), 0.5);
        const auto inj_w = randn(rng, sz(m, k_s), 0.7);
        const auto sh_out = randn_bf16(rng, sz(m, k_h), 0.4);
        const auto sh_gl = randn_bf16(rng, sz(m), 0.8);
        const auto cvec = randn(rng, sz(k_h), 0.15);
        DeviceArray<uint16_t> d_xin(to_bf16(x_in)), d_hc(to_bf16(hc_init));
        DeviceArray<uint16_t> d_sh(to_bf16(sh_out)), d_gl(to_bf16(sh_gl));
        DeviceArray<float> d_inj(inj_w), d_cv(cvec);
        q4k::HcWriteSpec wspec{};
        wspec.hc_state = d_hc.get();
        wspec.inject_w = d_inj.get();
        wspec.hc_state_is_f32 = false;
        wspec.shared_out = reinterpret_cast<const __nv_bfloat16*>(d_sh.get());
        wspec.shared_gate_logit = d_gl.get();
        wspec.shared_gate_is_f32 = false;
        wspec.cvec_dir = d_cv.get();
        q4k::hc_write_fp8(reinterpret_cast<const __nv_bfloat16*>(d_xin.get()), m, w_out.desc(),
                          wspec, {}, ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto ref_out = dense_ref(w_out, x_in, m);
        std::vector<double> ref_hc(sz(m, k_w));
        for (int t = 0; t < m; ++t) {
            const double g = sig_f64(sh_gl[sz(t)]);
            for (int d = 0; d < k_h; ++d) {
                const double v = rbf(ref_out[sz(t, k_h) + sz(d)] + g * sh_out[sz(t, k_h) + sz(d)]);
                for (int s = 0; s < k_s; ++s) {
                    const std::size_t off = sz(t, k_w) + sz(s * k_h + d);
                    ref_hc[off] = hc_init[off] + inj_w[sz(t, k_s) + sz(s)] * v + cvec[sz(d)];
                }
            }
        }
        std::snprintf(label, sizeof(label), "hc_write_fp8 M=%d", m);
        ok &= check_rel_l2(label, bf16_download(d_hc), ref_hc);
    }

    {
        const int m = 8;
        const DenseMat w = make_dense(rng, 2048, 2048, weights::DenseFormat::fp8, 0.03);
        const auto x = randn_bf16(rng, sz(m, 2048), 1.0);
        DeviceArray<uint16_t> dx(to_bf16(x)), dy_eager(sz(m, 2048)), dy_graph(sz(m, 2048));
        dense::fp8_a16_bf16(dx.get(), m, w.desc(), dy_eager.get(), 2048, {}, ctx.facts, ctx.paths,
                            ctx.stream.get());
        ctx.sync();
        cuda::Graph g;
        g.capture(ctx.stream.get(), [&]() {
            dense::fp8_a16_bf16(dx.get(), m, w.desc(), dy_graph.get(), 2048, {}, ctx.facts,
                                ctx.paths, ctx.stream.get());
        });
        g.instantiate(ctx.stream.get());
        g.launch(ctx.stream.get());
        ctx.sync();
        const bool bit_eq = (dy_eager.download() == dy_graph.download());
        std::printf("%s fp8_a16 CUDA graph bit-identity M=8\n", bit_eq ? "PASS" : "FAIL");
        ok &= bit_eq;
    }
    return ok;
}

void run_cold_l2_bench(const GpuContext& ctx) {
    Rng rng(20261216);
    const std::size_t target_pool_bytes =
        std::max<std::size_t>(std::size_t{96} << 20, ctx.facts.l2_bytes * 2u);
    std::printf("\n=== Cold-L2 CUDA Graph Microbenchmark (%s, L2=%.1f MiB, pool>=%.1f MiB) ===\n",
                ctx.facts.name.data(), static_cast<double>(ctx.facts.l2_bytes) / (1024.0 * 1024.0),
                static_cast<double>(target_pool_bytes) / (1024.0 * 1024.0));
    std::printf("%-14s %3s | %10s %9s | %10s %9s | %8s\n", "Shape [N,K]", "M", "cuBLASLt_us",
                "LT_GB/s", "fp8a16_us", "A16_GB/s", "Speedup");
    std::printf("--------------------------------------------------------------------------\n");

    DeviceArray<uint8_t> blas_ws(kernels::blas::k_default_workspace_bytes);
    DeviceArray<uint8_t> a16_ws_buf(std::size_t{4} << 20);
    kernels::blas::prewarm(0, ctx.stream.get());

    const std::vector<std::pair<int, int>> shapes = {
        {6144, 2048},
        {2048, 2048},
        {256, 8192},
        {8192, 256},
    };
    for (const auto& [rows, cols] : shapes) {
        const std::size_t w_bytes = sz(rows, cols);
        const int slots = std::max(4, static_cast<int>((target_pool_bytes + w_bytes - 1) / w_bytes));
        std::vector<DenseMat> mats;
        mats.reserve(sz(slots));
        for (int s = 0; s < slots; ++s) {
            mats.push_back(make_dense(rng, rows, cols, weights::DenseFormat::fp8, 0.03));
        }

        for (int m : {1, 8, 16, 20, 24, 32}) {
            const auto x = randn_bf16(rng, sz(m, cols), 1.0);
            DeviceArray<uint16_t> dx(to_bf16(x));
            DeviceArray<uint8_t> dx_fp8(sz(m, cols));
            DeviceArray<float> dx_sc(sz(m));
            DeviceArray<uint16_t> dy_lt(sz(m, rows));
            DeviceArray<uint16_t> dy_a16(sz(m, rows));
            const auto ws = make_ws(a16_ws_buf, rows, cols, m, ctx.facts);

            auto time_graph = [&](auto&& emit_slot) -> double {
                cuda::Graph g;
                g.capture(ctx.stream.get(), [&]() {
                    for (int s = 0; s < slots; ++s) emit_slot(s);
                });
                g.instantiate(ctx.stream.get());
                for (int w = 0; w < 5; ++w) g.launch(ctx.stream.get());
                ctx.sync();
                cuda::Event t0 = cuda::Event::create(0);
                cuda::Event t1 = cuda::Event::create(0);
                t0.record(ctx.stream.get());
                constexpr int k_iters = 20;
                for (int it = 0; it < k_iters; ++it) g.launch(ctx.stream.get());
                t1.record(ctx.stream.get());
                cuda::sync_diagnostic(t1);
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, t0.get(), t1.get()));
                return (static_cast<double>(ms) * 1000.0) / static_cast<double>(k_iters * slots);
            };

            const double a16_us = time_graph([&](int s) {
                dense::fp8_a16_bf16(dx.get(), m, mats[sz(s)].desc(), dy_a16.get(), rows, ws,
                                    ctx.facts, ctx.paths, ctx.stream.get());
            });

            double lt_us = 0.0;
            const bool lt_ok =
                ctx.facts.has_fp8 &&
                kernels::blas::fp8_gemm(dx_fp8.get(), cols, mats[0].desc().data, cols, dy_lt.get(),
                                        rows, false, m, rows, cols, true, blas_ws.get(),
                                        blas_ws.bytes(), ctx.stream.get(),
                                        ctx.paths.prefill_gemm, ctx.facts.sms);
            ctx.sync();
            if (lt_ok) {
                lt_us = time_graph([&](int s) {
                    const auto wd = mats[sz(s)].desc();
                    dense::quantize_act_fp8(dx.get(), m, cols, dx_fp8.get(), dx_sc.get(),
                                            ctx.stream.get());
                    kernels::blas::fp8_gemm(dx_fp8.get(), cols, wd.data, cols, dy_lt.get(), rows,
                                            false, m, rows, cols, true, blas_ws.get(),
                                            blas_ws.bytes(), ctx.stream.get(),
                                            ctx.paths.prefill_gemm, ctx.facts.sms);
                    dense::scale_bf16_rows_cols(dy_lt.get(), rows, dx_sc.get(),
                                                static_cast<const float*>(wd.scales), m, rows,
                                                ctx.stream.get());
                });
            }

            const double bytes_moved =
                static_cast<double>(w_bytes + sz(rows) * sizeof(float) +
                                    (sz(m, cols) + sz(m, rows)) * sizeof(uint16_t));
            const double a16_gbps = bytes_moved / (a16_us * 1e3);
            const double lt_gbps = (lt_us > 0.0) ? (bytes_moved / (lt_us * 1e3)) : 0.0;
            const double speedup = (lt_us > 0.0) ? (lt_us / a16_us) : 0.0;
            char sname[32];
            std::snprintf(sname, sizeof(sname), "[%d,%d]", rows, cols);
            std::printf("%-14s %3d | %10.2f %9.1f | %10.2f %9.1f | %7.2fx\n", sname, m, lt_us,
                        lt_gbps, a16_us, a16_gbps, speedup);
        }
    }
}

bool test_hc_cluster_nan_smem_poison_stress(const GpuContext& ctx, Rng& rng,
                                          DeviceArray<uint8_t>& ws_buf) {
    constexpr int k_h = q4::k_hidden;
    constexpr int k_s = q4::k_hc_count;
    constexpr int k_w = k_h * k_s;
    constexpr int k_lo = q4::k_hc_lowrank;
    constexpr float k_eps = 1e-6f;
    constexpr uint16_t k_bf16_qnan = 0x7FC0u;

    const auto hc_norm_h = randn(rng, sz(k_w), 0.5);
    const DenseMat down_m = make_dense(rng, k_lo + k_s, k_w, weights::DenseFormat::fp8, 0.02);
    DeviceArray<float> d_norm(hc_norm_h);
    const weights::Dense down_d = down_m.desc();

    for (int m : {1, 2, 4, 8, 16}) {
        const auto hc_clean_h = randn_bf16(rng, sz(m, k_w), 1.0);
        const std::vector<uint16_t> hc_nan_h(sz(m, k_w), k_bf16_qnan);
        DeviceArray<uint16_t> d_hc_clean(to_bf16(hc_clean_h));
        DeviceArray<uint16_t> d_hc_nan(hc_nan_h);
        DeviceArray<uint16_t> d_xn(sz(m, k_w));
        DeviceArray<uint16_t> d_lo(sz(m, k_lo));
        DeviceArray<float> d_inj(sz(m, k_s));
        DeviceArray<uint16_t> d_xn_p(sz(m, k_w));
        DeviceArray<uint16_t> d_lo_p(sz(m, k_lo));
        DeviceArray<float> d_inj_p(sz(m, k_s));
        const auto ws = make_ws(ws_buf, down_d.rows, down_d.cols, m, ctx.facts);

        std::vector<uint16_t> ref_lo;
        std::vector<float> ref_inj;
        for (int it = 0; it < 100; ++it) {
            q4k::hc_norm_down_fp8(reinterpret_cast<const __nv_bfloat16*>(d_hc_nan.get()), m, k_h,
                                  k_lo, d_norm.get(), down_d, nullptr, k_eps,
                                  reinterpret_cast<__nv_bfloat16*>(d_xn_p.get()),
                                  reinterpret_cast<__nv_bfloat16*>(d_lo_p.get()), d_inj_p.get(), ws,
                                  ctx.facts, ctx.paths, ctx.stream.get());
            q4k::hc_norm_down_fp8(reinterpret_cast<const __nv_bfloat16*>(d_hc_clean.get()), m, k_h,
                                  k_lo, d_norm.get(), down_d, nullptr, k_eps,
                                  reinterpret_cast<__nv_bfloat16*>(d_xn.get()),
                                  reinterpret_cast<__nv_bfloat16*>(d_lo.get()), d_inj.get(), ws,
                                  ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();
            const auto lo_h = d_lo.download();
            const auto inj_h = d_inj.download();
            for (uint16_t bits : lo_h) {
                SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(bits)));
            }
            for (float v : inj_h) {
                SEPPIA_TEST_CHECK(std::isfinite(v));
            }
            if (it == 0) {
                ref_lo = lo_h;
                ref_inj = inj_h;
            } else {
                SEPPIA_TEST_CHECK(lo_h == ref_lo);
                SEPPIA_TEST_CHECK(inj_h == ref_inj);
            }
        }
    }
    std::printf("PASS hc_norm_down_fp8 NaN SMEM-poison stress (M=1,2,4,8,16 x 100 iters)\n");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    return seppia::test::run("kernels_fp8_a16_and_hc_cluster", [&]() {
        GpuContext ctx;
        if (do_bench) {
            run_cold_l2_bench(ctx);
            return;
        }
        Rng rng(20261216);
        DeviceArray<uint8_t> ws_buf(std::size_t{2} << 20);
        bool ok = true;
        ok &= test_store_bf16_and_f32(ctx, rng, ws_buf);
        ok &= test_swiglu_and_silu_tail(ctx, rng, ws_buf);
        ok &= test_sigmoid_gate_gated_mix_and_residual(ctx, rng, ws_buf);
        ok &= test_qwen4_hc_cluster_and_adapters(ctx, rng, ws_buf);
        ok &= test_hc_cluster_nan_smem_poison_stress(ctx, rng, ws_buf);
        SEPPIA_TEST_CHECK(ok);
    });
}
